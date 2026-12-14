"""
==========================================================================
CoQuí: Correlated Quantum ínterface

Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==========================================================================
"""

"""
The lattice side of GW+EDMFT: CoQuí's GW, the local G, W and V of the correlated subspace, and the
embedding of the impurity self-energy and polarization with the GW double counting.

One cycle, and where each step was in the previous params-dict ``run_gw_edmft``::

    Sigma, Pi = gw.start()                    # first iteration: Sigma_imp = Sigma_DC, Pi_imp = Pi_RPA; or restart
    for it in range(niter):
        for i, (Gloc, Wloc, V) in enumerate(gw.local()):   # _edmft_loop: downfold_coulomb, downfold_local_gf
            ...                               # _compute_weiss_fields, _solve_impurity: now the user's script,
                                              #   impurity.py and the solver's own solve_generic
        Sigma, Pi = gw.embed(Sigma, Pi, U)    # solve_gw_dc, mixing, save_impurities, embed_impurities, dmft_embed
        gw.solve()                            # _gw_loop: run_gw, one iteration

``run_gw_edmft(gw, solve_generic, niter)`` (``scf_driver.py``) runs this loop as one call.

The checkpoint and CoQuí's C++ stay on the IAFT grid of the GW checkpoint. What ``Lattice`` hands out
and takes back lives on one pair of DLR meshes (``mesh_f``, ``mesh_b``); it converts at that boundary.
"""
import os
import numpy as np
from h5 import HDFArchive
import triqs.utility.mpi as mpi
from triqs.gfs import Gf, BlockGf

import coqui
from coqui import app_log
from coqui.utils.imag_axes_ft import IAFT
from coqui.dmft.weiss import (get_proj_info, chemistry_to_product_basis, product_basis_to_density_density,
                              density_density_to_product_basis, compute_weiss_boson_w,
                              compute_weiss_boson_causal, eval_pi_rpa,
                              eval_hf_dc, eval_gw_dc_t, solve_gw_dc, embed_impurities,
                              hubbard_kanamori_coulomb, make_hermitian)
from coqui.dmft.triqs_utils import (dlr_meshes, gf_dlr_from_ir, gf_dlr_to_ir, gf_dlr_to_ir_phsym,
                                    blk_arr_to_arr, arr_to_blk_arr)
from coqui.dmft.bath_fit import causal_guard, causality_violation, CAUSAL_TOL
from coqui.dmft.impurity import max_tau_norm
from coqui.dmft.io import print_title_box, save_impurities, update_impurity_results_from_chkpt

Hartree_eV = 27.211386245988

# what the checkpoint keeps of an impurity per iteration (IAFT arrays): the damped impurity terms,
# their double counting, and the convergence record that plot_edmft_convergence reads
_RESULT_KEYS = ('gf_struct', 'Sigma_infty', 'Sigma_iw_data', 'Pi_iw_data',
                'Sigma_infty_dc', 'Sigma_iw_dc_data', 'Pi_iw_dc_data', 'convergence', 'density')
_DAMPED_PAIRS = (('Sigma_infty', 'Sigma_infty_dc'), ('Sigma_iw_data', 'Sigma_iw_dc_data'),
                 ('Pi_iw_data', 'Pi_iw_dc_data'))


def _mix(curr, prev, mixing):
    """In place: curr <- mixing curr + (1 - mixing) prev, for arrays or lists of arrays."""
    for c, p in (zip(curr, prev) if isinstance(curr, list) else [(curr, prev)]):
        if c.shape != p.shape:
            raise ValueError(f"lattice::_mix: shape mismatch {c.shape} vs {p.shape}")
        c *= mixing
        c += (1 - mixing) * p


class Lattice:
    r"""
    The lattice of a GW+EDMFT calculation, on a converged GW checkpoint ``{outdir}/{prefix}.mbpt.h5``.

    Parameters
    ----------
    thc : ThcCoulomb
        The Coulomb interaction of the crystal (``coqui.make_thc_coulomb``).
    obe : triqs_modest one-body elements
        ``triqs_modest.make_one_body_elements_gw(wannier_h5)``: the projector onto the correlated space.
    E : triqs_modest Embedding
        ``triqs_modest.make_embedding(obe.C_space)``: the impurities and their block structure.
    prefix, outdir : str
        The GW checkpoint ``{outdir}/{prefix}.mbpt.h5``. Default ``"coqui"``, ``"./"``.
    chkpt_h5 : str, optional
        Where the impurity terms are written each iteration (``dmft/iter{n}/impurity_{i}``) and read
        back by ``start``. Default: the GW checkpoint.
    interaction : {"density", "full"}
        The kind of Pi_imp the impurity solves return: density-density, target ``(n, n)``, or every
        element, target ``(n, n, n, n)`` in the product basis. The starting Pi and the double counting
        are of the same kind. Default ``"density"``.
    screen_type : {"gw_edmft", "gw_edmft_density", "rpa"}
        The lattice polarization: GW's with Pi_imp - Pi_DC embedded (its density-density part for
        ``"gw_edmft_density"``), or RPA (nothing embedded in W, and Pi_imp = Pi_DC in the bosonic Weiss
        field). Default ``"gw_edmft"``.
    div_treatment : str
        The q -> 0 treatment of GW and W_loc. Default ``"gygi"``. ``"ignore_g0"`` (a kernel finite at q = 0)
        also drops q = 0 from HF and the bare V; otherwise they keep CoQuí's ``"gygi"``.
    corr_only : bool
        Embed only the dynamic part of the self-energy correction. Default ``True``.
    mixing : float
        Damping of the impurity terms and their double counting: x <- mixing x + (1 - mixing) x_previous
        (the first iteration mixes Sigma_imp, Pi_imp with Sigma_DC, Pi_DC). Default 0.3.
    gw_mixing : float, optional
        Damping of the GW iteration. Default: ``mixing``.
    dlr_wmax, dlr_eps : float, optional
        The impurity DLR meshes. Default: the window the GW run asked for when its iaft ``wmax`` was unset
        (``Mf.wmax``, from the band spectrum; pass the run's iaft ``wmax`` when it was set), not the checkpoint's,
        which an IR basis rounds up to the next decade of beta wmax; and the checkpoint's ``eps``.
    """

    def __init__(self, thc, obe, E, *, prefix="coqui", outdir="./", chkpt_h5=None,
                 interaction="density", screen_type="gw_edmft", div_treatment="gygi", corr_only=True,
                 mixing=0.3, gw_mixing=None, dlr_wmax=None, dlr_eps=None):
        if screen_type not in ("gw_edmft", "gw_edmft_density", "rpa"):
            raise ValueError(f"Lattice: screen_type must be gw_edmft, gw_edmft_density or rpa, got {screen_type!r}")
        if interaction not in ("density", "full"):
            raise ValueError(f"Lattice: interaction must be density or full, got {interaction!r}")
        self.density_only = interaction == "density"
        self.thc, self.mf, self.mpi = thc, thc.mf(), thc.mpi()
        self.E, self.E2 = E, E.merge_embed_block_by_imp.slice_sigma
        self.proj_info = get_proj_info(obe.P)
        self.screen_type, self.mixing = screen_type, mixing
        self.coqui_h5 = f"{outdir}/{prefix}.mbpt.h5"
        if not os.path.exists(self.coqui_h5):
            raise FileNotFoundError(f"Lattice: the GW checkpoint {self.coqui_h5} is missing; GW+EDMFT starts "
                                    f"from a converged GW checkpoint")
        self.chkpt_h5 = self.coqui_h5 if chkpt_h5 is None else chkpt_h5
        self.iaft = IAFT.from_coqui_chkpt(self.coqui_h5, verbose=self.mpi.root())
        self.mesh_f, self.mesh_b = dlr_meshes(self.iaft.beta, self.mf.wmax() if dlr_wmax is None else dlr_wmax,
                                              self.iaft.eps if dlr_eps is None else dlr_eps)
        self.spin_average = self.mf.nspin() == 1
        stage = {"outdir": outdir, "prefix": prefix}
        bare_div = "ignore_g0" if div_treatment == "ignore_g0" else "gygi"
        self._gw_params = dict(stage, restart=True, niter=1, screen_type=screen_type, div_treatment=div_treatment,
                               hf_div_treatment=bare_div,
                               iter_alg={"alg": "damping", "mixing": mixing if gw_mixing is None else gw_mixing})
        self._wloc_params = dict(stage, screen_type=screen_type, div_treatment=div_treatment,
                                 bare_div_treatment=bare_div, output_in_tau=True, q_dependent_output=True)
        self._gloc_params = dict(stage)
        self._embed_params = dict(stage, corr_only=corr_only, iter_alg={"enable": False})
        self.iteration = 0
        self._results = [{'gf_struct': E.imp_block_structure[i]} for i in range(E.n_impurities)]
        self._prev = None      # the damped results of the previous iteration
        self._embedded = None  # (sigma_w, hf, pi_w) of the last embedding, in the local space
        self._loc = None       # per impurity, the local quantities of the current lattice (_locals)
        self._sigma = None     # the Sigma_imp handed out last: the one this iteration's G0 was built with
        self._weiss = None     # (G0, U density-density) per impurity of the last embed

        app_log(1, "╔═╗╔═╗╔═╗ ╦ ╦╦  ╔═╗┬ ┬╔═╗┌┬┐┌┬┐┌─┐┌┬┐\n"
                   "║  ║ ║║═╬╗║ ║║  ║ ╦│││║╣  │││││├┤  │ \n"
                   "╚═╝╚═╝╚═╝╚╚═╝╩  ╚═╝└┴┘╚═╝─┴┘┴ ┴└   ┴ \n")
        app_log(1, E.description(True))
        app_log(1, f"  impurity DLR meshes: {len(self.mesh_f)} fermionic, {len(self.mesh_b)} bosonic nodes "
                   f"(wmax {self.mesh_f.w_max}, eps {self.mesh_f.eps})\n")

    # ------------------------------------------------------------------ the loop

    def start(self):
        r"""
        The impurity self-energy and polarization the loop starts from, one ``(Sigma, Pi)`` per
        impurity, on the DLR meshes: those of the last iteration of ``chkpt_h5`` (a restart), else the
        local GW ones, so that the first cycle starts at GW (Sigma_imp - Sigma_DC = 0, Pi_imp - Pi_DC = 0):

        .. math::
            \Sigma_{imp}(\tau) = -G_{loc}(\tau) W_{loc}(\tau), \quad
            \Sigma^\infty_{imp} = \Sigma_H[\rho_{loc}; V + \mathcal{U}_0(0)] + \Sigma_X[\rho_{loc}; V], \quad
            \Pi_{imp} = \Pi_{RPA}[G_{loc}],

        with :math:`\mathcal{U}_0` the bosonic Weiss field of the GW lattice (``bosonic_weiss``).

        Returns
        -------
        (list of (BlockGf, list of ndarray), list of Gf)
            Sigma = (dynamic, static per block) and Pi per impurity.
        """
        if self._has_checkpoint():
            self.iteration = update_impurity_results_from_chkpt(self._results, self.chkpt_h5) + 1
            self._results = [{k: r[k] for k in _RESULT_KEYS if k in r} for r in self._results]
            self._prev = [dict(r) for r in self._results]
            self._embed_local()
            app_log(1, f"Restart from {self.chkpt_h5}, DMFT iteration {self.iteration - 1}.\n")
            return self._weiss_inputs()

        app_log(1, "Starting from the local GW: Sigma_imp = Sigma_DC[G_loc], Pi_imp = Pi_RPA[G_loc].\n")
        iaft = self.iaft
        self.bosonic_weiss()
        for r, l in zip(self._results, self._locals()):
            G, W_t, V = l['G'], l['W_t'], l['V']
            pi_w = iaft.tau_to_w_phsym(eval_pi_rpa(G, density_only=self.density_only), 'b')
            r['Sigma_infty'] = arr_to_blk_arr(eval_hf_dc(l['rho'], V, l['U_w'][0] + V), r['gf_struct'])
            r['Sigma_iw_data'] = arr_to_blk_arr(iaft.tau_to_w(eval_gw_dc_t(G, W_t), 'f'), r['gf_struct'])
            r['Pi_iw_data'] = r['Pi_iw_dc_data'] = [pi_w]
        return self._weiss_inputs()

    def local(self):
        r"""
        The local quantities of each impurity, downfolded from the current lattice, on the DLR meshes:
        :math:`G_{loc} = \sum_k P_k G_k P_k^\dagger`, and :math:`W_{loc} - V`, the local screened
        interaction less the bare one, with Pi_imp - Pi_DC in its polarization (``screen_type``).

        Returns
        -------
        list of (BlockGf, Gf, ndarray)
            ``(Gloc, Wloc, V)`` per impurity: G_loc on ``mesh_f`` in the embedding's blocks, W_loc - V
            on ``mesh_b`` (target ``(n, n, n, n)``, product basis; a non-causal one is projected,
            ``bath_fit.causal_guard``), V ``(n, n, n, n)``.
        """
        return [(l['Gloc'], l['Wloc'], l['V']) for l in self._locals()]

    def bosonic_weiss(self):
        r"""
        The retarded interaction U(i nu) = Weiss field - V of each impurity: the causal (cavity) Weiss field
        (``weiss.compute_weiss_boson_causal``) of the q-resolved lattice W(q) and the weighted cRPA Ur(q) of
        the same G. The polarization W holds on the impurity, Ur^-1 - W^-1, carries Pi_imp - Pi_DC; for a
        q-independent one this is :math:`W_{loc}[1 + \Pi_{imp} W_{loc}]^{-1} - V`, and it stays causal when the
        impurity is entangled with the rest of the lattice. Not projected: its ``causality_violation`` is logged.

        Returns
        -------
        list of Gf
            Per impurity, on ``mesh_b``, target ``(n, n, n, n)``, product basis (``D0_iw``).
        """
        for i, l in enumerate(self._locals()):
            if 'U' not in l:
                l['U_w'], l['U'] = self._cavity_u(i, l)
        return [l['U'] for l in self._loc]

    def embed(self, Sigma, Pi, U):
        r"""
        Embed the impurity results into the lattice, with the GW double counting.

        Per impurity, the double counting is GW in the local space with the impurity's interaction,

        .. math::
            \Sigma_{DC}(\tau) = -G_{loc}(\tau) W_{loc}(\tau), \quad
            \Sigma^\infty_{DC} = \Sigma_H[\rho_{loc}; V + U(0)] + \Sigma_X[\rho_{loc}; V], \quad
            \Pi_{DC} = \Pi_{RPA}[G_{loc}].

        Sigma_imp, Pi_imp and the double counting are damped (``mixing``) and written to ``chkpt_h5``
        with the impurity problem (G_loc, G0, U, W_loc - V, V); Sigma_imp - Sigma_DC is embedded in the
        lattice Green's function (``coqui.dmft_embed``), Pi_imp - Pi_DC in the next ``solve`` and ``local``.

        Parameters
        ----------
        Sigma : list of (BlockGf, list of ndarray)
            Sigma_imp per impurity (``self_energy``), on ``mesh_f``.
        Pi : list of Gf
            Pi_imp per impurity (``polarization``), on ``mesh_b``: target ``(n, n)`` for
            ``interaction="density"``, ``(n, n, n, n)`` for ``"full"``.
        U : list of Gf
            The retarded interaction of each impurity's solve (``Lattice.bosonic_weiss``).

        Returns
        -------
        (list of (BlockGf, list of ndarray), list of Gf)
            The damped Sigma_imp and Pi_imp (Pi_DC for ``screen_type = "rpa"``): the next Weiss fields'.
        """
        iaft = self.iaft
        rank = 2 if self.density_only else 4
        weiss, problems = [], []
        for i, (r, l) in enumerate(zip(self._results, self._locals())):
            print_title_box(f"IMPURITY {i}")
            if len(Pi[i].target_shape) != rank:
                raise ValueError(f"Lattice.embed: Pi of impurity {i} has target {Pi[i].target_shape}; "
                                 f"interaction {'density' if self.density_only else 'full'} needs rank {rank}")
            r.update(solve_gw_dc(l['G'], l['V'], l['W_t'], gf_dlr_to_ir_phsym(U[i], iaft), iaft,
                                 density_only=self.density_only, gf_struct=r['gf_struct']))
            r['Sigma_iw_data'] = make_hermitian(gf_dlr_to_ir(Sigma[i][0], iaft))
            r['Sigma_infty'] = [np.asarray(s, dtype=complex) for s in Sigma[i][1]]
            r['Pi_iw_data'] = [gf_dlr_to_ir_phsym(Pi[i], iaft)]
            r['density'] = float(np.trace(l['rho'][0] + l['rho'][1]).real)
            r['convergence'], G0, u_dd = self._convergence(i, l, Sigma[i], Pi[i], U[i], r)
            weiss.append((G0, u_dd))
            problems.append({"Gloc": l['Gloc'], "G0": G0, "U": U[i], "Wloc": l['Wloc'], "V": l['V']})
        self._weiss = weiss
        self._damp()
        self._save(problems)
        self._embed_local()
        coqui.dmft_embed(self.mf, self._embed_params, projector_info=self.proj_info,
                         local_hf_potentials=self._embedded[1], local_sigma_dynamic=self._embedded[0])
        self.mpi.barrier()
        self.iteration += 1
        self._loc = None
        return self._weiss_inputs()

    def solve(self):
        r"""
        One GW iteration of the lattice with the impurity terms embedded: the GW self-energy of
        :math:`G = [G_0^{-1} - \Sigma_{GW} - (\Sigma_{imp} - \Sigma_{DC})]^{-1}`, screened with
        :math:`P = P_{GW} + \Pi_{imp} - \Pi_{DC}` (``screen_type``), damped by ``gw_mixing``.
        """
        g_source, g_iter = self._latest_g()
        coqui.run_gw(dict(self._gw_params, greens_func_source=g_source, greens_func_iteration=g_iter),
                     h_int=self.thc, projector_info=self.proj_info,
                     local_polarizabilities=None if self._embedded is None else self._embedded[2])
        self.mpi.barrier()
        self._loc = None

    # ------------------------------------------------------------------ internals

    def _locals(self):
        """
        Per impurity, downfolded once per lattice state (until the next ``embed`` or ``solve``): the DLR
        quantities ``local`` hands out (Gloc, Wloc, V) and their IAFT counterparts the double counting
        needs (G, W_t, rho), with the spectral-weight proxy A(w=0) ~ -beta/pi G_loc(beta/2).
        """
        if self._loc is not None:
            return self._loc
        iaft = self.iaft
        g_source, g_iter = self._latest_g()
        with HDFArchive(self.coqui_h5, 'r') as ar:      # W_loc from the G of the last GW iteration's polarization
            last = f"scf/iter{ar['scf/final_iter']}"
            w_source, w_iter = ar[f"{last}/greens_func_source"], ar[f"{last}/greens_func_iteration"]
        self.mpi.barrier()
        w_params = dict(self._wloc_params, greens_func_source=w_source, greens_func_iteration=w_iter)
        _, Ur_t = coqui.downfold_coulomb(self.thc, dict(w_params, screen_type="crpa_weighted"),
                                         projector_info=self.proj_info)
        Ur_q = self._downfolded_q(w_source, w_iter)[1]
        Vloc, Wloc_t = coqui.downfold_coulomb(
            self.thc, w_params, projector_info=self.proj_info,
            local_polarizabilities=None if self._embedded is None else self._embedded[2])
        V_q, W_q = self._downfolded_q(w_source, w_iter)
        Gloc_t = coqui.downfold_local_gf(
            self.mf, dict(self._gloc_params, greens_func_source=g_source, greens_func_iteration=g_iter),
            projector_info=self.proj_info)
        if self.mpi.root():
            iaft.check_leakage(Gloc_t, stats='f', name='Gloc in the full MLWF space')
            iaft.check_leakage_phsym(Wloc_t, stats='b', name='Wloc in the full MLWF space')

        Gloc_t = [Gloc_t[:, s] for s in range(Gloc_t.shape[1])]
        if self.mf.nspin() == 1:
            Gloc_t = [Gloc_t[0], Gloc_t[0].copy()]
        G_C = self.E.extract(Gloc_t)
        V_C = [v[0] for v in self.E2.extract([Vloc])]
        W_C = [w[0] for w in self.E2.extract([Wloc_t])]
        Ur_C = [u[0] for u in self.E2.extract([Ur_t])]

        self._loc = []
        for i, (G_t, W_t, V, Ur_t, r) in enumerate(zip(G_C, W_C, V_C, Ur_C, self._results)):
            V = chemistry_to_product_basis(V)
            W_w = iaft.tau_to_w_phsym(chemistry_to_product_basis(W_t), 'b')
            Wloc = gf_dlr_from_ir(W_w, iaft, self.mesh_b)
            guarded = causal_guard(Wloc, f"W_loc - V (impurity {i})")
            if guarded is not Wloc:      # projected: the double counting uses the projected W_loc too
                Wloc, W_w = guarded, gf_dlr_to_ir_phsym(guarded, iaft).real.astype(complex)
            G = blk_arr_to_arr(G_t, r['gf_struct'])
            rho = -iaft.tau_interpolate(G, iaft.beta, 'f')[0]
            g_half = -iaft.tau_interpolate(G, iaft.beta / 2, 'f')[0]
            A_w0 = 0.5 * float(np.mean((iaft.beta / np.pi) * np.diag(g_half[0] + g_half[1]).real))
            app_log(1, f"Impurity {i}: local density {np.trace(rho[0] + rho[1]).real:.4f}, "
                       f"A(w=0) ~ {A_w0 / Hartree_eV:.4f} eV^-1\n")
            Gloc = BlockGf(name_list=[bl for bl, _ in r['gf_struct']],
                           block_list=[gf_dlr_from_ir(iaft.tau_to_w(g, 'f'), iaft, self.mesh_f) for g in G_t])
            self._loc.append({"Gloc": Gloc, "Wloc": Wloc, "V": V, "G": G, "W_w": W_w,
                              "W_t": iaft.w_to_tau_phsym(W_w, 'b'), "rho": rho, "A_w0": A_w0,
                              "Ur_w": iaft.tau_to_w_phsym(chemistry_to_product_basis(Ur_t), 'b'),
                              "V_q": V_q[i], "W_q": W_q[i], "Ur_q": Ur_q[i]})
        return self._loc

    def _downfolded_q(self, source, iteration):
        """V(q) and W(q) - V(q) of the last downfold_coulomb per impurity, (q, ...) and (w, q, ...), product
        basis, on the root; None elsewhere."""
        if not mpi.is_master_node():
            return [None] * self.E.n_impurities, [None] * self.E.n_impurities
        with HDFArchive(self.coqui_h5, 'r') as ar:
            dm = ar[f"{source}/iter{iteration}"]['downfolded_model']
            V_q, W_q = dm['V_qabcd'], dm['U_qwabcd']
        return tuple([chemistry_to_product_basis(x[0].reshape(X.shape[:-4] + x[0].shape[-4:]))
                      for x in self.E2.extract([X.reshape((-1,) + X.shape[-4:])])] for X in (V_q, W_q))

    def _cavity_u(self, i, l):
        """bosonic_weiss of impurity i, (IAFT array, DLR Gf). The q = 0 heads of W(q) and Ur(q) take the
        finite-size corrections of the local ones, so that their q averages are W_loc and Ur_loc."""
        U_w = None
        if mpi.is_master_node():
            with HDFArchive(self.coqui_h5, 'r') as ar:
                q0 = np.argmin(np.linalg.norm(ar['system/qpoints'], axis=1))
            W, Ur = (l['V_q'][None] + l.pop(k) for k in ('W_q', 'Ur_q'))
            for X, loc in ((W, l['W_w']), (Ur, l['Ur_w'])):
                X[:, q0] += X.shape[1] * (l['V'] + loc - X.mean(1))
            U_w = compute_weiss_boson_causal(l['V'], W, Ur) - l['V']
        U_w = mpi.bcast(U_w)
        U = gf_dlr_from_ir(U_w, self.iaft, self.mesh_b)
        violation = causality_violation(U)
        if violation > CAUSAL_TOL:
            app_log(1, f"bosonic_weiss: U of impurity {i} violates causality by {violation:.2e} (relative), "
                       f"not projected\n")
        return U_w, U

    def _latest_g(self):
        """The lattice Green's function of the GW checkpoint: the last embedded one, else the last GW one."""
        with HDFArchive(self.coqui_h5, 'r') as ar:
            source = "embed" if "embed" in ar.keys() else "scf"
            iteration = ar[f"{source}/final_iter"]
        self.mpi.barrier()
        return source, iteration

    def _has_checkpoint(self):
        found = False
        if mpi.is_master_node() and os.path.isfile(self.chkpt_h5):
            with HDFArchive(self.chkpt_h5, 'r') as ar:
                found = "dmft" in ar.keys() and "final_iter" in ar["dmft"].keys()
        return mpi.bcast(found)

    def _weiss_inputs(self):
        """Sigma_imp and Pi_imp of the results (damped), on the DLR meshes, for the next Weiss fields."""
        Sigma, Pi = [], []
        for r in self._results:
            names = [bl for bl, _ in r['gf_struct']]
            Sigma.append((BlockGf(name_list=names,
                                  block_list=[gf_dlr_from_ir(s, self.iaft, self.mesh_f) for s in r['Sigma_iw_data']]),
                          [np.asarray(s, dtype=complex) for s in r['Sigma_infty']]))
            pi = r['Pi_iw_dc_data' if self.screen_type == "rpa" else 'Pi_iw_data'][0]
            Pi.append(gf_dlr_from_ir(pi, self.iaft, self.mesh_b))
        self._sigma = list(Sigma)     # the caller replaces Sigma[i] with the solve's
        return Sigma, Pi

    def _damp(self):
        """x <- mixing x + (1 - mixing) x_previous for the impurity terms and the double counting; in
        the first iteration (no previous) the impurity terms are mixed with the double counting."""
        if self._prev is None:
            for r in self._results:
                for imp, dc in _DAMPED_PAIRS:
                    _mix(r[imp], r[dc], self.mixing)
        else:
            for r, p in zip(self._results, self._prev):
                for pair in _DAMPED_PAIRS:
                    for key in pair:
                        _mix(r[key], p[key], self.mixing)
        self._prev = [{k: ([a.copy() for a in v] if isinstance(v, list) else np.copy(v)) for k, v in r.items()
                       if k != 'gf_struct'} for r in self._results]

    def _save(self, problems):
        if mpi.is_master_node():
            with HDFArchive(self.chkpt_h5, 'a') as ar:
                if "dmft" not in ar.keys():
                    ar.create_group("dmft")
                save_impurities(ar["dmft"], impurity_results=self._results, iteration=self.iteration)
                for i, problem in enumerate(problems):
                    ar["dmft"][f"iter{self.iteration}"][f"impurity_{i}"]["problem"] = problem
                ar["dmft"]["final_iter"] = self.iteration
        mpi.barrier()

    def _embed_local(self):
        """The damped impurity terms and their double counting in the local space (embed_impurities)."""
        sigma_w, hf, pi_w = embed_impurities(self.E, self.E2, self._results, self.spin_average)
        for key in ("imp", "dc"):
            self.iaft.check_leakage(sigma_w[key], stats='f', name=f'Sigma_{key}', w_input=True)
            self.iaft.check_leakage_phsym(pi_w[key], stats='b', name=f'Pi_{key}', w_input=True)
        self._embedded = (sigma_w, hf, pi_w)

    def _convergence(self, i, l, Sigma, Pi, U, r):
        """
        The convergence record of impurity i that ``plot_edmft_convergence`` reads,
        ``[U(0), A(0), |G_loc - G_imp|, |dG0|, |dU|, |W_loc - W_imp|, Im Sigma(i w_1)]``, and this
        iteration's Weiss fields (G0, U density-density). G_imp = [G0^-1 - Sigma_imp]^-1,
        W_imp = (V + U)[1 - Pi_imp (V + U)]^-1 (density-density part); dG0, dU are the changes since
        the last embed (-1 in the first). Norms: max over the DLR tau nodes of the Frobenius norm.
        """
        Gloc, V = l['Gloc'], l['V']
        G0, Gimp = Gloc.copy(), Gloc.copy()
        for (bl, g), s0, s in zip(Gloc, self._sigma[i][1], Sigma[1]):
            g0_inv = np.linalg.inv(g.data) + self._sigma[i][0][bl].data + s0
            G0[bl].data[:] = np.linalg.inv(g0_inv)
            Gimp[bl].data[:] = np.linalg.inv(g0_inv - Sigma[0][bl].data - s)
        u_dd = Gf(mesh=U.mesh, target_shape=V.shape[:2])
        u_dd.data[:] = product_basis_to_density_density(U.data)
        pi_pb = density_density_to_product_basis(Pi.data) if self.density_only else Pi.data
        w_dd = u_dd.copy()
        w_dd.data[:] = product_basis_to_density_density(compute_weiss_boson_w(V, U.data, -pi_pb) - l['Wloc'].data)
        diff_g, diff_w = max_tau_norm(Gloc - Gimp), max_tau_norm(w_dd)
        diff_g0, diff_u = (-1.0, -1.0) if self._weiss is None else (
            max_tau_norm(G0 - self._weiss[i][0]), max_tau_norm(u_dd - self._weiss[i][1]))
        k0 = next(k for k, w in enumerate(U.mesh) if w.index == 0)
        U_w0 = hubbard_kanamori_coulomb(V + U.data[k0])[0]
        w1 = np.where(self.iaft.wn_mesh('f') == 1)[0][0]
        sigma_w1 = (sum(np.diag(s[w1]).imag.sum() for s in r['Sigma_iw_data'])
                    / sum(s.shape[1] for s in r['Sigma_iw_data']))
        app_log(1, f"Impurity {i}: U(0) = {U_w0 * Hartree_eV:.4f} eV, |G_loc - G_imp| = {diff_g:.3e}, "
                   f"|dG0| = {diff_g0:.3e}, |dU| = {diff_u:.3e}, |W_loc - W_imp| = {diff_w:.3e}\n")
        return np.array([U_w0, l['A_w0'], diff_g, diff_g0, diff_u, diff_w, sigma_w1]), G0, u_dd
