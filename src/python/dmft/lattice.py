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

CoQuí's GW stages work on the IAFT grid of the GW checkpoint; ``Lattice`` hands the impurity
quantities over on one pair of DLR Matsubara meshes (``mesh_f``, ``mesh_b``) and takes them back
there, converting at that boundary.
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
                              density_density_to_product_basis, compute_weiss_boson_w, eval_pi_rpa,
                              eval_hf_dc, eval_gw_dc_t, solve_gw_dc, embed_impurities,
                              hubbard_kanamori_coulomb, make_hermitian)
from coqui.dmft.triqs_utils import (dlr_meshes, gf_dlr_from_ir, gf_dlr_to_ir, gf_dlr_to_ir_phsym,
                                    blk_arr_to_arr, arr_to_blk_arr)
from coqui.dmft.bath_fit import causal_guard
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

    One cycle of the loop::

        Sigma, Pi = gw.start()
        for it in range(niter):
            for i, (Gloc, Wloc, V) in enumerate(gw.local()):
                ...                                    # impurity i: Weiss fields, solve, Sigma[i], Pi[i]
            Sigma, Pi = gw.embed(Sigma, Pi, U)
            gw.solve()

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
        Where the impurity terms are written each iteration (``dmft/iter{n}/impurity_{i}/results``)
        and read back by ``start``. Default: the GW checkpoint.
    interaction : {"density", "full"}
        What the impurity solve keeps of the interaction, and so the kind of Pi it returns: the
        density-density part (``h_int(kind="density")``, ``D0_iw``; Pi of target ``(n, n)``) or every
        element (Pi of target ``(n, n, n, n)``, product basis; one impurity spanning the correlated
        space in its own order). The starting Pi and the double counting are of the same kind.
        Default ``"density"``.
    screen_type : {"gw_edmft", "gw_edmft_density", "rpa"}
        The lattice polarization: GW's with Pi_imp - Pi_DC embedded (``"gw_edmft"``, its
        density-density part for ``"gw_edmft_density"``), or the RPA one (``"rpa"``: nothing
        embedded in W, and Pi_imp = Pi_DC in the bosonic Weiss field). Default ``"gw_edmft"``.
    div_treatment : str
        The q -> 0 treatment of GW and W_loc. Default ``"gygi"``.
    corr_only : bool
        Embed only the dynamic part of the self-energy correction. Default ``True``.
    mixing : float
        Damping of the impurity terms and their double counting, each iteration:
        x <- mixing x + (1 - mixing) x_previous (the first iteration mixes Sigma_imp, Pi_imp with
        Sigma_DC, Pi_DC). Default 0.3.
    gw_mixing : float, optional
        Damping of the GW iteration. Default: ``mixing``.
    dlr_wmax, dlr_eps : float, optional
        The impurity DLR meshes. Default: the GW checkpoint's IAFT ``wmax``, ``eps``.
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
        self.mesh_f, self.mesh_b = dlr_meshes(self.iaft.beta, self.iaft.wmax if dlr_wmax is None else dlr_wmax,
                                              self.iaft.eps if dlr_eps is None else dlr_eps)
        self.spin_average = self.mf.nspin() == 1
        stage = {"outdir": outdir, "prefix": prefix}
        self._gw_params = dict(stage, restart=True, niter=1, screen_type=screen_type, div_treatment=div_treatment,
                               iter_alg={"alg": "damping", "mixing": mixing if gw_mixing is None else gw_mixing})
        self._wloc_params = dict(stage, screen_type=screen_type, div_treatment=div_treatment, output_in_tau=True)
        self._gloc_params = dict(stage)
        self._embed_params = dict(stage, corr_only=corr_only, iter_alg={"enable": False})
        self.iteration = 0
        self._results = [{'gf_struct': E.imp_block_structure[i]} for i in range(E.n_impurities)]
        self._prev = None        # the results of the previous iteration, for the damping
        self._embedded = None    # (local_sigma_w, local_hf, local_pi_w) of the last embedding
        self._local = None       # (Gloc, Wloc, V) per impurity on the DLR meshes, until the next solve/embed
        self._ir = None          # (G_t blocks, W_t, V, rho, A_w0) per impurity on the IAFT grid
        self._weiss = None       # (G0, U dd) per impurity of the last embed, for the metrics
        self._problem = None     # {Gloc, G0, U, Wloc, V} per impurity of the last embed, saved with the results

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
        impurity, on the DLR meshes: those of the last iteration of ``chkpt_h5`` (a restart),
        else the local GW ones, so that the first cycle starts at GW
        (:math:`\Sigma_{imp} - \Sigma_{DC} = 0`, :math:`\Pi_{imp} - \Pi_{DC} = 0`):

        .. math::
            \Sigma_{imp}(\tau) = -G_{loc}(\tau) W_{loc}(\tau), \quad
            \Sigma^\infty_{imp} = \Sigma_H[\rho_{loc}; V + \mathcal{U}_0(0)] + \Sigma_X[\rho_{loc}; V], \quad
            \Pi_{imp}(\tau) = \Pi_{RPA}[G_{loc}](\tau),

        with :math:`\mathcal{U}_0 = W_{loc}[1 + \Pi_{RPA} W_{loc}]^{-1}`.

        Returns
        -------
        (list of (BlockGf, list of ndarray), list of Gf)
            Sigma = (dynamic, static per block) and Pi (density-density) per impurity.
        """
        if self._has_checkpoint():
            self.iteration = update_impurity_results_from_chkpt(self._results, self.chkpt_h5) + 1
            self._results = [{k: r[k] for k in _RESULT_KEYS if k in r} for r in self._results]
            self._prev = [dict(r) for r in self._results]
            self._embed_lattice(run_dmft_embed=False)
            app_log(1, f"Restart from {self.chkpt_h5}, DMFT iteration {self.iteration - 1}.\n")
            return self._weiss_inputs()

        app_log(1, "Starting from the local GW: Sigma_imp = Sigma_DC[G_loc], Pi_imp = Pi_RPA[G_loc].\n")
        iaft = self.iaft
        self.local()
        for r, (G_t, W_t, V, rho, _) in zip(self._results, self._ir):
            G = blk_arr_to_arr(G_t, r['gf_struct'])
            pi_w = iaft.tau_to_w_phsym(eval_pi_rpa(G, density_only=self.density_only), 'b')
            pi_pb = density_density_to_product_basis(pi_w[:1]) if self.density_only else pi_w[:1]
            u0 = compute_weiss_boson_w(V, iaft.tau_to_w_phsym(W_t, 'b')[:1], pi_pb)[0]
            r['Sigma_infty'] = arr_to_blk_arr(eval_hf_dc(rho, V, u0 + V), r['gf_struct'])
            r['Sigma_iw_data'] = arr_to_blk_arr(iaft.tau_to_w(eval_gw_dc_t(G, W_t), 'f'), r['gf_struct'])
            r['Pi_iw_data'] = r['Pi_iw_dc_data'] = [pi_w]
        return self._weiss_inputs()

    def local(self):
        r"""
        The local quantities of each impurity on the DLR meshes, downfolded from the current lattice:

        .. math::
            G_{loc} = \sum_k P_k G_k P_k^\dagger, \qquad
            W_{loc}(i\nu) - V = \text{the local screened interaction less the bare one, with }
            \Pi_{imp} - \Pi_{DC}\text{ embedded in its polarization (screen\_type)}.

        Downfolded once per lattice state: cached until the next ``embed`` or ``solve``.

        Returns
        -------
        list of (BlockGf, Gf, ndarray)
            ``(Gloc, Wloc, V)`` per impurity: G_loc on ``mesh_f`` in the blocks of the embedding,
            W_loc - V on ``mesh_b`` (target ``(n, n, n, n)``, product basis; guarded: a non-causal one is
            projected, ``bath_fit.causal_guard``), V ``(n, n, n, n)``.
        """
        if self._local is not None:
            return self._local
        iaft = self.iaft
        g_source, g_iter = self._latest_g()
        with HDFArchive(self.coqui_h5, 'r') as ar:
            scf_iter = ar["scf/final_iter"]
            try:
                w_source = ar[f"scf/iter{scf_iter}/greens_func_source"]
                w_iter = ar[f"scf/iter{scf_iter}/greens_func_iteration"]
            except KeyError:
                w_source = ar[f"scf/iter{scf_iter}/input_grp"]
                w_iter = ar[f"scf/iter{scf_iter}/input_iter"]
        self.mpi.barrier()
        # W_loc from the Green's function of the last GW iteration's polarization
        Vloc, Wloc_t = coqui.downfold_coulomb(
            self.thc, dict(self._wloc_params, greens_func_source=w_source, greens_func_iteration=w_iter),
            projector_info=self.proj_info,
            local_polarizabilities=None if self._embedded is None else self._embedded[2])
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

        self._local, self._ir = [], []
        for i, (G_t, W_t, V, r) in enumerate(zip(G_C, W_C, V_C, self._results)):
            print_title_box(f"IMPURITY {i}")
            V = chemistry_to_product_basis(V)
            W_w = iaft.tau_to_w_phsym(chemistry_to_product_basis(W_t), 'b')
            Wloc = gf_dlr_from_ir(W_w, iaft, self.mesh_b)
            Wloc_guarded = causal_guard(Wloc, f"W_loc - V (impurity {i})")
            if Wloc_guarded is not Wloc:     # projected: the double counting uses the projected W_loc too
                Wloc, W_w = Wloc_guarded, gf_dlr_to_ir_phsym(Wloc_guarded, iaft).real.astype(complex)
            G = blk_arr_to_arr(G_t, r['gf_struct'])
            rho = -iaft.tau_interpolate(G, iaft.beta, 'f')[0]
            g_half = -iaft.tau_interpolate(G, iaft.beta / 2, 'f')[0]
            A_w0 = 0.5 * float(np.mean((iaft.beta / np.pi) * np.diag(g_half[0] + g_half[1]).real))
            app_log(1, "Spectral weight proxy at the Fermi level (eV^-1): A(w=0) ~ -beta/pi G_loc(beta/2)")
            for s, name in enumerate(("up", "down")):
                app_log(1, f"  {name}: {(iaft.beta / np.pi) * np.diag(g_half[s]).real / Hartree_eV}")
            app_log(1, f"Local densities: total {np.trace(rho[0] + rho[1]).real:.4f}, "
                       f"up {np.diag(rho[0]).real}, down {np.diag(rho[1]).real}\n")
            names = [bl for bl, _ in r['gf_struct']]
            Gloc = BlockGf(name_list=names,
                           block_list=[gf_dlr_from_ir(iaft.tau_to_w(g, 'f'), iaft, self.mesh_f) for g in G_t])
            self._local.append((Gloc, Wloc, V))
            self._ir.append((G_t, iaft.w_to_tau_phsym(W_w, 'b'), V, rho, A_w0))
        return self._local

    def embed(self, Sigma, Pi, U):
        r"""
        Embed the impurity results into the lattice, with the GW double counting.

        Per impurity, the double counting is GW in the local space with the impurity's interaction,

        .. math::
            \Sigma_{DC}(\tau) = -G_{loc}(\tau) W_{loc}(\tau), \quad
            \Sigma^\infty_{DC} = \Sigma_H[\rho_{loc}; V + U(0)] + \Sigma_X[\rho_{loc}; V], \quad
            \Pi_{DC} = \Pi_{RPA}[G_{loc}];

        Sigma_imp, Pi_imp and the double counting are damped (``mixing``), written to ``chkpt_h5``,
        and :math:`\Sigma_{imp} - \Sigma_{DC}` is embedded in the lattice Green's function
        (``coqui.dmft_embed``), :math:`\Pi_{imp} - \Pi_{DC}` in the next ``solve`` and ``local``.

        Parameters
        ----------
        Sigma : list of (BlockGf, list of ndarray)
            Sigma_imp per impurity (``self_energy``), on ``mesh_f``.
        Pi : list of Gf
            Pi_imp per impurity (``polarization``), on ``mesh_b``: target ``(n, n)`` for
            ``interaction="density"``, ``(n, n, n, n)`` for ``"full"``.
        U : list of Gf
            The retarded interaction of each impurity's solve (``bosonic_weiss``).

        Returns
        -------
        (list of (BlockGf, list of ndarray), list of Gf)
            The damped Sigma_imp and Pi_imp (Pi_DC for ``screen_type = "rpa"``): the next Weiss fields'.
        """
        iaft = self.iaft
        rank = 2 if self.density_only else 4
        for i, (r, (G_t, W_t, V, rho, A_w0)) in enumerate(zip(self._results, self.local_ir())):
            print_title_box(f"IMPURITY {i}")
            if len(Pi[i].target_shape) != rank:
                raise ValueError(f"Lattice.embed: Pi of impurity {i} has target {Pi[i].target_shape}; "
                                 f"interaction {'density' if self.density_only else 'full'} needs rank {rank}")
            r.update(solve_gw_dc(blk_arr_to_arr(G_t, r['gf_struct']), V, W_t, gf_dlr_to_ir_phsym(U[i], iaft),
                                 iaft, density_only=self.density_only, gf_struct=r['gf_struct']))
            r['Sigma_iw_data'] = make_hermitian(gf_dlr_to_ir(Sigma[i][0], iaft))
            r['Sigma_infty'] = [np.asarray(s, dtype=complex) for s in Sigma[i][1]]
            r['Pi_iw_data'] = [gf_dlr_to_ir_phsym(Pi[i], iaft)]
            r['density'] = float(np.trace(rho[0] + rho[1]).real)
            r['convergence'] = self._convergence(i, Sigma[i], Pi[i], U[i], V, A_w0, r)
        self._damp()
        self._save()
        self._embed_lattice(run_dmft_embed=True)
        self.iteration += 1
        self._local = None
        return self._weiss_inputs()

    def solve(self, niter=1):
        r"""
        ``niter`` GW iterations of the lattice with the impurity terms embedded: the GW self-energy
        of :math:`G = [G_0^{-1} - \Sigma_{GW} - (\Sigma_{imp} - \Sigma_{DC})]^{-1}`, screened with
        :math:`P = P_{GW} + \Pi_{imp} - \Pi_{DC}` (``screen_type``), damped by ``gw_mixing``. Between two
        of them the lattice Green's function is rebuilt with the current impurity terms. Default 1.
        """
        local_hf, local_sigma_w, local_pi_w = (None, None, None) if self._embedded is None else (
            self._embedded[1], self._embedded[0], self._embedded[2])
        for k in range(niter):
            g_source, g_iter = self._latest_g()
            coqui.run_gw(dict(self._gw_params, greens_func_source=g_source, greens_func_iteration=g_iter),
                         h_int=self.thc, projector_info=self.proj_info, local_polarizabilities=local_pi_w)
            self.mpi.barrier()
            if niter > 1:
                coqui.dmft_embed(self.mf, self._embed_params, projector_info=self.proj_info,
                                 local_hf_potentials=local_hf, local_sigma_dynamic=local_sigma_w)
                self.mpi.barrier()
        self._local = None

    # ------------------------------------------------------------------ internals

    def local_ir(self):
        """The IAFT-grid counterpart of ``local()``: ``(G_t blocks, W_t, V, rho, A_w0)`` per impurity."""
        self.local()
        return self._ir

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
        self._sigma = Sigma
        return Sigma, Pi

    def _damp(self):
        """x <- mixing x + (1 - mixing) x_previous for the impurity terms and the double counting; in
        the first iteration (no previous) the impurity terms are mixed with the double counting."""
        if self._prev is None:
            app_log(2, "Mixing the impurity results with the double counting (first iteration).\n")
            for r in self._results:
                for imp, dc in _DAMPED_PAIRS:
                    _mix(r[imp], r[dc], self.mixing)
        else:
            app_log(2, "Mixing the impurity results with the previous iteration.\n")
            for r, p in zip(self._results, self._prev):
                for pair in _DAMPED_PAIRS:
                    for key in pair:
                        _mix(r[key], p[key], self.mixing)
        self._prev = [{k: ([a.copy() for a in v] if isinstance(v, list) else np.copy(v)) for k, v in r.items()
                       if k != 'gf_struct'} for r in self._results]

    def _save(self):
        if mpi.is_master_node():
            with HDFArchive(self.chkpt_h5, 'a') as ar:
                if "dmft" not in ar.keys():
                    ar.create_group("dmft")
                save_impurities(ar["dmft"], impurity_results=self._results, iteration=self.iteration)
                for i, problem in enumerate(self._problem or []):
                    ar["dmft"][f"iter{self.iteration}"][f"impurity_{i}"]["problem"] = problem
                ar["dmft"]["final_iter"] = self.iteration
        mpi.barrier()

    def _embed_lattice(self, run_dmft_embed):
        """Embed the (damped) impurity terms in the local space; ``dmft_embed`` them into the lattice."""
        local_sigma_w, local_hf, local_pi_w = embed_impurities(self.E, self.E2, self._results, self.spin_average)
        iaft = self.iaft
        if self._embedded is not None:
            old_sigma_w, old_hf, old_pi_w = self._embedded
            d_hf = np.abs(local_hf["imp"] - local_hf["dc"] - old_hf["imp"] + old_hf["dc"]).max()
            d_sigma = np.abs(iaft.w_to_tau(local_sigma_w["imp"] - local_sigma_w["dc"]
                                           - old_sigma_w["imp"] + old_sigma_w["dc"], stats='f')).max()
            d_pi = np.abs(iaft.w_to_tau_phsym(local_pi_w["imp"] - local_pi_w["dc"]
                                              - old_pi_w["imp"] + old_pi_w["dc"], stats='b')).max()
            app_log(1, f"Change of the embedded impurity terms:\n  |Delta Sigma_t| = {d_sigma}\n"
                       f"  |Delta Sigma_infty| = {d_hf}\n  |Delta Pi_t| = {d_pi}\n")
        self._embedded = (local_sigma_w, local_hf, local_pi_w)
        iaft.check_leakage(local_sigma_w["imp"], stats='f', name='Sigma_imp', w_input=True)
        iaft.check_leakage(local_sigma_w["dc"], stats='f', name='Sigma_dc', w_input=True)
        iaft.check_leakage_phsym(local_pi_w["imp"], stats='b', name='Pi_imp', w_input=True)
        iaft.check_leakage_phsym(local_pi_w["dc"], stats='b', name='Pi_dc', w_input=True)
        if run_dmft_embed:
            coqui.dmft_embed(self.mf, self._embed_params, projector_info=self.proj_info,
                             local_hf_potentials=local_hf, local_sigma_dynamic=local_sigma_w)
            self.mpi.barrier()

    def _convergence(self, i, Sigma, Pi, U, V, A_w0, r):
        """
        The convergence record of impurity i, ``[U(0), A(0), |G_loc - G_imp|, |dG0|, |dU|, |W_loc - W_imp|,
        Im Sigma(i w_1)]`` (``plot_edmft_convergence``): the orbital-averaged static intra-orbital
        interaction, the spectral-weight proxy, the fermionic self-consistency residual with
        G_imp = [G0^-1 - Sigma_imp]^-1, the changes of the Weiss fields since the last embed (-1 in the
        first), the bosonic one with W_imp = (V + U)[1 - Pi_imp (V + U)]^-1 (density-density part), and
        Sigma_imp at the first Matsubara frequency. Norms: max over the DLR tau nodes of the Frobenius
        norm. Also keeps the impurity problem (G_loc, G0, U, W_loc - V, V) that ``_save`` writes.
        """
        Gloc = self._local[i][0]
        G0, Gimp = Gloc.copy(), Gloc.copy()
        for (bl, g), s0, s in zip(Gloc, self._sigma[i][1], Sigma[1]):
            g0_inv = np.linalg.inv(g.data) + self._sigma[i][0][bl].data + s0
            G0[bl].data[:] = np.linalg.inv(g0_inv)
            Gimp[bl].data[:] = np.linalg.inv(g0_inv - Sigma[0][bl].data - s)
        u_dd = Gf(mesh=U.mesh, target_shape=V.shape[:2])
        u_dd.data[:] = product_basis_to_density_density(U.data)
        pi_pb = density_density_to_product_basis(Pi.data) if self.density_only else Pi.data
        w_dd = u_dd.copy()
        w_dd.data[:] = product_basis_to_density_density(compute_weiss_boson_w(V, U.data, -pi_pb)
                                                        - self._local[i][1].data)
        diff_g, diff_w = max_tau_norm(Gloc - Gimp), max_tau_norm(w_dd)
        diff_g0, diff_u = -1.0, -1.0
        if self._weiss is not None:
            diff_g0 = max_tau_norm(G0 - self._weiss[i][0])
            diff_u = max_tau_norm(u_dd - self._weiss[i][1])
        if i == 0:
            self._weiss, self._problem = [], []
        self._weiss.append((G0, u_dd))
        self._problem.append({"Gloc": Gloc, "G0": G0, "U": U, "Wloc": self._local[i][1], "V": V})
        k0 = next(k for k, w in enumerate(U.mesh) if w.index == 0)
        U_w0 = hubbard_kanamori_coulomb(V + U.data[k0])
        Ub = hubbard_kanamori_coulomb(V)
        app_log(1, "Bare / static orbital-averaged interactions (eV)")
        for name, b, u in zip(("intra-orbital", "inter-orbital", "Hund's (pair-hopping)", "Hund's (spin-flip)"), Ub, U_w0):
            app_log(1, f"  {name:22s} = {b * Hartree_eV:.4f}, {u * Hartree_eV:.4f}")
        w1 = np.where(self.iaft.wn_mesh('f') == 1)[0][0]
        sigma_w1 = (sum(np.diag(s[w1]).imag.sum() for s in r['Sigma_iw_data'])
                    / sum(s.shape[1] for s in r['Sigma_iw_data']))
        app_log(1, f"EDMFT self-consistency, impurity {i}:\n  |G_loc - G_imp| = {diff_g}\n"
                   f"  |G0 - G0_prev| = {diff_g0}\n  |U - U_prev| (dd) = {diff_u}\n"
                   f"  |W_loc - W_imp| (dd) = {diff_w}\n")
        return np.array([U_w0[0], A_w0, diff_g, diff_g0, diff_u, diff_w, sigma_w1])
