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
import h5py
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
                                    blk_arr_to_arr, arr_to_blk_arr, ir_filter_matrix)
from coqui.dmft.bath_fit import causal_guard, causal_projection
from coqui.dmft.impurity import max_tau_norm, bosonic_weiss
from coqui.dmft.io import print_title_box, save_impurities, update_impurity_results_from_chkpt

Hartree_eV = 27.211386245988

# largest difference of symmetry partners, of the largest element, that ``site_groups`` averages over in G_loc(i w_0), V
# and W_loc - V; the lattice GW of the La3Ni2O7 dimer holds 2e-2 in G_loc, from k-points with small stars
SITE_SYMMETRY_MAX = 0.05

# what the checkpoint keeps of an impurity per iteration (IAFT arrays): the damped impurity terms,
# their double counting, and the convergence record that plot_edmft_convergence reads
_RESULT_KEYS = ('gf_struct', 'Sigma_infty', 'Sigma_iw_data', 'Pi_iw_data',
                'Sigma_infty_dc', 'Sigma_iw_dc_data', 'Pi_iw_dc_data', 'convergence', 'density')
_SIGMA_PAIRS = (('Sigma_infty', 'Sigma_infty_dc'), ('Sigma_iw_data', 'Sigma_iw_dc_data'))
_PAIRS = _SIGMA_PAIRS + (('Pi_iw_data', 'Pi_iw_dc_data'),)


def _mix(curr, prev, mixing):
    """In place: curr <- mixing curr + (1 - mixing) prev, for arrays or lists of arrays."""
    for c, p in (zip(curr, prev) if isinstance(curr, list) else [(curr, prev)]):
        if c.shape != p.shape:
            raise ValueError(f"lattice::_mix: shape mismatch {c.shape} vs {p.shape}")
        c *= mixing
        c += (1 - mixing) * p


def _site_average(x, group, rank):
    """x[..., a, b] (rank 2) or x[..., a, b, c, d] (rank 4) averaged over ``group``, real orthogonal matrices O:
    the mean over O of x with O applied to each of its last ``rank`` indices."""
    out = np.zeros_like(x)
    for O in group:
        y = x
        for axis in range(-rank, 0):
            y = np.moveaxis(np.tensordot(O, y, axes=(1, axis)), 0, axis)
        out += y
    return out / len(group)


def _damp_polarization(Pi, Pi_prev, U, V, mixing):
    r"""
    Pi_imp damped in the impurity's charge susceptibility: with the solve's :math:`U' = V + U`,
    :math:`\chi = [\Pi U' - 1]^{-1} \Pi` of the solve and of ``Pi_prev``, mixed as
    :math:`\chi \leftarrow m \chi + (1 - m) \chi_{prev}`, and :math:`\Pi = \chi [U' \chi - 1]^{-1}`.
    Pi is the bosonic self-energy, singular where U' chi = 1; a solve whose U is not yet self-consistent
    can measure a chi beyond that pole (LNO Fmmm cycle 0: max eig U' chi 1.12, Pi_imp up to 180 / Ha),
    and a linear mix of Pi keeps the pole while a mix of chi, a causal correlation function, does not.
    The fixed point is the same. Raises when the damped chi still reaches the pole.

    Pi, Pi_prev : Gf on the bosonic DLR mesh, target (n, n) (density-density) or (n, n, n, n)
    U : Gf, target (n, n, n, n), the retarded interaction of the solve; V : ndarray (n, n, n, n)
    """
    n = V.shape[0]
    up = V[None] + U.data
    if len(Pi.target_shape) == 2:
        a = np.arange(n)
        up = up[:, a[:, None], a[:, None], a[None, :], a[None, :]]
    N = n * n if len(Pi.target_shape) == 4 else n
    up = up.reshape(-1, N, N)
    eye = np.eye(N)

    def chi(P):
        p = P.data.reshape(-1, N, N)
        return np.linalg.solve(p @ up - eye, p)

    c = mixing * chi(Pi) + (1 - mixing) * chi(Pi_prev)
    eig = max(np.linalg.eigvals(u @ x).real.max() for u, x in zip(up, c))
    if eig >= 1.0 - 2e-5:
        raise RuntimeError(f"_damp_polarization: the damped chi has max eig(U' chi) = {eig:.6f} >= 1")
    out = Pi.copy()
    out.data[:] = np.linalg.solve(np.swapaxes(up @ c - eye, 1, 2), np.swapaxes(c, 1, 2)).swapaxes(1, 2).reshape(
        out.data.shape)
    app_log(1, f"  Pi_imp damped in chi (mixing {mixing}): max eig(U' chi) {eig:.3f}")
    return out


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
        Damping of the impurity terms: x <- mixing x + (1 - mixing) x_previous (the first iteration mixes Sigma_imp,
        Pi_imp with Sigma_DC, Pi_DC). Pi_DC is not damped (``_local_pi``). Default 0.3.
    gw_mixing : float, optional
        Damping of the GW iteration and of Sigma_DC, which must keep up with the local part of Sigma_GW that it
        cancels: with a lattice damped by 0.1 and Sigma_DC by 0.3 Delta turned non-causal. Default: ``mixing``.
    dlr_wmax, dlr_eps : float, optional
        The impurity DLR meshes. Default: the window the GW run asked for when its iaft ``wmax`` was unset
        (``Mf.wmax``, from the band spectrum; pass the run's iaft ``wmax`` when it was set), not the checkpoint's,
        which an IR basis rounds up to the next decade of beta wmax; and the checkpoint's ``eps``.
    site_groups : list, optional
        Per impurity, its site group as real orthogonal ``(n, n)`` matrices in the impurity's orbitals, or None.
        G_loc, V and W_loc are averaged over it (``_symmetrize``), so that the impurity problem and the double
        counting have the crystal's symmetry. Default: no average.
    """

    def __init__(self, thc, obe, E, *, prefix="coqui", outdir="./", chkpt_h5=None,
                 interaction="density", screen_type="gw_edmft", div_treatment="gygi", corr_only=True,
                 mixing=0.3, gw_mixing=None, dlr_wmax=None, dlr_eps=None, site_groups=None):
        if screen_type not in ("gw_edmft", "gw_edmft_density", "rpa"):
            raise ValueError(f"Lattice: screen_type must be gw_edmft, gw_edmft_density or rpa, got {screen_type!r}")
        if interaction not in ("density", "full"):
            raise ValueError(f"Lattice: interaction must be density or full, got {interaction!r}")
        self.density_only = interaction == "density"
        self.thc, self.mf, self.mpi = thc, thc.mf(), thc.mpi()
        self.E, self.E2 = E, E.merge_embed_block_by_imp.slice_sigma
        self.proj_info = get_proj_info(obe.P)
        self.screen_type, self.mixing = screen_type, mixing
        self.gw_mixing = mixing if gw_mixing is None else gw_mixing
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
                               iter_alg={"alg": "damping", "mixing": self.gw_mixing})
        self._wloc_params = dict(stage, screen_type=screen_type, div_treatment=div_treatment,
                                 bare_div_treatment=bare_div, output_in_tau=True)
        self._gloc_params = dict(stage)
        self._embed_params = dict(stage, corr_only=corr_only, iter_alg={"enable": False})
        self.site_groups = [None] * E.n_impurities if site_groups is None else site_groups
        self.iteration = 0
        self._results = [{'gf_struct': E.imp_block_structure[i]} for i in range(E.n_impurities)]
        self._prev = None      # the damped results of the previous iteration
        self._embedded = None  # (sigma_w, hf) of the last embedding, in the local space
        self._gloc = None      # ((source, iteration), G_loc(tau) per impurity) of the last lattice G downfolded (_local_g)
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

    def start(self, seed=None):
        r"""
        The impurity self-energy and polarization the loop starts from, one ``(Sigma, Pi)`` per
        impurity, on the DLR meshes: those of the last iteration of ``chkpt_h5`` (a restart), else the
        local GW ones, so that the first cycle starts at GW (Sigma_imp - Sigma_DC = 0, Pi_imp - Pi_DC = 0):

        .. math::
            \Sigma_{imp}(\tau) = -G_{loc}(\tau) W_{loc}(\tau), \quad
            \Sigma^\infty_{imp} = \Sigma_H[\rho_{loc}; V + \mathcal{U}_0(0)] + \Sigma_X[\rho_{loc}; V], \quad
            \Pi_{imp} = \Pi_{RPA}[G_{loc}],

        with :math:`\mathcal{U}_0 = W_{loc}[1 + \Pi_{RPA} W_{loc}]^{-1}` (``impurity.bosonic_weiss``, the solver's U).

        ``seed``, the ``chkpt_h5`` of another run on the same meshes (a neighbouring filling, say), starts
        the loop instead from its last impurity terms less their double counting, added to these local GW
        ones and embedded in the lattice; the damping of the first cycle mixes towards them.

        Returns
        -------
        (list of (BlockGf, list of ndarray), list of Gf)
            Sigma = (dynamic, static per block) and Pi per impurity.
        """
        if self._has_checkpoint():
            self.iteration = update_impurity_results_from_chkpt(self._results, self.chkpt_h5) + 1
            self._results = [{k: r[k] for k in _RESULT_KEYS if k in r} for r in self._results]
            self._keep()
            self._embed_local()
            app_log(1, f"Restart from {self.chkpt_h5}, DMFT iteration {self.iteration - 1}.\n")
            return self._weiss_inputs(*self._screening_g())

        app_log(1, "Starting from the local GW: Sigma_imp = Sigma_DC[G_loc], Pi_imp = Pi_RPA[G_loc].\n")
        iaft = self.iaft
        for r, l in zip(self._results, self._locals()):
            G, W_t, V = l['G'], l['W_t'], l['V']
            pi_w = iaft.tau_to_w_phsym(eval_pi_rpa(G, density_only=self.density_only), 'b')
            U = bosonic_weiss(l['Wloc'], V, gf_dlr_from_ir(pi_w, iaft, self.mesh_b))
            u0 = U.data[next(k for k, w in enumerate(U.mesh) if w.index == 0)]
            r['Sigma_infty'] = arr_to_blk_arr(eval_hf_dc(l['rho'], V, u0 + V), r['gf_struct'])
            r['Sigma_iw_data'] = arr_to_blk_arr(iaft.tau_to_w(eval_gw_dc_t(G, W_t), 'f'), r['gf_struct'])
            r['Pi_iw_data'] = r['Pi_iw_dc_data'] = [pi_w]
        if seed is not None:
            self._seed(seed)
        return self._weiss_inputs(*self._screening_g())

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

    def embed(self, Sigma, Pi, U):
        r"""
        Embed the impurity results into the lattice, with the GW double counting.

        Per impurity, the double counting is GW in the local space with the impurity's interaction,

        .. math::
            \Sigma_{DC}(\tau) = -G_{loc}(\tau) W_{loc}(\tau), \quad
            \Sigma^\infty_{DC} = \Sigma_H[\rho_{loc}; V + U(0)] + \Sigma_X[\rho_{loc}; V], \quad
            \Pi_{DC} = \Pi_{RPA}[G_{loc}].

        Sigma_imp, Pi_imp (``mixing``) and Sigma_DC (``gw_mixing``) are damped and written to ``chkpt_h5`` with
        Pi_DC and the impurity problem (G_loc, G0, U, W_loc - V, V); Sigma_imp - Sigma_DC is embedded in the
        lattice Green's function (``coqui.dmft_embed``), Pi_imp - Pi_DC in the next ``solve`` and ``local``, with
        Pi_DC of the G they screen with (``_local_pi``).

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
            # Pi_imp damped here, in chi (_damp_polarization), towards the previous damped one (Pi_DC at first);
            # screen_type "rpa" screens with Pi_DC and keeps the solve's Pi_imp as a record
            if self.screen_type == "rpa":
                r['Pi_iw_data'] = [gf_dlr_to_ir_phsym(Pi[i], iaft)]
            else:
                prev = r['Pi_iw_dc_data'][0] if self._prev is None else self._prev[i]['Pi_iw_data'][0]
                pi = _damp_polarization(Pi[i], gf_dlr_from_ir(prev, iaft, self.mesh_b), U[i], l['V'], self.mixing)
                r['Pi_iw_data'] = [gf_dlr_to_ir_phsym(causal_projection(pi, f"Pi_imp {i} (damped)")[0], iaft)]
            r['density'] = float(np.trace(l['rho'][0] + l['rho'][1]).real)
            r['convergence'], G0, u_dd = self._convergence(i, l, Sigma[i], Pi[i], U[i], r)
            weiss.append((G0, u_dd))
            problems.append({"Gloc": l['Gloc'], "G0": G0, "U": U[i], "Wloc": l['Wloc'], "V": l['V']})
        self._weiss = weiss
        self._damp()
        self._save(problems)
        self._embed_lattice()
        self.iteration += 1
        return self._weiss_inputs(*self._latest_g())

    def solve(self):
        r"""
        One GW iteration of the lattice with the impurity terms embedded: the GW self-energy of
        :math:`G = [G_0^{-1} - \Sigma_{GW} - (\Sigma_{imp} - \Sigma_{DC})]^{-1}`, screened with
        :math:`P = P_{GW} + \Pi_{imp} - \Pi_{DC}` (``screen_type``), damped by ``gw_mixing``.
        The new Sigma_GW passes through the DLR of 10 eps beta wmax (``_filter_sigma``).
        """
        g_source, g_iter = self._latest_g()
        coqui.run_gw(dict(self._gw_params, greens_func_source=g_source, greens_func_iteration=g_iter),
                     h_int=self.thc, projector_info=self.proj_info,
                     local_polarizabilities=self._local_pi(g_source, g_iter))
        self.mpi.barrier()
        self._filter_sigma()
        self._loc = None

    def _filter_sigma(self):
        """
        Sigma_GW of the last GW iteration, through the DLR of 10 eps beta wmax (``ir_filter_matrix``), in the
        checkpoint, before the next embedding builds G from it. The damped GW update amplifies the part of
        Sigma beyond that accuracy, cancelling coefficients at the smallest DLR poles, ~4.5x per cycle on
        Sr2RuO4 at eps 1e-11 whatever the impurity did (7749793, 7767913): G's norm was off by 3e-6 at cycle 5.
        The filter changes Sigma by ~1e-4 of its size and keeps G's norm at ~1e-9. Sigma_imp and Sigma_DC take the
        same filter (``_embed_local``).
        """
        if self.mpi.root():
            P = ir_filter_matrix(self.iaft)
            with h5py.File(self.coqui_h5, 'r+') as f:
                it = int(f['scf/final_iter'][()])
                sigma = f[f'scf/iter{it}/Sigma_tskij']       # (t, s, k, i, j, re/im)
                change = 0.0
                for k in range(sigma.shape[2]):
                    s = sigma[:, :, k]
                    s_f = np.tensordot(P, s, axes=(1, 0))
                    change = max(change, float(np.abs(s_f - s).max()))
                    sigma[:, :, k] = s_f
            app_log(1, f"Sigma_GW (scf/iter{it}) through the DLR of eps {10 * self.iaft.eps * self.iaft.lmbda:.0e}: "
                       f"max |change| {change:.1e} Ha\n")
        self.mpi.barrier()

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
        w_source, w_iter = self._screening_g()
        Vloc, Wloc_t = coqui.downfold_coulomb(
            self.thc, dict(self._wloc_params, greens_func_source=w_source, greens_func_iteration=w_iter),
            projector_info=self.proj_info,
            local_polarizabilities=self._local_pi(w_source, w_iter))
        if self.mpi.root():
            iaft.check_leakage_phsym(Wloc_t, stats='b', name='Wloc in the full MLWF space')

        G_C = self._local_g(*self._latest_g())
        V_C = [v[0] for v in self.E2.extract([Vloc])]
        W_C = [w[0] for w in self.E2.extract([Wloc_t])]

        self._loc = []
        for i, (G, W_t, V, r) in enumerate(zip(G_C, W_C, V_C, self._results)):
            V, W_t = chemistry_to_product_basis(V), chemistry_to_product_basis(W_t)
            if self.site_groups[i] is not None:
                G, V, W_t = self._symmetrize(i, G, V, W_t)
            W_w = iaft.tau_to_w_phsym(W_t, 'b')
            Wloc = gf_dlr_from_ir(W_w, iaft, self.mesh_b)
            guarded = causal_guard(Wloc, f"W_loc - V (impurity {i})")
            if guarded is not Wloc:      # projected: the double counting uses the projected W_loc too
                Wloc, W_w = guarded, gf_dlr_to_ir_phsym(guarded, iaft).real.astype(complex)
            rho = -iaft.tau_interpolate(G, iaft.beta, 'f')[0]
            g_half = -iaft.tau_interpolate(G, iaft.beta / 2, 'f')[0]
            A_w0 = 0.5 * float(np.mean((iaft.beta / np.pi) * np.diag(g_half[0] + g_half[1]).real))
            app_log(1, f"Impurity {i}: local density {np.trace(rho[0] + rho[1]).real:.4f}, "
                       f"A(w=0) ~ {A_w0 / Hartree_eV:.4f} eV^-1\n")
            Gloc = BlockGf(name_list=[bl for bl, _ in r['gf_struct']],
                           block_list=[gf_dlr_from_ir(iaft.tau_to_w(g, 'f'), iaft, self.mesh_f)
                                       for g in arr_to_blk_arr(G, r['gf_struct'])])
            self._loc.append({"Gloc": Gloc, "Wloc": Wloc, "V": V, "G": G,
                              "W_t": iaft.w_to_tau_phsym(W_w, 'b'), "rho": rho, "A_w0": A_w0})
        return self._loc

    def _symmetrize(self, i, G, V, W_t):
        """
        G_loc(tau), V and W_loc(tau) - V of impurity i averaged over its site group. The lattice GW breaks it (at
        k-points the group maps onto themselves) and Sigma_imp does not, so a double counting built from the
        unaveraged ones embeds minus their violation, and U = W_loc [1 + Pi_imp W_loc]^-1 amplifies it: the two Ni of
        the La3Ni2O7 dimer drifted 5% apart in 3 cycles (7773457). The lattice's own violation is logged, with the
        sign of each orbital's density error so that an alternating mode shows, and raises beyond SITE_SYMMETRY_MAX.
        """
        raw = (G, V, W_t)
        out = [_site_average(x, self.site_groups[i], rank) for x, rank in zip(raw, (2, 4, 4))]
        w0 = self.iaft.Twt_ff[np.where(self.iaft.wn_mesh('f') == 1)[0][0]]
        g, g_av = (np.tensordot(w0, x, axes=(0, 0)) for x in (G, out[0]))
        dG = 2 * float(np.abs(g - g_av).max() / np.abs(g).max())
        W_w, W_av = (self.iaft.tau_to_w_phsym(x, 'b') for x in (W_t, out[2]))    # W(tau -> 0) is the plasmon's alone
        dV, dW = (2 * float(np.abs(x - y).max() / np.abs(x).max()) for x, y in ((V, out[1]), (W_w, W_av)))
        dn = -np.einsum('saa->a', self.iaft.tau_interpolate(G - out[0], self.iaft.beta, 'f')[0]).real
        app_log(1, f"Impurity {i} averaged over its site group: partners differ by {dG:.1e} in G_loc(i w_0), "
                   f"{dV:.1e} in V, {dW:.1e} in W_loc - V (of the largest element); orbital densities less their "
                   f"average " + " ".join(f"{x:+.1e}" for x in dn) + "\n")
        if max(dG, dV, dW) > SITE_SYMMETRY_MAX:
            raise RuntimeError(f"Lattice: symmetry partners of impurity {i} differ by {dG:.1e} in G_loc(i w_0), "
                               f"{dV:.1e} in V, {dW:.1e} in W_loc - V (> {SITE_SYMMETRY_MAX} of the largest element): "
                               f"the lattice has lost the crystal's symmetry")
        return out

    def _latest_g(self):
        """The lattice Green's function of the GW checkpoint: the last embedded one, else the last GW one."""
        with HDFArchive(self.coqui_h5, 'r') as ar:
            source = "embed" if "embed" in ar.keys() else "scf"
            iteration = ar[f"{source}/final_iter"]
        self.mpi.barrier()
        return source, iteration

    def _screening_g(self):
        """The lattice Green's function whose P_GW screens W_loc: the input of the last GW iteration."""
        with HDFArchive(self.coqui_h5, 'r') as ar:
            last = f"scf/iter{ar['scf/final_iter']}"
            source, iteration = ar[f"{last}/greens_func_source"], ar[f"{last}/greens_func_iteration"]
        self.mpi.barrier()
        return source, iteration

    def _local_g(self, source, iteration):
        """G_loc(tau), (nt, spin, n, n) per impurity, of one lattice Green's function, not averaged over the site groups;
        kept until another one is asked for or the next embedding."""
        if self._gloc is None or self._gloc[0] != (source, iteration):
            Gloc_t = coqui.downfold_local_gf(
                self.mf, dict(self._gloc_params, greens_func_source=source, greens_func_iteration=iteration),
                projector_info=self.proj_info)
            if self.mpi.root():
                self.iaft.check_leakage(Gloc_t, stats='f', name='Gloc in the full MLWF space')
            Gloc_t = [Gloc_t[:, s] for s in range(Gloc_t.shape[1])]
            if self.mf.nspin() == 1:
                Gloc_t = [Gloc_t[0], Gloc_t[0].copy()]
            self._gloc = ((source, iteration), [blk_arr_to_arr(G, r['gf_struct'])
                                                for G, r in zip(self.E.extract(Gloc_t), self._results)])
        return self._gloc[1]

    def _pi_dc(self, source, iteration):
        """Pi_DC = Pi_RPA[G_loc] per impurity, on the IAFT frequencies, of one lattice Green's function."""
        G_C = [G if group is None else _site_average(G, group, 2)
               for G, group in zip(self._local_g(source, iteration), self.site_groups)]
        return [self.iaft.tau_to_w_phsym(eval_pi_rpa(G, density_only=self.density_only), 'b') for G in G_C]

    def _local_pi(self, source, iteration):
        """
        Pi_imp (damped) and Pi_DC in the local space, for the screening by the P_GW of one lattice Green's function;
        None before the first embedding. Pi_DC is taken from that same Green's function. The one of the last embed is a
        cycle older, and what then remains of P_GW - Pi_DC goes into U^-1 = W_loc^-1 + Pi_imp in full: TBG's f shell at
        nu = 0, where Pi U ~ 11, had an attractive U at the second cycle.
        """
        if self._embedded is None:
            return None
        results = [dict(r, Pi_iw_dc_data=[pi]) for r, pi in zip(self._results, self._pi_dc(source, iteration))]
        pi_w = embed_impurities(self.E, self.E2, results, self.spin_average)[2]
        for key in ("imp", "dc"):
            self.iaft.check_leakage_phsym(pi_w[key], stats='b', name=f'Pi_{key}', w_input=True)
        return pi_w

    def _has_checkpoint(self):
        found = False
        if mpi.is_master_node() and os.path.isfile(self.chkpt_h5):
            with HDFArchive(self.chkpt_h5, 'r') as ar:
                found = "dmft" in ar.keys() and "final_iter" in ar["dmft"].keys()
        return mpi.bcast(found)

    def _weiss_inputs(self, source, iteration):
        """Sigma_imp and Pi_imp of the results (damped), on the DLR meshes, for the next Weiss fields. With
        ``screen_type = "rpa"`` Pi is the Pi_DC of the lattice Green's function that screens the next W_loc."""
        rpa = self.screen_type == "rpa"
        Sigma = []
        for r in self._results:
            names = [bl for bl, _ in r['gf_struct']]
            Sigma.append((BlockGf(name_list=names,
                                  block_list=[gf_dlr_from_ir(s, self.iaft, self.mesh_f) for s in r['Sigma_iw_data']]),
                          [np.asarray(s, dtype=complex) for s in r['Sigma_infty']]))
        Pi = [gf_dlr_from_ir(pi, self.iaft, self.mesh_b) for pi in
              (self._pi_dc(source, iteration) if rpa else [r['Pi_iw_data'][0] for r in self._results])]
        self._sigma = list(Sigma)     # the caller replaces Sigma[i] with the solve's
        return Sigma, Pi

    def _damp(self):
        """x <- mixing x + (1 - mixing) x_previous for Sigma_imp, and with gw_mixing for Sigma_DC; in the first
        iteration (no previous) Sigma_imp is mixed with Sigma_DC. Pi_imp is damped in embed, in chi
        (_damp_polarization), and Pi_DC not at all (_local_pi)."""
        for i, r in enumerate(self._results):
            for imp, dc in _SIGMA_PAIRS:
                if self._prev is None:
                    _mix(r[imp], r[dc], self.mixing)
                else:
                    _mix(r[imp], self._prev[i][imp], self.mixing)
                    _mix(r[dc], self._prev[i][dc], self.gw_mixing)
        self._keep()

    def _keep(self):
        """The damping's previous iteration: a copy of the results."""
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

    def _seed(self, seed):
        """Add the last impurity terms of ``seed`` less their double counting to the local GW start, keep the
        sum as the damping's previous iteration, and embed it in the lattice."""
        src = [{} for _ in self._results]
        it = update_impurity_results_from_chkpt(src, seed)
        mesh = None
        if mpi.is_master_node():
            with HDFArchive(seed, 'r') as ar:
                m = ar[f'dmft/iter{it}/impurity_0/problem/G0'].mesh
                mesh = (m.beta, m.w_max, m.eps)
        mesh = mpi.bcast(mesh)
        if not np.allclose(mesh, (self.mesh_f.beta, self.mesh_f.w_max, self.mesh_f.eps), rtol=1e-12, atol=0):
            raise ValueError(f"Lattice.start: seed {seed} is on the DLR mesh (beta, wmax, eps) {mesh}, this run on "
                             f"{(self.mesh_f.beta, self.mesh_f.w_max, self.mesh_f.eps)}")
        for r, s in zip(self._results, src):
            for imp, dc in _PAIRS:
                if [np.shape(a) for a in r[imp]] != [np.shape(a) for a in s[imp]]:
                    raise ValueError(f"Lattice.start: seed {seed} {imp} has shapes {[np.shape(a) for a in s[imp]]}, "
                                     f"this run {[np.shape(a) for a in r[imp]]}")
                r[dc] = r[imp]       # the local GW start is this lattice's double counting
                r[imp] = [a + x - y for a, x, y in zip(r[dc], s[imp], s[dc])]
        self._keep()
        self._embed_lattice()
        app_log(1, f"Seeded from {seed}, DMFT iteration {it}: its Sigma_imp - Sigma_DC and Pi_imp - Pi_DC are "
                   f"added to the local GW start and embedded.\n")

    def _embed_lattice(self):
        """``_embed_local``, then Sigma_imp - Sigma_DC into the lattice Green's function (``coqui.dmft_embed``)."""
        self._embed_local()
        coqui.dmft_embed(self.mf, self._embed_params, projector_info=self.proj_info,
                         local_hf_potentials=self._embedded[1], local_sigma_dynamic=self._embedded[0])
        self.mpi.barrier()
        self._loc = self._gloc = None

    def _embed_local(self):
        """
        The damped Sigma_imp and Sigma_DC in the local space (embed_impurities). Sigma_imp and
        Sigma_DC pass through the DLR of 10 eps beta wmax, as Sigma_GW does (``_filter_sigma``): the product
        -G_loc(tau) W_loc(tau) holds the same cancelling coefficients, and with Sigma_GW alone filtered nothing
        cancels them in Sigma_GW + Sigma_imp - Sigma_DC. Delta was non-causal at 1e-2 by cycle 3 (Sr2RuO4 7773456).
        """
        sigma_w, hf, _ = embed_impurities(self.E, self.E2, self._results, self.spin_average)
        P = ir_filter_matrix(self.iaft)
        for key in ("imp", "dc"):
            s = self.iaft.w_to_tau(sigma_w[key], 'f')
            s_f = np.tensordot(P, s, axes=(1, 0))
            app_log(1, f"Sigma_{key} through the DLR of eps {10 * self.iaft.eps * self.iaft.lmbda:.0e}: "
                       f"max |change| {np.abs(s_f - s).max():.1e} Ha")
            sigma_w[key] = self.iaft.tau_to_w(s_f, 'f')
            self.iaft.check_leakage(sigma_w[key], stats='f', name=f'Sigma_{key}', w_input=True)
        self._embedded = (sigma_w, hf)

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
