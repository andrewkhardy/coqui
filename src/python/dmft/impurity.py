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
The impurity side of GW+EDMFT: what ModEST and the solvers' ``solve_generic`` do not provide.

Every function works on TRIQS containers on the impurity DLR meshes (``Lattice.mesh_f``,
``Lattice.mesh_b``): G_loc, Sigma and Delta are ``BlockGf`` on the fermionic mesh with the block
structure of the embedding, and the interactions are product-basis tensors
``A[a, b, c, d] <-> c^dag_b c^dag_c c_d c_a`` on the orbitals of the impurity (the order of the
``up`` blocks), as ``Gf`` of target ``(n, n, n, n)`` on the bosonic mesh. Pi is density-density, ``Gf`` of
target ``(n, n)``, of the orbital charges ``N_a = n_a,up + n_a,dn``.
"""
import numpy as np
from triqs.gfs import Gf, BlockGf, Block2Gf, make_gf_dlr, make_gf_dlr_imtime
import triqs_modest as M

from coqui import app_log
from coqui.dmft.weiss import (compute_weiss_boson_w, density_density_to_product_basis,
                              dynamic_4idx_u_to_dd_basis, eval_hf_dc)
from coqui.dmft.triqs_utils import _outside_density_density, arr_to_blk_arr, blk_arr_to_arr
from coqui.dmft.bath_fit import causal_projection

# G_loc's and G0's DLR zeroth moments must be the identity to this accuracy: the DLR (dlr_wmax, dlr_eps)
# represents G0, so its first moment, the impurity levels, is exact
M0_TOL = 1e-6


def gf_struct_of(G):
    """``[(block, size), ...]`` of a ``BlockGf``."""
    return [(bl, g.target_shape[0]) for bl, g in G]


def hybridization(Gloc, Sigma):
    r"""
    The fermionic Weiss field of the impurity, as levels and hybridization.

    .. math::
        \mathcal{G}_0^{-1}(i\omega) = G_{loc}^{-1}(i\omega) + \Sigma_{imp}(i\omega), \qquad
        E_{imp} = \lim_{\omega\to\infty} \omega^2 [\mathcal{G}_0(i\omega) - 1/i\omega], \qquad
        \Delta(i\omega) = i\omega - E_{imp} - \mathcal{G}_0^{-1}(i\omega).

    E_imp is G0's exact first moment, read off its DLR coefficients g_l:
    G0(iw) = sum_l g_l / (iw - w_l), so m0 = sum_l g_l (checked to be 1) and m1 = sum_l w_l g_l,
    hermitized. Delta then decays as 1/iw. Delta is ``triqs_modest.hybridization``.

    The lattice G_loc keeps m0 = 1 only to ~eps beta wmax (checked to M0_TOL first), so it is scaled to m0 = 1
    exactly: otherwise Delta takes a term (1 - m0) i w that no DLR holds (LNO Fmmm 2.3e-8: Delta's coefficients
    cancelled 5600-fold, Delta(0+) 6 meV off).

    Parameters
    ----------
    Gloc : BlockGf on the fermionic DLR mesh
    Sigma : (BlockGf, list of ndarray)
        Sigma_imp = (dynamic part, static part per block), as ``Lattice.start`` and
        ``Lattice.embed`` return it.

    Returns
    -------
    (BlockGf, list of ndarray)
        Delta and E_imp, the ``Delta_iw`` and ``h_loc0`` of ``solve_generic``.
    """
    Sigma_dynamic, Sigma_static = Sigma
    Gloc, Eimp = Gloc.copy(), []
    for (bl, g), s in zip(Gloc, Sigma_static):
        m0 = _zeroth_moment(make_gf_dlr(g), f"G_loc[{bl}]", "the GW checkpoint holds G's norm to ~eps beta wmax: "
                                                                 "lower its eps (step 5)")
        e, v = np.linalg.eigh(0.5 * (m0 + m0.conj().T))
        r = (v * e ** -0.5) @ v.conj().T
        g.data[:] = r @ g.data @ r
        g0 = g.copy()
        g0.data[:] = np.linalg.inv(np.linalg.inv(g.data) + Sigma_dynamic[bl].data + s)
        coef = make_gf_dlr(g0)
        _zeroth_moment(coef, f"G0[{bl}]", "the DLR mesh does not represent G0: raise dlr_wmax or lower dlr_eps")
        w_l = np.array([w.value for w in coef.mesh]) / g.mesh.beta
        m1 = np.einsum("l,lab->ab", w_l, coef.data)
        Eimp.append(0.5 * (m1 + m1.conj().T))
    return M.hybridization(Eimp, Gloc, Sigma_dynamic, list(Sigma_static)), Eimp


def _zeroth_moment(coef, name, fix):
    """The DLR zeroth moment of ``coef``, a fermion G's DLR coefficients, checked to be the identity to M0_TOL."""
    m0 = coef.data.sum(axis=0)
    if np.abs(m0 - np.eye(len(m0))).max() > M0_TOL:
        raise RuntimeError(f"hybridization: {name}'s DLR zeroth moment is {np.abs(m0 - np.eye(len(m0))).max():.1e} "
                           f"from the identity (> {M0_TOL:.0e}): {fix}")
    return m0


def bosonic_weiss(Wloc, V, Pi):
    r"""
    The retarded part of the bosonic Weiss field.

    .. math::
        \mathcal{U}^{-1}(i\nu) = W_{loc}^{-1}(i\nu) + \Pi_{imp}(i\nu)
        \;\Leftrightarrow\; \mathcal{U} = W_{loc} [1 + \Pi_{imp} W_{loc}]^{-1},
        \qquad U(i\nu) = \mathcal{U}(i\nu) - V,

    with W_loc = V + ``Wloc``, as (n^2, n^2) matrices in the product basis at each bosonic DLR node
    (a density-density Pi_imp is put in the product basis first), so that W_imp = W_loc. The local unscreening
    of a causal W_loc can be non-causal in a metal (Sr2RuO4 t2g: 3.5e-2 in the charge channel): U is then
    projected onto causal form and the projection logged (``bath_fit.causal_projection``).

    Parameters
    ----------
    Wloc : Gf, target (n, n, n, n), bosonic DLR mesh
        W_loc - V, as ``Lattice.local`` returns it.
    V : ndarray (n, n, n, n)
        The bare local interaction (product basis).
    Pi : Gf, target (n, n) or (n, n, n, n), bosonic DLR mesh
        Pi_imp, density-density or in the product basis.

    Returns
    -------
    Gf, target (n, n, n, n), on Wloc's mesh
        U(i nu) = Weiss field - V: the retarded interaction of the impurity (``D0_iw``).
    """
    U = Wloc.copy()
    pi_pb = density_density_to_product_basis(Pi.data) if len(Pi.target_shape) == 2 else Pi.data
    U.data[:] = compute_weiss_boson_w(V, Wloc.data, pi_pb)
    return causal_projection(U, "U")[0]


def D0_iw(U, Gloc, screen_j=False):
    r"""
    The retarded density-density interaction of the impurity as the solvers take it,
    :math:`\frac{1}{2}\sum \int\!\!\int D^{\sigma\sigma'}_{ab}(\tau-\tau') n_{a\sigma}(\tau) n_{b\sigma'}(\tau')`
    with :math:`D^{\sigma\bar\sigma}_{ab} = U_{aabb}` and the same-spin part equal to it, or
    :math:`U_{aabb} - U_{abba}` off the diagonal with ``screen_j``.

    Parameters
    ----------
    U : Gf, target (n, n, n, n), bosonic DLR mesh
        The retarded interaction from ``bosonic_weiss``.
    Gloc : BlockGf
        Its blocks index the result.
    screen_j : bool
        Keep the retarded exchange in the same-spin channel. Default ``False``.

    Returns
    -------
    Block2Gf on U's mesh, indexed by pairs of Gloc's blocks (real values)
    """
    app_log(2, f"D0_iw: dropped U outside density-density: "
               f"{_outside_density_density(U.data, keep_exchange=screen_j):.2e} Ha")
    D = dynamic_4idx_u_to_dd_basis(U.data, nspin=2, screen_j=screen_j).real
    gf_struct = gf_struct_of(Gloc)
    spin = [0 if bl.startswith("up") else 1 for bl, _ in gf_struct]
    start, offset = [], [0, 0]
    for (bl, size), s in zip(gf_struct, spin):
        start.append(offset[s])
        offset[s] += size
    blocks = []
    for (bl1, d1), s1, o1 in zip(gf_struct, spin, start):
        row = []
        for (bl2, d2), s2, o2 in zip(gf_struct, spin, start):
            g = Gf(mesh=U.mesh, target_shape=(d1, d2))
            g.data[:] = D[:, s1, s2, o1:o1 + d1, o2:o2 + d2]
            row.append(g)
        blocks.append(row)
    names = [bl for bl, _ in gf_struct]
    return Block2Gf(names, names, blocks)


def self_energy(res):
    """The impurity self-energy of a ``solve_generic`` result, split as (``Sigma_dynamic``, ``Sigma_HartreeFock``):
    the dynamic part, each block projected onto causal form (``bath_fit.causal_projection``), and
    Sigma(i w -> infty), on the fermionic DLR mesh."""
    Sigma = res.Sigma_dynamic.copy()
    for bl, g in Sigma:
        g.data[:] = causal_projection(g, f"Sigma_imp {bl}")[0].data
    return Sigma, [np.asarray(s, dtype=complex) for s in res.Sigma_HartreeFock]


def polarization(res, U, V):
    r"""
    The impurity polarization of a ``solve_generic`` result, ``Pi_iw``: density-density, on U's mesh,
    :math:`\Pi = \chi [U'\chi - 1]^{-1}` of the orbital charges (``triqs.solver_utils.polarization``), as the
    solve measured it. A solve whose U is not yet self-consistent can measure chi beyond the pole U' chi = 1, so
    this Pi may be non-causal; ``Lattice.embed`` damps it in chi, checks the pole and projects the damped one.

    Parameters
    ----------
    res : SolverResults
    U : Gf, target (n, n, n, n), bosonic DLR mesh
        The retarded interaction of the solve (``bosonic_weiss``).
    V : ndarray (n, n, n, n)

    Returns
    -------
    Gf, target (n, n), on U's mesh
    """
    return res.Pi_iw


def _total_density(S):
    """The impurity density of a ``solve_density``: CT-HYB's ``orbital_occupations`` (matrices per
    block), CT-SEG's ``results.densities`` (vectors per block)."""
    if hasattr(S, "orbital_occupations"):
        return float(sum(np.trace(o).real for o in S.orbital_occupations.values()))
    return float(sum(np.sum(d) for d in S.results.densities.values()))


def static_shift(Gloc, Sigma, V, U):
    r"""
    Where ``match_density`` starts: the mean over the impurity's spin-orbitals of
    :math:`\Sigma_{HF}[\rho_{loc}; V, V + \mathcal{U}(0)] - \Sigma^\infty`, the static self-energy the solve
    will produce at its interaction less the (damped) one ``hybridization`` takes out of E_imp.

    The mixing lags Sigma^infty behind a U that moves, and mu_imp mostly absorbs that lag: Sr2RuO4 cycles 1-6
    (rusty 7754497) needed 1.11 ... 2.79 eV, and this predicted each within 0.11 eV; the last cycle's mu missed
    by up to 1.7 eV. At self-consistency it is zero.

    Gloc : BlockGf; Sigma : (BlockGf, list of ndarray), as ``hybridization``; V : ndarray (n, n, n, n);
    U : Gf on the bosonic DLR mesh, target (n, n, n, n), the retarded part (``bosonic_weiss``). Returns Ha.
    """
    gf_struct = gf_struct_of(Gloc)
    rho = make_gf_dlr(Gloc).density()
    rho = blk_arr_to_arr([rho[bl] for bl, _ in gf_struct], gf_struct)
    u0 = U.data[[p.index for p in U.mesh].index(0)]
    hf = arr_to_blk_arr(eval_hf_dc(rho, V, V + u0), gf_struct)
    gap = sum(np.trace(h - s).real for h, s in zip(hf, Sigma[1]))
    return gap / sum(n for _, n in gf_struct)


def match_density(solve_density, Delta, Eimp, h_int, D0, Gloc, tolerance=0.1, mu0=0.0, dn_dmu=None,
                  **solver_params):
    r"""
    The impurity chemical potential whose impurity density matches
    :math:`N_{loc} = \mathrm{Tr}\, G_{loc}(\tau = \beta^-)`.

    N(mu) is one density-only solve (``solve_density`` of the solver with ``solver_params``, silent)
    at the levels :math:`E_{imp} - \mu`, increasing in mu. The search starts at ``mu0``, grows a
    bracket geometrically, its first step :math:`1.5\,|N(\mu_0) - N_{loc}| / (dN/d\mu)`, with ``dn_dmu``
    (the previous search's) or else G_loc's own at fixed Delta and Sigma, at most 0.1 Ha, then closes it by
    regula falsi with the Illinois correction, which keeps the bracket when QMC noise bends N(mu); at most 12
    solves. Once a solve is within ``tolerance``, mu takes the step to N_loc along dN/dmu without another solve,
    the slope being this search's over a change of N of at least 2 ``tolerance``, else ``dn_dmu``; with neither (a
    first solve that matches in the first search) further solves measure it. Pass the previous search's ``dn_dmu``
    back in: the first solve then usually matches, and otherwise its step brackets.

    Parameters
    ----------
    solve_density : callable
        ``solve_density`` of ``triqs_cthyb.solve_generic`` or ``triqs_ctseg.solve_generic``.
    Delta, Eimp, h_int, D0 :
        The impurity problem, as for ``solve_generic``.
    Gloc : BlockGf
        Its density is the target.
    tolerance : float
        Electrons, of the last solve; the step along dN/dmu then removes what is left of it. Default 0.1.
    mu0 : float
        Where the search starts (Ha), ``static_shift``. Default 0: at self-consistency the levels need no shift.
    dn_dmu : float, optional
        dN/dmu of the previous search.
    **solver_params
        The parameters of the density solves (typically the production ones at fewer ``n_cycles``).

    Returns
    -------
    (list of ndarray, float, float)
        The levels :math:`E_{imp} - \mu`, mu, and dN/dmu, the slope of the last step.
    """
    target = sum(np.trace(r).real for r in make_gf_dlr(Gloc).density().values())
    params = dict(solver_params, verbosity=0)

    def levels(mu):
        return [e - mu * np.eye(len(e)) for e in Eimp]

    solves = []         # (mu, N - N_loc)

    def f(mu):
        if len(solves) == 12:
            raise RuntimeError(f"match_density: no mu within {tolerance} electrons of {target:.4f} in 12 solves "
                               f"(last mu {solves[-1][0]:+.6f} Ha)")
        r = _total_density(solve_density(Delta, levels(mu), h_int, D0, **params).Solver) - target
        solves.append((mu, r))
        app_log(1, f"  mu_imp search {len(solves)}: mu {mu:+.6f} Ha, N {r + target:.4f}, target {target:.4f}")
        return r

    def slope_at(b, fb):
        """dN/dmu from the solve nearest b whose N differs by 2 tolerance or more, a change noise does not make; else dn_dmu."""
        far = [(abs(m - b), (r - fb) / (m - b)) for m, r in solves if abs(r - fb) >= 2 * tolerance]
        return min(((d, x) for d, x in far if x > 0), default=(0.0, dn_dmu))[1]

    a, fa = b, fb = mu0, f(mu0)
    direction = -np.sign(fa) or 1.0
    step = 1.5 * abs(fa) / dn_dmu if dn_dmu else min(0.1, 1.5 * max(abs(fa), 2 * tolerance) / _bubble_slope(Gloc))
    while abs(fb) >= tolerance and np.sign(fb) == np.sign(fa):
        a, fa = b, fb
        b, fb = a + direction * step, f(a + direction * step)
        step *= 2
    while abs(fb) >= tolerance:
        c_ = (a * fb - b * fa) / (fb - fa)
        fc = f(c_)
        if np.sign(fc) == np.sign(fb):
            fa /= 2
        else:
            a, fa = b, fb
        b, fb = c_, fc
    slope = slope_at(b, fb)
    while slope is None:         # the first solve matched and no search has measured the slope yet
        f(b + direction * step)
        step *= 4
        slope = slope_at(b, fb)
    mu = b - fb / slope
    return levels(mu), mu, slope


def _bubble_slope(G):
    """dN/dmu of G at fixed Delta and Sigma, -T sum_n Tr G(i w_n)^2."""
    g2 = G.copy()
    for _, g in g2:
        g.data[:] = -g.data @ g.data
    return sum(np.trace(r).real for r in make_gf_dlr(g2).density().values())


def max_tau_norm(A):
    """max over the DLR imaginary-time nodes of the Frobenius norm of A(tau), A a Gf or BlockGf on a
    DLR Matsubara mesh: the convergence metric of the loop."""
    blocks = [g for _, g in A] if isinstance(A, BlockGf) else [A]
    out = 0.0
    for g in blocks:
        t = make_gf_dlr_imtime(make_gf_dlr(g)).data
        out = max(out, float(np.linalg.norm(t.reshape(len(t), -1), axis=1).max()))
    return out
