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
``up`` blocks), as ``Gf`` of target ``(n, n, n, n)`` on the bosonic mesh. Pi and chi are
density-density, ``Gf`` of target ``(n, n)``, summed over spin (``N_a = n_a,up + n_a,dn``).
"""
import numpy as np
from triqs.gfs import Gf, BlockGf, Block2Gf, make_gf_dlr, make_gf_dlr_imtime
from triqs.operators import c, c_dag, n
import triqs_modest as M

from coqui import app_log
from coqui.dmft.weiss import (compute_weiss_boson_w, density_density_to_product_basis,
                              dynamic_4idx_u_to_dd_basis)
from coqui.dmft.triqs_utils import get_c_to_solver_mapping, h_int_operator, _outside_density_density
from coqui.dmft.bath_fit import causal_guard

# G0's DLR zeroth moment must be the identity to this accuracy: the DLR (dlr_wmax, dlr_eps)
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
    Eimp = []
    for (bl, g), s in zip(Gloc, Sigma_static):
        g0 = g.copy()
        g0.data[:] = np.linalg.inv(np.linalg.inv(g.data) + Sigma_dynamic[bl].data + s)
        coef = make_gf_dlr(g0)
        m0 = coef.data.sum(axis=0)
        if np.abs(m0 - np.eye(len(m0))).max() > M0_TOL:
            raise RuntimeError(f"hybridization: G0[{bl}]'s DLR zeroth moment is {np.abs(m0 - np.eye(len(m0))).max():.1e} "
                               f"from the identity (> {M0_TOL:.0e}): the DLR mesh does not represent G0; "
                               f"raise dlr_wmax or lower dlr_eps")
        w_l = np.array([w.value for w in coef.mesh]) / g.mesh.beta
        m1 = np.einsum("l,lab->ab", w_l, coef.data)
        Eimp.append(0.5 * (m1 + m1.conj().T))
    return M.hybridization(Eimp, Gloc, Sigma_dynamic, list(Sigma_static)), Eimp


def bosonic_weiss(Wloc, V, Pi):
    r"""
    The retarded part of the bosonic Weiss field.

    .. math::
        \mathcal{U}^{-1}(i\nu) = W_{loc}^{-1}(i\nu) + \Pi_{imp}(i\nu)
        \;\Leftrightarrow\; \mathcal{U} = W_{loc} [1 + \Pi_{imp} W_{loc}]^{-1},
        \qquad U(i\nu) = \mathcal{U}(i\nu) - V,

    with W_loc = V + ``Wloc``, as (n^2, n^2) matrices in the product basis at each bosonic DLR node
    (a density-density Pi_imp is put in the product basis first). Guarded: a non-causal U is projected (``bath_fit.causal_guard``).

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
    return causal_guard(U, "U = bosonic Weiss field - V")


def h_int(V, Gloc, kind="density"):
    r"""
    The static interaction of the impurity,
    :math:`H_{int} = \frac{1}{2}\sum V_{abcd}\, c^\dagger_b c^\dagger_c c_d c_a` (spin summed),
    in the blocks of Gloc.

    Parameters
    ----------
    V : ndarray (n, n, n, n), product basis
    Gloc : BlockGf
        Its blocks name the operators.
    kind : {"density", "kanamori", "full"}
        Density-density (with exchange: ``V[a, a, b, b]``, ``V[a, b, b, a]``), Kanamori, or the
        full tensor. Default ``"density"``. For ``"density"`` the largest element left out is logged.

    Returns
    -------
    triqs.operators.Operator
    """
    if kind == "density":
        app_log(2, f"h_int: dropped V outside density-density + exchange: "
                   f"{_outside_density_density(V, keep_exchange=True):.2e} Ha")
    return h_int_operator(V, gf_struct_of(Gloc), kind=kind)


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


def densities(Gloc):
    r"""The spin-summed orbital densities :math:`N_a = n_{a\uparrow} + n_{a\downarrow}` (the ``chi_ops``
    whose correlator gives Pi), in the orbital order of the product basis."""
    c2s = get_c_to_solver_mapping(gf_struct_of(Gloc))
    norb = sum(1 for spin, _ in c2s if spin == "up")
    return [n(*c2s[("up", a)]) + n(*c2s[("down", a)]) for a in range(norb)]


def _node(mesh, index):
    """Position of the Matsubara index ``index`` in a DLR mesh."""
    return next(k for k, w in enumerate(mesh) if w.index == index)


def _sigma_infty(rho, h_int, D0):
    r"""
    The static impurity self-energy per block: Hartree-Fock of the solved h_int with the block
    density matrices, plus the Hartree term of the retarded interaction at nu = 0,
    :math:`\Sigma^{\infty}_{aa} \mathrel{+}= \sum_b D_{ab}(\nu = 0) \langle n_b \rangle` (its diagonal kept, as CT-SEG's and
    CT-HYB's analytic Hartree-Fock).

    ``rho`` is ``{block: rho[a, a'] = <c^dag_a' c_a>}``.
    """
    names = list(rho)
    sig = {bl: np.zeros(r.shape, dtype=complex) for bl, r in rho.items()}

    def ev(x, y):                                      # <c^dag_x c_y>
        return rho[x[0]][y[1], x[1]] if x[0] == y[0] else 0.0

    def add(x, y, value):                              # coefficient of c^dag_x c_y
        if x[0] == y[0]:
            sig[x[0]][x[1], y[1]] += value

    for monomial, coef in h_int:
        if len(monomial) != 4 or [dag for dag, _ in monomial] != [True, True, False, False]:
            raise ValueError(f"impurity::_sigma_infty: h_int term {monomial} is not of the form c+ c+ c c")
        i, j, k, l = [(bl, int(a)) for _, (bl, a) in monomial]
        add(i, l, coef * ev(j, k))
        add(j, k, coef * ev(i, l))
        add(i, k, -coef * ev(j, l))
        add(j, l, -coef * ev(i, k))
    if D0 is not None:
        k0 = _node(D0[names[0], names[0]].mesh, 0)
        for b1 in names:
            hartree = sum(D0[b1, b2].data[k0].real @ np.diag(rho[b2]).real for b2 in names)
            sig[b1][np.diag_indices(len(hartree))] += hartree
    return [sig[bl] for bl in names]


def self_energy(res, h_int, D0):
    r"""
    The impurity self-energy of a solve, split as Sigma = Sigma_dynamic + Sigma_static.

    CT-SEG and CT-INT return the split (``Sigma_dynamic``, ``Sigma_HartreeFock``). CT-HYB in DLR
    mode returns :math:`\Sigma = F G^{-1}` on the DLR nodes, its 1/iw moment of F held at the exact
    :math:`\Sigma(i\omega\to\infty)`; that limit, :math:`\Sigma_\infty` = Hartree-Fock of h_int + Hartree of
    D0(nu = 0) on the measured density matrix, is subtracted here.

    Parameters
    ----------
    res : triqs.solver_utils.SolverResults
        The result of ``solve_generic`` (CT-HYB: ``dlr=True, measure_F_tau=True,
        measure_density_matrix=True``).
    h_int : Operator
        The static interaction of the solve.
    D0 : Block2Gf or None
        The retarded interaction of the solve.

    Returns
    -------
    (BlockGf, list of ndarray)
    """
    if res.Sigma_HartreeFock is not None:
        return res.Sigma_dynamic, [np.asarray(s, dtype=complex) for s in res.Sigma_HartreeFock]
    S = res.Solver
    rho = {bl: np.array([[S.expectation(c_dag(bl, b) * c(bl, a)) for b in range(size)] for a in range(size)])
           for bl, size in S.gf_struct}
    Sigma_static = _sigma_infty(rho, h_int, D0)
    Sigma_dynamic = S.Sigma_iw.copy()
    for (bl, g), s in zip(Sigma_dynamic, Sigma_static):
        g.data[:] -= s
    return Sigma_dynamic, Sigma_static


def polarization(res, U, V):
    r"""
    The impurity polarization from the measured density correlator.

    .. math::
        \chi_{ab}(i\nu) = \int_0^\beta e^{i\nu\tau} \langle N_a(\tau) N_b(0)\rangle
                          - \beta \langle N_a\rangle\langle N_b\rangle \delta_{\nu 0},
        \qquad
        \Pi_{imp}(i\nu) = \chi(i\nu)\,[U'(i\nu)\chi(i\nu) - 1]^{-1},

    with :math:`U'_{ab} = (V + U)_{aabb}`, the opposite-spin density-density interaction
    (W_imp = U' - U' chi U'). CT-SEG returns this Pi itself (``Pi_iw``); for CT-HYB, chi is the
    ``chiAB_dlr`` of ``chi_ops=densities(Gloc)``, evaluated at U's nodes, symmetrized and real.
    Guarded (``bath_fit.causal_guard``): Pi must be causal and max eig(U' chi) < 1 at every node,
    else it is projected.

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
    nb = V.shape[0]
    a = np.arange(nb)

    def u_prime(k):
        return (V + U.data[k])[a[:, None], a[:, None], a[None, :], a[None, :]].real

    def u_chi_excess(P):
        """max eig(U' chi) - 1 + tol over the nodes, chi = (Pi U' - 1)^-1 Pi recovered from Pi (> 0: the
        Dyson equation of Pi crossed a pole)."""
        eig = max(np.linalg.eigvals(u_prime(k) @ np.linalg.solve(P.data[k] @ u_prime(k) - np.eye(nb), P.data[k])).real.max()
                  for k in range(len(P.data)))
        return max(0.0, eig - 1.0 + 2e-5)

    if res.Pi_iw is not None:
        return causal_guard(res.Pi_iw, "Pi_imp", u_chi_excess)
    S = res.Solver
    occ = np.array([S.expectation(op) for op in densities(S.G_iw)]).real
    Pi = Gf(mesh=U.mesh, target_shape=(nb, nb))
    k0 = _node(U.mesh, 0)
    beta = U.mesh.beta
    for k, w in enumerate(U.mesh):
        chi = np.asarray(S.chiAB_dlr(w.value))
        if k == k0:
            chi = chi - beta * np.outer(occ, occ)
        chi = 0.5 * (chi + chi.T).real
        X = u_prime(k) @ chi - np.eye(nb)
        cond = np.linalg.cond(X)
        if cond > 20:
            app_log(1, f"WARNING: Large condition number for [U(w) * Chi(w) - I] = {cond} at n = {w.index}.")
        Pi.data[k] = chi @ np.linalg.pinv(X)
    return causal_guard(Pi, "Pi_imp", u_chi_excess)


def _total_density(S):
    """The impurity density of a ``solve_density``: CT-HYB's ``orbital_occupations`` (matrices per
    block), CT-SEG's ``results.densities`` (vectors per block)."""
    if hasattr(S, "orbital_occupations"):
        return float(sum(np.trace(o).real for o in S.orbital_occupations.values()))
    return float(sum(np.sum(d) for d in S.results.densities.values()))


def match_density(solve_density, Delta, Eimp, h_int, D0, Gloc, tolerance=0.1, mu0=0.0, dn_dmu=None,
                  **solver_params):
    r"""
    The impurity chemical potential whose impurity density matches
    :math:`N_{loc} = \mathrm{Tr}\, G_{loc}(\tau = \beta^-)` within ``tolerance``.

    N(mu) is one density-only solve (``solve_density`` of the solver with ``solver_params``, silent)
    at the levels :math:`E_{imp} - \mu`, increasing in mu. The search starts at ``mu0``, grows a
    bracket geometrically, its first step :math:`1.5\,|N(\mu_0) - N_{loc}| / (dN/d\mu)` when ``dn_dmu``
    is known (the previous search's), else 0.1 Ha, then closes it by regula falsi with the Illinois
    correction, which keeps the bracket when QMC noise bends N(mu); at most 12 solves. Pass the
    previous cycle's ``mu`` and ``dn_dmu`` back in: the first step then brackets, and the search usually
    closes in three solves.

    Parameters
    ----------
    solve_density : callable
        ``solve_density`` of ``triqs_cthyb.solve_generic`` or ``triqs_ctseg.solve_generic``.
    Delta, Eimp, h_int, D0 :
        The impurity problem, as for ``solve_generic``.
    Gloc : BlockGf
        Its density is the target.
    tolerance : float
        Electrons. Default 0.1.
    mu0 : float
        Where the search starts (Ha). Default 0: at self-consistency the impurity levels need no shift.
    dn_dmu : float, optional
        dN/dmu of the previous search.
    **solver_params
        The parameters of the density solves (typically the production ones at fewer ``n_cycles``).

    Returns
    -------
    (list of ndarray, float, float)
        The levels :math:`E_{imp} - \mu`, mu, and dN/dmu (the last secant slope; ``dn_dmu`` if the
        first solve already matched).
    """
    target = sum(np.trace(r).real for r in make_gf_dlr(Gloc).density().values())
    params = dict(solver_params, verbosity=0)

    def levels(mu):
        return [e - mu * np.eye(len(e)) for e in Eimp]

    n_solves = [0]

    def f(mu):
        n_solves[0] += 1
        if n_solves[0] > 12:
            raise RuntimeError(f"match_density: no mu within {tolerance} electrons of {target:.4f} in 12 solves "
                               f"(last mu {mu:+.6f} Ha)")
        r = _total_density(solve_density(Delta, levels(mu), h_int, D0, **params).Solver) - target
        app_log(1, f"  mu_imp search {n_solves[0]}: mu {mu:+.6f} Ha, N {r + target:.4f}, target {target:.4f}")
        return r

    a, fa = mu0, f(mu0)
    if abs(fa) < tolerance:
        return levels(a), a, dn_dmu
    direction = -np.sign(fa)
    step = 1.5 * abs(fa) / dn_dmu if dn_dmu else 0.1
    b, fb = a + direction * step, f(a + direction * step)
    while np.sign(fb) == np.sign(fa) and abs(fb) >= tolerance:
        step *= 2
        a, fa = b, fb
        b, fb = a + direction * step, f(a + direction * step)
    slope = (fb - fa) / (b - a)
    while abs(fb) >= tolerance:
        c_ = (a * fb - b * fa) / (fb - fa)
        fc = f(c_)
        slope = (fc - fb) / (c_ - b)
        if np.sign(fc) == np.sign(fb):
            fa /= 2
        else:
            a, fa = b, fb
        b, fb = c_, fc
    return levels(b), b, abs(slope)


def max_tau_norm(A):
    """max over the DLR imaginary-time nodes of the Frobenius norm of A(tau), A a Gf or BlockGf on a
    DLR Matsubara mesh: the convergence metric of the loop."""
    blocks = [g for _, g in A] if isinstance(A, BlockGf) else [A]
    out = 0.0
    for g in blocks:
        t = make_gf_dlr_imtime(make_gf_dlr(g)).data
        out = max(out, float(np.linalg.norm(t.reshape(len(t), -1), axis=1).max()))
    return out
