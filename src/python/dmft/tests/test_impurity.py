"""
Unit tests of the impurity-side helpers of GW+EDMFT (coqui.dmft.impurity, bath_fit's causality
guard, triqs_utils.eval_on_points) on tiny synthetic inputs with known answers. Serial, seconds.
"""
import numpy as np
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")
pytest.importorskip("triqs_modest", reason="triqs_modest is required for dmft tests")

from triqs.gfs import Gf, BlockGf, MeshDLRImFreq, make_gf_dlr
from triqs.operators import n
from triqs.solver_utils import SolverResults, polarization as charge_polarization

from coqui.dmft.impurity import hybridization, bosonic_weiss, D0_iw, self_energy, polarization, match_density
from coqui.dmft.triqs_utils import make_density_density, make_kanamori, make_slater, blk_arr_to_arr
from coqui.dmft.weiss import compute_weiss_boson_w, density_density_to_product_basis, embed_impurities
from coqui.dmft.bath_fit import (causality_violation, causality_significance, causal_guard, causal_projection,
                                 _from_matrices, CAUSAL_TOL, CAUSAL_MAX)
from coqui.dmft.triqs_utils import eval_on_points

BETA = 20.0
MESH_F = MeshDLRImFreq(beta=BETA, statistic='Fermion', w_max=5.0, eps=1e-10, symmetrize=True)
MESH_B = MeshDLRImFreq(beta=BETA, statistic='Boson', w_max=5.0, eps=1e-10, symmetrize=True)
NU = np.array([complex(w).imag for w in MESH_B])
GF_STRUCT = [("up_0", 2), ("down_0", 2)]


def screening(B, w0):
    """-B 2 w0 / (w0^2 + nu^2) on MESH_B: a causal bosonic function (B >= 0)."""
    return -np.asarray(B)[None] * (2 * w0 / (w0**2 + NU**2))[:, None, None]


def lattice_g(h):
    G = BlockGf(mesh=MESH_F, gf_struct=GF_STRUCT)
    for bl, g in G:
        for k, w in enumerate(MESH_F):
            g.data[k] = np.linalg.inv(complex(w) * np.eye(2) - h)
    return G


def test_hybridization_levels_are_g0_first_moment():
    """G_loc = (iw - h)^-1 with Sigma = (0, s): G0^-1 = iw - h + s, so E_imp = h - s exactly and Delta = 0."""
    h = np.array([[0.3, 0.05], [0.05, -0.2]])
    s = np.array([[0.1, 0.0], [0.0, 0.2]])
    G = lattice_g(h)
    Sigma_dyn = G.copy()
    Sigma_dyn.zero()
    Delta, Eimp = hybridization(G, (Sigma_dyn, [s.astype(complex)] * 2))
    for e in Eimp:
        assert np.allclose(e, h - s, atol=1e-8)
    assert max(np.abs(g.data).max() for _, g in Delta) < 1e-8


def test_bosonic_weiss_formula():
    """compute_weiss_boson_w is W [1 + Pi W]^-1 - V; bosonic_weiss with Pi = 0 returns W_loc - V itself,
    and a non-causal one projected onto causal form, whatever its violation."""
    rng = np.random.default_rng(3)
    nb = 2
    V = rng.random((nb,) * 4)
    W = rng.random((4,) + (nb,) * 4) * 0.1
    P = rng.random((4,) + (nb,) * 4) * 0.1
    U = compute_weiss_boson_w(V, W, P)
    Wf = (W + V).reshape(4, nb * nb, nb * nb)
    Pf = P.reshape(4, nb * nb, nb * nb)
    for k in range(4):
        ref = Wf[k] @ np.linalg.inv(np.eye(nb * nb) + Pf[k] @ Wf[k])
        assert np.allclose(U[k].reshape(nb * nb, nb * nb) + V.reshape(nb * nb, nb * nb), ref)
    Wloc = Gf(mesh=MESH_B, target_shape=(1, 1, 1, 1))
    Wloc.data[:, 0, 0, 0, 0] = screening([[0.5]], 1.0)[:, 0, 0]
    Pi = Gf(mesh=MESH_B, target_shape=(1, 1))
    out = bosonic_weiss(Wloc, np.full((1, 1, 1, 1), 2.0), Pi)
    assert np.allclose(out.data, Wloc.data)
    Wloc.data[:] += 0.05
    assert causality_violation(Wloc) > CAUSAL_MAX
    pytest.importorskip("adapol")
    assert causality_violation(bosonic_weiss(Wloc, np.full((1, 1, 1, 1), 2.0), Pi)) <= CAUSAL_TOL


def test_bosonic_weiss_full_pi():
    """A product-basis Pi equal to a density-density one put in the product basis gives the same U."""
    V = density_density_to_product_basis(np.array([[2.0, 1.0], [1.0, 2.0]]))
    Wloc = Gf(mesh=MESH_B, target_shape=(2,) * 4)
    Wloc.data[:] = density_density_to_product_basis(screening([[0.5, 0.2], [0.2, 0.4]], 1.0))
    Pi_dd = Gf(mesh=MESH_B, target_shape=(2, 2))
    Pi_dd.data[:] = screening([[0.03, 0.01], [0.01, 0.02]], 1.0)
    Pi_pb = Gf(mesh=MESH_B, target_shape=(2,) * 4)
    Pi_pb.data[:] = density_density_to_product_basis(Pi_dd.data)
    assert np.allclose(bosonic_weiss(Wloc, V, Pi_dd).data, bosonic_weiss(Wloc, V, Pi_pb).data)


class _Embedding:
    """One impurity spanning the correlated space in its own order: embed is the identity, or with a gf_struct
    (the one-particle embedding) joins the impurity's blocks per spin."""
    n_impurities = 1

    def __init__(self, gf_struct=None):
        self.gf_struct = gf_struct

    def embed(self, per_impurity):
        if self.gf_struct is None:
            return per_impurity[0]
        a = blk_arr_to_arr(per_impurity[0], self.gf_struct)
        return [a[..., s, :, :] for s in range(a.shape[-3])]


def test_embed_impurities_full_and_density_pi():
    """A full Pi passes through as it is; a density-density one comes back in the product basis."""
    rng = np.random.default_rng(7)
    E = _Embedding()
    base = {"gf_struct": GF_STRUCT, "Sigma_iw_data": [np.zeros((3, 2, 2))] * 2, "Sigma_iw_dc_data": [np.zeros((3, 2, 2))] * 2,
            "Sigma_infty": [np.zeros((2, 2))] * 2, "Sigma_infty_dc": [np.zeros((2, 2))] * 2}
    full = [rng.random((3,) + (2,) * 4) for _ in range(2)]
    _, _, pi = embed_impurities(E, E, [dict(base, Pi_iw_data=[full[0]], Pi_iw_dc_data=[full[1]])])
    assert np.array_equal(pi["imp"], full[0]) and np.array_equal(pi["dc"], full[1])
    dd = rng.random((3, 2, 2))
    _, _, pi = embed_impurities(E, E, [dict(base, Pi_iw_data=[dd], Pi_iw_dc_data=[dd])])
    assert np.allclose(pi["imp"], density_density_to_product_basis(dd))
    blocks = [("up_0", 1), ("up_1", 1), ("down_0", 1), ("down_1", 1)]     # one block per orbital (Sr2RuO4 t2g)
    one = {k: [x[..., i:i + 1, i:i + 1] for x in v[:1] for i in range(2)] * 2 for k, v in base.items() if k != "gf_struct"}
    _, _, pi = embed_impurities(_Embedding(blocks), E, [dict(one, gf_struct=blocks, Pi_iw_data=[full[0]], Pi_iw_dc_data=[full[1]])])
    assert np.array_equal(pi["imp"], full[0])


class _Density:
    """solve_density stub: N(mu) = 2 + 3 mu + noise, counted."""
    def __init__(self):
        self.calls = 0
        self.noise = lambda: 0.0

    def __call__(self, Delta, Eimp, h_int, D0, **params):
        self.calls += 1
        mu = -Eimp[0][0, 0]
        occ = (2.0 + 3.0 * mu + self.noise()) / 2
        return SolverResults(Solver=type("S", (), {"orbital_occupations": {"up_0": np.eye(1) * occ, "down_0": np.eye(1) * occ}})())


def test_match_density_warm_start():
    """N_loc = 1.4 needs mu = -0.2: from 0 the search brackets and returns dN/dmu = 3; started from the previous
    search's slope it brackets at once (the 1.5x first step) and closes on the third solve; from the answer, one."""
    G = BlockGf(mesh=MESH_F, gf_struct=[("up_0", 1), ("down_0", 1)])
    for _, g in G:
        for k, w in enumerate(MESH_F):
            g.data[k] = 1 / (complex(w) - 0.3) * np.eye(1)
    target = sum(np.trace(r).real for r in make_gf_dlr(G).density().values())
    E = [np.zeros((1, 1)), np.zeros((1, 1))]
    f = _Density()
    levels, mu, slope = match_density(f, None, E, None, None, G, tolerance=1e-6)
    assert np.isclose(mu, (target - 2) / 3, atol=1e-6) and np.isclose(slope, 3.0) and np.isclose(levels[0][0, 0], -mu)
    f.calls = 0
    _, mu2, _ = match_density(f, None, E, None, None, G, tolerance=1e-6, mu0=0.1, dn_dmu=3.0)
    assert np.isclose(mu2, mu, atol=1e-6) and f.calls == 3
    f.calls = 0
    _, _, s = match_density(f, None, E, None, None, G, tolerance=1e-6, mu0=mu, dn_dmu=2.5)
    assert f.calls == 1 and s == 2.5


def test_match_density_secant_step():
    """The solve that ends the search is only within the tolerance; the mu returned is at N_loc, by the secant step
    (N linear here), with no solve more, whether the first solve matched or a bracket closed. A first solve that
    matches with no slope known takes one more, which measures it, or two if noise makes N fall."""
    G = BlockGf(mesh=MESH_F, gf_struct=[("up_0", 1), ("down_0", 1)])
    for _, g in G:
        for k, w in enumerate(MESH_F):
            g.data[k] = 1 / (complex(w) - 0.3) * np.eye(1)
    exact = (sum(np.trace(r).real for r in make_gf_dlr(G).density().values()) - 2) / 3
    E = [np.zeros((1, 1)), np.zeros((1, 1))]
    for mu0, slope, calls in ((exact + 0.008, 3.0, 1), (exact + 0.018, 3.0, 2), (exact - 0.018, 3.0, 2)):
        f = _Density()
        levels, mu, _ = match_density(f, None, E, None, None, G, tolerance=0.03, mu0=mu0, dn_dmu=slope)
        assert f.calls == calls and np.isclose(mu, exact, atol=1e-12) and np.isclose(levels[0][0, 0], -mu)
    for mu0 in (exact + 0.008, exact - 0.008, exact):
        f = _Density()
        _, mu, slope = match_density(f, None, E, None, None, G, tolerance=0.03, mu0=mu0)
        assert f.calls == 2 and np.isclose(mu, exact, atol=1e-12) and np.isclose(slope, 3.0)
    noise = iter([0.01, 0.5, 0.0])
    f = _Density()
    f.noise = lambda: next(noise)
    _, mu, slope = match_density(f, None, E, None, None, G, tolerance=0.03, mu0=exact)
    assert f.calls == 3 and 2.9 < slope < 3.1 and abs(mu - exact) < 0.0035


def kanamori_tensor(n_orb, U, Up, J):
    """The product-basis tensor of the Kanamori parameters: V_aaaa = U, V_aabb = U', V_abba = V_abab = J."""
    V = np.zeros((n_orb,) * 4)
    for a in range(n_orb):
        for b in range(n_orb):
            V[a, a, b, b] = U if a == b else Up
            if a != b:
                V[a, b, b, a] = V[a, b, a, b] = J
    return V


def test_builders_are_modest_at_its_parameters():
    """make_density_density, make_kanamori (every spin_flip / pair_hopping choice) and make_slater give
    triqs_modest's operators at a tensor of ModEST's parameters: Kanamori (U, U', J) on 3 orbitals in
    blocks [2, 1], the Slater tensor of l = 2 (U 4, J 0.8)."""
    import triqs_modest as modest
    from triqs.operators.util import U_matrix_slater
    names, U, Up, J = ["up", "down"], 3.0, 1.8, 0.6
    V = kanamori_tensor(3, U, Up, J)
    dims = [2, 1]
    for sf in (True, False):
        for ph in (True, False):
            assert (make_kanamori(names, dims, V, spin_flip=sf, pair_hopping=ph)
                    - modest.make_kanamori(names, dims, U, Up, J, spin_flip=sf, pair_hopping=ph)).is_zero()
    assert (make_density_density(names, dims, V) - modest.make_density_density(names, dims, U, Up, J)).is_zero()
    V_slater = U_matrix_slater(2, U_int=4.0, J_hund=0.8).transpose(2, 0, 1, 3)    # TRIQS order -> product basis
    assert (make_slater(names, [5], V_slater)
            - modest.make_slater(names, [5], 4.0, 0.8, np.eye(5, dtype=complex), None)).is_zero()


def test_builders_nest():
    """For a general tensor: make_density_density is make_slater's density terms (the old reduction,
    U_ab opposite spin, U_ab - J_ab same spin), make_kanamori adds the spin-flip and pair-hopping ones, and
    a tensor of Kanamori elements alone gives make_slater = make_kanamori."""
    from triqs.operators.util import h_int_density, reduce_4index_to_2index
    from coqui.dmft.triqs_utils import v_pb_to_triqs_notation
    rng = np.random.default_rng(1)
    V = rng.normal(size=(3,) * 4)
    V = V + V.transpose(1, 0, 3, 2) + V.transpose(2, 3, 0, 1) + V.transpose(3, 2, 1, 0)
    names = ["up", "down"]
    Ud, Upd = reduce_4index_to_2index(v_pb_to_triqs_notation(V))
    old = h_int_density(names, 3, U=Ud, Uprime=Upd, map_operator_structure={(s, i): (f"{s}_0", i)
                                                                           for s in names for i in range(3)})
    assert (make_density_density(names, [3], V) - old).is_zero()
    K = kanamori_tensor(3, 2.0, 1.2, 0.4)
    K[0, 1, 1, 0], K[1, 0, 0, 1] = 0.5, 0.5
    assert (make_slater(names, [3], K) - make_kanamori(names, [3], K)).is_zero()
    assert not (make_kanamori(names, [3], V) - make_density_density(names, [3], V)).is_zero()


def test_builders_su2():
    """[H, S+] = 0 for make_slater and make_kanamori with spin flips, for a general tensor in blocks [2, 1]; not
    for make_density_density or make_kanamori without spin flips (the F(tau) estimator needs SU(2))."""
    from triqs.operators import c, c_dag
    rng = np.random.default_rng(2)
    V = rng.normal(size=(3,) * 4)
    V = V + V.transpose(1, 0, 3, 2) + V.transpose(2, 3, 0, 1) + V.transpose(3, 2, 1, 0)
    names, dims = ["up", "down"], [2, 1]
    s_plus = sum(c_dag(f"up_{g}", i) * c(f"down_{g}", i) for g, d in enumerate(dims) for i in range(d))

    def breaks(h):
        return max([abs(x) for _, x in h * s_plus - s_plus * h] or [0.0])

    assert breaks(make_slater(names, dims, V)) < 1e-12
    assert breaks(make_kanamori(names, dims, V)) < 1e-12
    assert breaks(make_kanamori(names, dims, V, pair_hopping=False)) < 1e-12
    assert breaks(make_kanamori(names, dims, V, spin_flip=False)) > 1e-3
    assert breaks(make_density_density(names, dims, V)) > 1e-3


def test_h_int_and_d0():
    """One orbital: the density-density h_int is U n_up n_dn; D0_iw's blocks are U[a, a, b, b]."""
    G1 = BlockGf(mesh=MESH_F, gf_struct=[("up_0", 1), ("down_0", 1)])
    V = np.full((1, 1, 1, 1), 3.0)
    assert (make_density_density(["up", "down"], [1], V) - 3.0 * n("up_0", 0) * n("down_0", 0)).is_zero()
    G2 = BlockGf(mesh=MESH_F, gf_struct=GF_STRUCT)
    U = Gf(mesh=MESH_B, target_shape=(2, 2, 2, 2))
    dd = screening([[0.4, 0.1], [0.1, 0.3]], 1.5)
    for a in range(2):
        for b in range(2):
            U.data[:, a, a, b, b] = dd[:, a, b]
    D0 = D0_iw(U, G2)
    for b1, b2 in (("up_0", "down_0"), ("up_0", "up_0"), ("down_0", "down_0")):
        assert np.allclose(D0[b1, b2].data, dd.real)


def test_self_energy_passthrough():
    """The solver's split passes through as (Sigma_dynamic, Sigma_HartreeFock), a causal Sigma_dynamic unchanged."""
    G1 = BlockGf(mesh=MESH_F, gf_struct=[("up_0", 1), ("down_0", 1)])
    res = SolverResults(Sigma_dynamic=G1, Sigma_HartreeFock=[np.eye(1), 2 * np.eye(1)])
    dyn, stat = self_energy(res)
    assert all(np.allclose(dyn[bl].data, g.data) for bl, g in G1) and np.allclose(stat[1], 2.0)


def test_polarization_dyson():
    """triqs.solver_utils.polarization is chi (U' chi - 1)^-1, here -chi / (1 - 0.1 chi); the causal result passes
    the guard of polarization unchanged."""
    chi = Gf(mesh=MESH_B, target_shape=(1, 1))
    chi.data[:] = -screening([[0.8]], 1.0)
    Up = chi.copy()
    Up.data[:] = 0.1
    Pi = charge_polarization(chi, Up)
    assert np.allclose(Pi.data[:, 0, 0], -chi.data[:, 0, 0] / (1 - 0.1 * chi.data[:, 0, 0]), atol=1e-8)
    U = Gf(mesh=MESH_B, target_shape=(1, 1, 1, 1))
    assert polarization(SolverResults(Pi_iw=Pi), U, np.full((1, 1, 1, 1), 0.1)) is Pi


def test_causality_guard():
    """A causal screening passes the guard unchanged (no adapol needed); a small positive bump violates it, and
    its projection (6e-3 of max |A| away) is causal; a large one (1.6e-2 away) raises."""
    A = Gf(mesh=MESH_B, target_shape=(2, 2))
    A.data[:] = screening([[1.0, 0.3], [0.3, 0.5]], 0.7) + screening([[0.2, 0.0], [0.0, 0.4]], 2.0)
    assert causality_violation(A) <= CAUSAL_TOL
    assert causal_guard(A, "causal") is A
    pytest.importorskip("adapol")
    C = A.copy()
    C.data[:, 0, 0] += 0.05
    with pytest.raises(RuntimeError):
        causal_guard(C, "wrong")
    B = A.copy()
    B.data[:, 0, 0] += 0.02
    assert causality_violation(B) > CAUSAL_TOL
    assert causality_violation(causal_guard(B, "bumped")) <= CAUSAL_TOL


def test_causality_violation_complete():
    """Violations the old necessary conditions missed: a negative pole beside a larger positive one keeps
    Sigma(tau) <= 0, and a positive exchange component of a product-basis screening leaves its density-density
    block causal. Both read as violations, and the causal ones as 0."""
    z = np.array([complex(w) for w in MESH_F])
    S = Gf(mesh=MESH_F, target_shape=(1, 1))
    S.data[:, 0, 0] = 0.5 / (z - 0.4)
    assert causality_violation(S) < 1e-12
    S.data[:, 0, 0] -= 0.1 / (z - 0.45)
    assert causality_violation(S) > CAUSAL_TOL
    X = np.random.default_rng(5).normal(size=(4, 4))
    W = Gf(mesh=MESH_B, target_shape=(2, 2, 2, 2))
    W.data[:] = _from_matrices(screening(X @ X.T, 0.7).astype(complex), W.data.shape)
    assert causality_violation(W) < 1e-12
    W.data[:, 0, 1, 1, 0] += 0.05 * np.abs(W.data).max()      # M[(01), (10)]: an exchange-type entry, off the dd block
    W.data[:, 1, 0, 0, 1] += 0.05 * np.abs(W.data).max()
    assert causality_violation(W) > CAUSAL_TOL


def test_causality_order_is_the_bubbles():
    """CoQui's own bubble (weiss.eval_pi_rpa) of free degenerate levels is causal in causality_violation's order:
    its orbital-changing pairs (Pi[0, 1, 0, 1], a pole at 0) are on the diagonal of the Gram matrix, not off it."""
    from coqui.dmft.weiss import eval_pi_rpa
    from coqui.dmft.triqs_utils import gf_dlr_from_ir
    from coqui.utils.imag_axes_ft import IAFT
    iaft = IAFT(BETA, 5.0, eps=1e-10, verbose=False)
    tau, e = iaft.tau_mesh('f'), 0.3
    G = np.zeros((len(tau), 1, 2, 2), complex)
    G[:, 0, 0, 0] = G[:, 0, 1, 1] = -np.exp(-e * tau) / (1 + np.exp(-BETA * e))
    Pi = gf_dlr_from_ir(iaft.tau_to_w_phsym(eval_pi_rpa(G, density_only=False), 'b'), iaft, MESH_B)
    assert abs(Pi.data[list(NU).index(0.0), 0, 1, 0, 1]) > 1e-2
    assert causality_violation(Pi) < CAUSAL_TOL


def test_causal_projection():
    """A QMC estimate is projected whatever its violation: the large bump causal_guard refuses, and a fermionic
    self-energy with a negative pole weight; a causal one is returned unchanged."""
    pytest.importorskip("adapol")
    A = Gf(mesh=MESH_B, target_shape=(2, 2))
    A.data[:] = screening([[1.0, 0.3], [0.3, 0.5]], 0.7)
    A.data[:, 0, 0] += 0.05
    P, v = causal_projection(A, "bumped")
    assert v > CAUSAL_TOL and causality_violation(P) <= CAUSAL_TOL
    assert np.abs(P.data - A.data).max() > CAUSAL_MAX * np.abs(A.data).max()
    z = np.array([complex(w) for w in MESH_F])
    S = Gf(mesh=MESH_F, target_shape=(2, 2))
    S.data[:] = (np.array([[0.5, 0.1], [0.1, 0.3]])[None] / (z - 0.4)[:, None, None]
                 + np.array([[0.2, 0.0], [0.0, 0.1]])[None] / (z + 1.1)[:, None, None])
    assert causality_violation(S) < 1e-8 and causal_projection(S, "causal")[0] is S
    S.data[:, 1, 1] -= 0.05 / (z - 0.2)
    P, v = causal_projection(S, "negative weight")
    assert v > CAUSAL_TOL and causality_violation(P) <= CAUSAL_TOL
    # the nearest causal function is 0.026 max |S| away; dropping the negative pole (0.19) is not a projection
    assert np.abs(P.data - S.data).max() < 0.1 * np.abs(S.data).max()


def test_causality_significance():
    """Ten noisy estimates of a causal screening: their mean violates causality, but within the noise; a bump of
    five times the noise, or one without noise, is systematic."""
    rng = np.random.default_rng(7)
    A = Gf(mesh=MESH_B, target_shape=(2, 2))
    A.data[:] = screening([[1.0, 0.3], [0.3, 0.5]], 0.7) + screening([[0.2, 0.0], [0.0, 0.4]], 2.0)

    def noisy(sigma, bump=0.0):
        x = rng.normal(size=A.data.shape)
        out = A.copy()
        out.data[:] += sigma * np.abs(A.data).max() * 0.5 * (x + np.swapaxes(x, -1, -2))
        out.data[:, 0, 0] += bump
        return out
    v, t, critical = causality_significance([noisy(3e-2) for _ in range(10)])
    assert v > 0 and t < critical
    assert np.subtract(*causality_significance([noisy(1e-3, 0.02) for _ in range(10)])[1:]) > 0
    assert causality_significance([noisy(0.0, 0.02)] * 2)[1] == np.inf


def test_eval_on_points():
    """eval_on_points evaluates a DLR Gf at CoQui Matsubara integers (iw = n pi / beta, n odd)."""
    G = lattice_g(np.diag([0.3, -0.2]))
    n_pts = np.array([-41, -1, 1, 7, 301])
    vals = eval_on_points(G["up_0"], n_pts, "Fermion", BETA)
    for v, k in zip(vals, n_pts):
        assert np.allclose(np.diag(v), 1.0 / (1j * k * np.pi / BETA - np.array([0.3, -0.2])), atol=1e-8)


def test_ir_filter_matrix():
    """The lattice Sigma filter: real, a projection, exact to its eps on poles inside wmax, and it removes what
    only the finer IAFT basis holds."""
    from coqui.utils.imag_axes_ft import IAFT
    from coqui.dmft.triqs_utils import ir_filter_matrix
    iaft = IAFT(beta=100.0, wmax=10.0, eps=1e-11, basis="dlr", verbose=False)
    P = ir_filter_matrix(iaft)
    tau, beta = iaft.tau_mesh('f'), iaft.beta
    assert np.isrealobj(P) and P.shape == (iaft.nt_f, iaft.nt_f)
    assert np.abs(P @ P - P).max() < 1e-8
    w = np.array([-8.0, -0.3, 0.0, 0.05, 2.0, 9.5])
    g = (-np.exp(-np.outer(tau, w) * (w > 0) + np.outer(beta - tau, w) * (w <= 0))
         / (1 + np.exp(-beta * np.abs(w)))).mean(axis=1)
    assert np.abs(P @ g - g).max() < 10 * 10 * iaft.eps * iaft.lmbda
    r = np.random.default_rng(1).normal(size=iaft.nt_f)
    assert np.abs(P @ (r - P @ r)).max() < 1e-8 * np.abs(r).max()


def _lattice(**attributes):
    """A Lattice without its GW checkpoint: only the given attributes."""
    from coqui.dmft.lattice import Lattice
    gw = Lattice.__new__(Lattice)
    for name, value in attributes.items():
        setattr(gw, name, value)
    return gw


def test_embedded_sigma_is_filtered():
    """_embed_local leaves nothing beyond the DLR of 10 eps beta wmax in Sigma_imp and Sigma_DC, as _filter_sigma
    leaves none in Sigma_GW, and returns what lies inside it unchanged."""
    from coqui.utils.imag_axes_ft import IAFT
    from coqui.dmft.triqs_utils import ir_filter_matrix
    iaft = IAFT(beta=100.0, wmax=10.0, eps=1e-11, basis="dlr", verbose=False)
    P, tau, rng = ir_filter_matrix(iaft), iaft.tau_mesh('f'), np.random.default_rng(3)
    clean = -np.exp(-np.multiply.outer(tau, [[2.0, 3.0], [3.0, 5.0]])) / (1 + np.exp(-iaft.beta * 2.0))
    beyond = rng.normal(size=(iaft.nt_f, 2, 2))
    beyond = 1e-6 * (beyond - np.tensordot(P, beyond, axes=(1, 0)))
    sigma = {"Sigma_iw_data": clean + beyond, "Sigma_iw_dc_data": 0.5 * clean - beyond}
    zero_w = np.zeros((iaft.nw_b // 2 + 1, 2, 2))
    results = {"gf_struct": GF_STRUCT, "Sigma_infty": [np.eye(2)] * 2, "Sigma_infty_dc": [np.eye(2)] * 2,
               "Pi_iw_data": [zero_w], "Pi_iw_dc_data": [zero_w],
               **{k: [iaft.tau_to_w(s.astype(complex), 'f')] * 2 for k, s in sigma.items()}}
    gw = _lattice(iaft=iaft, E=_Embedding(), E2=_Embedding(), _results=[results], spin_average=True)
    gw._embed_local()
    for key, factor in (("imp", 1.0), ("dc", 0.5)):
        s = iaft.w_to_tau(gw._embedded[0][key], 'f')[:, 0, 0]
        assert np.abs(s - np.tensordot(P, s, axes=(1, 0))).max() < 1e-9
        assert np.abs(s - factor * clean).max() < 1e-7


def test_damping():
    """_damp: Sigma_imp with mixing, Sigma_DC with the lattice GW's gw_mixing, Pi_DC not at all; the first iteration
    mixes Sigma_imp with an undamped Sigma_DC."""
    keys = ("Sigma_infty", "Sigma_infty_dc", "Sigma_iw_data", "Sigma_iw_dc_data", "Pi_iw_data", "Pi_iw_dc_data")
    gw = _lattice(mixing=0.3, gw_mixing=0.1, _prev=None)
    gw._results = [{k: [np.array([float(not k.endswith(("dc", "dc_data")))])] for k in keys}]
    gw._damp()
    assert np.allclose([gw._results[0][k][0][0] for k in keys], [0.3, 0.0, 0.3, 0.0, 1.0, 0.0])
    gw._results = [{k: [np.array([1.0])] for k in keys}]
    gw._damp()
    assert np.allclose([gw._results[0][k][0][0] for k in keys], [0.51, 0.1, 0.51, 0.1, 1.0, 1.0])


def test_pi_dc_follows_the_screening_g():
    """_local_pi: Pi_DC is Pi_RPA of the G_loc it is asked for, averaged over the site group, whatever Pi_DC the
    results hold; Pi_imp is the results'. Nothing is embedded before the first embed."""
    from coqui.utils.imag_axes_ft import IAFT
    from coqui.dmft.weiss import eval_pi_rpa
    iaft = IAFT(beta=100.0, wmax=10.0, eps=1e-11, basis="dlr", verbose=False)
    tau, swap = iaft.tau_mesh('f'), np.array([[0.0, 1.0], [1.0, 0.0]])

    def pi(levels):
        G = np.zeros((iaft.nt_f, 2, 2, 2), dtype=complex)
        for a, e in enumerate(levels):
            G[:, :, a, a] = (-np.exp(-tau * e) / (1 + np.exp(-iaft.beta * e)))[:, None]
        return G, iaft.tau_to_w_phsym(eval_pi_rpa(G, density_only=False), 'b')

    G, _ = pi([0.1, 0.3])
    average = 0.5 * (G + np.einsum('ab,...bc,dc->...ad', swap, G, swap))
    expected = iaft.tau_to_w_phsym(eval_pi_rpa(average, density_only=False), 'b')
    stale = pi([0.5, 0.5])[1]
    sigma = [np.zeros((iaft.nw_f, 2, 2), dtype=complex)] * 2
    results = {"gf_struct": GF_STRUCT, "Sigma_infty": [np.eye(2)] * 2, "Sigma_infty_dc": [np.eye(2)] * 2,
               "Sigma_iw_data": sigma, "Sigma_iw_dc_data": sigma, "Pi_iw_data": [2 * stale], "Pi_iw_dc_data": [stale]}
    gw = _lattice(iaft=iaft, E=_Embedding(), E2=_Embedding(), _results=[results], spin_average=True, density_only=False,
                  site_groups=[[np.eye(2), swap]], _gloc=(("embed", 3), [G]), _embedded=None)
    assert gw._local_pi("embed", 3) is None
    gw._embedded = (None, None)
    pi_w = gw._local_pi("embed", 3)
    assert np.allclose(pi_w["dc"], expected, rtol=0, atol=1e-12 * np.abs(expected).max())
    assert np.allclose(pi_w["imp"], 2 * stale, rtol=0, atol=1e-12 * np.abs(stale).max())


def test_site_groups():
    """_symmetrize on a two-site dimer: G, V and W come out invariant under the mirror, a symmetric input unchanged,
    and a violation beyond SITE_SYMMETRY_MAX raises, in W also when only its 0.05 Ha mode breaks the mirror, which the
    8 Ha one hides at tau = 0."""
    from coqui.utils.imag_axes_ft import IAFT
    from coqui.dmft.lattice import SITE_SYMMETRY_MAX
    iaft = IAFT(beta=100.0, wmax=10.0, eps=1e-11, basis="dlr", verbose=False)
    mirror = np.array([[0.0, -1.0], [-1.0, 0.0]])
    gw = _lattice(iaft=iaft, site_groups=[[np.eye(2), mirror]])
    tau, rng = iaft.tau_mesh('f'), np.random.default_rng(4)

    nu = np.pi * iaft.wn_mesh('b', positive_only=True) / iaft.beta
    low, high = (iaft.w_to_tau_phsym((2 * w / (nu**2 + w**2)).astype(complex), 'b') for w in (0.05, 8.0))

    def dimer(split, dv=1e-3, dw=1e-3):
        """G(tau) of two levels at 0.1 +- split; V and the two modes of W the mirror's averages of random elements, V off
        by dv and W's low mode by dw."""
        levels = 0.1 + split * np.array([1.0, -1.0])
        G = np.zeros((iaft.nt_f, 2, 2, 2), dtype=complex)
        for a, e in enumerate(levels):
            G[:, :, a, a] = (-np.exp(-tau * e) / (1 + np.exp(-iaft.beta * e)))[:, None]
        flip = lambda x: 0.5 * (x + np.einsum('ae,bf,cg,dh,...efgh->...abcd', *[mirror] * 4, x))
        V, W_low, W_high = (flip(rng.random((2,) * 4)) + d * rng.random((2,) * 4) for d in (dv, dw, 0.0))
        return G, V, -np.multiply.outer(high, W_high) - 0.01 * np.multiply.outer(low, W_low)

    G, V, W = gw._symmetrize(0, *dimer(5e-4))
    assert np.allclose(G, np.einsum('ab,...bc,dc->...ad', mirror, G, mirror), rtol=0, atol=1e-14)
    for x in (V, W):
        assert np.allclose(x, np.einsum('ae,bf,cg,dh,...efgh->...abcd', *[mirror] * 4, x), rtol=0, atol=1e-14)
    again = gw._symmetrize(0, G, V, W)
    assert all(np.allclose(x, y, rtol=0, atol=1e-14) for x, y in zip(again, (G, V, W)))
    for broken in (dict(split=SITE_SYMMETRY_MAX), dict(split=5e-4, dv=1.0), dict(split=5e-4, dw=1.0)):
        with pytest.raises(RuntimeError, match="lost the crystal's symmetry"):
            gw._symmetrize(0, *dimer(**broken))
