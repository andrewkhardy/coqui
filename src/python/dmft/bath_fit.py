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
The causality guard of GW+EDMFT: the bosonic W_loc - V and Pi_imp, and the fermionic Sigma_imp - Sigma_infty
(U = Weiss - V is only measured).

Each is, when causal, a particle-hole symmetric bosonic response of one sign,

    A(i nu) = - int_0^inf dw B(w) 2w / (w^2 + nu^2),   B(w) >= 0 (a matrix),

i.e. a sum of poles R_p p / (i nu - p) with R_p >= 0: -(W_loc - V) = V chi V and
-(U - V) are screening (chi >= 0), and Pi_imp = -chi_irr. The guard checks that form on the DLR
nodes (their Pick matrix, ``causality_violation``) and, only when it fails, projects onto it: the nearest such pole
sum, with the poles fixed on A's DLR real frequencies and positive semidefinite weights fitted by adapol
(``causal_fit``), evaluated on the same nodes.
A fermionic one is causal as a sum of poles R_p / (i w - p) with every R_p >= 0; it is checked and fitted
the same way.

The exact quantities are causal, and the causal ones form a convex set: projecting onto it never moves an estimate
away from the exact value. So a QMC estimate is projected whatever its violation (``causal_projection``); only a
deterministic quantity stops a run when its violation is beyond noise (``causal_guard``).
"""
import warnings
import numpy as np
from scipy.sparse.csgraph import connected_components
from triqs.gfs import make_gf_dlr
from coqui import app_log
from coqui.dmft.io import on_master

# a projection leaves a violation of at most CAUSAL_TOL; a deterministic input it moves by more than CAUSAL_MAX of
# max |A| is wrong
CAUSAL_TOL = 1e-5
CAUSAL_MAX = 1e-2


def _matrices(data):
    """(nnu, m, m) view of a (nnu, n, n) density-density or (nnu, n, n, n, n) product-basis array:
    the product basis as M[(ab), (cd)] = A[a, b, c, d], the order in which -A is a Gram matrix
    (``weiss.eval_pi_rpa``: A[a, b, c, d] couples c^dag_a c_b with c^dag_d c_c = (c^dag_c c_d)^dag)."""
    if data.ndim == 5:
        n = data.shape[1]
        return data.reshape(len(data), n * n, n * n)
    return data


def _from_matrices(M, shape):
    return M.reshape(shape)


def _pair_basis(n):
    """Orthogonal (n*n, n*n): columns e_aa, (e_ab + e_ba) / sqrt 2, then (e_ab - e_ba) / sqrt 2 (a < b), the product
    basis split into pairs even and odd under a <-> b, which real orbitals never couple."""
    a, b = np.triu_indices(n, 1)
    O, d, k = np.zeros((n * n, n * n)), np.arange(n), n + np.arange(len(a))
    O[d * n + d, d] = 1.0
    O[a * n + b, k] = O[b * n + a, k] = O[a * n + b, k + len(a)] = np.sqrt(0.5)
    O[b * n + a, k + len(a)] = -np.sqrt(0.5)
    return O


def causality_violation(A):
    r"""
    How far the values of ``A`` (a Gf on a DLR Matsubara mesh) at its nodes are from those of a causal function,
    relative to max |A|: the largest negative eigenvalue of their Pick matrix, and the largest part of them that
    must vanish. 0 exactly when some causal function takes these values (Nevanlinna-Pick), up to a constant and a
    linear term no finite set of nodes can tell apart. Not a distance (a bump at one node reads ~30x less, a shift at
    every node a few times more): ``causal_fit``'s change is.

    A fermionic A = sum_p R_p / (z - p): -A is a Nevanlinna function, so the Pick matrix of its nodes z_k = i w_k,
    w_k > 0, P_kl = 2 sqrt(w_k w_l) (-A_k + A_l^dag) / (z_k - conj z_l)
    = sum_p R_p 2 sqrt(w_k w_l) / ((p - z_k)(p - conj z_l)), is positive semidefinite (the sqrt factors put it in
    units of A: |P_kl| <= 2 max |A|); A(-i w) = A(i w)^dag.
    A bosonic A = sum_p R_p p / (z - p), even in p: -z A(z) = sum_p R_p p^2 / (p - z) is one too, so over the nodes
    nu_k >= 0 P_kl = -(nu_k A_k + nu_l A_l) / (nu_k + nu_l) (P_00 = -A(0)) is positive semidefinite; it holds
    -A >= 0 and -A decreasing in |nu| as its 1 x 1 and 2 x 2 minors. Every product-basis component is in it (the
    order of ``_matrices``), and A is real symmetric.
    """
    P, zero, scale = _pick([A])
    return max(-float(np.linalg.eigvalsh(P[0])[0]), float(np.abs(zero).max(initial=0.0))) / max(float(scale[0]), 1e-300)


def _pick(samples):
    """The Pick matrix of ``causality_violation`` for each Gf of ``samples`` (one mesh), the parts that vanish when
    causal (real and imaginary), and max |A|: linear in the sample."""
    z = np.array([complex(x) for x in samples[0].mesh])
    D = np.array([_matrices(g.data) for g in samples])
    if str(samples[0].mesh.statistic) == "Fermion":
        up = np.flatnonzero(z.imag > 0)
        w, Au = z[up].imag, D[:, up]
        Ah = np.conj(np.swapaxes(Au, -1, -2))
        c = 2j * np.sqrt(np.outer(w, w)) / (w[:, None] + w[None, :])
        P = c[None, :, :, None, None] * (Au[:, :, None] - Ah[:, None, :])
        zero = D[:, np.abs(z[None, :] - np.conj(z[up])[:, None]).argmin(axis=1)] - Ah
    else:
        up = np.flatnonzero(z.imag >= 0)
        nu, Au = z[up].imag, D[:, up]
        H = 0.5 * (Au + np.swapaxes(Au, -1, -2)).real
        S = nu[:, None] + nu[None, :]
        a = np.divide(nu[:, None], S, out=np.full(S.shape, 0.5), where=S > 0)
        P = -(a[None, :, :, None, None] * H[:, :, None] + a.T[None, :, :, None, None] * H[:, None, :])
        zero = Au - H
    k, m = P.shape[1], P.shape[3]
    zero = zero.reshape(len(D), -1)
    return (P.transpose(0, 1, 3, 2, 4).reshape(len(D), k * m, k * m), np.concatenate([zero.real, zero.imag], axis=1),
            np.abs(Au).reshape(len(D), -1).max(axis=1))


def causality_significance(samples):
    r"""
    Whether independent estimates ``samples`` of one causal quantity (Gfs on one DLR mesh, at least two) violate
    causality beyond their noise. Each sample's Pick matrix (``causality_violation``) is read along the most negative
    direction of the others' mean: chosen without it, so for a causal exact value its expectation is >= 0, and the
    mean of these readings over their standard error is a one-sided Student t with n - 1 degrees of freedom. The
    mean's own most negative eigenvalue would pick the largest of ~(nodes x components) noise directions: pure noise
    reads t ~ 20 at five orbitals. Each part that must vanish is linear and fixed: its t is two-sided. The Pick test
    and the vanishing parts each get half of the one-sided 3-sigma level, the latter Bonferroni-corrected over those
    with a spread, so the hundreds of them do not dilute the Pick test (a condition without spread is
    deterministic, and its t infinite when violated). Conditions within the mesh's eps of 0 count as met.

    Returns
    -------
    (float, float, float)
        The mean's ``causality_violation``, and the t and critical value of the test nearest rejection.
    """
    from scipy.stats import norm, t as student_t
    n, mean = len(samples), samples[0].copy()
    mean.data[:] = np.mean([g.data for g in samples], axis=0)
    P, zero, scale = _pick(list(samples))
    v = np.array([np.linalg.eigh((P.sum(0) - P[j]) / (n - 1))[1][:, 0] for j in range(n)])
    x = np.concatenate([-np.einsum("ja,jab,jb->j", v.conj(), P, v).real[:, None], zero], axis=1)
    excess = np.concatenate([x[:, :1].mean(0), np.abs(x[:, 1:].mean(0))])
    se = x.std(axis=0, ddof=1) / np.sqrt(n)
    z = np.divide(excess, se, out=np.full_like(excess, np.inf), where=se > 0)
    z[excess <= mean.mesh.eps * scale.mean()] = 0.0
    critical = student_t.isf(norm.sf(3.0) / 2 / np.array([1, max(2 * int((se[1:] > 0).sum()), 1)]), n - 1)
    i = int(np.argmax(z / np.repeat(critical, [1, len(z) - 1])))
    return causality_violation(mean), float(z[i]), float(critical[min(i, 1)])


def causal_fit(A):
    """
    The causal projection of ``A`` (see the module docstring), on A's mesh: the causal function nearest A in least
    squares over the fitted nodes (every node of a fermionic A; nu >= 0 of a bosonic one, even in nu, its fit taken
    real). Its poles are fixed on A's DLR real frequencies (+- each, and 0, for a boson), so only their weights are
    fitted: adapol's positive semidefinite weight fit (``get_weight``, the "sdp" step of ``hybfit``), a convex problem
    with one answer, for A / max |A| (adapol's tolerances are absolute). Those poles carry a causal A to ~4e-10 of
    max |A| (a continuous band at beta 1000, w_max 10, eps 1e-11; 6e-8 at beta 20, w_max 5, eps 1e-10), so A moves
    only as far as causality demands, to that floor. ``obtain_orbitals`` keeps each weight's PSD part,
    so the result is causal however accurately the solver converged.

    The fit's interior point costs ~(poles x m^2 / 2)^3 for m x m weights, so it runs on each block A splits into:
    a product-basis A is turned into pairs even and odd under a <-> b (``_pair_basis``; real orbitals leave the odd
    ones 0), and then cut where its coupling is below the mesh's eps.
    """
    try:
        from adapol import get_weight, obtain_orbitals, eval_with_pole
    except ImportError as e:
        raise ImportError("the causal projection of GW+EDMFT requires adapol's PSD pole-weight fit (adapol.pole_weights, "
                          "branch pole-weights on adapol 0.2) and cvxpy") from e
    fermion = str(A.mesh.statistic) == "Fermion"
    statistics = "Fermion" if fermion else "Boson"
    z = np.array([complex(x) for x in A.mesh])
    w = np.sort([x.value for x in make_gf_dlr(A).mesh]) / A.mesh.beta
    O = _pair_basis(A.data.shape[1]) if A.data.ndim == 5 else np.eye(A.data.shape[1])
    C = O.T @ (_matrices(A.data) if fermion else _matrices(A.data).real) @ O
    scale, floor = float(np.abs(C).max()), A.mesh.eps * float(np.abs(C).max())
    if fermion:
        poles, fit = w, slice(None)
    else:
        a = np.unique(np.abs(w[w != 0]))
        poles, fit = np.concatenate([[0.0], a, -a]), z.imag >= 0
    M = np.zeros(C.shape, dtype=complex)
    nb, label = connected_components(np.abs(C).max(0) > floor, directed=False)
    for b in (np.flatnonzero(label == i) for i in range(nb)):
        Cb = C[:, b[:, None], b]
        if np.abs(Cb).max() <= floor:
            continue
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")             # adapol's 0/0 at the zero pole and nu = 0, cvxpy's notices
            R = get_weight(poles, z[fit], Cb[fit].astype(complex) / scale, cleanflag=False, complex=fermion,
                           statistics=statistics)[0]
            p, _, W = obtain_orbitals(poles, R, svdtol=0.0)
            if len(p):
                M[:, b[:, None], b] = scale * eval_with_pole(p, z, W, statistics=statistics)
    M = O @ M @ O.T
    out = A.copy()
    out.data[:] = _from_matrices(M if fermion else M.real.astype(complex), A.data.shape)
    return out


def causal_projection(A, name):
    """
    ``A`` and its causality violation, or its causal projection (``causal_fit``, on the master rank, broadcast)
    when the violation is beyond the DLR accuracy of its mesh, logged with the violation before and after and the
    size of the change. A QMC estimate is projected whatever the violation: the projection only brings it closer to
    the causal exact value. Raises RuntimeError if the projection itself fails (still above ``CAUSAL_TOL``).

    Returns
    -------
    (Gf, float)
        ``A`` or its projection, and ``A``'s ``causality_violation``.
    """
    before = causality_violation(A)
    if before <= A.mesh.eps:
        return A, before
    fit = on_master(causal_fit, A)
    after = causality_violation(fit)
    # beyond w_max only the high-frequency moments the data leave free (a QMC Sigma's 1/iw^2 one with a retarded
    # vertex) fix the nodes: their change is logged apart from that of the nodes the spectrum lives on
    change = np.abs(fit.data - A.data).reshape(len(fit.data), -1).max(axis=1) / np.abs(A.data).max()
    inside = np.abs(np.array([complex(x) for x in A.mesh]).imag) <= A.mesh.w_max
    app_log(1, f"Causal projection: {name} violation {before:.2e} -> {after:.2e}, "
               f"max |change| / max |A| {float(change[inside].max(initial=0.0)):.2e} for |w| <= w_max, "
               f"{float(change[~inside].max(initial=0.0)):.2e} beyond\n")
    if after > CAUSAL_TOL:
        raise RuntimeError(f"causal_projection: {name} is still not causal after the causal projection "
                           f"(violation {after:.2e} > {CAUSAL_TOL:.0e})")
    return fit, before


def causal_guard(A, name):
    """
    ``causal_projection`` of a deterministic ``A`` (no sampling noise): raises RuntimeError if the projection moves it
    by more than ``CAUSAL_MAX`` of max |A| (a wrong input is not projected; the violation, a Pick eigenvalue, is no
    distance).
    """
    P = causal_projection(A, name)[0]
    change = float(np.abs(P.data - A.data).max() / np.abs(A.data).max()) if P is not A else 0.0
    if change > CAUSAL_MAX:
        raise RuntimeError(f"causal_guard: {name} is {change:.2e} of its max |A| from causal, beyond noise "
                           f"(> {CAUSAL_MAX:.0e}): the input is wrong and is not projected")
    return P
