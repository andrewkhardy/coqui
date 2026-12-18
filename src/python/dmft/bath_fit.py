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
nodes and, only when it fails, projects onto it: the nearest such pole sum, with the poles fixed on A's DLR real
frequencies and positive semidefinite weights fitted by adapol (``causal_fit``), evaluated on the same nodes.
A fermionic one is causal as a sum of poles R_p / (i w - p) with every R_p >= 0, so A(tau) <= 0; it is fitted the
same way.

The exact quantities are causal, and the causal ones form a convex set: projecting onto it never moves an estimate
away from the exact value. So a QMC estimate is projected whatever its violation (``causal_projection``); only a
deterministic quantity stops a run when its violation is beyond noise (``causal_guard``).
"""
import warnings
import numpy as np
from scipy.sparse.csgraph import connected_components
from triqs.gfs import make_gf_dlr, make_gf_dlr_imtime
from coqui import app_log
from coqui.dmft.io import on_master

# a projection leaves at most CAUSAL_TOL (relative to max |A|); above CAUSAL_MAX a deterministic input is wrong
CAUSAL_TOL = 1e-5
CAUSAL_MAX = 1e-2


def _matrices(data):
    """(nnu, m, m) view of a (nnu, n, n) density-density or (nnu, n, n, n, n) product-basis array:
    the product basis as M[(ab), (dc)] = A[a, b, c, d], the order in which -A is a Gram matrix
    (A[a, b, c, d] couples c^dag_b c_a with c^dag_c c_d = (c^dag_d c_c)^dag)."""
    if data.ndim == 5:
        n = data.shape[1]
        return np.swapaxes(data, 3, 4).reshape(len(data), n * n, n * n)
    return data


def _from_matrices(M, shape):
    if len(shape) == 5:
        n = shape[1]
        return np.swapaxes(M.reshape(len(M), n, n, n, n), 3, 4)
    return M


def _pair_basis(n):
    """Orthogonal (n*n, n*n): columns e_aa, (e_ab + e_ba) / sqrt 2, then (e_ab - e_ba) / sqrt 2 (a < b), the product
    basis split into pairs even and odd under a <-> b, which real orbitals never couple."""
    a, b = np.triu_indices(n, 1)
    O, d, k = np.zeros((n * n, n * n)), np.arange(n), n + np.arange(len(a))
    O[d * n + d, d] = 1.0
    O[a * n + b, k] = O[b * n + a, k] = O[a * n + b, k + len(a)] = np.sqrt(0.5)
    O[b * n + a, k + len(a)] = -np.sqrt(0.5)
    return O


def _dd(data):
    """The density-density block A[a, a, b, b] of a product-basis array, or the array itself."""
    if data.ndim == 5:
        a = np.arange(data.shape[1])
        return data[:, a[:, None], a[:, None], a[None, :], a[None, :]]
    return data


def causality_violation(A):
    r"""
    How far ``A`` (a Gf on a bosonic DLR Matsubara mesh) is from the causal form above, relative to
    max |A|: the largest over the nodes nu >= 0 of |Im A|, of the positive eigenvalues of A(i nu)
    (-A >= 0), and of the negative eigenvalues of A(i nu_{k+1}) - A(i nu_k) (-A decreases with |nu|),
    on the density-density block. 0 for a causal A. A fermionic A: the largest positive eigenvalue of A(tau) at
    its DLR tau nodes, relative to max |A(tau)|.
    """
    t, im, scale = _causality_terms([A])
    return max(float(t.max(initial=0.0)), float(np.abs(im).max(initial=0.0))) / max(float(scale[0]), 1e-300)


def _causality_terms(samples):
    """
    The conditions of ``causality_violation`` for each Gf of ``samples`` (one mesh), in the frames where those of
    the samples' mean are diagonal: linear in the sample, and for a single sample its eigenvalues. Returns, one row
    per sample, the terms that are <= 0 when causal, those that vanish when causal (Im A), and max |A|.
    """
    def along(H):
        u = np.linalg.eigh(H.mean(0))[1]
        return np.einsum("kai,jkab,kbi->jki", u.conj(), H, u).real.reshape(len(H), -1)

    if str(samples[0].mesh.statistic) == "Fermion":
        T = np.array([make_gf_dlr_imtime(make_gf_dlr(g)).data for g in samples])
        H = 0.5 * (T + np.conj(np.swapaxes(T, -1, -2)))
        return along(H), np.zeros((len(T), 0)), np.abs(T).max(axis=(1, 2, 3))
    nu = np.array([complex(w).imag for w in samples[0].mesh])
    pos = np.flatnonzero(nu >= 0)[np.argsort(nu[nu >= 0])]
    D = np.array([_dd(g.data)[pos] for g in samples])
    H = 0.5 * (D + np.conj(np.swapaxes(D, -1, -2))).real
    t = along(H) if H.shape[1] < 2 else np.concatenate([along(H), -along(np.diff(H, axis=1))], axis=1)
    return t, D.imag.reshape(len(D), -1), np.abs(D).reshape(len(D), -1).max(axis=1)


def causality_significance(samples):
    r"""
    Whether independent estimates ``samples`` of one causal quantity (Gfs on one DLR mesh, at least two) violate
    causality beyond their noise. Each condition of ``causality_violation``, taken in the frames where the mean's
    are diagonal, is linear in the data: its value for the mean is the mean of its values, and their spread over
    the samples its standard error, so on the causal boundary it is a Student t with n - 1 degrees of freedom. The
    largest t among the conditions the mean violates beyond the mesh's eps is compared with the one-sided 3-sigma
    level, Bonferroni-corrected over every condition with a spread (an Im part counted twice: it is two-sided; one
    without spread is deterministic, and its t infinite when violated). The violation itself, a maximum over many
    conditions, grows with their number on pure noise and has no error bar.

    Returns
    -------
    (float, float, float)
        The mean's ``causality_violation``, the largest t, and its critical value.
    """
    from scipy.stats import norm, t as student_t
    n, mean = len(samples), samples[0].copy()
    mean.data[:] = np.mean([g.data for g in samples], axis=0)
    t, im, scale = _causality_terms(list(samples) + [mean])
    excess = np.concatenate([t[-1], np.abs(im[-1])])
    se = np.concatenate([t[:-1], im[:-1]], axis=1).std(axis=0, ddof=1) / np.sqrt(n)
    z = np.divide(excess, se, out=np.full_like(excess, np.inf), where=se > 0)
    z[excess <= mean.mesh.eps * scale[-1]] = 0.0
    tests = max(int((se[:t.shape[1]] > 0).sum() + 2 * (se[t.shape[1]:] > 0).sum()), 1)
    critical = student_t.isf(norm.sf(3.0) / tests, n - 1)
    return causality_violation(mean), float(z.max()), float(critical)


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
        raise ImportError("the causal projection of GW+EDMFT requires adapol's PSD pole-weight fit (branch coqui of "
                          "flatironinstitute/adapol, on 402b35f) and cvxpy") from e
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
    app_log(1, f"Causal projection: {name} violation {before:.2e} -> {after:.2e}, "
               f"max |change| / max |A| {float(np.abs(fit.data - A.data).max() / np.abs(A.data).max()):.2e}\n")
    if after > CAUSAL_TOL:
        raise RuntimeError(f"causal_projection: {name} is still not causal after the causal projection "
                           f"(violation {after:.2e} > {CAUSAL_TOL:.0e})")
    return fit, before


def causal_guard(A, name):
    """
    ``causal_projection`` of a deterministic ``A`` (no sampling noise): raises RuntimeError if the violation exceeds
    ``CAUSAL_MAX`` (a wrong input is not projected).
    """
    before = causality_violation(A)
    if before > CAUSAL_MAX:
        raise RuntimeError(f"causal_guard: {name} violates causality by {before:.2e} > {CAUSAL_MAX:.0e}, "
                           "beyond noise: the input is wrong and is not projected")
    return causal_projection(A, name)[0]
