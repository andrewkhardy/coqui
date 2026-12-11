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
The causality guard of the bosonic quantities of GW+EDMFT (W_loc - V, Pi_imp; U = Weiss - V is only measured).

Each is, when causal, a particle-hole symmetric bosonic response of one sign,

    A(i nu) = - int_0^inf dw B(w) 2w / (w^2 + nu^2),   B(w) >= 0 (a matrix),

i.e. a sum of poles R_p / (i nu - p) with sign(p) R_p >= 0: -(W_loc - V) = V chi V and
-(U - V) are screening (chi >= 0), and Pi_imp = -chi_irr. The guard checks that form on the DLR
nodes and, only when it fails, projects onto it: the TRIQS bosonic DLR expansion
A(i nu) = sum_{w_l != 0} c_l tanh(beta w_l / 2) / (i nu - w_l) - (beta/2) c_0 delta_{nu,0} is
compressed to few poles (adapol.approx_sop_tol), each residue is projected onto its causal cone
(Hermitian part, eigenvalues of sign(p) R clipped at 0; c_0 >= 0), and A is rebuilt on the same nodes.
"""
import numpy as np
import triqs.utility.mpi as mpi
from triqs.gfs import make_gf_dlr
from coqui import app_log

# a violation (relative to max |A|) above CAUSAL_TOL fires the projection; above CAUSAL_MAX it is an input error, not noise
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
    on the density-density block. 0 for a causal A.
    """
    nu = np.array([complex(w).imag for w in A.mesh])
    D = _dd(A.data)[nu >= 0][np.argsort(nu[nu >= 0])]
    scale = max(float(np.abs(D).max()), 1e-300)
    H = 0.5 * (D + np.conj(np.swapaxes(D, -1, -2))).real
    v = max(float(np.abs(D.imag).max()), float(np.linalg.eigvalsh(H).max()))
    if len(H) > 1:
        v = max(v, -float(np.linalg.eigvalsh(np.diff(H, axis=0)).min()))
    return max(v, 0.0) / scale


def causal_fit(A, violation):
    """
    The causal projection of ``A`` (see the module docstring), on A's mesh; ``violation`` is A's
    ``causality_violation``.

    TRIQS's bosonic DLR coefficients c_l are those of A(tau) = -sum_l c_l K(tau, w_l) with the
    fermionic kernel K(tau, w) = e^{-w tau} / (1 + e^{-beta w}), which adapol compresses
    (``approx_sop_tol`` on its fermionic sampling grid, where the w = 0 node is regular) to
    A(tau) = -sum_q s_q K(tau, q). At the bosonic frequencies a term is
    s_q tanh(beta q / 2) / (i nu - q) (-beta s_q / 2 delta_{nu,0} at q = 0), so A is causal exactly
    when every s_q is positive semidefinite: each s_q is replaced by its PSD part (Hermitian,
    eigenvalues clipped at 0). The compression tolerance starts at the larger of the mesh's eps and the
    violation (relative: A is known no better) and is raised tenfold until adapol meets it, up to 10%.
    """
    try:
        from adapol import approx_sop_tol
    except ImportError as e:
        raise ImportError("the causal projection of a bosonic quantity of GW+EDMFT requires adapol >= 0.2 "
                          "(https://github.com/flatironinstitute/adapol); install it to continue.") from e
    beta = A.mesh.beta
    coef = make_gf_dlr(A)
    w = np.array([x.value for x in coef.mesh]) / beta
    C = _matrices(coef.data)
    scale = float(np.abs(A.data).max())
    tol = max(A.mesh.eps, violation) * scale
    while True:
        try:
            poles, residues, _ = approx_sop_tol(w, C, tol, beta)
            break
        except (ValueError, AssertionError, np.linalg.LinAlgError):
            tol *= 10
            if tol > 0.1 * scale:
                raise RuntimeError("causal_fit: adapol found no pole compression within 10% of the data")
    z = np.array([complex(x) for x in A.mesh])
    M = np.zeros((len(z),) + C.shape[1:], dtype=complex)
    for q, S in zip(poles.real, residues):
        e, v = np.linalg.eigh(0.5 * (S + S.conj().T))
        S = (v * np.clip(e, 0.0, None)) @ v.conj().T
        if abs(q) * beta > 1e-10:
            M += np.tanh(beta * q / 2) / (z[:, None, None] - q) * S
        else:
            M[np.argmin(np.abs(z))] += -(beta / 2) * S
    out = A.copy()
    out.data[:] = _from_matrices(M.real.astype(complex), A.data.shape)
    return out


def causal_guard(A, name, extra_violation=None):
    """
    ``A`` itself if it is causal (``causality_violation`` and ``extra_violation`` at most
    ``CAUSAL_TOL``), else its causal projection (``causal_fit``, on the master rank, broadcast), with
    log lines naming the quantity, the violation before and after and the size of the change. Raises
    RuntimeError if the violation exceeds ``CAUSAL_MAX`` (a wrong input is not projected) or the
    projection is still not causal, ImportError if adapol is needed and missing.

    Parameters
    ----------
    A : Gf on a bosonic DLR Matsubara mesh, target (n, n) or (n, n, n, n) (product basis)
    name : str
    extra_violation : callable, optional
        A further condition ``Gf -> float``, violated above ``CAUSAL_TOL``.
    """
    def violation(X):
        return max(causality_violation(X), 0.0 if extra_violation is None else extra_violation(X))

    before = violation(A)
    if before <= CAUSAL_TOL:
        return A
    app_log(1, f"Causality guard: {name} violates causality by {before:.2e} (relative)\n")
    if before > CAUSAL_MAX:
        raise RuntimeError(f"causal_guard: {name} violates causality by {before:.2e} > {CAUSAL_MAX:.0e}, "
                           "beyond noise: the input is wrong and is not projected")
    fit = causal_fit(A, before) if mpi.is_master_node() else None
    fit = mpi.bcast(fit)
    after = violation(fit)
    app_log(1, f"Causality guard: {name} after the causal projection {after:.2e}, "
               f"max |change| {float(np.abs(fit.data - A.data).max()):.2e} Ha\n")
    if after > CAUSAL_TOL:
        raise RuntimeError(f"causal_guard: {name} is still not causal after the causal projection "
                           f"(violation {after:.2e} > {CAUSAL_TOL:.0e})")
    return fit
