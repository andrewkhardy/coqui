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
The lattice-side algebra of GW+EDMFT on CoQuí's IAFT arrays: product-basis conversions, the RPA
polarization and GW self-energy of the local Green's function (the double counting), the bosonic
Weiss field, and the embedding of the impurity results.
"""
import numpy as np
import itertools

import coqui.dmft as coqui_dmft
from coqui import app_log


def get_proj_info(modest_proj):
    return {'proj_mat': modest_proj.P_k[:,:,np.newaxis],
            'band_window': modest_proj.band_window[:1],
            'kpts_w90': modest_proj.kpts}


def chemistry_to_product_basis(A_abcd_chem):
    if A_abcd_chem.ndim < 4:
        raise ValueError("chemistry_to_product_basis: "
                         "A_abcd must have at least 4 dimensions (..., norb, norb, norb, norb).")
    n1, n2, n3, n4 = A_abcd_chem.shape[-4:]
    if not (n1 == n2 == n3 == n4):
        raise ValueError("The last four axes must have equal length (nbnd).")

    A_abcd_pb = np.swapaxes(A_abcd_chem, -3, -4)
    return A_abcd_pb


def product_basis_to_density_density(A_abcd):
    if A_abcd.ndim < 4:
        raise ValueError("A must have at least 4 dimensions.")
    n1, n2, n3, n4 = A_abcd.shape[-4:]
    if not (n1 == n2 == n3 == n4):
        raise ValueError("The last four axes must have equal length (nbnd).")

    lead_shape = A_abcd.shape[:-4]
    out_shape = lead_shape + (n1, n1)
    A_ab = np.zeros(out_shape, dtype=A_abcd.dtype)

    for a, b in itertools.product(range(n1), repeat=2):
        if lead_shape:  # with leading dims, e.g. (nw, norb, norb, norb, norb)
            A_ab[..., a, b] = A_abcd[..., a, a, b, b]
        else:           # no leading dims, just (norb, norb, norb, norb)
            A_ab[a, b] = A_abcd[a, a, b, b]

    return A_ab


def density_density_to_product_basis(A_ab):
    if A_ab.ndim < 2:
        raise ValueError("A_ab must have at least 2 dimensions (..., norb, norb).")

    n1, n2 = A_ab.shape[-2:]
    if n1 != n2:
        raise ValueError("Last two dimensions of A_ab must be equal (norb, norb).")

    lead_shape = A_ab.shape[:-2]
    out_shape = lead_shape + (n1, n1, n1, n1)
    A_abcd = np.zeros(out_shape, dtype=A_ab.dtype)

    # Iterate over orbital indices
    for a, b in itertools.product(range(n1), repeat=2):
        if lead_shape:  # with leading dims, e.g. (nw, norb, norb)
            A_abcd[..., a, a, b, b] = A_ab[..., a, b]
        else:           # no leading dims, just (norb, norb)
            A_abcd[a, a, b, b] = A_ab[a, b]

    return A_abcd


def dynamic_4idx_u_to_dd_basis(u_wabcd_pb, nspin=2, screen_j=False):
    """
    :param u_wabcd_pb: bosonic Weiss field in the product basis
    :param nspin:
    :param screen_j:
    :return:
    """
    nw, nbnd = u_wabcd_pb.shape[:2]
    U  = np.zeros((nw,nbnd,nbnd), dtype=u_wabcd_pb.dtype)      # matrix for same spin
    Uprime = np.zeros((nw,nbnd,nbnd), dtype=u_wabcd_pb.dtype)  # matrix for opposite spin
    for m in range(nbnd):
        for mp in range(nbnd):
            U[:,m,mp]  = u_wabcd_pb[:,m,m,mp,mp] - u_wabcd_pb[:,m,mp,mp,m]
            Uprime[:,m,mp] = u_wabcd_pb[:,m,m,mp,mp]

    if not screen_j:
        # set same-spin U = opposite-spin U
        U[:] = Uprime[:]
    else:
        # fill diagonals of same-spin U
        for m in range(nbnd):
            U[:,m,m] = Uprime[:,m,m]

    U_s1s2 = np.empty((nw, nspin, nspin, nbnd, nbnd), dtype=u_wabcd_pb.dtype)
    U_s1s2[:,0,0], U_s1s2[:,1,1] = U, U
    U_s1s2[:,0,1], U_s1s2[:,1,0] = Uprime, Uprime

    return U_s1s2


def compute_weiss_boson_w(V_abcd, W_wabcd, Pi_wabcd):
    """
    U(w) = W(w) [1 + Pi(w) W(w)]^-1 - V with W = V + W_wabcd (the bosonic Weiss field less V),
    as (nbnd^2, nbnd^2) matrices in the product basis at each frequency of the leading axis.
    """
    nbnd = V_abcd.shape[0]
    nbnd2 = nbnd*nbnd
    Wfull_pb = (W_wabcd + V_abcd[np.newaxis, ...]).reshape(-1,nbnd2,nbnd2)
    Pi_pb = Pi_wabcd.reshape(-1,nbnd2,nbnd2)

    # U(w) = W(w)[I + Pi(w)*W(w)]^{-1}
    U_pb = np.zeros(Wfull_pb.shape, dtype=Wfull_pb.dtype)
    for n, W in enumerate(Wfull_pb):
        X = np.eye(nbnd2) + Pi_pb[n] @ W
        cond = np.linalg.cond(X)
        if cond > 100: 
            app_log(1, f"WARNING: Large condition number for [I + Pi(w)*W(w)] = {cond} at n = {n}.")    
        U_pb[n] = W @ np.linalg.pinv(X)

    return U_pb.reshape(W_wabcd.shape) - V_abcd


def compute_weiss_boson_causal(V_abcd, W_wqabcd, Ur_wqabcd):
    """
    The causal (cavity) bosonic Weiss field (Chen, Petocchi, Werner, PRB 105, 085102, Eqs. 6-7),
    U = <W> - <W Pi> [<Pi> + <Pi W Pi>]^-1 <Pi W> with <.> the q average, from the lattice W(q) and the
    polarization W holds on the impurity, Pi(q) = Ur(q)^-1 - W(q)^-1 (Ur the weighted cRPA): with A = Ur^-1,

        U = <W> - <W A - 1> [<A (W - Ur) A>]^-1 <A W - 1>,

    = W_loc [1 + Pi W_loc]^-1 for a q-independent Pi, causal when every Ur(q) is. Product basis, on the pairs
    V couples (real orbitals: ab ~ ba). Returns the Weiss field (V included), (nw, n, n, n, n).
    """
    nw, nq, n = W_wqabcd.shape[:3]
    e, R = np.linalg.eigh(V_abcd.reshape(n * n, n * n))
    R = R[:, e > 1e-12 * e.max()]
    one = np.eye(R.shape[1])
    W = R.conj().T @ W_wqabcd.reshape(nw, nq, n * n, n * n) @ R
    A = np.linalg.inv(R.conj().T @ Ur_wqabcd.reshape(nw, nq, n * n, n * n) @ R)
    AW = A @ W
    U = W.mean(1) - ((W @ A).mean(1) - one) @ np.linalg.solve((AW @ A).mean(1) - A.mean(1), AW.mean(1) - one)
    return (R @ U @ R.conj().T).reshape(nw, n, n, n, n)


def eval_pi_rpa(G_tsab, *, density_only=False):
    nts, nspin, nbnd = G_tsab.shape[:3]
    nts_half = nts//2 if nts%2==0 else nts//2 + 1
    spin_factor = -2.0 if nspin == 1 else -1.0
    if not density_only:
        pi_t = np.zeros((nts_half, nbnd, nbnd, nbnd, nbnd), dtype=complex)
        for t in range(nts_half):
            mt = nts-t-1
            pi_t[t] += spin_factor * np.einsum(
                'sbd,sca->abcd',
                G_tsab[t], G_tsab[mt]
            )
    else:
        pi_t = np.zeros((nts_half, nbnd, nbnd), dtype=complex)
        for t in range(nts_half):
            mt = nts-t-1
            for s in range(nspin):
                for a, b in itertools.product(range(nbnd), repeat=2):
                    pi_t[t, a, b] += spin_factor * G_tsab[t, s, a, b] * G_tsab[mt, s, b, a]
    return pi_t


def eval_hf_dc(Dm_sab, V_abcd, U0_abcd):
    """
    Evaluate the Hartree and exchange contributions to the self-energy.

    Parameters:
    - Dm_sab: Density matrix in dimensions (spin, band, band).
    - V_abcd: Bare interaction on a product basis (band, band, band, band)
    - U0_abcd: Static screened interaction on a product basis (band, band, band, band)

    Returns:
    - Hartree-Fock potential for an impurity with dynamic interactions.
    """

    Vhf_sab = np.zeros(Dm_sab.shape, dtype=Dm_sab.dtype)

    # Hartree contribution
    spin_factor = 2.0 if Dm_sab.shape[0] == 1 else 1.0
    for s in range(Dm_sab.shape[0]):
        Vhf_sab += spin_factor * np.einsum('dc,bacd->ab', Dm_sab[s], U0_abcd)

    # Exchange contribution
    Vhf_sab -= np.einsum('sab,aibj->sij', Dm_sab, V_abcd)

    return Vhf_sab


def eval_gw_dc_t(G_tsab, W_tabcd):
    """
    Evaluate the GW self-energy contribution to the impurity Green's function.

    Parameters:
    - G_tsab: Impurity Green's function in time, spin, and band indices.
    - W_tabcd: Dynamic interaction on a product basis.

    Returns:
    - GW self-energy contribution to the impurity Green's function.
    """

    nts, nts_half = G_tsab.shape[0], W_tabcd.shape[0]
    sigma_tsab = np.zeros(G_tsab.shape, dtype=G_tsab.dtype)
    for t in range(nts_half):
        mt = nts-t-1
        sigma_tsab[t] = -1 * np.einsum('sab,aibj->sij', G_tsab[t], W_tabcd[t])
        if mt != t:
            sigma_tsab[mt] = -1 * np.einsum('sab,aibj->sij', G_tsab[mt], W_tabcd[t])

    return sigma_tsab


def solve_gw_dc(G_t, V, W_t, u_weiss_iw, iaft, density_only=True,
                *, gf_struct=None):
    # TODO density-density approximation to V and W_t
    dm = -iaft.tau_interpolate(G_t, iaft.beta, stats='f')[0]
    vhf_dc = eval_hf_dc(dm, V, u_weiss_iw[0]+V)
    
    sigma_dc_iw = iaft.tau_to_w(eval_gw_dc_t(G_t, W_t), stats='f')

    # (niw, norb, norb) if density_only else (niw, norb, norb, norb, norb)
    pi_dc_iw = iaft.tau_to_w_phsym(eval_pi_rpa(G_t, density_only=density_only), stats='b')

    if gf_struct is not None:
        # convert to block matrix format
        vhf_dc = coqui_dmft.arr_to_blk_arr(vhf_dc, gf_struct)
        sigma_dc_iw = coqui_dmft.arr_to_blk_arr(sigma_dc_iw, gf_struct)
        pi_dc_iw = [pi_dc_iw]

    return {
        "Sigma_infty_dc": vhf_dc,
        "Sigma_iw_dc_data": sigma_dc_iw,
        "Pi_iw_dc_data": pi_dc_iw
    }


def embed_impurities(embeding_1e, embeding_2e, impurity_results, spin_average=False):
    """
    Embed the impurity terms and their double counting into the local (Wannier) space:
    Sigma_imp, Sigma_dc (dynamic, IAFT mesh), their static parts, and Pi_imp, Pi_dc (returned in the
    product basis), from ``impurity_results`` (one dict of IAFT arrays per impurity). A density-density
    Pi (``(nw, n, n)``) is embedded through ``embeding_2e``; a full one (``(nw, n, n, n, n)``) is taken as
    it is, which holds when one impurity spans the correlated space in its own orbital order (checked
    by embedding a marker).
    """
    # A list of 3D arrays (w, i, j) with the length of the list = number of spins
    Sigma_imp_embed = embeding_1e.embed([ Res['Sigma_iw_data'] for Res in impurity_results ])
    Vhf_imp_embed   = embeding_1e.embed([ Res['Sigma_infty'] for Res in impurity_results ])

    # The same applied to the DC terms
    Sigma_dc_embed = embeding_1e.embed([ Res['Sigma_iw_dc_data'] for Res in impurity_results ])
    Vhf_dc_embed   = embeding_1e.embed([ Res['Sigma_infty_dc'] for Res in impurity_results ])

    if np.ndim(impurity_results[0]['Pi_iw_data'][0]) == 5:
        gf_struct = impurity_results[0]['gf_struct']
        n_spin = len({bl.split('_', 1)[0] for bl, _ in gf_struct})
        order = np.diag(np.arange(1.0, sum(size for _, size in gf_struct) // n_spin + 1))
        marker = coqui_dmft.arr_to_blk_arr(np.array([order] * n_spin), gf_struct)
        if embeding_1e.n_impurities != 1 or any(np.shape(m) != order.shape or not np.allclose(m, order)
                                                for m in embeding_1e.embed([marker])):
            raise NotImplementedError("embed_impurities: a full product-basis Pi needs one impurity spanning the "
                                      "correlated space in its own orbital order")
        Pi_imp_embed = np.asarray(impurity_results[0]['Pi_iw_data'][0])
        Pi_dc_embed = np.asarray(impurity_results[0]['Pi_iw_dc_data'][0])
    else:
        Pi_imp_embed = density_density_to_product_basis(embeding_2e.embed([ Res['Pi_iw_data'] for Res in impurity_results ])[0])
        Pi_dc_embed = density_density_to_product_basis(embeding_2e.embed([ Res['Pi_iw_dc_data'] for Res in impurity_results ])[0])

    #combine spins to a single array and add auxiliary impurity index
    Sigma_imp_embed = np.stack(Sigma_imp_embed, axis=1)[:,:,None]
    Sigma_dc_embed  = np.stack(Sigma_dc_embed, axis=1)[:,:,None]
    Vhf_imp_embed   = np.stack(Vhf_imp_embed, axis=0)[:,None]
    Vhf_dc_embed    = np.stack(Vhf_dc_embed, axis=0)[:,None]

    if spin_average:
        # Average over spin
        Sigma_imp_embed = np.sum(Sigma_imp_embed, axis=1)[:, None] * 0.5
        Sigma_dc_embed = np.sum(Sigma_dc_embed, axis=1)[:, None] * 0.5
        Vhf_imp_embed = np.sum(Vhf_imp_embed, axis=0)[None, :] * 0.5
        Vhf_dc_embed = np.sum(Vhf_dc_embed, axis=0)[None, :] * 0.5

    local_sigma_w = {'imp': Sigma_imp_embed, 'dc': Sigma_dc_embed}
    local_hf      = {'imp': Vhf_imp_embed, 'dc': Vhf_dc_embed}
    local_pi_w    = {'imp': Pi_imp_embed, 'dc': Pi_dc_embed}

    return local_sigma_w, local_hf, local_pi_w


def hubbard_kanamori_coulomb(V_abcd):
    n_orb = V_abcd.shape[0]
    U, Up, J_pair, J_spin = 0.0, 0.0, 0.0, 0.0

    # intra-orbital U
    for i in range(n_orb):
        U += V_abcd[i, i, i, i]
    U /= n_orb

    if n_orb == 1:
        return U, Up, J_pair, J_spin

    # inter-orbital U
    for i in range(n_orb):
        for j in range(i+1, n_orb):
            if i != j:
                Up += V_abcd[i, i, j, j]
    Up /= (n_orb * (n_orb - 1)) / 2

    # Hund's coupling J: pair-hopping
    for i in range(n_orb):
        for j in range(i+1, n_orb):
            if i != j:
                J_pair += V_abcd[i, j, i, j]
    J_pair /= (n_orb * (n_orb - 1)) / 2

    # Hund's coupling J: spin-flip
    for i in range(n_orb):
        for j in range(i+1, n_orb):
            if i != j:
                J_spin += V_abcd[i, j, j, i]
    J_spin /= (n_orb * (n_orb - 1)) / 2

    if U.imag > 1e-8:
        app_log(1, f"Warning: complex value encountered in intra-orbital U.imag = {U.imag}.")
    if Up.imag > 1e-8:
        app_log(1, f"Warning: complex value encountered in inter-orbital U.imag = {Up.imag}.")
    if J_pair.imag > 1e-8:
        app_log(1, f"Warning: complex value encountered in pair-hopping J.imag = {J_pair.imag}.")
    if J_spin.imag > 1e-8:
        app_log(1, f"Warning: complex value encountered in spin-flip J.imag = {J_spin.imag}.")

    return U.real, Up.real, J_pair.real, J_spin.real


def make_hermitian(g_wIij):
    if isinstance(g_wIij, list):
        return [_make_hermitian(g) for g in g_wIij]
    else:
        return _make_hermitian(g_wIij)

def _make_hermitian(g_wIij):
    # This function assume g_wIij live on the Matsubara frequencies defined in IAFT. 
    # This is dangerous without proper checks. 
    g_wIij_herm = g_wIij.copy()
    if g_wIij.ndim == 1:
        g_wIij_herm = g_wIij_herm[:, None, None]
    elif g_wIij.ndim == 2:
        g_wIij_herm = g_wIij_herm[:, :, None, None]
    elif g_wIij.ndim == 3:
        g_wIij_herm = g_wIij_herm[:, None]
    else:
        raise ValueError("make_hermitian: g_wIij must have 1, 2, or 3 dimensions.")

    nw, nbnd = g_wIij_herm.shape[0], g_wIij_herm.shape[2]
    if g_wIij_herm.shape[3] != nbnd:
        raise ValueError("make_hermitian: The last two dimensions of g_wIij must be square (nbnd, nbnd).")

    for n_neg in range(nw//2+nw%2):
        n_pos = nw - 1 - n_neg
        if n_pos == n_neg:
            continue
        for I in range(g_wIij_herm.shape[1]):
            g_wIij_herm[n_pos,I] = 0.5 * (g_wIij_herm[n_pos,I] + g_wIij_herm[n_neg,I].conj().T)
            g_wIij_herm[n_neg,I] = g_wIij_herm[n_pos,I].conj().T
    
    return g_wIij_herm.reshape(g_wIij.shape)