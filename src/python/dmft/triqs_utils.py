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
Utility functions for TRIQS interface to EDMFT.

This module provides helper routines that facilitate the conversion and
manipulation of data between CoQuí and the TRIQS ecosystem in the context
of EDMFT, including:

- Constructing TRIQS Green’s functions (Gf, BlockGf, Block2Gf) from raw data
  such as Weiss fields, hybridization functions, and interaction tensors.
- Handling mappings between orbital subspaces, solver structures, and block
  Green’s functions.
- Extracting and reducing interaction tensors (e.g. to Hubbard–Kanamori form).
- Enforcing density–density or real-Hamiltonian approximations as required by
  TRIQS solvers (e.g. CT-SEG).
- Miscellaneous utilities for mesh handling, and TRIQS container construction.

Dependencies
------------
This module relies on the TRIQS ecosystem, in particular:
- `triqs.gfs` for Green’s function containers and operations
- `triqs.operators` for operator algebra
- `triqs.utility.mpi` for parallelism
"""
import numpy as np
from itertools import product

from triqs.gfs import Gf, make_gf_dlr, BlockGf, MeshDLR, MeshDLRImFreq
from triqs.mesh import MatsubaraFreq
from triqs.operators import Operator, c_dag, c, util
from triqs.operators.util.extractors import block_matrix_from_op, extract_U_dict2, dict_to_matrix
from coqui import app_log


def get_c_to_solver_mapping(solver_struct):
    # Ex: 
    # C space = [ ('up', nbnd), ('down', nbnd) ]
    # solver  = [ ('up_0', a), ('up_1', b), ('down_0', a), ('down_1', b) ]
    #             where a + b = nbnd
    c_to_solver = {}
    o1_up, o1_dn = 0, 0
    for blk_name, blk_dim in solver_struct:
        if blk_name[:2] == "up":
            for i in range(blk_dim):
                c_to_solver[("up", i+o1_up)] = (blk_name, i)
            o1_up += blk_dim
        else:
            for i in range(blk_dim):
                c_to_solver[("down", i+o1_dn)] = (blk_name, i)
            o1_dn += blk_dim

    return c_to_solver


def v_pb_to_triqs_notation(v_pb_ijkl):
    # v_pb_ijkl <-> c^dag_j c^dag_k c_l c_i
    # v_triqs_jkil  <-> c^dag_j c^dag_k c_l c_i
    v_triqs_jkil = v_pb_ijkl.transpose(1, 2, 0, 3).copy()
    return v_triqs_jkil


def make_slater(tau_names, dim_gamma, V, force_real=True):
    r"""
    The general interaction of an impurity from its four-index tensor, ModEST's ``make_slater`` with the
    tensor in place of (U, J):

    .. math::
        H_{int} = \frac{1}{2}\sum_{abcd,\sigma\sigma'} V_{abcd}\, c^\dagger_{b\sigma} c^\dagger_{c\sigma'}
        c_{d\sigma'} c_{a\sigma}.

    One tensor for every spin pair, so the operator is SU(2) invariant for any V.

    Parameters
    ----------
    tau_names : list of str
        The spin names, ``["up", "down"]``.
    dim_gamma : list of int
        The sizes of the impurity's blocks gamma: the operators are ``c(f"{tau}_{gamma}", i)``, orbital
        ``sum(dim_gamma[:gamma]) + i`` of ``V`` (ModEST's layout).
    V : ndarray (n, n, n, n)
        The interaction, product basis, n = ``sum(dim_gamma)``.
    force_real : bool
        Drop the imaginary part of ``V``. Default ``True``.

    Returns
    -------
    triqs.operators.Operator
    """
    V = np.asarray(V.real if force_real else V)
    if V.shape[-1] != sum(dim_gamma):
        raise ValueError(f"make_slater: V has {V.shape[-1]} orbitals, dim_gamma {list(dim_gamma)} {sum(dim_gamma)}")
    structure = {(t, sum(dim_gamma[:g]) + i): (f"{t}_{g}", i)
                 for t in tau_names for g, d in enumerate(dim_gamma) for i in range(d)}
    return util.h_int_slater(list(tau_names), V.shape[-1], v_pb_to_triqs_notation(V),
                             map_operator_structure=structure)


def make_kanamori(tau_names, dim_gamma, V, spin_flip=True, pair_hopping=True, force_real=True):
    """
    The Kanamori part of ``make_slater(tau_names, dim_gamma, V)``, ModEST's ``make_kanamori`` with the tensor
    in place of (U, U', J): its density-density, spin-flip and pair-hopping terms, each with its own element
    of V. At U_aaaa = U, U_aabb = U', U_abba = U_abab = J it is ``triqs_modest.make_kanamori(..., U, U', J)``.
    SU(2) invariant for any V with ``spin_flip`` (the spin flip and the same-spin exchange share one element);
    without it, not.
    Parameters as ``make_slater``; ``spin_flip``, ``pair_hopping`` keep those terms (default ``True``).
    """
    kinds = {"density"} | ({"spin_flip"} if spin_flip else set()) | ({"pair_hopping"} if pair_hopping else set())
    return _keep_terms(make_slater(tau_names, dim_gamma, V, force_real), kinds, "make_kanamori")


def make_density_density(tau_names, dim_gamma, V, force_real=True):
    """
    The density-density part of ``make_slater(tau_names, dim_gamma, V)``, ModEST's ``make_density_density``
    with the tensor in place of (U, U', J): opposite spins V_aabb, same spins V_aabb - V_abab. Not SU(2)
    invariant where V has exchange (it drops the spin flip). Parameters as ``make_slater``.
    """
    return _keep_terms(make_slater(tau_names, dim_gamma, V, force_real), {"density"}, "make_density_density")


def _term_kind(term):
    """density, spin_flip, pair_hopping or other: one c+ c+ c c monomial of a normal-ordered operator, by the
    orbitals (block without its spin prefix, index) and spins it creates and destroys."""
    ops = [(b, i) for _, (b, i) in term]
    orb = [(b.partition("_")[2], i) for b, i in ops]
    if sorted(ops[:2]) == sorted(ops[2:]):
        return "density"
    if orb[0] != orb[1] and sorted(orb[:2]) == sorted(orb[2:]):
        return "spin_flip"
    if orb[0] == orb[1] and orb[2] == orb[3]:
        return "pair_hopping"
    return "other"


def _keep_terms(op, kinds, name):
    """The terms of `op` of the given kinds (``_term_kind``); logs the largest one dropped."""
    kept, dropped = Operator(), 0.0
    for term, coef in op:
        if len(term) == 4 and _term_kind(term) in kinds:
            mono = Operator(coef)
            for dag, (b, i) in term:
                mono = mono * (c_dag(b, i) if dag else c(b, i))
            kept += mono
        else:
            dropped = max(dropped, abs(coef))
    app_log(2, f"{name}: largest term dropped {dropped:.2e} Ha")
    return kept


def blk_h0_to_h0_operator(blk_h0, gf_struct, force_real=True):
    h_loc0_mat = {block : blk_h0[ibl].real if force_real else blk_h0[ibl] for ibl, (block, _) in enumerate(gf_struct) }
    c_dag_vec  = {block : np.matrix([[c_dag(block, o) for o in range(bl_size)]]) for block, bl_size in gf_struct }
    c_vec      = {block : np.matrix([[c(block, o) for o in range(bl_size)]]) for block, bl_size in gf_struct }
    return sum(c_dag_vec[block]*h_loc0_mat[block]*c_vec[block].T for block, bl_size in gf_struct)[0,0]



def gf_dlr_from_ir(a_ir, iaft, mesh):
    """
    An array on the IAFT Matsubara mesh as a ``Gf`` on the DLR Matsubara mesh ``mesh``, by the IAFT
    interpolation (exact within the IAFT's eps). Fermions: ``a_ir`` on the full mesh
    ``(nw_f,) + target_shape``; bosons: on its non-negative half ``(nw_b_half,) + target_shape``
    (particle-hole symmetric, as CoQuí keeps W and Pi).
    """
    idx = np.array([w.index for w in mesh])
    g = Gf(mesh=mesh, target_shape=a_ir.shape[1:])
    if mesh.statistic == 'Fermion':
        g.data[:] = iaft.w_interpolate(a_ir, idx, stats='f', phys_notation=True)
    else:
        g.data[:] = iaft.w_interpolate_phsym(a_ir, idx, stats='b', phys_notation=True)
    return g


def eval_on_points(g, n, stat, beta):
    """
    A Green's function on a DLR Matsubara mesh (or its DLR coefficients) at Matsubara integers.

    Parameters
    ----------
    g : triqs.gfs.Gf or BlockGf
        On ``MeshDLRImFreq`` or ``MeshDLR``; a ``BlockGf`` gives a list in block order.
    n : array of int
        Matsubara integers in CoQuí's convention ``iw = n pi / beta`` (odd for fermions, even for
        bosons), e.g. ``iaft.wn_mesh('f')``.
    stat : {"Fermion", "Boson"}
    beta : float

    Returns
    -------
    np.ndarray, shape ``(len(n),) + target_shape``, complex (or a list of them).
    """
    if isinstance(g, BlockGf):
        return [eval_on_points(gb, n, stat, beta) for _, gb in g]
    gd = g if isinstance(g.mesh, MeshDLR) else make_gf_dlr(g)
    n = np.asarray(n, dtype=np.int64)
    k = (n - 1) // 2 if stat == "Fermion" else n // 2
    out = np.empty((len(n),) + tuple(g.target_shape), dtype=complex)
    for i, kk in enumerate(k):
        out[i] = gd(MatsubaraFreq(int(kk), beta, stat))
    return out


def gf_dlr_to_ir(gf_dlr, iaft):
    """
    A DLR Green's function (``Gf`` or ``BlockGf`` on a DLR mesh) at the points of the IAFT mesh of its
    statistics, as an array ``(nw,) + target_shape`` (a list of them for a ``BlockGf``). The gf is
    not symmetrized here; call ``make_hermitian`` externally if needed.
    """
    if not isinstance(gf_dlr, (Gf, BlockGf)):
        raise ValueError(f"gf_dlr_to_ir: Invalid type of gf_dlr")
    stats = 'b' if gf_dlr.mesh.statistic == 'Boson' else 'f'
    return eval_on_points(gf_dlr, iaft.wn_mesh(stats=stats), gf_dlr.mesh.statistic, gf_dlr.mesh.beta)


def gf_dlr_to_ir_phsym(gf_dlr, iaft):
    """
    A bosonic DLR ``Gf`` at the non-negative half of the IAFT bosonic mesh, as an array
    ``(nw_b_pos,) + target_shape``.
    """
    assert gf_dlr.mesh.statistic == "Boson", (
        "gf_dlr_to_ir_phsym: Gf statistics must be Boson"
    )
    return eval_on_points(gf_dlr, iaft.wn_mesh(stats='b', positive_only=True), "Boson", gf_dlr.mesh.beta)


def blk_gf_to_blk_arr(block_gf):
    blk_array = []
    for blk_name, gf in block_gf:
        blk_array.append(gf.data[:])
    return blk_array


def blk_gf_to_arr(block_gf, gf_struct):
    blk_array = blk_gf_to_blk_arr(block_gf)
    return blk_arr_to_arr(blk_array, gf_struct)


def blk_gf_to_gf(blk_gf, gf_struct):
    arr = blk_gf_to_arr(blk_gf, gf_struct)
    target_shape = arr.shape[1:]
    gf = Gf(mesh = blk_gf.mesh, target_shape=target_shape)
    gf.data[:] = arr
    return gf


def blk_arr_to_arr(blk_array, gf_struct):
    """
    Convert a list of spin/orbital block arrays into a single dense array.

    Parameters
    ----------
    blk_array : list of ndarray
        List of block data arrays. Each block corresponds to one entry in `gf_struct`,
        and all blocks must have the same leading dimensions (e.g. frequency, k-points).
        The last two dimensions of each block are the orbital indices for that block.
    gf_struct : list of (str, int)
        Structure definition for the blocks. Each element is a tuple `(block_name, dim)`,
        where `block_name` is a string like `"up_0"`, `"down_1"`, and `dim` is the orbital
        dimension of that block.

    Returns
    -------
    array : ndarray
        Combined dense array with shape
        ``arr_shape[:-2] + (nspin, n_orb, n_orb)``,
        where `arr_shape` is the shape of the first element of `blk_array`.
        The extra dimension `nspin` is the number of spin blocks (e.g. 2 for "up"/"down"),
        and `n_orb` is the total number of orbitals per spin.
        Each block from `blk_array` is placed into the correct slice of the full array
        according to `gf_struct`.

    Notes
    -----
    - Spin blocks are identified by the prefix of `block_name` before the underscore
      (e.g. `"up"` in `"up_0"`).
    - Orbital sub-blocks are placed contiguously along the orbital axes, with offsets
      determined by the cumulative dimensions of the blocks.
    - Assumes each spin has the same total orbital count; raises if not.
    """

    if blk_array is None:
        return None

    assert len(blk_array) == len(gf_struct),  (
        f"Inconistent number of blocks between block_array ({len(blk_array)}) "
        f"and gf_struct ({len(gf_struct)})."
    )

    spin_blk = []
    for name, _ in gf_struct:
        spin = name.split('_', 1)[0]
        if spin not in spin_blk:
            spin_blk.append(spin)
    spin_to_idx = {s: i for i, s in enumerate(spin_blk)}
    nspin = len(spin_blk)

    # Compute per-spin orbital totals and validate they match
    per_spin_counts = {s: 0 for s in spin_blk}
    for name, dim in gf_struct:
        s = name.split('_', 1)[0]
        per_spin_counts[s] += dim
    counts = set(per_spin_counts.values())
    assert len(counts) == 1, (
        "Per-spin orbital totals must match across spins; got "
        f"{per_spin_counts}"
    )
    n_orb = counts.pop()

    # Infer leading shape/dtype from first block
    arr_shape = blk_array[0].shape
    leading_shape = arr_shape[:-2]

    # Allocate dense array
    array = np.zeros(leading_shape+(nspin, n_orb, n_orb), dtype=blk_array[0].dtype)
    
    # Fill with block data
    offsets = [0] * nspin
    for (blk_name, dim), blk_data in zip(gf_struct, blk_array):
        s_name = blk_name.split('_', 1)[0]
        s = spin_to_idx[s_name]

        assert blk_data.shape[:-2] == leading_shape, (
            f"Leading dims mismatch for block {blk_name}: "
            f"{blk_data.shape[:-2]} vs {leading_shape}"
        )

        start, stop = offsets[s], offsets[s]+dim
        array[..., s, start:stop, start:stop] = blk_data
        offsets[s] += dim

    return array


def arr_to_blk_arr(array, gf_struct):
    """
    Convert a dense array into a list of spin/orbital block arrays per `gf_struct`.

    Parameters
    ----------
    array : ndarray
        Dense data with shape: leading_shape + (nspin, n_orb, n_orb).
    gf_struct : list[tuple[str, int]]
        List of (block_name, dim), e.g. [("up_0", d0), ("up_1", d1), ("down_0", d2), ...].
        The spin label is the prefix before the first underscore.

    Returns
    -------
    blk_array : list of ndarray
        Blocks in the same order as `gf_struct`. Each has shape: leading_shape + (dim, dim).

    Raises
    ------
    AssertionError
        If shapes are inconsistent with `gf_struct` or per-spin orbital totals
        do not match the dense array’s orbital size.
    """
    assert array.ndim >= 3, "array must have at least 3 dimensions (…, nspin, n_orb, n_orb)"
    leading_shape = array.shape[:-3]
    nspin, n_orb_0, n_orb_1 = array.shape[-3:]
    assert n_orb_0 == n_orb_1, f"Last two dims must be square; got {(n_orb_0, n_orb_1)}"

    # Preserve spin order as first seen in gf_struct
    spin_blk = []
    for name, _ in gf_struct:
        s = name.split('_', 1)[0]
        if s not in spin_blk:
            spin_blk.append(s)
    assert len(spin_blk) == nspin, (
        f"Spin count mismatch: array has {nspin}, gf_struct implies {len(spin_blk)}"
    )
    spin_to_idx = {s: i for i, s in enumerate(spin_blk)}

    # Check per-spin total orbitals vs array
    per_spin_counts = {s: 0 for s in spin_blk}
    for name, dim in gf_struct:
        s = name.split('_', 1)[0]
        per_spin_counts[s] += dim
    totals = set(per_spin_counts.values())
    assert len(totals) == 1 and totals.pop() == n_orb_0, (
        "Per-spin orbital totals must match the dense array's orbital size; "
        f"got per-spin {per_spin_counts}, array n_orb={n_orb_0}"
    )

    # Extract blocks
    offsets = [0] * nspin
    blk_array = []
    for blk_name, dim in gf_struct:
        s_name = blk_name.split('_', 1)[0]
        s = spin_to_idx[s_name]

        start, stop = offsets[s], offsets[s]+dim
        assert stop <= n_orb_0, (
            f"Block {blk_name} (dim={dim}) exceeds spin-orbital range "
            f"[{start}:{stop}) with n_orb={n_orb_0}"
        )

        blk_array.append(array[..., s, start:stop, start:stop].copy())
        offsets[s] += dim

    for s_idx, off in enumerate(offsets):
        assert off == n_orb_0, (
            f"Unused orbital slots remain for spin index {s_idx}: "
            f"filled {off} / {n_orb_0}"
        )

    return blk_array


def symmetrize_blk_mat(blk_mat, deg_blk):
    blk_mat_sym = blk_mat.copy()
    for i, blks in enumerate(deg_blk):
        blk_avg = np.sum(blk_mat[blks]) / len(blks)
        for b in blks:
            blk_mat_sym[b] = blk_avg
    return blk_mat_sym


def symmetrize_h0_op(h0_op, deg_blk, gf_struct):
    h0_blk_mat = block_matrix_from_op(h0_op, gf_struct)
    h0_blk_sym = symmetrize_blk_mat(h0_blk_mat, deg_blk)
    return blk_h0_to_h0_operator(h0_blk_sym, gf_struct)


def symmetrize_h_int_op(h_int_op, deg_blk, gf_struct):
    # extract the density-density Coulomb matrix U_dd
    u_dd = dict_to_matrix(extract_U_dict2(h_int_op), gf_struct=gf_struct)
    n_orb = u_dd.shape[0]//2

    for i, blks in enumerate(deg_blk):

        u_diag_buffer, u_offdiag_buffer, up_diag_buffer, up_offdiag_buffer = 0.0, 0.0, 0.0, 0.0
        diag_count, offdiag_count = 0, 0
        diag_count_prime, offdiag_count_prime = 0, 0

        # different treatment for same-spin and opposite-spin in case they are different
        for b1, b2 in product(blks, repeat=2):
            blk_name1, blk_name2 = gf_struct[b1][0], gf_struct[b2][0]
            spin1, orb_blk1 = blk_name1.split('_')
            spin2, orb_blk2 = blk_name2.split('_')

            # same spin
            if spin1 == spin2:
                if orb_blk1 == orb_blk2:
                    u_diag_buffer += u_dd[b1, b2]
                    diag_count += 1
                else:
                    u_offdiag_buffer += u_dd[b1, b2]
                    offdiag_count += 1
            else:
                if orb_blk1 == orb_blk2:
                    up_diag_buffer += u_dd[b1, b2]
                    diag_count_prime += 1
                else:
                    up_offdiag_buffer += u_dd[b1, b2]
                    offdiag_count_prime += 1

        for b1, b2 in product(blks, repeat=2):
            blk_name1, blk_name2 = gf_struct[b1][0], gf_struct[b2][0]
            spin1, orb_blk1 = blk_name1.split('_')
            spin2, orb_blk2 = blk_name2.split('_')

            if spin1 == spin2:
                if orb_blk1 == orb_blk2 and diag_count > 0:
                    u_dd[b1, b2] = u_diag_buffer / diag_count
                elif orb_blk1 != orb_blk2 and offdiag_count > 0:
                    u_dd[b1, b2] = u_offdiag_buffer / offdiag_count
            else:
                if orb_blk1 == orb_blk2 and diag_count_prime > 0:
                    u_dd[b1, b2] = up_diag_buffer / diag_count_prime
                elif orb_blk1 != orb_blk2 and offdiag_count_prime > 0:
                    u_dd[b1, b2] = up_offdiag_buffer / offdiag_count_prime
    
    c_to_solver = get_c_to_solver_mapping(gf_struct)
    U_same_spin = u_dd[:n_orb, :n_orb]
    U_opposite_spin = u_dd[:n_orb, n_orb:]
    h_int = util.h_int_density(['up', 'down'], n_orb, U=U_same_spin, Uprime=U_opposite_spin, 
                               map_operator_structure=c_to_solver)
    return h_int


def symmetrize_blk2_gf(u_iw_blk_gf2, deg_blk, gf_struct):
    u_iw_sym = u_iw_blk_gf2.copy()
    # 'up_0', 'up_1', 'dn_0', 'dn_1'
    for i, blks in enumerate(deg_blk):

        # same-spin, same-orbital blocks
        u_diag_buffer = u_iw_blk_gf2[gf_struct[blks[0]][0], gf_struct[blks[0]][0]].copy()
        u_diag_buffer << 0.0
        # opposite-spin, same-orbital blocks
        up_diag_buffer = u_diag_buffer.copy()
        # same-spin, off-diagonal orbital blocks
        u_offdiag_buffer = u_diag_buffer.copy()
        # opposite-spin, off-diagonal orbital blocks
        up_offdiag_buffer = u_diag_buffer.copy()
        diag_count, offdiag_count = 0, 0
        diag_count_prime, offdiag_count_prime = 0, 0

        # different treatment for same-spin and opposite-spin in case they are different
        for b1, b2 in product(blks, repeat=2):
            blk_name1, blk_name2 = gf_struct[b1][0], gf_struct[b2][0]
            spin1, orb_blk1 = blk_name1.split('_')
            spin2, orb_blk2 = blk_name2.split('_')

            # same spin
            if spin1 == spin2:
                if orb_blk1 == orb_blk2:
                    u_diag_buffer += u_iw_blk_gf2[blk_name1, blk_name2]
                    diag_count += 1
                else:
                    u_offdiag_buffer += u_iw_blk_gf2[blk_name1, blk_name2]
                    offdiag_count += 1
            else:
                if orb_blk1 == orb_blk2:
                    up_diag_buffer += u_iw_blk_gf2[blk_name1, blk_name2]
                    diag_count_prime += 1
                else:
                    up_offdiag_buffer += u_iw_blk_gf2[blk_name1, blk_name2]
                    offdiag_count_prime += 1

        for buffer, count in ((u_diag_buffer, diag_count), (up_diag_buffer, diag_count_prime),
                              (u_offdiag_buffer, offdiag_count), (up_offdiag_buffer, offdiag_count_prime)):
            if count > 0:
                buffer /= count

        for b1, b2 in product(blks, repeat=2):
            blk_name1, blk_name2 = gf_struct[b1][0], gf_struct[b2][0]
            spin1, orb_blk1 = blk_name1.split('_')
            spin2, orb_blk2 = blk_name2.split('_')

            if spin1 == spin2:
                if orb_blk1 == orb_blk2:
                    u_iw_sym[blk_name1, blk_name2] << u_diag_buffer
                else:
                    u_iw_sym[blk_name1, blk_name2] << u_offdiag_buffer
            else:
                if orb_blk1 == orb_blk2:
                    u_iw_sym[blk_name1, blk_name2] << up_diag_buffer
                else:
                    u_iw_sym[blk_name1, blk_name2] << up_offdiag_buffer

    return u_iw_sym


def dlr_meshes(beta, dlr_wmax, dlr_eps):
  """Symmetrized fermionic and bosonic DLR Matsubara meshes of the impurity problem."""
  mesh_f = MeshDLRImFreq(beta=beta, statistic='Fermion', w_max=dlr_wmax, eps=dlr_eps, symmetrize=True)
  mesh_b = MeshDLRImFreq(beta=beta, statistic='Boson', w_max=dlr_wmax, eps=dlr_eps, symmetrize=True)
  return mesh_f, mesh_b


def _outside_density_density(A_abcd, *, keep_exchange):
  """
  The largest element of a four-index interaction tensor outside its density-density part.

  Parameters
  ----------
  A_abcd : np.ndarray
      An interaction tensor of shape ``(..., norb, norb, norb, norb)`` in the product basis
      (``v_abcd`` or ``u_weiss_wabcd``).
  keep_exchange : bool
      Count the exchange elements ``A[a, b, b, a]`` as kept, as the density-density ``h_int``
      and the ``screen_j`` treatment of the retarded interaction do.

  Returns
  -------
  float
      ``max |A_abcd[..., a, b, c, d]|`` over the elements with ``a != b`` or ``c != d``,
      excluding the exchange elements when ``keep_exchange`` is set; 0 when nothing is dropped.
  """
  norb = A_abcd.shape[-1]
  a, b, c, d = np.indices((norb,) * 4)
  keep = (a == b) & (c == d)
  if keep_exchange:
    keep |= (a == d) & (b == c)
  dropped = A_abcd[..., ~keep]
  return float(np.abs(dropped).max()) if dropped.size else 0.0


