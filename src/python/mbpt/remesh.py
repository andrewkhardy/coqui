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

import h5py
import numpy as np
from h5 import HDFArchive

from ..utils.imag_axes_ft import IAFT
from ..utils.imag_axes_ft.iaft import _validate_grid_against_checkpoint

# tau-axis datasets of a Dyson scf iteration (fermionic); the rest of it carries no imaginary axis but the
# eps_inv_head_* diagnostics, which every GW iteration rewrites and nothing reads back
_TAU_F = ("G_tskij", "Sigma_tskij")
_DROPPED = ("eps_inv_head_t", "eps_inv_head_tq", "eps_inv_head_w", "eps_inv_head_wq")


def remesh_checkpoint(src, dst, iaft):
    """Write ``dst``, the last scf iteration of the checkpoint ``src`` on the imaginary-axis grid ``iaft``
    (same beta), so that ``run_gw(..., restart=True)`` continues it there: a restart takes its grid from
    the checkpoint, so this is how a converged run seeds one on another basis (IR -> DLR) or accuracy.

    G(tau) and Sigma(tau) are evaluated at the new tau nodes from src's own basis; F, the density matrix and
    mu are copied, as are ``system`` and ``mean_field``. Raises if either does not round-trip back to src's
    nodes to 1e-6 (relative to its largest element): weight outside the new grid's window misses by >= 1e-5,
    while a converged run's own noise (~1e-9 for IR) only seeds the first iteration, which rebuilds Sigma.
    Only src's fermionic grid is checked against the one rebuilt from its metadata: that is all it reads, and
    builds differ in the bosonic one (a symmetrized bosonic DLR grid has r + 2 nodes since cppdlr a492dfc).
    Returns that worst round-trip error."""
    old, meshes = IAFT._from_chkpt_metadata(src, verbose=False)
    _validate_grid_against_checkpoint(old, {k: m for k, m in meshes.items() if k.endswith('(fermion)')}, src)
    if not np.isclose(old.beta, iaft.beta, rtol=1e-14, atol=0):
        raise ValueError(f"remesh_checkpoint: beta {iaft.beta} differs from the checkpoint's {old.beta}")
    tau_old, tau_new = old.tau_mesh('f'), iaft.tau_mesh('f')
    tol = 1e-6
    with h5py.File(src, 'r') as f, h5py.File(dst, 'w') as g:
        n = int(f['scf/final_iter'][()])
        it = f[f'scf/iter{n}']
        unknown = set(it) - set(_TAU_F) - set(_DROPPED) - {'F_skij', 'Dm_skij', 'mu', 'greens_func_iteration',
                                                              'greens_func_source'}
        if unknown:
            raise ValueError(f"remesh_checkpoint: scf/iter{n} of {src} holds {sorted(unknown)}, whose axes it "
                             "does not know")
        for grp in ('system', 'mean_field'):
            f.copy(grp, g)
        g.create_group('scf')
        f.copy('scf/final_iter', g['scf'])
        g.create_group(f'scf/iter{n}')
        for name in set(it) - set(_TAU_F) - set(_DROPPED):
            f.copy(f'scf/iter{n}/{name}', g[f'scf/iter{n}'])
        Ot_old = {name: it[name][...].view(complex)[..., 0] for name in _TAU_F if name in it}
    worst = 0.0
    with HDFArchive(dst, 'a') as ar:
        iaft.save(ar)
        for name, Ot in Ot_old.items():
            Ot_new = old.tau_interpolate(Ot, tau_new, 'f')
            err = np.abs(iaft.tau_interpolate(Ot_new, tau_old, 'f') - Ot).max() / np.abs(Ot).max()
            if not err <= tol:
                raise RuntimeError(f"remesh_checkpoint: {name} round-trips to {err:.1e} of its largest element "
                                   f"(> {tol:.0e}): it has weight outside the new grid (wmax {iaft.wmax})")
            worst = max(worst, err)
            ar['scf'][f'iter{n}'][name] = Ot_new
    return worst
