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

import os
import tempfile

import h5py
import numpy as np
import pytest
from h5 import HDFArchive

from coqui.mbpt import remesh_checkpoint
from coqui.utils.imag_axes_ft import IAFT

BETA, N = 20.0, 3


def poles(tau, eps):
    """(nt, 1, 1, n, n) fermionic G(tau) of poles eps (k, n), exact."""
    g = -np.exp(-np.outer(tau, eps).reshape(len(tau), *eps.shape)) / (1 + np.exp(-BETA * eps))
    return (g[:, None, None, :, :] * (1 + 0.5j)).astype(complex)


def write_chkpt(path, ft, eps):
    with HDFArchive(path, 'w') as ar:
        ft.save(ar)
        ar.create_group('system')
        ar['system']['H0_skij'] = np.eye(N)[None, None].astype(complex)
        ar.create_group('mean_field')
        ar['mean_field']['eigvals'] = np.arange(N, dtype=float)
        ar.create_group('scf')
        ar['scf']['final_iter'] = 3
        ar['scf'].create_group('iter3')
        it = ar['scf']['iter3']
        it['F_skij'] = 0.1j * np.ones((1, 1, N, N))
        it['Dm_skij'] = np.eye(N)[None, None].astype(complex)
        it['mu'] = 0.25
        it['G_tskij'] = poles(ft.tau_mesh('f'), eps)
        it['Sigma_tskij'] = 0.3 * poles(ft.tau_mesh('f'), eps[::-1])
        it['eps_inv_head_t'] = np.ones(ft.nt_b // 2 + 1, dtype=complex)


@pytest.mark.parametrize("src", [dict(basis="ir", prec="high"), dict(basis="dlr", prec="high")])
def test_remesh_onto_dlr(src):
    """IR and DLR (eps 1e-13) checkpoints onto DLR at eps 1e-15: G and Sigma equal the exact pole sums at
    the new nodes, the rest is copied, the eps_inv_head diagnostics are dropped, and the stored grid loads back,
    with beta and wmax as the doubles C++ read_iaft reads, even when given as integers."""
    eps = np.array([[-3.0, 0.4, 2.5], [-1.0, 0.05, 7.0], [0.9, -6.0, 0.2]])
    old, new = IAFT(BETA, 10.0, verbose=False, **src), IAFT(int(BETA), 10, eps=1e-15, basis="dlr", verbose=False)
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.mbpt.h5"), os.path.join(d, "b.mbpt.h5")
        write_chkpt(a, old, eps)
        err = remesh_checkpoint(a, b, new)
        assert err < 1e-12
        assert IAFT.from_coqui_chkpt(b, verbose=False) == new
        with HDFArchive(b, 'r') as ar:
            it = ar['scf']['iter3']
            tau = new.tau_mesh('f')
            assert ar['scf']['final_iter'] == 3 and it['mu'] == 0.25
            np.testing.assert_array_equal(it['F_skij'], 0.1j * np.ones((1, 1, N, N)))
            np.testing.assert_allclose(it['G_tskij'], poles(tau, eps), rtol=0, atol=1e-11)
            np.testing.assert_allclose(it['Sigma_tskij'], 0.3 * poles(tau, eps[::-1]), rtol=0, atol=1e-11)
            assert 'eps_inv_head_t' not in it
        with h5py.File(a, 'r') as f, h5py.File(b, 'r') as g:
            assert dict(f['scf/iter3/G_tskij'].attrs) == dict(g['scf/iter3/G_tskij'].attrs)
            assert all(g[f'imaginary_fourier_transform/{k}'].dtype == np.float64 for k in ('beta', 'wmax'))


def test_remesh_raises_outside_window():
    """A pole above the new grid's wmax does not fit it: remesh raises instead of writing a wrong Sigma."""
    eps = np.array([[-3.0, 0.4, 40.0]])
    old, new = IAFT(BETA, 50.0, prec="high", basis="dlr", verbose=False), IAFT(BETA, 2.0, eps=1e-15, basis="dlr", verbose=False)
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.mbpt.h5"), os.path.join(d, "b.mbpt.h5")
        write_chkpt(a, old, eps)
        with pytest.raises(RuntimeError, match="outside the new grid"):
            remesh_checkpoint(a, b, new)


@pytest.mark.parametrize("stats", ["boson", "fermion"])
def test_remesh_checks_only_the_fermionic_grid(stats):
    """A checkpoint written on another bosonic grid (an older cppdlr) still seeds a remesh, which reads only
    fermionic data; one on another fermionic grid is refused."""
    eps = np.array([[-3.0, 0.4, 2.5]])
    old, new = IAFT(BETA, 10.0, prec="high", basis="dlr", verbose=False), IAFT(BETA, 10.0, eps=1e-15, basis="dlr", verbose=False)
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.mbpt.h5"), os.path.join(d, "b.mbpt.h5")
        write_chkpt(a, old, eps)
        with h5py.File(a, 'a') as f:
            name = f'imaginary_fourier_transform/iwn_mesh/{stats}'
            w = f[name][...]
            del f[name]
            f[name] = np.append(w, w[-1] + 2)
        if stats == "boson":
            assert remesh_checkpoint(a, b, new) < 1e-12
        else:
            with pytest.raises(ValueError, match=r"iwn_mesh \(fermion\)"):
                remesh_checkpoint(a, b, new)
