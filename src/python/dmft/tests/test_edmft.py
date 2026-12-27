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

import numpy as np
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")

import coqui
from coqui.utils.tests.test_coqui_env import mpi
from coqui.dmft.bath_fit import causality_violation, CAUSAL_TOL
from coqui.dmft.triqs_utils import dlr_meshes, gf_dlr_from_ir
from coqui.dmft.weiss import chemistry_to_product_basis
from coqui.mean_field.tests.test_qe import construct_qe_mf
from coqui.utils.imag_axes_ft import IAFT


@pytest.fixture(scope="module", params=["ir", "dlr"])
def downfold_inputs(mpi, request):
    iaft_basis = request.param
    if iaft_basis == "dlr":
        pytest.importorskip("coqui._lib.iaft_module")
    prefix = f"svo_{iaft_basis}"
    chkpt_h5 = f"./{prefix}.mbpt.h5"
    wan_h5 = coqui.TEST_INPUT_DIR + "qe/svo_kp222_nbnd40/mlwf/svo.mlwf.h5"

    mf = construct_qe_mf(mpi, "qe_svo222_sym")
    # The ISDF interpolating points depend on the number of MPI ranks, so every quantity below
    # differs between rank counts within the ISDF accuracy (h0 by ~5e-5 at thresh = 1e-5 with the
    # default block size). 
    # chol_block_size = 1 makes the point selection rank-independent up to ties and rounding:
    eri_params = {
        "storage": "incore",
        "thresh": 1e-5,
        "ecut": mf.ecutwfc() * 1.5,
        "chol_block_size": 1,
        "init": True,
    }
    thc = coqui.make_thc_coulomb(mf, eri_params)

    gw_params = {
        "restart": False,
        "output": prefix,
        "niter": 1,
        "beta": 100,
        "iaft": {"prec": "high", "basis": iaft_basis},
        "iter_alg": {"alg": "damping", "mixing": 0.7},
    }
    coqui.run_gw(gw_params, h_int=thc)
    mpi.barrier()

    ir_kernel = IAFT.from_coqui_chkpt(chkpt_h5, verbose=False)

    gloc_params = {
        "outdir": "./",
        "prefix": prefix,
        "greens_func_source": "scf",
        "greens_func_iteration": 1,
        "wannier_file": wan_h5,
        "force_real": True,
    }
    gloc_t = coqui.downfold_local_gf(mf, gloc_params)

    wloc_params = {
        "outdir": "./",
        "prefix": prefix,
        "screen_type": "gw_edmft_density",
        "greens_func_source": "scf",
        "greens_func_iteration": 1,
        "wannier_file": wan_h5,
        "output_in_tau": True,
    }
    _, wloc_t = coqui.downfold_coulomb(thc, wloc_params)

    yield {
        "basis": iaft_basis,
        "iaft": ir_kernel,
        "gloc_t": gloc_t,
        "wloc_t": wloc_t,
    }

    if mpi.root() and os.path.isfile(chkpt_h5):
        os.remove(chkpt_h5)
    mpi.barrier()


def test_downfolded_wloc_is_causal(downfold_inputs):
    """The GW W_loc - V of SrVO3, on the impurity DLR mesh (wmax 5, eps 1e-10), passes the causality
    guard unprojected: a GW screened interaction is causal (the guard fires only on a violation)."""
    iaft = downfold_inputs["iaft"]
    _, mesh_b = dlr_meshes(iaft.beta, 5.0, 1e-10)
    w_iw = iaft.tau_to_w_phsym(chemistry_to_product_basis(downfold_inputs["wloc_t"]), 'b')
    assert causality_violation(gf_dlr_from_ir(w_iw, iaft, mesh_b)) <= CAUSAL_TOL


def test_gw_edmft_one_cycle(downfold_inputs, mpi, tmp_path):
    """One GW+EDMFT cycle (run_gw_edmft, CT-HYB at a tiny budget) on a copy of the SrVO3 GW checkpoint
    writes dmft/iter0/impurity_0/results with Sigma_imp, Pi_imp, their double counting and the
    convergence record (diff_w included), the impurity problem (G_loc, G0, U, W_loc - V, V) beside it, and
    dmft/final_iter = 0; a second Lattice on the same checkpoint restarts
    at iteration 1, and one on a fresh copy seeded with it starts at iteration 0 from the first's
    Sigma_imp - Sigma_DC and Pi_imp - Pi_DC, embedded, with G_loc and W_loc of the embedded lattice. The first
    averages over the t2g shell's threefold axis (site_groups), so its G_loc has equal blocks."""
    if downfold_inputs["basis"] != "dlr":
        pytest.skip("one basis is enough for the end-to-end check")
    pytest.importorskip("triqs_cthyb")
    import shutil
    import triqs_modest as modest
    from triqs.utility import mpi as triqs_mpi
    from h5 import HDFArchive
    from triqs_cthyb.solve_generic import solve_generic
    import coqui.dmft as cd
    wan_h5 = coqui.TEST_INPUT_DIR + "qe/svo_kp222_nbnd40/mlwf/svo.mlwf.h5"
    obe = modest.make_one_body_elements_gw(wan_h5)
    E = modest.make_embedding(obe.C_space)
    mf = construct_qe_mf(mpi, "qe_svo222_sym")
    thc = coqui.make_thc_coulomb(mf, {"storage": "incore", "thresh": 1e-5,
                                      "ecut": mf.ecutwfc() * 1.5, "chol_block_size": 1, "init": True})
    out = triqs_mpi.bcast(str(tmp_path))
    if mpi.root():
        shutil.copy("./svo_dlr.mbpt.h5", f"{out}/svo_dlr.mbpt.h5")
    mpi.barrier()
    threefold = [np.roll(np.eye(3), k, axis=0) for k in range(3)]
    gw = cd.Lattice(thc, obe, E, prefix="svo_dlr", outdir=out, dlr_wmax=5.0, dlr_eps=1e-10, site_groups=[threefold])
    cd.run_gw_edmft(gw, solve_generic, 1, n_cycles=2000, random_seed=5)
    mpi.barrier()
    if mpi.root():
        with HDFArchive(f"{out}/svo_dlr.mbpt.h5", 'r') as ar:
            assert ar["dmft/final_iter"] == 0
            res = ar["dmft/iter0/impurity_0/results"]
            for key in ("Sigma_infty", "Sigma_iw_data", "Pi_iw_data", "Sigma_infty_dc", "Sigma_iw_dc_data",
                        "Pi_iw_dc_data", "convergence", "density"):
                assert key in res.keys(), key
            assert res["convergence"][5] >= 0                     # |W_loc - W_imp| is computed
            problem = ar["dmft/iter0/impurity_0/problem"]
            assert set(problem.keys()) == {"Gloc", "G0", "U", "Wloc", "V"}
            assert np.allclose(problem["Gloc"]["up_0"].data, problem["Gloc"]["up_1"].data, rtol=0, atol=1e-12)
    mpi.barrier()
    restarted = cd.Lattice(thc, obe, E, prefix="svo_dlr", outdir=out, dlr_wmax=5.0, dlr_eps=1e-10)
    restarted.start()
    assert restarted.iteration == 1
    fresh = f"{out}/seeded"
    if mpi.root():
        os.makedirs(fresh)
        shutil.copy("./svo_dlr.mbpt.h5", f"{fresh}/svo_dlr.mbpt.h5")
    mpi.barrier()
    seeded = cd.Lattice(thc, obe, E, prefix="svo_dlr", outdir=fresh, dlr_wmax=5.0, dlr_eps=1e-10)
    seeded.start(seed=f"{out}/svo_dlr.mbpt.h5")
    assert seeded.iteration == 0
    (Gloc, Wloc, _), = seeded.local()
    seeded._loc = None
    (G_embedded, W_embedded, _), = seeded.local()
    assert np.allclose(Wloc.data, W_embedded.data, rtol=0, atol=1e-10)
    for bl, g in Gloc:
        assert np.allclose(g.data, G_embedded[bl].data, rtol=0, atol=1e-10)
    if mpi.root():
        r = seeded._results[0]
        with HDFArchive(f"{out}/svo_dlr.mbpt.h5", 'r') as ar:
            src = ar["dmft/iter0/impurity_0/results"]
            for imp, dc in (("Sigma_infty", "Sigma_infty_dc"), ("Sigma_iw_data", "Sigma_iw_dc_data"),
                            ("Pi_iw_data", "Pi_iw_dc_data")):
                for a, b, x, y in zip(r[imp], r[dc], src[imp], src[dc]):
                    assert np.allclose(np.subtract(a, b), np.subtract(x, y), rtol=0, atol=1e-12), imp
        with HDFArchive(f"{fresh}/svo_dlr.mbpt.h5", 'r') as ar:
            assert "embed" in ar.keys()
