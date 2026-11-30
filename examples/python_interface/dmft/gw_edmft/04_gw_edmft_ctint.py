"""
GW+EDMFT on SrVO3 with the CT-INT impurity solver (TRIQS/ctint).

CT-INT expands in the interaction, so its cost is set by the expansion order (roughly beta 
times the interaction) and it suits weakly correlated impurities. Its self-energy comes from 
the measured M(tau) without a Dyson inversion and needs no tail fit. For the t2g shell of 
SrVO3 the sign problem is uncontrolled, so this script documents the call rather than a 
converging setup.

    mpirun -n N python 04_gw_edmft_ctint.py
"""
import triqs_modest as modest

import coqui
import coqui.dmft as coqui_dmft

qe_dir = coqui.TEST_INPUT_DIR + "qe/svo_kp222_nbnd40/out"
wan_h5 = coqui.TEST_INPUT_DIR + "qe/svo_kp222_nbnd40/mlwf/svo.mlwf.h5"

coqui_mpi = coqui.MpiHandler()
coqui.set_verbosity(coqui_mpi, output_level=2)

# Define correlated subspace via ModEST
obe = modest.make_one_body_elements_gw(wan_h5)
E1 = modest.make_embedding(obe.C_space)

# Update the rotation matrix
proj_info = coqui_dmft.get_proj_info(obe.P)

mf_params = {"prefix": "svo", "outdir": qe_dir, "nbnd": 40}
mf = coqui.make_mf(coqui_mpi, params=mf_params, mf_type='qe')

thc_params = {"thresh": 1e-5, "ecut": 60, "save": "thc.coulomb.h5"}
thc = coqui.make_thc_coulomb(mf=mf, params=thc_params)

# GW+EDMFT parameters
gw_edmft_params = {
    "outdir": "./",
    "prefix": "svo",
    "niter": 1,                     # GW+EDMFT cycles; one for the example, 10 or more to converge
    "gw_iter_per_loop": 1,
    "edmft_iter_per_loop": 1,
    # screening of the lattice polarization. "rpa": only the EDMFT self-energy is embedded;
    # "gw_edmft": the impurity polarization corrects Pi as well. Converge the "rpa" stage first
    # and switch to "gw_edmft" from its checkpoint: updating the screening and the band
    # structure at the same time is delicate.
    "screen_type": "rpa",
    "div_treatment": "gygi_metal",
    "iter_alg": {"alg": "damping", "mixing": 0.15},

    "edmft": {
        "chkpt_h5": "svo_ctint.dmft.h5",
        # DLR mesh of the impurity problem. The GW mesh (the default) is tighter than Monte Carlo
        # data can follow: a looser eps keeps the solver output free of leakage
        "iaft": {"wmax": 5, "eps": 1e-10},

        "impurity": [{
            "init_imp_results": "dc",
            "degenerate_blk": [[0, 1, 2, 3, 4, 5]],
            "chemical_potential": {"tolerance": 0.1},   # search tolerance, in electrons

            # CT-INT: the tau grids follow the impurity DLR mesh
            "solver": {
                "type": "ctint",
                "n_cycles": 200000,            # total over all MPI ranks
                "n_warmup_cycles": 500,
                # one measurement of the density correlator costs thousands of moves, so a
                # short cycle only adds correlated measurements
                "length_cycle": 2000,
                "n_tau_chi2": 1001,            # tau points of the density correlator
                # shifts of the interaction vertices: "half_filling" keeps the Monte Carlo sign at
                # any filling; the default "occupation" gives a far lower expansion order, but
                # only for almost empty or full orbitals, which the t2g shell (1/6 filled) is not
                "alpha_mode": "half_filling",
                "mu_search": {"n_cycles": 10000},
            },
        }],
    },
}

# GW+EDMFT driver
coqui_dmft.run_gw_edmft(thc, E1, proj_info=proj_info, params=gw_edmft_params)
