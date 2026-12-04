"""
GW+EDMFT for SrVO3 (t2g Wannier space, beta = 20 /Ha) from the self-consistent GW of 01_gw.py.

Each cycle: G_loc, W_loc and V of the t2g impurity on one DLR mesh pair; the fermionic and bosonic
Weiss fields; the impurity solved by CT-HYB in DLR mode (Sigma = F G^-1, retarded density-density
interaction via Lang-Firsov, Pi from the measured density correlator); Sigma_imp - Sigma_DC and
Pi_imp - Pi_DC embedded in the lattice; one GW iteration. Results: dmft/iter* of svo.mbpt.h5;
rerunning continues from the last iteration (plot with coqui.dmft.plot_edmft_convergence).

    mpirun -n N python 01_gw.py        # once: svo.mbpt.h5
    mpirun -n N python gw_edmft.py

Cost: not measured yet; n_cycles is per MPI rank, and CT-HYB dominates each cycle.
"""
import coqui, coqui.dmft as cd, triqs_modest as M
from triqs_cthyb.solve_generic import solve_generic, solve_density
# from triqs_ctseg.solve_generic import solve_generic, solve_density   # CT-SEG: drop the cthyb-only
#   arguments (chi_ops, dlr, measure_*): it returns Sigma_dynamic, Sigma_HartreeFock and Pi_iw itself

svo = coqui.TEST_INPUT_DIR + "qe/svo_kp222_nbnd40/"
mf = coqui.make_mf(coqui.MpiHandler(), params={"prefix": "svo", "outdir": svo + "out", "nbnd": 40}, mf_type="qe")
thc = coqui.make_thc_coulomb(mf=mf, params={"thresh": 1e-5, "ecut": 60})
obe = M.make_one_body_elements_gw(svo + "mlwf/svo.mlwf.h5")
E = M.make_embedding(obe.C_space)
gw = cd.Lattice(thc, obe, E, prefix="svo", dlr_wmax=5.0, dlr_eps=1e-10)
qmc = {"n_cycles": 20000, "random_seed": 1234}       # per rank; warmup and cycle length are automatic

search = dict(qmc, n_cycles=1000)                     # the impurity mu search's density solves
mu = (0.0, None)                                      # (mu_imp, dN/dmu) of the last search: the next one starts there

Sigma, Pi = gw.start()                                # local GW: Sigma_imp = Sigma_DC, Pi_imp = Pi_DC
for it in range(5):
    U = []
    for i, (Gloc, Wloc, V) in enumerate(gw.local()):  # per impurity, on the DLR meshes
        deg = M.analyze_degenerate_blocks(Gloc)
        Delta, Eimp = cd.hybridization(Gloc, Sigma[i])   # G0^-1 = Gloc^-1 + Sigma_imp = iw - Eimp - Delta
        Delta, Eimp = M.symmetrize(Delta, deg), M.symmetrize(Eimp, deg)
        U.append(cd.bosonic_weiss(Wloc, V, Pi[i]))       # Weiss^-1 = Wloc^-1 + Pi_imp; U = Weiss - V
        dims = [g.target_shape[0] for bl, g in Gloc if bl.startswith("up")]   # ModEST's blocks up_0, up_1, ...
        h_int = cd.make_density_density(["up", "down"], dims, V)          # or cd.make_kanamori, cd.make_slater
        D0 = cd.D0_iw(U[i], Gloc)
        Eimp, *mu = cd.match_density(solve_density, Delta, Eimp, h_int, D0, Gloc, mu0=mu[0], dn_dmu=mu[1],
                                     **search)                                    # N_imp = N_loc
        res = solve_generic(Delta, Eimp, h_int, D0, chi_ops=cd.densities(Gloc), dlr=True,
                            measure_F_tau=True, measure_density_matrix=True, **qmc)
        Sigma[i], Pi[i] = cd.self_energy(res, h_int, D0), cd.polarization(res, U[i], V)
    Sigma, Pi = gw.embed(Sigma, Pi, U)                # Sigma_imp - Sigma_DC, Pi_imp - Pi_DC -> lattice
    gw.solve()                                        # one GW iteration with them embedded
# the same loop as one call: cd.run_gw_edmft(gw, solve_generic, 5, solve_density=solve_density, **qmc)
