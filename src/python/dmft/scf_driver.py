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
The GW+EDMFT loop as one call: ``run_gw_edmft`` is the loop of
examples/python_interface/dmft/gw_edmft/gw_edmft.py, for any number of impurities.
"""
import inspect
import triqs_modest as M

from coqui.dmft.impurity import (hybridization, bosonic_weiss, D0_iw, densities, self_energy, polarization,
                                 match_density)
from coqui.dmft.triqs_utils import make_density_density


def run_gw_edmft(gw, solve_generic, niter, *, solve_density=None, **solver_params):
    r"""
    ``niter`` GW+EDMFT cycles on the lattice ``gw`` (a ``Lattice``):

    .. math::
        \mathcal{G}_0^{-1} = G_{loc}^{-1} + \Sigma_{imp}, \quad
        \mathcal{U}^{-1} = W_{loc}^{-1} + \Pi_{imp}, \quad
        (\Sigma_{imp}, \Pi_{imp}) = \text{impurity}[\mathcal{G}_0, \mathcal{U}], \quad
        \text{embed } \Sigma_{imp} - \Sigma_{DC},\ \Pi_{imp} - \Pi_{DC}, \quad \text{one GW iteration}.

    Each impurity: Delta and E_imp symmetrized over the degenerate blocks of G_loc
    (``triqs_modest.analyze_degenerate_blocks``), density-density h_int (``make_density_density``), the impurity density
    matched to G_loc's when ``solve_density`` is given (density solves at 1/20 of ``n_cycles``, each
    search starting from the last one's mu and dN/dmu), and ``solve_generic(Delta, E_imp, h_int,
    D0_iw, **solver_params)``. A ``solve_generic`` that takes ``chi_ops`` and ``dlr`` (CT-HYB) is
    run in DLR mode with the density correlator and F measured, which Pi and Sigma = F G^-1 need;
    any other (CT-SEG) returns its results fitted onto the lattice's DLR meshes (``dlr_wmax``,
    ``dlr_eps``), whose nodes ``Lattice.embed`` combines with G_loc's and U's.

    Parameters
    ----------
    gw : Lattice
    solve_generic : callable
        ``triqs_cthyb.solve_generic.solve_generic`` or ``triqs_ctseg.solve_generic.solve_generic``.
    niter : int
    solve_density : callable, optional
        The solver's ``solve_density``, for ``match_density``.
    **solver_params
        For ``solve_generic`` (``n_cycles`` per rank, ``random_seed``, ...).

    Returns
    -------
    The damped Sigma_imp, Pi_imp of the last cycle, as ``Lattice.embed``.
    """
    accepts = inspect.signature(solve_generic).parameters
    if "D0_iw" not in accepts:
        raise TypeError("run_gw_edmft: this solve_generic takes no retarded interaction (D0_iw), which "
                        "GW+EDMFT needs")
    cthyb_dlr = "chi_ops" in accepts and "dlr" in accepts
    search = dict(solver_params, n_cycles=max(1, solver_params.get("n_cycles", 20) // 20))
    mu = [(0.0, None)] * gw.E.n_impurities
    Sigma, Pi = gw.start()
    for _ in range(niter):
        U = []
        for i, (Gloc, Wloc, V) in enumerate(gw.local()):
            deg = M.analyze_degenerate_blocks(Gloc)
            Delta, Eimp = hybridization(Gloc, Sigma[i])
            Delta, Eimp = M.symmetrize(Delta, deg), M.symmetrize(Eimp, deg)
            U.append(bosonic_weiss(Wloc, V, Pi[i]))
            h = make_density_density(["up", "down"], [g.target_shape[0] for bl, g in Gloc if bl.startswith("up")], V)
            D0 = D0_iw(U[i], Gloc)
            if solve_density is not None:
                Eimp, mu_i, slope = match_density(solve_density, Delta, Eimp, h, D0, Gloc, mu0=mu[i][0],
                                                  dn_dmu=mu[i][1], **search)
                mu[i] = (mu_i, slope)
            extra = dict(chi_ops=densities(Gloc), dlr=True, measure_F_tau=True, measure_density_matrix=True) \
                if cthyb_dlr else dict(dlr_wmax=gw.mesh_f.w_max, dlr_eps=gw.mesh_f.eps)
            res = solve_generic(Delta, Eimp, h, D0_iw=D0, **extra, **solver_params)
            Sigma[i], Pi[i] = self_energy(res, h, D0), polarization(res, U[i], V)
        Sigma, Pi = gw.embed(Sigma, Pi, U)
        gw.solve()
    return Sigma, Pi
