/**
 * ==========================================================================
 * CoQuí: Correlated Quantum ínterface
 *
 * Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==========================================================================
 */


#ifndef COQUI_G0_DIV_UTILS_HPP
#define COQUI_G0_DIV_UTILS_HPP

#include <algorithm>
#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "nda/linalg/eigenelements.hpp"
#include "nda/h5.hpp"
#include "numerics/nda_functions.hpp"
#include "numerics/distributed_array/nda.hpp"

#include "IO/app_loggers.h"
#include "utilities/check.hpp"

#include "numerics/imag_axes_ft/IAFT.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "mean_field/MF.hpp"

namespace methods {
  namespace solvers {
    /**
     * Utility functions for GW divergence treatments
     */
    struct div_utils {

      template<nda::ArrayOfRank<2> Array_q_t>
      static auto filter_qpts(Array_q_t &&Qpts, double threshold, int order, bool two_dim=false) {
        std::vector<int> q_indices;
        std::set<double> q_set{};
        for (int i=0; i<Qpts.shape(0); ++i) {
          auto qpt = Qpts(i,nda::range::all);
          double norm = std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          norm = std::pow(norm, order);
          if (norm > 0.0 && norm <= threshold && (!two_dim or qpt(2)==0.0)) {
            auto insert_pair = q_set.insert(norm);
            if (insert_pair.second) {
              q_indices.push_back(i);
            }
          }
        }
        return q_indices;
      }

      /**
       * Estimate the inverse of symmetric dielectric function at q=0.  
       * @param eps_inv_wq    - [INPUT] inverse dielectric function on frequency axis, shape [niw, nqpts_ibz]
       * @param mf            - [INPUT] mean-field object
       * @param div_treatment - [INPUT] divergence treatment method
       * @return - inverse dielectric function at q=0, shape [niw]
       */
      template<nda::ArrayOfRank<2> Array_axis_t>
      static auto extrapolate_eps_inv_q0(const Array_axis_t &eps_inv_wq,
                                          mf::MF &mf,
                                          std::string div_treatment="gygi")
      -> nda::array<ComplexType, 1> {

        bool two_dimension = (div_treatment.find("2d") != std::string::npos)? true : false;
        
        auto [niw, nqpts_ibz] = eps_inv_wq.shape();
        nda::array<ComplexType, 1> eps_inv_q0_w(niw);
        eps_inv_q0_w() = 0.0;

        nda::array<ComplexType, 1> Q_abs2(nqpts_ibz);
        nda::array<ComplexType, 1> Q_abs(nqpts_ibz);
        for (int iq = 0; iq < nqpts_ibz; ++iq) {
          auto qpt = mf.Qpts_ibz(iq);
          Q_abs2(iq) = ComplexType( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          Q_abs(iq) = ComplexType( std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) ) );
        }

        if (div_treatment.find("gygi_extrplt") != std::string::npos) {
          // TODO Deprecated method. Should be removed in the future. 
          utils::check(mf.nkpts_ibz() > 1, "extrapolate_eps_inv_q0: nkpts_ibz <= 1 while div_treatment==gygi_extrplt");
          
          auto q_indices = filter_qpts(mf.Qpts_ibz(), 0.8, 1, two_dimension);
          nda::array<ComplexType, 1> Q_filtered(q_indices.size());
          nda::array<ComplexType, 2> eps_inv_filtered(niw, q_indices.size());
          
          for (size_t i = 0; i < q_indices.size(); ++i) {
            Q_filtered(i) = Q_abs( q_indices[i] );
            eps_inv_filtered(nda::range::all, i) = eps_inv_wq(nda::range::all, q_indices[i] );
          }

          if ( q_indices.empty() ) {
            // If no q-points passed the filter, fall back to the smallest-|q| point
            int smallest_idx = find_smallest_qabs(mf.Qpts_ibz(), false);
            eps_inv_q0_w = eps_inv_wq(nda::range::all, smallest_idx);
          } else if ( q_indices.size() < 3) {
            // Choose the closest point to the gamma instead
            eps_inv_q0_w = eps_inv_wq(nda::range::all, q_indices[0]);
          } else {
            if (two_dimension)
              app_log(2, "  Extrapolate head of the inverse of the dielectric function from {} q-points on the xy-plane", q_indices.size());
            else
              app_log(2, "  Extrapolate head of the inverse of the dielectric function from {} q-points", q_indices.size());
            
            for (int n = 0; n < niw; ++n) {
              eps_inv_q0_w(n) = extrapolate_to_q0(Q_filtered, eps_inv_filtered(n, nda::range::all), 2,
                                                  (n==0)? true : false);
            }
          }

        } else if (div_treatment.find("gygi_average") != std::string::npos) {

          // Average over all q-points with smallest |q|
          auto smallest_indices = find_smallest_qabs_indices(mf.Qpts_ibz(), false, false);
          eps_inv_q0_w = 0.0;
          for (int idx : smallest_indices) {
            eps_inv_q0_w += eps_inv_wq(nda::range::all, idx);
          }
          eps_inv_q0_w /= smallest_indices.size();

        } else if (div_treatment.find("gygi_smallest_q") != std::string::npos or div_treatment == "ignore_g0") {

          // Approximate q=0 value using the q-point closest to the Gamma point
          // This is the old "gygi" method. 
          int smallest_idx = find_smallest_qabs(mf.Qpts_ibz(), false);
          eps_inv_q0_w = eps_inv_wq(nda::range::all, smallest_idx);

        } else if (div_treatment.find("gygi") != std::string::npos) {

          app_log(4, "");
          app_log(4, "╔═══════════════════════════════════════════════════════════════════════════════════════════╗");
          app_log(4, "║ [ NOTE ]                                                                                  ║");
          app_log(4, "║ The 'gygi' treatment for the inverse dielectric function has been updated.                ║");
          app_log(4, "║ The new 'gygi' method extrapolates to q=0 using a polynomial fit of the closest q-points. ║");
          app_log(4, "║ This provides a more accurate estimate at q=0, important for treating finite-size effects.║");
          app_log(4, "║                                                                                           ║");
          app_log(4, "║ You can still access the previous 'gygi' treatment (uses smallest-|q| point) via          ║");
          app_log(4, "║ 'gygi_smallest_q'. However, this older method is less accurate and not recommended.       ║");
          app_log(4, "╚═══════════════════════════════════════════════════════════════════════════════════════════╝\n");

          // default to a rather large fit order which seems to result in better extrapolation. 
          // The actual polynomial order will be automatically reduced if not enough q-points are found along each direction.
          int fit_order = 10; 
          // User can specify a smaller fit order by appending "order_{N}" to div_treatment, e.g. "gygi_order_4" to use a 4th-order polynomial fit.
          const std::string order_prefix = "order_";
          auto fit_pos = div_treatment.find(order_prefix);
          if (fit_pos != std::string::npos) {
            try {
              fit_order = std::stoi(div_treatment.substr(fit_pos + order_prefix.size()));
            } catch (...) {
              // no numeric order suffix, keep default
            }
          }

          auto closest_indices = find_n_closest_per_direction(mf.Qpts_ibz(), mf.lattv(), fit_order+1);

          if (two_dimension)
            app_log(2, "\n Polynomial extrapolate head of the inverse of the dielectric function as O(q^2) along +/-b1, and +/-b2 directions."); 
          else
            app_log(2, "\n Polynomial extrapolate head of the inverse of the dielectric function as O(q^2) along +/-b1, +/-b2, and +/-b3 directions."); 
          app_log(4, "   - Maximum polynomial fit order: {}", fit_order);
          app_log(4, "   - Maximum number of q-points used for fit per direction: {}", fit_order+1);
          
          int dim = 0;
          constexpr std::array<const char *, 6> direction_labels = {"+b1", "-b1", "+b2", "-b2", "+b3", "-b3"};
          for (int dir = 0; dir < 6; ++dir) {

            if (two_dimension and dir >= 4) continue; // skip b3 directions for 2D materials

            nda::array<ComplexType, 1> Q_filtered(closest_indices[dir].size());
            nda::array<ComplexType, 2> eps_inv_filtered(niw, closest_indices[dir].size());
            
            for (size_t i = 0; i < closest_indices[dir].size(); ++i) {
              Q_filtered(i) = Q_abs2( closest_indices[dir][i] );
              eps_inv_filtered(nda::range::all, i) = eps_inv_wq(nda::range::all, closest_indices[dir][i] );
            }

            if (closest_indices[dir].size() == 0) {
              continue; // no point found along this direction, skip extrapolation
            }
            
            app_log(2, "\n  Found {} points along {} direction for extrapolation.", closest_indices[dir].size(), direction_labels[dir]);

            for (int n = 0; n < niw; ++n) {
              eps_inv_q0_w(n) += extrapolate_to_q0(
                Q_filtered, eps_inv_filtered(n, nda::range::all), 
                closest_indices[dir].size()-1, (n==0)? true : false
              );
            }

            dim += 1;
          }

          utils::check(dim > 0, "extrapolate_eps_inv_q0: no valid q-point found for extrapolation in any direction");
          eps_inv_q0_w /= static_cast<double>(dim); // average over the number of dimensions extrapolated

        } else {

          utils::check(false, "extrapolate_eps_inv_q0: unrecognized div_treatment method: {}", div_treatment);

        }

        return eps_inv_q0_w;
      }

      static auto gauss_legendre(int n) {
        nda::array<double, 1> x(n), w(n);
        for (int i = 0; i < n; ++i) {
          double z = std::cos(M_PI * (i + 0.75) / (n + 0.5)), dp = 1.0, dz = 1.0;
          for (int it = 0; it < 100 and std::abs(dz) > 1e-15; ++it) {
            double p0 = 1.0, p1 = 0.0;
            for (int j = 1; j <= n; ++j) { double p2 = p1; p1 = p0; p0 = ((2 * j - 1) * z * p1 - (j - 1) * p2) / j; }
            dp = n * (z * p0 - p1) / (z * z - 1.0);
            dz = p0 / dp;
            z -= dz;
          }
          x(i) = z;
          w(i) = 2.0 / ((1.0 - z * z) * dp * dp);
        }
        return std::make_pair(std::move(x), std::move(w));
      }

      /**
       * Quasiparticle Fermi surface of the lattice G, by the linear tetrahedron method on the k-mesh (triangles when
       * the mesh is planar). At the lowest positive fermionic frequency, G(k, i w0)^-1 = i w0 - H - i Gamma with H and
       * Gamma Hermitian: H = h + Re Sigma - mu is the static quasiparticle Hamiltonian, and each of its eigenstates n
       * takes its energy e_n and the weight Z_n = w0 / <n|w0 + Gamma|n> (1 for the mean field, -> 0 in a Mott
       * insulator). Each simplex and band crossing e = 0 gives w = g_s Z r D(0)/n_simplex, with D its normalized
       * density of states (1/Ha) and Z, r averaged over its corners, and velocity v = Z grad e: the coherent part of the
       * GG bubble at q -> 0, N_F Z and w_p^2 Z^3 for a local Sigma. r = 1 - p_n^2 with p_n = <n|P|n> the weight of the
       * cRPA target P_skij (r = 1 without one): the weighted cRPA keeps the intraband transitions with that weight.
       * Sum_s w_s / N_k is N_F per cell. Bands that do not cross e = 0 on the mesh contribute nothing.
       * @param sG_tskij - [INPUT] lattice Green's function on the irreducible k-points, in the mean-field orbitals
       * @param P_skij   - [INPUT] cRPA target projector in the same basis, or empty
       * @return [npieces, 4]: w, vx, vy, vz
       */
      template<typename sArray_G_t>
      static auto fermi_surface(mf::MF &mf, const imag_axes_ft::IAFT *ft, sArray_G_t const &sG_tskij,
                                nda::array<ComplexType, 4> const &P_skij) -> nda::array<double, 2> {
        auto all = nda::range::all;
        auto Gt = sG_tskij.local();
        long nt = Gt.extent(0), ns = Gt.extent(1), nkibz = Gt.extent(2), nb = Gt.extent(3), nk = mf.nkpts();
        utils::check(ns == mf.nspin() and nkibz == mf.nkpts_ibz() and nb == mf.nbnd(),
                     "fermi_surface: G_tskij is not on the mean-field spins, k-points and orbitals");
        utils::check(P_skij.size() == 0 or P_skij.shape() == std::array<long, 4>{ns, nkibz, nb, nb},
                     "fermi_surface: the cRPA target projector is not on the k-points and orbitals of G");
        double mu = 0.0, gs = (ns == 1 and mf.npol() == 1) ? 2.0 : 1.0;
        long iw0 = 0;
        for (long i = 0; i < ft->nw_f(); ++i)
          if (ft->wn_mesh_f()(i) > 0 and (ft->wn_mesh_f()(iw0) <= 0 or ft->wn_mesh_f()(i) < ft->wn_mesh_f()(iw0))) iw0 = i;
        double w0 = ft->omega(ft->wn_mesh_f()(iw0)).imag();
        nda::array<ComplexType, 2> I_t(nt, nt);   // G(i w0) = sum_t T_t G(t), T the transform of the unit vectors
        nda::array<ComplexType, 1> T(nt);
        I_t() = 0.0;
        for (long t = 0; t < nt; ++t) I_t(t, t) = 1.0;
        ft->tau_to_w(I_t, T, imag_axes_ft::fermion, iw0);
        auto &comm = mf.mpi()->comm;
        nda::array<double, 4> eZr(3, ns, nkibz, nb);
        eZr() = 0.0;
        for (long sk = comm.rank(); sk < ns * nkibz; sk += comm.size()) {
          long s = sk / nkibz, k = sk % nkibz;
          nda::array<ComplexType, 2> Gw(nb, nb);
          Gw() = 0.0;
          for (long t = 0; t < nt; ++t) Gw += T(t) * Gt(t, s, k, all, all);
          nda::matrix<ComplexType> A = nda::inverse(nda::matrix<ComplexType>(Gw));
          auto [e, V] = nda::linalg::eigenelements(nda::matrix<ComplexType>(-0.5 * (A + nda::dagger(A))));
          nda::matrix<ComplexType> Aa = (A - nda::dagger(A)) / ComplexType(0.0, 2.0), AV(nb, nb), PV(nb, nb);
          nda::blas::gemm(Aa, V, AV);
          if (P_skij.size() > 0) nda::blas::gemm(nda::matrix<ComplexType>(P_skij(s, k, all, all)), V, PV);
          for (long n = 0; n < nb; ++n) {
            double a = 0.0, p = 0.0;
            for (long i = 0; i < nb; ++i) {
              a += std::real(std::conj(V(i, n)) * AV(i, n));
              if (P_skij.size() > 0) p += std::real(std::conj(V(i, n)) * PV(i, n));
            }
            utils::check(a > 0.0, "fermi_surface: <n|Im G^-1(k={}, i w0)|n> = {} <= 0 for state {}: G is not causal", k, a, n);
            eZr(0, s, k, n) = e(n);
            eZr(1, s, k, n) = w0 / a;
            eZr(2, s, k, n) = 1.0 - p * p;
          }
        }
        comm.all_reduce_in_place_n(eZr.data(), eZr.size(), std::plus<>{});
        auto N = mf.kp_grid();
        std::vector<int> ax;
        for (int a = 0; a < 3; ++a) if (N(a) > 1) ax.push_back(a);
        int d = ax.size();
        utils::check(d == 2 or d == 3, "fermi_surface: needs a 2D or 3D k-mesh, got {}x{}x{}", N(0), N(1), N(2));

        nda::array<long, 3> grid(N(0), N(1), N(2));
        grid() = -1;
        for (long k = 0; k < nk; ++k) {
          long i[3];
          for (int a = 0; a < 3; ++a) {
            double y = (mf.kpts_crystal(k, a) - mf.kpts_crystal(0, a)) * N(a);
            utils::check(std::abs(y - std::round(y)) < 1e-6, "fermi_surface: k-point {} is off the k-mesh", k);
            i[a] = ((std::lround(y) % N(a)) + N(a)) % N(a);
          }
          grid(i[0], i[1], i[2]) = k;
        }
        utils::check(nda::min_element(grid) >= 0, "fermi_surface: the k-points do not fill the k-mesh");

        // simplices of a mesh cell: corners 0, e_a, e_a+e_b (, e_a+e_b+e_c) for each ordering of the mesh axes;
        // the gradient of the interpolant is sum_l (G^-1 de)_l E_l, E_l the edges from corner 0, G their Gram matrix
        nda::array<double, 2> dk(3, 3);
        for (int a = 0; a < 3; ++a) dk(a, all) = mf.recv()(a, all) / double(N(a));
        std::vector<std::vector<std::array<long, 3>>> corners;
        std::vector<nda::matrix<double>> grad;   // [d, 3]: row l = (G^-1 E)_l
        std::vector<int> perm = ax;
        do {
          std::vector<std::array<long, 3>> c(1, {0, 0, 0});
          nda::matrix<double> E(d, 3), G(d, d);
          for (int l = 0; l < d; ++l) {
            auto cl = c.back();
            cl[perm[l]] += 1;
            c.push_back(cl);
            for (int b = 0; b < 3; ++b) E(l, b) = cl[0] * dk(0, b) + cl[1] * dk(1, b) + cl[2] * dk(2, b);
          }
          for (int l = 0; l < d; ++l) for (int m = 0; m < d; ++m)
            G(l, m) = E(l, 0) * E(m, 0) + E(l, 1) * E(m, 1) + E(l, 2) * E(m, 2);
          corners.push_back(c);
          grad.push_back(nda::make_regular(nda::inverse(G) * E));
        } while (std::next_permutation(perm.begin(), perm.end()));
        double nsimp = corners.size();

        auto dos = [&](std::vector<double> e) {   // normalized DOS at mu of a linear simplex with corner energies e
          std::sort(e.begin(), e.end());
          if (mu < e[0] or mu >= e[d]) return 0.0;
          if (d == 2) return (mu < e[1]) ? 2.0 * (mu - e[0]) / ((e[1] - e[0]) * (e[2] - e[0]))
                                         : 2.0 * (e[2] - mu) / ((e[2] - e[0]) * (e[2] - e[1]));
          if (mu < e[1]) return 3.0 * (mu - e[0]) * (mu - e[0]) / ((e[1] - e[0]) * (e[2] - e[0]) * (e[3] - e[0]));
          if (mu < e[2]) return (3.0 * (e[1] - e[0]) + 6.0 * (mu - e[1])
                                 - 3.0 * (e[2] - e[0] + e[3] - e[1]) * (mu - e[1]) * (mu - e[1]) / ((e[2] - e[1]) * (e[3] - e[1])))
                                / ((e[2] - e[0]) * (e[3] - e[0]));
          return 3.0 * (e[3] - mu) * (e[3] - mu) / ((e[3] - e[0]) * (e[3] - e[1]) * (e[3] - e[2]));
        };

        std::vector<std::array<double, 4>> pieces;
        std::vector<double> e(d + 1);
        for (long s = 0; s < ns; ++s)
          for (long i0 = 0; i0 < N(0); ++i0) for (long i1 = 0; i1 < N(1); ++i1) for (long i2 = 0; i2 < N(2); ++i2)
            for (size_t t = 0; t < corners.size(); ++t)
              for (long n = 0; n < nb; ++n) {
                double z = 0.0, r = 0.0;
                for (int j = 0; j <= d; ++j) {
                  auto const &c = corners[t][j];
                  long k = mf.kp_to_ibz(grid((i0 + c[0]) % N(0), (i1 + c[1]) % N(1), (i2 + c[2]) % N(2)));
                  e[j] = eZr(0, s, k, n);
                  z += eZr(1, s, k, n) / (d + 1);
                  r += eZr(2, s, k, n) / (d + 1);
                }
                double D = dos(e);
                if (D <= 0.0) continue;
                std::array<double, 4> w{gs * z * r * D / nsimp, 0.0, 0.0, 0.0};
                for (int l = 0; l < d; ++l)
                  for (int a = 0; a < 3; ++a) w[a + 1] += z * (e[l + 1] - e[0]) * grad[t](l, a);
                pieces.push_back(w);
              }
        nda::array<double, 2> out(pieces.size(), 4);
        for (size_t i = 0; i < pieces.size(); ++i) for (int a = 0; a < 4; ++a) out(i, a) = pieces[i][a];
        return out;
      }

      /**
       * Head eps^-1 - 1 of the q=0 cell: the average over the cell, weighted by V(q), of
       *   eps(q,iv) = 1/(1+h(iv)) + chi(q,iv) - chi(q_a,iv),
       *   chi(q,iv) = 4pi/(Omega N_k) sum_s w_s (q^.v_s)^2 / (v^2 + (q.v_s)^2)   [4pi N_F/(Omega q^2) at v = 0],
       * the intraband screening of the Fermi-surface states (fermi_surface), which the q-mesh cannot resolve
       * inside the cell. h is the head extrapolated from the mesh, so it holds that screening as the mesh sees it,
       * at the neighbouring mesh point q_a = 2 q_face along each ray; the model adds its change from q_a to q.
       * Limits: eps^-1 -> 0 at q -> 0, v = 0 (metal); eps -> 1/(1+h) + w_p^2(q^)/v^2 - chi(q_a) at v > 0 (Drude);
       * h unchanged without Fermi-surface states (insulator, Mott insulator). With "2d" in div_treatment the cell is
       * in-plane, V = 2pi/q, and the slab's dielectric function is eps_2D = 1 + (q L/2)(eps - 1), L the period along
       * the normal. h itself is returned for ignore_g0.
       */
      template<typename sArray_G_t>
      static auto cell_head(nda::array<ComplexType, 1> const &h, mf::MF &mf, const imag_axes_ft::IAFT *ft,
                            sArray_G_t const &sG_tskij, nda::array<ComplexType, 4> const &P_skij,
                            std::string const &div_treatment) -> nda::array<ComplexType, 1> {
        if (div_treatment == "ignore_g0") return h;
        bool two_dim = div_treatment.find("2d") != std::string::npos;
        auto all = nda::range::all;
        auto fs = fermi_surface(mf, ft, sG_tskij, P_skij);
        long nst = fs.extent(0), nw = h.size();
        if (nst == 0 and not two_dim) return h;

        auto &comm = mf.mpi()->comm;
        double c3 = 4.0 * M_PI / (mf.volume() * mf.nkpts());
        nda::array<double, 1> nu(nw), x(nw);
        for (long n = 0; n < nw; ++n) {
          nu(n) = ft->omega(ft->wn_mesh_b()(ft->nw_b() / 2 + n)).imag();
          x(n) = 1.0 + h(n).real();
          utils::check(x(n) >= 0.0, "cell_head: extrapolated eps^-1(q->0) = {} < 0 at bosonic frequency {}", x(n), n);
        }
        double wsum = nda::sum(fs(all, 0));
        nda::array<double, 2> wp2(3, 3);
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b)
          wp2(a, b) = c3 * nda::sum(fs(all, 0) * fs(all, a + 1) * fs(all, b + 1));
        app_log(2, "\n  q=0 cell head: N_F = {:.4f} states/Ha/cell, k_TF = {:.4f} bohr^-1, "
                   "w_p^2 (xx, yy, zz) = ({:.3e}, {:.3e}, {:.3e}) Ha^2 from {} Fermi-surface states",
                wsum / mf.nkpts(), std::sqrt(c3 * wsum), wp2(0, 0), wp2(1, 1), wp2(2, 2), nst);

        // Rays q = t p from q = 0 to the faces of the cell (b_i/N_i); by inversion symmetry one face of each pair.
        // V(q) d^dq along a ray is dt dA / |p|^(d-1) up to a factor common to all rays.
        int dim = two_dim ? 2 : 3;
        nda::array<double, 2> dk(3, 3);
        for (int i = 0; i < 3; ++i) dk(i, all) = mf.recv()(i, all) / double(mf.kp_grid()(i));
        double L = 0.0;
        if (two_dim) {
          auto a = mf.lattv();
          double cx = a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1), cy = a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2),
                 cz = a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0);
          L = mf.volume() / std::sqrt(cx * cx + cy * cy + cz * cz);
          double a3 = std::sqrt(a(2, 0) * a(2, 0) + a(2, 1) * a(2, 1) + a(2, 2) * a(2, 2));
          utils::check(std::abs(L - a3) < 1e-6 * a3, "cell_head: a 2D treatment needs a slab cell, a3 along the normal "
                       "of a1, a2 (a3 = {}, normal period {} bohr)", a3, L);
        }
        auto [xu, wu] = gauss_legendre(16);
        auto [xt, wt] = gauss_legendre(48);
        long nu_pts = (dim == 3) ? 16 * 16 : 16;

        nda::array<double, 1> num(nw), b(nst);
        num() = 0.0;
        double den = 0.0;
        for (long id = 0; id < dim * nu_pts; ++id) {
          int f = id / nu_pts, f1 = (f + 1) % dim, f2 = (f + 2) % dim;
          long iu = (id % nu_pts) % 16, iv = (id % nu_pts) / 16;
          nda::array<double, 1> p = 0.5 * dk(f, all) + 0.5 * xu(iu) * dk(f1, all);
          double wray = wu(iu);
          if (dim == 3) { p += 0.5 * xu(iv) * dk(f2, all); wray *= wu(iv); }
          double pp = nda::sum(p * p);
          wray /= (dim == 3) ? pp : std::sqrt(pp);
          den += wray;
          if (id % comm.size() != comm.rank()) continue;

          for (long s = 0; s < nst; ++s) {
            double pv = p(0) * fs(s, 1) + p(1) * fs(s, 2) + p(2) * fs(s, 3);
            b(s) = pv * pv;
          }
          auto chi = [&](double t, long n) {
            if (nu(n) == 0.0) return c3 * wsum / (t * t * pp);
            double r = 0.0;
            for (long s = 0; s < nst; ++s) r += fs(s, 0) * b(s) / (nu(n) * nu(n) + t * t * b(s));
            return c3 * r / pp;
          };
          for (long n = 0; n < nw; ++n) {
            double chi_a = chi(2.0, n), acc = 0.0;
            for (long it = 0; it < xt.size(); ++it) {
              double st = 0.5 * (xt(it) + 1.0), t = st * st;  // t = s^2 resolves the intraband scale near q = 0
              double d = chi(t, n) - chi_a;
              double einv = two_dim ? x(n) / (x(n) + 0.5 * t * std::sqrt(pp) * L * (1.0 + x(n) * d - x(n)))
                                    : x(n) / (1.0 + x(n) * d);
              acc += st * wt(it) * (einv - 1.0);
            }
            num(n) += wray * acc;
          }
        }
        comm.all_reduce_in_place_n(num.data(), num.size(), std::plus<>{});

        nda::array<ComplexType, 1> hc(nw);
        for (long n = 0; n < nw; ++n) hc(n) = num(n) / den;
        for (long n = 0; n < std::min(nw, 6l); ++n)
          app_log(2, "    head at bosonic frequency {}: extrapolated {:.4f}, cell {:.4f}", n, h(n).real(), hc(n).real());
        return hc;
      }

      /**
       * Estimate the inverse of symmetric dielectric function in plane-wave basis at G=G'=0
       * on the imaginary-time axis
       * @tparam extrapolate - perform extrapolation or not
       * @param dW_wqPQ - [INPUT] screened interaction in the THC auxiliary basis on
       *                          the imaginary-time or Matsubara frequency axis.
       * @param thc - [INPUT] THC-ERI
       * @param mf - [INPUT] mean-field object
       * @return - inverse of symmetric dielectric function at finite q and q = 0
       */
      template<nda::MemoryArrayOfRank<4> Array_w_t, THC_ERI thc_t, typename communicator_t, typename sArray_G_t>
      static auto eps_inv_head_t(memory::darray_t<Array_w_t, communicator_t> &dW_tqPQ, thc_t &thc,
                                 mf::MF &mf, const imag_axes_ft::IAFT *ft, sArray_G_t const &sG_tskij,
                                 nda::array<ComplexType, 4> const &P_skij, std::string div_treatment="gygi")
      -> std::tuple<nda::array<ComplexType, 2>, nda::array<ComplexType, 1> > {

        // Compute the head (i.e. G=G'=0 component) of the inverse dielectric function at finite q
        auto eps_inv_t = eval_eps_inv_q(dW_tqPQ, thc, mf);
        auto [nts, nqpts_ibz] = eps_inv_t.shape();

        if (thc.MF()->nqpts_ibz() == 1 and div_treatment != "ignore_g0") {
          app_log(2, "eps_inv_head_t: nqpts_ibz == 1 while div_treatment != ignore. "
                     "CoQui will take div_treatment = ignore_g0 anyway!");
          div_treatment = "ignore_g0";
        }

        // Convert to Matsubara frequency axis for extrapolation
        long nw = (ft->nw_b()%2==0)? ft->nw_b()/2 : ft->nw_b()/2 + 1;
        nda::array<ComplexType, 2> eps_inv_w(nw, nqpts_ibz);
        ft->tau_to_w_PHsym(eps_inv_t, eps_inv_w);

        // Perform q=0 extrapolation on frequency domain data
        nda::array<ComplexType, 1> eps_inv_q0_w = 
          cell_head(extrapolate_eps_inv_q0(eps_inv_w, mf, div_treatment), mf, ft, sG_tskij, P_skij, div_treatment);

        // Convert result back to time domain
        nda::array<ComplexType, 1> eps_inv_q0_t(nts);
        auto eps_inv_q0_w_2D = nda::reshape(eps_inv_q0_w, std::array<long,2>{nw, 1});
        auto eps_inv_q0_t_2D = nda::reshape(eps_inv_q0_t, std::array<long,2>{nts,1});
        ft->w_to_tau_PHsym(eps_inv_q0_w_2D, eps_inv_q0_t_2D);

        return std::make_tuple(std::move(eps_inv_t), std::move(eps_inv_q0_t));
      }

      /**
       * Estimate the inverse of symmetric dielectric function in plane-wave basis at G=G'=0
       * on the Matsubara frequency axis
       * @tparam extrapolate - perform extrapolation or not
       * @param dW_wqPQ - [INPUT] screened interaction in the THC auxiliary basis on
       *                          the imaginary-time or Matsubara frequency axis.
       * @param thc - [INPUT] THC-ERI
       * @param mf - [INPUT] mean-field object
       * @return - inverse of symmetric dielectric function at finite q and q = 0
       */
      template<nda::MemoryArrayOfRank<4> Array_w_t, THC_ERI thc_t, typename communicator_t, typename sArray_G_t>
      static auto eps_inv_head_w(memory::darray_t<Array_w_t, communicator_t> &dW_wqPQ, thc_t &thc,
                                 mf::MF &mf, const imag_axes_ft::IAFT *ft, sArray_G_t const &sG_tskij,
                                 nda::array<ComplexType, 4> const &P_skij, std::string div_treatment="gygi")
      -> std::tuple<nda::array<ComplexType, 2>, nda::array<ComplexType, 1> > {

        // Compute the head (i.e. G=G'=0 component) of the inverse dielectric function at finite q
        auto eps_inv_w = eval_eps_inv_q(dW_wqPQ, thc, mf);

        if (thc.MF()->nqpts_ibz() == 1 and div_treatment != "ignore_g0") {
          app_log(2, "eps_inv_head_w: nqpts_ibz == 1 while div_treatment != ignore. "
                     "CoQui will take div_treatment = ignore_g0 anyway!");
          div_treatment = "ignore_g0";
        }

        // Perform q=0 extrapolation on frequency domain data
        nda::array<ComplexType, 1> eps_inv_q0_w = 
          cell_head(extrapolate_eps_inv_q0(eps_inv_w, mf, div_treatment), mf, ft, sG_tskij, P_skij, div_treatment);

        return std::make_tuple(std::move(eps_inv_w), std::move(eps_inv_q0_w));
      }

      /**
       * Extract the head (G=G'=0 component) of the inverse symmetric dielectric function at finite q
       * 
       * Computes \epsilon^{q,-1}_{G=0,G'=0} - 1 from the screened interaction W(x,q,P,Q) in the THC product basis.
       * Works for W on both imaginary-time and Matsubara frequency axes.
       * 
       * @param dW_xqPQ    - [INPUT] screened interaction in the THC product basis
       *                             with shape [nx, nqpts_ibz, NP, NQ], where x is the axis index
       *                             (x can be time τ or Matsubara frequency iω)
       * @param thc        - [INPUT] THC-ERI instance
       * @param mf         - [INPUT] mean-field instance
       * @return - head of inverse dielectric function with shape [nx, nqpts_ibz],
       *           indexed as eps_inv_x(x_idx, q_idx)
       */
      template<nda::MemoryArrayOfRank<4> Array_w_t, THC_ERI thc_t, typename communicator_t>
      static auto eval_eps_inv_q(memory::darray_t<Array_w_t, communicator_t> &dW_xqPQ,
                                 thc_t &thc, mf::MF &mf) {
        auto [nx_loc, nq_loc, NP_loc, NQ_loc] = dW_xqPQ.local_shape();
        auto x_rng = dW_xqPQ.local_range(0);
        auto qpt_rng = dW_xqPQ.local_range(1);
        auto P_rng = dW_xqPQ.local_range(2);
        auto Q_rng = dW_xqPQ.local_range(3);
        auto [nx, nqpts_ibz, NP, NQ] = dW_xqPQ.global_shape();

        nda::array<ComplexType, 2> eps_inv_x(nx, nqpts_ibz);
        eps_inv_x() = 0.0;
        nda::array<ComplexType, 1> Chi_bar_Q_conj(NQ_loc);
        nda::array<ComplexType, 1> buffer_P(NP_loc);
        const double fpi = 4.0*3.14159265358979323846;
        auto Chi_bar_qu = thc.basis_bar_head();
        auto Wloc = dW_xqPQ.local();
        for (auto [iq, q] : itertools::enumerate(qpt_rng)) {

          auto qpts = mf.Qpts_ibz(q);
          double q_abs2 = qpts(0)*qpts(0) + qpts(1)*qpts(1) + qpts(2)*qpts(2);

          Chi_bar_Q_conj = nda::conj(Chi_bar_qu(q, Q_rng));
          double factor = (q_abs2 / fpi) * mf.volume();
          for (auto [ix, x_idx] : itertools::enumerate(x_rng)) {
            nda::blas::gemv(Wloc(ix, iq, nda::ellipsis{}), Chi_bar_Q_conj, buffer_P);
            eps_inv_x(x_idx, q) += factor * nda::blas::dot(Chi_bar_qu(q, P_rng), buffer_P);
          }
        }
        dW_xqPQ.communicator()->all_reduce_in_place_n(eps_inv_x.data(), eps_inv_x.size(), std::plus<>{});

        return eps_inv_x;
      }

      /**
       * Evaluate the head of a matrix, M_{G=0,G'=0}(t,q), for an arbitrary tensor, M(t,q,P,Q), in the thc product basis. 
       * @param dM_tqPQ - [INPUT] input tensor in the thc product basis
       * @param thc - [INPUT] thc-eri instance
       * @param mf - [INPUT] mean-field instance
       * @param bar_basis - [INPUT] bool (default = false). If true, use the "bar" basis, otherwise use the direct basis.
       * @return
       */
      template<nda::MemoryArrayOfRank<4> Array_w_t, THC_ERI thc_t, typename communicator_t>
      static auto head_from_prod_basis(memory::darray_t<Array_w_t, communicator_t> &dM_tqPQ,
                                 thc_t &thc, bool bar_basis = false) {
        auto [nt_loc, nq_loc, NP_loc, NQ_loc] = dM_tqPQ.local_shape();
        auto t_rng = dM_tqPQ.local_range(0);
        auto qpt_rng = dM_tqPQ.local_range(1);
        auto P_rng = dM_tqPQ.local_range(2);
        auto Q_rng = dM_tqPQ.local_range(3);
        auto [nts, nqpts_ibz, NP, NQ] = dM_tqPQ.global_shape();

        nda::array<ComplexType, 2> m_t(nts, nqpts_ibz);
        nda::array<ComplexType, 1> buffer_P(NP_loc);
        auto Mloc = dM_tqPQ.local();
        if(bar_basis) {
          // M(t,q) = sum_PQ B_bar(q,P) * M(t,q,P,Q) conj(B_bar(q,Q))
          auto Chi_bar_qu = thc.basis_bar_head();
          nda::array<ComplexType, 1> Chi_bar_Q_conj(NQ_loc);
          for (auto [iq, q] : itertools::enumerate(qpt_rng)) {
            Chi_bar_Q_conj = nda::conj(Chi_bar_qu(q, Q_rng));
            for (auto [it, t] : itertools::enumerate(t_rng)) {
              nda::blas::gemv(Mloc(it, iq, nda::ellipsis{}), Chi_bar_Q_conj, buffer_P);
              m_t(t, q) += nda::blas::dot(Chi_bar_qu(q, P_rng), buffer_P);
            }
          }
        } else {
          // M(t,q) = sum_PQ conj(B(q,P)) * M(t,q,P,Q) B(q,Q)
          auto Chi_qu = thc.basis_head();
          for (auto [iq, q] : itertools::enumerate(qpt_rng)) {
            for (auto [it, t] : itertools::enumerate(t_rng)) {
              nda::blas::gemv(Mloc(it, iq, nda::ellipsis{}), Chi_qu(q, Q_rng), buffer_P);
              m_t(t, q) += nda::blas::dotc(Chi_qu(q, P_rng), buffer_P);
            }
          }
        }
        dM_tqPQ.communicator()->all_reduce_in_place_n(m_t.data(), m_t.size(), std::plus<>{});

        return m_t;
      }

      /**
       * Find up to n closest points to origin along each signed Cartesian direction
       * For a uniform 3D grid centered at origin spanning (-0.5, 0.5] in each direction,
       * this function finds points with smallest coordinate magnitudes along
       * +b1, -b1, +b2, -b2, +b3, and -b3 directions.
       * @param Qpts      - [INPUT] array of q-points (shape: [nqpts, 3])
       * @param lattv     - [INPUT] lattice vectors (shape: [3, 3])
       * @param n         - [INPUT] number of closest points (at maximum) to return per direction
       * @param tolerance - [INPUT] threshold to consider a coordinate as zero (default: 1e-10)
       * @return array of 6 vectors containing indices for +b1, -b1, +b2, -b2, +b3, -b3 directions respectively
       */
      template<nda::ArrayOfRank<2> Array_2D_t, nda::ArrayOfRank<2> Array_2D_latt_t>
      static std::array<std::vector<int>, 6> find_n_closest_per_direction(
        Array_2D_t &&Qpts, Array_2D_latt_t &&lattv, int n, double tolerance=1e-10) {

        utils::check(n > 0, "g0_div_utils.hpp::find_n_closest_per_direction: n must be positive");

        if (Qpts.shape(0) == 1) return {{{0}, {0}, {0}, {0}, {0}, {0}}};
        
        // Convert to crystal coordinates using the lattice vectors
        nda::array<double, 2> Qpts_crys(Qpts.shape(0), 3);
        for (int iq = 0; iq < Qpts.shape(0); ++iq) {
          double tpiinv = 1.0 / (2.0 * 3.14159265358979); 
          nda::blas::gemv(tpiinv, lattv, Qpts(iq,nda::range::all), 0.0, Qpts_crys(iq,nda::range::all));
        }
        
        std::array<std::vector<int>, 6> result_indices;
        
        // For each Cartesian axis, collect the closest points on the positive and negative sides separately.
        for (int dir = 0; dir < 3; ++dir) {
          std::vector<std::pair<double, int>> positive_coord_idx_pairs;
          std::vector<std::pair<double, int>> negative_coord_idx_pairs;
          
          for (int i = 0; i < Qpts_crys.shape(0); ++i) {
            double coord = Qpts_crys(i, dir);
            
            // Check if other dimensions are zero
            bool other_dims_zero = true;
            for (int other_dir = 0; other_dir < 3; ++other_dir) {
              if (other_dir != dir && std::abs(Qpts_crys(i, other_dir)) > tolerance) {
                other_dims_zero = false;
                break;
              }
            }
            
            if (!other_dims_zero) continue;

            // treat -0.5 as 0.5 due to periodicity
            if (std::abs(coord + 0.5) < 1e-6) coord = std::abs(coord);

            if (coord > tolerance) {
              positive_coord_idx_pairs.push_back({coord, i});
            } else if (coord < -tolerance) {
              negative_coord_idx_pairs.push_back({std::abs(coord), i});
            }
          }
          
          std::sort(positive_coord_idx_pairs.begin(), positive_coord_idx_pairs.end());
          std::sort(negative_coord_idx_pairs.begin(), negative_coord_idx_pairs.end());

          int positive_count = std::min(n, static_cast<int>(positive_coord_idx_pairs.size()));
          for (int j = 0; j < positive_count; ++j) {
            result_indices[2 * dir].push_back(positive_coord_idx_pairs[j].second);
          }

          int negative_count = std::min(n, static_cast<int>(negative_coord_idx_pairs.size()));
          for (int j = 0; j < negative_count; ++j) {
            result_indices[2 * dir + 1].push_back(negative_coord_idx_pairs[j].second);
          }
        }
        
        return result_indices;
      }

      template<nda::ArrayOfRank<2> Array_q_t>
      static int find_smallest_qabs(Array_q_t &&Qpts, bool two_dim=false) {
        if (Qpts.shape(0) == 1) return 0;

        double min = -1;
        int idx = -1;
        for (int i=0; i<Qpts.shape(0); ++i) {
          auto qpt = Qpts(i,nda::range::all);
          double norm = std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          if (norm > 0.0 and min==-1 and (!two_dim or qpt(2)!=0.0)) {
            min = norm;
            idx = i;
          }
          else if (norm > 0.0 and norm<min and (!two_dim or qpt(2)==0.0)) {
            min = norm;
            idx = i;
          }
        }
        return idx;
      }

      /**
       * Find all indices of q-points with the smallest absolute value
       * Returns all q-points that share the same minimum |q| (accounting for symmetry)
       * @param Qpts - [INPUT] array of q-points (shape: [nqpts, 3])
       * @param two_dim - [INPUT] if true, only consider q-points with qpt(2)==0
       * @param include_gamma - [INPUT] if true, include gamma point (q=0)
       * @return vector of all indices with the minimum |q| value
       */
      template<nda::ArrayOfRank<2> Array_q_t>
      static std::vector<int> find_smallest_qabs_indices(Array_q_t &&Qpts, bool two_dim=false, 
                                                          bool include_gamma=false) {
        if (Qpts.shape(0) == 1) return {0};
        
        double min_norm = -1.0;
        constexpr double tolerance = 1e-10;
        
        // First pass: find the minimum norm
        for (int i=0; i<Qpts.shape(0); ++i) {
          auto qpt = Qpts(i,nda::range::all);
          double norm = std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          
          // Skip gamma point if not requested
          if (!include_gamma && norm < tolerance) continue;
          
          // For 2D, only consider points with qpt(2)==0
          if (two_dim && std::abs(qpt(2)) > tolerance) continue;
          
          if (min_norm < 0.0 || norm < min_norm) {
            min_norm = norm;
          }
        }
        
        // Second pass: collect all indices with the minimum norm
        std::vector<int> indices;
        for (int i=0; i<Qpts.shape(0); ++i) {
          auto qpt = Qpts(i,nda::range::all);
          double norm = std::sqrt( qpt(0)*qpt(0) + qpt(1)*qpt(1) + qpt(2)*qpt(2) );
          
          // Skip gamma point if not requested
          if (!include_gamma && norm < tolerance) continue;
          
          // For 2D, only consider points with qpt(2)==0
          if (two_dim && std::abs(qpt(2)) > tolerance) continue;
          
          if (std::abs(norm - min_norm) < tolerance) {
            indices.push_back(i);
          }
        }
        
        return indices;
      }

      template<nda::ArrayOfRank<1> Array_q_t, nda::ArrayOfRank<1> Array_eps_t>
      static auto extrapolate_to_q0(const Array_q_t &Qpts_abs2, const Array_eps_t &eps_inv_q, int fit_order,
                                    bool print=false) {

        long num_sample = Qpts_abs2.shape(0);
        if (num_sample == 1) {
          return eps_inv_q(0);
        }

        nda::matrix<ComplexType> A(num_sample, fit_order+1);
        for (int i = 0; i < num_sample; ++i) {
          A(i, 0) = 1.0;
          for (int j = 1; j <= fit_order; ++j) {
            A(i, j) = std::pow(Qpts_abs2(i), j);
          }
        }

        auto AT = nda::make_regular(nda::transpose(A));
        nda::array<ComplexType, 1> AT_b(fit_order+1);
        nda::blas::gemv(AT, eps_inv_q, AT_b);
        nda::matrix<ComplexType> ATA_inv(fit_order+1, fit_order+1);
        nda::blas::gemm(AT, A, ATA_inv);
        ATA_inv = nda::inverse(ATA_inv);

        nda::array<ComplexType, 1> x(fit_order+1);
        nda::blas::gemv(ATA_inv, AT_b, x);

        if (print) {
          for (size_t n=0; n<=fit_order; ++n)
            app_log(2, "    x({}) = {}", n, x(n));
          app_log(2, "");
        }

        return x(0);
      }

    }; // div_utils
  } // solvers
} // methods



#endif //COQUI_G0_DIV_UTILS_HPP
