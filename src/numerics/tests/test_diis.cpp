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


#undef NDEBUG

#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "IO/app_loggers.h"

#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "numerics/nda_functions.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "numerics/iter_scf/iter_scf_t.hpp"

namespace bdft_tests
{

using iter_scf::Heff;
using Array_4D = nda::array<ComplexType, 4>;

// The state is its own residual, so the extrapolated state is the residual DIIS predicts.
struct state_residual : iter_scf::diis_residual<Heff> {
  bool get_diis_residual(Heff& res) override {
    res = current_state->get();
    return true;
  }
};

// Output minus input of the fixed-point map
struct fixed_point_residual : iter_scf::diis_residual<Heff> {
  Array_4D input;
  bool get_diis_residual(Heff& res) override {
    res.set_heff(nda::make_regular(current_state->get().get_heff() - input));
    return true;
  }
};

template<typename Residual>
struct diis_fixture {
  iter_scf::VSpace<Heff> x_vsp{"test_diis_vectors.h5"}, res_vsp{"test_diis_residuals.h5"};
  iter_scf::opt_state<Heff> state;
  Residual residual;
  iter_scf::diis_alg<Heff> alg;

  diis_fixture(const Array_4D& start) {
    state.initialize(Heff(start));
    residual.init(&x_vsp, &state);
    alg.init(&state, &residual, &x_vsp, &res_vsp, 6, true, Heff(start));
    alg.grow_xvsp_only = false;
  }
  ~diis_fixture() {
    std::remove("test_diis_vectors.h5");
    std::remove("test_diis_residuals.h5");
  }
};

double norm(const Array_4D& a) { return std::sqrt(std::real(Heff(a).dot_prod(Heff(a)))); }

TEST_CASE("diis_residual_scales", "[iter_scf]")
{
  // Orthogonal residuals of very different size: the smallest one must carry the extrapolation.
  Array_4D r(1, 1, 1, 3);
  r() = 0;
  diis_fixture<state_residual> diis(r);
  double const size[] = {1.0, 1e-3, 1e-7};
  for (int i = 0; i < 3; ++i) {
    r() = 0;
    r(0, 0, 0, i) = size[i];
    diis.alg.next_step(Heff(r));
  }
  REQUIRE(norm(diis.alg.get_extrapolated_state().get_heff()) < 1.001e-7);
}

TEST_CASE("diis_cancelling_residuals", "[iter_scf]")
{
  // r and -r: B is singular, and its null vector is the solution.
  Array_4D r(1, 1, 1, 1);
  r() = 1.0;
  diis_fixture<state_residual> diis(r);
  diis.alg.next_step(Heff(r));
  r() = -1.0;
  diis.alg.next_step(Heff(r));
  REQUIRE(norm(diis.alg.get_extrapolated_state().get_heff()) < 1e-10);
}

TEST_CASE("diis_iterated_past_convergence", "[iter_scf]")
{
  // x = a x + b, iterated until the residuals are round-off: x stays at the fixed point.
  long const n = 20;
  Array_4D a(1, 1, 1, n), b(1, 1, 1, n), exact(1, 1, 1, n);
  for (long i = 0; i < n; ++i) {
    a(0, 0, 0, i) = -0.6 + 1.5 * i / (n - 1);
    b(0, 0, 0, i) = std::cos(3.0 * i);
    exact(0, 0, 0, i) = b(0, 0, 0, i) / (1.0 - a(0, 0, 0, i));
  }
  Array_4D x = b;
  diis_fixture<fixed_point_residual> diis(x);
  for (int it = 0; it < 150; ++it) {
    Array_4D x_new = a * x + b;
    diis.residual.input = x;
    x = diis.alg.next_step(Heff(x_new)) ? diis.alg.get_extrapolated_state().get_heff() : x_new;
    if (it >= 100) REQUIRE(norm(nda::make_regular(x - exact)) < 1e-10);
  }
}

}
