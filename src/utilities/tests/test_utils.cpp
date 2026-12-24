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

#include <complex>

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"

#include "nda/nda.hpp"
#include "nda/linalg.hpp"
#include "utilities/test_common.hpp"
#include "utilities/Timer.hpp"
#include "utilities/interpolation_utils.hpp"
#include "utilities/madelung_utils.hpp"

namespace bdft_tests
{

using utils::VALUE_EQUAL;

TEST_CASE("interpolation", "[utilities]")
{
  // not really checking anything right now, just making sure they run without errors
  {
    std::vector<nda::array<double,2>> kp(4);
    kp[0] = nda::array<double,2>{ {0.0,0.0,0.0}, {0.5,0.0,0.0} };
    kp[1] = nda::array<double,2>{ {0.5,0.0,0.0}, {0.5,0.5,0.0} };
    kp[2] = nda::array<double,2>{ {0.5,0.5,0.0}, {0.5,0.5,0.5} };
    kp[3] = nda::array<double,2>{ {0.5,0.5,0.5}, {0.0,0.0,0.0} };
    nda::array<double,2> recv = {{0.0,6.0,8.0},{4.0,0.0,8.0},{4.0,6.0,0.0}};
    std::vector<std::string> id = {"K","G","G","M","M","R","R","G"};
    auto [kpath,idx] = utils::generate_kpath(recv,kp,id,10);
  }

  {
    nda::array<double,2> recv = {{0.0,6.0,8.0},{4.0,0.0,8.0},{4.0,6.0,0.0}};
    nda::array<long,1> mesh = {4,4,4};
    auto ws = utils::WS_rgrid(recv,mesh);
  }
}

TEST_CASE("madelung", "[utilities]")
{
  // -2 * madelung of a cubic and of a thin body-centered cell (La5Ni4O10, bohr) against an Ewald sum converged in alpha
  auto xi = [](nda::array<double,2> const& latt, long nk, long nfft) {
    nda::array<double,2> recv = 2*M_PI * nda::transpose(nda::inverse(nda::matrix<double>(latt)));
    nda::array<int,1> kp = {int(nk),int(nk),int(nk)}, fft = {int(nfft),int(nfft),int(nfft)};
    return -2 * utils::madelung(latt, recv, kp, fft, 1e-10);
  };
  nda::array<double,2> cubic = {{1.0,0.0,0.0},{0.0,1.0,0.0},{0.0,0.0,1.0}};
  VALUE_EQUAL(xi(cubic, 2, 24), 2.8372974794806 / 2, 1e-8);
  double a = 1.9804 / 0.529177210903, c = 16.376 / 0.529177210903;
  nda::array<double,2> bct = {{a,-a,c},{a,a,c},{-a,-a,c}};
  VALUE_EQUAL(xi(bct, 2, 60), 3 * -0.0095613985421526, 1e-8);
}


}

