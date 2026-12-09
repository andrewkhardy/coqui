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


#ifdef __linux__
#include <sys/sysinfo.h>
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <algorithm>
#include <fstream>
#include <string>
#endif
#include "IO/app_loggers.h"
#if defined(ENABLE_CUDA)
#include "cuda_runtime.h"
#endif

namespace utils {

std::size_t freemem()
{
#ifdef __linux__
  // node memory, capped by /dev/shm (MPI shared windows) and every cgroup v2 limit above this process (Slurm, systemd)
  struct sysinfo si;
  sysinfo(&si);
  std::size_t mem = (si.freeram + si.bufferram) * si.mem_unit;
  struct statvfs shm;
  if (statvfs("/dev/shm", &shm) == 0) mem = std::min<std::size_t>(mem, shm.f_bavail * shm.f_frsize);
  std::ifstream cg("/proc/self/cgroup");
  std::string line, path;
  while (std::getline(cg, line)) if (line.rfind("0::", 0) == 0) path = line.substr(3);
  for (; !path.empty(); path.resize(path.find_last_of('/'))) {
    std::ifstream fmax("/sys/fs/cgroup" + path + "/memory.max"), fcur("/sys/fs/cgroup" + path + "/memory.current");
    std::size_t max, cur;  // memory.max "max" (no limit) fails to parse
    if (fmax >> max and fcur >> cur) mem = std::min(mem, max - std::min(cur, max));
  }
  return mem >> 20;
#else
  return 0;
#endif
}

std::size_t freemem_device()
{
#if defined(ENABLE_CUDA)
  std::size_t free_, tot_;
  cudaMemGetInfo(&free_, &tot_);
  return std::size_t( double(free_) / 1024.0 / 1024.0 );  
#elif defined(ENABLE_HIP)
  std::size_t free_, tot_;
  hipMemGetInfo(&free_, &tot_);
  return std::size_t( double(free_) / 1024.0 / 1024.0 );  
#else
  return 0;
#endif
}

void memory_report(int io_lvl, std::string message)
{
  if(message.size() > 0) app_log(io_lvl,"  memory report: " + message); 
  app_log(io_lvl, "  --> CPU Memory Available: {} \n ", freemem());
#if defined(ENABLE_CUDA)
  std::size_t free_, tot_;
  cudaMemGetInfo(&free_, &tot_);
  app_log(io_lvl, "  --> GPU Memory Available: {},  Total in MB: {} ",
                  free_ / 1024.0 / 1024.0, tot_ / 1024.0 / 1024.0 );
#elif defined(ENABLE_HIP)
  std::size_t free_, tot_;
  hipMemGetInfo(&free_, &tot_);
  app_log(io_lvl, "  --> GPU Memory Available: {},  Total in MB: {} ",
                  free_ / 1024.0 / 1024.0, tot_ / 1024.0 / 1024.0 );
#endif
  app_log_flush();
}

}

