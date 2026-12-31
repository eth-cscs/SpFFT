// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/config.h>
#include <spfft/enums.h>
#include <spfft/errors.h>
#include <spfft/allocator.hpp>
#include <spfft/communicator.hpp>
#include <spfft/exceptions.hpp>
#include <spfft/options.hpp>
#include <spfft/plan_3d_sparse_c2c.hpp>
#include <spfft/plan_3d_sparse_r2c.hpp>
#include <spfft/types.hpp>

// Feature-specific APIs are not included here, so that this header never requires MPI or GPU
// headers. Include them explicitly when needed:
//   #include <spfft/mpi.hpp>  (builds with MPI support)
//   #include <spfft/gpu.hpp>  (builds with CUDA or HIP support)
