// SPDX-License-Identifier: BSD-3-Clause

// cuFFT LTO store callbacks of CufftZxy (see gpu/cufft.cpp), compiled to an LTO-IR fatbin. They
// read CufftZxyParams (gpu/cufft_zxy.hpp) and do not write the data the execution was given.
//
// cuFFT declares the callbacks in C++ code it generates, so they must have C++ linkage and be
// declared in the global namespace with exactly these signatures. One entry point per precision.
// The load callbacks are in gpu/cufft_zxy_load.cu (a plan's load and store callback must come
// from different fatbins).

#include <cufftXt.h>

#include "spfft/gpu/cufft_zxy.hpp"

namespace {

using spfft::detail::CufftZxyParams;

// Write a forward stick element (xy stick s, plane z) to the xy side.
template <typename C>
__device__ __forceinline__ void store_xy_stick(const CufftZxyParams& p, std::int32_t s,
                                               unsigned long long z, C element) {
  if (s >= 0) {
    static_cast<C*>(p.xy_sticks)[z * p.fwd_stride_z +
                                 static_cast<unsigned long long>(s) * p.fwd_stride_s] = element;
  }
}

// Forward xy FFT (2D path), offset = z * dim_y * dim_x_freq + y * dim_x_freq + x relative to the
// data of the execution: writes stick elements to the xy side, drops the rest. Replaces the
// transpose (local) or the pack (distributed).
template <typename C>
__device__ __forceinline__ void xy_store(const void* data_out, unsigned long long offset,
                                         C element, void* caller_info) {
  const auto& p = *static_cast<const CufftZxyParams*>(caller_info);
  const unsigned long long off =
      offset + static_cast<unsigned long long>(static_cast<const C*>(data_out) -
                                               static_cast<const C*>(p.planes));
  const unsigned long long z = p.plane.div(off);
  store_xy_stick(p, __ldg(p.fwd_xy_map + (off - z * p.plane.n)), z, element);
}

// Forward y FFT of the split path, offset = y * dim_z_local * num_columns + z * num_columns +
// column: writes stick elements to the xy side, drops the rest.
template <typename C>
__device__ __forceinline__ void y_store(unsigned long long offset, C element, void* caller_info) {
  const auto& p = *static_cast<const CufftZxyParams*>(caller_info);
  const unsigned long long y = p.plane_stride.div(offset);
  const unsigned long long zc = offset - y * p.plane_stride.n;
  const unsigned long long z = p.num_columns.div(zc);
  const unsigned long long c = zc - z * p.num_columns.n;
  store_xy_stick(p, __ldg(p.fwd_xy_map + y * p.num_columns.n + c), z, element);
}

// Backward z FFT of a distributed plan, offset = stick * dim_z + z: writes the stick element to
// the exchange buffer. Replaces the pack.
template <typename C>
__device__ __forceinline__ void z_store_exchange(unsigned long long offset, C element,
                                                 void* caller_info) {
  const auto& p = *static_cast<const CufftZxyParams*>(caller_info);
  const unsigned long long s = p.dim_z.div(offset);
  const unsigned long long z = offset - s * p.dim_z.n;
  static_cast<C*>(p.z_sticks)[static_cast<unsigned long long>(__ldg(p.z_base + z)) +
                              s * static_cast<unsigned long long>(__ldg(p.z_stride + z))] =
      element;
}

// Forward z FFT, offset = stick * dim_z + z: writes the scaled element to its output value, drops
// the rest. Replaces the compress.
template <typename C>
__device__ __forceinline__ void z_store(unsigned long long offset, C element, void* caller_info) {
  const auto& p = *static_cast<const CufftZxyParams*>(caller_info);
  const std::int32_t i = __ldg(p.fwd_value_map + offset);
  if (i >= 0) {
    if constexpr (sizeof(C) == sizeof(cufftComplex)) {
      element.x *= p.scale_f;
      element.y *= p.scale_f;
    } else {
      element.x *= p.scale_d;
      element.y *= p.scale_d;
    }
    static_cast<C*>(p.output)[i] = element;
  }
}

}  // namespace

__device__ void spfft_zxy_xy_store(void* data_out, unsigned long long offset,
                                   cufftComplex element, void* caller_info,
                                   void* /*shared_ptr*/) {
  xy_store(data_out, offset, element, caller_info);
}

__device__ void spfft_zxy_xy_store_double(void* data_out, unsigned long long offset,
                                          cufftDoubleComplex element, void* caller_info,
                                          void* /*shared_ptr*/) {
  xy_store(data_out, offset, element, caller_info);
}

__device__ void spfft_zxy_y_store(void* /*data_out*/, unsigned long long offset,
                                  cufftComplex element, void* caller_info,
                                  void* /*shared_ptr*/) {
  y_store(offset, element, caller_info);
}

__device__ void spfft_zxy_y_store_double(void* /*data_out*/, unsigned long long offset,
                                         cufftDoubleComplex element, void* caller_info,
                                         void* /*shared_ptr*/) {
  y_store(offset, element, caller_info);
}

__device__ void spfft_zxy_z_store_exchange(void* /*data_out*/, unsigned long long offset,
                                           cufftComplex element, void* caller_info,
                                           void* /*shared_ptr*/) {
  z_store_exchange(offset, element, caller_info);
}

__device__ void spfft_zxy_z_store_exchange_double(void* /*data_out*/, unsigned long long offset,
                                                  cufftDoubleComplex element, void* caller_info,
                                                  void* /*shared_ptr*/) {
  z_store_exchange(offset, element, caller_info);
}

__device__ void spfft_zxy_z_store(void* /*data_out*/, unsigned long long offset,
                                  cufftComplex element, void* caller_info,
                                  void* /*shared_ptr*/) {
  z_store(offset, element, caller_info);
}

__device__ void spfft_zxy_z_store_double(void* /*data_out*/, unsigned long long offset,
                                         cufftDoubleComplex element, void* caller_info,
                                         void* /*shared_ptr*/) {
  z_store(offset, element, caller_info);
}
