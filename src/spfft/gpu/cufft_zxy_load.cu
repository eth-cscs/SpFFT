// SPDX-License-Identifier: BSD-3-Clause

// cuFFT LTO load callbacks of CufftZxy (see gpu/cufft.cpp), compiled to an LTO-IR fatbin. They
// read CufftZxyParams (gpu/cufft_zxy.hpp) and ignore the data the execution was given.
//
// cuFFT declares the callbacks in C++ code it generates, so they must have C++ linkage and be
// declared in the global namespace with exactly these signatures. One entry point per precision.
// A plan with a load and a store callback needs them from different fatbins: the store callbacks
// are in gpu/cufft_zxy_store.cu.

#include <cufftXt.h>

#include "spfft/gpu/cufft_zxy.hpp"

namespace {

using spfft::detail::CufftZxyParams;

template <typename C>
__device__ __forceinline__ auto scale_of(const CufftZxyParams& p) {
  if constexpr (sizeof(C) == sizeof(cufftComplex)) {
    return p.scale_f;
  } else {
    return p.scale_d;
  }
}

// Map entry m of a load: m >= 0 reads element m * stride + offset of data, -1 is zero and
// -(k + 2) the conjugate of element k * stride + offset.
template <typename C>
__device__ __forceinline__ C load_entry(std::int32_t m, const void* data, unsigned long long stride,
                                        unsigned long long offset) {
  if (m == -1) {
    return C{0, 0};
  }
  const auto* d = static_cast<const C*>(data);
  if (m < -1) {
    const C v =
        d[static_cast<unsigned long long>(-static_cast<long long>(m) - 2) * stride + offset];
    return C{v.x, -v.y};
  }
  return d[static_cast<unsigned long long>(m) * stride + offset];
}

// Backward z FFT, offset = stick * dim_z + z: the input value of the stick element, scaled, its
// conjugate (R2C symmetry), or zero. Replaces filling the sticks.
template <typename C>
__device__ __forceinline__ C z_load(unsigned long long offset, void* caller_info) {
  const auto& p = *static_cast<const CufftZxyParams*>(caller_info);
  C v = load_entry<C>(__ldg(p.bwd_value_map + offset), p.input, 1, 0);
  const auto s = scale_of<C>(p);
  v.x *= s;
  v.y *= s;
  return v;
}

// Forward z FFT of a distributed plan, offset = stick * dim_z + z: the stick element from the
// exchange buffer. Replaces the unpack.
template <typename C>
__device__ __forceinline__ C z_load_exchange(unsigned long long offset, void* caller_info) {
  const auto& p = *static_cast<const CufftZxyParams*>(caller_info);
  const unsigned long long s = p.dim_z.div(offset);
  const unsigned long long z = offset - s * p.dim_z.n;
  return static_cast<const C*>(
      p.z_sticks)[static_cast<unsigned long long>(__ldg(p.z_base + z)) +
                  s * static_cast<unsigned long long>(__ldg(p.z_stride + z))];
}

// Backward xy FFT, offset = z * dim_y * dim_x_freq + y * dim_x_freq + x relative to the data of
// the execution: the stick element, its conjugate (R2C symmetry), or zero outside the sticks.
// Replaces the transpose.
template <typename C>
__device__ __forceinline__ C xy_load(const void* data_in, unsigned long long offset,
                                     void* caller_info) {
  const auto& p = *static_cast<const CufftZxyParams*>(caller_info);
  const unsigned long long off =
      offset + static_cast<unsigned long long>(static_cast<const C*>(data_in) -
                                               static_cast<const C*>(p.planes));
  const unsigned long long z = p.plane.div(off);
  return load_entry<C>(__ldg(p.bwd_xy_map + (off - z * p.plane.n)), p.xy_sticks, p.bwd_xy_stride,
                       z);
}

// Forward y FFT of the split path, offset = y * dim_z_local * num_columns + z * num_columns +
// column: reads (z, y, x = column_x[column]) from the x FFT output.
template <typename C>
__device__ __forceinline__ C y_load(unsigned long long offset, void* caller_info) {
  const auto& p = *static_cast<const CufftZxyParams*>(caller_info);
  const unsigned long long y = p.plane_stride.div(offset);
  const unsigned long long zc = offset - y * p.plane_stride.n;
  const unsigned long long z = p.num_columns.div(zc);
  const unsigned long long c = zc - z * p.num_columns.n;
  const auto x = static_cast<unsigned long long>(__ldg(p.column_x + c));
  return static_cast<const C*>(p.planes)[(z * p.dim_y + y) * p.dim_x_freq + x];
}

}  // namespace

__device__ cufftComplex spfft_zxy_z_load(void* /*data_in*/, unsigned long long offset,
                                         void* caller_info, void* /*shared_ptr*/) {
  return z_load<cufftComplex>(offset, caller_info);
}

__device__ cufftDoubleComplex spfft_zxy_z_load_double(void* /*data_in*/, unsigned long long offset,
                                                      void* caller_info, void* /*shared_ptr*/) {
  return z_load<cufftDoubleComplex>(offset, caller_info);
}

__device__ cufftComplex spfft_zxy_z_load_exchange(void* /*data_in*/, unsigned long long offset,
                                                  void* caller_info, void* /*shared_ptr*/) {
  return z_load_exchange<cufftComplex>(offset, caller_info);
}

__device__ cufftDoubleComplex spfft_zxy_z_load_exchange_double(void* /*data_in*/,
                                                               unsigned long long offset,
                                                               void* caller_info,
                                                               void* /*shared_ptr*/) {
  return z_load_exchange<cufftDoubleComplex>(offset, caller_info);
}

__device__ cufftComplex spfft_zxy_xy_load(void* data_in, unsigned long long offset,
                                          void* caller_info, void* /*shared_ptr*/) {
  return xy_load<cufftComplex>(data_in, offset, caller_info);
}

__device__ cufftDoubleComplex spfft_zxy_xy_load_double(void* data_in, unsigned long long offset,
                                                       void* caller_info, void* /*shared_ptr*/) {
  return xy_load<cufftDoubleComplex>(data_in, offset, caller_info);
}

__device__ cufftComplex spfft_zxy_y_load(void* /*data_in*/, unsigned long long offset,
                                         void* caller_info, void* /*shared_ptr*/) {
  return y_load<cufftComplex>(offset, caller_info);
}

__device__ cufftDoubleComplex spfft_zxy_y_load_double(void* /*data_in*/, unsigned long long offset,
                                                      void* caller_info, void* /*shared_ptr*/) {
  return y_load<cufftDoubleComplex>(offset, caller_info);
}
