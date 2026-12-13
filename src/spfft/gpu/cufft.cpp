// SPDX-License-Identifier: BSD-3-Clause

// cuFFT transforms of the cuFFT backend: CufftZxy, see cufft.hpp.
//
// The callbacks are compiled to LTO-IR fatbins (see spfft_add_lto_callback in src/CMakeLists.txt)
// and linked into the plans by cuFFT at plan creation, which needs libnvJitLink and libnvrtc at
// runtime and the shared cuFFT library.

#include "spfft/gpu/cufft.hpp"

#include <spfft/exceptions.hpp>

#include "spfft/allocator_util.hpp"
#include "spfft/gpu/buffer.hpp"
#include "spfft/gpu/cufft_zxy.hpp"
#include "spfft/gpu/memory.hpp"
#include "spfft/gpu/runtime.hpp"

#include <cuda_runtime_api.h>
#include <cufft.h>
#include <cufftXt.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace spfft::detail {

// LTO-IR fatbins of the callbacks, embedded at build time.
extern const unsigned char cufft_zxy_load_fatbin[];
extern const std::size_t cufft_zxy_load_fatbin_size;
extern const unsigned char cufft_zxy_store_fatbin[];
extern const std::size_t cufft_zxy_store_fatbin_size;

namespace {

// cuFFT 12.5 does not call the LTO callbacks of a single-precision batched 2D C2C plan with 512 or
// more batches for some plane sizes, and silently reads (load) or writes (store) the data it was
// given instead. Such transforms are executed in chunks of at most this many batches.
constexpr long long kMaxBatch2D = 511;

const char* cufft_result_string(cufftResult res) noexcept {
  switch (res) {
    case CUFFT_SUCCESS:
      return "CUFFT_SUCCESS";
    case CUFFT_INVALID_PLAN:
      return "CUFFT_INVALID_PLAN";
    case CUFFT_ALLOC_FAILED:
      return "CUFFT_ALLOC_FAILED";
    case CUFFT_INVALID_TYPE:
      return "CUFFT_INVALID_TYPE";
    case CUFFT_INVALID_VALUE:
      return "CUFFT_INVALID_VALUE";
    case CUFFT_INTERNAL_ERROR:
      return "CUFFT_INTERNAL_ERROR";
    case CUFFT_EXEC_FAILED:
      return "CUFFT_EXEC_FAILED";
    case CUFFT_SETUP_FAILED:
      return "CUFFT_SETUP_FAILED";
    case CUFFT_INVALID_SIZE:
      return "CUFFT_INVALID_SIZE";
    case CUFFT_UNALIGNED_DATA:
      return "CUFFT_UNALIGNED_DATA";
    case CUFFT_INVALID_DEVICE:
      return "CUFFT_INVALID_DEVICE";
    case CUFFT_NO_WORKSPACE:
      return "CUFFT_NO_WORKSPACE";
    case CUFFT_NOT_IMPLEMENTED:
      return "CUFFT_NOT_IMPLEMENTED";
    case CUFFT_NOT_SUPPORTED:
      return "CUFFT_NOT_SUPPORTED";
#if defined(CUFFT_VERSION) && (CUFFT_VERSION >= 12000)
    case CUFFT_NVRTC_FAILURE:
      return "CUFFT_NVRTC_FAILURE";
    case CUFFT_NVJITLINK_FAILURE:
      return "CUFFT_NVJITLINK_FAILURE";
#endif
    default:
      return nullptr;
  }
}

void cufft_check(cufftResult res, const char* context) {
  if (res != CUFFT_SUCCESS) {
    // A failing CUDA call inside cuFFT sets the thread's last error: clear it, so that it does not
    // fail an unrelated later check.
    gpu_clear_last_error();
    std::string msg = "SpFFT: cuFFT error in ";
    msg += context;
    msg += ": ";
    const char* name = cufft_result_string(res);
    msg += name ? name : std::to_string(static_cast<int>(res));
    if (res == CUFFT_ALLOC_FAILED) {
      throw MemoryAllocError(msg);
    }
    throw GPUFFTError(msg);
  }
}

// Move-only owner of a cuFFT plan handle.
class CufftHandle {
public:
  CufftHandle() noexcept = default;

  explicit CufftHandle(int device_id) : device_id_(device_id) {
    cufft_check(cufftCreate(&handle_), "cufftCreate");
    valid_ = true;
  }

  ~CufftHandle() noexcept { reset(); }

  CufftHandle(CufftHandle&& other) noexcept
      : handle_(other.handle_),
        device_id_(other.device_id_),
        valid_(std::exchange(other.valid_, false)) {}

  CufftHandle& operator=(CufftHandle&& other) noexcept {
    if (this != &other) {
      reset();
      handle_ = other.handle_;
      device_id_ = other.device_id_;
      valid_ = std::exchange(other.valid_, false);
    }
    return *this;
  }

  CufftHandle(const CufftHandle&) = delete;
  CufftHandle& operator=(const CufftHandle&) = delete;

  [[nodiscard]] cufftHandle get() const noexcept { return handle_; }
  [[nodiscard]] explicit operator bool() const noexcept { return valid_; }

private:
  void reset() noexcept {
    if (valid_) {
      NoThrowGpuDeviceGuard guard(device_id_);
      if (cufftDestroy(handle_) != CUFFT_SUCCESS) {
        gpu_clear_last_error();
      }
      valid_ = false;
    }
  }

  cufftHandle handle_ = 0;
  int device_id_ = 0;
  bool valid_ = false;
};

// Execute a plan of the given type; direction is only used by C2C and Z2Z plans.
void cufft_exec(cufftHandle plan, cufftType type, void* in, void* out, int direction) {
  cufftResult res = CUFFT_SUCCESS;
  switch (type) {
    case CUFFT_C2C:
      res = cufftExecC2C(plan, static_cast<cufftComplex*>(in), static_cast<cufftComplex*>(out),
                         direction);
      break;
    case CUFFT_Z2Z:
      res = cufftExecZ2Z(plan, static_cast<cufftDoubleComplex*>(in),
                         static_cast<cufftDoubleComplex*>(out), direction);
      break;
    case CUFFT_R2C:
      res = cufftExecR2C(plan, static_cast<cufftReal*>(in), static_cast<cufftComplex*>(out));
      break;
    case CUFFT_D2Z:
      res = cufftExecD2Z(plan, static_cast<cufftDoubleReal*>(in),
                         static_cast<cufftDoubleComplex*>(out));
      break;
    case CUFFT_C2R:
      res = cufftExecC2R(plan, static_cast<cufftComplex*>(in), static_cast<cufftReal*>(out));
      break;
    case CUFFT_Z2D:
      res = cufftExecZ2D(plan, static_cast<cufftDoubleComplex*>(in),
                         static_cast<cufftDoubleReal*>(out));
      break;
    default:
      throw InternalError("SpFFT: invalid cuFFT transform type");
  }
  cufft_check(res, "cufftExec");
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// CufftZxy
// ------------------------------------------------------------------------------------------------

namespace {

// The forward transform uses the split path (x FFT, then a y FFT over the x columns that hold
// sticks only) when at most this fraction of the x columns hold sticks. Measured for single
// precision on grids of 128^3 to 512^3, C2C and R2C: the split path breaks even with the 2D xy
// FFT at about 0.4, is up to 40% faster below and 10-60% slower above 0.5.
constexpr double kSplitMaxColumnFraction = 0.45;

// Number of planes per execution of a batched 2D FFT of num_planes planes, and of the last one.
// Single-precision C2C plans with callbacks are split into chunks of at most kMaxBatch2D planes
// (the cuFFT bug above); the others are not affected.
std::pair<long long, long long> xy_chunks(long long num_planes, bool chunked) {
  if (!chunked || num_planes <= kMaxBatch2D) {
    return {num_planes, num_planes};
  }
  const long long num_chunks = (num_planes + kMaxBatch2D - 1) / kMaxBatch2D;
  const long long chunk = (num_planes + num_chunks - 1) / num_chunks;
  return {chunk, num_planes - (num_chunks - 1) * chunk};
}

// A divisor of the callbacks.
CufftFastDiv fast_div(long long n) {
  if (n < 1) {
    throw InternalError("SpFFT: Invalid divisor of the cuFFT callbacks");
  }
  if (n > static_cast<long long>(std::numeric_limits<std::uint32_t>::max())) {
    throw NotImplementedError(
        "SpFFT: Grid too large for the cuFFT backend (more than 2^32 - 1 elements per xy plane); "
        "use the VkFFT backend");
  }
  return CufftFastDiv(static_cast<std::uint32_t>(n));
}

}  // namespace

struct CufftZxy::Impl {
  int device_id = 0;
  cudaStream_t stream = nullptr;
  bool r2c = false;
  bool dbl = false;
  bool distributed = false;
  long long dim_x = 1;
  long long dim_y = 1;
  long long dim_z = 1;
  long long dim_z_local = 1;
  long long dim_x_freq = 1;
  long long num_bwd_sticks = 0;  // z sticks
  long long num_fwd_sticks = 0;
  long long num_columns = 0;  // forward split path, else 0
  bool split = false;
  long long bwd_chunk = 0;  // planes per backward / forward xy FFT execution
  long long fwd_chunk = 0;

  cufftType c2c = CUFFT_C2C;
  cufftType r2c_type = CUFFT_R2C;
  cufftType c2r_type = CUFFT_C2R;

  // Maps and callback parameters, from the plan's allocator; they outlive the plans.
  std::shared_ptr<Allocator> allocator;
  GpuBuffer<std::byte> bwd_value_map;
  GpuBuffer<std::byte> fwd_value_map;
  GpuBuffer<std::byte> bwd_xy_map;
  GpuBuffer<std::byte> fwd_xy_map;
  GpuBuffer<std::byte> column_x;
  GpuBuffer<std::byte> z_base;
  GpuBuffer<std::byte> z_stride;
  GpuBuffer<std::byte> params_dev;
  void* caller_info = nullptr;  // params_dev.data(), passed by address to cuFFT
  CufftZxyParams params;        // the parameters of the next execution
  CufftZxyParams uploaded;      // the parameters on the device
  bool params_valid = false;
  GpuBuffer<std::byte> work;  // shared work area of all plans

  CufftHandle z_bwd;
  CufftHandle xy_bwd;
  CufftHandle xy_bwd_rest;
  CufftHandle xy_fwd;
  CufftHandle xy_fwd_rest;
  CufftHandle x_fwd;
  CufftHandle y_fwd;
  CufftHandle z_fwd;

  explicit Impl(const CufftZxyConfig& cfg)
      : device_id(cfg.device_id),
        stream(static_cast<cudaStream_t>(cfg.stream)),
        r2c(cfg.r2c),
        dbl(cfg.double_precision),
        distributed(!cfg.z_base.empty()),
        dim_x(cfg.dim_x),
        dim_y(cfg.dim_y),
        dim_z(cfg.dim_z),
        dim_z_local(cfg.dim_z_local),
        dim_x_freq(cfg.r2c ? cfg.dim_x / 2 + 1 : cfg.dim_x),
        num_bwd_sticks(static_cast<long long>(cfg.bwd_value_map.size()) / cfg.dim_z),
        num_fwd_sticks(static_cast<long long>(cfg.fwd_value_map.size()) / cfg.dim_z),
        c2c(cfg.double_precision ? CUFFT_Z2Z : CUFFT_C2C),
        r2c_type(cfg.double_precision ? CUFFT_D2Z : CUFFT_R2C),
        c2r_type(cfg.double_precision ? CUFFT_Z2D : CUFFT_C2R),
        allocator(cfg.allocator ? cfg.allocator : default_allocator()) {
    GpuDeviceGuard guard(device_id);
    gpu_init_context();

    const long long plane_size = dim_y * dim_x_freq;
    const auto num_xy_sticks = static_cast<long long>(cfg.fwd_xy_sticks.size());

    // Forward xy map. Local plans: the slot of a stick in the [z][slot] stick buffer is its index,
    // and the keys are ascending, so consecutive x of a plane row go to adjacent slots and the
    // stores coalesce.
    std::vector<std::int32_t> column_of(static_cast<std::size_t>(dim_x_freq), -1);
    for (std::int64_t key : cfg.fwd_xy_sticks) {
      column_of[static_cast<std::size_t>(key % dim_x_freq)] = 0;
    }
    std::vector<std::int32_t> columns;
    for (long long x = 0; x < dim_x_freq; ++x) {
      if (column_of[static_cast<std::size_t>(x)] == 0) {
        column_of[static_cast<std::size_t>(x)] = static_cast<std::int32_t>(columns.size());
        columns.push_back(static_cast<std::int32_t>(x));
      }
    }
    split = static_cast<double>(columns.size()) <=
            kSplitMaxColumnFraction * static_cast<double>(dim_x_freq);
    std::vector<std::int32_t> xy_map;
    if (split) {
      num_columns = static_cast<long long>(columns.size());
      xy_map.assign(static_cast<std::size_t>(dim_y * num_columns), -1);
      for (std::size_t s = 0; s < cfg.fwd_xy_sticks.size(); ++s) {
        const std::int64_t key = cfg.fwd_xy_sticks[s];
        xy_map[static_cast<std::size_t>(key / dim_x_freq * num_columns +
                                        column_of[static_cast<std::size_t>(key % dim_x_freq)])] =
            static_cast<std::int32_t>(s);
      }
    } else {
      xy_map.assign(static_cast<std::size_t>(plane_size), -1);
      for (std::size_t s = 0; s < cfg.fwd_xy_sticks.size(); ++s) {
        xy_map[static_cast<std::size_t>(cfg.fwd_xy_sticks[s])] = static_cast<std::int32_t>(s);
      }
    }

    // Stream-ordered uploads; the guard keeps the host vectors (columns, xy_map and those of cfg,
    // which the caller may destroy when this constructor throws) alive until they are done.
    {
      GpuStreamSyncGuard uploads(stream);
      bwd_value_map = upload(cfg.bwd_value_map);
      fwd_value_map = upload(cfg.fwd_value_map);
      bwd_xy_map = upload(cfg.bwd_xy_map);
      fwd_xy_map = upload(xy_map);
      if (split) {
        column_x = upload(columns);
      }
      z_base = upload(cfg.z_base);
      z_stride = upload(cfg.z_stride);
      uploads.synchronize();
    }

    params.bwd_value_map = as<std::int32_t>(bwd_value_map);
    params.fwd_value_map = as<std::int32_t>(fwd_value_map);
    params.bwd_xy_map = as<std::int32_t>(bwd_xy_map);
    params.fwd_xy_map = as<std::int32_t>(fwd_xy_map);
    params.column_x = as<std::int32_t>(column_x);
    params.z_base = as<std::int64_t>(z_base);
    params.z_stride = as<std::int64_t>(z_stride);
    params.dim_y = static_cast<std::uint32_t>(dim_y);
    params.dim_x_freq = static_cast<std::uint32_t>(dim_x_freq);
    // xy sticks: backward [stick][dim_z_local] (local: the z sticks [stick][dim_z]); forward
    // local [z][stick], distributed [stick][dim_z_local].
    params.bwd_xy_stride = static_cast<std::uint64_t>(dim_z_local);
    params.fwd_stride_z = distributed ? 1 : static_cast<std::uint64_t>(num_xy_sticks);
    params.fwd_stride_s = distributed ? static_cast<std::uint64_t>(dim_z_local) : 1;
    params.dim_z = fast_div(dim_z);
    params.plane = fast_div(plane_size);
    if (split && dim_z_local > 0) {
      params.plane_stride = fast_div(dim_z_local * num_columns);
      params.num_columns = fast_div(num_columns);
    }
    params_dev = alloc(sizeof(CufftZxyParams));
    caller_info = params_dev.data();

    // Plans. cuFFT keeps the callback name pointers and reads them when a plan is made: the names
    // are literals.
    std::size_t work_size = 0;
    const char* z_load = dbl ? "spfft_zxy_z_load_double" : "spfft_zxy_z_load";
    const char* z_load_exchange =
        dbl ? "spfft_zxy_z_load_exchange_double" : "spfft_zxy_z_load_exchange";
    const char* xy_load = dbl ? "spfft_zxy_xy_load_double" : "spfft_zxy_xy_load";
    const char* y_load = dbl ? "spfft_zxy_y_load_double" : "spfft_zxy_y_load";
    const char* xy_store = dbl ? "spfft_zxy_xy_store_double" : "spfft_zxy_xy_store";
    const char* y_store = dbl ? "spfft_zxy_y_store_double" : "spfft_zxy_y_store";
    const char* z_store = dbl ? "spfft_zxy_z_store_double" : "spfft_zxy_z_store";
    const char* z_store_exchange =
        dbl ? "spfft_zxy_z_store_exchange_double" : "spfft_zxy_z_store_exchange";
    long long n_z[1] = {dim_z};
    long long n_xy[2] = {dim_y, dim_x};

    // Backward z FFT, in place on the sticks [stick][z] (distributed: on the scratch buffer,
    // storing to the exchange buffer).
    if (num_bwd_sticks > 0) {
      z_bwd = make_plan(1, n_z, n_z, 1, dim_z, n_z, 1, dim_z, c2c, num_bwd_sticks, z_load,
                        distributed ? z_store_exchange : nullptr, work_size);
    }
    // Forward z FFT. Local: from the sticks [z][stick] to the nominal [stick][z] in the scratch
    // buffer. Distributed: in place on the scratch buffer, loading from the exchange buffer.
    if (num_fwd_sticks > 0) {
      if (distributed) {
        z_fwd = make_plan(1, n_z, n_z, 1, dim_z, n_z, 1, dim_z, c2c, num_fwd_sticks,
                          z_load_exchange, z_store, work_size);
      } else {
        z_fwd = make_plan(1, n_z, n_z, num_fwd_sticks, 1, n_z, 1, dim_z, c2c, num_fwd_sticks,
                          nullptr, z_store, work_size);
      }
    }

    if (dim_z_local > 0) {
      // Backward xy FFT: C2C in place on the output, or C2R from the nominal planes.
      if (r2c) {
        bwd_chunk = dim_z_local;
        xy_bwd = make_plan(2, n_xy, nullptr, 1, 0, nullptr, 1, 0, c2r_type, dim_z_local, xy_load,
                           nullptr, work_size);
      } else {
        long long rest = 0;
        std::tie(bwd_chunk, rest) = xy_chunks(dim_z_local, !dbl);
        xy_bwd = make_plan(2, n_xy, nullptr, 1, 0, nullptr, 1, 0, c2c, bwd_chunk, xy_load, nullptr,
                           work_size);
        if (rest != bwd_chunk) {
          xy_bwd_rest = make_plan(2, n_xy, nullptr, 1, 0, nullptr, 1, 0, c2c, rest, xy_load,
                                  nullptr, work_size);
        }
      }

      const cufftType fwd_type = r2c ? r2c_type : c2c;
      if (split) {
        // x FFT from the input into the planes, without a callback: a store callback makes it
        // slower than the data it saves.
        long long n_x[1] = {dim_x};
        long long freq_x[1] = {dim_x_freq};
        x_fwd = make_plan(1, n_x, n_x, 1, dim_x, freq_x, 1, dim_x_freq, fwd_type,
                          dim_y * dim_z_local, nullptr, nullptr, work_size);
        // y FFT over the columns with sticks, nominal data [y][z][column], in place.
        long long n_y[1] = {dim_y};
        const long long stride = dim_z_local * num_columns;
        y_fwd = make_plan(1, n_y, n_y, stride, 1, n_y, stride, 1, c2c, stride, y_load, y_store,
                          work_size);
      } else {
        // xy FFT from the input into the nominal planes.
        long long rest = 0;
        std::tie(fwd_chunk, rest) = xy_chunks(dim_z_local, !r2c && !dbl);
        xy_fwd = make_plan(2, n_xy, nullptr, 1, 0, nullptr, 1, 0, fwd_type, fwd_chunk, nullptr,
                           xy_store, work_size);
        if (rest != fwd_chunk) {
          xy_fwd_rest = make_plan(2, n_xy, nullptr, 1, 0, nullptr, 1, 0, fwd_type, rest, nullptr,
                                  xy_store, work_size);
        }
      }
    }

    work = alloc(work_size);
    for (const CufftHandle* plan :
         {&z_bwd, &xy_bwd, &xy_bwd_rest, &xy_fwd, &xy_fwd_rest, &x_fwd, &y_fwd, &z_fwd}) {
      // No work area to set for plans that need none (cufftSetWorkArea rejects nullptr).
      if (*plan && work_size > 0) {
        cufft_check(cufftSetWorkArea(plan->get(), work.data()), "cufftSetWorkArea");
      }
    }
  }

  [[nodiscard]] GpuBuffer<std::byte> alloc(std::size_t bytes) const {
    return GpuBuffer<std::byte>(allocator, bytes, MemoryType::GPU, stream, kGpuAlignment,
                                device_id);
  }

  // A device copy of host, enqueued on the stream.
  template <typename V>
  [[nodiscard]] GpuBuffer<std::byte> upload(const std::vector<V>& host) const {
    GpuBuffer<std::byte> buf = alloc(host.size() * sizeof(V));
    gpu_memcpy_async(buf.data(), host.data(), buf.bytes(), kMemcpyH2D, stream);
    return buf;
  }

  template <typename V>
  [[nodiscard]] static const V* as(const GpuBuffer<std::byte>& buf) noexcept {
    return reinterpret_cast<const V*>(buf.data());
  }

  CufftHandle make_plan(int rank, long long* n, long long* inembed, long long istride,
                        long long idist, long long* onembed, long long ostride, long long odist,
                        cufftType type, long long batch, const char* load, const char* store,
                        std::size_t& work_size) {
    CufftHandle plan(device_id);
    cufft_check(cufftSetAutoAllocation(plan.get(), 0), "cufftSetAutoAllocation");
    if (load) {
      cufft_check(cufftXtSetJITCallback(
                      plan.get(), load, cufft_zxy_load_fatbin, cufft_zxy_load_fatbin_size,
                      dbl ? CUFFT_CB_LD_COMPLEX_DOUBLE : CUFFT_CB_LD_COMPLEX, &caller_info),
                  "cufftXtSetJITCallback");
    }
    if (store) {
      cufft_check(cufftXtSetJITCallback(
                      plan.get(), store, cufft_zxy_store_fatbin, cufft_zxy_store_fatbin_size,
                      dbl ? CUFFT_CB_ST_COMPLEX_DOUBLE : CUFFT_CB_ST_COMPLEX, &caller_info),
                  "cufftXtSetJITCallback");
    }
    std::size_t size = 0;
    cufft_check(cufftMakePlanMany64(plan.get(), rank, n, inembed, istride, idist, onembed, ostride,
                                    odist, type, batch, &size),
                "cufftMakePlanMany64");
    cufft_check(cufftSetStream(plan.get(), stream), "cufftSetStream");
    work_size = std::max(work_size, size);
    return plan;
  }

  // Copy the parameters to the device, ordered on the stream, if they changed.
  void upload_params() {
    if (params_valid && params == uploaded) {
      return;
    }
    // From pageable memory: staged before the call returns, so params may change afterwards.
    gpu_check(cudaMemcpyAsync(params_dev.data(), &params, sizeof(CufftZxyParams),
                              cudaMemcpyHostToDevice, stream),
              "cudaMemcpyAsync");
    uploaded = params;
    params_valid = true;
  }

  void set_scale(double scale) {
    params.scale_f = static_cast<float>(scale);
    params.scale_d = scale;
  }

  [[nodiscard]] std::size_t complex_size() const noexcept {
    return dbl ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
  }

  // Execute the batched 2D FFTs of dim_z_local planes in chunks.
  void exec_planes(const CufftHandle& plan, const CufftHandle& rest_plan, long long chunk,
                   cufftType type, char* in, std::size_t in_plane, char* out, std::size_t out_plane,
                   int direction) const {
    for (long long z0 = 0; z0 < dim_z_local; z0 += chunk) {
      const CufftHandle& p = (dim_z_local - z0 >= chunk) ? plan : rest_plan;
      const auto uz0 = static_cast<std::size_t>(z0);
      cufft_exec(p.get(), type, in + uz0 * in_plane, out + uz0 * out_plane, direction);
    }
  }

  void backward_z(const void* input, void* sticks, void* scratch, double scale) {
    if (!z_bwd) {
      return;
    }
    params.input = input;
    params.z_sticks = sticks;
    set_scale(scale);
    upload_params();
    void* data = distributed ? scratch : sticks;
    cufft_exec(z_bwd.get(), c2c, data, data, CUFFT_INVERSE);
  }

  void backward_xy(const void* sticks, void* output, void* planes) {
    if (!xy_bwd) {
      return;
    }
    params.xy_sticks = const_cast<void*>(sticks);
    params.planes = r2c ? planes : output;
    upload_params();
    if (r2c) {
      cufft_exec(xy_bwd.get(), c2r_type, planes, output, CUFFT_INVERSE);
    } else {
      const std::size_t plane = static_cast<std::size_t>(dim_y * dim_x) * complex_size();
      exec_planes(xy_bwd, xy_bwd_rest, bwd_chunk, c2c, static_cast<char*>(output), plane,
                  static_cast<char*>(output), plane, CUFFT_INVERSE);
    }
  }

  void forward_xy(const void* input, void* sticks, void* planes, void* columns) {
    if (dim_z_local == 0) {
      return;
    }
    params.xy_sticks = sticks;
    params.planes = planes;
    upload_params();

    // Out-of-place C2C and R2C transforms leave their input unchanged.
    auto* in = static_cast<char*>(const_cast<void*>(input));
    const cufftType type = r2c ? r2c_type : c2c;
    if (split) {
      cufft_exec(x_fwd.get(), type, in, planes, CUFFT_FORWARD);
      cufft_exec(y_fwd.get(), c2c, columns, columns, CUFFT_FORWARD);
    } else {
      const std::size_t in_plane =
          static_cast<std::size_t>(dim_y * dim_x) * (r2c ? complex_size() / 2 : complex_size());
      const std::size_t out_plane = static_cast<std::size_t>(dim_y * dim_x_freq) * complex_size();
      exec_planes(xy_fwd, xy_fwd_rest, fwd_chunk, type, in, in_plane, static_cast<char*>(planes),
                  out_plane, CUFFT_FORWARD);
    }
  }

  void forward_z(const void* sticks, void* output, void* scratch, double scale) {
    if (!z_fwd) {
      return;
    }
    params.output = output;
    params.z_sticks = const_cast<void*>(sticks);
    set_scale(scale);
    upload_params();
    // Out of place (local) leaves the sticks unchanged.
    void* in = distributed ? scratch : const_cast<void*>(sticks);
    cufft_exec(z_fwd.get(), c2c, in, scratch, CUFFT_FORWARD);
  }
};

CufftZxy::CufftZxy() noexcept = default;

CufftZxy::CufftZxy(const CufftZxyConfig& cfg) : impl_(std::make_unique<Impl>(cfg)) {}

CufftZxy::~CufftZxy() noexcept = default;

CufftZxy::CufftZxy(CufftZxy&&) noexcept = default;

CufftZxy& CufftZxy::operator=(CufftZxy&&) noexcept = default;

std::size_t CufftZxy::backward_z_size() const noexcept {
  return static_cast<std::size_t>(impl_->num_bwd_sticks * impl_->dim_z);
}

std::size_t CufftZxy::forward_z_size() const noexcept {
  return static_cast<std::size_t>(impl_->num_fwd_sticks * impl_->dim_z);
}

std::size_t CufftZxy::forward_columns_size() const noexcept {
  return static_cast<std::size_t>(impl_->dim_y * impl_->dim_z_local * impl_->num_columns);
}

void CufftZxy::backward_z(const void* input, void* sticks, void* scratch, double scale) {
  impl_->backward_z(input, sticks, scratch, scale);
}

void CufftZxy::backward_xy(const void* sticks, void* output, void* planes) {
  impl_->backward_xy(sticks, output, planes);
}

void CufftZxy::forward_xy(const void* input, void* sticks, void* planes, void* columns) {
  impl_->forward_xy(input, sticks, planes, columns);
}

void CufftZxy::forward_z(const void* sticks, void* output, void* scratch, double scale) {
  impl_->forward_z(sticks, output, scratch, scale);
}

}  // namespace spfft::detail
