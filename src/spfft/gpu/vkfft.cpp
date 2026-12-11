// SPDX-License-Identifier: BSD-3-Clause

#include "spfft/gpu/vkfft.hpp"

#include <spfft/exceptions.hpp>

#include "spfft/gpu/runtime.hpp"

#if defined(SPFFT_CUDA)
#define VKFFT_BACKEND 1
#include <cuda.h>
#include <nvrtc.h>
#elif defined(SPFFT_ROCM)
#define VKFFT_BACKEND 2
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#endif

#include <vkFFT.h>

#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace spfft::detail {

namespace {

// VkFFT launches and unloads its kernels with the CUDA driver API, which needs a current context:
// bind the primary context of the active device if the calling thread has none yet (a thread that
// has not used the runtime). HIP binds it implicitly.
void bind_driver_context() {
#if VKFFT_BACKEND == 1
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
    gpu_init_context();
  }
#endif
}

void bind_driver_context_noexcept() noexcept {
#if VKFFT_BACKEND == 1
  CUcontext ctx = nullptr;
  if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
    gpu_ignore(cudaFree(nullptr));
  }
#endif
}

std::mutex& vkfft_init_mutex() {
  static std::mutex m;
  return m;
}

void vkfft_check(VkFFTResult res, const char* context) {
  if (res != VKFFT_SUCCESS) {
    // A failed runtime call inside VkFFT (e.g. an allocation) also set the per-thread last error.
    gpu_clear_last_error();
    std::string msg = "SpFFT: VkFFT error in ";
    msg += context;
    msg += ": ";
    const char* err = getVkFFTErrorString(res);
    if (err) {
      msg += err;
    } else {
      msg += std::to_string(static_cast<int>(res));
    }
    if (res == VKFFT_ERROR_MALLOC_FAILED || res == VKFFT_ERROR_FAILED_TO_ALLOCATE ||
        res == VKFFT_ERROR_FAILED_TO_ALLOCATE_MEMORY) {
      throw MemoryAllocError(msg);
    }
    throw GPUFFTError(msg);
  }
}

// VkFFT rebinds a launch buffer only when the address of the pointer (void**) passed changes,
// not when the pointer stored at the same address changes. Alternating two slots guarantees
// rebinding whenever the buffer pointer changes.
struct BufferSlot {
  void* slot[2] = {nullptr, nullptr};
  int current = 0;

  void** bind(void* p) noexcept {
    if (slot[current] != p) {
      current ^= 1;
      slot[current] = p;
    }
    return &slot[current];
  }
};

}  // namespace

struct VkfftApp::Impl {
  int device_id = 0;
  bool inverse = false;
  bool is_input_formatted = false;
  bool is_output_formatted = false;
#if defined(SPFFT_CUDA)
  CUdevice vkfft_device = 0;
  cudaStream_t stream = nullptr;
#elif defined(SPFFT_ROCM)
  hipDevice_t vkfft_device = 0;
  hipStream_t stream = nullptr;
#endif
  pfUINT buffer_bytes = 0;
  pfUINT input_buffer_bytes = 0;
  pfUINT output_buffer_bytes = 0;
  BufferSlot buffer_slot;
  BufferSlot input_slot;
  BufferSlot output_slot;
  // On the heap: VkFFT keeps pointers into the application, so it must not move. Owned by the
  // Impl, which deletes it with deleteVkFFT.
  VkFFTApplication* app = nullptr;

  explicit Impl(const VkfftConfig& cfg)
      : device_id(cfg.device_id),
        inverse(cfg.inverse),
        is_input_formatted(cfg.is_input_formatted),
        is_output_formatted(cfg.is_output_formatted),
        stream(static_cast<decltype(stream)>(cfg.stream)),
        buffer_bytes(static_cast<pfUINT>(cfg.buffer_bytes)),
        input_buffer_bytes(static_cast<pfUINT>(cfg.input_buffer_bytes)),
        output_buffer_bytes(static_cast<pfUINT>(cfg.output_buffer_bytes)) {
    GpuDeviceGuard guard(device_id);
    gpu_init_context();

#if defined(SPFFT_CUDA)
    const CUresult cu_res = cuDeviceGet(&vkfft_device, device_id);
    if (cu_res != CUDA_SUCCESS) {
      throw GPUError("SpFFT: cuDeviceGet failed with code " +
                     std::to_string(static_cast<int>(cu_res)));
    }
#elif defined(SPFFT_ROCM)
    vkfft_device = device_id;
#endif

    VkFFTConfiguration c = {};
    c.FFTdim = static_cast<pfUINT>(cfg.fft_dim);
    for (int i = 0; i < cfg.fft_dim; ++i) {
      c.size[i] = static_cast<pfUINT>(cfg.size[static_cast<std::size_t>(i)]);
      c.omitDimension[i] = cfg.omit_dimension[static_cast<std::size_t>(i)] ? 1 : 0;
    }
    c.device = &vkfft_device;
    c.stream = &stream;
    c.num_streams = 1;
    c.doublePrecision = cfg.double_precision ? 1 : 0;
    if (cfg.coalesced_memory != 0) {
      c.coalescedMemory = static_cast<pfUINT>(cfg.coalesced_memory);
    }
    c.performR2C = cfg.perform_r2c ? 1 : 0;

    c.bufferSize = &buffer_bytes;
    c.buffer = nullptr;  // Bound at launch time via VkFFTLaunchParams.

    for (int i = 0; i < cfg.fft_dim; ++i) {
      if (cfg.buffer_stride[static_cast<std::size_t>(i)] != 0) {
        c.bufferStride[i] = static_cast<pfUINT>(cfg.buffer_stride[static_cast<std::size_t>(i)]);
      }
    }

    if (cfg.inverse) {
      c.makeInversePlanOnly = 1;
    } else {
      c.makeForwardPlanOnly = 1;
    }

    if (cfg.is_input_formatted) {
      c.isInputFormatted = 1;
      c.inputBufferSize = &input_buffer_bytes;
      c.inputBuffer = nullptr;
      for (int i = 0; i < cfg.fft_dim; ++i) {
        if (cfg.input_buffer_stride[static_cast<std::size_t>(i)] != 0) {
          c.inputBufferStride[i] =
              static_cast<pfUINT>(cfg.input_buffer_stride[static_cast<std::size_t>(i)]);
        }
      }
    }

    if (cfg.is_output_formatted) {
      c.isOutputFormatted = 1;
      c.outputBufferSize = &output_buffer_bytes;
      c.outputBuffer = nullptr;
      for (int i = 0; i < cfg.fft_dim; ++i) {
        if (cfg.output_buffer_stride[static_cast<std::size_t>(i)] != 0) {
          c.outputBufferStride[i] =
              static_cast<pfUINT>(cfg.output_buffer_stride[static_cast<std::size_t>(i)]);
        }
      }
    }

    if (cfg.frequency_zero_padding) {
      bool any_pad = false;
      for (int i = 0; i < cfg.fft_dim; ++i) {
        const auto& zb = cfg.zeropad[static_cast<std::size_t>(i)];
        if (zb.width() > 0) {
          any_pad = true;
          c.performZeropadding[i] = 1;
          c.fft_zeropad_left[i] = static_cast<pfUINT>(zb.left);
          c.fft_zeropad_right[i] = static_cast<pfUINT>(zb.right);
        }
      }
      c.frequencyZeroPadding = any_pad ? 1 : 0;
    }

    // VkFFT calls setlocale() during plan initialization unless serialized.
    std::lock_guard<std::mutex> lock(vkfft_init_mutex());
    InitializedApp initial = initialize(c);
    vkfft_check(initial.second, "initializeVkFFT");

    // VkFFT computes an even R2C axis too long for shared memory as a C2C FFT of half the length
    // (bigSequenceEvenR2C), which gives wrong results (NaN) for the plans of SpFFT. Its other
    // algorithm for real transforms of any length does not have that problem.
    if (cfg.perform_r2c && big_sequence_even_r2c(initial.first.get(), cfg)) {
      c.forceCallbackVersionRealTransforms = 1;
      initial.first.reset();  // free the discarded plan's memory first
      initial = initialize(c);
      vkfft_check(initial.second, "initializeVkFFT");
    }

    if (cfg.strided_batch_alignment != 0 && align_strided_batches(initial.first.get(), c, cfg)) {
      // An aligned batch can be larger than VkFFT's choice and need more shared memory than
      // available: keep the plan of VkFFT's choice then, without compiling it again.
      InitializedApp aligned = initialize(c);
      if (aligned.second == VKFFT_SUCCESS) {
        initial.first = std::move(aligned.first);
      } else {
        gpu_clear_last_error();
      }
    }
    app = initial.first.release();
  }

  [[nodiscard]] static bool big_sequence_even_r2c(const VkFFTApplication* initialized,
                                                  const VkfftConfig& cfg) noexcept {
    const VkFFTPlan* plan =
        cfg.inverse ? initialized->localFFTPlan_inverse : initialized->localFFTPlan;
    return plan != nullptr && plan->bigSequenceEvenR2C != 0;
  }

  // Deletes an initialized application. The caller holds vkfft_init_mutex().
  struct InitializedAppDeleter {
    void operator()(VkFFTApplication* a) const noexcept {
      deleteVkFFT(a);
      delete a;
    }
  };
  using InitializedApp =
      std::pair<std::unique_ptr<VkFFTApplication, InitializedAppDeleter>, VkFFTResult>;

  // A new application initialized with c (null if that failed: initializeVkFFT cleans up after a
  // failure), and the result of initializeVkFFT.
  static InitializedApp initialize(const VkFFTConfiguration& c) {
    std::unique_ptr<VkFFTApplication> a = std::make_unique<VkFFTApplication>();
    const VkFFTResult res = initializeVkFFT(a.get(), c);
    if (res != VKFFT_SUCCESS) {
      return {nullptr, res};
    }
    return {std::unique_ptr<VkFFTApplication, InitializedAppDeleter>(a.release()), res};
  }

  // Sets c.groupedBatch of the strided axes whose batch of the initialized plan is not aligned
  // (see VkfftConfig::strided_batch_alignment). Returns whether any was set.
  static bool align_strided_batches(const VkFFTApplication* initialized, VkFFTConfiguration& c,
                                    const VkfftConfig& cfg) {
    const VkFFTPlan* plan =
        cfg.inverse ? initialized->localFFTPlan_inverse : initialized->localFFTPlan;
    if (plan == nullptr) {
      return false;
    }
    const pfUINT complex_bytes = cfg.double_precision ? 16 : 8;
    const pfUINT step = cfg.strided_batch_alignment >= complex_bytes
                            ? static_cast<pfUINT>(cfg.strided_batch_alignment) / complex_bytes
                            : 1;
    bool changed = false;
    for (int i = 1; i < cfg.fft_dim; ++i) {
      // Only single-upload axes: four-step axes batch differently per upload.
      if (c.omitDimension[i] != 0 || plan->numAxisUploads[i] != 1) {
        continue;
      }
      const pfUINT batch = plan->axes[i][0].groupedBatch;
      const pfUINT aligned = batch < step ? step : (batch / step) * step;
      if (aligned != batch) {
        c.groupedBatch[i] = aligned;
        changed = true;
      }
    }
    return changed;
  }

  ~Impl() noexcept {
    if (app) {
      NoThrowGpuDeviceGuard guard(device_id);
      bind_driver_context_noexcept();
      std::lock_guard<std::mutex> lock(vkfft_init_mutex());
      deleteVkFFT(app);
      gpu_clear_last_error();
      delete app;
      app = nullptr;
    }
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  void execute(void* buffer, void* input_buffer, void* output_buffer) {
    VkFFTLaunchParams lp = {};
    lp.buffer = buffer_slot.bind(buffer);
    if (is_input_formatted) {
      lp.inputBuffer = input_slot.bind(input_buffer);
    }
    if (is_output_formatted) {
      lp.outputBuffer = output_slot.bind(output_buffer);
    }
    bind_driver_context();
    vkfft_check(VkFFTAppend(app, inverse ? 1 : -1, &lp), "VkFFTAppend");
  }
};

VkfftApp::VkfftApp() noexcept = default;

VkfftApp::VkfftApp(const VkfftConfig& cfg) : impl_(std::make_unique<Impl>(cfg)) {}

VkfftApp::~VkfftApp() noexcept = default;

VkfftApp::VkfftApp(VkfftApp&&) noexcept = default;

VkfftApp& VkfftApp::operator=(VkfftApp&&) noexcept = default;

void VkfftApp::execute(void* buffer, void* input_buffer, void* output_buffer) {
  impl_->execute(buffer, input_buffer, output_buffer);
}

}  // namespace spfft::detail
