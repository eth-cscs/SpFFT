// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <spfft/spfft.h>
#include <spfft/spfft_gpu.h>
#include <spfft/gpu.hpp>
#include <spfft/spfft.hpp>

#include "spfft/access.hpp"
#include "spfft/gpu/fft_planner.hpp"
#include "spfft/options_impl.hpp"
#include "test_util.hpp"

#if defined(SPFFT_CUDA)
#include <cuda_runtime.h>
#define TEST_GPU_PREFIX(val) cuda##val
// Pinned host memory (hipHostAlloc / hipFreeHost are deprecated on ROCm).
#define TEST_GPU_HOST_MALLOC(ptr, size) cudaHostAlloc(ptr, size, cudaHostAllocDefault)
#define TEST_GPU_HOST_FREE(ptr) cudaFreeHost(ptr)
#elif defined(SPFFT_ROCM)
#include <hip/hip_runtime.h>
#define TEST_GPU_PREFIX(val) hip##val
#define TEST_GPU_HOST_MALLOC(ptr, size) hipHostMalloc(ptr, size, hipHostMallocDefault)
#define TEST_GPU_HOST_FREE(ptr) hipHostFree(ptr)
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using TestGpuStream = TEST_GPU_PREFIX(Stream_t);

inline void gpu_assert(TEST_GPU_PREFIX(Error_t) st, const char* what) {
  if (st != TEST_GPU_PREFIX(Success)) {
    throw std::runtime_error(std::string(what) + ": " + TEST_GPU_PREFIX(GetErrorString)(st));
  }
}

template <typename T>
class TestDeviceBuffer {
public:
  TestDeviceBuffer() noexcept = default;
  explicit TestDeviceBuffer(std::size_t n) : size_(n) {
    if (n > 0) {
      gpu_assert(TEST_GPU_PREFIX(Malloc)(reinterpret_cast<void**>(&ptr_), n * sizeof(T)), "Malloc");
    }
  }
  ~TestDeviceBuffer() {
    if (ptr_) {
      (void)TEST_GPU_PREFIX(Free)(ptr_);
    }
  }
  TestDeviceBuffer(const TestDeviceBuffer&) = delete;
  TestDeviceBuffer& operator=(const TestDeviceBuffer&) = delete;
  TestDeviceBuffer(TestDeviceBuffer&& o) noexcept
      : ptr_(std::exchange(o.ptr_, nullptr)), size_(std::exchange(o.size_, 0)) {}
  TestDeviceBuffer& operator=(TestDeviceBuffer&& o) noexcept {
    if (this != &o) {
      if (ptr_) {
        (void)TEST_GPU_PREFIX(Free)(ptr_);
      }
      ptr_ = std::exchange(o.ptr_, nullptr);
      size_ = std::exchange(o.size_, 0);
    }
    return *this;
  }

  // Copies on stream, so work later enqueued on the same stream sees the data. A null stream is
  // the legacy default stream.
  void upload(const std::vector<T>& h, TestGpuStream stream = nullptr) {
    // Throws rather than ASSERT_*, which would only return from this function.
    if (h.size() != size_) {
      throw std::runtime_error("upload: size mismatch");
    }
    if (size_ > 0) {
      gpu_assert(TEST_GPU_PREFIX(MemcpyAsync)(ptr_, h.data(), size_ * sizeof(T),
                                              TEST_GPU_PREFIX(MemcpyHostToDevice), stream),
                 "MemcpyAsync H2D");
    }
  }

  void fill_byte(int v) {
    if (size_ > 0) {
      gpu_assert(TEST_GPU_PREFIX(Memset)(ptr_, v, size_ * sizeof(T)), "Memset");
      gpu_assert(TEST_GPU_PREFIX(DeviceSynchronize)(), "DeviceSynchronize");
    }
  }

  std::vector<T> download() const {
    std::vector<T> h(size_);
    if (size_ > 0) {
      gpu_assert(TEST_GPU_PREFIX(Memcpy)(h.data(), ptr_, size_ * sizeof(T),
                                         TEST_GPU_PREFIX(MemcpyDeviceToHost)),
                 "Memcpy D2H");
    }
    return h;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return size_; }

private:
  T* ptr_ = nullptr;
  std::size_t size_ = 0;
};

class TestStreamGuard {
public:
  TestStreamGuard() {
    gpu_assert(TEST_GPU_PREFIX(StreamCreateWithFlags)(&stream_, TEST_GPU_PREFIX(StreamNonBlocking)),
               "StreamCreateWithFlags");
  }
  ~TestStreamGuard() {
    if (stream_) {
      (void)TEST_GPU_PREFIX(StreamDestroy)(stream_);
    }
  }
  TestStreamGuard(const TestStreamGuard&) = delete;
  TestStreamGuard& operator=(const TestStreamGuard&) = delete;

  TestGpuStream get() const noexcept { return stream_; }
  void sync() const { gpu_assert(TEST_GPU_PREFIX(StreamSynchronize)(stream_), "StreamSync"); }

private:
  TestGpuStream stream_ = nullptr;
};

// Custom GPU/Host/Pinned tracking allocator verifying all Allocator invariants on GPU.
class TrackingGpuAllocator final : public spfft::Allocator {
public:
  void* allocate(std::size_t size, std::size_t alignment, spfft::MemoryType memory_type,
                 void* gpu_stream) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++alloc_calls_;
    if (size == 0) {
      saw_zero_size_ = true;
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
      saw_bad_alignment_ = true;
    }
    if (fail_next_) {
      return nullptr;
    }
    void* p = nullptr;
    if (memory_type == spfft::MemoryType::Host) {
      const std::size_t eff = std::max(alignment, alignof(void*));
      const std::size_t rounded = ((size + eff - 1) / eff) * eff;
      p = std::aligned_alloc(eff, rounded);
      if (!p) return nullptr;
      std::memset(p, 0xA5, rounded);
    } else if (memory_type == spfft::MemoryType::Pinned) {
      auto st = TEST_GPU_HOST_MALLOC(&p, size);
      if (st != TEST_GPU_PREFIX(Success)) return nullptr;
      std::memset(p, 0xA5, size);
    } else if (memory_type == spfft::MemoryType::GPU) {
      auto st = TEST_GPU_PREFIX(Malloc)(&p, size);
      if (st != TEST_GPU_PREFIX(Success)) return nullptr;
      // 0x7f bytes are about 3e38 as float and 1e306 as double: reading memory that the plan did
      // not write spoils the result.
      (void)TEST_GPU_PREFIX(MemsetAsync)(p, 0x7f, size, static_cast<TestGpuStream>(gpu_stream));
    } else {
      saw_bad_mem_type_ = true;
      return nullptr;
    }
    live_[p] = {size, alignment, memory_type, gpu_stream};
    if (memory_type == spfft::MemoryType::GPU) {
      gpu_bytes_ += size;
      peak_gpu_bytes_ = std::max(peak_gpu_bytes_, gpu_bytes_);
    }
    return p;
  }

  void deallocate(void* ptr, std::size_t size, std::size_t alignment, spfft::MemoryType memory_type,
                  void* gpu_stream) noexcept override {
    if (!ptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    ++dealloc_calls_;
    auto it = live_.find(ptr);
    if (it == live_.end() || it->second.size != size || it->second.alignment != alignment ||
        it->second.mem != memory_type || it->second.stream != gpu_stream) {
      saw_mismatch_dealloc_ = true;
    } else {
      live_.erase(it);
      if (memory_type == spfft::MemoryType::GPU) gpu_bytes_ -= size;
    }
    if (memory_type == spfft::MemoryType::Host) {
      std::free(ptr);
    } else if (memory_type == spfft::MemoryType::Pinned) {
      (void)TEST_GPU_PREFIX(StreamSynchronize)(static_cast<TestGpuStream>(gpu_stream));
      (void)TEST_GPU_HOST_FREE(ptr);
    } else if (memory_type == spfft::MemoryType::GPU) {
      (void)TEST_GPU_PREFIX(StreamSynchronize)(static_cast<TestGpuStream>(gpu_stream));
      (void)TEST_GPU_PREFIX(Free)(ptr);
    }
  }

  void set_fail(bool fail) {
    std::lock_guard<std::mutex> lock(mutex_);
    fail_next_ = fail;
  }

  std::size_t live_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return live_.size();
  }

  // Largest GPU memory in use at once since the last call.
  std::size_t take_peak_gpu_bytes() {
    std::lock_guard<std::mutex> lock(mutex_);
    return std::exchange(peak_gpu_bytes_, gpu_bytes_);
  }

  bool ok_no_leaks() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !saw_zero_size_ && !saw_bad_alignment_ && !saw_bad_mem_type_ && !saw_mismatch_dealloc_ &&
           live_.empty();
  }

  bool ok_invariants() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !saw_zero_size_ && !saw_bad_alignment_ && !saw_bad_mem_type_ && !saw_mismatch_dealloc_;
  }

private:
  struct Record {
    std::size_t size;
    std::size_t alignment;
    spfft::MemoryType mem;
    void* stream;
  };
  mutable std::mutex mutex_;
  std::unordered_map<void*, Record> live_;
  std::size_t gpu_bytes_ = 0;
  std::size_t peak_gpu_bytes_ = 0;
  std::size_t alloc_calls_ = 0;
  std::size_t dealloc_calls_ = 0;
  bool fail_next_ = false;
  bool saw_zero_size_ = false;
  bool saw_bad_alignment_ = false;
  bool saw_bad_mem_type_ = false;
  bool saw_mismatch_dealloc_ = false;
};

template <spfft::SupportedFloat T>
void verify_gpu_c2c_case(int batch_size, int dim_x, int dim_y, int dim_z,
                         const std::vector<spfft::IntType>& indices, bool use_user_stream,
                         bool input_on_device, bool output_on_device) {
  auto alloc = std::make_shared<TrackingGpuAllocator>();
  TestStreamGuard user_stream;

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU).set_allocator(alloc);
  if (use_user_stream) {
    opts.set_gpu_stream(user_stream.get());
  }
  // Stream the plan executes on: device inputs must be uploaded on it (null: default stream).
  const TestGpuStream exec_stream = use_user_stream ? user_stream.get() : nullptr;

  {
    spfft::Plan3DSparseC2C<T> plan(dim_x, dim_y, dim_z, indices, opts);

    const std::size_t num_elems = indices.size() / 3;
    const std::size_t grid_size = static_cast<std::size_t>(dim_x) * dim_y * dim_z;

    EXPECT_EQ(plan.processing_unit(), spfft::ProcessingUnit::GPU);
    EXPECT_EQ(plan.num_threads(), 1);
    ASSERT_TRUE(plan.gpu_device_id().has_value());
    ASSERT_TRUE(plan.gpu_stream().has_value());
    if (use_user_stream) {
      EXPECT_EQ(*plan.gpu_stream(), static_cast<void*>(user_stream.get()));
    } else {
      EXPECT_NE(*plan.gpu_stream(), nullptr);
    }

    const std::size_t persistent_allocs = alloc->live_count();

    std::mt19937 rng(static_cast<unsigned>(dim_x * 131 + dim_y * 17 + dim_z + batch_size));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    // Backward (None and Full scaling)
    std::vector<std::complex<T>> h_sparse_in(plan.sparse_buffer_size(batch_size));
    for (auto& v : h_sparse_in) {
      v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
    }
    std::vector<std::complex<T>> h_space_out(plan.dense_buffer_size(batch_size));
    TestDeviceBuffer<std::complex<T>> d_sparse_in(
        input_on_device ? plan.sparse_buffer_size(batch_size) : 0);
    TestDeviceBuffer<std::complex<T>> d_space_out(
        output_on_device ? plan.dense_buffer_size(batch_size) : 0);
    if (input_on_device) d_sparse_in.upload(h_sparse_in, exec_stream);
    const auto h_sparse_in_copy = h_sparse_in;

    const std::complex<T>* bwd_in =
        plan.sparse_buffer_size(batch_size) == 0
            ? nullptr
            : (input_on_device ? d_sparse_in.data() : h_sparse_in.data());
    std::complex<T>* bwd_out = output_on_device ? d_space_out.data() : h_space_out.data();

    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      std::fill(h_space_out.begin(), h_space_out.end(), std::complex<T>{T{99}, T{-99}});
      if (output_on_device) d_space_out.fill_byte(0x7F);

      plan.backward(batch_size, bwd_in, bwd_out, scaling);
      if (use_user_stream && output_on_device) {
        user_stream.sync();
      }
      EXPECT_EQ(alloc->live_count(), persistent_allocs);

      if (output_on_device) {
        h_space_out = d_space_out.download();
      }
      for (int b = 0; b < batch_size; ++b) {
        auto ref = test_util::ref_backward_c2c<T>(
            dim_x, dim_y, dim_z, indices,
            plan.sparse_buffer_size(batch_size) > 0
                ? (h_sparse_in.data() + static_cast<std::size_t>(b) * num_elems)
                : nullptr,
            scaling);
        const double err = test_util::rel_l2_error_complex(
            h_space_out.data() + static_cast<std::size_t>(b) * grid_size, ref.data(), grid_size);
        EXPECT_LT(err, test_util::default_tol<T>());
      }
    }
    if (use_user_stream) {
      user_stream.sync();
    }
    if (input_on_device) {
      EXPECT_EQ(d_sparse_in.download(), h_sparse_in) << "backward modified its input";
    } else {
      EXPECT_EQ(h_sparse_in, h_sparse_in_copy) << "backward modified its input";
    }

    // Forward (None and Full scaling)
    std::vector<std::complex<T>> h_space_in(plan.dense_buffer_size(batch_size));
    for (auto& v : h_space_in) {
      v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
    }
    std::vector<std::complex<T>> h_sparse_out(plan.sparse_buffer_size(batch_size));
    TestDeviceBuffer<std::complex<T>> d_space_in(
        input_on_device ? plan.dense_buffer_size(batch_size) : 0);
    TestDeviceBuffer<std::complex<T>> d_sparse_out(
        output_on_device ? plan.sparse_buffer_size(batch_size) : 0);
    if (input_on_device) d_space_in.upload(h_space_in, exec_stream);
    const auto h_space_in_copy = h_space_in;

    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      std::fill(h_sparse_out.begin(), h_sparse_out.end(), std::complex<T>{T{-77}, T{77}});
      if (output_on_device) d_sparse_out.fill_byte(0x33);

      const std::complex<T>* fwd_in = input_on_device ? d_space_in.data() : h_space_in.data();
      std::complex<T>* fwd_out =
          plan.sparse_buffer_size(batch_size) == 0
              ? nullptr
              : (output_on_device ? d_sparse_out.data() : h_sparse_out.data());

      plan.forward(batch_size, fwd_in, fwd_out, scaling);
      if (use_user_stream && output_on_device) {
        user_stream.sync();
      }
      EXPECT_EQ(alloc->live_count(), persistent_allocs);

      if (output_on_device) {
        h_sparse_out = d_sparse_out.download();
      }
      for (int b = 0; b < batch_size; ++b) {
        auto ref = test_util::ref_forward_c2c<T>(
            dim_x, dim_y, dim_z, indices,
            h_space_in.data() + static_cast<std::size_t>(b) * grid_size, scaling);
        if (num_elems > 0) {
          const double err = test_util::rel_l2_error_complex(
              h_sparse_out.data() + static_cast<std::size_t>(b) * num_elems, ref.data(), num_elems);
          EXPECT_LT(err, test_util::default_tol<T>());
        }
      }
    }
    if (use_user_stream) {
      user_stream.sync();
    }
    if (input_on_device) {
      EXPECT_EQ(d_space_in.download(), h_space_in) << "forward modified its input";
    } else {
      EXPECT_EQ(h_space_in, h_space_in_copy) << "forward modified its input";
    }
  }

  EXPECT_TRUE(alloc->ok_no_leaks());
}

template <spfft::SupportedFloat T>
void verify_gpu_r2c_case(int batch_size, int dim_x, int dim_y, int dim_z, double radius,
                         bool centered_yz, bool omit_conj, bool neg_half, bool shuffle,
                         bool use_user_stream, bool input_on_device, bool output_on_device) {
  auto alloc = std::make_shared<TrackingGpuAllocator>();
  TestStreamGuard user_stream;

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU).set_allocator(alloc);
  if (use_user_stream) {
    opts.set_gpu_stream(user_stream.get());
  }
  // Stream the plan executes on: device inputs must be uploaded on it (null: default stream).
  const TestGpuStream exec_stream = use_user_stream ? user_stream.get() : nullptr;

  std::vector<spfft::IntType> indices;
  std::vector<std::complex<T>> h_sparse_in;
  for (int b = 0; b < batch_size; ++b) {
    auto [idx_b, vals_b] = test_util::make_r2c_sphere_problem<T>(
        dim_x, dim_y, dim_z, radius, centered_yz, omit_conj, neg_half, shuffle,
        static_cast<unsigned>(1000 + b * 37 + dim_x));
    if (b == 0) {
      indices = std::move(idx_b);
      h_sparse_in.reserve(static_cast<std::size_t>(batch_size) * vals_b.size());
    }
    h_sparse_in.insert(h_sparse_in.end(), vals_b.begin(), vals_b.end());
  }

  {
    spfft::Plan3DSparseR2C<T> plan(dim_x, dim_y, dim_z, indices, opts);

    const std::size_t num_elems = indices.size() / 3;
    const std::size_t grid_size = static_cast<std::size_t>(dim_x) * dim_y * dim_z;
    const std::size_t persistent_allocs = alloc->live_count();

    // Backward (None and Full scaling)
    std::vector<T> h_space_out(plan.dense_buffer_size(batch_size));
    TestDeviceBuffer<std::complex<T>> d_sparse_in(
        input_on_device ? plan.sparse_buffer_size(batch_size) : 0);
    TestDeviceBuffer<T> d_space_out(output_on_device ? plan.dense_buffer_size(batch_size) : 0);
    if (input_on_device) d_sparse_in.upload(h_sparse_in, exec_stream);
    const auto h_sparse_in_copy = h_sparse_in;

    const std::complex<T>* bwd_in =
        plan.sparse_buffer_size(batch_size) == 0
            ? nullptr
            : (input_on_device ? d_sparse_in.data() : h_sparse_in.data());
    T* bwd_out = output_on_device ? d_space_out.data() : h_space_out.data();

    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      std::fill(h_space_out.begin(), h_space_out.end(), T{42});
      if (output_on_device) d_space_out.fill_byte(0x7F);

      plan.backward(batch_size, bwd_in, bwd_out, scaling);
      if (use_user_stream && output_on_device) {
        user_stream.sync();
      }
      EXPECT_EQ(alloc->live_count(), persistent_allocs);

      if (output_on_device) {
        h_space_out = d_space_out.download();
      }
      for (int b = 0; b < batch_size; ++b) {
        auto ref = test_util::ref_backward_r2c<T>(
            dim_x, dim_y, dim_z, indices,
            plan.sparse_buffer_size(batch_size) > 0
                ? (h_sparse_in.data() + static_cast<std::size_t>(b) * num_elems)
                : nullptr,
            scaling);
        const double err = test_util::rel_l2_error_real(
            h_space_out.data() + static_cast<std::size_t>(b) * grid_size, ref.data(), grid_size);
        EXPECT_LT(err, test_util::default_tol<T>());
      }
    }
    if (use_user_stream) {
      user_stream.sync();
    }
    if (input_on_device) {
      EXPECT_EQ(d_sparse_in.download(), h_sparse_in) << "backward modified its input";
    } else {
      EXPECT_EQ(h_sparse_in, h_sparse_in_copy) << "backward modified its input";
    }

    // Forward (None and Full scaling)
    std::mt19937 rng(static_cast<unsigned>(dim_x * 73 + dim_y * 29 + dim_z));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<T> h_space_in(plan.dense_buffer_size(batch_size));
    for (auto& v : h_space_in) {
      v = static_cast<T>(dist(rng));
    }
    std::vector<std::complex<T>> h_sparse_out(plan.sparse_buffer_size(batch_size));
    TestDeviceBuffer<T> d_space_in(input_on_device ? plan.dense_buffer_size(batch_size) : 0);
    TestDeviceBuffer<std::complex<T>> d_sparse_out(
        output_on_device ? plan.sparse_buffer_size(batch_size) : 0);
    if (input_on_device) d_space_in.upload(h_space_in, exec_stream);
    const auto h_space_in_copy = h_space_in;

    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      if (output_on_device) d_sparse_out.fill_byte(0x33);
      const T* fwd_in = input_on_device ? d_space_in.data() : h_space_in.data();
      std::complex<T>* fwd_out =
          plan.sparse_buffer_size(batch_size) == 0
              ? nullptr
              : (output_on_device ? d_sparse_out.data() : h_sparse_out.data());

      plan.forward(batch_size, fwd_in, fwd_out, scaling);
      if (use_user_stream && output_on_device) {
        user_stream.sync();
      }
      EXPECT_EQ(alloc->live_count(), persistent_allocs);

      if (output_on_device) {
        h_sparse_out = d_sparse_out.download();
      }
      for (int b = 0; b < batch_size; ++b) {
        auto ref = test_util::ref_forward_r2c<T>(
            dim_x, dim_y, dim_z, indices,
            h_space_in.data() + static_cast<std::size_t>(b) * grid_size, scaling);
        if (num_elems > 0) {
          const double err = test_util::rel_l2_error_complex(
              h_sparse_out.data() + static_cast<std::size_t>(b) * num_elems, ref.data(), num_elems);
          EXPECT_LT(err, test_util::default_tol<T>());
        }
      }
    }
    if (use_user_stream) {
      user_stream.sync();
    }
    if (input_on_device) {
      EXPECT_EQ(d_space_in.download(), h_space_in) << "forward modified its input";
    } else {
      EXPECT_EQ(h_space_in, h_space_in_copy) << "forward modified its input";
    }
  }

  EXPECT_TRUE(alloc->ok_no_leaks());
}

template <typename T>
class GpuTransformTest : public ::testing::Test {};

using FloatTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(GpuTransformTest, FloatTypes);

TYPED_TEST(GpuTransformTest, BackwardMultiplyForward) {
  using T = TypeParam;
  using C = std::complex<T>;
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  const std::vector<spfft::IntType> idx{0, 0, 0, 1, 1, 1, 3, 0, 1, 1, 1, 2};
  // Precompiled even and odd rows, runtime-compiled direct and Bluestein rows,
  // and multi-block transforms with and without a chirp.
  for (int x : {128, 125, 16, 9, 17, 118, 129, 131, 32768, 16381}) {
    spfft::Plan3DSparseC2C<T> complex_plan(x, 3, 3, idx, opts);
    spfft::Plan3DSparseR2C<T> real_plan(x, 3, 3, idx, opts);
    for (auto scale : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      EXPECT_LT(test_util::product_error<T>(complex_plan, 2, scale), test_util::default_tol<T>())
          << x;
      EXPECT_LT(test_util::product_error<T>(real_plan, 2, scale), test_util::default_tol<T>()) << x;
    }
  }
  TestStreamGuard stream;
  opts.set_gpu_stream(stream.get());
  spfft::Plan3DSparseC2C<T> plan(16, 3, 3, idx, opts);
  std::vector<C> values(plan.sparse_buffer_size(2), C(1, 2));
  std::vector<T> field(plan.dense_buffer_size(2) / 2, T(-2));
  TestDeviceBuffer<C> input(values.size()), output(values.size());
  TestDeviceBuffer<T> multiplier(field.size());
  input.upload(values, stream.get());
  multiplier.upload(field, stream.get());
  plan.backward_multiply_forward(2, input.data(), multiplier.data(), output.data(),
                                 spfft::ScalingType::Full);
  stream.sync();
  const auto result = output.download();
  for (auto value : result) {
    EXPECT_LT(std::abs(value - C(-2, -4)), test_util::default_tol<T>());
  }
}

// Sparse data on the host is copied in groups of batches with up to 16 MiB, or one batch at a time
// if larger, which bounds the GPU memory in use for any batch size.
TYPED_TEST(GpuTransformTest, HostBuffersVaryingBatchSize) {
  using T = TypeParam;
  using C = std::complex<T>;
  auto alloc = std::make_shared<TrackingGpuAllocator>();
  const auto idx = test_util::make_c2c_sphere_indices(18, 16, 20, 0.8, true, true);
  const std::vector<spfft::IntType> r2c_idx{0, 0, 0, 1, 2, 1, 1, 2, 2, 3, -1, 1, 5, 4, 0};
  const auto check = [&](auto& plan) {
    EXPECT_LT(test_util::varying_batch_size_error<T>(plan, 7), test_util::default_tol<T>());

    using Dense = std::conditional_t<
        std::is_same_v<std::remove_reference_t<decltype(plan)>, spfft::Plan3DSparseR2C<T>>, T, C>;
    std::vector<C> sparse(plan.sparse_buffer_size(16));
    std::vector<Dense> dense(plan.dense_buffer_size(16));
    const auto peak = [&](int batch_size) {
      (void)alloc->take_peak_gpu_bytes();
      plan.backward(batch_size, sparse.data(), dense.data());
      const std::size_t backward = alloc->take_peak_gpu_bytes();
      plan.forward(batch_size, dense.data(), sparse.data());
      return std::pair(backward, alloc->take_peak_gpu_bytes());
    };
    constexpr std::size_t kMaxStagingBytes = std::size_t{16} << 20;
    const std::size_t batch_bytes = plan.sparse_buffer_size(1) * sizeof(C);
    const std::size_t staged = std::clamp<std::size_t>(kMaxStagingBytes / batch_bytes, 1, 16);
    const auto one = peak(1);
    EXPECT_GT(one.first, 0u);
    EXPECT_GT(one.second, 0u);
    const auto many = peak(16);
    EXPECT_EQ(many.first, one.first + (staged - 1) * batch_bytes);
    EXPECT_EQ(many.second, one.second + (staged - 1) * batch_bytes);
  };
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU).set_allocator(alloc);
  {
    spfft::Plan3DSparseC2C<T> c2c(18, 16, 20, idx, opts);
    check(c2c);
    spfft::Plan3DSparseR2C<T> r2c(18, 16, 20, r2c_idx, opts);
    check(r2c);

    // Groups of 3 (double) or 7 (float) batches, with fewer in the last one, and batches above the
    // limit.
    const auto full_grid = [](int dim) {
      std::vector<spfft::IntType> indices;
      for (int x = 0; x < dim; ++x)
        for (int y = 0; y < dim; ++y)
          for (int z = 0; z < dim; ++z) indices.insert(indices.end(), {x, y, z});
      return indices;
    };
    spfft::Plan3DSparseC2C<T> grouped(64, 64, 64, full_grid(64), opts);
    check(grouped);
    spfft::Plan3DSparseC2C<T> large(128, 128, 128, full_grid(128), opts);
    EXPECT_LT(test_util::varying_batch_size_error<T>(large, 3), test_util::default_tol<T>());

    // With device output on a given stream, the call returns before the transforms are done, but
    // the input on the host can be overwritten.
    opts.set_gpu_stream(nullptr);
    spfft::Plan3DSparseC2C<T> async_plan(64, 64, 64, full_grid(64), opts);
    constexpr int kBatch = 11;
    std::vector<C> input(async_plan.sparse_buffer_size(kBatch));
    for (std::size_t i = 0; i < input.size(); ++i) {
      input[i] = C(T(i % 17) - T(8), T(i % 5));
    }
    std::vector<C> expected(async_plan.dense_buffer_size(kBatch));
    grouped.backward(kBatch, input.data(), expected.data());
    TestDeviceBuffer<C> d_output(expected.size());
    async_plan.backward(kBatch, input.data(), d_output.data());
    std::fill(input.begin(), input.end(), C(T(1e6)));
    ASSERT_EQ(TEST_GPU_PREFIX(StreamSynchronize)(nullptr), TEST_GPU_PREFIX(Success));
    const auto result = d_output.download();
    EXPECT_TRUE(result == expected);
  }
  EXPECT_TRUE(alloc->ok_no_leaks());
}

TYPED_TEST(GpuTransformTest, C2CSmallAndUnitDimensions) {
  verify_gpu_c2c_case<TypeParam>(1, 1, 1, 1, {0, 0, 0}, false, true, true);
  verify_gpu_c2c_case<TypeParam>(
      2, 1, 5, 7, test_util::make_c2c_sphere_indices(1, 5, 7, 1.0, false, false), true, true, true);
  verify_gpu_c2c_case<TypeParam>(
      2, 6, 1, 5, test_util::make_c2c_sphere_indices(6, 1, 5, 1.0, true, true), false, true, true);
  verify_gpu_c2c_case<TypeParam>(2, 5, 6, 1,
                                 test_util::make_c2c_sphere_indices(5, 6, 1, 1.0, true, false),
                                 true, false, false);
}

TYPED_TEST(GpuTransformTest, C2CEmpty) {
  verify_gpu_c2c_case<TypeParam>(1, 8, 8, 8, {}, false, true, true);
  verify_gpu_c2c_case<TypeParam>(3, 8, 8, 8, {}, true, false, false);
}

TYPED_TEST(GpuTransformTest, C2CPointerCombinationsAndStreams) {
  auto idx = test_util::make_c2c_sphere_indices(16, 18, 20, 0.5, true, true);
  // Device -> Device, Host -> Device, Device -> Host, Host -> Host
  verify_gpu_c2c_case<TypeParam>(2, 16, 18, 20, idx, false, true, true);
  verify_gpu_c2c_case<TypeParam>(2, 16, 18, 20, idx, true, false, true);
  verify_gpu_c2c_case<TypeParam>(2, 16, 18, 20, idx, true, true, false);
  verify_gpu_c2c_case<TypeParam>(2, 16, 18, 20, idx, false, false, false);
}

// Device buffers offset by one real element are not aligned for the complex vector loads of the
// GPU kernels: they are staged like host buffers and give the same results.
TYPED_TEST(GpuTransformTest, C2CMisalignedDevicePointers) {
  using T = TypeParam;
  using C = std::complex<T>;
  constexpr int kDimX = 9;
  constexpr int kDimY = 8;
  constexpr int kDimZ = 10;
  constexpr int kBatch = 2;
  const auto idx = test_util::make_c2c_sphere_indices(kDimX, kDimY, kDimZ, 0.6, true, true, 7);
  const std::size_t n = idx.size() / 3;

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  spfft::Plan3DSparseC2C<T> plan(kDimX, kDimY, kDimZ, idx, opts);
  const std::size_t dense = plan.dense_buffer_size(kBatch);
  const std::size_t sparse = plan.sparse_buffer_size(kBatch);

  std::vector<C> in(sparse);
  for (std::size_t i = 0; i < sparse; ++i) {
    in[i] = C(static_cast<T>(std::sin(0.37 * static_cast<double>(i))),
              static_cast<T>(std::cos(0.91 * static_cast<double>(i))));
  }

  // One extra real element each, and pointers one real element in.
  TestDeviceBuffer<T> d_in(2 * sparse + 1);
  TestDeviceBuffer<T> d_space(2 * dense + 1);
  TestDeviceBuffer<T> d_out(2 * sparse + 1);
  auto* in_ptr = reinterpret_cast<C*>(d_in.data() + 1);
  auto* space_ptr = reinterpret_cast<C*>(d_space.data() + 1);
  auto* out_ptr = reinterpret_cast<C*>(d_out.data() + 1);
  gpu_assert(TEST_GPU_PREFIX(Memcpy)(in_ptr, in.data(), sparse * sizeof(C),
                                     TEST_GPU_PREFIX(MemcpyHostToDevice)),
             "Memcpy H2D");

  plan.backward(kBatch, in_ptr, space_ptr);
  plan.forward(kBatch, space_ptr, out_ptr, spfft::ScalingType::Full);
  gpu_assert(TEST_GPU_PREFIX(DeviceSynchronize)(), "DeviceSynchronize");

  std::vector<C> space(dense);
  std::vector<C> out(sparse);
  gpu_assert(TEST_GPU_PREFIX(Memcpy)(space.data(), space_ptr, dense * sizeof(C),
                                     TEST_GPU_PREFIX(MemcpyDeviceToHost)),
             "Memcpy D2H");
  gpu_assert(TEST_GPU_PREFIX(Memcpy)(out.data(), out_ptr, sparse * sizeof(C),
                                     TEST_GPU_PREFIX(MemcpyDeviceToHost)),
             "Memcpy D2H");

  const std::size_t grid = dense / kBatch;
  for (int b = 0; b < kBatch; ++b) {
    const auto ref = test_util::ref_backward_c2c<T>(kDimX, kDimY, kDimZ, idx, in.data() + b * n);
    EXPECT_LT(test_util::rel_l2_error_complex(space.data() + b * grid, ref.data(), grid),
              test_util::default_tol<T>());
  }
  const std::vector<std::complex<double>> in_d(in.begin(), in.end());
  EXPECT_LT(test_util::rel_l2_error_complex(out.data(), in_d.data(), sparse),
            test_util::default_tol<T>());
}

TYPED_TEST(GpuTransformTest, C2CSpheresPrimesAndHighIndex) {
  verify_gpu_c2c_case<TypeParam>(3, 17, 19, 23,
                                 test_util::make_c2c_sphere_indices(17, 19, 23, 0.6, true, true),
                                 true, true, true);
  verify_gpu_c2c_case<TypeParam>(2, 45, 36, 48,
                                 test_util::make_c2c_sphere_indices(45, 36, 48, 0.4, true, true),
                                 false, true, true);
  verify_gpu_c2c_case<TypeParam>(1, 64, 64, 64,
                                 test_util::make_c2c_sphere_indices(64, 64, 64, 0.5, true, true),
                                 false, true, true);
  // Single high-index frequency forcing zero block [0, 5) with left == 0 on all 3 axes.
  verify_gpu_c2c_case<TypeParam>(2, 8, 8, 8, {5, 5, 5}, true, true, true);
}

TYPED_TEST(GpuTransformTest, LargePrimeRadices) {
  // Repeated prime, mixed radices, and an unsupported prime using Bluestein.
  verify_gpu_c2c_case<TypeParam>(1, 121, 26, 37,
                                 test_util::make_c2c_sphere_indices(121, 26, 37, 0.5, true, true),
                                 true, true, true);
  // Packed real x uses a length-29 FFT. Exercise the widest butterfly on y.
  verify_gpu_r2c_case<TypeParam>(1, 58, 31, 11, 0.6, true, true, false, true, true, true, true);
}

TYPED_TEST(GpuTransformTest, MixedBluestein) {
  // Two interleaved length-59 transforms padded to 125, and a prime padded to 343.
  verify_gpu_c2c_case<TypeParam>(1, 118, 167, 5,
                                 test_util::make_c2c_sphere_indices(118, 167, 5, 0.6, true, true),
                                 true, true, true);
  // Three radix-10 stages in the convolution of each length-389 transform.
  verify_gpu_r2c_case<TypeParam>(1, 5, 3, 778, 0.6, true, true, false, true, true, true, true);
}

TYPED_TEST(GpuTransformTest, Rader) {
  // Standalone prime, and a radix-16 outer butterfly with a length-46 convolution.
  verify_gpu_c2c_case<TypeParam>(1, 67, 752, 3,
                                 test_util::make_c2c_sphere_indices(67, 752, 3, 0.5, true, true),
                                 true, true, true);
  // Paired real rows and a split along z.
  verify_gpu_r2c_case<TypeParam>(1, 129, 3, 185, 0.6, true, true, false, true, true, true, true);
}

TYPED_TEST(GpuTransformTest, PrimeConvolutionStages) {
  // N = 18 * 37 needs two outer Stockham stages after Rader. Cover single
  // outer butterflies of orders 11 and 13 on different axes as well.
  verify_gpu_c2c_case<TypeParam>(1, 666, 3, 5,
                                 test_util::make_c2c_sphere_indices(666, 3, 5, 0.7, true, true),
                                 true, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 5, 517, 3, 0.7, true, true, false, true, true, true, true);
  verify_gpu_c2c_case<TypeParam>(1, 4, 3, 533,
                                 test_util::make_c2c_sphere_indices(4, 3, 533, 0.5, true, true),
                                 true, true, true);
  // Fused Bluestein I/O with uniform radices 9, 11 and 12.
  for (int x : {347, 599, 773}) {
    verify_gpu_r2c_case<TypeParam>(1, x, 3, 4, 0.6, true, true, false, true, true, true, true);
  }
}

// GPU FFT paths the other cases do not reach. Wave-function spheres on a precompiled length, in
// storage order (compressed z and y maps), with both zero-band specializations of the backward x
// pass (radius 0.48: band 1, 0.5: band 2). Dense grids with y and z axes too long for the shared
// memory of a block: the multi-block passes, direct (32768) and Bluestein (16381, prime). Lengths
// whose shared memory lines are padded in double precision (first radix 8): 120 (precompiled) and
// the Bluestein length 120 of 59.
TYPED_TEST(GpuTransformTest, C2CKernelPaths) {
  verify_gpu_c2c_case<TypeParam>(1, 120, 59, 120,
                                 test_util::make_c2c_sphere_indices(120, 59, 120, 0.7, true, false),
                                 false, true, true);
  for (double radius : {0.48, 0.5}) {
    verify_gpu_c2c_case<TypeParam>(
        1, 128, 128, 128, test_util::make_c2c_sphere_indices(128, 128, 128, radius, true, false),
        false, true, true);
  }
  verify_gpu_c2c_case<TypeParam>(1, 4, 32768, 3,
                                 test_util::make_c2c_sphere_indices(4, 32768, 3, 2.0, true, false),
                                 false, true, true);
  verify_gpu_c2c_case<TypeParam>(1, 3, 4, 32768,
                                 test_util::make_c2c_sphere_indices(3, 4, 32768, 2.0, true, true),
                                 false, true, true);
  verify_gpu_c2c_case<TypeParam>(1, 3, 16381, 2,
                                 test_util::make_c2c_sphere_indices(3, 16381, 2, 2.0, true, false),
                                 false, true, true);
}

// Many xy planes (605). Host output: the backward transform then runs in place on the plan's
// poisoned buffer, so reading the grid where no stick or x frequency was written fails. A sparse
// sphere (sticks in 13 of 32 x columns) and a dense one.
TYPED_TEST(GpuTransformTest, C2CManyPlanes) {
  verify_gpu_c2c_case<TypeParam>(1, 32, 32, 605,
                                 test_util::make_c2c_sphere_indices(32, 32, 605, 0.4, true, true),
                                 false, true, false);
  verify_gpu_c2c_case<TypeParam>(1, 32, 32, 605,
                                 test_util::make_c2c_sphere_indices(32, 32, 605, 2.0, true, true),
                                 false, true, false);
}

// On GH200, the half-length double-precision FFT fits in one block before padding
// but needs multiple blocks after padding. Check both directions against the reference.
TEST(GpuEdgeAndOptions, RejectOversizedMapsBeforeIndexing) {
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  const spfft::IntType column[] = {32768, 0, 0};
  EXPECT_THROW((spfft::Plan3DSparseC2C<float>(65536, 65536, 1, column, opts)),
               spfft::NotImplementedError);
  EXPECT_THROW((spfft::Plan3DSparseR2C<float>(65536, 65536, 1, column, opts)),
               spfft::NotImplementedError);
  const spfft::IntType sticks[] = {0, 0, 0, 1, 0, 1073741824};
  EXPECT_THROW((spfft::Plan3DSparseC2C<float>(2, 1, 1073741825, sticks, opts)),
               spfft::NotImplementedError);
}

TEST(GpuEdgeAndOptions, R2CPaddedHalfLength) {
  for (int n : {27648, 28800}) {
    SCOPED_TRACE(n);
    verify_gpu_r2c_case<double>(1, n, 1, 1, 0.6, true, true, false, true, false, true, true);
  }
}

TYPED_TEST(GpuTransformTest, R2CSmallAndUnitDimensions) {
  verify_gpu_r2c_case<TypeParam>(1, 1, 1, 1, 1.5, false, true, false, false, false, true, true);
  verify_gpu_r2c_case<TypeParam>(2, 1, 5, 7, 1.5, true, true, false, true, true, true, true);
  verify_gpu_r2c_case<TypeParam>(2, 2, 2, 2, 1.5, true, true, false, false, false, true, true);
  verify_gpu_r2c_case<TypeParam>(2, 6, 1, 5, 1.5, true, true, false, true, true, true, true);
  verify_gpu_r2c_case<TypeParam>(2, 5, 6, 1, 1.5, false, true, false, true, false, false, false);
}

TYPED_TEST(GpuTransformTest, R2CPairedConvolutionRows) {
  // Odd row counts leave one row unpaired. Cover a full spectrum including Nyquist,
  // a sparse in-place inverse, and an odd prime length.
  verify_gpu_r2c_case<TypeParam>(1, 194, 3, 3, 1.5, true, true, false, true, false, true, true);
  // FP64 CUDA uses different convolution lengths in the two directions at 314.
  verify_gpu_r2c_case<TypeParam>(1, 314, 3, 5, 0.5, true, true, false, true, false, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 526, 3, 5, 0.5, true, true, false, true, false, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 131, 3, 3, 0.5, true, true, false, true, false, true, true);
}

TYPED_TEST(GpuTransformTest, R2CSpheresSymmetryAndPointers) {
  verify_gpu_r2c_case<TypeParam>(1, 16, 16, 16, 0.5, true, true, false, true, false, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 16, 16, 16, 0.5, true, true, true, true, true, true,
                                 true);  // negative conjugate half
  verify_gpu_r2c_case<TypeParam>(1, 16, 16, 16, 0.5, true, false, false, true, false, false,
                                 true);  // redundant conjugates + host->dev
  verify_gpu_r2c_case<TypeParam>(2, 16, 18, 20, 1.5, false, true, false, false, true, true,
                                 false);  // Nyquist + dev->host
  verify_gpu_r2c_case<TypeParam>(3, 17, 19, 23, 0.6, true, true, false, true, true, true,
                                 true);  // all odd
  verify_gpu_r2c_case<TypeParam>(2, 45, 36, 48, 0.4, true, true, false, true, false, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 64, 64, 64, 0.5, true, true, false, true, false, true, true);
  // Axes too long for shared memory: the multi-block passes, direct (32768) and Bluestein
  // (32769, 16381).
  verify_gpu_r2c_case<TypeParam>(1, 32768, 2, 3, 0.6, true, true, false, true, false, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 32769, 2, 3, 0.6, true, true, false, true, false, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 4, 16381, 3, 2.0, true, true, false, false, false, true, true);
  // Padded shared memory lines in double precision: x through a complex FFT of 40, and z of 120.
  verify_gpu_r2c_case<TypeParam>(1, 80, 59, 120, 0.7, true, true, false, false, false, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 5, 3, 32768, 2.0, true, true, true, true, false, true, true);
}

// R2C device buffers offset by one real element: the real space-domain pointer is aligned only to
// sizeof(T), and the complex sparse pointers are misaligned for complex vector loads (the kernels
// read pairs of reals as one complex value). Odd and even dim_x, also too long for shared memory.
template <typename T>
void verify_gpu_r2c_misaligned(int dim_x, int dim_y, int dim_z) {
  using C = std::complex<T>;
  constexpr int kBatch = 2;
  std::vector<spfft::IntType> idx;
  std::vector<C> in;
  for (int b = 0; b < kBatch; ++b) {
    auto [idx_b, vals_b] = test_util::make_r2c_sphere_problem<T>(
        dim_x, dim_y, dim_z, 0.6, true, true, false, true, static_cast<unsigned>(500 + b));
    if (b == 0) {
      idx = std::move(idx_b);
    }
    in.insert(in.end(), vals_b.begin(), vals_b.end());
  }
  const std::size_t n = idx.size() / 3;

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  spfft::Plan3DSparseR2C<T> plan(dim_x, dim_y, dim_z, idx, opts);
  const std::size_t dense = plan.dense_buffer_size(kBatch);
  const std::size_t sparse = plan.sparse_buffer_size(kBatch);
  ASSERT_EQ(in.size(), sparse);

  // One extra real element each, and pointers one real element in.
  TestDeviceBuffer<T> d_in(2 * sparse + 1);
  TestDeviceBuffer<T> d_space(dense + 1);
  TestDeviceBuffer<T> d_out(2 * sparse + 1);
  auto* in_ptr = reinterpret_cast<C*>(d_in.data() + 1);
  T* space_ptr = d_space.data() + 1;
  auto* out_ptr = reinterpret_cast<C*>(d_out.data() + 1);
  gpu_assert(TEST_GPU_PREFIX(Memcpy)(in_ptr, in.data(), sparse * sizeof(C),
                                     TEST_GPU_PREFIX(MemcpyHostToDevice)),
             "Memcpy H2D");

  plan.backward(kBatch, in_ptr, space_ptr);
  plan.forward(kBatch, space_ptr, out_ptr, spfft::ScalingType::Full);
  gpu_assert(TEST_GPU_PREFIX(DeviceSynchronize)(), "DeviceSynchronize");

  std::vector<T> space(dense);
  std::vector<C> out(sparse);
  gpu_assert(TEST_GPU_PREFIX(Memcpy)(space.data(), space_ptr, dense * sizeof(T),
                                     TEST_GPU_PREFIX(MemcpyDeviceToHost)),
             "Memcpy D2H");
  gpu_assert(TEST_GPU_PREFIX(Memcpy)(out.data(), out_ptr, sparse * sizeof(C),
                                     TEST_GPU_PREFIX(MemcpyDeviceToHost)),
             "Memcpy D2H");

  const std::size_t grid = dense / kBatch;
  for (int b = 0; b < kBatch; ++b) {
    const auto ref = test_util::ref_backward_r2c<T>(dim_x, dim_y, dim_z, idx, in.data() + b * n);
    EXPECT_LT(test_util::rel_l2_error_real(space.data() + b * grid, ref.data(), grid),
              test_util::default_tol<T>());
  }
  // The input holds a real signal's spectrum, so the round trip reproduces it.
  const std::vector<std::complex<double>> in_d(in.begin(), in.end());
  EXPECT_LT(test_util::rel_l2_error_complex(out.data(), in_d.data(), sparse),
            test_util::default_tol<T>());
}

TYPED_TEST(GpuTransformTest, R2CMisalignedDevicePointers) {
  verify_gpu_r2c_misaligned<TypeParam>(10, 8, 9);     // even dim_x
  verify_gpu_r2c_misaligned<TypeParam>(9, 8, 10);     // odd dim_x
  verify_gpu_r2c_misaligned<TypeParam>(32768, 2, 3);  // even dim_x beyond shared memory
  verify_gpu_r2c_misaligned<TypeParam>(32769, 2, 3);  // odd dim_x beyond shared memory
}

// Runs transform(input, output) of a GPU plan without a user stream (so it synchronizes before
// returning) on host or device copies of in, and returns the output on the host.
template <typename In, typename Out, typename Fn>
std::vector<Out> run_gpu_transform(bool on_device, const std::vector<In>& in, std::size_t out_size,
                                   Fn&& transform) {
  if (!on_device) {
    std::vector<Out> out(out_size);
    transform(in.empty() ? nullptr : in.data(), out.empty() ? nullptr : out.data());
    return out;
  }
  TestDeviceBuffer<In> d_in(in.size());
  TestDeviceBuffer<Out> d_out(out_size);
  d_in.upload(in);
  transform(static_cast<const In*>(d_in.data()), d_out.data());
  return d_out.download();
}

// Random index sets (not spheres): irregular x-columns, gaps between sticks, single and full grids,
// independent indexing per axis and, for R2C, randomly omitted conjugates on x = 0 and the
// Nyquist plane.
TYPED_TEST(GpuTransformTest, RandomSparsePatterns) {
  using T = TypeParam;
  using C = std::complex<T>;
  std::mt19937 rng(31337);
  std::uniform_int_distribution<int> dim(1, 14);
  std::uniform_int_distribution<int> batch(1, 3);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::bernoulli_distribution coin(0.5);
  constexpr std::array<double, 4> kDensities = {0.05, 0.3, 0.7, 1.0};
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);

  for (int c = 0; c < 8; ++c) {
    const int dx = dim(rng), dy = dim(rng), dz = dim(rng), b = batch(rng);
    const double density = kDensities[static_cast<std::size_t>(c) % kDensities.size()];
    const bool on_device = (c % 2) == 1;
    const auto scaling = coin(rng) ? spfft::ScalingType::Full : spfft::ScalingType::None;
    const std::size_t grid = static_cast<std::size_t>(dx) * dy * dz;

    // C2C
    {
      const auto idx = test_util::make_random_c2c_indices(
          dx, dy, dz, density, {coin(rng), coin(rng), coin(rng)}, static_cast<unsigned>(rng()));
      const std::size_t n = idx.size() / 3;
      SCOPED_TRACE(::testing::Message() << "C2C case " << c << ": dims " << dx << "x" << dy << "x"
                                        << dz << ", batch " << b << ", " << n << " elements, "
                                        << (on_device ? "device" : "host") << " pointers");
      spfft::Plan3DSparseC2C<T> plan(dx, dy, dz, idx, opts);

      std::vector<C> sparse(plan.sparse_buffer_size(b));
      for (auto& v : sparse) v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
      const auto dense_out =
          run_gpu_transform<C, C>(on_device, sparse, plan.dense_buffer_size(b),
                                  [&](const C* in, C* out) { plan.backward(b, in, out, scaling); });

      std::vector<C> dense(plan.dense_buffer_size(b));
      for (auto& v : dense) v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
      const auto sparse_out =
          run_gpu_transform<C, C>(on_device, dense, plan.sparse_buffer_size(b),
                                  [&](const C* in, C* out) { plan.forward(b, in, out, scaling); });

      for (int bi = 0; bi < b; ++bi) {
        const auto bs = static_cast<std::size_t>(bi);
        const auto ref_dense = test_util::ref_backward_c2c<T>(
            dx, dy, dz, idx, n > 0 ? sparse.data() + bs * n : nullptr, scaling);
        EXPECT_LT(
            test_util::rel_l2_error_complex(dense_out.data() + bs * grid, ref_dense.data(), grid),
            test_util::default_tol<T>());
        if (n > 0) {
          const auto ref_sparse =
              test_util::ref_forward_c2c<T>(dx, dy, dz, idx, dense.data() + bs * grid, scaling);
          EXPECT_LT(
              test_util::rel_l2_error_complex(sparse_out.data() + bs * n, ref_sparse.data(), n),
              test_util::default_tol<T>());
        }
      }
    }

    // R2C
    {
      const auto problem = test_util::make_random_r2c_problem<T>(
          dx, dy, dz, b, density, coin(rng), coin(rng), static_cast<unsigned>(rng()));
      const auto& idx = problem.indices;
      const std::size_t n = idx.size() / 3;
      SCOPED_TRACE(::testing::Message() << "R2C case " << c << ": dims " << dx << "x" << dy << "x"
                                        << dz << ", batch " << b << ", " << n << " elements, "
                                        << (on_device ? "device" : "host") << " pointers");
      spfft::Plan3DSparseR2C<T> plan(dx, dy, dz, idx, opts);

      const auto dense_out =
          run_gpu_transform<C, T>(on_device, problem.values, plan.dense_buffer_size(b),
                                  [&](const C* in, T* out) { plan.backward(b, in, out, scaling); });

      std::vector<T> dense(plan.dense_buffer_size(b));
      for (auto& v : dense) v = static_cast<T>(dist(rng));
      const auto sparse_out =
          run_gpu_transform<T, C>(on_device, dense, plan.sparse_buffer_size(b),
                                  [&](const T* in, C* out) { plan.forward(b, in, out, scaling); });

      for (int bi = 0; bi < b; ++bi) {
        const auto bs = static_cast<std::size_t>(bi);
        const auto ref_dense = test_util::ref_backward_r2c<T>(
            dx, dy, dz, idx, n > 0 ? problem.values.data() + bs * n : nullptr, scaling);
        EXPECT_LT(
            test_util::rel_l2_error_real(dense_out.data() + bs * grid, ref_dense.data(), grid),
            test_util::default_tol<T>());
        if (n > 0) {
          const auto ref_sparse =
              test_util::ref_forward_r2c<T>(dx, dy, dz, idx, dense.data() + bs * grid, scaling);
          EXPECT_LT(
              test_util::rel_l2_error_complex(sparse_out.data() + bs * n, ref_sparse.data(), n),
              test_util::default_tol<T>());
        }
      }
    }
  }
}

TEST(GpuEdgeAndOptions, R2CSpecialX0PatternsAndPointerRebinding) {
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);

  // Empty R2C on device
  {
    spfft::Plan3DSparseR2C<double> empty_r2c(8, 8, 8, {}, opts);
    TestDeviceBuffer<double> d_out(empty_r2c.dense_buffer_size(2));
    d_out.fill_byte(0x55);
    empty_r2c.backward(2, nullptr, d_out.data());
    auto h_out = d_out.download();
    for (double v : h_out) {
      EXPECT_EQ(v, 0.0);
    }
    empty_r2c.forward(2, d_out.data(), nullptr, spfft::ScalingType::Full);
  }

  // No x = 0 sticks at all
  {
    std::vector<spfft::IntType> no_x0 = {1, 0, 0, 2, 1, 3, 2, 7, 5};
    std::vector<std::complex<double>> in = {{1.0, 0.5}, {-0.3, 0.7}, {0.2, -0.4}};
    spfft::Plan3DSparseR2C<double> plan(8, 8, 8, no_x0, opts);
    std::vector<double> space(plan.dense_buffer_size(1));
    plan.backward(1, in.data(), space.data());
    auto ref = test_util::ref_backward_r2c<double>(8, 8, 8, no_x0, in.data());
    EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
  }

  // Only (0, 0) stick
  {
    std::vector<spfft::IntType> only_00 = {0, 0, 0, 0, 0, 1, 0, 0, 3};
    std::vector<std::complex<double>> in = {{2.5, 0.0}, {0.4, -0.9}, {-0.2, 0.3}};
    spfft::Plan3DSparseR2C<double> plan(7, 8, 9, only_00, opts);
    std::vector<double> space(plan.dense_buffer_size(1));
    plan.backward(1, in.data(), space.data());
    auto ref = test_util::ref_backward_r2c<double>(7, 8, 9, only_00, in.data());
    EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
  }

  // x = 0 with y > 0 sticks and no (0, 0) stick
  {
    std::vector<spfft::IntType> x0_no_00 = {0, 1, 2, 0, 2, 5, 1, 3, 1};
    std::vector<std::complex<double>> in = {{0.5, 0.2}, {-0.4, 0.6}, {0.7, -0.1}};
    spfft::Plan3DSparseR2C<double> plan(6, 8, 8, x0_no_00, opts);
    std::vector<double> space(plan.dense_buffer_size(1));
    plan.backward(1, in.data(), space.data());
    auto ref = test_util::ref_backward_r2c<double>(6, 8, 8, x0_no_00, in.data());
    EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
  }

  // Only the Nyquist plane and the (0, ny/2) stick, with all conjugates omitted: halves of the
  // self-conjugate sticks (nx/2, 0), (nx/2, ny/2) and (0, ny/2), and a Nyquist column without
  // its conjugate column. The x columns in between hold no sticks.
  {
    std::vector<spfft::IntType> sc = {3, 0, 1, 3, 4, 2, 3, 2, 5, 0, 4, 3, 3, 4, 0};
    std::vector<std::complex<double>> in = {
        {0.5, 0.2}, {-0.4, 0.6}, {0.7, -0.1}, {0.3, 0.35}, {0.6, 0.0}};
    spfft::Plan3DSparseR2C<double> plan(6, 8, 8, sc, opts);
    std::vector<double> space(plan.dense_buffer_size(1));
    plan.backward(1, in.data(), space.data());
    auto ref = test_util::ref_backward_r2c<double>(6, 8, 8, sc, in.data());
    EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
    std::vector<std::complex<double>> back(plan.sparse_buffer_size(1));
    plan.forward(1, space.data(), back.data(), spfft::ScalingType::Full);
    EXPECT_LT(test_util::rel_l2_error_complex(back.data(), in.data(), in.size()), 1e-12);
  }

  // Pointer rebinding test: execute same plan on decoy device buffers, then real device buffers.
  {
    auto idx = test_util::make_c2c_sphere_indices(16, 16, 16, 0.5, true, true);
    spfft::Plan3DSparseC2C<double> plan(16, 16, 16, idx, opts);

    std::vector<std::complex<double>> h_a(plan.sparse_buffer_size(1), {1.0, -0.25});
    std::vector<std::complex<double>> h_b(plan.sparse_buffer_size(1), {-2.0, 0.75});
    TestDeviceBuffer<std::complex<double>> d_in_a(plan.sparse_buffer_size(1));
    TestDeviceBuffer<std::complex<double>> d_in_b(plan.sparse_buffer_size(1));
    TestDeviceBuffer<std::complex<double>> d_out_a(plan.dense_buffer_size(1));
    TestDeviceBuffer<std::complex<double>> d_out_b(plan.dense_buffer_size(1));
    TestDeviceBuffer<std::complex<double>> d_back_a(plan.sparse_buffer_size(1));
    TestDeviceBuffer<std::complex<double>> d_back_b(plan.sparse_buffer_size(1));
    d_in_a.upload(h_a);
    d_in_b.upload(h_b);

    plan.backward(1, d_in_a.data(), d_out_a.data());
    plan.backward(1, d_in_b.data(), d_out_b.data());
    plan.forward(1, d_out_a.data(), d_back_a.data(), spfft::ScalingType::Full);
    plan.forward(1, d_out_b.data(), d_back_b.data(), spfft::ScalingType::Full);

    auto back_a = d_back_a.download();
    auto back_b = d_back_b.download();
    EXPECT_LT(test_util::rel_l2_error_complex(back_a.data(), h_a.data(), h_a.size()), 1e-12);
    EXPECT_LT(test_util::rel_l2_error_complex(back_b.data(), h_b.data(), h_b.size()), 1e-12);
  }
}

TEST(GpuEdgeAndOptions, OptionsQueriesDefaultStreamAndErrors) {
  EXPECT_TRUE(spfft::has_gpu());
  EXPECT_TRUE(spfft::has_gpu_device());
  EXPECT_EQ(spfft_has_gpu_device(), 1);
#if defined(SPFFT_CUDA)
  EXPECT_EQ(spfft::gpu::backend(), spfft::gpu::Backend::CUDA);
  EXPECT_EQ(spfft_gpu_backend(), SPFFT_GPU_BACKEND_CUDA);
#elif defined(SPFFT_ROCM)
  EXPECT_EQ(spfft::gpu::backend(), spfft::gpu::Backend::ROCm);
  EXPECT_EQ(spfft_gpu_backend(), SPFFT_GPU_BACKEND_ROCM);
#endif

  spfft::Options opts;
  EXPECT_FALSE(opts.gpu_device_id().has_value());
  EXPECT_FALSE(opts.gpu_stream().has_value());
  EXPECT_FALSE(opts.gpu_direct().has_value());

  EXPECT_THROW(opts.set_gpu_device_id(-1), spfft::InputError);
  opts.set_gpu_device_id(0);
  ASSERT_TRUE(opts.gpu_device_id().has_value());
  EXPECT_EQ(*opts.gpu_device_id(), 0);
  opts.clear_gpu_device_id();
  EXPECT_FALSE(opts.gpu_device_id().has_value());

  // Explicit default stream 0 (nullptr)
  opts.set_gpu_stream(nullptr);
  ASSERT_TRUE(opts.gpu_stream().has_value());
  EXPECT_EQ(*opts.gpu_stream(), nullptr);

  opts.set_gpu_direct(true);
  ASSERT_TRUE(opts.gpu_direct().has_value());
  EXPECT_TRUE(*opts.gpu_direct());
  opts.clear_gpu_direct();
  EXPECT_FALSE(opts.gpu_direct().has_value());

  // Plan with Auto resolves to GPU, explicit stream 0
  std::vector<spfft::IntType> idx = {0, 0, 0, 1, 2, 3};
  spfft::Plan3DSparseC2C<double> plan_default_stream(8, 8, 8, idx, opts);
  EXPECT_EQ(plan_default_stream.processing_unit(), spfft::ProcessingUnit::GPU);
  ASSERT_TRUE(plan_default_stream.gpu_device_id().has_value());
  EXPECT_EQ(*plan_default_stream.gpu_device_id(), 0);
  ASSERT_TRUE(plan_default_stream.gpu_stream().has_value());
  EXPECT_EQ(*plan_default_stream.gpu_stream(), nullptr);
  EXPECT_FALSE(plan_default_stream.gpu_direct().has_value());

  TestDeviceBuffer<std::complex<double>> d_in(2);
  TestDeviceBuffer<std::complex<double>> d_out(plan_default_stream.dense_buffer_size(1));
  TestDeviceBuffer<std::complex<double>> d_back(2);
  std::vector<std::complex<double>> h_in = {{1.5, -0.5}, {-0.25, 2.0}};
  d_in.upload(h_in);
  plan_default_stream.backward(1, d_in.data(), d_out.data());
  plan_default_stream.forward(1, d_out.data(), d_back.data(), spfft::ScalingType::Full);
  gpu_assert(TEST_GPU_PREFIX(StreamSynchronize)(nullptr), "StreamSync(0)");
  auto h_back = d_back.download();
  EXPECT_LT(test_util::rel_l2_error_complex(h_back.data(), h_in.data(), h_in.size()), 1e-12);

  // Host plan returns nullopt for GPU queries
  spfft::Options host_opts;
  host_opts.set_processing_unit(spfft::ProcessingUnit::Host);
  spfft::Plan3DSparseC2C<float> host_c2c(4, 4, 4, idx, host_opts);
  spfft::Plan3DSparseR2C<double> host_r2c(4, 4, 4, idx, host_opts);
  EXPECT_FALSE(host_c2c.gpu_device_id().has_value());
  EXPECT_FALSE(host_c2c.gpu_stream().has_value());
  EXPECT_FALSE(host_c2c.gpu_direct().has_value());
  EXPECT_FALSE(host_r2c.gpu_device_id().has_value());
  EXPECT_FALSE(host_r2c.gpu_stream().has_value());
  EXPECT_FALSE(host_r2c.gpu_direct().has_value());

  // Invalid device ID throws GPUError
  spfft::Options bad_dev_opts;
  bad_dev_opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  bad_dev_opts.set_gpu_device_id(9999);
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, 4, 4, idx, bad_dev_opts)), spfft::GPUError);

  // Failing GPU allocator throws MemoryAllocError without leaking. A value on the Nyquist plane
  // x = 4: the backward transform then needs a work buffer for the half spectrum, which is wider
  // than the real output (without it, it runs in place on the output).
  auto fail_alloc = std::make_shared<TrackingGpuAllocator>();
  spfft::Options fail_opts;
  fail_opts.set_processing_unit(spfft::ProcessingUnit::GPU).set_allocator(fail_alloc);
  {
    const std::vector<spfft::IntType> nyquist_idx = {0, 0, 0, 4, 2, 3};
    spfft::Plan3DSparseR2C<double> fail_plan(8, 8, 8, nyquist_idx, fail_opts);
    TestDeviceBuffer<std::complex<double>> sp(fail_plan.sparse_buffer_size(1));
    TestDeviceBuffer<double> gr(fail_plan.dense_buffer_size(1));
    fail_alloc->set_fail(true);
    EXPECT_THROW(fail_plan.backward(1, sp.data(), gr.data()), spfft::MemoryAllocError);
    EXPECT_THROW(fail_plan.forward(1, gr.data(), sp.data()), spfft::MemoryAllocError);
    EXPECT_TRUE(fail_alloc->ok_invariants());
    fail_alloc->set_fail(false);
  }
  EXPECT_TRUE(fail_alloc->ok_no_leaks());
}

// Input and output buffers that overlap partially (not only equal pointers) are rejected.
TEST(GpuEdgeAndOptions, OverlappingBuffersRejected) {
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  auto idx = test_util::make_c2c_sphere_indices(8, 8, 8, 0.6, true, true);
  spfft::Plan3DSparseC2C<double> plan(8, 8, 8, idx, opts);
  const std::size_t n = plan.sparse_buffer_size(1) + plan.dense_buffer_size(1);

  std::vector<std::complex<double>> h(n);
  EXPECT_THROW(plan.backward(1, h.data(), h.data() + 1), spfft::InputError);
  EXPECT_THROW(plan.forward(1, h.data() + 1, h.data(), spfft::ScalingType::None),
               spfft::InputError);
  TestDeviceBuffer<std::complex<double>> d(n);
  EXPECT_THROW(plan.backward(1, d.data() + plan.dense_buffer_size(1) - 1, d.data()),
               spfft::InputError);
  // Adjacent buffers are fine.
  EXPECT_NO_THROW(plan.backward(1, d.data(), d.data() + plan.sparse_buffer_size(1)));
}

// Device memory of another GPU than the plan's is rejected, managed memory accepted.
TEST(GpuEdgeAndOptions, ForeignDeviceMemoryRejected) {
  int num_devices = 0;
  ASSERT_EQ(TEST_GPU_PREFIX(GetDeviceCount)(&num_devices), TEST_GPU_PREFIX(Success));
  if (num_devices < 2) {
    GTEST_SKIP() << "needs at least 2 visible GPUs";
  }
  int device = 0;
  ASSERT_EQ(TEST_GPU_PREFIX(GetDevice)(&device), TEST_GPU_PREFIX(Success));
  const int other = device == 0 ? 1 : 0;

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  auto idx = test_util::make_c2c_sphere_indices(8, 8, 8, 0.6, true, true);
  spfft::Plan3DSparseC2C<double> plan(8, 8, 8, idx, opts);

  const std::size_t bytes = plan.dense_buffer_size(1) * sizeof(std::complex<double>);
  void* foreign = nullptr;
  ASSERT_EQ(TEST_GPU_PREFIX(SetDevice)(other), TEST_GPU_PREFIX(Success));
  ASSERT_EQ(TEST_GPU_PREFIX(Malloc)(&foreign, bytes), TEST_GPU_PREFIX(Success));
  ASSERT_EQ(TEST_GPU_PREFIX(SetDevice)(device), TEST_GPU_PREFIX(Success));
  void* managed = nullptr;
  ASSERT_EQ(TEST_GPU_PREFIX(MallocManaged)(&managed, bytes), TEST_GPU_PREFIX(Success));

  std::vector<std::complex<double>> h_sparse(plan.sparse_buffer_size(1), {1.0, 0.5});
  TestDeviceBuffer<std::complex<double>> d_sparse(plan.sparse_buffer_size(1));
  d_sparse.upload(h_sparse);
  auto* foreign_space = static_cast<std::complex<double>*>(foreign);
  auto* managed_space = static_cast<std::complex<double>*>(managed);
  EXPECT_THROW(plan.backward(1, d_sparse.data(), foreign_space), spfft::InputError);
  EXPECT_THROW(plan.backward(1, h_sparse.data(), foreign_space), spfft::InputError);
  EXPECT_THROW(plan.forward(1, foreign_space, d_sparse.data(), spfft::ScalingType::None),
               spfft::InputError);
  EXPECT_NO_THROW(plan.backward(1, d_sparse.data(), managed_space));
  ASSERT_EQ(TEST_GPU_PREFIX(DeviceSynchronize)(), TEST_GPU_PREFIX(Success));
  auto ref = test_util::ref_backward_c2c<double>(8, 8, 8, idx, h_sparse.data());
  EXPECT_LT(test_util::rel_l2_error_complex(managed_space, ref.data(), ref.size()), 1e-12);

  EXPECT_EQ(TEST_GPU_PREFIX(Free)(managed), TEST_GPU_PREFIX(Success));
  EXPECT_EQ(TEST_GPU_PREFIX(Free)(foreign), TEST_GPU_PREFIX(Success));
}

// A non-null user stream created on another GPU is rejected at plan creation.
TEST(GpuEdgeAndOptions, ForeignStreamRejected) {
  int num_devices = 0;
  ASSERT_EQ(TEST_GPU_PREFIX(GetDeviceCount)(&num_devices), TEST_GPU_PREFIX(Success));
  if (num_devices < 2) {
    GTEST_SKIP() << "needs at least 2 visible GPUs";
  }
  int device = 0;
  ASSERT_EQ(TEST_GPU_PREFIX(GetDevice)(&device), TEST_GPU_PREFIX(Success));
  const int other = device == 0 ? 1 : 0;

  ASSERT_EQ(TEST_GPU_PREFIX(SetDevice)(other), TEST_GPU_PREFIX(Success));
  TestStreamGuard foreign_stream;
  ASSERT_EQ(TEST_GPU_PREFIX(SetDevice)(device), TEST_GPU_PREFIX(Success));

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  opts.set_gpu_device_id(device);
  opts.set_gpu_stream(foreign_stream.get());
  const std::vector<spfft::IntType> idx = {0, 0, 0, 1, 1, 1};
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, 4, 4, idx, opts)), spfft::InputError);
}

// Plans of the same problem used side by side compute the same transforms.
TYPED_TEST(GpuTransformTest, PlansSideBySideAgree) {
  using T = TypeParam;
  constexpr int dx = 18, dy = 15, dz = 12;
  const auto c2c_idx = test_util::make_c2c_sphere_indices(dx, dy, dz, 0.6, true, true);
  auto [r2c_idx, r2c_vals] =
      test_util::make_r2c_sphere_problem<T>(dx, dy, dz, 0.6, true, true, false, true, 77);
  std::mt19937 rng(4242);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  std::vector<std::complex<T>> c2c_vals(c2c_idx.size() / 3);
  for (auto& v : c2c_vals) {
    v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
  }
  std::vector<T> real_in(static_cast<std::size_t>(dx) * dy * dz);
  for (auto& v : real_in) {
    v = static_cast<T>(dist(rng));
  }

  struct Results {
    std::vector<std::complex<T>> c2c_dense, c2c_sparse, r2c_sparse;
    std::vector<T> r2c_dense;
  };
  std::vector<Results> results;
  for (int i = 0; i < 2; ++i) {
    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::GPU);
    spfft::Plan3DSparseC2C<T> c2c(dx, dy, dz, c2c_idx, opts);
    spfft::Plan3DSparseR2C<T> r2c(dx, dy, dz, r2c_idx, opts);
    Results& res = results.emplace_back();
    res.c2c_dense.resize(c2c.dense_buffer_size(1));
    res.c2c_sparse.resize(c2c.sparse_buffer_size(1));
    res.r2c_dense.resize(r2c.dense_buffer_size(1));
    res.r2c_sparse.resize(r2c.sparse_buffer_size(1));
    c2c.backward(1, c2c_vals.data(), res.c2c_dense.data());
    c2c.forward(1, res.c2c_dense.data(), res.c2c_sparse.data(), spfft::ScalingType::Full);
    r2c.backward(1, r2c_vals.data(), res.r2c_dense.data());
    r2c.forward(1, real_in.data(), res.r2c_sparse.data());
  }
  // Compare the second plans with the first ones.
  auto to_double = [](const auto& v) {
    using V = typename std::decay_t<decltype(v)>::value_type;
    if constexpr (std::is_same_v<V, T>) {
      return std::vector<double>(v.begin(), v.end());
    } else {
      return std::vector<std::complex<double>>(v.begin(), v.end());
    }
  };
  const auto ref_c2c_dense = to_double(results[0].c2c_dense);
  const auto ref_c2c_sparse = to_double(results[0].c2c_sparse);
  const auto ref_r2c_dense = to_double(results[0].r2c_dense);
  const auto ref_r2c_sparse = to_double(results[0].r2c_sparse);
  for (std::size_t i = 1; i < results.size(); ++i) {
    const Results& res = results[i];
    EXPECT_LT(test_util::rel_l2_error_complex(res.c2c_dense.data(), ref_c2c_dense.data(),
                                              ref_c2c_dense.size()),
              test_util::default_tol<T>());
    EXPECT_LT(test_util::rel_l2_error_complex(res.c2c_sparse.data(), ref_c2c_sparse.data(),
                                              ref_c2c_sparse.size()),
              test_util::default_tol<T>());
    EXPECT_LT(test_util::rel_l2_error_real(res.r2c_dense.data(), ref_r2c_dense.data(),
                                           ref_r2c_dense.size()),
              test_util::default_tol<T>());
    EXPECT_LT(test_util::rel_l2_error_complex(res.r2c_sparse.data(), ref_r2c_sparse.data(),
                                              ref_r2c_sparse.size()),
              test_util::default_tol<T>());
  }
}

TEST(GpuCApi, OptionsAndPlanQueries) {
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_GPU), SPFFT_SUCCESS);

  int32_t dev = 99;
  int has_val = -1;
  EXPECT_EQ(spfft_gpu_options_device_id(opts, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(dev, 99);

  EXPECT_EQ(spfft_gpu_options_set_device_id(opts, -1), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_gpu_options_set_device_id(opts, 0), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_device_id(opts, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(dev, 0);

  TestStreamGuard user_stream;
  void* q_stream = reinterpret_cast<void*>(0x1);
  EXPECT_EQ(spfft_gpu_options_stream(opts, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(q_stream, reinterpret_cast<void*>(0x1));

  EXPECT_EQ(spfft_gpu_options_set_stream(opts, static_cast<void*>(user_stream.get())),
            SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_stream(opts, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(q_stream, static_cast<void*>(user_stream.get()));

  int gd = -1;
  EXPECT_EQ(spfft_gpu_options_gpu_direct(opts, &gd, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(spfft_gpu_options_set_gpu_direct(opts, 1), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_gpu_direct(opts, &gd, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(gd, 1);
  EXPECT_EQ(spfft_gpu_options_clear_gpu_direct(opts), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_gpu_direct(opts, &gd, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);

  const int32_t indices[6] = {0, 0, 0, 1, 2, 1};
  SpfftPlan3DSparseC2CDouble c2c_d = nullptr;
  SpfftPlan3DSparseC2CFloat c2c_f = nullptr;
  SpfftPlan3DSparseR2CDouble r2c_d = nullptr;
  SpfftPlan3DSparseR2CFloat r2c_f = nullptr;

  ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_create(&c2c_d, 8, 8, 8, 2, indices, opts),
            SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_3d_sparse_c2c_float_create(&c2c_f, 8, 8, 8, 2, indices, opts),
            SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_3d_sparse_r2c_double_create(&r2c_d, 8, 8, 8, 2, indices, opts),
            SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_3d_sparse_r2c_float_create(&r2c_f, 8, 8, 8, 2, indices, opts),
            SPFFT_SUCCESS);

  EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_double_device_id(c2c_d, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(dev, 0);
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_double_stream(c2c_d, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(q_stream, static_cast<void*>(user_stream.get()));
  gd = 77;
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_double_gpu_direct(c2c_d, &gd, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(gd, 77);

  EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_float_device_id(c2c_f, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_float_stream(c2c_f, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_float_gpu_direct(c2c_f, &gd, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);

  EXPECT_EQ(spfft_gpu_plan_3d_sparse_r2c_double_device_id(r2c_d, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_r2c_double_stream(r2c_d, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_r2c_double_gpu_direct(r2c_d, &gd, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);

  EXPECT_EQ(spfft_gpu_plan_3d_sparse_r2c_float_device_id(r2c_f, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_r2c_float_stream(r2c_f, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_r2c_float_gpu_direct(r2c_f, &gd, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);

  // Execute C API plan with GPU pointers
  TestDeviceBuffer<double> d_sparse_in(4);
  TestDeviceBuffer<double> d_space(2 * 8 * 8 * 8);
  TestDeviceBuffer<double> d_sparse_out(4);
  std::vector<double> h_in = {2.0, -1.0, 0.5, 0.25};
  // On the plan's stream: it is non-blocking, so it would not wait for the legacy default stream.
  d_sparse_in.upload(h_in, user_stream.get());
  ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_backward(c2c_d, 1, d_sparse_in.data(), d_space.data(),
                                                     SPFFT_NO_SCALING),
            SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_forward(c2c_d, 1, d_space.data(), d_sparse_out.data(),
                                                    SPFFT_FULL_SCALING),
            SPFFT_SUCCESS);
  user_stream.sync();
  auto h_out = d_sparse_out.download();
  for (std::size_t i = 0; i < h_in.size(); ++i) {
    EXPECT_NEAR(h_in[i], h_out[i], 1e-12);
  }

  TestDeviceBuffer<double> d_mult(8 * 8 * 8);
  std::vector<double> h_mult(8 * 8 * 8, 2.0);
  d_mult.upload(h_mult, user_stream.get());
  ASSERT_EQ(
      spfft_plan_3d_sparse_c2c_double_backward_multiply_forward(
          c2c_d, 1, d_sparse_in.data(), d_mult.data(), d_sparse_out.data(), SPFFT_FULL_SCALING),
      SPFFT_SUCCESS);
  user_stream.sync();
  auto h_prod = d_sparse_out.download();
  for (std::size_t i = 0; i < h_in.size(); ++i) {
    EXPECT_NEAR(2.0 * h_in[i], h_prod[i], 1e-12);
  }

  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(c2c_d), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_float_destroy(c2c_f), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_double_destroy(r2c_d), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_3d_sparse_r2c_float_destroy(r2c_f), SPFFT_SUCCESS);

  // Clear stream & device_id
  EXPECT_EQ(spfft_gpu_options_clear_stream(opts), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_stream(opts, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(spfft_gpu_options_clear_device_id(opts), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_device_id(opts, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);

  // Host plan via C API returns has_value == 0
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  SpfftPlan3DSparseC2CDouble host_plan = nullptr;
  ASSERT_EQ(spfft_plan_3d_sparse_c2c_double_create(&host_plan, 4, 4, 4, 2, indices, opts),
            SPFFT_SUCCESS);
  dev = 77;
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_double_device_id(host_plan, &dev, &has_val),
            SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(dev, 77);
  gd = 55;
  EXPECT_EQ(spfft_gpu_plan_3d_sparse_c2c_double_gpu_direct(host_plan, &gd, &has_val),
            SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(gd, 55);
  EXPECT_EQ(spfft_plan_3d_sparse_c2c_double_destroy(host_plan), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
}

// A plan used and destroyed on fresh threads, which have no current CUDA context yet: the
// runtime-compiled kernels are loaded with the CUDA driver API.
TEST(GpuThreadSafety, PlanUsedOnFreshThreads) {
  for (auto pu_dense : {false, true}) {
    auto idx = test_util::make_c2c_sphere_indices(16, 16, 16, 2.0, true, true);
    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::GPU);
    auto plan = std::make_unique<spfft::Plan3DSparseC2C<double>>(16, 16, 16, idx, opts);
    std::vector<std::complex<double>> sparse(plan->sparse_buffer_size(1), {1.0, -0.5});
    TestDeviceBuffer<std::complex<double>> d_sparse(plan->sparse_buffer_size(1));
    TestDeviceBuffer<std::complex<double>> d_space(plan->dense_buffer_size(1));
    d_sparse.upload(sparse);
    // Warm up the plan's scratch on this thread.
    plan->backward(1, d_sparse.data(), d_space.data());
    ASSERT_EQ(TEST_GPU_PREFIX(DeviceSynchronize)(), TEST_GPU_PREFIX(Success));
    // Clear the destination buffer so a skipped transform on the fresh thread cannot pass.
    if (pu_dense) {
      d_sparse.upload(std::vector<std::complex<double>>(sparse.size()));
    } else {
      d_space.upload(std::vector<std::complex<double>>(plan->dense_buffer_size(1)));
    }

    std::string error;
    std::thread([&] {
      try {
        if (pu_dense) {
          plan->forward(1, d_space.data(), d_sparse.data(), spfft::ScalingType::Full);
        } else {
          plan->backward(1, d_sparse.data(), d_space.data());
        }
        if (TEST_GPU_PREFIX(DeviceSynchronize)() != TEST_GPU_PREFIX(Success)) {
          error = "synchronize failed";
        }
      } catch (const std::exception& e) {
        error = e.what();
      }
    }).join();
    EXPECT_EQ(error, "");
    if (pu_dense) {
      EXPECT_LT(
          test_util::rel_l2_error_complex(d_sparse.download().data(), sparse.data(), sparse.size()),
          1e-11);
    } else {
      const auto ref = test_util::ref_backward_c2c<double>(16, 16, 16, idx, sparse.data());
      EXPECT_LT(test_util::rel_l2_error_complex(d_space.download().data(), ref.data(), ref.size()),
                1e-11);
    }

    std::thread([&] { plan.reset(); }).join();
    EXPECT_EQ(TEST_GPU_PREFIX(GetLastError)(), TEST_GPU_PREFIX(Success));
  }
}

TEST(GpuThreadSafety, ConcurrentDistinctPlans) {
  constexpr int kWorkers = 4;
  std::atomic<int> errors{0};
  std::vector<std::thread> threads;
  for (int w = 0; w < kWorkers; ++w) {
    threads.emplace_back([&, w] {
      try {
        const int n = 12 + w * 2;
        auto idx = test_util::make_c2c_sphere_indices(n, n + 1, n + 2, 0.5, true, true, 10 + w);
        spfft::Options opts;
        opts.set_processing_unit(spfft::ProcessingUnit::GPU);
        spfft::Plan3DSparseC2C<double> plan(n, n + 1, n + 2, idx, opts);
        std::vector<std::complex<double>> sparse(plan.sparse_buffer_size(2), {1.0, -0.5});
        std::vector<std::complex<double>> space(plan.dense_buffer_size(2));
        plan.backward(2, sparse.data(), space.data());
        std::vector<std::complex<double>> out(plan.sparse_buffer_size(2));
        plan.forward(2, space.data(), out.data(), spfft::ScalingType::Full);
        const double err =
            test_util::rel_l2_error_complex(out.data(), sparse.data(), sparse.size());
        if (err >= 1e-11) {
          ++errors;
        }
      } catch (...) {
        ++errors;
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(errors.load(), 0);
}

}  // namespace

TEST(GpuTuning, EqualLengthsDifferentStageOrders) {
  using namespace spfft::detail::gpu_fft;
  using C = std::complex<double>;
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  const std::vector<spfft::IntType> idx{0, 0, 0, 1, 2, 3, 4, 5, 6};
  const std::vector<C> input{{1, 2}, {3, 4}, {-1, 2}};
  spfft::Plan3DSparseC2C<double> baseline(32, 32, 32, idx, opts);
  std::vector<C> expected(baseline.dense_buffer_size(1)), actual(expected.size());
  baseline.backward(1, input.data(), expected.data());
  for (bool force : {false, true}) {
    auto tuning = std::make_shared<Tuning>();
    tuning->force_rtc = force;
    tuning->parameters = [](auto&, const PassRequest& q, auto&, int) {
      ParameterRule rule;
      if (q.axis == 1) rule.order = {4, 4, 2};
      return rule;
    };
    tuning->trace = [force](auto&, const PassRequest& q, auto&, bool aot) {
      if (force || q.axis == 1) {
        EXPECT_FALSE(aot);
      }
    };
    spfft::detail::Access::impl(opts).gpu.tuning = tuning;
    spfft::Plan3DSparseC2C<double> plan(32, 32, 32, idx, opts);
    plan.backward(1, input.data(), actual.data());
    for (std::size_t i = 0; i < actual.size(); ++i)
      ASSERT_LT(std::abs(actual[i] - expected[i]), 1e-11);
    std::vector<C> result(input.size());
    plan.forward(1, actual.data(), result.data(), spfft::ScalingType::Full);
    for (std::size_t i = 0; i < input.size(); ++i) EXPECT_LT(std::abs(result[i] - input[i]), 1e-11);
  }
}

// The first plan of a sweep compiles the kernels of all candidates. Candidates that the planner
// rejects are skipped, and the plans must not depend on who compiled their kernels.
TEST(GpuTuning, CompilesCandidatesInParallel) {
  using namespace spfft::detail::gpu_fft;
  using C = std::complex<double>;
  const std::vector<spfft::IntType> idx{0, 0, 0, 1, 2, 3, 4, 5, 6};
  const std::vector<C> input{{1, 2}, {3, 4}, {-1, 2}};
  const auto make = [](Radices order) {
    auto tuning = std::make_shared<Tuning>();
    tuning->force_rtc = true;
    tuning->parameters = [order](auto&, const PassRequest& q, auto&, int) {
      ParameterRule rule;
      if (q.axis == 0) rule.order = order;
      return rule;
    };
    return tuning;
  };
  // 44 = 11 x 4 in all orders and an invalid one.
  const std::vector<Radices> orders{{11, 4}, {4, 11}, {2, 11, 2}, {7, 7}};
  auto first = make(orders[0]);
  for (const auto& order : orders) first->candidates.push_back(make(order));
  std::size_t kernels = 0;
  first->parallel_for = [&](std::size_t count, const std::function<void(std::size_t)>& task) {
    kernels += count;
    std::vector<std::thread> threads;
    for (std::size_t i = 0; i < count; ++i) threads.emplace_back([&task, i] { task(i); });
    for (auto& thread : threads) thread.join();
  };

  std::vector<C> expected;
  for (std::size_t i = 0; i < orders.size(); ++i) {
    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::GPU);
    spfft::detail::Access::impl(opts).gpu.tuning = i == 0 ? first : make(orders[i]);
    if (i == 3) {
      EXPECT_THROW(spfft::Plan3DSparseC2C<double>(44, 8, 8, idx, opts), spfft::GenericError);
      break;
    }
    spfft::Plan3DSparseC2C<double> plan(44, 8, 8, idx, opts);
    // Backward and forward: y and z once, x in three orders, and forward x with a multiplier.
    EXPECT_EQ(kernels, 4u + 3u * 3u);
    std::vector<C> space(plan.dense_buffer_size(1)), back(input.size());
    plan.backward(1, input.data(), space.data());
    if (i == 0) expected = space;
    EXPECT_LT(test_util::rel_l2_error_complex(space.data(), expected.data(), space.size()), 1e-13);
    plan.forward(1, space.data(), back.data(), spfft::ScalingType::Full);
    EXPECT_LT(test_util::rel_l2_error_complex(back.data(), input.data(), back.size()), 1e-13);
  }
}

// Tuning::launch wraps every pass in execution order. Repeating an out-of-place pass must not
// change the result, which the benchmark relies on to time a single pass.
TEST(GpuTuning, LaunchHookRepeatsPasses) {
  using namespace spfft::detail::gpu_fft;
  using C = std::complex<double>;
  const int nx = 16, ny = 18, nz = 61;
  const auto idx = test_util::make_c2c_sphere_indices(nx, ny, nz, 0.5, true, true, 3);
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  spfft::Plan3DSparseC2C<double> baseline(nx, ny, nz, idx, opts);
  std::vector<C> input(baseline.sparse_buffer_size(1));
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = {1.0 + 0.1 * i, -0.5};
  std::vector<C> expected(baseline.dense_buffer_size(1)), actual(expected.size());
  baseline.backward(1, input.data(), expected.data());

  struct Seen {
    int axis;
    bool forward, in_place;
    bool operator==(const Seen&) const = default;
  };
  std::vector<Seen> seen;
  auto tuning = std::make_shared<Tuning>();
  tuning->launch = [&](const PassLaunch& pass) {
    seen.push_back({pass.axis, pass.forward, pass.in_place});
    pass.run();
    if (!pass.in_place) pass.run();
  };
  spfft::detail::Access::impl(opts).gpu.tuning = tuning;
  spfft::Plan3DSparseC2C<double> plan(nx, ny, nz, idx, opts);
  EXPECT_TRUE(seen.empty());  // setup launches are not passes of a transform

  plan.backward(1, input.data(), actual.data());
  EXPECT_LT(test_util::rel_l2_error_complex(actual.data(), expected.data(), actual.size()), 1e-14);
  EXPECT_EQ(seen, (std::vector<Seen>{{2, false, false}, {1, false, true}, {0, false, true}}));

  seen.clear();
  std::vector<C> back(input.size());
  plan.forward(1, actual.data(), back.data(), spfft::ScalingType::Full);
  EXPECT_LT(test_util::rel_l2_error_complex(back.data(), input.data(), back.size()), 1e-11);
  EXPECT_EQ(seen, (std::vector<Seen>{{0, true, false}, {1, true, true}, {2, true, false}}));
}

TEST(GpuTuning, MultiBlockBluesteinSingleRadixStages) {
  using namespace spfft::detail::gpu_fft;
  using C = std::complex<double>;
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  // Single-radix multi-block stages append zero stage twiddles on axis 0, placing the Bluestein
  // chirp at offset 0 in the roots buffer.
  const std::vector<spfft::IntType> idx{0, 0, 0, 1, 2, 3, -5, 1, -2, 13, -2, 4};
  const std::vector<C> input{{1.5, -0.5}, {3.0, 2.0}, {-1.0, 4.0}, {0.25, -1.25}};

  spfft::Plan3DSparseC2C<double> baseline(61, 8, 8, idx, opts);
  std::vector<C> expected(baseline.dense_buffer_size(1));
  baseline.backward(1, input.data(), expected.data());

  auto tuning = std::make_shared<Tuning>();
  tuning->algorithm = [](auto&, const PassRequest& q) {
    AlgorithmRule rule;
    if (q.axis == 0 && q.n == 61) {
      rule.method = Method::Multi;
      rule.padding = 125;
      rule.parts = {5, 5, 5};
    }
    return rule;
  };
  spfft::detail::Access::impl(opts).gpu.tuning = tuning;

  spfft::Plan3DSparseC2C<double> plan(61, 8, 8, idx, opts);
  std::vector<C> actual(plan.dense_buffer_size(1));
  plan.backward(1, input.data(), actual.data());
  EXPECT_LT(test_util::rel_l2_error_complex(actual.data(), expected.data(), actual.size()), 1e-11);

  std::vector<C> back(input.size());
  plan.forward(1, actual.data(), back.data(), spfft::ScalingType::Full);
  EXPECT_LT(test_util::rel_l2_error_complex(back.data(), input.data(), back.size()), 1e-11);
}

TEST(GpuR2C, BackwardEvenXIgnoresDcAndNyquistImaginaryParts) {
  // Even dim_x uses the packed real_x kernel. Nonzero imaginary components on the self-conjugate
  // DC and Nyquist bins must not leak into the real spatial output (matching CPU and odd-length
  // GPU paths).
  const spfft::IntType dim_x = 16, dim_y = 4, dim_z = 4;
  const std::vector<spfft::IntType> idx{0, 0, 0, dim_x / 2, 0, 0, 1, 0, 0};
  const std::vector<std::complex<double>> freq{{1.5, 3.25}, {-0.75, -2.5}, {0.4, -0.2}};

  spfft::Options host_opts;
  host_opts.set_processing_unit(spfft::ProcessingUnit::Host);
  spfft::Plan3DSparseR2C<double> host_plan(dim_x, dim_y, dim_z, idx, host_opts);
  std::vector<double> host_out(host_plan.dense_buffer_size(1));
  host_plan.backward(1, freq.data(), host_out.data());

  spfft::Options gpu_opts;
  gpu_opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  spfft::Plan3DSparseR2C<double> gpu_plan(dim_x, dim_y, dim_z, idx, gpu_opts);
  std::vector<double> gpu_out(gpu_plan.dense_buffer_size(1));
  gpu_plan.backward(1, freq.data(), gpu_out.data());

  EXPECT_LT(test_util::rel_l2_error_real(gpu_out.data(), host_out.data(), host_out.size()), 1e-12);
}
