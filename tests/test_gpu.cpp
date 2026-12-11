// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <spfft/spfft.h>
#include <spfft/spfft_gpu.h>
#include <spfft/gpu.hpp>
#include <spfft/spfft.hpp>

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
  std::size_t alloc_calls_ = 0;
  std::size_t dealloc_calls_ = 0;
  bool fail_next_ = false;
  bool saw_zero_size_ = false;
  bool saw_bad_alignment_ = false;
  bool saw_bad_mem_type_ = false;
  bool saw_mismatch_dealloc_ = false;
};

template <spfft::SupportedFloat T>
void verify_gpu_c2c_case_with_sign(int batch_size, int dim_x, int dim_y, int dim_z,
                                   const std::vector<spfft::IntType>& indices, bool use_user_stream,
                                   bool input_on_device, bool output_on_device,
                                   spfft::ExponentSign sign) {
  SCOPED_TRACE(sign == spfft::ExponentSign::Positive ? "positive sign" : "negative sign");
  auto alloc = std::make_shared<TrackingGpuAllocator>();
  TestStreamGuard user_stream;

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU).set_allocator(alloc);
  test_util::set_test_fft_backend(opts);
  if (use_user_stream) {
    spfft::gpu::set_stream(opts, user_stream.get());
  }
  // Stream the plan executes on: device inputs must be uploaded on it (null: default stream).
  const TestGpuStream exec_stream = use_user_stream ? user_stream.get() : nullptr;

  {
    spfft::PlanC2C<T> plan(batch_size, dim_x, dim_y, dim_z, indices, sign, opts);
    EXPECT_EQ(plan.sparse_to_dense_sign(), sign);

    const std::size_t num_elems = indices.size() / 3;
    const std::size_t grid_size = static_cast<std::size_t>(dim_x) * dim_y * dim_z;

    EXPECT_EQ(plan.processing_unit(), spfft::ProcessingUnit::GPU);
    EXPECT_EQ(plan.num_threads(), 1);
    EXPECT_EQ(spfft::gpu::fft_backend(plan), test_util::expected_fft_backend());
    ASSERT_TRUE(spfft::gpu::device_id(plan).has_value());
    ASSERT_TRUE(spfft::gpu::stream(plan).has_value());
    if (use_user_stream) {
      EXPECT_EQ(*spfft::gpu::stream(plan), static_cast<void*>(user_stream.get()));
    } else {
      EXPECT_NE(*spfft::gpu::stream(plan), nullptr);
    }

    const std::size_t persistent_allocs = alloc->live_count();

    std::mt19937 rng(static_cast<unsigned>(dim_x * 131 + dim_y * 17 + dim_z + batch_size));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    // Sparse to dense (None and Full scaling)
    std::vector<std::complex<T>> h_sparse_in(plan.sparse_buffer_size());
    for (auto& v : h_sparse_in) {
      v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
    }
    std::vector<std::complex<T>> h_space_out(plan.dense_buffer_size());
    TestDeviceBuffer<std::complex<T>> d_sparse_in(input_on_device ? plan.sparse_buffer_size() : 0);
    TestDeviceBuffer<std::complex<T>> d_space_out(output_on_device ? plan.dense_buffer_size() : 0);
    if (input_on_device) d_sparse_in.upload(h_sparse_in, exec_stream);
    const auto h_sparse_in_copy = h_sparse_in;

    const std::complex<T>* s2d_in =
        plan.sparse_buffer_size() == 0
            ? nullptr
            : (input_on_device ? d_sparse_in.data() : h_sparse_in.data());
    std::complex<T>* s2d_out = output_on_device ? d_space_out.data() : h_space_out.data();

    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      std::fill(h_space_out.begin(), h_space_out.end(), std::complex<T>{T{99}, T{-99}});
      if (output_on_device) d_space_out.fill_byte(0x7F);

      plan.sparse_to_dense(s2d_in, s2d_out, scaling);
      if (use_user_stream && output_on_device) {
        user_stream.sync();
      }
      EXPECT_EQ(alloc->live_count(), persistent_allocs);

      if (output_on_device) {
        h_space_out = d_space_out.download();
      }
      for (int b = 0; b < batch_size; ++b) {
        auto ref = test_util::ref_sparse_to_dense_c2c<T>(
            dim_x, dim_y, dim_z, indices,
            plan.sparse_buffer_size() > 0
                ? (h_sparse_in.data() + static_cast<std::size_t>(b) * num_elems)
                : nullptr,
            scaling, sign);
        const double err = test_util::rel_l2_error_complex(
            h_space_out.data() + static_cast<std::size_t>(b) * grid_size, ref.data(), grid_size);
        EXPECT_LT(err, test_util::default_tol<T>());
      }
    }
    if (use_user_stream) {
      user_stream.sync();
    }
    if (input_on_device) {
      EXPECT_EQ(d_sparse_in.download(), h_sparse_in) << "sparse_to_dense modified its input";
    } else {
      EXPECT_EQ(h_sparse_in, h_sparse_in_copy) << "sparse_to_dense modified its input";
    }

    // Dense to sparse (None and Full scaling)
    std::vector<std::complex<T>> h_space_in(plan.dense_buffer_size());
    for (auto& v : h_space_in) {
      v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
    }
    std::vector<std::complex<T>> h_sparse_out(plan.sparse_buffer_size());
    TestDeviceBuffer<std::complex<T>> d_space_in(input_on_device ? plan.dense_buffer_size() : 0);
    TestDeviceBuffer<std::complex<T>> d_sparse_out(output_on_device ? plan.sparse_buffer_size()
                                                                    : 0);
    if (input_on_device) d_space_in.upload(h_space_in, exec_stream);
    const auto h_space_in_copy = h_space_in;

    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      std::fill(h_sparse_out.begin(), h_sparse_out.end(), std::complex<T>{T{-77}, T{77}});
      if (output_on_device) d_sparse_out.fill_byte(0x33);

      const std::complex<T>* d2s_in = input_on_device ? d_space_in.data() : h_space_in.data();
      std::complex<T>* d2s_out =
          plan.sparse_buffer_size() == 0
              ? nullptr
              : (output_on_device ? d_sparse_out.data() : h_sparse_out.data());

      plan.dense_to_sparse(d2s_in, d2s_out, scaling);
      if (use_user_stream && output_on_device) {
        user_stream.sync();
      }
      EXPECT_EQ(alloc->live_count(), persistent_allocs);

      if (output_on_device) {
        h_sparse_out = d_sparse_out.download();
      }
      for (int b = 0; b < batch_size; ++b) {
        auto ref = test_util::ref_dense_to_sparse_c2c<T>(
            dim_x, dim_y, dim_z, indices,
            h_space_in.data() + static_cast<std::size_t>(b) * grid_size, scaling, sign);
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
      EXPECT_EQ(d_space_in.download(), h_space_in) << "dense_to_sparse modified its input";
    } else {
      EXPECT_EQ(h_space_in, h_space_in_copy) << "dense_to_sparse modified its input";
    }
  }

  EXPECT_TRUE(alloc->ok_no_leaks());
}

template <spfft::SupportedFloat T>
void verify_gpu_c2c_case(int batch_size, int dim_x, int dim_y, int dim_z,
                         const std::vector<spfft::IntType>& indices, bool use_user_stream,
                         bool input_on_device, bool output_on_device) {
  for (auto sign : {spfft::ExponentSign::Positive, spfft::ExponentSign::Negative}) {
    verify_gpu_c2c_case_with_sign<T>(batch_size, dim_x, dim_y, dim_z, indices, use_user_stream,
                                     input_on_device, output_on_device, sign);
  }
}

template <spfft::SupportedFloat T>
void verify_gpu_r2c_case(int batch_size, int dim_x, int dim_y, int dim_z, double radius,
                         bool centered_yz, bool omit_conj, bool neg_half, bool shuffle,
                         bool use_user_stream, bool input_on_device, bool output_on_device) {
  auto alloc = std::make_shared<TrackingGpuAllocator>();
  TestStreamGuard user_stream;

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU).set_allocator(alloc);
  test_util::set_test_fft_backend(opts);
  if (use_user_stream) {
    spfft::gpu::set_stream(opts, user_stream.get());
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
    spfft::PlanR2C<T> plan(batch_size, dim_x, dim_y, dim_z, indices, opts);
    EXPECT_EQ(spfft::gpu::fft_backend(plan), test_util::expected_fft_backend());

    const std::size_t num_elems = indices.size() / 3;
    const std::size_t grid_size = static_cast<std::size_t>(dim_x) * dim_y * dim_z;
    const std::size_t persistent_allocs = alloc->live_count();

    // Sparse to dense (None and Full scaling)
    std::vector<T> h_space_out(plan.dense_buffer_size());
    TestDeviceBuffer<std::complex<T>> d_sparse_in(input_on_device ? plan.sparse_buffer_size() : 0);
    TestDeviceBuffer<T> d_space_out(output_on_device ? plan.dense_buffer_size() : 0);
    if (input_on_device) d_sparse_in.upload(h_sparse_in, exec_stream);
    const auto h_sparse_in_copy = h_sparse_in;

    const std::complex<T>* s2d_in =
        plan.sparse_buffer_size() == 0
            ? nullptr
            : (input_on_device ? d_sparse_in.data() : h_sparse_in.data());
    T* s2d_out = output_on_device ? d_space_out.data() : h_space_out.data();

    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      std::fill(h_space_out.begin(), h_space_out.end(), T{42});
      if (output_on_device) d_space_out.fill_byte(0x7F);

      plan.sparse_to_dense(s2d_in, s2d_out, scaling);
      if (use_user_stream && output_on_device) {
        user_stream.sync();
      }
      EXPECT_EQ(alloc->live_count(), persistent_allocs);

      if (output_on_device) {
        h_space_out = d_space_out.download();
      }
      for (int b = 0; b < batch_size; ++b) {
        auto ref = test_util::ref_sparse_to_dense_r2c<T>(
            dim_x, dim_y, dim_z, indices,
            plan.sparse_buffer_size() > 0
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
      EXPECT_EQ(d_sparse_in.download(), h_sparse_in) << "sparse_to_dense modified its input";
    } else {
      EXPECT_EQ(h_sparse_in, h_sparse_in_copy) << "sparse_to_dense modified its input";
    }

    // Dense to sparse (None and Full scaling)
    std::mt19937 rng(static_cast<unsigned>(dim_x * 73 + dim_y * 29 + dim_z));
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<T> h_space_in(plan.dense_buffer_size());
    for (auto& v : h_space_in) {
      v = static_cast<T>(dist(rng));
    }
    std::vector<std::complex<T>> h_sparse_out(plan.sparse_buffer_size());
    TestDeviceBuffer<T> d_space_in(input_on_device ? plan.dense_buffer_size() : 0);
    TestDeviceBuffer<std::complex<T>> d_sparse_out(output_on_device ? plan.sparse_buffer_size()
                                                                    : 0);
    if (input_on_device) d_space_in.upload(h_space_in, exec_stream);
    const auto h_space_in_copy = h_space_in;

    for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      if (output_on_device) d_sparse_out.fill_byte(0x33);
      const T* d2s_in = input_on_device ? d_space_in.data() : h_space_in.data();
      std::complex<T>* d2s_out =
          plan.sparse_buffer_size() == 0
              ? nullptr
              : (output_on_device ? d_sparse_out.data() : h_sparse_out.data());

      plan.dense_to_sparse(d2s_in, d2s_out, scaling);
      if (use_user_stream && output_on_device) {
        user_stream.sync();
      }
      EXPECT_EQ(alloc->live_count(), persistent_allocs);

      if (output_on_device) {
        h_sparse_out = d_sparse_out.download();
      }
      for (int b = 0; b < batch_size; ++b) {
        auto ref = test_util::ref_dense_to_sparse_r2c<T>(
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
      EXPECT_EQ(d_space_in.download(), h_space_in) << "dense_to_sparse modified its input";
    } else {
      EXPECT_EQ(h_space_in, h_space_in_copy) << "dense_to_sparse modified its input";
    }
  }

  EXPECT_TRUE(alloc->ok_no_leaks());
}

template <typename T>
class GpuTransformTest : public ::testing::Test {};

using FloatTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(GpuTransformTest, FloatTypes);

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
  test_util::set_test_fft_backend(opts);
  spfft::PlanC2C<T> plan(kBatch, kDimX, kDimY, kDimZ, idx, spfft::ExponentSign::Positive, opts);
  const std::size_t dense = plan.dense_buffer_size();
  const std::size_t sparse = plan.sparse_buffer_size();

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

  plan.sparse_to_dense(in_ptr, space_ptr);
  plan.dense_to_sparse(space_ptr, out_ptr, spfft::ScalingType::Full);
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
    const auto ref =
        test_util::ref_sparse_to_dense_c2c<T>(kDimX, kDimY, kDimZ, idx, in.data() + b * n);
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

// More than 511 xy planes (605, in chunks of 303 and 302 planes, so the plan of the last chunk
// differs): cuFFT 12.5 ignores callbacks of single-precision batched 2D C2C plans
// with >= 512 planes of some sizes (32 x 32 among them), so the cuFFT backend transforms them in
// chunks. Host output: the backward xy FFT then runs in place on the plan's poisoned buffer, so
// reading it instead of calling the callback fails. A sparse sphere (forward split path: sticks in
// 13 of 32 x columns, <= 45%) and a dense one (forward 2D xy path).
TYPED_TEST(GpuTransformTest, C2CManyPlanes) {
  verify_gpu_c2c_case<TypeParam>(1, 32, 32, 605,
                                 test_util::make_c2c_sphere_indices(32, 32, 605, 0.4, true, true),
                                 false, true, false);
  verify_gpu_c2c_case<TypeParam>(1, 32, 32, 605,
                                 test_util::make_c2c_sphere_indices(32, 32, 605, 2.0, true, true),
                                 false, true, false);
}

TYPED_TEST(GpuTransformTest, R2CSmallAndUnitDimensions) {
  verify_gpu_r2c_case<TypeParam>(1, 1, 1, 1, 1.5, false, true, false, false, false, true, true);
  verify_gpu_r2c_case<TypeParam>(2, 1, 5, 7, 1.5, true, true, false, true, true, true, true);
  verify_gpu_r2c_case<TypeParam>(2, 2, 2, 2, 1.5, true, true, false, false, false, true, true);
  verify_gpu_r2c_case<TypeParam>(2, 6, 1, 5, 1.5, true, true, false, true, true, true, true);
  verify_gpu_r2c_case<TypeParam>(2, 5, 6, 1, 1.5, false, true, false, true, false, false, false);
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
  // x axes too long for shared memory: VkFFT computes an even one as a C2C FFT of half the length
  // unless told otherwise, which gave NaN.
  verify_gpu_r2c_case<TypeParam>(1, 32768, 2, 3, 0.6, true, true, false, true, false, true, true);
  verify_gpu_r2c_case<TypeParam>(1, 32769, 2, 3, 0.6, true, true, false, true, false, true, true);
}

// R2C device buffers offset by one real element: the real space-domain pointer is aligned only to
// sizeof(T), and the complex sparse pointers are misaligned for complex vector loads. Odd and even
// dim_x, also too long for shared memory (where VkFFT by default computes an even x axis as a C2C
// FFT of half the length, reading pairs of reals as one complex value: a misaligned access).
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
  test_util::set_test_fft_backend(opts);
  spfft::PlanR2C<T> plan(kBatch, dim_x, dim_y, dim_z, idx, opts);
  const std::size_t dense = plan.dense_buffer_size();
  const std::size_t sparse = plan.sparse_buffer_size();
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

  plan.sparse_to_dense(in_ptr, space_ptr);
  plan.dense_to_sparse(space_ptr, out_ptr, spfft::ScalingType::Full);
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
    const auto ref =
        test_util::ref_sparse_to_dense_r2c<T>(dim_x, dim_y, dim_z, idx, in.data() + b * n);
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
  test_util::set_test_fft_backend(opts);

  for (int c = 0; c < 8; ++c) {
    const int dx = dim(rng), dy = dim(rng), dz = dim(rng), b = batch(rng);
    const double density = kDensities[static_cast<std::size_t>(c) % kDensities.size()];
    const bool on_device = (c % 2) == 1;
    const auto scaling = coin(rng) ? spfft::ScalingType::Full : spfft::ScalingType::None;
    const std::size_t grid = static_cast<std::size_t>(dx) * dy * dz;

    // C2C
    {
      const auto sign = coin(rng) ? spfft::ExponentSign::Positive : spfft::ExponentSign::Negative;
      const auto idx = test_util::make_random_c2c_indices(
          dx, dy, dz, density, {coin(rng), coin(rng), coin(rng)}, static_cast<unsigned>(rng()));
      const std::size_t n = idx.size() / 3;
      SCOPED_TRACE(::testing::Message() << "C2C case " << c << ": dims " << dx << "x" << dy << "x"
                                        << dz << ", batch " << b << ", " << n << " elements, "
                                        << (on_device ? "device" : "host") << " pointers");
      spfft::PlanC2C<T> plan(b, dx, dy, dz, idx, sign, opts);

      std::vector<C> sparse(plan.sparse_buffer_size());
      for (auto& v : sparse) v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
      const auto dense_out = run_gpu_transform<C, C>(
          on_device, sparse, plan.dense_buffer_size(),
          [&](const C* in, C* out) { plan.sparse_to_dense(in, out, scaling); });

      std::vector<C> dense(plan.dense_buffer_size());
      for (auto& v : dense) v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
      const auto sparse_out = run_gpu_transform<C, C>(
          on_device, dense, plan.sparse_buffer_size(),
          [&](const C* in, C* out) { plan.dense_to_sparse(in, out, scaling); });

      for (int bi = 0; bi < b; ++bi) {
        const auto bs = static_cast<std::size_t>(bi);
        const auto ref_dense = test_util::ref_sparse_to_dense_c2c<T>(
            dx, dy, dz, idx, n > 0 ? sparse.data() + bs * n : nullptr, scaling, sign);
        EXPECT_LT(
            test_util::rel_l2_error_complex(dense_out.data() + bs * grid, ref_dense.data(), grid),
            test_util::default_tol<T>());
        if (n > 0) {
          const auto ref_sparse = test_util::ref_dense_to_sparse_c2c<T>(
              dx, dy, dz, idx, dense.data() + bs * grid, scaling, sign);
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
      spfft::PlanR2C<T> plan(b, dx, dy, dz, idx, opts);

      const auto dense_out = run_gpu_transform<C, T>(
          on_device, problem.values, plan.dense_buffer_size(),
          [&](const C* in, T* out) { plan.sparse_to_dense(in, out, scaling); });

      std::vector<T> dense(plan.dense_buffer_size());
      for (auto& v : dense) v = static_cast<T>(dist(rng));
      const auto sparse_out = run_gpu_transform<T, C>(
          on_device, dense, plan.sparse_buffer_size(),
          [&](const T* in, C* out) { plan.dense_to_sparse(in, out, scaling); });

      for (int bi = 0; bi < b; ++bi) {
        const auto bs = static_cast<std::size_t>(bi);
        const auto ref_dense = test_util::ref_sparse_to_dense_r2c<T>(
            dx, dy, dz, idx, n > 0 ? problem.values.data() + bs * n : nullptr, scaling);
        EXPECT_LT(
            test_util::rel_l2_error_real(dense_out.data() + bs * grid, ref_dense.data(), grid),
            test_util::default_tol<T>());
        if (n > 0) {
          const auto ref_sparse = test_util::ref_dense_to_sparse_r2c<T>(
              dx, dy, dz, idx, dense.data() + bs * grid, scaling);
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
  test_util::set_test_fft_backend(opts);

  // Empty R2C on device
  {
    spfft::PlanR2C<double> empty_r2c(2, 8, 8, 8, {}, opts);
    TestDeviceBuffer<double> d_out(empty_r2c.dense_buffer_size());
    d_out.fill_byte(0x55);
    empty_r2c.sparse_to_dense(nullptr, d_out.data());
    auto h_out = d_out.download();
    for (double v : h_out) {
      EXPECT_EQ(v, 0.0);
    }
    empty_r2c.dense_to_sparse(d_out.data(), nullptr, spfft::ScalingType::Full);
  }

  // No x = 0 sticks at all
  {
    std::vector<spfft::IntType> no_x0 = {1, 0, 0, 2, 1, 3, 2, 7, 5};
    std::vector<std::complex<double>> in = {{1.0, 0.5}, {-0.3, 0.7}, {0.2, -0.4}};
    spfft::PlanR2C<double> plan(1, 8, 8, 8, no_x0, opts);
    std::vector<double> space(plan.dense_buffer_size());
    plan.sparse_to_dense(in.data(), space.data());
    auto ref = test_util::ref_sparse_to_dense_r2c<double>(8, 8, 8, no_x0, in.data());
    EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
  }

  // Only (0, 0) stick
  {
    std::vector<spfft::IntType> only_00 = {0, 0, 0, 0, 0, 1, 0, 0, 3};
    std::vector<std::complex<double>> in = {{2.5, 0.0}, {0.4, -0.9}, {-0.2, 0.3}};
    spfft::PlanR2C<double> plan(1, 7, 8, 9, only_00, opts);
    std::vector<double> space(plan.dense_buffer_size());
    plan.sparse_to_dense(in.data(), space.data());
    auto ref = test_util::ref_sparse_to_dense_r2c<double>(7, 8, 9, only_00, in.data());
    EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
  }

  // x = 0 with y > 0 sticks and no (0, 0) stick
  {
    std::vector<spfft::IntType> x0_no_00 = {0, 1, 2, 0, 2, 5, 1, 3, 1};
    std::vector<std::complex<double>> in = {{0.5, 0.2}, {-0.4, 0.6}, {0.7, -0.1}};
    spfft::PlanR2C<double> plan(1, 6, 8, 8, x0_no_00, opts);
    std::vector<double> space(plan.dense_buffer_size());
    plan.sparse_to_dense(in.data(), space.data());
    auto ref = test_util::ref_sparse_to_dense_r2c<double>(6, 8, 8, x0_no_00, in.data());
    EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
  }

  // Only the Nyquist plane and the (0, ny/2) stick, with all conjugates omitted: halves of the
  // self-conjugate sticks (nx/2, 0), (nx/2, ny/2) and (0, ny/2), and a Nyquist column without
  // its conjugate column. The x columns in between hold no sticks.
  {
    std::vector<spfft::IntType> sc = {3, 0, 1, 3, 4, 2, 3, 2, 5, 0, 4, 3, 3, 4, 0};
    std::vector<std::complex<double>> in = {
        {0.5, 0.2}, {-0.4, 0.6}, {0.7, -0.1}, {0.3, 0.35}, {0.6, 0.0}};
    spfft::PlanR2C<double> plan(1, 6, 8, 8, sc, opts);
    std::vector<double> space(plan.dense_buffer_size());
    plan.sparse_to_dense(in.data(), space.data());
    auto ref = test_util::ref_sparse_to_dense_r2c<double>(6, 8, 8, sc, in.data());
    EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
    std::vector<std::complex<double>> back(plan.sparse_buffer_size());
    plan.dense_to_sparse(space.data(), back.data(), spfft::ScalingType::Full);
    EXPECT_LT(test_util::rel_l2_error_complex(back.data(), in.data(), in.size()), 1e-12);
  }

  // Pointer rebinding test: execute same plan on decoy device buffers, then real device buffers.
  {
    auto idx = test_util::make_c2c_sphere_indices(16, 16, 16, 0.5, true, true);
    spfft::PlanC2C<double> plan(1, 16, 16, 16, idx, spfft::ExponentSign::Positive, opts);

    std::vector<std::complex<double>> h_a(plan.sparse_buffer_size(), {1.0, -0.25});
    std::vector<std::complex<double>> h_b(plan.sparse_buffer_size(), {-2.0, 0.75});
    TestDeviceBuffer<std::complex<double>> d_in_a(plan.sparse_buffer_size());
    TestDeviceBuffer<std::complex<double>> d_in_b(plan.sparse_buffer_size());
    TestDeviceBuffer<std::complex<double>> d_out_a(plan.dense_buffer_size());
    TestDeviceBuffer<std::complex<double>> d_out_b(plan.dense_buffer_size());
    TestDeviceBuffer<std::complex<double>> d_back_a(plan.sparse_buffer_size());
    TestDeviceBuffer<std::complex<double>> d_back_b(plan.sparse_buffer_size());
    d_in_a.upload(h_a);
    d_in_b.upload(h_b);

    plan.sparse_to_dense(d_in_a.data(), d_out_a.data());
    plan.sparse_to_dense(d_in_b.data(), d_out_b.data());
    plan.dense_to_sparse(d_out_a.data(), d_back_a.data(), spfft::ScalingType::Full);
    plan.dense_to_sparse(d_out_b.data(), d_back_b.data(), spfft::ScalingType::Full);

    auto back_a = d_back_a.download();
    auto back_b = d_back_b.download();
    EXPECT_LT(test_util::rel_l2_error_complex(back_a.data(), h_a.data(), h_a.size()), 1e-12);
    EXPECT_LT(test_util::rel_l2_error_complex(back_b.data(), h_b.data(), h_b.size()), 1e-12);
  }
}

TEST(GpuEdgeAndOptions, OptionsQueriesDefaultStreamAndErrors) {
  spfft::Options opts;
  EXPECT_FALSE(spfft::gpu::device_id(opts).has_value());
  EXPECT_FALSE(spfft::gpu::stream(opts).has_value());
  EXPECT_FALSE(spfft::gpu::gpu_direct(opts).has_value());

  EXPECT_THROW(spfft::gpu::set_device_id(opts, -1), spfft::InputError);
  spfft::gpu::set_device_id(opts, 0);
  ASSERT_TRUE(spfft::gpu::device_id(opts).has_value());
  EXPECT_EQ(*spfft::gpu::device_id(opts), 0);
  spfft::gpu::clear_device_id(opts);
  EXPECT_FALSE(spfft::gpu::device_id(opts).has_value());

  // Explicit default stream 0 (nullptr)
  spfft::gpu::set_stream(opts, nullptr);
  ASSERT_TRUE(spfft::gpu::stream(opts).has_value());
  EXPECT_EQ(*spfft::gpu::stream(opts), nullptr);

  spfft::gpu::set_gpu_direct(opts, true);
  ASSERT_TRUE(spfft::gpu::gpu_direct(opts).has_value());
  EXPECT_TRUE(*spfft::gpu::gpu_direct(opts));
  spfft::gpu::clear_gpu_direct(opts);
  EXPECT_FALSE(spfft::gpu::gpu_direct(opts).has_value());

  // Plan with Auto resolves to GPU, explicit stream 0
  test_util::set_test_fft_backend(opts);
  std::vector<spfft::IntType> idx = {0, 0, 0, 1, 2, 3};
  spfft::PlanC2C<double> plan_default_stream(1, 8, 8, 8, idx, spfft::ExponentSign::Positive, opts);
  EXPECT_EQ(plan_default_stream.processing_unit(), spfft::ProcessingUnit::GPU);
  ASSERT_TRUE(spfft::gpu::device_id(plan_default_stream).has_value());
  EXPECT_EQ(*spfft::gpu::device_id(plan_default_stream), 0);
  ASSERT_TRUE(spfft::gpu::stream(plan_default_stream).has_value());
  EXPECT_EQ(*spfft::gpu::stream(plan_default_stream), nullptr);

  TestDeviceBuffer<std::complex<double>> d_in(2);
  TestDeviceBuffer<std::complex<double>> d_out(plan_default_stream.dense_buffer_size());
  TestDeviceBuffer<std::complex<double>> d_back(2);
  std::vector<std::complex<double>> h_in = {{1.5, -0.5}, {-0.25, 2.0}};
  d_in.upload(h_in);
  plan_default_stream.sparse_to_dense(d_in.data(), d_out.data());
  plan_default_stream.dense_to_sparse(d_out.data(), d_back.data(), spfft::ScalingType::Full);
  gpu_assert(TEST_GPU_PREFIX(StreamSynchronize)(nullptr), "StreamSync(0)");
  auto h_back = d_back.download();
  EXPECT_LT(test_util::rel_l2_error_complex(h_back.data(), h_in.data(), h_in.size()), 1e-12);

  // Host plan returns nullopt for GPU queries
  spfft::Options host_opts;
  host_opts.set_processing_unit(spfft::ProcessingUnit::Host);
  spfft::PlanC2C<float> host_c2c(1, 4, 4, 4, idx, spfft::ExponentSign::Positive, host_opts);
  spfft::PlanR2C<double> host_r2c(1, 4, 4, 4, idx, host_opts);
  EXPECT_FALSE(spfft::gpu::device_id(host_c2c).has_value());
  EXPECT_FALSE(spfft::gpu::stream(host_c2c).has_value());
  EXPECT_FALSE(spfft::gpu::device_id(host_r2c).has_value());
  EXPECT_FALSE(spfft::gpu::stream(host_r2c).has_value());

  // Invalid device ID throws GPUError
  spfft::Options bad_dev_opts;
  bad_dev_opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  test_util::set_test_fft_backend(bad_dev_opts);
  spfft::gpu::set_device_id(bad_dev_opts, 9999);
  EXPECT_THROW(
      (spfft::PlanC2C<double>(1, 4, 4, 4, idx, spfft::ExponentSign::Positive, bad_dev_opts)),
      spfft::GPUError);

  // Failing GPU allocator throws MemoryAllocError without leaking
  auto fail_alloc = std::make_shared<TrackingGpuAllocator>();
  spfft::Options fail_opts;
  fail_opts.set_processing_unit(spfft::ProcessingUnit::GPU).set_allocator(fail_alloc);
  test_util::set_test_fft_backend(fail_opts);
  {
    spfft::PlanR2C<double> fail_plan(1, 8, 8, 8, idx, fail_opts);
    TestDeviceBuffer<std::complex<double>> sp(fail_plan.sparse_buffer_size());
    TestDeviceBuffer<double> gr(fail_plan.dense_buffer_size());
    fail_alloc->set_fail(true);
    EXPECT_THROW(fail_plan.sparse_to_dense(sp.data(), gr.data()), spfft::MemoryAllocError);
    EXPECT_THROW(fail_plan.dense_to_sparse(gr.data(), sp.data()), spfft::MemoryAllocError);
    EXPECT_TRUE(fail_alloc->ok_invariants());
    fail_alloc->set_fail(false);
  }
  EXPECT_TRUE(fail_alloc->ok_no_leaks());
}

// The FFT backends of this build.
std::vector<spfft::gpu::FftBackend> available_fft_backends() {
  std::vector<spfft::gpu::FftBackend> backends = {spfft::gpu::FftBackend::VkFFT};
#ifdef SPFFT_CUDA
  backends.push_back(spfft::gpu::FftBackend::cuFFT);
#endif
  return backends;
}

// Input and output buffers that overlap partially (not only equal pointers) are rejected.
TEST(GpuEdgeAndOptions, OverlappingBuffersRejected) {
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  test_util::set_test_fft_backend(opts);
  auto idx = test_util::make_c2c_sphere_indices(8, 8, 8, 0.6, true, true);
  spfft::PlanC2C<double> plan(1, 8, 8, 8, idx, spfft::ExponentSign::Positive, opts);
  const std::size_t n = plan.sparse_buffer_size() + plan.dense_buffer_size();

  std::vector<std::complex<double>> h(n);
  EXPECT_THROW(plan.sparse_to_dense(h.data(), h.data() + 1), spfft::InputError);
  EXPECT_THROW(plan.dense_to_sparse(h.data() + 1, h.data(), spfft::ScalingType::None),
               spfft::InputError);
  TestDeviceBuffer<std::complex<double>> d(n);
  EXPECT_THROW(plan.sparse_to_dense(d.data() + plan.dense_buffer_size() - 1, d.data()),
               spfft::InputError);
  // Adjacent buffers are fine.
  EXPECT_NO_THROW(plan.sparse_to_dense(d.data(), d.data() + plan.sparse_buffer_size()));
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
  test_util::set_test_fft_backend(opts);
  auto idx = test_util::make_c2c_sphere_indices(8, 8, 8, 0.6, true, true);
  spfft::PlanC2C<double> plan(1, 8, 8, 8, idx, spfft::ExponentSign::Positive, opts);

  const std::size_t bytes = plan.dense_buffer_size() * sizeof(std::complex<double>);
  void* foreign = nullptr;
  ASSERT_EQ(TEST_GPU_PREFIX(SetDevice)(other), TEST_GPU_PREFIX(Success));
  ASSERT_EQ(TEST_GPU_PREFIX(Malloc)(&foreign, bytes), TEST_GPU_PREFIX(Success));
  ASSERT_EQ(TEST_GPU_PREFIX(SetDevice)(device), TEST_GPU_PREFIX(Success));
  void* managed = nullptr;
  ASSERT_EQ(TEST_GPU_PREFIX(MallocManaged)(&managed, bytes), TEST_GPU_PREFIX(Success));

  std::vector<std::complex<double>> h_sparse(plan.sparse_buffer_size(), {1.0, 0.5});
  TestDeviceBuffer<std::complex<double>> d_sparse(plan.sparse_buffer_size());
  d_sparse.upload(h_sparse);
  auto* foreign_space = static_cast<std::complex<double>*>(foreign);
  auto* managed_space = static_cast<std::complex<double>*>(managed);
  EXPECT_THROW(plan.sparse_to_dense(d_sparse.data(), foreign_space), spfft::InputError);
  EXPECT_THROW(plan.sparse_to_dense(h_sparse.data(), foreign_space), spfft::InputError);
  EXPECT_THROW(plan.dense_to_sparse(foreign_space, d_sparse.data(), spfft::ScalingType::None),
               spfft::InputError);
  EXPECT_NO_THROW(plan.sparse_to_dense(d_sparse.data(), managed_space));
  ASSERT_EQ(TEST_GPU_PREFIX(DeviceSynchronize)(), TEST_GPU_PREFIX(Success));
  auto ref = test_util::ref_sparse_to_dense_c2c<double>(8, 8, 8, idx, h_sparse.data());
  EXPECT_LT(test_util::rel_l2_error_complex(managed_space, ref.data(), ref.size()), 1e-12);

  EXPECT_EQ(TEST_GPU_PREFIX(Free)(managed), TEST_GPU_PREFIX(Success));
  EXPECT_EQ(TEST_GPU_PREFIX(Free)(foreign), TEST_GPU_PREFIX(Success));
}

TEST(GpuFftBackend, SelectionAndQueries) {
  using spfft::gpu::FftBackend;
  spfft::Options opts;
  EXPECT_EQ(spfft::gpu::fft_backend(opts), FftBackend::Auto);
  EXPECT_THROW(spfft::gpu::set_fft_backend(opts, static_cast<FftBackend>(7)), spfft::InputError);
  EXPECT_EQ(spfft::gpu::fft_backend(opts), FftBackend::Auto);
  opts.set_processing_unit(spfft::ProcessingUnit::GPU);

  const std::vector<spfft::IntType> idx = {0, 0, 0, 1, 2, 3};
  auto check = [&](FftBackend requested, FftBackend expected) {
    spfft::gpu::set_fft_backend(opts, requested);
    EXPECT_EQ(spfft::gpu::fft_backend(opts), requested);
    spfft::PlanC2C<float> c2c_f(1, 8, 8, 8, idx, spfft::ExponentSign::Positive, opts);
    spfft::PlanC2C<double> c2c_d(1, 8, 8, 8, idx, spfft::ExponentSign::Negative, opts);
    spfft::PlanR2C<float> r2c_f(1, 8, 8, 8, idx, opts);
    spfft::PlanR2C<double> r2c_d(1, 8, 8, 8, idx, opts);
    // Plans without sticks report the backend too.
    spfft::PlanC2C<double> empty(1, 8, 8, 8, {}, spfft::ExponentSign::Positive, opts);
    EXPECT_EQ(spfft::gpu::fft_backend(c2c_f), expected);
    EXPECT_EQ(spfft::gpu::fft_backend(c2c_d), expected);
    EXPECT_EQ(spfft::gpu::fft_backend(r2c_f), expected);
    EXPECT_EQ(spfft::gpu::fft_backend(r2c_d), expected);
    EXPECT_EQ(spfft::gpu::fft_backend(empty), expected);
  };
  // Auto is VkFFT in every build.
  check(FftBackend::Auto, FftBackend::VkFFT);
#ifndef SPFFT_CUDA
  spfft::gpu::set_fft_backend(opts, FftBackend::cuFFT);
  EXPECT_THROW((spfft::PlanC2C<double>(1, 8, 8, 8, idx, spfft::ExponentSign::Positive, opts)),
               spfft::NotImplementedError);
  EXPECT_THROW((spfft::PlanR2C<float>(1, 8, 8, 8, idx, opts)), spfft::NotImplementedError);
#endif
  for (FftBackend backend : available_fft_backends()) {
    check(backend, backend);
  }

  // Host plans have no FFT backend.
  opts.set_processing_unit(spfft::ProcessingUnit::Host);
  spfft::PlanC2C<double> host_c2c(1, 4, 4, 4, idx, spfft::ExponentSign::Positive, opts);
  spfft::PlanR2C<float> host_r2c(1, 4, 4, 4, idx, opts);
  EXPECT_FALSE(spfft::gpu::fft_backend(host_c2c).has_value());
  EXPECT_FALSE(spfft::gpu::fft_backend(host_r2c).has_value());
}

// All backends compute the same transforms, also for plans of the same problem used side by side.
TYPED_TEST(GpuTransformTest, BackendsAgree) {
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
  for (spfft::gpu::FftBackend backend : available_fft_backends()) {
    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::GPU);
    spfft::gpu::set_fft_backend(opts, backend);
    spfft::PlanC2C<T> c2c(1, dx, dy, dz, c2c_idx, spfft::ExponentSign::Positive, opts);
    spfft::PlanR2C<T> r2c(1, dx, dy, dz, r2c_idx, opts);
    Results& res = results.emplace_back();
    res.c2c_dense.resize(c2c.dense_buffer_size());
    res.c2c_sparse.resize(c2c.sparse_buffer_size());
    res.r2c_dense.resize(r2c.dense_buffer_size());
    res.r2c_sparse.resize(r2c.sparse_buffer_size());
    c2c.sparse_to_dense(c2c_vals.data(), res.c2c_dense.data());
    c2c.dense_to_sparse(res.c2c_dense.data(), res.c2c_sparse.data(), spfft::ScalingType::Full);
    r2c.sparse_to_dense(r2c_vals.data(), res.r2c_dense.data());
    r2c.dense_to_sparse(real_in.data(), res.r2c_sparse.data());
  }
  // Compare each backend with the first one.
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

TEST(GpuCApi, FftBackend) {
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_GPU), SPFFT_SUCCESS);

  SpfftGpuFftBackend backend = SPFFT_GPU_FFT_CUFFT;
  EXPECT_EQ(spfft_gpu_options_fft_backend(opts, &backend), SPFFT_SUCCESS);
  EXPECT_EQ(backend, SPFFT_GPU_FFT_AUTO);
  EXPECT_EQ(spfft_gpu_options_fft_backend(opts, nullptr), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_gpu_options_set_fft_backend(opts, static_cast<SpfftGpuFftBackend>(7)),
            SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_gpu_options_set_fft_backend(opts, SPFFT_GPU_FFT_VKFFT), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_fft_backend(opts, &backend), SPFFT_SUCCESS);
  EXPECT_EQ(backend, SPFFT_GPU_FFT_VKFFT);

  const int32_t indices[6] = {0, 0, 0, 1, 2, 1};
  SpfftPlanC2CDouble c2c_d = nullptr;
  SpfftPlanC2CFloat c2c_f = nullptr;
  SpfftPlanR2CDouble r2c_d = nullptr;
  SpfftPlanR2CFloat r2c_f = nullptr;
  ASSERT_EQ(
      spfft_plan_c2c_double_create(&c2c_d, 1, 8, 8, 8, 2, indices, SPFFT_EXPONENT_POSITIVE, opts),
      SPFFT_SUCCESS);
  ASSERT_EQ(
      spfft_plan_c2c_float_create(&c2c_f, 1, 8, 8, 8, 2, indices, SPFFT_EXPONENT_POSITIVE, opts),
      SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_r2c_double_create(&r2c_d, 1, 8, 8, 8, 2, indices, opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_r2c_float_create(&r2c_f, 1, 8, 8, 8, 2, indices, opts), SPFFT_SUCCESS);

  int has_val = -1;
  backend = SPFFT_GPU_FFT_AUTO;
  EXPECT_EQ(spfft_gpu_plan_c2c_double_fft_backend(c2c_d, &backend, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(backend, SPFFT_GPU_FFT_VKFFT);
  backend = SPFFT_GPU_FFT_AUTO;
  EXPECT_EQ(spfft_gpu_plan_c2c_float_fft_backend(c2c_f, &backend, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(backend, SPFFT_GPU_FFT_VKFFT);
  backend = SPFFT_GPU_FFT_AUTO;
  EXPECT_EQ(spfft_gpu_plan_r2c_double_fft_backend(r2c_d, &backend, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(backend, SPFFT_GPU_FFT_VKFFT);
  backend = SPFFT_GPU_FFT_AUTO;
  EXPECT_EQ(spfft_gpu_plan_r2c_float_fft_backend(r2c_f, &backend, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(backend, SPFFT_GPU_FFT_VKFFT);
  EXPECT_EQ(spfft_gpu_plan_c2c_double_fft_backend(c2c_d, nullptr, &has_val), SPFFT_INPUT_ERROR);
  EXPECT_EQ(spfft_plan_c2c_double_destroy(c2c_d), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_c2c_float_destroy(c2c_f), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_r2c_double_destroy(r2c_d), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_r2c_float_destroy(r2c_f), SPFFT_SUCCESS);

  // cuFFT: available only in CUDA builds.
  EXPECT_EQ(spfft_gpu_options_set_fft_backend(opts, SPFFT_GPU_FFT_CUFFT), SPFFT_SUCCESS);
#ifdef SPFFT_CUDA
  ASSERT_EQ(
      spfft_plan_c2c_double_create(&c2c_d, 1, 8, 8, 8, 2, indices, SPFFT_EXPONENT_POSITIVE, opts),
      SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_plan_c2c_double_fft_backend(c2c_d, &backend, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(backend, SPFFT_GPU_FFT_CUFFT);
  EXPECT_EQ(spfft_plan_c2c_double_destroy(c2c_d), SPFFT_SUCCESS);
#else
  EXPECT_EQ(
      spfft_plan_c2c_double_create(&c2c_d, 1, 8, 8, 8, 2, indices, SPFFT_EXPONENT_POSITIVE, opts),
      SPFFT_NOT_IMPLEMENTED_ERROR);
#endif

  // Host plans have no FFT backend.
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  ASSERT_EQ(
      spfft_plan_c2c_double_create(&c2c_d, 1, 4, 4, 4, 2, indices, SPFFT_EXPONENT_POSITIVE, opts),
      SPFFT_SUCCESS);
  backend = SPFFT_GPU_FFT_CUFFT;
  EXPECT_EQ(spfft_gpu_plan_c2c_double_fft_backend(c2c_d, &backend, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(backend, SPFFT_GPU_FFT_CUFFT);
  EXPECT_EQ(spfft_plan_c2c_double_destroy(c2c_d), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
}

TEST(GpuCApi, OptionsAndPlanQueries) {
  SpfftOptions opts = nullptr;
  ASSERT_EQ(spfft_options_create(&opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_GPU), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_gpu_options_set_fft_backend(
                opts, static_cast<SpfftGpuFftBackend>(test_util::test_fft_backend())),
            SPFFT_SUCCESS);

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
  SpfftPlanC2CDouble c2c_d = nullptr;
  SpfftPlanC2CFloat c2c_f = nullptr;
  SpfftPlanR2CDouble r2c_d = nullptr;
  SpfftPlanR2CFloat r2c_f = nullptr;

  ASSERT_EQ(
      spfft_plan_c2c_double_create(&c2c_d, 1, 8, 8, 8, 2, indices, SPFFT_EXPONENT_POSITIVE, opts),
      SPFFT_SUCCESS);
  ASSERT_EQ(
      spfft_plan_c2c_float_create(&c2c_f, 1, 8, 8, 8, 2, indices, SPFFT_EXPONENT_NEGATIVE, opts),
      SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_r2c_double_create(&r2c_d, 1, 8, 8, 8, 2, indices, opts), SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_r2c_float_create(&r2c_f, 1, 8, 8, 8, 2, indices, opts), SPFFT_SUCCESS);

  EXPECT_EQ(spfft_gpu_plan_c2c_double_device_id(c2c_d, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(dev, 0);
  EXPECT_EQ(spfft_gpu_plan_c2c_double_stream(c2c_d, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(q_stream, static_cast<void*>(user_stream.get()));

  EXPECT_EQ(spfft_gpu_plan_c2c_float_device_id(c2c_f, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_c2c_float_stream(c2c_f, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);

  EXPECT_EQ(spfft_gpu_plan_r2c_double_device_id(r2c_d, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_r2c_double_stream(r2c_d, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);

  EXPECT_EQ(spfft_gpu_plan_r2c_float_device_id(r2c_f, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);
  EXPECT_EQ(spfft_gpu_plan_r2c_float_stream(r2c_f, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 1);

  // Execute C API plan with GPU pointers
  TestDeviceBuffer<double> d_sparse_in(4);
  TestDeviceBuffer<double> d_space(2 * 8 * 8 * 8);
  TestDeviceBuffer<double> d_sparse_out(4);
  std::vector<double> h_in = {2.0, -1.0, 0.5, 0.25};
  // On the plan's stream: it is non-blocking, so it would not wait for the legacy default stream.
  d_sparse_in.upload(h_in, user_stream.get());
  ASSERT_EQ(spfft_plan_c2c_double_sparse_to_dense(c2c_d, d_sparse_in.data(), d_space.data(),
                                                  SPFFT_NO_SCALING),
            SPFFT_SUCCESS);
  ASSERT_EQ(spfft_plan_c2c_double_dense_to_sparse(c2c_d, d_space.data(), d_sparse_out.data(),
                                                  SPFFT_FULL_SCALING),
            SPFFT_SUCCESS);
  user_stream.sync();
  auto h_out = d_sparse_out.download();
  for (std::size_t i = 0; i < h_in.size(); ++i) {
    EXPECT_NEAR(h_in[i], h_out[i], 1e-12);
  }

  EXPECT_EQ(spfft_plan_c2c_double_destroy(c2c_d), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_c2c_float_destroy(c2c_f), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_r2c_double_destroy(r2c_d), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_plan_r2c_float_destroy(r2c_f), SPFFT_SUCCESS);

  // Clear stream & device_id
  EXPECT_EQ(spfft_gpu_options_clear_stream(opts), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_stream(opts, &q_stream, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(spfft_gpu_options_clear_device_id(opts), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_gpu_options_device_id(opts, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);

  // Host plan via C API returns has_value == 0
  ASSERT_EQ(spfft_options_set_processing_unit(opts, SPFFT_PU_HOST), SPFFT_SUCCESS);
  SpfftPlanC2CDouble host_plan = nullptr;
  ASSERT_EQ(spfft_plan_c2c_double_create(&host_plan, 1, 4, 4, 4, 2, indices,
                                         SPFFT_EXPONENT_POSITIVE, opts),
            SPFFT_SUCCESS);
  dev = 77;
  EXPECT_EQ(spfft_gpu_plan_c2c_double_device_id(host_plan, &dev, &has_val), SPFFT_SUCCESS);
  EXPECT_EQ(has_val, 0);
  EXPECT_EQ(dev, 77);
  EXPECT_EQ(spfft_plan_c2c_double_destroy(host_plan), SPFFT_SUCCESS);
  EXPECT_EQ(spfft_options_destroy(opts), SPFFT_SUCCESS);
}

// A plan used and destroyed on fresh threads, which have no current CUDA context yet: VkFFT
// launches and unloads its kernels with the CUDA driver API.
TEST(GpuThreadSafety, PlanUsedOnFreshThreads) {
  for (auto pu_dense : {false, true}) {
    auto idx = test_util::make_c2c_sphere_indices(16, 16, 16, 2.0, true, true);
    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::GPU);
    test_util::set_test_fft_backend(opts);
    auto plan = std::make_unique<spfft::PlanC2C<double>>(1, 16, 16, 16, idx,
                                                         spfft::ExponentSign::Positive, opts);
    std::vector<std::complex<double>> sparse(plan->sparse_buffer_size(), {1.0, -0.5});
    TestDeviceBuffer<std::complex<double>> d_sparse(plan->sparse_buffer_size());
    TestDeviceBuffer<std::complex<double>> d_space(plan->dense_buffer_size());
    d_sparse.upload(sparse);
    // Warm up the plan's scratch on this thread.
    plan->sparse_to_dense(d_sparse.data(), d_space.data());
    ASSERT_EQ(TEST_GPU_PREFIX(DeviceSynchronize)(), TEST_GPU_PREFIX(Success));

    std::string error;
    std::thread([&] {
      try {
        if (pu_dense) {
          plan->dense_to_sparse(d_space.data(), d_sparse.data(), spfft::ScalingType::Full);
        } else {
          plan->sparse_to_dense(d_sparse.data(), d_space.data());
        }
        if (TEST_GPU_PREFIX(DeviceSynchronize)() != TEST_GPU_PREFIX(Success)) {
          error = "synchronize failed";
        }
      } catch (const std::exception& e) {
        error = e.what();
      }
    }).join();
    EXPECT_EQ(error, "");
    EXPECT_LT(
        test_util::rel_l2_error_complex(d_sparse.download().data(), sparse.data(), sparse.size()),
        1e-11);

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
        test_util::set_test_fft_backend(opts);
        spfft::PlanC2C<double> plan(2, n, n + 1, n + 2, idx, spfft::ExponentSign::Positive, opts);
        std::vector<std::complex<double>> sparse(plan.sparse_buffer_size(), {1.0, -0.5});
        std::vector<std::complex<double>> space(plan.dense_buffer_size());
        plan.sparse_to_dense(sparse.data(), space.data());
        std::vector<std::complex<double>> out(plan.sparse_buffer_size());
        plan.dense_to_sparse(space.data(), out.data(), spfft::ScalingType::Full);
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
