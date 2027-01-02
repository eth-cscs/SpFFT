// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>
#include <spfft/spfft.hpp>

#include "spfft/gpu/fft_common.hpp"
#include "spfft/host/memory.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

template <typename Plan>
constexpr bool requires_local_options =
    std::is_constructible_v<Plan, int, int, int, std::span<const spfft::IntType>, spfft::Options> &&
    !std::is_constructible_v<Plan, int, int, int, std::span<const spfft::IntType>>;

static_assert(requires_local_options<spfft::Plan3DSparseC2C<float>>);
static_assert(requires_local_options<spfft::Plan3DSparseC2C<double>>);
static_assert(requires_local_options<spfft::Plan3DSparseR2C<float>>);
static_assert(requires_local_options<spfft::Plan3DSparseR2C<double>>);

// Custom tracking allocator to verify transient allocations, alignment, size > 0, and zero leaks.
class TrackingAllocator final : public spfft::Allocator {
public:
  explicit TrackingAllocator(int poison = 0xA5) : poison_(poison) {}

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
    if (memory_type != spfft::MemoryType::Host || gpu_stream != nullptr) {
      saw_unexpected_mem_type_ = true;
    }
    if (fail_next_) {
      return nullptr;
    }
    const std::size_t eff_align = std::max(alignment, alignof(void*));
    const std::size_t rounded = ((size + eff_align - 1) / eff_align) * eff_align;
    void* p = std::aligned_alloc(eff_align, rounded);
    if (!p) {
      return nullptr;
    }
    // Fill with non-zero poison bytes to verify SpFFT never relies on zero-initialized memory.
    std::memset(p, poison_, rounded);
    live_[p] = {size, alignment, memory_type, gpu_stream};
    return p;
  }

  void deallocate(void* ptr, std::size_t size, std::size_t alignment, spfft::MemoryType memory_type,
                  void* gpu_stream) noexcept override {
    if (!ptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++dealloc_calls_;
    auto it = live_.find(ptr);
    if (it == live_.end() || it->second.size != size || it->second.alignment != alignment ||
        it->second.mem != memory_type || it->second.stream != gpu_stream) {
      saw_mismatch_dealloc_ = true;
    } else {
      live_.erase(it);
    }
    std::free(ptr);
  }

  void set_fail(bool fail) {
    std::lock_guard<std::mutex> lock(mutex_);
    fail_next_ = fail;
  }

  std::size_t live_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return live_.size();
  }

  bool ok() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !saw_zero_size_ && !saw_bad_alignment_ && !saw_unexpected_mem_type_ &&
           !saw_mismatch_dealloc_ && live_.empty();
  }

private:
  struct Record {
    std::size_t size;
    std::size_t alignment;
    spfft::MemoryType mem;
    void* stream;
  };
  const int poison_;
  mutable std::mutex mutex_;
  std::unordered_map<void*, Record> live_;
  std::size_t alloc_calls_ = 0;
  std::size_t dealloc_calls_ = 0;
  bool fail_next_ = false;
  bool saw_zero_size_ = false;
  bool saw_bad_alignment_ = false;
  bool saw_unexpected_mem_type_ = false;
  bool saw_mismatch_dealloc_ = false;
};

// Host buffer whose payload is surrounded by sentinel elements: `offset` leading elements (which
// also shift the payload off its natural alignment) and kTrailing trailing elements. Detects writes
// outside the payload.
template <typename V>
class GuardedBuffer {
public:
  static constexpr std::size_t kTrailing = 7;

  GuardedBuffer(std::size_t size, std::size_t offset, V sentinel)
      : data_(offset + size + kTrailing, sentinel),
        offset_(offset),
        size_(size),
        sentinel_(sentinel) {}

  // Payload pointer, or nullptr for an empty payload.
  V* data() noexcept { return size_ > 0 ? data_.data() + offset_ : nullptr; }
  const V* data() const noexcept { return size_ > 0 ? data_.data() + offset_ : nullptr; }
  std::size_t size() const noexcept { return size_; }
  V& operator[](std::size_t i) noexcept { return data_[offset_ + i]; }

  void fill(V v) { std::fill_n(data_.begin() + offset_, size_, v); }
  std::vector<V> payload() const {
    return {data_.begin() + offset_, data_.begin() + offset_ + size_};
  }

  bool guards_intact() const {
    const auto is_sentinel = [&](const V& v) { return v == sentinel_; };
    return std::all_of(data_.begin(), data_.begin() + offset_, is_sentinel) &&
           std::all_of(data_.begin() + offset_ + size_, data_.end(), is_sentinel);
  }

private:
  std::vector<V> data_;
  std::size_t offset_;
  std::size_t size_;
  V sentinel_;
};

template <spfft::SupportedFloat T>
void verify_c2c_case(int batch_size, int dim_x, int dim_y, int dim_z,
                     const std::vector<spfft::IntType>& indices, int num_threads,
                     std::size_t ptr_offset = 0) {
  auto alloc = std::make_shared<TrackingAllocator>();
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host)
      .set_num_threads(num_threads)
      .set_allocator(alloc);

  spfft::Plan3DSparseC2C<T> plan(dim_x, dim_y, dim_z, indices, opts);

  const std::size_t num_elems = indices.size() / 3;
  const std::size_t grid_size = static_cast<std::size_t>(dim_x) * dim_y * dim_z;

  EXPECT_EQ(plan.dim_x(), dim_x);
  EXPECT_EQ(plan.dim_y(), dim_y);
  EXPECT_EQ(plan.dim_z(), dim_z);
  EXPECT_EQ(plan.dim_z_local(), dim_z);
  EXPECT_EQ(plan.local_z_offset(), 0);
  EXPECT_EQ(plan.num_local_elements(), static_cast<spfft::IntType>(num_elems));
  EXPECT_EQ(plan.num_global_elements(), static_cast<std::int64_t>(num_elems));
  EXPECT_EQ(plan.dense_buffer_size(batch_size), static_cast<std::size_t>(batch_size) * grid_size);
  EXPECT_EQ(plan.sparse_buffer_size(batch_size), static_cast<std::size_t>(batch_size) * num_elems);
  EXPECT_EQ(plan.processing_unit(), spfft::ProcessingUnit::Host);
  EXPECT_FALSE(plan.communicator().has_value());
#if defined(SPFFT_OMP) || defined(SPFFT_NATIVE_THREADS)
  EXPECT_EQ(plan.num_threads(), num_threads);
#else
  EXPECT_EQ(plan.num_threads(), 1);
#endif
  EXPECT_EQ(alloc->live_count(), 0u);

  std::mt19937 rng(static_cast<unsigned>(dim_x * 131 + dim_y * 17 + dim_z + batch_size));
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  const std::complex<T> sentinel{T{99}, T{-99}};

  // Backward tests (None and Full scaling, with optional unaligned pointer shift).
  GuardedBuffer<std::complex<T>> sparse_in(plan.sparse_buffer_size(batch_size), ptr_offset,
                                           sentinel);
  for (std::size_t i = 0; i < sparse_in.size(); ++i) {
    sparse_in[i] = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
  }
  const auto sparse_in_copy = sparse_in.payload();
  GuardedBuffer<std::complex<T>> space_out(plan.dense_buffer_size(batch_size), ptr_offset,
                                           sentinel);

  for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
    space_out.fill(std::complex<T>{T{42}, T{-42}});
    plan.backward(batch_size, sparse_in.data(), space_out.data(), scaling);
    EXPECT_EQ(alloc->live_count(), 0u);
    EXPECT_TRUE(space_out.guards_intact());
    EXPECT_TRUE(sparse_in.guards_intact());
    EXPECT_EQ(sparse_in.payload(), sparse_in_copy) << "backward modified its input";

    for (int b = 0; b < batch_size; ++b) {
      auto ref = test_util::ref_backward_c2c<T>(
          dim_x, dim_y, dim_z, indices,
          num_elems > 0 ? sparse_in.data() + static_cast<std::size_t>(b) * num_elems : nullptr,
          scaling);
      const double err = test_util::rel_l2_error_complex(
          space_out.data() + static_cast<std::size_t>(b) * grid_size, ref.data(), grid_size);
      EXPECT_LT(err, test_util::default_tol<T>());
    }
  }

  // Forward tests (None and Full scaling), reusing same plan on fresh buffers.
  GuardedBuffer<std::complex<T>> space_in(plan.dense_buffer_size(batch_size), ptr_offset, sentinel);
  for (std::size_t i = 0; i < space_in.size(); ++i) {
    space_in[i] = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
  }
  const auto space_in_copy = space_in.payload();
  GuardedBuffer<std::complex<T>> sparse_out(plan.sparse_buffer_size(batch_size), ptr_offset,
                                            sentinel);

  for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
    sparse_out.fill(std::complex<T>{T{-77}, T{77}});
    plan.forward(batch_size, space_in.data(), sparse_out.data(), scaling);
    EXPECT_EQ(alloc->live_count(), 0u);
    EXPECT_TRUE(sparse_out.guards_intact());
    EXPECT_TRUE(space_in.guards_intact());
    EXPECT_EQ(space_in.payload(), space_in_copy) << "forward modified its input";

    for (int b = 0; b < batch_size; ++b) {
      auto ref = test_util::ref_forward_c2c<T>(
          dim_x, dim_y, dim_z, indices, space_in.data() + static_cast<std::size_t>(b) * grid_size,
          scaling);
      if (num_elems > 0) {
        const double err = test_util::rel_l2_error_complex(
            sparse_out.data() + static_cast<std::size_t>(b) * num_elems, ref.data(), num_elems);
        EXPECT_LT(err, test_util::default_tol<T>());
      }
    }
  }

  EXPECT_TRUE(alloc->ok());
}

// Verify an R2C plan for the given indices and batch-major sparse values (whose
// backward result must be real).
template <spfft::SupportedFloat T>
void verify_r2c_problem(int batch_size, int dim_x, int dim_y, int dim_z,
                        const std::vector<spfft::IntType>& indices,
                        const std::vector<std::complex<T>>& values, int num_threads,
                        std::size_t ptr_offset = 0) {
  auto alloc = std::make_shared<TrackingAllocator>();
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host)
      .set_num_threads(num_threads)
      .set_allocator(alloc);

  spfft::Plan3DSparseR2C<T> plan(dim_x, dim_y, dim_z, indices, opts);

  const std::size_t num_elems = indices.size() / 3;
  const std::size_t grid_size = static_cast<std::size_t>(dim_x) * dim_y * dim_z;

  EXPECT_EQ(plan.num_local_elements(), static_cast<spfft::IntType>(num_elems));
  EXPECT_EQ(plan.num_global_elements(), static_cast<std::int64_t>(num_elems));
  EXPECT_EQ(plan.dense_buffer_size(batch_size), static_cast<std::size_t>(batch_size) * grid_size);
  EXPECT_EQ(plan.sparse_buffer_size(batch_size), static_cast<std::size_t>(batch_size) * num_elems);
  ASSERT_EQ(values.size(), plan.sparse_buffer_size(batch_size));

  const std::complex<T> complex_sentinel{T{99}, T{-99}};
  const T real_sentinel{-99};

  // Backward tests (None and Full scaling).
  GuardedBuffer<std::complex<T>> sparse_in(plan.sparse_buffer_size(batch_size), ptr_offset,
                                           complex_sentinel);
  for (std::size_t i = 0; i < sparse_in.size(); ++i) {
    sparse_in[i] = values[i];
  }
  GuardedBuffer<T> space_out(plan.dense_buffer_size(batch_size), ptr_offset, real_sentinel);
  for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
    space_out.fill(T{42});
    plan.backward(batch_size, sparse_in.data(), space_out.data(), scaling);
    EXPECT_EQ(alloc->live_count(), 0u);
    EXPECT_TRUE(space_out.guards_intact());
    EXPECT_TRUE(sparse_in.guards_intact());
    EXPECT_EQ(sparse_in.payload(), values) << "backward modified its input";

    for (int b = 0; b < batch_size; ++b) {
      auto ref = test_util::ref_backward_r2c<T>(
          dim_x, dim_y, dim_z, indices,
          num_elems > 0 ? sparse_in.data() + static_cast<std::size_t>(b) * num_elems : nullptr,
          scaling);
      const double err = test_util::rel_l2_error_real(
          space_out.data() + static_cast<std::size_t>(b) * grid_size, ref.data(), grid_size);
      EXPECT_LT(err, test_util::default_tol<T>());
    }
  }

  // Forward tests (None and Full scaling).
  std::mt19937 rng(static_cast<unsigned>(dim_x * 73 + dim_y * 29 + dim_z));
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  GuardedBuffer<T> space_in(plan.dense_buffer_size(batch_size), ptr_offset, real_sentinel);
  for (std::size_t i = 0; i < space_in.size(); ++i) {
    space_in[i] = static_cast<T>(dist(rng));
  }
  const auto space_in_copy = space_in.payload();
  GuardedBuffer<std::complex<T>> sparse_out(plan.sparse_buffer_size(batch_size), ptr_offset,
                                            complex_sentinel);

  for (auto scaling : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
    sparse_out.fill(std::complex<T>{T{-77}, T{77}});
    plan.forward(batch_size, space_in.data(), sparse_out.data(), scaling);
    EXPECT_EQ(alloc->live_count(), 0u);
    EXPECT_TRUE(sparse_out.guards_intact());
    EXPECT_TRUE(space_in.guards_intact());
    EXPECT_EQ(space_in.payload(), space_in_copy) << "forward modified its input";

    for (int b = 0; b < batch_size; ++b) {
      auto ref = test_util::ref_forward_r2c<T>(
          dim_x, dim_y, dim_z, indices, space_in.data() + static_cast<std::size_t>(b) * grid_size,
          scaling);
      if (num_elems > 0) {
        const double err = test_util::rel_l2_error_complex(
            sparse_out.data() + static_cast<std::size_t>(b) * num_elems, ref.data(), num_elems);
        EXPECT_LT(err, test_util::default_tol<T>());
      }
    }
  }

  EXPECT_TRUE(alloc->ok());
}

template <spfft::SupportedFloat T>
void verify_r2c_case(int batch_size, int dim_x, int dim_y, int dim_z, double radius,
                     bool centered_yz, bool omit_conj, bool neg_half, bool shuffle, int num_threads,
                     std::size_t ptr_offset = 0) {
  std::vector<spfft::IntType> indices;
  std::vector<std::complex<T>> values;
  for (int b = 0; b < batch_size; ++b) {
    auto [idx_b, vals_b] = test_util::make_r2c_sphere_problem<T>(
        dim_x, dim_y, dim_z, radius, centered_yz, omit_conj, neg_half, shuffle,
        static_cast<unsigned>(1000 + b * 37 + dim_x));
    if (b == 0) {
      indices = std::move(idx_b);
    }
    values.insert(values.end(), vals_b.begin(), vals_b.end());
  }
  verify_r2c_problem<T>(batch_size, dim_x, dim_y, dim_z, indices, values, num_threads, ptr_offset);
}

template <typename T>
class LocalTransformTest : public ::testing::Test {};

using FloatTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(LocalTransformTest, FloatTypes);

TEST(GpuIndexing, DistributedStrideOffsets) {
  using spfft::detail::gpu_fft::y_step_offset;
  // The final stride row spans the signed 32-bit boundary for these two map sizes.
  EXPECT_EQ(y_step_offset(32768, 32767, 32766, 32767), 2147450879LL);
  EXPECT_EQ(y_step_offset(32768, 32768, 32767, 0), 2147483648LL);
  EXPECT_EQ(y_step_offset(1, 1500000000, 1499999999, 0), 3000000000LL);
}

TYPED_TEST(LocalTransformTest, ForwardMaskedStickTails) {
  using T = TypeParam;
  using C = std::complex<T>;
  // Four additions of the float pattern 0x7f7f7f7f overflow. Use a longer z transform
  // for double, whose corresponding bit pattern has a smaller relative magnitude.
  constexpr int nz = std::is_same_v<T, float> ? 4 : 1024;
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host)
      .set_num_threads(1)
      .set_allocator(std::make_shared<TrackingAllocator>(0x7f));
  for (int sticks = 1; sticks <= 9; ++sticks) {
    std::vector<spfft::IntType> indices;
    for (int x = 0; x < sticks; ++x) {
      indices.insert(indices.end(), {x, 0, 0});
    }
    spfft::Plan3DSparseC2C<T> plan(16, 1, nz, indices, opts);
    std::vector<C> in(plan.dense_buffer_size(1), C{1, 0}), out(plan.sparse_buffer_size(1));
    std::feclearexcept(FE_ALL_EXCEPT);
    plan.forward(1, in.data(), out.data());
    const int flags = std::fetestexcept(FE_INVALID | FE_OVERFLOW);
    EXPECT_EQ(flags, 0) << "sticks = " << sticks;
    EXPECT_EQ(out.front(), C(16 * nz, 0));
    for (int k = 1; k < sticks; ++k) EXPECT_EQ(out[k], C{});
  }
}

TYPED_TEST(LocalTransformTest, BackwardMultiplyForward) {
  using T = TypeParam;
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(3);
  const std::vector<spfft::IntType> idx{0, 0, 0, 1, 1, 1, 3, 0, 1, 1, 1, 2};
  for (int x : {9, 12}) {
    spfft::Plan3DSparseC2C<T> complex_plan(x, 5, 7, idx, opts);
    spfft::Plan3DSparseR2C<T> real_plan(x, 5, 7, idx, opts);
    for (auto scale : {spfft::ScalingType::None, spfft::ScalingType::Full}) {
      EXPECT_LT(test_util::product_error<T>(complex_plan, 2, scale), test_util::default_tol<T>());
      EXPECT_LT(test_util::product_error<T>(real_plan, 2, scale), test_util::default_tol<T>());
    }
  }
  spfft::Plan3DSparseR2C<T> empty(2, 2, 2, {}, opts);
  T field[8]{};
  empty.backward_multiply_forward(1, nullptr, field, nullptr);
  spfft::Plan3DSparseC2C<T> plan(2, 2, 2, std::vector<spfft::IntType>{0, 0, 0}, opts);
  std::complex<T> in{}, out{};
  EXPECT_THROW(plan.backward_multiply_forward(1, &in, nullptr, &out), spfft::InputError);
  EXPECT_THROW(plan.backward_multiply_forward(1, &in, field, &in), spfft::InputError);
  EXPECT_THROW(
      plan.backward_multiply_forward(1, &in, field, reinterpret_cast<std::complex<T>*>(field)),
      spfft::InputError);
  EXPECT_THROW(
      plan.backward_multiply_forward(1, &in, field, &out, static_cast<spfft::ScalingType>(9)),
      spfft::InputError);
}

// One plan executed with varying batch sizes, compared to its transforms one at a time. The thin
// grid runs whole batches in parallel for the larger batch sizes only, with a larger workspace.
TYPED_TEST(LocalTransformTest, VaryingBatchSize) {
  using T = TypeParam;
  for (const bool default_allocator : {true, false}) {
    auto alloc = std::make_shared<TrackingAllocator>();
    spfft::Options opts;
    opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(8);
    if (!default_allocator) opts.set_allocator(alloc);
    for (int dim_z : {3, 18}) {
      const auto indices = test_util::make_c2c_sphere_indices(12, 10, dim_z, 0.7, true, true);
      spfft::Plan3DSparseC2C<T> c2c(12, 10, dim_z, indices, opts);
      EXPECT_EQ(test_util::varying_batch_size_error<T>(c2c, 16), 0.0);
      const std::vector<spfft::IntType> r2c_indices{0, 0, 0, 1, 2, 1, 1, 2, 2, 3, -1, 1, 5, 4, 0};
      spfft::Plan3DSparseR2C<T> r2c(12, 10, dim_z, r2c_indices, opts);
      EXPECT_EQ(test_util::varying_batch_size_error<T>(r2c, 16), 0.0);
    }
    EXPECT_TRUE(alloc->ok());
  }
}

TYPED_TEST(LocalTransformTest, C2CSmallAndUnitDimensions) {
  verify_c2c_case<TypeParam>(1, 1, 1, 1, {0, 0, 0}, 1);
  verify_c2c_case<TypeParam>(2, 1, 5, 7,
                             test_util::make_c2c_sphere_indices(1, 5, 7, 1.0, false, false), 2);
  verify_c2c_case<TypeParam>(2, 6, 1, 5,
                             test_util::make_c2c_sphere_indices(6, 1, 5, 1.0, true, true), 2);
  verify_c2c_case<TypeParam>(2, 5, 6, 1,
                             test_util::make_c2c_sphere_indices(5, 6, 1, 1.0, true, false), 2);
}

TYPED_TEST(LocalTransformTest, C2CEmpty) {
  verify_c2c_case<TypeParam>(1, 8, 8, 8, {}, 1);
  verify_c2c_case<TypeParam>(3, 8, 8, 8, {}, 4);
}

TYPED_TEST(LocalTransformTest, C2CSpheresAndUnalignedBuffers) {
  verify_c2c_case<TypeParam>(1, 16, 16, 16,
                             test_util::make_c2c_sphere_indices(16, 16, 16, 0.5, true, true), 1);
  verify_c2c_case<TypeParam>(
      1, 16, 16, 16, test_util::make_c2c_sphere_indices(16, 16, 16, 0.5, false, true), 4, 1);
  verify_c2c_case<TypeParam>(3, 17, 19, 23,
                             test_util::make_c2c_sphere_indices(17, 19, 23, 0.6, true, true), 4, 1);
  verify_c2c_case<TypeParam>(
      3, 17, 19, 23, test_util::make_c2c_sphere_indices(17, 19, 23, 0.6, false, false), 3, 3);
  verify_c2c_case<TypeParam>(2, 24, 30, 18,
                             test_util::make_c2c_sphere_indices(24, 30, 18, 1.5, true, false), 4);
  verify_c2c_case<TypeParam>(1, 32, 32, 32,
                             test_util::make_c2c_sphere_indices(32, 32, 32, 0.5, true, true), 8);
  verify_c2c_case<TypeParam>(2, 45, 36, 48,
                             test_util::make_c2c_sphere_indices(45, 36, 48, 0.4, true, true), 4);
  verify_c2c_case<TypeParam>(1, 64, 64, 64,
                             test_util::make_c2c_sphere_indices(64, 64, 64, 0.5, true, true), 4);
}

TYPED_TEST(LocalTransformTest, C2CBluesteinAndLargeRadices) {
  // Pure Bluestein (primes > 19) on all three axes.
  verify_c2c_case<TypeParam>(
      2, 23, 29, 31, test_util::make_c2c_sphere_indices(23, 29, 31, 0.35, true, true), 4, 1);
  // Split Bluestein (smooth factor * prime > 19) on all three axes (even and odd dim_x).
  verify_c2c_case<TypeParam>(
      2, 46, 69, 58, test_util::make_c2c_sphere_indices(46, 69, 58, 0.25, true, true), 4, 1);
  verify_c2c_case<TypeParam>(
      2, 69, 46, 37, test_util::make_c2c_sphere_indices(69, 46, 37, 0.25, false, true), 3, 3);
  // Multi-stage Stockham with large prime butterflies (11, 13, 17, 19).
  verify_c2c_case<TypeParam>(
      2, 22, 26, 34, test_util::make_c2c_sphere_indices(22, 26, 34, 0.35, true, true), 4, 1);
  verify_c2c_case<TypeParam>(
      2, 38, 33, 39, test_util::make_c2c_sphere_indices(38, 33, 39, 0.3, false, true), 4, 2);
}

TYPED_TEST(LocalTransformTest, C2CMixedCenteredAndStandardAxes) {
  std::vector<spfft::IntType> mixed = {0, -2, 5, 1, 2, 0, 3, -1, 6};
  verify_c2c_case<TypeParam>(2, 8, 8, 8, mixed, 2);
}

TYPED_TEST(LocalTransformTest, R2CSmallAndUnitDimensions) {
  verify_r2c_case<TypeParam>(1, 1, 1, 1, 1.5, false, true, false, false, 1);
  verify_r2c_case<TypeParam>(2, 2, 2, 2, 1.5, true, true, false, false, 2);
  verify_r2c_case<TypeParam>(2, 6, 1, 5, 1.5, true, true, false, true, 2);
  verify_r2c_case<TypeParam>(2, 5, 6, 1, 1.5, false, true, false, true, 2);
}

TYPED_TEST(LocalTransformTest, R2CSpheresAndSymmetryModes) {
  verify_r2c_case<TypeParam>(1, 16, 16, 16, 0.5, true, true, false, true, 1);
  verify_r2c_case<TypeParam>(1, 16, 16, 16, 0.5, true, true, true, true,
                             4);  // negative conjugate half
  verify_r2c_case<TypeParam>(1, 16, 16, 16, 0.5, true, false, false, true,
                             4);  // redundant conjugates
  verify_r2c_case<TypeParam>(2, 16, 18, 20, 1.5, false, true, false, false, 4, 1);  // Nyquist
  verify_r2c_case<TypeParam>(2, 16, 18, 20, 1.5, true, true, false, true, 4, 3);
  verify_r2c_case<TypeParam>(3, 17, 19, 23, 0.6, true, true, false, true, 4, 1);  // all odd
  verify_r2c_case<TypeParam>(3, 17, 19, 23, 0.6, false, false, false, true, 3, 1);
  verify_r2c_case<TypeParam>(1, 32, 32, 32, 0.5, true, true, false, true, 8);
  verify_r2c_case<TypeParam>(2, 45, 36, 48, 0.4, true, true, false, true, 4);
  verify_r2c_case<TypeParam>(1, 64, 64, 64, 0.5, true, true, false, true, 4);
}

TYPED_TEST(LocalTransformTest, R2CBluesteinAndLargeRadices) {
  // Pure Bluestein (primes > 19) on all three axes.
  verify_r2c_case<TypeParam>(2, 23, 29, 31, 0.35, true, true, false, true, 4, 1);
  // Split Bluestein (smooth factor * prime > 19) on all three axes (even and odd dim_x).
  verify_r2c_case<TypeParam>(2, 46, 69, 58, 0.25, true, true, false, true, 4, 1);
  verify_r2c_case<TypeParam>(2, 69, 46, 37, 0.25, false, true, true, true, 3, 3);
  // Multi-stage Stockham with large prime butterflies (11, 13, 17, 19).
  verify_r2c_case<TypeParam>(2, 22, 26, 34, 0.35, true, true, false, true, 4, 1);
  verify_r2c_case<TypeParam>(2, 38, 33, 39, 0.3, false, false, false, true, 4, 2);
}

// Exercises the large-buffer host paths: work-plane prefetching (>= 512 KiB), streaming stores to
// sticks_t / sparse output (>= 16 MiB), and streaming stores to the dense grid (>= 64 MiB) with
// unaligned buffers so peel loops and stream fences are covered.
TYPED_TEST(LocalTransformTest, LargeStreamingAndPrefetchPaths) {
  using T = TypeParam;
  using C = std::complex<T>;
  const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;
  const auto rel_l2 = [](const C* actual, const C* ref, std::size_t n) {
    double err2 = 0.0;
    double ref2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double dr = static_cast<double>(actual[i].real()) - static_cast<double>(ref[i].real());
      const double di = static_cast<double>(actual[i].imag()) - static_cast<double>(ref[i].imag());
      err2 += dr * dr + di * di;
      const double rr = static_cast<double>(ref[i].real());
      const double ri = static_cast<double>(ref[i].imag());
      ref2 += rr * rr + ri * ri;
    }
    return std::sqrt(err2 / ref2);
  };
  auto alloc = std::make_shared<TrackingAllocator>();
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(4).set_allocator(alloc);

  // C2C: 256 x 256 x 64, dense = 64 MiB, work >= 512 KiB, sticks_t >= 16 MiB, sparse >= 16 MiB.
  {
    constexpr spfft::IntType dx = 256, dy = 256, dz = 64;
    constexpr spfft::IntType batch = std::is_same_v<T, double> ? 1 : 2;
    constexpr spfft::IntType num_y = std::is_same_v<T, double> ? 64 : 128;
    std::vector<spfft::IntType> idx;
    idx.reserve(static_cast<std::size_t>(dx) * num_y * dz * 3);
    for (spfft::IntType y = 0; y < num_y; ++y) {
      for (spfft::IntType x = 0; x < dx; ++x) {
        for (spfft::IntType z = 0; z < dz; ++z) {
          idx.insert(idx.end(), {x, y, z});
        }
      }
    }
    spfft::Plan3DSparseC2C<T> plan(dx, dy, dz, idx, opts);
    const C sentinel{T{99}, T{-99}};
    GuardedBuffer<C> sparse_in(plan.sparse_buffer_size(batch), 1, sentinel);
    GuardedBuffer<C> space(plan.dense_buffer_size(batch), 1, sentinel);
    GuardedBuffer<C> sparse_out(plan.sparse_buffer_size(batch), 1, sentinel);
    for (std::size_t i = 0; i < sparse_in.size(); ++i) {
      const auto k = static_cast<double>((i * 1315423911ULL) & 0xFFU) / 256.0 - 0.5;
      const auto m = static_cast<double>(((i + 17) * 2654435761ULL) & 0xFFU) / 256.0 - 0.5;
      sparse_in[i] = {static_cast<T>(k), static_cast<T>(m)};
    }
    plan.backward(batch, sparse_in.data(), space.data());
    EXPECT_TRUE(space.guards_intact());
    EXPECT_TRUE(sparse_in.guards_intact());

    // Parseval's identity validates the entire 64 MiB dense buffer.
    const std::size_t grid_n = static_cast<std::size_t>(dx) * dy * dz;
    const std::size_t sparse_n = static_cast<std::size_t>(plan.num_local_elements());
    for (spfft::IntType b = 0; b < batch; ++b) {
      double freq_e = 0.0;
      const C* f = sparse_in.data() + static_cast<std::size_t>(b) * sparse_n;
      for (std::size_t i = 0; i < sparse_n; ++i) {
        const double re = f[i].real(), im = f[i].imag();
        freq_e += re * re + im * im;
      }
      double space_e = 0.0;
      const C* s = space.data() + static_cast<std::size_t>(b) * grid_n;
      for (std::size_t i = 0; i < grid_n; ++i) {
        const double re = s[i].real(), im = s[i].imag();
        space_e += re * re + im * im;
      }
      const double expected_e = static_cast<double>(grid_n) * freq_e;
      EXPECT_LT(std::abs(space_e - expected_e) / expected_e, tol);
    }

    plan.forward(batch, space.data(), sparse_out.data(), spfft::ScalingType::Full);
    EXPECT_TRUE(sparse_out.guards_intact());
    EXPECT_LT(rel_l2(sparse_out.data(), sparse_in.data(), sparse_in.size()), tol);
  }

  // R2C (even and odd dim_x): dense >= 64 MiB, work >= 512 KiB; even dim_x also triggers
  // sticks_t >= 16 MiB and sparse >= 16 MiB.
  for (const spfft::IntType dx : {spfft::IntType{256}, spfft::IntType{273}}) {
    constexpr spfft::IntType dy = 512, dz = 32;
    constexpr spfft::IntType batch = std::is_same_v<T, double> ? 2 : 4;
    const spfft::IntType max_x = (dx == 256) ? 127 : 32;
    const spfft::IntType num_y = (dx == 256) ? (std::is_same_v<T, double> ? 260 : 512) : 64;
    std::vector<spfft::IntType> idx;
    idx.reserve(static_cast<std::size_t>(max_x) * num_y * dz * 3);
    for (spfft::IntType y = 0; y < num_y; ++y) {
      for (spfft::IntType x = 1; x <= max_x; ++x) {
        for (spfft::IntType z = 0; z < dz; ++z) {
          idx.insert(idx.end(), {x, y, z});
        }
      }
    }
    spfft::Plan3DSparseR2C<T> plan(dx, dy, dz, idx, opts);
    const C complex_sentinel{T{99}, T{-99}};
    const T real_sentinel{-99};
    GuardedBuffer<C> sparse_in(plan.sparse_buffer_size(batch), 1, complex_sentinel);
    GuardedBuffer<T> space(plan.dense_buffer_size(batch), 1, real_sentinel);
    GuardedBuffer<C> sparse_out(plan.sparse_buffer_size(batch), 1, complex_sentinel);
    for (std::size_t i = 0; i < sparse_in.size(); ++i) {
      const auto k = static_cast<double>((i * 1315423911ULL) & 0xFFU) / 256.0 - 0.5;
      const auto m = static_cast<double>(((i + 23) * 2654435761ULL) & 0xFFU) / 256.0 - 0.5;
      sparse_in[i] = {static_cast<T>(k), static_cast<T>(m)};
    }
    plan.backward(batch, sparse_in.data(), space.data());
    EXPECT_TRUE(space.guards_intact());
    EXPECT_TRUE(sparse_in.guards_intact());

    // Every stored frequency has 1 <= x < dx/2, so each contributes with its omitted conjugate.
    const std::size_t grid_n = static_cast<std::size_t>(dx) * dy * dz;
    const std::size_t sparse_n = static_cast<std::size_t>(plan.num_local_elements());
    for (spfft::IntType b = 0; b < batch; ++b) {
      double freq_e = 0.0;
      const C* f = sparse_in.data() + static_cast<std::size_t>(b) * sparse_n;
      for (std::size_t i = 0; i < sparse_n; ++i) {
        const double re = f[i].real(), im = f[i].imag();
        freq_e += re * re + im * im;
      }
      double space_e = 0.0;
      const T* s = space.data() + static_cast<std::size_t>(b) * grid_n;
      for (std::size_t i = 0; i < grid_n; ++i) {
        const double v = s[i];
        space_e += v * v;
      }
      const double expected_e = 2.0 * static_cast<double>(grid_n) * freq_e;
      EXPECT_LT(std::abs(space_e - expected_e) / expected_e, tol) << "dx = " << dx;
    }

    plan.forward(batch, space.data(), sparse_out.data(), spfft::ScalingType::Full);
    EXPECT_TRUE(sparse_out.guards_intact());
    EXPECT_LT(rel_l2(sparse_out.data(), sparse_in.data(), sparse_in.size()), tol) << "dx = " << dx;
  }

  EXPECT_TRUE(alloc->ok());
}

// Random index sets (not spheres) cover irregular x-columns and zero gaps between sticks, single
// and full grids, and independent centered / standard indexing per axis.
TYPED_TEST(LocalTransformTest, C2CRandomSparsePatterns) {
  std::mt19937 rng(2024);
  std::uniform_int_distribution<int> dim(1, 14);
  std::uniform_int_distribution<int> batch(1, 3);
  std::uniform_int_distribution<int> threads(1, 6);
  std::uniform_int_distribution<int> offset(0, 2);
  std::bernoulli_distribution coin(0.5);
  constexpr std::array<double, 4> kDensities = {0.05, 0.3, 0.7, 1.0};
  for (int c = 0; c < 24; ++c) {
    const int dx = dim(rng), dy = dim(rng), dz = dim(rng);
    const int b = batch(rng), t = threads(rng);
    const auto off = static_cast<std::size_t>(offset(rng));
    const double density = kDensities[static_cast<std::size_t>(c) % kDensities.size()];
    const std::array<bool, 3> centered = {coin(rng), coin(rng), coin(rng)};
    const auto idx = test_util::make_random_c2c_indices(dx, dy, dz, density, centered,
                                                        static_cast<unsigned>(rng()));
    SCOPED_TRACE(::testing::Message() << "case " << c << ": dims " << dx << "x" << dy << "x" << dz
                                      << ", batch " << b << ", threads " << t << ", density "
                                      << density << ", " << idx.size() / 3 << " elements");
    verify_c2c_case<TypeParam>(b, dx, dy, dz, idx, t, off);
  }
}

// Random half-grid index sets, with conjugates on x = 0 and, for even dim_x, the Nyquist plane
// omitted at random.
TYPED_TEST(LocalTransformTest, R2CRandomSparsePatterns) {
  std::mt19937 rng(4048);
  std::uniform_int_distribution<int> dim(1, 14);
  std::uniform_int_distribution<int> batch(1, 3);
  std::uniform_int_distribution<int> threads(1, 6);
  std::uniform_int_distribution<int> offset(0, 2);
  std::bernoulli_distribution coin(0.5);
  constexpr std::array<double, 4> kDensities = {0.05, 0.3, 0.7, 1.0};
  for (int c = 0; c < 24; ++c) {
    const int dx = dim(rng), dy = dim(rng), dz = dim(rng);
    const int b = batch(rng), t = threads(rng);
    const auto off = static_cast<std::size_t>(offset(rng));
    const double density = kDensities[static_cast<std::size_t>(c) % kDensities.size()];
    const auto problem = test_util::make_random_r2c_problem<TypeParam>(
        dx, dy, dz, b, density, coin(rng), coin(rng), static_cast<unsigned>(rng()));
    SCOPED_TRACE(::testing::Message()
                 << "case " << c << ": dims " << dx << "x" << dy << "x" << dz << ", batch " << b
                 << ", threads " << t << ", density " << density << ", "
                 << problem.indices.size() / 3 << " elements");
    verify_r2c_problem<TypeParam>(b, dx, dy, dz, problem.indices, problem.values, t, off);
  }
}

// Checks single frequencies against closed-form plane waves, independently of the reference FFT
// in test_util (and so of its sign and scaling conventions).
TYPED_TEST(LocalTransformTest, C2CAnalyticPlaneWaves) {
  using T = TypeParam;
  constexpr int nx = 6, ny = 5, nz = 4;
  constexpr double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
  // Centered x and y, standard z.
  const std::vector<spfft::IntType> idx = {0, 0, 0, -2, 1, 3, 3, -2, 1, 1, 2, 2};
  const std::size_t num_elems = idx.size() / 3;
  const std::complex<double> v{0.5, -0.25};

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host);
  spfft::Plan3DSparseC2C<T> plan(nx, ny, nz, idx, opts);

  for (std::size_t e = 0; e < num_elems; ++e) {
    SCOPED_TRACE(::testing::Message() << "element " << e);
    std::vector<std::complex<T>> sparse(num_elems);
    sparse[e] = {static_cast<T>(v.real()), static_cast<T>(v.imag())};
    std::vector<std::complex<T>> space(plan.dense_buffer_size(1));
    plan.backward(1, sparse.data(), space.data());

    double max_err = 0.0;
    for (int z = 0; z < nz; ++z) {
      for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
          const double phase = 2.0 * std::numbers::pi *
                               (static_cast<double>(idx[3 * e] * x) / nx +
                                static_cast<double>(idx[3 * e + 1] * y) / ny +
                                static_cast<double>(idx[3 * e + 2] * z) / nz);
          const std::complex<double> expected = v * std::polar(1.0, phase);
          const auto& got = space[(static_cast<std::size_t>(z) * ny + y) * nx + x];
          max_err = std::max(max_err, std::abs(std::complex<double>(got) - expected));
        }
      }
    }
    EXPECT_LT(max_err, tol);

    // The plane wave transforms back to v at its own frequency and zero elsewhere.
    std::vector<std::complex<T>> back(num_elems);
    plan.forward(1, space.data(), back.data(), spfft::ScalingType::Full);
    for (std::size_t i = 0; i < num_elems; ++i) {
      const std::complex<double> expected = (i == e) ? v : std::complex<double>{};
      EXPECT_LT(std::abs(std::complex<double>(back[i]) - expected), tol) << "at element " << i;
    }
  }
}

// Checks R2C single frequencies against closed-form cosines, including frequencies whose
// conjugates must be reconstructed on x = 0 and on the Nyquist plane, including along z on the
// self-conjugate sticks, and self-conjugate frequencies.
TYPED_TEST(LocalTransformTest, R2CAnalyticCosines) {
  using T = TypeParam;
  constexpr int nx = 6, ny = 6, nz = 4;
  constexpr double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
  struct Freq {
    spfft::IntType x, y, z;
    std::complex<double> v;
    bool self_conjugate;  // value must be real; contributes once instead of with its conjugate
  };
  const std::vector<Freq> freqs = {
      {0, 0, 0, {1.5, 0.0}, true},      // constant
      {2, 1, -1, {0.5, -0.25}, false},  // regular half-grid frequency
      {0, 2, 1, {-0.3, 0.7}, false},    // x = 0, conjugate column (0, -2) omitted
      {0, 0, 1, {0.4, 0.2}, false},     // (0, 0) stick, conjugate z = -1 omitted
      {3, 0, 0, {0.8, 0.0}, true},      // Nyquist x, self-conjugate
      {3, 0, 2, {-0.6, 0.0}, true},     // Nyquist x and z, self-conjugate
      {0, 3, 1, {-0.25, 0.55}, false},  // (0, ny/2) stick, conjugate z = -1 omitted
      {3, 1, -1, {0.3, -0.45}, false},  // Nyquist x, conjugate column (3, -1) omitted
      {3, 0, 1, {0.65, 0.1}, false},    // (nx/2, 0) stick, conjugate z = -1 omitted
      {3, 3, -1, {0.35, 0.15}, false},  // (nx/2, ny/2) stick, conjugate z = 1 omitted
  };
  std::vector<spfft::IntType> idx;
  for (const auto& f : freqs) {
    idx.insert(idx.end(), {f.x, f.y, f.z});
  }

  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host);
  spfft::Plan3DSparseR2C<T> plan(nx, ny, nz, idx, opts);

  for (std::size_t e = 0; e < freqs.size(); ++e) {
    SCOPED_TRACE(::testing::Message() << "frequency " << e);
    const Freq& f = freqs[e];
    std::vector<std::complex<T>> sparse(freqs.size());
    sparse[e] = {static_cast<T>(f.v.real()), static_cast<T>(f.v.imag())};
    std::vector<T> space(plan.dense_buffer_size(1));
    plan.backward(1, sparse.data(), space.data());

    double max_err = 0.0;
    for (int z = 0; z < nz; ++z) {
      for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
          const double phase =
              2.0 * std::numbers::pi *
              (static_cast<double>(f.x * x) / nx + static_cast<double>(f.y * y) / ny +
               static_cast<double>(f.z * z) / nz);
          const std::complex<double> wave = f.v * std::polar(1.0, phase);
          const double expected = f.self_conjugate ? wave.real() : 2.0 * wave.real();
          const T got = space[(static_cast<std::size_t>(z) * ny + y) * nx + x];
          max_err = std::max(max_err, std::abs(static_cast<double>(got) - expected));
        }
      }
    }
    EXPECT_LT(max_err, tol);

    std::vector<std::complex<T>> back(freqs.size());
    plan.forward(1, space.data(), back.data(), spfft::ScalingType::Full);
    for (std::size_t i = 0; i < freqs.size(); ++i) {
      const std::complex<double> expected = (i == e) ? f.v : std::complex<double>{};
      EXPECT_LT(std::abs(std::complex<double>(back[i]) - expected), tol) << "at element " << i;
    }
  }
}

// One plan executed repeatedly with buffers of changing alignment must keep producing correct
// results.
TYPED_TEST(LocalTransformTest, PlanReuseWithChangingAlignment) {
  using T = TypeParam;
  constexpr int nx = 11, ny = 12, nz = 9, batch = 2;
  constexpr std::array<std::pair<std::size_t, std::size_t>, 7> kOffsets = {
      {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 3}, {3, 2}, {0, 0}}};
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(3);
  std::mt19937 rng(77);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  const std::size_t grid_size = static_cast<std::size_t>(nx) * ny * nz;

  // C2C
  {
    const auto idx = test_util::make_c2c_sphere_indices(nx, ny, nz, 0.8, true, true);
    const std::size_t n = idx.size() / 3;
    spfft::Plan3DSparseC2C<T> plan(nx, ny, nz, idx, opts);
    std::vector<std::complex<T>> sparse(plan.sparse_buffer_size(batch));
    for (auto& v : sparse) v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};
    std::vector<std::complex<T>> space(plan.dense_buffer_size(batch));
    for (auto& v : space) v = {static_cast<T>(dist(rng)), static_cast<T>(dist(rng))};

    for (const auto& [in_off, out_off] : kOffsets) {
      SCOPED_TRACE(::testing::Message() << "C2C offsets " << in_off << ", " << out_off);
      const std::complex<T> sentinel{T{5}, T{5}};
      GuardedBuffer<std::complex<T>> s_in(sparse.size(), in_off, sentinel);
      std::copy(sparse.begin(), sparse.end(), s_in.data());
      GuardedBuffer<std::complex<T>> d_out(space.size(), out_off, sentinel);
      plan.backward(batch, s_in.data(), d_out.data());
      EXPECT_TRUE(d_out.guards_intact());

      GuardedBuffer<std::complex<T>> d_in(space.size(), in_off, sentinel);
      std::copy(space.begin(), space.end(), d_in.data());
      GuardedBuffer<std::complex<T>> s_out(sparse.size(), out_off, sentinel);
      plan.forward(batch, d_in.data(), s_out.data());
      EXPECT_TRUE(s_out.guards_intact());

      for (int b = 0; b < batch; ++b) {
        const auto bs = static_cast<std::size_t>(b);
        const auto ref_dense = test_util::ref_backward_c2c<T>(
            nx, ny, nz, idx, sparse.data() + bs * n, spfft::ScalingType::None);
        EXPECT_LT(test_util::rel_l2_error_complex(d_out.data() + bs * grid_size, ref_dense.data(),
                                                  grid_size),
                  test_util::default_tol<T>());
        const auto ref_sparse = test_util::ref_forward_c2c<T>(
            nx, ny, nz, idx, space.data() + bs * grid_size, spfft::ScalingType::None);
        EXPECT_LT(test_util::rel_l2_error_complex(s_out.data() + bs * n, ref_sparse.data(), n),
                  test_util::default_tol<T>());
      }
    }
  }

  // R2C
  {
    const auto problem =
        test_util::make_random_r2c_problem<T>(nx, ny, nz, batch, 0.4, true, false, 99);
    const auto& idx = problem.indices;
    const std::size_t n = idx.size() / 3;
    spfft::Plan3DSparseR2C<T> plan(nx, ny, nz, idx, opts);
    std::vector<T> space(plan.dense_buffer_size(batch));
    for (auto& v : space) v = static_cast<T>(dist(rng));

    for (const auto& [in_off, out_off] : kOffsets) {
      SCOPED_TRACE(::testing::Message() << "R2C offsets " << in_off << ", " << out_off);
      GuardedBuffer<std::complex<T>> s_in(problem.values.size(), in_off, {T{5}, T{5}});
      std::copy(problem.values.begin(), problem.values.end(), s_in.data());
      GuardedBuffer<T> d_out(space.size(), out_off, T{5});
      plan.backward(batch, s_in.data(), d_out.data());
      EXPECT_TRUE(d_out.guards_intact());

      GuardedBuffer<T> d_in(space.size(), in_off, T{5});
      std::copy(space.begin(), space.end(), d_in.data());
      GuardedBuffer<std::complex<T>> s_out(problem.values.size(), out_off, {T{5}, T{5}});
      plan.forward(batch, d_in.data(), s_out.data());
      EXPECT_TRUE(s_out.guards_intact());

      for (int b = 0; b < batch; ++b) {
        const auto bs = static_cast<std::size_t>(b);
        const auto ref_dense =
            test_util::ref_backward_r2c<T>(nx, ny, nz, idx, problem.values.data() + bs * n);
        EXPECT_LT(test_util::rel_l2_error_real(d_out.data() + bs * grid_size, ref_dense.data(),
                                               grid_size),
                  test_util::default_tol<T>());
        const auto ref_sparse = test_util::ref_forward_r2c<T>(
            nx, ny, nz, idx, space.data() + bs * grid_size, spfft::ScalingType::None);
        EXPECT_LT(test_util::rel_l2_error_complex(s_out.data() + bs * n, ref_sparse.data(), n),
                  test_util::default_tol<T>());
      }
    }
  }
}

// The processing units of this build.
std::vector<spfft::ProcessingUnit> processing_units() {
#ifdef SPFFT_GPU
  return {spfft::ProcessingUnit::Host, spfft::ProcessingUnit::GPU};
#else
  return {spfft::ProcessingUnit::Host};
#endif
}

TEST(LocalR2CEdgeCases, EmptyAndSpecialX0Patterns) {
  // Explicit processing units: the default (Auto) would only cover the GPU in GPU builds.
  for (const spfft::ProcessingUnit unit : processing_units()) {
    SCOPED_TRACE(unit == spfft::ProcessingUnit::Host ? "Host" : "GPU");
    spfft::Options opts;
    opts.set_processing_unit(unit);
    // Empty indices
    {
      spfft::Plan3DSparseR2C<double> empty_r2c(8, 8, 8, {}, opts);
      std::vector<double> out(empty_r2c.dense_buffer_size(2), 123.0);
      empty_r2c.backward(2, nullptr, out.data());
      for (double v : out) {
        EXPECT_EQ(v, 0.0);
      }
      empty_r2c.forward(2, out.data(), nullptr, spfft::ScalingType::Full);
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

    // Only (0, 0) stick on x = 0
    {
      std::vector<spfft::IntType> only_00 = {0, 0, 0, 0, 0, 1, 0, 0, 3};
      std::vector<std::complex<double>> in = {{2.5, 0.0}, {0.4, -0.9}, {-0.2, 0.3}};
      spfft::Plan3DSparseR2C<double> plan(7, 8, 9, only_00, opts);
      std::vector<double> space(plan.dense_buffer_size(1));
      plan.backward(1, in.data(), space.data());
      auto ref = test_util::ref_backward_r2c<double>(7, 8, 9, only_00, in.data());
      EXPECT_LT(test_util::rel_l2_error_real(space.data(), ref.data(), space.size()), 1e-12);
    }

    // x = 0 has y > 0 sticks without (0, 0) stick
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
  }
}

TEST(OptionsAndErrors, VersionOptionsAndValidation) {
  const auto v = spfft::version();
  EXPECT_EQ(v.major, SPFFT_VERSION_MAJOR);
  EXPECT_EQ(v.minor, SPFFT_VERSION_MINOR);
  EXPECT_EQ(v.patch, SPFFT_VERSION_PATCH);
#ifdef SPFFT_GPU
  EXPECT_TRUE(spfft::has_gpu());
#else
  EXPECT_FALSE(spfft::has_gpu());
#endif

  spfft::Options opts;
  EXPECT_EQ(opts.processing_unit(), spfft::ProcessingUnit::Auto);
  EXPECT_FALSE(opts.num_threads().has_value());
  EXPECT_EQ(opts.allocator(), nullptr);

  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(4);
  EXPECT_EQ(opts.processing_unit(), spfft::ProcessingUnit::Host);
  ASSERT_TRUE(opts.num_threads().has_value());
  EXPECT_EQ(opts.num_threads().value(), 4);

  spfft::Options copy_opts(opts);
  EXPECT_EQ(copy_opts.num_threads().value(), 4);
  copy_opts.clear_num_threads();
  EXPECT_FALSE(copy_opts.num_threads().has_value());
  EXPECT_EQ(opts.num_threads().value(), 4);

  spfft::Options moved_opts(std::move(opts));
  EXPECT_EQ(moved_opts.num_threads().value(), 4);

  EXPECT_THROW(copy_opts.set_num_threads(0), spfft::InputError);
  EXPECT_THROW(copy_opts.set_num_threads(-2), spfft::InputError);
  EXPECT_THROW(copy_opts.set_processing_unit(static_cast<spfft::ProcessingUnit>(99)),
               spfft::InputError);

  std::vector<spfft::IntType> valid_idx = {0, 0, 0};
#ifndef SPFFT_GPU
  spfft::Options gpu_opts;
  gpu_opts.set_processing_unit(spfft::ProcessingUnit::GPU);
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, 4, 4, valid_idx, gpu_opts)),
               spfft::NotImplementedError);
  EXPECT_THROW((spfft::Plan3DSparseR2C<float>(4, 4, 4, valid_idx, gpu_opts)),
               spfft::NotImplementedError);
#endif

  const spfft::Options defaults;
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(0, 4, 4, valid_idx, defaults)), spfft::InputError);
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, -1, 4, valid_idx, defaults)), spfft::InputError);
  EXPECT_THROW((spfft::Plan3DSparseR2C<double>(4, 4, 0, valid_idx, defaults)), spfft::InputError);

  std::vector<spfft::IntType> bad_len = {0, 0};
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, 4, 4, bad_len, defaults)), spfft::InputError);

  std::vector<spfft::IntType> oob_std = {4, 0, 0};
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, 4, 4, oob_std, defaults)), spfft::InputError);
  std::vector<spfft::IntType> oob_centered = {-2, 0, 0};
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, 4, 4, oob_centered, defaults)),
               spfft::InputError);
  std::vector<spfft::IntType> mixed_same_axis = {-1, 0, 0, 3, 0, 0};
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, 4, 4, mixed_same_axis, defaults)),
               spfft::InputError);

  std::vector<spfft::IntType> r2c_neg_x = {-1, 0, 0};
  EXPECT_THROW((spfft::Plan3DSparseR2C<double>(4, 4, 4, r2c_neg_x, defaults)), spfft::InputError);
  std::vector<spfft::IntType> r2c_hi_x = {3, 0, 0};
  EXPECT_THROW((spfft::Plan3DSparseR2C<double>(4, 4, 4, r2c_hi_x, defaults)), spfft::InputError);

  std::vector<spfft::IntType> dup_idx = {0, 1, 2, 1, 0, 0, 0, 1, 2};
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(4, 4, 4, dup_idx, defaults)), spfft::InputError);
  EXPECT_THROW((spfft::Plan3DSparseR2C<float>(4, 4, 4, dup_idx, defaults)), spfft::InputError);

  spfft::Plan3DSparseC2C<double> plan(4, 4, 4, valid_idx, defaults);
  std::vector<std::complex<double>> buf(plan.dense_buffer_size(1));
  std::vector<std::complex<double>> sbuf(plan.sparse_buffer_size(1));
  EXPECT_THROW(plan.forward(1, nullptr, sbuf.data()), spfft::InputError);
  EXPECT_THROW(plan.forward(1, buf.data(), nullptr), spfft::InputError);
  EXPECT_THROW(plan.forward(1, buf.data(), buf.data()), spfft::InputError);
  EXPECT_THROW(plan.forward(1, buf.data(), sbuf.data(), static_cast<spfft::ScalingType>(5)),
               spfft::InputError);
  EXPECT_THROW(plan.backward(1, nullptr, buf.data()), spfft::InputError);
  EXPECT_THROW(plan.backward(1, sbuf.data(), nullptr), spfft::InputError);
  EXPECT_THROW(plan.backward(1, buf.data(), buf.data()), spfft::InputError);
  EXPECT_THROW(plan.backward(1, sbuf.data(), buf.data(), static_cast<spfft::ScalingType>(5)),
               spfft::InputError);

  // Invalid batch sizes, also where the buffer sizes are valid for one transform
  for (spfft::IntType batch_size : {0, -1}) {
    const double field[64]{};
    EXPECT_THROW(plan.backward(batch_size, sbuf.data(), buf.data()), spfft::InputError);
    EXPECT_THROW(plan.forward(batch_size, buf.data(), sbuf.data()), spfft::InputError);
    EXPECT_THROW(plan.backward_multiply_forward(batch_size, sbuf.data(), field, buf.data()),
                 spfft::InputError);
    EXPECT_THROW(static_cast<void>(plan.dense_buffer_size(batch_size)), spfft::InputError);
    EXPECT_THROW(static_cast<void>(plan.sparse_buffer_size(batch_size)), spfft::InputError);
  }

  // Failing allocator throws MemoryAllocError without leaking
  auto fail_alloc = std::make_shared<TrackingAllocator>();
  spfft::Options fail_opts;
  fail_opts.set_processing_unit(spfft::ProcessingUnit::Host).set_allocator(fail_alloc);
  spfft::Plan3DSparseC2C<double> fail_plan(8, 8, 8, valid_idx, fail_opts);
  std::vector<std::complex<double>> f_space(fail_plan.dense_buffer_size(1));
  std::vector<std::complex<double>> f_sparse(fail_plan.sparse_buffer_size(1));
  fail_alloc->set_fail(true);
  EXPECT_THROW(fail_plan.backward(1, f_sparse.data(), f_space.data()), spfft::MemoryAllocError);
  EXPECT_THROW(fail_plan.forward(1, f_space.data(), f_sparse.data()), spfft::MemoryAllocError);
  EXPECT_TRUE(fail_alloc->ok());

  // Move construction and assignment
  spfft::Plan3DSparseC2C<double> moved_plan(std::move(plan));
  moved_plan.backward(1, sbuf.data(), buf.data());
  spfft::Plan3DSparseC2C<double> moved_plan2(2, 2, 2, valid_idx, defaults);
  moved_plan2 = std::move(moved_plan);
  EXPECT_EQ(moved_plan2.dim_x(), 4);
  moved_plan2.forward(1, buf.data(), sbuf.data());
}

TEST(OptionsAndErrors, IndexRangeBoundaries) {
  const spfft::Options opts;
  // Centered ranges are [floor(n / 2) - n + 1, floor(n / 2)]: [-1, 2] for n = 4, [-2, 2] for
  // n = 5. Standard ranges are [0, n - 1].
  verify_c2c_case<double>(1, 4, 5, 3, {-1, -2, 0, 2, 2, 2, 0, 0, 1}, 2);
  verify_c2c_case<double>(1, 4, 5, 3, {3, 4, 2, 0, 0, 0}, 1);
  EXPECT_THROW(
      (spfft::Plan3DSparseC2C<double>(4, 5, 3, std::vector<spfft::IntType>{0, -3, 0}, opts)),
      spfft::InputError);
  EXPECT_THROW(
      (spfft::Plan3DSparseC2C<double>(4, 5, 3, std::vector<spfft::IntType>{0, 5, 0}, opts)),
      spfft::InputError);
  EXPECT_THROW(
      (spfft::Plan3DSparseC2C<double>(4, 5, 3, std::vector<spfft::IntType>{0, 0, -2}, opts)),
      spfft::InputError);
  EXPECT_THROW(
      (spfft::Plan3DSparseC2C<double>(4, 5, 3, std::vector<spfft::IntType>{0, 0, 3}, opts)),
      spfft::InputError);

  // R2C x range is [0, dim_x / 2] for odd and even dim_x.
  verify_r2c_problem<double>(1, 5, 4, 3, {2, -1, 1, 0, 0, 0}, {{0.5, 0.25}, {1.0, 0.0}}, 1);
  EXPECT_THROW(
      (spfft::Plan3DSparseR2C<double>(5, 4, 3, std::vector<spfft::IntType>{3, 0, 0}, opts)),
      spfft::InputError);
  EXPECT_THROW(
      (spfft::Plan3DSparseR2C<double>(4, 4, 3, std::vector<spfft::IntType>{0, -2, 0}, opts)),
      spfft::InputError);
}

TEST(OptionsAndErrors, BufferSizeOverflowIsInputError) {
  const spfft::Options opts;
  spfft::Options host_opts;
  host_opts.set_processing_unit(spfft::ProcessingUnit::Host);
  constexpr spfft::IntType kLarge = 1 << 30;
  const std::vector<spfft::IntType> none;
  // dim_x * dim_y * dim_z overflows std::size_t.
  EXPECT_THROW((spfft::Plan3DSparseC2C<double>(kLarge, kLarge, kLarge, none, opts)),
               spfft::InputError);
  EXPECT_THROW((spfft::Plan3DSparseR2C<float>(kLarge, kLarge, kLarge, none, opts)),
               spfft::InputError);
  // Only the multiplication by the batch size overflows: 2^34 * 2^30 elements in the first case,
  // and 2^34 * 2^27 elements of 8 bytes in the others.
  const spfft::Plan3DSparseC2C<float> const_plan(1 << 12, 1 << 11, 1 << 11, none, host_opts);
  EXPECT_THROW(static_cast<void>(const_plan.dense_buffer_size(1 << 30)), spfft::InputError);
  EXPECT_EQ(const_plan.dense_buffer_size(1 << 27), std::size_t{1} << 61);
  spfft::Plan3DSparseC2C<float> plan(1 << 12, 1 << 11, 1 << 11, none, host_opts);
  std::complex<float> value;
  EXPECT_THROW(plan.backward(1 << 27, nullptr, &value), spfft::InputError);
  EXPECT_THROW(plan.forward(1 << 27, &value, nullptr), spfft::InputError);
}

// An allocator returning memory without the requested alignment is reported as MemoryAllocError.
TEST(OptionsAndErrors, MisalignedAllocatorIsMemoryAllocError) {
  class MisalignedAllocator final : public spfft::Allocator {
  public:
    void* allocate(std::size_t size, std::size_t /*alignment*/, spfft::MemoryType /*type*/,
                   void* /*stream*/) override {
      auto* p = static_cast<char*>(std::malloc(size + 1));
      return p ? p + 1 : nullptr;
    }
    void deallocate(void* ptr, std::size_t /*size*/, std::size_t /*alignment*/,
                    spfft::MemoryType /*type*/, void* /*stream*/) noexcept override {
      std::free(static_cast<char*>(ptr) - 1);
    }
  };
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host);
  opts.set_allocator(std::make_shared<MisalignedAllocator>());
  auto idx = test_util::make_c2c_sphere_indices(8, 8, 8, 0.6, true, true);
  EXPECT_THROW(
      {
        spfft::Plan3DSparseC2C<double> plan(8, 8, 8, idx, opts);
        std::vector<std::complex<double>> sparse(plan.sparse_buffer_size(1));
        std::vector<std::complex<double>> dense(plan.dense_buffer_size(1));
        plan.backward(1, sparse.data(), dense.data());
      },
      spfft::MemoryAllocError);
}

TEST(OptionsAndErrors, OptionsCopyMoveAssignmentAndAllocatorReset) {
  auto alloc = std::make_shared<TrackingAllocator>();
  spfft::Options a;
  a.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(3).set_allocator(alloc);

  spfft::Options b;
  b = a;
  EXPECT_EQ(b.processing_unit(), spfft::ProcessingUnit::Host);
  EXPECT_EQ(b.num_threads(), std::optional<spfft::IntType>(3));
  EXPECT_EQ(b.allocator(), alloc);

  // Copies are independent.
  b.set_num_threads(5).set_allocator(nullptr);
  EXPECT_EQ(a.num_threads(), std::optional<spfft::IntType>(3));
  EXPECT_EQ(a.allocator(), alloc);
  EXPECT_EQ(b.allocator(), nullptr);

  spfft::Options c;
  c = std::move(a);
  EXPECT_EQ(c.num_threads(), std::optional<spfft::IntType>(3));
  EXPECT_EQ(c.allocator(), alloc);

  // Self-assignment keeps the values.
  spfft::Options& c_ref = c;
  c = c_ref;
  EXPECT_EQ(c.num_threads(), std::optional<spfft::IntType>(3));
  EXPECT_EQ(c.allocator(), alloc);

  // A failed setter leaves the previous value in place.
  EXPECT_THROW(c.set_num_threads(0), spfft::InputError);
  EXPECT_EQ(c.num_threads(), std::optional<spfft::IntType>(3));
}

// The GPU options and plan queries exist in every build and are ignored by host plans.
TEST(OptionsAndErrors, GpuOptionsWithHostPlans) {
  static_assert(spfft::StreamHandle<void*>);
  static_assert(!spfft::StreamHandle<void**>);
  static_assert(!spfft::StreamHandle<const void*>);
  static_assert(!spfft::StreamHandle<int*>);

  spfft::Options opts;
  EXPECT_FALSE(opts.gpu_device_id().has_value());
  EXPECT_FALSE(opts.gpu_stream().has_value());
  EXPECT_FALSE(opts.gpu_direct().has_value());
  EXPECT_THROW(opts.set_gpu_device_id(-1), spfft::InputError);
  EXPECT_FALSE(opts.gpu_device_id().has_value());

  // Not a valid stream, but only host plans are created with it.
  int dummy = 0;
  void* const stream = &dummy;
  opts.set_processing_unit(spfft::ProcessingUnit::Host)
      .set_gpu_device_id(3)
      .set_gpu_stream(stream)
      .set_gpu_direct(false);
  const spfft::Options copy = opts;
  EXPECT_EQ(copy.gpu_device_id(), std::optional<spfft::IntType>(3));
  EXPECT_EQ(copy.gpu_stream(), std::optional<void*>(stream));
  EXPECT_EQ(copy.gpu_direct(), std::optional<bool>(false));

  const std::vector<spfft::IntType> idx = {0, 0, 0, 1, 1, 1};
  const auto expect_host_plan = [](const auto& plan) {
    EXPECT_EQ(plan.processing_unit(), spfft::ProcessingUnit::Host);
    EXPECT_FALSE(plan.gpu_device_id().has_value());
    EXPECT_FALSE(plan.gpu_stream().has_value());
    EXPECT_FALSE(plan.gpu_direct().has_value());
  };
  expect_host_plan(spfft::Plan3DSparseC2C<float>(4, 4, 4, idx, opts));
  expect_host_plan(spfft::Plan3DSparseC2C<double>(4, 4, 4, idx, opts));
  expect_host_plan(spfft::Plan3DSparseR2C<float>(4, 4, 4, idx, opts));
  expect_host_plan(spfft::Plan3DSparseR2C<double>(4, 4, 4, idx, opts));

  // The default stream is a set value, distinct from no stream.
  opts.set_gpu_stream(nullptr);
  EXPECT_EQ(opts.gpu_stream(), std::optional<void*>(nullptr));
  opts.clear_gpu_device_id().clear_gpu_stream().clear_gpu_direct();
  EXPECT_FALSE(opts.gpu_device_id().has_value());
  EXPECT_FALSE(opts.gpu_stream().has_value());
  EXPECT_FALSE(opts.gpu_direct().has_value());
}

TEST(OptionsAndErrors, PlanKeepsAllocatorAlive) {
  std::weak_ptr<TrackingAllocator> weak;
  {
    std::unique_ptr<spfft::Plan3DSparseR2C<double>> plan;
    {
      auto alloc = std::make_shared<TrackingAllocator>();
      weak = alloc;
      spfft::Options opts;
      opts.set_processing_unit(spfft::ProcessingUnit::Host).set_allocator(alloc);
      plan = std::make_unique<spfft::Plan3DSparseR2C<double>>(
          8, 8, 8, std::vector<spfft::IntType>{0, 0, 0, 1, 2, 3}, opts);
    }
    // Options and the caller's reference are gone; the plan must still own the allocator.
    ASSERT_FALSE(weak.expired());
    std::vector<std::complex<double>> sparse = {{1.0, 0.0}, {0.5, -0.5}};
    std::vector<double> space(plan->dense_buffer_size(1));
    plan->backward(1, sparse.data(), space.data());
    plan->forward(1, space.data(), sparse.data());
    auto alloc = weak.lock();
    ASSERT_NE(alloc, nullptr);
    EXPECT_TRUE(alloc->ok());
  }
  EXPECT_TRUE(weak.expired());
}

TEST(OptionsAndErrors, ExceptionHierarchyAndErrorCodes) {
  const spfft::Options opts;
  const auto check = [](const spfft::GenericError& e, SpfftError code) {
    EXPECT_EQ(e.error_code(), code);
    EXPECT_GT(std::strlen(e.what()), 0u);
  };
  check(spfft::GenericError(), SPFFT_GENERIC_ERROR);
  check(spfft::InputError(), SPFFT_INPUT_ERROR);
  check(spfft::InternalError(), SPFFT_INTERNAL_ERROR);
  check(spfft::MemoryAllocError(), SPFFT_MEMORY_ALLOC_ERROR);
  check(spfft::NotImplementedError(), SPFFT_NOT_IMPLEMENTED_ERROR);
  check(spfft::MPIError(), SPFFT_MPI_ERROR);
  check(spfft::GPUError(), SPFFT_GPU_ERROR);
  check(spfft::GPUFFTError(), SPFFT_GPU_FFT_ERROR);
  EXPECT_STREQ(spfft::InputError("custom").what(), "custom");

  // Thrown errors can be caught as their base classes, with the error code of the most derived
  // class.
  try {
    spfft::Plan3DSparseC2C<double>(0, 4, 4, std::vector<spfft::IntType>{}, opts);
    ADD_FAILURE() << "expected an exception";
  } catch (const spfft::GenericError& e) {
    EXPECT_EQ(e.error_code(), SPFFT_INPUT_ERROR);
  }
  try {
    throw spfft::GPUFFTError();
  } catch (const spfft::GPUError& e) {
    EXPECT_EQ(e.error_code(), SPFFT_GPU_FFT_ERROR);
  }
}

TEST(OptionsAndErrors, DefaultOptionsSelectWorkingBackend) {
  const spfft::Options opts;
  const std::vector<spfft::IntType> idx =
      test_util::make_c2c_sphere_indices(8, 9, 10, 0.7, true, true);
  spfft::Plan3DSparseC2C<double> plan(8, 9, 10, idx, opts);
#ifndef SPFFT_GPU
  EXPECT_EQ(plan.processing_unit(), spfft::ProcessingUnit::Host);
#endif
  EXPECT_GE(plan.num_threads(), 1);
  std::vector<std::complex<double>> sparse(plan.sparse_buffer_size(1), {0.25, -1.0});
  std::vector<std::complex<double>> space(plan.dense_buffer_size(1));
  plan.backward(1, sparse.data(), space.data());
  const auto ref = test_util::ref_backward_c2c<double>(8, 9, 10, idx, sparse.data());
  EXPECT_LT(test_util::rel_l2_error_complex(space.data(), ref.data(), space.size()), 1e-12);
}

TEST(ThreadSafety, ConcurrentPlansSharingAllocator) {
  constexpr int kWorkers = 4;
  auto alloc = std::make_shared<TrackingAllocator>();
  // Generated up front so each worker thread only benchmarks concurrent SpFFT plan creation and
  // execution.
  std::vector<test_util::R2CProblem<double>> problems;
  for (int w = 0; w < kWorkers; ++w) {
    const int n = 10 + w;
    problems.push_back(test_util::make_random_r2c_problem<double>(n, n + 1, n + 2, 2, 0.5, true,
                                                                  true, static_cast<unsigned>(w)));
  }
  std::atomic<int> errors{0};
  std::vector<std::thread> threads;
  for (int w = 0; w < kWorkers; ++w) {
    threads.emplace_back([&, w] {
      try {
        spfft::Options opts;
        opts.set_processing_unit(spfft::ProcessingUnit::Host)
            .set_num_threads(2)
            .set_allocator(alloc);
        const int n = 10 + w;
        const auto& problem = problems[static_cast<std::size_t>(w)];
        spfft::Plan3DSparseR2C<double> plan(n, n + 1, n + 2, problem.indices, opts);
        std::vector<double> space(plan.dense_buffer_size(2));
        std::vector<std::complex<double>> back(plan.sparse_buffer_size(2));
        for (int rep = 0; rep < 5; ++rep) {
          plan.backward(2, problem.values.data(), space.data());
          plan.forward(2, space.data(), back.data(), spfft::ScalingType::Full);
        }
        // The round trip is exact: omitted conjugates are only implied, never returned.
        if (test_util::rel_l2_error_complex(back.data(), problem.values.data(), back.size()) >=
            1e-12) {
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
  EXPECT_TRUE(alloc->ok());
}

TEST(ThreadSafety, ConcurrentDistinctPlans) {
  constexpr int kWorkers = 4;
  std::atomic<int> errors{0};
  std::vector<std::thread> threads;
  for (int w = 0; w < kWorkers; ++w) {
    threads.emplace_back([&, w] {
      try {
        const int n = 12 + w * 2;
        auto idx = test_util::make_c2c_sphere_indices(n, n + 1, n + 2, 0.5, true, true, 10 + w);
        // Host explicitly: the default (Auto) would run on the GPU in GPU builds.
        spfft::Options opts;
        opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(2);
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

TEST(LocalBatchParallel, ThinGridLargeBatchC2CAndR2C) {
  auto alloc = std::make_shared<TrackingAllocator>();
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(4).set_allocator(alloc);

  // Thin grid (dim_z = 2, few sticks) with batch_size = 8 > num_threads = 4 triggers batch-parallel
  // execution across threads.
  const spfft::IntType batch = 8, dx = 12, dy = 10, dz = 2;
  {
    const std::vector<spfft::IntType> idx{0, 0, 0, 1, 0, 1, -1, 2, 0, 2, -1, 1};
    spfft::Plan3DSparseC2C<double> plan(dx, dy, dz, idx, opts);
    std::vector<std::complex<double>> sparse(plan.sparse_buffer_size(batch));
    for (std::size_t i = 0; i < sparse.size(); ++i) {
      sparse[i] = {0.5 + 0.1 * static_cast<double>(i), -0.3 * static_cast<double>(i % 7)};
    }
    std::vector<std::complex<double>> space(plan.dense_buffer_size(batch));
    std::vector<std::complex<double>> back(plan.sparse_buffer_size(batch));
    plan.backward(batch, sparse.data(), space.data());
    plan.forward(batch, space.data(), back.data(), spfft::ScalingType::Full);
    EXPECT_LT(test_util::rel_l2_error_complex(back.data(), sparse.data(), sparse.size()), 1e-12);

    std::vector<double> field(static_cast<std::size_t>(dx * dy * dz));
    for (std::size_t i = 0; i < field.size(); ++i) {
      field[i] = 1.0 + 0.05 * static_cast<double>(i % 13);
    }
    std::vector<std::complex<double>> bmf(plan.sparse_buffer_size(batch));
    plan.backward_multiply_forward(batch, sparse.data(), field.data(), bmf.data(),
                                   spfft::ScalingType::Full);
    for (spfft::IntType b = 0; b < batch; ++b) {
      for (std::size_t i = 0; i < field.size(); ++i) {
        space[static_cast<std::size_t>(b) * field.size() + i] *= field[i];
      }
    }
    plan.forward(batch, space.data(), back.data(), spfft::ScalingType::Full);
    EXPECT_LT(test_util::rel_l2_error_complex(bmf.data(), back.data(), back.size()), 1e-12);
  }
  {
    const auto problem =
        test_util::make_random_r2c_problem<double>(dx, dy, dz, batch, 0.4, true, true, 77);
    spfft::Plan3DSparseR2C<double> plan(dx, dy, dz, problem.indices, opts);
    std::vector<double> space(plan.dense_buffer_size(batch));
    std::vector<std::complex<double>> back(plan.sparse_buffer_size(batch));
    plan.backward(batch, problem.values.data(), space.data());
    plan.forward(batch, space.data(), back.data(), spfft::ScalingType::Full);
    EXPECT_LT(test_util::rel_l2_error_complex(back.data(), problem.values.data(), back.size()),
              1e-12);

    std::vector<double> field(static_cast<std::size_t>(dx * dy * dz), 2.5);
    std::vector<std::complex<double>> bmf(plan.sparse_buffer_size(batch));
    plan.backward_multiply_forward(batch, problem.values.data(), field.data(), bmf.data(),
                                   spfft::ScalingType::Full);
    for (std::size_t i = 0; i < back.size(); ++i) {
      EXPECT_LT(std::abs(bmf[i] - 2.5 * problem.values[i]), 1e-11);
    }
  }
  EXPECT_TRUE(alloc->ok());
}

struct MockHostBackend {
  std::mutex mutex;
  std::size_t alloc_calls = 0;
  std::size_t free_calls = 0;
  std::size_t live_blocks = 0;
  std::size_t live_bytes = 0;
  std::size_t capacity = std::numeric_limits<std::size_t>::max();
  std::size_t fail_next = 0;
  bool fail_all = false;
  std::function<void()> on_fail;  // called once, after a failure due to fail_next
  std::unordered_map<void*, std::pair<std::size_t, std::size_t>> live;

  static void* allocate(std::size_t alignment, std::size_t size, void* ctx) noexcept {
    auto* self = static_cast<MockHostBackend*>(ctx);
    std::function<void()> on_fail;
    bool fail = false;
    {
      std::lock_guard<std::mutex> lock(self->mutex);
      ++self->alloc_calls;
      if (self->fail_all || size > self->capacity - self->live_bytes) {
        return nullptr;
      }
      if (self->fail_next > 0) {
        --self->fail_next;
        fail = true;
        on_fail = std::exchange(self->on_fail, nullptr);
      } else {
        self->live_bytes += size;
      }
    }
    if (fail) {
      if (on_fail) {
        on_fail();
      }
      return nullptr;
    }
    void* ptr = spfft::detail::aligned_host_alloc(alignment, size);
    std::lock_guard<std::mutex> lock(self->mutex);
    if (!ptr) {
      self->live_bytes -= size;
      return nullptr;
    }
    self->live.emplace(ptr, std::pair{alignment, size});
    ++self->live_blocks;
    return ptr;
  }

  static void deallocate(void* ptr, void* ctx) noexcept {
    auto* self = static_cast<MockHostBackend*>(ctx);
    std::lock_guard<std::mutex> lock(self->mutex);
    ++self->free_calls;
    if (const auto it = self->live.find(ptr); it != self->live.end()) {
      self->live_bytes -= it->second.second;
      self->live.erase(it);
      --self->live_blocks;
    }
    spfft::detail::aligned_host_free(ptr);
  }

  [[nodiscard]] spfft::detail::HostPoolBackend hooks() noexcept {
    return {&MockHostBackend::allocate, &MockHostBackend::deallocate, this};
  }
};

TEST(HostPool, ReuseBestFitAlignmentAndUserLifetime) {
  MockHostBackend backend;
  spfft::detail::HostPool pool(backend.hooks(), /*max_cached_blocks=*/16,
                               /*min_cached_bytes=*/4096);

  // Without an active user, released blocks are freed immediately.
  void* p0 = pool.acquire(8192, 64);
  ASSERT_NE(p0, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p0) % 4096, 0u);
  pool.release(p0);
  EXPECT_EQ(backend.live_blocks, 0u);
  EXPECT_EQ(pool.stats().cached_blocks, 0u);

  // With an active user, released blocks stay cached and are reused within 2x slack.
  pool.add_user(8192);
  void* p1 = pool.acquire(8192, 4096);
  ASSERT_NE(p1, nullptr);
  pool.release(p1);
  EXPECT_EQ(pool.stats().cached_blocks, 1u);
  EXPECT_EQ(backend.alloc_calls, 2u);

  // 5000 bytes is within 2x of 8192 (8192 / 2 = 4096 <= 5000), so p1 is reused.
  void* p2 = pool.acquire(5000, 64);
  EXPECT_EQ(p2, p1);
  EXPECT_EQ(backend.alloc_calls, 2u);
  pool.release(p2);

  // 2000 bytes is below half of 8192 (8192 / 2 = 4096 > 2000), so a new block is allocated.
  void* p3 = pool.acquire(2000, 64);
  EXPECT_NE(p3, p1);
  EXPECT_EQ(backend.alloc_calls, 3u);
  pool.release(p3);
  EXPECT_EQ(pool.stats().cached_blocks, 2u);

  // Alignment requirement: a 64-byte-aligned 2048-byte block cannot satisfy 4096-byte alignment
  // unless its recorded alignment is >= 4096.
  void* p4 = pool.acquire(2000, 4096);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p4) % 4096, 0u);
  EXPECT_NE(p4, p3);
  pool.release(p4);

  // Removing the last user while a block is still in use defers freeing until release().
  void* held = pool.acquire(8192, 4096);
  pool.remove_user(8192);
  EXPECT_GT(backend.live_blocks, 0u);
  pool.release(held);
  EXPECT_EQ(backend.live_blocks, 0u);
  EXPECT_EQ(pool.stats().cached_blocks, 0u);
  EXPECT_EQ(pool.stats().peak_in_use_bytes, 0u);
}

TEST(HostPool, LruEvictionByCount) {
  MockHostBackend backend;
  spfft::detail::HostPool pool(backend.hooks(), /*max_cached_blocks=*/2,
                               /*min_cached_bytes=*/0);
  pool.add_user(32768);

  // Three sizes more than 2x apart exceed max_cached_blocks = 2: the oldest is evicted.
  void* a = pool.acquire(256, 64);
  pool.release(a);
  void* b = pool.acquire(4096, 4096);
  pool.release(b);
  void* c = pool.acquire(32768, 4096);
  pool.release(c);

  EXPECT_EQ(pool.stats().cached_blocks, 2u);
  EXPECT_EQ(pool.stats().cached_bytes, 4096u + 32768u);
  EXPECT_EQ(backend.live_blocks, 2u);
  // The most recently used block is still cached.
  void* c2 = pool.acquire(32768, 4096);
  EXPECT_EQ(c2, c);
  pool.release(c2);

  pool.remove_user(32768);
  EXPECT_EQ(backend.live_blocks, 0u);
}

TEST(HostPool, LruEvictionByBytes) {
  MockHostBackend backend;
  spfft::detail::HostPool pool(backend.hooks(), /*max_cached_blocks=*/64,
                               /*min_cached_bytes=*/0);
  constexpr std::size_t kPage = 4096;
  pool.add_user(23 * kPage);

  // No cached block fits the next, slightly larger request. The blocks add up to 156 pages, but at
  // most twice the peak in use, 46 pages, may stay cached.
  void* last = nullptr;
  for (std::size_t pages = 16; pages <= 23; ++pages) {
    last = pool.acquire(pages * kPage, kPage);
    pool.release(last);
    const auto stats = pool.stats();
    EXPECT_EQ(stats.peak_in_use_bytes, pages * kPage);
    EXPECT_LE(stats.cached_bytes, 2 * stats.peak_in_use_bytes);
  }
  EXPECT_EQ(backend.alloc_calls, 8u);
  EXPECT_EQ(pool.stats().cached_bytes, (22 + 23) * kPage);
  EXPECT_EQ(backend.live_blocks, 2u);
  void* again = pool.acquire(23 * kPage, kPage);
  EXPECT_EQ(again, last);
  pool.release(again);

  pool.remove_user(23 * kPage);
  EXPECT_EQ(backend.live_blocks, 0u);
}

TEST(HostPool, RemovingUserTrimsCache) {
  MockHostBackend backend;
  spfft::detail::HostPool pool(backend.hooks(), /*max_cached_blocks=*/16,
                               /*min_cached_bytes=*/0);
  constexpr std::size_t kSmall = 8192;
  constexpr std::size_t kLarge = std::size_t{1} << 20;
  pool.add_user(kSmall);
  for (int i = 0; i < 4; ++i) {
    pool.add_user(kLarge);
  }
  void* small = pool.acquire(kSmall, 64);
  std::array<void*, 4> large{};
  for (void*& ptr : large) {
    ptr = pool.acquire(kLarge, 64);
  }
  pool.release(small);
  for (void* ptr : large) {
    pool.release(ptr);
  }
  EXPECT_EQ(pool.stats().cached_blocks, 5u);

  // The remaining users can have at most one large and one small block in use at a time.
  for (int i = 0; i < 3; ++i) {
    pool.remove_user(kLarge);
  }
  EXPECT_EQ(pool.stats().peak_in_use_bytes, kLarge + kSmall);
  EXPECT_LE(pool.stats().cached_bytes, 2 * (kLarge + kSmall));
  EXPECT_GE(pool.stats().cached_bytes, kLarge);

  // No remaining user can reuse a large block.
  void* held = pool.acquire(kSmall, 64);
  pool.remove_user(kLarge);
  EXPECT_EQ(pool.stats().cached_blocks, 0u);
  EXPECT_EQ(pool.stats().peak_in_use_bytes, kSmall);
  pool.release(held);
  EXPECT_EQ(pool.stats().cached_bytes, kSmall);

  pool.remove_user(kSmall);
  EXPECT_EQ(backend.live_blocks, 0u);
}

TEST(HostPool, UserKeepsPoolAlive) {
  MockHostBackend backend;
  auto pool = std::make_shared<spfft::detail::HostPool>(backend.hooks());
  const std::weak_ptr<spfft::detail::HostPool> observer = pool;
  {
    spfft::detail::HostPoolUser user(pool, 8192);
    pool->release(pool->acquire(8192, 64));
    pool.reset();
    ASSERT_FALSE(observer.expired());
    EXPECT_EQ(backend.live_blocks, 1u);

    spfft::detail::HostPoolUser moved = std::move(user);
    ASSERT_FALSE(observer.expired());
    EXPECT_EQ(observer.lock()->stats().users, 1u);
  }
  EXPECT_TRUE(observer.expired());
  EXPECT_EQ(backend.live_blocks, 0u);
}

TEST(HostPool, OomReclaimsCachedBlocksBeforeRetrying) {
  MockHostBackend backend;
  spfft::detail::HostPool pool(backend.hooks(), /*max_cached_blocks=*/16,
                               /*min_cached_bytes=*/4096);
  pool.add_user(65536);

  void* a = pool.acquire(4096, 4096);
  void* b = pool.acquire(16384, 4096);
  pool.release(a);
  pool.release(b);
  EXPECT_EQ(pool.stats().cached_blocks, 2u);

  // First allocation of a larger size fails, triggering cache reclamation, then retry succeeds.
  backend.fail_next = 1;
  void* big = pool.acquire(65536, 4096);
  ASSERT_NE(big, nullptr);
  EXPECT_EQ(pool.stats().cached_blocks, 0u);
  EXPECT_EQ(backend.live_blocks, 1u);
  pool.release(big);

  // Persistent failure reclaims cached blocks and throws MemoryAllocError.
  backend.fail_all = true;
  EXPECT_THROW((void)pool.acquire(262144, 4096), spfft::MemoryAllocError);
  EXPECT_EQ(pool.stats().cached_blocks, 0u);
  EXPECT_EQ(backend.live_blocks, 0u);

  backend.fail_all = false;
  pool.remove_user(65536);
}

TEST(HostPool, RetriesIfMemoryWasFreedAfterFailure) {
  MockHostBackend backend;
  spfft::detail::HostPool pool(backend.hooks(), /*max_cached_blocks=*/0);
  pool.add_user(8192);
  void* held = pool.acquire(8192, 64);

  // The held block is freed between the failure and the handling of it: nothing is cached and no
  // free is in flight any more, but a retry succeeds.
  backend.fail_next = 1;
  backend.on_fail = [&] { pool.release(held); };
  void* ptr = nullptr;
  ASSERT_NO_THROW(ptr = pool.acquire(8192, 64));
  EXPECT_EQ(backend.alloc_calls, 3u);
  pool.release(ptr);
  pool.remove_user(8192);
  EXPECT_EQ(backend.live_blocks, 0u);
}

TEST(HostPool, ConcurrentAcquireReleaseAndOom) {
  constexpr std::size_t kThreads = 6;
  constexpr std::size_t kIters = 2000;
  constexpr std::array<std::size_t, 4> kSizes = {512, 4096, 12288, 32768};
  MockHostBackend backend;
  // Just enough for the blocks in use, so that cached blocks must be reclaimed. No thread may see
  // a failure, since each uses one block at a time.
  backend.capacity = kThreads * kSizes.back();
  spfft::detail::HostPool pool(backend.hooks(), /*max_cached_blocks=*/8,
                               /*min_cached_bytes=*/backend.capacity);
  for (std::size_t t = 0; t < kThreads; ++t) {
    pool.add_user(kSizes.back());
  }

  std::atomic<std::size_t> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (std::size_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      for (std::size_t i = 0; i < kIters; ++i) {
        const std::size_t size = kSizes[(t + i) % kSizes.size()];
        const std::size_t align = size >= 4096 ? 4096 : 64;
        try {
          void* p = pool.acquire(size, align);
          EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % align, 0u);
          std::memset(p, static_cast<int>((t + i) & 0xff), size);
          pool.release(p);
        } catch (const spfft::MemoryAllocError&) {
          ++failures;
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(failures.load(), 0u);
  EXPECT_EQ(pool.stats().in_use_blocks, 0u);
  for (std::size_t t = 0; t < kThreads; ++t) {
    pool.remove_user(kSizes.back());
  }
  EXPECT_EQ(backend.live_blocks, 0u);
  EXPECT_EQ(pool.stats().cached_blocks, 0u);

  // Reclaim deterministically as well: a full cache leaves no room for the last request.
  pool.add_user(kSizes.back());
  backend.capacity = kSizes.back();
  pool.release(pool.acquire(kSizes.front(), 64));
  void* p = nullptr;
  ASSERT_NO_THROW(p = pool.acquire(kSizes.back(), 64));
  pool.release(p);
  pool.remove_user(kSizes.back());
  EXPECT_EQ(backend.live_blocks, 0u);
}

TEST(HostPool, DefaultAllocatorConcurrentPlansRoundtrip) {
  const auto c2c_indices =
      test_util::make_random_c2c_indices(16, 16, 16, 0.3, {true, true, true}, 101);
  const auto c2c_n = static_cast<std::size_t>(2) * (c2c_indices.size() / 3);
  std::vector<std::complex<double>> c2c_values(c2c_n);
  for (std::size_t i = 0; i < c2c_n; ++i) {
    c2c_values[i] = {0.25 + 0.01 * static_cast<double>(i % 31),
                     -0.5 + 0.02 * static_cast<double>(i % 19)};
  }
  const auto p2 = test_util::make_random_r2c_problem<float>(20, 18, 16, 2, 0.35, true, true, 202);
  std::vector<std::complex<double>> p2_ref(p2.values.size());
  for (std::size_t i = 0; i < p2.values.size(); ++i) {
    p2_ref[i] = {static_cast<double>(p2.values[i].real()),
                 static_cast<double>(p2.values[i].imag())};
  }
  spfft::Options opts;
  opts.set_processing_unit(spfft::ProcessingUnit::Host).set_num_threads(2);

  constexpr int kThreads = 4;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      if (t % 2 == 0) {
        spfft::Plan3DSparseC2C<double> plan(16, 16, 16, c2c_indices, opts);
        std::vector<std::complex<double>> space(plan.dense_buffer_size(2));
        std::vector<std::complex<double>> back(plan.sparse_buffer_size(2));
        for (int it = 0; it < 5; ++it) {
          plan.backward(2, c2c_values.data(), space.data());
          plan.forward(2, space.data(), back.data(), spfft::ScalingType::Full);
          EXPECT_LT(test_util::rel_l2_error_complex(back.data(), c2c_values.data(), back.size()),
                    1e-12);
        }
      } else {
        spfft::Plan3DSparseR2C<float> plan(20, 18, 16, p2.indices, opts);
        std::vector<float> space(plan.dense_buffer_size(2));
        std::vector<std::complex<float>> back(plan.sparse_buffer_size(2));
        for (int it = 0; it < 5; ++it) {
          plan.backward(2, p2.values.data(), space.data());
          plan.forward(2, space.data(), back.data(), spfft::ScalingType::Full);
          EXPECT_LT(test_util::rel_l2_error_complex(back.data(), p2_ref.data(), back.size()), 1e-5);
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
}

}  // namespace
