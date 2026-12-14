// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <spfft/allocator.hpp>
#include <spfft/exceptions.hpp>
#include <spfft/types.hpp>

#include "spfft/allocator_util.hpp"

#include <fftw3.h>

#ifdef SPFFT_FFTW_MKL
#include <mkl_service.h>
#endif

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace spfft::detail {

std::mutex& global_fftw_mutex() noexcept;

// Keeps the FFTW3 interface of oneMKL single-threaded in the calling thread for its lifetime, and
// restores the thread's previous setting afterwards. SpFFT threads the host transforms itself,
// while an application may link a threaded MKL layer (e.g. for BLAS): its threads would otherwise
// oversubscribe the cores, in particular with a different OpenMP runtime than SpFFT. Empty with
// FFTW, and harmless with the sequential MKL layer.
class SingleThreadedFftScope {
public:
#ifdef SPFFT_FFTW_MKL
  SingleThreadedFftScope() noexcept : previous_(mkl_set_num_threads_local(1)) {}
  ~SingleThreadedFftScope() { mkl_set_num_threads_local(previous_); }
#else
  SingleThreadedFftScope() noexcept = default;
#endif

  SingleThreadedFftScope(const SingleThreadedFftScope&) = delete;
  SingleThreadedFftScope& operator=(const SingleThreadedFftScope&) = delete;

#ifdef SPFFT_FFTW_MKL
private:
  int previous_;  // 0: no thread-local setting
#endif
};

template <SupportedFloat T>
struct FftwTraits;

template <>
struct FftwTraits<float> {
  using Plan = fftwf_plan;
  using Complex = fftwf_complex;

  static int alignment_of(const void* p) noexcept {
    return fftwf_alignment_of(static_cast<float*>(const_cast<void*>(p)));
  }

  static Plan plan_many_dft(int rank, const int* n, int howmany, std::complex<float>* in,
                            const int* inembed, int istride, int idist, std::complex<float>* out,
                            const int* onembed, int ostride, int odist, int sign, unsigned flags) {
    std::lock_guard<std::mutex> lock(global_fftw_mutex());
    return fftwf_plan_many_dft(rank, n, howmany, reinterpret_cast<Complex*>(in), inembed, istride,
                               idist, reinterpret_cast<Complex*>(out), onembed, ostride, odist,
                               sign, flags);
  }

  static Plan plan_many_dft_c2r(int rank, const int* n, int howmany, std::complex<float>* in,
                                const int* inembed, int istride, int idist, float* out,
                                const int* onembed, int ostride, int odist, unsigned flags) {
    std::lock_guard<std::mutex> lock(global_fftw_mutex());
    return fftwf_plan_many_dft_c2r(rank, n, howmany, reinterpret_cast<Complex*>(in), inembed,
                                   istride, idist, out, onembed, ostride, odist, flags);
  }

  static Plan plan_many_dft_r2c(int rank, const int* n, int howmany, float* in, const int* inembed,
                                int istride, int idist, std::complex<float>* out,
                                const int* onembed, int ostride, int odist, unsigned flags) {
    std::lock_guard<std::mutex> lock(global_fftw_mutex());
    return fftwf_plan_many_dft_r2c(rank, n, howmany, in, inembed, istride, idist,
                                   reinterpret_cast<Complex*>(out), onembed, ostride, odist, flags);
  }

  static void execute_dft(Plan p, std::complex<float>* in, std::complex<float>* out) noexcept {
    fftwf_execute_dft(p, reinterpret_cast<Complex*>(in), reinterpret_cast<Complex*>(out));
  }

  static void execute_dft_c2r(Plan p, std::complex<float>* in, float* out) noexcept {
    fftwf_execute_dft_c2r(p, reinterpret_cast<Complex*>(in), out);
  }

  static void execute_dft_r2c(Plan p, float* in, std::complex<float>* out) noexcept {
    fftwf_execute_dft_r2c(p, in, reinterpret_cast<Complex*>(out));
  }

  static void destroy_plan(Plan p) noexcept {
    if (p) {
      std::lock_guard<std::mutex> lock(global_fftw_mutex());
      fftwf_destroy_plan(p);
    }
  }
};

template <>
struct FftwTraits<double> {
  using Plan = fftw_plan;
  using Complex = fftw_complex;

  static int alignment_of(const void* p) noexcept {
    return fftw_alignment_of(static_cast<double*>(const_cast<void*>(p)));
  }

  static Plan plan_many_dft(int rank, const int* n, int howmany, std::complex<double>* in,
                            const int* inembed, int istride, int idist, std::complex<double>* out,
                            const int* onembed, int ostride, int odist, int sign, unsigned flags) {
    std::lock_guard<std::mutex> lock(global_fftw_mutex());
    return fftw_plan_many_dft(rank, n, howmany, reinterpret_cast<Complex*>(in), inembed, istride,
                              idist, reinterpret_cast<Complex*>(out), onembed, ostride, odist, sign,
                              flags);
  }

  static Plan plan_many_dft_c2r(int rank, const int* n, int howmany, std::complex<double>* in,
                                const int* inembed, int istride, int idist, double* out,
                                const int* onembed, int ostride, int odist, unsigned flags) {
    std::lock_guard<std::mutex> lock(global_fftw_mutex());
    return fftw_plan_many_dft_c2r(rank, n, howmany, reinterpret_cast<Complex*>(in), inembed,
                                  istride, idist, out, onembed, ostride, odist, flags);
  }

  static Plan plan_many_dft_r2c(int rank, const int* n, int howmany, double* in, const int* inembed,
                                int istride, int idist, std::complex<double>* out,
                                const int* onembed, int ostride, int odist, unsigned flags) {
    std::lock_guard<std::mutex> lock(global_fftw_mutex());
    return fftw_plan_many_dft_r2c(rank, n, howmany, in, inembed, istride, idist,
                                  reinterpret_cast<Complex*>(out), onembed, ostride, odist, flags);
  }

  static void execute_dft(Plan p, std::complex<double>* in, std::complex<double>* out) noexcept {
    fftw_execute_dft(p, reinterpret_cast<Complex*>(in), reinterpret_cast<Complex*>(out));
  }

  static void execute_dft_c2r(Plan p, std::complex<double>* in, double* out) noexcept {
    fftw_execute_dft_c2r(p, reinterpret_cast<Complex*>(in), out);
  }

  static void execute_dft_r2c(Plan p, double* in, std::complex<double>* out) noexcept {
    fftw_execute_dft_r2c(p, in, reinterpret_cast<Complex*>(out));
  }

  static void destroy_plan(Plan p) noexcept {
    if (p) {
      std::lock_guard<std::mutex> lock(global_fftw_mutex());
      fftw_destroy_plan(p);
    }
  }
};

// Move-only RAII wrapper for an FFTW plan handle.
template <SupportedFloat T>
class FftwPlanHandle {
public:
  using Plan = typename FftwTraits<T>::Plan;

  FftwPlanHandle() noexcept = default;
  explicit FftwPlanHandle(Plan plan) noexcept : plan_(plan) {}

  ~FftwPlanHandle() { FftwTraits<T>::destroy_plan(plan_); }

  FftwPlanHandle(const FftwPlanHandle&) = delete;
  FftwPlanHandle& operator=(const FftwPlanHandle&) = delete;

  FftwPlanHandle(FftwPlanHandle&& other) noexcept : plan_(std::exchange(other.plan_, nullptr)) {}

  FftwPlanHandle& operator=(FftwPlanHandle&& other) noexcept {
    if (this != &other) {
      FftwTraits<T>::destroy_plan(plan_);
      plan_ = std::exchange(other.plan_, nullptr);
    }
    return *this;
  }

  [[nodiscard]] Plan get() const noexcept { return plan_; }

private:
  Plan plan_ = nullptr;
};

enum class FftKind { C2C, C2R, R2C };

// Batched 1D FFTW plan cached by (in_place, alignment_in, alignment_out).
// Plans are always created on temporary scratch arrays of the required alignment, from the plan's
// allocator, so caller buffers are never modified during planning. Call prepare() before entering
// an OpenMP parallel region; execute_prepared() is thread-safe and noexcept for all prepared
// alignments.
template <SupportedFloat T>
class FlexiblePlan {
public:
  FlexiblePlan() noexcept = default;

  FlexiblePlan(std::shared_ptr<Allocator> allocator, int n, int howmany, int istride, int idist,
               int ostride, int odist, int sign, unsigned extra_flags = 0) noexcept
      : FlexiblePlan(std::move(allocator), FftKind::C2C, n, howmany, istride, idist, ostride, odist,
                     sign, extra_flags) {}

  FlexiblePlan(std::shared_ptr<Allocator> allocator, FftKind kind, int n, int howmany, int istride,
               int idist, int ostride, int odist, int sign = 0, unsigned extra_flags = 0) noexcept
      : allocator_(std::move(allocator)),
        kind_(kind),
        n_(n),
        howmany_(howmany),
        istride_(istride),
        idist_(idist),
        ostride_(ostride),
        odist_(odist),
        sign_(sign),
        extra_flags_(extra_flags) {}

  FlexiblePlan(const FlexiblePlan&) = delete;
  FlexiblePlan& operator=(const FlexiblePlan&) = delete;
  FlexiblePlan(FlexiblePlan&&) noexcept = default;
  FlexiblePlan& operator=(FlexiblePlan&&) noexcept = default;
  ~FlexiblePlan() = default;

  void prepare(const void* in, const void* out) { static_cast<void>(plan_for(in, out)); }

  void prepare_alignments(bool in_place, int align_in, int align_out) {
    static_cast<void>(plan_for_key(Key{in_place, align_in, align_out}));
  }

  void execute_prepared(std::complex<T>* in, std::complex<T>* out) const noexcept {
    [[maybe_unused]] const SingleThreadedFftScope single_threaded;
    FftwTraits<T>::execute_dft(find_prepared(in, out), in, out);
  }

  void execute_prepared(std::complex<T>* in, T* out) const noexcept {
    [[maybe_unused]] const SingleThreadedFftScope single_threaded;
    FftwTraits<T>::execute_dft_c2r(find_prepared(in, out), in, out);
  }

  void execute_prepared(T* in, std::complex<T>* out) const noexcept {
    [[maybe_unused]] const SingleThreadedFftScope single_threaded;
    FftwTraits<T>::execute_dft_r2c(find_prepared(in, out), in, out);
  }

private:
  using Key = std::tuple<bool, int, int>;

  [[nodiscard]] typename FftwTraits<T>::Plan find_prepared(const void* in,
                                                           const void* out) const noexcept {
    if (plans_.size() == 1) {
      assert(plans_[0].first ==
             (Key{in == out, FftwTraits<T>::alignment_of(in), FftwTraits<T>::alignment_of(out)}));
      return plans_[0].second.get();
    }
    const Key key{in == out, FftwTraits<T>::alignment_of(in), FftwTraits<T>::alignment_of(out)};
    for (const auto& [k, handle] : plans_) {
      if (k == key) {
        return handle.get();
      }
    }
    assert(false && "FFTW plan was not prepared for this alignment");
    return nullptr;
  }

  [[nodiscard]] typename FftwTraits<T>::Plan plan_for(const void* in, const void* out) {
    const Key key{in == out, FftwTraits<T>::alignment_of(in), FftwTraits<T>::alignment_of(out)};
    return plan_for_key(key);
  }

  [[nodiscard]] typename FftwTraits<T>::Plan plan_for_key(const Key& key) {
    for (const auto& [k, handle] : plans_) {
      if (k == key) {
        return handle.get();
      }
    }

    const auto [in_place, align_in, align_out] = key;

    const std::size_t in_elem = kind_ == FftKind::R2C ? sizeof(T) : sizeof(std::complex<T>);
    const std::size_t out_elem = kind_ == FftKind::C2R ? sizeof(T) : sizeof(std::complex<T>);
    const int in_len = kind_ == FftKind::C2R ? (n_ / 2 + 1) : n_;
    const int out_len = kind_ == FftKind::R2C ? (n_ / 2 + 1) : n_;

    constexpr const char* kOverflow = "SpFFT: FFTW planning scratch size overflow";
    // Bytes of an array of len elements of elem_size bytes at stride, howmany times at dist.
    auto extent_bytes = [&](int len, int stride, int dist, std::size_t elem_size) {
      const std::size_t elems =
          checked_add(checked_add(checked_mul(static_cast<std::size_t>(len - 1),
                                              static_cast<std::size_t>(stride), kOverflow),
                                  checked_mul(static_cast<std::size_t>(howmany_ - 1),
                                              static_cast<std::size_t>(dist), kOverflow),
                                  kOverflow),
                      1, kOverflow);
      return checked_mul(elems, elem_size, kOverflow);
    };
    // Bytes of an array at offset align from the start of a kPad-aligned part, rounded up to kPad.
    constexpr std::size_t kPad = 64;
    auto part_bytes = [&](std::size_t bytes, int align) {
      return align_up(checked_add(bytes, static_cast<std::size_t>(align), kOverflow), kPad);
    };

    const std::size_t in_bytes = part_bytes(
        std::max(extent_bytes(in_len, istride_, idist_, in_elem),
                 in_place ? extent_bytes(out_len, ostride_, odist_, out_elem) : std::size_t{0}),
        align_in);
    const std::size_t out_bytes =
        in_place ? 0 : part_bytes(extent_bytes(out_len, ostride_, odist_, out_elem), align_out);

    ScopedBuffer<char> scratch(allocator_ ? allocator_ : default_host_allocator(),
                               checked_add(in_bytes, out_bytes, kOverflow), kPad);
    char* s_in = scratch.data() + align_in;
    char* s_out = in_place ? s_in : (scratch.data() + in_bytes + align_out);
    if (FftwTraits<T>::alignment_of(s_in) != align_in ||
        FftwTraits<T>::alignment_of(s_out) != align_out) {
      throw InternalError("SpFFT: Failed to reproduce array alignment for FFTW plan");
    }

    // Plans of MKL may fix their thread count when created.
    [[maybe_unused]] const SingleThreadedFftScope single_threaded;
    const unsigned flags = FFTW_ESTIMATE | extra_flags_;
    typename FftwTraits<T>::Plan raw_plan = nullptr;
    switch (kind_) {
      case FftKind::C2C:
        raw_plan = FftwTraits<T>::plan_many_dft(
            1, &n_, howmany_, reinterpret_cast<std::complex<T>*>(s_in), nullptr, istride_, idist_,
            reinterpret_cast<std::complex<T>*>(s_out), nullptr, ostride_, odist_, sign_, flags);
        break;
      case FftKind::C2R:
        raw_plan = FftwTraits<T>::plan_many_dft_c2r(
            1, &n_, howmany_, reinterpret_cast<std::complex<T>*>(s_in), nullptr, istride_, idist_,
            reinterpret_cast<T*>(s_out), nullptr, ostride_, odist_, flags);
        break;
      case FftKind::R2C:
        raw_plan = FftwTraits<T>::plan_many_dft_r2c(
            1, &n_, howmany_, reinterpret_cast<T*>(s_in), nullptr, istride_, idist_,
            reinterpret_cast<std::complex<T>*>(s_out), nullptr, ostride_, odist_, flags);
        break;
    }

    if (!raw_plan) {
      throw InternalError("SpFFT: FFTW plan creation failed (n=" + std::to_string(n_) +
                          ", howmany=" + std::to_string(howmany_) + ")");
    }

    plans_.emplace_back(key, FftwPlanHandle<T>(raw_plan));
    return plans_.back().second.get();
  }

  std::shared_ptr<Allocator> allocator_;  // planning scratch
  FftKind kind_ = FftKind::C2C;
  int n_ = 0;
  int howmany_ = 0;
  int istride_ = 1;
  int idist_ = 0;
  int ostride_ = 1;
  int odist_ = 0;
  int sign_ = 0;
  unsigned extra_flags_ = 0;
  std::vector<std::pair<Key, FftwPlanHandle<T>>> plans_;
};

}  // namespace spfft::detail
