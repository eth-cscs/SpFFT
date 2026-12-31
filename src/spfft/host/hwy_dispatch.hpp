// SPDX-License-Identifier: BSD-3-Clause

// No include guard: hwy/foreach_target.h re-includes the target translation unit once per ISA.

// Disable scalable vector instruction sets (SVE/SVE2/RVV): the FFT kernels rely on fixed vector
// lane counts at compile time for register blocking and in-register transposes. Use the per-ISA
// blocklist macros so user-provided -DHWY_DISABLED_TARGETS=... cannot re-enable scalable targets.
#ifndef HWY_BROKEN_SVE
#define HWY_BROKEN_SVE (HWY_SVE | HWY_SVE_256)
#endif
#ifndef HWY_BROKEN_SVE2
#define HWY_BROKEN_SVE2 (HWY_SVE2)
#endif
#ifndef HWY_BROKEN_SVE2_128
#define HWY_BROKEN_SVE2_128 (HWY_SVE2_128)
#endif
#ifndef HWY_BROKEN_RVV
#define HWY_BROKEN_RVV (HWY_RVV)
#endif

#ifndef HWY_TARGET_INCLUDE
#error "HWY_TARGET_INCLUDE must be defined before including hwy_dispatch.hpp"
#endif

#ifdef SPFFT_MULTI_ARCH

// Must come before hwy/highway.h.
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#undef SPFFT_HWY_EXPORT
#undef SPFFT_HWY_DISPATCH
#define SPFFT_HWY_EXPORT(fn) HWY_EXPORT(fn)
#define SPFFT_HWY_DISPATCH(fn) HWY_DYNAMIC_DISPATCH(fn)

#else

#include <hwy/highway.h>

#undef SPFFT_HWY_EXPORT
#undef SPFFT_HWY_DISPATCH
#define SPFFT_HWY_EXPORT(fn)
#define SPFFT_HWY_DISPATCH(fn) HWY_STATIC_DISPATCH(fn)

#endif

#include <hwy/cache_control.h>

namespace spfft::detail {
namespace HWY_NAMESPACE {

static_assert(HWY_HAVE_SCALABLE == 0,
              "SpFFT Highway kernels require fixed vector width instruction sets");

template <typename T>
using TagType = ::hwy::HWY_NAMESPACE::ScalableTag<T>;

}  // namespace HWY_NAMESPACE
}  // namespace spfft::detail
