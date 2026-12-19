# SPDX-License-Identifier: BSD-3-Clause
#
# Declarative GPU tuning profile manifest (single source of truth for both CMake AOT target
# grouping and the generated C++ profile registry).
#
# Each entry registers:
#   spfft_gpu_profile(<id> <vendor> <match_spec>)
#
# where:
#   <id>         Identifier and header basename: src/spfft/gpu/tuning/profiles/<id>.hpp
#                defining spfft::detail::gpu_fft::profiles::<id>.
#   <vendor>     CUDA or ROCM.
#   <match_spec> One of:
#                  default            - backend fallback (exactly one per vendor)
#                  family:<arch>      - matches <arch> and higher revisions of the same family
#                  prefix:<p1,p2,...> - matches architectures starting with any listed prefix
#                  exact:<arch>       - matches only <arch>

spfft_gpu_profile(cuda_default  CUDA  default)
spfft_gpu_profile(sm_90         CUDA  family:sm_90)
spfft_gpu_profile(rocm_wave64   ROCM  default)
spfft_gpu_profile(rocm_wave32   ROCM  prefix:gfx10,gfx11,gfx12)
spfft_gpu_profile(gfx942        ROCM  family:gfx942)
