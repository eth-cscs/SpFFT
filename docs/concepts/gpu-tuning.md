# Tuning the GPU FFT

SpFFT chooses an algorithm and kernel parameters for each axis and direction when it creates
a [GPU plan](gpu.md#gpu-fft). The algorithm determines which FFTs to compute. Kernel parameters
determine their radix order, how threads share the work and how the block uses shared memory.
You can experiment with either choice in `bench_spfft_v2` without recompiling SpFFT.

Only the benchmark reads `SPFFT_BENCH_TUNE`. Applications use the profiles compiled into the
library. Plan creation does not run a timing search.

## Compare two algorithms

From the repository root, build the benchmark for your [GPU backend](../installation.md).
For AMD GPUs, replace `CUDA` with `ROCM`.

```sh
cmake -S . -B build -DSPFFT_GPU_BACKEND=CUDA -DSPFFT_BUILD_BENCHMARKS=ON -DSPFFT_MPI=OFF
cmake --build build --target bench_spfft_v2 -j
```

For a 314 × 64 × 64 double-precision C2C transform, compare the default plan with two ways
to compute the forward x pass. Then change only the number of lines per block for Rader.

```sh
bench=build/benchmark/bench_spfft_v2
for tune in '' 'axis=x,forward,bluestein=729' 'axis=x,forward,rader' 'axis=x,forward,rader,batch=4'
do
  SPFFT_BENCH_TUNE="$tune" "$bench" --gpu --json -d 314,64,64 -w 10 -n 100
done
```

An **empty** value enables tracing and GPU event timing with the default policies. An **unset**
variable leaves the benchmark in its normal timing mode. Use the empty value as your baseline.
The example runs ten warmups and 100 timed iterations. The benchmark checks the roundtrip
before timing and records events on stream zero. The separate `--compare-product` experiment
uses its own timing procedure.

For this grid on `sm_90`, the default forward x pass already uses Rader. Its two length-157
subtransforms each use a length-156 convolution. The trace therefore shows `fft=314`,
`length=312` and `split=2`. Bluestein uses `length=729` and `split=1`. Comparing the last two
runs isolates the effect of `batch=4`.

## Tuning options

Use lowercase, comma-separated entries without spaces. Numbers are positive decimal integers.
Use `x` between factors in an ordered list. Specify each setting once.

### Scope

| Entry | Meaning |
| --- | --- |
| `axis=x`, `axis=y`, `axis=z` | Select one axis. The default is x. |
| `forward`, `backward` | Apply overrides to one direction. The default is both. The benchmark's `-D` option separately controls which direction it times. |
| `rtc` | Bypass ahead-of-time (AOT) kernels for the **entire plan**, including the multiply variant. Runtime compilation (RTC) can still reuse a cached specialization. |

### Algorithm and decomposition

Choose at most one of the four methods below. Omitting the method preserves the current
algorithm policy, including architecture-specific choices.

| Entry | Effect and constraints |
| --- | --- |
| `rader` | Split off the smooth cofactor automatically. The remaining factor must be prime and its predecessor must support a direct FFT. The explicit override accepts lengths up to 2048 and requires a single block. |
| `bluestein=M` | Set the total padded FFT length. Optionally add `split=D` for D interleaved subtransforms. D defaults to 1 and must be at most 16. Both the original length N and M must be divisible by D. M/D must support a direct FFT and be at least 2(N/D) − 1. Multi-block Bluestein requires D = 1. |
| `parts=8x8` | Force a multi-block decomposition. Give at least two direct FFT lengths from 2 through 1024. Their product must equal the direct or padded FFT length. This example works for length 64. |
| `full` | Use the full real x length in an R2C plan, bypassing the packed half-length FFT. The planner still chooses how to transform that length. |

A direct FFT here means a length with no prime factor greater than 31.

### Kernel parameters

| Entry | Effect and constraints |
| --- | --- |
| `threads=T` | Threads per line or multi-block subtransform. T must be divisible by the single-block convolution split. |
| `batch=B` | Lines or subtransforms per block. The block uses T × B threads. This setting is independent of the plan's transform batch size and scratch-buffer batching. |
| `order=5x6x3x3` | Butterfly radices in execution order. Each must be 2–31. Their product must equal the inner length, 270 in this example. For a split convolution use `length / split`. For packed real x use the half length. |
| `outer=5x5` | Radices of a multi-stage outer FFT. Their product must equal the split, which must exceed 16. Smaller outer transforms use one butterfly. |
| `pad`, `unpad` | Enable or disable extra shared-memory slots for sequential lines. Supported for single-block, unsplit, non-Rader x and z passes except direct forward z. This leaves the Bluestein length unchanged. |
| `pair`, `unpair` | Combine two real rows in one complex FFT or disable optional pairing. Applies only to single-block real x convolutions. Forward pairing needs extra shared memory. Odd backward real rows always use pairing. |

An override applies to every stage of the selected pass. A single `order` must therefore work
for every stage of a multi-block pass. The planner rejects incompatible settings, including
blocks that exceed device thread or shared-memory limits. If a run fails, start with an empty
value, inspect the selected lengths, then add one setting at a time.

## Read the results

With `--json`, stdout contains the benchmark summary. Stderr carries one JSON record per
planned stage, including passes outside the selected scope. Capture them separately when
comparing configurations.

```sh
SPFFT_BENCH_TUNE='axis=x,forward,order=5x6x3x3' "$bench" --gpu --json -d 270,64,64 \
  >result.json 2>stages.jsonl
```

- Locate the pass by `axis` (0 for x, 1 for y, 2 for z) and `forward` (1 for forward).
  `bytes` counts bytes per complex value, 8 for FP32 and 16 for FP64.
- Check `target`, `profile`, `algorithm_rule` and `parameter_rule` to see which policies ran.
  An empty `profile` means no architecture profile matched the device.
  `n` is the physical length, `fft` the logical length after real packing, `length` the
  direct or convolution length, and `stage` the length of this kernel's tile.
- Inspect `threads`, `batch`, `order`, `outer`, `paired` and `stride`. Stride counts complex
  slots for sequential storage. `shared` measures bytes per block. `scratch_bytes` is the
  pass workspace, repeated for each stage. `aot=0` indicates the RTC path.
- Compare `roundtrip_err` and the relevant `fwd_median_ms` or `bwd_median_ms` across repeated,
  interleaved runs. Evaluate `setup_ms` separately because it includes tracing and any
  runtime compilation. Check adjacent sizes and representative sparse inputs before adopting a rule.

## Add a persistent architecture rule

Rules are data in `src/spfft/gpu/tuning/profiles.hpp`. A `Profile` holds an algorithm table and
a parameter table for one base architecture. For example, `gfx942:sramecc+:xnack-` matches
`gfx942`. The runtime compiler still receives the full target. Add an entry to the profile's
table, or add a profile to `profiles` for a new architecture. The existing `sm_90` profile
restricts an algorithm rule by direction, transform kind, precision, length and line count.

```{literalinclude} ../../src/spfft/gpu/tuning/profiles.hpp
:language: cpp
:start-after: // Backend policy for NVIDIA GPUs
:end-before: // Split a base architecture
```

Each table is searched in order and the first matching entry wins, so put narrow entries
before broad ones. A `PassMatch` requires the physical length `n`. Its other fields accept any
value unless set. An algorithm entry in a profile takes precedence over the backend table,
and one with `Method::Automatic` explicitly disables the backend rule for its passes.
A pass without a matching entry keeps the backend policy.

A rule that depends on the number of lines usually depends on occupancy. Set
`per_multiprocessor` to express `min_lines` and `max_lines` per SM or CU, so that the rule
carries over to smaller or larger devices of the same family.

A profile also serves later revisions of its family when they have no profile of their own.
The last character of the architecture is the revision: `sm_90` covers `sm_92`, and `gfx942`
covers `gfx943`, but `sm_90` does not cover `sm_100` or `sm_89`. The trace field `profile`
names the profile that ran. The planner still applies the device's own thread and
shared-memory limits. Register a separate profile once a later revision behaves differently.

A parameter entry adds a `StageMatch` on the resolved algorithm and stage, because the
stage length can differ from both the physical length and the convolution length. For
example, to keep the radix order from the length-270 benchmark for direct forward FP64 C2C
x passes, add a parameter table to the profile with this entry:

```cpp
{{.n = 270, .axis = 0, .bytes = 16, .forward = 1, .real = 0},
 {.length = 270, .split = 1, .stage = 270},
 {.order = {5, 6, 3, 3}}}
```

Unspecified fields of a parameter rule inherit the baseline in `tuning/defaults.hpp`. A
parameter change that differs from the precompiled configuration uses RTC. Rebuild the
library, inspect the trace with an empty tuning value, and run `test_gpu_planner`, `test_gpu`
and, for distributed builds, `test_mpi`. `test_gpu_planner` plans every request each table
entry matches and fails if an earlier entry hides it.
