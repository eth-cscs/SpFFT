# Tuning the GPU FFT

SpFFT chooses an algorithm and kernel parameters for each axis and direction when it creates
a [GPU plan](gpu.md#gpu-fft). The algorithm determines which FFTs to compute. Kernel parameters
determine their radix order, how threads share the work and how the block uses shared memory.
You can experiment with either choice in `bench_spfft` without recompiling SpFFT.

Only the benchmark reads `SPFFT_BENCH_TUNE`. Applications use the profiles compiled into the
library. Plan creation does not run a timing search.

## Compare two algorithms

From the repository root, build the benchmark for your [GPU backend](../installation.md).
For AMD GPUs, replace `CUDA` with `ROCM`.

```sh
cmake -S . -B build -DSPFFT_GPU_BACKEND=CUDA -DSPFFT_BUILD_BENCHMARKS=ON -DSPFFT_MPI=OFF
cmake --build build --target bench_spfft -j
```

For a 314 × 64 × 64 double-precision C2C transform, compare the default plan with two ways
to compute the forward x pass. Then change only the number of lines per block for Rader.

```sh
bench=build/bin/bench_spfft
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
| `profile=<id>` | Select a compiled tuning profile by id (e.g. `profile=cuda_default` or `profile=sm_90`) for the **entire plan**, for direct A/B comparisons on the same device. |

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

A kernel parameter override replaces the profile's parameter entry for the pass as a whole.
Settings that you leave out come from the generic baseline, not from that entry. If the trace shows
`"parameter_rule":"architecture"`, repeat the `threads`, `batch` and `order` that you want to keep.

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
  `profile` names the active profile id (such as `sm_90`, `gfx942`, `cuda_default`, `rocm_wave64`
  or `rocm_wave32`).
  `n` is the physical length, `fft` the logical length after real packing, `length` the
  direct or convolution length, and `stage` the length of this kernel's tile.
- Inspect `threads`, `batch`, `order`, `outer`, `paired` and `stride`. Stride counts complex
  slots for sequential storage. `shared` measures bytes per block. `scratch_bytes` is the
  pass workspace, repeated for each stage. `aot=0` indicates the RTC path.
- Compare `roundtrip_err` and the relevant `fwd_median_ms` or `bwd_median_ms` across repeated,
  interleaved runs. Evaluate `setup_ms` separately because it includes tracing and any
  runtime compilation. Check adjacent sizes and representative sparse inputs before adopting a rule.

### Time several configurations in one process

Starting the benchmark initializes the GPU, which can take longer than timing the transforms.
To compare many configurations, list one `SPFFT_BENCH_TUNE` string per line in a file and
pass it with `--tune-list`. An empty line stands for the default policies. With `--rounds`,
the benchmark runs every configuration once per round, in a new random order each round.

```sh
printf '%s\n' '' 'axis=x,forward,order=9x5x6' 'axis=x,forward,order=5x6x3x3' >list.txt
"$bench" --gpu -d 270,64,64 -D forward -w 10 -n 100 --rounds 5 --tune-list list.txt
```

Stdout then contains one JSON line per configuration, in the order of the file: `tune`,
`ok` and, for a failed configuration, `error`. Otherwise it reports `setup_ms` and
`roundtrip_err` from the first round, the median time of every round in `fwd_median_ms` and
`bwd_median_ms`, and the trace records of the plan in `stages`. Only one plan exists at a
time. The first plan compiles the kernels of all configurations in parallel, before anything is
timed, on up to 16 threads (`--compile-threads`). `setup_ms` leaves out this time.

With `--drop 0.05,0.03`, a configuration that is more than 5% slower than the fastest one after
the first round, or more than 3% slower after a later round, is not timed any further. Its
line then holds `"dropped":1` and fewer times. The first configuration of the list is never
dropped, so put the reference there.

Add `--tune-axis x` (or `y`, `z`) to time only the pass of that axis. Each transform then runs
the other passes once, which gives the selected pass its regular input, and repeats the
selected pass for all warmup and timed iterations. This takes less time on large grids and
shows the change of the pass undiluted by the other two. The output holds `timed_axis` and
the pass times in `fwd_pass_median_ms` and `bwd_pass_median_ms` instead of the transform times.
A pass that works in place transforms its own output when it repeats, so the benchmark starts a
new transform before the values can overflow. Every timed launch includes a
microsecond or two of launch overhead, so on small grids the three pass times add up to more than
the transform.

A program that chooses the next configurations from earlier results can keep one benchmark
process with `--tune-serve` instead. It reads batches from stdin, each a line
`@batch <rounds> <count>` followed by `count` tuning strings, and answers each batch with
the same JSON lines followed by a line `@end`. An optional third field of the `@batch` line
selects the timed pass (`x`, `y` or `z`) or whole transforms (`all`) for this batch, and a fourth
one takes the values of `--drop` or `none`. The process ends at the end of its input.

The same process can time other problems. A line `@job <options>` sets the benchmark options of the
batches that follow, for example `@job -d 360,64,64 -P float -D forward`. Options that it leaves out
have their value from the command line. The benchmark keeps the input data if the grid, sparsity
pattern, precision and transform type stay the same. An invalid line ends the process with an error
message.

## Search automatically

`benchmark/tune_sweep.py` runs these experiments for one pass and prints the result as table
entries for an architecture profile. It reads the baseline configuration from the trace,
then sweeps in up to three phases, each starting from the winner of the previous one:

1. **algorithm**: Rader and Bluestein lengths and splits, only for passes that are not
   direct FFTs.
2. **order**: every permutation of the baseline radices, then regroupings that merge two
   radices into one butterfly or split one into two. The phase stops after `--max-orders`
   candidates (32 by default).
3. **geometry**: thread counts from the stage radices, combined with lines per block.

```sh
benchmark/tune_sweep.py build/bin/bench_spfft --axis x --direction forward \
  -- -d 270,64,64 -P double
```

Arguments after `--` go to the benchmark. Each phase runs all its candidates once per round,
in a new random order every round, and ranks them by the median over rounds of the
benchmark's median time. The phases time only the tuned pass; `--time transform` times the whole
transform instead. Candidates that the planner rejects or that lose accuracy are left
out. A final run compares the whole transform of the best configuration with the baseline over
twice as many rounds. If the transform is faster by more than `--min-gain` (3% by default), the
script prints entries. For the
example above on a GH200, the sweep found the order `9x5x6` with 54 threads per line and one line
per block, 7.6% faster than the baseline `3x5x6x3` in the confirmation, and the script printed:

```cpp
// parameters table
{{.n = 270, .axis = 0, .bytes = 16, .forward = 1, .real = 0},
 {.length = 270, .split = 1, .stage = 270, .multi = 0},
 {.threads = 54, .batch = 1, .order = {9, 5, 6}}},
```

The script also notes when the baseline used a precompiled kernel and the new configuration
did not. For a precompiled length, a parameter entry without a line range joins the catalog
when the library is rebuilt (see [Precompiled kernels](#precompiled-kernels)).

The entries match the measured length, axis, precision, direction and transform kind only.
The script reports the number of lines it measured with. Add a line range if the gain
depends on it, and check adjacent sizes before adopting an entry. Use `--dry-run` to list
the candidates without timing them, `--phases` to select phases, `--candidates` to time
your own tuning strings as well, and `--output` to keep all timings as JSON. All phases run
in one benchmark process with `--tune-serve`, so the example above takes about three
seconds on a GH200. Multi-block passes only get the algorithm phase, because a parameter
override applies to every stage. Packed real x passes skip the algorithm phase, because an
algorithm override disables the packing.

A phase keeps its starting configuration unless the winner is faster by more than
`--min-step` (1.5% by default). Without this threshold, later phases would add changes within
the measurement noise to the suggested entries. Within a phase, candidates that are clearly slower
than the fastest one are dropped after the first rounds (`--drop`, 5% after the first and 3% after
later rounds by default, `none` to time all candidates in every round). The start of the phase
is always kept, and the confirmation drops nothing. `--min-step` refers to the time of the pass
(or of the transform with `--time transform`), `--min-gain` always to the whole transform.

To tune several passes, give one `--job` per pass, or list them in a file passed with
`--jobs`, one per line. A job holds benchmark options, optionally preceded by `--axis` and
`--direction`. With `--gpus`, the jobs run in parallel, one per GPU at a time. All
candidates of a job run on the same GPU, so device-to-device variation does not affect its
ranking. The script prints each job's report when the job finishes, then a summary with all
suggested entries.

```sh
benchmark/tune_sweep.py build/bin/bench_spfft --gpus 0,1,2,3 \
  --job '-d 270,64,64' --job '-d 360,64,64' --job '-d 400,64,64 -P float' \
  --job '--axis z --direction backward -d 64,64,250'
```

One benchmark process per GPU runs all jobs of that GPU, so list many passes in one call instead of
calling the script for each. A GPU prefers jobs with the same benchmark options as its last one,
which reuse the input data. If a job fails, the others still run.

Every benchmark process sees only its GPU, through `CUDA_VISIBLE_DEVICES` and
`HIP_VISIBLE_DEVICES`. Use the GPU ids as reported by `nvidia-smi` or `rocm-smi`. Without
`--gpus`, the script uses the first visible GPU. On a node with four GH200 GPUs, the four jobs
above take 6 s on four GPUs and on one, because most of that time on four GPUs is GPU context
creation, which the driver performs for one process at a time when persistence mode is off. More
GPUs pay off for longer lists: the forward x, y and z passes of 97 grids with lengths 32-128
take 77 s on four GPUs.

### Tune a range of lengths

A sweep times each pass on one grid, and its winner can be slower on another. The best number of
lines per block depends above all on how many lines a pass has. On a GH200, the winners for lengths
16-128 on n³ C2C grids slowed some transforms by 5-14% on denser spheres, on wide grids or in R2C
plans. `benchmark/tune_select.py` therefore times the best candidates of a sweep again under all of
these conditions and prints only entries that hold everywhere:

```sh
benchmark/tune_sweep.py build/bin/bench_spfft --gpus 0,1,2,3 --lengths 16-128 \
  --output sweep.json
benchmark/tune_select.py build/bin/bench_spfft sweep.json --gpus 0,1,2,3 \
  --profile src/spfft/gpu/tuning/profiles/sm_90.hpp --output select.json
```

`--lengths` adds the jobs for all passes of n³ grids that have kernels of their own: C2C x, y and z
and R2C x, in both directions and precisions. The y and z passes of R2C plans run the C2C kernels on
about half the lines, so the sweep leaves them out and the second script covers them. The sweep of
these 1808 passes takes 6.5 minutes on four GH200 GPUs.

The second script times up to ten candidates per length and axis with these conditions:

- n³ grids, and grids with 160 points along the other two axes (`--wide`)
- spheres of radius 0.5 and 0.914 (`--radii`)
- for y and z, C2C and R2C plans

It selects the candidate with the lowest mean pass time that gains at least `--min-gain` (4%) and
slows no timed pass by more than `--tolerance` (1.5%). One entry covers both precisions and
directions unless separate entries gain `--split-gain` (5%) more. Add conditions that matter for
your application, such as `--radii 0.5,0.7,0.914`. To try other thresholds, select again from the
stored timings with `--timings select.json`, which needs no GPU.

To adopt the entries:

1. Keep the build that you measured with as the reference for the comparison below.
2. Insert the entries at the start of the profile's tables, so that broader entries do not hide them,
   and run clang-format. The comment behind an entry is the mean gain of the pass.
3. Remove the old entries that the script lists for `--profile`. The new ones hide them, and
   the `GpuPlanner` tests in `test_unit` fail for entries that no pass can reach.
4. Rebuild in a second build directory, run the tests and compare the two builds.

### Compare two builds

Pass times do not show the whole effect of a profile change. `benchmark/tune_ab.py` compares whole
transforms of two builds with their default policies:

```sh
benchmark/tune_ab.py build_base/bin/bench_spfft build/bin/bench_spfft \
  --gpus 0,1,2,3 --lengths 16-128 --radius 0.914 --output ab.json
```

This compares n³ grids. `--shapes x,y,z` selects grids with the length along one axis and `--wide`
points along the others. The run above compares 904 transforms in about two minutes on four GH200
GPUs.

Two processes can differ by several percent even if they run the same code. Every GPU therefore runs
two processes of each build with alternating rounds, and the report starts with two controls:

- **equal plans**: transforms that the change does not affect. Their mean ratio should be 1. If it is
  not, the other ratios are off by a similar amount.
- **same build**: the ratios between two processes of one build. Do not trust a single difference
  within this spread.

The controls average out over many lengths. With six lengths on one GPU, equal plans appeared 2%
slower. With all lengths from 16 to 128 on four GPUs, they matched within 0.1%.

The report lists slowdowns above `--threshold` (3%) only if the plan changed and both pairs of
processes agree, together with the stages that changed. It also lists transforms that lose accuracy
or a precompiled kernel. Run it with grids and radii that you did not tune with, too. If a
slowdown repeats, time the length again with `tune_select.py` under that condition instead of
removing the entry by hand.

### Find patterns across many passes

`benchmark/tune_aggregate.py` shows whether a general rule could replace many entries. It
reads the `--output` files of sweeps and condenses them into few suggestions. It compares
every candidate with the start of its phase in the same pass, as a ratio of times, for three
kinds of choices. The ratios, and the thresholds below, refer to the pass alone unless the sweep
used `--time transform`. The script does not combine files of both kinds.

- **order**: radix orders, grouped by the length they factor. A suggestion is an entry of a
  profile's direct radix orders, which applies to every direct FFT of that length.
- **algorithm**: Rader and Bluestein overrides, grouped by physical length.
- **parameters**: radix order, threads per line and lines per block together, grouped by physical
  length, stage length and split. The ratios refer to the default parameters of the pass.

The suggestions hold only for the grids of the sweep. Use `tune_select.py` for entries that you want
to adopt.

```sh
benchmark/tune_aggregate.py sweep.json
```

First, the script shows which pass properties a choice depends on. One choice per group is
slower than the best choice of each pass by some amount, the regret. The report lists the
mean regret for groups by length alone and when the groups are also split by axis,
direction, precision or transform kind. A dimension that removes most of the regret matters.
Split the algorithm and parameter suggestions by such dimensions with `--algorithm-by` and
`--parameters-by`, for example `--parameters-by axis`. The entries then match these fields.

For each group, the script suggests the choice with the lowest mean time ratio among those
that every pass of the group timed. It prints an entry if the choice gains at least
`--min-gain` (2%) on average and slows no pass of the group by more than `--tolerance` (1%).
`--verbose` lists every group, including the passes that a mixed choice slows down.

## Add a persistent architecture rule

The planner separates generic formulas from self-contained architecture profiles:

- The **generic baseline** in `src/spfft/gpu/tuning/baseline.hpp` (with data types in
  `src/spfft/gpu/tuning/types.hpp`) derives thread counts, shared-memory padding and lines per
  block purely from a profile's `Policy` struct and radix orders.
- **Profiles** live in one header per profile under `src/spfft/gpu/tuning/profiles/` and are
  registered in the single manifest `src/spfft/gpu/tuning/profiles.cmake`.
  - Backend default profiles (`cuda_default.hpp`, `rocm_wave64.hpp`, `rocm_wave32.hpp`) define
    the default `Policy` knobs for each backend/wavefront class: warp width, FP64 bank-conflict
    padding, minimum coalesced row widths, packed real x minimum threads, and few-line thread
    budgets (about 90,000 threads on the 132 SMs of a GH200 for CUDA; about 64,000 threads on the
    228 CUs of an MI300A for ROCm z passes, plus a 320-thread fixed budget for ROCm y passes).
    The knobs for direct FFTs (`compact_wide`, `two_stage`, `wide_last`, `whole_warps` and
    `max_single_radix_x_batch`), the `balanced` geometry of single-block tiles and the
    `convolution` choice between Rader and Bluestein are off by default.
  - Architecture profiles (`sm_90.hpp`, `gfx942.hpp`) inherit their backend default `Policy` (and
    may override any policy knob without affecting other architectures) and add measured algorithm
    rules, parameter rules and radix orders. `sm_90` also raises `max_shared_bytes`, which limits the
    lines per block of direct FFTs, from 64 KiB to 222 KiB. Every device of a profile must support
    this much shared memory per block, since precompiled kernels are built without knowing the device.

To tune a new architecture, add `src/spfft/gpu/tuning/profiles/<id>.hpp` defining
`spfft::detail::gpu_fft::profiles::<id>` and register it in `src/spfft/gpu/tuning/profiles.cmake`
with its match rule (`default`, `exact:<arch>`, `family:<arch>`, or `prefix:<p1,p2,...>`). For
example, `gfx942:sramecc+:xnack-` matches `family:gfx942`, and `gfx1100` matches `rocm_wave32`
(`prefix:gfx10,gfx11,gfx12`). The runtime compiler still receives the full target. Every table of
a profile may be empty. Editing an existing profile header recompiles only that profile's AOT
object library and the host planner without reconfiguring CMake. The first entries of the `sm_90` algorithm table restrict rules by direction, transform kind,
precision, length and line count:

```{literalinclude} ../../src/spfft/gpu/tuning/profiles/sm_90.hpp
:language: cpp
:start-at: inline constexpr AlgorithmEntry kSm90Algorithms
:end-before: // FP64 sizes that were slower
```

Each table is searched in order and the first matching entry wins, so put narrow entries
before broad ones. The fields of a `PassMatch` accept any value unless set. Algorithm
entries must set the physical length `n`. An algorithm entry with `Method::Automatic` keeps
the planner's heuristics for its passes and hides later entries.

A rule that depends on the number of lines usually depends on occupancy. Set
`per_multiprocessor` to express `min_lines` and `max_lines` per SM or CU, so that the rule
carries over to smaller or larger devices of the same family.

A profile also serves later revisions of its family when they have no profile of their own.
The last character of the architecture is the revision: `sm_90` covers `sm_92`, and `gfx942`
covers `gfx943`, but `sm_90` does not cover `sm_100` or `sm_89`. The trace field `profile`
names the profile that ran. Register a separate profile once a later revision behaves
differently.

### Parameter rules and radix orders

A parameter entry adds a `StageMatch` on the resolved decomposition, because the stage
length can differ from both the physical length and the convolution length. It can select
the FFT length, the split, the stage length, single-block or multi-block stages (`multi`)
and Bluestein tiles (`padded`). For example, to use the radix order from the length-270
benchmark for direct forward FP64 C2C x passes, add this entry to the profile's parameter
table:

```cpp
{{.n = 270, .axis = 0, .bytes = 16, .forward = 1, .real = 0},
 {.length = 270, .split = 1, .stage = 270},
 {.order = {5, 6, 3, 3}}}
```

Unspecified fields of a parameter rule inherit the baseline, including the profile's policy. If a
policy may change later, set `threads`, `batch` and `order` together. The planner still applies the
device's own limits and reduces the number of lines per block if a block does not fit.
Benchmark overrides of `threads` or `batch` fail instead.

A parameter rule changes one pass. To change how the baseline factors a length for every
pass, including the thread count derived from the first radix, add an entry to a profile's
radix orders instead. A profile has two tables:

- `direct_orders` apply to direct FFTs of that length. Use this table for orders measured on
  direct passes: the same length as the inner FFT of a Rader or Bluestein convolution can
  favor a different order. Lengths in this table do not use the `two_stage` policy. The `sm_90`
  profile lists three that are faster in three stages.
- `orders` apply everywhere, including convolution tiles and the planner's cost estimates
  for padding.

A third table, `paddings`, lists the Bluestein lengths for the `convolution` policy. The planner
takes the shortest one that is long enough.

### Replace entries with a policy

If many entries of a profile point the same way, a `Policy` knob is shorter and also covers
lengths that nobody tuned. In the `sm_90` profile, five policy knobs (`compact_wide`, `two_stage`,
`wide_last`, `whole_warps` and `max_single_radix_x_batch`) and 32 remaining entries replaced 202
direct FFT entries for lengths 16-128:

```{literalinclude} ../../src/spfft/gpu/tuning/profiles/sm_90.hpp
:language: cpp
:start-at: inline constexpr Policy kSm90Policy
:end-before: inline constexpr Profile sm_90
```

In the `gfx942` profile, three policy knobs (`balanced`, `convolution` and
`max_single_radix_x_batch`) and 28 remaining entries replaced about 2,300 entries for lengths
16-1024:

```{literalinclude} ../../src/spfft/gpu/tuning/profiles/gfx942.hpp
:language: cpp
:start-at: inline constexpr int kGfx942Paddings
:end-before: inline constexpr Profile gfx942
```

- `balanced` factors a length into as few and as equal radices as possible. A line gets one thread
  per butterfly of the smallest radix, or of the second smallest if a block would not fit
  otherwise. Blocks hold a 128-byte row in y and z. Short Rader tiles get more threads
  (`max_short_rader_length`). FP64 blocks with a radix of 23 or more hold fewer rows if their
  threads would spill registers otherwise (`max_radix23_block_threads` and
  `max_radix29_block_threads`).
- `convolution` uses Rader if `P - 1` has no prime factor above `max_rader_prime`, for the prime
  factor `P` of the length. Otherwise it uses Bluestein with a length from `paddings`.

To add or change a knob:

1. Time the rule on every pass it would change, not only on the passes with entries. The winners
   of a sweep are a biased sample.
2. Split the results by axis, direction and transform kind before you average them. The two-stage
   rule was faster overall, but up to 30% slower in backward z passes of real transforms.
3. Time lengths that did not take part in choosing the rule, and limit the rule to the range where
   it holds. Include passes with few lines, which may use another thread count.
4. Build the profile with the rule and without the entries, then run `tune_select.py` on that
   build. Keep only the entries that still gain clearly.
5. Compare the result with the old profile using `tune_ab.py`. Repeat the run if transforms with
   equal plans differ by more than about 1% on average.

### Precompiled kernels

SpFFT precompiles direct single-block kernels for the lengths selected by the CMake options
`SPFFT_GPU_AOT_MIN_LENGTH`, `SPFFT_GPU_AOT_MAX_LENGTH` and `SPFFT_GPU_AOT_PRIMES` (generated into
`aot_lengths`). Each targeted GPU architecture compiles only the profile it selects at run time (the
backend baseline or its architecture profile); if the target architectures cannot be determined at
configure time, all profiles of the backend are compiled together. z kernels, and y kernels in ROCm
builds, also come with every thread count that a pass with few lines may use. Identical configurations share one kernel. A pass uses a precompiled
kernel if its parameters equal a catalog configuration. Otherwise the kernel is compiled at plan
creation, which shows as `aot=0` in the trace. Parameter entries with a line range are not in the
catalog, because the line count is only known at plan creation.

Rebuild the library, inspect the trace with an empty tuning value, and run
`test_unit` and, for distributed builds, `test_mpi`. The `GpuPlanner` tests in `test_unit`
plan every request each table entry matches and fail if an earlier entry hides it. They also
check that every precompiled length resolves to a catalog configuration on the profiled
architectures and on devices without a profile.
