# Getting performance out of Poulpy

Many things affect how fast an application runs; this page covers five that are chosen at build or parameter-selection time and are easy to get wrong: the arithmetic family, the backend, the limb size `base2k`, the gadget digit width `k_digit`, and the number of threads.
It describes what each one trades and how to measure the last one on your own machine.
Use the [diagnostic](#measuring-your-own-thread-count) for numbers from your own hardware.

## The short version

1. Use `FFT64` for bin-FHE and gate-level work, and `NTT3x42` for CKKS and leveled work where IFMA is available.
   Without IFMA, start with packed `NTT4x30` on x86 for a full CKKS pipeline; `FFT64` can be faster for a small, switch-heavy workload.
2. Within a family, take the widest ISA your CPU supports — run the [capability report](#3-compilation-options) to see which ones this machine has.
   In our measurements the ordering between backends did not change with the thread count.
3. Select `base2k` with `Module::<BE>::max_base2k::<Rg>(n, products, failure_bits, squaring)` for operands of ring `Rg`, allowing headroom for coefficient-domain additions and the circuit's noise budget.
4. Tune `k_digit`: it sets key size and the key's auxiliary precision together, and has a smaller, machine-dependent effect on speed. Four limbs, `k_digit = 4 * base2k`, is a reasonable starting point.
5. Give the Rayon backends a handful of threads, not all of them, and measure where your own knee is.

## Key material is usually the bottleneck

Most of the cost of an FHE circuit sits in two operations: the external product in gate-level work, and the key-switch in leveled work.
Both stream a large, prepared key through the CPU and use each byte of it once.
At realistic parameters those keys are hundreds of megabytes, far beyond any cache, so the loop runs at the speed the memory system can deliver them and the arithmetic hides underneath.

The size of a prepared key is therefore the first thing to look at, and the backend decides it.
A prepared key holds one DFT-domain word per coefficient per limb, so what matters is the number of bytes it spends per bit of torus precision:

| backend / layout | bytes per coefficient | benchmark `base2k` | bytes per torus bit |
| --- | --- | --- | --- |
| `NTT3x42` (IFMA) | 16 | 56 | 0.29 |
| `NTT4x30` (every backend) | 16 | 53 | 0.30 |
| `FFT64` | 8 | 17 | 0.47 |

A wider limb is only worth what it costs to store.
The `NTT4x30` backends, the portable one included, store their four residues as `u32`, so each transformed coefficient occupies 16 bytes.
At the same radix they therefore have the same storage density as `NTT3x42`.

At the benchmark radices, for leveled work where a parameter set fixes the torus precision and the limb counts follow from it, either packed NTT backend uses about 31% less prepared-key storage per bit than `FFT64`.
`NTT3x42` remains the fastest because it evaluates three residue streams rather than four.
Packed `NTT4x30` has denser keys than `FFT64`, but its four modular transforms can leave it behind `FFT64` on an isolated key-switch or relinearized multiplication, especially at smaller ring degrees.

Gate-level parameters fix a handful of limbs rather than a precision, and the ranking changes accordingly.
`FFT64` needs three narrow limbs where the NTT families need two wide ones; at the parameters we measured that is 24 bytes per coefficient for the FFT key against 32 for either packed NTT key.
It was also the fastest, ahead of `NTT3x42` and far ahead of `NTT4x30`.
Compare the size of the prepared key at your own parameters rather than the per-bit figure alone.

The number of keys counts as well as their size.
A linear transformation evaluated with `BsgsPowersOfTwo` keeps only the keys of the power-of-two multiples of its baby and giant steps, about `log2(n1) + log2(n2)` keys instead of `n1 + n2`, and the switches of one pass share a key.
The price is more key switches per product.
It is usually slower on the CPU backends and faster on the GPU backends, so measure it on the device that runs the circuit.
[Linear transformations](linear_transformation.md#split-strategies) describes the schedule.

Key size governs only half of the cost.
Everything that works in the coefficient domain instead — addition, encoding and decoding, plaintext operations, normalization — costs one pass per limb, so there the limb count is what matters and a small `base2k` is a straight penalty.
Packed `NTT4x30` has the advantage in both limb count and prepared-key traffic, while `FFT64` has the cheaper transform.
Which side determines the runtime depends on the operation and ring degree.

## 1. Arithmetic family

`FFT64` stores a limb as one `f64` polynomial; the NTT families store it as several word-sized residues, `4 × 30` bits or `3 × 42` bits with IFMA.
The NTT limbs are wider, so a given torus precision needs fewer of them, but each limb costs several modular transforms instead of one.
On x86, compact residue storage lets the accelerated NTT backends keep that wider limb without paying more prepared-key bytes per bit.

**Gate-level and bin-FHE work: use `FFT64`.**
Blind rotation runs at a few limbs on a small ring, where the NTT's wider limbs cannot pay for themselves.
`FFT64` was several times faster than any NTT backend on this workload, by a margin wide enough that the portable `FFT64Portable` also beat every accelerated NTT backend.

**CKKS and leveled work: use `NTT3x42` where IFMA is available.**
It was the fastest on every individual operation from moderate ring degrees upward, with its lead growing as the ring grows.
At small ring degrees `FFT64` can win an isolated key-switch, though not the surrounding pipeline.

**Without IFMA, packed `NTT4x30` is a strong x86 choice.**
Its `u32` transformed representation uses half the prepared-key storage and traffic of a four-`u64` representation.
At realistic leveled parameters its keys are smaller than `FFT64` keys, while its wider limbs reduce coefficient-domain passes.
This reduces the FFT advantage on key-switch-heavy work and can put NTT4 ahead on a mixed pipeline such as bootstrapping.
It is not universal: the FFT's cheaper transform can still win an isolated key-switch or relinearized multiplication, and the margin depends on the ring degree and ISA.

`NTT4x30Portable` uses the same 16-byte representation in plain scalar code, so the same reasoning applies to it, at the lower speed of a backend without intrinsics.
For AVX2 and AVX-512, start with NTT4 for a full CKKS pipeline and FFT for a small, switch-heavy one, then benchmark the actual circuit.

## 2. Backend

Within a family, prefer the most accelerated backend your CPU and build flags allow, and pick it before choosing a thread count: in our measurements the ordering between backends was the same on one thread as on sixteen.
Threads multiply what the serial backend gives you; they do not reorder the choice.

How much a wider ISA buys depends on how far the workload is from the memory roof.
On leveled work with many limbs there is arithmetic to accelerate, and each ISA step is worth a solid fraction.
On gate-level work there is less: the blind rotation already runs close to what a single core can stream, so `FFT64Avx512` and `FFT64Avx` landed within a couple of percent of each other and the scalar `FFT64Portable` only modestly behind.
The same workload on `NTT4x30`, which does four times the transforms and sits further from the memory roof, still gained a large factor from SIMD.

Take the widest ISA available, but do not expect it to compensate for the wrong family or limb size.

A `*Rayon` backend in a single-threaded pool costs nothing measurable over its serial counterpart, so the parallel variant can be compiled in and the pool width decided later.

## 3. Compilation options

The accelerated backends need both a Cargo feature and the matching target features.
`Module::new` checks the CPU at runtime and panics if they are missing.

| backend | crate | feature | `RUSTFLAGS` |
| --- | --- | --- | --- |
| `FFT64Avx`, `NTT4x30Avx` | `poulpy-cpu-avx` | `enable-avx` | `-C target-feature=+avx2,+fma` |
| `FFT64Avx512`, `NTT4x30Avx512` | `poulpy-cpu-avx512` | `enable-avx512f` | `-C target-feature=+avx512f` |
| `NTT3x42Ifma` | `poulpy-cpu-avx512` | `enable-ifma` | `-C target-feature=+avx512f,+avx512ifma,+avx512vl` |
| `FFT64Neon`, `NTT4x30Neon` | `poulpy-cpu-arm` | `enable-neon` | none (AArch64) |

Build in release mode: an unoptimized build is slower by orders of magnitude and says nothing about any of the choices on this page.
`-C target-cpu=native` is the simplest way to enable everything the build machine supports.
Add `enable-rayon` to expose the `*Rayon` types, and `enable-ckks`, `enable-bin-fhe` or `enable-blas` to wire the scheme layers in.
The workspace also ships a `profiling` profile — release plus debug symbols — for use with a sampling profiler.

To list the instruction sets a machine has, run, with no features or flags:

```sh
cargo test -p poulpy-cpu-portable capabilities -- --ignored --nocapture
```

```text
instruction set   present  build with
avx512f           yes      RUSTFLAGS="-C target-feature=+avx512f"
avx512ifma+vl     yes      RUSTFLAGS="-C target-feature=+avx512f,+avx512ifma,+avx512vl"
neon              no
```

The table above maps each set to the backends it unlocks.

To check which backends a given build enabled, run the report of the backend crate itself:

```sh
cargo test -p poulpy-cpu-avx512 capabilities -- --ignored --nocapture
```

```text
backend              crate               cpu  built  build with
NTT3x42Ifma          poulpy-cpu-avx512   yes  no     --features enable-ifma   RUSTFLAGS="-C target-feature=+avx512f,+avx512ifma,+avx512vl"
```

`cpu` describes the machine; `built` describes the command that produced the report, and reads `no` until the feature and flags in the last column are added.

## 4. `base2k`

The runtime query `Module::<BE>::max_base2k::<Rg>(n, products, failure_bits, squaring)` selects a radix from the degree, accumulation count, squaring flag and estimated whole-polynomial failure target `2^(-failure_bits)`.
See [Backends](backends.md#choosing-a-subfamily) for examples and model assumptions.
Within the operation's numerical bounds and the circuit's noise budget, larger limbs improve performance by a wide margin.

A given torus precision needs `⌈k / base2k⌉` limbs, and cost grows with the limb count — linearly for the transforms and the key traffic, quadratically for the tensor product.
Halving `base2k` therefore roughly doubles the work, and the whole span from a small limb to the backend's maximum is worth several times the runtime on every backend we measured.

Also reserve coefficient-word headroom for additions and subtractions before normalization; the query only models DFT-domain products.
The key-size table uses the radices of the measured workloads. For a bootstrap, `preset_for_backend` uses the [centered CRT bound](base2k-failure-probability.md#per-bootstrap-arithmetic-target) or a statistical FFT64 fixture.
For example, the full-layout presets on NTT4x30 with default rotations use 47 bits, giving `16 / 47 ≈ 0.34` bytes per torus bit. Recalculate the storage density for your selected radix.

## 5. `k_digit`

`k_digit` is the width in bits of one gadget digit.
It need not be a multiple of `base2k`, and the limbs a digit spans, `dsize = ceil(k_digit / base2k)`, are derived from it.
It moves key size, the key's auxiliary precision, and to a smaller extent evaluation speed.

**Key size.**
Widening `k_digit` cuts the digit count `dnum` roughly as `1/k_digit` and amortizes the key's fixed precision overhead over a wider digit, so evaluation keys shrink substantially.
Key generation time follows them down, by a factor of several across the useful range.
When RAM is the binding constraint, this is the main lever, since resident keys often decide whether a workload fits at all.

**Auxiliary precision.**
A wider digit needs a more precise key: `k_aux`, the key's own torus precision, is at least one digit wide and grows with `k_digit`.
That growth enters the key-switching noise, and so the budget the circuit has left to work with.
This makes `k_digit` a parameter-selection knob rather than a free dial.

**Off a limb boundary.**
A key whose digits are whole limbs reads the ciphertext limbs directly.
Any other width first lays the input out on its digit grid, one extra pass before the transform, and the product then runs over `dsize` limbs per digit.
This decouples the key size from `base2k`: the digit width can be chosen for the key budget, and `base2k` for the arithmetic.
In our measurements on a logN16 bootstrap, widths off a limb boundary cost a few percent of the runtime.

**Speed.**
The effect on evaluation time is small next to the two above, and it depends on the machine and the circuit.
Four limbs, `k_digit = 4 * base2k`, is a reasonable starting point.
Measure if it matters to you.

Pick `k_digit` from the key size and the precision budget your parameters need, and check the evaluation cost of the value you land on.

## 6. Threads

More threads is not faster, and past a point it is slower.

The kernels the Rayon backends parallelize are the same key-streaming loops described above.
Once the memory system is saturated — which happens at a handful of cores, not at the core count — extra workers add scheduling and cache pressure without adding throughput.
In our measurements the best speed-up over a single thread was around a factor of two, reached at a single-digit number of threads; beyond that the curve turns back up, and at full core count a blind rotation lands close to its single-threaded time.
Giving the pool every core is therefore slower than giving it a few.

Two further points:

- The knee moves with the ring degree, the limb count and the backend, so it has to be measured per workload.
- Choosing a `*Rayon` backend enlarges `*_tmp_bytes`, since the parallel kernels reserve one scratch slice per worker up to a fixed cap.
  Widening the pool beyond that cap changes neither the reservation nor the work done.

### Inside one operation, or across many?

The `*Rayon` backends parallelize inside a single operation, which suits refreshing one ciphertext as fast as possible.
For many independent ciphertexts, run the serial backend on threads of your own so each thread keeps its own working set; that scales better, since the threads are not competing for the same key stream.
Use the Rayon backends for latency and the serial ones for throughput.

### Setting the pool

The Rayon backends use the ambient pool, so either set `RAYON_NUM_THREADS` or build a pool explicitly and run inside it:

```rust
let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
pool.install(|| {
    // Poulpy calls made here use this pool.
});
```

Nesting a Rayon backend inside your own Rayon tasks is safe: each task carries the number of threads it may still use, and a region opened in a task that has one thread left runs on the calling thread.
A few outer tasks therefore still share the pool, and many outer tasks do not oversubscribe it.

### Idle polling

A circuit opens thousands of short parallel regions, and a worker that Rayon has put to sleep takes tens of microseconds to wake.
The executor therefore keeps the workers of the pool polling for work for a short window after the last region, 1 ms by default.
On the NEON NTT4x30 bootstrap this is worth about 4% on 18 threads.

The cost is processor time: every worker stays busy for up to the window after each burst of work.
Change the window or turn polling off with `poulpy_cpu_rayon::set_idle_polling`:

```rust
poulpy_cpu_rayon::set_idle_polling(None); // workers sleep as soon as Rayon lets them
poulpy_cpu_rayon::set_idle_polling(Some(std::time::Duration::from_micros(200)));
```

The setting is global. A window much longer than a millisecond lets the pollers compete with the thread that drives the circuit.

## Measuring your own thread count

`poulpy-cpu-rayon` ships a diagnostic that sweeps pool widths at a given ring degree and limb count, timing one primitive per kernel family: the vector-matrix product used by key-switching and blind rotation, the convolution used by plaintext products, the inverse transform, and a coefficient-domain addition.
The families do not share a knee — the coefficient-domain one regresses at widths where the transform is still gaining — so a single probe would not describe the machine.

Each backend crate instantiates it as an ignored test:

```sh
RUSTFLAGS="-C target-cpu=native" cargo test --release -p poulpy-cpu-avx512 \
  --features enable-avx512f,enable-ifma,enable-rayon tuning -- --ignored --nocapture
```

The report gives, per probe, the time and speed-up at each pool width, the agreement between the fastest repetitions, and the smallest width within a few percent of the best, together with the other widths the data cannot separate from it:

```text
NTT3x42IfmaRayon
vmp (worker slices capped at 8)
  threads=1        7.893 ms    1.00x   spread 1.01
  threads=4        5.705 ms    1.38x   spread 1.02
  threads=16       5.854 ms    1.35x   spread 1.00
  recommended: 4 threads (within noise of 4, 32)
idft (worker slices capped at 8)
  threads=1        1.684 ms    1.00x   spread 1.04
  threads=4        0.417 ms    4.04x   spread 1.01
  threads=16       0.264 ms    6.37x   spread 1.09
  recommended: 16 threads
coefficient
  threads=1        0.056 ms    1.00x   spread 1.00
  threads=4        0.028 ms    1.98x   spread 1.03
  threads=16       0.070 ms    0.80x   spread 1.25
  recommended: 4 threads
  => 4 threads: the width no probe is badly hurt by
```

Use the last line.
One pool serves every kernel, and since their knees disagree the figure is not the widest per-probe recommendation but the width minimizing the worst relative loss across them; probes whose repetitions do not agree are excluded from it.

Widths are measured round-robin across several rounds rather than one at a time, so clock drift and cache warming are not attributed to the thread count.
`Mode::Fast` is the default and takes well under a second per backend.
`Mode::Precise` spends about ten times that on more rounds and repetitions, for a machine that is not idle or a band that comes out wide.

The sweep times the production path, whose worker slices are capped per kernel; the report prints each probe's cap beside its name.
Pool widths above a cap run the same number of slices as the cap, so those curves flatten there, and the uncapped coefficient-domain probe is the one that shows what a wider pool does on its own.
The sweep answers how many threads to give the pool, not whether a kernel would benefit from more slices than the library allows — that requires measuring a kernel against a scratch arena sized for more.

Two caveats:

- Run it on an idle machine.
  A busy one produces a curve that is mostly noise; the report prints the repetition spread and warns above ten percent, and `Mode::Precise` copes with a moderately busy machine.
- Give it your parameters.
  The constants at the top of the test are the ring degree, limb count and rank to tune for; the knee at `2^12` is not the knee at `2^16`.

Point the pool at the width it reports, and measure again when the parameters change.

The result is an estimate.
The sweep covers four primitives at one shape, so it rules out the obviously wrong settings — one thread, or every core — but the last of the performance comes from timing the circuit itself across pool widths, and across backends and `base2k` values when the choice is close.
