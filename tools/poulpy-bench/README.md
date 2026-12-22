# poulpy-bench

Shared benchmarking library for the poulpy workspace. `poulpy-bench` does not
ship its own runnable benchmarks — it provides the runners, sweep
parameters, and composition primitives that a backend crate (e.g.
`poulpy-cpu-portable`) uses to build its own `benches/*.rs` binaries.

## Why a library, not binaries

A backend crate depends on `poulpy-bench`, not the other way around. This
lets each backend assemble exactly the benchmarks it can run: one that
implements only part of the HAL, core, or CKKS surface can still benchmark
the part it supports, rather than being forced into an all-or-nothing suite.

## Core abstraction

Every benchmarked operation is a **runner**:

```rust
fn(&mut Bencher<'_, M>, &P)
```

which sets up its inputs once and times the operation via `bencher.iter(...)`.
Runners are grouped into tables of `BenchOp<M, P>` — each entry carries a
`layer` (`"hal"`, `"core"`, `"ckks"`, `"bin_fhe"`, ...) alongside its `name`
and `runner`. `bench_ops` drives a table against an iterator of sweep
parameters, producing one Criterion group per op, named
`<backend>/<layer>/<name>`. Both live in [`src/lib.rs`](src/lib.rs). Most
backend crates don't need to call `bench_ops` directly — see
[Using it from a backend crate](#using-it-from-a-backend-crate) below.

Each module exposes its runner suites as builder functions of the form:

```rust
pub fn <group>_ops<Backend, Measurement>() -> [BenchOp<M, P>; N]
```

so a caller can filter, reorder, or `.extend()` several tables together
before running them — no Criterion involved until `bench_ops` is called.
Most modules also expose `all_ops()` (every group in that layer, concatenated)
and/or `standard_ops()` (a small representative cross-section), built from
the same underlying `*_ops` tables.

## Layout

| Module | Covers |
|---|---|
| [`hal`](src/hal) | `poulpy-hal` trait operations: `vec_znx`, `vec_znx_dft`, `vec_znx_big`, `svp`, `vmp`, `convolution`, `reim` |
| [`core`](src/core) | `poulpy-core` GLWE/GGSW operations: encryption, decryption, keyswitch, automorphism, external product, tensoring |
| [`schemes`](src/schemes) | `poulpy-ckks` (CKKS), `poulpy-bin-fhe` (blind rotation, circuit bootstrapping) and `poulpy-gbfv` (bootstrapping) |
| [`blas`](src/blas) | `poulpy-blas` encrypted matrix operations on one `d x d` block: `blas_matmul` by a dense and by a replicated right factor, `blas_matmul_pt_right` and `blas_matmul_pt_left` under `Diagonal` and `Jkls`, `blas_transpose`, `blas_sum_rows`, `blas_sum_cols` and `blas_rotate_rows` of a replicated grid, `blas_matvec_pt` of a vector, resident and streamed, `blas_matvec_diagonal`, resident and streamed, and `blas_append_row_diagonal` of a diagonal ciphertext, `blas_grid_to_vector` of a grid's row, resident |
| [`libm`](src/libm) | `poulpy-libm` function plans on one ciphertext: `ckks_exp`, `ckks_log`, `ckks_pow` |
| [`vhe`](src/vhe.rs) | the cost of a trace of `poulpy-vhe`, behind the `vhe` feature: `glwe_keyswitch` on a backend, and on its capturing backend into a trace that keeps values, carries or sums |
| [`heap`](src/heap.rs) | a counting global allocator: the bytes held and their high-water mark |

Each of `hal`, `core`, `schemes`, `blas` and `libm` has its own `params` submodule (e.g.
[`hal::params`](src/hal/params.rs)) holding that layer's sweep-parameter
structs and `default_bench_params_*` builders, so every backend sweeps the
same reasonable defaults.

## Using it from a backend crate

For a backend implementing the full HAL/core/CKKS/bin-fhe surface, add
`poulpy-bench` as a dev-dependency and register the ready-made `bench_*`
functions directly in `criterion_group!` — each layer's `suites` module
(`hal::suites`, `core::suites`, `schemes::suites`, `libm::suites`, and `blas::suites` for the
BLAS layer, see [below](#blas-benchmarks)) exposes them for all three tiers:

- `bench_hal_ckks`/`bench_hal_binfhe`, `bench_core_ckks`/`bench_core_binfhe`,
  `bench_ckks`, `bench_binfhe` (top of each `suites` module): the **full**
  tier — every op in that layer.
- `suites::standard::{bench_hal_ckks, bench_hal_binfhe, ...}`: the
  **standard** tier — a smaller, representative cross-section of ops.
- `suites::light::{...}`: same shape as `standard`, but sweeps a single set of params.


These functions enable a backend to build a complete benchmark binary with just a few
lines of code:

```rust
use criterion::{criterion_group, criterion_main};
use poulpy_bench::core::suites::{bench_core_binfhe, bench_core_ckks};
use poulpy_bench::hal::suites::{bench_hal_binfhe, bench_hal_ckks};
use poulpy_bench::schemes::suites::{bench_binfhe, bench_ckks};
use poulpy_bin_fhe::blind_rotation::CGGI;

use my_backend_crate::{FftBackend, NttBackend};

criterion_group! {
    name = benches;
    config = poulpy_bench::criterion_config();
    targets =
     bench_hal_ckks::<NttBackend>,
     bench_hal_binfhe::<FftBackend>,
     bench_core_ckks::<NttBackend>,
     bench_core_binfhe::<FftBackend>,
     bench_ckks::<NttBackend>,
     bench_binfhe::<FftBackend, CGGI>
}

criterion_main!(benches);
```

See [`backends/poulpy-cpu-portable/benches`](../../backends/poulpy-cpu-portable/benches) — or any of
`poulpy-cpu-avx`/`-avx512`/`-arm`'s `benches/` — for the complete, minimal
`full.rs` / `standard.rs` / `light.rs` binaries this produces.

### Composing your own tables

The crate exposes a deeper API than the `bench_*` functions, so a backend can compose its
own tables of `BenchOp`s and call `bench_ops` directly. For example, a backend that
implements the HAL but not the core layer can still benchmark the HAL ops it supports, and
a backend that implements only a subset of the HAL can still benchmark the ops it
supports. A backend can also filter, reorder, or extend the tables before passing them to
`bench_ops`.

```rust
use std::marker::PhantomData;

use criterion::{Criterion, criterion_group, criterion_main, measurement::WallTime};
use poulpy_bench::{bench_ops, hal::{params::default_bench_params_hal, suites::vec_znx_ops}};

fn hal<BE: MyBackendBound>(c: &mut Criterion<WallTime>) {
    bench_ops(PhantomData::<BE>, &vec_znx_ops::<BE, WallTime>(), default_bench_params_hal(), c);
}

criterion_group!(benches, hal::<MyBackend>);
criterion_main!(benches);
```

## Running benchmarks

Bench binaries live in the backend crate, not here, and are usually gated
behind feature flags for the layers they exercise (so a partial-support
backend doesn't need to compile ops it can't run). Run them with
`cargo bench -p <backend-crate> --bench <binary>`, enabling whatever
features the binary needs.

For example, the `poulpy-cpu-portable` backend ships three binaries — `full` (every op, full
parameter grid), `standard` (a representative cross-section), and `light`
(a single-parameter test). All three require the `enable-ckks` and `enable-bin-fhe` features
(which pull in `enable-core`):

```sh
# Everything in the standard suite
cargo bench -p poulpy-cpu-portable --bench standard --features enable-ckks,enable-bin-fhe

# The full grid — long running; only do this when you mean it
cargo bench -p poulpy-cpu-portable --bench full --features enable-core,enable-ckks,enable-bin-fhe
```

### Running a subset: layer or op filters

Criterion treats any trailing arguments after `--` as a filter matched
against the benchmark's full id (`<backend>/<layer>/<op name>/<params>`), so
you can scope a run to one layer, backend, or op by passing a matching
prefix or substring. `--list` (optionally combined with a filter) prints the matching ids
without running them.

```sh
# Only the HAL layer, on the NTT4x30Portable backend
cargo bench -p poulpy-cpu-portable --bench standard --features enable-ckks,enable-bin-fhe -- "NTT4x30Portable/hal"

# One op, across every backend/layer that has it
cargo bench -p poulpy-cpu-portable --bench standard --features enable-ckks,enable-bin-fhe -- "vec_znx_add"

# See what a filter would run, without running it
cargo bench -p poulpy-cpu-portable --bench standard --features enable-ckks,enable-bin-fhe -- --list "core"
```

### Summing key switches

The AVX and AVX-512 `keyswitch_dft_sum` binaries compare `core/glwe_keyswitch_dft_sum`
with `core/glwe_keyswitch_dft_sum_composed`, one overwrite followed by fifteen additions.
Each uses sixteen independent rank-one inputs and prepared keys with one row, two limbs
per digit and 31 limbs per key column. The runner compares all normalized accumulator
limbs before timing. The larger point holds about 1 GiB of prepared keys at once.

```sh
# Check both variants once at the small degree on AVX2.
RUSTFLAGS="-C target-cpu=native" cargo bench -p poulpy-cpu-avx --features enable-rayon \
  --bench keyswitch_dft_sum -- 'NTT4x30Avx/core/glwe_keyswitch_dft_sum.*n=1024,' --test

# Time both variants at the large degree on sixteen Rayon workers.
RUSTFLAGS="-C target-cpu=native" RAYON_NUM_THREADS=16 cargo bench -p poulpy-cpu-avx --features enable-rayon \
  --bench keyswitch_dft_sum -- 'NTT4x30AvxRayon/core/glwe_keyswitch_dft_sum.*n=65536,' --quick
```

For AVX-512 use `poulpy-cpu-avx512` and the filters `NTT4x30Avx512/` or
`NTT4x30Avx512Rayon/`. The sixteen-switch workload is a standalone measurement.
The current `n16_d35_k685_p19_s2c_ffr_ci_subring` bootstrap uses eight switching groups.

### GBFV bootstrapping

`schemes::suites::bench_gbfv_bootstrapping::<BE, S>` benchmarks GBFV ring and field
bootstrapping at an `N = 2^14` parameter set of `poulpy-gbfv`, named by the marker `S`
(`GBFVN14Base2K17Set`, or `GBFVN14Base2K47Set` on an NTT backend; ids end in `,params=` and the set's name), each without
a schedule and on the schedule preset of the set (`schedule=off`, `schedule=on`), and each step of each on the input the
bootstrapping computes for it (`step=stc2`, `step=mod_raise`, ...): `gbfv_bootstrap`
(`variant=ring`, `variant=field`), `gbfv_linear_transformation_eval`, `gbfv_mod_raise`,
`gbfv_scaled_trace_assign` and `gbfv_eval_poly`. A bootstrapping checks its first call
decrypts to the expected slots and prints its noise budget before timing. It runs under
`gbfv_criterion_config` (ten samples) from the `gbfv_bootstrapping` binary of every backend crate
(feature `enable-gbfv`), the NTT backends on `GBFVN14Base2K47Set` and the FFT64 ones on `GBFVN14Base2K17Set`;
`bench_gbfv_bootstrapping_with_client::<BE, BC, S>` keeps the secret on a client backend, and
the GPU binary also times graph replays (`gbfv_bootstrap_replayed`):

```sh
cargo bench -p poulpy-cpu-rayon --features enable-gbfv --bench gbfv_bootstrapping -- 'FFT64PortableRayon/'
```

### CKKS bootstrapping presets

`schemes::suites::bench_ckks_bootstrapping` benchmarks every preset in
`poulpy_ckks::presets::bootstrapping::all()`, including
`n15_d35_k180_p18_c2s` (four recovered levels, 18-bit minimum precision)
and the logN16 presets. The reference, AVX and AVX-512 `full` binaries register this runner.
Each preset runs twice: as defined, and with the keys of power-of-two rotations only (`BootstrappingPreset::with_power_of_two_keys`), labelled with a `+pow2` suffix (`n16_d35_k685_p19_s2c_ffr_ci_subring+pow2`).
A filter on a preset name selects both.
Each row of `poulpy_ckks::test_suite::presets::replicated_presets` follows, once, at its own radix, on a backend whose model selects at least that radix for every preset of the full layout (the NTT backends),
its id marked with its maps, batch, period and output `k` (`n14_d20_k109_p22_s2c[dense,k=16,R=16,output_k=109]`).
Each case checks the precision of its first call against the preset's advertised minimum, if it advertises one, before timing it.
`schemes::suites::bench_ckks_bootstrapping_with_client::<BE, BC>` runs the same cases on `BE` with the
secret, keys and ciphertexts of a client backend `BC`, for an evaluating backend that generates no keys;
it times the bootstrap on `BE` to completion.
`schemes::suites::bench_ckks_bootstrapping_replayed_with_client::<BE, BC>` times instead the replays of a
bootstrap recorded once through the closure the backend passes, after checking a first rerun, in the group `ckks_bootstrapping_replayed`
with the same ids. The GPU `bootstrapping` binary registers both.

```sh
# List the logN15 cases without allocating bootstrapping keys
cargo bench -p poulpy-cpu-portable --bench full --features enable-core,enable-ckks,enable-bin-fhe -- n15_d35_k180_p18_c2s --list

# Run the logN15 preset on the portable NTT backend, with both key sets
cargo bench -p poulpy-cpu-portable --bench full --features enable-core,enable-ckks,enable-bin-fhe -- 'NTT4x30Portable/ckks/ckks_bootstrapping/n15_d35_k180_p18_c2s'

# Run n16_d35_k685_p19_s2c_ffr_ci_subring with the keys of power-of-two rotations only
cargo bench -p poulpy-cpu-portable --bench full --features enable-core,enable-ckks,enable-bin-fhe -- 'NTT4x30Portable/ckks/ckks_bootstrapping/n16_d35_k685_p19_s2c_ffr_ci_subring\+pow2'

# Time the default key set of the same preset on sixteen AVX2 Rayon workers.
RUSTFLAGS="-C target-cpu=native" RAYON_NUM_THREADS=16 cargo bench -p poulpy-cpu-avx \
  --features enable-rayon,enable-ckks,enable-bin-fhe --bench full -- \
  'NTT4x30AvxRayon/ckks/ckks_bootstrapping/n16_d35_k685_p19_s2c_ffr_ci_subring\(' --quick
```

### libm benchmarks

`libm::suites` benchmarks `poulpy-libm` on NTT backends, on one ciphertext at radix `base2k` 52 and scale `log_delta = 40`: `ckks_exp` and `ckks_log` of plans on `[0.5, 1.5]`, and `ckks_pow` of a plan for bases in `[0.5, 1.5]` and exponents in `[-1, 1]`, all at default options.
The sweep is over the ring degree: light `2^14`, standard `2^13`, `2^14` and `2^15`, full adds `2^16`.

A runner builds its point once: the plan on a host module, transferred to the backend, the tensor key, an input and a destination filled on the backend at the width the plan needs, and the scratch its `*_tmp_bytes` reports.
The timed circuit does not depend on the slot values, so the inputs are uniform fills and no precision is checked.
The tier binaries register `bench_libm::<Ntt>` in their main group.

```sh
# The light tier of the libm layer only
cargo bench -p poulpy-cpu-portable --bench light --features enable-ckks,enable-bin-fhe -- libm
```

### Trace benchmarks

`vhe` benchmarks what a proof costs the computation it proves: the key switch of `poulpy-core` with no trace, then on the capturing backend of `poulpy-vhe`, into a trace of each kind.
The key switches are of rank 1 under digits of whole limbs, at six limbs of 17 bits (`bench_glwe_keyswitch_traced_narrow`), a radix every backend has, and at limbs of 52 bits up to degree `2^16` (`bench_glwe_keyswitch_traced_wide`), where a sum is a wide word on every limb.
A backend crate registers them in its `captured` binary.

```sh
cargo bench -p poulpy-cpu-portable --bench captured --features enable-vhe-bench
```

Compare all four groups at the same parameters in a single run. The backend can use its fused product step to write requested rounding witnesses.

### BLAS benchmarks

`blas::suites` benchmarks `poulpy-blas` on NTT backends, on one `d x d` block per operand, at radix `base2k` 52, `k` 208
and scales `log_delta = p = 40`:

| Operation | Variant |
|---|---|
| `blas_matmul` | a dense right factor, distinct matrices per matrix slot (not run where one matrix fills the slots) |
| `blas_matmul_replicated` | a replicated right factor, one matrix whose compact encryption proves it |
| `blas_matmul_pt_right_diagonal`, `blas_matmul_pt_right_jkls` | one public matrix shared by the batch, on the right |
| `blas_matmul_pt_left_diagonal`, `blas_matmul_pt_left_jkls` | one public matrix shared by the batch, on the left |
| `blas_transpose` | |
| `blas_sum_rows` | distinct matrices per matrix slot (not run where one matrix fills the slots) |
| `blas_sum_rows_replicated` | one matrix whose compact encryption proves it, summed with no projection |
| `blas_sum_cols` | the batch's matrices |
| `blas_rotate_rows_replicated` | by one row, one matrix whose compact encryption proves it, a rotation at no scale |
| `blas_matvec_pt_resident`, `blas_matvec_pt_streamed` | a `d x d` public matrix by one ciphertext of `d` entries at stride `N / (2d)`, the operand prepared or streamed |
| `blas_matvec_diagonal_resident`, `blas_matvec_diagonal_streamed` | a diagonal ciphertext of the diagonals `0..d` over the slots, three rows appended, by a whole ciphertext, prepared once or each diagonal at its use |
| `blas_append_row_diagonal` | one row into that matrix, by a mask of one slot |
| `blas_grid_to_vector_resident` | row 1 of the first matrix of a one-block grid through the identity, prepared at the cost-optimal BSGS giant step, into `d` contiguous slots |

The sweep is over the ring degree `N` and the block dimension `d`, which fill the `N / 2` slots with `N / (2 d^2)`
matrices: light `(2^14, 64)`; standard `(2^13, 32)`, `(2^14, 64)`, `(2^15, 128)`; full adds `(2^15, 64)`, `(2^16, 64)`
and `(2^16, 128)`.

A runner builds its point once, since Criterion calls it again for every sample: only the rotation keys the operation
looks up (and the tensor key of `blas_matmul`), the encrypted inputs, the context or the public operand, and the scratch
its `*_tmp_bytes` reports. Before timing, it checks `base2k` against the operation's radix helper at 128 failure bits,
runs the call once, decrypts and asserts every entry within `blas::matmul::error_bound` of the cleartext, and prints
the measured error in a `PRECISION` line. The group runs under `blas_criterion_config()`, ten samples.

A backend binary registers the group next to its main one, behind its `enable-blas` feature:

```rust
#[cfg(feature = "enable-blas")]
criterion_group! {
    name = blas_benches;
    config = poulpy_bench::blas_criterion_config();
    targets = bench_blas::<Ntt>
}

#[cfg(not(feature = "enable-blas"))]
criterion_main!(benches);
#[cfg(feature = "enable-blas")]
criterion_main!(benches, blas_benches);
```

```sh
# The light tier of the BLAS group only
cargo bench -p poulpy-cpu-portable --bench light --features enable-ckks,enable-bin-fhe,enable-blas -- blas
```

Memory: a point holds its context, keys and operands at once, and its rotation keys, tens of MB each at `N = 2^15`
and `2^16`, dominate. The key set of `blas_matmul` is 125 keys at `(2^13, 32)`, about 250 at `d = 64`, 381 at
`(2^15, 128)` and 509 at `(2^16, 128)`; the process peaks at about 11 GB at `(2^15, 128)` and 28 GB at `(2^16, 128)`, so
the full tier needs a host sized for that. The keys of one point are freed before the next is built.

### BLAS at large blocks

`blas::scale` checks `poulpy-blas` at large blocks, `d = 128` on `N = 2^15` and `2^16`, on grids of many blocks. One
product at an inner dimension of 112 blocks takes minutes, so nothing runs under Criterion: the harness-free bench
`blas_scale` of `poulpy-cpu-avx512` calls each function once.

- `max_base2k_table::<BE, Rg>` prints a `MAX_BASE2K` line per product by a public matrix (`32x48`, `32x32`, `32x224`
  and `112x32` blocks) on each public side, with the radix every `BlasPtAlgorithm` allows at 128 failure bits on the
  ring `Rg`, and one for the product of two ciphertext blocks. It reads layouts only, on any backend with a `MaxBase2k`
  model; the binary calls it once per ring for FFT64, NTT4x30 and NTT3x42 IFMA.
- `validate::<BE>` runs, on NTT backends, the products by public matrices at inner dimension 112 under every algorithm
  and 32 under `Diagonal`, the product of two ciphertext blocks through operands prepared under every mix of hints,
  and the row, column and batch sums over 32 blocks. Each prints `PRECISION`, `SCRATCH` (before the scratch is
  allocated), `TIME` (with the heap the call allocates) and `HEAP` lines (the heap a prepared operand holds and the most
  its preparation held), the heap read from `heap::Counting`, which the binary installs as its global allocator. It
  returns the checks whose result left `blas::matmul::error_bound` (times `sqrt(32)` for the row and column sums,
  which add the noises of 32 blocks) or whose radix fell below `base2k`, and the binary panics after the last backend
  if there is any.

Labels read `<backend>/blas/<check>/<params>`, `<backend>/blas/max_base2k/<params>` for the tables, the backend
written `<backend><ConjugateInvariant>` for a table on the conjugate-invariant ring.

Arguments not starting with `--` select the tables and checks whose label holds one of them, and a `!word` leaves out
those holding `word`:

```sh
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=+avx2,+fma,+avx512f,+avx512ifma,+avx512vl,+bmi2,+adx"
FEATURES=enable-avx512f,enable-blas,enable-ifma
# Every table and check
cargo bench --target x86_64-unknown-linux-gnu -p poulpy-cpu-avx512 --features $FEATURES --bench blas_scale
# The radix tables only
cargo bench --target x86_64-unknown-linux-gnu -p poulpy-cpu-avx512 --features $FEATURES --bench blas_scale -- max_base2k
# The right product at inner dimension 112 on the IFMA backend
cargo bench --target x86_64-unknown-linux-gnu -p poulpy-cpu-avx512 --features $FEATURES --bench blas_scale -- 'NTT3x42Ifma/blas/pt_right_diagonal/1x112'
# Everything but the masked products at N = 2^16
cargo bench --target x86_64-unknown-linux-gnu -p poulpy-cpu-avx512 --features $FEATURES --bench blas_scale -- \
    '!jklsstored/1x112*112x1/(n=65536' '!jklsgalois/1x112*112x1/(n=65536'
```

Memory at `K = 112`: prepared public matrices hold from 116 MiB (`Diagonal`, right) to 14 GiB (`Jkls` right,
`JklsStored` left) at `N = 2^15`, and a left `Diagonal` operand, of full-length diagonals, 7 GiB at `2^15` and 21 GiB
at `2^16`.
The masked products (`JklsStored`, `JklsGalois`) stream each unit a source block at a time: the call holds one source
block's `d` terms (`2d - 1` on the left), in coefficient and transform-domain form, at most 646 MiB beyond its scratch
on the right and 1.2 GiB on the left at `N = 2^15` (`NTT4x30Avx512/blas/pt_{right,left}_jklsgalois/1x112*112x1`).

## Normalization sweep

`hal::params::default_bench_params_normalize()` covers input and output bases
`{17, 19, 21, 50, 51}`, offsets `{-a_base2k, 0, 1, a_base2k}`, equal input/output
sizes `{4, 8, 16}`, and ring degrees `{4096, 65536}`, with one column, plus the rank-1 key
switching shape: degree 4096, two columns, base 52, `k = 108`, sources of 3 and 4 limbs
into 3 (rows ending in `drop=48` and `drop=48/a_size=4`), and one many-limb row: degree 16384,
32 limbs, base 50 (`16384x(1x32)`). The Criterion
runners `runner_vec_znx_normalize_sweep` and
`runner_vec_znx_big_normalize_sweep` accept these parameters.

`hal::suites::bench_normalization` also sweeps `vec_znx_gadget_decompose` over the 27-limb key-switch
columns of a bootstrap at radix 53, whole-limb and off a limb, at degrees `{4096, 8192, 16384, 65536}`
(`default_bench_params_gadget_decompose`, ids ending in `base2k=53/k_digit=..`), through
`runner_vec_znx_gadget_decompose`.

The `normalize` benchmark compares small and big normalization on FFT64 and
NTT4x30, with reference and AVX2 backends, over every point of
`default_bench_params_normalize`. Input generation
and allocation happen outside the timed loop, using the documented input bounds.

```bash
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo bench \
  -p poulpy-cpu-avx --features enable-avx --bench normalize
```

Append `-- 'k=17->19/offset=0'` to select a cross-base conversion, or
`-- --list` to list cases. Results use Criterion's standard reports and baselines.
