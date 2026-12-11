# 🐙 Poulpy-CPU-AVX512

**Poulpy-CPU-AVX512** is a Rust crate that provides **AVX-512 accelerated CPU backends for Poulpy**.

It exposes six serial and Rayon backend variants behind layered Cargo features:

- **`FFT64Avx512`** — f64 complex-FFT backend, gated on `enable-avx512f`. Combines AVX-512F REIM butterflies with AVX2+FMA REIM4 vector-matrix kernels (the AVX2+FMA form has shorter dependency chains and benches at parity with or ahead of the AVX-512F variant across ring sizes 2^10..2^16). Requires AVX-512F + AVX2 + FMA at runtime; AVX2/FMA are implied by AVX-512F on real hardware but verified explicitly at module creation.
- **`NTT4x30Avx512`** — Q120 NTT backend (CRT over four ~30-bit primes), gated on `enable-avx512f` (requires AVX-512F only). Targets AVX-512F-capable CPUs without IFMA (Skylake-X, Cascade Lake, KNL, Zen 4 SKUs without IFMA).
- **`NTT4x30Avx512Rayon`** — Rayon-scheduled `NTT4x30Avx512`, gated on `enable-rayon`.
- **`NTT3x42Ifma`** — Q126 NTT backend (CRT over three ~42-bit primes), gated on `enable-ifma`. The post-iNTT 3-prime CRT-to-i128 reconstruction is an AVX-512 IFMA kernel that runs Garner reduction and accumulates the result in base-2^52 limbs. Requires AVX-512F + AVX-512-IFMA + AVX-512VL.

`enable-rayon` also exposes `FFT64Avx512Rayon` and, with `enable-ifma`, `NTT3x42IfmaRayon`.

`enable-ifma` implies `enable-avx512f`, so enabling IFMA builds all three backends.

This crate implements the Poulpy HAL extension traits and can be used by:

- [`poulpy-hal`](../../poulpy-hal)
- [`poulpy-core`](../../poulpy-core)
- [`poulpy-ckks`](../../schemes/poulpy-ckks) (backend wiring opt-in via `enable-ckks`)
- [`poulpy-blas`](../../libs/poulpy-blas) (backend wiring opt-in via `enable-blas`, which implies `enable-ckks`)
- [`poulpy-gbfv`](../../schemes/poulpy-gbfv) (backend wiring opt-in via `enable-gbfv`, with the encoding kernels of `poulpy-cpu-portable`)
- [`poulpy-bin-fhe`](../../schemes/poulpy-bin-fhe) (backend wiring opt-in via `enable-bin-fhe`; its parity and reference suites are instantiated here with `bin_fhe_parity_test_suite!` and `bin_fhe_reference_test_suite!`)

## 🚩 Safety and Requirements

To avoid illegal hardware instructions (SIGILL) on unsupported CPUs, the backends are **opt-in** and **only build when explicitly requested**.

| Feature | CPU target features required |
|---------|------------------------------|
| `enable-avx512f` (builds `FFT64Avx512` and `NTT4x30Avx512`) | `AVX512F` (AVX2 + FMA implied by AVX-512F; checked at runtime by `FFT64Avx512`) |
| `enable-rayon` (adds `FFT64Avx512Rayon` and `NTT4x30Avx512Rayon`) | Same as `enable-avx512f` |
| `enable-ifma` (additionally builds `NTT3x42Ifma`) | `AVX512F` + `AVX512IFMA` + `AVX512VL` |

If a feature is enabled but the target does not provide the required capabilities, the build **fails immediately with a clear error message**, rather than generating invalid binaries.

When neither feature is enabled, this crate compiles as an empty shell. That keeps the workspace portable on hosts such as macOS ARM, but code that imports AVX-512 backend types must enable the matching feature.

## ⚙️ Building

For the AVX-512F-only `FFT64Avx512` and `NTT4x30Avx512` backends:

```bash
RUSTFLAGS="-C target-feature=+avx512f" cargo build --features enable-avx512f
```

For all three backends (AVX-512F + IFMA):

```bash
RUSTFLAGS="-C target-feature=+avx512f,+avx512ifma,+avx512vl" \
cargo build --features enable-ifma
```

On a host that natively supports the required instructions, `target-cpu=native` also works:

```bash
RUSTFLAGS="-C target-cpu=native" \
cargo build --features enable-ifma
```

### Running an example

```bash
RUSTFLAGS="-C target-feature=+avx512f,+avx512ifma,+avx512vl" \
cargo run --example <name> --features enable-ifma
```

### Running benchmarks

```bash
RUSTFLAGS="-C target-feature=+avx512f,+avx512ifma,+avx512vl" \
cargo bench -p poulpy-cpu-avx512 --bench standard --features enable-ifma,enable-ckks,enable-bin-fhe
```

### Running Tests

```bash
RUSTFLAGS="-C target-feature=+avx512f" \
cargo test -p poulpy-cpu-avx512 --features enable-avx512f
```

To include CKKS backend wiring and IFMA in the AVX-512 test build:

```bash
RUSTFLAGS="-C target-feature=+avx512f,+avx512ifma,+avx512vl" \
cargo test -p poulpy-cpu-avx512 --features enable-ifma,enable-ckks
```

CI uses `.github/scripts/test-backend.sh` to compile and run the selected
contracts separately. On hosts without the required instructions, SDE runs HAL
and core contracts with `POULPY_TEST_EMULATED=1`: ordinary HAL degrees are capped
at 256 and core degrees at 64. Explicit large-degree HAL sweeps are excluded in
that mode; focused tensor cases retain both specialized degrees, 32,768 and
65,536. Statistical sampling fixtures keep their original sizes. A second step,
under its own execution budget, runs the BLAS parity of each serial backend type
once, in `f64` (`test-backend.sh test avx512 emulated blas`). Native runs keep the original
sweep sizes, CKKS coverage and every BLAS test.

To measure actual AVX-512 emulation on an AVX-512-capable host, add
`-force_emulate skx -force_emulate icl` to the SDE runner. `-icl` alone may execute
host-supported instructions natively.
Test execution is limited to twelve minutes, under SDE and natively.
Cold compilation is timed separately.

## Basic Usage

```rust
use poulpy_cpu_avx512::{FFT64Avx512, NTT4x30Avx512};
use poulpy_hal::{api::ModuleNew, layouts::Module};

let log_n: usize = 10;

// f64 FFT backend (AVX-512F)
let module: Module<FFT64Avx512> = Module::<FFT64Avx512>::new(1 << log_n);

// Q120 NTT backend (AVX-512F, CRT over four ~30-bit primes)
let module: Module<NTT4x30Avx512> = Module::<NTT4x30Avx512>::new(1 << log_n);
```

With `enable-rayon`, use `NTT4x30Avx512Rayon` in the same APIs for crate-owned parallel scheduling.

With `enable-ifma`, `NTT3x42Ifma` is also available:

```rust
use poulpy_cpu_avx512::NTT3x42Ifma;
use poulpy_hal::{api::ModuleNew, layouts::Module};

let log_n: usize = 10;
// Q126 NTT backend (AVX-512-IFMA, CRT over three ~42-bit primes)
let module: Module<NTT3x42Ifma> = Module::<NTT3x42Ifma>::new(1 << log_n);
```

Each backend is usable anywhere Poulpy expects a backend type in the HAL/core/CKKS/bin-FHE layers.

## 🤝 Contributors

To implement your own Poulpy backend (SIMD or accelerator):

1. Define a backend struct and implement the `Backend` trait from `poulpy-hal`.
2. Implement each required HAL OEP method and inherit or override its derived defaults.
3. Implement the core `*Impl` traits, or use family macros to select reference algorithms and derived defaults.
4. Optionally, do the same for `poulpy-ckks` behind a backend-owned `enable-ckks` feature: the umbrella `impl_ckks_reference_full!` selects every family serving both rings (`poulpy_cpu_portable::impl_cpu_ckks_defaults!` adds the encoding), the backend adds each standard-only and cross-ring family (the ring maps, the fold) with its own `impl_<family>_reference_full!` or, for a family of derived defaults only, `impl_<family>_derived_full!`, and an overriding backend writes that family's `*Impl` and registers the others individually; an override of a family serving both rings is written for both rings, generic over the ring or for one ring beside the macro's `($be, $ring)` arm for the other.

Use either a family macro or a handwritten implementation of the same core
`*Impl` trait. Reference helpers remain callable for methods you forward, while
derived defaults reuse selected backend operations. Validate the resulting
backend with the shared conformance tests; the [core backend guide](../../poulpy-core/docs/core-contracts.md)
describes the contracts and test setup.

Your backend will automatically integrate with the backend-generic layers:

* `poulpy-hal`
* `poulpy-core`
* `poulpy-ckks`

No modifications to those crates are required — the HAL provides the extension points. Only operations that need a faster implementation require explicit overrides, and each override is validated by the parity test against an attested backend (attestation is transitive back to `reference`: the portable backend runs it directly, and your backend may test against the portable backend or against any backend already attested), correct only when that test passes; everything else runs the `reference` layer, which is the implementation.

---

For questions or guidance, feel free to open an issue or discussion in the repository.

## Binary-FHE integration

`enable-bin-fhe` selects the binary-FHE reference circuits and registers the
complete paired and same-backend lifecycle suites. Backend opt-in and test
registration share one declaration in `src/bin_fhe_impl.rs`. Custom operations
implement the binary-FHE `*Impl` contracts, including their scratch queries.
Enable `enable-ifma` as well to select this accelerated backend; `enable-rayon` adds its parallel variants.

```sh
RUSTFLAGS="-C target-feature=+avx2,+fma,+avx512f,+avx512dq,+avx512bw,+avx512vl,+avx512ifma" cargo test -p poulpy-cpu-avx512 --features enable-ifma,enable-rayon,enable-bin-fhe bin_fhe_parity
```

CI executes binary-FHE when native hardware is available. The Intel SDE fallback runs HAL/core and BLAS parity only.
