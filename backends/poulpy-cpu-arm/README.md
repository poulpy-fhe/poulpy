# 🐙 Poulpy-CPU-ARM

**Poulpy-CPU-ARM** is a Rust crate that provides a **NEON / ASIMD accelerated CPU backend for Poulpy**, targeting AArch64 (Apple Silicon, Neoverse, …).

This backend implements the Poulpy HAL extension traits and can be used by:

- [`poulpy-hal`](../../poulpy-hal)
- [`poulpy-core`](../../poulpy-core)
- [`poulpy-ckks`](../../schemes/poulpy-ckks) (backend wiring opt-in via `enable-ckks`)
- [`poulpy-blas`](../../libs/poulpy-blas) (backend wiring opt-in via `enable-blas`, which implies `enable-ckks`)
- [`poulpy-gbfv`](../../schemes/poulpy-gbfv) (backend wiring opt-in via `enable-gbfv`, with the encoding kernels of `poulpy-cpu-portable`)

## 🚩 Safety and Requirements

To avoid illegal hardware instructions on non-AArch64 CPUs, this backend is **opt-in** and **only builds when explicitly requested**.

| Requirement | Status |
|------------|--------|
| Cargo feature flag | `--features enable-neon` **must be enabled** |
| CPU architecture | `aarch64` |
| CPU target features | NEON / ASIMD (part of the AArch64 architectural baseline) |

If `enable-neon` is enabled but the target is not `aarch64`, the build **fails immediately with a clear error message** (`compile_error!` in `lib.rs`), rather than generating invalid binaries.

When `enable-neon` is **not** enabled, this crate is simply skipped and Poulpy automatically falls back to the portable `poulpy-cpu-portable` backend. This ensures that Poulpy's workspace remains portable on x86 hosts and CI runners.

## ⚙️ Building with the NEON backend enabled

NEON / ASIMD is part of the AArch64 baseline, so no `RUSTFLAGS` target-feature flag is required:

```bash
cargo build --features enable-neon
```

### Running an example

```bash
cargo run --example <name> --features enable-neon
```

### Running benchmarks

```bash
cargo bench -p poulpy-cpu-arm --bench standard --features enable-neon,enable-ckks,enable-bin-fhe
```

### Running tests

```bash
cargo test -p poulpy-cpu-arm --features enable-neon
```

To include CKKS and Rayon backend wiring in the NEON test build:

```bash
cargo test -p poulpy-cpu-arm --features enable-neon,enable-rayon,enable-ckks
```

The required `neon` job in [the CI workflow](../../.github/workflows/ci.yml) runs the
full backend suite on native AArch64 for every push and pull request, including
CKKS and both Rayon backends. For additional emulator validation, manually run
the workflow with `run_neon_qemu` enabled. This opt-in `neon_hal` job cross-compiles
HAL and core contract tests for `aarch64-unknown-linux-gnu` and executes them under QEMU on an x86
runner. It must pass when requested; routine CI skips it. Use native hardware
for benchmarks.

## Basic Usage

This crate exposes two NEON-accelerated backends and Rayon-scheduled variants of both:

```rust
use poulpy_cpu_arm::{FFT64Neon, FFT64NeonRayon, NTT4x30Neon, NTT4x30NeonRayon};
use poulpy_hal::{api::ModuleNew, layouts::Module};

let log_n: usize = 10;

// f64 FFT backend (NEON)
let module: Module<FFT64Neon> = Module::<FFT64Neon>::new(1 << log_n);

// NTT backend (NEON, CRT over four ~30-bit primes)
let module: Module<NTT4x30Neon> = Module::<NTT4x30Neon>::new(1 << log_n);

// Rayon variants use the same NEON kernels with backend-owned scheduling
let module: Module<FFT64NeonRayon> = Module::<FFT64NeonRayon>::new(1 << log_n);
let module: Module<NTT4x30NeonRayon> = Module::<NTT4x30NeonRayon>::new(1 << log_n);
```

The serial backends require `enable-neon`; the Rayon variants additionally require `enable-rayon`. All four are usable anywhere Poulpy expects a backend type in the HAL/core/CKKS/bin-FHE layers.

## Numerical contract

- Integer operations (`Znx*`, `I128BigOps`) are bit-exact against `poulpy-cpu-portable`. The NTT4x30 transform domain uses a packed `u32` layout that differs from the portable one in bytes, and agrees with it in the residues it holds.
- FFT-domain operations (`ReimArith`, `Reim4*`, `I64Ops`, `ReimFFTExecute`) match the reference within ULP tolerance — NEON kernels use FMA where the scalar reference does not.

See `poulpy-hal/docs/backend_safety_contract.md` for the full backend contract.

## 🤝 Contributors

To implement your own Poulpy backend (SIMD or accelerator):

1. Define a backend struct and implement the `Backend` trait from `poulpy-hal`.
2. Implement each required HAL OEP method and inherit or override its derived defaults.
3. Implement the core `*Impl` traits, or use family macros to select reference algorithms and derived defaults.
4. Optionally, do the same for `poulpy-ckks` behind a backend-owned `enable-ckks` feature: the umbrella `impl_ckks_reference_full!` selects every family serving both rings (`poulpy_cpu_portable::impl_cpu_ckks_defaults!` adds the encoding), the backend adds each standard-only and cross-ring family (the ring maps, the fold) with its own `impl_<family>_reference_full!` or, for a family of derived defaults only, `impl_<family>_derived_full!`, and an overriding backend writes that family's `*Impl` and registers the others individually.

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
Enable `enable-neon` as well to select this accelerated backend; `enable-rayon` adds its parallel variants.

```sh
cargo test -p poulpy-cpu-arm --features enable-neon,enable-rayon,enable-bin-fhe bin_fhe_parity
```
