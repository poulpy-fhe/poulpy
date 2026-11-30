# 🐙 Poulpy-CPU-Portable

**Poulpy-CPU-Portable** is the **portable CPU backend for Poulpy**.

It implements the Poulpy HAL extension traits without requiring SIMD or specialized CPU instructions, making it suitable for:

- all CPU architectures (`x86_64`, `aarch64`, `arm`, `riscv64`, …)
- development machines and CI runners
- environments without AVX or other advanced SIMD support

This backend integrates transparently with:

- `poulpy-hal`
- `poulpy-core`
- `poulpy-ckks`
- `poulpy-bin-fhe`

---

## When is this backend used?

The FFT64 and NTT4x30 portable HAL backends are always available and require **no compilation flags and no CPU features**.

It is automatically selected when:

- the project does not request an optimized backend, or
- the target CPU does not support the requested SIMD backend (e.g., AVX), or
- portability and reproducibility are more important than raw performance.

No additional configuration is required to use it.

Higher-level backend wiring is feature-gated:

- `enable-core` wires the portable backends into the `poulpy-core` reference implementations.
- `enable-ckks` wires the portable backends into the `poulpy-ckks` reference implementations and also enables core support.
- `enable-blas` wires the portable backends into the `poulpy-blas` reference implementations and also enables CKKS support.
- `enable-gbfv` registers the `poulpy-gbfv` encoding and grid hooks and every reference and derived family (`impl_gbfv_reference_full!`) on `FFT64Portable` and `NTT4x30Portable` and also enables core support.
- `enable-test-suite` ships controlled-sampling comparison adapters, for encryption parity against backends whose sampling streams differ from the host sampler. Those adapters answer from a controlled-sampling scope and panic outside one, so enable this from `[dev-dependencies]` only, never in a shipping build.

Useful test commands:

```sh
# HAL tests
cargo test -p poulpy-cpu-portable

# Core conformance tests on FFT64Portable and NTT4x30Portable
cargo test -p poulpy-cpu-portable --features enable-core

# CKKS conformance tests on FFT64Portable and NTT4x30Portable
cargo test -p poulpy-cpu-portable --features enable-ckks
```

---

## 🧪 Basic Usage

This crate exposes two backends:

```rust
use poulpy_cpu_portable::{FFT64Portable, NTT4x30Portable};
use poulpy_hal::{api::ModuleNew, layouts::Module};

let log_n: usize = 10;

// f64 FFT backend
let module: Module<FFT64Portable> = Module::<FFT64Portable>::new(1 << log_n);

// NTT backend (CRT over four ~30-bit primes)
let module: Module<NTT4x30Portable> = Module::<NTT4x30Portable>::new(1 << log_n);
```

Both work on **all supported platforms and architectures**.

---

## Performance Notes

`poulpy-cpu-portable` prioritizes:

* portability
* correctness
* ease of debugging

For maximum performance on x86_64 CPUs with AVX2 + FMA support, consider enabling the optional optimized backend:

```
poulpy-cpu-avx (feature: enable-avx)
```

For x86_64 CPUs with AVX-512 support, consider the AVX-512 backend:

```
poulpy-cpu-avx512 (features: enable-avx512f, enable-ifma)
```

Benchmarks and applications can freely switch between backends without changing source code — backend selection can be handled with feature flags, for example

```rust
#[cfg(all(feature = "enable-avx", target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
use poulpy_cpu_avx::FFT64Avx as BackendImpl;

#[cfg(not(all(feature = "enable-avx", target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
use poulpy_cpu_portable::FFT64Portable as BackendImpl;
```

The same pattern applies to NTT4x30 backends (`NTT4x30Portable` / `NTT4x30Avx`).

---

## 🤝 Contributors

To implement your own backend (SIMD or accelerator):

1. Define a backend struct and implement the `Backend` trait from `poulpy-hal`.
2. Implement each required HAL OEP method and inherit or override its derived defaults.
   Backends using the FFT64 defaults implement `Fft64RingArith` for each ring
   (`fft64_ring_arith_standard!` and `fft64_ring_arith_ci!`); NTT4x30 backends
   implement `NttDFTExecute` for the tables of each ring.
3. Implement the core `*Impl` traits, or use family macros to select reference algorithms and derived defaults.
4. Optionally, do the same for `poulpy-ckks` behind a backend-owned `enable-ckks` feature: the umbrella `impl_ckks_reference_full!` selects every family serving both rings (`poulpy_cpu_portable::impl_cpu_ckks_defaults!` adds the encoding), the backend adds each standard-only and cross-ring family (the ring maps, the fold) with its own `impl_<family>_reference_full!` or, for a family of derived defaults only, `impl_<family>_derived_full!`, and an overriding backend writes that family's `*Impl` and registers the others individually.

CPU backends share their common registrations through `impl_cpu_core_defaults!`
and `impl_cpu_ckks_defaults!` (`impl_ckks_reference_full!` and the encoding),
which register both rings, or one from their ring arm beside a family of the other
ring written by hand. Tensoring, strided digit products, encoding transforms,
encapsulated ModUp and its first factor remain explicit per-type choices, as do the
standard-only families (`hal_impl_vec_znx_monomial!`, LWE conversion, packing,
rotate, `mul_xp_minus_one`, and in CKKS conjugation, `i`, complex polynomial
evaluation, the DFT and its matrices, bootstrapping, PaCo and SHIP with their
coefficient encodings), which take standard-ring operands only, and the families
crossing the rings: the conjugate-invariant embedding and trace (`hal_impl_vec_znx_ci!`
beside an empty `HalScalarZnxCIImpl`, and their core and CKKS forms), which take one
standard and one conjugate-invariant operand, and CKKS fold, which folds ciphertexts
of either ring into standard ones.
Each is registered once per type with its own macro. Backends that override other
families can register the individual operation macros.

Use either a family macro or a handwritten implementation of the same core
`*Impl` trait. Reference helpers remain callable for methods you forward, while
derived defaults reuse selected backend operations. Validate the resulting
backend with the shared conformance tests; the [core backend guide](../../poulpy-core/docs/core-contracts.md)
describes the contracts and test setup.

Your backend will automatically integrate with the backend-generic layers:

* `poulpy-hal`
* `poulpy-core`
* `poulpy-ckks`

No modifications to those crates are necessary — the HAL provides the extension points. Only the operations that need a faster implementation require explicit overrides, and each override is validated by the parity test against an attested backend (attestation is transitive back to `reference`: `poulpy-cpu-oracle` runs it directly, and your backend may test against the oracle or against any backend already attested), correct only when that test passes; everything else runs the `reference` layer, which is the implementation.

---

For questions or guidance, feel free to open an issue or discussion in the repository.

## Conjugate invariant rings

Every module serves both rings. An operand of type `VecZnx<D, W, ConjugateInvariant>`
(and likewise for every other layout) holds an element of the `n`-coefficient ring
fixed by `X -> X^-1` inside `Z[X]/(X^(2n)+1)`; the ring parameter defaults to
`Standard`. The coefficient basis is `1, X^j + X^-j` for `1 <= j < n`, and the
ambient cyclotomic order is `4n`. Calls without an operand to carry the ring take
it as a method generic: `module.vec_znx_alloc::<ConjugateInvariant>(n, cols, size)`,
`module.cyclotomic_order::<ConjugateInvariant>()`. The accelerated CPU and Rayon
backends serve both rings the same way.
NTT modules support invariant degrees up to `2^17` with the current prime sets.

The ring is selected by the operand type. A handle holds the tables of both rings
for every degree it serves, all built with the module; on the NTT families the
conjugate-invariant table of a degree shares the twiddles of the standard one and
adds its basis change. Ring-specific transforms, slot products and automorphisms have one
implementation per ring (`Fft64RingArith`, `NttDFTExecute`, `ZnxAutomorphism`),
whose portable bodies live in the `standard` and `conjugate_invariant` submodules of
`kernels::{fft64, ntt4x30, znx}` under the same names, and a backend implements each
operation per ring: one missing for a ring fails at `cargo check`. Prepared data
carries the ring as a type parameter, and a layout-compatibility marker between two
backends covers the operands of both rings.

Transforms, polynomial products, and automorphisms use this basis. Lower-degree
operands embed through `X -> X^(N/n)`. Arbitrary monomial multiplication is
not closed in this ring, so rotation, `X^p - 1`, packing and LWE conversion take
standard-ring operands only. The GLWE trace runs on both rings: the conjugate-invariant
ring, fixed by the conjugation, starts it at the rotation by one slot.
A module embeds conjugate-invariant operands of degree `n` into the standard ring
of degree `2n` and maps them back by the relative trace (`vec_znx_ci_embed`, `vec_znx_ci_trace`); CKKS combines
these with key switching.

## Binary-FHE integration

`enable-bin-fhe` selects the binary-FHE reference circuits and registers the
complete paired and same-backend lifecycle suites. Backend opt-in and test
registration share one declaration in `src/bin_fhe_impl.rs`. Custom operations
implement the binary-FHE `*Impl` contracts, including their scratch queries.

```sh
cargo test -p poulpy-cpu-portable --features enable-bin-fhe bin_fhe_parity
```
