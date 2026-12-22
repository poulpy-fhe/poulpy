
# 🐙 Poulpy

<p align="center">
<img src="docs/img/poulpy.svg" width="256" alt="Poulpy" />
</p>

[![CI](https://github.com/poulpy-fhe/poulpy/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/poulpy-fhe/poulpy/actions/workflows/ci.yml)
[![HEIR](https://img.shields.io/badge/HEIR-Poulpy_backend-4285F4)](https://github.com/google/heir/tree/main/lib/Target/Poulpy)
[![Website](https://img.shields.io/badge/website-poulpy.dev-8A2BE2)](https://www.poulpy.dev/)

📖 **[poulpy.dev](https://www.poulpy.dev/)**: [quickstart](https://www.poulpy.dev/docs/quickstart/), [architecture](https://www.poulpy.dev/architecture/), [layouts](https://www.poulpy.dev/layouts/), [benchmarks](https://www.poulpy.dev/benchmarks/), [ecosystem](https://www.poulpy.dev/ecosystem/) and the [documentation](https://www.poulpy.dev/docs/) for CKKS, binary FHE, security and the API.

**Poulpy** is a **fast and modular** FHE library that implements Ring-Learning-With-Errors based homomorphic encryption over the Torus. It adopts the bivariate polynomial representation proposed in [Revisiting Key Decomposition Techniques for FHE: Simpler, Faster and More Generic](https://eprint.iacr.org/2023/771) to represent Torus polynomials. Compared with the residue number system (RNS), this representation provides simpler and more reusable arithmetic, a **common plaintext space** for all schemes, and native bridges between schemes. Poulpy also decouples scheme implementations from the polynomial arithmetic backend by being built from the ground up around a **hardware abstraction layer**. Leveraging the HAL, users can develop applications generic over the backend and choose a backend at runtime.

<p align="center">
<img src="docs/img/lib_diagram.svg" alt="Poulpy crate architecture" />
</p>

## Library Crates

The basis crates sit at the root of the repository, and the other crates are grouped by role into five folders. A crate depends only on the basis, on crates of its own folder or on crates of the folders listed before it, except that the backends benchmark through `poulpy-bench`.

### Basis, at the root

- **`poulpy-hal`**: a crate providing layouts and a trait-based hardware acceleration layer with open extension points, matching the API and types of spqlios-arithmetic. This crate does not provide concrete implementations other than the layouts (e.g. `VecZnx`, `VmpPmat`).
- **`poulpy-core`**: a backend-agnostic crate implementing scheme-agnostic Module-LWE arithmetic for LWE, GLWE, GGLWE, and GGSW ciphertexts using **`poulpy-hal`**. It can be instantiated with any backend crate (e.g. `poulpy-cpu-portable`, `poulpy-cpu-avx`).
- **`poulpy-mhe`**: a backend-agnostic multiparty homomorphic encryption crate built on **`poulpy-core`** and **`poulpy-hal`**: collective public, switching, automorphism, tensor and GGSW keys, collective key switching, and conversions between encryptions and additive shares.
- **`poulpy-vhe`**: a backend-agnostic and proof-system-agnostic crate built on **`poulpy-hal`**: circuits, chains, commitments, proof sessions and verification, and a capture wrapper that records witnesses from arithmetic backends.

### [`schemes/`](schemes): FHE schemes on top of core

- **`poulpy-ckks`**: a backend-agnostic leveled CKKS implementation built on **`poulpy-core`** and **`poulpy-hal`**, including polynomial evaluation and bootstrappings.
- **`poulpy-bin-fhe`**: the binary/gate-level FHE crate built on **`poulpy-core`** and **`poulpy-hal`**. It replaces the former `poulpy-schemes` crate and exposes backend-owned APIs with explicit operation overrides and reusable reference circuits.
- **`poulpy-gbfv`**: a backend-agnostic GBFV (generalized BFV) implementation built on **`poulpy-core`** and **`poulpy-hal`**, whose plaintext modulus is a ring element: batch encoding, leveled arithmetic, linear transformations, polynomial evaluation and bootstrapping.

### [`libs/`](libs): libraries built on a scheme

- **`poulpy-blas`**: backend-agnostic encrypted matrix arithmetic built on **`poulpy-ckks`**: grids of CKKS block ciphertexts, and the encoded maps and public matrices its operations read.
- **`poulpy-libm`**: backend-agnostic CKKS math functions with `libm` names built on **`poulpy-ckks`**: exponentials, logarithms, powers and roots, trigonometric, hyperbolic and special functions, comparisons, and slot reductions, each from a reusable plan prepared for an input interval and a precision.

### [`backends/`](backends): concrete implementations of the layers

- **`poulpy-cpu-portable`**: the portable CPU implementation of **`poulpy-hal`** in plain scalar Rust, which runs on any target and whose scalar kernels back the SIMD backends.
- **`poulpy-cpu-oracle`**: an unpublished, independent scalar backend that the other backends are compared against in the cross-backend and parity suites.
- **`poulpy-vhe-oracle`**: an unpublished, transparent proof system for **`poulpy-vhe`**, whose verifier evaluates each circuit in the arithmetic of **`poulpy-cpu-oracle`**. It runs the shared proof suites of **`poulpy-vhe`** and **`poulpy-core`** and checks the verdict on each of their statements by direct evaluation.
- **[`poulpy-vhe-tracer`](backends/poulpy-vhe-tracer)** runs backend-generic arithmetic on symbols and returns a circuit and replay schedule. This workspace backend is unpublished.
- **`poulpy-cpu-rayon`**: the shared Rayon task executor and parallel kernels used by the optional multithreaded CPU backend variants.
- **`poulpy-cpu-avx`**: an AVX2/FMA accelerated CPU implementation of **`poulpy-hal`**, exposing `FFT64Avx`, `NTT4x30Avx`, and their optional Rayon-scheduled variants (`enable-rayon`).
- **`poulpy-cpu-avx512`**: an AVX-512 accelerated CPU implementation of **`poulpy-hal`**, exposing `FFT64Avx512`, `NTT4x30Avx512`, and `NTT3x42Ifma` (`enable-ifma`), plus `FFT64Avx512Rayon` and `NTT4x30Avx512Rayon` (`enable-rayon`) and `NTT3x42IfmaRayon` (`enable-rayon` with `enable-ifma`).
- **`poulpy-cpu-arm`**: a NEON/ASIMD accelerated CPU implementation of **`poulpy-hal`** for AArch64, exposing `FFT64Neon`, `NTT4x30Neon`, and their optional Rayon-scheduled variants (`enable-rayon`).
- **`poulpy-gpu-portable`**: a GPU implementation of **`poulpy-hal`** on CubeCL, exposing `NTT4x30Cuda` (`enable-cuda`), `NTT4x30Hip` (`enable-hip`) and `NTT4x30Wgpu` (`enable-metal`, `enable-vulkan`, `enable-wgpu`).

### [`tools/`](tools): workspace tooling

- **`poulpy-bench`**: the consolidated Criterion benchmark suite for the workspace. It is an internal workspace crate and is not published to crates.io.

### [`examples/`](examples): applications on the library

- **`poulpy-resnet20`**: encrypted ResNet-20 inference on CIFAR-10 over the real-slot S2C-first bootstrap of **`poulpy-ckks`**, on the CPU or the GPU. It is an example and is not published to crates.io.

## Architecture

### Crate Dependency Chain

```
poulpy-hal                  ← hardware abstraction: layouts and operation traits
├── poulpy-core              ← scheme-agnostic Module-LWE arithmetic (LWE, GLWE, GGLWE, GGSW)
│   ├── poulpy-ckks           ← leveled CKKS evaluator
│   │   ├── poulpy-blas        ← encrypted matrix arithmetic (JKLS)
│   │   ├── poulpy-libm        ← CKKS math functions (libm-style)
│   │   └── poulpy-resnet20    ← encrypted ResNet-20 on CIFAR-10 (example)
│   ├── poulpy-bin-fhe        ← binary / gate-level FHE
│   ├── poulpy-gbfv           ← GBFV, BFV over a ring-element plaintext modulus
│   └── poulpy-mhe            ← multiparty HE
└── poulpy-vhe               ← verifiable HE: circuits, commitments, proofs

poulpy-cpu-portable         ← portable scalar backend
poulpy-cpu-oracle           ← independent scalar oracle for correctness tests
poulpy-cpu-rayon            ← shared Rayon executor and parallel CPU kernels
poulpy-cpu-avx              ← AVX2/FMA-accelerated backend
poulpy-cpu-avx512           ← AVX-512/IFMA-accelerated backend
poulpy-cpu-arm              ← NEON/ASIMD-accelerated backend (AArch64)
poulpy-gpu-portable         ← GPU backend (CUDA, HIP, Metal, Vulkan through CubeCL)
poulpy-vhe-oracle           ← transparent proof system for correctness tests
poulpy-vhe-tracer           ← symbolic arithmetic and replay schedules
```

Arithmetic backend crates (`poulpy-cpu-portable`, `poulpy-cpu-avx`, `poulpy-cpu-avx512`, `poulpy-cpu-arm`, …) implement the open extension points defined in `poulpy_hal::oep`. Core, CKKS, BLAS, binary-FHE and GBFV keep concrete backend wiring in backend crates. Each layer provides explicit operation contracts, reusable reference algorithms and caller-selected parity suites.

### Layer Anatomy

HAL, core and CKKS separate the public API from backend dispatch:

```text
public API → delegates → backend *Impl
                            ├─ reference algorithm
                            └─ derived default → other operations in the same layer
```

| Module | Role |
|--------|------|
| `api` | Public traits called by user code. |
| `delegates` | Implements those traits on `Module<BE>` by calling backend hooks. |
| `oep` | Backend `*Impl` traits and defaults for derived operations. |
| `reference` | Reusable portable algorithms; core reference bodies build on HAL. |

The reference HAL kernels live in `poulpy-cpu-portable`. Core algorithms built from
HAL operations live in `poulpy-core::reference`. Compositions of other core
operations live in core's private `oep::derived` module and inherit the selected
backend implementations of their component operations. CKKS follows the same
rule: its reference algorithms compose core/HAL operations, while private
derived defaults compose CKKS operations.

### Overriding at Any Level

A backend implements an operation family's `*Impl` trait. It can supply custom
methods, forward methods to the reference algorithms, and inherit derived
defaults. Core's forwarding macros provide the complete implementation of a
family when no custom methods are needed. Reference helpers remain independently
callable; their availability alone does not select them for public dispatch.

For example, a core reference rotation applies HAL rotation to each GLWE
polynomial. Derived GGSW rotation calls core GLWE rotation on each row, so it
reuses a custom GLWE rotation. Overrides must preserve the
operation's documented results, mutation rules and scratch contract. Core parity
tests compare caller-selected backends; an already validated backend can
bootstrap another.

### Integrating a Backend

1. Define a backend struct and implement the `Backend` trait from `poulpy-hal`.
2. Implement each required HAL OEP method and inherit or override its derived defaults.
3. Implement the core `*Impl` traits, or use family macros to select reference algorithms and derived defaults.
4. Optionally, do the same for `poulpy-ckks` using its opt-in macros (`impl_<family>_reference_full!`) or direct OEP trait implementations.
5. Optionally, do the same for `poulpy-blas` using `impl_blas_reference_full!`, its per-family macros or direct OEP trait implementations; see [implementing BLAS operations](libs/poulpy-blas/docs/blas-contracts.md).
6. Optionally, do the same for `poulpy-gbfv` using `impl_gbfv_reference_full!` beside the encoding hooks the backend implements; see [implementing GBFV operations](schemes/poulpy-gbfv/docs/gbfv-contracts.md).

A family macro and a handwritten implementation of the same trait are mutually
exclusive. Use individual family macros when customizing a core backend, and
validate its implementations with the shared conformance tests. The
[core backend guide](poulpy-core/docs/core-contracts.md) explains reference
forwarding, derived defaults, scratch requirements and the sampling laws.

See `poulpy-cpu-portable` for a complete implementation of all six steps. Its
[compiled override example](backends/poulpy-cpu-portable/src/tests/delegating_backend.rs)
checks reference forwarding and dispatch through custom core methods; the
[encryption example](backends/poulpy-cpu-portable/examples/core_encryption.rs) shows public API use.

### Testing a Backend

`poulpy-hal`, `poulpy-core` and `poulpy-vhe` provide conformance tests as functions generic over the backend type. A backend instantiates them with a macro and a parameter set.

`poulpy-hal` covers the arithmetic primitives (`vec_znx`, `vec_znx_dft`, `vec_znx_big`, `svp`, `vmp`, convolution, sampling, serialization, word compatibility) through two macros. `backend_test_suite!` validates one backend against the specification; `cross_backend_test_suite!` runs the same operation on a reference backend and on the backend under test and compares.

`poulpy-core` provides complementary checks:

* `core_backend_test_suite!` checks scheme correctness by encrypting, operating, decrypting and comparing residual noise against the analytic bound. Verification reads coefficients, so it is host-only.
* `core_parity_test_suite!` compares integer outputs and metadata from caller-selected `backend_ref` and `backend_test` implementations on identical inputs.
* `core_encryption_parity_test_suite!` compares encryption and decryption for the selected pair on the same seeds: by the sampling laws of `poulpy-hal`, modules of the same PRNG draw the same values from a seed.
* `core_capture_test_suite!`, with the `vhe` feature, compares encryption and key switching on the capturing backend with the backend itself, and checks the witnesses a tap takes of their roundings, the traces a key switch leaves and what the fused product step refuses. `ckks_capture_test_suite!` of `poulpy-ckks`, with its `capture` feature, does the same for shaped rounding and encoding.

The `test-utils` feature of [`poulpy-vhe`](poulpy-vhe) exports the shared suites, including `vhe_capture_test_suite!` for capture and replay on an arithmetic backend. Every CPU backend crate and `poulpy-gpu-portable` run it with `enable-capture-tests`. Proof systems use `vhe_backend_test_suite!` for proving and verification, `vhe_backend_rings_test_suite!` for chains across both rings, and `vhe_backend_transfer_test_suite!` to test transfers between two implementations of one proof system. The transparent `poulpy-vhe-oracle` runs these suites on `FFT64Portable` and `NTT4x30Portable`, on both rings. It also runs `core_vhe_test_suite!` of `poulpy-core`, which proves and verifies each core operation that has a circuit.

A validated backend can bootstrap another for the same operations and parameter ranges. The accelerated Rayon suites exercise this transitivity by comparing with their serial siblings.

A bound is a weak oracle: a gadget-product accumulator one limb too narrow passes the key-switch noise sweep comfortably. Byte equality is not weak, but on its own it cannot tell you the reference is right.

Coverage degrades rather than switching off. A backend with a narrower envelope restricts the sweep through `ParityShapes` (rank 1 only, a single `dsize`) instead of dropping the suite, and parity holds across families: `NTT3x42Ifma` is checked against `NTT4x30Portable`.

| | `poulpy-cpu-portable` | `poulpy-cpu-avx` | `poulpy-cpu-avx512` | `poulpy-cpu-arm` |
| --- | --- | --- | --- | --- |
| HAL, per backend | yes | yes | yes | yes |
| HAL, cross backend | `NTT4x30Portable` vs `FFT64Portable` | vs `poulpy-cpu-portable` | vs `poulpy-cpu-portable` | vs `poulpy-cpu-portable` |
| VHE capture and replay | `FFT64Portable`, `NTT4x30Portable` | FFT64, NTT4x30 | FFT64, NTT4x30, NTT3x42Ifma | FFT64, NTT4x30 |
| Core noise | `FFT64Portable`, `NTT4x30Portable` | — | — | — |
| Core parity | FFT64 ↔ NTT4x30 | FFT64, NTT4x30 | FFT64, NTT4x30, NTT3x42Ifma | FFT64, NTT4x30 |
| CKKS parity | FFT64 ↔ NTT4x30 | FFT64, NTT4x30 | FFT64, NTT4x30, NTT3x42Ifma | FFT64, NTT4x30 |
| BLAS parity | vs oracle | vs oracle | vs oracle | vs oracle |

The noise suite runs in `poulpy-cpu-portable` and `poulpy-cpu-oracle` alone: the scheme-level model is backend-independent, and accelerated backends validate their outputs through parity with an already validated backend.

Backend crates register the core and CKKS parity suites, and in a
`tests/determinism.rs` target `ckks_determinism_test_suite!` and
`conjugate_invariant_determinism_test_suite!`, for portable FFT/NTT, AVX,
AVX-512/IFMA, NEON and supported Rayon variants. The CKKS functional suite runs on the oracle and the
portable serial types only. Native CI runs the full registered
sweeps. AVX and AVX-512 jobs fall back to Intel SDE for HAL and core contracts, and
the AVX-512 job also for BLAS parity (below); CKKS runs natively, with an additional
optional NEON run under QEMU.

Each x86 backend job compiles its test binary separately, then enforces a test execution budget, eight minutes for AVX and ten minutes for each AVX-512 shard. SDE uses bounded degrees for ordinary HAL/core sweeps and
focused large-ring tensor cases; it retains the rank, precision, offset, scratch,
and statistical sampling checks. Native runs retain the exhaustive large-ring
sweeps. The test log reports individual durations. Cold compilation is separately
timed and cached.

Run the portable core parity and encryption suites with:

```sh
cargo test -p poulpy-cpu-portable --lib --profile ci --features enable-core -- \
  core_parity core_encryption --test-threads=2
```

CKKS keeps its independent mathematical conformance tests
(`ckks_backend_test_suite!`, on the oracle and the portable serial types) and
adds caller-selected circuit parity through `ckks_parity_test_suite!`.
Registrations cover `f64` and `Quad` on all 16 CPU backend types, with Rayon
variants compared against their serial siblings. Every CKKS backend type
also registers `ckks_determinism_test_suite!` on the standard ring, which checks its encodings and
setup constants in `f64`, `f32` and `Quad` against frozen fixtures, and every CPU backend type
`conjugate_invariant_determinism_test_suite!`, which checks its conjugate-invariant encodings. Portable encoding
and DFT matrix/evaluation parity also exercise `f32`. Native CI and optional
QEMU runs include the `ckks_parity` groups, including encryption. See
[implementing a CKKS backend](schemes/poulpy-ckks/docs/ckks-contracts.md).

Run portable CKKS parity, the full conformance suite, or the
[polynomial example](backends/poulpy-cpu-portable/examples/ckks_poly2.rs) with:

```sh
cargo test -p poulpy-cpu-portable --lib --profile ci --features enable-ckks -- ckks_parity
cargo test -p poulpy-cpu-portable --profile ci --features enable-ckks
cargo run -p poulpy-cpu-portable --example ckks_poly2 --features enable-ckks
```

GBFV runs its functional suite (`gbfv_backend_test_suite!`) on every backend type
and its parity suites (`gbfv_parity_test_suite!`, `gbfv_encryption_parity_test_suite!`)
against the oracle or an attested backend. See
[implementing GBFV operations](schemes/poulpy-gbfv/docs/gbfv-contracts.md). Run the
portable GBFV suites, or the [GBFV example](examples/gbfv-hello), which walks the encode,
encrypt, evaluate, decrypt, decode loop at 128-bit security, with:

```sh
cargo test -p poulpy-cpu-portable --profile ci --features enable-gbfv gbfv
cargo run --release -p poulpy-gbfv-hello
```

BLAS runs its functional suite on `poulpy-cpu-oracle` and the portable serial
types and registers bit-exact parity through `blas_parity_test_suite!`: every
other backend type, Rayon and IFMA variants included, is compared against the
oracle of its family (`NTT3x42` types against the `NTT4x30` oracles) in `f64`
and `Quad`. Every CPU backend type and the oracle also run
`blas_conjugate_invariant_test_suite!` on the conjugate-invariant ring; the GPU
type, whose buffers are not host-visible, covers that ring through parity. Native CI runs every BLAS test.
Under Intel SDE, the AVX-512 job runs the `f64` parity of each of its serial
types once, in a step with its own execution budget; the emulated AVX job and
the optional QEMU run do not run BLAS. See
[implementing BLAS operations](libs/poulpy-blas/docs/blas-contracts.md).

Run portable BLAS parity with:

```sh
cargo test -p poulpy-cpu-portable --lib --profile ci --features enable-blas -- blas_parity
```

The oracle runs the BLAS functional tests on `FFT64Oracle` at `log_d` 1, 2 and 3
(the last at `N = 128`) and at `log_d` 1 also at `N = 16`, and on `NTT4x30Oracle`
in `f64`, in `Quad` and at rank 2, each also at radix 54 (`N = 128`), and parity
between its FFT64 and NTT4x30 families in both directions. `FFT64Portable` runs
them in `f64` and `NTT4x30Portable` in `f64` and `Quad`. The NTT types also
register parity at radix 54, at `N = 64` on the standard ring and `N = 32` on
the conjugate-invariant ring, and the FFT64 types on the standard ring at
`N = 32`, where one `4 x 4` block fills the 16 slots. `poulpy-cpu-portable`
registers `blas_max_base2k_test_suite!` for its FFT64 and NTT4x30 types on
both rings.
[`blas_tests.rs`](backends/poulpy-cpu-portable/src/tests/blas_tests.rs) shows the
registrations, and [`blas_overrides.rs`](backends/poulpy-cpu-portable/src/tests/blas_overrides.rs)
overrides the map hook and the JKLS kernel, checks parity with the oracle
through both, and checks that no rejected call enters either.

A BLAS backend outside the workspace attests against the oracle, taken as a git
dev-dependency from the revision of every other poulpy crate (or with
`[patch.crates-io]` redirecting their crates.io copies there), or against the
published `poulpy-cpu-portable` with `enable-blas`, attested against the oracle
here:

```toml
[dependencies]
poulpy-hal = {git = "https://github.com/poulpy-fhe/poulpy", rev = "<rev>"}
poulpy-core = {git = "https://github.com/poulpy-fhe/poulpy", rev = "<rev>"}
poulpy-ckks = {git = "https://github.com/poulpy-fhe/poulpy", rev = "<rev>"}
poulpy-blas = {git = "https://github.com/poulpy-fhe/poulpy", rev = "<rev>"}

[dev-dependencies]
poulpy-blas = {git = "https://github.com/poulpy-fhe/poulpy", rev = "<rev>", features = ["test-utils"]}
poulpy-cpu-oracle = {git = "https://github.com/poulpy-fhe/poulpy", rev = "<rev>", features = ["enable-blas"]}
```

MHE runs its functional suite (`mhe_backend_test_suite!`) on the oracle and the
portable serial types, and every type selecting MHE registers bit-exact parity
through `mhe_parity_test_suite!`: the portable types against
`FFT64Oracle`, the portable Rayon types against their serial
base, and the two oracle families against each other, both ways. See
[implementing multiparty operations](poulpy-mhe/docs/mhe-contracts.md).

```sh
cargo test -p poulpy-cpu-portable --lib --profile ci --features enable-mhe -- mhe_parity
```

libm registers its suite through `libm_backend_test_suite!`: precision and exact budget consumption of every function, on the NTT4x30 type of each CPU backend and on `NTT3x42Ifma`, with the backends' `enable-ckks`.
[`libm_tests.rs`](backends/poulpy-cpu-portable/src/tests/libm_tests.rs) shows the registration.
CI runs it on the portable, native AVX2 and NEON backends. The emulated AVX job does not build it, and the AVX-512 jobs filter it out, since their results are byte-identical to the other backends'.
Run it on the portable backend with:

```sh
cargo test -p poulpy-cpu-portable --lib --profile ci --features enable-ckks -- libm_tests
```

## Bivariate Polynomial Representation

Existing FHE implementations (such as [Lattigo](https://github.com/tuneinsight/lattigo) or [OpenFHE](https://github.com/openfheorg/openfhe-development)) use the [residue number system](https://en.wikipedia.org/wiki/Residue_number_system) (RNS) to represent large integers. Although the parallelism and carry-less arithmetic offered by the RNS representation provide efficient modular arithmetic over large integers, RNS also has drawbacks in the context of FHE. The main idea behind the bivariate representation is to decouple cyclotomic arithmetic from large-number arithmetic. Instead of using the RNS representation for large integers, integers are decomposed in base $2^{-K}$ over the Torus $\mathbb{T}_{N}[X]$.

This provides the following benefits:

- **Intuitive, efficient, and reusable parameterization and instances:** Only the bit size of the modulus is required from the user (i.e. Torus precision). Parameterization is therefore natural and generic, and instances can be reused for any circuit consuming the same homomorphic capacity without loss of efficiency. With the RNS representation, individual NTT-friendly primes need to be specified for each level, making parameterization less user friendly and more circuit specific.

- **Optimal and granular rescaling:** Ciphertext rescaling is carried out with bit shifts, enabling bit-level rescaling and precise noise/homomorphic-capacity management. In the RNS representation, ciphertext division can only be done by one of the primes composing the modulus, making scale management more difficult and often less efficient.

- **Linear number of DFTs in the half external product:** The bivariate representation of the coefficients implicitly provides the digit decomposition. As a result, the number of DFTs is linear in the number of limbs, unlike in the RNS representation where it is quadratic due to RNS basis conversion. This enables much more efficient key switching, which is one of the **most used and expensive** FHE operations.

- **Unified plaintext space:** The bivariate polynomial representation is, by nature, a high-precision discretized representation of the Torus $\mathbb{T}_{N}[X]$. Using the Torus as the common plaintext space for all schemes follows the vision of [CHIMERA: Combining Ring-LWE-based Fully Homomorphic Encryption Schemes](https://eprint.iacr.org/2018/758): unifying Module-LWE-based FHE schemes (TFHE, FHEW, BGV, BFV, CLPX, GBFV, CKKS, ...) under a single scheme with different encodings, enabling native and efficient scheme switching.

- **Simpler implementation:** Since cyclotomic arithmetic is decoupled from the coefficient representation, the same pipeline (including DFT) can be reused for all limbs, unlike in the RNS representation. The bivariate representation also has a straightforward flat, aligned, and vectorized memory layout. These properties make it a strong target for hardware acceleration.

- **Deterministic computation:** Although it is defined on the Torus, bivariate arithmetic remains integer polynomial arithmetic, ensuring all computations are deterministic. Outputs are reproducible and identical regardless of the backend or hardware (even when using floating point).

The bivariate representation recovers bit-granular scale and capacity management that RNS-CKKS lacks. A recent RNS-based technique, [Grafting](https://eprint.iacr.org/2024/1014) by Cheon et al., targets the same goal from inside the RNS world by decoupling scale factors from the modulus. For a detailed comparison of the two approaches, see [docs/guides/grafting-vs-bivariate.md](docs/guides/grafting-vs-bivariate.md).

## Installation

- **`poulpy-hal`**: https://crates.io/crates/poulpy-hal
- **`poulpy-core`**: https://crates.io/crates/poulpy-core
- **`poulpy-ckks`**: https://crates.io/crates/poulpy-ckks
- **`poulpy-bin-fhe`**: https://crates.io/crates/poulpy-bin-fhe
- **`poulpy-mhe`**: https://crates.io/crates/poulpy-mhe
- **`poulpy-vhe`**: https://crates.io/crates/poulpy-vhe
- **`poulpy-gbfv`**: https://crates.io/crates/poulpy-gbfv
- **`poulpy-blas`**: https://crates.io/crates/poulpy-blas
- **`poulpy-libm`**: https://crates.io/crates/poulpy-libm
- **`poulpy-cpu-portable`**: https://crates.io/crates/poulpy-cpu-portable
- **`poulpy-cpu-rayon`**: https://crates.io/crates/poulpy-cpu-rayon
- **`poulpy-cpu-avx`**: https://crates.io/crates/poulpy-cpu-avx
- **`poulpy-cpu-avx512`**: https://crates.io/crates/poulpy-cpu-avx512
- **`poulpy-cpu-arm`**: https://crates.io/crates/poulpy-cpu-arm
- **`poulpy-gpu-portable`**: https://crates.io/crates/poulpy-gpu-portable

For example, a CKKS application can depend on:

```toml
[dependencies]
poulpy-hal = "0.11.0"
poulpy-core = "0.11.0"
poulpy-ckks = "0.11.0"
poulpy-cpu-portable = { version = "0.11.0", features = ["enable-ckks"] }
```

For binary FHE:

```toml
[dependencies]
poulpy-hal = "0.11.0"
poulpy-core = "0.11.0"
poulpy-bin-fhe = "0.11.0"
poulpy-cpu-portable = { version = "0.11.0", features = ["enable-bin-fhe"] }
```

## Documentation

* The [`docs/`](./docs) folder holds the full documentation: a codebase map, the backend guide, design notes, and architecture diagrams. Start with its [index](./docs/README.md).
* Crate package pages and generated Rust documentation are linked from the crates.io entries above.
* Crate-specific READMEs provide more focused usage notes, especially [`poulpy-ckks`](./schemes/poulpy-ckks/README.md) and [`poulpy-bench`](./tools/poulpy-bench/README.md).

## Built with Poulpy

Projects building on Poulpy. Open a pull request to add yours.

**Private information retrieval**

- [`poulpy-pir`](https://github.com/poulpy-fhe/poulpy-pir): single-server, communication-efficient PIR with server-side preprocessing, implementing both constructions of [InsPIRe](https://eprint.iacr.org/2025/1352) in the CRS model.
- [`eth-pir`](https://github.com/poulpy-fhe/eth-pir): PIR over Ethereum token balances, built on `poulpy-pir`.
- [`poulpy-eth-pir-demo`](https://github.com/poulpy-fhe/poulpy-eth-pir-demo): live demo querying USDT and USDC balances on Ethereum mainnet privately.

**Compilers**

- [HEIR](https://github.com/google/heir): Google's MLIR-based FHE compiler, carrying a Poulpy dialect and a [Poulpy emitter](https://github.com/google/heir/tree/main/lib/Target/Poulpy) that translates compiled circuits to Poulpy Rust.

**Wrappers and bindings**

- [`squid`](https://github.com/cedoor/squid): an ergonomic Rust wrapper over `poulpy-bin-fhe`'s gate-level integer arithmetic, with browser and Node bindings (WebAssembly and napi-rs). [Live demo](https://squid.cedoor.dev/).

## Testing Backend-Gated Integrations

Scheme crate APIs are available when those crates are imported. Backend-owned
integration tests remain feature-gated so default workspace builds stay light:

```sh
cargo test -p poulpy-core
cargo test -p poulpy-ckks
cargo test -p poulpy-cpu-portable --features enable-core
cargo test -p poulpy-cpu-portable --features enable-ckks
cargo test -p poulpy-cpu-portable --features enable-bin-fhe bin_fhe
```

Binary-FHE backend implementations and their complete parity registrations are
selected by each backend crate's `enable-bin-fhe` feature. For example:

```sh
cargo run -p poulpy-cpu-portable --features enable-bin-fhe --example bdd_arithmetic
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo test -p poulpy-cpu-avx --features enable-avx,enable-rayon,enable-bin-fhe bin_fhe_parity
```

Native CI runs binary-FHE parity for the supported FFT/NTT and Rayon backends.
Intel SDE runs no binary-FHE, keeping instruction emulation within the
test execution budget. Scheme parity runs with its own compact
fixtures; full correctness workflows (`bin_fhe_backend_test_suite!`) run on the
oracle and the portable serial types.

Benchmark binaries live in the backend crates, built from the runners of `poulpy-bench` (see [tools/poulpy-bench/README.md](tools/poulpy-bench/README.md)):

```sh
cargo check -p poulpy-cpu-portable --benches --features enable-ckks,enable-bin-fhe,enable-blas
```

## Contributing

We welcome external contributions, please see [CONTRIBUTING](./CONTRIBUTING.md).

## Security

Please see [SECURITY](./SECURITY.md).

## License

Poulpy is licensed under the Apache-2.0 License. See [NOTICE](./NOTICE) & [LICENSE](./LICENSE).

## Acknowledgements

**Poulpy** was initially incubated by [PhantomZone](https://phantom.zone/) with grants from [Ethereum Foundation](https://ethereum.foundation/) and [ENS Foundation](https://docs.ens.domains/dao/foundation/).

Poulpy is now actively supported, funded, and developed by [PhantomZone](https://phantom.zone/), together with [Ideal Rings Lab](https://idealringslab.com) and other contributors.

## Contact

Guides, benchmarks and the ecosystem overview live at [poulpy.dev](https://www.poulpy.dev/). Consider joining our [telegram](https://t.me/+uy7_HADsdN1jNmU1) group for any questions or discussions. We also have a channel on the FHE.org discord.

For anything better suited to a direct exchange, reach the organisation administrator at [jean-philippe.bossuat@idealringslab.com](mailto:jean-philippe.bossuat@idealringslab.com).

## Citing
Please use the following BibTeX entry for citing Poulpy:

    @misc{poulpy,
        title = {Poulpy v0.11.0},
        author = {Jean-Philippe Bossuat and Jules Dumezy and Rasoul Akhavan Mahdavi and Janmajaya Mall and Cedoor and Luis Ruiz-Lopez and Christian Mouchet and Robin Geelen},
        affiliation = {Jean-Philippe Bossuat: Ideal Rings Lab, PhantomZone and Belfort; Jules Dumezy: CEA-List, Universit{\'e} Paris-Saclay; Rasoul Akhavan Mahdavi: University of Waterloo; Janmajaya Mall: PhantomZone; Cedoor: Independent contributor; Luis Ruiz-Lopez: University of Waterloo; Christian Mouchet: Independent contributor; Robin Geelen: KU Leuven and Belfort},
        howpublished = {Online: \url{https://github.com/poulpy-fhe/poulpy}},
        month = dec,
        year = 2026,
    }
