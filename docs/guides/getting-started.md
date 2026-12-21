# Getting Started

This guide is a map of the Poulpy codebase.
It describes what each crate contains and where to look, how the layers are organized, how to build, test, and benchmark, and how the parameters in the code relate to the usual FHE notation.

## Library organization

Poulpy is a stack of crates with a strict dependency direction.
The basis crates sit at the root of the repository, and the other crates are grouped by role into five folders.
A crate depends only on the basis, on crates of its own folder or on crates of the folders listed before it, except that the backends benchmark through `poulpy-bench`.

```
poulpy-hal                 hardware abstraction: layouts and operation traits
poulpy-core                scheme-agnostic (Module-)LWE arithmetic (LWE, GLWE, GGSW)
poulpy-mhe                 multiparty homomorphic encryption
poulpy-vhe                 circuits, capture and proof interfaces over the HAL
schemes/
  poulpy-ckks              leveled CKKS evaluator
  poulpy-bin-fhe           binary and gate-level FHE
  poulpy-gbfv              GBFV, BFV over a ring-element plaintext modulus
libs/
  poulpy-blas              encrypted matrix arithmetic on CKKS
  poulpy-libm              libm-style math functions on CKKS
backends/
  poulpy-cpu-portable      portable scalar backend
  poulpy-cpu-oracle        independent scalar oracle for correctness tests
  poulpy-cpu-rayon         shared Rayon executor and parallel CPU kernels
  poulpy-cpu-avx           AVX2 / FMA backend
  poulpy-cpu-avx512        AVX-512 / IFMA backend
  poulpy-cpu-arm           NEON / ASIMD backend (AArch64)
  poulpy-gpu-portable      GPU backend (CUDA, HIP, Metal, Vulkan, WebGPU)
  poulpy-vhe-oracle        transparent proof system for correctness tests
  poulpy-vhe-tracer        symbolic arithmetic and replay schedules
tools/
  poulpy-bench             Criterion benchmark library
  poulpy-release-bench     release measurements for the published tables
examples/
  poulpy-resnet20          encrypted ResNet-20 on CIFAR-10
  poulpy-keccak            Keccak-f[1600] with binary bootstrapping in CKKS
```

### poulpy-hal

The hardware abstraction layer.
It defines the data layouts and the operation traits, but no arithmetic of its own beyond the layouts.

The layouts split into three domains.
In the coefficient domain, `VecZnx` is the central type, a base-`2^K` vector of polynomials in `Z[X]/(X^N + 1)` stored as `size` limbs of `N` coefficients, and `ScalarZnx` is its single-limb specialization used for plaintexts and secret keys.
`MatZnx` is the matrix form behind GGLWE and GGSW.
In the transform domain, `VecZnxDft` holds polynomials after the backend's DFT or NTT, where multiplication becomes pointwise, and the prepared operands `SvpPPol` (a scalar polynomial) and `VmpPMat` (a polynomial matrix) live here too.
The large-coefficient `VecZnxBig` is the wide accumulator that holds products before they are normalized back into base-`2^K` limbs.
Every layout takes its ring as a type parameter, `Standard` for `Z[X]/(X^N + 1)` by default or `ConjugateInvariant`, and the operations read it from their operands.

A `Module<B>` pairs a ring degree `N` with a backend handle that carries any precomputed state such as DFT twiddle tables, for both rings, and it is the entry point for every operation.
The operation traits are grouped by the type they act on: `vec_znx` for coefficient-domain arithmetic, `vec_znx_dft` for transform-domain arithmetic, `vec_znx_big` for the accumulator, `svp` for scalar-vector products, `vmp` for vector-matrix products, plus convolution and scratch management.

### Arithmetic backends

An arithmetic backend implements the HAL transforms, vector-matrix and scalar-vector products, and coefficient-domain operations.
Pass its marker type as the `B` in `Module<B>`.

`poulpy-cpu-portable` is the portable backend.
It implements the full HAL operation set in plain scalar Rust with no intrinsics and runs on any target.
It provides `FFT64Portable` and `NTT4x30Portable`.

`poulpy-cpu-oracle` is the correctness oracle the other backends, the portable one included, are checked against.
It implements only the required HAL operations, directly and with plain loops, inherits every optional one, and has no fast paths.
It serves tests only and is not published.

`poulpy-cpu-avx`, `poulpy-cpu-avx512` and `poulpy-cpu-arm` do not reimplement the whole HAL.
They hand-vectorize only the hot paths, the transform butterflies and the matrix-vector products, and delegate every other operation to the portable backend through shared macros.
`poulpy-cpu-avx` adds AVX2 and FMA kernels and provides `FFT64Avx` and `NTT4x30Avx`.
`poulpy-cpu-avx512` adds AVX-512 and IFMA kernels and provides `FFT64Avx512`, `NTT4x30Avx512`, and `NTT3x42Ifma`, the last of which reconstructs its CRT output with an AVX-512 IFMA kernel.
`poulpy-cpu-arm` adds NEON / ASIMD kernels for AArch64 and provides `FFT64Neon` and `NTT4x30Neon`.

`poulpy-cpu-rayon` is the Rayon task executor the CPU backends share.
With `enable-rayon`, the AVX, AVX-512 and NEON backends gain multithreaded variants such as `FFT64AvxRayon`, `NTT4x30Avx512Rayon` and `FFT64NeonRayon`, and the crate itself defines `FFT64PortableRayon` and `NTT4x30PortableRayon`, the variants of the portable backends.
See [performance.md](performance.md) for choosing the thread count.

Results are deterministic and bit-identical across backends, since the NTT backends are exact and the FFT backends are held within correct rounding.
This means you can develop and test against `FFT64Portable` and switch to an accelerated backend with no change in output.
See [backends.md](backends.md) for the arithmetic families, their subfamilies, and how to pick one.

### poulpy-core

Scheme-agnostic Module-LWE arithmetic built on the HAL, and the largest crate.
It defines the ciphertext, plaintext, and key types under `layouts/`, and their operations under `api/`.

The ciphertext family is `LWE` (a scalar ciphertext), `GLWE` (its polynomial-ring generalization with `rank` mask polynomials), and the gadget-carrying `GGLWE` and `GGSW` used as the left operands of external products.
Plaintexts are `LWEPlaintext` and `GLWEPlaintext`, and secret keys are `LWESecret` and `GLWESecret`.
On top of these sits a family of evaluation keys, each a thin wrapper over a `GGLWE`: `GLWESwitchingKey` for key-switching, `GLWEAutomorphismKey` for Galois automorphisms, `GLWETensorKey` for relinearization after a tensor product and, prepared as a `GGLWEToGGSWKeyPrepared`, for promoting a GGLWE to a GGSW, and the bridges `GLWEToLWEKey` and `LWEToGLWEKey`.

Two cross-cutting variants exist for most of these types.
A *prepared* variant such as `GLWEPrepared` or `GGSWPrepared` stores the data in the backend's transform domain so repeated products are cheap, and is produced from the unprepared form by a `prepare` step.
A *compressed* variant stores only a 32-byte seed for the uniform mask, which it regenerates on decompression, to cut serialized size.

The operations under `api/` cover secret-key and public-key encryption, decryption, the external product, key-switching, Galois automorphisms, the trace (a sum of automorphisms), GLWE arithmetic (add, subtract, normalize, multiply by a plaintext or a constant, rotate), the tensoring and relinearization used by ciphertext-ciphertext products, the baby-step/giant-step engines for polynomial evaluation and linear transformations (matrix-vector products), noise measurement, and conversions such as LWE sample extraction from a GLWE.
Encryption takes explicit randomness streams through `Source`, one per role, and uses `Noise::ENCRYPTION` at the destination's precision `k`; public-key encryption draws it one limb finer and normalizes once to `k`. This is the centered binomial of `eta = 21`, the ones among 21 uniform bits minus the ones among 21 others: its deviation is `sqrt(10.5)`, about 3.24, and samples satisfy `|z| <= 21`. The shared `vec_znx_add_noise` and `vec_znx_big_add_noise` operations also accept a centered binomial of `eta` in `1..=32`, any finite Gaussian parameter `sigma >= 1`, always truncated at six sigma, and full-width uniform integer noise.
Secret-key encryption takes two, one for the error and one for the uniform mask, while public-key encryption takes a third for the public-key randomness.
Arithmetic uses caller-owned scratch arenas, sized by companion `*_tmp_bytes` methods. The encryption sampler counts the ones of uniform bits; Gaussian noise may allocate integer sampling state.
Ciphertexts and keys expose `ComponentNoise` through `LWEInfos::noise()` and the backend mutation traits' `set_noise` setters. It records the encrypting secret's base distribution and party count, plus `rank + 1` `FreshNoiseEstimate` terms in `[body, mask_0, ...]` order, before secret weighting. Each term stores an effective coefficient variance at its creation precision. Secret-key encryption has body noise and zero mask noise; public-key encryption can affect every component. Estimates include inherited public-key error and amplification during protocol or evaluation-key generation, with componentwise bounds for heterogeneous GGSW columns. They do not assert that combined errors are exactly Gaussian. Homomorphic operations clear `noise` to `None`; composition is deferred to a later release. Copies at equal or wider precision, preparation, compression and backend transfers preserve the metadata, and serialization and equality include it.
The crate also ships a generic conformance suite under `test_suite/` that any backend can run to prove it implements the operations correctly.

### poulpy-ckks

The leveled CKKS evaluator built on core.
It uses the same bivariate base-`2^K` representation rather than an RNS one, and exposes precision through the wrapped GLWE's `GLWEPlaintextMeta`, which tracks `log_delta` (the base-2 log of the encoding scale, as `Scale::Log`), the slot kind, `log_sparsity`, the sparse-packing factor, and `slot_layout`, the slots that carry data. The remaining homomorphic headroom, `log_budget`, is not stored in it; it is derived from the ciphertext's torus width `k` as `k - log_delta`.
The `encoding/` folder maps complex slots to and from a plaintext polynomial through a negacyclic FFT packing of real and imaginary parts.
The leveled arithmetic (the `api::CKKS*Ops` traits) tracks this metadata for you: addition and subtraction align operands by budget and do not consume capacity, while multiplication does in rescaling, which is a bit shift rather than a division by a prime.
The public operations include add, subtract, negate, multiply, fused multiply-add and multiply-subtract, affine maps, slot rotation, conjugation, and multiplication or division by `i` or by powers of two.
Higher-level evaluators build on these: polynomial evaluation, linear transformations (matrix-vector products over the slots), the homomorphic DFT (`CoeffsToSlots` / `SlotsToCoeffs`) built as a chain of those linear transformations, homomorphic modular reduction (`EvalMod`), and a bootstrapping pipeline that composes mod-raise, the homomorphic DFT, and `EvalMod` to refresh a ciphertext's budget.

### poulpy-bin-fhe

The binary and gate-level FHE crate built on core, organized as three layered building blocks.

`blind_rotation` evaluates a programmable lookup table under a GLWE ciphertext, driven by an LWE ciphertext that acts as the rotation index, producing a fresh GLWE whose constant term decrypts to the looked-up value.
This is the gate bootstrapping primitive the rest of the crate is built on.
The available algorithm is `CGGI`, the Chillotti-Gama-Georgieva-Izabachene blind rotation from TFHE, which dispatches at runtime between a classic path, a block-binary path that batches several coefficients per product, and an extended path that spans the table across several polynomials for more precision.

`circuit_bootstrapping` turns a GLWE ciphertext encrypting a small plaintext into a GGSW ciphertext, which can then act as a CMux selector, letting Boolean circuits run on ciphertexts without per-gate noise growth.
It composes three steps and so bundles three sub-keys: a blind rotation key (`brk`), a set of automorphism keys for the trace and packing step (`atk`), and a tensor key (`tsk`), prepared as the GGLWE-to-GGSW key.

`bdd_arithmetic` provides word-level arithmetic on encrypted unsigned integers.
A plaintext integer is packed bit by bit into a single GLWE (`FheUint`), each bit is then circuit-bootstrapped into a GGSW (`FheUintPrepared`) so it can drive a CMux, and a statically compiled Binary Decision Diagram circuit for the chosen operation is evaluated bit by bit with those CMux gates.
Addition, subtraction, logical and arithmetic shifts, signed and unsigned comparison, and bitwise and, or, and xor over `u32` come out of the box, alongside an oblivious `GLWEBlindSelection` that picks one ciphertext from many by an encrypted index.
Key preparation and circuit evaluation both offer multi-threaded variants, and the keys are `Sync`.

### poulpy-gbfv

The GBFV (generalized BFV) scheme built on core, whose plaintext modulus `t` is a ring element rather than an integer.
A ciphertext records its `t`, the batch encoder packs slots modulo `p^e` through a negacyclic transform the backend implements, and the operations cover encryption, addition, multiplication, automorphisms, linear transformations, polynomial evaluation and ring and field bootstrapping.
The rules its backends follow are in [implementing GBFV operations](../../schemes/poulpy-gbfv/docs/gbfv-contracts.md).

### poulpy-mhe

Multiparty homomorphic encryption built on core.
Each party generates a share from its own secret, and the parties exchange the shares as public aggregatable transcripts whose sum is the collective object.
The protocols cover the collective public key, the switching, automorphism and tensor keys, GGSW keys, collective key switching to a secret or a public key, and the conversions between encryptions and additive shares.

### poulpy-vhe

Verifiable homomorphic encryption built on `poulpy-hal`.
A `Circuit` describes a computation as polynomial constraints. A `CircuitChain` connects circuits in the order a proof session processes them.
The `Capturing<B>` wrapper records values and rounding witnesses from HAL operations as they run.
The [guide to verifiable homomorphic encryption](verifiable-encryption.md) walks through capture, proving and verification.
Use `poulpy-core/capture` for borrowed arithmetic operands and `poulpy-core/vhe` for [core circuits and proof operands](verifiable-encryption.md#core-operations). Enable `capture` on each scheme whose operations you run on the wrapper.
Proof backends implement the [proof system contracts](../../poulpy-vhe/docs/vhe-contracts.md).
For correctness tests, use [`poulpy-vhe-oracle`](../../backends/poulpy-vhe-oracle/README.md) with `Prover<VHEOracle>` and `Verifier<VHEOracle>`. Its proofs reveal private values.

### poulpy-blas

Encrypted matrix arithmetic built on CKKS.
A matrix is a grid of `d x d` blocks with one CKKS ciphertext per block, and the slots of a ciphertext hold a batch of matrices, so every operation acts on the whole batch.
Intra operations (transpose, row and column rotations) apply one map to every matrix, inter operations (rotation and sum) move whole matrices across the batch, and the products multiply two encrypted matrices with the JKLS algorithm or an encrypted matrix with public ones.

### poulpy-libm

Math functions with `libm` names on CKKS values: exponentials, logarithms, powers and roots, trigonometric, hyperbolic and special functions, comparisons and slot reductions.
Each function evaluates a plan built on the host for an input interval and a precision, then transferred to the backend, and the plan reports the modulus it consumes.
libm composes poulpy-ckks operations and has no extension points of its own, so a backend only registers its test suite.

### poulpy-bench

The consolidated Criterion benchmark suite for the workspace.
It is an internal crate and is not published.

## Inside a crate: api, oep, reference, delegates

The [layering contract](layering-contract.md) separates the public API from backend dispatch.
`poulpy-core`, `poulpy-ckks`, `poulpy-bin-fhe`, `poulpy-gbfv`, `poulpy-mhe` and `poulpy-blas` also provide reference algorithms.
`poulpy-hal` and `poulpy-vhe` leave their basis operations to the backend.

| Layer | Role |
|--------|------|
| `api` | Public traits user code calls |
| `oep` | Open extension points, the unsafe backend dispatch traits |
| `reference` | In a crate that has one, the implementation of every operation, the definition of what it computes; every backend runs it unless it overrides with a faster route to the same result |
| `delegates` | Routes `api` calls through `oep` on `Module<B>` or the proof handles |

The reason for this split is that it decouples scheme code from the arithmetic backend.
You write a scheme once against the `api` traits, name a backend as the `B` in `Module<B>`, and the same code runs on the portable backend, on AVX, on AVX-512, or on a future GPU or FPGA backend with no change.
In a crate with a `reference` layer, a new backend can select the reference implementation for each operation.
It then overrides only its hot paths by implementing the relevant `oep` trait directly instead of taking the `reference`; each override is independent per operation and per layer, and each is a faster route to the same result, validated by the parity test: the suite runs the override and an attested backend on the same inputs and requires the same result. Attestation is transitive: the root is `reference`, which `poulpy-cpu-oracle` runs directly, and a backend attested against an attested backend is attested itself, so a new backend need not test against the oracle when an attested one is at hand (a GPU backend against an attested AVX-512 backend, for example). An override is correct only when that test passes.
This is what lets the oracle prove correctness once while the accelerated backends add speed incrementally without ever forking the scheme logic.
`poulpy-hal` has no `reference` folder.
A backend implements the basis operations of each `oep` family, and the derived operations (the shifts, the small-operand big products, `vmp_apply_dft`, the convolution composites, ...) are default bodies on the `oep` traits themselves, written only in terms of the backend's own basis and overridable one method at a time; `test_suite::derived` validates every default body, and every override of one, against the api on every backend.
Every `api` trait of `poulpy-hal` carries a contract block (operation class, mutation class, domain, exact postcondition, pinning test) next to its prose; the `poulpy_hal::api` module docs define the vocabulary and the `poulpy_hal::oep` module docs give the order in which a new backend implements the families.

In `poulpy-vhe` the public traits dispatch on `Prover<P>` and `Verifier<P>`.
The proof system `P` supplies the implementation. Session derivation has an overridable default, `vhe_session_derive_derived`, that reads witnesses from the trace.

## Building, testing, and benchmarking

Build the default workspace.

```sh
cargo build
```

The scheme APIs are available as soon as the crates are imported, but backend-owned integration tests stay feature-gated so default builds stay light.
Run them with the matching features.

```sh
cargo test -p poulpy-core
cargo test -p poulpy-vhe
cargo run -p poulpy-cpu-portable --features enable-vhe --example vhe_capture
cargo test -p poulpy-vhe-oracle
cargo test -p poulpy-vhe-tracer --all-features
cargo test -p poulpy-cpu-portable --features enable-capture-tests --lib tests::vhe
cargo test -p poulpy-cpu-oracle --features enable-capture-tests --lib tests::vhe
cargo test -p poulpy-cpu-rayon --features enable-capture-tests --lib tests::vhe
cargo test -p poulpy-ckks
cargo test -p poulpy-cpu-portable --features enable-core
cargo test -p poulpy-cpu-portable --features enable-ckks
cargo test -p poulpy-bin-fhe --features enable-bin-fhe
```

The [capture example](verifiable-encryption.md#run-a-capture) uses the application API. The `tests::vhe` lines also enable `poulpy-vhe/test-utils` and run the shared capture suites of `poulpy-vhe` and `poulpy-core`, and those of `poulpy-ckks` with `enable-ckks` as well.
The AVX, AVX-512, NEON and GPU crates run them under the same `enable-capture-tests`, added to the feature that enables the backend.
The `poulpy-vhe-oracle` tests exercise the shared proof and transfer suites, and prove and verify the operations of `poulpy-core`.
The unpublished [tracer](../../backends/poulpy-vhe-tracer) tests compare symbolic circuits with captured numeric runs, including CKKS and binary FHE.

Each arithmetic backend except `poulpy-cpu-oracle` builds its benchmark binaries from the runners of `poulpy-bench` (see [its README](../../tools/poulpy-bench/README.md)).
The `full`, `standard` and `light` binaries take the features of every scheme they cover.

```sh
cargo bench -p poulpy-cpu-portable --bench standard --features enable-ckks,enable-bin-fhe
```

Run a binary of an accelerated backend, optionally filtered to one layer.

```sh
RUSTFLAGS="-C target-feature=+avx2,+fma" \
  cargo bench -p poulpy-cpu-avx --bench standard --features enable-avx,enable-ckks,enable-bin-fhe -- /hal/
```

## Parameters and the bivariate representation

Poulpy follows the paper [Revisiting Key Decomposition Techniques for FHE](https://eprint.iacr.org/2023/771) and represents a torus polynomial in base `2^K`.
A coefficient is split into limbs, each carrying `K` bits.
This base-`2^K` decomposition is the gadget decomposition itself, so there is no separate RNS layout to manage.
The user only specifies the bit size of the modulus, rescaling is a bit shift rather than a division by a prime, and all schemes share this one plaintext space, which is what lets Poulpy bridge between them.

The paper sets `N` and `K` once at key generation.
The values `L` and `ℓ` vary during a homomorphic computation as the noise budget is consumed.
The genuine paper symbols map to Poulpy names as follows.

| Paper | Poulpy name | Type | Meaning |
|-------|-------------|------|---------|
| `N` | `n` | `Degree` | Ring degree of `X^N + 1`, a power of two |
| `K` | `base2k` | `Base2K` | Bit size of one limb in the base-`2^K` representation |
| `L` | `k` | `TorusPrecision` | Total bits of torus precision, the working ciphertext modulus size |
| `ℓ` (limbs per coefficient) | `size` | `usize` | Number of limbs, always derived as `ceil(k / base2k)` |

Three further layout parameters describe how a ciphertext is shaped.
They do not map to a single paper symbol.

- `rank` (`Rank`) is the number of mask polynomials in a GLWE ciphertext.
  A GLWE ciphertext stores `rank + 1` polynomials, one body and `rank` masks.
  `rank = 1` is standard RLWE.
- `dnum` (`Dnum`) is the number of digits in the gadget decomposition of a GGLWE or GGSW ciphertext.
- `k_digit` (`TorusPrecision`) is the width in bits of one gadget digit, and need not be a multiple of `base2k`.
  Its limb count `dsize = ceil(k_digit / base2k)` is derived, never set by hand.
- `k_aux` (`TorusPrecision`) is the guard below the gadget digits, at least one digit wide.

Setting the ciphertext modulus is simple in practice.
You pick `base2k` once, then express precision through `k`, which fixes the working modulus at `2^k`.
The limb count `size` is always derived from `k` and `base2k`, never set by hand.
For gadget ciphertexts you additionally choose `dnum`, `k_digit` and `k_aux`, and the precision is `k = dnum * k_digit + k_aux`.

These names appear as fields of the layout structs.

```rust
let glwe_layout = GLWELayout {
    n: Degree(1024),
    base2k: Base2K(17),
    k: TorusPrecision(34),
    rank: Rank(1),
};

let ggsw_layout = GGSWLayout {
    n: Degree(1024),
    base2k: Base2K(17),
    dnum: Dnum(2),
    k_digit: TorusPrecision(17),
    k_aux: TorusPrecision(17),
    rank: Rank(1),
};
```

## Where to go next

- For a GLWE encrypt and decrypt roundtrip, read `backends/poulpy-cpu-portable/examples/core_encryption.rs`.
- For the gate and encrypted integer API, read `backends/poulpy-cpu-portable/examples/bdd_arithmetic.rs`.
- For CKKS, read `backends/poulpy-cpu-portable/examples/ckks_poly2.rs`.
- For math functions on CKKS values, read `backends/poulpy-cpu-portable/examples/libm_exp.rs` and the [libm API guide](../../libs/poulpy-libm/docs/api.md).
- For CKKS polynomial evaluation and homomorphic linear transformations, read [polynomial_evaluation.md](polynomial_evaluation.md) and [linear_transformation.md](linear_transformation.md).
- For the choice of arithmetic backend, read [backends.md](backends.md).
