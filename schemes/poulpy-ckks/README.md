# poulpy-ckks

`poulpy-ckks` is the Poulpy crate implementing the CKKS (Cheon-Kim-Kim-Song)
scheme.

It is built explicitly on top of:

- `poulpy-hal` for backend-agnostic modules, layouts, scratch management, and
  low-level arithmetic dispatch
- `poulpy-core` for Module-LWE-oriented cryptographic building blocks used to assemble
  the CKKS evaluator

The crate exposes:

- CKKS-specific ciphertext and plaintext wrappers
- slot encoding/decoding helpers
- secret-key encryption and decryption
- leveled arithmetic implemented through traits on `Module<BE>`
- reusable minimax fitting, degree selection, composite sign generation, and
  interval-mapped BSGS approximation plans

## Toolchain

`poulpy-ckks` requires **nightly Rust** by default: the portable quad-precision scalar [`Quad`](src/scalar.rs) is a newtype over the unstable primitive `f128` (`#![feature(f128)]`). The workspace pins a known-good nightly in `rust-toolchain.toml`.

The optional `libquadmath` feature changes the general `Quad` math routing on supported targets.
CKKS setup uses `CKKSFloat` and always selects portable math, including when that feature is enabled.
Its storage and arithmetic interfaces stay the same.
See [`Cargo.toml`](Cargo.toml) for the target conditions.

Enable `poulpy-ckks/capture` to have public encoders declare each fixed constant or verifier plaintext once, in execution order, after successful encoding.
SHIP key generation uses the same backend transforms for private selector masks without a public declaration.

PaCo replay uses the ciphertext under the structured PaCo secret. In direct mode this is the original input.
In encapsulated mode, first use `module.glwe_keyswitch` with the same prepared `keys.encapsulation_key()`
as the driver. Keep the input degree, rank and precision, use `context.base2k()`, and copy the input metadata
to the switched ciphertext. Reuse this ciphertext for every branch.

Call `module.ckks_paco_branch_coeff_encodings` for each shift from `PaCoContext::branch_shifts`.
Pass the same structured ciphertext and `shift != 0` to `module.ckks_paco_branch_coeff_encodings_tmp_bytes`.
The module normalizes lazy inputs at their active precision before decoding. The low-level
`ckks_paco_coeff_encodings_host` helper requires a canonical host ciphertext.

CKKS families use the [sealed core reference selection](../../poulpy-core/README.md).
Under capture, shaped rounding declares its polynomial once per ring and radix.

## Setup reproducibility and cost

For the built-in `f32`, `f64` and `Quad` implementations, finite setup results are reproducible across supported targets for a fixed Poulpy version and resolved dependency set.
This covers the host values (DFT diagonals, EvalMod and approximation coefficients), not encoded plaintexts: encoding goes through the backend FFT, whose twiddle tables still use platform math, so their last bits can differ between targets.
Keep the application's `Cargo.lock`, the supported Rust toolchain and ordinary IEEE arithmetic settings when reproducing saved parameters.
NaN payload bits are unspecified, and custom scalar implementations and user callbacks must satisfy the same portability contract themselves.
The approximation callbacks must also be pure because Remez caches their grid samples.

The math dependencies use compatible version ranges so applications can resolve newer compatible versions.
Their transcendental approximations are not all correctly rounded, so dependency upgrades can change setup bits.
Revalidate or regenerate cached setup parameters after changing the math dependencies.
CI checks committed bit patterns with the workspace lockfile, and table roots are also checked against an independent integer derivation.

Portable Quad transcendental evaluation generally costs more than native binary128 math on Linux GNU targets that provide it.
The difference depends on CPU, operating system, compiler, math library, inputs and which setup operations dominate.
No fixed slowdown factor applies to all machines or to complete CKKS setup.
On targets already using portable Quad math, such as macOS, both routes use the same implementation.
This cost concerns setup and parameter generation, and also every PaCo and SHIP bootstrap, whose coefficient encodings evaluate one sine and cosine per ciphertext coefficient.
It does not affect the backend's ciphertext arithmetic kernels.
Reuse compiled setup parameters when possible.

To compare the two routes locally, run `cargo run -p poulpy-ckks --release --example setup_math`, optionally adding `--features libquadmath` on supported Linux targets.
The example reports warmed median timings for cosine and fractional powers, the target architecture and the selected feature.
Record the CPU model, operating system, `rustc -Vv`, compiler flags and lockfile alongside any reported ratios.
Benchmark the actual parameter-generation workload separately before drawing conclusions about application setup time.

Production code is checked by the crate's `clippy.toml` for `f32`, `f64` and `num_traits::Float` calls that bypass `CKKSFloat`.
Clippy does not check methods of the primitive `f128`, so code outside `scalar::backing` must reach `Quad` math through `Float` or `CKKSFloat`, not through the inner `f128`.
Run `cargo clippy -p poulpy-ckks --all-targets --features test-utils -- -D warnings` when changing setup math.
The libquadmath backing, independent tests and the comparison benchmark explicitly permit platform math.

## Tests and backend integration

The public API is available when the crate is imported. Backend crates select
implementations by explicitly implementing the corresponding `oep::*Impl`
contracts, usually through the `impl_<family>_reference_full!` opt-in macros.

```sh
cargo test -p poulpy-ckks
```

The `test-utils` feature exposes independent mathematical conformance tests and
paired tests that accept a caller-selected comparison backend. Backend crates
register the supported operation/scalar combinations. See the
[repository README](../../README.md) for concrete commands, examples, and CI
coverage, and [Implementing CKKS operations](docs/ckks-contracts.md) for the
replacement and parity contracts.

## Design Notes

This CKKS implementation uses a bivariate Torus representation rather than the
RNS representation used by many other libraries.

## Why Bivariate Instead of RNS?

The main user-visible consequence of the bivariate representation is that CKKS
precision and homomorphic capacity are managed at the bit level rather than at
the prime-chain level.

That changes the ergonomics in a few important ways:

- **Bit-level homomorphic consumption:** operations consume exactly the number of
  bits they need. For example, multiplying by `3 / 2^8` consumes `8` bits of
  capacity, rather than forcing a whole-prime level drop.
- **Trivial scale management:** scales and remaining capacity are tracked as powers
  of two, so rescaling and alignment are expressed directly in bits instead of
  through modulus-chain bookkeeping and rational scaling factors.
- **Easier parameterization:** users specify a modulus budget by size rather than by
  hand-picking an RNS prime chain. In that view, `logQ = 1000` means "about
  1000 bits of total modulus budget," and capacity is then consumed bit by bit.
- **No plaintext expansion:** plaintext polynomials do not suffer any expansion,
  unlike in the RNS basis. They stay at their own width instead of living
  across the full `logQ`.
- **Circuit-independent evaluation-key parameterization:** because capacity is
  granular at the bit level, evaluation keys are not tied to a specific level
  schedule or prime decomposition for a given circuit.

The goal of this representation is not just ergonomics. It is meant to provide
those advantages while remaining comparable in performance to state-of-the-art
RNS CKKS libraries.

Each ciphertext carries CKKS metadata:

- `log_delta`: base-2 logarithm of the plaintext precision
- `log_sparsity`: sparse-packing factor (`log2` of the slot replication; `0` is dense)
- `slot_layout`: the slots that carry data, `SlotLayout::Full` or a replicated layout (see [`docs/guides/replicated.md`](../../docs/guides/replicated.md))
- `log_budget`: remaining homomorphic capacity (includes message integer part), derived from the wrapped GLWE's torus width `k` as `k - log_delta` rather than stored

That metadata is part of the evaluator state. User code should treat it as
scheme-managed information: encryption, rescale, multiplication, addition, and
the other evaluator methods update it automatically.

Another important design point is that cryptographic and arithmetic operations
are invoked through traits on `Module<BE>`, not through methods on the
ciphertext/plaintext types themselves. This matches the rest of Poulpy: data
lives in layouts, behavior lives in module traits, and a backend may override
an operation with a faster route to the same result, validated by the parity
test. Data-management methods (`.set_meta_checked()`,
`.to_host_owned()`) are the exception: they live on the struct because they
are inherently tied to the type, not to the backend.

The ring is a type parameter of every operand (`CKKSCiphertext<D, W, Rg>`,
`Standard` by default). One module serves both rings, and an operation takes
operands of one ring, so mixing `Standard` and `ConjugateInvariant` values is a
compile error. A standard
ciphertext with real slots still belongs to the standard ring; CI encoding
marks its plaintexts real, and arithmetic and linear transformations
propagate that claim.
Plaintexts must have a degree that embeds in the module; scalar
coefficient banks need the same ring kind but may have arbitrary lengths.

Secret and evaluation keys use the Core key types and preparation methods.
Keys, prepared keys, diagonals, and baby-step caches carry the ring as a type
parameter, so conjugate-invariant and standard objects cannot be mixed.

## Crate organization

Public calls follow `api → delegates → oep`. A backend's explicit `*Impl`
implementation selects the operation. Lower-layer algorithms are public
`reference` implementations composed from core and HAL operations. Simple
compositions of CKKS operations are crate-private derived defaults on the OEP
traits; they call the selected constituent operations.

```text
core + HAL operations → CKKS reference algorithms
                                 ↓ explicit backend wiring
public API → delegates → OEP *Impl contracts
                                 ↳ derived defaults over CKKS operations
```

To replace a method, implement its OEP family directly and call the public
reference methods for the unchanged members. Do not also invoke that family's
reference macro. Other families can retain their own reference wiring. An
override must compute the same circuit and pass parity against a validated
implementation chosen by the caller. This validation is transitive for the
operations and parameter ranges tested; passing finite tests is not a proof for
all parameters.

| Module | Role |
|---|---|
| `api` | Public evaluator traits implemented on `Module<BE>`. |
| `delegates` | Crate-private dispatch: each API method calls its same-named OEP method. |
| `oep` | Explicit backend `*Impl` contracts; no blanket selection of operation implementations. `CKKSImpl` aggregates capabilities. |
| `oep::derived` | Crate-private same-layer defaults: add/subtract one, sums, multiply-accumulate and affine forms, approximations, the encoding checks and plan cache, one-shot polynomial evaluation, the replicated conversions, the `_assign` and self-caching linear transformations, the six DFT format/direction wrappers, and the PaCo and SHIP drivers. |
| `reference` | Callable lower-layer algorithms and canonical encoding definitions. Their implementation bounds do not constrain an unrelated override. |
| `layouts` | Ciphertexts, plaintexts, metadata, allocation, prepared plans, and backend-resident encoding buffers. |
| `encoding` | PaCo and SHIP scheme embeddings and explicitly named host helpers, also exposed through `reference::encoding`. |
| `test_suite` | Independent mathematical tests and caller-selected paired tests, enabled with `test-utils`. |
| `error` | Checked errors re-exported as `CKKSError`, `CKKSResult`, and `CKKSCompositionError`. |

## Public Types

The main CKKS-facing types are:

- `CKKSCiphertext<D>` — encrypted CKKS value; wraps a core GLWE ciphertext
- `CKKSPlaintext<D>` — quantized CKKS plaintext in the torus / ZNX domain
- `GLWEPlaintextMeta`: plaintext metadata (scale, slots, sparsity, slot layout), re-exported
  from `poulpy-core`
- `CKKSPlaintextVecHostCodec<F>` — trait for encoding/decoding host floats
  into/out of a `CKKSPlaintext`

CKKS stores its metadata in the wrapped GLWE's `GLWEPlaintextMeta`:

```rust
pub struct GLWEPlaintextMeta {
    pub scale: Scale,        // Scale::Log(log_delta) for CKKS
    pub slots: SlotsKind,
    pub log_sparsity: usize,
    pub slot_layout: SlotLayout, // SlotLayout::Full unless replicated
}
```

`log_budget`, the remaining homomorphic capacity, is not stored here; it is
derived from the wrapped GLWE's torus width `k` as `log_budget = k - log_delta`.
A plaintext is dense at its own degree, so encrypting one of degree `n` into
degree `N` yields `log_sparsity = log2(N / n)`.

## Evaluation Keys and `k_aux`

CKKS tensor (relinearization), automorphism, and switching keys use the core
GGLWE gadget layout. These key layouts no longer take a total `k` field.
Instead, they expose `dnum`, the digit width `k_digit` in bits, and the
auxiliary guard `k_aux`. Their total torus precision is derived as

```text
key.k() = dnum * k_digit + k_aux
```

The first term is the gadget-decomposition region. `k_aux` is the region below
the gadget digits that absorbs noise and prevents operations from truncating in
the middle of a digit. It must cover at least one complete digit:

```text
k_aux >= k_digit
```

The digit width need not be a multiple of `base2k`. A key whose digits are
whole limbs reads the ciphertext limbs directly, and any other width first lays
the ciphertext out on its digit grid, `ceil(k_digit / base2k)` limbs per digit.
This sets the key size independently of the limb radix.

For example, a conservative tensor-key layout can cover the ciphertext width
with gadget digits and reserve one digit plus the ring-growth allowance as the
auxiliary guard:

```rust,ignore
let k_digit = DSIZE * BASE2K;
let dnum = CT_K.div_ceil(k_digit);
let k_aux = k_digit + N.ilog2() as usize;

let tsk_layout = GLWETensorKeyLayout {
    n: N.into(),
    base2k: BASE2K.into(),
    dnum: dnum.into(),
    k_digit: k_digit.into(),
    k_aux: k_aux.into(),
    rank: Rank(1),
};
```

When migrating an old limb-aligned key with `Dnum(d)` and no auxiliary guard,
use `Dnum(d - 1)` with `k_aux = k_digit`. This preserves the total key width
while making the formerly implicit final digit an explicit guard. Gadget
operations derive their working width from the input ciphertext and the key's
`(k_digit, k_aux)`, and no longer take a caller-supplied output size.

## Encoding

Slot and coefficient encoding are backend-resident operations on `Module<BE>`,
exposed by `api::CKKSEncodingOps<BE, F, Rg>`:
`ckks_encode_slots_into` / `ckks_decode_slots_into` operate on a
backend-resident `CKKSEncodingBuffer`, `ckks_encode_coeffs_into` /
`ckks_decode_coeffs_into` on raw coefficients, and
`ckks_encoding_buffer_slots_to_coeffs_assign` / `ckks_encoding_buffer_coeffs_to_slots_assign` convert a buffer
in place. `api::CKKSEncodingHostOps` layers host-slice convenience adapters on
top:

```rust,ignore
use poulpy_ckks::{
    GLWEPlaintextMeta, Scale, SlotLayout, SlotsKind,
    api::CKKSEncodingHostOps,
    layouts::CKKSPlaintextAlloc,
};
use poulpy_hal::layouts::Standard;

let m = 8;  // number of complex slots
let re = vec![0.0f64; m];
let im = vec![1.0f64; m];

let mut pt = module.ckks_plaintext_alloc_from_slots::<Standard>(m, base2k.into(), 50usize.into());
pt.set_meta_checked(GLWEPlaintextMeta {
    scale: Scale::Log(40),
    slots: SlotsKind::Complex,
    log_sparsity: 0,
    slot_layout: SlotLayout::Full,
})?;
// The host adapter needs the scratch bytes of
// <Module<BE> as CKKSEncodingHostOps<BE, f64>>::ckks_encoding_host_tmp_bytes(&module, m).
module.ckks_encode_slots_host_into(&mut pt, &re, &im, &mut scratch)?;

let mut re_out = vec![0.0f64; m];
let mut im_out = vec![0.0f64; m];
module.ckks_decode_slots_host_into(&pt, &mut re_out, &mut im_out, &mut scratch)?;
```

The backend implements `oep::CKKSEncodingImpl<F, Rg>` for each supported scalar
precision and each ring: the coefficient codecs `ckks_{quantize,dequantize}_coeffs_into`, the
slot transforms `ckks_encoding_buffer_{slots_to_coeffs,coeffs_to_slots}_assign_with_plan` and its
plan cache. The API operations are derived defaults that check their operands and
read the cached plans; callers pass only encoding buffers and plaintexts. The canonical slot ordering, normalization,
and quantization live in [`reference::encoding`](src/reference/encoding.rs).
Quantization rejects non-finite and out-of-range values before modifying the
plaintext. Host slices appear in the explicitly named host helpers and
convenience adapters; the resident OEP signatures require no host access.

## End-to-End Example: Chebyshev sine approximation

For applications that choose a polynomial from an accuracy target instead of
fixing its degree, `poulpy_ckks::approximation` provides Remez minimax fitting,
precision/depth-based degree selection, composite sign coefficients, and
`PolynomialApproximation`. The latter owns both the prepared BSGS polynomial
and its interval map; `CKKSApproximationOps::ckks_polynomial_approximation_eval` applies
that map and evaluates the polynomial in one reusable operation.
The `_with` selectors accept explicit `RemezOptions` for downstream planners.
Composite-sign generation can propagate a CKKS error margin between factors.
`minimax_multi_interval` and the matching degree/depth selectors fit a single
polynomial on an ordered union such as `[-1, -τ] ∪ [τ, 1]`; its Chebyshev
input map spans the union's convex hull, while the excluded gaps do not
contribute to the reported sup-norm error.

The [repository README](../../README.md) links a runnable example that
interpolates `sin(x)` on `[-1, 1]`, encodes the polynomial and input, evaluates
with the Baby-Step Giant-Step method, and checks the decrypted result.

The polynomial is interpolated and decomposed on the host, then evaluated on a
power basis built from the encrypted input:

```rust,ignore
use poulpy_ckks::{
    api::CKKSPolynomialEvaluationOps,
    polynomial::{Basis, CKKSPolynomialEncode, Polynomial},
    power_basis::{PowerBasis, CKKSPowerBasisGen},
};

// host side: degree-31 Chebyshev interpolation of sin on [-1, 1], in BSGS form
let poly = Polynomial::chebyshev_interpolate(DEGREE, -1.0, 1.0, f64::sin)?;
let bsgs = poly.encode_bsgs(&host_module, BASE2K.into(), COEFF_META)?;

// encrypted side: populate the Chebyshev power basis, then evaluate
let mut pb = PowerBasis::new(Basis::Chebyshev, ct_x);
pb.populate(DEGREE, bsgs.log_split(), bsgs.parity(), &module, &tsk_prepared, &mut scratch)?;

let mut ct_sin = module.ckks_ciphertext_alloc(BASE2K.into(), CT_K.into());
module.ckks_eval_poly_from_power_basis(
    &mut ct_sin, &pb, &bsgs, &tsk_prepared, &mut scratch,
)?;
```

That example is meant to showcase the intended user workflow end to end:
encoding, encryption, evaluation, decryption, and decoding.

## Evaluation Style

Leveled operations are invoked through traits implemented on
`poulpy_hal::layouts::Module<BE>`. All traits are defined in `crate::api`.

| Trait | Operations |
|-------|-----------|
| `CKKSEncryptOps` / `CKKSDecryptOps` | encryption and decryption |
| `CKKSEncodingOps` / `CKKSEncodingHostOps` | backend-resident slot/coefficient encoding and decoding, plus host-slice adapters |
| `CKKSAddOps` | ciphertext and plaintext addition |
| `CKKSSubOps` | ciphertext and plaintext subtraction |
| `CKKSNegOps` | negation |
| `CKKSMulOps` | ciphertext–ciphertext and ciphertext–plaintext multiplication, and ciphertexts prepared once as product operands |
| `CKKSMulAddOps` | fused `dst += a * b` variants |
| `CKKSMulSubOps` | fused `dst -= a * b` variants |
| `CKKSAffineOps` | fused affine: `dst = a * scale + offset` |
| `CKKSAddManyOps` | sum of a slice, added left to right, normalized at a caller-set cadence |
| `CKKSFoldOps` / `CKKSFoldLayoutOps` | folding a batch into ciphertexts of the bootstrap degree and unfolding it (see [`docs/guides/bootstrapping.md`](../../docs/guides/bootstrapping.md#batches)) |
| `CKKSInnerSumOps` | inner sums and replications over power-of-two batches of slots |
| `CKKSDotProductOps` | inner product of ciphertext, prepared-ciphertext or plaintext slices |
| `CKKSImagOps` | multiplication and division by `i` (imaginary unit rotation) |
| `CKKSCopyOps` | level-aware ciphertext copy |
| `CKKSRotateOps` | homomorphic slot rotation |
| `CKKSConjugateOps` | homomorphic conjugation |
| `CKKSPow2Ops` | multiplication and division by powers of two |
| `CKKSPlaintextVecOps` | plaintext ZNX operations |
| `CKKSApproximationOps` | interval mapping and evaluation of a prepared `PolynomialApproximation` |
| `CKKSPolynomialEvaluationOps` | Baby-Step Giant-Step polynomial evaluation (monomial and Chebyshev bases), constants real or complex plaintexts |
| `CKKSFactoredPolynomialEvaluationOps` | evaluation of a `FactoredPolynomial`, a straight-line program over ciphertext inputs and pre-encoded constants |
| `CKKSLinearTransformationOps` | homomorphic matrix-vector product over the slots (BSGS diagonal method) |
| `CKKSDFTOps` / `CKKSDFTMatrixOps` | homomorphic DFT (`CoeffsToSlots` / `SlotsToCoeffs`) and its compiled plaintext matrices |
| `CKKSEvalModOps` | homomorphic modular reduction (`EvalMod`) |
| `CKKSBootstrappingOps` | bootstrapping pipeline (mod-raise, homomorphic DFT, `EvalMod`) |
| `CKKSPaCoOps` | PaCo bootstrapping (see [`docs/guides/paco.md`](../../docs/guides/paco.md)) |
| `CKKSShipOps` | SHIP half bootstrapping (see [`docs/guides/ship.md`](../../docs/guides/ship.md)) |
| `CKKSRoundOps` | rounding to a smaller width, with shaping on a replicated layout |
| `CKKSReplicatedOps` | conversions between CKKS and a replicated slot layout (see [`docs/guides/replicated.md`](../../docs/guides/replicated.md)) |
| `CKKSAllOpsTmpBytes` | scratch size queries for all operations but polynomial evaluation, which `ckks_eval_poly[_from_power_basis]_tmp_bytes` and `ckks_eval_poly_factored_tmp_bytes` size |

For example, ciphertext addition uses `CKKSAddOps<BE>` and is called through
the module:

```rust,ignore
use poulpy_ckks::{
    api::CKKSAddOps,
    layouts::CKKSCiphertext,
};

module.ckks_add_into(&mut dst, &lhs, &rhs, scratch)?;
module.ckks_add_assign(&mut lhs, &rhs, scratch)?;
```

### Lazy normalization

Additions, subtractions, plaintext additions and `ckks_double_into` do not
normalize their result: they clear the wrapped GLWE's canonical flag.
Negation, copies and multiplication by `±i` keep their operand's flag. The next
operation that reads the digits through a DFT (products, rotations,
conjugation, keyswitching, decryption) normalizes a flag-clear operand first,
so a chain of linear steps costs one normalization. Normalize a value that
several such operations read once, with `glwe_normalize_assign`. Serializing
a ciphertext whose flag is clear fails: normalize it first. A ciphertext stream
carries its ring: a ciphertext of the other ring refuses to read it.

## Backend selection

The `BE` parameter of `Module<BE>` selects execution. The CKKS crate contains no
concrete backend dependency or hardware feature selection. Backend crates own
their implementation wiring and supported scalar precisions; see the
[repository README](../../README.md) for available implementations.

## Roadmap

The core leveled evaluator building blocks are now implemented:

- polynomial evaluation (Baby-Step Giant-Step / Paterson-Stockmeyer)
- linear transformations (matrix-vector products over the slots)
- homomorphic DFT (`CoeffsToSlots` / `SlotsToCoeffs`)
- homomorphic modular reduction (`EvalMod`)
- bootstrapping (mod-raise, homomorphic DFT, and `EvalMod`)
- PaCo bootstrapping (partial CoeffsToSlots, without ModUp or `EvalMod`; see [`docs/guides/paco.md`](../../docs/guides/paco.md))
- SHIP half bootstrapping (mux blind rotations over a sparse secret, without ModUp or `EvalMod`; see [`docs/guides/ship.md`](../../docs/guides/ship.md))
- small batches in a replicated slot layout with shaped rounding, with conversions and bootstrapping ([ePrint 2026/2513](https://eprint.iacr.org/2026/2513), [`docs/guides/replicated.md`](../../docs/guides/replicated.md))

Higher-level functionality on top of that foundation:

- scheme switching
- additional higher-level circuit and application primitives built on top of the
  leveled and bootstrapped evaluator

## Conjugate invariant CKKS

Every module also serves the conjugate-invariant ring: an operand of degree `N`
on `ConjugateInvariant` holds `N` real slots, and `Module::new` builds the
transform tables of both rings. `module.ckks_max_slots::<ConjugateInvariant>()`
reports the capacity, and `module.ckks_galois_element::<ConjugateInvariant>(rotation)`
provides the identifiers for rotation keys. On both
rings, shifts wrap modulo the slot count and negative shifts rotate backwards.

An operation takes its ring from its operands. A call without an operand names it:
allocators and scratch carves as their last generic
(`module.ckks_ciphertext_alloc_from_infos::<_, ConjugateInvariant>(&infos)`,
`module.ckks_plaintext_alloc_from_slots::<ConjugateInvariant>(..)`,
`scratch.take_ckks_ciphertext_scratch::<_, ConjugateInvariant>(&infos, meta)`), prepared
factories and the queries of an operation trait at trait level
(`CKKSRightOperandPreparedFactory<BE, Rg>`, `CKKSMulOps<BE, Rg>`). A concrete module
implements both rings, so it calls such a query in the qualified form,
`<Module<BE> as CKKSMulOps<BE, ConjugateInvariant>>::ckks_mul_tmp_bytes(&module, ..)`, and
generic code bounds `Module<BE>: CKKSMulOps<BE, Rg>`.

The slot encoder accepts planar real/imaginary buffers, discards imaginary
inputs, decodes with zero imaginary parts, and marks encoded plaintexts real.
Plaintexts use one coefficient per real slot. Raw coefficient encoding uses
the invariant basis directly.

Leveled arithmetic, real polynomial evaluation, and real linear
transformations take conjugate-invariant operands like standard ones. Host-side
polynomial coefficients are encoded with a `Module<HostBytesBackend>` on the
conjugate-invariant ring, which refuses complex constants. Conjugation, multiplication by
`i`, DFT, bootstrapping, PaCo and SHIP
take standard-ring operands only, so calling them on conjugate-invariant
operands is a compile error. EvalMod runs on both rings; the CI ring refuses
`ExpCmplx`. Real linear transformations reject nonzero imaginary diagonals.
Prepared plaintexts, ciphertexts, and evaluation keys must be used with their
producing backend, and their type fixes their ring.

A module embeds conjugate-invariant ciphertexts of degree `N` into the standard ring
of degree `2N` and maps them back by the relative trace (`CKKSCIRingMapOps`).
Each map switches between the CI secret and a standard secret with its key,
`GLWECIEmbedKey` or `GLWECITraceKey` (`GLWECIKeyEncryptSk`).

Replicated slot layouts run on the conjugate-invariant ring too, with an invariant shift of the shaping polynomial, and bootstrap through the standard ring of degree `2N` by `ckks_ci_embed`, `ckks_bootstrap` on a replicated plan and `ckks_ci_trace` (see [`docs/guides/replicated.md`](../../docs/guides/replicated.md)).

## Where to look next

- [Implementing CKKS operations](docs/ckks-contracts.md) for reference ownership, overrides, scratch, and parity.
- [`src/api/encoding.rs`](src/api/encoding.rs) and [`src/reference/encoding.rs`](src/reference/encoding.rs) for resident encoding interfaces and canonical scheme math.
- [`src/layouts/`](src/layouts/) for CKKS data structures.
- [`src/api/`](src/api/) for evaluator traits.
- [`src/test_suite/`](src/test_suite/) for independent and paired conformance tests.
- [Repository README](../../README.md) for runnable examples and backend test commands.
