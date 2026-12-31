# Implementing a core backend

This guide explains what a backend must preserve when it replaces a
`poulpy-core` operation. The [public API](../src/api) defines the inputs and
outputs. For deterministic operations, the [HAL reference algorithms](../src/reference)
and [core-derived defaults](../src/oep/derived) define the integer results, rounding and mutations that a replacement must
reproduce.

A backend can choose its own kernels, prepared-key storage and scratch size.
The caller should get the same result through the public API.

## Choosing an implementation

Core follows the [layering contract](../../docs/guides/layering-contract.md), of which it is the model above poulpy-hal.
For example, rotating each GLWE polynomial with HAL's rotation operation is a
**reference** implementation. Rotating a GGSW by calling core GLWE rotation on
each row is **derived**. A backend that overrides GLWE rotation also changes the
rotation used by that derived GGSW operation.
Reverse subtraction also composes core operations. Multiplication by `X^p - 1`
uses HAL reference algorithms in both forms, preserving raw-limb arithmetic.

A directly called reference helper checks its own budget; nested operations use their
selected backend queries. An override can therefore reserve private workspace
and pass the remaining arena to a helper.
Trace, packing, gadget row operations and encryption wrappers reuse core
operations this way. Polynomial evaluation runs a `FactoredPolynomial` through
caller-supplied `GLWEFactoredOps`: the caller owns scheme arithmetic and precision
and supplies the temporaries and prepared slots, the program the liveness of values
and the temporary or slot of each, and the derived schedule the order of the
operations.

`impl_core_reference_full!` selects the available reference algorithms and
derived defaults, except the families without a ring parameter
([Rings](#rings)). Use individual family macros when replacing
a family, so its `*Impl` is defined only once. Sampling, full-width flooding
included, is a set of poulpy-hal operations (`ScalarZnxFillDistribution`,
`VecZnxAddNoise`, `VecZnxBigAddNoise`).
Preparation, decompression and the secret operations dispatch through
`PreparationImpl`, `DecompressionImpl` and `SecretImpl`, whose method docs name the
required or derived body of each method; see the
[OEP documentation](../src/oep/mod.rs) for the available hooks and macros.

A wrapper backend can implement `oep::ReferenceCompositions` to select the
reference compositions and their scratch queries wherever it satisfies the
kernel bounds. This leaves the gadget product steps under the wrapper's
control through `GGLWEProductDigitsStridedImpl`. Use the individual macros
on an unmarked backend if you need to override a selected composition.

Prepared-right tensor multiplication is a `GLWETensoring` operation. Its
`glwe_tensor_apply_prepared_right_tmp_bytes` query sizes the selected implementation;
`glwe_tensor_apply_prepared_right` preserves the left operand and prepared right
operand. Reference free functions remain independently callable. Tensor products
normalize diagonal and pairwise products to full output limbs before subtraction,
then round all tensor columns to the requested precision.

Products of operands prepared once by `glwe_left_operand_prepare` and `glwe_right_operand_prepare`
are `GLWEPreparedTensoring` operations: `glwe_mul_prepared_relinearize_sum` and
`glwe_tensor_apply_prepared` transform no operand and must give the unprepared
products of the ciphertexts the operands were prepared from, bit for bit, whatever
`PrepareHint` each operand was prepared under. One prepared pair runs within
`glwe_mul_relinearize_tmp_bytes`, as one product does.

`glwe_mul_prepared_plain_sum` (`GLWEMulPreparedPlainSumImpl`) sums products of prepared
ciphertexts by prepared plaintexts, each plaintext read through an odd Galois element
(`b_galois` of the convolution sum). It transforms no operand, and one term through
element `1` must equal `glwe_mul_plain` of the sources, bit for bit, whatever
`PrepareHint` each operand was prepared under. It checks its operands against `res`
before writing it.

## Rings

Every core family takes the operand ring as its trait parameter
(`GLWEKeyswitchImpl<Rg>`, `EncryptionImpl<Rg>`) and is selected per ring, as the
[layering contract](../../docs/guides/layering-contract.md#selecting-an-implementation)
states, except the standard-only families (LWE conversion, LWE key switching, the
encryption, preparation and decompression of the LWE keys, packing, GLWE/GGSW rotate,
`mul_xp_minus_one`) and `GLWECIConversionImpl` (the conjugate-invariant conversions, one
standard and one conjugate-invariant operand, and the standard degree switch and
conjugate-invariant key encryption and preparation), which carry no ring parameter and whose
macros a backend registers once. A layout whose producers and consumers are all
standard-only or cross-ring takes no ring: the LWE switching key, the keys between LWE and
GLWE and the conjugate-invariant keys, in every tier, are standard-ring keys.

Inside a hand-written `GGLWEProductDigitsStridedImpl<Rg>`,
`impl_gglwe_product_digits_strided_reference!($ring)` forwards the step hooks it does not
override, `$ring` naming the ring of the enclosing impl (`Rg` in a ring-generic one).

Every serialized ciphertext and key carries its ring in the tag that opens each of
its HAL coefficient layouts, and a reader refuses a stream of another ring with
`InvalidData` before its coefficients. An automorphism key's writer refuses with
`InvalidInput`, and its reader with `InvalidData` before committing it, a Galois
element `p` that is even or whose absolute value is not below the ring's
cyclotomic order `Rg::CYCLOTOMIC_ORDER_FACTOR * n` at the key's degree.

A ciphertext stream (`GLWE`, `LWE`, `GGSW` and their compressed forms) describes
its ciphertext without the receiver: it carries `base2k` and the precision, `k`
or the `k_digit` and `k_aux` of a GGSW, and a read takes them. A `k` that the
limbs do not hold is refused on both sides, before any write with `InvalidInput`
and before the limbs with `InvalidData`: narrow `k` before serializing.

Each of those ciphertexts carries an `Option<Statement>`, opaque bytes
(`statement`, `set_statement`), `None` for no statement and for an empty one.
Core stores them and serializes them after the noise metadata, as a `u64` byte
count, zero for `None`, and the bytes, and never reads them: what they state and
how it is checked belongs to whoever sets them. The count has no bound of its
own. A read stores the bytes as they arrive, so it never holds more than the
stream supplies, but the receiver's buffers no longer bound the read of a
ciphertext: a caller reading from an untrusted peer bounds the stream.

A ciphertext clears its statement wherever it clears its noise estimate (mutable
access to its limbs, narrowing `set_k`, the start of a read), so an operation
that writes an output leaves it without one. A statement is metadata of its
ciphertext: transfers and decompression give the destination the statement of
the source, `None` included, immutable views and clones carry it, and equality
includes it. The GLWE rows of a GGSW carry none, and neither do keys. An output
takes one through `set_statement` of `GLWEToBackendMut`, `LWEToBackendMut` or
`GGSWToBackendMut`, which a type without a statement implements empty.

## Matching the result

An override reproduces the reference as the [layering contract](../../docs/guides/layering-contract.md) states and passes
the corresponding [parity tests](../src/test_suite/parity).

## Respecting storage and scratch

Inputs borrowed through `&T` must remain unchanged. An assign method reads the
destination's old value before overwriting it. Other mutable inputs, such as the
ciphertexts consumed by packing, follow their API's mutation rules. Preserve any
columns, storage and metadata that the operation says it leaves untouched.

A `*_tmp_bytes` query must return enough scratch for the matching operation and
input layouts. Scratch may contain arbitrary bytes on entry. For example, if a
backend reports 1,024 bytes, its test must run with that budget even if the
comparison backend reports 4,096 bytes. Giving both implementations 4,096 bytes
would hide an underestimate.

Public-key generation follows this contract: allocate the caller's arena using
`glwe_public_key_generate_tmp_bytes` and pass it to `glwe_public_key_generate`.
The derived default sizes and uses that arena through the selected secret-key
encryption implementation, without allocating an internal scratch buffer.

Prepared keys and transformed buffers can have different layouts across
backends. Prepare each backend's objects independently and compare the integer
outputs of operations that use them. Host-only inspection and noise diagnostics
have additional host-access requirements; generic backend code must respect
opaque buffers.

A wrapper that shares another backend's prepared layout can borrow its keys.
`GLWESecretPreparedBackendRef::from_backend_ref` requires `SvpPPolLayoutCompatible`.
`GGLWEPreparedBackendRef::from_backend_ref` requires `VmpPMatLayoutCompatible`
and preserves the digit width, stride and row offset of the view.
`GGLWEPreparedBackendRef::as_backend_ref` lends that view back to the original
backend. Both backends must use the same transform word and shared buffer type.
These views keep the ring and never outlive the borrowed operand.

The shared gadget-product and GLWE external-product algorithms need partial
views of DFT limbs. They require `Backend::DFT_LIMBS_CONTIGUOUS = true`. A backend
with another layout must provide its own `GGLWEProductDigitsStridedImpl` and
`GLWEExternalProductImpl::glwe_external_product_dft` with its matching
`glwe_external_product_dft_tmp_bytes` query. The public reference external
product calls these selected methods after any radix conversion, so it can be
retained for another DFT layout. `GLWEExternalProductDftReference` exposes the
contiguous-limb fallback without dispatching back to the override. Incompatible
reference digit loops are rejected at compile time.

## Gadget products

Every gadget product with a GGLWE key decomposes its input exactly. Key
switching, automorphisms, relinearizations, linear transformations, trace,
packing, the LWE conversions and the GGLWE and GGSW key operations refuse an
input wider than the key's `GGLWELayout::max_input_k`, before any write. A
caller drops the bits below by narrowing the input first (`SetK::set_k`). A
key switching the rows of another key covers their width,
`k_offset + dnum * k_digit + k_aux`, guard included, so a key never covers its
own layout. It covers a copy of that key at fewer digits, `gglwe_copy`
(`ggsw_copy` for a GGSW), whose rows round at
`k_offset + dnum' * k_digit + k_aux`; the `_assign` operations switch the copy
in place.

An automorphism key source returns `CoreError::MissingAutomorphismKey` when it
has no key for the requested element. `GetAutomorphismKey::get_automorphism_key`
returns `CoreError::GGLWEKeyUse` if the source supplies a key for another
element. Both checked automorphism and tensor key lookups return
`CoreError::GGLWEKeyTooNarrow` when the key does not cover the requested width.
An operation given a key directly panics through `layouts::assert_key_covers`
on insufficient coverage. An override refuses the same inputs.

References, derived defaults and overrides share the gadget operand, product
window and limb placement helpers of `poulpy_core::gadget` and the refusal
checks of `poulpy_core::layouts` (`assert_key_covers`, `assert_no_row_offset`,
`assert_linear_transformation_into`, `assert_linear_transformation_sum`).

`GetAutomorphismKey::rotation_keys` resolves the Galois element at the operand degree.
It prefers a direct key, then tries the shorter of the forward and backward
power-of-two decompositions first, preferring forward on ties. It checks each
key at the supplied first or subsequent precision and returns the borrowed
views in execution order. Only an absent key permits another decomposition.
`CoreError::RotationKeyLookup` carries the original source error, the precision
and the signed step when a chain fails. If both chains lack a key, it reports
the original direct request. The caller validates the selected keys' layouts
and scratch before applying any switch. Identity needs no key.

## Public keys

`GLWEPublicKey` defines the rank-`r` public key, `GLWEPublicKeyGenerate` its
generation and `GLWEEncryptPk` public-key encryption. A replacement must keep
their draw order from `source_xa`, `source_xe` and `source_xu`: the parity
tests compare the outputs and the source states. A ciphertext's phase is
`m + Sum_l u_l e_l + e_0 + Sum_j e_j s_j`. `GLWEPublicKey` stores its `r`
encryptions of zero as a GGLWE does, one matrix of one row, entry `l` at input
column `l`; `at` and `at_mut` view an entry as a GLWE. The entries are
canonical: generation writes them so, `read_from` trusts the stream, and a
writer through a mutable view must leave them so. `GLWEPublicKeyPrepared` is
that matrix prepared by one `vmp_pmat_prepare`, and the reference encryption
computes `Sum_l u_l pk_l` as one vector-matrix product over the key's leading
`ceil(k_sample / base2k)` limbs, then adds each column's error at `k_sample`
before its single normalization at the output's `k`. The library selects
`k_sample`; the backend only receives it.

Each mask column `c_j = Sum_l u_l a_{l,j} + e_j` is a rank-`r` module-LWE
sample in `(u_1, .., u_r)` with independent uniform masks, and the body is one
more with the pseudorandom `b_l`, so a ciphertext is MLWE(`n`, `r`), the
instance the key rests on. A single ephemeral would give `r + 1` ring-LWE
samples of degree `n` in one secret, so parameters sized for dimension `n r`
would not protect it.

## Component noise

Only the metadata an operation leaves on its outputs is specified. Mutable
access to an output (`to_backend_mut`, row views, `data_mut`, narrowing
`set_k`) clears it, so writing an output leaves `None`; an output returned
unwritten or copied from an input is cleared with `set_noise(None)`. Secret-key encryption,
key generation included, records `ComponentNoise::from_secret_at` with the
encrypting secret's distribution and the output's `k` and rank (scalar LWE: its
dimension). Public-key encryption records `public_key_encryption_noise`; the
derived methods pass `public_key_sample_precision` to
`glwe_encrypt_pk_sampled_at`, which leaves recording to them.
Copies at equal or wider precision
(zero masks appended for a wider rank), preparation, compression, decompression
and transfers keep the source's estimate, recorded after their last write.
Every other operation leaves `None`.
Provenance checks run before any mutation, and delegates only forward calls.

Encryption and construction of fresh collective keys or ciphertexts derive
`ComponentNoise` for their outputs. Secret provenance records the base
distribution and number of secret contributors. The `LWEInfos::noise()` accessor exposes `rank + 1` terms in `[body, mask_0, ...]`
order. Each `FreshNoiseEstimate` records coefficient-noise variance before
secret weighting, in integer units at the common creation precision `k`.
Secret-key encryption records `sigma_fresh^2` in the body and zero in each
mask. Scalar LWE has one term per scalar mask coefficient; terms after the
last nonzero one are not stored.
The square root of each variance is its effective fresh sigma; multiplying that sigma by
`2^-k` gives its torus scale. `variance_at` and `std_dev_at` express the same
historical estimate on another precision grid without adding rounding error.
Positive infinity denotes an unbounded estimate, including numeric overflow.
`phase_noise(n)` reconstructs the standard negacyclic GLWE estimate as
`body + n*E[S^2]*sum(masks)`; `lwe_phase_noise()` uses scalar products and
the LWE secret dimension for fixed-weight and block distributions. After flattening
a rank greater than one fixed-weight GLWE secret, use
`lwe_phase_noise_with_block(n)` with its original polynomial dimension.
For conjugate-invariant products, `weighted_phase_noise(n, 2*n)` gives the
average over coefficients; coefficient zero weighs about `4*n`.

Public-key encryption draws its fresh errors one limb past the output,
`k_sample = min(k + a, (ceil(k/base2k) + 1)*base2k)`. It multiplies only the
key's limbs down to `k_sample` and normalizes once to `k`.
Its estimate follows from the key's metadata and is a second moment averaged
over coefficients. Let the output precision be `k`, public-key precision be
`k + a`, `d = k_sample - k`, rank be `r`, and degree be `n`. Write `V_pk` for a
public-key entry's variance on the key's grid, `q_u = E[u^2]` for the ephemeral
second moment, and `q_S = E[S^2]` for the destination secret's second moment.
`Ring::product_moments(n)` gives the averages of ring products, among them the
product weight `w` (`n`; `2n - 1/n` on the conjugate-invariant ring). In
output-grid coefficient units:

- `I = r*w*q_u*V_pk*2^(-2*a)`, the inherited public-key error; this assumes centered laws or zero inherited mask errors. Noncentered laws with inherited mask error record an unbounded estimate;
- `T = r*w*q_u*(1 + r*w*q_S)*q_t` when key limbs are dropped (`d < a`) and zero otherwise: a dropped balanced-digit tail is uniform over one ulp of `k_sample`, of mean `-2^(-base2k-1)/(1 - 2^(-base2k))` ulps there, and `q_t` is its second moment;
- `F = (1 + r*w*q_S)*sigma_fresh^2*2^(-2*d)`, the fresh body and mask error;
- `R = (1 + r*w*q_S)*q_r` when `d > 0` and zero otherwise: rounding `d` uniform bits, ties to even, has mean 0 and second moment `q_r = (1 + 2*4^-d)/12`;
- `C`, the coherent excess. Noncentered `u` and `S` and the tail mean add up along ring products. With every error split into its mean and an independent fluctuation, `C` sums each product's average second moment from `Ring::product_moments`, less what `T` and `R` count. It is zero for centered laws on the negacyclic ring.

The phase estimate is `V_ct = I + T + F + R + C`. Each component records its
inherited error, `r*w*q_u*q_t` when limbs are dropped, `sigma_fresh^2*2^(-2*d)`,
`q_r` and `C/(1 + r*w*q_S)`.
Smudged encryption replaces the fresh body error by the requested flood, added
after normalization at the output's `k`.

For a centered base secret with coefficient variance `v`, a public key built
from `P` independent shares has `V_pk = P*sigma_fresh^2` and `q_S = P*v`;
its ephemeral still has `q_u = v`. Thus:

| Encryption path | Fresh ciphertext variance at output precision `k` |
| --- | --- |
| Secret key | `sigma_fresh^2` |
| Single-party public key at `k + a` | `(r*w*v*2^(-2*a) + (1 + r*w*v)*2^(-2*d)) * sigma_fresh^2 + T + R + C` |
| `P`-party public key at `k + a` | `(r*w*P*v*2^(-2*a) + (1 + r*w*P*v)*2^(-2*d)) * sigma_fresh^2 + T + R + C` |

For binary secrets, use the second moments in the general formula, including
the squared collective mean. Re-encryption replaces the ciphertext's previous metadata.

The estimate accounts for inherited public-key error and amplification during
key generation or protocol finalization. It is a variance model, not an exact
distribution descriptor for sums or products of errors. A whole GGSW uses the
largest estimate for each component across its columns. Aggregation can sum
independent error variances;
when binary ephemerals reuse one public key, a conservative sum of sigmas
accounts for possible covariance.

This metadata describes fresh encryption. Homomorphic operations clear the
entire output metadata to `None`, even when the inputs have identical metadata or the
operation happens to leave the value unchanged. This includes arithmetic with
plaintexts, normalization, key switching, rotations, extraction and evaluation
conversions. Noise composition is deferred to a later release. Fresh encryption
and key-generation factories record their output metadata after any internal
arithmetic used during construction.

Copies at equal or wider precision, compression, preparation and backend
transfers preserve the recorded estimate and its creation precision. Narrowing
copies clear metadata because re-quantization adds error. Rank padding appends
zero-noise masks; preparation requires equal ranks. Copies also preserve absent
metadata on evaluated ciphertexts.

Equality includes all component estimates and their precision. The `PNM3` wire
format preserves them and validates the component count against the ciphertext
shape. The metadata block stores the lossless distribution tag and payload, contributor
count, precision, logical component count, and the prefix through the last
nonzero variance. Readers restore zero suffix terms after validating the shape.
Readers require the destination's existing component count even when metadata
is absent, and validate payload headers before changing that count. Compressed
readers also require the existing seed count and matrix entry shape. Failed
reads clear metadata while preserving the component count, so retrying a read
cannot turn a prior untrusted shape into a metadata allocation bound.
Unsupported metadata markers are rejected. ENCAPSULATED provenance is recorded
as NONE, retaining an unknown-law estimate without serializing a process-local tag.

## Plaintext metadata

`Option<GLWEPlaintextMeta>` (scale, slot kind, sparsity, slot layout) records what a `GLWE`,
`GLWEPlaintext` or `GLWECompressed` plaintext is, for the scheme that manages
it; `None` claims nothing. Operations never read or write it. Views, clones,
transfers, decompression and serialization carry it, and equality compares it.
The slot layout says which slots carry data and whether rounding errors are
shaped. The scheme sets it on every value it writes, so a reused destination
does not keep the label of its previous value. Readers check a replicated
layout against the slots of the ring the value lives in.

## Testing a replacement

Select the comparison backend with `backend_ref` and the backend under test
with `backend_test` in `core_parity_test_suite!` or
`core_encryption_parity_test_suite!`.
A validated backend can bootstrap another: parity is transitive for the
operations and parameter ranges covered by the tests.

`core_parity_test_suite!` runs its entries on the standard ring unless given
`ring = ::poulpy_hal::layouts::ConjugateInvariant`, which registers the same entries on the
conjugate-invariant ring; `core_backend_test_suite!` and `core_encryption_parity_test_suite!`
take the same `ring` argument, the standard ring by default. A `core_parity_test_suite!` entry of `tests` is the path of a
suite function generic over the two backends then the ring, called as
`test_glwe_keyswitch_parity::<BR, BT, Rg>`, and an entry of `ring_free_tests`
that of a test of standard-only or cross-ring operations, or of one fixing the
standard ring, which takes no ring:
`test_glwe_rotate_parity::<BR, BT>`.

Encryption parity compares the pair on the same seeds, source streams and
[sampling PRNGs](#sampling-laws).

## Running the tests

The shared suites are generic over their backend types. Register and run them
in the crate that supplies those implementations, with its supported parameters.

Run core's own unit tests with:

```sh
cargo test -p poulpy-core
```

Check public documentation with:

```sh
RUSTDOCFLAGS="-D warnings" cargo doc -p poulpy-core --no-deps --features enable-core
```

## Full-precision smudging

Core adds encryption noise and floods with the poulpy-hal operations `VecZnxAddNoise` and `VecZnxBigAddNoise`, whose
contracts, laws and tests are part of the [`poulpy_hal::api`](../../poulpy-hal/src/api/mod.rs) documentation.
Secret-key GLWE encryption accumulates all mask products, the plaintext and the raw draw of `Noise::ENCRYPTION`.
It normalizes the body `-sum_i a[i] * s[i] + m + e` once at the output precision, including when `m = 0`.
The plaintext and result share a degree and radix. The mask transforms use the result's active precision.
The accumulator retains all active plaintext limbs until the final rounding. For a wider plaintext, query
`glwe_encrypt_sk_with_plaintext_tmp_bytes(res, pt)` (also for caller-supplied masks) or
`glwe_compressed_encrypt_sk_with_plaintext_tmp_bytes(res, pt)`. The single-layout queries cover encryption
of zero and plaintexts with at most as many active limbs as the result.
Public-key encryption uses the derived intermediate sampling precision before its final normalization,
as described above. A flood is a `Noise`: a
Gaussian of exact dyadic `sigma >= 1` truncated at six `sigma`, a signed uniform width, or a centered binomial of
parameter `eta`. `Noise::assert_valid_for` checks it against its destination before protocol mutation. Sampling takes no scratch
arena. Distributional exactness assumes uniform private bits.

## Sampling laws

The sampling laws are part of the poulpy-hal API documentation, in
[`poulpy_hal::api`](../../poulpy-hal/src/api/mod.rs). The encryption bodies
derive one seed per column per call from their sources. The module chooses
the default source generator independently of the generators that expand
seeds into fresh uniform masks, errors and secrets. Public-key encryption
samples its ephemeral secret with the secret generator.

Compressed ciphertexts and keys store public mask seeds without a generator
tag. `Module::public_mask_source` fixes ChaCha8 for every step from the root
seed through any entry seeds to the column draws. This also applies to
`glwe_fill_mask_from_seed` and `lwe_fill_mask_from_seed`. A receiver can
therefore reproduce the masks regardless of its local sampling choices.
