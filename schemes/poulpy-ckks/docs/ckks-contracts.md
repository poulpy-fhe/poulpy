# Implementing CKKS operations

Public evaluator calls follow the [layering contract](../../../docs/guides/layering-contract.md). The CKKS crate does not
select a concrete backend or require host storage in these dispatch contracts.

## Reference and derived implementations

Each family's opt-in macro is `impl_<family>_reference_full!`, or
`impl_<family>_derived_full!` when every method is a derived default, `<family>` being the
OEP trait in snake case without `Impl` (`CKKSAddImpl`: `impl_ckks_add_reference_full!`,
`CKKSDFTImpl`: `impl_ckks_dft_reference_full!`, `CKKSAffineImpl`: `impl_ckks_affine_derived_full!`).
`impl_ckks_reference_full!` selects every scalar-independent family that serves both
rings, for each ring, the families `CKKSImpl` bundles minus the standard-only and
cross-ring ones, except rounding, which selects `impl_ckks_round_reference_full!` after
implementing `CKKSShapedRoundingImpl` for each ring. It selects the replicated conversions
(`impl_ckks_replicated_derived_full!`), whose family takes the rounding as a supertrait. The
backend adds the opt-ins of the standard-only families, which act on standard-ring
operands, `CKKSDFTMatrixImpl<F>` among them, of the conjugate-invariant ring maps, which
take one conjugate-invariant and one standard operand, and of the fold, which registers
every input ring; every backend implements `CKKSEncodingImpl<F, Rg>` for each scalar and
each ring, and the PaCo and SHIP coefficient encodings, itself. A backend replacing one of
the umbrella's families selects the others with their own opt-ins.
The table gives the reference of each family.

| OEP family | Canonical implementation |
|---|---|
| `CKKSAddImpl`, `CKKSSubImpl` | [`reference/add.rs`](../src/reference/add.rs), [`reference/sub.rs`](../src/reference/sub.rs): one into and one assign form each, a rank-0 operand taking the plaintext route; adding/subtracting one are derived plaintext compositions. |
| `CKKSCopyImpl`, `CKKSNegImpl`, `CKKSPow2Impl`, `CKKSImagImpl` | Corresponding [`reference`](../src/reference/) modules; multiplication and division by `i` use direct core monomial rotations by `N/2` and `-N/2`; the doubling's query defaults to the `mul_pow2` one. |
| `CKKSMulImpl` | [`reference/mul.rs`](../src/reference/mul.rs), including the left and right preparations, ordinary/prepared and plaintext products. The prepared operands follow poulpy-core's lifecycle in `CKKSLeftOperandPreparedFactory` and `CKKSRightOperandPreparedFactory`: `ckks_{left,right}_operand_prepared_alloc_from_infos` allocate one for a ciphertext layout under a `PrepareHint` and `ckks_{left,right}_operand_prepared_bytes_of_from_infos` give its bytes, directly on `Module` with no OEP method, and `ckks_{left,right}_operand_prepare` fill it with no allocation, rejecting a source of another layout with `InvalidOperand` before any write, within `ckks_{left,right}_operand_prepare_tmp_bytes`; the allocating `ckks_{left,right}_operand_prepare_alloc` are derived defaults, an allocation then a preparation into it. |
| `CKKSDotProductImpl` | [`reference/dot_product.rs`](../src/reference/dot_product.rs): the ciphertext and prepared dot products, relinearized once where the pairs share one product rule; the sum of prepared terms by prepared plaintexts over poulpy-core's `glwe_mul_prepared_plain_sum`, each plaintext read through an odd Galois element, summed in the transform domain and normalized once, every operand checked before `dst` is written; and their scratch. The plaintext dot product lands each pair at the rule of `ckks_mul_pt_into`, offset to the smallest budget, and sums them with poulpy-core's `glwe_mul_plain_sum`, rounded once into `dst` (with shaping on a replicated layout); the prepared query defaults to the ciphertext one. On a replicated layout the ciphertext and prepared dot products sum the products at the shaping depth under the scale, relinearize once and round into `dst` with `ckks_round`. |
| `CKKSLinearTransformationImpl` | [`reference/linear_transformation.rs`](../src/reference/linear_transformation.rs): the preparations, the evaluation over a caller's baby cache and the summed evaluation; `_assign` and the self-caching evaluations are derived defaults, those of a replicated source evaluating on a copy the shaping depth wider relabelled on the full layout, rounded into the result with `ckks_round`. The preparation and every evaluation refuse diagonals of more than one scale, width or slot kind with `InvalidOperand` before any write, and the preparation a destination allocated for another layout or rank. Diagonals of the source's rank are multiplied as ciphertexts with the tensor key of `keys`; the evaluations refuse them, before any write, as `ckks_dot_product_prepared` refuses its pairs (`PreparedOperandLayoutMismatch`, `InvalidOperand` past `base2k` 62), with a baby cache of another width than the source (`InvalidOperand`) and without that key (`MissingRelinearizationKey`) or with one too narrow (`RelinearizationKeyTooNarrow`). |
| `CKKSRotateImpl`, `CKKSConjugateImpl` | [`reference/rotate.rs`](../src/reference/rotate.rs), [`reference/conjugate.rs`](../src/reference/conjugate.rs). |
| `CKKSInnerSumImpl` | [`reference/inner_sum.rs`](../src/reference/inner_sum.rs) (`CKKSInnerSumReference`), registered by `impl_ckks_inner_sum_reference_full!`: `ckks_copy`, poulpy-core's summed trace over a window of levels, forward for the inner sum and reversed for the replicate, and, for a mean, `ckks_div_pow2_assign`, on a replicated layout on a copy the shaping depth wider, rounded into the result with `ckks_round`; the Galois elements are poulpy-core's `glwe_trace_galois_elements` over those levels at the ciphertext's degree. |
| `CKKSPlaintextVecImpl` | [`reference/plaintext.rs`](../src/reference/plaintext.rs). |
| `CKKSRoundImpl`, `CKKSShapedRoundingImpl` | [`reference/round.rs`](../src/reference/round.rs): `ckks_round_reference` runs the backend normalization, or `ckks_shaped_round` on a replicated layout, and its query covers both. `ckks_shaped_round` and its query default to `shaped_round_reference`, which composes, column by column, backend normalization with the internal `ckks_shaped_round_correction` hook. The hook operates on resident buffers and defines the two correction limbs; it needs no host-accessible storage in the generic reference. |
| `CKKSReplicatedImpl` | Derived defaults ([`oep/derived/replicated.rs`](../src/oep/derived/replicated.rs)), registered by `impl_ckks_replicated_derived_full!`: the conversions between CKKS and a replicated slot layout over the selected linear transformation, inner sum, copy and rounding, and their query. |
| `CKKSEncryptionImpl` | [`reference/encryption.rs`](../src/reference/encryption.rs), for encryption and decryption. |
| `CKKSEncodingImpl<F, Rg>` | [`reference/encoding.rs`](../src/reference/encoding.rs) (`CKKSEncodingReference<BE, F, Rg>` for the coefficient codecs): slot ordering, transform normalization, and quantization behind the four required kernels `ckks_{quantize,dequantize}_coeffs_into` and `ckks_encoding_buffer_{slots_to_coeffs,coeffs_to_slots}_assign_with_plan`; backend-owned plans and cache. The six API operations are derived defaults that check the buffer and plaintext shapes and read the plans from the cache. |
| `CKKSDFTMatrixImpl<F>`, `CKKSDFTImpl` | [`reference/dft`](../src/reference/dft/) (`CKKSDFTMatrixReference<BE, F>`, `CKKSDFTReference`): matrix generation, preparation, and evaluation. The six standard/split/repack direction wrappers are derived defaults. A prepared matrix is allocated by `CKKSDFTMatrixPreparedFactory::ckks_dft_matrix_prepared_alloc_from_infos` from the unprepared one and filled by `ckks_dft_matrix_prepare` with no allocation, which refuses a matrix of another layout with `InvalidOperand` before any write; the allocating `ckks_dft_matrix_prepare_alloc` is a derived default. The evaluation reference starts the chain of a plan on a replicated layout with its normalized trace. |
| `CKKSFactoredPolynomialEvaluationImpl` | [Factored polynomial evaluation](../src/reference/factored_polynomial.rs) on both rings, registered by `impl_ckks_factored_polynomial_evaluation_reference_full!`: the program runs on the poulpy-core engine over the selected products and additions, with its temporaries and prepared right operands in the caller's arena. Its selected scratch query counts them and the nested operations. |
| `CKKSPolynomialEvaluationImpl` | The [derived defaults](../src/oep/derived/polynomial_evaluation.rs) evaluate the stored programs of a BSGS polynomial, real or complex plaintext constants alike, through `CKKSFactoredPolynomialEvaluationOps`, and size them from the factored query. One-shot evaluation builds the power basis first in the caller's arena. |
| `CKKSEvalModImpl` | [`reference/eval_mod.rs`](../src/reference/eval_mod.rs), including the selected scratch query. Serves both rings; the conjugate-invariant ring refuses `ExpCmplx`. |
| `CKKSEncapsulatedModUpImpl` | [`reference/bootstrapping/mod_raise.rs`](../src/reference/bootstrapping/mod_raise.rs) (`CKKSEncapsulatedModUpReference`). |
| `CKKSModUpFirstFactorImpl` | [`reference/first_factor.rs`](../src/reference/first_factor.rs) (`CKKSModUpFirstFactorReference`): the modulus raise projecting on the subring of a gap and applying the prepared first `CoeffsToSlots` factor with an optional keyless prefix and one switch per normalized group while the raised ciphertext is small, registered per type by `impl_ckks_mod_up_first_factor_reference_full!`. |
| `CKKSBootstrappingImpl` | [`reference/bootstrapping/`](../src/reference/bootstrapping/) (`CKKSModRaiseReference`, `CKKSBootstrapEvalModReference`, `CKKSEvalLutReference`), registered by `impl_ckks_bootstrapping_reference_full!($be)`, whose EvalMod on the conjugate-invariant ring runs on the same module: the steps `ckks_mod_raise`, `ckks_bootstrap_eval_mod` and `ckks_eval_lut` and their queries. `ckks_bootstrap`, `ckks_functional_bootstrap` and their queries are derived defaults ([`oep/derived/bootstrapping.rs`](../src/oep/derived/bootstrapping.rs)) over the selected steps, `ckks_bootstrap` on either route of the plan. |
| `CKKSFoldLayoutImpl`, `CKKSFoldImpl<R>` | [`reference/fold.rs`](../src/reference/fold.rs): `CKKSFoldLayoutReference` and `CKKSFoldReference<BE, R>`, a crate-private per-ring step around ring packing; `impl_ckks_fold_layout_reference_full!` selects the layout and scratch query, and `impl_ckks_fold_reference_full!` registers every input ring the reference folds. |
| `CKKSPaCoCoeffEncodingImpl`, `CKKSShipCoeffEncodingImpl` | Scheme embeddings exposed by [`reference::encoding`](../src/reference/encoding.rs), with explicitly named host reference helpers. |
| `CKKSAddManyImpl` | [`reference/composite.rs`](../src/reference/composite.rs) (`CKKSAddManyReference`), registered by `impl_ckks_add_many_reference_full!`: the lazy sum over the selected additions and copy, normalized in place by poulpy-core. |
| `CKKSMulAddImpl`, `CKKSAffineImpl`, `CKKSMulSubImpl` | Derived defaults ([`oep/derived/composite.rs`](../src/oep/derived/composite.rs)): multiply-accumulate and affine forms over the selected products, additions and subtractions. |
| `CKKSApproximationImpl` | Derived defaults ([`oep/derived/approximation.rs`](../src/oep/derived/approximation.rs)): the interval map through the selected power-of-two, copy, addition or affine operation, then the selected polynomial evaluation; sized by `ckks_all_ops_tmp_bytes` and `ckks_eval_poly_tmp_bytes`. |
| `CKKSCIRingMapImpl` | [`reference/ring_map.rs`](../src/reference/ring_map.rs) (`CKKSCIRingMapReference`), registered by `impl_ckks_ci_ring_map_reference_full!`: the core conjugate-invariant embedding and trace composed with the key switch, at the shaping depth with a shaped rounding on a replicated layout, every refusal before any write. |
| `CKKSPaCoImpl` | Standard-only: [`reference/paco`](../src/reference/paco/) (`CKKSPaCoReference`), registered by `impl_ckks_paco_reference_full!`: the sequential and parallel PaCo drivers, their scratch queries and the slot product `ckks_slot_product_assign` with its query, over the selected CKKS and core operations (`ckks_dot_product_pt` for the blind rotation, `ckks_inner_sum_assign` for the trace) and `CKKSPaCoCoeffEncodingImpl`. |
| `CKKSShipImpl` | Standard-only: [`reference/ship`](../src/reference/ship/) (`CKKSShipReference`), registered by `impl_ckks_ship_reference_full!`: the SHIP drivers and their query and the hoisted mux rotation, over the selected CKKS and core operations (`gglwe_product_fused` for the mux), `ckks_dot_product_prepared_pt` for the masking, and `CKKSShipCoeffEncodingImpl`. |

`CKKSImpl` aggregates capabilities; it does not choose operation
implementations. Every API method dispatches through a same-named OEP method;
compositions of selected operations are that method's derived default.

## Operand degrees

Every operation takes ciphertexts of any degree `n` up to the module's: an
implementation allocates and carves its working ciphertexts at the operand's
degree and takes Galois elements at the operand's order
`Rg::CYCLOTOMIC_ORDER_FACTOR * n` and slot counts from `n`;
`CKKSModuleInfos::ckks_galois_element` and `ckks_max_slots` answer at the
module's degree. Every fallible operation refuses a ciphertext or
linear-transformation diagonal above the module's degree before any write or
scratch carve, with `EncryptionDegreeMismatch` for encryption and decryption and
`InvalidOperand` otherwise, so poulpy-core's degree assertion is never reached;
a plaintext, a constant included, embeds into its ciphertext's degree, which its
own divides. Queries size a
temporary at its operand's degree or the module's, never below. PaCo and SHIP run at the degree of their plan, at most
the module's. A bootstrapping context bootstraps ciphertexts of degree `2·g`
times the slots of its transforms, `g` the gap of its plaintexts, or of degree
`2^log_n` on a replicated layout, the degree its plan names, on a module of
that degree or wider, or of twice that degree when the plan runs EvalMod on the
conjugate-invariant ring, and the bootstraps take ciphertexts of that degree,
labelled in the subring of the gap.

## What an override must preserve

An override reproduces the reference as the [layering contract](../../../docs/guides/layering-contract.md) states. CKKS
metadata is observable: `k`, radix, rank, `log_delta`,
`log_sparsity`, and `SlotsKind` must agree, and `log_budget` remains derived from
`k - log_delta`. Preserve the core canonical flag and
canonical-at-`k` representation. Prepared objects and encoding plans belong
to their backend; compare their operation results rather than opaque storage. A
preparation's `PrepareHint` may select its representation, never the bits of the
products that read it.

The resident encoding contracts take backend scalar buffers. Host reference
helpers carry their own host-access requirements; a native override does not
inherit those bounds. Quantization rejects non-finite or out-of-range values
before writing the plaintext, including when the scalar's integer casts would
otherwise saturate, and on the full layout a coefficient the limbs of the
plaintext do not hold: a plaintext holds integers, whatever its scale.

## Scratch

Use the selected implementation's scratch query for the same layouts and
parameters passed to execution. In particular, `ckks_copy_tmp_bytes(dst, src)`
receives both layouts because narrowing, radix conversion, and intermediate
storage depend on their relationship. Likewise, `ckks_decrypt_tmp_bytes(pt, ct)`
includes the plaintext allocation width even when its effective precision is
lower. A plaintext-product query takes the plaintext of the call, or a layout of
its degree and `k`, since its scratch follows that degree: a constant of degree 1
reserves less than a plaintext of the ciphertext's degree. Add/subtract-one calls use `ckks_add_one_tmp_bytes` and
`ckks_sub_one_tmp_bytes`; their derived queries follow the selected
add/subtract implementations and reserve the unit plaintext in the arena. An override may report a
different size from the reference. EvalMod's query dispatches through
`CKKSEvalModImpl::ckks_eval_mod_tmp_bytes`, so replacing its evaluation and
workspace policy does not pin execution to the reference budget.

DFT matrix generation uses `ckks_dft_matrix_new_tmp_bytes`, preparation
`ckks_dft_matrix_prepare_tmp_bytes`; raw evaluation and format wrappers use
`ckks_dft_tmp_bytes`. Bootstrap sizing includes the selected
DFT queries. Their reference budgets include selected Core and CKKS operations.
Bootstrap compilation is staged for the same reason: the preparation budget depends on the generated matrices, so `BootstrappingContextPrepared::compile_unprepared` returns them unprepared, `compile_unprepared_tmp_bytes` reports the budget of the first stage, `prepare_tmp_bytes` the selected budget of the second, and `prepare` produces the context.
`compile` runs both stages on one arena, which must then also cover both budgets.
Polynomial evaluation is sized by its own queries, `ckks_eval_poly[_from_power_basis]_tmp_bytes` and
`ckks_eval_poly_factored_tmp_bytes`, which `CKKSAllOpsTmpBytes` does not cover. PaCo and
SHIP coefficient-encoding hooks report their own workspace requirements and refuse
a smaller arena themselves.

The paired harness gives each implementation its own advertised scratch
capacity, poisons it, and checks surrounding guards through explicit transfers.
Input preservation and failure behavior are checked separately from numerical
parity.

## Testing a replacement

Enable `test-utils` and register the relevant helpers from
[`test_suite::parity`](../src/test_suite/parity/) with
`ckks_parity_test_suite!`. Both the comparison backend and tested backend, the
scalar, the ring and the test parameters are caller-selected: the optional
`ring = ..` argument of `ckks_parity_test_suite!` and
`ckks_encryption_parity_test_suite!` is `::poulpy_hal::layouts::Standard` when
absent, the conjugate-invariant lists passing
`ring = ::poulpy_hal::layouts::ConjugateInvariant`, and
`ckks_parity_test_suite!` calls each helper of `tests` as
`helper::<BR, BT, F, Rg>` and each of `ring_free_tests`, a test of
standard-only or cross-ring operations or one fixing the standard ring, as
`helper::<BR, BT, F>`. A
previously validated implementation can validate another: this is transitive for
the same operations and supported parameter ranges. No particular backend is a
mandatory oracle.

The paired helpers upload identical logical fixtures and prepare keys, plans,
and transformed objects independently. They compare canonical coefficients and
metadata, using numerical tolerances for encoding/transform rounding where
appropriate. Diagonals sit at the degree of their period on every backend, below
a backend's minimum degree too, so their storage compares as is. The tested buffers remain opaque; the harness uses explicit
transfers instead of `HostDataRef`/`HostDataMut` bounds.

Encryption parity compares the pair on the same seeds: by the sampling laws of
`poulpy-hal`, modules of the same PRNG draw the same values from a seed. The
sampling tests of `poulpy-hal` and the independent mathematical conformance
suite run separately.

Register `ckks_determinism_test_suite!(mod <name>, backend = <type>)` for each
backend type, adding `, f32` when the type encodes in `f32`. It checks the
encoding and the setup constants, in `f64` and `Quad` (and `f32`), against the
frozen fixtures of
[`test_suite/determinism.txt`](../src/test_suite/determinism.txt), which every
backend reproduces byte for byte. A type serving the conjugate-invariant ring
also registers `conjugate_invariant_determinism_test_suite!(mod <name>, backend = <type>)`,
which checks its encoding in `f64` and `Quad` against the same fixtures.

Register each supported operation/scalar combination in its backend crate.
Encoding and DFT matrix generation accept any scalar satisfying their generic
bounds when the backend implements that precision; paired coverage includes
`f32` where supported. PaCo and SHIP coefficient encoding instead require the
sealed `CKKSPaCoScalar` and `CKKSShipScalar` traits, which permit only `f64` and `Quad`.
Their residue modulus must also fit exactly below the scalar's mantissa limit.

Existing paired cases exercise arithmetic and plaintext variants, encoding
plans/codecs, DFT formats, polynomial/EvalMod evaluation, ModUp branches,
PaCo/SHIP embeddings, metadata, and mutation boundaries. The independent suite
also tests complete pipelines. Passing these cases establishes evidence for the
covered parameters, not a proof for every possible circuit or layout. Concrete
registrations, runtime selection, and commands belong in the
[repository README](../../../README.md) and backend test modules.

