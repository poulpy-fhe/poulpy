# CKKS linear transformation reference implementation.

The [design specification](lt_bsgs.md) gives the factorization, key sets and precision bounds, and the [user guide](../guides/linear_transformation.md) the evaluation phases.

## 1. Map of the module.

The [core API](../../poulpy-core/src/api/linear_transformation.rs) defines `GLWELinearTransformationOps`.
The [reference module](../../poulpy-core/src/reference/linear_transformation.rs) re-exports the schedule and operand types, preparation routines, evaluators and batched product hooks.
The [schedule layout](../../poulpy-core/src/layouts/linear_transformation.rs) holds the integer plan and the generic `LinearTransformation<P>`, whose giant steps store diagonals with their baby Galois elements.

In the [prepared layout](../../poulpy-core/src/layouts/prepared/linear_transformation.rs), `LinearTransformationPrepared<BE, Rg>` aliases the same transform with an owned `PreparedDiagonal` in each slot.
Each prepared diagonal carries its right convolution operand, limb base, precision and plaintext metadata.
`LinearTransformationBabySteps<BE, Rg, L>` stores owned or scratch-backed left operands keyed by the (conjugation bit, rotation) pair returned by `galois_parts`.
The cache records its rotation schedule and the precision of the source used to populate it.

## 2. The BSGS schedule.

`LinearTransformationLayout` holds the diagonal Galois elements, slot count and strategy.
Its `index` method returns a `LinearTransformationPlan` with distinct `baby_galois` and `giant_galois` elements and one list of baby elements per giant.
`build_transform` passes the giant, baby and composed diagonal elements to the caller's encoder.
A transform's own `index` groups the populated pairs, skips empty giants and includes the baby closure required by its rotation schedule.

`Direct`, `Bsgs` and `Hypercube` use `PerRotation`.
`BsgsPowersOfTwo` selects `PowersOfTwo` with the requested giant width as its giant stride.
Its baby stride is the greatest common divisor of the scheduled baby rotations, or one if they are all zero.
`baby_key_galois` enumerates the nonidentity baby keys or the doubling-pass keys.
`giant_key_galois` enumerates the nonidentity giant keys or the keys of tree levels with occupied odd nodes.

## 3. Preparing the operands.

### 3.1. Resident diagonals.

In [diagonal preparation](../../poulpy-core/src/reference/linear_transformation/prepare.rs), `alloc_prepared` derives the plan from a layout and calls `alloc_prepared_from_index`.
Each planned pair receives one `CnvPVecR` with one body column and one column per diagonal mask.
`glwe_linear_transformation_rhs_prepare_reference` checks every encoded diagonal's layout and target slot before filling any slot.
It prepares plaintexts across their physical width with `cnv_pvec_right_prepare`, embedding degrees below `MIN_DEGREE` at that floor.
Ciphertext diagonals are prepared at their own degree and active width, with normalization when needed.

### 3.2. Baby rotations.

In [baby-step preparation](../../poulpy-core/src/reference/linear_transformation/baby_steps.rs), a noncanonical input is normalized before either schedule reads it.
Per-rotation preparation resolves each nonidentity key at source precision and sizes its product from that key.
When at least one nonidentity key is resolved and all resolved keys share the source base, `gglwe_gadget_dft_apply` transforms each mask column once per compatible key class.
Whole-limb digits form one class, and the remaining classes are keyed by digit width and gadget input length.
`gglwe_product_idft_normalize` combines each gadget product with the source body and returns normalized coefficients before `vec_znx_automorphism` permutes each column.
A base mismatch selects `glwe_automorphism` for each nonidentity entry.
The identity reads the source directly.

Doubling passes use the input or an earlier rotated ciphertext as the source of each switch.
Each pass uses one key, with a gadget operand per source when the bases match and ordinary automorphisms otherwise.
`cnv_pvec_left_prepare` writes the resulting ciphertexts into the cache.

## 4. Evaluation.

### 4.1. Checks and path selection.

`glwe_linear_transformation_eval_into_reference` validates one transform and calls `glwe_eval_giant_steps` with one cache and one transform.
`glwe_linear_transformation_eval_sum_into_reference` validates a nonempty sum and calls the same driver.
The [layout checks](../../poulpy-core/src/layouts/validation.rs) require populated giant steps, a common first-diagonal storage width across giants, a common degree after applying the backend floor, and a cached baby for every diagonal.
Summed terms must agree on the ordered giant elements, cache column and limb counts, and the layout, storage width and scale of their first diagonals.

The [giant-step driver](../../poulpy-core/src/reference/linear_transformation/giant_steps.rs) selects plaintext products at rank zero and tensor products for ciphertext diagonals.
The driver requests giant keys at destination precision, one per nonidentity giant or active tree level.
A rotating giant takes the lazy route only when every required key matches both limb bases and its `max_input_k` covers the requested switch width.
For plaintext products this is the destination precision, and for one-pass ciphertext products it also includes the low offset bits left for final normalization.
A schedule with only the identity giant needs no giant key.

### 4.2. Inner products.

`GLWEDiagonalProd` exposes each diagonal through `operand` and supplies `accumulate_giant_prod` for a plaintext giant step and `accumulate_giant_prods` for a batch.
For resident diagonals the batch dispatches to the backend, whose [reference inner product](../../poulpy-core/src/reference/linear_transformation/inner_product.rs) takes one giant step at a time.
The prepared layout collects the baby and diagonal pairs for each output column and calls `cnv_apply_dft_sum` once for that column.
For a sum, the first term writes the batch of DFT products and later terms use one reusable sum bucket per product in the batch.

The [ciphertext product](../../poulpy-core/src/reference/linear_transformation/ciphertext_diagonals.rs) checks every diagonal's degree, base and rank against the destination and its precision and limb count against the first diagonal.
It checks the degree of every referenced baby against the destination degree.
All caches must match the destination rank and the first cache's source precision.
The evaluator requests the tensor key at the wider operand precision.
`glwe_tensor_apply_prepared_sum_dft` sums diagonal and cross tensor columns over every pair in every term of the giant step.
`glwe_relinearize_columns` relinearizes that sum once.
The one-pass path requires rank one, an offset of at least one limb and a matching tensor-key base, and the acceptance of `one_pass_keeps_two_step_noise`.
That check passes when `cnv_offset mod base2k` is zero, or when the digits fit the gadget and the result is no wider than the wider operand, and otherwise requires a tensor key with noise metadata, a secret of known coefficient second moment and a modeled variance at most `1 + ONE_PASS_VARIANCE_SLACK` (`17/16`) times that of the two-step path.
It recovers digits only for the quadratic column and adds the other columns in DFT.
The tensor path normalizes every tensor column, relinearizes and transforms the result back to DFT.

### 4.3. Giant rotations.

On the per-rotation lazy path, `prod_dft` holds a giant product and `lazy_acc_dft` holds the running sum.
An identity giant copies or adds the product directly.
In the [key-switch implementation](../../poulpy-core/src/reference/keyswitching/glwe.rs), `gglwe_product_from_dft` inverse-transforms and normalizes the masks for gadget decomposition and passes the body as a DFT addend to `gglwe_product_fused`.
The fused operation takes the gadget product, adds the body and writes or accumulates the automorphed columns in DFT.
The fallback inverse-transforms each product through one extended-precision column, normalizes it into the destination layout, applies `glwe_automorphism_assign` for a nonidentity giant and adds the ciphertext to the result.

The powers-of-two tree first materializes the giant products as leaves.
The lazy tree batches the odd-node switches at each level through `gglwe_products_from_dft` and combines them with any even siblings.
The fallback tree normalizes the leaves before rotating and adding ciphertext nodes.

### 4.4. Finalization.

The [finalization helpers](../../poulpy-core/src/reference/linear_transformation/lazy.rs) inverse-transform the completed per-rotation DFT accumulator and normalize each column at the destination precision with the remaining signed shift.
For plaintext products at zero convolution offset, `cnv_offset_to_limb_offset` returns `(0, -base2k)`, leaving a whole-limb shift for normalization.
The lazy tree inverse-transforms and normalizes each root column in one call.
Both fallback routes normalize the final ciphertext sum.

## 5. Public entry points and scratch.

`glwe_linear_transformation_eval_into` accepts a baby cache, a transform and a key source implementing `GetAutomorphismKey` and `GetTensorKey`.
Resident and streamed transforms use this single entry point.
Baby preparation requires only `GetAutomorphismKey`, and only ciphertext products request a tensor key.

The [evaluation scratch queries](../../poulpy-core/src/reference/linear_transformation/eval.rs) size concurrently live buffers together and take the maximum over alternative paths.
The plaintext query uses allocated limb counts and a zero whole-limb offset for its widest product.
The lazy route budgets a batch of DFT products, the DFT accumulator and the larger of product work, rotation work and final inverse-transform and normalization work.
The fallback budgets one product, one extended-precision column and one destination-shaped ciphertext beside its work area.
The sum query adds a batch of DFT buckets, and the streamed queries add a right-operand slot and preparation scratch.
Ciphertext product work includes the tensor columns, a result ciphertext and the larger of tensor-product and relinearization scratch.
The plan sizes the intermediate baby rotations and widest doubling pass, or the giant-tree nodes and widest switch level, for the corresponding phase.

## 6. Streamed diagonals.

A streamed plaintext giant step prepares each diagonal once through a single scratch `CnvPVecR` and visits all baby columns before reusing the slot.
`cnv_apply_dft` writes the first diagonal's contribution into each column, and `cnv_apply_dft_add` accumulates subsequent diagonals in place.
For ciphertext diagonals the tensor kernel accepts either a prepared right operand or a GLWE view to prepare for that pair.

## 7. Test coverage.

The [schedule tests](../../poulpy-core/src/reference/linear_transformation/tests.rs) check sparse, dense, single-diagonal and direct plans, the reduced key set and the plan obtained from the selected giant width.
The [noise tests](../../poulpy-core/src/test_suite/noise/linear_transformation.rs) compare hoisted rotations with individual automorphisms across key layouts, decrypt summed and powers-of-two transforms, and check ciphertext products and rejected inputs.
The [parity tests](../../poulpy-core/src/test_suite/parity/linear_transformation.rs) compare canonical outputs across backends for prepared and streamed single transforms and sums, including sub-floor plaintext degrees, ciphertext diagonals and both giant-tree routes.
They exercise the scratch sizes returned by the queries.

## 8. CKKS wrapper.

The [CKKS evaluator](../../schemes/poulpy-ckks/src/reference/linear_transformation.rs) computes the result budget, scale and convolution offset using the multiplication rule for the diagonal rank and delegates evaluation to the core.
The [derived self-caching evaluator](../../schemes/poulpy-ckks/src/oep/derived/linear_transformation.rs) carves only the baby cache on the full-layout path, prepares it and passes the supplied transform to the same evaluator.
For a replicated source with positive shaping depth, it checks the scheduled rotations, evaluates plaintext diagonals on a widened copy under the full slot layout, restores the replicated layout and rounds with `ckks_round`.
The in-place variants evaluate into a temporary ciphertext and copy its data and metadata to the destination.
