# CKKS linear transformation by baby-step giant-step decomposition.

## 1. Goal.

The transform applies a slot map to an encrypted vector, using one layer of diagonal products.
The core evaluator operates on GLWE ciphertexts and accepts plaintext diagonals or ciphertext diagonals of the source rank.
CKKS supplies the encoding, convolution alignment and output precision.
The [implementation map](lt_bsgs_impl.md) traces the reference evaluator through the source files.

## 2. The diagonal method.

A diagonal acts on a rotation or a conjugated rotation of the input.
The [linear transformation guide](../guides/linear_transformation.md) gives the diagonal formula and derives the BSGS factorization.

## 3. BSGS factorization.

Each scheduled diagonal is indexed by a giant and a baby whose composition gives its automorphism over the transform's slots.
The stored diagonal is the original diagonal acted on by the inverse giant automorphism.

## 4. Representations.

A rank-r GLWE has one body column followed by r mask columns.
Normalized coefficients occupy base-2^K limbs in `VecZnx`.
The prepared left and right convolution operands are `CnvPVecL` and `CnvPVecR`.
Products and lazy sums use `VecZnxDft` with backend word type `DftWord`.
An inverse transform can produce extended-precision coefficients in `VecZnxBig` with backend word type `BigWord`, as defined in the [HAL backend layout](../../poulpy-hal/src/layouts/module.rs).

## 5. Inputs and key sets.

The plan represents each automorphism at `GALOIS_ORDER` by its Galois element, a power of 5 with sign determined by the conjugation bit.
Rotations in a diagonal index are taken modulo the power-of-two slot count.
`baby_key_galois` and `giant_key_galois` give the Galois elements of the keys for the chosen rotation schedule.
`galois_elements` reduces their union at the operand's cyclotomic order, sorts it and removes duplicates.
The identity requires no key.
Baby keys are requested at the source precision and giant keys at the destination precision.
Ciphertext diagonals also require a tensor key at the larger of the source and diagonal precisions.

## 6. Algorithm.

### 6.1. Overview.

The evaluator reads prepared baby steps for one input and forms one inner product per giant step.
For a sum of transforms with a shared giant schedule, it combines all terms of each inner product before applying the giant automorphism.

### 6.2. Baby steps.

Preparation normalizes a noncanonical source before preparing the cache.
The identity reads the source directly, including when it is the only entry.
Per-rotation preparation hoists the masks when the cache has at least one nonidentity baby and every nonidentity key has the source limb base.
Each compatible class shares one gadget DFT of the input mask columns.
Whole-limb digits share the source limbs, while other keys share an operand only at the same digit width and gadget input length.
Each key switch incorporates the source body and normalizes the result before the coefficient automorphism.
A base mismatch selects ordinary GLWE automorphisms for the nonidentity babies.

The powers-of-two schedule builds each nonzero baby multiple from the multiple with its highest set bit cleared.
All targets with the same highest bit use the same key in one doubling pass.
The cache includes the intermediate rotations read by these passes.

### 6.3. Giant products and rotations.

With plaintext diagonals, each output column is a sum of convolutions of the corresponding baby column with its diagonal.
The convolution skips the limbs selected by the alignment offset and leaves the signed shift to normalization.
At zero offset, `cnv_offset_to_limb_offset` returns `(0, -base2k)`, leaving a whole-limb shift.
With ciphertext diagonals, the evaluator sums the tensor columns across all pairs and all terms of the giant step in DFT, then relinearizes once.
The rank-one, one-pass relinearization recovers digits only for the column being key-switched.
The other relinearization path normalizes the columns into a tensor, relinearizes it and transforms the result back to DFT.

On the lazy path, an identity giant contributes its DFT product directly.
For a rotating giant, the key switch inverse-transforms and normalizes the product's mask columns for gadget decomposition.
The body addition, automorphism and accumulation all take place in DFT.
This path requires every rotating key to match the product and destination limb bases and to cover the switch input width.
That width is the destination precision for plaintext products and includes any pending low alignment bits for ciphertext products.
The fallback normalizes each product at the destination base and precision before applying its automorphism and adding it to the result.

The powers-of-two giant tree combines odd and even nodes over the signed binary digits of the giant multiple.
At each level it rotates every occupied odd child with the level key and adds it to its even sibling when present.
The highest digit has negative weight.
The same base and width checks select DFT nodes or normalized ciphertext leaves.

### 6.4. Finalization.

The lazy path inverse-transforms and normalizes the completed accumulator or tree root once per output column, applying the remaining shift.
The fallback applies that shift during product normalization and normalizes the final sum.

## 7. Correctness.

The giant automorphism restores each stored diagonal and maps its baby operand to the input acted on by the composed automorphism.
Automorphisms distribute over sums and products, recovering the diagonal method term by term.
In the tree, each odd branch contributes the automorphism of its digit, and their composition along a leaf's path gives its giant element.
Key switching, relinearization and rounding contribute to the error of the encrypted result.

## 8. Reuse and headroom.

A prepared baby supplies every giant step that references it, and resident diagonals can serve successive inputs.
On the per-rotation lazy path, each giant product is summed in its own product buffer, then copied, added or key-switched into the lazy accumulator, which holds the contributions of successive giants until output normalization.
Its numerical headroom depends on the number and magnitude of products accumulated per limb, including contributions from every term of a summed transform.
If t contributions to one coefficient each have magnitude at most B, their sum can reach t * B and require ceil(log2(t)) additional bits.
The backend's DFT precision or reconstruction range and the range of its inverse-transform coefficients bound these accumulations.
`max_base2k` models the admissible radix for a ring degree, product count and failure target under the backend's operand assumptions.
The giant loop does not monitor coefficient growth.

The retained limb window is a separate precision bound.
The [gadget sizing routine](../../poulpy-core/src/gadget.rs) `gglwe_product_accumulation_output_size` includes live precision, extra product limbs below the destination and guard limbs for the accumulated key switches.
The sizing routine caps each key's requested width at its work region.
The lazy giant driver takes the maximum of these widths across keys, then clamps each switch to its key's stored limb count.
With heterogeneous keys, a switch can exceed its own key's work region.

## 9. Cost and level budget.

A per-rotation schedule takes one key switch per non-identity baby and giant step in the plan, which the [guide's cost table](../guides/linear_transformation.md#cost) gives as `(n1 - 1) + (n2 - 1)` when both identity steps are present.
The powers-of-two schedule takes one switch per occupied odd node of each level of its giant tree.
Ciphertext diagonals also require tensor-key switching during relinearization of each giant product, even when both steps are the identity.
The CKKS scale and budget follow one multiplication for the whole transform, including a sum of products at the same alignment.

## 10. Schedule selection.

`LinearTransformationStrategy` selects the factorization, and `BsgsRotations` records how its steps are reached.
The [split strategies](../guides/linear_transformation.md#split-strategies) cover the supported schedules.
Among candidate widths, `optimal_bsgs_giant_step` minimizes the sum of the distinct baby rotations and distinct giant steps (rotation and conjugation bit) the diagonals reference plus their absolute difference, retaining the larger width on a tie.
The plan built at that width also holds the identity baby step.

## 11. Poulpy integration.

The core accepts prepared baby operands and either resident or streamed diagonals through `glwe_linear_transformation_eval_into`.
CKKS computes the alignment and result metadata from the source, diagonal and destination layouts.
For plaintext diagonals the transform preserves the source scale and spends the diagonal's log scale from the source budget, with a further budget reduction when the destination is narrower.

## 12. Validation.

Schedule tests cover sparse and dense groups, the identity baby and required Galois elements.
Noise tests compare hoisted babies with individual automorphisms and compare decrypted transforms across rotation schedules.
Parity tests compare canonical outputs across backends for resident and streamed diagonals, single transforms and sums, and lazy and normalized giant rotations.
