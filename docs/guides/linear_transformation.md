# Linear Transformations in Poulpy

This document describes how Poulpy evaluates a linear map on an encrypted vector.
It covers the global method, the baby-step giant-step decomposition, the way the work is laid out and reused, the split strategies, and a table of the cost in key-switches and modulus.

## Overview

Given a matrix `M` acting on the slots and a ciphertext encrypting a slot vector `v`, a linear transformation produces a ciphertext encrypting `M · v`.
This is the matrix-vector product underlying operations such as `CoeffsToSlots` and `SlotsToCoeffs`.

A slot-domain linear map is a sum of diagonals times rotations:

```text
M · v = Sum_i u_i (.) rot(v, i)
```

where `u_i` is the `i`-th generalized diagonal of `M` (a slot vector, `u_i[l] = M[l, l + i mod m]`), `(.)` is the slot-wise plaintext times ciphertext product, and `rot(v, i)` is the cyclic slot rotation by `i`, realized homomorphically by a key-switched ring automorphism.
The naive cost is one rotation, hence one key-switch, per non-zero diagonal.
Poulpy uses the Baby-Step Giant-Step decomposition to reduce that to the square root of the number of diagonals, and evaluates the whole transform for a single rescale.

The evaluation engine lives in `poulpy-core` and is scheme agnostic.
It operates on GLWE ciphertexts, GGLWE automorphism keys, and prepared diagonals, plaintexts or ciphertexts, through the `GLWELinearTransformationOps` trait.
The CKKS layer in `poulpy-ckks` is a thin wrapper, `CKKSLinearTransformationOps`, that owns the scale and budget accounting, encodes the diagonals, and supplies the galois-element to key map.
No homomorphic arithmetic lives in the CKKS layer.

## Galois elements

The API names every automorphism of a transform, a diagonal, a baby step and a giant step, by its Galois element `p = (-1)^c 5^j`, the automorphism `X -> X^p` (`poulpy_core::layouts::galois_parts` gives `c` and `j`).
The rotation by `i` slots is `5^i` (`galois_of_rotation(i)`), and `X -> X^-1` is `-1` (`poulpy_hal::GALOIS_GENERATOR_CONJUGATION`, which generates the conjugation subgroup, distinct from the rotations of `GALOIS_GENERATOR_ROTATION`).
A transform holds its elements at `GALOIS_ORDER = 4 * MAX_RING_DEGREE`, which the cyclotomic order of every operand divides on both rings, and an evaluation looks up the key of `p` reduced at the operand's order (`galois_at`).
Rotations are taken modulo the slot count of the transform, a power of two, so a diagonal is the composition of its giant and baby steps there (`galois_compose(giant, baby, slots)`).

`LinearTransformationLayout` lists the Galois elements of the non-zero diagonals (`galois`) with the slot count and the strategy.
`LinearTransformationPlan` gives the baby steps (`baby_galois`, the identity first), the giant steps (`giant_galois`) and, per giant step, the baby steps it reads (`index`).
`LinearTransformation` holds the encoded diagonals under the same elements (`baby_galois`, `LinearTransformationGiantStep::galois`, `LinearTransformationDiagonal::baby_galois`), and the prepared baby cache is keyed by them.
The plaintext mirror `Diagonals<T>` and the slot helper `Diagonals::rotate_slots_into` take the elements of rotations only, on core's `RotationSlots`; a scheme whose plaintext layout the generator `-1` permutes too implements `SlotPermutation` for it, and `Diagonals<T, L>` over that layout takes the elements carrying `-1` as well, through `Diagonals::permute_slots_into`.

## Baby-Step Giant-Step factorization

Pick a baby-step count `n1`.
Every diagonal index is factored as `i = n1 * j + k`, with the baby index `k` in `[0, n1)` and the giant index `j` in `[0, n2)`, where `n2 = ceil((max_i + 1) / n1)`.
Because rotation composes additively and distributes over the slot-wise product, the map regroups as

```text
M · v = Sum_j rot( Sum_k uu_{j,k} (.) rot(v, k),  n1 * j )

  uu_{j,k} = rot( u_{n1*j + k}, -n1 * j )      pre-rotated diagonals
```

The inner sum over `k` is the per-giant-step product, and the outer rotation by `n1 * j` followed by accumulation is the giant step.
The pre-rotated diagonals `uu_{j,k}` are plaintexts, encoded and prepared once at setup.

Two rotation families remain.
The `n1` baby-step rotations `rot(v, k)` are computed once and reused by every giant step.
The `n2` giant-step rotations `rot(., n1 * j)` are applied once per giant step.
This replaces one rotation per diagonal with `(n1 - 1) + (n2 - 1)` rotations, minimized when `n1` and `n2` are both close to the square root of the number of diagonals.

The example below shows a transform with diagonals at indexes `0, 1, 2, 4, 5, 8` and a baby-step count of `3`.

```text
diagonals : i in { 0, 1, 2, 4, 5, 8 }        n1 = 3

i = n1 * j + k                                factor each index
  0 -> j=0 k=0      1 -> j=0 k=1      2 -> j=0 k=2
  4 -> j=1 k=1      5 -> j=1 k=2      8 -> j=2 k=2

baby rotations  : rot(v, k) for k in { 0, 1, 2 }     shared by all giant steps
giant steps     : j = 0 over k in { 0, 1, 2 }
                  j = 1 over k in { 1, 2 }
                  j = 2 over k in { 2 }
```

Only the `(j, k)` pairs that correspond to a real diagonal are kept, so empty baby or giant steps never appear and never need a key.

## Algorithm

The evaluation has three phases.

In the baby-step phase the input is rotated into the `n1` baby rotations `rot(v, k)`, each prepared as a left convolution operand that is reused across every giant step.
The input mask is transformed into the convolution domain once and reused by every baby rotation, so the only per-rotation cost is the key-switch against that rotation's automorphism key.
The rotation `k = 0` is the identity and is prepared directly from the input, with no key-switch.

In the giant-step phase each giant step `j` first forms its product, the inner sum `Sum_k uu_{j,k} (.) rot(v, k)`, by convolving each baby rotation with its prepared diagonal and accumulating in the transform domain.
The product is then rotated by `n1 * j` and folded into a running accumulator.
The giant rotation `j = 0` is the identity and is folded in directly, with no key-switch.

In the finalize phase the accumulator is normalized once into the output ciphertext.

The accumulator carries the body and the mask in an un-normalized extended-precision form across the whole giant-step loop.
The body is never normalized between steps; only the mask is dropped to normalized limbs where a giant key-switch needs them, because gadget decomposition requires limb-aligned input.
A single normalization at the end produces the result, so the whole transform consumes one rescale level.

![Baby-step giant-step dataflow: the top row hoists the input into the baby rotations and feeds the giant-step products; the lower insets detail the per-giant product (PROD) and the giant rotation (ROT).](../img/linear_transformation.png)

The diagram reads left to right.
The top row is the baby-step pipeline: the input mask is transformed once (DFT), each baby rotation is a key-switch (VMP, IDFT, add body, normalize, automorphism) prepared as a left convolution operand, and the crossbar feeds those rotations into the per-giant products.
Each product (PROD) is then rotated (ROT) and accumulated, with one normalization at the far right.
The lower-left inset details a single product as a sum of convolutions, and the lower-right inset details a single giant rotation.

## Prepared and streamed diagonals

The diagonals are the right operand of the evaluation.
They can be materialized once into a prepared cache of convolution operands, which is the fast path for a transform evaluated many times, or streamed, where each diagonal is prepared on the fly into a single reused scratch buffer.
The streamed path trades compute for a smaller resident footprint and suits memory-bound backends.
Both paths share the same giant-step loop and differ only in how each product obtains its diagonals.
Diagonals of either rank stream, plaintexts and ciphertexts alike, each diagonal type giving its diagonal as a prepared operand or as a GLWE view the product prepares.
The baby-step cache is prepared once either way.

## Ciphertext diagonals

The diagonals may also be ciphertexts of the source's rank, an encrypted matrix times an encrypted vector.
The rank of the diagonals selects the product: each giant step's products, summed over the terms of a sum, are tensor products relinearized once with the tensor key of the key set, from the tensor columns of every pair summed in DFT (`GLWETensoringImpl::glwe_tensor_apply_prepared_sum_dft`, the baby-step kernel of ciphertext diagonals as `GLWELinearTransformationImpl::glwe_accumulate_giant_steps` is that of plaintext diagonals): through the one-pass relinearization where it applies, which brings back to digits the column it key-switches only, else normalized into a tensor.
The giant-step loop then rotates and sums them as it does plaintext products, with one final normalization.

## Split strategies

The decomposition is controlled by the choice of `n1`, expressed through the `LinearTransformationStrategy` enum, which has four variants.
The first three factor the rotation of each diagonal as above; a diagonal that conjugates puts its conjugation on its giant step.

- `Direct` uses one giant step per diagonal and no baby rotations. It is best for a handful of diagonals.

- `Bsgs { giant_step }` uses a caller-fixed `n1`. This is the knob to align `n1` with the diagonal structure of `M`, for example the stride of an FFT matrix.

- `BsgsPowersOfTwo { giant_step }` is the same schedule evaluated with the keys of the power-of-two multiples of the baby and giant steps only (`BsgsRotations::PowersOfTwo`, whose steps are Galois elements and which takes no conjugating diagonal).
  The baby rotation `k·b` is the rotation of `(k - 2^i)·b` by `2^i·b`, `2^i` the top bit of `k`, so the rotations of one doubling pass share a key and are switched together.
  The giant steps are summed as a binary tree over the two's-complement digits of `j`, `T(u; G) = T(u_even; 2G) + rot(G)(T(u_odd; 2G))`, so the switches of one tree level share a key.
  The doubling takes one key switch per non-zero rotation it holds, as many as with a key per rotation for the baby steps `0..n1`, and the tree one per odd node of each level, up to one more per level than with a key per rotation for contiguous giant digits: `{-1, 0, 1}` take 3 switches instead of 2, `{-2, ..., 2}` 5 instead of 4, and `{-5, ..., 5}` 12 instead of 10.
  The number of distinct keys is about `log2(n1) + log2(n2)` instead of `n1 + n2`, and a product goes through more switches.

- `Hypercube` schedules diagonals that conjugate as well as rotate, `X -> X^((-1)^c 5^j)`, on the hypercube of the generators `5^(2^k)` and `X -> X^-1`.
  The dimensions the diagonals use, adjacent ones that step both ways merged, are each split into a baby and a giant part, cheapest first, which keeps the baby count near the square root of the product of their costs; a dimension that steps both ways steps back by giants.
  When those dimensions do not cover every diagonal, the whole group is split instead: one dimension of the powers of 5, and `X -> X^-1` when a diagonal conjugates.
  It is evaluated with a key per step.

For the cost-optimal width, call the `optimal_bsgs_giant_step` helper on the Galois elements of the diagonals and feed its result into `Bsgs { giant_step }`. It returns `1`, which degenerates to the `Direct` schedule, for a single diagonal or fewer. Otherwise it only considers giant steps that are multiples of the smallest gap between consecutive diagonal rotations, which is cheap for stride structured matrices, and selects the one that balances the baby and giant counts near the square root of the number of diagonals.

The result is invariant to `n1`; only the cost changes, and it bottoms out near the square root of the number of diagonals.

## Cost

For a transform whose non-zero diagonals factor as `n1` baby steps by `n2` giant steps:

| Quantity | Count |
| --- | --- |
| Input transform for hoisting | 1 |
| Baby-step key-switches | n1 - 1 |
| Plaintext convolutions | one per non-zero diagonal |
| Giant-step key-switches | n2 - 1 |
| Output normalizations | 1 |
| Rescale levels consumed | 1 |
| Distinct automorphism keys | (n1 - 1) + (n2 - 1), minus empty steps; about log2(n1) + log2(n2) with `BsgsPowersOfTwo` |

The total number of key-switches is `(n1 - 1) + (n2 - 1)`, minimized when `n1` and `n2` are both close to the square root of the number of diagonals.

The laziness that keeps the accumulator un-normalized has one limit.
The accumulator absorbs the `n1`-term product sum and the `n2`-term giant sum without normalizing, so for a large `n1 * n2` and a small base, the caller must check that the accumulation fits the backend's extended-precision scalar.
