# PaCo DFT conventions.

PaCo uses the blockwise CKKS DFT generator for both partial CoeffToSlot and SlotToCoeff'.
Each block contains evaluations of a polynomial modulo `Z^(2C) - i` at the same points in every chunk.
`PaCoSlotOrder::Natural` is the default coefficient order between the two transforms.
`PaCoSlotOrder::BitRevLow` uses the paper's permutation of the low coefficient-index bits.

## Point order and coefficient order.

In the [packing gather](../../schemes/poulpy-ckks/src/layouts/paco/secret.rs), `br(k)` reverses the low `log2(2C)` bits of the index within a block.
The permutation `P` reverses the low `log2(C/2)` bits and leaves the higher bits fixed.
Blind rotation multiplies packed evaluations slotwise, and the chunk trace sums corresponding evaluations.
The partial CoeffToSlot butterflies recover the block coefficients before the psi pairing and mu mask.

| Stage | Natural | BitRevLow |
|---|---|---|
| Packed evaluation at block index `k` | Gather at `br(k)` | Gather at `br(P(k))` |
| Partial CoeffToSlot butterfly factor `M` | Blockwise Encode factor | `P * M * P` |
| Coefficient at slot `v * 2C + j` after the butterflies | Coefficient `j` of block `v` | Coefficient `P(j)` of block `v` |
| Real and imaginary coefficient indices paired at `j < C/2` | `j` and `j + C/2` | `P(j)` and `P(j) + C/2` |
| First Decode factor, when present | Input columns permuted | Raw Decode factor |

The [factor generator](../../schemes/poulpy-ckks/src/layouts/paco/factors.rs) uses `ckks_dft_matrices_gen_blockwise` with `bit_reversed = true` for Encode and `bit_reversed = false` for Decode.
Under `BitRevLow`, the gather applies the input permutation of the conjugated Encode chain.
The reversal commutes with the fold strides, rotation by `C`, the mu mask and the pair-packing factor.
The [cleartext reference model](../../schemes/poulpy-ckks/src/test_suite/paco_reference_model.rs) records natural coefficient order after the butterflies.
With unit CoeffToSlot scaling, the corresponding `BitRevLow` intermediate is that vector permuted by `P`, and a nonunit scaling also multiplies it by the scaling share of each butterfly factor, a standalone psi tail applying its share in the mask.
The [bootstrap tests](../../schemes/poulpy-ckks/src/test_suite/paco_bootstrap.rs) compare both conventions against the same final slot values and error bound.

Under `Natural`, `bit_reverse_columns` replaces the first Decode factor `M` by `M * P` on its `C/2` input columns before composition with packing.
Under `BitRevLow`, the packed pairs are already in the input order of the raw Decode factors.
A leading schedule entry of `1` places packing in its own factor.
For `C > 2` a Decode factor follows it, while at `C = 2` the entire schedule is the pack alone, `[1]`.
A larger first group composes the pack on the input side of its Decode factor.
For `C <= 4` the low-bit permutation is the identity.

## Packing work and homomorphic levels.

Each packed vector has `N/(4hC)` chunks of `2hC` slots.
Both conventions apply the same transform to each block of `2C` slots and gather once per output slot in `pack_chunk_into_with`.
The `BitRevLow` gather also computes `ext_bitrev_low` for that slot.
Packing takes `O(N log C)` work per vector for both the bootstrapping-key plaintexts and the public coefficient encodings.

Partial CoeffToSlot schedules group `log2(2C)` butterfly layers followed by one psi/mu unit.
A final entry of `1` produces `PaCoPsiTail::Mask`, evaluated with a fused conjugate-rotation by `C`, an addition and a plaintext mask multiplication.
A larger final group produces `PaCoPsiTail::Pair`, evaluated as the sum of transforms on the input and its conjugate.
SlotToCoeff' schedules group one pack unit followed by `log2(C) - 1` Decode layers.
The [plan](../../schemes/poulpy-ckks/src/layouts/paco/plan.rs) counts one level for blind rotation, one per group in each chain and `log2(h)` for the product fold.
For uniform schedules with maximum group widths `g0` and `g1`, the total is `1 + ceil((log2(C) + 2)/g0) + log2(h) + ceil(log2(C)/g1)` under either convention.

## Partial CoeffToSlot diagonals.

Conjugation by `P` preserves the diagonal count of each single butterfly layer.
For merged layers the count can change when a group spans the reversal boundary.
At `C = 16`, `conjugate_by_low_bitrev_counts` pins the middle factor of butterfly groups `[2, 2, 1]` at 7 diagonals under `Natural` and 9 under `BitRevLow`.
At `C = 32` and `g0 = 3`, the balanced unit schedule is `[3, 2, 2]`.
Removing the psi unit from the last group gives butterfly groups `[3, 2, 1]`, and the middle group likewise grows from 7 to 9 diagonals.
The table gives the additional butterfly diagonals under `BitRevLow` for balanced schedules with `h = 2`, before fusion of the psi tail.

| Maximum group width | C = 8 | C = 16 | C = 32 | C = 64 | C = 128 |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 2 | 0 | 2 | 0 |
| 3 | 0 | 0 | 2 | 6 | 0 |

## SlotToCoeff' diagonals.

A Decode factor merging `g` layers has at most `min(3^g, C/2)` diagonals before the input permutation.
Permuting the input columns can increase its count up to `C/2`, and composing it with packing gives a factor on a `2C` tile.
The test `bitrevlow_stc_chain_unfolded` pins the per-factor counts at `C = 32` in application order.

| SlotToCoeff' unit schedule | Natural | BitRevLow |
|---|---|---|
| `[1, 1, 1, 1, 1]` | `[4, 14, 3, 3, 2]` | `[4, 3, 3, 3, 2]` |
| `[2, 2, 1]` | `[56, 7, 2]` | `[12, 7, 2]` |
| `[5]` | `[64]` | `[64]` |

`PaCoPlan::stc_fold_cost` returns the total SlotToCoeff' diagonal counts for the schedule in the order `(Natural, BitRevLow)`.

| C | SlotToCoeff' unit schedule | Natural | BitRevLow |
|---|---|---:|---:|
| 8 | `[1, 1, 1]` | 10 | 9 |
| 8 | `[2, 1]` | 18 | 14 |
| 16 | `[1, 1, 1, 1]` | 15 | 12 |
| 16 | `[2, 2]` | 28 | 16 |
| 32 | `[1, 1, 1, 1, 1]` | 26 | 15 |
| 32 | `[2, 2, 1]` | 65 | 21 |
| 64 | `[1, 1, 1, 1, 1, 1]` | 33 | 18 |
| 64 | `[2, 2, 2]` | 83 | 23 |
| 128 | `[1, 1, 1, 1, 1, 1, 1]` | 60 | 21 |
| 128 | `[2, 2, 2, 1]` | 184 | 28 |

## Key material.

Direct evaluation uses four bootstrapping ciphertexts, a tensor key for the product fold and an automorphism key for each element returned by `PaCoPlan::galois_elements`.
[Encapsulated evaluation](../../schemes/poulpy-ckks/src/reference/paco/parallel.rs) also uses a dense-to-PaCo switching key before direct evaluation.
The bootstrapping ciphertexts in a [key bundle](../../schemes/poulpy-ckks/src/layouts/paco/keyset.rs) encrypt secret packings gathered under the slot convention of the plan of the context that generated them, which the bundle's parameter fingerprint does not record.
Its automorphism keys cover the plan's trace and product folds, conjugation, psi tail and factor rotations at their per-factor [BSGS widths](../guides/linear_transformation.md#split-strategies).

`galois_elements().len()` counts the distinct automorphism keys for one plan.
The `galois_element_counts_by_convention` test calls it once per convention with `PaCoPlan::new(10, 2, 32, 29)`, giving `N = 1024`, `h = 2`, `C = 32` and `log_q = 29`.
The trace folds from `N/2` to `2hC` and the product fold runs from `2hC` to `2C`.
The partial CoeffToSlot schedule is `[2, 2, 3]` with a pair tail, the SlotToCoeff' schedule is `[1, 1, 1, 1, 1]` and every factor has BSGS giant-step width 2.
The test sets `log_delta_bsk`, `log_beta_budget` and both chains' `log_delta` and `log_budget` to zero, with scaling `1.0` on each chain.
It pins 22 automorphism keys under `Natural` and 20 under `BitRevLow`.

## Paper-scale example.

At `N = 2^15`, `h = 64` and `C = 8`, each packed vector has 16 chunks of 1024 slots.
With `g0 = 2` and `g1 = 1`, both conventions use 13 levels.

| Stage | Unit schedule | Levels |
|---|---|---:|
| Blind rotation | | 1 |
| Partial CoeffToSlot | `[2, 2, 1]` with a mask tail | 3 |
| Product fold | | 6 |
| SlotToCoeff' | `[1, 1, 1]` with a standalone pack | 3 |

The per-factor SlotToCoeff' diagonal counts at these dimensions depend on the grouping of the pack and the two Decode layers.

| SlotToCoeff' unit schedule | Natural | BitRevLow |
|---|---|---|
| `[3]` | `[16]` | `[16]` |
| `[2, 1]` | `[16, 2]` | `[12, 2]` |
| `[1, 1, 1]` | `[4, 4, 2]` | `[4, 3, 2]` |
