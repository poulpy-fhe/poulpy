# poulpy-core review rules

## API and layouts

- **Core is scheme agnostic.** Core takes scheme information as explicit integers (offsets, precisions), treats plaintexts as opaque pre-encoded polynomials and never reads or writes scheme metadata. No name or type carries a value kind.
- **One method per variant.** Each variant of a public operation is its own method with its own `_assign` form, never merged through an `Option` operand or a caller-named type parameter.
- **Distinct types for distinct meanings.** A key or secret sharing a storage shape with another, but not its meaning, gets its own types and traits.

## Operation bodies

- **Flag per operation class.** A GLWE-writing operation sets the flag after its writes: true after a final normalization at the destination's `k` or on data canonical by construction, false after raw limb arithmetic, the source's for digit-preserving copies and permutations.
- **DFT readers normalize their input.** An operation reading GLWE digits through a DFT, convolution or gadget decomposition normalizes a flag-clear operand first, in place when it holds `&mut`, else into a counted temporary.
- **Canonical at its own `k`.** A result with `k` below its allocation is normalized at `res.k()`, and lowering `k` clears the flag and the noise estimate.
- **One final normalization.** Products, key-switch contributions and sums accumulate in the DFT or big domain, and each output column is normalized once.
- **Summed operations.** A summed operation equals the single operation bit for bit on one term, checks every term before any write, and has a query independent of the term count.
- **Smaller-degree plaintexts.** A product's plaintext operand of degree `n` dividing the ciphertext's is prepared at its own degree and read through the embedding, never resized or lifted in core.

## Keys and gadget products

- **Coverage is `max_input_k`.** A key's coverage is its layout's `max_input_k` alone, asserted through the shared helper at the `k` the product decomposes, which is also the `k` the key is looked up at.
- **Key sources.** A key source implements only the `lookup_*` methods; key users call the checked `get_*` getters.
- **Gadget geometry through the shared helpers.** Gadget operands, digit widths, product limb counts and output windows come from core's gadget helpers in references and overrides alike, never a local formula. Layouts store `k_digit`, never a limb count.
- **Linear-transformation steps are Galois elements.** Diagonals, baby steps and giant steps are Galois elements, composed and compared only through core's Galois helpers. A scheme converts rotations at the core boundary, and its slot order stays in the scheme.

## Noise, sampling and secrets

- **Mutable access clears noise.** Every mutable accessor of a noise-carrying layout clears the estimate before handing out storage, so an output keeps one only when its body sets it.
- **Honest estimates.** An estimate the model cannot compute is positive infinity, never a guess.
- **Sampling goes through hal.** Core holds no sampler: it draws secrets and noise through hal's sampling operations, each call taking a child seed of the caller's source, and masks through hal's fills.
- **Refuse unusable secrets.** Encryption and key generation refuse, before any draw or write, a secret or key they cannot run on (no distribution set, a zero law). They never judge its security.
- **Compressed forms mirror the unprepared ones.** A compressed encryption draws and stores entry for entry as its unprepared form, and decompression restores every metadata field.

## Serialization and transfer

- **No legacy reader.** Core keeps no legacy reader: a wire-format change bumps the format marker, and readers reject every other.
- **Transfers are explicit.** A layout moves between backends only by `TransferInto` into a caller-allocated destination, after asserting equal layouts, and carries every metadata field.

## Capture and proof operands

- **Keep arithmetic independent.** Capture uses the same reference compositions and scratch queries as explicit registration. A fused override reports the same rounding witnesses in the same order as the steps it replaces.
- **Borrow prepared operands.** A captured operation uses the same stored columns and prepared layouts as an ordinary run. Check bit equality and draw order on both rings.
- **Keep circuit and operation together.** A change to an operation with a hand-written circuit updates its circuit and tests in the same diff. Distinguish the key's stored layout from the digit width read by the operation.

## Tests

- **Noise against the model.** A noise test bounds the measured noise by the analytic model on its own layouts plus at most one bit. A wider slack is a documented named constant, and a bound that cannot fail is a finding.
- **Sweeps.** Noise and parity sweeps cover ranks 1 and 2, whole-limb and off-limb digit widths, distinct input, key and output radices, and the precisions around a limb boundary (`base2k - 1`, `base2k`, `base2k + 1`, a partial last limb, 0).
- **Lazy and wide twins.** A DFT reader is also tested on an unnormalized copy of its operand and on one allocated wider than its `k`, both matching the canonical output exactly.
- **Checked helpers.** Tests decrypt and measure through the checked helpers, and gadget-product tests assert the refusal of an input one bit past the key's coverage.
- **Each side's own selection.** A parity helper runs both backends through their public API; only a check of an override against its reference calls a `*_reference` body directly.
