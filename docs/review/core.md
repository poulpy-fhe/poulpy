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

## Proofs

- **Proofs are opt-in.** Everything that names `poulpy-vhe` lives in the `vhe` module, behind the `vhe` feature. The `capture` feature enables the wrapper's marker implementation, storage adapters and explicit product steps. The feature `vhe` enables it.
- **No operation has a proving twin.** An operation is proven as it is: it runs once on `Capturing<BE>` (`poulpy_hal::capture`), under a tap that keeps what a proof needs from inside it, a session derives what lies between its operands from that trace, and is fed its operands. No family, API trait or reference is added for a proof, the operation is never restated and never run twice.
- **Operand helpers are per layout, never per operation.** `vhe::operands` holds what a prover and a verifier need of a layout of the crate, whatever the circuit that reads it: feeding the columns of a `GLWE` to a session and filling them in an instance, by role, and committing to a `GGLWE` evaluation key, feeding it and filling it for a verifier. A helper checks the operand of the circuit against the layout before any write and feeds only what the session waits for. A helper that names one operation is a finding.
- **Reference algorithms stay generic.** Keep proof parameters, observers and proof-specific bounds out of arithmetic and follow the [reference selection contract](../guides/layering-contract.md#names-in-each-crate).
- **Capture preserves the two backend product steps.** The interleaved-digit product and fused inverse transform and normalization run on the base backend when there are no transform-domain addends or caller-supplied witnesses.
Capture supplies the tap's requested witnesses in order inside the fused step.
Addends or caller-supplied witnesses use the witnessed reference.
- **Operands of the backend, as they are.** A captured run takes the operands prepared on `Base` with no copy and no second preparation: `capture::Captured` wraps a `GLWE`, `CapturedSecret` a prepared secret key and `captured_key` a prepared evaluation key.
- **Five circuits are written by hand.** `vhe` states the secret-key encryption of a `GLWE`, its key switch, and the generation under secret keys of a switching key, of an automorphism key and of a tensor key, as functions of their layouts, each beside the reference it states. They are what the circuits `poulpy-vhe-tracer` renders from those references are checked against, and no operation of the crate takes one.
- **A circuit reads what the reference reads.** The limb counts of a circuit are those of the functions the reference sizes its buffers with, called on the same layouts, so its sums are the accumulators the reference normalizes. A circuit that restates a count is a finding, and so is one that accepts a layout it does not state: it refuses it.
- **A step of the reference is a node.** What the reference computes before a product, an input rebuilt at another radix, a body lowered, a layout in digits, is a node writing internal values, in the order the reference runs them. A normalization a circuit written by hand does not state is a precondition its documentation names.
- **A key operand is the key as stored.** A circuit under a key read at a coarser digit width reads the stored row of each digit, so one anchor serves every width. A commitment reads the ciphertexts of a key where they are, and an anchored key is never fed to a session.
- **A circuit states how each secret was obtained.** The secret key is anchored with the distribution it was drawn from, a noise is a sampled value fed with the seed the reference drew it from, and a hidden plaintext carries a bound. A noise stated by a bound alone is a finding. An error that is what a rounding drops is no sampled value: the node that rounds states it.
- **A step that rounds takes an optional witness.** The ordinary reference passes `None`.
A fused override hands over each requested witness and capture reports the corresponding columns in execution order.
- **Same bits, whatever the tap takes.** A captured run writes what the plain operation writes from the same sources on the scratch of its own query, under a tap that takes nothing of its roundings, their sums or their carries, and the three runs report the same roundings. A tap that takes carries adds the scratch the carrying normalization of the backend asks for beyond its plain one, none where the walk writes the carry, and a run under the tap of `poulpy-vhe` adds none on any backend, which `test_suite::vhe` asserts. `test_suite::capture` asserts it on every layout it covers, and holds each sum and each carry a tap took to the kernels of the backend. The CPU backends register it, a parallel one at a degree its normalizations split at, and so does `poulpy-gpu-portable`, whose operands the suites fill through the backend. `poulpy-cpu-oracle` registers the key switch of both suites: it derives its carries, so its trace of carries is the one the tap fills by its own derivation.
- **Circuit and reference move together.** A change to a reference body with a circuit written by hand updates the circuit in the same diff, and the tests of `poulpy-vhe-tracer` run on the result: they hold the circuit to the rendering of the reference, and prove the rendering on a run.

## Serialization and transfer

- **No legacy reader.** Core keeps no legacy reader: a wire-format change bumps the format marker, and readers reject every other.
- **Transfers are explicit.** A layout moves between backends only by `TransferInto` into a caller-allocated destination, after asserting equal layouts, and carries every metadata field.

## Tests

- **Noise against the model.** A noise test bounds the measured noise by the analytic model on its own layouts plus at most one bit. A wider slack is a documented named constant, and a bound that cannot fail is a finding.
- **Sweeps.** Noise and parity sweeps cover ranks 1 and 2, whole-limb and off-limb digit widths, distinct input, key and output radices, and the precisions around a limb boundary (`base2k - 1`, `base2k`, `base2k + 1`, a partial last limb, 0).
- **Lazy and wide twins.** A DFT reader is also tested on an unnormalized copy of its operand and on one allocated wider than its `k`, both matching the canonical output exactly.
- **Checked helpers.** Tests decrypt and measure through the checked helpers, and gadget-product tests assert the refusal of an input one bit past the key's coverage.
- **Each side's own selection.** A parity helper runs both backends through their public API; only a check of an override against its reference calls a `*_reference` body directly.
