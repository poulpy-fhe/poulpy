# Verifiable Homomorphic Encryption

`poulpy-vhe` defines how to state and prove the arithmetic of a Poulpy computation.
A proof can state that a ciphertext is a well-formed encryption under a committed secret key, that a key satisfies its generation circuit, or that a ciphertext is the result of evaluating a circuit on other ciphertexts.
A single API covers all three cases.

The only Poulpy dependency is `poulpy-hal`.
The caller supplies a circuit, an arithmetic backend for `Module<BE>` and a proof system for `Prover<P>` and `Verifier<P>`. The crate provides the interfaces, capture and replay tools, and generic tests. Concrete proof systems implement these interfaces separately.

## Run a capture

The [GLWE normalization example](../../backends/poulpy-cpu-portable/examples/vhe_capture.rs) runs from the workspace root with no proof backend.

```sh
cargo run -p poulpy-cpu-portable --features enable-vhe --example vhe_capture
```

It narrows the body and mask of a public GLWE from two limbs to one. The example checks the
schedule once, runs it twice with different inputs and compares the output and each saved column
with the result of `glwe_normalize` on the original module.

The Rust snippets below illustrate individual calls with caller-provided operands and backends.
The [operation contracts](../../poulpy-vhe/docs/vhe-contracts.md) hold the tables every operation shares, and the rustdoc of `poulpy_vhe::api` holds one contract block per operation.

## Vocabulary

A *proof system* lets a *prover* convince a *verifier* that a statement holds. Verification cost depends on the proof system.
A proof system has *zero knowledge* when the proof reveals nothing of the prover's secrets beyond the statement.
A backend declares it with `ProverBackend::ZERO_KNOWLEDGE`. A chain with a secret key, a private value or a sampled value requires zero knowledge, except on transparent test systems such as [the oracle](#the-oracle).
A *commitment* binds its author to a value. A backend specifies what its commitments reveal through [`ProverBackend::ANCHOR_DISCLOSURE`](#anchors-and-openings).

| Term in the crate | Meaning |
|---|---|
| `Circuit` | the constraints one block of a computation obeys |
| `CircuitChain` | the ordered graph of blocks that forms the statement of a proof |
| `CircuitCoins`, `CircuitMask` | what the randomness of a block is derived from, and a public value its computation draws uniformly |
| `ProverBackend` | a proof system and one implementation of it |
| `Prover<P>`, `Verifier<P>` | the handles operations are called on, as `Module<BE>` is for the arithmetic |
| `ProverSession<P>` | a proof in progress |
| `Anchor`, `Opening<P>` | a commitment to a secret key, an evaluation key or a constant, and what its owner keeps to prove statements about it |
| `ChainBindings<BE>` | the public values a verifier holds |
| `Proof` | what the prover sends |
| `ProofArena<P>` | the working memory of a proof system |

## What is proven

A Poulpy computation runs a sequence of `poulpy-hal` operations.
Those operations are exact on integers, except where they normalize.
A `poulpy-vhe` circuit describes constraints on the inputs, intermediate values and outputs of that sequence.

Prover and verifier agree on these constraints independently of higher-level operations.
For example, a circuit can describe an encryption or a key switch through additions, automorphisms, products and normalizations of polynomials.

The statement uses the value model of `poulpy_hal::api`.
A value is one column of limbs read at a radix width `base2k`, with limb `j` weighted by `2^(-base2k * (j + 1))`.
A normalization rounds a sum at a precision `k` and writes its canonical digits.

## Circuits

A `Circuit` is a list of values and a list of nodes.

A normalization node states that a sum of terms, rounded at precision `k`, is a canonical value or an integer.
A term is an integer, times a power of two, times a monomial `X^rotate`, times the product of one or two factors.
A factor reads a value through an automorphism, whole or on a window of its limbs.
It can also read one coefficient of a value, as a constant polynomial.
The factors share a radix width. Each source degree `n` divides the degree `N` of the node.
Apply the automorphism at degree `n`, then include the factor by `X -> X^(N/n)` before applying the monomial.
For example, including `3X` from the ring of degree 16 into the ring of degree 64 gives `3X^4`.

Additions, automorphisms, rotations and products before a normalization can all appear as terms of the node that normalizes their result.

A gadget product is one node this way.
Digit `i` of the input is a window of its limbs. Its product by row `i` of the key contributes one term.

```text
p = canon(sum_i a[i] * k_i)    a[i] is a window of the limbs of a, k_i a row of the key
```

A computation also has steps that normalize nothing, such as adding the limbs of one value to another and leaving the carries for later.
A node that *writes limbs* writes the sum limb by limb, without carrying or rounding.
Each term reads one or two factors at the `base2k` of the value it writes.
Before a shift, a single factor contributes its limb `j` to output limb `j`, while a pair contributes the products of limbs `u` and `v` with `u + v + 1 = j`.
For example, with `base2k = 12` and `shift = 12`, the product of the two leading limbs lands in output limb 0.
Multiplying the embedded `3X^4` above by a leading limb of `7` therefore writes `21X^4` there.

A gadget whose digits are not whole limbs lays its input out in digits first.
A node that *writes digits* reads one value at the same degree and radix as its output.
It writes the digits of `k` bits as `vec_znx_gadget_decompose` lays them out.

Only the standard ring supports monomial rotation.

One node rounds the body of a secret-key encryption at the ciphertext precision.

```text
c = canon(-sum_i a[i] * s[i] + pt + e)
```

A value has one of five kinds, which say who holds it and what a proof states about it.

- The verifier holds the **public** values it needs for the statement.
- An **anchored** value is a column bound by a commitment. For a secret key, the anchor states its distribution and any fixed Hamming weight. For an evaluation key or a constant, it states that the column is canonical.
- A **private** value is a secret input such as a hidden plaintext. The proof states that it is canonical at a precision and within any bound specified by the circuit.
- A **sampled** value is a secret input drawn from a seed. The proof states that the value follows from a seed under the sampling law and PRNG specified by the circuit.
- An **internal** value is an intermediate result the verifier need not supply.

In the encryption above, `c` and the mask columns `a[i]` are public, `s` is anchored, `e` is sampled and `pt` is private within a bound.
The proof binds the full draw of `e` to its seed, even when it exceeds the signed range of the ciphertext precision. The carry belongs to the complete sum.

### What a proof states of a secret input

The circuit specifies the claim about each secret input.

| Secret input | What is proven |
|---|---|
| A secret key | Its coefficients are in the support of its distribution, as [`AnchorLaw`](../../poulpy-vhe/src/layouts/anchor.rs) lists: `{-1, 0, 1}`, `{0, 1}`, `{0, 1}` with at most one nonzero coefficient per block for `BinaryBlock(b)`, or zero. Under a fixed-weight law, exactly `h` are nonzero. |
| A noise sample | Its limbs match those `vec_znx_add_noise` writes from a seed the prover holds, under the PRNG and law the circuit names. |
| A hidden plaintext | Each coefficient lies in `[-bound, bound]` in units of its precision when a bound is specified. |

The circuit supports centered binomial noise.
Its sampling law reads a fixed number of bits per coefficient, so a circuit can describe each draw with a fixed number of operations.
A bound alone would allow any noise in range, including zero. The sampling constraint ties the noise to a seed.

The verifier builds the circuit independently from the agreed layouts and public parameters.
A circuit is on one ring, standard or conjugate-invariant.

### Operands and roles

Each non-internal value is one column of an *operand*, such as a ciphertext.
An operand has a role.

| Role | What it is |
|---|---|
| `Input` | an encrypted input |
| `Plaintext` | a plaintext input, public, or private when the prover hides it |
| `Key` | an evaluation key, public or anchored |
| `Constant` | a constant of the computation, such as a lookup table, public or anchored |
| `Output` | an encrypted output |
| `Secret` | a secret key, anchored |
| `Noise` | noise the prover drew |

The circuit describes the layout of a constant operand. Its data comes from the caller.
The verifier holds a public key or constant, and an anchor to an anchored one.
The anchored operands of a circuit are its anchors, in the order of its operands.

Call `Circuit::column(role, index, col)` to find column `col` of operand `index` with the given role.
A proof system uses the value kind and, when needed, the operand role.
A public `Constant` can use the full signed word. Other public inputs have the limb bounds given by the [operation contracts](../../poulpy-vhe/docs/vhe-contracts.md).

## Chains

A long computation can be split into smaller circuits.
A `CircuitChain` spreads it over *blocks* that follow one another, each one assignment of a circuit.

```text
          ct0, evk                      evk
             |                           |
        +----v----+        ct1      +----v----+
        |   C0    |---------------->|   C1    |-----> ct2
        +---------+       wire      +---------+
```

A *wire* connects a source in an earlier block to a destination in a later block.
The output `ct1` of `C0` and the input of `C1` refer to the same value.

A chain can branch and rejoin. A block may take values from several earlier blocks, and several blocks may use the same value.
If several blocks take the same value, point every wire to the block that first supplied or computed it.
The wire order is part of the chain's [canonical encoding](../../poulpy-vhe/src/layouts/chain.rs).

```text
        +---------+       +---------+       +---------+
ct0 --->|   C0    |------>|   C1    |------>|   C2    |-----> ct3
        +---------+       +---------+       +---------+
             |                                   ^
             +-----------------------------------+
```

A proof system proves the blocks in the order of the chain, into one proof.
The proof system determines how to combine evidence for successive blocks.
The session retains values until their last use. Here the output of `C0` is live until `C2` is proven.
`CircuitChain::live` lists the wire sources needed after each block.
It leaves out shared public keys and constants, which the session retains through the last block that reads them, even across intervening blocks that do not use them. `vhe_session_arena_bytes` accounts for both.
A block order that keeps fewer values live at once reduces the number of columns that need to cross block boundaries.

Three rules follow from this shape.

- **The verifier supplies public inputs once.** A chain automatically exposes a forwarded input at its source block. A computed output passed to a later block stays internal unless the source block lists it in `external_inputs`. In the first chain the verifier holds `ct0`, `evk` and `ct2`. The proof connects both uses of `ct1`.
- **Keys, constants and secrets are the chain's.** A block names the evaluation keys, the constants and the secret keys of the chain its circuit reads. They are given once, whatever the number of blocks, and a block has only those it uses.
- **The chain is the statement.** A proof names its chain by a digest. Prover and verifier each construct the chain from the agreed layouts.

Three independent encryptions under one key can share one circuit in three blocks without wires.

### Wires between rings and degrees

Each block is of one ring and evaluates at the degrees of its circuit. The blocks of a chain can be of both rings.
A key, a constant or a secret key is of one ring, that of every block that reads it.

A wire carries its source unchanged or its image under a [`ColumnMap`](../../poulpy-vhe/src/capture/backend/mod.rs):

| Map | Destination |
|---|---|
| `Identity` | the source, at the same ring and layout |
| `SwitchDegree` | the same ring at another degree |
| `EmbedCI` | the standard ring, from the conjugate-invariant ring of half its degree |
| `RelativeTrace` | the conjugate-invariant ring, from the standard ring of twice its degree |

`CircuitChainBlock::mapped` adds a wire with a map. An identity wire aliases its source at exactly the same layout.
Point every further use at the original source. The other maps create a new value that can supply later wires.
They keep the radix width and drop or zero-extend trailing limbs. If a word cannot hold the exact integer image,
verification rejects the proof.

The prover never feeds a wire destination and the verifier never binds it. Replay can retain a mapped image
for a later derivation. An identity wire reads the original column.

### What a block reads of the chain

A model of three layers is three blocks of one circuit, each with its own weights and all with one evaluation key.

```rust
let block = |layer: usize, wires| CircuitChainBlock::new(0, wires).with_keys(vec![0]).with_constants(vec![layer]);
// Connect each layer's output to the next layer's input.
let wires = |block: usize| vec![CircuitWire { block, from: output, to: input }];
let chain = CircuitChain::new(vec![layer_circuit], vec![block(0, vec![]), block(1, wires(0)), block(2, wires(1))]);
```

The circuit has one `Key` operand and one `Constant` operand.
The blocks all name key 0. Each names its own constant, so the chain has one key and three constants.
A block names one operand of the chain per operand of that role of its circuit, and the blocks that name an operand agree on its layouts and on whether it is anchored.
`CircuitChainBlock::in_order` names them in the order of the circuit, for a chain whose blocks all read the same operands.

The anchors of a chain are its anchored evaluation keys, then its anchored constants, then its secret keys.
Anchors and openings are passed in that order to a session and to a verification.

A proof carries one claim per anchor of its chain.
A chain with a secret key yields a `Proof::Encryption`, and any other chain a `Proof::Circuit`.
Both come from the same operations.

### Coins

An encryption draws its masks and its noise.
In a block without coins the prover chooses both, and a proof states of the noise only that it is the draw of some seed.
Use `with_coins` to derive both from the inputs of a block.

```rust
// The block encrypts with coins derived from secret key 0 of the chain, under the sequence number 7.
let block = CircuitChainBlock::in_order(0, &circuit, vec![]).with_coins(0, 7);
```

A proof system derives a public *tag* from the secret key, the sequence number, the chain, the place of the block in it, the anchors and the private inputs of the block, and a secret *seed* from the tag and the secret key.
`Circuit::masks` lists the public uniform draws in order, each described by a `CircuitMask`.
All sampled values of a circuit use one PRNG, even without coins.
`module.source(*seed.as_bytes())` generates one private seed per sampled value in `Circuit::sampled` order.
`module.public_mask_source(tag)` uses ChaCha8 both for the mask seeds and for the uniform columns, independently of the configured sampling PRNGs.

```rust
// Once the session holds the plaintext it hides, it states the coins of its block in progress.
prover.vhe_session_feed(&module, &mut session, circuit.column(CircuitOperandRole::Plaintext, 0, 0), &pt_data, 0);
prover.vhe_session_coins(&mut tag, &mut seed, &mut session);

// The encryption runs on them.
let mut source_xa = module.public_mask_source(tag);
let mut source_xe = module.source(*seed.as_bytes());
```

`Module::source` takes the seed bytes by value. Erasing the original `PrivateSeed` does not erase copies of those bytes.

The proof holds the tag of each block with coins (`Proof::tags`) and states that the tag and the seeds are the derived ones.
The verifier draws the masks again from the tag and compares them with the values it holds.
Changing the plaintext, sequence number or block position changes the inputs to the derivation.

The verifier fixes the sequence number in the chain. A proof under another sequence number refers to another chain.
The masks of a block with coins are values its verifier holds, so no wire starts or ends at one.
A block without coins has masks of any content.
A block with coins samples a value or has a mask, and one that samples no value reads the tag alone.

## Proving

Use a *session* to feed values as the computation runs. A backend that implements `VHEProveChain`
can also [prove a captured chain](#prove-a-captured-chain) in one call.
Use an arithmetic module large enough for each column you commit or feed.
The verifier's module must cover the columns it holds, including public keys and masks.

```rust
// Prepare each distinct circuit once.
let prepared: Vec<_> = chain.circuits().iter().map(|c| prover.vhe_prover_circuit_prepare(c)).collect();
let circuits: Vec<_> = prepared.iter().collect();

// Open a session on the chain.
let mut arena = ProofArena::<P>::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
let mut session = prover.vhe_session_open(&circuits, &chain, &anchors, &openings, &mut source_xr, &mut arena);

// Feed it values as the computation produces them.
let ct0 = chain.circuit(0).column(CircuitOperandRole::Input, 0, 0);
prover.vhe_session_feed(&module, &mut session, ct0, &ct0_data, 0);
// ...

// Close it.
prover.vhe_session_finish(&mut proof, session);
```

### One run supplies the evidence

For each block, a session receives the inputs, intermediate values and outputs of one numeric run.
Key generation with [coins](#coins) may need a preliminary run to obtain the secrets used to open and feed the session.
Use the run with the session's coins for the proof.

That the fed values satisfy the chain is the caller's obligation.
If they do not, the verifier refuses the resulting proof.

### What a trace retains

Most intermediate values need not be kept.
Once a product's sum is known, one normalization gives the value the node writes.
A `Sampled` noise column follows from its seed, and a value rebuilt at another radix, lowered or laid out in digits follows from the value it reads.

So a run leaves a `Trace` beside its operands.
The trace holds one seed per sampled value in `Circuit::sampled` order. The `Rounding` mode determines what it keeps for each product in `Circuit::products` order.

| `kept` | holds, per node that rounds a product | feeds a proof system that asks for |
|---|---|---|
| `Rounding::Sum` | the wide accumulator or planned raw sum with its signed offset | accumulators, carries or nothing |
| `Rounding::Carry` | the carry of its rounding, a few limbs, and its output when that is an internal value | carries or nothing |
| `Rounding::Values` | its output when that is an internal value | nothing |

`Trace::alloc` sizes a trace from the circuit.
`Trace::alloc_for_replay` uses each planned raw product shape, and `Trace::sum` and `Trace::sum_offset` expose the stored sum and signed offset.
Capture and replay require `module.sampling_prngs().noise == module.prng()`. When the circuit samples values, its PRNG must match both.
Use a module large enough for every planned event, including temporary columns.
The replay of a chain checks the degree and generator across all blocks before resetting any trace.
Use `P::ROUNDING` to match product storage to the proof system. A replay plan can retain additional columns.
`Trace::saved(value)` also resolves exact copies of a retained source. If that source must be read from the caller, use `Trace::feed_source(value)` to identify it.

`vhe_session_derive` feeds a session everything between the operands of its block in progress from a trace.
What the trace keeps of a node is fed as it is.
Size scratch with `prover.vhe_session_derive_tmp_bytes(module, circuit, trace)` for that trace.
A retained output skips the entire kernel, including any workspace needed to include a smaller ring.
When a replay event retains an internal output by both value and product index, `saved` and `output` read the same column.
Drop checkpoints holding that column before writing through `output_mut`.
The arithmetic backend can reconstruct the following values and feed them to the session.

| value | kernel |
|---|---|
| the output of a node that rounds a product, from its sum | `vec_znx_big_normalize` |
| the carry of a node that rounds a product, from its sum | `vec_znx_big_normalize`, with a witness that takes it |
| digits | `vec_znx_gadget_decompose` of what the node reads |
| a `Value` output of a single term `2^shift * a` reading a column or limb window directly, without an automorphism, coefficient selection or rotation | `vec_znx_normalize` of `a`, included first by `vec_znx_switch_ring` when it is of a smaller degree |
| a sampled value | `vec_znx_add_noise` from its seed |

A value a kernel reads that the call does not derive and the trace does not keep, an input of the block, is given by the caller through `read`.
Feed unsaved `Limbs` results and other internal values that no single kernel writes before derivation.
Check the [kernel input bounds](../../poulpy-vhe/src/api.rs) when choosing what to retain.
For example, a full-width constant may be too large for digit decomposition. Retain the digits
or name their output in the manual list and feed the result computed during the original run.
For planned replay, declare its circuit index when preparing the schedule. For example, if
value 1 is an unsaved `Limbs` result and a later product uses a shifted sum, keep the
product's rounding event and signed offset in `plan` and call
`plan.prepare(&circuit, Rounding::Sum, &[1])?`.
Allocate and replay as in [Capture](#capture). Feed value 1 with `vhe_session_feed` and return
it from `read` if a derivation kernel needs it. A product computed from its recorded
sum needs no additional read of its factors.

For chain-specific carry widths, select the ring of the block. For example, a Standard block uses
`plan.prepare_for_block::<Standard>(&chain, block, kept, &[1])?`.
For the replay of a whole chain, `ChainReplayPlan::allocate_with_manual` takes one slice per block
in chain order. Use an empty slice for a block without manual values.
List each unsaved internal value with no derivation kernel exactly once. You may also list unsaved
outputs of narrow normalization or digit decomposition. The plan check rejects duplicates, retained
values, product results and values outside the internal set.

A run that returns an error through a fallible capture method, unwinds or fails a check after it starts can leave a partial trace.
Until a run into that trace finishes, `vhe_session_derive` refuses it before feeding anything.
`CircuitChain::resolve_feeds` and `CircuitChain::checkpoints` also refuse the interrupted traces.

Derivation also feeds each pending private operand that the replay trace retained.
The caller feeds the remaining operands. Pass the original block to `needs_value` because derivation can advance the session.

```rust
// Capture a computation with the chosen rounding mode.
let mut trace = Trace::alloc(&module, &circuit, kept);
// ... run it ...

// Derive the remaining values from the trace and the caller's operands.
let block = session.block();
prover.vhe_session_derive(&module, &mut session, &trace, &|value| input_column(value), &mut scratch);
if session.needs_value(block, ct0) {
    prover.vhe_session_feed(&module, &mut session, ct0, &ct0_data, 0);
}
```

The run and the proof are two calls.
The caller can retain the trace and operands until the next operation, move them to another thread or prove the computation after a batch is complete.

Treat the entire trace of a computation with a secret input as secret. It can contain sensitive intermediate values and sampling seeds.
A trace has no `Debug` and does not serialize. Dropping it erases its owned data.
A checkpoint can keep saved columns alive until the last owner drops them.

### Replay a whole chain

A `ChainReplayPlan` holds the schedule of a computation that spans several blocks.
One run fills one trace per block, and one call feeds all of them to a session.

```rust
let mut traces = plan.allocate(&module, &chain, P::ROUNDING);
let output = plan.try_run(&module, &mut traces, |captured| computation(captured, &input))?;
prover.vhe_session_replay(&module, &mut session, &traces, &read, &mut scratch);
prover.vhe_session_finish(&mut proof, session);
```

Use `try_run` when the computation returns a `Result`, as in the [CKKS example](../../backends/poulpy-vhe-tracer/examples/prove_ckks_circuit.rs).
If the computation returns `Err`, you get the original error even if the run stopped before its first event.
Refill the entire set of traces before proving. The caller's output buffers may already have changed.
Use `run` for an infallible computation. Both methods check each event as it occurs and require a complete schedule on success.

`read(block, value)` returns the operands that no trace keeps, such as the inputs, the keys and the outputs.
Size the scratch with `prover.vhe_session_replay_tmp_bytes(&module, &chain, &traces)`.
Keep the traces of one allocation together and in block order, even for blocks that share a circuit.
A block with a map to or from another block needs `ChainReplayPlan::run` or `try_run` to check both ends.

If the first block has coins, open the session before the run that supplies the evidence, feed it the private values of that block and call `vhe_session_coins`.
The run then draws its masks from the tag and its noise from the seed. Replay into that same session.
See [key generation with coins](../../backends/poulpy-vhe-tracer/README.md#key-generation-with-coins) when the block draws secrets of its own.
A session states the coins of a later block only once the blocks before it are complete, so that block needs a run of its own.

To feed the blocks yourself, `chain.resolve_feeds` borrows the columns of the traces and `chain.checkpoints` keeps them after the traces are dropped.
Drop the checkpoints before reusing the traces for another run.

### Prove a captured chain

After a complete run, pass the chain, its traces in block order and an operand reader to `CapturedChain::new`.
The [CKKS example](../../backends/poulpy-vhe-tracer/examples/prove_ckks_circuit.rs) uses one evaluation key anchor.
The server has prepared the circuits in chain order and bound the input and output ciphertexts.

```rust
use poulpy_vhe::{CapturedChain, VHEProveChain};

let chain = bindings.chain();
let read = |block, value| bindings.feed(block, value);
let capture = CapturedChain::new(chain, &traces, &read);
let mut arena = ProofArena::alloc(prover.vhe_prove_chain_arena_bytes(module, &circuits, &capture));
let mut scratch = ScratchOwned::alloc(prover.vhe_prove_chain_tmp_bytes(module, &circuits, &capture));
let proof = prover.vhe_prove_chain(
    module, &circuits, capture, &[anchor], &[opening], &mut randomness, &mut arena, &mut scratch.borrow(),
)?;
```

The reader supplies any operand the prover needs that the traces did not retain.
Repeated reads of the same `(block, value)` must return the same column from that run.
If derivation needs a committed column, use `chain.anchored_column(block, value)` to find its anchor and column
in the prover's own data. `bindings.feed` supplies only the columns the verifier holds.

`CapturedChain::new` borrows the traces, so the caller can refill them after proving.
To let the backend release each block's rounding data as it finishes, move the trace vector into the capture instead.
Take checkpoints from that same allocation first.

```rust
let checkpoints = chain.checkpoints(&traces);
let capture = CapturedChain::from_owned(chain, traces, &checkpoints, &read);
```

The queries and proving call are the same for both forms. The checkpoints keep saved columns alive across blocks.
Treat them as secret and drop them when proving finishes. The owned form consumes the traces even on error.
Borrow them if you need to retry. A backend failure returns `VHEError::Proving` without a proof and may consume randomness.

Use an [incremental session](#replay-a-whole-chain) for manual feeds or to resume a proof in progress.
If any block needs [coins](#coins), `vhe_prove_chain` returns `VHEError::SessionRequired` before drawing randomness.
The computation needs the session to supply those coins.

### Accumulators

A node that normalizes a product rounds the sum of its inverse transform and any addends.
This sum is the *accumulator* of the node. `Circuit::accumulator` gives its layout. Its limbs are wide, noncanonical words at the radix width of the inputs.

A fused inverse transform and normalization can keep the accumulator inside the kernel.
`vec_znx_idft_normalize` accepts an optional `RoundingWitness` that tells the kernel where to write either the sum in a `VecZnxBig` column or the carry of the rounding.
`vec_znx_big_normalize`, the normalization of a sum the caller holds, takes the same optional witness, and hands over the carry of its rounding to one that takes it.

`ProverBackend::ROUNDING` specifies which additional columns a session requires for each such node.

| `Rounding` | Fed per node that rounds a product | By |
|---|---|---|
| `Values` | nothing | |
| `Sum` | logical accumulator limbs or a raw sum with its signed binary offset | `vhe_session_feed_accumulator` or `vhe_session_feed_accumulator_at` |
| `Carry` | its carry, a few canonical limbs in place of the sum | `vhe_session_feed_carry` |

For a raw sum, pass `Trace::sum_offset` with the column returned by `Trace::sum`.
At radix width `b`, write `offset = q*b + r` with `0 <= r < b`.
Logical limb `j` is raw limb `j + q` times `2^r`, with zeros outside the raw column.
`vhe_session_derive` handles this conversion and can also derive a carry from a raw sum.

### Carries

A carry records the integer quotient above the rounded output and, when precision drops bits,
the remainder below it. The [circuit definition](../../poulpy-vhe/src/layouts/circuit.rs) specifies
the digits of both columns and how they distinguish the two ends of a rounding tie.
`Circuit::remainder` gives the remainder layout.

`Circuit::quotient` sizes the standalone quotient from bounds on the limbs each term reads.
`CircuitChain::quotient(block, node)` includes the bounds propagated across wires and uses the largest width needed by any use of that circuit in the chain.
Allocate the corresponding trace with `Trace::alloc_for_block(module, chain, block, kept, plan)`, passing `None` for a run without a replay plan.
`Trace::quotient(node)` returns the effective quotient layout used by the trace.
Once all carries have been fed, derivation also accepts a values-only trace allocated for the circuit.
The carry is the one `vec_znx_big_normalize` of `poulpy-hal` writes beside the output when it rounds the sum under a witness that takes it.
A backend can write the carry while normalizing or derive it using additional normalizations.

For example, suppose a circuit has two 27-limb accumulators at degree `2^16`, `base2k = 52` and precision 1296 bits.
With 16-byte wide words the two sums take 54 MiB. If each quotient requires two limbs, each carry takes five limbs including its three remainder limbs.
With 8-byte narrow words the two carries take 5 MiB before workspace and padding.

### Capture

Run a computation expressed in HAL calls on `poulpy_vhe::capture::Capturing<BE>`.
The wrapper uses the storage, module handle and kernels of `BE`. `poulpy-vhe` implements the HAL families for it.
The caller supplies the circuit and schedule.

Each crate that owns higher families implements them for the wrapper under its own `capture` feature:
`poulpy-core` ([core operations](#core-operations)), `poulpy-ckks` and `poulpy-bin-fhe`. Rust's orphan
rule leaves no other crate that could. Those implementations are the reference compositions, whose HAL
calls report to the tap, and a fused step reports the boundaries of the composition it replaces.
Without the feature, an application can name a reference composition itself: the [example](#run-a-capture)
calls `GLWENormalizeReference` on `Module<Capturing<BE>>`.

#### Prepare a schedule

Use `Circuit::product_slots()` to relate the indices. For example, if the first product
is the third node and writes value 4, its three fields have the following uses.

| Field | Example | Used by |
|---|---|---|
| `slot` | `0` | `ReplayEvent::product`, `Trace::sum`, `Trace::carry` |
| `node` | `2` | `session.needs_product(block, node)` and explicit accumulator or carry feeds |
| `output` | `Some(4)` | `ReplayEvent::value` and `Trace::saved(4)` when retained. Zero assertions have `None`. |

Build a `ReplayPlan` from reporting events and any exact copies. Check it before requesting
backend storage. Here every intermediate has a capture or derivation source, so the list of
manual values is empty.

```rust
let checked = plan.prepare(&circuit, kept, &[])?;
let mut trace = checked.allocate(&module);
trace.replay(&module, |captured| computation(captured, &mut res, &a));
```

On failure, `ReplayPlanError::message()` gives the rule. Inspect `event()` and `value()`
for the affected public indices when available. The check consumes the raw plan. Each call
to `allocate` makes an independent trace sharing its immutable schedule. Run `trace.replay`
again to refill it. The module, generator, workspace and actual reports are checked on each run.
The lower-level `Trace::alloc_for_replay` and `Trace::run_plan` still accept raw schedules.

#### Report the computation

See the [capture module](../../poulpy-vhe/src/capture.rs) and [`ColumnEvent` and `Tap`](../../poulpy-vhe/src/capture/backend/mod.rs) for reporting boundaries.
For example, a successful decomposition reports the input and then the digits.
A shift accumulation reports the shifted column before accumulating it.
Typed sampling under a tap must use the corresponding generator configured on the module.

`Trace::run` installs `poulpy_vhe::capture::TraceTap` to fill a `Trace` during the computation.

```rust
let mut trace = Trace::alloc(&module, &circuit, kept);
trace.run(&module, &rounds, |captured| computation(captured, &mut res, &a));
```

The tap supplies the requested witness destinations and retains sampling seeds.
The caller provides the ordinary scratch required by each captured operation.
For `Rounding::Carry`, the tap gives the kernel the carry columns together with an arena sized by the carrying normalization query.
The backend writes the witness during that call.

Planned trace allocation reserves the largest required carry arena for the supplied module, along with storage for planned raw sums or retained columns.
Replay checks the module's carry requirements again before entering the computation and grows the arena if needed.
Without a plan the trace learns raw shapes from the run, so a first use can allocate a carry arena or spare sum.
The trace reuses these buffers and wipes each replaced arena before release.

Supply `rounds` alongside the circuit, with one entry per normalization of a wide sum in execution order.
Use `Some(i)` for the product at index `i` in `Circuit::products` and `None` for an untracked rounding.
Choose the node order before execution. Both logical and planned replay expect each product slot once in that order.
For example, two independent products must report `[Some(0), Some(1)]` even if the second kernel finishes first.
A kernel can parallelize internally. Report on the installing thread and preserve sampling order and data dependencies.
Swapping distinct nodes changes the encoded statement. Equal event shapes alone cannot identify the intended product.
Only the current tracked rounding can request a witness. A rounding the backend refuses after the request leaves the trace as before it, so a run that catches the refusal can retry the call.
In every retention mode the logical schedule takes sums at offset zero, including any residual bit shifts already applied to the terms.
Use the layouts and input canonicality assumed by the circuit. Use a `ReplayPlan` for signed offsets.
Replay refuses a run that leaves the schedule and records raw sums with their planned signed offsets.

### A session waits for what its block lacks

A session proves the blocks of its chain in order.
At any time it waits for the values the block in progress still lacks, and for nothing else.

The first chain above proceeds in four steps.

1. The session waits for `ct0`, `evk` when the verifier holds it, the intermediate values and `ct1` of `C0`.
2. When `C0` lacks none, it is complete and the prover proves it.
3. The session waits for the intermediate values of `C1` and for `ct2`. A wire brings `ct1` from `C0`, and the session already has `evk`.
4. When `C1` lacks none, the prover proves it on the proof of `C0`.

A session never waits for an anchored value.
The opening of each anchor carries the columns it commits to. Pass these openings when starting the session.

`ProverSession::pending` names the values a session waits for, `ProverSession::pending_accumulators` and `ProverSession::pending_carries` the nodes whose accumulator or carry it waits for, and `ProverSession::block` the block in progress.
The values of a block arrive in any order, and the proof does not depend on it.

A proof system may absorb the proof of `C0` while the session still waits for the outputs of `C1`.
This allows proving and arithmetic to overlap.

### Proving is asynchronous

A prover may run on another device than the arithmetic.

- `vhe_session_feed` moves a column to where the prover runs and returns once the move is queued.
- `vhe_session_finish` is the one proving operation that waits.

A fed column is read where the arithmetic backend holds it, as column `a_col` of a `VecZnx`.
A ciphertext is fed from its own buffer, with no copy into a container of the prover.

Feeding is implemented per pair of a proof backend and an arithmetic backend.
A pair of devices with a direct path between them moves the column over it, with no copy on the host.

## Anchors and openings

An anchor identifies a key or constant across proofs. Choose a backend with an appropriate disclosure policy before committing to secret material.
A verifier can hold a commitment to a large evaluation key in place of its columns.

`vhe_commit` commits to the columns of an operand and writes two things.

- An `Anchor`, the public commitment and the evidence that each column obeys its law.
- An `Opening<P>`, the columns in the form the prover uses and any private randomness it needs to open the anchor.

The columns are read where the arithmetic backend holds them, from any number of vectors in order.
Use the layouts returned by `Circuit::anchor_layouts`. Each column needs a power-of-two degree,
a radix width from 1 to 62 and at least one limb.
For an evaluation key represented by a matrix of ciphertexts, `vhe_commit` reads each ciphertext in place without copying columns on the arithmetic backend.

An anchor states one of two laws, an `AnchorLaw`.

| Law | Columns | What the anchor states |
|---|---|---|
| `Secret(dist)` | a secret key, of one limb | the distribution of each column, below |
| `Canonical` | an evaluation key or a constant, of any layout | every limb is canonical at its `base2k` |

A law describes the committed columns. It establishes neither ownership nor confidentiality.
The application must separately establish who owns a key.
An anchored evaluation key is public material the verifier is spared from holding.
An anchored constant can represent private model weights. A proof binds the computation to the weights identified by the anchor.
Check `ProverBackend::ANCHOR_DISCLOSURE` separately from zero knowledge of the proof.
`Hiding` hides equality across fresh commitments, `DeterministicHash` makes them linkable and permits testing guesses, and `PublicColumns` permits disclosure of the columns themselves.

A verifier that wants to know which model was evaluated gets its anchor from a source it trusts.
The anchor is to the encoded weights, the columns the circuit reads at their `base2k`, not to the weights before their encoding.

A secret key carries a `poulpy_hal::sampling::Distribution` tag.
[`AnchorLaw`](../../poulpy-vhe/src/layouts/anchor.rs) defines the claim for each distribution.
Probabilistic laws prove support. Choose a fixed-weight law for an exact Hamming weight.

A verifier checks an anchor once with
`verifier.vhe_anchor_verify(law, &anchor, layouts, &mut arena)?` and can then verify multiple proofs against it.
The caller supplies the expected law, including a secret key's distribution and any fixed weight.
The proof carries the anchor's digest. For a specific key or constant agreed in advance, the verifier obtains the anchor independently.
The owner of a public evaluation key can make the anchor itself: it and the prover each commit to their own copy from an agreed seed, and obtain the same anchor.

For a fresh anchored secret, such as the sparse secret of a bootstrap, the prover commits to the columns retained by capture before opening the session.
The prover sends the anchor alongside the proof. The verifier checks it against the expected law and layouts before calling `vhe_verify`.
The claim is about some secret satisfying that law. The proof makes no claim about how the secret was chosen.
The tracer represents a fresh `TernaryProb` draw as private columns bounded by one. These have no anchor.

A proof system that commits and opens within one proof keeps the opening inside its prover.
An anchor can outlive a proof. Commit a key once and use its opening in subsequent sessions.
The caller keeps the opening and lends it to `vhe_session_open` for the duration of that call.
Overlapping sessions can each retain a copy, which the arena query of each session counts.

An opening is secret.
Its state is a type of the proof system, it has no `Debug`, it does not serialize, and it is erased when it is dropped or overwritten.
A move leaves a copy of inline bytes that no erasure reaches, so a proof system keeps the secret bytes of its openings, arenas and sessions behind an [owned allocation](../../poulpy-vhe/docs/vhe-contracts.md#working-memory).

## Verifying

The verifier constructs the chain independently, prepares each circuit and writes the public values it holds into a `ChainBindings`.
The following version of the first two-block example uses one column each for `ct0`, public `evk` and `ct2`.
For wider operands, write each held column with its own value and source column indices.

```rust
let prepared: Vec<_> = chain.circuits().iter().map(|c| verifier.vhe_verifier_circuit_prepare(c)).collect();
let circuits: Vec<_> = prepared.iter().collect();
let column = |block: usize, role| chain.circuit(block).column(role, 0, 0);

let mut bindings = ChainBindings::<BE>::alloc(&chain);
bindings.write(&module, 0, column(0, CircuitOperandRole::Input), base2k, &ct0, 0)?;
bindings.write(&module, 0, column(0, CircuitOperandRole::Key), base2k, &evk, 0)?;
bindings.write(&module, 1, column(1, CircuitOperandRole::Output), base2k, &ct2, 0)?;

verifier.vhe_verify(&module, &circuits, &bindings, &anchors, &proof, &mut arena, &mut scratch)?;
```

The bindings carry the statement: `vhe_verify` checks the proof of `bindings.chain()`.
They hold the public inputs and exposed outputs of each block, forwarded external sources included, and one copy of each public evaluation key and constant.
`write` takes a column at its block and value index. A shared public operand can be written through any block that reads it.
`first_use` locates the first column of a shared operand even when an anchor supplies it.
`get` returns `None` for a value the verifier does not hold: the destination of a wire, an unexposed output, a hidden value or an anchored column.
Pass an anchored key's anchor in `anchors`, in the chain's anchor order.

`write` returns `VHEError::Circuit` if the ring, layout, index or storage of a column does not match and leaves the binding unchanged.
`write_encodings` writes the encodings and uniform masks that the verifier regenerates, in declaration order. It writes nothing for an anchored constant.
Discard the bindings if it returns an error, because earlier writes can remain.

Bindings can serve every proof of their chain. A write replaces the value held, so a public key or constant is written once and the ciphertexts before each verification.
Write every ciphertext each time: one left out keeps its last value, and the proof is then checked against it.
With the keys anchored, the bindings hold the ciphertexts and any public constant. The verifier needs the anchors and not the keys.

`vhe_verify` returns `Ok(())` on success or a `VHEError` on failure.
The [`VHEVerifyImpl` safety contract](../../poulpy-vhe/src/oep.rs) defines the check order and the error returned for each proof failure.
Verification never panics on proof contents. The verifier's own input panics before the proof is read: circuits or anchors that do not fit the chain, a module that does not serve the held columns or cannot open the mask source, and workspace sizes below the queries.

## Core operations

Enable `poulpy-core/capture` to run core operations on `Capturing<B>`. A [captured operand](../../poulpy-core/src/capture/mod.rs)
borrows the original storage. Wrap ciphertexts and plaintexts with `Captured::new`, a prepared secret with
`CapturedSecret`, and a prepared key view with `captured_key`. Query arithmetic scratch on the capturing
module with the layouts used by the call. A captured run uses the reference composition of the operation.
The underlying backend still runs the kernels, including the fused product when it can report the requested roundings.

Enable `poulpy-core/vhe` to add the [circuit builders](../../poulpy-core/src/vhe/mod.rs) and
[operand helpers](../../poulpy-core/src/vhe/operands.rs). This enables `capture` as well.
Both parties build the same circuit from the agreed layouts and parameters. A proof backend supplies
the prover and verifier. Use a backend whose disclosure policy permits the inputs of the chain.

### Proof of encryption

`glwe_encrypt_sk_circuit` describes secret-key encryption at the ciphertext degree and radix.
Pass `None` for a public plaintext or a bound for a private plaintext. The plaintext fits within the
ciphertext's limbs. The circuit uses an anchored secret key and a sampled error. Supply the PRNG
of the error draw. The trace retains its seed and, when requested, the sum or carry of the final
body normalization. The verifier writes the ciphertext into its bindings with `GLWEBind`, and the
plaintext when it is public.

### Proof of a key switch

`glwe_keyswitch_circuit` takes the result, input and stored key layouts, the digit width read by the
operation and whether the key is anchored. Keep the stored key layout even when the prepared view
reads coarser digits. Use the view's layout when querying the scratch needed by the operation.

For a key switch with one product rounding per output column, the schedule is the product indices
in order. The [shared test](../../poulpy-core/src/test_suite/vhe.rs) shows the complete setup and compares
the result on both backends. The [proof suite](../../poulpy-core/src/test_suite/vhe/proof.rs) carries each core operation
to the verdict of a verifier. The capture step has the following form, with scratch already allocated.

```rust
let rounds: Vec<_> = (0..circuit.products().len()).map(Some).collect();
let mut trace = Trace::alloc(module, &circuit, kept);
trace.run(module, &rounds, |captured| {
    captured.glwe_keyswitch(
        &mut Captured::new(&mut res),
        &Captured::new(&a),
        &captured_key(&view),
        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
    );
});
```

Derive the intermediate values from the completed trace. Use `GLWESessionFeed` to supply the
remaining input and output columns. Supply a public evaluation key through `GGLWESessionFeed` and
`GGLWEBind`, or use the opening and anchor of a committed key. The feeds and `GGLWECommit`
are operations of the `Prover`. `GGLWEBind` and `GLWEBind` copy what the verifier holds into its
`ChainBindings` and are operations of the `Module`.

### Proof of a well-formed key

The [key generation builders](../../poulpy-core/src/vhe/key_generation.rs) cover switching,
automorphism and tensor keys. They describe the generation of the stored rows under secret keys.
A key switch describes the use of an evaluation key. Its generation is a separate statement.
When a block uses [coins](#coins), keep the mask columns in generation order and use the
same sampling parameters as the computation.

## Memory

The caller supplies two kinds of working memory.

- `scratch`, the arena of the arithmetic backend, sized by `<op>_tmp_bytes`.
- A `ProofArena<P>`, the working memory of the proof system, sized by `<op>_arena_bytes`.

Commitment and anchor verification queries cover both rings and every admissible law for the supplied layouts.
A proof arena lives where the proof backend runs, on the host or on a device.
A session borrows its arena from its opening to its closing.
An operation erases any secrets it wrote to these arenas before it returns. A session erases its arena when dropped.
Only transparent test systems may [allocate proof temporaries on the heap](../../poulpy-vhe/docs/vhe-contracts.md#working-memory).

## Host and device

The crate is backend agnostic on both sides.
A proof backend runs on the host or on a device, which need not be the device of the arithmetic.

What stays on one side is a type of the proof system, declared by its `ProverBackend`.

| Associated type | Holds |
|---|---|
| `Params` | the parameters a handle is built from |
| `ProverHandle`, `VerifierHandle` | the state of a handle |
| `ProverCircuit`, `VerifierCircuit` | what is precomputed from a circuit |
| `Opening` | what a prover keeps of an anchor |
| `Arena` | its working memory |
| `Session` | what a prover holds of a proof in progress |

What crosses the wire is bytes.
A `Proof` and an `Anchor` hold the tag of their proof system and a payload only that system reads, and they serialize.
Nothing else does.

Two implementations of one proof system, such as a host and device implementation, share a wire tag and write identical bytes for identical inputs and seeds.
An opening moves from one to the other with `TransferInto` of `poulpy-hal`.
Each implementation prepares its own circuits.

## Writing a proof backend

A proof backend is a crate `poulpy-vhe-<system>` that declares one `ProverBackend` type per implementation, such as a host and a device implementation of one system, and implements the families of `poulpy_vhe::oep` for each.

| Family | Implements |
|---|---|
| `VHEHandleImpl` | handle creation, proof arena allocation, anchor verification and its arena query |
| `VHECircuitPrepareImpl` | circuit preparation |
| `VHESessionImpl` | session arena query, opening a session, deriving coins and finishing the proof |
| `VHECommitSizeImpl<BE>` | commitment scratch and arena queries, independent of the ring |
| `VHECommitImpl<BE, Rg>` | commitment |
| `VHESessionFeedImpl<BE, Rg>` | feeds including signed-offset sums, default derivation and its scratch query |
| `VHEProveChainImpl<BE>` | optional proving of a captured chain and its scratch and arena queries |
| `VHEVerifyImpl<BE>` | verification and its scratch and arena queries |
| `VHEOpeningTransferImpl<Dst>` | moving an opening to another implementation of the system |

Choose commitment and feeding independently for each arithmetic backend and ring, and verification for each arithmetic backend.
`VHESessionReplay` calls the selected derivation and feeds for each block. It requires both ring implementations.
The shared `vhe_verify_preflight` helper also needs ordinary vector operations for both rings to check masks.
Use the checks in `poulpy_vhe::oep` and the layout methods listed in each safety contract.

For [captured chains](#prove-a-captured-chain), use `poulpy_vhe::impl_vhe_prove_chain_derived!(BE)`
inside `VHEProveChainImpl<BE>` to open a session, replay each block and finish the proof.
A backend with its own schedule can implement all three methods directly, without implementing incremental sessions.
Call `oep::vhe_prove_chain_preflight` before reading witnesses, drawing randomness or writing workspace.
`CapturedChain::feed` can read wire endpoints in any block before the first block is proven.
An identity wire resolves to its source. A mapped destination has its own saved value and the proof must establish its map.
`CapturedChain::try_for_each_block` visits blocks in order and drops each owned trace after its visit.

Use [column routes](../../poulpy-vhe/docs/vhe-contracts.md#column-routes) to inspect a block in local value order.
For example, a backend can locate and read both ends of a connection before processing any block.

```rust
use poulpy_vhe::ColumnSource;

for block in 0..capture.chain().blocks().len() {
    for route in capture.chain().column_routes(block) {
        if let ColumnSource::Wire { wire, map } = route.source {
            let source = capture.feed(wire.block, wire.from);
            let destination = capture.feed(block, route.value);
            // Check both views against their layouts before using them to prove the map.
        }
    }
}
```

For a pass over only the connections in statement order, use `chain.blocks()[block].incoming()`.

At session opening, drain initial blocks with no pending inputs. For each feed, check the module and
storage before accepting the input. Use the block number passed to each callback. Acceptance can
advance the session before the backend records the final column.

```rust
// At opening
session.drain_complete(|s| complete(s, s.block()));

// In the feed implementation, after degree and storage checks
session.record_feed(
    |s| s.accept(value, a, col),
    |s, block| record(s, block, value, a, col),
    complete,
);
```

The helper finalizes the completed block, then any immediately following blocks without pending feeds.
For verification, pass the system's chain digest to `oep::vhe_verify_preflight`. It checks verifier
inputs, workspace, proof header and public masks in order. Verify the returned payload using the
proof system and reject trailing bytes.

`ProverSession` tracks what it still needs and when each block is complete. A proof backend relies on that bookkeeping for the order of its work, never for memory safety: safe code can change it (see the Safety text of `VHESessionImpl`).

`ProverBackend::ROUNDING` specifies whether sessions receive only the values, an accumulator as well, or a carry as well.
`ProverBackend::ZERO_KNOWLEDGE` has no default: each system declares whether its proofs are zero-knowledge.

The default derivation feeds the values retained by the trace, computes the remaining derivable values on the arithmetic backend and feeds them through the same family of methods.
A proof system that derives on its own side overrides `vhe_session_derive` and its scratch query.
The shared `oep` helpers check derivation operands, an unfinished trace included, scratch and callback columns. Use `Trace::quotient` for the effective quotient layout, including any chain bounds.

Enable `poulpy-vhe/test-utils` to use the shared fixtures and macros. A proof backend registers the shared suite with `vhe_backend_test_suite!` for each arithmetic backend and each ring.
Use `vhe_backend_rings_test_suite!` once per arithmetic backend for chains across both rings, and `vhe_backend_transfer_test_suite!` for opening transfers between implementations.
Arithmetic backends register `vhe_capture_test_suite!` for capture, replay and the default derivation. [Getting started](getting-started.md#building-testing-and-benchmarking) lists the commands.
The suite feeds sessions and fills bindings with values an arithmetic backend computed through `poulpy-hal` operations, so a proof system is tested against the arithmetic it proves.
`vhe_backend_test_suite!` registers every test. A proof system that proves a part of what a chain may hold instead registers one by one the tests of `poulpy_vhe::test_suite::proof` within that part, and its documentation names what it refuses.

## Tracing a circuit

Use [`poulpy-vhe-tracer`](../../backends/poulpy-vhe-tracer) to derive a circuit from backend-generic code.
The computation must follow the same path on symbols and on numeric data.
The trait `Tracing` holds the methods of a run on a `Module<Tracer>`, and `CoreTracing` those that declare the ciphertexts and keys of core.
Declare the inputs and their roles after `begin`, run the computation on that module, and name its outputs.
Call `end` for the circuit or `end_with_replay` for the circuit and a `ReplayPlan`.
Prepare the plan against that circuit, allocate a trace on the numeric module and replay the same computation.
The symbolic run determines which columns to capture. Only the numeric run supplies their values.
The [key switch example](../../backends/poulpy-vhe-tracer/examples/trace_key_switch.rs) follows these steps:

```sh
cargo run -p poulpy-vhe-tracer --features enable-core --example trace_key_switch
```

The [end-to-end example](../../backends/poulpy-vhe-tracer/examples/prove_ckks_circuit.rs) continues to a proof: the parties commit to the evaluation key once, then a client encrypts, a server computes and proves, and the client verifies and decrypts, for several inputs.

Enable `enable-core` for core operations, `enable-ckks` for CKKS evaluation and secret-key encryption, or `enable-bin-fhe` for blind rotation.
Both scheme features include `enable-core`. Use `end_chain` for computations with coefficient maps between rings.
It returns a `CircuitChain`, a `ChainReplayPlan` and the operand locations in each block.
Its methods write the ciphertexts, the keys and the encoded constants of the verifier into the `ChainBindings`: see [verifier bindings](../../backends/poulpy-vhe-tracer/README.md#verifier-bindings).
The tracer declares a ciphertext or a key from its layout and returns the placeholder the computation reads, with `declare_ciphertext` or `declare_evaluation_key`: see [a run](../../backends/poulpy-vhe-tracer/README.md#a-run).
For a CKKS bootstrap, `declare_bootstrapping_keys` declares the whole key set and `bind_bootstrapping_keys` binds it.
Use `declare_secret` for the caller's secrets, including `TernaryProb`. See [key generation](../../backends/poulpy-vhe-tracer/README.md#key-generation) for fresh draws and binding the generated keys as outputs.
To commit to the constants of a setup once, such as the matrices of a bootstrap or the weights of a model, run the setup inside [`with_constants`](../../backends/poulpy-vhe-tracer/README.md#committed-constants) with `Holder::Anchored`.
Keep the verified anchors in chain order and retain the corresponding openings and numeric columns for every proof. The verifier pins the expected anchor identities to select a specific setup. Each replay must still report the declarations in its schedule, including those for cached encodings.
The tracer supports products of at most two symbolic factors per term. Normalize before multiplying again.
See [tracer limits](../../backends/poulpy-vhe-tracer/README.md#limits) before choosing a computation.

## The oracle

`poulpy-vhe-oracle` is the reference proof system, for tests only.
Its anchors disclose the committed columns (`PublicColumns`) and its proofs reveal every value the verifier does not have. Its verifier evaluates each circuit of the chain in the exact arithmetic of `poulpy-cpu-oracle`.
The shared suites of `poulpy-vhe` and `poulpy-core` fix the verdict on each of their statements, and the oracle checks those verdicts by direct evaluation.

`VHEOracle` is fed the values alone, `VHEOracle<Sums>` accumulators as well and `VHEOracle<Carries>` carries, so an operation that feeds any of them can be tested without another proof system.
The [README of the crate](../../backends/poulpy-vhe-oracle/README.md) lists what its verifier refuses.

## Limits

- A session proves blocks in order, one at a time. The API has no operation to merge proofs of independent branches.
- A forwarded public input is visible at its source. A wired computed output stays internal unless its source lists it in `external_inputs`.
- An evaluation key's anchor states that its columns are canonical. Associating it with a party requires a separate protocol.
- A node that writes limbs can include products and writes the exact sum without rounding. Monomial rotations require the standard ring.
- A chain is fixed when its session opens.
- A captured run must use the layouts and canonical inputs assumed by its circuit. Capture rejects a different rounding schedule. Verification checks the statement itself.
- In sum mode, replay keeps each planned raw sum with its signed rounding offset. A schedule without a plan uses logical accumulators at offset zero.
- Capture reports the sampling seed through the narrow and wide noise paths.
- Outside an announced witness, `Capturing<B>` accepts exactly the scratch `B` accepts, for a `B` whose shift queries cover the reporting composition. Every backend of the workspace does. The [operation contracts](../../poulpy-vhe/docs/vhe-contracts.md#traces) state the rule for one that fuses its shift accumulations.
- The tap is thread-local. Keep reporting calls on the installing thread. Avoid work-stealing pools during capture, where a reporting task may move to another thread or an unrelated task may run under the tap. Base kernels may parallelize internally.
- A trace stays in the process that captured it. A backend's `VecZnxBig` limbs have no wire format. Treat an encryption trace as carefully as the key.
- The session derives values only for the block currently in progress.
- Derivation covers the eligible kernels listed above. An internal value of another form, a sum of several terms without a product, a value through an automorphism or a monomial, is fed by hand.
- Each anchor used in a chain binds one operand, whose columns share one `base2k`. Separately stored key representations at different radices need separate anchors. Reading one anchored secret column at another radix through a normalization node keeps its anchor. Standalone commitments accept a layout per column.
- Commit once per anchored constant operand. A scope groups consecutive columns of the same holder, block, ring and layout. Each digit must fit its signed radix. Keep unnormalized constants public.
- A sampled value uses the centered binomial law. Without coins, the prover chooses the seed and the proof binds the draw to that seed.
- The coins of a block derive from one secret key it reads. Its masks must be held by the verifier, so no wire can carry one. The verifier must track the sequence numbers it expects.
- A private value's bound must be below `2^63` in units of its precision.
- The probability of a `TernaryProb`, `BinaryProb` or `BinaryBlock` key is not proven, only its support.
- The API specifies one proof per chain. The proof backend decides how to combine blocks internally.
