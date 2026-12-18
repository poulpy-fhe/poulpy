# Verifiable Homomorphic Encryption

`poulpy-vhe` proves that a computation of Poulpy ran as stated.
A proof can state that a ciphertext is a well-formed encryption under a committed secret key, that a key was generated honestly, or that a ciphertext is the result of evaluating a circuit on other ciphertexts.
All three are proven by one mechanism.

The crate depends on `poulpy-hal` alone.
It names no arithmetic backend and no proof system: a proof system is a backend of its own, chosen at compile time as the generic parameter of a handle, exactly as an arithmetic backend is chosen for a `Module`.

This guide explains the model.
The [operation contracts](../../poulpy-vhe/docs/vhe-contracts.md) hold the tables every operation shares, and the rustdoc of `poulpy_vhe::api` holds one contract block per operation.

## Vocabulary

A *proof system* lets a *prover* convince a *verifier* that a statement holds, with a *proof* much cheaper to check than the statement is to recompute.
A proof system has *zero knowledge* when the proof reveals nothing of the prover's secrets beyond the statement.
A *commitment* is a short public value that binds its author to a secret without revealing it.

| Term in the crate | Meaning |
|---|---|
| `Circuit` | the constraints one block of a computation obeys |
| `CircuitChain` | the statement of a proof: blocks that follow one another |
| `CircuitCoins`, `CircuitMask` | what the randomness of a block is derived from, and a public value its computation draws uniformly |
| `ProverBackend` | a proof system and one implementation of it |
| `Prover<P>`, `Verifier<P>` | the handles operations are called on, as `Module<BE>` is for the arithmetic |
| `ProverSession<P>` | a proof in progress |
| `Anchor`, `Opening<P>` | a commitment to a secret key, an evaluation key or a constant, and what its owner keeps to prove statements about it |
| `Instance`, `VerifierKeys` | the public values a verifier holds |
| `Proof` | what the prover sends |
| `ProofArena<P>` | the working memory of a proof system |

## What is proven

A computation of Poulpy is a sequence of `poulpy-hal` operations.
Those operations are exact on integers, except where they normalize.
`poulpy-vhe` proves that sequence.

This is why no operation of `poulpy-core` or of a scheme has a proving twin.
An encryption, a key switch and a bootstrap are all additions, automorphisms, products and normalizations of polynomials, and a proof of those is a proof of whatever they compose.

The statement uses the value model of `poulpy_hal::api`.
A value is one column of limbs read at a radix width `base2k`: limb `j` weighs `2^(-base2k * (j + 1))`.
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
Digit `i` of the input is a window of its limbs, and the product by row `i` of the key is one term:

```text
p = canon(sum_i a[i] * k_i)    a[i] is a window of the limbs of a, k_i a row of the key
```

A computation also has steps that normalize nothing, such as adding the limbs of one value to another and leaving the carries for later.
Such a step is a node that *writes limbs*: its sum is the value limb by limb, with no carry and no rounding.
Each term reads one or two factors at the `base2k` of the value it writes.
Before a shift, a single factor contributes its limb `j` to output limb `j`, while a pair contributes the products of limbs `u` and `v` with `u + v + 1 = j`.
For example, with `base2k = 12` and `shift = 12`, the product of the two leading limbs lands in output limb 0.
Multiplying the embedded `3X^4` above by a leading limb of `7` therefore writes `21X^4` there.

A gadget whose digits are not whole limbs lays its input out in digits first.
A node that *writes digits* reads one value at the same degree and radix as its output.
It writes the digits of `k` bits as `vec_znx_gadget_decompose` lays them out.

A monomial is of the standard ring only: the conjugate-invariant ring has no rotation.

One node rounds the body of a secret-key encryption at the ciphertext precision.

```text
c = canon(-sum_i a[i] * s[i] + pt + e)
```

A value has one of five kinds, which say who holds it and what a proof states about it.

- **Public**: the verifier has it.
- **Anchored**: a column the verifier does not hold and has a commitment to, an anchor. An anchor to a secret key states its distribution and its Hamming weight. An anchor to an evaluation key or to a constant states that it is canonical.
- **Private**: a secret input, such as a hidden plaintext. A proof states that it is canonical at a precision, and that it lies within a bound when the circuit names one.
- **Sampled**: a secret input the prover drew from a seed, such as a noise. A proof states the sampling itself: the value is the one its law draws from some seed, by the sampling laws of `poulpy-hal`.
- **Internal**: an intermediate value the verifier never receives.

In the encryption above, `c` and the mask columns `a[i]` are public, `s` is anchored, `e` is sampled and `pt` is private within a bound.
The proof binds the full draw of `e` to its seed, even when it exceeds the signed range of the ciphertext precision. The carry belongs to the complete sum.

### What a proof states of a secret input

A proof states of each secret input what the computation did to get it, not only where it ends up.

| Secret input | What is proven |
|---|---|
| A secret key | Its distribution and its Hamming weight: coefficients in `{-1, 0, 1}` or `{0, 1}`, and exactly `h` of them non-zero for a law of fixed weight. |
| A noise | Its sampling: the limbs are those `vec_znx_add_noise` writes from a seed the prover holds, under the PRNG and the law the circuit names. |
| A hidden plaintext | Its bound: every coefficient lies in `[-bound, bound]`, in units of its precision. |

The noise is the reason the encryption noise is a centered binomial.
Its law reads a fixed number of bits per coefficient and adds them, so its sampling is a small circuit, where a Gaussian needs a table or a rejection loop.
A bound alone would let a prover pick any noise in range, zero included; the sampling ties the noise to a seed.

The verifier renders the circuit independently from the agreed layouts and public parameters.
For extended TFHE rotation the public input ciphertext also determines the route.
A circuit is on one ring, standard or conjugate-invariant.

### Operands and roles

Every value that is not internal is a column of an *operand*: an object the computation handles as one, such as the columns of a ciphertext.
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

A constant is an operand and not part of the circuit: a circuit holds no data.
The verifier holds a public key or constant, and an anchor to an anchored one.
The anchored operands of a circuit are its anchors, in the order of its operands.

Roles are how a caller addresses values: `Circuit::column(role, index, col)` gives the value that is column `col` of the `index`-th operand of a role.
A proof system reads kinds and never roles.

## Chains

A long computation proven as one circuit is expensive to prove.
A `CircuitChain` spreads it over *blocks* that follow one another, each one assignment of a circuit.

```text
          ct0, evk                      evk
             |                           |
        +----v----+        ct1      +----v----+
        |   C0    |---------------->|   C1    |-----> ct2
        +---------+       wire      +---------+
```

A *wire* makes a value of a block a value of a block before it, which the wire names.
The output `ct1` of `C0` is the input of `C1`: it is one value, not two that happen to be equal.

A chain is a graph, not only a line: a block may take values from several blocks before it, and several blocks may take one value.
Use an identity wire for a value at the same layout. Use a mapped wire for a coefficient map between compatible layouts.
Both endpoints must have the same radix. If several blocks take the same value, point every wire to
the block that first supplied or computed it. An identity wire forwards that value. A coefficient map
produces a new value that can itself be the source of a later wire.

```text
        +---------+       +---------+       +---------+
ct0 --->|   C0    |------>|   C1    |------>|   C2    |-----> ct3
        +---------+       +---------+       +---------+
             |                                   ^
             +-----------------------------------+
```

A proof system proves the blocks in the order of the chain, into one proof.
The proof of a block absorbs the proof of the blocks before it, so that proving the chain is proving one block at a time.
What crosses from the blocks up to one to the next is the values a later block still takes: here the output of `C0` is alive until `C2` is proven.
`CircuitChain::live` names them at each block, from the wires alone.
Their number is the width of the graph there, whatever the length of the chain, and the order the blocks are given in sets it: an order that keeps few values alive is cheaper to prove.

Three rules follow from this shape.

- **The verifier supplies public inputs once.** A chain automatically exposes a forwarded input at its source block. A computed output passed to a later block stays internal unless the source block lists it in `external_inputs`. In the first chain the verifier holds `ct0`, `evk` and `ct2`. The proof connects both uses of `ct1`.
- **Keys, constants and secrets are the chain's.** A block names the evaluation keys, the constants and the secret keys of the chain its circuit reads. They are given once, whatever the number of blocks, and a block has only those it uses.
- **The chain is the statement.** A proof names its chain by a digest. Prover and verifier each render the chain from layouts.

Use `CircuitChain` with the generic proving and verification traits.
`MixedChain` is experimental and supports replay and verifier bindings across rings.
Its constructor rejects blocks with coins. The mixed proof adapter is specific to the oracle.
Keep the traces from `ChainReplayPlan::allocate` in block order, even for blocks that share a circuit.
Use `chain.resolve_feeds` while borrowing the traces. Use `chain.checkpoints` to keep the feeds after dropping the traces.
Keep all routed traces from one allocation together and resolve feeds against the same block wiring and shared operands.
A block with a map to or from another block needs `replay_chain` to check both ends.
Drop those checkpoints before reusing the traces for another run.

Computations with nothing between them are a chain without wires: three independent encryptions under one key are three blocks of one circuit.

### What a block reads of the chain

A model of three layers is three blocks of one circuit, each with its own weights and all with one evaluation key.

```rust
let block = |layer: usize, wires| CircuitChainBlock::new(0, wires).keys(vec![0]).constants(vec![layer]);
// The output of a layer is the input of the next: a wire names the block it comes from.
let wires = |block: usize| vec![CircuitWire { block, from: output, to: input }];
let chain = CircuitChain::new(vec![layer_circuit], vec![block(0, vec![]), block(1, wires(0)), block(2, wires(1))]);
```

The circuit has one `Key` operand and one `Constant` operand.
Each block says which key and which constant of the chain they are: the chain has one key and three constants.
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
A block with coins chooses neither:

```rust
// The block encrypts with coins derived from secret key 0 of the chain, under the sequence number 7.
let block = CircuitChainBlock::in_order(0, &circuit, vec![]).coins(0, 7);
```

A proof system derives a public *tag* from the secret key, the sequence number, the chain, the place of the block in it, the anchors and the private inputs of the block, and a secret *seed* from the tag and the secret key.
The masks of the circuit (`Circuit::masks`, each a `CircuitMask`: a public value the computation draws uniformly) are what one source seeded with the tag draws, in order.
All sampled values of a circuit use one PRNG, even without coins.
The sampled values are the draws of the seeds one source seeded with the seed gives, in order, under the PRNG of the module.
The masks are the draws of one source seeded with the tag under ChaCha8, whatever the PRNG of the module, so that the verifier draws them again outside the proof.

```rust
// Once the session holds the plaintext it hides, it states the coins of its block in progress.
prover.vhe_session_feed(&module, &mut session, circuit.column(CircuitOperandRole::Plaintext, 0, 0), &pt_data, 0);
prover.vhe_session_coins(&mut tag, &mut seed, &mut session);

// The encryption runs on them.
let mut source_xa = module.public_mask_source(tag);
let mut source_xe = module.source(*seed.as_bytes());
```

The proof holds the tag of each block with coins (`Proof::tags`) and states that the tag and the seeds are the derived ones.
The verifier draws the masks again from the tag and compares them with the values it holds.
A ciphertext with coins is then a function of its secret key, of its sequence number and of what it encrypts: one block gives one ciphertext, and two blocks that differ in a plaintext, in a sequence number or in their place share neither a mask nor a noise.

The sequence number is part of the chain, which the verifier renders: a prover does not choose it, and a proof under another one is of another chain.
The masks of a block with coins are values its verifier holds, so no wire starts or ends at one.
A block without coins has masks of any content.
A block with coins samples a value or has a mask, and one that samples no value reads the tag alone.

## Proving

A proof is made by a *session*. Use an arithmetic module large enough for each column you commit
or feed. The verifier's module must cover the columns it holds, including public keys and masks.

```rust
// Once: prepare each circuit of the chain.
let prepared = prover.vhe_prover_circuit_prepare(chain.circuit(0));
let circuits = [&prepared];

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

### The computation runs once

A session is fed the values the computation produced: its inputs, its intermediate values and its outputs.
The computation is never run again for its proof.

That the fed values satisfy the chain is the caller's obligation.
A session does not check it: a proof from values that do not satisfy the chain is one the verifier refuses.

### What a run leaves: the trace

Most intermediate values need not be kept.
The costly step of a node with a product is the product: once its sum is known, the value the node writes is one normalization of it.
A value a computation samples follows from its seed, and a value rebuilt at another radix, lowered or laid out in digits follows from the value it reads.

So a run leaves a `Trace` beside its operands.
It holds one seed per sampled value, in the order of the values (`Circuit::sampled`), and of each node with a product, in the order of the nodes (`Circuit::products`), what a `Rounding` names:

| `kept` | holds, per node with a product | feeds a proof system that asks for |
|---|---|---|
| `Rounding::Sum` | the sum the node rounds, a column of one `VecZnxBig`, on its first limbs | accumulators, carries or nothing |
| `Rounding::Carry` | the carry of its rounding, a few limbs, and its output when that is an internal value | carries or nothing |
| `Rounding::Values` | its output when that is an internal value | nothing |

`Trace::alloc` sizes a trace from the circuit.
`Trace::alloc_for_replay` uses each planned raw product shape, and `Trace::sum` and `Trace::sum_offset` expose the stored sum and signed offset.
For circuits that sample values, run capture and replay with the PRNG specified by the circuit.
Use a module large enough for every planned event, including temporary columns.
Mixed replay checks the degree and generator across all blocks before resetting any trace.
A trace allocated with `P::ROUNDING` keeps what the sessions of the proof system `P` are fed, and no more.

`vhe_session_derive` feeds a session everything between the operands of its block in progress from a trace.
What the trace keeps of a node is fed as it is.
Size scratch with `prover.vhe_session_derive_tmp_bytes(module, circuit, trace)` for that trace.
A retained output skips the entire kernel, including any workspace needed to include a smaller ring.
When a replay event retains an internal output by both value and product index, `saved` and `output` read the same column.
Drop checkpoints holding that column before writing through `output_mut`.
Every other value is computed on the arithmetic backend with the kernel that defines it, and fed:

| value | kernel |
|---|---|
| the output of a node with a product, from its sum | `vec_znx_big_normalize` |
| the carry of a node with a product, from its sum | `vec_znx_big_normalize`, with a witness that takes it |
| digits | `vec_znx_gadget_decompose` of what the node reads |
| the output of a node of one term `2^shift * a` | `vec_znx_normalize` of `a`, included first by `vec_znx_switch_ring` when it is of a smaller degree |
| a sampled value | `vec_znx_add_noise` from its seed |

A value a kernel reads that the call does not derive and the trace does not keep, an input of the block, is given by the caller through `read`.
When the caller holds an internal value that no single kernel writes, feed it before derivation.
For planned replay, declare its circuit index when allocating the trace. For example, if
value 1 is an unsaved `Limbs` result and a later product uses a shifted sum, keep the
product's rounding event and signed offset in `plan` and allocate the trace with
`Trace::alloc_for_replay_with_manual(&module, &circuit, Rounding::Sum, &plan, &[1])`.
Run `replay_run` with the same plan. Feed value 1 with `vhe_session_feed` and return
it from `read` if a derivation kernel needs it. A product computed from its recorded
sum needs no additional read of its factors.

Use `Trace::alloc_for_block_with_manual` for a block with chain-specific carry widths.
For mixed replay, `ChainReplayPlan::allocate_with_manual` takes one slice per block
in chain order. Use an empty slice for a block without manual values.
Allocation rejects any missing, repeated, already retained or derivable entry.

Derivation also feeds each pending private operand that the replay trace retained.
The caller feeds the remaining operands. Check the block number before using `pending()` because derivation can advance the session.

```rust
// Now: the computation, which writes its operands and its trace.
let mut trace = Trace::alloc(&module, &circuit, kept);
// ... run it ...

// Later: its proof. Nothing is computed again but one normalization per value the trace does not keep.
let block = session.block();
prover.vhe_session_derive(&module, &mut session, &trace, &|value| input_column(value), &mut scratch);
if session.block() == block && session.pending().contains(&ct0) {
    prover.vhe_session_feed(&module, &mut session, ct0, &ct0_data, 0);
}
```

The run and the proof are two calls.
They are as far apart as the caller keeps the trace and the operands: after the next operation, on another thread, or once a batch of computations is done.

A trace of a computation with a secret input is a secret, all of it: the sum of a product by a secret key gives the key.
A trace has no `Debug`, does not serialize and is erased when it is dropped.

### Accumulators

A node with a product normalizes a sum the arithmetic backend holds before it rounds it: the inverse transform of the product, with whatever is added to it.
That sum is the *accumulator* of the node, and `Circuit::accumulator` gives its layout: its limbs are at the `base2k` of the values the node reads, wider than a limb, and not canonical.

A kernel that fuses the inverse transform with the normalization holds the accumulator and exposes it to no one.
`vec_znx_idft_normalize` therefore takes an optional witness, a `RoundingWitness`, for the same output: a column of a `VecZnxBig` it writes the sum into, or the columns it writes the carry of its rounding into.
`vec_znx_big_normalize`, the normalization of a sum the caller holds, takes the same optional witness, and hands over the carry of its rounding to one that takes it.

A proof system says with `ProverBackend::ROUNDING` what its sessions are fed of each such node, beside the values of the block:

| `Rounding` | Fed per node with a product | By |
|---|---|---|
| `Values` | nothing | |
| `Sum` | logical accumulator limbs or a raw sum with its signed binary offset | `vhe_session_feed_accumulator` or `vhe_session_feed_accumulator_at` |
| `Carry` | its carry, a few canonical limbs in place of the sum | `vhe_session_feed_carry` |

For a raw sum, pass `Trace::sum_offset` with the column returned by `Trace::sum`.
At radix width `b`, write `offset = q*b + r` with `0 <= r < b`.
Logical limb `j` is raw limb `j + q` times `2^r`, with zeros outside the raw column.
`vhe_session_derive` handles this conversion and can also derive a carry from a raw sum.

### Carries

The carry of a node is what its rounding leaves beside its output.
With `sum` the value of the accumulator and `out` the value of the output, zero for a node that states an integer:

```text
sum = out + quotient + error      quotient = rnd(sum, k) - out      error = sum - rnd(sum, k)
```

The quotient is an integer in each coefficient: what the output, kept modulo 1, drops of the rounded sum.
The error is what the rounding drops below precision `k`, at most `2^-(k + 1)` in magnitude, and a tie goes to the even side.

A carry is two columns of small words, canonical like any value:

- The *quotient* holds the limbs above the output when the sum is made canonical with room above it, at the radix width of the output.
- the *remainder*, at the layout `Circuit::remainder` gives: the error on the limbs of the sum from the one that holds the precision down, at the radix width of the sum. With `size` the limbs of the sum, `l = ceil(k / base2k)` and `R = size - l + 1`, it is `canon(error * 2^(base2k * (l - 1)), base2k, base2k * R, R)`: the low limbs of the sum, less its rounding. The two ends of a tie are told apart. A node whose rounding drops no bit has none.

`Circuit::quotient` sizes the standalone quotient from bounds on the limbs each term reads.
`CircuitChain::quotient(block, node)` includes the bounds propagated across wires and uses the largest width needed by any use of that circuit in the chain.
Allocate the corresponding trace with `Trace::alloc_for_block(module, chain, block, kept, plan)`, passing `None` for a run without a replay plan.
Once all carries have been fed, derivation also accepts a values-only trace allocated for the circuit.
The carry is the one `vec_znx_big_normalize` of `poulpy-hal` writes beside the output when it rounds the sum under a witness that takes it.
A CPU backend writes it in the walk that normalizes, and a backend without such a walk derives it from normalizations.

For a key switch of a ciphertext of rank 1 at degree `2^16`, `base2k = 52` and 1296 bits, read in 5 digits of 6 limbs, each of the two sums is 27 limbs: 54 MiB for the two on a backend whose wide words are 16 bytes.
Their carries are 2 limbs of quotient and 3 of remainder each, of 8 bytes a word: 5 MiB.

A trace that keeps carries holds those 5 MiB in place of the 54: on a CPU backend the run writes each carry as it rounds, where it would have written the sum.
On a backend whose normalization asks for more scratch under a carry than without one, because it derives the carry, the tap hands each carry over with an arena of that size, which the trace keeps from one run to the next.

### Capture

No operation is written a second time to leave a trace: it runs on `poulpy_vhe::capture::Capturing<BE>`.
That backend has the storage, the module handle and the kernels of `BE`, and a few of its kernels also report to a `Tap` installed for the run:

| kernel | report |
|---|---|
| `vec_znx_normalize` | the column it wrote |
| `vec_znx_gadget_decompose` | the column it wrote |
| `vec_znx_big_normalize`, `vec_znx_idft_normalize` | the column it wrote, after the tap was asked what it takes of the rounding, the sum or the carry, and where: the kernel of `BE` writes it there |
| `vec_znx_add_noise` | the column it added to and the seed of the noise |
| `vec_znx_big_add_noise` | the shape of the wide column and the seed of the noise |

`poulpy_vhe::capture::TraceTap` is the tap that fills a `Trace`, and `trace_run` runs a computation under it:

```rust
let mut trace = Trace::alloc(&module, &circuit, kept);
trace_run(&module, &mut trace, &rounds, |captured| computation(captured, &mut res, &a));
```

The tap hands each rounding of a product the columns of the trace, which the kernel of `BE` writes, and keeps each seed.
The run takes the scratch its operations ask for on the capturing backend, whatever the trace keeps and whatever the backend.
The computation is not changed, and nothing it wrote is computed again.

`rounds` matches the run to the circuit: per normalization of a sum on wide words of the run, in order, the place of the node that states it among the nodes with a product, `None` for a sum without a product.
The backend that renders the circuit of a computation gives it with the circuit ([Tracing a circuit](#tracing-a-circuit)).
The run is the traced run: the layouts the circuit was rendered at, and a canonical input where the traced run had one.
Replay refuses a run that leaves the schedule and records raw sums with their planned signed offsets.

The operations of `poulpy-core` run on the capturing backend behind its feature `capture`, which its feature `vhe` turns on.
Core implements its sealed `oep::ReferenceCompositions` marker for `Capturing<BE>` under that feature.
Each core or scheme family uses its ordinary backend macro to select its reference and scratch query under the required kernel bounds.
Unmarked backends retain selective registration and overrides.
The gadget product keeps two steps of `BE`: the interleaved-digit product, which rounds nothing, and the product fused with its inverse transform and its normalization, `gglwe_product_idft_normalize` without addends in the transform domain.
The second is reported as the normalizations it replaces when the tap takes nothing of them, a trace that keeps values, so a backend that fuses it on a device runs the same launches.
Under a trace that keeps sums or carries the same step of `BE` is handed a witness, the last optional argument of `gglwe_product_idft_normalize`, which it runs each of its roundings through: a device that fuses the step keeps its launches, and a CPU backend rounds column by column through its fused kernel, which writes a witness in place.

A captured run takes the operands of `BE` as they are, with no copy: `poulpy_core::capture::Captured` wraps a `GLWE` or a plaintext, `CapturedSecret` a prepared secret key, and `captured_key` gives a prepared evaluation key as the capturing backend reads it.
The run writes the bits `BE` writes.

### A session waits for what its block lacks

A session proves the blocks of its chain in order.
At any time it waits for the values the block in progress still lacks, and for nothing else.

For the first chain above:

1. The session waits for every value of `C0`: `ct0`, `evk` when the verifier holds it, the intermediate values and `ct1`.
2. When `C0` lacks none, it is complete and the prover proves it.
3. The session waits for the values of `C1` it does not have: its intermediate values and `ct2`. A wire brings `ct1` from `C0`, and `evk` is already the session's.
4. When `C1` lacks none, the prover proves it on the proof of `C0`.

A session never waits for an anchored value.
It is opened with the opening of each anchor of its chain, and an opening carries the columns it commits to: a prover holds an anchored key prepared for the computation and committed for the proof system, and in no third form.

`ProverSession::pending` names the values a session waits for, `ProverSession::pending_accumulators` and `ProverSession::pending_carries` the nodes whose accumulator or carry it waits for, and `ProverSession::block` the block in progress.
The values of a block arrive in any order, and the proof does not depend on it.

A proof system may absorb the proof of `C0` while the session still waits for the outputs of `C1`.
The prover then never idles on the arithmetic, nor the arithmetic on the prover.

### Proving is asynchronous

A prover may run on another device than the arithmetic.

- `vhe_session_feed` moves a column to where the prover runs and returns once the move is queued.
- `vhe_session_finish` is the one proving operation that waits.

A fed column is read where the arithmetic backend holds it, as column `a_col` of a `VecZnx`.
A ciphertext is fed from its own buffer, with no copy into a container of the prover.

Feeding is implemented per pair of a proof backend and an arithmetic backend.
A pair of devices with a direct path between them moves the column over it, with no copy on the host.

## Anchors and openings

A statement about a secret key must name that key without revealing it.
A statement about an evaluation key the verifier does not hold must name it too: an evaluation key is large, and a verifier may keep a commitment to it in place of the key.

`vhe_commit` commits to the columns of an operand and writes two things.

- An `Anchor`, the public commitment and the evidence that each column obeys its law.
- An `Opening<P>`, the columns in the form the prover uses and any private randomness it needs to open the anchor.

The columns are read where the arithmetic backend holds them, from any number of vectors in order.
Use the layouts returned by `Circuit::anchor_layouts`. Each column needs a power-of-two degree,
a radix width from 1 to 62 and at least one limb.
An evaluation key is a matrix of ciphertexts, and `vhe_commit` reads each ciphertext in place: no column is copied on the arithmetic backend.

An anchor states one of two laws, an `AnchorLaw`.

| Law | Columns | What the anchor states |
|---|---|---|
| `Secret(dist)` | a secret key, of one limb | the distribution of each column, below |
| `Canonical` | an evaluation key or a constant, of any layout | every limb is canonical at its `base2k` |

A law states what the columns are.
It does not state whose they are: that an anchored key is the key of a given party is for a protocol between that party and the verifier, which the crate does not have.
Nor does it state whether they are secret.
An anchored evaluation key is public material the verifier is spared from holding.
An anchored constant may be a secret instead, such as the weights of a model: its anchor identifies the model, and a proof states that the computation ran on the weights the anchor commits to.
Check `ProverBackend::ANCHOR_DISCLOSURE` separately from zero knowledge of the proof.
`Hiding` hides equality across fresh commitments, `DeterministicHash` makes them linkable and permits testing guesses, and `PublicColumns` permits disclosure of the columns themselves.
The oracle publishes the columns.

A verifier that wants to know which model was evaluated gets its anchor from a source it trusts, as it does any anchor.
The anchor is to the encoded weights, the columns the circuit reads at their `base2k`, not to the weights before their encoding.

The distribution of a secret key is a `poulpy_hal::sampling::Distribution`, the tag the key already carries.
An anchor states its support, and its Hamming weight when the law fixes one.

| Distribution | What the anchor states of each column |
|---|---|
| `TernaryFixed(h)` | coefficients in `{-1, 0, 1}`, exactly `h` non-zero |
| `TernaryProb(p)` | coefficients in `{-1, 0, 1}` |
| `BinaryFixed(h)` | coefficients in `{0, 1}`, exactly `h` ones |
| `BinaryProb(p)` | coefficients in `{0, 1}` |
| `BinaryBlock(b)` | coefficients in `{0, 1}`, at most one 1 per block of `b` |

A probability is recorded and not proven: a key whose weight must be proven is drawn with a fixed weight.

A verifier checks an anchor once, with `vhe_anchor_verify`, and then verifies any number of proofs against it.
It names the law it expects, for a secret key its distribution with its weight, and an anchor of another one is refused whatever it commits to.
A proof never carries an anchor, only its digest: a verifier trusts an anchor it obtained and checked itself.

A proof system that commits and opens within one proof keeps the opening inside its prover.
Here an anchor outlives a proof: a key is committed once and every later session proves statements about it.
The opening is therefore a value the caller holds between the commitment and each session it opens.

An opening is secret.
Its state is a type of the proof system, it has no `Debug`, it does not serialize, and it is erased when it is dropped or overwritten.

## Verifying

A verifier renders the chain, prepares its circuits, and holds the public values.

```rust
let mut keys = VerifierKeys::<BE>::alloc(&chain);
keys.key_mut(0);                               // evk, when it is public

let mut first = Instance::<BE>::alloc(&chain, 0);
first.input_mut(0);                            // ct0
let mut last = Instance::<BE>::alloc(&chain, 1);
last.output_mut(0);                            // ct2

verifier.vhe_verify(&module, &circuits, &chain, &[&first, &last], &keys, &anchors, &proof, &mut arena, &mut scratch)?;
```

An `Instance` holds the public inputs and exposed outputs of one block, including forwarded external sources.
`VerifierKeys` holds the public evaluation keys and constants of the chain.
For a partly wired operand, `holds(role, index)` is false. Use `operand_columns(role, index)` to iterate
in original column order, including `None` for absent columns. Read or fill a single column with
`column(role, index, col)` or `column_mut(role, index, col)`.
`glwe_instance` copies only the columns the verifier holds and requires at least one such column.
An anchored key has no column there: the verifier passes its anchor in `anchors`, at its place among the anchors of the chain.
They are distinct types, addressed by role.

Verification is one call and returns a `VHEError`.
It refuses in a fixed order: a proof of another proof system, of another kind, of another chain, with other anchors, with tags that are not one per block with coins, then a mask of a block with coins that is not the draw of its tag, then a payload it cannot read, then a statement that is not proven.
It never panics on the content of a proof.

## Proof of encryption

An operation that always runs the same `poulpy-hal` calls has a fixed circuit.
`poulpy-vhe-tracer` renders it from the operation, once per parameter set, with the schedule of its roundings ([Tracing a circuit](#tracing-a-circuit)).
Nothing is traced when the operation runs for a proof: it runs once, on the capturing backend, and leaves a trace ([Capture](#capture)).

`poulpy-core` has what this takes behind its `vhe` feature.
It also writes the circuits of some operations by hand, each as a function of its layouts, beside the reference it states: they are what the rendering of the tracer is checked against.

For the secret-key encryption of a `GLWE`:

- `glwe_encrypt_sk_circuit` gives the circuit of the encryption at the layouts of a ciphertext and a plaintext, at any rank. The secret key is its anchor, the noise is sampled from the encryption law under the PRNG of the module, and the plaintext is private within a bound the caller names, or public.
- `glwe_encrypt_sk` runs on the capturing backend as it is, and writes the ciphertext it writes on the backend from the same sources.
- `glwe_session_feed` feeds a session the columns of a `GLWE` its block in progress waits for, as the operand of a role, and `glwe_instance` fills them for the verifier.

```rust
use poulpy_vhe::{VHECommit, VHECommitSize};

// Size the buffers from the layouts before borrowing any key columns.
let scratch_bytes = prover.vhe_commit_tmp_bytes(&module, &layouts);
let arena_bytes = prover.vhe_commit_arena_bytes(&module, &layouts);
// Allocate scratch and arena at these sizes.

// The anchor states the distribution the key was drawn from.
prover.vhe_commit(&module, AnchorLaw::Secret(*sk.dist()), &mut anchor, &mut opening, &[sk_columns], &layouts, &mut source_xr, &mut arena, &mut scratch);

// The circuit, and the schedule `rounds` of its roundings, are those of the tracer.
// A chain of one block per encryption, with no wire between them. The session is opened with the opening of the key.

// Now: encrypt, with no session. The run leaves its trace.
let mut trace = Trace::alloc(&module, &circuit, kept);
trace_run(&module, &mut trace, &rounds, |captured| {
    captured.glwe_encrypt_sk(
        &mut Captured::new(&mut ct),
        &Captured::new(&pt),
        &CapturedSecret(sk_prepared.to_backend_ref()),
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
    )
});

// The session derives the noise from its seed before it receives the plaintext and ciphertext.
prover.vhe_session_derive(&module, &mut session, &trace, &|value| column(value), &mut scratch);
prover.vhe_session_feed(&module, &mut session, circuit.column(CircuitOperandRole::Plaintext, 0, 0), &pt_data, 0);
module.glwe_session_feed(&prover, &mut session, CircuitOperandRole::Output, 0, &ct);
prover.vhe_session_finish(&mut proof, session);
```

The encryption runs once.
The trace keeps the noise seed. For `Rounding::Sum` or `Rounding::Carry` it also keeps the complete accumulator or its carry.
The session reconstructs the raw noise from the seed. The mask products have no separate rounding or intermediate values.

The verifier holds the ciphertext, and the plaintext when it is public:

```rust
let mut instance = Instance::<BE>::alloc(&chain, 0);
module.glwe_instance(&mut instance, CircuitOperandRole::Output, 0, &ct);
```

The proof then states, for each ciphertext the verifier holds:

- the key is the one the anchor commits to, of its distribution and Hamming weight;
- the noise is the one the encryption law draws from a seed;
- a hidden plaintext is within its bound;
- the body is the limbs the library writes for `e + pt - sum a[i] * s[i]`.

It does not state that the mask is uniform, nor anything of a hidden plaintext beyond its bound.

With [coins](#coins), it also states where the randomness comes from: the mask is the draw of the tag of the block, the seed of the noise is the one derived from the secret key and the tag, and the tag is the one derived from the secret key, the sequence number and the plaintext.
`glwe_encrypt_sk_circuit` names the mask columns of the ciphertext as the masks of its circuit, at the precision of the ciphertext.

## Proof of a key switch

The key switch of a `GLWE` is proven the same way, and `poulpy-core` writes its circuit by hand too.

A key switch is one rounded sum per column of its output: the body of the input, plus each limb of the gadget operand of its mask times the row of the key for the digit that limb belongs to.
The circuit reads the limbs of the key the gadget product of the crate reads, so its sum is the accumulator the library normalizes, limb for limb.

What comes before the product is what the reference computes, each step a node writing internal values.

| Key switch | Internal values |
|---|---|
| a canonical input at the radix of a key with digits of whole limbs and no row offset | none |
| an input at another radix than its key, or a key with a row offset | the input rebuilt at the radix of the key, and its body lowered by the offset |
| digits that are not whole limbs | the digits of each mask column |

A key read at a coarser digit width than it is stored at changes no value: the circuit reads the stored row of each digit.
Its key operand is the key as it is stored, so one anchor serves every width.

- `glwe_keyswitch_circuit` gives the circuit at the layouts of the output and the input, the layout the key is stored at and the digit width it is read at, with the key held by the verifier or anchored.
- `glwe_keyswitch` runs on the capturing backend as it is, under the prepared key of the backend, which `captured_key` hands over with no copy.
- `gglwe_commit` commits to a key the verifier does not hold, reading each ciphertext of the key where it is.
  Import `poulpy_core::vhe::GGLWECommitSize` to call `module.gglwe_commit_tmp_bytes(&prover, &key)` and `module.gglwe_commit_arena_bytes(&prover, &key)`.
- `gglwe_session_feed` feeds the session a `GGLWE` evaluation key the verifier holds, once, in the first block that reads it, and `gglwe_verifier_key` fills its columns for the verifier.
- `glwe_session_feed` feeds the session the input, unless a wire brings it, and the output, and `glwe_instance` fills what the verifier holds of either.

```rust
// Two key switches, the output of the first wired into the second, each under its own anchored key.
// `circuits` and the schedules `rounds` are those of the tracer, one per key switch.
let wire = |col| CircuitWire {
    block: 0,
    from: circuits[0].column(CircuitOperandRole::Output, 0, col),
    to: circuits[1].column(CircuitOperandRole::Input, 0, col),
};
let chain = CircuitChain::new(circuits.to_vec(), vec![
    CircuitChainBlock::new(0, Vec::new()).keys(vec![0]),
    CircuitChainBlock::new(1, (0..=rank_mid).map(wire).collect()).keys(vec![1]),
]);

// The session is opened with the openings of the two keys, and is fed neither.
// The first block: its key switch, which leaves a trace, what the session derives from it, then its ciphertexts.
let mut trace = Trace::alloc(&module, chain.circuit(0), kept);
trace_run(&module, &mut trace, &rounds[0], |captured| {
    captured.glwe_keyswitch(
        &mut Captured::new(&mut mid),
        &Captured::new(&input),
        &captured_key(&key0_prepared.to_backend_ref()),
        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
    )
});
prover.vhe_session_derive(&module, &mut session, &trace, &|value| input_column(value), &mut scratch);
module.glwe_session_feed(&prover, &mut session, CircuitOperandRole::Input, 0, &input);
module.glwe_session_feed(&prover, &mut session, CircuitOperandRole::Output, 0, &mid);

// The second block the same way, from `mid` to `out`: a wire brings its input, and the session is fed its output.
```

The derivation reads the input of a block where it is, a wire bringing it to the session or not: `read` gives its columns.
A trace that keeps values takes nothing from inside the gadget product, so the captured key switch runs the fused step of the backend, on a device or not.
One that keeps sums or carries runs the same fused step where the backend hands each of its roundings a witness, and the roundings of that step one by one elsewhere.

The verifier holds the input of the first block, the output of the second and the anchors to the two keys.

```rust
let mut first = Instance::<BE>::alloc(&chain, 0);
module.glwe_instance(&mut first, CircuitOperandRole::Input, 0, &input);
let mut last = Instance::<BE>::alloc(&chain, 1);
module.glwe_instance(&mut last, CircuitOperandRole::Output, 0, &out);
```

The proof states that the output is the limbs the library writes for the two key switches of the input, under the keys the anchors commit to.
It does not state that a key switches between two given secret keys: that is a statement about the key, which the proof of its generation makes ([Proof of a well-formed key](#proof-of-a-well-formed-key)).

An input the circuit does not rebuild is canonical: the key switch of the crate normalizes another one first, which the circuit written by hand does not state.
The run a trace is taken from is the one the circuit was rendered from, on the same layouts: a key switch that takes other roundings than the schedule is refused when it runs.

## Proof of a well-formed key

An evaluation key generated under secret keys is a `GGLWE` whose every ciphertext is a secret-key encryption, so its generation is proven as an encryption is.
The proof is of kind `ProofKind::Encryption`, relative to the anchors of the secret keys: it states that the key is the one the library writes from those secret keys, with the noise of each ciphertext drawn from a seed.
`poulpy-core` writes the circuit of three generations by hand, each as a function of the layout of the key.

| Key | Encrypts | Under | Anchors |
|---|---|---|---|
| switching key | the columns of the secret key it switches from | the secret key it switches to | two, the one it switches from first |
| automorphism key of `p` | the columns of its secret key | that key, through the automorphism of the inverse of `p` | one |
| tensor key | the products of the pairs of columns of its secret key | that key | one |

With `m[c]` what ciphertext `c` of a row encrypts and `s'` the secret key it is encrypted under, row `d` of that ciphertext is

```text
g    = canon(2^-(k_offset + (d + 1) * k_digit) * m[c])       at the precision of the key
key  = canon(-sum_j a[j] * s'[j] + g + e)
```

where `(key, a[0], .., a[r_out - 1])` are its columns and `e` its noise.
The gadget plaintext `g` is internal. The operands are the secret keys, the noise of each ciphertext in generation order and the key as it is stored.

- `glwe_switching_key_encrypt_sk_circuit`, `glwe_automorphism_key_encrypt_sk_circuit` and `glwe_tensor_key_encrypt_sk_circuit` give the circuits. A secret key is a column of one limb at the radix of the key, as `glwe_encrypt_sk_circuit` reads it, so one anchor to a secret key serves the proofs of its encryptions and of its keys at that radix.
- The capturing backend records the noise seed and the requested rounding data for each ciphertext body.
- `vhe_session_derive` derives the gadget plaintexts and noise. For a tensor key it also derives the secret products encrypted by the key.
- The session is fed the columns of the key with `vhe_session_feed`, and the verifier holds them in the instance of the block, in the order of `gglwe_circuit_layouts`.

The masks of these circuits are the mask columns of the ciphertexts of the key, in the order they are generated, so a block that generates a key takes [coins](#coins) as an encryption does: from any secret key it reads, and with no private input.

An automorphism key has one anchor: its products read the secret key through the automorphism, as a factor of a node does.
The products a tensor key encrypts are internal values, each written by a node. The library multiplies the secret key at a radix width of 17, whatever the radix of the key, and the sum of a node is on the limbs of the values it reads, so the circuit first reads the secret key at that radix width, on one limb that is the same.

The core helpers above use the evaluation key's degree for their secret-key operands.
When tracing a switching key generated from smaller secret keys, the circuit can keep each secret key and its anchor at the original degree.
The terms that use those keys include them in the switching key's ring.

## Memory

An operation takes its temporaries from two memories, both owned by the caller.

- `scratch`, the arena of the arithmetic backend, sized by `<op>_tmp_bytes`.
- A `ProofArena<P>`, the working memory of the proof system, sized by `<op>_arena_bytes`.

A proof arena lives where the proof backend runs, on the host or on a device.
A session borrows its arena from its opening to its closing.
What an operation leaves in a proof arena is not secret: an operation erases what it wrote of a secret before it returns, and a session erases its arena when it is dropped.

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

Two implementations of one proof system, such as a host one and a device one, share a wire tag and write the same bytes.
An opening moves from one to the other with `TransferInto` of `poulpy-hal`.
Prepared circuits never move: each implementation prepares its own.

## Writing a proof backend

A proof backend is a crate `poulpy-vhe-<system>` that declares one `ProverBackend` type and implements the families of `poulpy_vhe::oep` for it.

| Family | Implements |
|---|---|
| `VHEHandleImpl` | handles, the arena, anchor verification |
| `VHECircuitPrepareImpl<Rg>` | circuit preparation |
| `VHESessionImpl<Rg>` | opening and closing a session |
| `VHECommitSizeImpl<BE>` | commitment scratch and arena queries, independent of the ring |
| `VHEProofImpl<BE, Rg>` | commitment, feeding (including raw sums with signed offsets), derivation and verification |
| `VHEOpeningTransferImpl<Dst>` | moving an opening to another implementation of the system |

The checks every proof system shares are exported by `poulpy_vhe::oep`, and an implementation calls them before its first write.
The bookkeeping of a session, what it waits for and when a block is complete, lives in `ProverSession`: a proof backend keeps no state machine of its own.

A `ProverBackend` also says, with `ROUNDING`, what its sessions are fed of each node with a product: nothing, its accumulator or its carry.

The derivation has a default: it feeds what the trace keeps, computes each other value on the arithmetic backend, and feeds it through the feeding methods of the family.
A proof system that takes the trace where it is and derives on its own side overrides `vhe_session_derive` and its scratch query.

A proof backend registers the shared suite with `vhe_backend_test_suite!`, for each arithmetic backend and each ring.
The suite feeds sessions and fills instances with values an arithmetic backend computed through `poulpy-hal` operations, so a proof system is tested against the arithmetic it proves.
A proof system that proves a part of what a chain may hold calls by name the tests of `poulpy_vhe::test_suite::proof` within that part, and its documentation names what it refuses.

## Tracing a circuit

`poulpy-vhe-tracer` renders the circuit of a computation in place of a circuit written by hand.
Its backend, `Tracer`, implements the operations of `poulpy-hal` on symbols: a limb holds a sum of monomials over the limbs of the values of the circuit, a product multiplies two of them, and a normalization states a node and makes its output a value.
A computation written against any backend runs on it on operands that hold no data.

```rust
begin(&tracer);
declare_vec_znx(&tracer, CircuitOperandRole::Input, Holder::Public, base2k, &mut a, 0..cols);
computation(&tracer, &mut res, &a);
let Traced { circuit, rounds } = end(&tracer, &[output_vec_znx(&res, base2k, 0..cols)]);
```

The same function then runs on a backend that computes, or on its capturing backend when a trace is taken.
`rounds` schedules that run: per normalization of a sum on wide words, in order, the place of the node that states it among the nodes with a product, `None` for a sum without a product.
`poulpy_vhe::capture::trace_run` follows it and fills the `Trace` of the circuit from what the kernels report, with no knowledge of the computation.

A normalization that hands over its carry is traced as the node of the plain one: a carry is no value of a circuit, and a traced computation does not read one.

The backends write the bits of their references, and the tracer runs those references, so the circuit traced is the one the run satisfies.
The tests of the crate check it.
The circuits traced from `glwe_encrypt_sk`, `glwe_keyswitch`, `glwe_switching_key_encrypt_sk`, `glwe_automorphism_key_encrypt_sk` and `glwe_tensor_key_encrypt_sk` state, limb for limb of each sum, what the circuits `poulpy-core` writes by hand state.
The oracle accepts the proof of a traced encryption, of a traced key switch, of two chained under held or anchored keys, of the generation of a switching key, of an automorphism key and of a tensor key, and of a computation written against the kernels, each from a run of `NTT4x30Portable`, whatever the trace keeps and the proof system asks for.
It refuses the proof of a generation for a key with one coefficient changed, under an anchor to another secret key, and with another noise than the one a seed draws.

## The oracle

`poulpy-vhe-oracle` is the reference proof system.
It is transparent: its proofs hold in the clear every value the verifier does not have, and its verifier evaluates each circuit of the chain in the exact arithmetic of `poulpy-cpu-oracle`.

A proof is of the values its session was fed, those the verifier supplies included.
The oracle binds them: its verifier refuses a proof whose session was fed another public value, or another column than an anchor commits to, even when the values of the verifier satisfy the chain.

Its coins are its own: digests of the columns the anchor commits to, of the chain, of the place of the block, of the anchors and of the private values, which its verifier computes again from the values the proof holds.
They are the definition of what a block with coins states, not a derivation to deploy.

`VHEOracle<Sums>` is the same proof system asking for accumulators: its proofs hold each one, and its verifier refuses one that is not the sum of its node, limb for limb.
`VHEOracle<Carries>` asks for carries: its proofs hold each one, and its verifier refuses one that is not the carry of the rounding of the sum it evaluates.
They are how an operation that feeds accumulators or carries is tested, each under its own wire tag.

It gives no secrecy and is for tests only.
It is the definition of which statements hold, against which every proof system is tested.

## Limits

- The blocks are proven in one order, one at a time. Nothing proves two branches of the graph apart and merges their proofs.
- A forwarded public input is visible at its source. A wired computed output stays internal unless its source lists it in `external_inputs`.
- An anchor to an evaluation key states that the key is canonical, not whose key it is. Binding it to a party needs a protocol the crate does not have.
- A node that writes limbs can include products and writes the exact sum without rounding.
Monomial rotations require the standard ring.
- A chain is fixed when its session opens.
- `poulpy-core` writes five circuits by hand from layouts, beside the operation each states: the secret-key encryption of a `GLWE`, its key switch, and the generation under secret keys of a switching key, of an automorphism key and of a tensor key. The tracer renders the circuit of any computation, with the schedule a run needs to leave its trace: a circuit written by hand comes with no schedule.
- The tracer supports checked degree switches, invariant embedding and relative trace, and symbolic convolutions.
Wide LWE reductions and arbitrary branches on symbolic data remain outside its coverage.
- An operation of `poulpy-core` on the capturing backend takes the kernels of the backend, and of the steps of `poulpy-core` the backend overrides, the interleaved-digit product and `gglwe_product_idft_normalize` without addends in the transform domain, whatever the trace keeps. Every other family runs its reference there.
- The run a trace is taken from is the run the circuit was rendered from: the same layouts, and a canonical input where the traced run had one. A run that takes other roundings is refused, and one that takes the same roundings on a circuit it does not satisfy yields a proof the verifier refuses.
- Replay keeps the raw sum for each planned product with its signed rounding offset.
The legacy schedule uses logical accumulators at offset zero.
- `poulpy-gpu-portable` writes what a witness takes of a rounding, its carry or the sum it rounds, in the launch that normalizes, the one fused with the inverse transform included, on no scratch. Under a tap that takes a witness the product of a key switch is still the fused step of the device, each rounding handed its witness: a key switch that leaves a trace issues the launches of the plain one, whatever the trace keeps. What a trace still costs there is one more buffer for each launch that normalizes to bind, the one the trace keeps its carries or its sums in, and what the kernel writes into it; the `captured` bench of `poulpy-gpu-portable` measures it against the plain key switch. A trace of values costs nothing.
- Capture reports the sampling seed through the narrow and wide noise paths.
The remaining LWE restrictions concern wide reductions in the symbolic backend.
- A capture reports to the thread that installed its tap, and the capturing backend runs its tasks on that thread.
- A trace does not serialize: a run and its proof are two calls of one process. The limbs of a `VecZnxBig` are a backend's own, with no wire format, and the trace of an encryption is as secret as its key.
- A session derives the values of its blocks in order: the block in progress is the only one it derives for, so the proofs of two blocks do not overlap on the arithmetic backend.
- The derivation covers the nodes a single kernel writes. An internal value of another form, a sum of several terms without a product, a value through an automorphism or a monomial, is fed by hand.
- An input the key switch circuit written by hand does not rebuild is canonical. The normalization the crate runs on another one has no node there.
- An anchor commits to columns at one `base2k`. A key used at two radix widths has two anchors.
- An anchor is to one operand. A model of many constants has as many anchors: no anchor commits to a set of operands of which a block reads a part.
- A sampled value is drawn from the centered binomial alone, the one law whose sampling a circuit states. In a block without coins its seed is the prover's: a proof states that the noise is the draw of some seed, not how the seed was chosen.
- The coins of a block derive from one secret key it reads, and a mask of a block with coins is a value its verifier holds: an encryption whose ciphertext a wire takes has no coins. A verifier keeps the sequence numbers it expects: nothing in the crate records the ones it has seen.
- The bound of a private value is below `2^63`, in units of its precision: a plaintext whose integers are wider has no bound a circuit can name.
- The probability of a `TernaryProb` or `BinaryProb` key is not proven, only its support.
- No proof system absorbs a proof, so the recursion between blocks is a contract no implementation exercises.
