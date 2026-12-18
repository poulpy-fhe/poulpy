# poulpy-vhe

A backend-agnostic and proof-system-agnostic layer for verifiable homomorphic
encryption, built on `poulpy-hal` alone.

A Poulpy computation runs a sequence of `poulpy-hal` operations, exact on
integers except where it normalizes. This crate proves the arithmetic of
that sequence. Encryption, key generation and homomorphic evaluation use
the same proof operations.

See the [guide](../docs/guides/verifiable-encryption.md) for the model and
the [operation contracts](docs/vhe-contracts.md) for what every operation
shares.

## Layouts

- `Circuit`: a set of constraints over polynomials, each the sum of products of
  at most two values, rounded at a precision and compared with a canonical
  value or with zero, or written limb by limb, or the digits of one value. A
  product reads a value whole or on a window of its limbs, through an
  automorphism and a monomial, or one of its coefficients. A value is public, anchored (columns a commitment
  names), private (a secret input with a precision and a bound), sampled (a
  secret input drawn from a seed, whose sampling is proven) or internal.
  The values that are not internal are the columns of its operands, each
  with a role: an encrypted input, a plaintext input, an evaluation key, a
  constant, an output, a secret or a noise. The verifier renders the circuit from the agreed layouts and public parameters.
  Extended TFHE rotation also uses the public ciphertext to determine its route.
- `Prover<P>` and `Verifier<P>`: the handles of a proof system
  `P: ProverBackend`, as `Module<BE>` is the handle of an arithmetic backend.
- `ProofArena<P>`: the working memory of a proof system, on the host or on
  the device it runs on. The caller allocates it at the size the
  `_arena_bytes` queries return and lends it to each operation, beside the
  arithmetic `scratch`.
- `ProverCircuitPrepared` and `VerifierCircuitPrepared`: a circuit with what a
  proof system precomputes for it, prepared once and used for every proof.
- `CircuitChain`: the statement of a proof, a computation spread over
  circuits, as a graph of blocks given in an order a proof follows. Each
  block is one assignment of a circuit, takes values of blocks before it
  through wires, and names the evaluation keys, the constants and the
  secret keys of the chain it reads. Each wire starts at the original source
  or a mapped value. An identity wire only forwards the source.
  `CircuitChain::live` names the values
  a proof carries from the blocks up to one to those after it.
- `ProverSession<P>`: a proof in progress. A prover is fed the values of a
  chain block by block, as the computation produced them, and never runs
  the computation. A proof system that asks for one is also fed, per node
  with a product, its accumulator, the sum the node rounds, or its carry,
  the few limbs that rounding leaves beside its output. It may run on
  another device: feeding moves a column there and returns.
- `Trace`: what a run of a circuit leaves for its proof beside its operands,
  the seed of each value it samples and, of each of its products, what a
  `Rounding` names: the sum it is rounded from (`Sum`), the carry of its
  rounding (`Carry`), or its output alone when that is an internal value
  (`Values`). Sums feed every proof system, carries the ones that ask for
  carries or for nothing, values the ones that ask for nothing. A session
  derives every other value between the operands, each by one `poulpy-hal`
  kernel, so a computation runs now and is proven later.
- `Instance` and `VerifierKeys`: the public values a verifier holds, on an
  arithmetic backend, addressed operand by operand. An instance holds those
  of one block, including forwarded inputs at their source. A computed
  output passed to another block stays internal unless listed in
  `external_inputs`. The keys hold public evaluation keys and constants.
  For partially wired operands, use `operand_columns`, `column` and
  `column_mut` with the original column numbers.
- `Anchor` and `Opening<P>`: a commitment to columns, and what its owner keeps
  to prove statements about them, the columns included: a session is opened
  with the openings of its anchors and is never fed an anchored value. An
  anchor states an `AnchorLaw`: of a
  secret key its distribution and its Hamming weight, of an evaluation key
  or a constant that it is canonical. An anchored constant may be a secret,
  such as the weights of a model, which its anchor identifies.
- `Proof`: `Proof::Circuit`, or `Proof::Encryption` when its chain has a
  secret key, with one claim per anchor of the chain.

Proofs and anchors serialize. Circuits, chains, openings, sessions and values
do not.

Use `CircuitChain` with the generic proof operations. The experimental `MixedChain` supports
replay and verifier bindings across rings. It checks each coefficient map against the rings,
degrees and layouts of its wire endpoints and rejects blocks with coins.
`ChainBindings::write` checks the ring, radix, degree, limb count and storage of the entire source column.
A mismatch returns `VHEError::Circuit` and leaves the binding unchanged.
Replay records the original shape and rounding offset of a sum, which determine the scratch needed to derive its carry.
Statements with mapped wires or external sources use the `VHECHAI3` chain encoding, identity-only chains without external sources retain `VHECHAI2`, and a chain with a block with coins uses `VHECHAI4`, which names the coins of each block.

## Proving

Use a module that covers the degrees of the columns being committed or fed.
Verification checks the degrees of all held instance and key columns.

A proof is made by a session on a chain. For `ct1 = C0(ct0, evk)` followed by
`ct2 = C1(ct1, evk)`:

```rust
let mut arena = ProofArena::<P>::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
let mut session = prover.vhe_session_open(&circuits, &chain, &[], &[], &mut source_xr, &mut arena);

// Block C0: its input, the key and its output, in any order, as they are computed.
let c0 = chain.circuit(0);
prover.vhe_session_feed(&module, &mut session, c0.column(CircuitOperandRole::Input, 0, 0), &ct0, 0);
// ...
session.pending(); // the values C0 still waits for

// C0 is complete and proven. Block C1 waits for its output alone:
// a wire brings ct1 from C0, and the key is the session's.
let c1 = chain.circuit(1);
prover.vhe_session_feed(&module, &mut session, c1.column(CircuitOperandRole::Output, 0, 0), &ct2, 0);

prover.vhe_session_finish(&mut proof, session);
```

A session proves the blocks of its chain in order and waits only for what the
block in progress lacks. It is fed the values the computation produced and
never runs it, feeding queues and returns, and only `vhe_session_finish`
waits. The verifier supplies one `Instance` per block and one `VerifierKeys`.
For the chain above it holds `ct0`, `evk` and `ct2`. The proof connects
the two uses of `ct1`.

The [guide](../docs/guides/verifiable-encryption.md) explains the model:
circuits, chains, sessions, anchors, memory, and proof backends on the host
or on a device.

## Operations

Every operation follows `API -> delegate -> OEP` on a handle; a proof backend
crate implements the OEP families for its proof system.

| Operation | Handle | Role |
|---|---|---|
| `vhe_prover_circuit_prepare`, `vhe_verifier_circuit_prepare` | both | prepare a circuit |
| `vhe_commit_tmp_bytes`, `vhe_commit_arena_bytes` | prover | size commitment buffers from the module and layouts with `VHECommitSize` |
| `vhe_commit` | prover | commit to the columns of a secret key, an evaluation key or a constant, read where they are |
| `vhe_anchor_verify` | verifier | check an anchor, its layouts and its law |
| `vhe_session_open`, `vhe_session_coins`, `vhe_session_feed`, `vhe_session_feed_sampled`, `vhe_session_feed_accumulator`, `vhe_session_feed_accumulator_at`, `vhe_session_feed_carry`, `vhe_session_finish` | prover | prove a chain, fed block by block, a sampled value with its seed, an accumulator or a carry when the proof system asks for one |
| `vhe_session_derive` | prover | feed intermediate values, rounding witnesses and pending private operands retained by replay |
| `vhe_verify` | verifier | check a proof of a chain against instances, keys and anchors |

Verification returns a `VHEError`; committing and the session operations
panic on operands that do not fit. That the values of a block satisfy its
circuit is the caller's obligation: a proof from values that do not is
refused.

## Capture

`poulpy_vhe::capture` fills a `Trace` while the computation runs, on its
capturing backend `Capturing<BE>`, which runs the kernels of `BE` and reports
what selected ones wrote: the computation is not changed, and nothing it wrote
is computed again.

```rust
let mut trace = Trace::alloc(&module, &circuit, Rounding::Carry);
trace_run(&module, &mut trace, &rounds, |captured| computation(captured, &mut res, &a));
prover.vhe_session_derive(&module, &mut session, &trace, &read, &mut scratch);
```

`TraceTap` is the tap `trace_run` installs. It hands each normalization of a
product the columns of the trace, which the kernel of the arithmetic backend
writes, and keeps each seed. On a backend whose normalization asks for more
scratch under a carry than without one, it hands the carry over with an arena
of that size, which the trace keeps: a run takes the scratch of its operations
on every backend. The backend that renders the circuit supplies `rounds`,
which matches the normalizations of the run to the nodes of the circuit.

When a replay plan records shifted sums, use `Trace::alloc_for_replay` and
`replay_run`. Derivation uses each raw sum at its signed offset and also
feeds any pending private operand retained by the trace. Check
`session.block()` and `session.pending()` before feeding the remaining columns.

If the caller holds an internal column that no single derivation kernel writes, pass its
value index to `Trace::alloc_for_replay_with_manual`. Feed it before derivation. If a
kernel reads it, return its column from `read` as well. This works with shifted sums.
Use `Trace::alloc_for_block_with_manual` for chain-specific carry widths.

## Mixed-ring replay

**Replay and verifier setup.**
Allocate a mixed replay with `ChainReplayPlan::allocate` and refill with `replay_chain` on the same schedule.
For manual intermediates use `ChainReplayPlan::allocate_with_manual` with a slice of value indices per block.
The module must use the PRNG of every sampled operand. Replay checks all blocks before starting the computation.
Pass the traces in block order to `MixedChain::resolve_feeds` to borrow their columns or to `MixedChain::checkpoints`
to keep them in a `ChainCheckpoints` after dropping the traces. Drop the checkpoints before refilling those traces.

Supply verifier-generated encodings and internal uniform masks in order to `bind_encodings` and handle its error before verification.
