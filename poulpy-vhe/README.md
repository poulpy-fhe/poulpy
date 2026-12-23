# poulpy-vhe

This crate defines the arithmetic statements and proof interfaces for
verifiable homomorphic encryption. A caller supplies the statement, an
arithmetic backend and a proof system. The arithmetic runs through
`poulpy-hal`. Capture records selected HAL operations for the prover.

## Start with a captured run

[Run the GLWE normalization example](../docs/guides/verifiable-encryption.md#run-a-capture)
from the workspace root. It prepares one schedule, captures two inputs into the same trace
and checks both saved columns against ordinary core dispatch. It needs no
proof backend. To prove a run, supply an implementation of `ProverBackend`.

See the [guide](../docs/guides/verifiable-encryption.md) for worked examples
and the [operation contracts](docs/vhe-contracts.md) for shared requirements.

## Layouts

- A [`Circuit`](src/layouts/circuit.rs) describes polynomial constraints.
  Its values can be public, anchored, private, sampled or internal. Each
  non-internal column belongs to an operand. The operand role determines
  how the column is supplied and affects the bounds for public constants.
- A [`CircuitChain`](src/layouts/chain.rs) is one proof statement across
  blocks of either ring and multiple degrees. Each block assigns a circuit.
  An identity wire aliases its original source. A wire that changes ring or
  degree produces a new value that can supply later wires.
  [`CircuitChain::column_routes`](docs/vhe-contracts.md#column-routes) gives the source
  and final wire reader of each value in a block without allocating.
  `CircuitChain::live` lists the wire sources needed after each block.
  It leaves out shared public keys and constants, which the session
  retains through their last reader. `vhe_session_arena_bytes` accounts
  for both.
- `Prover<P>` and `Verifier<P>` are handles for a proof system
  `P: ProverBackend`. Prepare each circuit once for each side with
  `vhe_prover_circuit_prepare` and `vhe_verifier_circuit_prepare`, which
  return a `ProverCircuitPrepared` and a `VerifierCircuitPrepared`.
- `ProofArena<P>` holds the proof system's working memory on the host or
  device. The caller allocates it using the operation's `_arena_bytes`
  query and supplies arithmetic scratch using its `_tmp_bytes` query.
- `ProverSession<P>` holds a proof in progress. Feed it the values of one
  block at a time, together with the rounding witnesses requested by
  `P::ROUNDING`.
- A [`Trace`](src/layouts/trace.rs) keeps sampled seeds, selected columns
  and product witnesses. A `Sum` trace supports every rounding mode. A
  `Carry` trace supports `Carry` and `Values`. A `Values` trace supports
  `Values`. The latter two keep internal product outputs.
- `ChainBindings` holds the public values the verifier supplies for a
  chain. Forwarded inputs appear at their source. A computed output passed
  to another block stays internal unless listed in `external_inputs`.
  Public evaluation keys and constants are held once, whatever the number
  of blocks that read them.
- An [`Anchor`](src/layouts/anchor.rs) commits to an operand under an
  `AnchorLaw`. Its owner keeps the `Opening<P>`, including the columns,
  and supplies it when opening the session. Check the backend's
  `ANCHOR_DISCLOSURE` before committing to private material.
- `ProverBackend::ZERO_KNOWLEDGE` declares whether proofs hide the
  witness. If they do not, a session refuses a chain with a secret input,
  except on a transparent test system.
- A `Proof` contains one claim per anchor. A chain with a secret key
  produces `Proof::Encryption`. Other chains produce `Proof::Circuit`.

Proofs and anchors serialize. Circuits and chains provide canonical
encodings for computing digests. Openings, sessions and traces stay local.

## Proving

Use a module that covers the degrees of the columns being committed or fed.
Verification checks the degrees of all the columns the verifier holds.

The following sketch shows a session for `ct1 = C0(ct0, evk)` followed by
`ct2 = C1(ct1, evk)`. Both blocks share a public evaluation key.

```rust
let mut arena = ProofArena::<P>::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
let mut session = prover.vhe_session_open(&circuits, &chain, &[], &[], &mut source_xr, &mut arena);

// Feed the input, key, internal values, requested witnesses and output of C0.
let c0 = chain.circuit(0);
prover.vhe_session_feed(&module, &mut session, c0.column(CircuitOperandRole::Input, 0, 0), &ct0, 0);
// ...
session.pending(); // the values C0 still waits for

// Once C0 is complete, the wire supplies ct1 and the session retains evk.
// Feed C1's internal values and requested witnesses as well as its output.
let c1 = chain.circuit(1);
prover.vhe_session_feed(&module, &mut session, c1.column(CircuitOperandRole::Output, 0, 0), &ct2, 0);
// ... complete any remaining feeds ...

prover.vhe_session_finish(&mut proof, session);
```

A session proves blocks in order from the values supplied by the caller.
Each feed queues the transfer and returns. Only `vhe_session_finish` waits
for the proof. The verifier writes the values it holds into one `ChainBindings`.
For the chain above these are `ct0`, `evk` and `ct2`. The proof connects
the two uses of `ct1`.

## Operations

The [API traits](src/api.rs) dispatch through delegates to the
[proof backend families](src/oep.rs).

| Task | API traits |
|---|---|
| Create handles and allocate workspaces | `ProverNew`, `VerifierNew`, `ProofArenaAlloc` |
| Prepare circuits | `VHEProverCircuitPrepare`, `VHEVerifierCircuitPrepare` |
| Size and commit an operand | `VHECommitSize`, `VHECommit` |
| Size and verify an anchor | `VHEAnchorVerify` |
| Size, open, derive coins and finish a session | `VHESession` |
| Feed values, seeds, accumulators and carries | `VHESessionFeed` |
| Size and derive values from a trace | `VHESessionDerive` |
| Size and feed a whole chain from the traces of one replay | `VHESessionReplay` |
| Size and prove a complete capture in one call | `VHEProveChain` |
| Size and verify a proof | `VHEVerify` |

Commitment and anchor verification queries cover both rings and every
admissible law for the supplied layouts. Verify the expected law with
`verifier.vhe_anchor_verify(law, &anchor, layouts, &mut arena)`.
Backend authors implement `VHECommitImpl` and `VHESessionFeedImpl`
independently per arithmetic backend and ring, and `VHEVerifyImpl` per
arithmetic backend. Derivation defaults to the selected feeds.
Whole-chain replay uses both rings' derivation and feed implementations,
even if every block has the same ring. To use one ring's implementation
alone, call `vhe_session_derive` and feed the remaining values per block. Use
`ProverSession::record_feed` for block completion and
[`oep::vhe_verify_preflight`](src/oep.rs) for the ordered checks before
verifying the payload. Proof and anchor verification return typed errors.
Invalid commitment or session arguments panic.

## Capture

Use [`Capturing<BE>`](src/capture.rs) for a computation expressed in
HAL calls. This crate implements the HAL families for the wrapper. The
core and scheme crates implement theirs under their `capture` feature.
The caller supplies the circuit and schedule. Keep the reporting calls on the thread that
installed the tap, away from work-stealing pools.

For a generated `ReplayPlan`, check the schedule before allocating backend
storage. Pass an empty slice when all intermediate values can be captured
or derived.

```rust
let checked = plan.prepare(&circuit, Rounding::Carry, &[])?;
let mut trace = checked.allocate(&module);
trace.replay(&module, |captured| computation(captured, &mut res, &a));
```

For chain-specific carry widths, select the block's ring explicitly, as in
`plan.prepare_for_block::<Standard>(&chain, block, kept, manual)?`.
A `ReplayPlanError` gives a static message and optional event and
value indices. Each `allocate` gives independent storage. A refill checks
the current module and live events against the bound plan.

For a computation that only needs a logical product schedule, use `Trace::run`.

```rust
let mut trace = Trace::alloc(&module, &circuit, Rounding::Carry);
trace.run(&module, &rounds, |captured| computation(captured, &mut res, &a));
prover.vhe_session_derive(&module, &mut session, &trace, &read, &mut scratch);
```

`Trace::run` installs `TraceTap` and takes one `rounds` entry for every
wide normalization. Use `Some(i)` for product index `i` and `None` to skip
the normalization. Assign product slots before executing the statement.
`Circuit::product_slots` gives the `slot` for capture, `node` for session
queries and optional `output` for saved columns. Even independent
roundings report in statement order. Swapping distinct nodes changes the
encoding. This schedule uses logical sums at offset zero. The caller supplies ordinary operation scratch. For `Rounding::Carry`, the tap
supplies the carry columns and the backend's carrying normalization arena.

For computations returning `Result`, use `Trace::try_run`, `Trace::try_replay`
or `Trace::try_run_plan`. They return the computation's error unchanged.
After an error or unwind, `vhe_session_derive` refuses the trace until a
successful refill.

Shifted sums require a replay plan. The lower-level `Trace::alloc_for_replay`
and `Trace::run_plan` also accept a raw schedule and panic on mismatches. Derivation uses each raw sum at its signed offset and also
feeds any pending private operand retained by the trace. Planned allocation
reserves the largest requested carry arena for the module. Without a plan
the trace may grow its workspace as raw shapes become known. Check
`session.needs_value(block, value)` before feeding each remaining column.

For an unsaved internal column without a derivation kernel, pass its value index to
`Trace::alloc_for_replay_with_manual`. You can also mark a narrow normalization or digit
output manual if its source can exceed the [kernel input bounds](src/api.rs). Feed it before derivation. If a
kernel reads it, return its column from `read` as well. This works with shifted sums.
Use `Trace::alloc_for_block_with_manual` for chain-specific carry widths.

## Chain replay

The blocks of a `CircuitChain` can be of both rings and of several
degrees. A wire between them can apply a coefficient map, added with
`CircuitChainBlock::mapped`.

Allocate the traces of a chain with `ChainReplayPlan::allocate` and fill
them with `ChainReplayPlan::run` or [`try_run`](../docs/guides/verifiable-encryption.md#replay-a-whole-chain)
for a computation returning `Result`. The module must use the PRNG of every
sampled operand. Replay checks all blocks before starting the computation.

For a completed run, [`vhe_prove_chain`](../docs/guides/verifiable-encryption.md#prove-a-captured-chain)
produces one proof from a `CapturedChain`. Use `CapturedChain::new` to borrow
traces for reuse or `CapturedChain::from_owned` with checkpoints to let the
backend release traces block by block. The reader supplies operands the
traces lack, including any anchored columns needed for derivation.
Backends can opt into session-based replay or read across blocks before
proving the first one.

Use `vhe_session_replay` to feed an open session. A chain with coins
requires a session to supply them to the computation. For manual intermediates use
`ChainReplayPlan::allocate_with_manual` with a slice of value indices per
block.

To feed the blocks yourself, pass the traces in block order to
`CircuitChain::resolve_feeds` to borrow their columns or to
`CircuitChain::checkpoints` to keep them in a
`ChainCheckpoints` after dropping the traces. Both methods refuse an interrupted
run until replay finishes successfully. Drop the checkpoints before refilling those traces.

Supply verifier-generated encodings and internal uniform masks in order
to `ChainBindings::write_encodings`. Verifier setup can return `VHEError::Circuit` when
the supplied declarations or columns disagree with the statement.
`ChainBindings::write` leaves its destination unchanged on mismatch.
Discard the bindings after a failed `write_encodings` call because earlier
declarations may already have been written. The encoder also declares the
constants the chain has an anchor to, which are not written.

## Testing

Enable `poulpy-vhe/test-utils` to export `test_suite` and its registration
macros. The arithmetic backends' `enable-capture-tests` selects it.
Arithmetic backends register capture and replay with `vhe_capture_test_suite!`.
The [getting started guide](../docs/guides/getting-started.md#building-testing-and-benchmarking) lists the test commands.
Proof backends register their own suites with `vhe_backend_test_suite!`,
`vhe_backend_rings_test_suite!` for chains across both rings and
`vhe_backend_transfer_test_suite!` for opening transfers.
