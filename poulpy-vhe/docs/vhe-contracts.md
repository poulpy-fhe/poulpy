# Verifiable encryption operation contracts

Public `api` traits follow the [layering contract](../../docs/guides/layering-contract.md) on the handles
`Prover<P>` and `Verifier<P>`. The contract blocks of `poulpy_vhe::api` define the operations.
Each proof system defines its own bytes and proves the same arithmetic for the statements it supports.

## Operation map

| API family | Handle | OEP contract |
|---|---|---|
| `ProverNew`, `VerifierNew` | each | `VHEHandleImpl` |
| `VHEAnchorVerify` | `Verifier<P>` | `VHEHandleImpl` |
| `ProofArenaAlloc` | `ProofArena<P>` | `VHEHandleImpl` |
| `VHEProverCircuitPrepare`, `VHEVerifierCircuitPrepare` | each | `VHECircuitPrepareImpl` |
| `VHESession` | `Prover<P>` | `VHESessionImpl` |
| `VHECommitSize` | `Prover<P>` | `VHECommitSizeImpl<BE>` |
| `VHECommit` | `Prover<P>` | `VHECommitImpl<BE, Rg>` |
| `VHESessionFeed`, `VHESessionDerive` | `Prover<P>` | `VHESessionFeedImpl<BE, Rg>` |
| `VHESessionReplay` | `Prover<P>` | `VHESessionFeedImpl<BE, Rg>` for both rings |
| `VHEProveChain` | `Prover<P>` | `VHEProveChainImpl<BE>` |
| `VHEVerify` | `Verifier<P>` | `VHEVerifyImpl<BE>` |
| `TransferInto<Opening<Dst>>` of `poulpy-hal` | none | `VHEOpeningTransferImpl<Dst>` |

`BE` is the arithmetic backend holding the values and `Rg` their ring. Commitment size queries
take a module and column layouts. Their traits omit `Rg` so callers can size the buffers before
they have a view of the columns. Commitment and anchor verification queries cover both rings and
every admissible law on the supplied nonempty list of layouts. Session and proof verification
queries take the prepared circuits of the chain in order. Choose commitment and session feeding independently for each
arithmetic backend and ring, and verification for each arithmetic backend. Derivation uses the selected feeds unless overridden.
Whole-chain replay requires both rings' feed implementations and uses each block's selected derivation and feeds.
Its scratch query takes the maximum of the selected derivation queries over all blocks.
The proof backend takes values through views where `BE` holds them. The two backends can run on different devices.

## Statements

A `Circuit` uses the value model of `poulpy_hal::api`. A value is one column of limbs read at its
`base2k`. A term multiplies one or two factors by an integer, a power of two and a monomial.
A factor reads a whole value, a window of its limbs or a coefficient as a constant polynomial.
All factors of a node share a radix width. A normalization may write its result at another radix.

Value, assertion and replay event degrees are powers of two from 1 through HAL's `MAX_RING_DEGREE`.
Each circuit value and each committed column has at least one limb and a radix width in `1..=62`.
Before a commitment or a session feed, the arithmetic module must cover every supplied column.
Verification requires coverage of the columns the verifier holds, including keys and masks.
A column carried only by a wire requires no verifier storage.
Each source degree `n` divides the node degree `N`. A factor applies its automorphism at degree
`n`, then enters the ring of degree `N` by `X -> X^(N/n)` before the term applies its monomial.
A factor may also select a rotation (`CircuitFactor::rotate_by`, standard ring only): with `Some((v, i))`, the
exponent of the term's monomial gains the signed coefficient `i` of `v`, an internal value of one limb that an
earlier node writes with `Value` at `k = base2k`. The rotation depends on that digit, not on the layouts alone.
A node writing a value uses its output degree. An assertion uses its largest source degree unless
`Circuit::with_assertion_degrees` specifies another compatible degree.

- `Value` and `Zero` round the sum of the terms at precision `k`. The former writes the canonical
  result. The latter asserts that every rounded coefficient is an integer.
- `Limbs` writes the exact sum limb by limb at the input radix, with `k = 0` and no rounding or
  carry. For a term with `shift = q * base2k + r` and `0 <= r < base2k`, output limb `j` receives
  source limb `j + q` for one factor or the sum of products of limbs `u, v` with
  `u + v + 1 = j + q` for two factors. Each contribution includes the term's coefficient,
  `2^r` and monomial. Limbs outside the selected windows contribute zero.
- `Digits` reads one factor at the output degree and radix. It writes digits of `k` bits as
  `vec_znx_gadget_decompose` lays them out, including when a digit spans a fraction of a limb.

The sum a node that rounds a product normalizes is its accumulator, of the layout `Circuit::accumulator` gives: limb `j`
weighs `2^(-base2k * (j + 1))` at the `base2k` of the values the node reads, and holds the terms that land on it,
unreduced. It is what the arithmetic backend holds in a `VecZnxBig` before it normalizes.

[`Circuit`](../src/layouts/circuit.rs) defines the carry, its ties and the weights of its quotient and
remainder. `Circuit::quotient` gives the standalone quotient layout and `Circuit::remainder` gives the
remainder layout when rounding drops bits. `CircuitChain::quotient(block, node)` gives the chain layout.
The chain propagates limb bounds across its wires and takes the maximum quotient width over all uses
of each circuit without changing the circuit or its encoding. Use `vec_znx_big_normalize` at the radix
of the output and precision `k` to obtain the carry. The offset is zero for a logical accumulator
and `Trace::sum_offset` for a raw sum.

| Value kind | Held by | Stated by a proof |
|---|---|---|
| `Public` | prover and, for exposed columns, verifier | its nodes and wires, and, unless a node writes it, a wire brings it or it is a column of a constant, limbs of magnitude at most `2^(base2k - 1)` |
| `Anchored` | prover; the verifier holds the anchor | its nodes, and that it is the column the anchor commits to, under the law the anchor states |
| `Private` | prover | its nodes, that it is canonical at its precision, and its bound |
| `Sampled` | prover, with its seed | its nodes, and its sampling: it is what its law draws from a seed, by the sampling laws of `poulpy-hal` |
| `Internal` | prover | its nodes |

Every value that is not internal is a column of one operand of the circuit, an object the computation handles
as one, such as the columns of a ciphertext. The role of an operand fixes the kind of its columns, and is how a
caller addresses them: `Circuit::column(role, index, col)` names the value a prover feeds and a verifier writes into
its `ChainBindings`.

| Operand role | Kind of its columns | Shared by the blocks of a chain |
|---|---|---|
| `Input`, an encrypted input | `Public` | no |
| `Plaintext`, a plaintext input | `Public`, or `Private` when the prover hides it | no |
| `Key`, an evaluation key | `Public`, or `Anchored` when the verifier holds an anchor to it | yes |
| `Constant`, a constant of the computation | `Public`, or `Anchored` | yes |
| `Output`, an encrypted output | `Public` | no |
| `Secret`, a secret key | `Anchored`, of one limb | yes |
| `Noise` | `Sampled` | no |

The columns of a key or of a constant are all public or all anchored. The anchored operands of a circuit are its
anchors, in the order of its operands: the `a`-th is anchor `a`. A circuit holds no data: a constant is an
operand, which the verifier holds or has an anchor to.

Nodes write internal values and columns of outputs only. A proof system addresses values
by index and consults the operand role during preparation. In particular, a public `Constant`
can contain an unnormalized integer polynomial, with coefficient magnitude up to `2^63`.
The circuit determines this exception and the chain determines which other public values
come from wires. Roles participate in the circuit digest.

## Chains

The statement of a proof is a `CircuitChain`: a graph of blocks, each one assignment of a circuit of the chain, as
the computation being proven produced it, given in an order in which a block comes after every block it reads. A
wire supplies a public column from an earlier block to a public column with no other producer.
An identity wire preserves the ring, layout and value. It names the original producer
or supplier, and its destination cannot start another wire. Keys and constants are shared separately.
A wire with another `ColumnMap` can change the ring and the degree. It preserves the radix width and truncates or
zero-extends the limb window. Its destination is a new value, which can start other wires. That value is the image of the
source over the integers, limb by limb, as the documentation of `ColumnMap` defines it. A source whose image a word
cannot hold satisfies no such wire, and the verifier returns `VHEError::Rejected`.
Wire order participates in the statement encoding, even for independent wires.

The verifier supplies a forwarded public input once, at its source block. The chain records that
source automatically, so declaring it with `CircuitChainBlock::external_inputs` gives the same
encoding. A computed output passed along a wire stays internal unless explicitly exposed with
`external_inputs`. Chain construction refuses a declared value no wire exports. The verifier never supplies the
destination of a wire.

Each block is of the ring of its circuit, and a chain can hold blocks of both rings. A shared operand and the coins that
derive from a secret key are of the ring of the blocks that read it. A session is fed the columns of the ring of its block
in progress and refuses the others.
`CircuitChain::resolve_feeds` and `CircuitChain::checkpoints` take one trace per block in chain order.
They check the ring, circuit and any recorded replay position before resolving a feed, including for repeated circuits.
Routed traces must form one complete set from the same allocation, as for `ChainReplayPlan::run`.
The chain must match the validated block descriptions, including wire maps and shared operand names.
An independently built chain with equal blocks and circuits is valid.
Verifier setup reports binding and declaration errors as `VHEError::Circuit`.
`ChainBindings::write` checks the endpoint, source and physical storage before copying.
`write_encodings` validates the schedule and destinations before invoking the encoder. A later
declaration can fail after earlier writes. Discard the bindings on error.
A declaration of an encoded constant, or of a plaintext the computation fixes, can name a column of an anchored constant.
The encoder declares it at its place, and nothing is written for it. A column takes one declaration.

The evaluation keys, the constants and the secret keys are the chain's. A block names those its circuit reads,
one per operand of that role and none twice (`CircuitChainBlock::with_keys`, `with_constants`, `with_secrets`): a block
has only the operands it uses, and two blocks read one key wherever it is among their operands. The blocks that name an
operand agree on its layouts and on whether it is anchored, and every operand of the chain is named. The anchors
of the chain are its anchored evaluation keys, then its anchored constants, then its secret keys, each in the
order of the chain: anchors and openings are passed in that order, and `CircuitChain::block_anchors` gives, per
anchor of a block's circuit, the anchor of the chain it is, and `CircuitChain::anchored_column` the anchor and the column
of a value. What a block names is part of
`CircuitChain::encoding`, by a digest of which a proof names its chain.

A block has coins or not (`CircuitCoins`, `CircuitChainBlock::with_coins`). One that has some names a secret key it
reads and a sequence number, both part of the encoding of the chain, and samples a value or has a mask: one
that samples no value reads the tag alone. Its randomness is
derived, by a derivation the proof system defines: a public tag from the columns of that secret key, the sequence
number, the chain, the place of the block, the anchors and the private values of the block, and a secret seed
from those columns and the tag. Sampled value `j` of the block is the draw of the `j`-th seed
`new_private_seed()` gives of one `module.source(seed)`, under the PRNG of the module. The masks of a circuit (`Circuit::masks`, each a `CircuitMask`) are
public values no node writes, none a column of an evaluation key or of a constant, that its computation draws
uniformly, in the order it draws them: mask `j` of a block with coins, of precision `k` on a value of radix width
`base2k`, is what the `j`-th `vec_znx_fill_uniform_source(base2k, k)` writes from one `module.public_mask_source(tag)`, under ChaCha8 for its seeds and its columns whatever the PRNGs of the module. A mask
of a block with coins is a value its verifier holds. No wire starts or ends at one.
A block with coins and no masks still has a tag. Its verifier needs no public mask source for that block. The masks of a block without
coins constrain nothing.

### Column routes

`CircuitChain::column_routes(block)` borrows the chain and yields one `ColumnRoute` per local value in
increasing index order. Iteration uses the chain's stored indices and allocates no buffers.
`CircuitChainBlock::incoming()` continues to list wires in statement order, which can differ from destination order.

| `ColumnSource` | How the block obtains the value |
|---|---|
| `Binding { block, value }` | The verifier supplies the column at this endpoint. A shared key or constant always names its first use. |
| `Anchor { anchor, col }` | The column belongs to this anchor in chain order, even when the circuit numbers its anchors differently. |
| `Wire { wire, map }` | The value is the exact image of an earlier column. The destination is absent from the bindings. |
| `Witness` | The prover supplies a private, sampled or internal value, or a computed output forwarded without exposure. |

`route.value` identifies the local column. `route.last_taken` gives the last block that reads it through
a wire, independently of its source. For example, an exposed output is a binding and can still have later
readers. A mapped image can supply another wire. Retain the source through all its uses in the last
reading block. Shared operand uses are separate from wire uses.

## Proving a completed capture

`VHEProveChainImpl<BE>` is optional and covers both rings. A backend can select
`impl_vhe_prove_chain_derived!(BE)` inside its implementation to compose its session and replay operations.
An independent implementation can read columns across blocks before processing the first block.
Both prove the same statement with the same public bindings and anchor order. For identical inputs and seeds,
the derived path gives the proof of the corresponding incremental session.

`CapturedChain::new` borrows the ordered traces. `CapturedChain::from_owned` takes them by value and borrows
checkpoints that match both the chain's block descriptions and each trace's saved columns. Both constructors
apply the trace checks of `CircuitChain::resolve_feeds`. The operand reader supplies the remaining values on
demand, including any anchored columns needed for derivation. It must supply a consistent view of one run.
Reading a mapped destination gives evidence for the map. The proof still has to establish the map.
`try_for_each_block` releases an owned trace after its visit. The saved columns remain available through
the checkpoints until their last owner drops them.

Size the scratch and arena with the two `vhe_prove_chain` queries. The derived path uses the scratch of replay
and the arena of the session. A custom backend sizes its entire schedule, including any work before the first
block and after the last. `vhe_prove_chain_preflight` returns `VHEError::SessionRequired` for chains with
coins before drawing randomness. Otherwise it checks session operands, including the secret input policy,
then arena and scratch capacity. A backend execution error returns `VHEError::Proving` without a proof.
The operation consumes owned traces even on failure. Use borrowed traces for a retry.

## Sessions

An incremental proof uses a `ProverSession`, opened on a chain, the prepared circuits of the chain, and the anchors and
openings of its anchored operands. Opening runs `assert_session_operands`, then `ProofArena::assert_capacity`, before
its first write. Both `assert_session_operands` and `ProverSession::from_data`, which builds every session, enforce
the [rule for secret inputs](#what-holds-across-proof-systems). Only the circuits selected by blocks contribute inputs.
On refusal the constructor wipes the incoming backend state and leaves the caller's arena untouched.
The session proves the blocks in order and waits only for
what the block in progress lacks: its values, those the nodes write included, less the ones a wire brings from a block before,
the anchored ones, and the columns of the public keys and constants the session already holds. An anchored value
is never fed: the opening the session was opened with carries its columns. One execution on the arithmetic backend
supplies the evidence for a block. The prover session evaluates no circuit. `vhe_session_feed` gives the session one value, column
`a_col` of a `VecZnx` of the arithmetic backend, in any order within the block, and `vhe_session_feed_sampled` a
sampled value with the seed it was drawn from. `vhe_session_coins` states the tag and the seed of a block with
coins once the session holds its private values, for the caller to draw the masks and the noise of the block
from, and the proof holds the tag (`Proof::tags`, one per block with coins, in order). `ProverBackend::ROUNDING` specifies
the witness for each node that rounds a product. For `Rounding::Sum`, `vhe_session_feed_accumulator` supplies the
accumulator as a logical column of a `VecZnxBig`. Alternatively, `vhe_session_feed_accumulator_at`
takes a raw column and a signed binary offset. For radix width `b`, write `offset = q*b + r` with
`0 <= r < b`. Logical limb `j` is raw limb `j + q` multiplied by `2^r`, with zeros outside the raw
column. For `Rounding::Carry`, `vhe_session_feed_carry` supplies the carry as a column of a `VecZnx` for the quotient
and, when the rounding drops bits, one for the remainder. For `Rounding::Values` the session waits for nothing more. When the block lacks nothing it is complete: the prover proves it, absorbing the proof
of the blocks before, and the session waits for the values of the next. It may absorb that proof while it waits.
`CircuitChain::live` names only the wire sources a later block still needs. A session must
also retain shared public keys and constants for later uses, and account for anchored values
from the openings. The [working memory rules](#working-memory) cover per-session copies of these columns.
`ProverSession::pending` names the values the session waits
for, and `ProverSession::pending_accumulators` and `ProverSession::pending_carries` the nodes whose accumulator or
carry it waits for. A column supplied through a window contributes only its visible coefficients and limbs,
in logical order. A refused feed leaves the block and its pending columns unchanged.
Before its first write each feed runs, in this order, `assert_module_degree` on every column it borrows,
`assert_column_storage` on each, the quotient of a carry before its remainder, then its `accept*`, which records the feed.
The column index is part of the storage check, so an index out of range gives the message of the storage check on every
proof system.
`vhe_session_finish` closes it once the last block is complete and writes the proof of the chain, which does not
depend on the order the values of a block arrived in.

The prover may run on another device than the arithmetic. Feeding moves a column there and returns once the move
is queued, without a host copy where the two backends have a direct path, and `vhe_session_finish` alone waits.
At opening use `session.drain_complete(|s| complete(s, s.block()))` for initial empty blocks.
After degree and storage checks, use `session.record_feed(|s| s.accept(value, a, col), record, complete)`
or the corresponding `accept*` method. Acceptance may advance the session. Both callbacks receive
the original block index explicitly. The helper records the feed, finalizes the completed block and
drains any consecutive empty blocks. Transfer and proof construction belong to the backend.
Safe callers can mutate session state or replace
the arena. A backend must independently establish storage validity before unsafe access.

## Traces

A run of the computation a circuit states leaves a `Trace` beside its operands: one seed per sampled value, in the
order of the values (`Circuit::sampled`), and of each node that rounds a product, in the order of the nodes
(`Circuit::products`), what the `Rounding` it was allocated with names (`Trace::alloc(module, circuit, kept)`).

A trace records whether the last run into it finished. `Trace::try_run`, `Trace::try_replay`, `Trace::try_run_plan`
and `ChainReplayPlan::try_run` accept a computation returning `Result<T, E>`. They check events as they occur.
On `Ok` they check the full schedule before returning the value. On `Err` they return the original error
without checking for missing events. Every started trace remains unfinished, even after the last scheduled event.
The caller's writes remain in place. The ordinary methods treat any normal return as success, including a returned `Result`.

Derivation refuses an unfinished trace before any write. The same rule applies after an unwind or a replay
refused once it started. A successful refill clears the refusal.

`ChainReplayPlan::is_complete` checks that every block in one allocation finished the same routed run
of the given chain and schedule. A new allocation or a separate refill of one block fails this check.

During planned replay, the trace retains the columns reported by `scalar_znx_fill_distribution` without their seeds.
`ColumnEvent::Secret(dist)` names an anchored secret column. All such events for one operand must have
the same distribution, admissible at the operand's degree. A `TernaryProb` fill reports `ColumnEvent::Ternary`
instead and supplies a private scalar bounded by one. These draws are distinct from `Sampled` noise.

| `kept` | Per node that rounds a product | Feeds a session that waits for |
|---|---|---|
| `Rounding::Sum` | its raw `VecZnxBig` column and signed offset | accumulators, carries or neither |
| `Rounding::Carry` | its quotient and, when its rounding drops bits, its remainder, and its output when that is an internal value | carries or neither |
| `Rounding::Values` | its output when that is an internal value | neither |

`vhe_session_derive` feeds the intermediate values and rounding witnesses of the block in
progress. What the trace keeps of a node is fed as it is. From a trace that keeps sums, the carry and the output of a node are
those `vec_znx_big_normalize` writes from its raw sum at `Trace::sum_offset`, with a witness for the carry.
Every remaining internal or sampled value that the session needs is computed on the arithmetic backend from a seed or from a
value before it, by the kernel that defines it. A value a kernel reads that the call does not derive and the trace
does not keep, an input of the block, is given through `read`. Derivation gathers a window of a
smaller-degree input before including it in the larger ring.
Overrides use `oep::assert_derive_operands`, which also refuses an unfinished trace, `oep::assert_derive_scratch` and
`oep::assert_derive_column`. Check each required external column once, retain that view and
finish validation before feeding anything. `Trace::saved` resolves exact copies and
`Trace::feed_source` names their sources. `Trace::quotient` exposes the effective carry layout
for each retention mode.

The [derivation contract](../src/api.rs) gives the numeric bounds for each HAL kernel.
The caller guarantees them for all digits read, including windows and columns arriving over wires.
An unsaved `Limbs` output always needs a manual feed, even for an identity copy.
A manual replay list must name every unsaved internal value with no derivation kernel.
It may also name unsaved internal results of narrow normalization or digit decomposition,
for example when a public constant uses the full signed word. This skips those kernels and their
workspace. Product outputs remain covered by their scheduled rounding. `Trace::alloc_for_replay_with_manual` and `Trace::alloc_for_block_with_manual`
take circuit value indices. `ChainReplayPlan::allocate_with_manual` takes one such list per block.
The ordinary allocators use empty lists. Feed manual values before derivation and supply them
through `read` when needed. Derivation checks pending manual values and the degrees the module
must serve before the first feed. It checks the chain's carry widths only while a carry is pending.
Derivation also feeds each pending private operand for which `Trace::saved` returns a column.
The caller feeds the remaining operands. Check `ProverSession::block` and `pending` after derivation,
which may have completed the block.

`poulpy_vhe::capture` observes HAL operations. A crate that owns higher families implements them for
`Capturing<B>` under its own `capture` feature: `poulpy-core`, `poulpy-ckks` and `poulpy-bin-fhe` run
the reference compositions of their operations on the wrapper, and the HAL calls of those report. No
other library crate implements its families for it. A generic computation runs on the wrapper when its
bounds require only HAL families and those.
[`TraceTap`](../src/capture.rs) supplies the requested sum or carry destinations to the kernel.
For a carry it also lends the trace's own scratch arena. The caller must still supply the
ordinary operation's scratch. A trace announces a witness only for the current tracked rounding.
Every base starts a normalization with the shared check of HAL (`check_big_normalize` or `check_idft_normalize`),
with or without a witness. Before the tap is asked, the call as its caller gives it goes through that check, so a call
the base refuses is refused as the base refuses it, before the tap is asked and before any write. When the tap takes a
carry, the call is then checked as the base checks it on the arena of the tap, then against the plain budget of the
caller, with the budget message of that check. In every other case the base decides and refuses with its own message.
A rounding refused after the request leaves the trace as before it. A sum destination must match the operand limb count for IDFT
and hold at least that many limbs for big normalization, as [`Tap::witness`](../src/capture/backend/mod.rs) specifies.

Under capture a shift accumulation runs the selected plain shift of `B` into an aligned temporary, reports that column
and accumulates it. `Capturing<B>` therefore accepts exactly the scratch budgets `B` accepts when the shift query of `B`
covers this composition, as it does on every backend of the workspace. A backend that fuses both accumulations must size
its query for the composition even if its fused kernels need less
([`HalVecZnxImpl`](../../poulpy-hal/src/oep/hal_impl.rs)).

`Trace::run` takes a caller-supplied schedule of product indices, or `None` for an untracked
rounding. The tracked indices follow the order of `Circuit::products`, each once, and so do the product roundings of a
replay plan. Assign slots with `Circuit::product_slots` before execution. Node order contributes
to the statement encoding, even for independent products. Parallel kernels and fused operations
must preserve the reporting order on the installing thread, including draws in sampling order.

`ReplayPlan::prepare` and `prepare_for_block` check the same rules as the raw allocators.
They return `ReplayPlanError` with a static diagnostic and, where applicable, the public event
and value indices. The checked plan binds the circuit, carry widths, retention mode and manual
values. `CheckedReplayPlan::allocate` shares the immutable schedule across independent traces.
`Trace::replay` uses the bound plan and checks the module, workspace, outstanding borrows and
live events on each run.

In every retention mode a tracked logical sum uses offset zero and already includes
each term's residual bit shift. A nonzero raw offset must align with every term at the input radix
and must preserve every contributing limb. For raw sums with signed offsets use
a checked plan or the raw pair `Trace::alloc_for_replay` and `Trace::run_plan`. Planned replay reserves buffers and checks
the current module's workspace before the numeric run. Each scheduled inverse transform must reach
the backend's minimum degree. A coefficient window may be narrower. An unplanned run can grow reusable
trace storage when it first sees a larger carry query or a new raw sum shape. Replacement
and final release erase the old storage.

Capture checks the module's generator against the sampled operands before resetting the trace.
Under a matching tap, typed sampling must use the module's configured generator for that role.
The logical schedule checks tracked product and sample degrees, and replay checks every event
degree. A fused producer reports a successful rounding through `Tap::column` with `ColumnEvent::Round`.
A trace tap also accepts `Tap::rounded` after `Tap::witness`, even when the request returned `None`.
Both paths check the output against the request and advance the schedule once. Reports run on the installing thread. Workers and unrelated tasks must not enter the
observed operation stream.
Both schedules check the degree, radix, precision and layout of each tracked rounding and sample,
and the distribution of each sample. Raw sums may have extra padding. For a retained linear
normalization on narrow or wide words at the input radix width `b`, a term with shift `s` starts at raw limb
`(offset - s) / b`. This index must be integral and its entire window must fit in the input.
Only a narrow one-word input can use another radix and must compensate for the change in weight.
A retained digit output requires a paired decomposition input covering the source window.
A temporary can include trailing zero limbs. A retained input must name the entire source column.
Local map boundaries must pair an identity or a same-ring degree inclusion without a retained column. The replay of a chain
checks routed pairs against the wires in global event order at allocation. Before resetting any
trace, replay checks that all blocks still belong to that allocation and match the schedule.
After an interrupted run, `CircuitChain::resolve_feeds` and `CircuitChain::checkpoints` refuse the traces until replay finishes.
A block can run alone under `Trace::run_plan` only if all its maps pair locally.
A retained product output remains available to later kernels even when the caller fed it earlier.
If replay retains an internal output by both product index and value index, `Trace::output`
and `Trace::saved` share one column. Drop checkpoints holding that column before using `Trace::output_mut`.
The default `vhe_session_derive_tmp_bytes` omits both the columns and the kernel workspace for values retained by the trace.
It still counts the workspace to derive any requested carries from sums.

Treat every trace as secret, including shared columns held by checkpoints. It has no `Debug` and does not serialize.
Dropping a trace erases its owned data. The last owner of a saved column erases it on drop.
`vhe_session_derive` leaves scratch unchanged if a precondition fails.
Once derivation starts, it erases the workspace on return or unwind, including in blocks that
read committed keys, committed constants or values carried by wires.

The verifier holds a `ChainBindings`: the public sources and exposed outputs of each block, and one copy of each public
evaluation key and constant. The bindings name their chain, which is the statement `vhe_verify` checks. `get` returns
`None` for a value the verifier does not hold, including the wired columns of a partly wired operand. `write` checks the
ring, layout, index and storage of a column before it copies it, and gives no access to the storage of the bindings.

A proof carries one claim per anchor of its chain, naming the anchor's digest. A chain with a secret key yields
a `Proof::Encryption`, and any other chain a `Proof::Circuit`. Both come from the same operations.

## Anchors

`vhe_commit` commits to a nonempty list of columns of an operand under an `AnchorLaw`, what the anchor states of each column. It
reads them from the columns of any number of vectors of the arithmetic backend, in order, and copies none there:
the ciphertexts of an evaluation key are read where they are. The opening it writes carries the columns in the
form the proof system proves from, and a session is opened with it.

| Law | Columns | Stated of each column |
|---|---|---|
| `Secret(dist)` | a secret key, of one limb | the support of the `Distribution`, and its Hamming weight when the law fixes one; `AnchorLaw` lists what each distribution states |
| `Canonical` | an evaluation key or a constant, of any layout | every limb is in `[-2^(base2k - 1), 2^(base2k - 1))` |

`vhe_anchor_verify` accepts an anchor only to columns of the layouts and of the law the verifier names. An anchor
states what its columns are, not whose: that an anchored evaluation key is the key of a given party is not
stated. Nor does a law state whether its columns are secret: an anchored constant is public material the
verifier is spared, or a secret its anchor identifies, such as the weights of a model.
`ProverBackend::ANCHOR_DISCLOSURE` states what the anchor makes public under either law. A hiding anchor
reveals only the law and layouts. A deterministic hash links independent commitments at the same layout
and lets the verifier test guesses. A transparent system may reveal the columns themselves.
Zero knowledge of a proof is relative to that public statement. A verifier checks an anchor once and then verifies any number of proofs against it: a proof never
carries an anchor, only its digest.

## Secret inputs

A proof states the constraint chosen for each secret input.

| Secret input | Kind | Stated |
|---|---|---|
| A declared or freshly drawn `Secret` operand | `Anchored` | its support and any fixed Hamming weight, by its anchor |
| A private ternary draw | `Private` | one limb per column with coefficients in `{-1, 0, 1}` |
| A noise | `Sampled` | its sampling, from a seed to its limbs |
| A hidden plaintext | `Private` | its precision and its bound |

For a newly drawn anchored operand the prover commits to the retained columns after capture and before session opening.
The verifier may receive this anchor alongside the proof and checks it against the expected law and layouts.
The law constrains the columns without certifying the choice of randomness.

If a block needs these inputs to derive coins, a preliminary run supplies the columns for commitment and any
private values to feed before `vhe_session_coins`. Repeat the secret draws from the same initial source state.
The run with the resulting coins supplies the outputs and trace for replay in that session.

All sampled values of a circuit share one PRNG, even in a block without coins.
A sampled column holds the centered binomial draw that `vec_znx_add_noise` adds to a zero column.
Let `live = ceil(k / base2k)` and `pad = live * base2k - k`. When HAL's
`Noise::binomial_in_last_limb` holds, limb `live - 1` contains the signed draw scaled by
`2^pad` and all other limbs are zero. With one live limb the circuit requires
`eta * 2^pad <= 2^61`. With more live limbs the HAL can instead represent the full draw
in balanced limbs, as defined by the [HAL sampling laws](../../poulpy-hal/src/api/mod.rs).
The draw may exceed the signed `k`-bit range. The encryption node normalizes the entire
sum of products, plaintext and noise once.

## Refusals

A verifier validates its own inputs and workspace before interpreting untrusted data.
The [`VHEVerifyImpl` safety contract](../src/oep.rs) defines the ordered checks for
`vhe_verify`. Pass the backend's chain digest to `oep::vhe_verify_preflight`. It checks verifier
inputs, both selected workspace queries, the header and the public masks. The backend must
verify the entire returned payload and refuse trailing bytes. Verification returns the first applicable
`VHEError` and never panics on proof contents. Its anchors are its own input, as at session opening: a list that is
not one anchor of its system per anchor of the chain, each to the layouts and of the law of the operand it stands for,
panics before the proof is read, whatever the proof. So does a module that cannot open the ChaCha8 mask source when a
block with coins has masks. `VHEHandleImpl` specifies the corresponding anchor checks. The law and layouts the verifier
expects are caller inputs.

Commitments and session operations check caller preconditions before their first write.
An inaccessible column fails the selected arithmetic backend's storage check.
That the values of a block satisfy its circuit, that an accumulator is the sum of its node and a carry the one of
its rounding, that a sampled value is the draw of its seed, that committed columns are of their law and that a session is opened with the opening of
each of its anchors are not checked: the resulting proof or anchor is one the verifier refuses.

## Working memory

Arithmetic temporaries use `scratch` sized by `<op>_tmp_bytes`. Proof temporaries use
`ProofArena<P>` sized by `<op>_arena_bytes`. The caller supplies both, with the arena
before scratch. Check the requested arena byte count independently of allocator padding
and check the scratch bytes actually available. Verification sizes both from the verifier's own inputs.
The session arena query includes every copy a session keeps: of opening data and of the shared keys and constants it
retains for later blocks. Only a transparent test system may allocate proof
temporaries and session copies on the heap outside the arena.

The handles move the `Opening`, `Arena` and `Session` states of a proof system by value, and a move leaves at the old
place a copy of the bytes a value holds inline, which no `Wipe` reaches. Such a state keeps its secret bytes behind an
owned allocation, on the heap, in an arena or on a device.

After writing, `vhe_commit` wipes its full queried scratch region and every secret copy in
the arena on return or unwind. `Opening::data_mut` wipes the old state before lending storage
for a new opening. A session borrows its arena from opening to closing and wipes its state
and arena on drop. Opening a session must protect any temporary copies before returning the
session, including on unwind. The arena also wipes its storage on final drop.

## Transfers

`TransferInto` of `poulpy-hal` moves an `Opening<P>` to another implementation of its proof system, into a
destination the caller allocated. If a system has host and device implementations, a transfer
between them must preserve the proofs the destination writes. Wire tag, rounding mode, zero knowledge and
anchor disclosure must all agree. Proofs and anchors are portable bytes. Prepared circuits
remain on their original backend.

## What holds across proof systems

Implementations sharing a `ProverBackend::WIRE_TAG` are implementations of one proof system: from the same
circuit, operands and prover randomness they write the same proof and the same anchor, and they agree on
`ProverBackend::ROUNDING`, `ProverBackend::ZERO_KNOWLEDGE` and `ProverBackend::ANCHOR_DISCLOSURE`. Across proof
systems only acceptance is contract: every proof system accepts its own proofs of true statements and refuses every proof
of a false one, a payload with bytes past those it reads, and an anchor whose digest is not the one it computes from the
other fields of the anchor.

A circuit with a secret input needs a proof system with zero knowledge, and so does one with an anchored key or
constant its owner keeps secret. `ProverBackend::ZERO_KNOWLEDGE`, which has no default, declares it, and a session
refuses a chain with a secret key, a private value or a sampled value on a system without it, unless the system is a
transparent one built for tests, which sets the hidden `TRANSPARENT_TEST_SYSTEM`. An anchored key or constant is not
refused: whether it is secret is known to its owner alone. The refusal does not read
`ProverBackend::ANCHOR_DISCLOSURE`: a zero-knowledge system whose anchors disclose their columns still proves a chain
with a secret input, so a caller checks the disclosure before committing to secret material.

## Tests

Enable `poulpy-vhe/test-utils` for the registration macros and fixtures.
`vhe_backend_test_suite!` registers one proof system, arithmetic backend and ring.
`vhe_backend_rings_test_suite!` registers the chains across both rings: every coefficient map on a wire, an image that
leaves the word, and coins in blocks of both rings.
Backends supporting both incremental and captured proving can also call `test_suite::rings::test_vhe_prove_chain`
to check parity for borrowed and consumed captures at the queried workspace sizes.
`vhe_backend_transfer_test_suite!` exercises opening transfers between implementations.
These suites use secret inputs and require a zero-knowledge system or a transparent test system. Their modules draw
under ChaCha8.
`vhe_capture_test_suite!` covers capture, the plain forwarders of `Capturing<B>`, replay, the default derivation and the
mask, carry and accumulator arithmetic on an arithmetic backend, without a proof backend, every module drawing under the
PRNG of the registration. Its derivation tests compare each column the default feeds with the one the statement gives,
on both rings. Its forwarding tests run each forwarder
against `B`, and `tools/capture_forwarding_check.py` checks that each passes its parameters to the item of `B` in order.
The shared fixtures compute witnesses with HAL operations and exercise each backend's own
workspace queries and refusals.
