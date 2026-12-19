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
| `VHEProverCircuitPrepare`, `VHEVerifierCircuitPrepare` | each | `VHECircuitPrepareImpl<Rg>` |
| `VHESession` | `Prover<P>` | `VHESessionImpl<Rg>` |
| `VHECommitSize` | `Prover<P>` | `VHECommitSizeImpl<BE>` |
| `VHECommit`, `VHESessionFeed`, `VHESessionDerive` | `Prover<P>` | `VHEProofImpl<BE, Rg>` |
| `VHEVerify` | `Verifier<P>` | `VHEProofImpl<BE, Rg>` |
| `TransferInto<Opening<Dst>>` of `poulpy-hal` | none | `VHEOpeningTransferImpl<Dst>` |

`BE` is the arithmetic backend holding the values and `Rg` their ring. Commitment size queries
take a module and column layouts. Their traits omit `Rg` so callers can size the buffers before
they have a view of the columns. A proof backend implements
`VHEProofImpl` for every arithmetic backend it serves, generically where it can. Both are on the host or on a
device, and need not be the same one: a proof backend takes values where `BE` holds them, through backend views,
and only proofs and anchors are host bytes.

## Statements

A `Circuit` uses the value model of `poulpy_hal::api`. A value is one column of limbs read at its
`base2k`. A term multiplies one or two factors by an integer, a power of two and a monomial.
A factor reads a whole value, a window of its limbs or a coefficient as a constant polynomial.
All factors of a node share a radix width. A normalization may write its result at another radix.

Value, assertion and replay event degrees are powers of two from 1 through HAL's `MAX_RING_DEGREE`.
Each circuit value and each committed column has at least one limb and a radix width in `1..=62`.
Before a commitment or a session feed, the arithmetic module must cover every supplied column.
Verification requires coverage of the columns held in the instances and public keys, including masks.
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

The sum a node with a product normalizes is its accumulator, of the layout `Circuit::accumulator` gives: limb `j`
weighs `2^(-base2k * (j + 1))` at the `base2k` of the values the node reads, and holds the terms that land on it,
unreduced. It is what the arithmetic backend holds in a `VecZnxBig` before it normalizes.

The carry of such a node is what its rounding leaves beside its output: with `sum` the value of the accumulator
and `out` that of the output, zero for a node that states an integer, `sum = out + quotient + error`, where
`quotient = rnd(sum, k) - out` is an integer and `error = sum - rnd(sum, k)` is at most `2^-(k + 1)` in magnitude,
a tie going to the even side. The quotient is the `m` limbs above the output of
`canon(sum * 2^(-b * m), b, b * m + k, m + live(k, b))`, at the radix width `b` of the output and the layout
`CircuitChain::quotient(block, node)` gives. The remainder is the error on the limbs of the sum from the one that holds the
precision down: with `size` the limbs of the accumulator, `l = ceil(k / base2k)` and `R = size - l + 1`, it is
`canon(error * 2^(base2k * (l - 1)), base2k, base2k * R, R)`, at the radix width of the sum and the layout
`Circuit::remainder` gives, when the rounding drops a bit. It tells the two ends of a tie apart. `Circuit::quotient` gives the standalone layout.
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
caller addresses them: `Circuit::column(role, index, col)` names the value a prover feeds, and a verifier's
`Instance` and `VerifierKeys` have one accessor per role. Their `operand_layout(role, index)` returns the common
degree, radix width and limb count of the operand's columns.

| Operand role | Verifier's accessor | Kind of its columns | Shared by the blocks of a chain |
|---|---|---|---|
| `Input`, an encrypted input | `input`, on an instance | `Public` | no |
| `Plaintext`, a plaintext input | `plaintext`, on an instance | `Public`, or `Private` when the prover hides it | no |
| `Key`, an evaluation key | `key`, on the keys | `Public`, or `Anchored` when the verifier holds an anchor to it | yes |
| `Constant`, a constant of the computation | `constant`, on the keys | `Public`, or `Anchored` | yes |
| `Output`, an encrypted output | `output`, on an instance | `Public` | no |
| `Secret`, a secret key | none | `Anchored`, of one limb | yes |
| `Noise` | none | `Sampled` | no |

The columns of a key or of a constant are all public or all anchored. The anchored operands of a circuit are its
anchors, in the order of its operands: the `a`-th is anchor `a`. A circuit holds no data: a constant is an
operand, which the verifier holds or has an anchor to.

Nodes write internal values and columns of outputs only. A proof system reads kinds and never roles, and
addresses values by index. Roles are part of a circuit's encoding, so of its digest.

## Chains

The statement of a proof is a `CircuitChain`: a graph of blocks, each one assignment of a circuit of the chain, as
the computation being proven produced it, given in an order in which a block comes after every block it reads. A
wire supplies a public column from an earlier block to a public column with no other producer.
Every wire names the block that produced or first supplied the value. An identity destination aliases
its source and cannot start another wire. A coefficient map produces a new value that can start a wire.
Keys and constants are shared separately. Identity wires preserve the layout. Mapped wires preserve
the radix, adjust the limb count and apply the coefficient map between compatible rings and degrees.

The verifier supplies a forwarded public input once, at its source block. The chain records that
source automatically, so declaring it with `CircuitChainBlock::external_inputs` gives the same
encoding. A computed output passed along a wire stays internal unless explicitly exposed with
`external_inputs`, which refuses a value no wire exports. The verifier never supplies the destination of a wire.

The generic proof operations take `CircuitChain`. The experimental `MixedChain` supports replay
and verifier bindings across rings. Construction rejects blocks with coins.
`MixedChain::resolve_feeds` and `MixedChain::checkpoints` take one trace per block in chain order.
They check the ring, circuit and any recorded replay position before resolving a feed, including for repeated circuits.
Routed traces must form one complete set from the same allocation, as for `replay_chain`.
The chain must match the validated block descriptions, including wire maps and shared operand names.
An independently built chain with equal blocks and circuits is valid.
`ChainBindings::write` returns `VHEError::Circuit` before copying if a source column exceeds its backing storage or the module cannot serve its degree.
`bind_encodings` checks the schedule and each declaration's destination and degree before calling the encoder.
It reuses one cursor per block and one marker per distinct binding, including across failed calls.

The evaluation keys, the constants and the secret keys are the chain's. A block names those its circuit reads,
one per operand of that role and none twice (`CircuitChainBlock::keys`, `constants`, `secrets`): a block has only
the operands it uses, and two blocks read one key wherever it is among their operands. The blocks that name an
operand agree on its layouts and on whether it is anchored, and every operand of the chain is named. The anchors
of the chain are its anchored evaluation keys, then its anchored constants, then its secret keys, each in the
order of the chain: anchors and openings are passed in that order, and `CircuitChain::block_anchors` gives, per
anchor of a block's circuit, the anchor of the chain it is. What a block names is part of
`CircuitChain::encoding`, by a digest of which a proof names its chain.

A block has coins or not (`CircuitCoins`, `CircuitChainBlock::coins`). One that has some names a secret key it
reads and a sequence number, both part of the encoding of the chain, and samples a value or has a mask: one
that samples no value reads the tag alone. Its randomness is
derived, by a derivation the proof system defines: a public tag from the columns of that secret key, the sequence
number, the chain, the place of the block, the anchors and the private values of the block, and a secret seed
from those columns and the tag. Sampled value `j` of the block is the draw of the `j`-th seed
`new_private_seed()` gives of one `module.source(seed)`, under the PRNG of the module. The masks of a circuit (`Circuit::masks`, each a `CircuitMask`) are
public values no node writes, none a column of an evaluation key or of a constant, that its computation draws
uniformly, in the order it draws them: mask `j` of a block with coins, of precision `k` on a value of radix width
`base2k`, is what the `j`-th `vec_znx_fill_uniform_source(base2k, k)` writes from one `module.public_mask_source(tag)`, under ChaCha8 for its seeds and its columns whatever the PRNGs of the module. A mask
of a block with coins is a value its verifier holds: no wire starts or ends at one. The masks of a block without
coins constrain nothing.

## Sessions

A proof is made by a `ProverSession`, opened on a chain, the prepared circuits of the chain, and the anchors and
openings of its anchored operands. The session proves the blocks in order and waits only for what the block in
progress lacks: its values, those the nodes write included, less the ones a wire brings from a block before,
the anchored ones, and the columns of the public keys and constants the session already holds. An anchored value
is never fed: the opening the session was opened with carries its columns. The computation runs once, on the
arithmetic backend, and a proof system evaluates no circuit. `vhe_session_feed` gives the session one value, column
`a_col` of a `VecZnx` of the arithmetic backend, in any order within the block, and `vhe_session_feed_sampled` a
sampled value with the seed it was drawn from. `vhe_session_coins` states the tag and the seed of a block with
coins once the session holds its private values, for the caller to draw the masks and the noise of the block
from, and the proof holds the tag (`Proof::tags`, one per block with coins, in order). `ProverBackend::ROUNDING` says what a session also waits for of each
node of the block that has a product: for `Rounding::Sum` its accumulator, which `vhe_session_feed_accumulator`
gives it as a logical column of a `VecZnxBig`. Alternatively, `vhe_session_feed_accumulator_at`
takes a raw column and a signed binary offset. For radix width `b`, write `offset = q*b + r` with
`0 <= r < b`. Logical limb `j` is raw limb `j + q` multiplied by `2^r`, with zeros outside the raw
column. For `Rounding::Carry` its carry, which `vhe_session_feed_carry` gives it as
a column of a `VecZnx` for the quotient and, when the rounding drops bits, one for the remainder; for
`Rounding::Values` nothing. When the block lacks nothing it is complete: the prover proves it, absorbing the proof
of the blocks before, and the session waits for the values of the next. It may absorb that proof while it waits.
The proof of the blocks up to one carries to the next the values a later block still takes, which
`CircuitChain::live` names: a session keeps a value until the last block that takes it is complete, and the proof
of a chain is one proof whatever its wires. `ProverSession::pending` names the values the session waits
for, and `ProverSession::pending_accumulators` and `ProverSession::pending_carries` the nodes whose accumulator or
carry it waits for. A column supplied through a window contributes only its visible coefficients and limbs,
in logical order. A refused feed leaves the block and its pending columns unchanged.
Check the backing storage with `assert_column_storage` before recording a borrowed view in the session.
`vhe_session_finish` closes it once the last block is complete and writes the proof of the chain, which does not
depend on the order the values of a block arrived in.

The prover may run on another device than the arithmetic. Feeding moves a column there and returns once the move
is queued, without a host copy where the two backends have a direct path, and `vhe_session_finish` alone waits.
`ProverSession::accept`, `accept_sampled`, `accept_accumulator`, `accept_padded_accumulator`, `accept_carry` and `assert_complete` hold the
bookkeeping and the refusals every proof system shares.

## Traces

A run of the computation a circuit states leaves a `Trace` beside its operands: one seed per sampled value, in the
order of the values (`Circuit::sampled`), and of each node with a product, in the order of the nodes
(`Circuit::products`), what the `Rounding` it was allocated with names (`Trace::alloc(module, circuit, kept)`).

| `kept` | Per node with a product | Feeds a session that waits for |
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
The trace prepares the derivation steps and the indices of their sources at allocation.
The default derivation checks each required external column once before feeding anything.
Only the borrowed views use a reusable host table. Numeric temporaries stay in caller scratch.
Overlapping calls on one trace keep a table for each simultaneous use. The session reuses
its bookkeeping across block transitions.

A manual replay list names exactly the internal values that have neither a retention event
nor a derivation kernel. `Trace::alloc_for_replay_with_manual` and `Trace::alloc_for_block_with_manual`
take circuit value indices. `ChainReplayPlan::allocate_with_manual` takes one such list per block.
The ordinary allocators use empty lists. Feed manual values before derivation and supply them
through `read` when needed. Derivation checks pending manual values and the degrees the module
must serve before the first feed. It checks the chain's carry widths only while a carry is pending.
Derivation also feeds each pending private operand for which `Trace::saved` returns a column.
The caller feeds the remaining operands. Check `ProverSession::block` and `pending` after derivation,
which may have completed the block.

`poulpy_vhe::capture` fills a trace while the computation runs. `TraceTap` is a tap of the capturing backend of
`poulpy-hal`: of each normalization of a sum on wide words of the run, it hands the kernel of the arithmetic
backend the columns of the trace to write the sum or the carry into, copies the output the trace keeps, and keeps
the seed of each sampling. Where the normalization of the backend asks for more scratch under a carry than
without one, the tap takes the sum instead and derives the carry from it once the normalization returned, on buffers the
trace keeps from one run to the next: a run takes the scratch of its operations on every backend. `trace_run(module, trace, rounds, run)` installs it for `run`. The schedule `rounds`
gives, per such normalization of the run, in order, the place of the node that states it among the nodes with a
product, or `None`: the backend that renders the circuit of a computation gives it with the circuit. A run that
does not take the steps of the schedule is refused. The legacy `trace_run` schedule requires offset zero for sums.
Use `Trace::alloc_for_replay` and `replay_run` to capture raw sums with signed offsets.
Before resetting any trace or entering the run, capture checks the module's PRNG against
the sampled operands and checks that the module covers every scheduled event degree.
Legacy capture checks the degrees of the tracked products and samples.
Both schedules check the degree, radix, precision and layout of each tracked rounding and sample,
and the distribution of each sample. Raw sums may have extra padding. For a retained linear
normalization on narrow or wide words at the input radix width `b`, a term with shift `s` starts at raw limb
`(offset - s) / b`. This index must be integral and its entire window must fit in the input.
Only a narrow one-word input can use another radix and must compensate for the change in weight.
A retained digit output requires a paired decomposition input covering the source window.
A temporary can include trailing zero limbs. A retained input must name the entire source column.
Local map boundaries must form a same-ring degree inclusion without a retained column. Mixed replay
checks routed pairs against the wires in global event order at allocation. Before resetting any
trace, replay checks that all blocks still belong to that allocation and match the schedule.
A block can run alone under `replay_run` only if all its maps pair locally.
A retained product output remains available to later kernels even when the caller fed it earlier.
If replay retains an internal output by both product index and value index, `Trace::output`
and `Trace::saved` share one column. Drop checkpoints holding that column before using `Trace::output_mut`.
`vhe_session_derive_tmp_bytes` omits both the columns and the kernel workspace for values retained by the trace.
It still counts the workspace to derive any requested carries from sums.

A trace of a circuit with a secret input is a secret, all of it. It has no `Debug`, does not serialize and is
erased when it is dropped. `vhe_session_derive` leaves scratch unchanged if a precondition fails.
Once derivation starts, it erases the workspace on return or unwind, including in blocks that
read committed keys, committed constants or values carried by wires.

The verifier gets an `Instance` per block for its public sources and exposed outputs, plus
`VerifierKeys` for the public evaluation keys and constants. For a partly wired operand,
`operand_columns` yields one entry per original column in order, with `None` for absent columns.
Use `column` or `column_mut` to address an individual column by role, operand index and original column number.
`holds` requires all columns. `Instance` and `VerifierKeys` are distinct types. Before reading a proof, the verifier checks the operand roles, column ranges, layouts and
presence of each column against the chain. The chain records shared columns once per circuit
and the wire endpoints omitted from each block. Validation iterates over these layouts without
allocating temporary vectors and checks the current buffers even if the caller replaced them.

A proof carries one claim per anchor of its chain, naming the anchor's digest. A chain with a secret key yields
a `Proof::Encryption`, and any other chain a `Proof::Circuit`. Both come from the same operations.

## Anchors

`vhe_commit` commits to the columns of an operand under an `AnchorLaw`, what the anchor states of each column. It
reads them from the columns of any number of vectors of the arithmetic backend, in order, and copies none there:
the ciphertexts of an evaluation key are read where they are. The opening it writes carries the columns in the
form the proof system proves from, and a session is opened with it.

| Law | Columns | Stated of each column |
|---|---|---|
| `Secret(dist)` | a secret key, of one limb | the support of the `Distribution`, and its Hamming weight when the law fixes one; `Anchor` lists what each distribution states |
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

A proof states of a secret input what the computation did to get it.

| Secret input | Kind | Stated |
|---|---|---|
| A secret key | `Anchored` | its distribution and its Hamming weight, by its anchor |
| A noise | `Sampled` | its sampling, from a seed to its limbs |
| A hidden plaintext | `Private` | its precision and its bound |

All sampled values of a circuit share one PRNG, even in a block without coins.
A sampled column holds the centered binomial draw that `vec_znx_add_noise` adds to a zero column.
With `live = ceil(k / base2k)` and `pad = live * base2k - k`, limb `live - 1` holds the signed draw
multiplied by `2^pad` and all other limbs are zero. The draw may exceed the signed `k`-bit range.
The encryption node normalizes the entire sum of products, plaintext and noise once.

When a draw spans several limbs, the HAL reserves room for a balanced digit in the destination.
If the scaled support plus this allowance exceeds the word capacity, the HAL represents the full draw
in balanced limbs. With only one live limb the circuit requires `eta * 2^pad < 2^63` so every draw fits.
See [the HAL sampling laws](../../poulpy-hal/src/api/mod.rs) for the exact placement rule.

## Refusals

Verifying operations never panic on the content of a proof. `vhe_verify` returns, in this order:

| Error | Refused because |
|---|---|
| `System` | the proof or an anchor is of another proof system |
| `Kind` | the proof is not of the kind of the circuit |
| `Circuit` | the proof names another chain |
| `Anchor` | the anchors are not the chain's, or not the ones the claims name |
| `Malformed` | the tags are not one per block with coins |
| `Rejected` | a mask of a block with coins is not the draw of its tag |
| `Malformed` or `Rejected` | the payload: bytes the proof system cannot read, or bytes that do not prove the statement |

The first five come from `oep::proof_header_check` and the sixth from `oep::vhe_verify_masks`, which every implementation
runs in this order before it reads a payload, after `oep::assert_verify_scratch` has checked its scratch. A proof system may check what it has read of the payload before it reads
the rest: a payload refused for both reasons returns the one the proof system meets first.
`vhe_anchor_verify` returns `System`, then `Anchor` for an anchor of another law or of other layouts than the
verifier names, both from `anchor_header_check`, then `Malformed` or `Rejected` as the proof system reads the payload. It panics on a law no anchor
to these layouts states, through `assert_anchor_law`: what the verifier expects is its own input.
Committing and the session operations panic, through `assert_commit_operands`, `assert_session_operands`,
`ProverSession::accept`, `accept_sampled`, `accept_accumulator`, `accept_padded_accumulator`, `accept_carry`, `assert_coins` and
`assert_complete`, before their first write. Proof backends check `assert_module_degree` for direct
commitments and feeds, and `assert_verifier_degrees` for verifier inputs.
That the values of a block satisfy its circuit, that an accumulator is the sum of its node and a carry the one of
its rounding, that a sampled value is the draw of its seed, that committed columns are of their law and that a session is opened with the opening of
each of its anchors are not checked: the resulting proof or anchor is one the verifier refuses.

## Working memory

An operation takes its temporaries from two memories the caller owns. Those of the arithmetic come from `scratch`,
sized by `<op>_tmp_bytes`. Those of the proof system come from a `ProofArena<P>`, on the host or on the device the
proof backend runs on, sized by `<op>_arena_bytes`. Each operation checks the byte count an arena was allocated
with even when the backend rounds the allocation up to whole words; a scratch is checked by what it holds. A session borrows its arena from its opening to its closing,
and a prover that absorbs the proof of a block into the next works in memory that does not grow with the chain. An operation takes `arena` before
`scratch` and panics when either does not suffice, `vhe_commit` erases what it wrote of the columns into the arena
before it returns, and a session's state is erased when it is dropped. What a verifying operation needs is sized
by the verifier's own input, never by a proof or an anchor.

## Transfers

`TransferInto` of `poulpy-hal` moves an `Opening<P>` to another implementation of its proof system, into a
destination the caller allocated. Either end is on the host or on a device. A proof system has host and device implementations sharing a wire tag, and the
one whose openings live on a device implements `VHEOpeningTransferImpl` toward the other and back: from the
transferred opening the destination writes the same proofs. Wire tags that differ do not compile. Proofs and anchors are bytes, and prepared circuits
never move.

## What holds across proof systems

Implementations sharing a `ProverBackend::WIRE_TAG` are implementations of one proof system: from the same
circuit, operands and prover randomness they write the same proof and the same anchor, and they agree on
`ProverBackend::ROUNDING` and `ProverBackend::ANCHOR_DISCLOSURE`. Across proof systems only acceptance is contract: every proof system accepts its
own proofs of true statements and refuses every proof of a false one.

A circuit with a secret input needs a proof system with zero knowledge, and so does one with an anchored key or
constant its owner keeps secret. A proof system that discloses the witness or the columns of an
anchor is suitable only for testing such statements.

## Tests

`vhe_backend_test_suite!` registers the suite for one proof system, arithmetic backend and ring. The values a
session is fed and a verifier is given are computed with `poulpy-hal` operations on the arithmetic backend. Every
operation runs on exactly the scratch and the
arena its queries return.
