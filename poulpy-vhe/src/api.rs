//! The operations of a proof system, as traits on its handles.
//!
//! The contract blocks below use the vocabulary and the notation of [`poulpy_hal::api`], and the satisfaction of a
//! circuit that [`Circuit`] defines. The statement of a proof is a [`CircuitChain`]: blocks, each one assignment of
//! a circuit as the computation being proven produced it, that share their evaluation keys, their constants and
//! their secret keys and take some of their values from blocks before them, through wires. Each block is of the ring of
//! its circuit. An assignment satisfies a wire when its destination is the exact image over the integers of its source
//! under the map of the wire, as [`ColumnMap`](crate::capture::ColumnMap) defines it: the source itself for an identity
//! wire. The verifier holds the public values of a chain in its [`ChainBindings`]: the public inputs and exposed outputs
//! of each block, a forwarded input once at its source, and each public key and constant once.
//! An anchor commits to the columns of a secret key, or to those of an evaluation key or of a constant the verifier
//! then does not hold. Each proof system defines its own bytes. [`VHESessionDerive`] composes the feeds by
//! default. [`VHESessionReplay`] calls the selected derivation and feeds in the ring of each block.
//! [`VHEProveChain`] lets a backend prove a completed capture using replay or its own schedule.

use poulpy_hal::{
    layouts::{Backend, Module, Ring, ScratchArena, Standard, VecZnxBackendRef, VecZnxBigBackendRef},
    source::{PrivateSeed, PublicSeed, Source},
};

use crate::{
    capture::BlockTrace,
    error::Result,
    layouts::{
        Anchor, AnchorLaw, CapturedChain, ChainBindings, Circuit, CircuitChain, CircuitValueLayout, Opening, Proof, ProofArena,
        ProverBackend, ProverCircuitPrepared, ProverSession, RingCircuit, RingFeed, Trace, VerifierCircuitPrepared,
    },
};

/// Instantiates a [`Prover`](crate::layouts::Prover).
///
/// The method is `prover_new` rather than `new` because one family, [`VHEHandleImpl`](crate::oep::VHEHandleImpl),
/// holds the constructors of both handles and of the arena, and each keeps one stem through the layers.
///
/// ```text
/// op         Prover::<P>::new(params)
/// class      support
/// mutation   none
/// domain     params: parameters of the proof system
/// ensures    returns the prover of the proof system at these parameters, every table built before it returns
/// test       none
/// ```
pub trait ProverNew<P: ProverBackend> {
    /// Returns the prover of the proof system at `params`.
    fn prover_new(params: &P::Params) -> Self;
}

/// Instantiates a [`Verifier`](crate::layouts::Verifier). Its method is named as [`ProverNew`] states.
///
/// ```text
/// op         Verifier::<P>::new(params)
/// class      support
/// mutation   none
/// domain     params: parameters of the proof system
/// ensures    returns the verifier of the proof system at these parameters, every table built before it returns; it accepts the proofs of the prover built from the same parameters
/// test       none
/// ```
pub trait VerifierNew<P: ProverBackend> {
    /// Returns the verifier of the proof system at `params`.
    fn verifier_new(params: &P::Params) -> Self;
}

/// Allocation of a [`ProofArena`]. Its method is named as [`ProverNew`] states.
///
/// ```text
/// op         ProofArena::<P>::alloc(bytes)
/// class      support
/// mutation   none
/// domain     bytes: any count
/// ensures    returns working memory of the proof system, on the host or on the device the proof backend runs on, with res.bytes() = bytes, which serves every operation whose _arena_bytes query returns at most bytes
/// test       test_vhe_verify_encryption, test_vhe_verify_circuit
/// ```
pub trait ProofArenaAlloc<P: ProverBackend> {
    /// Returns working memory of `bytes` bytes for the proof system.
    fn proof_arena_alloc(bytes: usize) -> Self;
}

/// Preparation of a circuit for proving.
///
/// It returns the prepared circuit by value, with no destination and no factory: what a proof system precomputes
/// from a circuit has no size a caller can query before preparing it, and a circuit is prepared once.
///
/// ```text
/// op         vhe_prover_circuit_prepare(circuit)
/// class      support
/// mutation   none
/// domain     circuit: any circuit of either ring
/// ensures    returns the circuit with what the proof system precomputes to prove it and the digest it names it by; the digest depends on circuit.encoding() and the proof system only, and equals the one vhe_verifier_circuit_prepare gives
/// test       test_vhe_verify_encryption, test_vhe_verify_circuit
/// ```
pub trait VHEProverCircuitPrepare<P: ProverBackend> {
    /// Prepares `circuit` for [`VHESession::vhe_session_open`]. The result is owned by the caller, who prepares a circuit once.
    fn vhe_prover_circuit_prepare(&self, circuit: impl Into<RingCircuit>) -> ProverCircuitPrepared<P>;
}

/// Preparation of a circuit for verifying, by value as [`VHEProverCircuitPrepare`] states.
///
/// ```text
/// op         vhe_verifier_circuit_prepare(circuit)
/// class      support
/// mutation   none
/// domain     circuit: any circuit of either ring, which the verifier rendered itself
/// ensures    returns the circuit with what the proof system precomputes to verify proofs of it and the digest it names it by, as vhe_prover_circuit_prepare
/// test       test_vhe_verify_encryption, test_vhe_verify_circuit
/// ```
pub trait VHEVerifierCircuitPrepare<P: ProverBackend> {
    /// Prepares `circuit` for [`VHEVerify::vhe_verify`]. The result is owned by the caller, who prepares a circuit
    /// once.
    fn vhe_verifier_circuit_prepare(&self, circuit: impl Into<RingCircuit>) -> VerifierCircuitPrepared<P>;
}

/// Ring-independent workspace queries for [`VHECommit`]. The same sizes cover both rings.
///
/// ```text
/// op         vhe_commit_tmp_bytes(module, layouts), vhe_commit_arena_bytes(module, layouts)
/// class      support
/// mutation   none
/// domain     module serves every column of the nonempty list of valid circuit layouts
/// ensures    returns the scratch and proof arena requirements of vhe_commit, respectively, for both rings and every law admissible on these layouts
/// test       test_vhe_verify_encryption, test_vhe_verify_anchored_keys
/// ```
pub trait VHECommitSize<P: ProverBackend, BE: Backend> {
    /// Scratch required to commit to columns of `layouts`.
    fn vhe_commit_tmp_bytes(&self, module: &Module<BE>, layouts: &[CircuitValueLayout]) -> usize;

    /// Bytes of proof arena required to commit to columns of `layouts`.
    fn vhe_commit_arena_bytes(&self, module: &Module<BE>, layouts: &[CircuitValueLayout]) -> usize;
}

/// Commitment to the columns of a secret key, of an evaluation key or of a constant.
///
/// ```text
/// op         vhe_commit(module, law, res, res_opening, a, layouts, source_xr, arena, scratch)
/// class      basis
/// mutation   out-of-place
/// definition res is an anchor of the proof system to the columns of the vectors of a, in order, each vector its columns in order, with res.law() = law and res.layouts() = layouts, and res_opening what a session needs to prove statements about them
/// domain     module: serves every committed column; layouts: nonempty list of valid circuit layouts; a: vectors whose columns are, in order, one per layout of `layouts`, each at that layout, read with the n() and the size() of its vector; law: Secret(dist) for columns of one limb, dist a distribution with a law at that degree, or Canonical; every column of law, as AnchorLaw states it, which is not checked
/// requires   scratch >= vhe_commit_tmp_bytes(module, layouts); arena.bytes() >= vhe_commit_arena_bytes(module, layouts)
/// ensures    wipes the entire queried scratch region and every secret arena copy on return or unwind after writing. res is binding: no other columns open it; what res reveals of a beyond its law and layouts is given by ProverBackend::ANCHOR_DISCLOSURE, under either law; res and res_opening depend on the columns, law, layouts and the bytes drawn from source_xr only, not on the vectors the columns are read from; no column is copied on the arithmetic backend; vhe_anchor_verify(law, res, layouts) accepts when every column of a is of law; from a column that is not, res is an anchor vhe_anchor_verify refuses
/// test       test_vhe_verify_encryption, test_vhe_verify_anchored_keys, test_vhe_verify_refusals, test_vhe_session_operand_refusals, test_vhe_session_feed_degree_refusals
/// ```
pub trait VHECommit<P: ProverBackend, BE: Backend, Rg: Ring = Standard>: VHECommitSize<P, BE> {
    /// Writes into `res` an anchor to the columns of the vectors of `a`, read at `layouts` where the arithmetic
    /// backend holds them, and into `res_opening` its opening.
    ///
    /// The columns are those of the operand the anchor stands for, at the layouts [`Circuit::anchor_layouts`]
    /// gives. They are read where they are: an operand that is a matrix, such as an evaluation key, is committed to
    /// from the views of its rows. For a secret key, `law` names the distribution it was drawn from: the
    /// anchor states its support, and its Hamming weight when it fixes one. For an evaluation key or a constant it
    /// is [`AnchorLaw::Canonical`]: the anchor states that every limb is within its radix. A law states what the
    /// columns are, not whether they are secret: a constant its owner keeps secret, such as the weights of a model,
    /// is anchored as a public evaluation key is.
    ///
    /// The caller keeps `res_opening` secret and publishes `res`. What `res_opening` held is erased as it is
    /// overwritten. `source_xr` is a private stream of its own, never
    /// seeded from another source. Columns both parties hold, such as a public evaluation key, are the exception: there
    /// is nothing to hide, so each can commit to its own copy from an agreed seed and obtain the same anchor.
    ///
    /// # Panics
    ///
    /// Before any write, in this order: on operands [`assert_commit_operands`](crate::oep::assert_commit_operands)
    /// refuses, when a committed column exceeds the module degree, on a column
    /// [`assert_column_storage`](crate::oep::assert_column_storage) refuses, or when the scratch or the arena does not
    /// suffice.
    #[allow(clippy::too_many_arguments)]
    fn vhe_commit(
        &self,
        module: &Module<BE>,
        law: AnchorLaw,
        res: &mut Anchor,
        res_opening: &mut Opening<P>,
        a: &[VecZnxBackendRef<'_, BE, Rg>],
        layouts: &[CircuitValueLayout],
        source_xr: &mut Source,
        arena: &mut ProofArena<P>,
        scratch: &mut ScratchArena<'_, BE>,
    );
}

/// Verification of an anchor.
///
/// ```text
/// op         vhe_anchor_verify_arena_bytes(layouts)
/// class      support
/// mutation   none
/// domain     nonempty list of valid circuit layouts chosen by the verifier
/// ensures    bounds the arena for every admissible law on these layouts in either ring, independent of the anchor
/// test       test_vhe_verify_anchored_keys, test_vhe_verify_refusals, test_vhe_session_operand_refusals
/// ```
///
/// ```text
/// op         vhe_anchor_verify(law, a, layouts, arena)
/// class      basis
/// mutation   none
/// definition Ok(()) when a is an anchor of the proof system to columns of layouts `layouts`, each of law, as AnchorLaw states it: in the support of a distribution and at its Hamming weight when it fixes one, or canonical
/// domain     a: any anchor, trusted or not; law, layouts: the law and the nonempty list of layouts the verifier expects, those of the operand the anchor stands for; a distribution has a law at the degree of the layouts, which then have one limb
/// requires   arena.bytes() >= vhe_anchor_verify_arena_bytes(layouts)
/// ensures    never panics on the content of a; errors in the order of anchor_header_check, Err(System) for an anchor of another proof system then Err(Anchor) for one of another law or of other layouts, then, as the proof system reads the payload, Err(Malformed) for bytes it cannot read or Err(Rejected) for bytes that do not show the law, whichever it meets first; an anchor whose digest is not the one the proof system computes from its other fields (Anchor::digest), or whose payload has bytes past those the proof system reads, is refused with Err(Malformed) or Err(Rejected); it does not state whose columns a commits to
/// test       test_vhe_verify_encryption, test_vhe_verify_anchored_keys, test_vhe_verify_refusals, test_vhe_session_operand_refusals
/// ```
pub trait VHEAnchorVerify<P: ProverBackend> {
    /// Bytes of proof arena required to verify an anchor to columns of `layouts`.
    fn vhe_anchor_verify_arena_bytes(&self, layouts: &[CircuitValueLayout]) -> usize;

    /// Checks that `a` is well formed and commits to columns of `layouts`, each of `law`.
    ///
    /// The verifier names the law it expects, for a secret its distribution with its Hamming weight: an anchor of
    /// another one is refused, whatever it commits to. That an anchor to an evaluation key commits to the key of
    /// the party the verifier expects is not what this checks: the verifier obtains the anchor from that party, or
    /// commits to the key itself.
    ///
    /// # Errors
    ///
    /// A [`VHEError`](crate::error::VHEError), in the order of the contract.
    ///
    /// # Panics
    ///
    /// In this order, on a law and layouts [`assert_anchor_law`](crate::oep::assert_anchor_law) refuses, or when the
    /// arena does not suffice for `layouts`: they are the verifier's own input.
    fn vhe_anchor_verify(
        &self,
        law: AnchorLaw,
        a: &Anchor,
        layouts: &[CircuitValueLayout],
        arena: &mut ProofArena<P>,
    ) -> Result<()>;
}

/// A proof in progress: its opening and its closing.
///
/// ```text
/// op         vhe_session_arena_bytes(circuits, chain)
/// class      support
/// mutation   none
/// domain     circuits are the prover preparations of chain.circuits() in order
/// ensures    bounds the proof arena from opening through completion for any valid inputs and feed order, including per-session copies of opening data unless a transparent test system keeps them on the heap
/// test       test_vhe_session_feed_wired_blocks, test_vhe_session_feed_graph
/// ```
///
/// ```text
/// op         vhe_session_open(circuits, chain, anchors, openings, source_xr, arena)
/// class      basis
/// mutation   none
/// definition returns a session proving relative to anchors using the columns openings carry. It completes all leading blocks with no pending feeds, stopping at the first block requiring a feed or at the end of the chain.
/// domain     circuits: the circuits of chain, in order, as the prover prepared them; anchors, openings: one per anchor of chain, openings[i] the opening vhe_commit wrote with anchors[i], which is not checked
/// requires   arena.bytes() >= vhe_session_arena_bytes(circuits, chain)
/// ensures    the session depends on chain, anchors, openings and the bytes drawn from source_xr only, and draws no other randomness until it is closed; it borrows openings only for this call and erases session copies on drop or unwind; from an opening that is not the one of its anchor, the proof of the session is one vhe_verify refuses
/// test       test_vhe_verify_encryption, test_vhe_verify_circuit, test_vhe_verify_anchored_keys, test_vhe_session_feed_wired_blocks, test_vhe_session_feed_graph, test_vhe_session_feed_block_keys, test_vhe_session_open_empty_blocks, test_vhe_session_operand_refusals
/// ```
///
/// ```text
/// op         vhe_session_coins(res_tag, res_seed, session)
/// class      basis
/// mutation   out-of-place
/// definition res_tag is the tag of the block of session in progress and res_seed the seed of its coins: res_tag a function, which the proof system defines, of the columns the opening of the secret key its coins name carries, of its sequence number, of chain, of its place in chain, of anchors and of the private values it was fed, and res_seed a function of those columns and of res_tag
/// domain     session: its block in progress has coins, and holds every private value of its circuit
/// ensures    the session still waits for the same feeds and a second call writes the same bytes. Except in transparent test systems, res_tag and res_seed are indistinguishable from random bytes to anyone holding neither the columns nor the opening, and distinct derivation inputs yield unrelated outputs. The session keeps nothing of res_seed past the call. The proof holds res_tag as the block tag. For sampled value j, the seed must be the j-th new_private_seed() from one source initialized with res_seed under the PRNG declared by the sampled values. Mask j must be the j-th draw of vec_znx_fill_uniform_source, in the ring of the block, from one module.public_mask_source(res_tag), under ChaCha8 for both seeds and columns regardless of the module PRNGs. vhe_verify refuses a proof with a different tag, seed, sampled value or mask than these draws require
/// test       test_vhe_session_coins, test_vhe_session_coins_both_rings
/// ```
///
/// ```text
/// op         vhe_session_finish(res, session)
/// class      basis
/// mutation   out-of-place
/// definition res is a proof of the proof system that the public values the blocks of chain were fed, including forwarded external sources and excluding intermediate wire values, extend to an assignment of every block that satisfies its circuit and every wire, whose sampled values are those their laws draw from the seeds they were fed with, and whose anchored values are the columns the openings carry, which anchors open to; of a block with coins, that res.tags() holds its tag and its seeds are those of its coins, as vhe_session_coins defines them on those columns; res.claims()[i].anchor = anchors[i].digest(), res.tags() has one tag per block with coins, in order, and res is Proof::Encryption when chain has a secret key, Proof::Circuit otherwise
/// domain     session: the last block of its chain is complete; the values of each block satisfy its circuit, which is not checked
/// ensures    waits for the last block to be proven; vhe_verify accepts res with anchors and with bindings holding the public values the blocks were fed that the chain exposes, and the evaluation keys and the constants that are not anchored (ChainBindings); res depends on what the session was opened with and fed only, whatever the order the values of a block arrived in; with a zero-knowledge proof system res reveals nothing of the secret values beyond the statement; from values that do not satisfy chain, res is a proof vhe_verify refuses
/// test       test_vhe_verify_encryption, test_vhe_verify_circuit, test_vhe_verify_anchored_keys, test_vhe_session_feed_block_keys, test_vhe_session_feed_wired_blocks, test_vhe_session_feed_graph, test_vhe_verify_mapped_wires, test_vhe_session_coins, test_vhe_session_coins_both_rings, test_vhe_verify_refusals, test_vhe_session_operand_refusals
/// ```
pub trait VHESession<P: ProverBackend> {
    /// Bytes of proof arena a session on `chain` requires.
    fn vhe_session_arena_bytes(&self, circuits: &[&ProverCircuitPrepared<P>], chain: &CircuitChain) -> usize;

    /// Opens a session on `chain`, whose circuits are prepared as `circuits`, working in `arena`, that proves
    /// relative to `anchors`.
    ///
    /// `source_xr` is a private stream of its own, never seeded from another source: the session draws from it what
    /// its whole life needs.
    ///
    /// # Panics
    ///
    /// Before any write, in this order, on operands [`assert_session_operands`](crate::oep::assert_session_operands)
    /// refuses, including a failed [secret input check](ProverBackend::ZERO_KNOWLEDGE), or when the arena
    /// does not suffice.
    fn vhe_session_open<'a>(
        &self,
        circuits: &'a [&'a ProverCircuitPrepared<P>],
        chain: &'a CircuitChain,
        anchors: &[&Anchor],
        openings: &[&Opening<P>],
        source_xr: &mut Source,
        arena: &'a mut ProofArena<P>,
    ) -> ProverSession<'a, P>;

    /// Writes into `res_tag` the tag of the block of `session` in progress, and into `res_seed` the seed of its
    /// coins.
    ///
    /// A block with coins ([`CircuitCoins`](crate::layouts::CircuitCoins)) is an encryption whose randomness its
    /// prover does not choose. The caller feeds the session the private values of the block, asks for its coins,
    /// and runs the computation with them: it draws every uniform column of the block from a source seeded with
    /// the tag, and every noise from one seeded with the seed, in the order of the circuit. The proof then states
    /// the tag and the noise. The tag travels with the proof. Protect the seed like the secret key.
    /// Transparent test systems provide no secrecy or pseudorandomness guarantee.
    ///
    /// # Panics
    ///
    /// Before any write, unless [`ProverSession::assert_coins`] holds.
    fn vhe_session_coins(&self, res_tag: &mut PublicSeed, res_seed: &mut PrivateSeed, session: &mut ProverSession<'_, P>);

    /// Closes `session` and writes into `res` the proof of its chain.
    ///
    /// The proof is of the kind of the chain. This is the one proving operation that waits: for the last block to
    /// be proven, wherever the prover runs. That the values satisfy the chain is the caller's obligation: a proof
    /// from values that do not is refused by [`VHEVerify::vhe_verify`].
    ///
    /// # Panics
    ///
    /// Before any write, unless [`ProverSession::assert_complete`] holds.
    fn vhe_session_finish(&self, res: &mut Proof, session: ProverSession<'_, P>);
}

/// Feeding of a proof in progress from the arithmetic backend `BE`, in the ring `Rg` of its block in progress.
///
/// Every feed takes columns of that ring alone.
///
/// ```text
/// op         vhe_session_feed(module, session, value, a, a_col)
/// class      basis
/// mutation   in-place
/// definition value `value` of the block in progress is a[a_col]. The session proves consecutive complete blocks in order until it reaches a pending feed or the end of the chain.
/// domain     module: serves the column degree; Rg: the ring of the block in progress; value: a value of the circuit of the block in progress, an input or one a node writes, not a sampled one, which the session waits for: no wire brings it from a block before, it is not anchored, and it is no column of an evaluation key or of a constant the session was fed; a[a_col]: at the layout of value, read with a.n() and a.size(), and, of a public value no node writes and no constant holds, with limbs of magnitude at most 2^(base2k - 1) as Circuit requires, which is not checked
/// ensures    session.pending() and session.block() follow; queues and returns: the session holds the column a[a_col] had at the call, wherever the prover runs, moved there without a host copy where the two backends have a direct path; a host copy a secret reaches is erased; the session may absorb the proof of a complete block while it waits for the values of the next
/// test       test_vhe_verify_encryption, test_vhe_verify_circuit, test_vhe_session_feed_wired_blocks, test_vhe_session_feed_graph, test_vhe_session_feed_block_keys, test_vhe_session_open_empty_blocks, test_vhe_verify_public_binding, test_vhe_session_operand_refusals, test_vhe_session_feed_degree_refusals
/// ```
///
/// ```text
/// op         vhe_session_feed_sampled(module, session, value, a, a_col, seed)
/// class      basis
/// mutation   in-place
/// definition as vhe_session_feed, and seed is the seed value `value` was drawn from
/// domain     module: serves the column degree; Rg: the ring of the block in progress; value: a sampled value of the circuit of the block in progress, which the session waits for; a[a_col]: at the layout of value, what vec_znx_add_noise(base2k, k, a, a_col, CenteredBinomial { eta }, seed) writes into a zero column at the base2k of the layout and the eta and k of value, under the PRNG of value, which is not checked; in a block with coins, seed is the one vhe_session_coins states for value, which is not checked
/// ensures    as vhe_session_feed; the session holds a copy of seed, erased with it; from a column that is not the one seed draws, or in a block with coins from a seed that is not the one of its coins, the proof of the session is one vhe_verify refuses
/// test       test_vhe_verify_encryption, test_vhe_verify_refusals, test_vhe_session_operand_refusals, test_vhe_session_feed_degree_refusals
/// ```
///
/// ```text
/// op         vhe_session_feed_accumulator(module, session, node, a, a_col)
/// class      basis
/// mutation   in-place
/// definition the accumulator of node `node` of the block of session in progress is the first limbs of a[a_col]; the block is then complete as vhe_session_feed states it
/// domain     module: serves the accumulator degree; Rg: the ring of the block in progress; the proof system asks for accumulators (ProverBackend::ROUNDING is Rounding::Sum); node: a node of the circuit of the block in progress that rounds a product, whose accumulator the session waits for; a[a_col]: of the degree and at least the limbs of Circuit::accumulator(node), its first limbs the sum Circuit defines, limb for limb, on the values the block is fed, which is not checked
/// ensures    session.pending_accumulators() and session.block() follow; queues and returns as vhe_session_feed; limbs of a past those of the accumulator are not read; from a column that is not the sum of the node on the values the block is fed, the proof of the session is one vhe_verify refuses
/// test       test_vhe_session_feed_accumulator, test_vhe_session_feed_degree_refusals
/// ```
///
/// ```text
/// op         vhe_session_feed_accumulator_at(module, session, node, a, a_col, offset)
/// class      basis
/// mutation   in-place
/// definition let b be the accumulator radix width, q = floor(offset/b) and r = offset mod b, with 0 <= r < b. Logical limb j equals a[a_col, j + q] * 2^r, with zero outside the raw column.
/// domain     module: serves the accumulator degree; session, node: as for vhe_session_feed_accumulator; a[a_col]: of the degree of the accumulator, its sum at offset, which is not checked
/// ensures    as vhe_session_feed_accumulator on the logical limbs
/// test       test_vhe_session_feed_accumulator_at, test_vhe_session_feed_degree_refusals
/// ```
///
/// ```text
/// op         vhe_session_feed_carry(module, session, node, quotient, quotient_col, remainder)
/// class      basis
/// mutation   in-place
/// definition the quotient of node `node` of the block of session in progress is quotient[quotient_col] and, with remainder = Some((r, r_col)), its remainder is r[r_col]; the block is then complete as vhe_session_feed states it
/// domain     module: serves both carry columns; Rg: the ring of the block in progress; the proof system asks for carries (ProverBackend::ROUNDING is Rounding::Carry); node: a node of the circuit of the block in progress that rounds a product, whose carry the session waits for; quotient[quotient_col]: at the layout of CircuitChain::quotient(block, node), the quotient Circuit defines on the values the block is fed, which is not checked; remainder: Some exactly when Circuit::remainder(node) is, r[r_col] at that layout, the remainder Circuit defines, which is not checked
/// ensures    session.pending_carries() and session.block() follow; queues and returns as vhe_session_feed; from a quotient or a remainder that is not the one of the node on the values the block is fed, the proof of the session is one vhe_verify refuses
/// test       test_vhe_session_feed_carry, test_vhe_session_feed_degree_refusals, test_vhe_verify_wide_columns
/// ```
pub trait VHESessionFeed<P: ProverBackend, BE: Backend, Rg: Ring = Standard> {
    /// Feeds `session` column `a_col` of `a` as value `value` of its block in progress.
    ///
    /// A session is fed the values of a block as the computation being proven produced them, those the nodes of
    /// its circuit write included, which [`VHESessionDerive`] feeds: a proof system evaluates no circuit. It is not
    /// fed what it has: a value a wire brings from a block before, a column of an evaluation key or of a constant
    /// an earlier block was fed, or an anchored value, which the opening the session was opened with carries.
    /// [`Circuit::column`] gives the value of a column of an operand by its role, and [`ProverSession::pending`]
    /// the values the session waits for.
    ///
    /// # Panics
    ///
    /// Before any write, if the module cannot serve the supplied column degrees, on a column
    /// [`assert_column_storage`](crate::oep::assert_column_storage) refuses, or on a value or a column
    /// [`ProverSession::accept`] refuses, in this order.
    fn vhe_session_feed(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
    );

    /// Feeds `session` column `a_col` of `a` as the sampled value `value` of its block in progress, with the seed
    /// it was drawn from.
    ///
    /// Supply the seed and the exact column that `vec_znx_add_noise` wrote into zero. A centered
    /// binomial draw can exceed the range of a balanced digit. Leave its carry for the node
    /// that consumes the draw.
    ///
    /// # Panics
    ///
    /// Before any write, if the module cannot serve the supplied column degrees, on a column
    /// [`assert_column_storage`](crate::oep::assert_column_storage) refuses, or on a value or a column
    /// [`ProverSession::accept_sampled`] refuses, in this order.
    fn vhe_session_feed_sampled(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        seed: &PrivateSeed,
    );

    /// Feeds `session` column `a_col` of `a` as the accumulator of node `node` of its block in progress: the sum
    /// the node rounds, before its rounding, where the arithmetic backend holds it.
    ///
    /// Only a session of a proof system that asks for accumulators waits for one, per node that rounds a product:
    /// [`ProverSession::pending_accumulators`] names them. The computation being proven holds that sum between the
    /// product and its normalization, on the path that does not fuse the two, and hands it over as it hands over
    /// its values.
    ///
    /// # Panics
    ///
    /// Before any write, if the module cannot serve the supplied column degrees, on a column
    /// [`assert_column_storage`](crate::oep::assert_column_storage) refuses, or on a node or a column
    /// [`ProverSession::accept_accumulator`] refuses, in this order.
    fn vhe_session_feed_accumulator(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
    );

    /// Feeds the raw sum of a product with its signed binary offset, as returned by
    /// [`Trace::sum`] and [`Trace::sum_offset`]. Missing limbs are zero.
    ///
    /// # Panics
    ///
    /// Before any write, if the module cannot serve the supplied column degrees, on a column
    /// [`assert_column_storage`](crate::oep::assert_column_storage) refuses, or on a node or a column
    /// [`ProverSession::accept_padded_accumulator`] refuses, in this order.
    fn vhe_session_feed_accumulator_at(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
        offset: i64,
    );

    /// Feeds `session` the carry of node `node` of its block in progress: column `quotient_col` of `quotient` as
    /// its quotient and, when its rounding drops bits, column `remainder.1` of `remainder.0` as its remainder.
    ///
    /// Only a session of a proof system that asks for carries waits for one, per node that rounds a product:
    /// [`ProverSession::pending_carries`] names them. A carry is a few limbs where the accumulator is a sum of wide
    /// words on every limb the product reaches: with the output of the node it states the rounding, and
    /// [`VHESessionDerive`] feeds it from the trace of the run, which keeps it or the sum it follows from.
    ///
    /// # Panics
    ///
    /// Before any write, if the module cannot serve the supplied column degrees, on a column
    /// [`assert_column_storage`](crate::oep::assert_column_storage) refuses, the quotient before the remainder, or on
    /// a node or a column [`ProverSession::accept_carry`] refuses, in this order.
    fn vhe_session_feed_carry(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        node: usize,
        quotient: &VecZnxBackendRef<'_, BE, Rg>,
        quotient_col: usize,
        remainder: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
    );
}

/// Feeding of a proof in progress from what a run of the computation left: a [`Trace`],
/// which keeps the sum or the carry of each of its products, and the seeds of its sampled values.
///
/// ```text
/// op         vhe_session_derive_tmp_bytes(module, circuit, trace)
/// class      support
/// mutation   none
/// domain     trace belongs to circuit and module serves the degrees to derive or feed
/// ensures    bounds derivation scratch for any pending subset on this trace. Retaining a column cannot increase the requirement
/// test       test_vhe_session_derive, test_vhe_session_derive_preflight
/// ```
///
/// ```text
/// op         vhe_session_derive(module, session, trace, read, scratch)
/// class      derived
/// mutation   in-place
/// definition feeds session, as vhe_session_feed, vhe_session_feed_sampled, vhe_session_feed_accumulator_at and vhe_session_feed_carry do, what its block in progress waits for that the operands of the block and trace determine: the accumulator of each node that rounds a product it waits for, the raw sum trace.sum(j), column 0, at trace.sum_offset(j) for the j-th such node of the circuit; the carry of each node it waits for one of, the one trace keeps for it, or from a trace that keeps sums the one vec_znx_big_normalize(o.base2k, k, trace.sum_offset(j)) writes from that column on the limbs of CircuitChain::quotient(block, node) and of Circuit::remainder(node); each pending private operand retained by trace, its saved column; each internal value, the output of its node as trace keeps it, or as the kernel of poulpy_hal::api that defines it writes it; each sampled value, the draw of its seed, seed i of trace for the i-th sampled value of the circuit. The kernels: of a node that rounds a product, from a trace that keeps sums, vec_znx_big_normalize(o.base2k, k, trace.sum_offset(j)) of the raw sum trace.sum(j); of a node that writes digits, vec_znx_gadget_decompose(o.base2k, k) of what its factor reads; of a Value node with a single term 1 * 2^shift * X^0 reading a column or limb window directly, without a coefficient selection, automorphism or rotation, at a degree dividing the output degree, vec_znx_normalize(o.base2k, k, shift) of what its factor reads; of a sampled value, vec_znx_add_noise(base2k, k, CenteredBinomial { eta }, seed) on a zero column
/// domain     module: serves the degrees of the columns to derive or feed; session: with a block in progress, of the ring Rg; trace: one of the circuit of the block in progress, with the chain carry widths of Trace::alloc_for_block when the session waits for carries, filled by a run of the computation on the operands of the block that finished, of which only the finish is checked; it keeps sums when the session waits for an accumulator, and sums or carries when it waits for a carry; read(value): column (vector, column) of value `value`, at its layout, for every value a kernel above reads that this call does not derive and trace does not keep; every internal value the session waits for is retained by the trace or has one of the kernels above; the sampled values it waits for are of the PRNG of module;
///            manual outputs have already been fed; for each automatic narrow kernel, every visible input digit, including one from a wire, window or unnormalized column, lies in [-2^61, 2^61] for vec_znx_gadget_decompose and [-2^62, 2^62] for vec_znx_normalize, which the caller guarantees, as the HAL bounds for wide sums
/// requires   scratch >= vhe_session_derive_tmp_bytes(module, the circuit of the block in progress, trace)
/// fallback   vhe_session_derive_derived on the arithmetic backend
/// override   allowed with vhe_session_derive_tmp_bytes, preserving the shared checks and feeds
/// ensures    session.pending(), session.pending_accumulators(), session.pending_carries() and session.block() follow; the session waits for no internal value, no sampled value, no accumulator and no carry of that block; a pending private operand is also fed exactly when trace.saved(value) is present; the caller feeds the remaining operands; a value derived is the one the computation wrote when trace and read are those of that run; the entire queried scratch region is erased on return and on unwind after writing; the computation is not run
/// test       test_vhe_session_derive, test_vhe_session_derive_preflight, test_vhe_session_derive_replay_operands, test_vhe_session_feed_accumulator_at, test_vhe_session_derive_reads_once_and_erases, test_vhe_session_derive_manual_full_width_constants, test_vhe_session_derive_retained_copies, test_vhe_session_derive_sampled_and_raw_feeds, test_vhe_session_derive_propagated_widths, test_vhe_session_derive_signed_raw_sums
/// ```
pub trait VHESessionDerive<P: ProverBackend, BE: Backend, Rg: Ring = Standard> {
    /// Scratch required by [`vhe_session_derive`](Self::vhe_session_derive) on a block of `circuit`.
    /// The default counts the columns and kernels needed to derive values missing from `trace`, including
    /// any carries computed from sums. The bound applies before any values have been fed.
    fn vhe_session_derive_tmp_bytes(&self, module: &Module<BE>, circuit: &Circuit<Rg>, trace: &Trace<BE, Rg>) -> usize;

    /// Feeds `session` every internal value, every sampled value, every accumulator and every carry its block in
    /// progress waits for, each read from `trace` or derived from it and the values `read` gives.
    ///
    /// The computation being proven ran once and left its trace. What the trace keeps of a product is fed as it
    /// is, a sum or a carry, and every other value between the operands follows at the cost of a normalization:
    /// this operation computes each with the kernel the circuit states it by, where the arithmetic backend holds
    /// it, and feeds it. A replay trace also feeds every pending private operand it retained.
    /// Only `Value` outputs use automatic narrow normalization. Supply unsaved `Limbs` results
    /// explicitly, including identity copies. The numeric bounds above are caller obligations.
    /// If a kernel's input can exceed its bound, retain the result or feed it before derivation.
    /// A replay plan can mark that output manual to enforce this order before any feed.
    /// First feed any manual values declared with [`Trace::alloc_for_replay_with_manual`] or
    /// [`Trace::alloc_for_block_with_manual`]. If a kernel needs such a column, supply it through
    /// `read` as well. A retained column stays available even after an early feed.
    /// The caller feeds all remaining operands. Check [`ProverSession::block`] before feeding
    /// more columns, as derivation can complete the block and advance the session.
    ///
    /// # Panics
    ///
    /// Before any write, in this order, if the session has no block in progress, `trace` is of another ring or circuit or the
    /// last run into it did not finish, the trace or the module does not fit the pending feeds, an internal value
    /// with no kernel or declared manual is pending, the scratch does not suffice, or a value `read` gives is
    /// missing or not at its layout. Numeric input bounds are unchecked.
    #[allow(clippy::type_complexity)]
    fn vhe_session_derive<'a>(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        trace: &Trace<BE, Rg>,
        read: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
        scratch: &mut ScratchArena<'_, BE>,
    );
}

/// Feeding of a whole proof from the traces of one replay of its computation.
///
/// ```text
/// op         vhe_session_replay_tmp_bytes(module, chain, traces)
/// class      support
/// mutation   none
/// domain     module: serves the degrees of the chain; traces: one per block of chain, in order, of its ring and circuit
/// ensures    bounds the scratch of vhe_session_replay on these traces, whatever the session holds
/// test       test_vhe_verify_mapped_wires
/// ```
///
/// ```text
/// op         vhe_session_replay(module, session, traces, read, scratch)
/// class      derived
/// mutation   in-place
/// definition from the block in progress to the last: vhe_session_derive of the block on its trace, then vhe_session_feed of each value the session still waits for
/// domain     module, traces: as vhe_session_derive for every block left; traces: one per block of the chain, filled by one run, which is not checked; read(block, value): column (vector, column) of that value, for each one a block left reads or waits for that no trace keeps. The destination of an identity wire and a repeated key or constant are asked of read at their source
/// requires   scratch >= vhe_session_replay_tmp_bytes(module, session.chain(), traces)
/// ensures    the session is complete; a value fed before the call is kept, so a block with coins is opened, fed its private values and asked for its coins before the run that fills traces
/// test       test_vhe_verify_mapped_wires
/// ```
pub trait VHESessionReplay<P: ProverBackend, BE: Backend> {
    /// Scratch required by [`vhe_session_replay`](Self::vhe_session_replay) on these traces.
    ///
    /// # Panics
    ///
    /// If `traces` are not one per block of `chain`, each of the ring and circuit of its block.
    fn vhe_session_replay_tmp_bytes(&self, module: &Module<BE>, chain: &CircuitChain, traces: &[BlockTrace<BE>]) -> usize;

    /// Feeds `session` everything it still waits for, from the traces [`ChainReplayPlan::run`](crate::capture::ChainReplayPlan::run) filled and the operands `read` gives.
    ///
    /// # Panics
    ///
    /// Before any write, on traces [`CircuitChain::resolve_feeds`] refuses or if the scratch does not suffice. Then as
    /// [`VHESessionDerive::vhe_session_derive`] and [`VHESessionFeed::vhe_session_feed`] state, block by block, or if
    /// `read` does not give a value the session waits for: discard the session.
    #[allow(clippy::type_complexity)]
    fn vhe_session_replay<'a>(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P>,
        traces: &'a [BlockTrace<BE>],
        read: &'a dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
        scratch: &mut ScratchArena<'_, BE>,
    );
}

/// Prove a complete capture in one call. A backend can read any wire endpoint before proving the first block.
/// The default opens a session, replays the traces in order and finishes it. Use [`VHESession`] directly
/// when the computation needs coins from that session or some values must be fed manually.
///
/// ```text
/// op         vhe_prove_chain_tmp_bytes(module, circuits, capture), vhe_prove_chain_arena_bytes(module, circuits, capture)
/// class      support
/// mutation   none
/// domain     circuits are the prover preparations of capture.chain().circuits() in order. module serves the chain
/// ensures    bounds scratch and proof arena respectively for this capture's layouts and rounding modes and all admissible anchors and openings, without reading witness data
/// test       test_vhe_prove_chain, test_vhe_prove_chain_override
/// ```
///
/// ```text
/// op         vhe_prove_chain(module, circuits, capture, anchors, openings, source_xr, arena, scratch)
/// class      derived
/// mutation   none
/// definition a proof of capture.chain() as vhe_session_finish states, using the captured values and the openings of the anchors in chain order
/// domain     as the queries, with anchors, openings and a private source as for vhe_session_open. The capture supplies all operands and witnesses of this run. The default requires traces suitable for vhe_session_replay from the start
/// requires   arena.bytes() >= vhe_prove_chain_arena_bytes(module, circuits, capture), scratch >= vhe_prove_chain_tmp_bytes(module, circuits, capture)
/// ensures    completes the proof or returns an error without a proof. Borrowing or consuming the same traces makes no difference to the result. The operation erases its secret temporaries on return and unwind
/// test       test_vhe_prove_chain, test_vhe_prove_chain_override, test_traced_chain_with_coins
/// ```
pub trait VHEProveChain<P: ProverBackend, BE: Backend> {
    /// Scratch for [`Self::vhe_prove_chain`].
    fn vhe_prove_chain_tmp_bytes(
        &self,
        module: &Module<BE>,
        circuits: &[&ProverCircuitPrepared<P>],
        capture: &CapturedChain<'_, BE>,
    ) -> usize;

    /// Proof workspace for [`Self::vhe_prove_chain`].
    fn vhe_prove_chain_arena_bytes(
        &self,
        module: &Module<BE>,
        circuits: &[&ProverCircuitPrepared<P>],
        capture: &CapturedChain<'_, BE>,
    ) -> usize;

    /// Prove the captured computation. The call consumes owned traces even on error.
    /// A backend failure after proving starts can consume randomness.
    ///
    /// # Errors
    ///
    /// [`SessionRequired`](crate::VHEError::SessionRequired) before drawing randomness for a chain with coins,
    /// or [`Proving`](crate::VHEError::Proving) if the backend cannot complete the operation.
    ///
    /// # Panics
    ///
    /// On invalid preparations, anchors, opening count, disclosure policy or insufficient workspace.
    /// The default also enforces the operand and trace requirements of [`VHESessionReplay`] during replay.
    #[allow(clippy::too_many_arguments)]
    fn vhe_prove_chain(
        &self,
        module: &Module<BE>,
        circuits: &[&ProverCircuitPrepared<P>],
        capture: CapturedChain<'_, BE>,
        anchors: &[&Anchor],
        openings: &[&Opening<P>],
        source_xr: &mut Source,
        arena: &mut ProofArena<P>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Proof>;
}

/// Verification of a proof. The safety contract of [`VHEVerifyImpl`](crate::oep::VHEVerifyImpl)
/// specifies the ordered checks every implementation runs.
///
/// ```text
/// op         vhe_verify_tmp_bytes(module, circuits, chain)
/// class      support
/// mutation   none
/// domain     circuits are the verifier preparations of chain.circuits() in order. module serves the public columns
/// ensures    bounds verification scratch including the mask checks for any proof
/// test       test_vhe_verify_refusals, test_vhe_session_coins
/// ```
///
/// ```text
/// op         vhe_verify_arena_bytes(module, circuits, chain)
/// class      support
/// mutation   none
/// domain     circuits are the verifier preparations of chain.circuits() in order. module serves the public columns
/// ensures    bounds verification arena usage for any proof
/// test       test_vhe_verify_refusals, test_vhe_session_coins
/// ```
///
/// ```text
/// op         vhe_verify(module, circuits, bindings, anchors, proof, arena, scratch)
/// class      basis
/// mutation   none
/// definition let chain = bindings.chain(). Ok(()) when proof proves that bindings extend to an assignment of every block of chain that satisfies its circuit and every wire, whose anchored values are the columns anchors open to, each of the law of its anchor, and, of every block with coins, that proof.tags() holds its tag and its sampled values are the draws of the seeds of its coins, as vhe_session_coins defines them on those columns, on the sequence number chain states and on the private values of the assignment, and when the masks of every block with coins are the draws of its tag: mask j of its circuit, of precision k on a value of radix width base2k, what the j-th vec_znx_fill_uniform_source(base2k, k) of module writes, in the ring of the block, from one module.public_mask_source(tag)
/// domain     module: serves every column bindings hold and supports ChaCha8 when a block with coins has masks; circuits: the circuits of chain, in order, as the verifier prepared them; bindings: those of the chain the verifier rendered, holding its public values; anchors: one per anchor of chain, which the verifier trusts, each of the proof system, to the layouts of the operand it stands for and of the law of its role; proof: any proof, trusted or not
/// requires   scratch >= vhe_verify_tmp_bytes(module, circuits, chain); arena.bytes() >= vhe_verify_arena_bytes(module, circuits, chain)
/// ensures    never panics on the content of proof, and panics on its other inputs before it reads proof; errors in the order of proof_header_check, System, Kind, Circuit, then Anchor for claims that do not name anchors, then Malformed for tags that are not one per block with coins, then Rejected for a mask of a block with coins that is not the draw of its tag, then, as the proof system reads the payload, Malformed for bytes it cannot read or Rejected for bytes that do not prove the statement, whichever it meets first, and a payload with bytes past those the proof system reads is refused with Malformed or Rejected; a proof of the same blocks under other sequence numbers is of another chain; the masks of a block without coins are of any content
/// test       test_vhe_verify_encryption, test_vhe_verify_circuit, test_vhe_verify_forwarded_input, test_vhe_verify_anchored_keys, test_vhe_session_feed_block_keys, test_vhe_session_feed_wired_blocks, test_vhe_session_feed_graph, test_vhe_verify_mapped_wires, test_vhe_verify_mapped_wire_overflow, test_vhe_session_coins, test_vhe_session_coins_both_rings, test_vhe_verify_public_binding, test_vhe_verify_refusals, test_vhe_session_operand_refusals, test_vhe_session_feed_degree_refusals, test_vhe_verify_embedded_degrees, test_vhe_verify_digits, test_vhe_verify_signed_permutations, test_vhe_verify_wide_columns
/// ```
pub trait VHEVerify<P: ProverBackend, BE: Backend> {
    /// Scratch required to verify a proof of `chain`.
    fn vhe_verify_tmp_bytes(&self, module: &Module<BE>, circuits: &[&VerifierCircuitPrepared<P>], chain: &CircuitChain) -> usize;

    /// Bytes of proof arena required to verify a proof of `chain`.
    fn vhe_verify_arena_bytes(
        &self,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<P>],
        chain: &CircuitChain,
    ) -> usize;

    /// Checks that `proof` proves the chain of `bindings` on the public values they hold, relative to `anchors`.
    ///
    /// The verifier renders the chain and prepares its circuits itself, and supplies anchors it obtained and
    /// checked with [`VHEAnchorVerify::vhe_anchor_verify`]: a proof names its chain and its anchors by digest only.
    /// It holds each external source once, even if a wire also carries it to a later block.
    ///
    /// # Errors
    ///
    /// A [`VHEError`](crate::error::VHEError), in the order of the contract.
    ///
    /// # Panics
    ///
    /// Before any byte of `proof` is read, in this order: on circuits
    /// [`assert_verifier_circuits`](crate::oep::assert_verifier_circuits) refuses, on anchors
    /// [`assert_verifier_anchors`](crate::oep::assert_verifier_anchors) refuses, if a held column exceeds the module
    /// degree, if a block with coins has masks and the module cannot open their ChaCha8 source
    /// ([`assert_mask_source`](crate::oep::assert_mask_source)), or if the scratch or arena is too small. The panic
    /// does not depend on the proof.
    #[allow(clippy::too_many_arguments)]
    fn vhe_verify(
        &self,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<P>],
        bindings: &ChainBindings<'_, BE>,
        anchors: &[&Anchor],
        proof: &Proof,
        arena: &mut ProofArena<P>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;
}
