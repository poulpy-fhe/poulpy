use poulpy_hal::layouts::{Backend, BigWord, Data, Ring, VecZnx, VecZnxBig, ZnxWord};

use crate::{
    api::{ProofArenaAlloc, ProverNew, VerifierNew},
    layouts::{CircuitChain, CircuitChainBlock, CircuitChainOperand, CircuitValue, CircuitValueKind, Digest, RingCircuit},
};

/// A value that holds secrets and erases them on request.
///
/// The owner of a secret holder erases it through this trait when it drops or overwrites it, whatever the holder
/// is made of. A move copies the bytes a value holds inline and leaves them at the place it left, where no `wipe`
/// reaches them. The handles move the state of an [`Opening`](crate::layouts::Opening), of a [`ProofArena`] and of
/// a [`ProverSession`] by value, so such a state keeps its secret bytes behind an owned allocation, on the heap, in
/// an arena or on a device, which a move does not copy.
pub trait Wipe {
    /// Overwrites every secret the value holds, in host memory or on a device, with stores the compiler cannot
    /// remove, so that none can be read from memory the value owns or has released. The value remains valid to
    /// drop and safe to wipe again. Reusable storage can be filled after wiping.
    fn wipe(&mut self);
}

/// A value that holds nothing.
impl Wipe for () {
    fn wipe(&mut self) {}
}

/// What a session of a proof system is fed of a node that rounds a product, beside the values of its block: what its
/// proof of the rounding is made from.
///
/// The product of a node is rounded from its accumulator ([`Circuit::accumulator`](crate::layouts::Circuit::accumulator)), a sum no proof system
/// computes: the computation being proven rounds it, and hands the sum or the carry of its rounding to the tap of
/// its run ([`Trace::run`](crate::layouts::Trace::run)), which keeps it in a [`Trace`](crate::layouts::Trace). It is
/// also what a trace keeps of each such node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rounding {
    /// Nothing: the proof system proves a rounding from the values of the block. A trace then keeps the internal
    /// value a node that rounds a product writes, and nothing of one that writes an operand.
    Values,
    /// The accumulator of the node: the sum, before its rounding, limb for limb.
    Sum,
    /// The carry of the node, a few limbs in place of the sum: the quotient of its rounding
    /// ([`CircuitChain::quotient`]) and, when the rounding drops bits, its remainder
    /// ([`Circuit::remainder`](crate::layouts::Circuit::remainder)).
    Carry,
}

impl Rounding {
    /// Whether a session is fed something of a node that rounds a product, beside the values of its block.
    pub const fn needs_witness(self) -> bool {
        !matches!(self, Self::Values)
    }
}

/// What a public anchor discloses about the columns in addition to its law and layouts.
/// This is independent of what proofs disclose ([`ProverBackend::ZERO_KNOWLEDGE`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AnchorDisclosure {
    /// Only the law and layouts are public. Fresh commitments hide equality of the columns.
    Hiding,
    /// The anchor exposes a deterministic hash. Equal columns at the same layout can be linked
    /// across commitments, and a verifier can test guesses of the columns.
    DeterministicHash,
    /// The verifier may see the columns themselves, as in a transparent proof oracle.
    PublicColumns,
}

/// A proof system and one implementation of it, as a [`Backend`](poulpy_hal::layouts::Backend) is one
/// implementation of the arithmetic.
///
/// Implementations sharing a [`WIRE_TAG`](Self::WIRE_TAG) are implementations of one proof system: from the same
/// inputs and seeds they write the same proofs and anchors, byte for byte, and they accept the same ones.
pub trait ProverBackend: Sized + Send + Sync + 'static {
    /// Number naming the proof system in a serialized proof or anchor, a stable part of their formats.
    const WIRE_TAG: u32;

    /// What a session receives for each node that rounds a product, in addition to the values of the block.
    const ROUNDING: Rounding;

    /// Disclosure of this system's anchors. Assume public columns unless the backend promises more.
    const ANCHOR_DISCLOSURE: AnchorDisclosure = AnchorDisclosure::PublicColumns;

    /// Whether a proof of the system reveals nothing of the secret values of its chain beyond the statement.
    /// [`ProverSession::from_data`] requires zero knowledge if any block takes a secret key, a private value
    /// or a sampled value. Only transparent test systems are exempt. Unused circuit definitions contribute no inputs.
    const ZERO_KNOWLEDGE: bool;

    /// Set only by a transparent proof system built for tests, whose proofs hold its values in the clear. Such a system
    /// proves chains with a secret input though it is not zero-knowledge ([`Self::ZERO_KNOWLEDGE`]), may keep its
    /// working memory on the heap, and derives coins with no pseudorandomness. A system meant for use leaves it `false`.
    #[doc(hidden)]
    const TRANSPARENT_TEST_SYSTEM: bool = false;

    /// Parameters of the proof system that a handle is built from.
    type Params;
    /// State of a [`Prover`], built whole at construction.
    type ProverHandle: Send + Sync + 'static;
    /// State of a [`Verifier`], built whole at construction.
    type VerifierHandle: Send + Sync + 'static;
    /// What a prover precomputes from a circuit.
    type ProverCircuit: Send + Sync + 'static;
    /// What a verifier precomputes from a circuit.
    type VerifierCircuit: Send + Sync + 'static;
    /// What a prover keeps of an anchor, the state of an [`Opening`](crate::layouts::Opening). Its default is the
    /// value a commitment overwrites. The handles move it: its secret bytes sit behind an owned allocation ([`Wipe`]).
    type Opening: Default + Wipe + Send + Sync + 'static;
    /// Working memory of the proof system, on the host or on the device it runs on, the state of a
    /// [`ProofArena`]. Its erasure is of what the operations wrote in it. The handles move it: what it holds of a
    /// secret sits behind an owned allocation ([`Wipe`]).
    type Arena: Wipe + Send + 'static;
    /// What a prover holds of a proof in progress, on the host or on the device it runs on: the state of a
    /// [`ProverSession`]. The handles move it: its secret bytes sit behind an owned allocation ([`Wipe`]).
    type Session: Wipe + Send + 'static;
}

/// Panics unless the proof system `P` may prove `chain`: a chain with a secret input needs a zero-knowledge system,
/// or a transparent one built for tests ([`ProverBackend::ZERO_KNOWLEDGE`]).
pub(crate) fn assert_zero_knowledge<P: ProverBackend>(chain: &CircuitChain) {
    assert!(
        P::ZERO_KNOWLEDGE || P::TRANSPARENT_TEST_SYSTEM || (0..chain.blocks().len()).all(|i| !chain.circuit(i).secret()),
        "a proof system that is not zero-knowledge is opened on a chain with a secret input"
    );
}

/// Working memory of the proof system `P`, the counterpart of
/// [`ScratchOwned`](poulpy_hal::layouts::ScratchOwned) for what a proof system computes outside the arithmetic
/// backend.
///
/// The caller allocates the maximum byte count returned by the `_arena_bytes` queries of the operations that will share
/// the arena, and lends it to one operation at a time. It lives where the proof backend runs, on the host or on a
/// device, and what an operation leaves in it is not secret: an operation erases what it wrote of a secret before it
/// returns, and a session, which works in its arena for as long as it lives, erases it when it is dropped.
pub struct ProofArena<P: ProverBackend> {
    bytes: usize,
    data: P::Arena,
}

impl<P: ProverBackend> Drop for ProofArena<P> {
    fn drop(&mut self) {
        self.data.wipe();
    }
}

impl<P: ProverBackend> ProofArena<P> {
    /// Returns working memory of `bytes` bytes for the proof system.
    pub fn alloc(bytes: usize) -> Self
    where
        Self: ProofArenaAlloc<P>,
    {
        ProofArenaAlloc::proof_arena_alloc(bytes)
    }

    /// An arena of `bytes` bytes owning the memory `data`, which its backend allocated.
    pub fn from_data(bytes: usize, data: P::Arena) -> Self {
        Self { bytes, data }
    }

    /// Bytes the arena was allocated with.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Checks the byte count promised by the caller before borrowing backend storage.
    /// Alignment padding does not count towards the query.
    ///
    /// # Panics
    ///
    /// If the arena is smaller than the operation requires.
    pub fn assert_capacity(&self, required: usize) {
        assert!(
            self.bytes >= required,
            "the proof arena is smaller than the operation requires"
        );
    }

    /// The backend's memory.
    pub fn data_mut(&mut self) -> &mut P::Arena {
        &mut self.data
    }
}

/// The handle proving operations are dispatched through, the counterpart of
/// [`Module`](poulpy_hal::layouts::Module) for the proving side of the proof system `P`.
///
/// It is immutable and owned by the caller.
pub struct Prover<P: ProverBackend> {
    handle: P::ProverHandle,
}

impl<P: ProverBackend> Prover<P> {
    /// Returns the prover of the proof system at `params`.
    pub fn new(params: &P::Params) -> Self
    where
        Self: ProverNew<P>,
    {
        ProverNew::prover_new(params)
    }

    /// A prover owning the state `handle`, which its backend built.
    pub fn from_handle(handle: P::ProverHandle) -> Self {
        Self { handle }
    }

    /// The backend's state.
    pub fn handle(&self) -> &P::ProverHandle {
        &self.handle
    }
}

/// The handle verifying operations are dispatched through, the counterpart of
/// [`Module`](poulpy_hal::layouts::Module) for the verifying side of the proof system `P`.
///
/// It is immutable, owned by the caller, and holds none of the prover's state.
pub struct Verifier<P: ProverBackend> {
    handle: P::VerifierHandle,
}

impl<P: ProverBackend> Verifier<P> {
    /// Returns the verifier of the proof system at `params`.
    pub fn new(params: &P::Params) -> Self
    where
        Self: VerifierNew<P>,
    {
        VerifierNew::verifier_new(params)
    }

    /// A verifier owning the state `handle`, which its backend built.
    pub fn from_handle(handle: P::VerifierHandle) -> Self {
        Self { handle }
    }

    /// The backend's state.
    pub fn handle(&self) -> &P::VerifierHandle {
        &self.handle
    }
}

/// A circuit prepared by a [`Prover`]: the circuit, its digest and what the proof system precomputed to prove
/// it. It stays with the backend that made it and does not serialize.
pub struct ProverCircuitPrepared<P: ProverBackend> {
    circuit: RingCircuit,
    digest: Digest,
    data: P::ProverCircuit,
}

impl<P: ProverBackend> ProverCircuitPrepared<P> {
    /// The prepared form of `circuit`, which its backend built with the digest it names the circuit by.
    pub fn from_data(circuit: impl Into<RingCircuit>, digest: Digest, data: P::ProverCircuit) -> Self {
        let circuit = circuit.into();
        Self { circuit, digest, data }
    }

    /// The circuit supplied at preparation.
    pub fn circuit(&self) -> &RingCircuit {
        &self.circuit
    }

    /// Digest of the prepared circuit.
    pub fn digest(&self) -> &Digest {
        &self.digest
    }

    /// The backend's precomputation.
    pub fn data(&self) -> &P::ProverCircuit {
        &self.data
    }
}

/// A circuit prepared by a [`Verifier`]: the circuit, its digest and what the proof system precomputed to
/// verify proofs of it. It stays with the backend that made it and does not serialize.
pub struct VerifierCircuitPrepared<P: ProverBackend> {
    circuit: RingCircuit,
    digest: Digest,
    data: P::VerifierCircuit,
}

impl<P: ProverBackend> VerifierCircuitPrepared<P> {
    /// The prepared form of `circuit`, which its backend built with the digest it names the circuit by.
    pub fn from_data(circuit: impl Into<RingCircuit>, digest: Digest, data: P::VerifierCircuit) -> Self {
        let circuit = circuit.into();
        Self { circuit, digest, data }
    }

    /// The circuit supplied at preparation.
    pub fn circuit(&self) -> &RingCircuit {
        &self.circuit
    }

    /// Digest of the prepared circuit.
    pub fn digest(&self) -> &Digest {
        &self.digest
    }

    /// The backend's precomputation.
    pub fn data(&self) -> &P::VerifierCircuit {
        &self.data
    }
}

/// A proof in progress over an ordered chain of circuits.
///
/// The session has no ring: each block is of the ring of its circuit, and takes columns of that ring alone.
///
/// Applications use [`Self::block`], [`Self::needs_value`] and [`Self::needs_product`] to decide
/// what to supply through [`VHESessionFeed`](crate::api::VHESessionFeed) after derivation.
/// The `pending*` methods list outstanding feeds.
///
/// Backend authors construct the session with [`Self::from_data`], call [`Self::drain_complete`]
/// at opening and use [`Self::record_feed`] to sequence acceptance, recording and completion.
/// [`Self::parts_mut`] provides simultaneous access to backend state and the proof arena.
///
/// The session proves the blocks of its chain in order, and waits only for what the block in progress lacks: its
/// values, as the computation being proven produced them, those the nodes write included, less the ones a wire brings
/// from a block before, the columns of the keys and of the constants the session already holds, and the anchored ones.
/// An anchored value is never fed: the [`Opening`](crate::layouts::Opening) the session was opened with supplies its
/// columns. Concurrent sessions may each hold their own copy. A proof system evaluates no circuit: what lies between
/// the operands of a block is fed as any value, by hand or by
/// [`vhe_session_derive`](crate::api::VHESessionDerive::vhe_session_derive), which computes it on the arithmetic
/// backend. When the block lacks no value it is complete: the prover proves it, absorbing the proof of the blocks
/// before, and the session waits for the values of the next. It can absorb that proof while it waits, and keeps of the
/// blocks it proved the values a later block takes ([`CircuitChain::live`] lists wire sources only). Shared keys and
/// constants are retained separately. [`pending`](Self::pending) names what it waits for. Closing the session after its
/// last block gives the proof of the chain.
///
/// A session of a proof system that asks for more than the values ([`ProverBackend::ROUNDING`]) also waits, per
/// block, for the accumulator or for the carry of each node that rounds a product:
/// [`pending_accumulators`](Self::pending_accumulators) and [`pending_carries`](Self::pending_carries) name them,
/// and the block is complete when it lacks neither a value, nor an accumulator, nor a carry.
///
/// This bookkeeping orders the work of a proof system and is not a memory-safety invariant: safe code can change it,
/// so a backend validates its own state before unsafe access, as the Safety text of
/// [`VHESessionImpl`](crate::oep::VHESessionImpl) requires.
///
/// The prover may run on another device than the arithmetic: feeding moves a column there and returns, and only
/// closing the session waits for the proof. The session borrows its prepared circuits, its chain and the arena it
/// works in, and is secret: it has no `Debug`, does not serialize, and its state and its arena are erased with
/// [`Wipe::wipe`] when it is dropped.
pub struct ProverSession<'a, P: ProverBackend> {
    circuits: &'a [&'a ProverCircuitPrepared<P>],
    chain: &'a CircuitChain,
    arena: &'a mut ProofArena<P>,
    /// The block in progress: the blocks before it are complete.
    block: usize,
    /// Per value of the block in progress, whether the session holds it.
    fed: Vec<bool>,
    remaining: usize,
    /// Per node of the block in progress, whether the session holds what its proof system asks of it, its
    /// accumulator or its carry, or waits for neither.
    summed: Vec<bool>,
    /// Per value of the block in progress the blocks share, its index in `shared`, as
    /// [`CircuitChain::shared_columns`] gives it.
    slots: Vec<Option<usize>>,
    /// Per column of the keys of the chain, then of its constants, then of its secrets, whether the session was
    /// fed it.
    shared: Vec<bool>,
    data: P::Session,
}

impl<'a, P: ProverBackend> ProverSession<'a, P> {
    /// A session on `chain`, whose circuits are prepared as `circuits`, working in `arena` and owning the backend state
    /// `data`. If the chain is refused, the constructor wipes `data` and leaves `arena` unchanged.
    /// Call [`Self::drain_complete`] to finalize any leading blocks with no pending feeds.
    /// Then [`Self::pending`] lists the values still required by the block in progress.
    ///
    /// # Panics
    ///
    /// If `P` fails the [secret input check](ProverBackend::ZERO_KNOWLEDGE) for this chain. Every session
    /// is built here, so no proof system skips this check of [`assert_session_operands`](crate::oep::assert_session_operands).
    pub fn from_data(
        circuits: &'a [&'a ProverCircuitPrepared<P>],
        chain: &'a CircuitChain,
        arena: &'a mut ProofArena<P>,
        data: P::Session,
    ) -> Self {
        // The constructor owns the state before it can claim the caller's arena.
        struct Guard<T: Wipe>(Option<T>);

        impl<T: Wipe> Drop for Guard<T> {
            fn drop(&mut self) {
                if let Some(data) = &mut self.0 {
                    data.wipe();
                }
            }
        }

        let mut guard = Guard(Some(data));
        assert_zero_knowledge::<P>(chain);
        let columns = |operands: &[CircuitChainOperand]| operands.iter().map(|operand| operand.layouts.len()).sum::<usize>();
        let values = chain.circuits().iter().map(|c| c.values().len()).max().unwrap_or(0);
        let nodes = chain.circuits().iter().map(|c| c.nodes().len()).max().unwrap_or(0);
        let mut session = Self {
            circuits,
            chain,
            arena,
            block: 0,
            fed: Vec::with_capacity(values),
            remaining: 0,
            summed: Vec::with_capacity(nodes),
            slots: Vec::with_capacity(values),
            shared: vec![false; columns(chain.keys()) + columns(chain.constants()) + columns(chain.secrets())],
            data: guard.0.take().expect("missing session state"),
        };
        session.begin();
        session
    }

    /// Sets what the block in progress waits for: its values that no wire brings, that are not anchored and that
    /// are no column of a key or of a constant the session was fed, and the accumulators or the carries its proof
    /// system asks for.
    fn begin(&mut self) {
        self.fed.clear();
        self.summed.clear();
        self.slots.clear();
        if self.block == self.chain.blocks().len() {
            return;
        }
        let circuit = self.chain.circuit(self.block);
        self.summed.extend(
            circuit
                .nodes()
                .iter()
                .map(|node| !P::ROUNDING.needs_witness() || !node.has_product()),
        );
        self.chain.fill_shared_columns(self.block, &mut self.slots);
        self.fed.extend(circuit.values().iter().zip(&self.slots).map(|(value, slot)| {
            matches!(value.kind, CircuitValueKind::Anchored { .. }) || slot.is_some_and(|s| self.shared[s])
        }));
        for (wire, _) in self.chain.blocks()[self.block].incoming() {
            self.fed[wire.to] = true;
        }
        self.remaining = self.fed.iter().chain(&self.summed).filter(|held| !**held).count();
    }

    fn next_block(&mut self) {
        self.block += 1;
        self.begin();
    }

    /// Finalize consecutive blocks with no pending feeds. Call this after opening the session
    /// with `|s| complete(s, s.block())`. Each callback runs before advancing past its block.
    /// On subsequent feeds, [`Self::record_feed`] drains these blocks after finalizing the just-fed block.
    pub fn drain_complete(&mut self, mut complete: impl FnMut(&mut Self)) {
        while self.block < self.chain.blocks().len() && self.remaining == 0 {
            complete(self);
            self.next_block();
        }
    }

    /// Accept and record one feed, then finalize every block it completes in order.
    ///
    /// After the degree and storage checks of [`VHESessionFeedImpl`](crate::oep::VHESessionFeedImpl),
    /// return the result of one `accept*` call from `accept`, for example `|s| s.accept(value, a, col)`.
    /// Use the supplied block index in `record` and `complete` because [`Self::block`] may already have
    /// advanced. Neither callback should feed or advance the session. When the feed completes its
    /// block, `complete` runs for that block first, then for each following block with no pending feeds.
    ///
    /// # Panics
    ///
    /// A refused feed panics before either callback runs. A panic in either callback leaves
    /// the feed accepted and may leave backend state incomplete. Discard the session in that case.
    pub fn record_feed(
        &mut self,
        accept: impl FnOnce(&mut Self) -> bool,
        record: impl FnOnce(&mut Self, usize),
        mut complete: impl FnMut(&mut Self, usize),
    ) {
        let block = self.block;
        let finished = accept(self);
        record(self, block);
        if finished {
            complete(self, block);
            self.drain_complete(|session| complete(session, session.block()));
        }
    }

    /// The prepared circuits of the chain, in the order of [`CircuitChain::circuits`].
    pub fn circuits(&self) -> &'a [&'a ProverCircuitPrepared<P>] {
        self.circuits
    }

    /// The statement this session was opened on.
    pub fn chain(&self) -> &'a CircuitChain {
        self.chain
    }

    /// The block in progress, which is the number of complete blocks: the number of blocks of the chain once the
    /// last is complete.
    pub fn block(&self) -> usize {
        self.block
    }

    /// Whether value `value` of block `block` still needs a feed: false once the session is past `block`. A feed can
    /// complete the block and advance the session, so a derivation asks about the block it started with.
    ///
    /// # Panics
    ///
    /// If `block` is the block in progress and `value` is not a value of its circuit.
    pub fn needs_value(&self, block: usize, value: usize) -> bool {
        self.block == block
            && !*self
                .fed
                .get(value)
                .expect("a session is asked about a value its block in progress does not have")
    }

    /// Whether node `node` of block `block` still needs its accumulator or its carry, as [`Self::needs_value`].
    ///
    /// # Panics
    ///
    /// If `block` is the block in progress and `node` is not a node of its circuit.
    pub fn needs_product(&self, block: usize, node: usize) -> bool {
        self.block == block
            && !*self
                .summed
                .get(node)
                .expect("a session is asked about a node its block in progress does not have")
    }

    /// The values of the block in progress the session waits for, in the order of its circuit: none once the last
    /// block is complete.
    pub fn pending(&self) -> Vec<usize> {
        (0..self.fed.len()).filter(|&value| !self.fed[value]).collect()
    }

    /// The nodes of the block in progress whose accumulator the session waits for, in the order of its circuit:
    /// none for a proof system that asks for none, and none once the last block is complete.
    pub fn pending_accumulators(&self) -> Vec<usize> {
        self.pending_as(Rounding::Sum)
    }

    /// The nodes of the block in progress whose carry the session waits for, in the order of its circuit: none for
    /// a proof system that asks for none, and none once the last block is complete.
    pub fn pending_carries(&self) -> Vec<usize> {
        self.pending_as(Rounding::Carry)
    }

    fn pending_as(&self, rounding: Rounding) -> Vec<usize> {
        let waited = |node: &usize| P::ROUNDING == rounding && !self.summed[*node];
        (0..self.summed.len()).filter(waited).collect()
    }

    /// Records that the accumulator of node `node` of the block in progress is fed column `a_col` of `a`, and
    /// returns whether the block is then complete.
    ///
    /// Every implementation of `vhe_session_feed_accumulator` calls it before its first write.
    ///
    /// # Panics
    ///
    /// Unless `node` is a node of the block in progress whose accumulator the session waits for, and the column
    /// has the ring of the block, the degree and at least the limbs of
    /// [`Circuit::accumulator`](crate::layouts::Circuit::accumulator), which are read first.
    pub fn accept_accumulator<D: Data, W: BigWord, B: Backend<BigWord = W>, Rg: Ring>(
        &mut self,
        node: usize,
        a: &VecZnxBig<D, W, B, Rg>,
        a_col: usize,
    ) -> bool {
        self.accept_accumulator_column::<Rg>(node, a_col, a.cols(), a.n(), Some(a.size()))
    }

    /// Accepts a raw accumulator whose absent logical limbs are implicitly zero.
    /// Implementations of `vhe_session_feed_accumulator_at` call this before writing
    /// and use [`crate::oep::accumulator_window`] to align the raw limbs.
    ///
    /// # Panics
    ///
    /// Unless the session waits for this node's accumulator and the source column
    /// exists in the ring of the block at the accumulator's degree.
    pub fn accept_padded_accumulator<D: Data, W: BigWord, B: Backend<BigWord = W>, Rg: Ring>(
        &mut self,
        node: usize,
        a: &VecZnxBig<D, W, B, Rg>,
        a_col: usize,
    ) -> bool {
        self.accept_accumulator_column::<Rg>(node, a_col, a.cols(), a.n(), None)
    }

    /// Refuses a column of the ring `Rg` for a block of the other.
    fn assert_ring<Rg: Ring>(&self) {
        assert!(
            self.chain.circuit(self.block).ring() == Rg::WIRE_TAG,
            "a session is fed a column of another ring than its block in progress"
        );
    }

    fn accept_accumulator_column<Rg: Ring>(
        &mut self,
        node: usize,
        col: usize,
        cols: usize,
        n: usize,
        width: Option<usize>,
    ) -> bool {
        assert!(
            P::ROUNDING == Rounding::Sum && node < self.summed.len() && !self.summed[node],
            "a session is fed an accumulator it does not wait for"
        );
        self.assert_ring::<Rg>();
        assert!(
            self.chain
                .circuit(self.block)
                .accumulator(node)
                .is_some_and(|layout| { col < cols && n == layout.n && width.is_none_or(|size| size >= layout.size) }),
            "a session is fed a column that does not hold the accumulator of its node"
        );
        self.summed[node] = true;
        self.advance()
    }

    /// Records that the carry of node `node` of the block in progress is fed column `quotient_col` of `quotient`
    /// and, when its rounding drops bits, column `remainder.1` of `remainder.0`, and returns whether the block is
    /// then complete.
    ///
    /// Every implementation of `vhe_session_feed_carry` calls it before its first write.
    ///
    /// # Panics
    ///
    /// Unless `node` is a node of the block in progress whose carry the session waits for, the columns are of the ring
    /// of the block, the first is at the layout of [`CircuitChain::quotient`], and the second at that of
    /// [`Circuit::remainder`](crate::layouts::Circuit::remainder), given exactly when the node has one: the layouts are
    /// read first.
    pub fn accept_carry<D: Data, E: Data, W: ZnxWord, Rg: Ring>(
        &mut self,
        node: usize,
        quotient: &VecZnx<D, W, Rg>,
        quotient_col: usize,
        remainder: Option<(&VecZnx<E, W, Rg>, usize)>,
    ) -> bool {
        assert!(
            P::ROUNDING == Rounding::Carry && node < self.summed.len() && !self.summed[node],
            "a session is fed a carry it does not wait for"
        );
        self.assert_ring::<Rg>();
        let circuit = self.chain.circuit(self.block);
        let layout = self.chain.quotient(self.block, node);
        assert!(
            layout.is_some_and(|layout| {
                quotient_col < quotient.cols() && quotient.n() == layout.n && quotient.size() == layout.size
            }),
            "a session is fed a column that is not at the layout of the quotient of its node"
        );
        let fits = match (circuit.remainder(node), remainder) {
            (Some(layout), Some((a, a_col))) => a_col < a.cols() && a.n() == layout.n && a.size() == layout.size,
            (None, None) => true,
            _ => false,
        };
        assert!(
            fits,
            "a session is fed a remainder its node does not have, none for a node that has one, or one off its layout"
        );
        self.summed[node] = true;
        self.advance()
    }

    /// Records that value `value` of the block in progress is fed column `a_col` of `a`, and returns whether the
    /// block is then complete: the session then waits for the values of the next block.
    ///
    /// Every implementation of `vhe_session_feed` calls it before its first write.
    ///
    /// # Panics
    ///
    /// Unless `value` is a value of the block in progress the session waits for, so not an
    /// [`Anchored`](CircuitValueKind::Anchored) one, that is not [`Sampled`](CircuitValueKind::Sampled), and the
    /// column is of the ring of the block and at its layout, in this order.
    pub fn accept<D: Data, W: ZnxWord, Rg: Ring>(&mut self, value: usize, a: &VecZnx<D, W, Rg>, a_col: usize) -> bool {
        self.accept_as(value, a, a_col, false)
    }

    /// As [`accept`](Self::accept), for a value fed with the seed it was drawn from.
    ///
    /// Every implementation of `vhe_session_feed_sampled` calls it before its first write.
    ///
    /// # Panics
    ///
    /// Unless `value` is a [`Sampled`](CircuitValueKind::Sampled) value of the block in progress the session waits
    /// for and the column is of the ring of the block and at its layout, in this order.
    pub fn accept_sampled<D: Data, W: ZnxWord, Rg: Ring>(&mut self, value: usize, a: &VecZnx<D, W, Rg>, a_col: usize) -> bool {
        self.accept_as(value, a, a_col, true)
    }

    fn accept_as<D: Data, W: ZnxWord, Rg: Ring>(
        &mut self,
        value: usize,
        a: &VecZnx<D, W, Rg>,
        a_col: usize,
        sampled: bool,
    ) -> bool {
        assert!(
            value < self.fed.len(),
            "a session is fed a value its block in progress does not have"
        );
        assert!(
            !self.fed[value],
            "a session is fed a value it holds: one it was fed, one a wire brings or an anchored one"
        );
        let CircuitValue { layout, kind } = self.chain.circuit(self.block).values()[value];
        assert!(
            matches!(kind, CircuitValueKind::Sampled { .. }) == sampled,
            "a session is fed a sampled value without its seed, or a seed with a value that is not sampled"
        );
        self.assert_ring::<Rg>();
        assert!(
            a_col < a.cols() && a.n() == layout.n && a.size() == layout.size,
            "a session is fed a column that is not at the layout of its value"
        );
        self.fed[value] = true;
        if let Some(slot) = self.slots[value] {
            self.shared[slot] = true;
        }
        self.advance()
    }

    /// Moves to the next block when the block in progress lacks neither a value, nor an accumulator, nor a carry,
    /// and returns whether it did.
    fn advance(&mut self) -> bool {
        self.remaining -= 1;
        if self.remaining != 0 {
            return false;
        }
        self.next_block();
        true
    }

    /// Panics unless the coins of the block in progress can be derived: it has coins, and the session holds every
    /// [`Private`](CircuitValueKind::Private) value of its circuit.
    ///
    /// Every implementation of `vhe_session_coins` calls it before its first write.
    pub fn assert_coins(&self) {
        let coined = |block: &CircuitChainBlock| block.coins.is_some();
        assert!(
            self.chain.blocks().get(self.block).is_some_and(coined),
            "a session derives the coins of a block that has none"
        );
        let mut values = self.chain.circuit(self.block).values().iter().zip(&self.fed);
        assert!(
            values.all(|(value, held)| *held || !matches!(value.kind, CircuitValueKind::Private { .. })),
            "a session derives the coins of a block before it holds its private inputs"
        );
    }

    /// Panics unless the session can be closed: the last block of its chain is complete.
    ///
    /// Every implementation of `vhe_session_finish` calls it before its first write.
    pub fn assert_complete(&self) {
        assert!(
            self.block == self.chain.blocks().len(),
            "a session is closed before the last block of its chain is complete"
        );
    }

    /// The backend's state.
    pub fn data(&self) -> &P::Session {
        &self.data
    }

    /// The backend's state, mutably.
    pub fn data_mut(&mut self) -> &mut P::Session {
        &mut self.data
    }

    /// The arena the session works in.
    pub fn arena_mut(&mut self) -> &mut ProofArena<P> {
        self.arena
    }

    /// The backend's state and the arena the session works in, both mutably.
    pub fn parts_mut(&mut self) -> (&mut P::Session, &mut ProofArena<P>) {
        (&mut self.data, self.arena)
    }
}

impl<P: ProverBackend> Drop for ProverSession<'_, P> {
    fn drop(&mut self) {
        self.data.wipe();
        self.arena.data.wipe();
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, panic::catch_unwind};

    use poulpy_hal::{
        layouts::{HostBytesBackend, Standard, VecZnxOwned, VecZnxShape, vec_znx_alloc_zeroed, vec_znx_backend_ref},
        prng::PRNGId,
    };

    use super::*;
    use crate::layouts::{
        Circuit, CircuitChainBlock, CircuitFactor, CircuitMask, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitOutput,
        CircuitTerm, CircuitValue, CircuitValueKind, CircuitValueLayout, CircuitWire,
    };
    use crate::{
        oep::assert_session_operands,
        test_suite::{assert_refusal, assert_session_refusal, refusal},
    };

    const UNFINISHED: &str = "a session is closed before the last block of its chain is complete";
    const NO_VALUE: &str = "a session is fed a value its block in progress does not have";
    const HELD: &str = "a session is fed a value it holds: one it was fed, one a wire brings or an anchored one";
    const OFF_LAYOUT: &str = "a session is fed a column that is not at the layout of its value";
    const NOT_SAMPLED: &str = "a session is fed a sampled value without its seed, or a seed with a value that is not sampled";
    const NO_ACCUMULATOR: &str = "a session is fed an accumulator it does not wait for";
    const NO_CARRY: &str = "a session is fed a carry it does not wait for";

    thread_local! {
        /// Number of session states the test of this thread erased so far.
        static WIPED: Cell<usize> = const { Cell::new(0) };
        static ARENA_WIPES: Cell<usize> = const { Cell::new(0) };
    }

    /// A proof system whose session counts its erasures.
    struct Counting;

    struct CountingSession;

    impl Wipe for CountingSession {
        fn wipe(&mut self) {
            WIPED.set(WIPED.get() + 1);
        }
    }

    /// A proof system whose arena holds what its session wrote, until it is erased.
    struct Keeping;

    struct KeepingArena(Vec<u8>);

    impl Wipe for KeepingArena {
        fn wipe(&mut self) {
            self.0.fill(0);
            ARENA_WIPES.set(ARENA_WIPES.get() + 1);
        }
    }

    impl ProverBackend for Keeping {
        const WIRE_TAG: u32 = 3;
        const ROUNDING: Rounding = Rounding::Values;
        const ZERO_KNOWLEDGE: bool = false;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = ();
        type Arena = KeepingArena;
        type Session = KeepingSession;
    }

    struct KeepingSession(u8);

    impl Wipe for KeepingSession {
        fn wipe(&mut self) {
            self.0 = 0;
            WIPED.set(WIPED.get() + 1);
        }
    }

    /// The same proof system, asking for accumulators.
    struct Accumulating;

    impl ProverBackend for Accumulating {
        const WIRE_TAG: u32 = 1;
        const ROUNDING: Rounding = Rounding::Sum;
        const ZERO_KNOWLEDGE: bool = false;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = ();
        type Arena = ();
        type Session = CountingSession;
    }

    /// The same proof system, asking for carries.
    struct Carrying;

    impl ProverBackend for Carrying {
        const WIRE_TAG: u32 = 2;
        const ROUNDING: Rounding = Rounding::Carry;
        const ZERO_KNOWLEDGE: bool = false;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = ();
        type Arena = ();
        type Session = CountingSession;
    }

    impl ProverBackend for Counting {
        const WIRE_TAG: u32 = 0;
        const ROUNDING: Rounding = Rounding::Values;
        const ZERO_KNOWLEDGE: bool = false;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = ();
        type Arena = ();
        type Session = CountingSession;
    }

    /// An input, a key of two limbs and an output, `v2 = canon(v0 * v1)`.
    fn circuit() -> Circuit {
        circuit_with(CircuitValueKind::Public)
    }

    /// As [`circuit`], its key of kind `key`.
    fn circuit_with(key: CircuitValueKind) -> Circuit {
        let value = |size: usize| CircuitValue {
            layout: CircuitValueLayout { n: 8, base2k: 12, size },
            kind: if size == 2 { key } else { CircuitValueKind::Public },
        };
        let operand = |role: CircuitOperandRole, start: usize| CircuitOperand { role, start, cols: 1 };
        let factors = [0, 1].map(CircuitFactor::new).to_vec();
        Circuit::new(
            vec![value(1), value(2), value(1)],
            vec![
                operand(CircuitOperandRole::Input, 0),
                operand(CircuitOperandRole::Key, 1),
                operand(CircuitOperandRole::Output, 2),
            ],
            vec![CircuitNode {
                terms: vec![CircuitTerm {
                    coeff: 1,
                    shift: 0,
                    rotate: 0,
                    factors,
                }],
                k: 12,
                out: CircuitOutput::Value(2),
            }],
        )
    }

    #[test]
    fn test_session_pending_and_wipe() {
        // Two blocks, the output of the first the input of the second.
        let wire = CircuitWire {
            block: 0,
            from: 2,
            to: 0,
        };
        let blocks = vec![
            CircuitChainBlock::in_order(0, &circuit(), Vec::new()),
            CircuitChainBlock::in_order(0, &circuit(), vec![wire]),
        ];
        let chain: CircuitChain = CircuitChain::new(vec![circuit()], blocks);
        let prepared: ProverCircuitPrepared<Counting> = ProverCircuitPrepared::from_data(circuit(), Digest::default(), ());
        let circuits = [&prepared];
        let column = |size: usize| -> VecZnxOwned<i64> { vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(8, 2, size) };
        let (narrow, wide) = (column(1), column(2));
        let (narrow, wide) = (
            vec_znx_backend_ref::<HostBytesBackend, Standard>(&narrow),
            vec_znx_backend_ref::<HostBytesBackend, Standard>(&wide),
        );
        let mut arena: ProofArena<Counting> = ProofArena::from_data(0, ());

        // The first block waits for its input, the key and the output its node writes.
        let mut session: ProverSession<'_, Counting> = ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        assert_eq!((session.block(), session.pending()), (0, vec![0, 1, 2]));
        assert!(!session.accept(1, &wide, 1));
        assert!(!session.accept(2, &narrow, 0));
        assert_eq!(session.pending(), [0]);
        assert_session_refusal(&mut session, UNFINISHED, |session| session.assert_complete());
        assert!(session.accept(0, &narrow, 0));
        // The second waits for its output alone: a wire brings its input, and the key is the session's.
        assert_eq!((session.block(), session.pending()), (1, vec![2]));
        assert_session_refusal(&mut session, UNFINISHED, |session| session.assert_complete());
        assert!(session.accept(2, &narrow, 1));
        assert_eq!((session.block(), session.pending()), (2, vec![]));
        session.assert_complete();
        assert_eq!(WIPED.get(), 0);
        drop(session);
        assert_eq!(WIPED.get(), 1);

        // What a session refuses: a value out of range, a column off its layout, a value it holds, a value a wire
        // brings, a key it holds, and a value past its last block. Each refusal leaves what it waits for unchanged.
        let mut arena: ProofArena<Counting> = ProofArena::from_data(0, ());
        let mut session: ProverSession<'_, Counting> = ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        assert_session_refusal(&mut session, NO_VALUE, |session| session.accept(3, &narrow, 0));
        assert_session_refusal(&mut session, OFF_LAYOUT, |session| session.accept(0, &wide, 0));
        assert_session_refusal(&mut session, OFF_LAYOUT, |session| session.accept(0, &narrow, 2));
        assert_session_refusal(&mut session, NOT_SAMPLED, |session| session.accept_sampled(0, &narrow, 0));
        assert!(!session.accept(0, &narrow, 0));
        assert_session_refusal(&mut session, HELD, |session| session.accept(0, &narrow, 0));
        assert!(!session.accept(1, &wide, 0));
        assert!(session.accept(2, &narrow, 0));
        assert_session_refusal(&mut session, HELD, |session| session.accept(0, &narrow, 0));
        assert_session_refusal(&mut session, HELD, |session| session.accept(1, &wide, 0));
        assert!(session.accept(2, &narrow, 0));
        assert_session_refusal(&mut session, NO_VALUE, |session| session.accept(2, &narrow, 0));

        // An anchored key is the opening's: no block waits for it, and none is fed it.
        let anchored: Circuit = circuit_with(CircuitValueKind::Anchored { anchor: 0, col: 0 });
        let blocks = vec![
            CircuitChainBlock::in_order(0, &anchored, Vec::new()),
            CircuitChainBlock::in_order(0, &anchored, vec![wire]),
        ];
        let chain: CircuitChain = CircuitChain::new(vec![anchored.clone()], blocks);
        let prepared: ProverCircuitPrepared<Counting> = ProverCircuitPrepared::from_data(anchored, Digest::default(), ());
        let circuits = [&prepared];
        let mut arena: ProofArena<Counting> = ProofArena::from_data(0, ());
        let mut session: ProverSession<'_, Counting> = ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        assert_eq!(session.pending(), [0, 2]);
        assert_session_refusal(&mut session, HELD, |session| session.accept(1, &wide, 0));
        assert!(!session.accept(0, &narrow, 0));
        assert!(session.accept(2, &narrow, 0));
        assert_eq!((session.block(), session.pending()), (1, vec![2]));
    }

    #[test]
    fn test_session_record_feed_order() {
        use std::cell::RefCell;

        #[derive(Debug, PartialEq)]
        enum Event {
            Record(usize, usize),
            Complete(usize),
        }
        use Event::{Complete, Record};

        let definitions = [
            Circuit::new(vec![], vec![], vec![]),
            circuit_with(CircuitValueKind::Anchored { anchor: 0, col: 0 }),
        ];
        let prepared = definitions
            .clone()
            .map(|c| ProverCircuitPrepared::<Counting>::from_data(c, Digest::default(), ()));
        let circuits = [&prepared[0], &prepared[1]];
        let blocks = [0, 1, 0, 0, 1, 0]
            .map(|i| CircuitChainBlock::in_order(i, &definitions[i], vec![]))
            .to_vec();
        let chain = CircuitChain::new(definitions.to_vec(), blocks);
        let mut arena = ProofArena::from_data(0, ());
        let mut session = ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        let column: VecZnxOwned<i64> = vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(8, 1, 1);
        let column = vec_znx_backend_ref::<HostBytesBackend, Standard>(&column);
        let events = RefCell::new(Vec::new());
        let complete = |_: &mut ProverSession<'_, Counting>, block| events.borrow_mut().push(Complete(block));
        let feed = |session: &mut ProverSession<'_, Counting>, value| {
            session.record_feed(
                |s| s.accept(value, &column, 0),
                |s, block| {
                    assert!(!s.needs_value(block, value));
                    events.borrow_mut().push(Record(block, value));
                },
                complete,
            )
        };

        session.drain_complete(|s| complete(s, s.block()));
        assert_eq!(session.block(), 1);
        feed(&mut session, 0);
        assert_session_refusal(&mut session, HELD, |s| feed(s, 0));
        assert_eq!(events.take(), [Complete(0), Record(1, 0)]);

        feed(&mut session, 2);
        assert_eq!(events.take(), [Record(1, 2), Complete(1), Complete(2), Complete(3)]);
        assert_eq!(session.block(), 4);
        feed(&mut session, 2);
        feed(&mut session, 0);
        session.assert_complete();
        session.drain_complete(|s| complete(s, s.block()));
        assert_eq!(events.take(), [Record(4, 2), Record(4, 0), Complete(4), Complete(5)]);
    }

    #[test]
    fn test_session_parts_mut_and_arena_wipe() {
        let chain: CircuitChain =
            CircuitChain::new(vec![circuit()], vec![CircuitChainBlock::in_order(0, &circuit(), Vec::new())]);
        let prepared: ProverCircuitPrepared<Keeping> = ProverCircuitPrepared::from_data(circuit(), Digest::default(), ());
        let circuits = [&prepared];
        let mut arena: ProofArena<Keeping> = ProofArena::from_data(4, KeepingArena(vec![0; 4]));
        let mut session: ProverSession<'_, Keeping> = ProverSession::from_data(&circuits, &chain, &mut arena, KeepingSession(3));
        let (state, arena_of) = session.parts_mut();
        arena_of.data_mut().0.fill(state.0);
        state.0 += 1;
        assert_eq!(session.data().0, 4);
        assert_eq!(session.arena_mut().data_mut().0, [3u8; 4]);
        drop(session);
        assert_eq!(arena.data_mut().0, [0u8; 4]);
        assert_eq!(ARENA_WIPES.get(), 1);
        drop(arena);
        assert_eq!(ARENA_WIPES.get(), 2);

        let _ = catch_unwind(|| {
            let _arena = ProofArena::<Keeping>::from_data(4, KeepingArena(vec![3; 4]));
            panic!("interrupted operation")
        });
        assert_eq!(ARENA_WIPES.get(), 3);
    }

    #[test]
    fn test_session_pending_accumulators() {
        let chain: CircuitChain =
            CircuitChain::new(vec![circuit()], vec![CircuitChainBlock::in_order(0, &circuit(), Vec::new())]);
        let column = |size: usize| -> VecZnxOwned<i64> { vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(8, 2, size) };
        let (narrow, wide) = (column(1), column(2));
        // The product of one limb by two reaches limbs 1 and 2: the accumulator has three.
        assert_eq!(circuit().accumulator(0).map(|layout| layout.size), Some(3));
        let sum = |size: usize| -> VecZnxBig<Vec<u8>, i128, HostBytesBackend> {
            VecZnxBig::from_shape(vec![0u8; 8 * 2 * size * 16], VecZnxShape::new(8, 2, size))
        };

        // A proof system that asks for none waits for none, and is fed none.
        let prepared: ProverCircuitPrepared<Counting> = ProverCircuitPrepared::from_data(circuit(), Digest::default(), ());
        let circuits = [&prepared];
        let mut arena: ProofArena<Counting> = ProofArena::from_data(0, ());
        let mut session: ProverSession<'_, Counting> = ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        assert!(session.pending_accumulators().is_empty());
        assert_session_refusal(&mut session, NO_ACCUMULATOR, |session| {
            session.accept_accumulator(0, &sum(3), 0)
        });

        // One that asks completes a block once it holds its values and the sum of its one node.
        let prepared: ProverCircuitPrepared<Accumulating> = ProverCircuitPrepared::from_data(circuit(), Digest::default(), ());
        let circuits = [&prepared];
        let mut arena: ProofArena<Accumulating> = ProofArena::from_data(0, ());
        let mut session: ProverSession<'_, Accumulating> =
            ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        assert_eq!(session.pending_accumulators(), [0]);
        assert!(!session.accept(0, &narrow, 0));
        assert!(!session.accept(1, &wide, 0));
        assert!(!session.accept(2, &narrow, 0));
        assert_eq!((session.block(), session.pending()), (0, vec![]));
        // A node the circuit does not have, a column the vector does not have, and too few limbs.
        let off = "a session is fed a column that does not hold the accumulator of its node";
        assert_session_refusal(&mut session, NO_ACCUMULATOR, |session| {
            session.accept_accumulator(1, &sum(3), 0)
        });
        assert_session_refusal(&mut session, off, |session| session.accept_accumulator(0, &sum(3), 2));
        assert_session_refusal(&mut session, off, |session| session.accept_accumulator(0, &sum(2), 0));
        assert_eq!(session.pending_accumulators(), [0]);
        assert!(session.accept_accumulator(0, &sum(4), 1));
        assert_eq!((session.block(), session.pending_accumulators()), (1, vec![]));
        session.assert_complete();
    }

    #[test]
    fn test_session_pending_carries() {
        let chain: CircuitChain =
            CircuitChain::new(vec![circuit()], vec![CircuitChainBlock::in_order(0, &circuit(), Vec::new())]);
        let column = |size: usize| -> VecZnxOwned<i64> { vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(8, 2, size) };
        let (narrow, wide) = (column(1), column(2));
        // The sum has three limbs of 12 bits and is rounded to 12: it drops 24, and its remainder holds 25. Its
        // words are at most 8 * 2^22, on limbs 1 and 2, so the sum is at most 3 and its quotient at most 4: one
        // limb.
        let layout = |size: usize| CircuitValueLayout { n: 8, base2k: 12, size };
        assert_eq!(
            (circuit().quotient(0), circuit().remainder(0)),
            (Some(layout(1)), Some(layout(3)))
        );
        let (quotient, remainder) = (column(1), column(3));
        type Column<'a> = Option<(&'a VecZnxOwned<i64>, usize)>;

        // A proof system that asks for sums waits for no carry, and is fed none.
        let prepared: ProverCircuitPrepared<Accumulating> = ProverCircuitPrepared::from_data(circuit(), Digest::default(), ());
        let circuits = [&prepared];
        let mut arena: ProofArena<Accumulating> = ProofArena::from_data(0, ());
        let mut session: ProverSession<'_, Accumulating> =
            ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        assert!(session.pending_carries().is_empty());
        assert_session_refusal(&mut session, NO_CARRY, |session| {
            session.accept_carry(0, &quotient, 0, Some((&remainder, 0)))
        });

        // One that asks for carries waits for no sum, and completes a block once it holds its values and the
        // carry of its one node.
        let prepared: ProverCircuitPrepared<Carrying> = ProverCircuitPrepared::from_data(circuit(), Digest::default(), ());
        let circuits = [&prepared];
        let mut arena: ProofArena<Carrying> = ProofArena::from_data(0, ());
        let mut session: ProverSession<'_, Carrying> = ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        assert_eq!((session.pending_carries(), session.pending_accumulators()), (vec![0], vec![]));
        let sum: VecZnxBig<Vec<u8>, i128, HostBytesBackend> =
            VecZnxBig::from_shape(vec![0u8; 8 * 2 * 3 * 16], VecZnxShape::new(8, 2, 3));
        assert_session_refusal(&mut session, NO_ACCUMULATOR, |session| session.accept_accumulator(0, &sum, 0));
        assert!(!session.accept(0, &narrow, 0));
        assert!(!session.accept(1, &wide, 0));
        assert!(!session.accept(2, &narrow, 0));
        assert_eq!((session.block(), session.pending()), (0, vec![]));
        // A node the circuit does not have, a column the vector does not have, a quotient or a remainder off its
        // limbs or of another degree, and a node with a remainder fed none.
        let other = |size: usize| -> VecZnxOwned<i64> { vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(16, 2, size) };
        let off_quotient = "a session is fed a column that is not at the layout of the quotient of its node";
        let off_remainder =
            "a session is fed a remainder its node does not have, none for a node that has one, or one off its layout";
        let mut refused = |message: &str, node: usize, q: &VecZnxOwned<i64>, q_col: usize, r: Column<'_>| {
            assert_session_refusal(&mut session, message, |session| session.accept_carry(node, q, q_col, r));
        };
        refused(NO_CARRY, 1, &quotient, 0, Some((&remainder, 0)));
        refused(off_quotient, 0, &quotient, 2, Some((&remainder, 0)));
        refused(off_remainder, 0, &quotient, 0, Some((&remainder, 2)));
        refused(off_quotient, 0, &remainder, 0, Some((&remainder, 0)));
        refused(off_remainder, 0, &quotient, 0, Some((&quotient, 0)));
        refused(off_quotient, 0, &other(1), 0, Some((&remainder, 0)));
        refused(off_remainder, 0, &quotient, 0, Some((&other(3), 0)));
        refused(off_remainder, 0, &quotient, 0, None);
        assert_eq!(session.pending_carries(), [0]);
        assert!(session.accept_carry(0, &quotient, 1, Some((&remainder, 1))));
        assert_eq!((session.block(), session.pending_carries()), (1, vec![]));
        session.assert_complete();
    }

    /// A proof system that declares whether it is zero-knowledge, and whether it is a transparent one built for
    /// tests.
    struct Declaring<const ZK: bool, const TEST: bool>;

    impl<const ZK: bool, const TEST: bool> ProverBackend for Declaring<ZK, TEST> {
        const WIRE_TAG: u32 = 4;
        const ROUNDING: Rounding = Rounding::Values;
        const ZERO_KNOWLEDGE: bool = ZK;
        const TRANSPARENT_TEST_SYSTEM: bool = TEST;
        type Params = ();
        type ProverHandle = ();
        type VerifierHandle = ();
        type ProverCircuit = ();
        type VerifierCircuit = ();
        type Opening = ();
        type Arena = ();
        type Session = ();
    }

    /// A circuit of one column of kind `kind`, in an operand of role `role`.
    fn single(kind: CircuitValueKind, role: CircuitOperandRole) -> Circuit {
        let value = CircuitValue {
            layout: CircuitValueLayout {
                n: 8,
                base2k: 12,
                size: 1,
            },
            kind,
        };
        Circuit::new(vec![value], vec![CircuitOperand { role, start: 0, cols: 1 }], vec![])
    }

    /// What the shared check of an opening, then the constructor of the session, refuse of a session of `P` on a
    /// chain of one block of `circuit`, with neither anchor nor opening.
    fn opened<P: ProverBackend<ProverCircuit = (), Arena = (), Session = ()>>(circuit: &Circuit) -> [Option<String>; 2] {
        let chain: CircuitChain = CircuitChain::new(vec![circuit.clone()], vec![CircuitChainBlock::in_order(0, circuit, vec![])]);
        let prepared: ProverCircuitPrepared<P> = ProverCircuitPrepared::from_data(circuit.clone(), Digest::default(), ());
        let circuits = [&prepared];
        let mut arena: ProofArena<P> = ProofArena::from_data(0, ());
        [
            refusal(|| assert_session_operands::<P>(&circuits, &chain, &[], &[])),
            refusal(|| drop(ProverSession::from_data(&circuits, &chain, &mut arena, ()))),
        ]
    }

    const DISCLOSING: &str = "a proof system that is not zero-knowledge is opened on a chain with a secret input";

    #[test]
    fn test_session_zero_knowledge_uses_only_block_inputs() {
        let definitions = [
            single(
                CircuitValueKind::Private { k: 12, bound: None },
                CircuitOperandRole::Plaintext,
            ),
            single(CircuitValueKind::Public, CircuitOperandRole::Input),
        ];
        let prepared = definitions
            .clone()
            .map(|c| ProverCircuitPrepared::<Keeping>::from_data(c, Digest::default(), ()));
        let circuits = [&prepared[0], &prepared[1]];
        let public = CircuitChainBlock::new(1, vec![]);
        let chain = CircuitChain::new(definitions.to_vec(), vec![public.clone()]);
        let mut arena = ProofArena::from_data(4, KeepingArena(vec![3; 4]));
        assert_session_operands(&circuits, &chain, &[], &[]);
        let session = ProverSession::from_data(&circuits, &chain, &mut arena, KeepingSession(3));
        assert_eq!(WIPED.get(), 0);
        drop(session);
        assert_eq!((WIPED.get(), ARENA_WIPES.get()), (1, 1));

        // The second block now uses the private plaintext. A refusal owns only the incoming state.
        let chain = CircuitChain::new(definitions.to_vec(), vec![public, CircuitChainBlock::new(0, vec![])]);
        arena.data_mut().0.fill(7);
        assert_refusal(DISCLOSING, || assert_session_operands(&circuits, &chain, &[], &[]));
        assert_refusal(DISCLOSING, || {
            drop(ProverSession::from_data(&circuits, &chain, &mut arena, KeepingSession(7)))
        });
        assert_eq!((WIPED.get(), ARENA_WIPES.get()), (2, 1));
        assert_eq!(arena.data_mut().0, [7; 4]);
    }

    #[test]
    fn test_session_zero_knowledge_refusal() {
        let disclosing = || Some(DISCLOSING.to_owned());
        // Past the check, the shared check refuses a secret key for its missing anchor, and the constructor accepts.
        let accepted = |[operands, session]: [Option<String>; 2]| operands != disclosing() && session.is_none();
        let secrets = [
            single(CircuitValueKind::Anchored { anchor: 0, col: 0 }, CircuitOperandRole::Secret),
            single(
                CircuitValueKind::Private { k: 12, bound: None },
                CircuitOperandRole::Plaintext,
            ),
            single(
                CircuitValueKind::Sampled {
                    prng: PRNGId::ChaCha8,
                    eta: 2,
                    k: 12,
                },
                CircuitOperandRole::Noise,
            ),
        ];
        for circuit in &secrets {
            assert_eq!(opened::<Declaring<false, false>>(circuit), [disclosing(), disclosing()]);
            assert!(accepted(opened::<Declaring<true, false>>(circuit)));
            assert!(accepted(opened::<Declaring<false, true>>(circuit)));
        }
        // Public values, and an anchored evaluation key or constant, which a circuit does not tell from a public one.
        for (kind, role) in [
            (CircuitValueKind::Public, CircuitOperandRole::Input),
            (CircuitValueKind::Anchored { anchor: 0, col: 0 }, CircuitOperandRole::Key),
            (CircuitValueKind::Anchored { anchor: 0, col: 0 }, CircuitOperandRole::Constant),
        ] {
            assert!(accepted(opened::<Declaring<false, false>>(&single(kind, role))));
        }
    }

    #[test]
    fn test_session_index_and_arena_refusals() {
        let chain: CircuitChain =
            CircuitChain::new(vec![circuit()], vec![CircuitChainBlock::in_order(0, &circuit(), Vec::new())]);
        let prepared: ProverCircuitPrepared<Accumulating> = ProverCircuitPrepared::from_data(circuit(), Digest::default(), ());
        let circuits = [&prepared];
        let mut arena: ProofArena<Accumulating> = ProofArena::from_data(3, ());
        arena.assert_capacity(3);
        assert_refusal("the proof arena is smaller than the operation requires", || {
            arena.assert_capacity(4)
        });
        let session: ProverSession<'_, Accumulating> = ProverSession::from_data(&circuits, &chain, &mut arena, CountingSession);
        assert!(session.needs_value(0, 2) && session.needs_product(0, 0));
        assert_refusal("a session is asked about a value its block in progress does not have", || {
            session.needs_value(0, 3)
        });
        assert_refusal("a session is asked about a node its block in progress does not have", || {
            session.needs_product(0, 1)
        });
        // A block other than the one in progress needs nothing, whatever the index.
        assert!(!session.needs_value(1, usize::MAX) && !session.needs_product(1, usize::MAX));
    }

    #[test]
    fn test_session_coins_refusals() {
        const NONE: &str = "a session derives the coins of a block that has none";
        const EARLY: &str = "a session derives the coins of a block before it holds its private inputs";
        // A mask, a secret key and a private plaintext, with no node.
        let layout = CircuitValueLayout {
            n: 8,
            base2k: 12,
            size: 1,
        };
        let value = |kind: CircuitValueKind| CircuitValue { layout, kind };
        let operand = |role: CircuitOperandRole, start: usize| CircuitOperand { role, start, cols: 1 };
        let coined: Circuit = Circuit::new(
            vec![
                value(CircuitValueKind::Public),
                value(CircuitValueKind::Anchored { anchor: 0, col: 0 }),
                value(CircuitValueKind::Private { k: 12, bound: None }),
            ],
            vec![
                operand(CircuitOperandRole::Input, 0),
                operand(CircuitOperandRole::Secret, 1),
                operand(CircuitOperandRole::Plaintext, 2),
            ],
            vec![],
        )
        .with_masks(vec![CircuitMask { value: 0, k: 12 }]);
        let block = CircuitChainBlock::in_order(0, &coined, Vec::new());
        let column: VecZnxOwned<i64> = vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(8, 1, 1);
        let column = vec_znx_backend_ref::<HostBytesBackend, Standard>(&column);
        let prepared: ProverCircuitPrepared<Declaring<true, false>> =
            ProverCircuitPrepared::from_data(coined.clone(), Digest::default(), ());
        let circuits = [&prepared];
        for coins in [false, true] {
            let block = if coins {
                block.clone().with_coins(0, 7)
            } else {
                block.clone()
            };
            let chain: CircuitChain = CircuitChain::new(vec![coined.clone()], vec![block]);
            let mut arena: ProofArena<Declaring<true, false>> = ProofArena::from_data(0, ());
            let mut session = ProverSession::from_data(&circuits, &chain, &mut arena, ());
            if coins {
                assert_session_refusal(&mut session, EARLY, |s| s.assert_coins());
                assert!(!session.accept(2, &column, 0));
                session.assert_coins();
            } else {
                assert_session_refusal(&mut session, NONE, |s| s.assert_coins());
                assert!(!session.accept(2, &column, 0));
            }
            assert!(session.accept(0, &column, 0));
            // Past the last block, no block has coins.
            assert_session_refusal(&mut session, NONE, |s| s.assert_coins());
        }
    }
}
