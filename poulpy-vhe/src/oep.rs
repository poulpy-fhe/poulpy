//! Open extension points of `poulpy-vhe`: what a proof system implements.
//!
//! Every operation of [`crate::api`] dispatches through one method here. Each is required, a proof system defining
//! its own proofs, so there is no reference to forward to, but for the derivation of a session, which composes the
//! feeding methods of the family and has a default a proof system may override. The contract blocks of
//! [`crate::api`] state what every implementation guarantees, and the oracle proof system, which evaluates circuits
//! in plain arithmetic, is their independent definition.

use poulpy_hal::{
    layouts::{Backend, Module, Ring, ScratchArena, Standard, VecZnxBackendRef, VecZnxBigBackendRef},
    oep::{HalVecZnxBigImpl, HalVecZnxImpl},
    source::{PrivateSeed, PublicSeed, Source},
};

use crate::derived::{vhe_session_derive_derived, vhe_session_derive_tmp_bytes_derived};
pub use crate::derived::{vhe_verify_masks, vhe_verify_masks_tmp_bytes};
pub use crate::layouts::validation::{
    anchor_header_check, assert_anchor_law, assert_column_storage, assert_commit_operands, assert_instances,
    assert_module_degree, assert_session_operands, assert_verifier_degrees, assert_verify_scratch, mixed_proof_header_check,
    proof_header_check,
};

use crate::{
    error::Result,
    layouts::{
        Anchor, AnchorLaw, Circuit, CircuitChain, CircuitValueLayout, Instance, Opening, Proof, ProofArena, Prover,
        ProverBackend, ProverCircuitPrepared, ProverSession, Trace, Verifier, VerifierCircuitPrepared, VerifierKeys,
    },
};

/// Maps a raw accumulator to its logical limbs. Returns the first raw limb, the first
/// logical limb, the number to copy and the residual left shift of each word.
/// The shift belongs to the rounding computation and can exceed the word's headroom.
///
/// # Panics
///
/// If `base2k` is outside the circuit radix range.
pub fn accumulator_window(base2k: usize, logical: usize, raw: usize, offset: i64) -> (usize, usize, usize, u32) {
    assert!((1..=62).contains(&base2k), "invalid accumulator radix");
    let q = i128::from(offset.div_euclid(base2k as i64));
    let start = q.clamp(0, raw as i128) as usize;
    let pad = (-q).clamp(0, logical as i128) as usize;
    (
        start,
        pad,
        (raw - start).min(logical - pad),
        offset.rem_euclid(base2k as i64) as u32,
    )
}

/// Handle construction and the operations that read no backend operand.
///
/// # Safety
///
/// Every method meets the contract block of the API method of its name. `vhe_anchor_verify` runs
/// [`assert_anchor_law`] on what the verifier expects, then
/// [`anchor_header_check`], before it reads the anchor, stays within the arena
/// its query returns, never panics on the content of its anchor, and accepts no anchor to a column that is not of
/// its law.
pub unsafe trait VHEHandleImpl: ProverBackend {
    fn prover_new(params: &Self::Params) -> Prover<Self>;

    fn verifier_new(params: &Self::Params) -> Verifier<Self>;

    fn proof_arena_alloc(bytes: usize) -> ProofArena<Self>;

    fn vhe_anchor_verify_arena_bytes(verifier: &Verifier<Self>, layouts: &[CircuitValueLayout]) -> usize;

    fn vhe_anchor_verify(
        verifier: &Verifier<Self>,
        a: &Anchor,
        law: AnchorLaw,
        layouts: &[CircuitValueLayout],
        arena: &mut ProofArena<Self>,
    ) -> Result<()>;
}

/// Circuit preparation.
///
/// # Safety
///
/// Both methods meet the contract block of the API method of their name, and give one circuit one digest, which no
/// other circuit shares. A proof system names a chain by a digest of its
/// [`encoding`](crate::layouts::CircuitChain::encoding), the same for its prover and its verifier.
pub unsafe trait VHECircuitPrepareImpl<Rg: Ring = Standard>: ProverBackend {
    fn vhe_prover_circuit_prepare(prover: &Prover<Self>, circuit: &Circuit<Rg>) -> ProverCircuitPrepared<Self, Rg>;

    fn vhe_verifier_circuit_prepare(verifier: &Verifier<Self>, circuit: &Circuit<Rg>) -> VerifierCircuitPrepared<Self, Rg>;
}

/// A proof in progress: its opening and its closing.
///
/// # Safety
///
/// Every method meets the contract block of the API method of its name. `vhe_session_open` runs
/// [`assert_session_operands`] before its first write and takes from the
/// arena all the memory the session uses, whatever the number of blocks of its chain it has proven. `vhe_session_finish` runs
/// [`ProverSession::assert_complete`](crate::layouts::ProverSession::assert_complete) before its first write, and
/// alone waits for the prover. `vhe_session_coins` runs
/// [`ProverSession::assert_coins`](crate::layouts::ProverSession::assert_coins) before its first write, and erases
/// every copy of the seed it makes outside its result. What a session holds of a secret is in its state or in its
/// arena, and is erased by the [`Wipe`](crate::layouts::Wipe) of each. After opening and after recording a feed that
/// completes a block, call [`ProverSession::drain_complete`] to finalize every following block with no pending
/// feeds.
pub unsafe trait VHESessionImpl<Rg: Ring = Standard>: ProverBackend {
    fn vhe_session_arena_bytes(
        prover: &Prover<Self>,
        circuits: &[&ProverCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
    ) -> usize;

    fn vhe_session_open<'a>(
        prover: &Prover<Self>,
        circuits: &'a [&'a ProverCircuitPrepared<Self, Rg>],
        chain: &'a CircuitChain<Rg>,
        anchors: &[&Anchor],
        openings: &[&Opening<Self>],
        source_xr: &mut Source,
        arena: &'a mut ProofArena<Self>,
    ) -> ProverSession<'a, Self, Rg>;

    fn vhe_session_coins(
        prover: &Prover<Self>,
        res_tag: &mut PublicSeed,
        res_seed: &mut PrivateSeed,
        session: &mut ProverSession<'_, Self, Rg>,
    );

    fn vhe_session_finish(prover: &Prover<Self>, res: &mut Proof, session: ProverSession<'_, Self, Rg>);
}

/// Workspace for commitments on an arithmetic backend, shared by both rings.
///
/// # Safety
///
/// Both queries satisfy [`crate::api::VHECommitSize`] for every supported ring.
/// Each implementation of [`VHEProofImpl`] must fit within these sizes.
pub unsafe trait VHECommitSizeImpl<BE: Backend>: ProverBackend {
    fn vhe_commit_tmp_bytes(prover: &Prover<Self>, module: &Module<BE>, layouts: &[CircuitValueLayout]) -> usize;

    fn vhe_commit_arena_bytes(prover: &Prover<Self>, module: &Module<BE>, layouts: &[CircuitValueLayout]) -> usize;
}

/// Commitment, feeding and verification over values of the backend `BE`.
///
/// # Safety
///
/// Every method meets the contract block of the API method of its name and stays within the scratch its
/// `_tmp_bytes` query returns and the arena its `_arena_bytes` query returns: what it computes outside the
/// arithmetic backend lives in the arena, on the host or on a device, never on the heap, but in a transparent proof
/// system for tests, whose proofs hold the values in the clear. `vhe_commit` erases what
/// it wrote of the columns into the arena before it returns. A backend checks the storage of each
/// borrowed column with [`assert_column_storage`] before recording a feed. It checks [`assert_module_degree`]
/// before reading any committed or fed column and [`assert_verifier_degrees`] before verifying. `vhe_session_feed` calls
/// [`ProverSession::accept`](crate::layouts::ProverSession::accept) before its first write, returns once the move
/// of its column is queued, and moves it without a host copy where the two backends have a direct path.
/// `vhe_session_feed_sampled` does the same with
/// [`ProverSession::accept_sampled`](crate::layouts::ProverSession::accept_sampled), and what the session keeps of
/// the seed is erased by the [`Wipe`](crate::layouts::Wipe) of its state or of its arena. `vhe_session_feed_accumulator` does the same
/// with [`ProverSession::accept_accumulator`](crate::layouts::ProverSession::accept_accumulator),
/// `vhe_session_feed_accumulator_at` with [`crate::ProverSession::accept_padded_accumulator`] and
/// [`accumulator_window`], and
/// `vhe_session_feed_carry` with [`ProverSession::accept_carry`](crate::layouts::ProverSession::accept_carry): an
/// implementation that asks for neither does nothing more in either. A session proves a
/// block from the values it was fed and evaluates no circuit: of a sampled value it proves the sampling, from the
/// seed to the limbs, as the laws of [`poulpy_hal::api`] define it. `vhe_verify` is sound: it accepts no proof of a
/// statement that does not hold, and never panics on the content of a proof. `vhe_commit` runs the shared [`assert_commit_operands`] check
/// before its first write, and `vhe_verify` runs
/// [`assert_verify_scratch`] then [`proof_header_check`] before it reads a payload. They read backend values
/// only through backend views and the backend's transfer hooks. An implementation that claims zero knowledge erases
/// every copy of a secret value it makes.
pub unsafe trait VHEProofImpl<BE: Backend, Rg: Ring = Standard>: VHECommitSizeImpl<BE> {
    #[allow(clippy::too_many_arguments)]
    fn vhe_commit(
        prover: &Prover<Self>,
        module: &Module<BE>,
        law: AnchorLaw,
        res: &mut Anchor,
        res_opening: &mut Opening<Self>,
        a: &[VecZnxBackendRef<'_, BE, Rg>],
        layouts: &[CircuitValueLayout],
        source_xr: &mut Source,
        arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    fn vhe_session_feed(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
    );

    fn vhe_session_feed_sampled(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        seed: &PrivateSeed,
    );

    fn vhe_session_feed_accumulator(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
    );

    /// Feeds a raw accumulator with a signed binary offset at the input radix.
    fn vhe_session_feed_accumulator_at(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
        offset: i64,
    );

    #[allow(clippy::too_many_arguments)]
    fn vhe_session_feed_carry(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        node: usize,
        quotient: &VecZnxBackendRef<'_, BE, Rg>,
        quotient_col: usize,
        remainder: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
    );

    /// The default sizes the scratch used and erased by [`Self::vhe_session_derive`].
    fn vhe_session_derive_tmp_bytes(
        _prover: &Prover<Self>,
        module: &Module<BE>,
        circuit: &Circuit<Rg>,
        trace: &Trace<BE, Rg>,
    ) -> usize
    where
        BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
    {
        vhe_session_derive_tmp_bytes_derived::<BE, Rg>(module, circuit, trace, Self::ROUNDING)
    }

    /// The default feeds what the trace keeps and computes each other value
    /// on the arithmetic backend. A proof system that takes the trace and derives on its own side overrides it,
    /// and its query.
    #[allow(clippy::type_complexity)]
    fn vhe_session_derive<'a>(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self, Rg>,
        trace: &Trace<BE, Rg>,
        read: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
    {
        vhe_session_derive_derived::<Self, BE, Rg>(prover, module, session, trace, read, scratch)
    }
    fn vhe_verify_tmp_bytes(
        verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
    ) -> usize;

    fn vhe_verify_arena_bytes(
        verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
    ) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn vhe_verify(
        verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
        instances: &[&Instance<BE, Rg>],
        keys: &VerifierKeys<BE, Rg>,
        anchors: &[&Anchor],
        proof: &Proof,
        arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;
}

/// Transfer of an opening to the proof backend `Dst`, implemented for the backend that holds it.
///
/// A proof system has host and device implementations, which share a wire tag: the one whose openings live on a
/// device implements it toward the other, and back.
///
/// # Safety
///
/// `Self` and `Dst` are implementations of one proof system. After the call `dst` opens for `Dst` the anchor `src`
/// opens for `Self`: from it `Dst` writes the proofs `Self` writes from `src`, byte for byte. The implementation
/// erases every copy of the opening it makes outside `dst`.
pub unsafe trait VHEOpeningTransferImpl<Dst: ProverBackend>: ProverBackend {
    fn vhe_opening_transfer(src: &Opening<Self>, dst: &mut Opening<Dst>);
}
