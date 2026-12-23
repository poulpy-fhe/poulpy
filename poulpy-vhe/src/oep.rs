//! Open extension points of `poulpy-vhe`: what a proof system implements.
//!
//! Implement [`VHECommitImpl`] and [`VHESessionFeedImpl`] per arithmetic backend and ring, and [`VHEVerifyImpl`]
//! per arithmetic backend. Commitment sizes cover both rings. Verification gets each block's ring from the chain.
//! Session derivation composes the feeds by default. A proof system may override it together with its scratch query.
//! [`crate::api::VHESessionReplay`] and its query compose these methods for both rings without a separate OEP.
//! [`VHEProveChainImpl`] opts into proving completed captures per arithmetic backend.
//!
//! The contract blocks of [`crate::api`] state what every implementation guarantees. Enable `test-utils`
//! for the generic tests in `crate::test_suite` that exercise these contracts against a concrete proof backend.

use poulpy_hal::{
    layouts::{Backend, ConjugateInvariant, Module, Ring, ScratchArena, Standard, VecZnxBackendRef, VecZnxBigBackendRef},
    oep::{HalVecZnxBigImpl, HalVecZnxImpl},
    source::{PrivateSeed, PublicSeed, Source},
};

pub use crate::derived::{
    assert_derive_column, assert_derive_operands, assert_derive_scratch, vhe_prove_chain_derived, vhe_session_derive_derived,
    vhe_session_derive_tmp_bytes_derived,
};
pub use crate::layouts::validation::{
    anchor_header_check, assert_anchor_law, assert_column_storage, assert_commit_operands, assert_commit_scratch,
    assert_mask_source, assert_module_degree, assert_session_operands, assert_verifier_anchors, assert_verifier_circuits,
    assert_verifier_degrees, assert_verify_scratch, proof_header_check, vhe_verify_masks_host, vhe_verify_masks_host_tmp_bytes,
};

use crate::{
    error::Result,
    layouts::{
        Anchor, AnchorLaw, CapturedChain, ChainBindings, Circuit, CircuitChain, CircuitValueLayout, Digest, Opening, Proof,
        ProofArena, Prover, ProverBackend, ProverCircuitPrepared, ProverSession, RingCircuit, Trace, Verifier,
        VerifierCircuitPrepared,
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
/// [`assert_anchor_law`] on what the verifier expects, then [`ProofArena::assert_capacity`] and
/// [`anchor_header_check`] before reading the payload. Its query covers every admissible law on
/// the supplied layouts. Verification stays within the queried arena. Only a transparent test system may
/// allocate temporaries on the heap. Verification never panics on anchor content and accepts only columns
/// satisfying the law. It refuses, with `Malformed` or `Rejected`, an anchor whose digest is not the one the system computes
/// from its other fields ([`Anchor::digest`]) and a payload with bytes past those the system reads.
pub unsafe trait VHEHandleImpl: ProverBackend {
    fn prover_new(params: &Self::Params) -> Prover<Self>;

    fn verifier_new(params: &Self::Params) -> Verifier<Self>;

    fn proof_arena_alloc(bytes: usize) -> ProofArena<Self>;

    fn vhe_anchor_verify_arena_bytes(verifier: &Verifier<Self>, layouts: &[CircuitValueLayout]) -> usize;

    fn vhe_anchor_verify(
        verifier: &Verifier<Self>,
        law: AnchorLaw,
        a: &Anchor,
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
pub unsafe trait VHECircuitPrepareImpl: ProverBackend {
    fn vhe_prover_circuit_prepare(prover: &Prover<Self>, circuit: RingCircuit) -> ProverCircuitPrepared<Self>;

    fn vhe_verifier_circuit_prepare(verifier: &Verifier<Self>, circuit: RingCircuit) -> VerifierCircuitPrepared<Self>;
}

/// A proof in progress: its opening and its closing.
///
/// # Safety
///
/// Every method meets the contract block of the API method of its name. `vhe_session_open` runs
/// [`assert_session_operands`], then [`ProofArena::assert_capacity`] with its `vhe_session_arena_bytes`, before
/// its first write. The session takes all its working memory from the arena, including copies of the openings
/// required after the call. Only a transparent test system may allocate this memory on the heap.
/// Protect secret copies on unwind even before the session is returned. Build the session with
/// [`ProverSession::from_data`](crate::layouts::ProverSession::from_data), which enforces the
/// [secret input check](ProverBackend::ZERO_KNOWLEDGE). `vhe_session_finish` runs
/// [`ProverSession::assert_complete`](crate::layouts::ProverSession::assert_complete) before its first write, and
/// alone waits for the prover. `vhe_session_coins` runs
/// [`ProverSession::assert_coins`](crate::layouts::ProverSession::assert_coins) before its first write, and erases
/// every copy of the seed it makes outside its result. What a session holds of a secret is in its state or in its
/// arena, behind an owned allocation that a move does not copy, and is erased by the
/// [`Wipe`](crate::layouts::Wipe) of each. At opening, call [`ProverSession::drain_complete`] to finalize
/// all initial blocks with no pending feeds. Use [`ProverSession::record_feed`] to handle completion during feeds.
/// Safe callers can construct and mutate session state and replace the arena. Never use feed
/// bookkeeping, declared capacities or completion as proof of initialized storage, allocation
/// size or pointer validity. Validate backend state independently before unsafe access.
///
/// The session is never fed the destination of a wire. The system computes the image of a mapped wire from the source it
/// holds and proves that image over the integers, as [`ColumnMap`](crate::capture::ColumnMap) defines it.
pub unsafe trait VHESessionImpl: ProverBackend {
    fn vhe_session_arena_bytes(prover: &Prover<Self>, circuits: &[&ProverCircuitPrepared<Self>], chain: &CircuitChain) -> usize;

    fn vhe_session_open<'a>(
        prover: &Prover<Self>,
        circuits: &'a [&'a ProverCircuitPrepared<Self>],
        chain: &'a CircuitChain,
        anchors: &[&Anchor],
        openings: &[&Opening<Self>],
        source_xr: &mut Source,
        arena: &'a mut ProofArena<Self>,
    ) -> ProverSession<'a, Self>;

    fn vhe_session_coins(
        prover: &Prover<Self>,
        res_tag: &mut PublicSeed,
        res_seed: &mut PrivateSeed,
        session: &mut ProverSession<'_, Self>,
    );

    fn vhe_session_finish(prover: &Prover<Self>, res: &mut Proof, session: ProverSession<'_, Self>);
}

/// Whole-chain proving for an arithmetic backend. The operation has no ring parameter.
/// Implement the three methods together or use [`crate::impl_vhe_prove_chain_derived`] inside the impl
/// to inherit session opening, replay and completion. A custom schedule can use [`CapturedChain::feed`]
/// before it visits any block. It need not implement incremental sessions.
///
/// # Safety
///
/// Meet [`crate::VHEProveChain`]'s contracts. Call [`vhe_prove_chain_preflight`] before reading witnesses,
/// drawing randomness or writing workspace. Validate every view before using its storage. The reader can
/// give a different answer on a later call. A mapped destination is evidence, never authority for a wire.
/// Prove every block and exact map against the same chain, public bindings and anchors as an incremental
/// proof. Preserve the disclosure guarantees of [`ProverBackend`]. Keep temporaries within the queried
/// workspace as for [`VHESessionImpl`], wipe secret copies on success, error and unwind, and complete all
/// use of a trace before releasing it. Return no proof on execution failure.
pub unsafe trait VHEProveChainImpl<BE: Backend>: ProverBackend {
    fn vhe_prove_chain_tmp_bytes(
        prover: &Prover<Self>,
        module: &Module<BE>,
        circuits: &[&ProverCircuitPrepared<Self>],
        capture: &CapturedChain<'_, BE>,
    ) -> usize;

    fn vhe_prove_chain_arena_bytes(
        prover: &Prover<Self>,
        module: &Module<BE>,
        circuits: &[&ProverCircuitPrepared<Self>],
        capture: &CapturedChain<'_, BE>,
    ) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn vhe_prove_chain(
        prover: &Prover<Self>,
        module: &Module<BE>,
        circuits: &[&ProverCircuitPrepared<Self>],
        capture: CapturedChain<'_, BE>,
        anchors: &[&Anchor],
        openings: &[&Opening<Self>],
        source_xr: &mut Source,
        arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Proof>;
}

/// Checks shared operands and workspace for a captured proof before any effect.
///
/// # Errors
///
/// Returns [`crate::VHEError::SessionRequired`] before opening a fresh session for a chain with coins.
///
/// # Panics
///
/// For other chains, as [`assert_session_operands`], or on insufficient proof arena or scratch.
#[allow(clippy::too_many_arguments)]
pub fn vhe_prove_chain_preflight<P: VHEProveChainImpl<BE>, BE: Backend>(
    prover: &Prover<P>,
    module: &Module<BE>,
    circuits: &[&ProverCircuitPrepared<P>],
    capture: &CapturedChain<'_, BE>,
    anchors: &[&Anchor],
    openings: &[&Opening<P>],
    arena: &ProofArena<P>,
    scratch: &ScratchArena<'_, BE>,
) -> Result<()> {
    let chain = capture.chain();
    if chain.coined().next().is_some() {
        return Err(crate::VHEError::SessionRequired);
    }
    assert_session_operands(circuits, chain, anchors, openings);
    arena.assert_capacity(P::vhe_prove_chain_arena_bytes(prover, module, circuits, capture));
    assert!(
        scratch.available() >= P::vhe_prove_chain_tmp_bytes(prover, module, circuits, capture),
        "scratch.available() < vhe_prove_chain_tmp_bytes"
    );
    Ok(())
}

/// Select session-based whole-chain proving and both workspace queries inside a
/// [`VHEProveChainImpl`] implementation. Pass the arithmetic backend type.
#[macro_export]
macro_rules! impl_vhe_prove_chain_derived {
    ($be:ty) => {
        fn vhe_prove_chain_tmp_bytes(
            prover: &$crate::Prover<Self>,
            module: &::poulpy_hal::layouts::Module<$be>,
            _circuits: &[&$crate::ProverCircuitPrepared<Self>],
            capture: &$crate::CapturedChain<'_, $be>,
        ) -> usize {
            $crate::VHESessionReplay::vhe_session_replay_tmp_bytes(prover, module, capture.chain(), capture.traces())
        }

        fn vhe_prove_chain_arena_bytes(
            prover: &$crate::Prover<Self>,
            _module: &::poulpy_hal::layouts::Module<$be>,
            circuits: &[&$crate::ProverCircuitPrepared<Self>],
            capture: &$crate::CapturedChain<'_, $be>,
        ) -> usize {
            $crate::VHESession::vhe_session_arena_bytes(prover, circuits, capture.chain())
        }

        #[allow(clippy::too_many_arguments)]
        fn vhe_prove_chain(
            prover: &$crate::Prover<Self>,
            module: &::poulpy_hal::layouts::Module<$be>,
            circuits: &[&$crate::ProverCircuitPrepared<Self>],
            capture: $crate::CapturedChain<'_, $be>,
            anchors: &[&$crate::Anchor],
            openings: &[&$crate::Opening<Self>],
            source_xr: &mut ::poulpy_hal::source::Source,
            arena: &mut $crate::ProofArena<Self>,
            scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
        ) -> $crate::Result<$crate::Proof> {
            $crate::oep::vhe_prove_chain_derived(
                prover, module, circuits, capture, anchors, openings, source_xr, arena, scratch,
            )
        }
    };
}

/// Workspace for commitments on an arithmetic backend, shared by both rings.
///
/// # Safety
///
/// Both queries satisfy [`crate::api::VHECommitSize`] for every supported ring and every admissible law.
/// Each implementation of [`VHECommitImpl`] must fit within these sizes.
pub unsafe trait VHECommitSizeImpl<BE: Backend>: ProverBackend {
    fn vhe_commit_tmp_bytes(prover: &Prover<Self>, module: &Module<BE>, layouts: &[CircuitValueLayout]) -> usize;

    fn vhe_commit_arena_bytes(prover: &Prover<Self>, module: &Module<BE>, layouts: &[CircuitValueLayout]) -> usize;
}

/// Commitment over values of the backend `BE`.
///
/// # Safety
///
/// [`Self::vhe_commit`] meets the contract of [`crate::api::VHECommit`] and stays within the scratch
/// and proof arena queried through [`VHECommitSizeImpl`]. Computations outside `BE` use the arena
/// on the host or device. Only a transparent proof system for tests may allocate on the heap.
///
/// Before writing, `vhe_commit` runs, in this order, [`assert_commit_operands`], [`assert_module_degree`] on every
/// committed column, [`assert_column_storage`] on each, [`assert_commit_scratch`] and [`ProofArena::assert_capacity`].
/// On return or unwind after writing it wipes the full queried scratch region and every secret
/// copy in the proof arena. Erase any prior opening before reusing its storage.
pub unsafe trait VHECommitImpl<BE: Backend, Rg: Ring = Standard>: ProverBackend {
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
}

/// Feeding values of `BE` to a session and deriving feeds from a trace.
///
/// # Safety
///
/// Every method meets its contract in [`crate::api::VHESessionFeed`] or [`crate::api::VHESessionDerive`].
/// Derivation stays within its queried scratch. Computations outside `BE` use the session's arena
/// on the host or device. Only a transparent proof system for tests may allocate on the heap.
///
/// Before its first write, each feed runs, in this order, [`assert_module_degree`] on every column it borrows,
/// [`assert_column_storage`] on each, the quotient of a carry before its remainder, then its `accept*`, which records
/// the feed. Check backend state independently for
/// memory safety, as required by [`VHESessionImpl`]. `vhe_session_feed` calls
/// [`ProverSession::accept`](crate::layouts::ProverSession::accept), returns once the move
/// of its column is queued, and moves it without a host copy where the two backends have a direct path.
/// `vhe_session_feed_sampled` does the same with
/// [`ProverSession::accept_sampled`](crate::layouts::ProverSession::accept_sampled), and what the session keeps of
/// the seed is erased by the [`Wipe`](crate::layouts::Wipe) of its state or of its arena. `vhe_session_feed_accumulator` does the same
/// with [`ProverSession::accept_accumulator`](crate::layouts::ProverSession::accept_accumulator),
/// `vhe_session_feed_accumulator_at` with
/// [`ProverSession::accept_padded_accumulator`](crate::layouts::ProverSession::accept_padded_accumulator) and
/// [`accumulator_window`], and
/// `vhe_session_feed_carry` with [`ProverSession::accept_carry`](crate::layouts::ProverSession::accept_carry): an
/// implementation that asks for neither does nothing more in either. A session proves a
/// block from the values it was fed and evaluates no circuit: of a sampled value it proves the sampling, from the
/// seed to the limbs, as the laws of [`poulpy_hal::api`] define it. Read backend values only
/// through backend views and transfer hooks. Erase every secret copy in a zero-knowledge system.
///
/// Use [`ProverSession::record_feed`] to accept a feed, record it for its original block and finalize
/// that block if complete, followed by any blocks with no pending feeds. An `accept*` returning true
/// has already advanced the session to the next block.
pub unsafe trait VHESessionFeedImpl<BE: Backend, Rg: Ring = Standard>: ProverBackend {
    fn vhe_session_feed(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
    );

    fn vhe_session_feed_sampled(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        seed: &PrivateSeed,
    );

    fn vhe_session_feed_accumulator(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
    );

    fn vhe_session_feed_accumulator_at(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
        offset: i64,
    );

    #[allow(clippy::too_many_arguments)]
    fn vhe_session_feed_carry(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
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
    /// and its query. Use [`assert_derive_operands`], [`assert_derive_scratch`] with your query
    /// and [`assert_derive_column`] for each required reader result. Resolve retained copies with
    /// [`Trace::saved`] and use [`Trace::quotient`] for block-specific carry layouts. Validate every
    /// read once and retain the validated view before feeding. Wipe queried scratch on return or
    /// unwind after the first write.
    #[allow(clippy::type_complexity)]
    fn vhe_session_derive<'a>(
        prover: &Prover<Self>,
        module: &Module<BE>,
        session: &mut ProverSession<'_, Self>,
        trace: &Trace<BE, Rg>,
        read: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
    {
        vhe_session_derive_derived::<Self, BE, Rg>(prover, module, session, trace, read, scratch)
    }
}

/// Verification over values of the backend `BE`.
///
/// # Safety
///
/// Every method meets its contract in [`crate::api::VHEVerify`]. Verification stays within its queried
/// scratch and proof arena. Computations outside `BE` use the arena on the host or device. Only a transparent
/// proof system for tests may allocate on the heap.
///
/// `vhe_verify` accepts only true statements and never panics on proof contents. Run these
/// checks in order, even when the proof is malformed. The first six check the verifier's own input and panic
/// before any byte of the proof is read. [`vhe_verify_preflight`] runs steps 1 through 8.
///
/// 1. [`assert_verifier_circuits`] checks the prepared circuits.
/// 2. [`assert_verifier_anchors`] checks the anchors against the chain.
/// 3. [`assert_verifier_degrees`] checks every column the bindings hold.
/// 4. [`assert_mask_source`] checks that the module opens the mask source when a block with coins has masks.
/// 5. [`assert_verify_scratch`] checks the verification query.
/// 6. [`ProofArena::assert_capacity`] checks the proof workspace.
/// 7. [`proof_header_check`] checks the system, kind, chain digest, claims and tag count.
/// 8. [`vhe_verify_masks_host`] checks public masks before reading the payload.
/// 9. Check the payload and return the first fault encountered, `Malformed` for unreadable
///    data or `Rejected` for a failed proof. A payload with bytes past those the system reads is refused, with
///    `Malformed` or `Rejected`.
///
/// The payload must prove every wire: the destination is the image of its source over the integers, as
/// [`ColumnMap`](crate::capture::ColumnMap) defines it. A source whose image a word cannot hold is `Rejected`.
pub unsafe trait VHEVerifyImpl<BE: Backend>: ProverBackend {
    fn vhe_verify_tmp_bytes(
        verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self>],
        chain: &CircuitChain,
    ) -> usize;

    fn vhe_verify_arena_bytes(
        verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self>],
        chain: &CircuitChain,
    ) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn vhe_verify(
        verifier: &Verifier<Self>,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<Self>],
        bindings: &ChainBindings<'_, BE>,
        anchors: &[&Anchor],
        proof: &Proof,
        arena: &mut ProofArena<Self>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>;
}

/// Runs the common checks of [`VHEVerifyImpl::vhe_verify`] in order. Supply the digest the
/// backend computes from [`CircuitChain::encoding`]. The returned payload still needs to be
/// verified by the proof system, including checking that it consumed the whole payload.
///
/// # Panics
///
/// Before reading `proof`, on invalid verifier inputs or insufficient scratch or arena for the
/// selected verification queries. The scratch query must cover [`vhe_verify_masks_host_tmp_bytes`].
///
/// # Errors
///
/// Returns the first error from [`proof_header_check`], then [`vhe_verify_masks_host`].
#[allow(clippy::too_many_arguments)]
pub fn vhe_verify_preflight<'a, P: VHEVerifyImpl<BE>, BE: HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>>(
    verifier: &Verifier<P>,
    module: &Module<BE>,
    circuits: &[&VerifierCircuitPrepared<P>],
    bindings: &ChainBindings<'_, BE>,
    anchors: &[&Anchor],
    digest: &Digest,
    proof: &'a Proof,
    arena: &ProofArena<P>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<&'a [u8]> {
    let chain = bindings.chain();
    assert_verifier_circuits(circuits, chain);
    assert_verifier_anchors::<P>(chain, anchors);
    assert_verifier_degrees(module, bindings);
    assert_mask_source(module, chain);
    assert_verify_scratch(scratch, P::vhe_verify_tmp_bytes(verifier, module, circuits, chain));
    arena.assert_capacity(P::vhe_verify_arena_bytes(verifier, module, circuits, chain));
    proof_header_check::<P>(chain, digest, anchors, proof)?;
    vhe_verify_masks_host(module, bindings, proof.tags(), scratch)?;
    Ok(proof.proof().payload())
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

#[cfg(test)]
mod tests {
    use super::accumulator_window;
    use crate::test_suite::assert_refusal;

    #[test]
    fn test_accumulator_window() {
        assert_eq!(accumulator_window(8, 4, 3, 9), (1, 0, 2, 1));
        assert_eq!(accumulator_window(8, 4, 3, -9), (0, 2, 2, 7));
        assert_eq!(accumulator_window(8, 4, 3, i64::MIN), (0, 4, 0, 0));
        assert_eq!(accumulator_window(8, 4, 3, i64::MAX), (3, 0, 0, 7));
        assert_eq!(accumulator_window(1, 4, 3, 1), (1, 0, 2, 0));
        assert_eq!(accumulator_window(62, 4, 3, 63), (1, 0, 2, 1));
    }

    #[test]
    fn test_accumulator_window_radix_refusal() {
        for base2k in [0, 63] {
            assert_refusal("invalid accumulator radix", || accumulator_window(base2k, 4, 3, 0));
        }
    }
}
