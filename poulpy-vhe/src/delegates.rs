//! Blanket implementations forwarding the [`crate::api`] traits of the handles to the [`crate::oep`] families of
//! their backend. A delegate forwards and checks nothing.

use poulpy_hal::{
    layouts::{Backend, Module, Ring, ScratchArena, VecZnxBackendRef, VecZnxBigBackendRef},
    oep::{HalVecZnxBigImpl, HalVecZnxImpl},
    source::{PrivateSeed, PublicSeed, Source},
};

use crate::{
    api::{
        ProofArenaAlloc, ProverNew, VHEAnchorVerify, VHECommit, VHECommitSize, VHEProverCircuitPrepare, VHESession,
        VHESessionDerive, VHESessionFeed, VHEVerifierCircuitPrepare, VHEVerify, VerifierNew,
    },
    error::Result,
    layouts::{
        Anchor, AnchorLaw, Circuit, CircuitChain, CircuitValueLayout, Instance, Opening, Proof, ProofArena, Prover,
        ProverCircuitPrepared, ProverSession, Trace, Verifier, VerifierCircuitPrepared, VerifierKeys,
    },
    oep::{
        VHECircuitPrepareImpl, VHECommitImpl, VHECommitSizeImpl, VHEHandleImpl, VHESessionFeedImpl, VHESessionImpl, VHEVerifyImpl,
    },
};

impl<P: VHEHandleImpl> ProverNew<P> for Prover<P> {
    fn prover_new(params: &P::Params) -> Self {
        P::prover_new(params)
    }
}

impl<P: VHEHandleImpl> VerifierNew<P> for Verifier<P> {
    fn verifier_new(params: &P::Params) -> Self {
        P::verifier_new(params)
    }
}

impl<P: VHEHandleImpl> ProofArenaAlloc<P> for ProofArena<P> {
    fn proof_arena_alloc(bytes: usize) -> Self {
        P::proof_arena_alloc(bytes)
    }
}

impl<P: VHEHandleImpl> VHEAnchorVerify<P> for Verifier<P> {
    fn vhe_anchor_verify_arena_bytes(&self, layouts: &[CircuitValueLayout]) -> usize {
        P::vhe_anchor_verify_arena_bytes(self, layouts)
    }

    fn vhe_anchor_verify(
        &self,
        law: AnchorLaw,
        a: &Anchor,
        layouts: &[CircuitValueLayout],
        arena: &mut ProofArena<P>,
    ) -> Result<()> {
        P::vhe_anchor_verify(self, law, a, layouts, arena)
    }
}

impl<P: VHECircuitPrepareImpl<Rg>, Rg: Ring> VHEProverCircuitPrepare<P, Rg> for Prover<P> {
    fn vhe_prover_circuit_prepare(&self, circuit: &Circuit<Rg>) -> ProverCircuitPrepared<P, Rg> {
        P::vhe_prover_circuit_prepare(self, circuit)
    }
}

impl<P: VHECircuitPrepareImpl<Rg>, Rg: Ring> VHEVerifierCircuitPrepare<P, Rg> for Verifier<P> {
    fn vhe_verifier_circuit_prepare(&self, circuit: &Circuit<Rg>) -> VerifierCircuitPrepared<P, Rg> {
        P::vhe_verifier_circuit_prepare(self, circuit)
    }
}

impl<P: VHECommitSizeImpl<BE>, BE: Backend> VHECommitSize<P, BE> for Prover<P> {
    fn vhe_commit_tmp_bytes(&self, module: &Module<BE>, layouts: &[CircuitValueLayout]) -> usize {
        P::vhe_commit_tmp_bytes(self, module, layouts)
    }

    fn vhe_commit_arena_bytes(&self, module: &Module<BE>, layouts: &[CircuitValueLayout]) -> usize {
        P::vhe_commit_arena_bytes(self, module, layouts)
    }
}

impl<P: VHECommitImpl<BE, Rg> + VHECommitSizeImpl<BE>, BE: Backend, Rg: Ring> VHECommit<P, BE, Rg> for Prover<P> {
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
    ) {
        P::vhe_commit(self, module, law, res, res_opening, a, layouts, source_xr, arena, scratch)
    }
}

impl<P: VHESessionImpl<Rg>, Rg: Ring> VHESession<P, Rg> for Prover<P> {
    fn vhe_session_arena_bytes(&self, circuits: &[&ProverCircuitPrepared<P, Rg>], chain: &CircuitChain<Rg>) -> usize {
        P::vhe_session_arena_bytes(self, circuits, chain)
    }

    fn vhe_session_open<'a>(
        &self,
        circuits: &'a [&'a ProverCircuitPrepared<P, Rg>],
        chain: &'a CircuitChain<Rg>,
        anchors: &[&Anchor],
        openings: &[&Opening<P>],
        source_xr: &mut Source,
        arena: &'a mut ProofArena<P>,
    ) -> ProverSession<'a, P, Rg> {
        P::vhe_session_open(self, circuits, chain, anchors, openings, source_xr, arena)
    }

    fn vhe_session_coins(&self, res_tag: &mut PublicSeed, res_seed: &mut PrivateSeed, session: &mut ProverSession<'_, P, Rg>) {
        P::vhe_session_coins(self, res_tag, res_seed, session)
    }

    fn vhe_session_finish(&self, res: &mut Proof, session: ProverSession<'_, P, Rg>) {
        P::vhe_session_finish(self, res, session)
    }
}

impl<P: VHESessionFeedImpl<BE, Rg>, BE: Backend, Rg: Ring> VHESessionFeed<P, BE, Rg> for Prover<P> {
    fn vhe_session_feed(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P, Rg>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
    ) {
        P::vhe_session_feed(self, module, session, value, a, a_col)
    }

    fn vhe_session_feed_sampled(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P, Rg>,
        value: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        seed: &PrivateSeed,
    ) {
        P::vhe_session_feed_sampled(self, module, session, value, a, a_col, seed)
    }

    fn vhe_session_feed_accumulator(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P, Rg>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
    ) {
        P::vhe_session_feed_accumulator(self, module, session, node, a, a_col)
    }

    fn vhe_session_feed_accumulator_at(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P, Rg>,
        node: usize,
        a: &VecZnxBigBackendRef<'_, BE, Rg>,
        a_col: usize,
        offset: i64,
    ) {
        P::vhe_session_feed_accumulator_at(self, module, session, node, a, a_col, offset)
    }

    fn vhe_session_feed_carry(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P, Rg>,
        node: usize,
        quotient: &VecZnxBackendRef<'_, BE, Rg>,
        quotient_col: usize,
        remainder: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
    ) {
        P::vhe_session_feed_carry(self, module, session, node, quotient, quotient_col, remainder)
    }
}

impl<P, BE, Rg: Ring> VHESessionDerive<P, BE, Rg> for Prover<P>
where
    P: VHESessionFeedImpl<BE, Rg>,
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
{
    fn vhe_session_derive_tmp_bytes(&self, module: &Module<BE>, circuit: &Circuit<Rg>, trace: &Trace<BE, Rg>) -> usize {
        P::vhe_session_derive_tmp_bytes(self, module, circuit, trace)
    }

    fn vhe_session_derive<'a>(
        &self,
        module: &Module<BE>,
        session: &mut ProverSession<'_, P, Rg>,
        trace: &Trace<BE, Rg>,
        read: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        P::vhe_session_derive(self, module, session, trace, read, scratch)
    }
}

impl<P: VHEVerifyImpl<BE, Rg>, BE: Backend, Rg: Ring> VHEVerify<P, BE, Rg> for Verifier<P> {
    fn vhe_verify_tmp_bytes(
        &self,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<P, Rg>],
        chain: &CircuitChain<Rg>,
    ) -> usize {
        P::vhe_verify_tmp_bytes(self, module, circuits, chain)
    }

    fn vhe_verify_arena_bytes(
        &self,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<P, Rg>],
        chain: &CircuitChain<Rg>,
    ) -> usize {
        P::vhe_verify_arena_bytes(self, module, circuits, chain)
    }

    fn vhe_verify(
        &self,
        module: &Module<BE>,
        circuits: &[&VerifierCircuitPrepared<P, Rg>],
        chain: &CircuitChain<Rg>,
        instances: &[&Instance<BE, Rg>],
        keys: &VerifierKeys<BE, Rg>,
        anchors: &[&Anchor],
        proof: &Proof,
        arena: &mut ProofArena<P>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        P::vhe_verify(self, module, circuits, chain, instances, keys, anchors, proof, arena, scratch)
    }
}
