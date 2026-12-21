//! Tests of the proof operations: commitment, sessions, verification and their refusals.

use std::{array::from_fn, cell::Cell, iter::once_with, mem::swap, slice::from_ref};

use poulpy_hal::{
    alloc_aligned,
    api::{
        ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddNoise, VecZnxAutomorphism, VecZnxBigAddAssign, VecZnxBigAlloc,
        VecZnxBigFromSmall, VecZnxBigNormalize, VecZnxBigNormalizeCarryTmpBytes, VecZnxCopy, VecZnxFillUniformSource,
        VecZnxSwitchRing,
    },
    layouts::{
        Backend, DataView, Module, ReaderFrom, Ring, RoundingCarry, RoundingWitness, ScratchArena, ScratchOwned, Standard,
        TransferInto, VecZnx, VecZnxBackendRef, VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxShape,
        WriterTo, ZnxView, ZnxViewMut, rounding_remainder_size, vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    oep::HalVecZnxDftImpl,
    sampling::{Distribution, Noise},
    source::{PrivateSeed, PublicSeed, Source},
    test_suite::{TestBackend, download_vec_znx, upload_vec_znx},
};

use crate::{
    api::{
        VHEAnchorVerify, VHECommit, VHECommitSize, VHEProverCircuitPrepare, VHESession, VHESessionDerive, VHESessionFeed,
        VHEVerifierCircuitPrepare, VHEVerify,
    },
    capture::{ColumnEvent, ReplayEvent, ReplayPlan, RoundingShape, trace_run},
    error::{Result, VHEError},
    layouts::{
        Anchor, AnchorLaw, Circuit, CircuitChain, CircuitChainBlock, CircuitFactor, CircuitOperand, CircuitOperandRole,
        CircuitOperandRole::{Constant, Input, Key, Output},
        CircuitOutput, CircuitProof, CircuitTerm, CircuitValueKind, CircuitValueLayout, CircuitWire, Claim, Digest, Instance,
        Opening, Proof, ProofArena, ProofKind, Prover, ProverBackend, ProverCircuitPrepared, ProverSession, Rounding, Trace,
        Verifier, VerifierCircuitPrepared, VerifierKeys,
    },
    oep::{
        VHEHandleImpl, VHEOpeningTransferImpl, VHEVerifyImpl, assert_instances, assert_mask_source, assert_module_degree,
        assert_verifier_degrees, vhe_verify_masks_host, vhe_verify_masks_host_tmp_bytes, vhe_verify_preflight,
    },
    test_suite::{
        VHETestModule, VHETestProver, assert_refusal, assert_session_refusal,
        fixtures::{
            Assignment, ETA, GALOIS, PT_BOUND, SIZE, Value, accumulator, bound_circuit, carry, copy, derivation,
            derivation_circuit, derivation_values, digits, digits_circuit, digits_values, encryption, encryption_circuit,
            encryption_inputs, encryption_inputs_coined, encryption_outputs, encryption_plaintext, encryption_secret, evaluation,
            evaluation_chain, evaluation_circuit, evaluation_graph, evaluation_values, evaluation_values_after,
            evaluation_values_from, fill_trace, gather, hal_scratch, independent, instance, masks, masks_circuit, masks_values,
            narrow_sample, node, normalize, nudge, operand, rotate_by, rounded, secret_dist, set, switching, switching_chain,
            switching_values, switching_values_after, term, trace, unsampled, unsampled_circuit, unsampled_values, value,
            verifier_keys,
        },
        poisoned_scratch,
    },
};

const SEED_XR: [u8; 32] = [0x5a; 32];

/// An anchor to `columns`, as columns of a secret of `dist`, and its opening.
fn commit<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    prover: &Prover<P>,
    dist: Distribution,
    columns: &Value<BE, Rg>,
    layouts: &[CircuitValueLayout],
) -> (Anchor, Opening<P>) {
    commit_as(module, prover, AnchorLaw::Secret(dist), columns, layouts)
}

/// An anchor to `columns`, as columns of `law`, and its opening, on exactly the scratch and the arena the
/// commitment asks for.
fn commit_as<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    prover: &Prover<P>,
    law: AnchorLaw,
    columns: &Value<BE, Rg>,
    layouts: &[CircuitValueLayout],
) -> (Anchor, Opening<P>) {
    commit_view(prover, module, layouts, &vec_znx_backend_ref::<BE, Rg>(columns), law)
}

/// Commit a borrowed test vector on the exact workspace of the selected backend.
pub fn commit_view<P, BE: Backend, Rg: Ring>(
    prover: &Prover<P>,
    module: &Module<BE>,
    layouts: &[CircuitValueLayout],
    columns: &VecZnxBackendRef<'_, BE, Rg>,
    law: AnchorLaw,
) -> (Anchor, Opening<P>)
where
    P: VHETestProver<BE, Rg>,
{
    commit_views(module, prover, law, from_ref(columns), layouts)
}

/// An anchor to `columns`, each read from its own vector, as columns of `law`, and its opening.
fn commit_columns<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    prover: &Prover<P>,
    law: AnchorLaw,
    columns: &[Value<BE, Rg>],
    layouts: &[CircuitValueLayout],
) -> (Anchor, Opening<P>) {
    let views = columns.iter().map(vec_znx_backend_ref::<BE, Rg>).collect::<Vec<_>>();
    commit_views(module, prover, law, &views, layouts)
}

fn commit_views<P, BE: Backend, Rg: Ring>(
    module: &Module<BE>,
    prover: &Prover<P>,
    law: AnchorLaw,
    columns: &[VecZnxBackendRef<'_, BE, Rg>],
    layouts: &[CircuitValueLayout],
) -> (Anchor, Opening<P>)
where
    P: VHETestProver<BE, Rg>,
{
    let (mut anchor, mut opening) = (Anchor::default(), Opening::default());
    let bytes = prover.vhe_commit_tmp_bytes(module, layouts);
    let mut scratch = poisoned_scratch::<BE>(bytes);
    let mut arena = ProofArena::alloc(prover.vhe_commit_arena_bytes(module, layouts));
    prover.vhe_commit(
        module,
        law,
        &mut anchor,
        &mut opening,
        columns,
        layouts,
        &mut module.source(SEED_XR),
        &mut arena,
        &mut scratch.borrow().split_at(bytes).0,
    );
    assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));

    // Reuse the opening in the proof after the refusal, so replacing it is observable too.
    if bytes != 0 {
        let before = anchor.clone();
        let mut source = module.source(SEED_XR);
        let mut short = poisoned_scratch::<BE>(bytes);
        assert_refusal("scratch.available() < vhe_commit_tmp_bytes", || {
            prover.vhe_commit(
                module,
                law,
                &mut anchor,
                &mut opening,
                columns,
                layouts,
                &mut source,
                &mut arena,
                &mut short.borrow().split_at(bytes - 1).0,
            );
        });
        assert_eq!(anchor, before);
        assert!(source.new_private_seed().as_bytes() == module.source(SEED_XR).new_private_seed().as_bytes());
        assert!(BE::to_host_bytes(&short.data).iter().all(|&b| b == 0xA5));
    }
    (anchor, opening)
}

/// Feeds `session` every accumulator and every carry its block in progress waits for, the sum of its node on
/// `values` and what its rounding leaves: none for a proof system that asks for neither.
fn feed_accumulators<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    prover: &Prover<P>,
    session: &mut ProverSession<'_, P, Rg>,
    values: &Assignment<BE, Rg>,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    // The last of them may complete the block: what it waits for is read first.
    let (block, nodes): (usize, Vec<usize>) = (session.block(), session.pending_accumulators());
    let carries: Vec<usize> = session.pending_carries();
    for node in nodes {
        let sum = accumulator(module, session.chain().circuit(block), node, values);
        prover.vhe_session_feed_accumulator(module, session, node, &sum.to_backend_ref(), 0);
    }
    for node in carries {
        let (quotient, remainder) = carry(module, session.chain(), block, node, values);
        let remainder = remainder.as_ref().map(|remainder| vec_znx_backend_ref::<BE, Rg>(remainder));
        prover.vhe_session_feed_carry(
            module,
            session,
            node,
            &vec_znx_backend_ref::<BE, Rg>(&quotient),
            0,
            remainder.as_ref().map(|remainder| (remainder, 0)),
        );
    }
}

/// Feeds `session` everything its block in progress waits for: its accumulators and its carries, from the sums of
/// its nodes on `values`, then every value, from `values` at the same index, a sampled one with its seed.
fn feed<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    prover: &Prover<P>,
    session: &mut ProverSession<'_, P, Rg>,
    values: &Assignment<BE, Rg>,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let pending: Vec<usize> = session.pending();
    feed_accumulators(module, prover, session, values);
    for value in pending {
        let column = vec_znx_backend_ref::<BE, Rg>(&values[value]);
        match values.seeds[value] {
            Some(seed) => prover.vhe_session_feed_sampled(module, session, value, &column, 0, &PrivateSeed::from(seed)),
            None => prover.vhe_session_feed(module, session, value, &column, 0),
        }
    }
}

/// The proof of a session on `chain` fed `blocks`, the values of one block each, in exactly the arena the session
/// asks for.
fn prove<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    prover: &Prover<P>,
    circuits: &[&ProverCircuitPrepared<P, Rg>],
    chain: &CircuitChain<Rg>,
    blocks: &[&Assignment<BE, Rg>],
    anchors: &[&Anchor],
    openings: &[&Opening<P>],
) -> Proof
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(circuits, chain));
    let mut session: ProverSession<'_, P, Rg> =
        prover.vhe_session_open(circuits, chain, anchors, openings, &mut module.source(SEED_XR), &mut arena);
    for values in blocks {
        feed(module, prover, &mut session, values);
    }
    let mut proof: Proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    proof
}

/// The verdict on `proof`, on exactly the scratch and the arena the verification asks for, the scratch poisoned.
/// Once the verifier's own input is accepted, a scratch or an arena one byte short is refused before anything is
/// written, whatever the proof.
#[allow(clippy::too_many_arguments)]
fn verify<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    verifier: &Verifier<P>,
    circuits: &[&VerifierCircuitPrepared<P, Rg>],
    chain: &CircuitChain<Rg>,
    instances: &[&Instance<BE, Rg>],
    keys: &VerifierKeys<BE, Rg>,
    anchors: &[&Anchor],
    proof: &Proof,
) -> Result<()> {
    let bytes: usize = verifier.vhe_verify_tmp_bytes(module, circuits, chain);
    let arena_bytes: usize = verifier.vhe_verify_arena_bytes(module, circuits, chain);
    let verdict = |arena_bytes: usize, scratch: &mut ScratchOwned<BE>, bytes: usize| {
        let mut arena: ProofArena<P> = ProofArena::alloc(arena_bytes);
        verifier.vhe_verify(
            module,
            circuits,
            chain,
            instances,
            keys,
            anchors,
            proof,
            &mut arena,
            &mut scratch.borrow().split_at(bytes).0,
        )
    };
    let result: Result<()> = verdict(arena_bytes, &mut poisoned_scratch::<BE>(bytes), bytes);
    if bytes > 0 {
        let mut short: ScratchOwned<BE> = poisoned_scratch::<BE>(bytes);
        assert_refusal("scratch.available() < vhe_verify_tmp_bytes", || {
            verdict(arena_bytes, &mut short, bytes - 1)
        });
        assert!(BE::to_host_bytes(&short.data)[..bytes].iter().all(|&b| b == 0xA5));
    }
    if arena_bytes > 0 {
        let mut scratch: ScratchOwned<BE> = poisoned_scratch::<BE>(bytes);
        assert_refusal("the proof arena is smaller than the operation requires", || {
            verdict(arena_bytes - 1, &mut scratch, bytes)
        });
        assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0xA5));
    }
    result
}

/// The verdict on `anchor` as an anchor to columns of `layouts`, each of a secret of `dist`.
fn anchor_verify<P: VHEHandleImpl>(
    verifier: &Verifier<P>,
    anchor: &Anchor,
    dist: Distribution,
    layouts: &[CircuitValueLayout],
) -> Result<()> {
    anchor_verify_as(verifier, anchor, AnchorLaw::Secret(dist), layouts)
}

/// The verdict on `anchor` as an anchor to columns of `layouts`, each of `law`, on exactly the arena the
/// verification asks for.
fn anchor_verify_as<P: VHEHandleImpl>(
    verifier: &Verifier<P>,
    anchor: &Anchor,
    law: AnchorLaw,
    layouts: &[CircuitValueLayout],
) -> Result<()> {
    let mut arena: ProofArena<P> = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(layouts));
    verifier.vhe_anchor_verify(law, anchor, layouts, &mut arena)
}

/// Whether a proof or an anchor whose payload was altered is refused as its proof system reads it: unreadable, or
/// read and false.
fn is_payload_refusal(verdict: Result<()>) -> bool {
    matches!(verdict, Err(VHEError::Malformed | VHEError::Rejected))
}

// For one or two bytes some cuts coincide. Keep each distinct prefix once and extend even an empty payload.
fn altered_payloads(payload: &[u8]) -> impl Iterator<Item = Vec<u8>> {
    let n = payload.len();
    [n.checked_sub(1), (n > 2).then_some(n / 2), (n > 1).then_some(0)]
        .into_iter()
        .flatten()
        .map(move |end| payload[..end].to_vec())
        .chain(once_with(move || [payload, &[0]].concat()))
}

fn other_digest(digest: &Digest) -> Digest {
    let mut bytes = *digest.as_bytes();
    bytes[0] ^= 1;
    Digest::from(bytes)
}

fn serialized(value: &impl WriterTo) -> Vec<u8> {
    let mut bytes: Vec<u8> = Vec::new();
    value.write_to(&mut bytes).expect("a write into a vector succeeds");
    bytes
}

/// The value `bytes` serialize.
fn read_back<T: ReaderFrom + Default>(mut bytes: &[u8]) -> T {
    let mut value: T = T::default();
    value.read_from(&mut bytes).expect("a written value reads back");
    value
}

/// The parties of the encryption tests: the handles, the prepared circuit, a committed secret and what proves and
/// verifies statements about it.
struct Encryption<P: ProverBackend, BE: TestBackend<Rg>, Rg: Ring> {
    prover: Prover<P>,
    verifier: Verifier<P>,
    circuit: Circuit<Rg>,
    prover_circuit: ProverCircuitPrepared<P, Rg>,
    verifier_circuit: VerifierCircuitPrepared<P, Rg>,
    s: Value<BE, Rg>,
    /// The distribution of `s`, which the anchor states.
    dist: Distribution,
    anchor: Anchor,
    opening: Opening<P>,
}

impl<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring> Encryption<P, BE, Rg>
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    fn new(module: &Module<BE>, base2k: usize, params: &P::Params) -> Self {
        let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
        let circuit: Circuit<Rg> = encryption_circuit(module.prng(), module.n(), base2k, ETA);
        let s: Value<BE, Rg> = encryption_secret(module, [1; 32]);
        let dist: Distribution = secret_dist(module.n());
        let (anchor, opening) = commit(module, &prover, dist, &s, &circuit.anchor_layouts(0));
        Self {
            prover_circuit: prover.vhe_prover_circuit_prepare(&circuit),
            verifier_circuit: verifier.vhe_verifier_circuit_prepare(&circuit),
            prover,
            verifier,
            circuit,
            s,
            dist,
            anchor,
            opening,
        }
    }

    /// The values of an encryption under the committed secret, drawn from `seed`.
    fn values(&self, module: &Module<BE>, base2k: usize, seed: u8) -> Assignment<BE, Rg> {
        let mut values: Assignment<BE, Rg> = encryption_inputs(module, base2k, &self.s, [seed; 32]);
        encryption_outputs(module, base2k, &mut values);
        values
    }

    /// The proof of the chain of one encryption per entry of `blocks`, with no wire between them.
    fn prove(&self, module: &Module<BE>, blocks: &[&Assignment<BE, Rg>]) -> Proof {
        prove(
            module,
            &self.prover,
            &[&self.prover_circuit],
            &independent(&self.circuit, blocks.len()),
            blocks,
            &[&self.anchor],
            &[&self.opening],
        )
    }

    /// The instances of that chain.
    fn instances(&self, module: &Module<BE>, blocks: &[&Assignment<BE, Rg>]) -> Vec<Instance<BE, Rg>> {
        let chain: CircuitChain<Rg> = independent(&self.circuit, blocks.len());
        let instance = |(block, values): (usize, &&Assignment<BE, Rg>)| instance(module, &chain, block, values);
        blocks.iter().enumerate().map(instance).collect()
    }

    /// The verdict on `proof` as a proof of the chain of one encryption per instance.
    fn verify(&self, module: &Module<BE>, instances: &[&Instance<BE, Rg>], proof: &Proof) -> Result<()> {
        let chain: CircuitChain<Rg> = independent(&self.circuit, instances.len());
        verify(
            module,
            &self.verifier,
            &[&self.verifier_circuit],
            &chain,
            instances,
            &VerifierKeys::alloc(&chain),
            &[&self.anchor],
            proof,
        )
    }

    /// The verdict on the proof the prover writes for `values`, against their own instance.
    fn verdict(&self, module: &Module<BE>, values: &Assignment<BE, Rg>) -> Result<()> {
        let proof: Proof = self.prove(module, &[values]);
        self.verify(module, &[&self.instances(module, &[values])[0]], &proof)
    }
}

/// The node reads only the first limb. Padding errors must still change the verdict.
fn padded_inputs<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    prover: &Prover<P>,
    verifier: &Verifier<P>,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (n, base2k, k, eta) = (module.n(), 12, 11, 3);
    for kind in [
        CircuitValueKind::Private { k, bound: None },
        CircuitValueKind::Private { k, bound: Some(10) },
        CircuitValueKind::Private { k, bound: Some(0) },
        CircuitValueKind::Sampled {
            prng: module.prng(),
            eta,
            k,
        },
    ] {
        let sampled = matches!(kind, CircuitValueKind::Sampled { .. });
        let role = if sampled {
            CircuitOperandRole::Noise
        } else {
            CircuitOperandRole::Plaintext
        };
        let mut first = term(1, 0, &[(0, 1)]);
        first.factors[0] = CircuitFactor::new(0).limbs(0, 1);
        let circuit = Circuit::<Rg>::new(
            vec![value(n, base2k, 2, kind), value(n, base2k, 1, CircuitValueKind::Public)],
            vec![operand(role, 0, 1), operand(CircuitOperandRole::Output, 1, 1)],
            vec![node(vec![first], base2k, CircuitOutput::Value(1))],
        );
        let chain = independent(&circuit, 1);
        let pc = prover.vhe_prover_circuit_prepare(&circuit);
        let vc = verifier.vhe_verifier_circuit_prepare(&circuit);
        let mut values: Assignment<BE, Rg> = vec![
            vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 2),
            vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1),
        ]
        .into();
        if sampled {
            let seed = PrivateSeed::from([5; 32]);
            module.vec_znx_add_noise(
                base2k,
                k,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut values[1]),
                0,
                Noise::CenteredBinomial { eta },
                &seed,
            );
            values.seeds[0] = Some(*seed.as_bytes());
        }
        let public = instance(module, &chain, 0, &values);
        let mut input = download_vec_znx::<BE, Rg>(&values[0]);
        input
            .at_mut(0, 0)
            .copy_from_slice(download_vec_znx::<BE, Rg>(&values[1]).at(0, 0));
        for (limb, delta) in [(0, 0), (1, 1), (0, 1), (0, 1 << base2k)] {
            input.at_mut(0, limb)[0] += delta;
            values[0] = upload_vec_znx::<BE, Rg>(&input);
            input.at_mut(0, limb)[0] -= delta;
            let proof = prove(module, prover, &[&pc], &chain, &[&values], &[], &[]);
            let verdict = verify(
                module,
                verifier,
                &[&vc],
                &chain,
                &[&public],
                &VerifierKeys::alloc(&chain),
                &[],
                &proof,
            );
            let expected = if delta == 0 { Ok(()) } else { Err(VHEError::Rejected) };
            assert_eq!(verdict, expected, "a padded input is bound on every limb it holds");
        }
    }
}

/// A committed secret of a fixed Hamming weight, then sessions fed chains of one and three encryptions under it as
/// the arithmetic backend computed them, the secret once whatever their number and each noise with its seed: the
/// proofs are encryption proofs naming the anchor, verify, serialize, and depend on their inputs only.
pub fn test_vhe_verify_encryption<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let parties: Encryption<P, BE, Rg> = Encryption::new(module, base2k, params);
    let Encryption {
        prover,
        verifier,
        circuit,
        anchor,
        ..
    } = &parties;
    padded_inputs::<P, BE, Rg>(module, prover, verifier);
    for k in [1, 2] {
        let (draw, mut values) = narrow_sample::<BE, Rg>(module, k);
        let chain = independent(&draw, 1);
        let pc = prover.vhe_prover_circuit_prepare(&draw);
        let vc = verifier.vhe_verifier_circuit_prepare(&draw);
        let public = instance(module, &chain, 0, &values);
        let check = |values: &Assignment<BE, Rg>| {
            let proof = prove(module, prover, &[&pc], &chain, &[values], &[], &[]);
            verify(
                module,
                verifier,
                &[&vc],
                &chain,
                &[&public],
                &VerifierKeys::alloc(&chain),
                &[],
                &proof,
            )
        };
        assert_eq!(check(&values), Ok(()), "a raw draw is refused");
        // The first draw is +2. It rounds to 0 at k=1 and -2 at k=2.
        let unit = 1i64 << (draw.values()[0].layout.base2k - k);
        assert_eq!(download_vec_znx::<BE, Rg>(&values[0]).at(0, 0)[0], 2 * unit);
        let rounded = download_vec_znx::<BE, Rg>(&values[1]);
        assert_eq!(rounded.at(0, 0)[0], if k == 1 { 0 } else { -2 * unit });
        // Substitution preserves the public output but changes the draw bound to the seed.
        values[0] = upload_vec_znx::<BE, Rg>(&rounded);
        assert_eq!(check(&values), Err(VHEError::Rejected), "a rounded draw is accepted");
    }

    let dist: Distribution = parties.dist;
    assert_eq!(circuit.kind(), ProofKind::Encryption);

    assert_eq!(anchor_verify(verifier, anchor, dist, &circuit.anchor_layouts(0)), Ok(()));
    assert_eq!(anchor.system(), P::WIRE_TAG);
    assert_eq!(anchor.law(), AnchorLaw::Secret(dist));
    assert_eq!(anchor.layouts(), circuit.anchor_layouts(0));
    let bytes: Vec<u8> = serialized(anchor);
    assert_eq!(&read_back::<Anchor>(&bytes), anchor);
    let again: Anchor = commit(module, prover, dist, &parties.s, &circuit.anchor_layouts(0)).0;
    assert_eq!(&again, anchor, "a commitment depends on more than its inputs");
    assert_eq!(parties.prover_circuit.digest(), parties.verifier_circuit.digest());

    let mut digests: Vec<Digest> = Vec::new();
    for batch in [1u8, 3] {
        let values: Vec<Assignment<BE, Rg>> = (0..batch).map(|seed| parties.values(module, base2k, 2 + seed)).collect();
        let blocks: Vec<&Assignment<BE, Rg>> = values.iter().collect();
        let instances: Vec<Instance<BE, Rg>> = parties.instances(module, &blocks);
        let instances: Vec<&Instance<BE, Rg>> = instances.iter().collect();

        let proof: Proof = parties.prove(module, &blocks);
        assert_eq!(proof.kind(), ProofKind::Encryption);
        assert_eq!(proof.proof().system(), P::WIRE_TAG);
        assert_eq!(
            proof.claims(),
            [Claim {
                anchor: *anchor.digest()
            }]
        );
        assert_eq!(parties.verify(module, &instances, &proof), Ok(()));
        assert_eq!(
            parties.prove(module, &blocks),
            proof,
            "a proof depends on more than its inputs"
        );
        digests.push(*proof.proof().circuit());

        let bytes: Vec<u8> = serialized(&proof);
        let read: Proof = read_back::<Proof>(&bytes);
        assert_eq!(read, proof);
        assert_eq!(parties.verify(module, &instances, &read), Ok(()));
    }
    assert_ne!(digests[0], digests[1], "two chains have one digest");
}

/// Checks the public masks of [`vhe_verify_masks_host`] without a proof backend: those of a block with coins are the
/// draws of its tag, in the order and at the precisions its circuit states. Use a module degree of at least 16 and a
/// radix width in `8..=61`. Also checks [`vhe_verify_preflight`] through a verifier that implements
/// just the verification family.
pub fn test_vhe_verify_masks_host<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    masks_follow_their_tags::<BE, Rg>(module, base2k);
}

/// Checks the integer carry identities a session of [`Rounding::Carry`] is fed without a proof backend: the carry
/// `vec_znx_big_normalize` writes and the quotient layout of a circuit. Use a module degree of at least 16 and a radix
/// width in `8..=61` for which a product of two digits at the module degree is exact on `BE`.
pub fn test_vhe_session_feed_carry_arithmetic<BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    carry_holds::<BE, Rg>(module, base2k);
    quotient_holds_a_sum_at_its_bound::<BE, Rg>(module, base2k);
}

/// Checks the accumulator a session of [`Rounding::Sum`] is fed, as the suite computes it from a statement, without
/// a proof backend: a factor of half the degree of its node enters that ring before the monomial of its term
/// applies, whichever factor of a product it is, so the node has the accumulator it has on the inclusion of that
/// factor. The monomial is of the standard ring. Use a module degree of at least 16 and a radix width in `8..=61`.
pub fn test_vhe_session_feed_accumulator_arithmetic<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let n: usize = module.n();
    let rotate: i64 = if Rg::WIRE_TAG == Standard::WIRE_TAG { 1 } else { 0 };
    let of = |rotate: i64, factors: &[usize]| CircuitTerm {
        coeff: 1,
        shift: 0,
        rotate,
        factors: factors.iter().map(|&v| CircuitFactor::new(v)).collect(),
    };
    // `X^r * a + X^r * a * b + b * a`, with `a` of degree `a_n` and `b` of degree n.
    let circuit = |a_n: usize, rotate: i64| {
        let public = |n: usize, size: usize| value(n, base2k, size, CircuitValueKind::Public);
        Circuit::<Rg>::new(
            vec![public(a_n, 1), public(n, 1), public(n, 2)],
            vec![operand(Input, 0, 1), operand(Input, 1, 1), operand(Output, 2, 1)],
            vec![node(
                vec![of(rotate, &[0]), of(rotate, &[0, 1]), of(0, &[1, 0])],
                2 * base2k,
                CircuitOutput::Value(2),
            )],
        )
    };
    let mut source: Source = module.source([0x3c; 32]);
    let mut uniform = |n: usize| {
        let mut res: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1);
        module.vec_znx_fill_uniform_source(base2k, base2k, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), 0, &mut source);
        res
    };
    let (a, b): (Value<BE, Rg>, Value<BE, Rg>) = (uniform(n / 2), uniform(n));
    // The inclusion of `a` at degree n, on the host: coefficient i lands at 2i.
    let host = download_vec_znx::<BE, Rg>(&a);
    let mut included = download_vec_znx::<BE, Rg>(&vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1));
    for (i, &coeff) in host.at(0, 0).iter().enumerate() {
        included.at_mut(0, 0)[2 * i] = coeff;
    }
    let included: Value<BE, Rg> = upload_vec_znx::<BE, Rg>(&included);
    let out = || vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 2);
    let sum = |a_n: usize, rotate: i64, a: &Value<BE, Rg>| {
        let sum: VecZnxBigOwned<BE, Rg> =
            accumulator(module, &circuit(a_n, rotate), 0, &[copy(module, a), copy(module, &b), out()]);
        BE::to_host_bytes(sum.data())
    };
    assert_eq!(sum(n / 2, rotate, &a), sum(n, rotate, &included));
    if rotate != 0 {
        assert_ne!(
            sum(n, rotate, &included),
            sum(n, 0, &included),
            "the monomial changes the accumulator"
        );
    }
}

/// A verifier that implements no proving operations. Its handle holds the expected chain digest.
struct VerifierOnly;

impl ProverBackend for VerifierOnly {
    const WIRE_TAG: u32 = 78;
    const ZERO_KNOWLEDGE: bool = false;
    const ROUNDING: Rounding = Rounding::Values;
    type Params = ();
    type ProverHandle = ();
    type VerifierHandle = Digest;
    type ProverCircuit = ();
    type VerifierCircuit = ();
    type Opening = ();
    type Session = ();
    type Arena = ();
}

// SAFETY: the queries cover the common checks. This test verifier accepts no proof.
unsafe impl<BE: TestBackend<Rg>, Rg: Ring> VHEVerifyImpl<BE, Rg> for VerifierOnly {
    fn vhe_verify_tmp_bytes(
        _: &Verifier<Self>,
        _: &Module<BE>,
        _: &[&VerifierCircuitPrepared<Self, Rg>],
        chain: &CircuitChain<Rg>,
    ) -> usize {
        vhe_verify_masks_host_tmp_bytes::<BE, Rg>(chain) + BE::scratch_aligned(1)
    }

    fn vhe_verify_arena_bytes(
        _: &Verifier<Self>,
        _: &Module<BE>,
        _: &[&VerifierCircuitPrepared<Self, Rg>],
        _: &CircuitChain<Rg>,
    ) -> usize {
        3
    }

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
    ) -> Result<()> {
        let payload = vhe_verify_preflight(
            verifier,
            module,
            circuits,
            chain,
            instances,
            keys,
            anchors,
            verifier.handle(),
            proof,
            arena,
            scratch,
        )?;
        match payload {
            [42] => Err(VHEError::Rejected),
            _ => Err(VHEError::Malformed),
        }
    }
}

/// Check caller inputs before the proof, header before masks and masks before payload.
fn verify_preflight<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    chain: &CircuitChain<Rg>,
    instances: &[&Instance<BE, Rg>],
    tags: [PublicSeed; 2],
) {
    let digest = Digest::from([5; 32]);
    let verifier = Verifier::<VerifierOnly>::from_handle(digest);
    let circuit = chain.circuit(0);
    let prepared = VerifierCircuitPrepared::from_data(circuit.clone(), Digest::default(), ());
    let circuits = [&prepared];
    let keys = VerifierKeys::alloc(chain);
    let anchor = Anchor::new(
        VerifierOnly::WIRE_TAG,
        Digest::from([8; 32]),
        AnchorLaw::Secret(secret_dist(module.n())),
        vec![circuit.values()[0].layout],
        vec![],
    );
    let anchors = [&anchor];
    let tmp = verifier.vhe_verify_tmp_bytes(module, &circuits, chain);
    let bytes = verifier.vhe_verify_arena_bytes(module, &circuits, chain);
    let mut scratch = poisoned_scratch::<BE>(tmp);
    let mut check = |instances: &[&Instance<BE, Rg>], anchors: &[&Anchor], tmp, bytes, proof: &Proof| {
        verifier.vhe_verify(
            module,
            &circuits,
            chain,
            instances,
            &keys,
            anchors,
            proof,
            &mut ProofArena::from_data(bytes, ()),
            &mut scratch.borrow().split_at(tmp).0,
        )
    };
    let bad = Proof::default();
    assert_refusal("a verification needs one instance per block of its chain", || {
        check(&[], &[], 0, 0, &bad)
    });
    assert_refusal("a verification needs one anchor per anchor of its chain", || {
        check(instances, &[], 0, 0, &bad)
    });
    assert_refusal("scratch.available() < vhe_verify_tmp_bytes", || {
        check(instances, &anchors, tmp - 1, 0, &bad)
    });
    assert_refusal("the proof arena is smaller than the operation requires", || {
        check(instances, &anchors, tmp, bytes - 1, &bad)
    });
    assert_eq!(check(instances, &anchors, tmp, bytes, &bad), Err(VHEError::System));
    let mut verify = |digest, tags: &[PublicSeed], payload: &[u8]| {
        let proof = Proof::Encryption(CircuitProof::new(
            VerifierOnly::WIRE_TAG,
            digest,
            vec![Claim {
                anchor: *anchor.digest(),
            }],
            tags.to_vec(),
            payload.to_vec(),
        ));
        check(instances, &anchors, tmp, bytes, &proof)
    };
    assert_eq!(verify(Digest::default(), &[], &[]), Err(VHEError::Circuit));
    assert_eq!(verify(digest, &tags[..1], &[42]), Err(VHEError::Malformed));
    assert_eq!(verify(digest, &[tags[1], tags[0]], &[]), Err(VHEError::Rejected));
    assert_eq!(verify(digest, &tags, &[]), Err(VHEError::Malformed));
    assert_eq!(verify(digest, &tags, &[42]), Err(VHEError::Rejected));
}

/// [`vhe_verify_masks_host`] on a chain of three blocks of a circuit of three masks, the second block without coins:
/// the masks of a block with coins are the draws of its tag, each of them, in the order the circuit states and at
/// the precisions it states. [`assert_mask_source`] accepts the module, which opens ChaCha8 sources.
fn masks_follow_their_tags<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let circuit: Circuit<Rg> = masks_circuit(module.prng(), module.n(), base2k);
    let block = |coins: Option<u64>| {
        let block: CircuitChainBlock = CircuitChainBlock::in_order(0, &circuit, Vec::new());
        match coins {
            Some(sequence) => block.with_coins(0, sequence),
            None => block,
        }
    };
    let chain: CircuitChain<Rg> = CircuitChain::new(vec![circuit.clone()], vec![block(Some(5)), block(None), block(Some(6))]);
    let tags: [PublicSeed; 2] = [PublicSeed::from([1; 32]), PublicSeed::from([2; 32])];
    assert_mask_source(module, &chain);

    // The scratch is a column of the widest mask.
    let tmp_bytes: usize = vhe_verify_masks_host_tmp_bytes::<BE, Rg>(&chain);
    assert_eq!(tmp_bytes, BE::scratch_aligned(BE::vec_znx_bytes_of(module.n(), 1, SIZE)));
    let check_on = |blocks: &[Vec<Value<BE, Rg>>], tags: &[PublicSeed], bytes: usize| -> Result<()> {
        let instances: Vec<Instance<BE, Rg>> = (0..blocks.len())
            .map(|block| instance(module, &chain, block, &blocks[block]))
            .collect();
        let instances: Vec<&Instance<BE, Rg>> = instances.iter().collect();
        let mut scratch: ScratchOwned<BE> = poisoned_scratch::<BE>(bytes);
        vhe_verify_masks_host(module, &chain, &instances, tags, &mut scratch.borrow().split_at(bytes).0)
    };
    let check = |blocks: &[Vec<Value<BE, Rg>>], tags: &[PublicSeed]| check_on(blocks, tags, tmp_bytes);
    // The masks of the block without coins are the draws of a tag no proof holds.
    let honest = |tag: [u8; 32]| masks_values(module, base2k, &PublicSeed::from(tag), [0, 1, 2], 0);
    let blocks = || vec![honest([1; 32]), honest([3; 32]), honest([2; 32])];
    assert_eq!(check(&blocks(), &tags), Ok(()));

    // The tag of a block is its own.
    assert_eq!(check(&blocks(), &[tags[1], tags[0]]), Err(VHEError::Rejected));
    assert_eq!(check(&blocks(), &[tags[0], tags[0]]), Err(VHEError::Rejected));
    assert_eq!(check(&blocks(), &[tags[1], tags[1]]), Err(VHEError::Rejected));

    // Each mask of a block with coins is bound, on its first and on its last limb, and no mask of a block without.
    for block in 0..3 {
        for (value, size, _) in masks::DRAWN {
            for limb in [0, size - 1] {
                let mut forged: Vec<Vec<Value<BE, Rg>>> = blocks();
                nudge::<BE, Rg>(&mut forged[block][value], limb, 1);
                let expected: Result<()> = if block == 1 { Ok(()) } else { Err(VHEError::Rejected) };
                assert_eq!(check(&forged, &tags), expected, "a mask is not bound as its block states");
            }
        }
    }

    // The masks are drawn in the order the circuit states, each at the precision it states.
    let drawn = |order: [usize; 3], free: usize| {
        let mut forged: Vec<Vec<Value<BE, Rg>>> = blocks();
        forged[2] = masks_values(module, base2k, &tags[1], order, free);
        check(&forged, &tags)
    };
    assert_eq!(drawn([0, 1, 2], 0), Ok(()));
    assert_eq!(drawn([1, 0, 2], 0), Err(VHEError::Rejected));
    assert_eq!(drawn([0, 2, 1], 0), Err(VHEError::Rejected));
    assert_eq!(drawn([0, 1, 2], 1), Err(VHEError::Rejected));

    // The tags are one per block with coins, and the scratch that of the widest mask.
    const TAGS: &str = "the tags are not one per block of the chain with coins";
    let blocks = blocks();
    assert_eq!(check_on(&blocks, &tags, tmp_bytes), Ok(()));
    let instances = blocks
        .iter()
        .enumerate()
        .map(|(block, values)| instance(module, &chain, block, values))
        .collect::<Vec<_>>();
    let instances = instances.iter().collect::<Vec<_>>();
    verify_preflight(module, &chain, &instances, tags);
    let refuse = |message: &str, count: usize, tags: &[PublicSeed], bytes| {
        let mut scratch = poisoned_scratch::<BE>(tmp_bytes);
        assert_refusal(message, || {
            vhe_verify_masks_host(
                module,
                &chain,
                &instances[..count],
                tags,
                &mut scratch.borrow().split_at(bytes).0,
            )
        });
        assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    };
    refuse(TAGS, instances.len(), &tags[..1], tmp_bytes);
    refuse(TAGS, instances.len(), &[tags[0], tags[1], tags[1]], tmp_bytes);
    refuse(
        "the instances are not one per block of the chain",
        instances.len() - 1,
        &tags,
        tmp_bytes,
    );
    if tmp_bytes != 0 {
        refuse(
            "scratch.available() < vhe_verify_masks_host_tmp_bytes",
            instances.len(),
            &tags,
            tmp_bytes - 1,
        );
    }

    // A block that only samples still consumes one tag, but needs no mask workspace.
    let sampled = circuit.clone().with_masks(vec![]);
    let first = block(Some(5));
    let alone = CircuitChain::new(vec![sampled.clone()], vec![first.clone()]);
    assert_eq!(vhe_verify_masks_host_tmp_bytes::<BE, Rg>(&alone), 0);
    let mut scratch = poisoned_scratch::<BE>(tmp_bytes);
    let mut check_alone =
        |tags: &[PublicSeed]| vhe_verify_masks_host(module, &alone, &instances[..1], tags, &mut scratch.borrow().split_at(0).0);
    assert_eq!(check_alone(&tags[1..]), Ok(()));
    assert_refusal(TAGS, || check_alone(&[]));

    // The following masked block must draw from the second tag.
    let second = CircuitChainBlock::in_order(1, &circuit, vec![]).with_coins(0, 6);
    let both = CircuitChain::new(vec![sampled, circuit], vec![first, second]);
    let mut check_both =
        |tags: &[PublicSeed]| vhe_verify_masks_host(module, &both, &[instances[0], instances[2]], tags, &mut scratch.borrow());
    assert_eq!(check_both(&tags), Ok(()));
    assert_eq!(check_both(&[tags[1], tags[0]]), Err(VHEError::Rejected));
}

/// A block with coins that samples no value, under a committed secret: its session
/// states its coins once it holds its plaintext, and its proof holds the tag and verifies under the sequence number
/// of its chain alone. The tag depends on the plaintext and on the sequence number, and not on the mask. A body that
/// is not the rounding of its sum is refused, as are a mask that is not the draw of the tag and a tag the prover did
/// not derive.
fn coins_without_sampling<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let circuit: Circuit<Rg> = unsampled_circuit(module.n(), base2k);
    let s: Value<BE, Rg> = encryption_secret(module, [1; 32]);
    let (anchor, opening) = commit(module, &prover, secret_dist(module.n()), &s, &circuit.anchor_layouts(0));
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&circuit);
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&circuit);
    let chain = |sequence: u64| -> CircuitChain<Rg> {
        let block: CircuitChainBlock = CircuitChainBlock::in_order(0, &circuit, Vec::new()).with_coins(0, sequence);
        CircuitChain::new(vec![circuit.clone()], vec![block])
    };
    let plaintext = |seed: u8| -> Value<BE, Rg> { encryption_plaintext(module, base2k, &PrivateSeed::from([seed; 32])) };

    // A session on the chain of sequence number `sequence`, fed the plaintext of `seed`, then its encryption over the
    // mask a source of the tag the session states draws, or a source of `mask` when it is given: the proof, the
    // values of the block and the tag.
    let run = |sequence: u64, seed: u8, mask: Option<[u8; 32]>| {
        let chain: CircuitChain<Rg> = chain(sequence);
        let circuits = [&prover_circuit];
        let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session: ProverSession<'_, P, Rg> = prover.vhe_session_open(
            &circuits,
            &chain,
            &[&anchor],
            &[&opening],
            &mut module.source(SEED_XR),
            &mut arena,
        );
        let pt: Value<BE, Rg> = plaintext(seed);
        prover.vhe_session_feed(module, &mut session, unsampled::PT, &vec_znx_backend_ref::<BE, Rg>(&pt), 0);
        let (mut tag, mut unread): (PublicSeed, PrivateSeed) = (PublicSeed::from([0; 32]), PrivateSeed::from([0; 32]));
        prover.vhe_session_coins(&mut tag, &mut unread, &mut session);
        let values: Assignment<BE, Rg> = unsampled_values(module, base2k, &s, pt, &mask.map_or(tag, PublicSeed::from));
        feed(module, &prover, &mut session, &values);
        let mut proof: Proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        (proof, values, tag)
    };
    let verdict = |sequence: u64, values: &Assignment<BE, Rg>, proof: &Proof| -> Result<()> {
        let chain: CircuitChain<Rg> = chain(sequence);
        let instance: Instance<BE, Rg> = instance(module, &chain, 0, values);
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&instance],
            &VerifierKeys::alloc(&chain),
            &[&anchor],
            proof,
        )
    };

    // The proof holds the tag the session stated, and is of the sequence number of its chain.
    let (proof, values, tag) = run(3, 1, None);
    assert_eq!(proof.tags(), [tag]);
    assert_eq!(verdict(3, &values, &proof), Ok(()));
    assert_eq!(verdict(4, &values, &proof), Err(VHEError::Circuit));

    // The mask is the visible column, even when its storage contains unrelated words.
    let statement = chain(3);
    let mut windowed = instance(module, &statement, 0, &values);
    let n = module.n();
    let mut backing = vec_znx_alloc_zeroed::<BE, Rg>(2 * n, 1, 2 * SIZE);
    let shape = backing.shape().window_coeffs(n / 2, n).window_limbs(1, 2, SIZE);
    module.vec_znx_copy(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut backing).with_shape(shape),
        0,
        &vec_znx_backend_ref::<BE, Rg>(&values[unsampled::A]),
        0,
    );
    *windowed.at_mut(unsampled::A) = backing.with_shape(shape);
    assert_eq!(
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &statement,
            &[&windowed],
            &VerifierKeys::alloc(&statement),
            &[&anchor],
            &proof
        ),
        Ok(())
    );

    // The same block has the same tag and the same proof. Another plaintext has another tag, and so does another
    // sequence number.
    let again = run(3, 1, None);
    assert!(
        again.0 == proof && again.2 == tag,
        "the coins depend on more than their inputs"
    );
    assert!(run(3, 2, None).2 != tag && run(4, 1, None).2 != tag);

    // A body one unit of its rounding away from the rounding of the sum, and one that is no multiple of that unit.
    let unit: i64 = 1 << (SIZE * base2k - circuit.nodes()[0].k);
    for delta in [unit, -unit, unit / 2] {
        let mut moved: Assignment<BE, Rg> = unsampled_values(module, base2k, &s, plaintext(1), &tag);
        nudge::<BE, Rg>(&mut moved[unsampled::C], SIZE - 1, delta);
        assert_eq!(
            verdict(3, &moved, &proof),
            Err(VHEError::Rejected),
            "a moved body is accepted"
        );
    }

    // A mask that is the draw of another seed than the tag of its block, which is the tag of the block all the same.
    let chosen: PublicSeed = PublicSeed::from([8; 32]);
    let (forged, drawn, stated) = run(3, 1, Some(*chosen.as_bytes()));
    assert!(stated == tag);
    assert_eq!(verdict(3, &drawn, &forged), Err(VHEError::Rejected));

    // A tag the prover chose is refused though the mask is its draw: the proof states the tag of the coins.
    let inner: &CircuitProof = forged.proof();
    let retagged: Proof = Proof::Encryption(CircuitProof::new(
        P::WIRE_TAG,
        *inner.circuit(),
        inner.claims().to_vec(),
        vec![chosen],
        inner.payload().to_vec(),
    ));
    assert_eq!(verdict(3, &drawn, &retagged), Err(VHEError::Rejected));
}

/// Encryptions with coins under a committed secret. A session states the tag and the seed of a block once it holds
/// its plaintext, and the proof of the encryption drawn from them holds the tag and verifies under the sequence
/// numbers of its chain alone. The coins depend on the plaintext, on the sequence number and on the place of the
/// block. Noise they did not draw is refused, as are a mask that is not the draw of the tag and a tag the prover
/// did not derive. A block that samples no value has coins too, of which it reads the tag.
/// The seed draws under the PRNG of the module and the tag under ChaCha8: on the ChaCha8 module of
/// [`vhe_backend_test_suite!`](crate::vhe_backend_test_suite) the two are the same PRNG.
pub fn test_vhe_session_coins<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    /// The tag and the seed a session stated of a block.
    type Coins = (PublicSeed, [u8; 32]);

    let parties: Encryption<P, BE, Rg> = Encryption::new(module, base2k, params);
    let Encryption {
        prover,
        verifier,
        circuit,
        prover_circuit,
        verifier_circuit,
        anchor,
        opening,
        ..
    } = &parties;
    let chain = |sequences: &[u64]| -> CircuitChain<Rg> {
        let block = |sequence: &u64| CircuitChainBlock::in_order(0, circuit, Vec::new()).with_coins(0, *sequence);
        CircuitChain::new(vec![circuit.clone()], sequences.iter().map(block).collect())
    };
    let circuits = [prover_circuit];
    let stated = |session: &mut ProverSession<'_, P, Rg>| -> (PublicSeed, PrivateSeed) {
        let (mut tag, mut seed): (PublicSeed, PrivateSeed) = (PublicSeed::from([0; 32]), PrivateSeed::from([0; 32]));
        prover.vhe_session_coins(&mut tag, &mut seed, session);
        (tag, seed)
    };

    // Override the mask, the noise source or the seed argument independently.
    // Blocks without coins use the ordinary encryption fixture.
    type Party<'p, P> = (&'p Anchor, &'p Opening<P>);
    type Other = [Option<[u8; 32]>; 3];
    let run_as = |(anchor, opening): Party<'_, P>, chain: &CircuitChain<Rg>, plaintexts: &[u8], [mask, noise, fed]: Other| {
        let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, chain));
        let mut session: ProverSession<'_, P, Rg> = prover.vhe_session_open(
            &circuits,
            chain,
            &[anchor],
            &[opening],
            &mut module.source(SEED_XR),
            &mut arena,
        );
        let (mut blocks, mut coins): (Vec<Assignment<BE, Rg>>, Vec<Coins>) = (Vec::new(), Vec::new());
        for (block, plaintext) in plaintexts.iter().enumerate() {
            if chain.blocks()[block].coins.is_none() {
                let values: Assignment<BE, Rg> = parties.values(module, base2k, *plaintext);
                feed(module, prover, &mut session, &values);
                blocks.push(values);
                continue;
            }
            let pt: Value<BE, Rg> = encryption_plaintext(module, base2k, &PrivateSeed::from([*plaintext; 32]));
            prover.vhe_session_feed(module, &mut session, encryption::PT, &vec_znx_backend_ref::<BE, Rg>(&pt), 0);

            // Stating the coins feeds nothing, and states them again.
            let pending: Vec<usize> = session.pending();
            let (tag, seed): (PublicSeed, PrivateSeed) = stated(&mut session);
            let again: (PublicSeed, PrivateSeed) = stated(&mut session);
            assert!(again.0 == tag && again.1.as_bytes() == seed.as_bytes());
            assert_eq!(session.pending(), pending);
            coins.push((tag, *seed.as_bytes()));

            let expanded: PublicSeed = mask.map_or(tag, PublicSeed::from);
            let drawn: PrivateSeed = PrivateSeed::from(noise.unwrap_or(*seed.as_bytes()));
            let mut values: Assignment<BE, Rg> =
                encryption_inputs_coined::<BE, Rg>(module, base2k, &parties.s, pt, &expanded, &drawn);
            encryption_outputs(module, base2k, &mut values);
            if let Some(other) = fed {
                *values
                    .seeds
                    .iter_mut()
                    .flatten()
                    .next()
                    .expect("the encryption samples noise") = other;
            }
            feed(module, prover, &mut session, &values);
            blocks.push(values);
        }
        let mut proof: Proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        (proof, blocks, coins)
    };
    let run = |chain: &CircuitChain<Rg>, plaintexts: &[u8], noise: Option<[u8; 32]>| {
        run_as((anchor, opening), chain, plaintexts, [None, noise, None])
    };
    let verdict = |chain: &CircuitChain<Rg>, blocks: &[Assignment<BE, Rg>], proof: &Proof| -> Result<()> {
        let instances: Vec<Instance<BE, Rg>> = (0..blocks.len())
            .map(|block| instance(module, chain, block, &blocks[block]))
            .collect();
        let instances: Vec<&Instance<BE, Rg>> = instances.iter().collect();
        verify(
            module,
            verifier,
            &[verifier_circuit],
            chain,
            &instances,
            &VerifierKeys::alloc(chain),
            &[anchor],
            proof,
        )
    };

    // The proof holds the tags the session stated, and is of the sequence numbers of its chain.
    let (proof, blocks, coins) = run(&chain(&[3, 4]), &[1, 2], None);
    assert_eq!(proof.tags(), [coins[0].0, coins[1].0]);
    assert_eq!(verdict(&chain(&[3, 4]), &blocks, &proof), Ok(()));
    assert_eq!(verdict(&chain(&[3, 5]), &blocks, &proof), Err(VHEError::Circuit));
    assert_eq!(verdict(&chain(&[4, 3]), &blocks, &proof), Err(VHEError::Circuit));
    assert_eq!(verdict(&independent(circuit, 2), &blocks, &proof), Err(VHEError::Circuit));
    let bytes: Vec<u8> = serialized(&proof);
    let read: Proof = read_back::<Proof>(&bytes);
    assert_eq!(read, proof);
    assert_eq!(verdict(&chain(&[3, 4]), &blocks, &read), Ok(()));

    // The coins of a block are a function of what they derive from: the same blocks have the same coins and the
    // same proof. Another plaintext gives other ones, and so do another sequence number, another place in the
    // chain, another chain around the block, and another anchor to the same secret, here one of another law.
    let again = run(&chain(&[3, 4]), &[1, 2], None);
    assert!(
        again.0 == proof && again.2 == coins,
        "the coins depend on more than their inputs"
    );
    let other = commit(
        module,
        prover,
        Distribution::TernaryProb(0.5),
        &parties.s,
        &circuit.anchor_layouts(0),
    );
    let all: Vec<Coins> = [
        coins.clone(),
        run(&chain(&[3, 4]), &[2, 2], None).2[..1].to_vec(),
        run(&chain(&[4, 3]), &[1, 2], None).2,
        run(&chain(&[3, 3]), &[1, 1], None).2,
        run(&chain(&[3, 5]), &[1, 2], None).2[..1].to_vec(),
        run_as((&other.0, &other.1), &chain(&[3, 4]), &[1, 2], [None; 3]).2,
    ]
    .concat();
    for (index, (tag, seed)) in all.iter().enumerate() {
        assert_ne!(tag.as_bytes(), seed);
        assert!(all[index + 1..].iter().all(|(other_tag, other_seed)| {
            tag != other_tag && seed != other_seed && tag.as_bytes() != other_seed && seed != other_tag.as_bytes()
        }));
    }

    // A chain has blocks with coins and blocks without, in any order.
    for coined in [[true, false], [false, true]] {
        let block = |coined: &bool| {
            let block: CircuitChainBlock = CircuitChainBlock::in_order(0, circuit, Vec::new());
            if *coined { block.with_coins(0, 3) } else { block }
        };
        let mixed: CircuitChain<Rg> = CircuitChain::new(vec![circuit.clone()], coined.iter().map(block).collect());
        let (proof, blocks, coins) = run(&mixed, &[1, 2], None);
        assert_eq!(proof.tags(), [coins[0].0]);
        assert_eq!(verdict(&mixed, &blocks, &proof), Ok(()));
        assert_eq!(verdict(&chain(&[3, 3]), &blocks, &proof), Err(VHEError::Circuit));
    }

    // Noise that is the draw of the seed the session was fed with it, as a chain without coins accepts it, is
    // refused when that seed is not the one of the coins.
    let (forged, drawn, _) = run(&chain(&[3, 4]), &[1, 2], Some([9; 32]));
    assert_eq!(parties.verdict(module, &drawn[0]), Ok(()));
    assert_eq!(verdict(&chain(&[3, 4]), &drawn, &forged), Err(VHEError::Rejected));

    // Change only the seed argument. The columns are still exactly the draws of the coins.
    let (forged, drawn, _) = run_as((anchor, opening), &chain(&[3]), &[1], [None, None, Some([9; 32])]);
    assert_eq!(verdict(&chain(&[3]), &drawn, &forged), Err(VHEError::Rejected));

    // So is a mask that is the draw of another seed than the tag of its block.
    let (forged, drawn, _) = run_as((anchor, opening), &chain(&[3, 4]), &[1, 2], [Some([8; 32]), None, None]);
    assert_eq!(parties.verdict(module, &drawn[0]), Ok(()));
    assert_eq!(verdict(&chain(&[3, 4]), &drawn, &forged), Err(VHEError::Rejected));
    // The mask check precedes payload decoding.
    let short = Proof::Encryption(CircuitProof::new(
        P::WIRE_TAG,
        *forged.proof().circuit(),
        forged.claims().to_vec(),
        forged.tags().to_vec(),
        Vec::new(),
    ));
    assert_eq!(verdict(&chain(&[3, 4]), &drawn, &short), Err(VHEError::Rejected));
    // A header fault precedes a forged mask: another system, another kind, another chain and another anchor.
    let headed = |system: u32, encryption: bool, claims: Vec<Claim>| {
        let inner = forged.proof();
        let proof = CircuitProof::new(
            system,
            *inner.circuit(),
            claims,
            inner.tags().to_vec(),
            inner.payload().to_vec(),
        );
        if encryption {
            Proof::Encryption(proof)
        } else {
            Proof::Circuit(proof)
        }
    };
    let claims = || forged.claims().to_vec();
    let foreign = vec![Claim {
        anchor: Digest::from([0xEE; 32]),
    }];
    for (chain, proof, expected) in [
        (chain(&[3, 4]), headed(P::WIRE_TAG ^ 1, true, claims()), VHEError::System),
        (chain(&[3, 4]), headed(P::WIRE_TAG, false, claims()), VHEError::Kind),
        (chain(&[3, 5]), headed(P::WIRE_TAG, true, claims()), VHEError::Circuit),
        (chain(&[3, 4]), headed(P::WIRE_TAG, true, foreign), VHEError::Anchor),
    ] {
        assert_eq!(verdict(&chain, &drawn, &proof), Err(expected));
    }
    masks_follow_their_tags::<BE, Rg>(module, base2k);
    coins_without_sampling::<P, BE, Rg>(module, base2k, params);

    // A tag the prover did not derive, and tags that are not one per block with coins.
    let with_tags = |proof: &Proof, tags: &[PublicSeed]| {
        let inner: &CircuitProof = proof.proof();
        Proof::Encryption(CircuitProof::new(
            P::WIRE_TAG,
            *inner.circuit(),
            inner.claims().to_vec(),
            tags.to_vec(),
            inner.payload().to_vec(),
        ))
    };
    let tags: [PublicSeed; 2] = [coins[0].0, coins[1].0];
    let tagged = |tags: &[PublicSeed]| verdict(&chain(&[3, 4]), &blocks, &with_tags(&proof, tags));
    assert_eq!(tagged(&tags), Ok(()));
    assert_eq!(tagged(&[tags[1], tags[0]]), Err(VHEError::Rejected));
    assert_eq!(tagged(&[tags[0], PublicSeed::from(coins[1].1)]), Err(VHEError::Rejected));
    assert_eq!(tagged(&tags[..1]), Err(VHEError::Malformed));
    assert_eq!(tagged(&[tags[0], tags[1], tags[1]]), Err(VHEError::Malformed));

    // A tag the prover chose is refused though the mask is its draw: the proof states the tag of the coins, which
    // the mask is not the draw of.
    let chosen: PublicSeed = PublicSeed::from([8; 32]);
    let (proof, drawn, coins) = run_as((anchor, opening), &chain(&[3]), &[1], [Some(*chosen.as_bytes()), None, None]);
    assert_eq!(
        verdict(&chain(&[3]), &drawn, &with_tags(&proof, &[chosen])),
        Err(VHEError::Rejected)
    );
    assert_eq!(verdict(&chain(&[3]), &drawn, &proof), Err(VHEError::Rejected));
    assert_eq!(proof.tags(), [coins[0].0]);

    // A session states the coins of a block that has some, once it holds its private values.
    for (coined, chain) in [(true, chain(&[3])), (false, independent(circuit, 1))] {
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session = prover.vhe_session_open(
            &circuits,
            &chain,
            &[anchor],
            &[opening],
            &mut module.source(SEED_XR),
            &mut arena,
        );
        let refuse = |session: &mut ProverSession<'_, P, Rg>, message: &str| {
            let mut tag = PublicSeed::from([0xA5; 32]);
            let mut seed = PrivateSeed::from([0x5A; 32]);
            assert_session_refusal(session, message, |s| {
                prover.vhe_session_coins(&mut tag, &mut seed, s);
            });
            assert_eq!(tag.as_bytes(), &[0xA5; 32]);
            assert!(seed.as_bytes() == &[0x5A; 32]);
        };
        if coined {
            refuse(
                &mut session,
                "a session derives the coins of a block before it holds its private inputs",
            );
        }
        let pt = encryption_plaintext::<BE, Rg>(module, base2k, &PrivateSeed::from([1; 32]));
        prover.vhe_session_feed(module, &mut session, encryption::PT, &vec_znx_backend_ref::<BE, Rg>(&pt), 0);
        if coined {
            stated(&mut session);
        } else {
            refuse(&mut session, "a session derives the coins of a block that has none");
        }
    }
}

/// A chain of one circuit of public values only, with an automorphism, a product, coefficients, three roundings,
/// two radix widths and an integrality constraint: its proof is a circuit proof, and its input, its key and each
/// output are bound.
pub fn test_vhe_verify_circuit<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let circuit: Circuit<Rg> = evaluation_circuit(module.n(), base2k);
    let chain: CircuitChain<Rg> = independent(&circuit, 1);
    assert_eq!(chain.kind(), ProofKind::Circuit);
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&circuit);
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&circuit);

    let mut values: Assignment<BE, Rg> = evaluation_values(module, base2k, [3; 32]);
    let proof: Proof = prove(module, &prover, &[&prover_circuit], &chain, &[&values], &[], &[]);
    assert_eq!(proof.kind(), ProofKind::Circuit);
    assert!(proof.claims().is_empty());
    let verdict = |values: &[Value<BE, Rg>]| {
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&instance(module, &chain, 0, values)],
            &verifier_keys(module, &chain, &[values]),
            &[],
            &proof,
        )
    };
    assert_eq!(verdict(&values), Ok(()));

    // An input, the key and each output, off by one unit of its last limb.
    for index in [evaluation::A, evaluation::U].into_iter().chain(evaluation::OUTPUTS) {
        let limb: usize = values[index].size() - 1;
        nudge::<BE, Rg>(&mut values[index], limb, 1);
        assert_eq!(verdict(&values), Err(VHEError::Rejected), "a value is not bound");
        nudge::<BE, Rg>(&mut values[index], limb, -1);
    }
    assert_eq!(verdict(&values), Ok(()));
}

/// Both blocks multiply the same forwarded input by zero. The outputs alone cannot
/// distinguish two statements, so the verifier must bind the input at its source.
pub fn test_vhe_verify_forwarded_input<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let c = Circuit::<Rg>::new(
        vec![value(module.n(), base2k, 1, CircuitValueKind::Public); 3],
        vec![
            operand(CircuitOperandRole::Input, 0, 2),
            operand(CircuitOperandRole::Output, 2, 1),
        ],
        vec![node(vec![term(1, 0, &[(0, 1), (1, 1)])], base2k, CircuitOutput::Value(2))],
    );
    let wire = CircuitWire {
        block: 0,
        from: 0,
        to: 0,
    };
    let chain = CircuitChain::new(
        vec![c.clone()],
        vec![CircuitChainBlock::new(0, vec![]), CircuitChainBlock::new(0, vec![wire])],
    );
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let pc = prover.vhe_prover_circuit_prepare(&c);
    let vc = verifier.vhe_verifier_circuit_prepare(&c);
    let zero = || vec_znx_alloc_zeroed::<BE, Rg>(module.n(), 1, 1);
    let mut values: Assignment<BE, Rg> = vec![zero(), zero(), zero()].into();
    set::<BE, Rg>(&mut values[0], 0, 1);
    let proof = prove(module, &prover, &[&pc], &chain, &[&values, &values], &[], &[]);
    let mut first = instance(module, &chain, 0, &values);
    let second = instance(module, &chain, 1, &values);
    assert!(second.get(0).is_none());
    let keys = VerifierKeys::alloc(&chain);
    let verdict = |source: &Instance<BE, Rg>| verify(module, &verifier, &[&vc], &chain, &[source, &second], &keys, &[], &proof);
    assert_eq!(verdict(&first), Ok(()));
    nudge::<BE, Rg>(first.at_mut(0), 0, 1);
    assert_eq!(verdict(&first), Err(VHEError::Rejected));
}

/// A gadget product on the limbs of its input, with a monomial, a coefficient and an output written limb by limb,
/// over two wired blocks, its evaluation key and its constant each held by the verifier or anchored: the proof is a
/// circuit proof naming the anchors, the verifier holds no anchored column, and every value it holds or has an
/// anchor to is bound.
pub fn test_vhe_verify_anchored_keys<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let mut first: Assignment<BE, Rg> = switching_values(module, base2k, [9; 32]);
    let mut second: Assignment<BE, Rg> = switching_values_after(module, base2k, &first, None);
    // Another key, off by one unit of the last limb of one column, and one with a limb at half its radix.
    let mut other: Assignment<BE, Rg> = switching_values(module, base2k, [9; 32]);
    nudge::<BE, Rg>(&mut other[switching::K + 1], SIZE - 1, 1);
    let mut loose: Assignment<BE, Rg> = switching_values(module, base2k, [9; 32]);
    set::<BE, Rg>(&mut loose[switching::K + SIZE - 1], 1, 1 << (base2k - 1));

    for (key_anchored, constant_anchored) in [(false, false), (true, false), (false, true), (true, true)] {
        let chain: CircuitChain<Rg> = switching_chain(module.n(), base2k, key_anchored, constant_anchored, [0, 0]);
        let circuit: &Circuit<Rg> = chain.circuit(0);
        assert_eq!(chain.kind(), ProofKind::Circuit);
        assert_eq!(chain.anchors().len(), key_anchored as usize + constant_anchored as usize);
        let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(circuit);
        let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(circuit);

        // One anchor per anchored operand, to its columns, which are canonical, each read from its own vector: an
        // anchor is to columns, wherever they are read from.
        let commit_to = |values: &Assignment<BE, Rg>| -> (Vec<Anchor>, Vec<Opening<P>>) {
            let commit = |(anchor, operand)| {
                let layouts: Vec<CircuitValueLayout> = circuit.anchor_layouts(anchor);
                let operand: &CircuitOperand = operand;
                let columns: &[Value<BE, Rg>] = &values[operand.start..operand.start + operand.cols];
                let committed = commit_columns(module, &prover, AnchorLaw::Canonical, columns, &layouts);
                let gathered = commit_as(module, &prover, AnchorLaw::Canonical, &gather(module, columns), &layouts);
                assert_eq!(
                    committed.0, gathered.0,
                    "an anchor depends on the vectors its columns are read from"
                );
                committed
            };
            circuit.anchors().iter().enumerate().map(commit).unzip()
        };
        let (anchors, openings) = commit_to(&first);
        for (index, anchor) in anchors.iter().enumerate() {
            let layouts: Vec<CircuitValueLayout> = circuit.anchor_layouts(index);
            assert_eq!(anchor.law(), AnchorLaw::Canonical);
            assert_eq!(anchor.layouts(), layouts);
            assert_eq!(anchor_verify_as(&verifier, anchor, AnchorLaw::Canonical, &layouts), Ok(()));
            let bytes: Vec<u8> = serialized(anchor);
            assert_eq!(&read_back::<Anchor>(&bytes), anchor);
        }
        let (anchors, openings): (Vec<&Anchor>, Vec<&Opening<P>>) = (anchors.iter().collect(), openings.iter().collect());

        let proof: Proof = prove(
            module,
            &prover,
            &[&prover_circuit],
            &chain,
            &[&first, &second],
            &anchors,
            &openings,
        );
        assert_eq!(proof.kind(), ProofKind::Circuit);
        let claims: Vec<Claim> = anchors
            .iter()
            .map(|anchor| Claim {
                anchor: *anchor.digest(),
            })
            .collect();
        assert_eq!(proof.claims(), claims);
        let bytes: Vec<u8> = serialized(&proof);
        assert_eq!(read_back::<Proof>(&bytes), proof);

        // The verifier holds the key and the constant it has no anchor to, and neither end of the wire.
        let keys: VerifierKeys<BE, Rg> = verifier_keys(module, &chain, &[&first]);
        let held: Vec<bool> = (0..keys.len()).map(|column| keys.get(column).is_some()).collect();
        assert_eq!(held, [vec![!key_anchored; SIZE], vec![!constant_anchored]].concat());
        let verdict = |first: &[Value<BE, Rg>], second: &[Value<BE, Rg>], anchors: &[&Anchor], proof: &Proof| {
            verify(
                module,
                &verifier,
                &[&verifier_circuit],
                &chain,
                &[&instance(module, &chain, 0, first), &instance(module, &chain, 1, second)],
                &verifier_keys(module, &chain, &[first]),
                anchors,
                proof,
            )
        };
        assert_eq!(verdict(&first, &second, &anchors, &proof), Ok(()));

        // A proof is of the values its session was fed, those the verifier supplies included: from a session fed
        // another key than the one the verifier holds, it is refused, though the values of the verifier satisfy
        // the chain. An anchored key is the opening's: the session is fed none, and only what it is fed of the
        // products of the other key tells the two sessions apart. Their accumulators are other sums. Their carries
        // are those of the first where one unit of a key moves a sum by less than its rounding keeps: the session
        // is then fed what the first was, and writes its proof.
        let fed_other: Proof = prove(
            module,
            &prover,
            &[&prover_circuit],
            &chain,
            &[&other, &second],
            &anchors,
            &openings,
        );
        let same_carries = || {
            let equal =
                |a: &Value<BE, Rg>, b: &Value<BE, Rg>| download_vec_znx::<BE, Rg>(a).raw() == download_vec_znx::<BE, Rg>(b).raw();
            (0..circuit.nodes().len())
                .filter(|&node| circuit.quotient(node).is_some())
                .all(|node| {
                    let (q, r) = carry(module, &chain, 0, node, &first);
                    let (other_q, other_r) = carry(module, &chain, 0, node, &other);
                    equal(&q, &other_q)
                        && match (&r, &other_r) {
                            (None, None) => true,
                            (Some(a), Some(b)) => equal(a, b),
                            _ => false,
                        }
                })
        };
        let expected: Result<()> = match (key_anchored, P::ROUNDING) {
            (true, Rounding::Values) => Ok(()),
            (true, Rounding::Carry) if same_carries() => Ok(()),
            _ => Err(VHEError::Rejected),
        };
        assert_eq!(verdict(&first, &second, &anchors, &fed_other), expected);
        if expected.is_ok() {
            assert_eq!(fed_other, proof, "identical feeds must yield the same proof");
        }

        // The values the verifier holds, off by one unit of their last limb: the input and the first output of
        // the first block, the outputs of the second, and the key and the constant when they are public.
        let mut bound: Vec<(usize, usize)> = vec![(0, switching::A), (0, switching::O), (1, switching::O), (1, switching::E)];
        if !key_anchored {
            bound.push((0, switching::K + SIZE - 1));
        }
        if !constant_anchored {
            bound.push((0, switching::C));
        }
        for (block, index) in bound {
            for (delta, expected) in [(1, Err(VHEError::Rejected)), (-1, Ok(()))] {
                let value: &mut Value<BE, Rg> = if block == 0 { &mut first[index] } else { &mut second[index] };
                nudge::<BE, Rg>(value, SIZE - 1, delta);
                assert_eq!(
                    verdict(&first, &second, &anchors, &proof),
                    expected,
                    "a value of a block is not bound"
                );
            }
        }

        if !key_anchored {
            continue;
        }
        // The anchors of another key: the proof does not name them, and a proof that does, of a session fed the
        // values this key gives, is not of the key they commit to.
        let (other_anchors, other_openings) = commit_to(&other);
        let (other_anchors, other_openings): (Vec<&Anchor>, Vec<&Opening<P>>) =
            (other_anchors.iter().collect(), other_openings.iter().collect());
        assert_ne!(other_anchors[0].digest(), anchors[0].digest());
        assert_eq!(verdict(&first, &second, &other_anchors, &proof), Err(VHEError::Anchor));
        // A session opened with the opening of another key than its anchor commits to proves nothing of the
        // anchored one.
        let mut mixed: Vec<&Opening<P>> = openings.clone();
        mixed[0] = other_openings[0];
        let misopened: Proof = prove(
            module,
            &prover,
            &[&prover_circuit],
            &chain,
            &[&first, &second],
            &anchors,
            &mixed,
        );
        assert_eq!(verdict(&first, &second, &anchors, &misopened), Err(VHEError::Rejected));
        let unbound: Proof = prove(
            module,
            &prover,
            &[&prover_circuit],
            &chain,
            &[&first, &second],
            &other_anchors,
            &other_openings,
        );
        assert_eq!(verdict(&first, &second, &other_anchors, &unbound), Err(VHEError::Rejected));

        // An anchor of another law does not stand for the key: a verification panics on it whatever the proof, as a
        // session does.
        let layouts: Vec<CircuitValueLayout> = circuit.anchor_layouts(0);
        let secret = AnchorLaw::Secret(Distribution::ZERO);
        let as_secret = Anchor::new(
            P::WIRE_TAG,
            *anchors[0].digest(),
            secret,
            layouts.clone(),
            anchors[0].payload().to_vec(),
        );
        let mut with_secret: Vec<&Anchor> = anchors.clone();
        with_secret[0] = &as_secret;
        let off = "an anchor does not commit to the operand its chain anchors";
        for proof in [&proof, &unbound, &Proof::default()] {
            assert_refusal(off, || verdict(&first, &second, &with_secret, proof));
        }
        let circuits = [&prover_circuit];
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut source = module.source(SEED_XR);
        assert_refusal(off, || {
            prover.vhe_session_open(&circuits, &chain, &with_secret, &openings, &mut source, &mut arena);
        });
        assert!(source.new_private_seed().as_bytes() == module.source(SEED_XR).new_private_seed().as_bytes());
        let mut other_layouts = layouts.clone();
        other_layouts.push(layouts[0]);
        assert_eq!(
            anchor_verify_as(&verifier, anchors[0], AnchorLaw::Canonical, &other_layouts),
            Err(VHEError::Anchor)
        );

        // An anchor to a column that is not canonical.
        let loose: Anchor = commit_to(&loose).0.swap_remove(0);
        assert_eq!(
            anchor_verify_as(&verifier, &loose, AnchorLaw::Canonical, &layouts),
            Err(VHEError::Rejected)
        );
    }
}

/// Two wired blocks of one circuit that read two evaluation keys of the chain and one constant, the first block the
/// second key: a session waits for a key in the block that first names it, the verifier holds or has an anchor to
/// each key at its place in the chain, and a key at the place of the other is refused.
pub fn test_vhe_session_feed_block_keys<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let first: Assignment<BE, Rg> = switching_values(module, base2k, [9; 32]);
    let mut second: Assignment<BE, Rg> = switching_values_after(module, base2k, &first, Some([10; 32]));
    let key: Vec<usize> = (switching::K..switching::K + SIZE).collect();

    for key_anchored in [false, true] {
        let chain: CircuitChain<Rg> = switching_chain(module.n(), base2k, key_anchored, false, [1, 0]);
        let circuit: &Circuit<Rg> = chain.circuit(0);
        assert_eq!((chain.keys().len(), chain.constants().len()), (2, 1));
        assert_eq!(chain.anchors().len(), 2 * key_anchored as usize);
        // Key `j` of the chain is at columns `j * SIZE..` of the keys, and the constant after both.
        let columns = |block: usize| -> Vec<usize> { chain.shared_columns(block).into_iter().flatten().collect() };
        assert_eq!(columns(0), (SIZE..2 * SIZE).chain([2 * SIZE]).collect::<Vec<usize>>());
        assert_eq!(columns(1), (0..SIZE).chain([2 * SIZE]).collect::<Vec<usize>>());
        if key_anchored {
            assert_eq!((chain.block_anchors(0), chain.block_anchors(1)), (vec![1], vec![0]));
        }
        let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(circuit);
        let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(circuit);

        // The anchors of the chain, in its order: to the key of the second block, then to the key of the first.
        let layouts: Vec<CircuitValueLayout> = chain.keys()[0].layouts.clone();
        let commit = |values: &Assignment<BE, Rg>| {
            let columns: Value<BE, Rg> = gather(module, &values[switching::K..switching::K + SIZE]);
            commit_as(module, &prover, AnchorLaw::Canonical, &columns, &layouts)
        };
        let (anchors, openings): (Vec<Anchor>, Vec<Opening<P>>) = match key_anchored {
            true => [commit(&second), commit(&first)].into_iter().unzip(),
            false => (Vec::new(), Vec::new()),
        };
        let (anchors, openings): (Vec<&Anchor>, Vec<&Opening<P>>) = (anchors.iter().collect(), openings.iter().collect());

        // The second block waits for its key, which the first did not name, unless it is anchored, and not for
        // the constant.
        let circuits = [&prover_circuit];
        let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session: ProverSession<'_, P, Rg> = prover.vhe_session_open(
            &circuits,
            &chain,
            &anchors,
            &openings,
            &mut module.source(SEED_XR),
            &mut arena,
        );
        feed(module, &prover, &mut session, &first);
        assert_eq!(session.block(), 1);
        let pending: Vec<usize> = session.pending();
        assert!(key.iter().all(|value| pending.contains(value) != key_anchored));
        assert!(!pending.contains(&switching::C) && !pending.contains(&switching::A));
        feed(module, &prover, &mut session, &second);
        let mut proof: Proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);

        let verdict = |blocks: [&[Value<BE, Rg>]; 2], second: &[Value<BE, Rg>], anchors: &[&Anchor], proof: &Proof| {
            verify(
                module,
                &verifier,
                &[&verifier_circuit],
                &chain,
                &[&instance(module, &chain, 0, &first), &instance(module, &chain, 1, second)],
                &verifier_keys(module, &chain, &blocks),
                anchors,
                proof,
            )
        };
        assert_eq!(verdict([&first, &second], &second, &anchors, &proof), Ok(()));

        match key_anchored {
            // The verifier holds each key at its place: the keys of the two blocks exchanged, or the key of the
            // second block off by one unit of its last limb, are other keys.
            false => {
                assert_eq!(verdict([&second, &first], &second, &anchors, &proof), Err(VHEError::Rejected));
                for (delta, expected) in [(1, Err(VHEError::Rejected)), (-1, Ok(()))] {
                    nudge::<BE, Rg>(&mut second[switching::K], SIZE - 1, delta);
                    assert_eq!(verdict([&first, &second], &second, &anchors, &proof), expected);
                }
            }
            // The anchors exchanged are not those the proof names, and a proof that names them in that order, of a
            // session fed the values these keys give, is of other keys than they commit to. So is one of a session
            // opened with the openings exchanged.
            true => {
                let (exchanged, exchanged_openings) = ([anchors[1], anchors[0]], [openings[1], openings[0]]);
                assert_eq!(verdict([&first, &second], &second, &exchanged, &proof), Err(VHEError::Anchor));
                let unbound: Proof = prove(
                    module,
                    &prover,
                    &circuits,
                    &chain,
                    &[&first, &second],
                    &exchanged,
                    &exchanged_openings,
                );
                assert_eq!(
                    verdict([&first, &second], &second, &exchanged, &unbound),
                    Err(VHEError::Rejected)
                );
                let misopened: Proof = prove(
                    module,
                    &prover,
                    &circuits,
                    &chain,
                    &[&first, &second],
                    &anchors,
                    &exchanged_openings,
                );
                assert_eq!(
                    verdict([&first, &second], &second, &anchors, &misopened),
                    Err(VHEError::Rejected)
                );
            }
        }
    }
}

/// A chain of two blocks, the output of the first the input of the second: the session waits only for what its
/// block in progress lacks, out of order and from a column of a wider vector, is fed neither the wired value nor
/// the key again, and the verifier, which does not hold the wired value, accepts the proof.
pub fn test_vhe_session_feed_wired_blocks<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let chain: CircuitChain<Rg> = evaluation_chain(module.n(), base2k);
    let circuit: &Circuit<Rg> = chain.circuit(0);
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(circuit);
    let circuits = [&prover_circuit];
    let first: Assignment<BE, Rg> = evaluation_values(module, base2k, [4; 32]);
    let mut second: Assignment<BE, Rg> = evaluation_values_after(module, base2k, &first, [5; 32]);
    let (a, b, u, g) = (evaluation::A, evaluation::B, evaluation::U, evaluation::G);
    assert_eq!(circuit.column(CircuitOperandRole::Input, 0, 0), a);
    assert_eq!(circuit.column(CircuitOperandRole::Plaintext, 0, 0), b);
    assert_eq!(circuit.column(CircuitOperandRole::Key, 0, 0), u);

    let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
    let mut session: ProverSession<'_, P, Rg> =
        prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
    assert_eq!((session.block(), session.pending()), (0, (0..first.len()).collect()));

    // Feed the input last, through a coefficient window on alternating limbs of the second column.
    for value in evaluation::OUTPUTS.into_iter().rev().chain([b, u]) {
        prover.vhe_session_feed(module, &mut session, value, &vec_znx_backend_ref::<BE, Rg>(&first[value]), 0);
    }
    assert_eq!((session.block(), session.pending()), (0, vec![a]));
    feed_accumulators(module, &prover, &mut session, &first);
    assert_eq!((session.block(), session.pending_accumulators()), (0, Vec::new()));
    let n = module.n();
    let mut wide = vec_znx_alloc_zeroed::<BE, Rg>(2 * n, 2, 2 * SIZE);
    let shape = wide.shape().window_coeffs(n / 2, n).window_limbs(1, 2, SIZE);
    module.vec_znx_copy(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut wide).with_shape(shape),
        1,
        &vec_znx_backend_ref::<BE, Rg>(&first[a]),
        0,
    );
    let window = vec_znx_backend_ref::<BE, Rg>(&wide).with_shape(shape);
    assert_session_refusal(&mut session, "column index out of bounds", |s| {
        prover.vhe_session_feed(module, s, a, &window, 2);
    });
    assert_eq!((session.block(), session.pending()), (0, vec![a]));
    prover.vhe_session_feed(module, &mut session, a, &window, 1);

    // The second block waits for its plaintext and its outputs: a wire brings its input, and the key is the
    // session's.
    let own: Vec<usize> = [b].into_iter().chain(evaluation::OUTPUTS).collect();
    assert_eq!((session.block(), session.pending()), (1, own));
    feed(module, &prover, &mut session, &second);
    assert_eq!((session.block(), session.pending()), (2, Vec::new()));
    let mut proof: Proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    assert_eq!(
        proof,
        prove(module, &prover, &circuits, &chain, &[&first, &second], &[], &[]),
        "a proof depends on the order its session was fed in"
    );

    // The verifier holds neither end of the wire.
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(circuit);
    let keys: VerifierKeys<BE, Rg> = verifier_keys(module, &chain, &[&first]);
    let instances = |first: &[Value<BE, Rg>], second: &[Value<BE, Rg>]| {
        (instance(module, &chain, 0, first), instance(module, &chain, 1, second))
    };
    let verdict = |(first, second): (Instance<BE, Rg>, Instance<BE, Rg>)| {
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&first, &second],
            &keys,
            &[],
            &proof,
        )
    };
    let (block0, block1) = instances(&first, &second);
    assert!(block0.get(g).is_none() && block0.get(u).is_none() && block0.get(a).is_some());
    assert!(block1.get(a).is_none() && block1.get(u).is_none() && block1.get(g).is_some());
    assert_eq!(verdict((block0, block1)), Ok(()));

    // An output of the second block that is not the one computed from the output of the first.
    nudge::<BE, Rg>(&mut second[g], SIZE - 1, 1);
    assert_eq!(verdict(instances(&first, &second)), Err(VHEError::Rejected));
    nudge::<BE, Rg>(&mut second[g], SIZE - 1, -1);
    assert_eq!(verdict(instances(&first, &second)), Ok(()));
    // A proof of the second block on another input than the output of the first.
    let other: Assignment<BE, Rg> = evaluation_values(module, base2k, [6; 32]);
    let unwired: Proof = prove(module, &prover, &circuits, &chain, &[&first, &other], &[], &[]);
    let verdict: Result<()> = verify(
        module,
        &verifier,
        &[&verifier_circuit],
        &chain,
        &[&instance(module, &chain, 0, &first), &instance(module, &chain, 1, &other)],
        &keys,
        &[],
        &unwired,
    );
    assert_eq!(verdict, Err(VHEError::Rejected));
}

/// A chain that is no straight line: of three blocks, the third takes its input from the second and its plaintext
/// from the first, whose last output the second takes too. The chain names what each block leaves alive for the
/// blocks after it, a session waits in each block for what no wire brings, and the verifier, which holds neither
/// end of a wire, accepts the one proof of the three.
///
/// A verifier given another output for the third block refuses it, and so is a proof whose third block was computed
/// on another plaintext than the output of the first block, or on another input than the output of the second.
pub fn test_vhe_session_feed_graph<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let chain: CircuitChain<Rg> = evaluation_graph(module.n(), base2k);
    let circuit: &Circuit<Rg> = chain.circuit(0);
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(circuit);
    let circuits = [&prover_circuit];
    let (a, b, u, g) = (evaluation::A, evaluation::B, evaluation::U, evaluation::G);

    // The output of the first block is alive until the third takes it, past the second.
    assert_eq!(chain.last_taken(0)[g], Some(2));
    assert_eq!(chain.wired_in(2)[a], Some((1, g)));
    assert_eq!(chain.wired_in(2)[b], Some((0, g)));
    assert_eq!(
        (chain.live(0), chain.live(1), chain.live(2)),
        (vec![(0, g)], vec![(0, g), (1, g)], Vec::new())
    );

    let first: Assignment<BE, Rg> = evaluation_values(module, base2k, [4; 32]);
    let second: Assignment<BE, Rg> = evaluation_values_after(module, base2k, &first, [5; 32]);
    let mut third: Assignment<BE, Rg> = evaluation_values_from(module, base2k, &second, &first, &first);

    let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
    let mut session: ProverSession<'_, P, Rg> =
        prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
    feed(module, &prover, &mut session, &first);
    // The second block waits for its plaintext and its outputs: a wire brings its input.
    let own: Vec<usize> = [b].into_iter().chain(evaluation::OUTPUTS).collect();
    assert_eq!((session.block(), session.pending()), (1, own));
    feed(module, &prover, &mut session, &second);
    // The third waits for its outputs alone: wires bring its input and its plaintext, from two blocks.
    assert_eq!((session.block(), session.pending()), (2, evaluation::OUTPUTS.to_vec()));
    feed(module, &prover, &mut session, &third);
    assert_eq!((session.block(), session.pending()), (3, Vec::new()));
    let mut proof: Proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    assert_eq!(
        proof,
        prove(module, &prover, &circuits, &chain, &[&first, &second, &third], &[], &[])
    );

    // The verifier holds neither end of a wire: of the first block its inputs, of the second its plaintext, of the
    // third its outputs, and of each the outputs no block takes.
    let held = |block: usize, value: usize| Instance::<BE, Rg>::alloc(&chain, block).get(value).is_some();
    assert!(held(0, a) && held(0, b) && !held(0, g) && !held(0, u));
    assert!(!held(1, a) && held(1, b) && !held(1, g));
    assert!(!held(2, a) && !held(2, b) && held(2, g));
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(circuit);
    let keys: VerifierKeys<BE, Rg> = verifier_keys(module, &chain, &[&first]);
    let verdict = |proof: &Proof, blocks: [&[Value<BE, Rg>]; 3]| -> Result<()> {
        let instances: [Instance<BE, Rg>; 3] = [0, 1, 2].map(|block| instance(module, &chain, block, blocks[block]));
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&instances[0], &instances[1], &instances[2]],
            &keys,
            &[],
            proof,
        )
    };
    assert_eq!(verdict(&proof, [&first, &second, &third]), Ok(()));

    // An output of the third block that is not the one computed from the outputs of the two blocks before it.
    nudge::<BE, Rg>(&mut third[g], SIZE - 1, 1);
    assert_eq!(verdict(&proof, [&first, &second, &third]), Err(VHEError::Rejected));
    nudge::<BE, Rg>(&mut third[g], SIZE - 1, -1);
    assert_eq!(verdict(&proof, [&first, &second, &third]), Ok(()));

    // A third block computed on another plaintext than the output of the first block, then on another input than
    // the output of the second: the session holds the wired values, and the block does not hold on them.
    let other: Assignment<BE, Rg> = evaluation_values(module, base2k, [6; 32]);
    for unwired in [
        evaluation_values_from(module, base2k, &second, &other, &first),
        evaluation_values_from(module, base2k, &other, &first, &first),
    ] {
        let forged: Proof = prove(module, &prover, &circuits, &chain, &[&first, &second, &unwired], &[], &[]);
        assert_eq!(verdict(&forged, [&first, &second, &unwired]), Err(VHEError::Rejected));
    }
}

/// The accumulators of a block: a session waits for one per node that rounds a product when its proof system asks for
/// them, and for none otherwise. Fed the sums of its nodes it writes a proof that verifies, and fed another sum,
/// one that is refused, though the values of the block satisfy its circuit.
pub fn test_vhe_session_feed_accumulator<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let circuit: Circuit<Rg> = evaluation_circuit(module.n(), base2k);
    let chain: CircuitChain<Rg> = independent(&circuit, 1);
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&circuit);
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&circuit);
    let circuits = [&prover_circuit];
    let values: Assignment<BE, Rg> = evaluation_values(module, base2k, [3; 32]);
    let summed: Vec<usize> = (0..circuit.nodes().len())
        .filter(|&node| circuit.accumulator(node).is_some())
        .collect();
    assert!(!summed.is_empty() && summed.len() < circuit.nodes().len());

    // A session fed every value, then the accumulators `sums` gives for the nodes it waits for.
    let prove = |sums: &Assignment<BE, Rg>| -> Proof {
        let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session: ProverSession<'_, P, Rg> =
            prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        let expected: Vec<usize> = if P::ROUNDING == Rounding::Sum {
            summed.clone()
        } else {
            Vec::new()
        };
        assert_eq!(session.pending_accumulators(), expected);
        for value in session.pending() {
            prover.vhe_session_feed(module, &mut session, value, &vec_znx_backend_ref::<BE, Rg>(&values[value]), 0);
        }
        // The values alone complete the block of a proof system that asks for neither an accumulator nor a carry.
        assert_eq!(session.block(), usize::from(!P::ROUNDING.needs_witness()));
        assert!(session.pending().is_empty());
        feed_accumulators(module, &prover, &mut session, sums);
        assert_eq!((session.block(), session.pending_accumulators()), (1, Vec::new()));
        let mut proof: Proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        proof
    };
    let verdict = |proof: &Proof| {
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&instance(module, &chain, 0, &values)],
            &verifier_keys(module, &chain, &[&values]),
            &[],
            proof,
        )
    };
    let proof: Proof = prove(&values);
    assert_eq!(verdict(&proof), Ok(()));
    assert_eq!(proof, prove(&values), "a proof depends on more than its inputs");

    // The sums of the nodes on another input: the values fed are still those of the block.
    let mut other: Assignment<BE, Rg> = evaluation_values(module, base2k, [3; 32]);
    nudge::<BE, Rg>(&mut other[evaluation::A], SIZE - 1, 1);
    let expected: Result<()> = if P::ROUNDING.needs_witness() {
        Err(VHEError::Rejected)
    } else {
        Ok(())
    };
    assert_eq!(verdict(&prove(&other)), expected);

    // A session is fed an accumulator it waits for, once, and none it does not ask for, logical or raw, every
    // proof system refusing the same way before it reads the column.
    const NOT_WAITED: &str = "a session is fed an accumulator it does not wait for";
    let node = summed[0];
    let sum = accumulator(module, &circuit, node, &values);
    let plain = (0..circuit.nodes().len())
        .find(|node| !summed.contains(node))
        .expect("a node without a product");
    for raw in [false, true] {
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session = prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        let feed_sum = |s: &mut ProverSession<'_, P, Rg>, node| {
            if raw {
                prover.vhe_session_feed_accumulator_at(module, s, node, &sum.to_backend_ref(), 0, 0);
            } else {
                prover.vhe_session_feed_accumulator(module, s, node, &sum.to_backend_ref(), 0);
            }
        };
        for other in [circuit.nodes().len(), plain] {
            assert_session_refusal(&mut session, NOT_WAITED, |s| feed_sum(s, other));
        }
        if P::ROUNDING == Rounding::Sum {
            if !raw {
                let short = sum.to_backend_ref().window_limbs(0, 1, sum.size() - 1);
                assert_session_refusal(
                    &mut session,
                    "a session is fed a column that does not hold the accumulator of its node",
                    |s| {
                        prover.vhe_session_feed_accumulator(module, s, node, &short, 0);
                    },
                );
            }
            feed_sum(&mut session, node);
        }
        assert_session_refusal(&mut session, NOT_WAITED, |s| feed_sum(s, node));
    }
    if P::ROUNDING == Rounding::Sum {
        // The extra low limb would carry a whole unit into the final logical limb if read.
        let mut tail = vec_znx_alloc_zeroed::<BE, Rg>(sum.n(), 1, sum.size() + 1);
        set::<BE, Rg>(&mut tail, sum.size(), 1 << base2k);
        let mut wide = module.vec_znx_big_alloc::<Rg>(sum.n(), 1, sum.size() + 1);
        module.vec_znx_big_from_small(&mut wide.to_backend_mut(), 0, &vec_znx_backend_ref::<BE, Rg>(&tail), 0);
        module.vec_znx_big_add_assign(
            &mut wide.to_backend_mut().window_limbs(0, 1, sum.size()),
            0,
            &sum.to_backend_ref(),
            0,
        );
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session = prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        prover.vhe_session_feed_accumulator(module, &mut session, node, &wide.to_backend_ref(), 0);
        feed(module, &prover, &mut session, &values);
        let mut padded = Proof::default();
        prover.vhe_session_finish(&mut padded, session);
        assert_eq!(padded, proof, "a logical accumulator read past its last limb");
    }
}

/// A signed integer on slots of 32 bits, for a sum of words at bit positions.
struct Wide(Vec<i128>);

impl Wide {
    /// Adds `value * 2^position`.
    fn add(&mut self, value: i128, position: usize) {
        let (slot, shift): (usize, usize) = (position / 32, position % 32);
        // The value is `high * 2^64 + low`, with `low` in `[0, 2^64)`.
        self.0[slot] += (value & u64::MAX as i128) << shift;
        self.0[slot + 2] += (value >> 64) << shift;
    }

    fn is_zero(&self) -> bool {
        let mut carry: i128 = 0;
        for slot in &self.0 {
            let word: i128 = slot + carry;
            if word & u32::MAX as i128 != 0 {
                return false;
            }
            carry = word >> 32;
        }
        carry == 0
    }
}

/// The carry of a rounding against the integers, as the carrying normalization of `poulpy-hal` writes it and
/// [`Circuit`] defines it: on sums of wide words, ties of both signs and both parities among them, the quotient
/// and the remainder are canonical and satisfy
///
/// ```text
/// sum = out + quotient + error      abs(error) <= 2^-(k + 1)      2^k * (out + quotient) even at either end
/// ```
///
/// with `out` the sum rounded by `vec_znx_big_normalize`, at each of the precisions and radix widths below: the
/// remainder on whole limbs or not, an output at another radix width than the sum, a rounding that drops no bit
/// and one that drops a single one, and the precisions 0 and 1.
fn carry_holds<BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg>, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let n: usize = module.n();
    let mut source: Source = module.source([0x3c; 32]);
    // The limbs of the sum, the precision and the radix width of the output.
    let cases: [(usize, usize, usize); 9] = [
        (3, 2 * base2k, base2k),
        (3, 2 * base2k - 5, base2k),
        (3, 2 * (base2k - 3), base2k - 3),
        (3, 3 * base2k, base2k),
        (3, 3 * base2k - 1, base2k),
        (3, 3 * base2k + 4, base2k),
        (2, base2k + 1, base2k - 1),
        (1, 1, base2k),
        (1, 0, base2k),
    ];
    for (size, k, out_base2k) in cases {
        let dropped: Option<usize> = (base2k * size).checked_sub(k).filter(|dropped| *dropped >= 1);
        // The words of the sum: at most 61 bits each, far past the digits of the radix.
        let mut words = download_vec_znx::<BE, Rg>(&vec_znx_alloc_zeroed::<BE, Rg>(n, 1, size));
        for j in 0..size {
            words.at_mut(0, j).iter_mut().for_each(|word| *word = source.next_i64() >> 3);
        }
        // Ties: half a unit of the last bit kept, of either sign, above each of five integers.
        let ties: usize = dropped.map_or(0, |_| 10);
        if let Some(dropped) = dropped {
            let bit = |position: usize| -> (usize, usize) {
                match position / base2k < size {
                    true => (size - 1 - position / base2k, position % base2k),
                    false => (0, position - base2k * (size - 1)),
                }
            };
            for tie in 0..ties {
                (0..size).for_each(|j| words.at_mut(0, j)[tie] = 0);
                let (half, unit): ((usize, usize), (usize, usize)) = (bit(dropped - 1), bit(dropped));
                words.at_mut(0, half.0)[tie] += if tie % 2 == 0 { 1 } else { -1 } << half.1;
                words.at_mut(0, unit.0)[tie] += (tie as i64 / 2 - 2) << unit.1;
            }
        }
        // The widest words, of each sign.
        (0..size).for_each(|j| (words.at_mut(0, j)[ties], words.at_mut(0, j)[ties + 1]) = (1 << 61, -(1 << 61)));

        let mut sum: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, 1, size);
        let small: Value<BE, Rg> = upload_vec_znx::<BE, Rg>(&words);
        module.vec_znx_big_from_small(&mut sum.to_backend_mut(), 0, &vec_znx_backend_ref::<BE, Rg>(&small), 0);

        // A quotient of the limbs that hold that of any such sum, and the remainder on the limbs of the sum from
        // the one that holds the precision.
        let limbs: usize = (66 - base2k.min(62)).div_ceil(out_base2k).max(1);
        let live: usize = k.div_ceil(out_base2k);
        let kept: usize = k.div_ceil(base2k);
        let below: usize = rounding_remainder_size(k, 0, size, base2k);
        assert_eq!(below, dropped.map_or(0, |_| size + 1 - kept));
        let tmp_bytes: usize = module.vec_znx_big_normalize_carry_tmp_bytes(live.max(1), limbs, below);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(tmp_bytes.max(BE::vec_znx_big_normalize_tmp_bytes(module)));
        let mut quotient: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, limbs);
        let mut remainder: Option<Value<BE, Rg>> = dropped.map(|_| vec_znx_alloc_zeroed::<BE, Rg>(n, 1, below));
        let mut carried: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, live.max(1));
        module.vec_znx_big_normalize(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut carried),
            out_base2k,
            k,
            0,
            0,
            &sum.to_backend_ref(),
            base2k,
            0,
            Some(RoundingWitness::Carry(RoundingCarry {
                quotient: (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 0),
                remainder: remainder
                    .as_mut()
                    .map(|remainder| (vec_znx_backend_mut::<BE, Rg>(remainder), 0)),
            })),
            &mut scratch.borrow().split_at(tmp_bytes).0,
        );
        let mut out: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, live.max(1));
        module.vec_znx_big_normalize(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut out),
            out_base2k,
            k,
            0,
            0,
            &sum.to_backend_ref(),
            base2k,
            0,
            None,
            &mut scratch.borrow(),
        );
        let (quotient, out) = (download_vec_znx::<BE, Rg>(&quotient), download_vec_znx::<BE, Rg>(&out));
        assert_eq!(
            download_vec_znx::<BE, Rg>(&carried).raw(),
            out.raw(),
            "the output of a carrying normalization is not that of the normalization"
        );
        let remainder = remainder.as_ref().map(|remainder| download_vec_znx::<BE, Rg>(remainder));

        // Bit positions, in units of `2^-(unit - 64)`: every limb lands at a position that is not negative.
        let unit: usize = (base2k * (size + 1)).max(out_base2k * live) + 64;
        let digit = |word: i64, base2k: usize| (-(1i64 << (base2k - 1))..1i64 << (base2k - 1)).contains(&word);
        let mut tied: [usize; 2] = [0; 2];
        for i in 0..n {
            let mut residual = Wide(vec![0; (unit + out_base2k * limbs) / 32 + 8]);
            for j in 0..size {
                residual.add(words.at(0, j)[i] as i128, unit - base2k * (j + 1));
            }
            for j in 0..live {
                residual.add(-(out.at(0, j)[i] as i128), unit - out_base2k * (j + 1));
            }
            for j in 0..limbs {
                assert!(digit(quotient.at(0, j)[i], out_base2k), "a quotient is not canonical");
                residual.add(-(quotient.at(0, j)[i] as i128), unit + out_base2k * (limbs - 1 - j));
            }
            // The parity of `2^k` times the rounded sum: that of the output, of the quotient at precision 0.
            let odd: bool = match k {
                0 => quotient.at(0, limbs - 1)[i] & 1 == 1,
                _ => (out.at(0, live - 1)[i] >> (out_base2k * live - k)) & 1 == 1,
            };
            if let (Some(remainder), Some(dropped)) = (&remainder, dropped) {
                // Limb `j` of the remainder is limb `kept - 1 + j` of the sum: at precision 0 the first weighs one.
                let mut value: i128 = 0;
                for j in 0..below {
                    let word: i64 = remainder.at(0, j)[i];
                    assert!(digit(word, base2k), "a remainder is not canonical");
                    residual.add(-(word as i128), unit + base2k - base2k * (kept + j + 1));
                    value = (value << base2k) + word as i128;
                }
                // The remainder is the error on the limbs of the sum: at most half the last bit kept, and that
                // only above an even integer.
                let half: i128 = 1 << (dropped - 1);
                assert!(value.abs() <= half, "a remainder is past half the last bit kept");
                if value.abs() == half {
                    assert!(!odd, "a tie is rounded to the odd side");
                    tied[usize::from(value < 0)] += 1;
                }
            }
            assert!(residual.is_zero(), "a sum is not its output, its quotient and its remainder");
        }
        assert!(
            tied[0] + tied[1] >= ties && (ties == 0 || tied[0].min(tied[1]) >= 2),
            "the sums do not tie on both sides"
        );
    }
}

/// A sum at the bound a circuit sizes its quotient from: the two limbs of a product at the end of the digits of
/// their radix width, in every coefficient. The limbs of [`Circuit::quotient`] hold the quotient with the two bits
/// to spare the type states, and the coefficient of the product that sums the most terms of one sign is the bound,
/// less the one term the conjugate-invariant ring does not have.
fn quotient_holds_a_sum_at_its_bound<BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg>, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let n: usize = module.n();
    let circuit: Circuit<Rg> = bound_circuit(n, base2k);
    let mut end = download_vec_znx::<BE, Rg>(&vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1));
    end.at_mut(0, 0).iter_mut().for_each(|word| *word = -(1 << (base2k - 1)));
    let values: [Value<BE, Rg>; 2] = [upload_vec_znx::<BE, Rg>(&end), upload_vec_znx::<BE, Rg>(&end)];
    let sum: VecZnxBigOwned<BE, Rg> = accumulator(module, &circuit, 0, &values);

    let layout: CircuitValueLayout = circuit.quotient(0).expect("the node has a product");
    assert_eq!(circuit.remainder(0), None);
    let mut quotient: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, layout.size);
    let mut out: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.vec_znx_big_normalize_carry_tmp_bytes(1, layout.size, 0));
    module.vec_znx_big_normalize(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut out),
        layout.base2k,
        base2k,
        0,
        0,
        &sum.to_backend_ref(),
        base2k,
        0,
        Some(RoundingWitness::Carry(RoundingCarry {
            quotient: (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 0),
            remainder: None,
        })),
        &mut scratch.borrow(),
    );
    let quotient = download_vec_znx::<BE, Rg>(&quotient);
    let value = |i: usize| (0..layout.size).fold(0i128, |value, j| (value << base2k) + quotient.at(0, j)[i] as i128);
    let spare: i128 = 1 << (base2k * layout.size - 2);
    assert!(
        (0..n).all(|i| value(i).abs() <= spare),
        "a quotient is past the limbs of its circuit"
    );
    // A term is `2^(2 * base2k - 2)` on a limb that weighs `2^-base2k`. The last coefficient of a product in the
    // standard ring sums `n` of them, none wrapped, and the first one in the conjugate-invariant ring `2 * n - 1`,
    // each wrapped from a pair of opposite signs.
    let invariant: bool = Rg::CYCLOTOMIC_ORDER_FACTOR == 4;
    let (coefficient, terms): (usize, i128) = if invariant {
        (0, 2 * n as i128 - 1)
    } else {
        (n - 1, n as i128)
    };
    assert_eq!(
        value(coefficient),
        terms << (base2k - 2),
        "a sum at its bound does not have the quotient of that bound"
    );
}

/// The square of one unit in the last limb rounds to zero but leaves a nonzero remainder.
fn zero_precision_carry<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let n = module.n();
    let circuit = Circuit::<Rg>::new(
        vec![value(n, base2k, 1, CircuitValueKind::Public); 2],
        vec![
            operand(CircuitOperandRole::Input, 0, 1),
            operand(CircuitOperandRole::Output, 1, 1),
        ],
        vec![node(vec![term(1, 0, &[(0, 1); 2])], 0, CircuitOutput::Value(1))],
    );
    let chain = independent(&circuit, 1);
    let mut values: Assignment<BE, Rg> = vec![
        vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1),
        vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1),
    ]
    .into();
    set::<BE, Rg>(&mut values[0], 0, 1);
    let saved = trace(module, &circuit, &values, Rounding::Carry);
    let (_, r) = saved.carry(0).expect("a product has a carry");
    let r = r.expect("the product drops bits");
    assert_eq!(r.size(), circuit.remainder(0).unwrap().size);
    let prover = Prover::<P>::new(params);
    let verifier = Verifier::<P>::new(params);
    let pcs = [&prover.vhe_prover_circuit_prepare(&circuit)];
    let proof = prove(module, &prover, &pcs, &chain, &[&values], &[], &[]);
    assert_eq!(
        verify(
            module,
            &verifier,
            &[&verifier.vhe_verifier_circuit_prepare(&circuit)],
            &chain,
            &[&instance(module, &chain, 0, &values)],
            &VerifierKeys::alloc(&chain),
            &[],
            &proof
        ),
        Ok(())
    );
}

/// The carries of a block: a session waits for one per node that rounds a product when its proof system asks for
/// them, and for none otherwise. Fed the carry of each node it writes a proof that verifies, and fed another
/// quotient or another remainder, one that is refused, though the values of the block satisfy its circuit. The
/// carry itself is checked first, whatever the proof system: against the integers, and on a sum at the bound its
/// quotient is sized from.
pub fn test_vhe_session_feed_carry<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    carry_holds::<BE, Rg>(module, base2k);
    quotient_holds_a_sum_at_its_bound::<BE, Rg>(module, base2k);
    zero_precision_carry::<P, BE, Rg>(module, base2k, params);

    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let circuit: Circuit<Rg> = evaluation_circuit(module.n(), base2k);
    let chain: CircuitChain<Rg> = independent(&circuit, 1);
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&circuit);
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&circuit);
    let circuits = [&prover_circuit];
    let values: Assignment<BE, Rg> = evaluation_values(module, base2k, [3; 32]);
    let carried: Vec<usize> = circuit.products();
    assert!(!carried.is_empty() && carried.len() < circuit.nodes().len());
    // A node has a quotient exactly when it has a product, and a remainder when its rounding drops bits: the one
    // product of the circuit is rounded a limb short of its sum.
    for node in 0..circuit.nodes().len() {
        assert_eq!(circuit.quotient(node).is_some(), carried.contains(&node));
        assert!(circuit.remainder(node).is_none() || carried.contains(&node));
    }
    let (quotient, remainder) = (circuit.quotient(carried[0]), circuit.remainder(carried[0]));
    let sum: CircuitValueLayout = circuit.accumulator(carried[0]).expect("a node that rounds a product");
    assert_eq!(
        remainder,
        Some(CircuitValueLayout {
            n: module.n(),
            base2k,
            size: 2
        })
    );
    // Every limb bounds a full product plus a digit. For radix B and t product
    // terms the next carry is t*B/4 + ceil((carry + B/2) / B).
    let radix = 1u128 << base2k;
    let terms = sum.n as u128 * Rg::CYCLOTOMIC_ORDER_FACTOR as u128 / 2;
    let carry_bound = (0..sum.size).fold(0u128, |h, _| terms * (radix / 4) + (h + radix / 2).div_ceil(radix));
    let bits = u128::BITS - carry_bound.leading_zeros();
    let width = (bits as usize + 2).div_ceil(base2k);
    assert_eq!(
        quotient,
        Some(CircuitValueLayout {
            n: sum.n,
            base2k,
            size: width
        })
    );

    // A session fed every value, then the carries of the nodes it waits for on `sums`, the limb `limb` of the
    // quotient or of the remainder moved by one.
    let prove = |sums: &Assignment<BE, Rg>, moved: Option<(bool, usize)>| -> Proof {
        let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session: ProverSession<'_, P, Rg> =
            prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        let expected: Vec<usize> = if P::ROUNDING == Rounding::Carry {
            carried.clone()
        } else {
            Vec::new()
        };
        assert_eq!(session.pending_carries(), expected);
        for value in session.pending() {
            prover.vhe_session_feed(module, &mut session, value, &vec_znx_backend_ref::<BE, Rg>(&values[value]), 0);
        }
        assert_eq!(session.block(), usize::from(!P::ROUNDING.needs_witness()));
        for node in session.pending_carries() {
            let (mut quotient, mut remainder) = carry(module, &chain, 0, node, sums);
            match moved {
                Some((true, limb)) => nudge::<BE, Rg>(&mut quotient, limb, 1),
                Some((false, limb)) => nudge::<BE, Rg>(remainder.as_mut().expect("the node has a remainder"), limb, 1),
                None => {}
            }
            let remainder = remainder.as_ref().map(|remainder| vec_znx_backend_ref::<BE, Rg>(remainder));
            prover.vhe_session_feed_carry(
                module,
                &mut session,
                node,
                &vec_znx_backend_ref::<BE, Rg>(&quotient),
                0,
                remainder.as_ref().map(|remainder| (remainder, 0)),
            );
        }
        feed_accumulators(module, &prover, &mut session, sums);
        assert_eq!((session.block(), session.pending_carries()), (1, Vec::new()));
        let mut proof: Proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        proof
    };
    let verdict = |proof: &Proof| {
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&instance(module, &chain, 0, &values)],
            &verifier_keys(module, &chain, &[&values]),
            &[],
            proof,
        )
    };
    let proof: Proof = prove(&values, None);
    assert_eq!(verdict(&proof), Ok(()));
    assert_eq!(proof, prove(&values, None), "a proof depends on more than its inputs");

    if P::ROUNDING == Rounding::Carry {
        // A quotient or a remainder that is not the one of the node, on any of its limbs, and the carry of the
        // node on another input: the values fed are still those of the block.
        let (quotient, remainder) = (quotient.expect("checked above"), remainder.expect("checked above"));
        for limb in 0..quotient.size {
            assert_eq!(verdict(&prove(&values, Some((true, limb)))), Err(VHEError::Rejected));
        }
        for limb in 0..remainder.size {
            assert_eq!(verdict(&prove(&values, Some((false, limb)))), Err(VHEError::Rejected));
        }
        let mut other: Assignment<BE, Rg> = evaluation_values(module, base2k, [3; 32]);
        nudge::<BE, Rg>(&mut other[evaluation::A], SIZE - 1, 1);
        assert_eq!(verdict(&prove(&other, None)), Err(VHEError::Rejected));
    }

    // A session is fed a carry it waits for, once, at its layouts, and none it does not ask for.
    let (quotient, remainder) = carry(module, &chain, 0, carried[0], &values);
    let remainder: Value<BE, Rg> = remainder.expect("the node has a remainder");
    let longer = |a: &Value<BE, Rg>| -> Value<BE, Rg> { vec_znx_alloc_zeroed::<BE, Rg>(a.n(), 1, a.size() + 1) };
    const NOT_WAITED: &str = "a session is fed a carry it does not wait for";
    const WRONG_QUOTIENT: &str = "a session is fed a column that is not at the layout of the quotient of its node";
    const WRONG_REMAINDER: &str =
        "a session is fed a remainder its node does not have, none for a node that has one, or one off its layout";
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
    let mut session = prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
    let feed = |s: &mut ProverSession<'_, P, Rg>, node, q: &Value<BE, Rg>, r: Option<&Value<BE, Rg>>| {
        let r = r.map(vec_znx_backend_ref::<BE, Rg>);
        prover.vhe_session_feed_carry(
            module,
            s,
            node,
            &vec_znx_backend_ref::<BE, Rg>(q),
            0,
            r.as_ref().map(|r| (r, 0)),
        );
    };
    let plain = (0..circuit.nodes().len())
        .find(|node| !carried.contains(node))
        .expect("a node without a product");
    for node in [circuit.nodes().len(), plain] {
        assert_session_refusal(&mut session, NOT_WAITED, |s| feed(s, node, &quotient, Some(&remainder)));
    }
    let node = carried[0];
    if P::ROUNDING == Rounding::Carry {
        let (long_q, long_r) = (longer(&quotient), longer(&remainder));
        assert_session_refusal(&mut session, WRONG_REMAINDER, |s| feed(s, node, &quotient, None));
        assert_session_refusal(&mut session, WRONG_QUOTIENT, |s| feed(s, node, &long_q, Some(&remainder)));
        assert_session_refusal(&mut session, WRONG_REMAINDER, |s| feed(s, node, &quotient, Some(&long_r)));
        let whole = vec_znx_backend_ref::<BE, Rg>(&quotient);
        assert_session_refusal(&mut session, PAST, |s| {
            prover.vhe_session_feed_carry(module, s, node, &whole, 0, Some((&past::<BE, Rg>(&remainder), 1)))
        });
        // The remainder's degree must be checked before either column's storage.
        let large = vec_znx_backend_ref::<BE, Rg>(&remainder).with_shape(VecZnxShape::new(2 * module.n(), 1, remainder.size()));
        assert_session_refusal(&mut session, DEGREE, |s| {
            prover.vhe_session_feed_carry(module, s, node, &past::<BE, Rg>(&quotient), 1, Some((&large, 0)))
        });
        feed(&mut session, node, &quotient, Some(&remainder));
    }
    assert_session_refusal(&mut session, NOT_WAITED, |s| feed(s, node, &quotient, Some(&remainder)));
}

/// A one-limb square with a residual shift, once with the high zero omitted and once
/// with an extra high limb. Replay and explicit raw feeds must prove the same values.
pub fn test_vhe_session_feed_accumulator_at<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
    Prover<P>: VHESessionDerive<P, BE, Rg>,
{
    let (n, k) = (module.n(), 2 * base2k);
    let public = |size| value(n, base2k, size, CircuitValueKind::Public);
    let square = |shift, out| node(vec![term(1, shift, &[(0, 1), (0, 1)])], k, CircuitOutput::Value(out));
    let circuit = |shift| {
        Circuit::<Rg>::new(
            vec![public(1), public(2), public(2)],
            vec![
                operand(CircuitOperandRole::Input, 0, 1),
                operand(CircuitOperandRole::Output, 1, 2),
            ],
            vec![square(shift, 1), square(shift, 2)],
        )
    };
    let mut input = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1);
    set::<BE, Rg>(&mut input, 0, -5);
    let product = accumulator(module, &circuit(0), 0, from_ref(&input));
    let c = circuit(1);
    let chain = independent(&c, 1);
    let event = |product, a_size, res_offset| ReplayEvent {
        ring: Rg::WIRE_TAG,
        n,
        size: 2,
        value: None,
        product: Some(product),
        kind: ColumnEvent::Round(RoundingShape {
            n,
            res_size: 2,
            res_base2k: base2k,
            res_k: k,
            res_offset,
            a_size,
            a_base2k: base2k,
            idft: false,
        }),
    };
    let plan = ReplayPlan {
        events: vec![event(0, 1, 1 - base2k as i64), event(1, 3, 1 + base2k as i64)],
        copies: vec![],
    };
    let mut trace = Trace::alloc_for_replay(module, &c, Rounding::Sum, &plan);
    let mut values: Assignment<BE, Rg> = vec![input].into();
    let mut scratch = hal_scratch::<BE, Rg>(module);
    for (j, limb) in [0, 2].into_iter().enumerate() {
        module.vec_znx_big_add_assign(
            &mut trace.sum_mut(j).unwrap().window_limbs(limb, 1, 1),
            0,
            &product.to_backend_ref().window_limbs(1, 1, 1),
            0,
        );
        let mut output = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 2);
        module.vec_znx_big_normalize(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut output),
            base2k,
            k,
            trace.sum_offset(j),
            0,
            &trace.sum(j).unwrap(),
            base2k,
            0,
            None,
            &mut scratch.borrow(),
        );
        values.push(output);
    }
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let pc = prover.vhe_prover_circuit_prepare(&c);
    let vc = verifier.vhe_verifier_circuit_prepare(&c);
    let pcs = [&pc];
    let replay = |direct: bool, replacement: Option<&VecZnxBigOwned<BE, Rg>>| {
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&pcs, &chain));
        let mut session = prover.vhe_session_open(&pcs, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        if direct {
            if let Some(other) = replacement {
                prover.vhe_session_feed_accumulator_at(module, &mut session, 0, &other.to_backend_ref(), 0, 1);
            } else {
                // Refused feeds must leave both slots open for the valid columns below.
                let shape = VecZnxShape::new(n, 1, 2);
                let short_value = vec_znx_backend_ref::<BE, Rg>(&values[0]).with_shape(shape);
                let short = module.vec_znx_big_alloc::<Rg>(n, 1, 1).with_shape(shape);
                const SHORT: &str = "column exceeds the backing buffer";
                assert_session_refusal(&mut session, SHORT, |s| {
                    prover.vhe_session_feed(module, s, 1, &short_value, 0);
                });
                assert_session_refusal(&mut session, SHORT, |s| {
                    prover.vhe_session_feed_accumulator_at(module, s, 0, &short.to_backend_ref(), 0, 0);
                });
            }
            let products = c.products();
            for node in session.pending_accumulators() {
                let j = products
                    .binary_search(&node)
                    .expect("a node with an accumulator has a product");
                prover.vhe_session_feed_accumulator_at(
                    module,
                    &mut session,
                    node,
                    &trace.sum(j).unwrap(),
                    0,
                    trace.sum_offset(j),
                );
            }
        }
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &c, &trace);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        prover.vhe_session_derive(
            module,
            &mut session,
            &trace,
            &|_| None,
            &mut scratch.borrow().split_at(bytes).0,
        );
        assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
        assert!(session.pending_accumulators().is_empty());
        assert!(session.pending_carries().is_empty());
        for v in session.pending() {
            prover.vhe_session_feed(module, &mut session, v, &vec_znx_backend_ref::<BE, Rg>(&values[v]), 0);
        }
        let mut proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        proof
    };
    let verdict = |proof: &Proof| {
        verify(
            module,
            &verifier,
            &[&vc],
            &chain,
            &[&instance(module, &chain, 0, &values)],
            &VerifierKeys::alloc(&chain),
            &[],
            proof,
        )
    };
    let proof = replay(false, None);
    assert_eq!(verdict(&proof), Ok(()));
    if P::ROUNDING == Rounding::Sum {
        assert_eq!(proof, replay(true, None));
        // Transfer one radix unit between adjacent raw limbs of the square. The
        // weighted sum and the rounded output agree, but neither logical limb does.
        let mut changed = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 2);
        set::<BE, Rg>(&mut changed, 0, 1);
        set::<BE, Rg>(&mut changed, 1, 25 - (1i64 << base2k));
        let mut other = module.vec_znx_big_alloc::<Rg>(n, 1, 2);
        module.vec_znx_big_from_small(&mut other.to_backend_mut(), 0, &vec_znx_backend_ref::<BE, Rg>(&changed), 0);
        assert_eq!(verdict(&replay(true, Some(&other))), Err(VHEError::Rejected));
    }

    // One manually supplied limb column feeds a shifted square and two narrow normalizations.
    let internal = |size| value(n, base2k, size, CircuitValueKind::Internal);
    let manual = Circuit::<Rg>::new(
        vec![public(1), internal(1), internal(2), internal(1), internal(1)],
        vec![operand(CircuitOperandRole::Input, 0, 1)],
        vec![
            node(vec![term(1, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(1)),
            node(vec![term(1, 1, &[(1, 1); 2])], k, CircuitOutput::Value(2)),
            node(vec![term(1, 0, &[(1, 1)])], base2k, CircuitOutput::Value(3)),
            node(vec![term(1, 0, &[(1, 1)])], base2k, CircuitOutput::Value(4)),
        ],
    );
    let plan = ReplayPlan {
        events: vec![event(0, 2, 1)],
        copies: vec![],
    };
    assert_refusal("replay omits an internal witness", || {
        Trace::alloc_for_replay(module, &manual, Rounding::Sum, &plan)
    });
    for list in [[1, 1], [0, 1], [1, 2], [1, 5]] {
        assert_refusal("invalid manual replay value", || {
            Trace::alloc_for_replay_with_manual(module, &manual, Rounding::Sum, &plan, &list)
        });
    }
    let mut retained = plan.clone();
    retained.events.insert(
        0,
        ReplayEvent {
            ring: Rg::WIRE_TAG,
            n,
            size: 1,
            value: Some(1),
            product: None,
            kind: ColumnEvent::Limbs { base2k },
        },
    );
    assert_refusal("invalid manual replay value", || {
        Trace::alloc_for_replay_with_manual(module, &manual, Rounding::Sum, &retained, &[1])
    });
    let chain = independent(&manual, 1);
    let pcs = [&prover.vhe_prover_circuit_prepare(&manual)];
    let vc = verifier.vhe_verifier_circuit_prepare(&manual);
    for mut trace in [
        Trace::alloc_for_replay_with_manual(module, &manual, Rounding::Sum, &plan, &[1]),
        Trace::alloc_for_block_with_manual(module, &chain, 0, Rounding::Sum, &plan, &[1]),
    ] {
        assert_eq!(trace.sum_offset(0), 1);
        assert!(trace.saved(1).is_none());
        module.vec_znx_big_add_assign(&mut trace.sum_mut(0).unwrap(), 0, &product.to_backend_ref(), 0);
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&pcs, &chain));
        let mut session = prover.vhe_session_open(&pcs, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &manual, &trace);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        let a = || vec_znx_backend_ref::<BE, Rg>(&values[0]);
        for missing in [true, false] {
            let expected = if missing {
                "an internal value must be fed before derivation"
            } else {
                "a value the derivation reads was not given"
            };
            assert_session_refusal(&mut session, expected, |s| {
                prover.vhe_session_derive(module, s, &trace, &|_| None, &mut scratch.borrow().split_at(bytes).0);
            });
            assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
            if missing {
                prover.vhe_session_feed(module, &mut session, 1, &a(), 0);
            }
        }
        let read = Cell::new(false);
        prover.vhe_session_derive(
            module,
            &mut session,
            &trace,
            &|v| {
                assert_eq!(v, 1);
                assert!(!read.replace(true));
                Some((a(), 0))
            },
            &mut scratch.borrow().split_at(bytes).0,
        );
        assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
        assert!(read.get());
        assert_eq!(session.pending(), [0]);
        prover.vhe_session_feed(module, &mut session, 0, &a(), 0);
        let mut proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        assert_eq!(
            verify(
                module,
                &verifier,
                &[&vc],
                &chain,
                &[&instance(module, &chain, 0, &values[..1])],
                &VerifierKeys::alloc(&chain),
                &[],
                &proof
            ),
            Ok(())
        );
    }
}

/// A private input contributes its second limb to a larger-degree normalization.
/// Only a trace that retained the input may also feed it and advance the block.
/// A public copy of the input also supplies an internal normalization through replay.
pub fn test_vhe_session_derive_replay_operands<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
    Prover<P>: VHESessionDerive<P, BE, Rg>,
{
    // A normalization still reads the retained product after its output has been fed by hand.
    let prover = Prover::<P>::new(params);
    let n = module.n();
    let internal = value(n, base2k, 1, CircuitValueKind::Internal);
    let c = Circuit::<Rg>::new(
        vec![value(n, base2k, 1, CircuitValueKind::Public), internal, internal],
        vec![operand(CircuitOperandRole::Input, 0, 1)],
        vec![
            node(vec![term(1, 0, &[(0, 1); 2])], base2k, CircuitOutput::Value(1)),
            node(vec![term(1, 0, &[(1, 1)])], base2k, CircuitOutput::Value(2)),
        ],
    );
    let chain = independent(&c, 1);
    let pcs = [&prover.vhe_prover_circuit_prepare(&c)];
    for kept in [Rounding::Values, Rounding::Carry] {
        if P::ROUNDING == Rounding::Sum || (P::ROUNDING == Rounding::Carry && kept == Rounding::Values) {
            continue;
        }
        let trace = Trace::alloc(module, &c, kept);
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&pcs, &chain));
        let mut session = prover.vhe_session_open(&pcs, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        prover.vhe_session_feed(module, &mut session, 1, &trace.output(0).unwrap(), 0);
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &c, &trace);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        prover.vhe_session_derive(
            module,
            &mut session,
            &trace,
            &|_| panic!("the trace retains the product"),
            &mut scratch.borrow().split_at(bytes).0,
        );
        assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
        assert_eq!(session.pending(), [0]);
        assert!(session.pending_carries().is_empty());
    }
    let n = module.n() / 2;
    let k = 2 * base2k;
    let mut factor = term(1, 0, &[(0, 1)]);
    factor.factors[0] = CircuitFactor::new(0).limbs(1, 1);
    let c = Circuit::<Rg>::new(
        vec![
            value(n, base2k, 2, CircuitValueKind::Private { k, bound: None }),
            value(module.n(), base2k, 1, CircuitValueKind::Internal),
        ],
        vec![operand(CircuitOperandRole::Plaintext, 0, 1)],
        vec![node(vec![factor], base2k, CircuitOutput::Value(1))],
    );
    let chain = independent(&c, 2);
    let plan = ReplayPlan {
        events: vec![ReplayEvent {
            kind: ColumnEvent::Private { base2k, k },
            ring: Rg::WIRE_TAG,
            n,
            size: 2,
            value: Some(0),
            product: None,
        }],
        copies: vec![],
    };
    let mut input = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 2);
    set::<BE, Rg>(&mut input, 0, 3);
    set::<BE, Rg>(&mut input, 1, -7);
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let pc = prover.vhe_prover_circuit_prepare(&c);
    let vc = verifier.vhe_verifier_circuit_prepare(&c);
    let pcs = [&pc];
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&pcs, &chain));
    let mut session = prover.vhe_session_open(&pcs, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
    let read = || vec_znx_backend_ref::<BE, Rg>(&input);

    // A retained output is fed as retained, without reading the input it was rounded from.
    let retained = ReplayPlan {
        events: vec![ReplayEvent {
            kind: ColumnEvent::Normalize(RoundingShape {
                n: module.n(),
                res_size: 1,
                res_k: base2k,
                res_offset: 0,
                res_base2k: base2k,
                a_base2k: base2k,
                a_size: 1,
                idft: false,
            }),
            ring: Rg::WIRE_TAG,
            n: module.n(),
            size: 1,
            value: Some(1),
            product: None,
        }],
        copies: vec![],
    };
    let trace = Trace::alloc_for_replay(module, &c, Rounding::Values, &retained);
    {
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &c, &trace);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        let mut other = ProofArena::alloc(prover.vhe_session_arena_bytes(&pcs, &chain));
        let mut partial = prover.vhe_session_open(&pcs, &chain, &[], &[], &mut module.source(SEED_XR), &mut other);
        prover.vhe_session_derive(
            module,
            &mut partial,
            &trace,
            &|_| unreachable!(),
            &mut scratch.borrow().split_at(bytes).0,
        );
        assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
        assert_eq!(partial.pending(), vec![0]);
    }
    for block in 0..2 {
        let saved = block == 0;
        let mut trace = Trace::alloc_for_block(module, &chain, block, Rounding::Values, saved.then_some(&plan));
        if saved {
            module.vec_znx_copy(&mut trace.saved_mut(0).unwrap(), 0, &read(), 0);
        }
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &c, &trace);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        let given = |v| {
            assert!(!saved && v == 0);
            Some((read(), 0))
        };
        if bytes != 0 {
            assert_session_refusal(&mut session, "scratch.available() < vhe_session_derive_tmp_bytes", |s| {
                prover.vhe_session_derive(module, s, &trace, &given, &mut scratch.borrow().split_at(bytes - 1).0);
            });
            assert_eq!((session.block(), session.pending()), (block, vec![0, 1]));
            assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0xA5));
        }
        prover.vhe_session_derive(module, &mut session, &trace, &given, &mut scratch.borrow().split_at(bytes).0);
        assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
        if saved {
            assert_eq!((session.block(), session.pending()), (1, vec![0, 1]));
        } else {
            assert_eq!((session.block(), session.pending()), (1, vec![0]));
            prover.vhe_session_feed(module, &mut session, 0, &read(), 0);
        }
    }
    let mut proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    assert_eq!(
        verify(
            module,
            &verifier,
            &[&vc],
            &chain,
            &[&Instance::alloc(&chain, 0), &Instance::alloc(&chain, 1)],
            &VerifierKeys::alloc(&chain),
            &[],
            &proof
        ),
        Ok(())
    );

    // A replay projection aliases a public output to a saved private source. The next
    // kernel must read the source from the trace, even before the public output is fed.
    let copied = Circuit::<Rg>::new(
        vec![
            value(n, base2k, 2, CircuitValueKind::Private { k, bound: None }),
            value(n, base2k, 2, CircuitValueKind::Public),
            value(n, base2k, 2, CircuitValueKind::Internal),
        ],
        vec![
            operand(CircuitOperandRole::Plaintext, 0, 1),
            operand(CircuitOperandRole::Output, 1, 1),
        ],
        vec![
            node(vec![term(1, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(1)),
            node(vec![term(1, 0, &[(1, 1)])], k, CircuitOutput::Value(2)),
        ],
    );
    let chain = independent(&copied, 1);
    let pcs = [&prover.vhe_prover_circuit_prepare(&copied)];
    let plan = ReplayPlan {
        copies: vec![(1, 0)],
        ..plan
    };
    let mut trace = Trace::alloc_for_replay(module, &copied, Rounding::Values, &plan);
    assert_eq!(trace.feed_source(1), 0);
    assert!(trace.saved(1).is_some());
    module.vec_znx_copy(&mut trace.saved_mut(0).unwrap(), 0, &read(), 0);
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&pcs, &chain));
    let mut session = prover.vhe_session_open(&pcs, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
    let bytes = prover.vhe_session_derive_tmp_bytes(module, &copied, &trace);
    let mut scratch = poisoned_scratch::<BE>(bytes);
    prover.vhe_session_derive(
        module,
        &mut session,
        &trace,
        &|_| panic!("the replay projection retains this input"),
        &mut scratch.borrow().split_at(bytes).0,
    );
    assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
    assert_eq!(session.pending(), [1]);
    prover.vhe_session_feed(module, &mut session, 1, &read(), 0);
    let mut replayed = Proof::default();
    prover.vhe_session_finish(&mut replayed, session);
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&pcs, &chain));
    let mut session = prover.vhe_session_open(&pcs, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
    for v in 0..3 {
        prover.vhe_session_feed(module, &mut session, v, &read(), 0);
    }
    let mut direct = Proof::default();
    prover.vhe_session_finish(&mut direct, session);
    assert_eq!(replayed, direct);
    let mut expected = Instance::alloc(&chain, 0);
    module.vec_znx_copy(&mut vec_znx_backend_mut::<BE, Rg>(expected.at_mut(1)), 0, &read(), 0);
    verify(
        module,
        &verifier,
        &[&verifier.vhe_verifier_circuit_prepare(&copied)],
        &chain,
        &[&expected],
        &VerifierKeys::alloc(&chain),
        &[],
        &replayed,
    )
    .unwrap();
}

/// Refuse an undersized module, and a trace whose last run did not finish, before feeding any samples. A carry
/// already supplied by hand leaves only the internal output to derive, even if a wire widened the quotient.
pub fn test_vhe_session_derive_preflight<P, BE, Rg: Ring>(module: &Module<BE>, params: &P::Params)
where
    BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg> + 'static,
    P: VHETestProver<BE, Rg>,
    Module<BE>: ModuleNew<BE> + VecZnxBigAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Prover<P>: VHESessionDerive<P, BE, Rg>,
{
    let prover = Prover::<P>::new(params);
    let n = module.n();
    assert!(n > BE::MIN_DEGREE);
    {
        let small = Module::<BE>::new((n / 2) as u64);
        let sample = CircuitValueKind::Sampled {
            prng: module.prng(),
            eta: 3,
            k: 8,
        };
        let c = Circuit::<Rg>::new(
            vec![value(n / 2, 8, 1, sample), value(n, 8, 1, sample)],
            vec![
                operand(CircuitOperandRole::Noise, 0, 1),
                operand(CircuitOperandRole::Noise, 1, 1),
            ],
            vec![],
        );
        let chain = independent(&c, 1);
        let circuits = [&prover.vhe_prover_circuit_prepare(&c)];
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session = prover.vhe_session_open(&circuits, &chain, &[], &[], &mut small.source(SEED_XR), &mut arena);
        let trace = Trace::alloc(module, &c, Rounding::Values);
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &c, &trace);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        assert_session_refusal(&mut session, "derivation degree outside module", |s| {
            prover.vhe_session_derive(&small, s, &trace, &|_| None, &mut scratch.borrow().split_at(bytes).0);
        });
        assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
        let mut interrupted = Trace::alloc(module, &c, Rounding::Values);
        assert_refusal("interrupted run", || {
            trace_run(module, &mut interrupted, &[], |_| panic!("interrupted run"))
        });
        assert_session_refusal(&mut session, "the last run into the trace did not finish", |s| {
            prover.vhe_session_derive(module, s, &interrupted, &|_| None, &mut scratch.borrow().split_at(bytes).0);
        });
        assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
        prover.vhe_session_derive(
            module,
            &mut session,
            &trace,
            &|_| None,
            &mut scratch.borrow().split_at(bytes).0,
        );
        assert_eq!(session.block(), 1);
        assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
    }

    if P::ROUNDING != Rounding::Carry {
        return;
    }
    let public = value(n, 8, 1, CircuitValueKind::Public);
    let input = operand(CircuitOperandRole::Input, 0, 1);
    let src = Circuit::<Rg>::new(
        vec![public; 2],
        vec![input, operand(CircuitOperandRole::Output, 1, 1)],
        vec![node(vec![term(256, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(1))],
    );
    let dst = Circuit::<Rg>::new(
        vec![public, value(n, 8, 1, CircuitValueKind::Internal)],
        vec![input],
        vec![node(vec![term(1, 0, &[(0, 1); 2])], 8, CircuitOutput::Value(1))],
    );
    let wire = CircuitWire {
        block: 0,
        from: 1,
        to: 0,
    };
    let chain = CircuitChain::new(
        vec![src.clone(), dst.clone()],
        vec![CircuitChainBlock::new(0, vec![]), CircuitChainBlock::new(1, vec![wire])],
    );
    assert!(chain.quotient(1, 0).unwrap().size > dst.quotient(0).unwrap().size);
    let circuits = [
        &prover.vhe_prover_circuit_prepare(&src),
        &prover.vhe_prover_circuit_prepare(&dst),
    ];
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
    let mut session = prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
    let zero = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1);
    for v in [0, 1] {
        prover.vhe_session_feed(module, &mut session, v, &vec_znx_backend_ref::<BE, Rg>(&zero), 0);
    }
    let standalone = Trace::alloc(module, &dst, Rounding::Sum);
    let bytes = prover.vhe_session_derive_tmp_bytes(module, &dst, &standalone);
    let mut scratch = poisoned_scratch::<BE>(bytes);
    assert_session_refusal(&mut session, "trace has the wrong chain carry layout", |s| {
        prover.vhe_session_derive(module, s, &standalone, &|_| None, &mut scratch.borrow().split_at(bytes).0);
    });
    assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    let trace = Trace::alloc(module, &dst, Rounding::Values);
    assert_eq!(trace.quotient(0), dst.quotient(0));
    let bytes = prover.vhe_session_derive_tmp_bytes(module, &dst, &trace);
    let mut scratch = poisoned_scratch::<BE>(bytes);
    assert_session_refusal(&mut session, "trace has the wrong chain carry layout", |s| {
        prover.vhe_session_derive(module, s, &trace, &|_| None, &mut scratch.borrow().split_at(bytes).0);
    });
    assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    let carry = Trace::alloc_for_block(module, &chain, 1, Rounding::Carry, None);
    assert_eq!(carry.quotient(0), chain.quotient(1, 0));
    let (q, r) = carry.carry(0).unwrap();
    prover.vhe_session_feed_carry(module, &mut session, 0, &q, 0, r.as_ref().map(|r| (r, 0)));
    assert!(session.pending_carries().is_empty());
    assert_eq!(session.pending(), [1]);
    prover.vhe_session_derive(
        module,
        &mut session,
        &trace,
        &|_| None,
        &mut scratch.borrow().split_at(bytes).0,
    );
    assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
    assert_eq!(session.block(), 2);
}

/// The derivation of what lies between the operands of a block: a session fed its operands, then the trace a run
/// of the computation left, writes the proof of one fed every value by hand, in whatever order the two come,
/// whatever was already fed, and whatever the trace keeps that feeds the proof system: sums, carries or the
/// rounded values alone. The trace of another run, another seed or another input give values the proof refuses,
/// and a call that cannot derive everything feeds nothing.
/// Derivation fits in the queried scratch when the trace retains a sample, a product output or a carry.
pub fn test_vhe_session_derive<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
    Prover<P>: VHESessionDerive<P, BE, Rg>,
{
    use derivation::{A, C, D, E, G, L, T, U};
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));

    // Canonically committed columns may be the only secret of a block. Normalize one into scratch.
    for role in [CircuitOperandRole::Constant, CircuitOperandRole::Key] {
        let n = module.n();
        let circuit = Circuit::<Rg>::new(
            vec![
                value(n, base2k, 1, CircuitValueKind::Anchored { anchor: 0, col: 0 }),
                value(n, base2k, 1, CircuitValueKind::Internal),
            ],
            vec![operand(role, 0, 1)],
            vec![node(vec![term(1, 0, &[(0, 1)])], base2k, CircuitOutput::Value(1))],
        );
        let chain = independent(&circuit, 1);
        let mut column = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1);
        set::<BE, Rg>(&mut column, 0, 1);
        let (anchor, opening) = commit_as(module, &prover, AnchorLaw::Canonical, &column, &circuit.anchor_layouts(0));
        let circuits = [&prover.vhe_prover_circuit_prepare(&circuit)];
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session = prover.vhe_session_open(
            &circuits,
            &chain,
            &[&anchor],
            &[&opening],
            &mut module.source(SEED_XR),
            &mut arena,
        );
        let trace = Trace::alloc(module, &circuit, P::ROUNDING);
        let size = prover.vhe_session_derive_tmp_bytes(module, &circuit, &trace);
        let mut scratch = poisoned_scratch::<BE>(size);
        prover.vhe_session_derive(
            module,
            &mut session,
            &trace,
            &|_| Some((vec_znx_backend_ref::<BE, Rg>(&column), 0)),
            &mut scratch.borrow().split_at(size).0,
        );
        assert_eq!(session.block(), 1);
        assert!(BE::to_host_bytes(&scratch.data)[..size].iter().all(|&b| b == 0));
    }

    let circuit: Circuit<Rg> = derivation_circuit(module.prng(), module.n(), base2k, ETA, 1);
    let chain: CircuitChain<Rg> = independent(&circuit, 1);
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&circuit);
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&circuit);
    let circuits = [&prover_circuit];
    let values: Assignment<BE, Rg> = derivation_values(module, base2k, 1, [13; 32]);

    // What a run leaves: of each node that rounds a product, its logical sum, or its carry
    // and its output when that is an internal value, or that output alone, and a seed per sampled value.
    assert_eq!((circuit.products(), circuit.sampled()), (vec![2, 4], vec![E]));
    for kept in [Rounding::Sum, Rounding::Carry, Rounding::Values] {
        let left: Trace<BE, Rg> = Trace::alloc(module, &circuit, kept);
        assert_eq!((left.kept(), left.products(), left.seeds().len()), (kept, 2, 1));
        for (p, node) in circuit.products().into_iter().enumerate() {
            let layout = circuit.accumulator(node).unwrap();
            assert_eq!(
                left.sum(p).map(|s| (s.n(), s.cols(), s.size())),
                (kept == Rounding::Sum).then_some((layout.n, 1, layout.size))
            );
        }
        // The first product writes an internal value, and the second an operand.
        let at = |layout: Option<CircuitValueLayout>| layout.map(|layout| (layout.n, layout.size));
        let output = |product: usize| left.output(product).map(|output| (output.n(), output.size()));
        let expected = (kept != Rounding::Sum).then(|| (module.n(), circuit.values()[T].layout.size));
        assert_eq!((output(0), output(1)), (expected, None));
        for (product, node) in [2, 4].into_iter().enumerate() {
            let carry = left.carry(product).map(|(quotient, remainder)| {
                (
                    Some((quotient.n(), quotient.size())),
                    remainder.map(|remainder| (remainder.n(), remainder.size())),
                )
            });
            let expected = (kept == Rounding::Carry).then(|| (at(circuit.quotient(node)), at(circuit.remainder(node))));
            assert_eq!(carry, expected);
        }
    }
    let no_product: Circuit<Rg> = digits_circuit(module.n(), base2k);
    for kept in [Rounding::Sum, Rounding::Carry, Rounding::Values] {
        let mut empty: Trace<BE, Rg> = Trace::alloc(module, &no_product, kept);
        assert!(empty.sum(0).is_none() && empty.sum_mut(0).is_none() && empty.products() == 0 && empty.seeds().is_empty());
        let message = if kept == Rounding::Sum {
            "the trace has no such node that rounds a product"
        } else {
            "the trace keeps sums"
        };
        assert_refusal(message, || empty.sum_offset(0));
    }

    let reference: Proof = prove(module, &prover, &circuits, &chain, &[&values], &[], &[]);
    let verdict = |proof: &Proof| {
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&instance(module, &chain, 0, &values)],
            &VerifierKeys::alloc(&chain),
            &[],
            proof,
        )
    };
    assert_eq!(verdict(&reference), Ok(()));

    let operands = [A, U, C, G];
    // A session fed `by_hand` and its operands, before or after the derivation from `left` and the input `a`, on
    // exactly the scratch the derivation asks for.
    let derive = |left: &Trace<BE, Rg>, a: &Value<BE, Rg>, by_hand: &[usize], operands_first: bool| -> Proof {
        let tmp_bytes = prover.vhe_session_derive_tmp_bytes(module, &circuit, left);
        let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session: ProverSession<'_, P, Rg> =
            prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        let mut scratch = poisoned_scratch::<BE>(tmp_bytes);
        let feed = |session: &mut ProverSession<'_, P, Rg>, fed: &[usize]| {
            for &value in fed {
                let column = vec_znx_backend_ref::<BE, Rg>(&values[value]);
                match values.seeds[value] {
                    Some(seed) => prover.vhe_session_feed_sampled(module, session, value, &column, 0, &PrivateSeed::from(seed)),
                    None => prover.vhe_session_feed(module, session, value, &column, 0),
                }
            }
        };
        feed(&mut session, by_hand);
        if operands_first {
            feed(&mut session, &operands);
        }
        prover.vhe_session_derive(
            module,
            &mut session,
            left,
            // A value fed by hand is read where its caller holds it.
            &|value| Some((vec_znx_backend_ref::<BE, Rg>(if value == A { a } else { &values[value] }), 0)),
            &mut scratch.borrow().split_at(tmp_bytes).0,
        );
        // The circuit samples a noise: what was derived is erased.
        assert!(
            BE::to_host_bytes(&scratch.data)[..tmp_bytes].iter().all(|&byte| byte == 0),
            "the derivation left data in its scratch"
        );
        // The derivation leaves the operands alone, and nothing else.
        let waited: Vec<usize> = if operands_first { Vec::new() } else { operands.to_vec() };
        assert_eq!((session.pending(), session.pending_accumulators()), (waited, Vec::new()));
        assert!(session.pending_carries().is_empty());
        if !operands_first {
            feed(&mut session, &operands);
        }
        assert_eq!(session.block(), 1);
        let mut proof: Proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        proof
    };
    // A trace feeds a proof system that asks for what it keeps, or for what follows from it: sums feed all,
    // carries one that asks for carries or for nothing, and the rounded values one that asks for nothing.
    let feeds = |kept: Rounding| {
        matches!(
            (kept, P::ROUNDING),
            (Rounding::Sum, _) | (Rounding::Carry, Rounding::Carry | Rounding::Values) | (Rounding::Values, Rounding::Values)
        )
    };
    let other: Assignment<BE, Rg> = derivation_values(module, base2k, 1, [14; 32]);
    let sample = circuit.values()[E].layout;
    let mut replay = ReplayPlan {
        events: vec![ReplayEvent {
            kind: ColumnEvent::Sample {
                base2k,
                k: SIZE * base2k,
                eta: ETA,
            },
            ring: Rg::WIRE_TAG,
            n: sample.n,
            size: sample.size,
            value: Some(E),
            product: None,
        }],
        copies: vec![],
    };
    for (product, node) in circuit.products().into_iter().enumerate() {
        let out = circuit.values()[circuit.nodes()[node].out.value().unwrap()].layout;
        let sum = circuit.accumulator(node).unwrap();
        replay.events.push(ReplayEvent {
            kind: ColumnEvent::Round(RoundingShape {
                n: out.n,
                res_size: out.size,
                res_k: circuit.nodes()[node].k,
                res_offset: 0,
                res_base2k: out.base2k,
                a_base2k: sum.base2k,
                a_size: sum.size,
                idft: false,
            }),
            ring: Rg::WIRE_TAG,
            n: out.n,
            size: out.size,
            value: None,
            product: Some(product),
        });
    }
    for kept in [Rounding::Sum, Rounding::Carry, Rounding::Values] {
        let left: Trace<BE, Rg> = trace(module, &circuit, &values, kept);
        if !feeds(kept) {
            continue;
        }
        assert_eq!(
            derive(&left, &values[A], &[], true),
            reference,
            "a derivation differs from the reference"
        );
        assert_eq!(
            derive(&left, &values[A], &[], false),
            reference,
            "a derivation differs from the reference"
        );
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &circuit, &left);
        let mut saved = Trace::alloc_for_replay(module, &circuit, kept, &replay);
        fill_trace(module, &circuit, &values, &mut saved);
        module.vec_znx_copy(
            &mut saved.saved_mut(E).unwrap(),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&values[E]),
            0,
        );
        assert!(prover.vhe_session_derive_tmp_bytes(module, &circuit, &saved) <= bytes);
        assert_eq!(
            derive(&saved, &values[A], &[], true),
            reference,
            "a retained sample derives another proof"
        );
        // What was fed by hand is not derived again: a value of each kernel, then all of them, before the
        // operands, which would complete the block of a proof system that asks for no accumulator and no carry.
        for by_hand in [&[T][..], &[L], &[D], &[E], &[L, D, T, E]] {
            let proof: Proof = derive(&left, &values[A], by_hand, by_hand.len() == 1);
            assert_eq!(proof, reference, "a value fed by hand derives another proof");
        }

        // The trace and the seed of another run, and another input: each gives a value that is not the
        // computation's.
        let other_left: Trace<BE, Rg> = trace(module, &circuit, &other, kept);
        let mut other_sums: Trace<BE, Rg> = trace(module, &circuit, &other, kept);
        other_sums.seeds_mut()[0].copy_from(&left.seeds()[0]);
        let mut other_seed: Trace<BE, Rg> = trace(module, &circuit, &values, kept);
        other_seed.seeds_mut()[0].copy_from(&other_left.seeds()[0]);
        assert_eq!(verdict(&derive(&other_sums, &values[A], &[], true)), Err(VHEError::Rejected));
        assert_eq!(verdict(&derive(&other_seed, &values[A], &[], true)), Err(VHEError::Rejected));
        assert_eq!(verdict(&derive(&left, &other[A], &[], true)), Err(VHEError::Rejected));
        // A value fed by hand is the one the proof holds, whatever the trace: only the accumulators and the
        // carries are read from it.
        let expected: Result<()> = if P::ROUNDING.needs_witness() {
            Err(VHEError::Rejected)
        } else {
            Ok(())
        };
        assert_eq!(verdict(&derive(&other_sums, &values[A], &[T], true)), expected);
    }
    let left: Trace<BE, Rg> = trace(module, &circuit, &values, Rounding::Sum);

    let tmp_bytes = prover.vhe_session_derive_tmp_bytes(module, &circuit, &left);
    // A call that cannot derive everything feeds nothing: the session still waits for all of it, and derives it.
    let fewer: Circuit<Rg> = evaluation_circuit(module.n(), base2k);
    let smaller: Circuit<Rg> = derivation_circuit(module.prng(), module.n() / 2, base2k, ETA, 1);
    assert_ne!(fewer.products().len(), 2);
    for kept in [Rounding::Sum, Rounding::Carry, Rounding::Values] {
        let whole = trace(module, &circuit, &values, kept);
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &circuit, &whole);
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session = prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        let mut refused = |trace: &Trace<BE, Rg>, given: Option<usize>, available: usize, message: &str| {
            assert_session_refusal(&mut session, message, |s| {
                prover.vhe_session_derive(
                    module,
                    s,
                    trace,
                    &|v| {
                        given
                            .filter(|_| v == A)
                            .map(|i| (vec_znx_backend_ref::<BE, Rg>(&values[i]), 0))
                    },
                    &mut scratch.borrow().split_at(available).0,
                );
            });
            assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
        };
        if !feeds(kept) {
            let message = match P::ROUNDING {
                Rounding::Sum => "the trace keeps no sums, which the proof system asks for",
                Rounding::Carry => "the trace keeps neither the carries the proof system asks for nor the sums they follow from",
                Rounding::Values => unreachable!(),
            };
            refused(&whole, Some(A), bytes, message);
            continue;
        }
        // Keep the budget of this session's own trace, including for a mismatched input.
        for other in [&fewer, &smaller, &no_product] {
            let foreign = Trace::alloc(module, other, kept);
            refused(&foreign, Some(A), bytes, "trace belongs to another circuit");
        }
        refused(&whole, None, bytes, "a value the derivation reads was not given");
        refused(
            &whole,
            Some(U),
            bytes,
            "a value the derivation reads was not given at its layout",
        );
        if bytes != 0 {
            refused(
                &whole,
                Some(A),
                bytes - 1,
                "scratch.available() < vhe_session_derive_tmp_bytes",
            );
        }
        prover.vhe_session_derive(
            module,
            &mut session,
            &whole,
            &|v| (v == A).then(|| (vec_znx_backend_ref::<BE, Rg>(&values[A]), 0)),
            &mut scratch.borrow().split_at(bytes).0,
        );
        assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
        feed(module, &prover, &mut session, &values);
        let mut proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        assert_eq!(proof, reference);
    }

    // A session with no block in progress derives nothing.
    {
        let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session: ProverSession<'_, P, Rg> =
            prover.vhe_session_open(&circuits, &chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
        feed(module, &prover, &mut session, &values);
        assert_eq!(session.block(), 1);
        let mut scratch = poisoned_scratch::<BE>(tmp_bytes);
        assert_session_refusal(&mut session, "the session has no block in progress", |s| {
            prover.vhe_session_derive(
                module,
                s,
                &left,
                &|value| (value == A).then(|| (vec_znx_backend_ref::<BE, Rg>(&values[A]), 0)),
                &mut scratch.borrow().split_at(tmp_bytes).0,
            );
        });
        assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    }

    // A value no single kernel writes is not derived, and the call says so before it feeds anything. Fed by hand,
    // the rest follows.
    let scaled: Circuit<Rg> = derivation_circuit(module.prng(), module.n(), base2k, ETA, 3);
    let scaled_chain: CircuitChain<Rg> = independent(&scaled, 1);
    let scaled_prover: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&scaled);
    let scaled_verifier: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&scaled);
    let scaled_values: Assignment<BE, Rg> = derivation_values(module, base2k, 3, [13; 32]);
    let scaled_left: Trace<BE, Rg> = trace(module, &scaled, &scaled_values, Rounding::Sum);
    let circuits = [&scaled_prover];
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &scaled_chain));
    let mut session = prover.vhe_session_open(&circuits, &scaled_chain, &[], &[], &mut module.source(SEED_XR), &mut arena);
    let read = |value: usize| vec_znx_backend_ref::<BE, Rg>(&scaled_values[value]);
    for value in operands {
        prover.vhe_session_feed(module, &mut session, value, &read(value), 0);
    }
    let bytes = prover.vhe_session_derive_tmp_bytes(module, &scaled, &scaled_left);
    let mut scratch = poisoned_scratch::<BE>(bytes);
    let derive = |s: &mut ProverSession<'_, P, Rg>, scratch: &mut ScratchOwned<BE>| {
        prover.vhe_session_derive(
            module,
            s,
            &scaled_left,
            &|v| Some((read(v), 0)),
            &mut scratch.borrow().split_at(bytes).0,
        );
    };
    assert_session_refusal(&mut session, "an internal value must be fed before derivation", |s| {
        derive(s, &mut scratch);
    });
    assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    prover.vhe_session_feed(module, &mut session, L, &read(L), 0);
    derive(&mut session, &mut scratch);
    assert!(BE::to_host_bytes(&scratch.data)[..bytes].iter().all(|&b| b == 0));
    let mut proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    assert_eq!(
        verify(
            module,
            &verifier,
            &[&scaled_verifier],
            &scaled_chain,
            &[&instance(module, &scaled_chain, 0, &scaled_values)],
            &VerifierKeys::alloc(&scaled_chain),
            &[],
            &proof,
        ),
        Ok(())
    );
}

/// Values of half the module degree read by nodes of the module degree. A factor applies its automorphism at its own
/// degree and enters the ring of its node by `X -> X^2` before its term applies its monomial, and an assertion holds at
/// the degree [`Circuit::with_assertion_degrees`] gives it. Monomials are of the standard ring alone: on another ring
/// the terms have none.
pub fn test_vhe_verify_embedded_degrees<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let (n, k): (usize, usize) = (module.n(), SIZE * base2k);
    let standard: bool = Rg::WIRE_TAG == Standard::WIRE_TAG;
    let public = |n: usize| value(n, base2k, SIZE, CircuitValueKind::Public);
    let monomial = |term: CircuitTerm, rotate: i64| CircuitTerm {
        rotate: if standard { rotate } else { 0 },
        ..term
    };
    let verdict = |circuit: &Circuit<Rg>, values: &Assignment<BE, Rg>| {
        let chain: CircuitChain<Rg> = independent(circuit, 1);
        let prepared: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(circuit);
        let proof: Proof = prove(module, &prover, &[&prepared], &chain, &[values], &[], &[]);
        verify(
            module,
            &verifier,
            &[&verifier.vhe_verifier_circuit_prepare(circuit)],
            &chain,
            &[&instance(module, &chain, 0, values)],
            &VerifierKeys::alloc(&chain),
            &[],
            &proof,
        )
    };
    // At degree one the product is scalar multiplication. Terms shifted out of the output contribute nothing.
    let scalar = value(1, base2k, 1, CircuitValueKind::Public);
    let product = Circuit::new(
        vec![scalar; 2],
        vec![operand(Input, 0, 1), operand(Output, 1, 1)],
        vec![node(
            vec![term(1, base2k as i64, &[(0, 1), (0, 1)]), term(1, i64::MIN, &[(0, 1)])],
            0,
            CircuitOutput::Limbs(1),
        )],
    );
    let mut scalars = Assignment::from((0..2).map(|_| vec_znx_alloc_zeroed::<BE, Rg>(1, 1, 1)).collect::<Vec<_>>());
    set::<BE, Rg>(&mut scalars[0], 0, -1);
    set::<BE, Rg>(&mut scalars[1], 0, 1);
    assert_eq!(verdict(&product, &scalars), Ok(()));
    set::<BE, Rg>(&mut scalars[1], 0, -1);
    assert_eq!(verdict(&product, &scalars), Err(VHEError::Rejected));

    let mut scratch: ScratchOwned<BE> = hal_scratch::<BE, Rg>(module);
    let mut a: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n / 2, 1, SIZE);
    module.vec_znx_fill_uniform_source(
        base2k,
        k,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut a),
        0,
        &mut module.source([13; 32]),
    );
    let canon =
        |a: &Value<BE, Rg>, scratch: &mut ScratchOwned<BE>| normalize(module, base2k, k, SIZE, a, base2k, &mut scratch.borrow());

    // c = canon(X * tau(a)), a of degree n / 2 and c of degree n.
    let embedded: Circuit<Rg> = Circuit::new(
        vec![public(n / 2), public(n)],
        vec![operand(Input, 0, 1), operand(Output, 1, 1)],
        vec![node(
            vec![monomial(term(1, 0, &[(0, GALOIS)]), 1)],
            k,
            CircuitOutput::Value(1),
        )],
    );
    // canon(X^after * embed(X^before * tau_galois(a))), the embedding by vec_znx_switch_ring.
    let mut output = |galois: i64, before: i64, after: i64| -> Value<BE, Rg> {
        let mut image: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n / 2, 1, SIZE);
        let a = vec_znx_backend_ref::<BE, Rg>(&a);
        module.vec_znx_automorphism(galois, &mut vec_znx_backend_mut::<BE, Rg>(&mut image), 0, &a, 0);
        let image: Value<BE, Rg> = rotate_by(module, before, &image);
        let mut lifted: Value<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, SIZE);
        module.vec_znx_switch_ring(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut lifted),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&image),
            0,
        );
        canon(&rotate_by(module, after, &lifted), &mut scratch)
    };
    let mut values: Assignment<BE, Rg> = vec![copy(module, &a), output(GALOIS, 0, i64::from(standard))].into();
    assert_eq!(verdict(&embedded, &values), Ok(()));
    // The image of a without its automorphism, then, on the standard ring, with the monomial applied before the
    // embedding, which multiplies by X^2.
    values[1] = output(1, 0, i64::from(standard));
    assert_eq!(verdict(&embedded, &values), Err(VHEError::Rejected));
    if standard {
        values[1] = output(GALOIS, 1, 0);
        assert_eq!(verdict(&embedded, &values), Err(VHEError::Rejected));
    }

    // X^(n/2) * a - b is zero at degree n, a and b of degree n / 2: it holds for b = X^(n/4) * a, whose embedding is
    // X^(n/2) times that of a. At degree n / 2, where X^(n/2) is -1, it does not. A second assertion takes the product
    // a * a at that degree, above the one of every value.
    let assertion = |degrees: &[(usize, usize)]| {
        Circuit::<Rg>::with_assertion_degrees(
            vec![public(n / 2), public(n / 2)],
            vec![operand(Input, 0, 1), operand(Input, 1, 1)],
            vec![
                node(
                    vec![monomial(term(1, 0, &[(0, 1)]), (n / 2) as i64), term(-1, 0, &[(1, 1)])],
                    k,
                    CircuitOutput::Zero,
                ),
                node(
                    [1, -1].map(|sign| term(sign, 0, &[(0, 1); 2])).to_vec(),
                    k,
                    CircuitOutput::Zero,
                ),
            ],
            degrees.iter().copied(),
        )
    };
    let ambient: Circuit<Rg> = assertion(&[(0, n), (1, n)]);
    let b: Value<BE, Rg> = canon(
        &rotate_by(module, if standard { (n / 4) as i64 } else { 0 }, &a),
        &mut scratch,
    );
    let mut values: Assignment<BE, Rg> = vec![copy(module, &a), b].into();
    assert_eq!(verdict(&ambient, &values), Ok(()));
    if standard {
        assert_eq!(verdict(&assertion(&[]), &values), Err(VHEError::Rejected));
    }
    nudge::<BE, Rg>(&mut values[1], SIZE - 1, 1);
    assert_eq!(verdict(&ambient, &values), Err(VHEError::Rejected));
}

/// The operand of a gadget product whose digits are not whole limbs, and of one whose digits are: a proof binds the
/// input and each digit layout, which no rounding at one radix states.
pub fn test_vhe_verify_digits<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let circuit: Circuit<Rg> = digits_circuit(module.n(), base2k);
    let chain: CircuitChain<Rg> = independent(&circuit, 1);
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&circuit);
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&circuit);
    // A node that lays digits out has no accumulator.
    assert!((0..circuit.nodes().len()).all(|node| circuit.accumulator(node).is_none()));

    let mut values: Assignment<BE, Rg> = digits_values(module, base2k, [11; 32]);
    let proof: Proof = prove(module, &prover, &[&prover_circuit], &chain, &[&values], &[], &[]);
    let verdict = |values: &[Value<BE, Rg>], proof: &Proof| {
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&instance(module, &chain, 0, values)],
            &VerifierKeys::alloc(&chain),
            &[],
            proof,
        )
    };
    assert_eq!(verdict(&values, &proof), Ok(()));

    // The input and each digit layout, off by one unit of a limb: the lowest, then the top limb of a digit.
    for (index, limb) in [
        (digits::A, SIZE - 1),
        (digits::D, 3),
        (digits::D, 2),
        (digits::D, 0),
        (digits::E, 1),
    ] {
        nudge::<BE, Rg>(&mut values[index], limb, 1);
        assert_eq!(
            verdict(&values, &proof),
            Err(VHEError::Rejected),
            "a limb of a value is not bound"
        );
        nudge::<BE, Rg>(&mut values[index], limb, -1);
    }
    // Digits that sum to the input and are not its digits: one unit of a digit moved to the digit above, which
    // weighs `2^k_digit` times more.
    let k_digit: usize = base2k + base2k / 2;
    let before = download_vec_znx::<BE, Rg>(&values[digits::D]);
    nudge::<BE, Rg>(&mut values[digits::D], 1, 1);
    nudge::<BE, Rg>(&mut values[digits::D], 2, -(1 << (k_digit - base2k)));
    let after = download_vec_znx::<BE, Rg>(&values[digits::D]);
    let delta = |j| i128::from(after.at(0, j)[0]) - i128::from(before.at(0, j)[0]);
    let high = (delta(0) << base2k) + delta(1);
    let low = (delta(2) << base2k) + delta(3);
    assert_ne!(high, 0);
    assert_eq!((high << k_digit) + low, 0, "the recomposed digits must stay equal");
    let moved: Proof = prove(module, &prover, &[&prover_circuit], &chain, &[&values], &[], &[]);
    assert_eq!(verdict(&values, &moved), Err(VHEError::Rejected));
}

/// Every way a verification of an encryption proof or of an anchor fails, each with its error.
pub fn test_vhe_verify_refusals<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let parties: Encryption<P, BE, Rg> = Encryption::new(module, base2k, params);
    let Encryption {
        prover,
        verifier,
        circuit,
        verifier_circuit,
        anchor,
        ..
    } = &parties;
    let dist: Distribution = parties.dist;
    let values: Vec<Assignment<BE, Rg>> = (0..3).map(|seed| parties.values(module, base2k, 2 + seed)).collect();
    let blocks: Vec<&Assignment<BE, Rg>> = values.iter().collect();
    let instances: Vec<Instance<BE, Rg>> = parties.instances(module, &blocks);
    let instances: Vec<&Instance<BE, Rg>> = instances.iter().collect();
    let proof: Proof = parties.prove(module, &blocks);
    assert_eq!(parties.verify(module, &instances, &proof), Ok(()));

    // An instance that is not the proven one.
    for index in [encryption::A, encryption::C] {
        let mut other: Assignment<BE, Rg> = parties.values(module, base2k, 3);
        nudge::<BE, Rg>(&mut other[index], SIZE - 1, 1);
        let other: Instance<BE, Rg> = parties.instances(module, &[&other]).remove(0);
        let verdict: Result<()> = parties.verify(module, &[instances[0], &other, instances[2]], &proof);
        assert_eq!(verdict, Err(VHEError::Rejected), "a value is not bound");
    }
    // A chain of two of its blocks is another chain.
    assert_eq!(parties.verify(module, &instances[..2], &proof), Err(VHEError::Circuit));

    // Values that satisfy every node and are still refused. A noise that is not the one its seed draws: off by
    // one, fed with another seed, or past the support of its law, on either side.
    let altered = |alter: &dyn Fn(&mut Assignment<BE, Rg>)| {
        let mut values: Assignment<BE, Rg> = encryption_inputs(module, base2k, &parties.s, [9; 32]);
        alter(&mut values);
        encryption_outputs(module, base2k, &mut values);
        parties.verdict(module, &values)
    };
    assert_eq!(altered(&|_| ()), Ok(()));
    assert_eq!(
        altered(&|values| nudge::<BE, Rg>(&mut values[encryption::E], SIZE - 1, 1)),
        Err(VHEError::Rejected)
    );
    assert_eq!(
        altered(&|values| values.seeds[encryption::E] = Some([0x77; 32])),
        Err(VHEError::Rejected)
    );
    let noise = |coeff: i64| altered(&|values| set::<BE, Rg>(&mut values[encryption::E], SIZE - 1, coeff));
    let eta: i64 = ETA as i64;
    assert_eq!(noise(eta + 1), Err(VHEError::Rejected));
    assert_eq!(noise(-eta - 1), Err(VHEError::Rejected));
    // A plaintext past its bound, on either side, or below its precision. One unit of its precision is
    // `2^(base2k / 2)` in its last limb.
    let plaintext = |coeff: i64| {
        altered(&|values| {
            let pt = &mut values[encryption::PT];
            // Rewrite the whole coefficient. At width eight, +8 units needs a carry.
            let radix = 1i64 << base2k;
            let high = (coeff + radix / 2).div_euclid(radix);
            set::<BE, Rg>(pt, 0, 0);
            set::<BE, Rg>(pt, SIZE - 2, high);
            set::<BE, Rg>(pt, SIZE - 1, coeff - high * radix);
        })
    };
    let unit: i64 = 1 << (base2k / 2);
    let bound: i64 = PT_BOUND as i64;
    assert_eq!(plaintext(bound * unit), Ok(()));
    assert_eq!(plaintext(-bound * unit), Ok(()));
    assert_eq!(plaintext((bound + 1) * unit), Err(VHEError::Rejected));
    assert_eq!(plaintext(-(bound + 1) * unit), Err(VHEError::Rejected));
    assert_eq!(plaintext(1), Err(VHEError::Rejected));

    // A payload the prover did not write.
    let payload: &[u8] = proof.proof().payload();
    for altered in altered_payloads(payload) {
        let other = Proof::Encryption(CircuitProof::new(
            P::WIRE_TAG,
            *proof.proof().circuit(),
            proof.claims().to_vec(),
            proof.tags().to_vec(),
            altered,
        ));
        assert!(is_payload_refusal(parties.verify(module, &instances, &other)));
    }

    // A header that does not match what the proof is verified against, in the order of the header check.
    let foreign: u32 = P::WIRE_TAG ^ 1;
    let inner = |system: u32, circuit: Digest, claims: &[Claim]| {
        CircuitProof::new(system, circuit, claims.to_vec(), Vec::new(), payload.to_vec())
    };
    let digest: Digest = *proof.proof().circuit();
    let wrong_circuit = other_digest(&digest);
    let wrong_anchor = other_digest(anchor.digest());
    let claims: Vec<Claim> = proof.claims().to_vec();
    let header = |proof: Proof| parties.verify(module, &instances, &proof);
    assert_eq!(
        header(Proof::Circuit(inner(foreign, wrong_circuit, &[]))),
        Err(VHEError::System)
    );
    assert_eq!(
        header(Proof::Circuit(inner(P::WIRE_TAG, digest, &claims))),
        Err(VHEError::Kind)
    );
    assert_eq!(
        header(Proof::Circuit(inner(P::WIRE_TAG, wrong_circuit, &[]))),
        Err(VHEError::Kind)
    );
    let other_circuit = Proof::Encryption(inner(P::WIRE_TAG, wrong_circuit, &[]));
    assert_eq!(header(other_circuit), Err(VHEError::Circuit));
    for claims in [
        Vec::new(),
        vec![Claim { anchor: wrong_anchor }],
        [claims.clone(), claims].concat(),
    ] {
        let other_claims = Proof::Encryption(inner(P::WIRE_TAG, digest, &claims));
        assert_eq!(header(other_claims), Err(VHEError::Anchor));
    }

    let claims_and_tags = CircuitProof::new(
        P::WIRE_TAG,
        digest,
        Vec::new(),
        vec![PublicSeed::from([0; 32])],
        payload.to_vec(),
    );
    assert_eq!(header(Proof::Encryption(claims_and_tags)), Err(VHEError::Anchor));

    // A circuit that differs by the law of the noise alone.
    let chain: CircuitChain<Rg> = independent(circuit, 3);
    let keys: VerifierKeys<BE, Rg> = VerifierKeys::alloc(&chain);
    let other: Circuit<Rg> = encryption_circuit(module.prng(), module.n(), base2k, ETA + 1);
    let other_chain: CircuitChain<Rg> = independent(&other, 3);
    let other: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&other);
    let verdict: Result<()> = verify(
        module,
        verifier,
        &[&other],
        &other_chain,
        &instances,
        &VerifierKeys::alloc(&other_chain),
        &[anchor],
        &proof,
    );
    assert_eq!(verdict, Err(VHEError::Circuit));

    // Anchors that are not the ones the proof names.
    let layouts: Vec<CircuitValueLayout> = circuit.anchor_layouts(0);
    let other_s: Value<BE, Rg> = encryption_secret(module, [8; 32]);
    let (other_anchor, other_opening) = commit(module, prover, dist, &other_s, &layouts);
    assert_eq!(anchor_verify(verifier, &other_anchor, dist, &layouts), Ok(()));
    // A session opened with the opening of another secret than its anchor commits to, and fed an encryption under
    // that other secret, which every node holds on, proves nothing of the anchored one.
    let mut under_other: Assignment<BE, Rg> = encryption_inputs(module, base2k, &other_s, [9; 32]);
    encryption_outputs(module, base2k, &mut under_other);
    let misopened: Proof = prove(
        module,
        prover,
        &[&parties.prover_circuit],
        &independent(circuit, 1),
        &[&under_other],
        &[anchor],
        &[&other_opening],
    );
    let under_other: Instance<BE, Rg> = parties.instances(module, &[&under_other]).remove(0);
    assert_eq!(parties.verify(module, &[&under_other], &misopened), Err(VHEError::Rejected));
    let verified = [verifier_circuit];
    let with_anchors = |anchors: &[&Anchor]| verify(module, verifier, &verified, &chain, &instances, &keys, anchors, &proof);
    assert_eq!(with_anchors(&[&other_anchor]), Err(VHEError::Anchor));
    let secret = AnchorLaw::Secret(dist);
    let foreign_anchor = Anchor::new(foreign, *anchor.digest(), secret, layouts.clone(), anchor.payload().to_vec());
    // An anchor to canonical columns does not stand for a secret key, whatever it is named.
    let canonical = Anchor::new(
        P::WIRE_TAG,
        *anchor.digest(),
        AnchorLaw::Canonical,
        layouts.clone(),
        anchor.payload().to_vec(),
    );
    // The anchors are the verifier's own input: a list that is not one per anchor of the chain, of its system and
    // standing for the operand, panics before the proof is read, whatever the proof, and leaves the scratch as it
    // was.
    let count = "a verification needs one anchor per anchor of its chain";
    let off = "an anchor does not commit to the operand its chain anchors";
    let faults: [(&[&Anchor], &str); 4] = [
        (&[], count),
        (&[anchor, anchor], count),
        (&[&foreign_anchor], "an anchor is of another proof system"),
        (&[&canonical], off),
    ];
    let proofs: [Proof; 4] = [
        proof.clone(),
        Proof::Circuit(inner(foreign, wrong_circuit, &[])),
        Proof::Encryption(inner(P::WIRE_TAG, wrong_circuit, &[])),
        Proof::default(),
    ];
    let bytes: usize = verifier.vhe_verify_tmp_bytes(module, &verified, &chain);
    let arena_bytes: usize = verifier.vhe_verify_arena_bytes(module, &verified, &chain);
    for (anchors, message) in faults {
        for proof in &proofs {
            let mut scratch: ScratchOwned<BE> = poisoned_scratch::<BE>(bytes);
            let mut arena: ProofArena<P> = ProofArena::alloc(arena_bytes);
            assert_refusal(message, || {
                verifier.vhe_verify(
                    module,
                    &verified,
                    &chain,
                    &instances,
                    &keys,
                    anchors,
                    proof,
                    &mut arena,
                    &mut scratch.borrow(),
                )
            });
            assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
        }
    }

    // Anchors the verifier does not accept. Of another system, of other layouts or of another distribution than
    // the one it expects, whatever they commit to.
    assert_eq!(
        anchor_verify(verifier, &foreign_anchor, dist, &layouts),
        Err(VHEError::System)
    );
    let other_radix = CircuitValueLayout {
        base2k: layouts[0].base2k + 1,
        ..layouts[0]
    };
    assert_eq!(anchor_verify(verifier, anchor, dist, &[other_radix]), Err(VHEError::Anchor));
    let more = [layouts[0], layouts[0]];
    assert_eq!(anchor_verify(verifier, anchor, dist, &more), Err(VHEError::Anchor));
    assert_eq!(anchor_verify(verifier, &foreign_anchor, dist, &more), Err(VHEError::System));
    assert_eq!(
        anchor_verify_as(verifier, anchor, AnchorLaw::Canonical, &layouts),
        Err(VHEError::Anchor)
    );
    let weight: usize = module.n() / 2;
    assert_eq!(dist, Distribution::TernaryFixed(weight));
    for other in [
        Distribution::TernaryFixed(weight + 1),
        Distribution::TernaryProb(0.5),
        Distribution::BinaryFixed(weight),
    ] {
        assert_eq!(anchor_verify(verifier, anchor, other, &layouts), Err(VHEError::Anchor));
    }
    // To a column that is not of its distribution: of another Hamming weight, or outside the support.
    let refuses = |dist: Distribution, s: &Value<BE, Rg>| {
        let loose: Anchor = commit(module, prover, dist, s, &layouts).0;
        anchor_verify(verifier, &loose, dist, &layouts) == Err(VHEError::Rejected)
    };
    assert!(refuses(Distribution::TernaryFixed(weight + 1), &parties.s));
    assert!(refuses(Distribution::TernaryFixed(weight - 1), &parties.s));
    assert!(refuses(Distribution::ZERO, &parties.s));
    let mut outside: Value<BE, Rg> = encryption_secret(module, [1; 32]);
    set::<BE, Rg>(&mut outside, 0, 2);
    assert!(refuses(dist, &outside));
    assert!(refuses(Distribution::TernaryProb(0.5), &outside));
    assert!(refuses(Distribution::BinaryProb(0.5), &outside));
    assert_eq!(
        anchor_verify(
            verifier,
            &commit(module, prover, Distribution::TernaryProb(0.5), &parties.s, &layouts).0,
            Distribution::TernaryProb(0.5),
            &layouts
        ),
        Ok(())
    );
    for altered in altered_payloads(anchor.payload()) {
        let other = Anchor::new(P::WIRE_TAG, *anchor.digest(), secret, layouts.clone(), altered);
        assert!(is_payload_refusal(anchor_verify(verifier, &other, dist, &layouts)));
    }
    let renamed = Anchor::new(P::WIRE_TAG, wrong_anchor, secret, layouts.clone(), anchor.payload().to_vec());
    assert!(is_payload_refusal(anchor_verify(verifier, &renamed, dist, &layouts)));
}

/// Refusal of a column whose storage the backend checks: column 1 of a view of two columns on the storage of one.
const PAST: &str = "column exceeds the backing buffer";
const DEGREE: &str = "column degree outside module";

/// `a` seen as two columns: its column 1 lies past its buffer.
fn past<BE: TestBackend<Rg>, Rg: Ring>(a: &Value<BE, Rg>) -> VecZnxBackendRef<'_, BE, Rg> {
    vec_znx_backend_ref::<BE, Rg>(a).with_shape(VecZnxShape::new(a.n(), 2, a.size()))
}

fn short_arena<P: VHEHandleImpl, BE: Backend>(
    module: &Module<BE>,
    bytes: usize,
    call: impl FnOnce(&mut ProofArena<P>, &mut Source),
) {
    if bytes == 0 {
        return;
    }
    let mut arena = ProofArena::alloc(bytes - 1);
    let mut source = module.source(SEED_XR);
    assert_refusal("the proof arena is smaller than the operation requires", || {
        call(&mut arena, &mut source)
    });
    assert!(source.new_private_seed().as_bytes() == module.source(SEED_XR).new_private_seed().as_bytes());
}

/// Direct calls must reject unsupported degrees before changing the opening, randomness or session.
pub fn test_vhe_session_feed_degree_refusals<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg> + ModuleNew<BE>,
{
    assert!(module.n() > BE::MIN_DEGREE);
    let small = Module::<BE>::new((module.n() / 2) as u64);
    // Verifier key columns must be checked even when the instance holds nothing.
    let key = Circuit::<Rg>::new(
        vec![value(module.n(), base2k, 1, CircuitValueKind::Public)],
        vec![operand(CircuitOperandRole::Key, 0, 1)],
        vec![],
    );
    let key_chain = independent(&key, 1);
    let keys = VerifierKeys::<BE, Rg>::alloc(&key_chain);
    let instance = Instance::alloc(&key_chain, 0);
    assert_refusal(DEGREE, || assert_verifier_degrees(&small, &[&instance], &keys));
    assert_verifier_degrees(module, &[&instance], &keys);
    assert_module_degree(&small, 1);

    let mut parties = Encryption::<P, BE, Rg>::new(module, base2k, params);
    let values = parties.values(module, base2k, 2);
    let prover = &parties.prover;
    let c = &parties.circuit;
    let anchor = parties.anchor.clone();
    let other = encryption_secret::<BE, Rg>(module, [9; 32]);
    let layout = c.anchor_layouts(0)[0];
    // The operands are checked before the degree, and the degree before the storage: on the smaller module, a layout
    // of a radix out of range, and the second of two columns, past the buffer of one.
    const RADIX: &str = "a circuit value's base2k is outside 1..=62";
    for (m, radix, column, expected) in [
        (&small, base2k, vec_znx_backend_ref::<BE, Rg>(&other), DEGREE),
        (module, 0, vec_znx_backend_ref::<BE, Rg>(&other), RADIX),
        (module, 63, vec_znx_backend_ref::<BE, Rg>(&other), RADIX),
        (&small, 0, vec_znx_backend_ref::<BE, Rg>(&other), RADIX),
        (&small, base2k, past::<BE, Rg>(&other), DEGREE),
    ] {
        let layouts = vec![CircuitValueLayout { base2k: radix, ..layout }; column.cols()];
        let mut arena = ProofArena::alloc(prover.vhe_commit_arena_bytes(module, &[layout]));
        let bytes = prover.vhe_commit_tmp_bytes(module, &[layout]);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        let mut source = small.source(SEED_XR);
        assert_refusal(expected, || {
            prover.vhe_commit(
                m,
                AnchorLaw::Secret(parties.dist),
                &mut parties.anchor,
                &mut parties.opening,
                &[column],
                &layouts,
                &mut source,
                &mut arena,
                &mut scratch.borrow().split_at(bytes).0,
            )
        });
        assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
        assert_eq!(parties.anchor, anchor);
        assert!(source.new_private_seed().as_bytes() == small.source(SEED_XR).new_private_seed().as_bytes());
    }

    let chain = independent(c, 1);
    let circuits = [&parties.prover_circuit];
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
    let mut session = prover.vhe_session_open(
        &circuits,
        &chain,
        &[&anchor],
        &[&parties.opening],
        &mut small.source(SEED_XR),
        &mut arena,
    );
    // Each feed checks the degree of every column before the storage of any: column 1 of a view past its buffer is
    // refused for its degree on the smaller module.
    let seed = PrivateSeed::from(values.seeds[encryption::E].unwrap());
    for col in [0, 1] {
        let view = |i: usize| match col {
            0 => vec_znx_backend_ref::<BE, Rg>(&values[i]),
            _ => past::<BE, Rg>(&values[i]),
        };
        assert_session_refusal(&mut session, DEGREE, |s| {
            prover.vhe_session_feed(&small, s, encryption::A, &view(encryption::A), col)
        });
        assert_session_refusal(&mut session, DEGREE, |s| {
            prover.vhe_session_feed_sampled(&small, s, encryption::E, &view(encryption::E), col, &seed)
        });
    }
    match P::ROUNDING {
        Rounding::Sum => {
            let layout = c.accumulator(0).expect("the node has an accumulator");
            let sum = accumulator(module, c, 0, &values);
            let wide = module
                .vec_znx_big_alloc::<Rg>(layout.n, 1, layout.size)
                .with_shape(VecZnxShape::new(layout.n, 2, layout.size));
            for (sum, col) in [(sum.to_backend_ref(), 0), (wide.to_backend_ref(), 1)] {
                assert_session_refusal(&mut session, DEGREE, |s| {
                    prover.vhe_session_feed_accumulator(&small, s, 0, &sum, col)
                });
                assert_session_refusal(&mut session, DEGREE, |s| {
                    prover.vhe_session_feed_accumulator_at(&small, s, 0, &sum, col, 0)
                });
            }
            assert_eq!(session.pending_accumulators(), [0]);
        }
        Rounding::Carry => {
            let trace = trace(module, c, &values, Rounding::Carry);
            let (q, r) = trace.carry(0).unwrap();
            assert_session_refusal(&mut session, DEGREE, |s| {
                prover.vhe_session_feed_carry(&small, s, 0, &q, 0, r.as_ref().map(|r| (r, 0)))
            });
            let quotient = carry(module, &chain, 0, 0, &values).0;
            assert_session_refusal(&mut session, DEGREE, |s| {
                prover.vhe_session_feed_carry(&small, s, 0, &past::<BE, Rg>(&quotient), 1, r.as_ref().map(|r| (r, 0)))
            });
            assert_eq!(session.pending_carries(), [0]);
        }
        Rounding::Values => {}
    }
    // Complete the same session with the original opening.
    feed(module, prover, &mut session, &values);
    let mut proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    let instances = parties.instances(module, &[&values]);
    // Query a module that serves the verifier's columns before testing the undersized one.
    let verifier = &parties.verifier;
    let prepared = [&parties.verifier_circuit];
    let keys = VerifierKeys::alloc(&chain);
    let bytes = verifier.vhe_verify_tmp_bytes(module, &prepared, &chain);
    let mut arena = ProofArena::alloc(verifier.vhe_verify_arena_bytes(module, &prepared, &chain));
    let mut scratch = poisoned_scratch::<BE>(bytes);
    assert_refusal(DEGREE, || {
        verifier.vhe_verify(
            &small,
            &prepared,
            &chain,
            &[&instances[0]],
            &keys,
            &[&anchor],
            &proof,
            &mut arena,
            &mut scratch.borrow().split_at(bytes).0,
        )
    });
    assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    // The instances and the anchors are checked before the degrees: a foreign instance, and no anchor, on the smaller
    // module.
    let foreign = Instance::alloc(&independent(&evaluation_circuit::<Rg>(module.n(), base2k), 1), 0);
    for (instance, anchors, expected) in [
        (
            &foreign,
            &[&anchor][..],
            "the operand roles or layouts do not match the block",
        ),
        (
            &instances[0],
            &[][..],
            "a verification needs one anchor per anchor of its chain",
        ),
    ] {
        assert_refusal(expected, || {
            verifier.vhe_verify(
                &small,
                &prepared,
                &chain,
                &[instance],
                &keys,
                anchors,
                &proof,
                &mut arena,
                &mut scratch.borrow().split_at(bytes).0,
            )
        });
        assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    }
    assert_eq!(parties.verify(module, &[&instances[0]], &proof), Ok(()));

    let coined = CircuitChain::new(
        vec![c.clone()],
        vec![CircuitChainBlock::in_order(0, c, vec![]).with_coins(0, 0)],
    );
    let bytes = vhe_verify_masks_host_tmp_bytes::<BE, Rg>(&coined);
    let mut scratch = poisoned_scratch::<BE>(bytes);
    assert_refusal(DEGREE, || {
        vhe_verify_masks_host(
            &small,
            &coined,
            &[&instances[0]],
            &[PublicSeed::from([0; 32])],
            &mut scratch.borrow().split_at(bytes).0,
        )
    });
    assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
}

/// Columns past half their radix: a constant holds any word, and a wire carries the exact limbs its source block wrote,
/// whose bound sizes the quotient of the block that reads them.
pub fn test_vhe_verify_wide_columns<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let public = value(module.n(), base2k, 1, CircuitValueKind::Public);
    let scale: i64 = (1 << (base2k - 1)) + 1;
    // y = scale * x limb by limb, beside a constant that is an integer, then canon(y * y) on one limb and on three, one
    // more than the sum has.
    let circuits = [
        Circuit::<Rg>::new(
            vec![public; 3],
            vec![operand(Input, 0, 1), operand(Constant, 1, 1), operand(Output, 2, 1)],
            vec![
                node(vec![term(scale, 0, &[(0, 1)])], 0, CircuitOutput::Limbs(2)),
                node(vec![term(1, 0, &[(1, 1)])], base2k, CircuitOutput::Zero),
            ],
        ),
        Circuit::<Rg>::new(
            vec![public, public, value(module.n(), base2k, 3, CircuitValueKind::Public)],
            vec![operand(Input, 0, 1), operand(Output, 1, 1), operand(Output, 2, 1)],
            [(1, 1), (2, 3)]
                .map(|(out, size)| node(vec![term(1, 0, &[(0, 1); 2])], size * base2k, CircuitOutput::Value(out)))
                .to_vec(),
        ),
    ];
    let prover_circuits = circuits.each_ref().map(|circuit| prover.vhe_prover_circuit_prepare(circuit));
    let verifier_circuits = circuits
        .each_ref()
        .map(|circuit| verifier.vhe_verifier_circuit_prepare(circuit));
    let wire = CircuitWire {
        block: 0,
        from: 2,
        to: 0,
    };
    let chain: CircuitChain<Rg> = CircuitChain::new(
        circuits.into(),
        vec![
            CircuitChainBlock::new(0, vec![]).with_constants(vec![0]),
            CircuitChainBlock::new(1, vec![wire]),
        ],
    );
    let (widened, alone) = (chain.quotient(1, 0), chain.circuit(1).quotient(0));
    assert!(widened.expect("a product").size > alone.expect("a product").size);

    let column = |word: &dyn Fn(usize) -> i64| -> Value<BE, Rg> {
        let mut host = download_vec_znx::<BE, Rg>(&vec_znx_alloc_zeroed::<BE, Rg>(module.n(), 1, 1));
        host.at_mut(0, 0).iter_mut().enumerate().for_each(|(j, dst)| *dst = word(j));
        upload_vec_znx::<BE, Rg>(&host)
    };
    let small = |j: usize| (j % 3) as i64 - 1;
    let (x, y) = (column(&small), column(&|j| scale * small(j)));
    let squares = [0, 1].map(|node| rounded(module, chain.circuit(1), node, from_ref(&y)));
    let verdict = |constant: i64, moved: Option<usize>| -> Result<()> {
        let constant = column(&|j| if j == 0 { constant } else { 0 });
        let first: Assignment<BE, Rg> = Vec::from([&x, &constant, &y].map(|a| copy(module, a))).into();
        let mut second: Assignment<BE, Rg> = Vec::from([&y, &squares[0], &squares[1]].map(|a| copy(module, a))).into();
        if let Some(output) = moved {
            nudge::<BE, Rg>(&mut second[output], 0, 1);
        }
        let blocks = [&first, &second];
        let proof: Proof = prove(module, &prover, &prover_circuits.each_ref(), &chain, &blocks, &[], &[]);
        verify(
            module,
            &verifier,
            &verifier_circuits.each_ref(),
            &chain,
            &[&instance(module, &chain, 0, &first), &instance(module, &chain, 1, &second)],
            &verifier_keys(module, &chain, &[&first]),
            &[],
            &proof,
        )
    };
    assert_eq!(verdict(i64::MIN, None), Ok(()));
    assert_eq!(verdict(i64::MIN + 1, None), Err(VHEError::Rejected));
    for output in [1, 2] {
        assert_eq!(verdict(i64::MIN, Some(output)), Err(VHEError::Rejected));
    }
}

/// A public value the verifier holds is the one the session was fed: a verifier that holds another value, which
/// also satisfies the circuit, refuses the proof. Such a value has limbs of at most half the radix: one wider is
/// refused even when the session was fed it.
pub fn test_vhe_verify_public_binding<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    // A free input, and an input the circuit asserts is zero.
    let public = value(module.n(), base2k, 1, CircuitValueKind::Public);
    let circuit: Circuit<Rg> = Circuit::new(
        vec![public, public],
        vec![operand(CircuitOperandRole::Input, 0, 2)],
        vec![node(vec![term(1, 0, &[(1, 1)])], base2k, CircuitOutput::Zero)],
    );
    let chain: CircuitChain<Rg> = independent(&circuit, 1);
    let prover_circuit: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&circuit);
    let verifier_circuit: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&circuit);
    let values = |free: i64| -> Assignment<BE, Rg> {
        let mut values: Vec<Value<BE, Rg>> = (0..2).map(|_| vec_znx_alloc_zeroed::<BE, Rg>(module.n(), 1, 1)).collect();
        set::<BE, Rg>(&mut values[0], 0, free);
        values.into()
    };
    let verdict = |fed: i64, held: i64| -> Result<()> {
        let proof: Proof = prove(module, &prover, &[&prover_circuit], &chain, &[&values(fed)], &[], &[]);
        let instance: Instance<BE, Rg> = instance(module, &chain, 0, &values(held));
        verify(
            module,
            &verifier,
            &[&verifier_circuit],
            &chain,
            &[&instance],
            &VerifierKeys::alloc(&chain),
            &[],
            &proof,
        )
    };
    let half: i64 = 1 << (base2k - 1);
    assert_eq!(verdict(1, 1), Ok(()));
    assert_eq!(verdict(1, 2), Err(VHEError::Rejected));
    assert_eq!(verdict(half, half), Ok(()));
    assert_eq!(verdict(-half, -half), Ok(()));
    assert_eq!(verdict(half + 1, half + 1), Err(VHEError::Rejected));
    assert_eq!(verdict(-half - 1, -half - 1), Err(VHEError::Rejected));
}

/// Invalid operands must be refused before the first write.
pub fn test_vhe_session_operand_refusals<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let parties: Encryption<P, BE, Rg> = Encryption::new(module, base2k, params);
    let Encryption {
        prover,
        verifier,
        circuit,
        prover_circuit,
        verifier_circuit,
        anchor,
        opening,
        ..
    } = &parties;
    let dist: Distribution = parties.dist;
    let chain: CircuitChain<Rg> = independent(circuit, 2);
    let values: Assignment<BE, Rg> = parties.values(module, base2k, 2);
    let instances: Vec<Instance<BE, Rg>> = parties.instances(module, &[&values, &values]);
    let proof: Proof = parties.prove(module, &[&values, &values]);

    // The values of another chain have the type of those of this one.
    let evaluation: Circuit<Rg> = evaluation_circuit(module.n(), base2k);
    let evaluation_chain: CircuitChain<Rg> = independent(&evaluation, 2);
    let evaluation_prover: ProverCircuitPrepared<P, Rg> = prover.vhe_prover_circuit_prepare(&evaluation);
    let evaluation_verifier: VerifierCircuitPrepared<P, Rg> = verifier.vhe_verifier_circuit_prepare(&evaluation);

    // A session is opened with the circuits of its chain, and one anchor and one opening per anchor of the chain.
    let circuits = [prover_circuit];
    let arena_bytes = prover.vhe_session_arena_bytes(&circuits, &chain);
    let refuse_open_in =
        |message: &str, pcs: &[&ProverCircuitPrepared<P, Rg>], anchors: &[&Anchor], openings: &[&Opening<P>], arena: usize| {
            let mut arena = ProofArena::alloc(arena);
            let mut source = module.source(SEED_XR);
            assert_refusal(message, || {
                prover.vhe_session_open(pcs, &chain, anchors, openings, &mut source, &mut arena);
            });
            assert!(source.new_private_seed().as_bytes() == module.source(SEED_XR).new_private_seed().as_bytes());
        };
    let refuse_open = |message: &str, pcs: &[&ProverCircuitPrepared<P, Rg>], anchors: &[&Anchor], openings: &[&Opening<P>]| {
        refuse_open_in(message, pcs, anchors, openings, arena_bytes)
    };
    const PREPARED: &str = "a session is opened with circuits that are not those of its chain";
    const ANCHORS: &str = "a proof needs one anchor and one opening per anchor of its chain";
    refuse_open(PREPARED, &[], &[anchor], &[opening]);
    refuse_open(PREPARED, &[&evaluation_prover], &[anchor], &[opening]);
    refuse_open(PREPARED, &[prover_circuit, prover_circuit], &[anchor], &[opening]);
    refuse_open(ANCHORS, &circuits, &[], &[]);
    refuse_open(ANCHORS, &circuits, &[anchor], &[]);
    refuse_open(ANCHORS, &circuits, &[anchor, anchor], &[opening, opening]);
    let foreign = Anchor::new(
        P::WIRE_TAG ^ 1,
        *anchor.digest(),
        anchor.law(),
        anchor.layouts().to_vec(),
        anchor.payload().to_vec(),
    );
    const FOREIGN: &str = "an anchor is of another proof system";
    refuse_open(FOREIGN, &circuits, &[&foreign], &[opening]);
    // The operands are checked before the arena.
    refuse_open_in(FOREIGN, &circuits, &[&foreign], &[opening], arena_bytes.saturating_sub(1));

    // Refuse malformed feeds, then finish the same session and compare it to a clean run.
    let mut arena = ProofArena::alloc(arena_bytes);
    let mut session = prover.vhe_session_open(
        &circuits,
        &chain,
        &[anchor],
        &[opening],
        &mut module.source(SEED_XR),
        &mut arena,
    );
    let feed_from = |s: &mut ProverSession<'_, P, Rg>, value, from: usize, col| {
        prover.vhe_session_feed(module, s, value, &vec_znx_backend_ref::<BE, Rg>(&values[from]), col);
    };
    let feed_sampled = |s: &mut ProverSession<'_, P, Rg>, value: usize, col| {
        let column = vec_znx_backend_ref::<BE, Rg>(&values[value]);
        prover.vhe_session_feed_sampled(module, s, value, &column, col, &PrivateSeed::from([7; 32]));
    };
    let (secret, e, pt) = (encryption::S, encryption::E, encryption::PT);
    const UNKNOWN: &str = "a session is fed a value its block in progress does not have";
    const LAYOUT: &str = "a session is fed a column that is not at the layout of its value";
    const INDEX: &str = "column index out of bounds";
    const SEED: &str = "a session is fed a sampled value without its seed, or a seed with a value that is not sampled";
    const ALREADY_HELD: &str = "a session is fed a value it holds: one it was fed, one a wire brings or an anchored one";
    assert_session_refusal(&mut session, UNKNOWN, |s| feed_from(s, values.len(), pt, 0));
    assert_session_refusal(&mut session, LAYOUT, |s| feed_from(s, pt, secret, 0));
    assert_session_refusal(&mut session, INDEX, |s| feed_from(s, pt, pt, 1));
    assert_session_refusal(&mut session, SEED, |s| feed_from(s, e, e, 0));
    assert_session_refusal(&mut session, SEED, |s| feed_sampled(s, pt, 0));
    assert_session_refusal(&mut session, INDEX, |s| feed_sampled(s, e, 1));

    // A view whose shape reaches past its buffer, through every feed the proof system takes: its second column.
    assert_session_refusal(&mut session, PAST, |s| {
        prover.vhe_session_feed(module, s, pt, &past::<BE, Rg>(&values[pt]), 1)
    });
    assert_session_refusal(&mut session, PAST, |s| {
        prover.vhe_session_feed_sampled(module, s, e, &past::<BE, Rg>(&values[e]), 1, &PrivateSeed::from([7; 32]))
    });
    for node in session.pending_accumulators() {
        let layout = circuit.accumulator(node).expect("a node with an accumulator has a product");
        let shape = VecZnxShape::new(layout.n, 2, layout.size);
        let sum = module.vec_znx_big_alloc::<Rg>(layout.n, 1, layout.size).with_shape(shape);
        assert_session_refusal(&mut session, PAST, |s| {
            prover.vhe_session_feed_accumulator(module, s, node, &sum.to_backend_ref(), 1)
        });
        assert_session_refusal(&mut session, PAST, |s| {
            prover.vhe_session_feed_accumulator_at(module, s, node, &sum.to_backend_ref(), 1, 0)
        });
    }
    for node in session.pending_carries() {
        let (quotient, remainder) = carry(module, &chain, 0, node, &values);
        let held = remainder.as_ref().map(vec_znx_backend_ref::<BE, Rg>);
        assert_session_refusal(&mut session, PAST, |s| {
            prover.vhe_session_feed_carry(module, s, node, &past::<BE, Rg>(&quotient), 1, held.as_ref().map(|r| (r, 0)))
        });
    }
    feed_from(&mut session, pt, pt, 0);
    assert_session_refusal(&mut session, ALREADY_HELD, |s| feed_from(s, pt, pt, 0));
    for _ in 0..2 {
        assert_session_refusal(&mut session, ALREADY_HELD, |s| feed_from(s, secret, secret, 0));
        feed(module, prover, &mut session, &values);
    }
    assert_session_refusal(&mut session, UNKNOWN, |s| feed_from(s, pt, pt, 0));
    let mut res = Proof::default();
    prover.vhe_session_finish(&mut res, session);
    assert_eq!(res, proof);

    // Refuse a session before any feed, at a block boundary and partway through its last block.
    for stage in 0..3 {
        let mut arena = ProofArena::alloc(arena_bytes);
        let mut session = prover.vhe_session_open(
            &circuits,
            &chain,
            &[anchor],
            &[opening],
            &mut module.source(SEED_XR),
            &mut arena,
        );
        if stage > 0 {
            feed(module, prover, &mut session, &values);
        }
        if stage == 2 {
            feed_from(&mut session, pt, pt, 0);
        }
        assert_refusal("a session is closed before the last block of its chain is complete", || {
            prover.vhe_session_finish(&mut res, session);
        });
        assert_eq!(res, proof);
    }

    // A verification is given the circuits of its chain, one instance per block and its keys.
    let keys: VerifierKeys<BE, Rg> = VerifierKeys::alloc(&chain);
    const CIRCUITS: &str = "a proof is verified with circuits that are not those of its chain";
    const INSTANCES: &str = "a verification needs one instance per block of its chain";
    const OPERANDS: &str = "the operand roles or layouts do not match the block";
    const HELD: &str = "the values do not hold exactly the values of their block, at their layouts";
    let (first, second) = (&instances[0], &instances[1]);
    let prepared = [verifier_circuit];
    let bytes = verifier.vhe_verify_tmp_bytes(module, &prepared, &chain);
    let arena_bytes = verifier.vhe_verify_arena_bytes(module, &prepared, &chain);
    let refuse_verification_with = |message: &str,
                                    vcs: &[&VerifierCircuitPrepared<P, Rg>],
                                    inputs: &[&Instance<BE, Rg>],
                                    keys: &VerifierKeys<BE, Rg>,
                                    anchors: &[&Anchor],
                                    available: usize| {
        let mut arena = ProofArena::alloc(arena_bytes);
        let mut scratch = poisoned_scratch::<BE>(bytes);
        assert_refusal(message, || {
            verifier.vhe_verify(
                module,
                vcs,
                &chain,
                inputs,
                keys,
                anchors,
                &proof,
                &mut arena,
                &mut scratch.borrow().split_at(available).0,
            )
        });
        assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    };
    let refuse_verification =
        |message: &str, vcs: &[&VerifierCircuitPrepared<P, Rg>], inputs: &[&Instance<BE, Rg>], keys: &VerifierKeys<BE, Rg>| {
            refuse_verification_with(message, vcs, inputs, keys, &[anchor], bytes)
        };
    assert_eq!(
        verify(
            module,
            verifier,
            &prepared,
            &chain,
            &[first, second],
            &keys,
            &[anchor],
            &proof
        ),
        Ok(())
    );
    refuse_verification(CIRCUITS, &[&evaluation_verifier], &[first, second], &keys);
    refuse_verification(INSTANCES, &prepared, &[first], &keys);
    refuse_verification(INSTANCES, &prepared, &[first, second, second], &keys);
    refuse_verification(OPERANDS, &prepared, &[first, &Instance::alloc(&evaluation_chain, 1)], &keys);
    refuse_verification(OPERANDS, &prepared, &[first, second], &VerifierKeys::alloc(&evaluation_chain));
    // The anchors are checked after the instances and before the scratch.
    const VERIFIER_ANCHORS: &str = "a verification needs one anchor per anchor of its chain";
    refuse_verification_with(INSTANCES, &prepared, &[first], &keys, &[], bytes);
    refuse_verification_with(VERIFIER_ANCHORS, &prepared, &[first, second], &keys, &[], bytes);
    let short = bytes.saturating_sub(1);
    refuse_verification_with(VERIFIER_ANCHORS, &prepared, &[first, second], &keys, &[anchor, anchor], short);

    // Equal buffer sizes do not imply the same role mapping or radix. Check both kinds of verifier input.
    {
        let make = |roles: [CircuitOperandRole; 3], radix| {
            let operands = roles.into_iter().enumerate().map(|(i, role)| operand(role, i, 1)).collect();
            let circuit = Circuit::<Rg>::new(
                vec![value(module.n(), radix, 1, CircuitValueKind::Public); 3],
                operands,
                vec![],
            );
            independent(&circuit, 1)
        };
        let expected = make([Input, Output, Key], base2k);
        let prepared = [&verifier.vhe_verifier_circuit_prepare(expected.circuit(0))];
        let accepts = |inputs: &CircuitChain<Rg>, shared: &CircuitChain<Rg>| {
            let instance = Instance::<BE, Rg>::alloc(inputs, 0);
            let keys = VerifierKeys::<BE, Rg>::alloc(shared);
            assert_instances(&prepared, &expected, &[&instance], &keys)
        };
        let other_radix = make([Input, Output, Key], base2k - 1);
        accepts(&expected, &expected);
        assert_refusal(OPERANDS, || accepts(&make([Output, Input, Key], base2k), &expected));
        assert_refusal(OPERANDS, || accepts(&expected, &make([Input, Output, Constant], base2k)));
        assert_refusal(OPERANDS, || accepts(&other_radix, &expected));
        assert_refusal(OPERANDS, || accepts(&expected, &other_radix));

        // The layout iterator must still check the buffers the caller can replace after allocation.
        let mut instance = Instance::<BE, Rg>::alloc(&expected, 0);
        let mut keys = VerifierKeys::<BE, Rg>::alloc(&expected);
        *instance.at_mut(1) = vec_znx_alloc_zeroed::<BE, Rg>(module.n(), 1, 2);
        assert_refusal(HELD, || assert_instances(&prepared, &expected, &[&instance], &keys));
        swap(instance.at_mut(1), keys.at_mut(0));
        assert_refusal(HELD, || assert_instances(&prepared, &expected, &[&instance], &keys));
    }

    // A commitment needs one column of one limb per layout, at that layout, and a distribution with a law at
    // their degree.
    let layouts: Vec<CircuitValueLayout> = circuit.anchor_layouts(0);
    let secret = &parties.s;
    let law = AnchorLaw::Secret(dist);
    let commit_bytes = prover.vhe_commit_tmp_bytes(module, &layouts);
    let commit_arena = prover.vhe_commit_arena_bytes(module, &layouts);
    let anchor_arena = verifier.vhe_anchor_verify_arena_bytes(&layouts);
    let refuse_views = |message: &str, distribution, columns: &[VecZnxBackendRef<'_, BE, Rg>], given: &[CircuitValueLayout]| {
        let mut source = module.source(SEED_XR);
        let mut scratch = poisoned_scratch::<BE>(commit_bytes);
        let mut arena = ProofArena::alloc(commit_arena);
        let (mut output, mut opening) = (anchor.clone(), Opening::default());
        assert_refusal(message, || {
            prover.vhe_commit(
                module,
                AnchorLaw::Secret(distribution),
                &mut output,
                &mut opening,
                columns,
                given,
                &mut source,
                &mut arena,
                &mut scratch.borrow().split_at(commit_bytes).0,
            );
        });
        assert_eq!(&output, anchor);
        assert!(source.new_private_seed().as_bytes() == module.source(SEED_XR).new_private_seed().as_bytes());
        assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    };
    let refuse_commit = |message: &str, distribution, column: Option<&Value<BE, Rg>>, given: &[CircuitValueLayout]| {
        let columns = column.map(vec_znx_backend_ref::<BE, Rg>);
        refuse_views(message, distribution, columns.as_slice(), given);
    };
    // A view whose shape reaches past its buffer: its second column.
    refuse_views(PAST, dist, &[past::<BE, Rg>(secret)], &[layouts[0], layouts[0]]);
    let refuse_anchor = |message: &str, law, given: &[CircuitValueLayout]| {
        let mut arena = ProofArena::alloc(anchor_arena);
        assert_refusal(message, || verifier.vhe_anchor_verify(law, anchor, given, &mut arena));
    };
    // A verifier names layouts a circuit value can have, under either law.
    for (layout, message) in [
        (
            CircuitValueLayout {
                base2k: 63,
                ..layouts[0]
            },
            "a circuit value's base2k is outside 1..=62",
        ),
        (CircuitValueLayout { size: 0, ..layouts[0] }, "a circuit value has no limb"),
    ] {
        for law in [law, AnchorLaw::Canonical] {
            refuse_anchor(message, law, &[layout]);
        }
    }
    let mut output = Anchor::default();
    let mut scratch = poisoned_scratch::<BE>(commit_bytes);
    short_arena(module, commit_arena, |arena, source| {
        prover.vhe_commit(
            module,
            law,
            &mut output,
            &mut Opening::default(),
            &[vec_znx_backend_ref::<BE, Rg>(secret)],
            &layouts,
            source,
            arena,
            &mut scratch.borrow().split_at(commit_bytes).0,
        );
    });
    assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    assert_eq!(output, Anchor::default());
    short_arena(module, verifier.vhe_anchor_verify_arena_bytes(&layouts), |arena, _| {
        let _ = verifier.vhe_anchor_verify(law, anchor, &layouts, arena);
    });
    short_arena(module, prover.vhe_session_arena_bytes(&circuits, &chain), |arena, source| {
        prover.vhe_session_open(&circuits, &chain, &[anchor], &[opening], source, arena);
    });
    let mut scratch = poisoned_scratch::<BE>(bytes);
    short_arena(module, arena_bytes, |arena, _| {
        let _ = verifier.vhe_verify(
            module,
            &prepared,
            &chain,
            &[first, second],
            &keys,
            &[anchor],
            &proof,
            arena,
            &mut scratch.borrow().split_at(bytes).0,
        );
    });
    assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
    const COUNT: &str = "a commitment needs one column per layout";
    const EMPTY: &str = "an anchor needs at least one column";
    const ONE_LIMB: &str = "an anchor to a secret is to columns of one limb";
    const NO_LAW: &str = "an anchor is to a distribution that has no law at the degree of its columns";
    refuse_commit(COUNT, dist, Some(secret), &[]);
    refuse_commit(COUNT, dist, Some(secret), &[layouts[0], layouts[0]]);
    refuse_commit(EMPTY, Distribution::NONE, None, &[]);
    refuse_anchor(EMPTY, AnchorLaw::Canonical, &[]);
    refuse_anchor(EMPTY, AnchorLaw::Secret(Distribution::NONE), &[]);
    let wider = CircuitValueLayout {
        size: layouts[0].size + 1,
        ..layouts[0]
    };
    refuse_commit(ONE_LIMB, dist, Some(secret), &[wider]);
    refuse_commit(
        "a commitment does not hold a column at its layout",
        dist,
        Some(&values[e]),
        &layouts,
    );
    refuse_commit(
        ONE_LIMB,
        dist,
        Some(&values[e]),
        &[CircuitValueLayout {
            size: SIZE,
            ..layouts[0]
        }],
    );
    let lawless = [
        Distribution::NONE,
        Distribution::ENCAPSULATED("test"),
        Distribution::TernaryFixed(module.n() + 1),
        Distribution::BinaryBlock(0),
        Distribution::TernaryProb(1.5),
    ];
    for other in lawless {
        refuse_commit(NO_LAW, other, Some(secret), &layouts);
        refuse_anchor(NO_LAW, AnchorLaw::Secret(other), &layouts);
    }
    refuse_anchor(ONE_LIMB, law, &[wider]);
}

/// Two implementations of one proof system commit independently to the same columns with the same randomness.
/// Their serialized anchors agree and each verifier accepts the other's anchor. A session of `Q` opened with
/// the opening transferred from `P` writes the same proof as `P` when fed the same values, and `Q` accepts it.
pub fn test_vhe_opening_transfer<P, Q, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
    to_params: &Q::Params,
) where
    P: VHETestProver<BE, Rg> + VHEOpeningTransferImpl<Q>,
    Q: VHETestProver<BE, Rg>,
    Module<BE>: VHETestModule<BE, Rg>,
{
    let parties: Encryption<P, BE, Rg> = Encryption::new(module, base2k, params);
    let Encryption { circuit, anchor, .. } = &parties;
    let (prover, verifier) = (Prover::<Q>::new(to_params), Verifier::<Q>::new(to_params));
    let layouts = circuit.anchor_layouts(0);
    let other = commit(module, &prover, parties.dist, &parties.s, &layouts).0;
    let (from_bytes, to_bytes) = (serialized(anchor), serialized(&other));
    assert!(from_bytes == to_bytes, "the two implementations write different anchors");
    let read = |bytes: &[u8]| read_back::<Anchor>(bytes);
    assert_eq!(anchor_verify(&verifier, &read(&from_bytes), parties.dist, &layouts), Ok(()));
    assert_eq!(
        anchor_verify(&parties.verifier, &read(&to_bytes), parties.dist, &layouts),
        Ok(())
    );

    let chain: CircuitChain<Rg> = independent(circuit, 1);
    let values: Assignment<BE, Rg> = parties.values(module, base2k, 2);
    let proof: Proof = parties.prove(module, &[&values]);

    let mut opening: Opening<Q> = Opening::default();
    parties.opening.transfer_into(&mut opening);

    let prover_circuit: ProverCircuitPrepared<Q, Rg> = prover.vhe_prover_circuit_prepare(circuit);
    let verifier_circuit: VerifierCircuitPrepared<Q, Rg> = verifier.vhe_verifier_circuit_prepare(circuit);
    let moved: Proof = prove(
        module,
        &prover,
        &[&prover_circuit],
        &chain,
        &[&values],
        &[anchor],
        &[&opening],
    );
    assert_eq!(moved, proof, "a transfer changes what is proven");
    let verdict: Result<()> = verify(
        module,
        &verifier,
        &[&verifier_circuit],
        &chain,
        &[&instance(module, &chain, 0, &values)],
        &VerifierKeys::alloc(&chain),
        &[anchor],
        &moved,
    );
    assert_eq!(verdict, Ok(()));
}

/// Exact signed permutations must never compare a wrapped word equal to an unrepresentable result.
pub fn test_vhe_verify_signed_permutations<P, BE, Rg: Ring>(module: &Module<BE>, params: &P::Params)
where
    BE: TestBackend<Rg>,
    P: VHETestProver<BE, Rg>,
    Module<BE>: VHETestModule<BE, Rg>,
{
    let n = module.n();
    let mut columns = vec![value(n, 34, 1, CircuitValueKind::Public); 4];
    columns[2].kind = CircuitValueKind::Internal;
    let operands = vec![
        operand(CircuitOperandRole::Input, 0, 2),
        operand(CircuitOperandRole::Output, 3, 1),
    ];
    let exact = |out, shift, rotate, factors| {
        let term = CircuitTerm {
            rotate,
            factors,
            ..term(1, shift, &[])
        };
        node(vec![term], 0, CircuitOutput::Limbs(out))
    };
    let standard = Rg::WIRE_TAG == Standard::WIRE_TAG;
    // In the invariant basis X^i + X^-i, the Galois element 2n+1 changes the sign at i=1.
    let cases: &[(i64, i64)] = if standard {
        &[(n as i64, 1), (0, -1), (i64::MIN, 1), (i64::MAX, 1), (0, i64::MAX)]
    } else {
        &[(0, 2 * n as i64 + 1), (0, i64::MAX), (0, i64::MIN + 1)]
    };
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let mono = |index, word| {
        let mut host = VecZnx::from_data(alloc_aligned(n * 8), n, 1, 1);
        host.at_mut(0, 0)[index] = word;
        upload_vec_znx::<BE, Rg>(&host)
    };
    let check = |circuit: &Circuit<Rg>, values: &Assignment<BE, Rg>| {
        let chain = independent(circuit, 1);
        let pc = prover.vhe_prover_circuit_prepare(circuit);
        let vc = verifier.vhe_verifier_circuit_prepare(circuit);
        let proof = prove(module, &prover, &[&pc], &chain, &[values], &[], &[]);
        verify(
            module,
            &verifier,
            &[&vc],
            &chain,
            &[&instance(module, &chain, 0, values)],
            &VerifierKeys::alloc(&chain),
            &[],
            &proof,
        )
    };
    if standard {
        let selector = node(vec![term(1, 0, &[(0, 1)])], 34, CircuitOutput::Value(2));
        let mut factor = CircuitFactor::new(1);
        factor.rotate_by = Some((2, 1));
        let circuit = Circuit::<Rg>::new(
            columns.clone(),
            operands.clone(),
            vec![selector, exact(3, 0, 0, vec![factor])],
        );
        // X^-1 times 7 is -7 X^(n-1). Re-prove the wrong sign as well.
        for sign in [-1, 1] {
            let values = Assignment::from(vec![mono(1, -1), mono(0, 7), mono(1, -1), mono(n - 1, sign * 7)]);
            assert_eq!(
                check(&circuit, &values),
                if sign == -1 { Ok(()) } else { Err(VHEError::Rejected) }
            );
        }
    }
    for &(rotate, galois) in cases {
        let circuit = Circuit::<Rg>::new(
            columns.clone(),
            operands.clone(),
            vec![
                exact(2, 34, 0, vec![CircuitFactor::new(0).coeff(0), CircuitFactor::new(1)]),
                exact(3, 0, rotate, vec![CircuitFactor::new(2).galois(galois)]),
            ],
        );
        let i = usize::from(galois != 1 || rotate != n as i64);
        let power = (i as i128 * i128::from(galois) + i128::from(rotate)).rem_euclid(2 * n as i128) as usize;
        let power = if standard {
            power
        } else {
            let exponent = i128::from(galois).rem_euclid(4 * n as i128) as usize;
            let j = exponent.min(4 * n - exponent);
            if j > n { n + (2 * n - j) } else { j }
        };
        for x in [-1, -(1i64 << 31)] {
            let product = x * (1i64 << 32);
            let result = if power < n { Some(product) } else { product.checked_neg() };
            let values = Assignment::from(vec![
                mono(0, x),
                mono(i, 1i64 << 32),
                mono(i, product),
                mono(power % n, result.unwrap_or(i64::MIN)),
            ]);
            assert_eq!(check(&circuit, &values), result.map(|_| ()).ok_or(VHEError::Rejected));
        }
    }
}

/// Leading, reused and trailing empty blocks advance as soon as the sole shared column is fed.
/// The opening of the anchored zero column must match its law and layout.
pub fn test_vhe_session_open_empty_blocks<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    params: &P::Params,
) where
    Module<BE>: VHETestModule<BE, Rg>,
{
    let assertion = |kind| {
        Circuit::<Rg>::new(
            vec![value(module.n(), 8, 1, kind)],
            vec![operand(CircuitOperandRole::Constant, 0, 1)],
            vec![node(vec![term(1, 0, &[(0, 1)])], 8, CircuitOutput::Zero)],
        )
    };
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let zero = vec_znx_alloc_zeroed::<BE, Rg>(module.n(), 1, 1);
    let col = vec_znx_backend_ref::<BE, _>(&zero);
    let circuits = [
        assertion(CircuitValueKind::Anchored { anchor: 0, col: 0 }),
        assertion(CircuitValueKind::Public),
        Circuit::new(vec![], vec![], vec![]),
    ];
    let layout = circuits[0].values()[0].layout;
    let commit_zero = |law, layout| commit_view(&prover, module, &[layout], &col, law);
    let (anchor, opening) = commit_zero(AnchorLaw::Canonical, layout);
    let pc = circuits.each_ref().map(|c| prover.vhe_prover_circuit_prepare(c));
    let vc = circuits.each_ref().map(|c| verifier.vhe_verifier_circuit_prepare(c));
    let chain = CircuitChain::new(
        Vec::from(circuits),
        [0, 1, 2, 0, 1, 0]
            .map(|i| CircuitChainBlock::new(i, vec![]).with_constants(if i == 2 { vec![] } else { vec![i] }))
            .to_vec(),
    );
    let pc = pc.each_ref();
    let instances = from_fn::<_, 6, _>(|i| Instance::alloc(&chain, i));
    let keys = VerifierKeys::alloc(&chain);
    let verdict = |opening: &Opening<P>| {
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&pc, &chain));
        let mut session = prover.vhe_session_open(&pc, &chain, &[&anchor], &[opening], &mut module.source(SEED_XR), &mut arena);
        assert_eq!(session.block(), 1);
        prover.vhe_session_feed(module, &mut session, 0, &col, 0);
        assert_eq!(session.block(), chain.blocks().len());
        let mut proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        verify(
            module,
            &verifier,
            &vc.each_ref(),
            &chain,
            &instances.each_ref(),
            &keys,
            &[&anchor],
            &proof,
        )
    };
    assert_eq!(verdict(&opening), Ok(()));
    for (law, other) in [
        (AnchorLaw::Secret(Distribution::ZERO), layout),
        (AnchorLaw::Canonical, CircuitValueLayout { base2k: 7, ..layout }),
    ] {
        let (_, wrong) = commit_zero(law, other);
        assert_eq!(verdict(&wrong), Err(VHEError::Rejected));
    }
}

#[cfg(test)]
mod tests {
    use super::{Digest, altered_payloads, other_digest};

    #[test]
    fn test_altered_payloads() {
        let variants = |bytes: &[u8]| altered_payloads(bytes).collect::<Vec<_>>();
        assert_eq!(variants(&[]), [vec![0]]);
        assert_eq!(variants(&[1]), [vec![], vec![1, 0]]);
        assert_eq!(variants(&[1, 2]), [vec![1], vec![], vec![1, 2, 0]]);
        assert_eq!(variants(&[1, 2, 3]), [vec![1, 2], vec![1], vec![], vec![1, 2, 3, 0]]);
    }

    #[test]
    fn test_other_digest() {
        for digest in [Digest::default(), Digest::from([0xff; 32])] {
            assert_ne!(other_digest(&digest), digest);
        }
    }
}
