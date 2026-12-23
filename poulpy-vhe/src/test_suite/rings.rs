//! Proofs of chains whose blocks are of both rings and of several degrees, joined by wires that map their columns.

use poulpy_hal::{
    api::{ScratchOwnedBorrow, VecZnxCIEmbed, VecZnxCITrace, VecZnxSwitchRing},
    layouts::{
        Backend, ConjugateInvariant, Module, Ring, Standard, VecZnxBigToBackendRef, vec_znx_alloc_zeroed, vec_znx_backend_mut,
        vec_znx_backend_ref,
    },
    oep::HalVecZnxDftImpl,
    sampling::Distribution,
    source::{PrivateSeed, PublicSeed},
    test_suite::TestBackend,
};

use super::{
    VHETestModule, VHETestProver, assert_refusal, assert_session_refusal,
    fixtures::{
        Assignment, ETA, SIZE, Value, accumulator, carry, encryption, encryption_circuit, encryption_inputs_coined,
        encryption_outputs, encryption_plaintext, encryption_secret, fill_trace, hal_scratch, node, normalize, nudge, operand,
        rounded, secret_dist, set, term, value,
    },
    poisoned_scratch,
    proof::{SEED_XR, commit, feed, verify},
};
use crate::{
    api::{
        VHEProveChain, VHEProverCircuitPrepare, VHESession, VHESessionDerive, VHESessionFeed, VHESessionReplay,
        VHEVerifierCircuitPrepare,
    },
    capture::{BlockTrace, ColumnMap},
    derived::vhe_session_derive_tmp_bytes_derived,
    error::{Result, VHEError},
    layouts::{
        Anchor, ByRing, CapturedChain, ChainBindings, Circuit, CircuitChain, CircuitChainBlock, CircuitOperandRole,
        CircuitOutput, CircuitProof, CircuitValueKind, CircuitValueLayout, CircuitWire, ColumnRoute, ColumnSource, Opening,
        Proof, ProofArena, Prover, ProverCircuitPrepared, ProverSession, RingCircuit, RingFeed, Rounding, Trace, Verifier,
    },
    oep::VHEProveChainImpl,
};

/// The values of one block, in its ring.
type Block<BE> = ByRing<Assignment<BE, Standard>, Assignment<BE, ConjugateInvariant>>;

/// The value a block reads.
const X: usize = 0;
/// The value it writes.
const Y: usize = 1;
/// Block 4 normalizes its mapped input into an unsaved internal column before squaring it.
const NORMALIZING_BLOCK: usize = 4;
const NORMALIZED: usize = 2;

const RING: &str = "a session is fed a column of another ring than its block in progress";

/// Evaluates `$body` with `$a` bound to what `$value` holds in its ring.
macro_rules! in_ring {
    ($value:expr, $a:ident => $body:expr) => {
        match $value {
            ByRing::Standard($a) => $body,
            ByRing::Invariant($a) => $body,
        }
    };
}

fn column_of<BE: Backend>(block: &Block<BE>, value: usize) -> RingFeed<'_, BE> {
    match block {
        ByRing::Standard(a) => ByRing::Standard((vec_znx_backend_ref::<BE, Standard>(&a[value]), 0)),
        ByRing::Invariant(a) => ByRing::Invariant((vec_znx_backend_ref::<BE, ConjugateInvariant>(&a[value]), 0)),
    }
}

fn reader<'a, BE: Backend>(blocks: &'a [Block<BE>]) -> impl Fn(usize, usize) -> Option<RingFeed<'a, BE>> + Copy {
    move |block, value| {
        assert_ne!(value, NORMALIZED, "replay must derive the internal column");
        Some(column_of(&blocks[block], value))
    }
}
/// `y = canon(x * x + x)` at degree `n`, optionally normalizing `x` first.
fn square<Rg: Ring>(n: usize, base2k: usize, normalize_input: bool) -> Circuit<Rg> {
    let public = value(n, base2k, SIZE, CircuitValueKind::Public);
    let mut values = vec![public; 2];
    let mut nodes = Vec::new();
    let k = SIZE * base2k;
    let input = if normalize_input {
        values.push(value(n, base2k, SIZE, CircuitValueKind::Internal));
        nodes.push(node(vec![term(1, 0, &[(X, 1)])], k, CircuitOutput::Value(NORMALIZED)));
        NORMALIZED
    } else {
        X
    };
    nodes.push(node(
        vec![term(1, 0, &[(input, 1), (input, 1)]), term(1, 0, &[(input, 1)])],
        k,
        CircuitOutput::Value(Y),
    ));
    Circuit::new(
        values,
        vec![
            operand(CircuitOperandRole::Input, X, 1),
            operand(CircuitOperandRole::Output, Y, 1),
        ],
        nodes,
    )
}

/// Seven squares of both rings at degrees `n` and `n / 2`. Every map joins two of them, and the mapped input of the
/// second is itself the source of a mapped and of an identity wire.
fn chain(n: usize, base2k: usize) -> CircuitChain {
    let circuits: Vec<RingCircuit> = vec![
        square::<Standard>(n, base2k, false).into(),
        square::<ConjugateInvariant>(n / 2, base2k, false).into(),
        square::<Standard>(n / 2, base2k, false).into(),
        square::<ConjugateInvariant>(n, base2k, true).into(),
    ];
    let wired = |circuit: usize, block: usize, from: usize, map: ColumnMap| {
        CircuitChainBlock::new(circuit, vec![]).mapped(CircuitWire { block, from, to: X }, map)
    };
    CircuitChain::new(
        circuits,
        vec![
            CircuitChainBlock::new(0, vec![]),
            wired(1, 0, Y, ColumnMap::RelativeTrace),
            wired(0, 1, Y, ColumnMap::EmbedCI),
            wired(2, 2, Y, ColumnMap::SwitchDegree),
            wired(3, 1, Y, ColumnMap::SwitchDegree),
            wired(0, 1, X, ColumnMap::EmbedCI),
            wired(1, 1, X, ColumnMap::Identity),
        ],
    )
}

/// The image of value `from` of `block` under `map` at the layout `to`, as the arithmetic backend computes it.
fn image<BE>(module: &Module<BE>, block: &Block<BE>, from: usize, map: ColumnMap, to: CircuitValueLayout) -> RingValue<BE>
where
    BE: TestBackend<Standard> + TestBackend<ConjugateInvariant>,
    Module<BE>: VecZnxSwitchRing<BE, Standard> + VecZnxSwitchRing<BE, ConjugateInvariant> + VecZnxCIEmbed<BE> + VecZnxCITrace<BE>,
{
    macro_rules! apply {
        ($method:ident, $a:expr, $to:ident) => {{
            let mut res = vec_znx_alloc_zeroed::<BE, _>(to.n, 1, to.size);
            module.$method(
                &mut vec_znx_backend_mut::<BE, _>(&mut res),
                0,
                &vec_znx_backend_ref::<BE, _>(&$a[from]),
                0,
            );
            ByRing::$to(res)
        }};
    }
    match (map, block) {
        // A switch between equal degrees copies.
        (ColumnMap::Identity | ColumnMap::SwitchDegree, ByRing::Standard(a)) => apply!(vec_znx_switch_ring, a, Standard),
        (ColumnMap::Identity | ColumnMap::SwitchDegree, ByRing::Invariant(a)) => apply!(vec_znx_switch_ring, a, Invariant),
        (ColumnMap::EmbedCI, ByRing::Invariant(a)) => apply!(vec_znx_ci_embed, a, Standard),
        (ColumnMap::RelativeTrace, ByRing::Standard(a)) => apply!(vec_znx_ci_trace, a, Invariant),
        _ => unreachable!("a chain checks the rings of its maps"),
    }
}

type RingValue<BE> = ByRing<Value<BE, Standard>, Value<BE, ConjugateInvariant>>;

/// The values of [`chain`] on an input of small digits. The block `moved` reads its input off by one unit: its node holds
/// and its wire does not.
fn run<BE>(module: &Module<BE>, chain: &CircuitChain, moved: Option<usize>) -> Vec<Block<BE>>
where
    BE: TestBackend<Standard> + TestBackend<ConjugateInvariant>,
    Module<BE>: VHETestModule<BE, Standard> + VHETestModule<BE, ConjugateInvariant> + VecZnxCIEmbed<BE> + VecZnxCITrace<BE>,
{
    fn squared<BE: TestBackend<Rg>, Rg: Ring>(
        module: &Module<BE>,
        circuit: &Circuit<Rg>,
        mut x: Value<BE, Rg>,
        moved: bool,
    ) -> Assignment<BE, Rg>
    where
        Module<BE>: VHETestModule<BE, Rg>,
    {
        if moved {
            nudge::<BE, Rg>(&mut x, SIZE - 1, 1);
        }
        let CircuitValueLayout { n, base2k, size } = circuit.values()[X].layout;
        let mut values = vec![x, vec_znx_alloc_zeroed::<BE, Rg>(n, 1, size)];
        if circuit.values().get(NORMALIZED).is_some() {
            values.push(normalize::<BE, Rg>(
                module,
                base2k,
                size * base2k,
                size,
                &values[X],
                base2k,
                &mut hal_scratch::<BE, Rg>(module).borrow(),
            ));
        }
        let product = circuit.product_slots().next().unwrap();
        values[Y] = rounded(module, circuit, product.node, &values);
        values.into()
    }
    let mut blocks: Vec<Block<BE>> = Vec::new();
    for (position, block) in chain.blocks().iter().enumerate() {
        let circuit = chain.circuit(position);
        let layout = circuit.values()[X].layout;
        let x = match block.incoming().next() {
            Some((wire, map)) => image(module, &blocks[wire.block], wire.from, map, layout),
            None => {
                let mut x = vec_znx_alloc_zeroed::<BE, Standard>(layout.n, 1, SIZE);
                (0..SIZE).for_each(|limb| set::<BE, Standard>(&mut x, limb, 3 + limb as i64));
                ByRing::Standard(x)
            }
        };
        let moved = moved == Some(position);
        blocks.push(match (circuit, x) {
            (ByRing::Standard(circuit), ByRing::Standard(x)) => ByRing::Standard(squared(module, circuit, x, moved)),
            (ByRing::Invariant(circuit), ByRing::Invariant(x)) => ByRing::Invariant(squared(module, circuit, x, moved)),
            _ => unreachable!("a chain checks the rings of its maps"),
        });
    }
    blocks
}

/// The public values of `chain`, copied from `blocks`.
fn public<'a, BE>(module: &Module<BE>, chain: &'a CircuitChain, blocks: &[Block<BE>]) -> ChainBindings<'a, BE>
where
    BE: TestBackend<Standard> + TestBackend<ConjugateInvariant>,
{
    let mut res = ChainBindings::alloc(chain);
    for (block, values) in blocks.iter().enumerate() {
        for (index, value) in chain.circuit(block).values().iter().enumerate() {
            if res.get(block, index).is_some() {
                let written = in_ring!(column_of(values, index), feed => {
                    res.write(module, block, index, value.layout.base2k, &feed.0, feed.1)
                });
                assert_eq!(written, Ok(()));
            }
        }
    }
    res
}

/// Both sides of a proof of one chain, without anchors.
struct Parties<'a, P: VHETestProver<BE, Standard>, BE: Backend> {
    module: &'a Module<BE>,
    prover: Prover<P>,
    verifier: Verifier<P>,
}

impl<P, BE> Parties<'_, P, BE>
where
    P: VHETestProver<BE, Standard> + VHETestProver<BE, ConjugateInvariant>,
    BE: TestBackend<Standard> + TestBackend<ConjugateInvariant>,
    Module<BE>: VHETestModule<BE, Standard> + VHETestModule<BE, ConjugateInvariant>,
{
    fn prepare(&self, chain: &CircuitChain) -> Vec<ProverCircuitPrepared<P>> {
        chain
            .circuits()
            .iter()
            .map(|circuit| self.prover.vhe_prover_circuit_prepare(circuit))
            .collect()
    }

    /// The proof `fill` completes the session of.
    fn prove(&self, chain: &CircuitChain, fill: impl FnOnce(&mut ProverSession<'_, P>)) -> Proof {
        let prepared = self.prepare(chain);
        let circuits: Vec<_> = prepared.iter().collect();
        let mut arena = ProofArena::alloc(self.prover.vhe_session_arena_bytes(&circuits, chain));
        let mut source = self.module.source(SEED_XR);
        let mut session = self
            .prover
            .vhe_session_open(&circuits, chain, &[], &[], &mut source, &mut arena);
        fill(&mut session);
        let mut proof = Proof::default();
        self.prover.vhe_session_finish(&mut proof, session);
        proof
    }

    fn feed(&self, session: &mut ProverSession<'_, P>, values: &Block<BE>) {
        in_ring!(values, values => feed(self.module, &self.prover, session, values))
    }

    fn verify(&self, bindings: &ChainBindings<'_, BE>, anchors: &[&Anchor], proof: &Proof) -> Result<()> {
        let prepared: Vec<_> = bindings
            .chain()
            .circuits()
            .iter()
            .map(|circuit| self.verifier.vhe_verifier_circuit_prepare(circuit))
            .collect();
        let circuits: Vec<_> = prepared.iter().collect();
        verify::<P, BE, Standard>(self.module, &self.verifier, &circuits, bindings, anchors, proof)
    }
}

/// Parity for backends that opt into whole-chain proving. The same run, borrowed or consumed, gives the
/// proof produced by incremental feeds, using the exact workspace sizes of the selected implementation.
pub fn test_vhe_prove_chain<P, BE>(module: &Module<BE>, base2k: usize, params: &P::Params)
where
    P: VHETestProver<BE, Standard> + VHETestProver<BE, ConjugateInvariant> + VHEProveChainImpl<BE>,
    BE: TestBackend<Standard>
        + TestBackend<ConjugateInvariant>
        + HalVecZnxDftImpl<Standard>
        + HalVecZnxDftImpl<ConjugateInvariant>,
    Module<BE>: VHETestModule<BE, Standard> + VHETestModule<BE, ConjugateInvariant> + VecZnxCIEmbed<BE> + VecZnxCITrace<BE>,
{
    let parties = Parties::<P, BE> {
        module,
        prover: Prover::new(params),
        verifier: Verifier::new(params),
    };
    let chain = chain(module.n(), base2k);
    // Both columns of block 1 fan out. Its mapped input remains a source in its own right.
    let wire = |block, from, map| ColumnSource::Wire {
        wire: CircuitWire { block, from, to: X },
        map,
    };
    assert!(chain.column_routes(1).eq([
        ColumnRoute {
            value: X,
            source: wire(0, Y, ColumnMap::RelativeTrace),
            last_taken: Some(6),
        },
        ColumnRoute {
            value: Y,
            source: ColumnSource::Witness,
            last_taken: Some(4),
        },
    ]));
    for (block, from, map) in [
        (2, Y, ColumnMap::EmbedCI),
        (4, Y, ColumnMap::SwitchDegree),
        (5, X, ColumnMap::EmbedCI),
        (6, X, ColumnMap::Identity),
    ] {
        assert_eq!(chain.column_routes(block).next().unwrap().source, wire(1, from, map));
    }
    let blocks = run(module, &chain, None);
    let proof = parties.prove(&chain, |session| {
        for values in &blocks {
            parties.feed(session, values);
        }
    });
    let traces = mapped_traces::<P, BE>(module, &chain, &blocks);
    let read = reader(&blocks);
    // Both ways of supplying the traces use the workspace of the selected whole-chain implementation.
    let prover = &parties.prover;
    let prepared = parties.prepare(&chain);
    let circuits: Vec<_> = prepared.iter().collect();
    let check = |capture: CapturedChain<'_, BE>, short: bool| {
        let bytes = prover.vhe_prove_chain_tmp_bytes(module, &circuits, &capture);
        if short && bytes == 0 {
            return;
        }
        let mut arena = ProofArena::alloc(prover.vhe_prove_chain_arena_bytes(module, &circuits, &capture));
        let mut scratch = poisoned_scratch::<BE>(bytes);
        let mut source = module.source(SEED_XR);
        let prove = || {
            let mut work = scratch.borrow().split_at(bytes - usize::from(short)).0;
            prover.vhe_prove_chain(module, &circuits, capture, &[], &[], &mut source, &mut arena, &mut work)
        };
        if short {
            assert_refusal("scratch.available() < vhe_prove_chain_tmp_bytes", prove);
            assert!(source.new_private_seed().as_bytes() == module.source(SEED_XR).new_private_seed().as_bytes());
            assert!(BE::to_host_bytes(&scratch.data).iter().all(|&b| b == 0xA5));
        } else {
            assert!(
                prove().unwrap() == proof,
                "a captured chain does not give the proof of its values"
            );
        }
    };
    check(CapturedChain::new(&chain, &traces, &read), true);
    check(CapturedChain::new(&chain, &traces, &read), false);
    let checkpoints = chain.checkpoints(&traces);
    check(
        CapturedChain::from_owned(&chain, traces, &checkpoints, &reader(&blocks)),
        false,
    );
}

fn mapped_traces<P, BE>(module: &Module<BE>, chain: &CircuitChain, blocks: &[Block<BE>]) -> Vec<BlockTrace<BE>>
where
    P: crate::ProverBackend,
    BE: TestBackend<Standard>
        + TestBackend<ConjugateInvariant>
        + HalVecZnxDftImpl<Standard>
        + HalVecZnxDftImpl<ConjugateInvariant>,
    Module<BE>: VHETestModule<BE, Standard> + VHETestModule<BE, ConjugateInvariant>,
{
    (0..blocks.len())
        .map(|block| {
            let kept = P::ROUNDING;
            match (chain.circuit(block), &blocks[block]) {
                (ByRing::Standard(circuit), ByRing::Standard(values)) => {
                    let mut trace = Trace::alloc_for_block(module, chain, block, kept, None);
                    fill_trace(module, circuit, values, &mut trace);
                    ByRing::Standard(trace)
                }
                (ByRing::Invariant(circuit), ByRing::Invariant(values)) => {
                    let mut trace = Trace::alloc_for_block(module, chain, block, kept, None);
                    fill_trace(module, circuit, values, &mut trace);
                    ByRing::Invariant(trace)
                }
                _ => unreachable!("the values of a block are of its ring"),
            }
        })
        .collect()
}

/// A chain of both rings and of two degrees, every map on one of its wires. A session waits for no mapped value, the
/// verifier holds none, and the proof is accepted. Manual feeds, replay and resumed replay give the same proof.
///
/// A block that reads anything else than the image of its source is refused, as is another public value. A session takes
/// columns and traces of the ring of its block in progress alone.
pub fn test_vhe_verify_mapped_wires<P, BE>(module: &Module<BE>, base2k: usize, params: &P::Params)
where
    P: VHETestProver<BE, Standard> + VHETestProver<BE, ConjugateInvariant>,
    BE: TestBackend<Standard>
        + TestBackend<ConjugateInvariant>
        + HalVecZnxDftImpl<Standard>
        + HalVecZnxDftImpl<ConjugateInvariant>,
    Module<BE>: VHETestModule<BE, Standard> + VHETestModule<BE, ConjugateInvariant> + VecZnxCIEmbed<BE> + VecZnxCITrace<BE>,
{
    let parties = Parties::<P, BE> {
        module,
        prover: Prover::new(params),
        verifier: Verifier::new(params),
    };
    let chain = chain(module.n(), base2k);
    let blocks = run(module, &chain, None);
    let by_hand = |blocks: &[Block<BE>]| {
        parties.prove(&chain, |session| {
            for (position, values) in blocks.iter().enumerate() {
                let own = match position {
                    0 => vec![X, Y],
                    NORMALIZING_BLOCK => vec![Y, NORMALIZED],
                    _ => vec![Y],
                };
                assert_eq!((session.block(), session.pending()), (position, own));
                parties.feed(session, values);
            }
        })
    };
    let proof = by_hand(&blocks);
    let held = public(module, &chain, &blocks);
    let holds = |block: usize| [X, Y].map(|value| held.get(block, value).is_some());
    assert_eq!((0..3).map(holds).collect::<Vec<_>>(), [[true, false], [false; 2], [false; 2]]);
    assert!((3..chain.blocks().len()).all(|block| holds(block) == [false, true]));
    assert!(held.get(NORMALIZING_BLOCK, NORMALIZED).is_none());
    assert_eq!(parties.verify(&held, &[], &proof), Ok(()));

    // The traces of the blocks and the values between them give the proof again, on exactly the queried scratch.
    let traces = mapped_traces::<P, BE>(module, &chain, &blocks);
    // Only the later invariant block needs scratch under the default derivation, in every rounding mode.
    // A prover overriding derivation may use its own storage instead.
    let ByRing::Invariant(trace) = &traces[NORMALIZING_BLOCK] else {
        unreachable!()
    };
    let circuit = chain.circuit(NORMALIZING_BLOCK).typed::<ConjugateInvariant>().unwrap();
    assert!(vhe_session_derive_tmp_bytes_derived(module, circuit, trace, P::ROUNDING) > 0);
    let read = reader(&blocks);
    let bytes = parties.prover.vhe_session_replay_tmp_bytes(module, &chain, &traces);
    assert!(bytes >= parties.prover.vhe_session_derive_tmp_bytes(module, circuit, trace));
    let mut scratch = poisoned_scratch::<BE>(bytes);
    let replayed = parties.prove(&chain, |session| {
        if bytes != 0 {
            assert_session_refusal(session, "scratch.available() < vhe_session_replay_tmp_bytes", |session| {
                let mut short = scratch.borrow().split_at(bytes - 1).0;
                parties.prover.vhe_session_replay(module, session, &traces, &read, &mut short);
            });
            assert!(BE::to_host_bytes(&scratch.data).iter().all(|&byte| byte == 0xA5));
        }
        assert_session_refusal(session, "wrong checkpoint block count", |session| {
            let mut scratch = scratch.borrow();
            parties
                .prover
                .vhe_session_replay(module, session, &traces[1..], &read, &mut scratch);
        });
        let mut exact = scratch.borrow().split_at(bytes).0;
        parties.prover.vhe_session_replay(module, session, &traces, &read, &mut exact);
        session.assert_complete();
    });
    assert!(replayed == proof, "a replay does not give the proof of its values");
    // Resume inside the mapped block. Its output has already been fed and is no longer available to the reader.
    let remaining = |block, value| {
        assert_ne!((block, value), (NORMALIZING_BLOCK, Y));
        read(block, value)
    };
    let resumed = parties.prove(&chain, |session| {
        for block in &blocks[..NORMALIZING_BLOCK] {
            parties.feed(session, block);
        }
        let (output, col) = column_of(&blocks[NORMALIZING_BLOCK], Y)
            .typed::<ConjugateInvariant>()
            .unwrap();
        parties.prover.vhe_session_feed(module, session, Y, &output, col);
        assert_eq!((session.block(), session.pending()), (NORMALIZING_BLOCK, vec![NORMALIZED]));
        let mut exact = scratch.borrow().split_at(bytes).0;
        parties
            .prover
            .vhe_session_replay(module, session, &traces, &remaining, &mut exact);
        session.assert_complete();
    });
    assert!(resumed == proof, "a resumed replay does not give the proof of its values");

    // Each node of a moved block holds on what the block reads, which is not the image of its source.
    for moved in 1..blocks.len() {
        let forged = run(module, &chain, Some(moved));
        let proof = by_hand(&forged);
        let verdict = parties.verify(&public(module, &chain, &forged), &[], &proof);
        assert_eq!(
            verdict,
            Err(VHEError::Rejected),
            "block {moved} reads another value than its wire brings"
        );
    }
    // The verifier holds another output.
    for block in 3..blocks.len() {
        let mut other = run(module, &chain, None);
        match &mut other[block] {
            ByRing::Standard(values) => nudge::<BE, Standard>(&mut values[Y], SIZE - 1, 1),
            ByRing::Invariant(values) => nudge::<BE, ConjugateInvariant>(&mut values[Y], SIZE - 1, 1),
        }
        let verdict = parties.verify(&public(module, &chain, &other), &[], &proof);
        assert_eq!(verdict, Err(VHEError::Rejected), "the output of block {block} is not bound");
    }

    // The first block is of the standard ring. The same column under the name of the other ring is refused, whatever
    // the feed, and so is a trace of that ring.
    let refused = parties.prove(&chain, |session| {
        let prover = &parties.prover;
        let first = square::<ConjugateInvariant>(module.n(), base2k, false);
        let zero = || vec_znx_alloc_zeroed::<BE, ConjugateInvariant>(module.n(), 1, SIZE);
        let values: Assignment<BE, ConjugateInvariant> = vec![zero(), zero()].into();
        assert_session_refusal(session, RING, |session| {
            let zero = vec_znx_backend_ref::<BE, ConjugateInvariant>(&values[X]);
            prover.vhe_session_feed(module, session, X, &zero, 0);
        });
        match P::ROUNDING {
            Rounding::Values => {}
            Rounding::Sum => {
                let sum = accumulator(module, &first, 0, &values);
                assert_session_refusal(session, RING, |session| {
                    prover.vhe_session_feed_accumulator(module, session, 0, &sum.to_backend_ref(), 0);
                });
                assert_session_refusal(session, RING, |session| {
                    prover.vhe_session_feed_accumulator_at(module, session, 0, &sum.to_backend_ref(), 0, 0);
                });
            }
            Rounding::Carry => {
                let alone = CircuitChain::new(vec![first.clone()], vec![CircuitChainBlock::new(0, vec![])]);
                let (quotient, remainder) = carry(module, &alone, 0, 0, &values);
                let remainder = remainder.as_ref().map(vec_znx_backend_ref::<BE, ConjugateInvariant>);
                assert_session_refusal(session, RING, |session| {
                    let quotient = vec_znx_backend_ref::<BE, ConjugateInvariant>(&quotient);
                    prover.vhe_session_feed_carry(module, session, 0, &quotient, 0, remainder.as_ref().map(|r| (r, 0)));
                });
            }
        }
        let trace = Trace::<BE, ConjugateInvariant>::alloc(module, &first, P::ROUNDING);
        let bytes = prover.vhe_session_derive_tmp_bytes(module, &first, &trace);
        assert_session_refusal(session, "trace belongs to another ring", |session| {
            prover.vhe_session_derive(
                module,
                session,
                &trace,
                &|_| None,
                &mut poisoned_scratch::<BE>(bytes).borrow(),
            );
        });
        for values in &blocks {
            parties.feed(session, values);
        }
    });
    assert!(refused == proof, "a refused feed changes the proof");
}

/// A wire states its image over the integers. A block writes its limbs scaled past half a word, without a carry, and a map
/// that adds or negates them leaves the word: the next block holds on the integer image, which no word holds, and the
/// proof is refused. The same chain on an image within the word is proven.
pub fn test_vhe_verify_mapped_wire_overflow<P, BE>(module: &Module<BE>, base2k: usize, params: &P::Params)
where
    P: VHETestProver<BE, Standard> + VHETestProver<BE, ConjugateInvariant>,
    BE: TestBackend<Standard> + TestBackend<ConjugateInvariant>,
    Module<BE>: VHETestModule<BE, Standard> + VHETestModule<BE, ConjugateInvariant> + VecZnxCIEmbed<BE> + VecZnxCITrace<BE>,
{
    /// A block that writes `scale * x` in one limb, with no carry, or reads its input at the precision of a limb.
    fn circuit<Rg: Ring>(n: usize, base2k: usize, scale: Option<i64>) -> RingCircuit {
        let public = value(n, base2k, 1, CircuitValueKind::Public);
        let node = match scale {
            Some(scale) => node(vec![term(scale, 0, &[(X, 1)])], 0, CircuitOutput::Limbs(Y)),
            None => node(vec![term(1, 0, &[(X, 1)])], base2k, CircuitOutput::Value(Y)),
        };
        let operands = vec![
            operand(CircuitOperandRole::Input, X, 1),
            operand(CircuitOperandRole::Output, Y, 1),
        ];
        Circuit::<Rg>::new(vec![public; 2], operands, vec![node]).into()
    }
    /// The column of one limb holding `words`.
    fn column<BE: TestBackend<Rg>, Rg: Ring>(n: usize, words: &[(usize, i64)]) -> Value<BE, Rg> {
        use poulpy_hal::{
            layouts::ZnxViewMut,
            test_suite::{download_vec_znx, upload_vec_znx},
        };
        let mut host = download_vec_znx::<BE, Rg>(&vec_znx_alloc_zeroed::<BE, Rg>(n, 1, 1));
        words.iter().for_each(|&(i, word)| host.at_mut(0, 0)[i] = word);
        upload_vec_znx::<BE, Rg>(&host)
    }
    let parties = Parties::<P, BE> {
        module,
        prover: Prover::new(params),
        verifier: Verifier::new(params),
    };
    let (n, half) = (module.n(), module.n() / 2);
    let chain = |source: RingCircuit, reader: RingCircuit, map: ColumnMap| {
        let wire = CircuitWire {
            block: 0,
            from: Y,
            to: X,
        };
        let blocks = vec![
            CircuitChainBlock::new(0, vec![]),
            CircuitChainBlock::new(1, vec![]).mapped(wire, map),
        ];
        CircuitChain::new(vec![source, reader], blocks)
    };
    let verdict = |chain: &CircuitChain, blocks: &[Block<BE>]| {
        let proof = parties.prove(chain, |session| {
            blocks.iter().for_each(|values| parties.feed(session, values))
        });
        parties.verify(&public(module, chain, blocks), &[], &proof)
    };

    // The trace doubles coefficient 0: 2^62 + 2 is a word, and 2^63 + 2 is not. Both round to 2.
    for (scale, expected) in [((1 << 61) + 1, Ok(())), ((1 << 62) + 1, Err(VHEError::Rejected))] {
        let chain = chain(
            circuit::<Standard>(n, base2k, Some(scale)),
            circuit::<ConjugateInvariant>(half, base2k, None),
            ColumnMap::RelativeTrace,
        );
        let source = vec![column::<BE, Standard>(n, &[(0, 1)]), column::<BE, Standard>(n, &[(0, scale)])];
        let reader = [0, 2].map(|word| column::<BE, ConjugateInvariant>(half, &[(0, word)]));
        let blocks = [ByRing::Standard(source.into()), ByRing::Invariant(Vec::from(reader).into())];
        assert_eq!(verdict(&chain, &blocks), expected, "a doubled coefficient");
    }

    // The embedding negates coefficient 1: that of -2^61 - 1 is a word, and that of -2^63 is not. The latter rounds to 0.
    for (x, scale, rounded, expected) in [(-1, (1 << 61) + 1, 1, Ok(())), (-2, 1 << 62, 0, Err(VHEError::Rejected))] {
        let chain = chain(
            circuit::<ConjugateInvariant>(half, base2k, Some(scale)),
            circuit::<Standard>(n, base2k, None),
            ColumnMap::EmbedCI,
        );
        let source = [x, x * scale].map(|word| column::<BE, ConjugateInvariant>(half, &[(1, word)]));
        let image = column::<BE, Standard>(n, &[(1, -rounded), (n - 1, rounded)]);
        let canonical = normalize::<BE, Standard>(
            module,
            base2k,
            base2k,
            1,
            &image,
            base2k,
            &mut hal_scratch::<BE, Standard>(module).borrow(),
        );
        let reader = vec![column::<BE, Standard>(n, &[]), canonical];
        let blocks = [ByRing::Invariant(Vec::from(source).into()), ByRing::Standard(reader.into())];
        assert_eq!(verdict(&chain, &blocks), expected, "a negated coefficient");
    }
}

/// An encryption with coins in each ring, in one chain, each under a secret of its ring: the session states the coins of
/// each, and the proof holds the two tags in the order of the blocks. Exchanged tags, another sequence number, a mask of
/// either block that is not the draw of its tag and a noise fed under the name of the other ring are refused.
pub fn test_vhe_session_coins_both_rings<P, BE>(module: &Module<BE>, base2k: usize, params: &P::Params)
where
    P: VHETestProver<BE, Standard> + VHETestProver<BE, ConjugateInvariant>,
    BE: TestBackend<Standard> + TestBackend<ConjugateInvariant>,
    Module<BE>: VHETestModule<BE, Standard> + VHETestModule<BE, ConjugateInvariant>,
{
    /// The circuit, the secret, its anchor and its opening, in the ring `Rg`.
    #[allow(clippy::type_complexity)]
    fn party<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
        module: &Module<BE>,
        prover: &Prover<P>,
        dist: Distribution,
        base2k: usize,
        seed: u8,
    ) -> (Circuit<Rg>, Value<BE, Rg>, Anchor, Opening<P>)
    where
        Module<BE>: VHETestModule<BE, Rg>,
    {
        let circuit = encryption_circuit::<Rg>(module.prng(), module.n(), base2k, ETA);
        let s = encryption_secret::<BE, Rg>(module, [seed; 32]);
        let (anchor, opening) = commit(module, prover, dist, &s, &circuit.anchor_layouts(0));
        (circuit, s, anchor, opening)
    }
    /// Feeds the block in progress an encryption under `s` with the coins `session` states, and returns it.
    fn encrypt<P: VHETestProver<BE, Rg>, BE: TestBackend<Rg>, Rg: Ring>(
        module: &Module<BE>,
        prover: &Prover<P>,
        session: &mut ProverSession<'_, P>,
        base2k: usize,
        s: &Value<BE, Rg>,
    ) -> Assignment<BE, Rg>
    where
        Module<BE>: VHETestModule<BE, Rg>,
    {
        let pt = encryption_plaintext::<BE, Rg>(module, base2k, &PrivateSeed::from([7; 32]));
        prover.vhe_session_feed(module, session, encryption::PT, &vec_znx_backend_ref::<BE, Rg>(&pt), 0);
        let (mut tag, mut seed) = (PublicSeed::from([0; 32]), PrivateSeed::from([0; 32]));
        prover.vhe_session_coins(&mut tag, &mut seed, session);
        let mut values = encryption_inputs_coined(module, base2k, s, pt, &tag, &seed);
        encryption_outputs(module, base2k, &mut values);
        feed(module, prover, session, &values);
        values
    }
    let parties = Parties::<P, BE> {
        module,
        prover: Prover::new(params),
        verifier: Verifier::new(params),
    };
    let prover = &parties.prover;
    let dist = secret_dist(module.n());
    let (standard, s0, anchor0, opening0) = party::<P, BE, Standard>(module, prover, dist, base2k, 1);
    let (invariant, s1, anchor1, opening1) = party::<P, BE, ConjugateInvariant>(module, prover, dist, base2k, 2);
    let anchors = [&anchor0, &anchor1];
    let chain = |sequences: [u64; 2]| {
        let block = |i: usize| {
            CircuitChainBlock::new(i, vec![])
                .with_secrets(vec![i])
                .with_coins(i, sequences[i])
        };
        let circuits: Vec<RingCircuit> = vec![(&standard).into(), (&invariant).into()];
        CircuitChain::new(circuits, vec![block(0), block(1)])
    };

    let statement = chain([5, 6]);
    let prepared = parties.prepare(&statement);
    let circuits: Vec<_> = prepared.iter().collect();
    let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &statement));
    let mut source = module.source(SEED_XR);
    let openings = [&opening0, &opening1];
    let mut session = prover.vhe_session_open(&circuits, &statement, &anchors, &openings, &mut source, &mut arena);
    assert_session_refusal(&mut session, RING, |session| {
        let zero = vec_znx_alloc_zeroed::<BE, ConjugateInvariant>(module.n(), 1, SIZE);
        let zero = vec_znx_backend_ref::<BE, ConjugateInvariant>(&zero);
        prover.vhe_session_feed_sampled(module, session, encryption::E, &zero, 0, &PrivateSeed::from([0; 32]));
    });
    let first = encrypt::<P, BE, Standard>(module, prover, &mut session, base2k, &s0);
    let second = encrypt::<P, BE, ConjugateInvariant>(module, prover, &mut session, base2k, &s1);
    let mut proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);

    let mut blocks: [Block<BE>; 2] = [ByRing::Standard(first), ByRing::Invariant(second)];
    let verdict = |blocks: &[Block<BE>], sequences: [u64; 2], proof: &Proof| {
        parties.verify(&public(module, &chain(sequences), blocks), &anchors, proof)
    };
    assert_eq!(proof.tags().len(), 2);
    assert_ne!(proof.tags()[0], proof.tags()[1]);
    assert_eq!(verdict(&blocks, [5, 6], &proof), Ok(()));
    assert_eq!(verdict(&blocks, [5, 7], &proof), Err(VHEError::Circuit));
    let inner = proof.proof();
    let exchanged = Proof::Encryption(CircuitProof::new(
        P::WIRE_TAG,
        *inner.circuit(),
        inner.claims().to_vec(),
        vec![inner.tags()[1], inner.tags()[0]],
        inner.payload().to_vec(),
    ));
    assert_eq!(verdict(&blocks, [5, 6], &exchanged), Err(VHEError::Rejected));
    let nudged = |block: &mut Block<BE>, delta: i64| match block {
        ByRing::Standard(values) => nudge::<BE, Standard>(&mut values[encryption::A], 0, delta),
        ByRing::Invariant(values) => nudge::<BE, ConjugateInvariant>(&mut values[encryption::A], 0, delta),
    };
    for block in [0, 1] {
        nudged(&mut blocks[block], 1);
        assert_eq!(
            verdict(&blocks, [5, 6], &proof),
            Err(VHEError::Rejected),
            "a mask of block {block}"
        );
        nudged(&mut blocks[block], -1);
    }
    assert_eq!(verdict(&blocks, [5, 6], &proof), Ok(()));
    assert_refusal(
        "the blocks of a circuit chain differ on a key, a constant or a secret they share",
        || {
            let block = |i: usize| CircuitChainBlock::new(i, vec![]).with_secrets(vec![0]).with_coins(0, 1);
            let circuits: Vec<RingCircuit> = vec![(&standard).into(), (&invariant).into()];
            CircuitChain::new(circuits, vec![block(0), block(1)])
        },
    );
}
