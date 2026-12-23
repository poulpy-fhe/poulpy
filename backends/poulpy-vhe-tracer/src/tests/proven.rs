//! The circuits the tracer renders, proven on what a backend that computes wrote: the computation runs on the
//! capturing backend of `NTT4x30Portable` under the tap of `poulpy-vhe`, which fills a trace on the schedule of the
//! tracer, and a session derives from it what its proof system asks for. The transparent proof system evaluates the
//! circuit on those values, so a proof it accepts is a circuit the computation satisfies, its accumulators
//! included, and its carries, on the limbs the circuit gives them.

use std::{
    cell::RefCell,
    panic::{AssertUnwindSafe, catch_unwind},
};

use poulpy_core::{
    GLWEAutomorphismKeyEncryptSk, GLWEEncryptSk, GLWEKeyswitch, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk,
    GetDistribution,
    api::{GGLWEPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    capture::{Captured, CapturedSecret, captured_key},
    layouts::{
        GGLWE, GGLWEAlloc, GGLWEInfos, GGLWELayout, GGLWEToBackendRef, GLWE, GLWEAlloc, GLWEAutomorphismKey,
        GLWEAutomorphismKeyAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecret,
        GLWESecretAlloc, GLWESecretLayout, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWETensorKey, GLWETensorKeyAlloc,
        prepared::{GGLWEPrepared, GGLWEPreparedBackendRef, GLWESecretPrepared, GLWESecretPreparedToBackendRef},
    },
    vhe::{GGLWEBind, GGLWECommit, GGLWECommitSize, GGLWESessionFeed, GLWEBind, GLWESessionFeed},
};
use poulpy_cpu_portable::{NTT4x30Portable, Poseidon2};
use poulpy_hal::{
    AlignedBuf,
    api::{
        CnvPVecAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow, SvpPPolAlloc, VecZnxAddNoise, VecZnxBigAlloc, VecZnxCopy,
        VecZnxDftAlloc, VecZnxFillUniformSource, VecZnxNormalizeAssign, VecZnxNormalizeTmpBytes,
    },
    layouts::{
        Backend, CnvPVecLToBackendMut, CnvPVecLToBackendRef, CnvPVecRToBackendMut, CnvPVecRToBackendRef, ConjugateInvariant,
        EncodedRole, MatZnx, MatZnxBackendRef, MatZnxToBackendRef, Module, PrepareHint, ScalarZnxAsVecZnxBackendRef,
        ScratchOwned, Standard, SvpPPolToBackendMut, SvpPPolToBackendRef, VecZnx, VecZnxAsScalarBackendRef, VecZnxBackendRef,
        VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDftToBackendMut, VecZnxDftToBackendRef, ZnxView,
        ZnxViewMut, mat_znx_at_backend_ref_from_ref, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    oep::{HalCnvImpl, HalModuleImpl, HalSvpImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl, HalVecZnxMonomialImpl},
    sampling::{Distribution, Noise},
    source::{PrivateSeed, PublicSeed, Source},
};
use poulpy_vhe::{
    ByRing, CapturedChain, ChainBindings, RingFeed,
    api::{
        VHEAnchorVerify, VHECommit, VHECommitSize, VHEProveChain, VHEProverCircuitPrepare, VHESession, VHESessionDerive,
        VHESessionFeed, VHESessionReplay, VHEVerifierCircuitPrepare, VHEVerify,
    },
    capture::{BlockTrace, Capturing, ColumnEvent, ReplayPlan},
    error::VHEError,
    layouts::{
        Anchor, AnchorLaw, Circuit, CircuitChain, CircuitChainBlock, CircuitOperandRole, CircuitValue, CircuitValueKind,
        CircuitValueLayout, CircuitWire, Opening, Proof, ProofArena, Prover, Rounding, Trace, Verifier,
    },
    test_suite::{
        VHETestProver,
        proof::{commit_view as commit, commit_views},
        replay::corrupt_saved,
    },
};
use poulpy_vhe_oracle::{Carries, OracleRounding, Sums, VHEOracle, Values};

use super::{
    GeneratedKey, KeySwitch, generated_keys, key_switches, refusal, traced_encryption, traced_key_generation,
    traced_key_generation_at, traced_key_switch, written_key_generation,
};
use crate::{Holder, Output, Traced, TracedChain, Tracer, Tracing};

#[cfg(feature = "enable-ckks")]
use poulpy_core::layouts::{GLWEInfos, GLWEPlaintextInfos, GLWEToBackendRef};
#[cfg(any(feature = "enable-ckks", feature = "enable-bin-fhe"))]
use poulpy_hal::layouts::Ring;
#[cfg(any(feature = "enable-ckks", feature = "enable-bin-fhe"))]
use poulpy_vhe::RingColumn;
#[cfg(any(feature = "enable-ckks", feature = "enable-bin-fhe"))]
use poulpy_vhe::capture::Tap;

type BE = NTT4x30Portable;
type Rg = Standard;
type Buf = <BE as Backend>::OwnedBuf;
type Ct = GLWE<Buf, i64, Rg>;
/// A noise and the body it yields.
type Noisy = (VecZnx<Buf, i64, Rg>, VecZnx<Buf, i64, Rg>);

const KEPT: [Rounding; 3] = [Rounding::Sum, Rounding::Carry, Rounding::Values];
#[cfg(any(feature = "enable-ckks", feature = "enable-bin-fhe"))]
#[derive(Default)]
struct Declarations(Vec<(EncodedRole, usize, Vec<i64>)>);

#[cfg(any(feature = "enable-ckks", feature = "enable-bin-fhe"))]
impl<R: Ring> Tap<BE, R> for Declarations {
    fn column(&mut self, _: &Module<BE>, event: ColumnEvent, a: &VecZnxBackendRef<'_, BE, R>, col: usize) {
        if let ColumnEvent::Encoded { role, base2k } = event {
            let words = (0..a.size()).flat_map(|j| a.at(col, j).iter().copied()).collect();
            self.0.push((role, base2k, words));
        }
    }
}

fn replay_verdict(m: &Module<BE>, traces: &[BlockTrace<BE>], bindings: &ChainBindings<BE>) -> Result<(), VHEError> {
    prove_chain::<Values>(m, traces, bindings, None, &[])
}

fn check_chain(
    m: &Module<BE>,
    traced: &TracedChain,
    bindings: &ChainBindings<BE>,
    secret: Option<&WitnessColumn<'_>>,
    wrong_chains: &[CircuitChain],
    run: impl FnOnce(&Module<Capturing<BE>>),
) {
    check_chain_as::<Values>(m, traced, bindings, secret, wrong_chains, run);
}

fn check_chain_as<W: OracleRounding>(
    m: &Module<BE>,
    traced: &TracedChain,
    bindings: &ChainBindings<BE>,
    secret: Option<&WitnessColumn<'_>>,
    wrong_chains: &[CircuitChain],
    run: impl FnOnce(&Module<Capturing<BE>>),
) -> Vec<BlockTrace<BE>> {
    let mut traces = traced.replay.allocate(m, &traced.chain, W::ROUNDING);
    traced.replay.run(m, &mut traces, run);
    prove_chain::<W>(m, &traces, bindings, secret, wrong_chains).unwrap();
    traces
}

/// A column the verifier does not hold and its place in the chain. An anchored one is fed to every block that reads it.
type WitnessColumn<'a> = ((usize, usize), RingFeed<'a, BE>);

fn prove_chain<W: OracleRounding>(
    m: &Module<BE>,
    traces: &[BlockTrace<BE>],
    bindings: &ChainBindings<BE>,
    secret: Option<&WitnessColumn<'_>>,
    wrong_chains: &[CircuitChain],
) -> Result<(), VHEError> {
    let chain = bindings.chain();
    let prover = Prover::<VHEOracle<W>>::new(&());
    let committed = secret.filter(|_| !chain.anchors().is_empty()).map(|(_, col)| {
        let law = AnchorLaw::Secret(Distribution::TernaryProb(0.5));
        let layout = &chain.anchors()[0].layouts;
        match col {
            ByRing::Standard((key, _)) => commit(&prover, m, layout, key, law),
            ByRing::Invariant((key, _)) => commit(&prover, m, layout, key, law),
        }
    });
    let read = |b, v| {
        secret
            .filter(|(pos, _)| *pos == (b, v) || chain.anchored_column(b, v).is_some())
            .map(|(_, col)| match col {
                ByRing::Standard((a, c)) => ByRing::Standard((poulpy_hal::layouts::vec_znx_backend_ref_from_ref::<BE, _>(a), *c)),
                ByRing::Invariant((a, c)) => {
                    ByRing::Invariant((poulpy_hal::layouts::vec_znx_backend_ref_from_ref::<BE, _>(a), *c))
                }
            })
            .or_else(|| bindings.feed(b, v))
    };
    let committed: Vec<_> = committed.into_iter().collect();
    let proof = replay_proof(m, &prover, traces, chain, &committed, &read);
    let anchors: Vec<_> = committed.iter().map(|(a, _)| a).collect();
    verify_chain::<W>(m, bindings, &anchors, &proof)?;
    for wrong in wrong_chains {
        let verdict = verify_chain::<W>(m, &ChainBindings::alloc(wrong), &anchors, &proof);
        assert_eq!(verdict, Err(VHEError::Circuit));
    }
    Ok(())
}

/// The proof of `traces` under `committed`, the anchors of `chain` and their openings, from the operands `read` gives.
fn replay_proof<'a, W: OracleRounding>(
    m: &Module<BE>,
    prover: &Prover<VHEOracle<W>>,
    traces: &'a [BlockTrace<BE>],
    chain: &'a CircuitChain,
    committed: &[(Anchor, Opening<VHEOracle<W>>)],
    read: &'a dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
) -> Proof {
    let (anchors, openings): (Vec<_>, Vec<_>) = committed.iter().map(|(a, o)| (a, o)).unzip();
    let circuits = chain.circuits().iter();
    let prepared: Vec<_> = circuits.map(|c| prover.vhe_prover_circuit_prepare(c)).collect();
    let circuits: Vec<_> = prepared.iter().collect();
    let capture = CapturedChain::new(chain, traces, read);
    let mut arena = ProofArena::alloc(prover.vhe_prove_chain_arena_bytes(m, &circuits, &capture));
    let mut scratch = ScratchOwned::alloc(prover.vhe_prove_chain_tmp_bytes(m, &circuits, &capture));
    let mut source = m.source([3; 32]);
    prover
        .vhe_prove_chain(
            m,
            &circuits,
            capture,
            &anchors,
            &openings,
            &mut source,
            &mut arena,
            &mut scratch.borrow(),
        )
        .unwrap()
}

/// Commit one group of constants and check the anchor against the expected layouts.
#[cfg(any(feature = "enable-ckks", feature = "enable-bin-fhe"))]
fn commit_constant<W: OracleRounding>(
    m: &Module<BE>,
    prover: &Prover<VHEOracle<W>>,
    layouts: &[CircuitValueLayout],
    columns: &RingColumn<BE>,
) -> Result<(Anchor, Opening<VHEOracle<W>>), VHEError> {
    let law = AnchorLaw::Canonical;
    let (anchor, opening) = match columns {
        ByRing::Standard(a) => commit(prover, m, layouts, &vec_znx_backend_ref::<BE, _>(a), law),
        ByRing::Invariant(a) => commit(prover, m, layouts, &vec_znx_backend_ref::<BE, _>(a), law),
    };
    let verifier = Verifier::<VHEOracle<W>>::new(&());
    let mut arena = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(layouts));
    verifier.vhe_anchor_verify(law, &anchor, layouts, &mut arena)?;
    Ok((anchor, opening))
}

/// The verdict on a chain whose anchors are to constants alone, `constants` the columns of each in anchor order. The
/// verifier accepts every anchor first.
#[cfg(feature = "enable-ckks")]
fn prove_committed<W: OracleRounding>(
    m: &Module<BE>,
    traces: &[BlockTrace<BE>],
    bindings: &ChainBindings<BE>,
    constants: &[RingColumn<BE>],
) -> Result<(), VHEError> {
    let chain = bindings.chain();
    let prover = Prover::<VHEOracle<W>>::new(&());
    assert_eq!(chain.anchors().len(), constants.len());
    let anchored = chain.anchors().iter().zip(constants);
    let committed: Vec<_> = anchored
        .map(|(operand, columns)| commit_constant(m, &prover, &operand.layouts, columns).unwrap())
        .collect();
    let read = |block, value| match chain.anchored_column(block, value) {
        Some((anchor, col)) => Some(constants[anchor].feed::<BE>(col)),
        None => bindings.feed(block, value),
    };
    let proof = replay_proof(m, &prover, traces, chain, &committed, &read);
    let anchors: Vec<_> = committed.iter().map(|(a, _)| a).collect();
    verify_chain::<W>(m, bindings, &anchors, &proof)
}

fn verify_chain<W: OracleRounding>(
    m: &Module<BE>,
    bindings: &ChainBindings<BE>,
    anchors: &[&Anchor],
    proof: &Proof,
) -> Result<(), VHEError> {
    let (verifier, chain) = (Verifier::<VHEOracle<W>>::new(&()), bindings.chain());
    let prepared: Vec<_> = chain
        .circuits()
        .iter()
        .map(|c| verifier.vhe_verifier_circuit_prepare(c))
        .collect();
    let circuits: Vec<_> = prepared.iter().collect();
    let mut arena = ProofArena::alloc(verifier.vhe_verify_arena_bytes(m, &circuits, chain));
    let mut scratch = ScratchOwned::alloc(verifier.vhe_verify_tmp_bytes(m, &circuits, chain));
    verifier.vhe_verify(m, &circuits, bindings, anchors, proof, &mut arena, &mut scratch.borrow())
}

fn change_binding(m: &Module<BE>, bindings: &mut ChainBindings<BE>, (b, v): (usize, usize), change: impl FnOnce(&mut [i64])) {
    let radix = bindings.chain().circuit(b).values()[v].layout.base2k;
    macro_rules! change {
        ($ring:ident, $column:expr) => {{
            let mut column = $column.clone();
            change(column.at_mut(0, 0));
            let column = vec_znx_backend_ref::<BE, $ring>(&column);
            bindings.write(m, b, v, radix, &column, 0).unwrap();
        }};
    }
    match bindings.get(b, v).unwrap() {
        ByRing::Standard(a) => change!(Standard, a),
        ByRing::Invariant(a) => change!(ConjugateInvariant, a),
    }
}

/// Fills `limb`, limb `j` of a column at radix `base2k` and precision `k`, with a limb within the radix whose bits
/// past the precision are zero.
fn fill(limb: &mut [i64], j: usize, base2k: usize, k: usize, source: &mut Source) {
    let past: usize = ((j + 1) * base2k).saturating_sub(k).min(base2k);
    for word in limb {
        *word = match past == base2k {
            true => 0,
            false => (source.next_i64() >> (64 - base2k)) >> past << past,
        };
    }
}

/// Bind an input, key row or result at its traced endpoint, validating ring, radix and extent.
fn bind_column<B: Backend + HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>>(
    m: &Module<B>,
    traced: &TracedChain,
    bindings: &mut ChainBindings<B>,
    index: usize,
    base2k: usize,
    src: RingFeed<'_, B>,
) {
    let (block, value) = traced.locations[index];
    match src {
        ByRing::Standard((a, a_col)) => bindings.write(m, block, value, base2k, &a, a_col).unwrap(),
        ByRing::Invariant((a, a_col)) => bindings.write(m, block, value, base2k, &a, a_col).unwrap(),
    }
}

/// The constants the tracer kept are those of the encoders that wrote `bindings`.
#[cfg(any(feature = "enable-ckks", feature = "enable-bin-fhe"))]
fn check_constants(m: &Module<BE>, traced: &TracedChain, bindings: &ChainBindings<BE>) {
    let mut kept = ChainBindings::alloc(&traced.chain);
    traced.bind_constants(m, &mut kept).unwrap();
    for (block, plan) in traced.replay.plans.iter().enumerate() {
        for event in &plan.events {
            let ColumnEvent::Encoded {
                role: EncodedRole::Constant,
                ..
            } = event.kind
            else {
                continue;
            };
            let value = event.value.unwrap();
            let same = match (kept.get(block, value).unwrap(), bindings.get(block, value).unwrap()) {
                (ByRing::Standard(a), ByRing::Standard(b)) => a.raw() == b.raw(),
                (ByRing::Invariant(a), ByRing::Invariant(b)) => a.raw() == b.raw(),
                _ => false,
            };
            assert!(same, "block {block}, value {value}");
        }
    }
}

/// Drops the number of the run from the handles in `words`, which two runs of one computation then agree on.
fn forget_run(words: &mut [i64]) {
    words.iter_mut().for_each(|word| *word &= (1 << crate::state::INDEX_BITS) - 1);
}

#[cfg(feature = "enable-ckks")]
fn same_cipher<R: Ring, C>(a: &C, b: &C)
where
    C: GLWEInfos + GLWEPlaintextInfos + GLWEToBackendRef<NTT4x30Portable, R>,
{
    assert_eq!(a.glwe_layout(), b.glwe_layout());
    assert_eq!(a.plaintext_meta(), b.plaintext_meta());
    assert_eq!(a.noise(), b.noise());
    assert_eq!(a.is_canonical(), b.is_canonical());
    let (a, b) = (a.to_backend_ref(), b.to_backend_ref());
    assert_eq!(a.statement(), b.statement());
    assert_eq!(a.data().raw(), b.data().raw());
}

/// Whether a trace that keeps `kept` feeds a proof system that asks for `asked`: sums feed every one, carries the
/// ones that ask for carries or for nothing, and values the ones that ask for nothing.
fn feeds(kept: Rounding, asked: Rounding) -> bool {
    match kept {
        Rounding::Sum => true,
        Rounding::Carry => asked != Rounding::Sum,
        Rounding::Values => asked == Rounding::Values,
    }
}

/// The traces of `run`, the computation `circuit` was rendered from with the schedule `rounds`, on the capturing
/// backend of `module`: one per thing a trace keeps, in the order of [`KEPT`].
fn traces(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    rounds: &[Option<usize>],
    mut run: impl FnMut(&Module<Capturing<BE>>),
) -> [Trace<BE, Rg>; 3] {
    KEPT.map(|kept| {
        let mut trace: Trace<BE, Rg> = Trace::alloc(module, circuit, kept);
        trace.run(module, rounds, &mut run);
        trace
    })
}

/// The columns an anchor of a circuit commits to, with the law it states of them.
type Anchored<'a> = (VecZnxBackendRef<'a, BE, Rg>, AnchorLaw);

/// What [`verdict_as`] answers of the oracle, for every trace of `traces` and every one it feeds, fed the
/// accumulators, the carries or neither: each checks what it is fed, and all agree.
fn verdict<'a>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    traces: &[Trace<BE, Rg>],
    column: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
    secrets: &[Anchored<'a>],
    tamper: Option<usize>,
    noise: Option<(usize, &VecZnx<Buf, i64, Rg>)>,
) -> Result<(), VHEError> {
    let mut all: Vec<(Rounding, Rounding, Result<(), VHEError>)> = Vec::new();
    for trace in traces {
        let kept: Rounding = trace.kept();
        if feeds(kept, Rounding::Sum) {
            let answer = verdict_as::<VHEOracle<Sums>>(&(), module, circuit, trace, column, secrets, tamper, noise);
            all.push((kept, Rounding::Sum, answer));
        }
        if feeds(kept, Rounding::Carry) {
            let answer = verdict_as::<VHEOracle<Carries>>(&(), module, circuit, trace, column, secrets, tamper, noise);
            all.push((kept, Rounding::Carry, answer));
        }
        let answer = verdict_as::<VHEOracle<Values>>(&(), module, circuit, trace, column, secrets, tamper, noise);
        all.push((kept, Rounding::Values, answer));
    }
    let asked: usize = traces
        .iter()
        .map(|trace| KEPT.iter().filter(|&&asked| feeds(trace.kept(), asked)).count())
        .sum();
    assert_eq!(all.len(), asked);
    assert!(
        all.iter().all(|(_, _, answer)| *answer == all[0].2),
        "the proof systems disagree, per (kept, asked): {all:?}"
    );
    all.swap_remove(0).2
}

/// The proof by the proof system `P`, at `params`, of the one block of `circuit` from the columns `column` gives for
/// its operands and what a run left in `trace`, and what the verifier of those columns answers, the limb `tamper`
/// names nudged in what it holds.
///
/// The anchors of the circuit, in order, commit to the columns of `secrets`, each under its law, which the verifier
/// verifies first: the refusal of an anchor is the answer, and nothing is proven under it. With `noise`, the prover
/// feeds that sampled value that column, with the seed the run drew the value from, in place of what the seed
/// draws.
#[allow(clippy::too_many_arguments)]
fn verdict_as<'a, P: VHETestProver<BE, Rg>>(
    params: &P::Params,
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    trace: &Trace<BE, Rg>,
    column: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
    secrets: &[Anchored<'a>],
    tamper: Option<usize>,
    noise: Option<(usize, &VecZnx<Buf, i64, Rg>)>,
) -> Result<(), VHEError> {
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let chain: CircuitChain = CircuitChain::new(
        vec![circuit.clone()],
        vec![CircuitChainBlock::in_order(0, circuit, Vec::new())],
    );
    let prover_circuit = prover.vhe_prover_circuit_prepare(circuit);
    let circuits = [&prover_circuit];

    // The anchors to the secrets, when the circuit has some.
    let committed: Vec<(Anchor, Opening<P>)> = committed(&prover, &verifier, module, &chain, secrets)?;
    let anchors: Vec<&Anchor> = committed.iter().map(|(anchor, _)| anchor).collect();
    let openings: Vec<&Opening<P>> = committed.iter().map(|(_, opening)| opening).collect();

    // The prover: what the session derives from the trace, then the operands.
    let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
    let mut session = prover.vhe_session_open(
        &circuits,
        &chain,
        &anchors,
        &openings,
        &mut module.source([3; 32]),
        &mut arena,
    );
    if let Some((value, drawn)) = noise {
        let index: usize = circuit
            .sampled()
            .iter()
            .position(|sampled| *sampled == value)
            .expect("the value fed as noise is sampled");
        let seed = &trace.seeds()[index];
        prover.vhe_session_feed_sampled(module, &mut session, value, &vec_znx_backend_ref::<BE, Rg>(drawn), 0, seed);
    }
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(prover.vhe_session_derive_tmp_bytes(module, circuit, trace));
    prover.vhe_session_derive(module, &mut session, trace, column, &mut scratch.borrow());
    assert!(session.pending_accumulators().is_empty() && session.pending_carries().is_empty());
    for value in session.pending() {
        let (a, a_col) = column(value).expect("the session waits for an operand of the run");
        prover.vhe_session_feed(module, &mut session, value, &a, a_col);
    }
    assert_eq!(session.block(), 1, "the block is fed whole");
    let mut proof: Proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);
    verified(&verifier, module, &chain, column, &anchors, &proof, tamper)
}

/// The anchors of `chain` to the columns of `secrets`, each under its law, with their openings, once the verifier
/// verified them: the refusal of an anchor otherwise.
fn committed<'a, P: VHETestProver<BE, Rg>>(
    prover: &Prover<P>,
    verifier: &Verifier<P>,
    module: &Module<BE>,
    chain: &CircuitChain,
    secrets: &[Anchored<'a>],
) -> Result<Vec<(Anchor, Opening<P>)>, VHEError> {
    assert_eq!(chain.anchors().len(), secrets.len(), "the circuit has an anchor per secret");
    let mut committed: Vec<(Anchor, Opening<P>)> = Vec::new();
    for (operand, (columns, law)) in chain.anchors().iter().zip(secrets) {
        let (mut anchor, mut opening) = (Anchor::default(), Opening::<P>::default());
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(prover.vhe_commit_tmp_bytes(module, &operand.layouts));
        let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_commit_arena_bytes(module, &operand.layouts));
        prover.vhe_commit(
            module,
            *law,
            &mut anchor,
            &mut opening,
            std::slice::from_ref(columns),
            &operand.layouts,
            &mut module.source([5; 32]),
            &mut arena,
            &mut scratch.borrow(),
        );
        committed.push((anchor, opening));
    }
    for ((anchor, _), (operand, (_, law))) in committed.iter().zip(chain.anchors().iter().zip(secrets)) {
        let mut arena: ProofArena<P> = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(&operand.layouts));
        verifier.vhe_anchor_verify(*law, anchor, &operand.layouts, &mut arena)?;
    }
    Ok(committed)
}

/// What the verifier of `chain`, a chain of one block, answers of `proof`: it holds the public columns `column`
/// gives for the block and for its keys, the limb `tamper` names nudged.
fn verified<'a, P: VHETestProver<BE, Rg>>(
    verifier: &Verifier<P>,
    module: &Module<BE>,
    chain: &CircuitChain,
    column: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
    anchors: &[&Anchor],
    proof: &Proof,
    tamper: Option<usize>,
) -> Result<(), VHEError> {
    let verifier_circuit = verifier.vhe_verifier_circuit_prepare(chain.circuit(0));
    let mut bindings: ChainBindings<'_, BE> = ChainBindings::alloc(chain);
    for (value, CircuitValue { layout, .. }) in chain.circuit(0).values().iter().enumerate() {
        if bindings.get(0, value).is_some() {
            let (a, a_col) = column(value).expect("the verifier holds an operand of the run");
            bindings.write(module, 0, value, layout.base2k, &a, a_col).unwrap();
        }
    }
    if let Some(value) = tamper {
        change_binding(module, &mut bindings, (0, value), |limb| limb[0] += 1);
    }
    let circuits = [&verifier_circuit];
    let mut arena: ProofArena<P> = ProofArena::alloc(verifier.vhe_verify_arena_bytes(module, &circuits, chain));
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(verifier.vhe_verify_tmp_bytes(module, &circuits, chain));
    verifier.vhe_verify(
        module,
        &circuits,
        &bindings,
        anchors,
        proof,
        &mut arena,
        &mut scratch.borrow(),
    )
}

/// The columns of `a`, each copied into a vector of its own.
fn columns_of(module: &Module<BE>, a: &VecZnxBackendRef<'_, BE, Rg>) -> Vec<VecZnx<Buf, i64, Rg>> {
    let column = |col: usize| {
        let mut res: VecZnx<Buf, i64, Rg> = module.vec_znx_alloc(a.n(), 1, a.size());
        module.vec_znx_copy(&mut vec_znx_backend_mut::<BE, Rg>(&mut res), 0, a, col);
        res
    };
    (0..a.cols()).map(column).collect()
}

/// A run of a computation with coins on the capturing backend, which draws its noise from the first source and
/// its masks from the second, and returns `T`: the columns of its output operand, in order, unless it is named.
type CoinedRun<'r, T = Vec<VecZnx<Buf, i64, Rg>>> = &'r dyn Fn(&Module<Capturing<BE>>, &mut Source, &mut Source) -> T;

/// What a run with coins gives: the answer of its verifier, the tag of its block and the columns of its output.
type Coined = (Result<(), VHEError>, PublicSeed, Vec<VecZnx<Buf, i64, Rg>>);

/// The proof by the proof system `P`, at `params`, of the one block of `circuit` with the coins `coins[0]`, the
/// secret key of the chain they derive from and their sequence number, and what a verifier that expects the coins
/// `coins[1]` answers, with the tag of the block and the columns of its output.
///
/// The session is fed the private operands `operands` gives, then states the coins of the block: `run` draws its
/// masks from a source of their tag and its noise from a source of their seed, or of the first and of the second
/// seed of `other` when they are given. The session derives from the trace of that run what it waits for, and is
/// fed the output. The anchors are those of [`verdict_as`].
#[allow(clippy::too_many_arguments)]
fn coined_verdict_as<'a, P: VHETestProver<BE, Rg>>(
    params: &P::Params,
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    rounds: &[Option<usize>],
    operands: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
    secrets: &[Anchored<'a>],
    coins: [(usize, u64); 2],
    other: [Option<[u8; 32]>; 2],
    run: CoinedRun<'_>,
) -> Coined {
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let chain = |(secret, nonce): (usize, u64)| -> CircuitChain {
        let block: CircuitChainBlock = CircuitChainBlock::in_order(0, circuit, Vec::new()).with_coins(secret, nonce);
        CircuitChain::new(vec![circuit.clone()], vec![block])
    };
    let (proven, expected): (CircuitChain, CircuitChain) = (chain(coins[0]), chain(coins[1]));
    let prover_circuit = prover.vhe_prover_circuit_prepare(circuit);
    let circuits = [&prover_circuit];
    let committed: Vec<(Anchor, Opening<P>)> =
        committed(&prover, &verifier, module, &proven, secrets).expect("the anchors of a run with coins verify");
    let anchors: Vec<&Anchor> = committed.iter().map(|(anchor, _)| anchor).collect();
    let openings: Vec<&Opening<P>> = committed.iter().map(|(_, opening)| opening).collect();

    // The private operands, then the coins the session states of them.
    let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &proven));
    let mut session = prover.vhe_session_open(
        &circuits,
        &proven,
        &anchors,
        &openings,
        &mut module.source([3; 32]),
        &mut arena,
    );
    for value in session.pending() {
        if matches!(circuit.values()[value].kind, CircuitValueKind::Private { .. }) {
            let (a, a_col) = operands(value).expect("the prover holds a private operand of the run");
            prover.vhe_session_feed(module, &mut session, value, &a, a_col);
        }
    }
    let (mut tag, mut seed): (PublicSeed, PrivateSeed) = (PublicSeed::from([0; 32]), PrivateSeed::from([0; 32]));
    prover.vhe_session_coins(&mut tag, &mut seed, &mut session);

    // The run, on the coins, and its trace.
    let mut trace: Trace<BE, Rg> = Trace::alloc(module, circuit, P::ROUNDING);
    let [mask, noise] = other;
    let noise_seed: [u8; 32] = noise.unwrap_or(*seed.as_bytes());
    let mut source_xe: Source = module.source(noise_seed);
    let mut source_xa: Source = module.public_mask_source(mask.unwrap_or(*tag.as_bytes()).into());
    let output: Vec<VecZnx<Buf, i64, Rg>> = trace.run(module, rounds, |captured| run(captured, &mut source_xe, &mut source_xa));
    let written = circuit
        .operands()
        .iter()
        .find(|operand| operand.role == CircuitOperandRole::Output);
    let written = written.expect("a run has an output");
    assert_eq!(output.len(), written.cols, "the run returns the columns of its output");
    let verdict: Result<(), VHEError> = {
        let column = |value: usize| -> Option<(VecZnxBackendRef<'_, BE, Rg>, usize)> {
            match (written.start..written.start + written.cols).contains(&value) {
                true => Some((vec_znx_backend_ref::<BE, Rg>(&output[value - written.start]), 0)),
                false => operands(value),
            }
        };
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(prover.vhe_session_derive_tmp_bytes(module, circuit, &trace));
        prover.vhe_session_derive(module, &mut session, &trace, &column, &mut scratch.borrow());
        for value in session.pending() {
            let (a, a_col) = column(value).expect("the session waits for an operand of the run");
            prover.vhe_session_feed(module, &mut session, value, &a, a_col);
        }
        assert_eq!(session.block(), 1, "the block is fed whole");
        let mut proof: Proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        assert_eq!(proof.tags(), [tag], "the proof holds the tag the session stated");
        verified(&verifier, module, &expected, &column, &anchors, &proof, None)
    };
    (verdict, tag, output)
}

/// A key switch of `a` under `key`, read at the layout `view`, into a ciphertext of layout `res_infos`, on `module`.
fn key_switch(
    module: &Module<BE>,
    res_infos: &GLWELayout,
    a: &Ct,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    view: &GGLWELayout,
) -> Ct {
    let mut res: Ct = module.glwe_alloc_from_infos(res_infos);
    let mut scratch: ScratchOwned<BE> =
        ScratchOwned::alloc(GLWEKeyswitch::<BE, Rg>::glwe_keyswitch_tmp_bytes(module, res_infos, a, view));
    module.glwe_keyswitch(&mut res, a, key, &mut scratch.borrow());
    res
}

/// The same key switch into `res`, on the capturing backend `captured` of that module.
fn key_switch_captured(
    captured: &Module<Capturing<BE>>,
    res: &mut Ct,
    a: &Ct,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    view: &GGLWELayout,
) {
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(GLWEKeyswitch::<Capturing<BE>, Rg>::glwe_keyswitch_tmp_bytes(
        captured, res, a, view,
    ));
    captured.glwe_keyswitch(
        &mut Captured::new(res),
        &Captured::new(a),
        &captured_key(key),
        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
    );
}

#[test]
fn verifier_copies_only_unwired_ciphertext_columns() {
    let n = 64;
    let module = Module::<BE>::new(n as u64);
    let case = key_switches(n, 12).remove(0);
    let circuit = traced_key_switch(&Module::<Tracer>::new(n as u64), &case).circuit;
    let role = CircuitOperandRole::Input;
    let mut input: Ct = module.glwe_alloc_from_infos(&case.0);
    assert!(input.data().cols() > 1);
    let wire = |col| {
        let value = circuit.column(role, 0, col);
        CircuitWire {
            block: 0,
            from: value,
            to: value,
        }
    };
    let wires = (0..input.data().cols()).map(wire).collect();
    let blocks = [vec![], vec![wire(0)], wires].map(|wires| CircuitChainBlock::in_order(0, &circuit, wires));
    let chain = CircuitChain::new(vec![circuit], blocks.into());
    let mut bindings = ChainBindings::<BE>::alloc(&chain);
    for col in 0..input.data().cols() {
        input.data_mut().at_mut(col, 0).fill(7 + col as i64);
    }
    // Every column in block 2 comes from block 0. Refuse before writing even the source.
    assert_eq!(
        refusal(|| module.glwe_bind(&mut bindings, 2, role, 0, &input)),
        "the bindings do not hold this operand at the layout of this ciphertext"
    );
    assert!(unbound(&bindings));

    module.glwe_bind(&mut bindings, 1, role, 0, &input);
    let bound = |col: usize| bindings.get(1, chain.circuit(1).column(role, 0, col));
    assert!(bound(0).is_none());
    for col in 1..input.data().cols() {
        let Some(ByRing::Standard(column)) = bound(col) else {
            panic!("the verifier holds the unwired column {col}")
        };
        assert_eq!(column.at(0, 0), input.data().at(col, 0));
    }
}

/// A ciphertext no node writes has limbs of at most half the radix, which only its canonical flag guarantees: a
/// flag-clear input is refused before a session or a binding holds any of its columns.
#[test]
fn a_flag_clear_input_is_refused_before_it_is_held() {
    let message = |call: &dyn Fn()| -> Option<String> {
        let error = catch_unwind(AssertUnwindSafe(call)).err()?;
        error
            .downcast_ref::<&str>()
            .map(|message| message.to_string())
            .or_else(|| error.downcast_ref::<String>().cloned())
    };
    let n = 64;
    let module = Module::<BE>::new(n as u64);
    let case = key_switches(n, 12).remove(0);
    let circuit = traced_key_switch(&Module::<Tracer>::new(n as u64), &case).circuit;
    let chain = CircuitChain::new(vec![circuit.clone()], vec![CircuitChainBlock::in_order(0, &circuit, vec![])]);
    let role = CircuitOperandRole::Input;
    let mut input: Ct = module.glwe_alloc_from_infos(&case.0);
    input.data_mut().raw_mut().fill(1);
    input.set_canonical(false);

    let bindings = RefCell::new(ChainBindings::<BE>::alloc(&chain));
    assert_eq!(
        message(&|| module.glwe_bind(&mut bindings.borrow_mut(), 0, role, 0, &input)).as_deref(),
        Some("a ciphertext the circuit reads as it is held is not canonical")
    );
    assert!(unbound(&bindings.borrow()));

    let prover: Prover<VHEOracle<Values>> = Prover::new(&());
    let prepared = [&prover.vhe_prover_circuit_prepare(&circuit)];
    let mut arena: ProofArena<VHEOracle<Values>> = ProofArena::alloc(prover.vhe_session_arena_bytes(&prepared, &chain));
    let session = RefCell::new(prover.vhe_session_open(&prepared, &chain, &[], &[], &mut module.source([70; 32]), &mut arena));
    let pending: Vec<usize> = session.borrow().pending();
    assert_eq!(
        message(&|| prover.glwe_session_feed(&module, &mut session.borrow_mut(), role, 0, &input)).as_deref(),
        Some("a ciphertext the circuit reads as it is fed is not canonical")
    );
    assert_eq!(session.borrow().pending(), pending);
}

#[test]
fn verifier_rejects_another_radix_before_copying_ciphertext_or_key() {
    let (n, base2k) = (64usize, 12usize);
    let module = Module::<BE>::new(n as u64);
    let case = key_switches(n, base2k).remove(0);
    let circuit = traced_key_switch(&Module::<Tracer>::new(n as u64), &case).circuit;
    let block = CircuitChainBlock::in_order(0, &circuit, vec![]);
    let chain = CircuitChain::new(vec![circuit], vec![block]);
    let mut bindings = ChainBindings::<BE>::alloc(&chain);

    // In this case both 12 and 11 bits per limb give the same physical shapes.
    let (mut input_infos, _, mut key_infos, _, _) = case;
    input_infos.base2k = (base2k - 1).into();
    key_infos.base2k = (base2k - 1).into();
    let mut input: Ct = module.glwe_alloc_from_infos(&input_infos);
    let mut key: GGLWE<Buf, i64, Rg> = module.gglwe_alloc_from_infos(&key_infos);
    let size = |role| chain.circuit(0).values()[chain.circuit(0).column(role, 0, 0)].layout.size;
    assert_eq!(input.data().size(), size(CircuitOperandRole::Input));
    assert_eq!(key.data().size(), size(CircuitOperandRole::Key));
    input.data_mut().raw_mut().fill(1);
    key.data_mut().raw_mut().fill(1);
    assert_eq!(
        refusal(|| module.glwe_bind(&mut bindings, 0, CircuitOperandRole::Input, 0, &input)),
        "the bindings do not hold this operand at the layout of this ciphertext"
    );
    assert_eq!(
        refusal(|| module.gglwe_bind(&mut bindings, 0, &key)),
        "the bindings do not hold this evaluation key"
    );
    assert!(unbound(&bindings));
}

/// Whether nothing was written into `bindings`, which start at zero.
fn unbound(bindings: &ChainBindings<BE>) -> bool {
    let values = |block: usize| (0..bindings.chain().circuit(block).values().len()).map(move |value| (block, value));
    let mut held = (0..bindings.chain().blocks().len())
        .flat_map(values)
        .filter_map(|(block, value)| bindings.get(block, value));
    held.all(|column| match column {
        ByRing::Standard(a) => a.raw().iter().all(|&x| x == 0),
        ByRing::Invariant(a) => a.raw().iter().all(|&x| x == 0),
    })
}

/// The circuit traced from the reference key switch is the one a key switch of a backend satisfies: on every
/// layout of [`key_switches`], under a key the verifier holds, the captured key switch writes the ciphertext the
/// key switch of `NTT4x30Portable` writes, the proof of the traced circuit from the input, the key, the output and
/// what the run left in a trace verifies, whatever the trace keeps and the proof system asks for, and a verifier
/// given another output refuses it.
#[test]
fn the_traced_key_switch_is_proven_on_a_run() {
    let (n, base2k): (usize, usize) = (64, 12);
    let tracer: Module<Tracer> = <Tracer as HalModuleImpl>::new(n as u64);
    let module: Module<BE> = Module::<BE>::new(n as u64);
    let mut source: Source = module.source([7; 32]);
    for (a_infos, res_infos, key_infos, read, _) in key_switches(n, base2k) {
        let Traced { circuit, rounds } = traced_key_switch(&tracer, &(a_infos, res_infos, key_infos, read, false));
        let view: GGLWELayout = key_infos.gglwe_layout().at_k_digit(read).unwrap();

        // An input and a key of limbs within their radix: the circuit states the key switch of any.
        let mut a: Ct = module.glwe_alloc_from_infos(&a_infos);
        let (cols, size): (usize, usize) = (usize::from(a_infos.rank) + 1, a.data().size());
        for (col, j) in (0..cols).flat_map(|col| (0..size).map(move |j| (col, j))) {
            let (base2k, k): (usize, usize) = (a_infos.base2k.into(), a_infos.k.into());
            fill(a.data_mut().at_mut(col, j), j, base2k, k, &mut source);
        }
        a.set_canonical(true);
        let mut key: GGLWE<Buf, i64, Rg> = module.gglwe_alloc_from_infos(&key_infos);
        fill(key.data_mut().raw_mut(), 0, base2k, base2k, &mut source);
        let mut key_prepared: GGLWEPrepared<Buf, BE, Rg> = module.gglwe_prepared_alloc_from_infos(&key_infos);
        let mut scratch: ScratchOwned<BE> =
            ScratchOwned::alloc(GGLWEPreparedFactory::<BE, Rg>::gglwe_prepare_tmp_bytes(&module, &key_infos));
        module.gglwe_prepare(&mut key_prepared, &key, &mut scratch.borrow());

        // The runs, each of which leaves its trace and writes the ciphertext of the plain key switch.
        let key_view = key_prepared.with_k_digit(read).unwrap();
        let plain: Ct = key_switch(&module, &res_infos, &a, &key_view, &view);
        let mut res: Ct = module.glwe_alloc_from_infos(&res_infos);
        let traces: [Trace<BE, Rg>; 3] = traces(&module, &circuit, &rounds, |captured| {
            key_switch_captured(captured, &mut res, &a, &key_view, &view);
            assert!(res.data() == plain.data(), "a captured key switch is not the key switch");
        });

        // The column of every operand value: the key is stored as rows of `rank_in` ciphertexts.
        let key_ref = <MatZnx<Buf, i64, Rg> as MatZnxToBackendRef<BE, Rg>>::to_backend_ref(key.data());
        let cols_out: usize = usize::from(key_infos.rank_out) + 1;
        let (a_data, res_data): (&VecZnx<Buf, i64, Rg>, &VecZnx<Buf, i64, Rg>) = (a.data(), res.data());
        let column = |value: usize| -> Option<(VecZnxBackendRef<'_, BE, Rg>, usize)> {
            let operand = circuit
                .operands()
                .iter()
                .find(|operand| (operand.start..operand.start + operand.cols).contains(&value))?;
            let col: usize = value - operand.start;
            Some(match operand.role {
                CircuitOperandRole::Input => (vec_znx_backend_ref::<BE, Rg>(a_data), col),
                CircuitOperandRole::Output => (vec_znx_backend_ref::<BE, Rg>(res_data), col),
                CircuitOperandRole::Key => {
                    let (row, col_in): (usize, usize) = (col / cols_out / key_ref.cols_in(), col / cols_out % key_ref.cols_in());
                    (
                        mat_znx_at_backend_ref_from_ref::<BE, Rg>(&key_ref, row, col_in),
                        col % cols_out,
                    )
                }
                role => unreachable!("a key switch has no operand of role {role:?}"),
            })
        };
        assert_eq!(verdict(&module, &circuit, &traces, &column, &[], None, None), Ok(()));
        let output: usize = circuit.column(CircuitOperandRole::Output, 0, 0);
        assert_eq!(
            verdict(&module, &circuit, &traces, &column, &[], Some(output), None),
            Err(VHEError::Rejected)
        );
    }
}

/// What [`chained_as`] answers, for everything a trace keeps and every proof system it feeds: all agree.
fn chained(module: &Module<BE>, tracer: &Module<Tracer>, hops: &[KeySwitch], tamper: Tamper) -> Result<(), VHEError> {
    let mut all: Vec<(Rounding, Rounding, Result<(), VHEError>)> = Vec::new();
    for kept in KEPT {
        if feeds(kept, Rounding::Sum) {
            all.push((kept, Rounding::Sum, chained_as::<Sums>(module, tracer, hops, kept, tamper)));
        }
        if feeds(kept, Rounding::Carry) {
            all.push((
                kept,
                Rounding::Carry,
                chained_as::<Carries>(module, tracer, hops, kept, tamper),
            ));
        }
        all.push((
            kept,
            Rounding::Values,
            chained_as::<Values>(module, tracer, hops, kept, tamper),
        ));
    }
    assert!(
        all.iter().all(|(_, _, answer)| *answer == all[0].2),
        "the proof systems disagree, per (kept, asked): {all:?}"
    );
    all.swap_remove(0).2
}

/// What the verifier of [`chained_as`] is given that the prover did not prove.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tamper {
    Nothing,
    /// The input of another run.
    Input,
    /// The output of another run.
    Output,
    /// Another key for the first hop, held or anchored.
    Key,
}

/// The two key switches `hops`, the output of the first wired into the second, each under its own key, which the
/// verifier holds or has an anchor to: each runs once on the capturing backend into a trace that keeps `kept`, and
/// a session of the oracle that asks for what `W` names is fed its key when the verifier holds it, what it derives
/// from the trace, then the ciphertexts. The verifier holds the input, the last output and the keys or their
/// anchors, one of them replaced as `tamper` says, and its answer is returned.
fn chained_as<W: OracleRounding>(
    module: &Module<BE>,
    tracer: &Module<Tracer>,
    hops: &[KeySwitch],
    kept: Rounding,
    tamper: Tamper,
) -> Result<(), VHEError> {
    type Key = GLWESwitchingKey<Buf, i64, Rg>;
    let (prover, verifier) = (Prover::<VHEOracle<W>>::new(&()), Verifier::<VHEOracle<W>>::new(&()));
    let key_anchored: bool = hops[0].4;
    let infos: [GLWELayout; 3] = [hops[0].0, hops[0].1, hops[1].1];
    let ranks: [usize; 3] = infos.map(|infos| infos.rank.into());
    let views: [GGLWELayout; 2] = [0, 1].map(|hop| hops[hop].2.gglwe_layout().at_k_digit(hops[hop].3).unwrap());

    // The statement: one traced block per key switch, each naming its key, the ciphertext between them wired.
    let traced: [Traced<Rg>; 2] = [0, 1].map(|hop| traced_key_switch(tracer, &hops[hop]));
    let circuits: [Circuit<Rg>; 2] = [traced[0].circuit.clone(), traced[1].circuit.clone()];
    let wire = |col: usize| CircuitWire {
        block: 0,
        from: circuits[0].column(CircuitOperandRole::Output, 0, col),
        to: circuits[1].column(CircuitOperandRole::Input, 0, col),
    };
    let chain: CircuitChain = CircuitChain::new(
        circuits.to_vec(),
        vec![
            CircuitChainBlock::new(0, Vec::new()).with_keys(vec![0]),
            CircuitChainBlock::new(1, (0..=ranks[1]).map(wire).collect()).with_keys(vec![1]),
        ],
    );
    assert_eq!(chain.anchors().len(), if key_anchored { 2 } else { 0 });
    let prover_circuits = [0, 1].map(|hop| prover.vhe_prover_circuit_prepare(&circuits[hop]));
    let verifier_circuits = [0, 1].map(|hop| verifier.vhe_verifier_circuit_prepare(&circuits[hop]));

    // The secret keys, a switching key per hop, and one more of the layout of the first.
    let mut source_xs: Source = module.source([1; 32]);
    let sks: [GLWESecret<Buf, i64, Rg>; 3] = ranks.map(|rank| {
        let mut sk: GLWESecret<Buf, i64, Rg> = module.glwe_secret_alloc(rank.into());
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        sk
    });
    let switching_key = |hop: usize, seed: u8| -> Key {
        let mut key: Key = module.glwe_switching_key_alloc_from_infos(&hops[hop].2);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            GLWESwitchingKeyEncryptSk::<BE, Rg>::glwe_switching_key_encrypt_sk_tmp_bytes(module, &hops[hop].2),
        );
        module.glwe_switching_key_encrypt_sk(
            &mut key,
            &sks[hop],
            &sks[hop + 1],
            &mut module.source([seed; 32]),
            &mut module.source([seed + 1; 32]),
            &mut scratch.borrow(),
        );
        key
    };
    let prepared = |key: &Key| -> GGLWEPrepared<Buf, BE, Rg> {
        let mut res: GGLWEPrepared<Buf, BE, Rg> = module.gglwe_prepared_alloc_from_infos(key);
        let mut scratch: ScratchOwned<BE> =
            ScratchOwned::alloc(GGLWEPreparedFactory::<BE, Rg>::gglwe_prepare_tmp_bytes(module, key));
        module.gglwe_prepare(&mut res, key, &mut scratch.borrow());
        res
    };
    let keys: [Key; 2] = [switching_key(0, 10), switching_key(1, 20)];
    let keys_prepared = [prepared(&keys[0]), prepared(&keys[1])];
    let key_view = |hop: usize| keys_prepared[hop].with_k_digit(hops[hop].3).unwrap();
    let other_key: Key = switching_key(0, 30);

    // The anchors to the keys, in the order of the keys of the chain.
    let commit = |key: &Key, seed: u8| -> (Anchor, Opening<VHEOracle<W>>) {
        let (mut anchor, mut opening) = (Anchor::default(), Opening::<VHEOracle<W>>::default());
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(prover.gglwe_commit_tmp_bytes(module, key));
        let mut arena: ProofArena<VHEOracle<W>> = ProofArena::alloc(prover.gglwe_commit_arena_bytes(module, key));
        prover.gglwe_commit(
            module,
            &mut anchor,
            &mut opening,
            key,
            &mut module.source([seed; 32]),
            &mut arena,
            &mut scratch.borrow(),
        );
        (anchor, opening)
    };
    let committed: Vec<(Anchor, Opening<VHEOracle<W>>)> = match key_anchored {
        true => vec![commit(&keys[0], 40), commit(&keys[1], 41)],
        false => Vec::new(),
    };
    let anchors: Vec<&Anchor> = committed.iter().map(|(anchor, _)| anchor).collect();
    let openings: Vec<&Opening<VHEOracle<W>>> = committed.iter().map(|(_, opening)| opening).collect();

    // Inputs: encryptions of zero under the first secret key, which are canonical.
    let input = |seed: u8| -> Ct {
        let mut sk_prepared: GLWESecretPrepared<Buf, BE, Rg> = module.glwe_secret_prepared_alloc(ranks[0].into());
        module.glwe_secret_prepare(&mut sk_prepared, &sks[0]);
        let pt: GLWEPlaintext<Buf, i64, Rg> = module.glwe_plaintext_alloc_from_infos(&infos[0]);
        let mut ct: Ct = module.glwe_alloc_from_infos(&infos[0]);
        let mut scratch: ScratchOwned<BE> =
            ScratchOwned::alloc(GLWEEncryptSk::<BE, Rg>::glwe_encrypt_sk_tmp_bytes(module, &infos[0]));
        module.glwe_encrypt_sk(
            &mut ct,
            &pt,
            &sk_prepared,
            &mut module.source([seed; 32]),
            &mut module.source([seed + 1; 32]),
            &mut scratch.borrow(),
        );
        ct
    };
    let inputs: [Ct; 2] = [input(50), input(60)];

    // The session: per block its key when the verifier holds it, its key switch, which leaves a trace, what the
    // session derives from that trace, then the ciphertexts the block waits for.
    let prove = |input: &Ct| -> ([Ct; 2], Proof) {
        let circuits = [&prover_circuits[0], &prover_circuits[1]];
        let mut arena: ProofArena<VHEOracle<W>> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
        let mut session = prover.vhe_session_open(
            &circuits,
            &chain,
            &anchors,
            &openings,
            &mut module.source([70; 32]),
            &mut arena,
        );
        let mut cts: [Ct; 2] = [
            module.glwe_alloc_from_infos(&infos[1]),
            module.glwe_alloc_from_infos(&infos[2]),
        ];
        for hop in 0..2 {
            assert_eq!(session.block(), hop);
            let circuit: &Circuit<Rg> = &traced[hop].circuit;
            // The second block is not given the ciphertext the first wrote: a wire brings it.
            let start: usize = circuit.column(CircuitOperandRole::Input, 0, 0);
            assert_eq!(session.pending().contains(&start), hop == 0);
            if !key_anchored {
                prover.gglwe_session_feed(module, &mut session, 0, &keys[hop]);
            }
            let (before, after) = cts.split_at_mut(1);
            let (a, res): (&Ct, &mut Ct) = match hop {
                0 => (input, &mut before[0]),
                _ => (&before[0], &mut after[0]),
            };
            let mut trace: Trace<BE, Rg> = Trace::alloc(module, circuit, kept);
            trace.run(module, &traced[hop].rounds, |captured| {
                key_switch_captured(captured, res, a, &key_view(hop), &views[hop])
            });
            // The derivation reads the input where it is, a wire bringing it to the session or not.
            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(prover.vhe_session_derive_tmp_bytes(module, circuit, &trace));
            prover.vhe_session_derive(
                module,
                &mut session,
                &trace,
                &|value| {
                    (start..=start + ranks[hop])
                        .contains(&value)
                        .then(|| (vec_znx_backend_ref::<BE, Rg>(a.data()), value - start))
                },
                &mut scratch.borrow(),
            );
            prover.glwe_session_feed(module, &mut session, CircuitOperandRole::Input, 0, a);
            prover.glwe_session_feed(module, &mut session, CircuitOperandRole::Output, 0, &*res);
        }
        assert_eq!((session.block(), session.pending()), (2, Vec::new()));
        let mut proof: Proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        (cts, proof)
    };
    let (cts, proof) = prove(&inputs[0]);
    let (other_cts, _) = prove(&inputs[1]);

    // The ciphertexts are those of the plain key switches.
    let between: Ct = key_switch(module, &infos[1], &inputs[0], &key_view(0), &views[0]);
    assert!(between.data() == cts[0].data(), "a captured key switch is not the key switch");
    assert!(
        key_switch(module, &infos[2], &between, &key_view(1), &views[1]).data() == cts[1].data(),
        "a captured key switch is not the key switch"
    );

    // The verifier: the input of the first block, the output of the second, and the keys or their anchors.
    let (input, output): (&Ct, &Ct) = match tamper {
        Tamper::Input => (&inputs[1], &cts[1]),
        Tamper::Output => (&inputs[0], &other_cts[1]),
        _ => (&inputs[0], &cts[1]),
    };
    let mut held: ChainBindings<'_, BE> = ChainBindings::alloc(&chain);
    module.glwe_bind(&mut held, 0, CircuitOperandRole::Input, 0, input);
    assert!(
        held.get(0, circuits[0].column(CircuitOperandRole::Output, 0, 0)).is_none(),
        "a wire takes the output of the first block"
    );
    module.glwe_bind(&mut held, 1, CircuitOperandRole::Output, 0, output);
    let other: (Anchor, Opening<VHEOracle<W>>) = commit(&other_key, 42);
    let mut anchors: Vec<&Anchor> = anchors;
    match key_anchored {
        true if tamper == Tamper::Key => anchors[0] = &other.0,
        true => {}
        false => {
            module.gglwe_bind(&mut held, 0, if tamper == Tamper::Key { &other_key } else { &keys[0] });
            module.gglwe_bind(&mut held, 1, &keys[1]);
        }
    }
    let circuits = [&verifier_circuits[0], &verifier_circuits[1]];
    let mut arena: ProofArena<VHEOracle<W>> = ProofArena::alloc(verifier.vhe_verify_arena_bytes(module, &circuits, &chain));
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(verifier.vhe_verify_tmp_bytes(module, &circuits, &chain));
    verifier.vhe_verify(module, &circuits, &held, &anchors, &proof, &mut arena, &mut scratch.borrow())
}

/// Two traced key switches that follow one another, the output of the first wired into the second, each under its
/// own key, on every pair of layouts of [`key_switches`], with keys the verifier holds or has an anchor to: the
/// proof of the two verifies, whatever the traces keep and the proof system asks for, and a verifier given another
/// input, another output or another key refuses it.
#[test]
fn two_traced_key_switches_are_chained_and_proven() {
    let (n, base2k): (usize, usize) = (64, 12);
    let tracer: Module<Tracer> = <Tracer as HalModuleImpl>::new(n as u64);
    let module: Module<BE> = Module::<BE>::new(n as u64);
    for hops in key_switches(n, base2k).chunks(2) {
        assert_eq!(chained(&module, &tracer, hops, Tamper::Nothing), Ok(()));
        for tamper in [Tamper::Input, Tamper::Output, Tamper::Key] {
            assert!(
                chained(&module, &tracer, hops, tamper).is_err(),
                "a verifier given another {tamper:?} accepts the proof"
            );
        }
    }
}

/// The circuit traced from the reference secret-key encryption is the one an encryption of a backend satisfies:
/// at ranks 1 and 2, with a plaintext the prover hides or the verifier holds, the captured encryption writes the
/// ciphertext the encryption of `NTT4x30Portable` writes from the same sources, and the proof of the traced circuit
/// from the plaintext, the ciphertext and what the run left in a trace, its seed included, verifies under the
/// anchor to the secret key, whatever the proof system, what the trace keeps and what the oracle asks for. It is
/// refused:
///
/// - by a verifier given a ciphertext with one coefficient changed, of its body or of its mask;
/// - under an anchor to another secret key than the one the ciphertext is encrypted under;
/// - under an anchor that states another Hamming weight than the secret key has: the anchor itself is refused.
#[test]
fn the_traced_encryption_is_proven_on_a_run() {
    let (n, base2k): (usize, usize) = (64, 12);
    let tracer: Module<Tracer> = Module::<Tracer>::with_prng::<Poseidon2>(n as u64);
    let module: Module<BE> = Module::<BE>::with_prng::<Poseidon2>(n as u64);
    // Include draws that exceed the signed k-bit range before the body is rounded.
    for (rank, pt_bound, k, pt_k) in [
        (1usize, Some(128u64), 4 * base2k + 1, 2 * base2k + 1),
        (2, None, 4 * base2k + 1, 2 * base2k + 1),
        (1, None, 1, 1),
        (2, None, 2, 2),
    ] {
        let glwe_infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let pt_infos = GLWEPlaintextLayout {
            n: n.into(),
            base2k: base2k.into(),
            k: pt_k.into(),
        };
        let Traced { circuit, rounds } = traced_encryption(&tracer, &glwe_infos, &pt_infos, pt_bound);

        let (sk, sk_prepared, pt): Encrypted = encrypted(&module, rank, &pt_infos);

        let encrypt = |res: &mut Ct, run: &dyn Fn(&mut Ct, &mut Source, &mut Source)| {
            run(res, &mut module.source([2; 32]), &mut module.source([3; 32]))
        };
        let mut plain: Ct = module.glwe_alloc_from_infos(&glwe_infos);
        encrypt(&mut plain, &|res, source_xe, source_xa| {
            let mut scratch: ScratchOwned<BE> =
                ScratchOwned::alloc(GLWEEncryptSk::<BE, Rg>::glwe_encrypt_sk_tmp_bytes(&module, &glwe_infos));
            module.glwe_encrypt_sk(res, &pt, &sk_prepared, source_xe, source_xa, &mut scratch.borrow());
        });
        let mut ct: Ct = module.glwe_alloc_from_infos(&glwe_infos);
        let traces: [Trace<BE, Rg>; 3] = traces(&module, &circuit, &rounds, |captured| {
            encrypt(&mut ct, &|res, source_xe, source_xa| {
                let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                    GLWEEncryptSk::<Capturing<BE>, Rg>::glwe_encrypt_sk_tmp_bytes(captured, &glwe_infos),
                );
                captured.glwe_encrypt_sk(
                    &mut Captured::new(res),
                    &Captured::new(&pt),
                    &CapturedSecret::new(GLWESecretPreparedToBackendRef::<BE, Rg>::to_backend_ref(&sk_prepared)),
                    source_xe,
                    source_xa,
                    &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                );
            });
            assert!(ct.data() == plain.data(), "a captured encryption is not the encryption");
        });

        // The column of every operand value the prover or the verifier holds: the plaintext and the ciphertext.
        let (pt_data, ct_data): (&VecZnx<Buf, i64, Rg>, &VecZnx<Buf, i64, Rg>) = (pt.data(), ct.data());
        let column = |value: usize| -> Option<(VecZnxBackendRef<'_, BE, Rg>, usize)> {
            let operand = circuit
                .operands()
                .iter()
                .find(|operand| (operand.start..operand.start + operand.cols).contains(&value))?;
            let col: usize = value - operand.start;
            match operand.role {
                CircuitOperandRole::Plaintext => Some((vec_znx_backend_ref::<BE, Rg>(pt_data), col)),
                CircuitOperandRole::Output => Some((vec_znx_backend_ref::<BE, Rg>(ct_data), col)),
                _ => None,
            }
        };
        let honest: Vec<Anchored<'_>> = anchored(&[&sk]);
        assert_eq!(verdict(&module, &circuit, &traces, &column, &honest, None, None), Ok(()));
        for col in 0..2 {
            let output: usize = circuit.column(CircuitOperandRole::Output, 0, col);
            assert_eq!(
                verdict(&module, &circuit, &traces, &column, &honest, Some(output), None),
                Err(VHEError::Rejected),
                "column {col} of the ciphertext"
            );
        }
        let mut other: GLWESecret<Buf, i64, Rg> = module.glwe_secret_alloc(rank.into());
        module.glwe_secret_fill_ternary_hw(&mut other, n / 2, &mut module.source([4; 32]));
        assert_eq!(
            verdict(&module, &circuit, &traces, &column, &anchored(&[&other]), None, None),
            Err(VHEError::Rejected)
        );
        let mut heavier: Vec<Anchored<'_>> = anchored(&[&sk]);
        heavier[0].1 = AnchorLaw::Secret(Distribution::TernaryFixed(n / 2 + 1));
        assert_eq!(
            verdict(&module, &circuit, &traces, &column, &heavier, None, None),
            Err(VHEError::Rejected)
        );
    }
}

/// A secret key of weight `n / 2` per column, prepared, and the plaintext an encryption under it is proven on.
type Encrypted = (
    GLWESecret<Buf, i64, Rg>,
    GLWESecretPrepared<Buf, BE, Rg>,
    GLWEPlaintext<Buf, i64, Rg>,
);

/// The operands of an encryption at rank `rank` of a plaintext of layout `pt_infos`: one unit of its precision at
/// each coefficient, within the bound of a hidden one.
fn encrypted(module: &Module<BE>, rank: usize, pt_infos: &GLWEPlaintextLayout) -> Encrypted {
    let (n, base2k): (usize, usize) = (module.n(), pt_infos.base2k.into());
    let mut sk: GLWESecret<Buf, i64, Rg> = module.glwe_secret_alloc(rank.into());
    module.glwe_secret_fill_ternary_hw(&mut sk, n / 2, &mut module.source([1; 32]));
    let mut sk_prepared: GLWESecretPrepared<Buf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
    module.glwe_secret_prepare(&mut sk_prepared, &sk);
    let mut pt: GLWEPlaintext<Buf, i64, Rg> = module.glwe_plaintext_alloc_from_infos(pt_infos);
    let (k, size): (usize, usize) = (pt_infos.k.into(), pt.data().size());
    pt.data_mut().at_mut(0, size - 1).fill(-(1i64 << (size * base2k - k)));
    (sk, sk_prepared, pt)
}

/// The reference encryption with coins is proven on a run by the proof system `P`, at `params`: the session states
/// the coins of the block once it holds the plaintext it hides, the encryption draws its mask from their tag and
/// its noise from their seed, and the proof verifies under the sequence number the verifier expects. The mask of
/// the ciphertext is what a source of the tag draws, column by column, and the tag is a function of the sequence
/// number. It is refused:
///
/// - by a verifier that expects another sequence number, as a proof of another chain;
/// - when the encryption draws its noise from another seed than the one of its coins, though the trace holds the
///   seeds of that noise;
/// - when the encryption draws its mask from another seed than the tag of its coins.
fn encryption_with_coins_is_proven<P: VHETestProver<BE, Rg>>(params: &P::Params) {
    let (n, base2k): (usize, usize) = (64, 12);
    let tracer: Module<Tracer> = Module::<Tracer>::with_prng::<Poseidon2>(n as u64);
    let module: Module<BE> = Module::<BE>::with_prng::<Poseidon2>(n as u64);
    for (rank, pt_bound) in [(1usize, Some(128u64)), (2, None)] {
        let glwe_infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: (base2k * 4 + 1).into(),
            rank: rank.into(),
        };
        let pt_infos = GLWEPlaintextLayout {
            n: n.into(),
            base2k: base2k.into(),
            k: (base2k * 2 + 1).into(),
        };
        let Traced { circuit, rounds } = traced_encryption(&tracer, &glwe_infos, &pt_infos, pt_bound);

        let (sk, sk_prepared, pt): Encrypted = encrypted(&module, rank, &pt_infos);

        let run = |captured: &Module<Capturing<BE>>, source_xe: &mut Source, source_xa: &mut Source| {
            let mut ct: Ct = module.glwe_alloc_from_infos(&glwe_infos);
            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                GLWEEncryptSk::<Capturing<BE>, Rg>::glwe_encrypt_sk_tmp_bytes(captured, &glwe_infos),
            );
            captured.glwe_encrypt_sk(
                &mut Captured::new(&mut ct),
                &Captured::new(&pt),
                &CapturedSecret::new(GLWESecretPreparedToBackendRef::<BE, Rg>::to_backend_ref(&sk_prepared)),
                source_xe,
                source_xa,
                &mut scratch.borrow().into_backend::<Capturing<BE>>(),
            );
            columns_of(&module, &vec_znx_backend_ref::<BE, Rg>(ct.data()))
        };
        let pt_data: &VecZnx<Buf, i64, Rg> = pt.data();
        let operands = |value: usize| -> Option<(VecZnxBackendRef<'_, BE, Rg>, usize)> {
            let plaintext = circuit
                .operands()
                .iter()
                .find(|operand| operand.role == CircuitOperandRole::Plaintext)?;
            (plaintext.start..plaintext.start + plaintext.cols)
                .contains(&value)
                .then(|| (vec_znx_backend_ref::<BE, Rg>(pt_data), value - plaintext.start))
        };
        let secrets: Vec<Anchored<'_>> = anchored(&[&sk]);
        let stated = |coins: [(usize, u64); 2], other: [Option<[u8; 32]>; 2]| {
            coined_verdict_as::<P>(params, &module, &circuit, &rounds, &operands, &secrets, coins, other, &run)
        };

        let (verdict, tag, ct) = stated([(0, 7); 2], [None; 2]);
        assert_eq!(verdict, Ok(()));
        let mut drawn: Ct = module.glwe_alloc_from_infos(&glwe_infos);
        let mut source_xa: Source = module.public_mask_source((*tag.as_bytes()).into());
        for (col, column) in ct.iter().enumerate().skip(1) {
            module.vec_znx_fill_uniform_source(
                base2k,
                glwe_infos.k.into(),
                &mut vec_znx_backend_mut::<BE, Rg>(drawn.data_mut()),
                col,
                &mut source_xa,
            );
            assert!(
                (0..column.size()).all(|j| column.at(0, j) == drawn.data().at(col, j)),
                "column {col} of the ciphertext is not the draw of the tag"
            );
        }
        assert_eq!(stated([(0, 7); 2], [None; 2]).1, tag);
        assert_ne!(stated([(0, 8); 2], [None; 2]).1, tag);
        assert_eq!(stated([(0, 7), (0, 8)], [None; 2]).0, Err(VHEError::Circuit));
        assert_eq!(stated([(0, 7); 2], [None, Some([9; 32])]).0, Err(VHEError::Rejected));
        assert_eq!(stated([(0, 7); 2], [Some([9; 32]), None]).0, Err(VHEError::Rejected));
    }
}

/// [`encryption_with_coins_is_proven`], by the oracles.
#[test]
fn the_traced_encryption_with_coins_is_proven_on_a_run() {
    encryption_with_coins_is_proven::<VHEOracle<Values>>(&());
    encryption_with_coins_is_proven::<VHEOracle<Sums>>(&());
    encryption_with_coins_is_proven::<VHEOracle<Carries>>(&());
}

/// The secret keys a key is generated under, in the order of the anchors of its circuit.
type SecretKeys<'a> = [&'a GLWESecret<Buf, i64, Rg>];

/// The columns the anchors of a circuit commit to for the secret keys `sks`, each of the distribution of its key.
fn anchored<'a>(sks: &SecretKeys<'a>) -> Vec<Anchored<'a>> {
    let anchored = |sk: &&'a GLWESecret<Buf, i64, Rg>| -> Anchored<'a> {
        (
            ScalarZnxAsVecZnxBackendRef::<BE, Rg>::as_vec_znx_backend(sk.data()),
            AnchorLaw::Secret(*sk.dist()),
        )
    };
    sks.iter().map(anchored).collect()
}

/// The circuit `circuit` of the generation of a key under the secret keys `sks` is the one a generation of a
/// backend satisfies: `generate`, the generation on the capturing backend, writes into `key` the key `plain`,
/// which the generation of `FFT64Portable` wrote from the same sources, and the proof of the circuit from the key
/// and what the run left in a trace, its seeds included, verifies under the anchors to the secret keys, whatever
/// the proof system, what the trace keeps and what the oracle asks for. It is refused:
///
/// - by a verifier given a key with one coefficient changed, of a body or of a mask;
/// - under an anchor to another secret key than one the key was generated under, those of `others`;
/// - when the prover feeds a noise its seed does not draw, within the support of the sampling or past it, with the
///   key that noise yields: every node of the circuit then holds, and the noise alone is not what the circuit
///   states.
///
/// The noise its seed draws, fed the same way, is accepted.
fn key_generation_is_proven<K>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    rounds: &[Option<usize>],
    (mut key, plain): (K, K),
    generate: impl Fn(&Module<Capturing<BE>>, &mut K),
    sks: &SecretKeys<'_>,
    others: &SecretKeys<'_>,
) where
    K: GGLWEToBackendRef<BE, Rg>,
{
    let traces: [Trace<BE, Rg>; 3] = traces(module, circuit, rounds, |captured| {
        generate(captured, &mut key);
        assert!(
            key.to_backend_ref().data() == plain.to_backend_ref().data(),
            "a captured generation is not the generation"
        );
    });

    // The column of every operand value the prover reads or the verifier holds: the secret keys, which the
    // derivation of the gadget plaintexts reads, and the key, stored as rows of `rank_in` ciphertexts.
    let key_view = key.to_backend_ref();
    let key_ref: &MatZnxBackendRef<'_, BE, Rg> = key_view.data();
    let (cols_in, cols_out): (usize, usize) = (key_ref.cols_in(), key_ref.cols_out());
    let column = |value: usize| -> Option<(VecZnxBackendRef<'_, BE, Rg>, usize)> {
        let (index, operand) = circuit
            .operands()
            .iter()
            .enumerate()
            .find(|(_, operand)| (operand.start..operand.start + operand.cols).contains(&value))?;
        let col: usize = value - operand.start;
        match operand.role {
            CircuitOperandRole::Secret => Some((
                ScalarZnxAsVecZnxBackendRef::<BE, Rg>::as_vec_znx_backend(sks[index].data()),
                col,
            )),
            CircuitOperandRole::Output => Some((
                mat_znx_at_backend_ref_from_ref::<BE, Rg>(key_ref, col / cols_out / cols_in, col / cols_out % cols_in),
                col % cols_out,
            )),
            _ => None,
        }
    };
    let honest: Vec<Anchored<'_>> = anchored(sks);
    assert_eq!(verdict(module, circuit, &traces, &column, &honest, None, None), Ok(()));
    for col in 0..2 {
        let output: usize = circuit.column(CircuitOperandRole::Output, 0, col);
        assert_eq!(
            verdict(module, circuit, &traces, &column, &honest, Some(output), None),
            Err(VHEError::Rejected),
            "column {col} of the key"
        );
    }
    for replaced in 0..sks.len() {
        let mut named: Vec<&GLWESecret<Buf, i64, Rg>> = sks.to_vec();
        named[replaced] = others[replaced];
        assert_eq!(
            verdict(module, circuit, &traces, &column, &anchored(&named), None, None),
            Err(VHEError::Rejected),
            "anchor {replaced} to another secret key"
        );
    }

    // The noise of the first ciphertext generated, row 0 of ciphertext 0, as its seed draws it, and its body.
    let noise: usize = circuit.column(CircuitOperandRole::Noise, 0, 0);
    let body: usize = circuit.column(CircuitOperandRole::Output, 0, 0);
    let CircuitValueLayout { n, base2k, size } = circuit.values()[noise].layout;
    let CircuitValueKind::Sampled { eta, k, .. } = circuit.values()[noise].kind else {
        unreachable!("a noise operand is sampled")
    };
    let mut drawn: VecZnx<Buf, i64, Rg> = module.vec_znx_alloc(n, 1, size);
    module.vec_znx_add_noise(
        base2k,
        k,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut drawn),
        0,
        Noise::CenteredBinomial { eta },
        &traces[0].seeds()[0],
    );
    assert_eq!(
        verdict(module, circuit, &traces, &column, &honest, None, Some((noise, &drawn))),
        Ok(())
    );

    // Change the raw draw and apply the same change to the body at its precision.
    let unit: i64 = 1 << (size * base2k - k);
    let first = drawn.at(0, size - 1)[0] / unit;
    let generated = mat_znx_at_backend_ref_from_ref::<BE, Rg>(key_ref, 0, 0);
    // One unit towards zero stays within the support, and the unit past `eta` leaves it.
    let (inside, past): (i64, i64) = (if first > 0 { -1 } else { 1 }, eta as i64 + 1 - first);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.vec_znx_normalize_tmp_bytes());
    let others: [Noisy; 2] = [inside, past].map(|delta| {
        let mut sample = drawn.clone();
        sample.at_mut(0, size - 1)[0] += delta * unit;
        let mut body: VecZnx<Buf, i64, Rg> = module.vec_znx_alloc(n, 1, size);
        module.vec_znx_copy(&mut vec_znx_backend_mut::<BE, Rg>(&mut body), 0, &generated, 0);
        body.at_mut(0, size - 1)[0] += delta * unit;
        module.vec_znx_normalize_assign(
            base2k,
            k,
            0,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut body),
            0,
            &mut scratch.borrow(),
        );
        (sample, body)
    });
    let verdicts = |(other_noise, other_body): &Noisy| {
        let other_column = |value: usize| -> Option<(VecZnxBackendRef<'_, BE, Rg>, usize)> {
            match value == body {
                true => Some((vec_znx_backend_ref::<BE, Rg>(other_body), 0)),
                false => column(value),
            }
        };
        let fed = Some((noise, other_noise));
        verdict(module, circuit, &traces, &other_column, &honest, None, fed)
    };
    for other in &others {
        assert_eq!(verdicts(other), Err(VHEError::Rejected));
    }
}

/// A switching key generated under secret keys of half its degree is proven on a run, as
/// [`key_generation_is_proven`] states it: the traced circuit includes the secret keys in the ring of the key, and
/// their anchors are at their own degree.
#[test]
fn a_switching_key_from_secret_keys_of_a_smaller_degree_is_proven_on_a_run() {
    let (n, base2k): (usize, usize) = (64, 12);
    let d: usize = n / 2;
    let tracer: Module<Tracer> = Module::<Tracer>::with_prng::<Poseidon2>(n as u64);
    let module: Module<BE> = Module::<BE>::with_prng::<Poseidon2>(n as u64);
    for (generated, key_infos) in generated_keys(n, base2k)
        .into_iter()
        .filter(|(generated, _)| *generated == GeneratedKey::Switching)
    {
        let Traced { circuit, rounds } = traced_key_generation_at(&tracer, generated, &key_infos, d);
        assert_eq!(circuit.values().iter().map(|value| value.layout.n).max(), Some(n));
        assert_eq!((0..circuit.nodes().len()).map(|i| circuit.node_degree(i)).max(), Some(n));
        let secret = |rank: usize, seed: u8| -> GLWESecret<Buf, i64, Rg> {
            let infos: GLWESecretLayout = GLWESecretLayout {
                n: d.into(),
                rank: rank.into(),
            };
            let mut sk: GLWESecret<Buf, i64, Rg> = module.glwe_secret_alloc_from_infos(&infos);
            module.glwe_secret_fill_ternary_hw(&mut sk, d / 2, &mut module.source([seed; 32]));
            sk
        };
        let (rank_in, rank_out): (usize, usize) = (key_infos.rank_in.into(), key_infos.rank_out.into());
        let (sk_in, sk_out) = (secret(rank_in, 1), secret(rank_out, 2));
        let (other_in, other_out) = (secret(rank_in, 3), secret(rank_out, 4));
        let sources = || (module.source([5; 32]), module.source([6; 32]));
        type Key = GLWESwitchingKey<Buf, i64, Rg>;
        let alloc = || -> Key { module.glwe_switching_key_alloc_from_infos(&key_infos) };
        let (mut plain, (mut source_xe, mut source_xa)) = (alloc(), sources());
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            GLWESwitchingKeyEncryptSk::<BE, Rg>::glwe_switching_key_encrypt_sk_tmp_bytes(&module, &key_infos),
        );
        module.glwe_switching_key_encrypt_sk(
            &mut plain,
            &sk_in,
            &sk_out,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        let generate = |captured: &Module<Capturing<BE>>, key: &mut Key| {
            let (mut source_xe, mut source_xa) = sources();
            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                GLWESwitchingKeyEncryptSk::<Capturing<BE>, Rg>::glwe_switching_key_encrypt_sk_tmp_bytes(captured, &key_infos),
            );
            captured.glwe_switching_key_encrypt_sk(
                key,
                &sk_in,
                &sk_out,
                &mut source_xe,
                &mut source_xa,
                &mut scratch.borrow().into_backend::<Capturing<BE>>(),
            );
        };
        key_generation_is_proven(
            &module,
            &circuit,
            &rounds,
            (alloc(), plain),
            generate,
            &[&sk_in, &sk_out],
            &[&other_in, &other_out],
        );
    }
}

/// The circuits written by hand for the generation under secret keys of a switching key, of an automorphism key
/// and of a tensor key are proven on a run, on every layout of [`generated_keys`], as
/// [`key_generation_is_proven`] states it.
#[test]
fn the_key_generations_are_proven_on_a_run() {
    let (n, base2k): (usize, usize) = (64, 12);
    let tracer: Module<Tracer> = Module::<Tracer>::with_prng::<Poseidon2>(n as u64);
    let module: Module<BE> = Module::<BE>::with_prng::<Poseidon2>(n as u64);
    for (generated, key_infos) in generated_keys(n, base2k) {
        let circuit: Circuit<Rg> = written_key_generation(generated, &key_infos, module.prng());
        let Traced { rounds, .. } = traced_key_generation(&tracer, generated, &key_infos);
        let secret = |rank: usize, seed: u8| -> GLWESecret<Buf, i64, Rg> {
            let mut sk: GLWESecret<Buf, i64, Rg> = module.glwe_secret_alloc(rank.into());
            module.glwe_secret_fill_ternary_hw(&mut sk, n / 2, &mut module.source([seed; 32]));
            sk
        };
        let (rank_in, rank_out): (usize, usize) = (key_infos.rank_in.into(), key_infos.rank_out.into());
        let (sk_in, sk_out) = (secret(rank_in, 1), secret(rank_out, 2));
        let (other_in, other_out) = (secret(rank_in, 3), secret(rank_out, 4));
        let sources = || (module.source([5; 32]), module.source([6; 32]));
        match generated {
            GeneratedKey::Switching => {
                type Key = GLWESwitchingKey<Buf, i64, Rg>;
                let alloc = || -> Key { module.glwe_switching_key_alloc_from_infos(&key_infos) };
                let (mut plain, (mut source_xe, mut source_xa)) = (alloc(), sources());
                let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                    GLWESwitchingKeyEncryptSk::<BE, Rg>::glwe_switching_key_encrypt_sk_tmp_bytes(&module, &key_infos),
                );
                module.glwe_switching_key_encrypt_sk(
                    &mut plain,
                    &sk_in,
                    &sk_out,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch.borrow(),
                );
                let generate = |captured: &Module<Capturing<BE>>, key: &mut Key| {
                    let (mut source_xe, mut source_xa) = sources();
                    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                        GLWESwitchingKeyEncryptSk::<Capturing<BE>, Rg>::glwe_switching_key_encrypt_sk_tmp_bytes(
                            captured, &key_infos,
                        ),
                    );
                    captured.glwe_switching_key_encrypt_sk(
                        key,
                        &sk_in,
                        &sk_out,
                        &mut source_xe,
                        &mut source_xa,
                        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                    );
                };
                key_generation_is_proven(
                    &module,
                    &circuit,
                    &rounds,
                    (alloc(), plain),
                    generate,
                    &[&sk_in, &sk_out],
                    &[&other_in, &other_out],
                );
            }
            GeneratedKey::Automorphism(p) => {
                type Key = GLWEAutomorphismKey<Buf, i64, Rg>;
                let alloc = || -> Key { module.glwe_automorphism_key_alloc_from_infos(&key_infos) };
                let (mut plain, (mut source_xe, mut source_xa)) = (alloc(), sources());
                let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                    GLWEAutomorphismKeyEncryptSk::<BE, Rg>::glwe_automorphism_key_encrypt_sk_tmp_bytes(&module, &key_infos),
                );
                module.glwe_automorphism_key_encrypt_sk(
                    &mut plain,
                    p,
                    &sk_out,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch.borrow(),
                );
                let generate = |captured: &Module<Capturing<BE>>, key: &mut Key| {
                    let (mut source_xe, mut source_xa) = sources();
                    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                        GLWEAutomorphismKeyEncryptSk::<Capturing<BE>, Rg>::glwe_automorphism_key_encrypt_sk_tmp_bytes(
                            captured, &key_infos,
                        ),
                    );
                    captured.glwe_automorphism_key_encrypt_sk(
                        key,
                        p,
                        &sk_out,
                        &mut source_xe,
                        &mut source_xa,
                        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                    );
                };
                key_generation_is_proven(
                    &module,
                    &circuit,
                    &rounds,
                    (alloc(), plain),
                    generate,
                    &[&sk_out],
                    &[&other_out],
                );
            }
            GeneratedKey::Tensor => {
                type Key = GLWETensorKey<Buf, i64, Rg>;
                let alloc = || -> Key { module.glwe_tensor_key_alloc_from_infos(&key_infos) };
                let (mut plain, (mut source_xe, mut source_xa)) = (alloc(), sources());
                let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                    GLWETensorKeyEncryptSk::<BE, Rg>::glwe_tensor_key_encrypt_sk_tmp_bytes(&module, &key_infos),
                );
                module.glwe_tensor_key_encrypt_sk(&mut plain, &sk_out, &mut source_xe, &mut source_xa, &mut scratch.borrow());
                let generate = |captured: &Module<Capturing<BE>>, key: &mut Key| {
                    let (mut source_xe, mut source_xa) = sources();
                    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                        GLWETensorKeyEncryptSk::<Capturing<BE>, Rg>::glwe_tensor_key_encrypt_sk_tmp_bytes(captured, &key_infos),
                    );
                    captured.glwe_tensor_key_encrypt_sk(
                        key,
                        &sk_out,
                        &mut source_xe,
                        &mut source_xa,
                        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                    );
                };
                key_generation_is_proven(
                    &module,
                    &circuit,
                    &rounds,
                    (alloc(), plain),
                    generate,
                    &[&sk_out],
                    &[&other_out],
                );
            }
        }
    }
}

/// The generation of a key with coins is proven on a run by the proof system `P`, at `params`: `generate`, the
/// generation under the secret keys `sks` on the capturing backend, draws its masks from the tag of the coins of
/// the block and its noise from their seed, and the proof verifies, whichever secret key of the chain the coins
/// derive from, each giving another tag. It is refused:
///
/// - by a verifier that expects coins derived from another secret key, as a proof of another chain;
/// - when the generation draws its noise from another seed than the one of its coins, or its masks from another
///   seed than their tag.
fn key_generation_with_coins_is_proven<P: VHETestProver<BE, Rg>, K: GGLWEToBackendRef<BE, Rg>>(
    params: &P::Params,
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    rounds: &[Option<usize>],
    generate: CoinedRun<'_, K>,
    sks: &SecretKeys<'_>,
) {
    // The key is stored as rows of `rank_in` ciphertexts, and is the output of the run in that order.
    let run = |captured: &Module<Capturing<BE>>, source_xe: &mut Source, source_xa: &mut Source| {
        let key: K = generate(captured, source_xe, source_xa);
        let view = key.to_backend_ref();
        let data: &MatZnxBackendRef<'_, BE, Rg> = view.data();
        let ciphertexts = (0..data.rows()).flat_map(|row| (0..data.cols_in()).map(move |col_in| (row, col_in)));
        ciphertexts
            .flat_map(|(row, col_in)| columns_of(module, &mat_znx_at_backend_ref_from_ref::<BE, Rg>(data, row, col_in)))
            .collect::<Vec<_>>()
    };
    let operands = |value: usize| -> Option<(VecZnxBackendRef<'_, BE, Rg>, usize)> {
        let mut operands = circuit.operands().iter().enumerate();
        let (index, operand) = operands.find(|(_, operand)| (operand.start..operand.start + operand.cols).contains(&value))?;
        (operand.role == CircuitOperandRole::Secret).then(|| {
            (
                ScalarZnxAsVecZnxBackendRef::<BE, Rg>::as_vec_znx_backend(sks[index].data()),
                value - operand.start,
            )
        })
    };
    let secrets: Vec<Anchored<'_>> = anchored(sks);
    let stated = |coins: [(usize, u64); 2], other: [Option<[u8; 32]>; 2]| {
        let (verdict, tag, _) = coined_verdict_as::<P>(params, module, circuit, rounds, &operands, &secrets, coins, other, &run);
        (verdict, tag)
    };

    let mut tags: Vec<PublicSeed> = Vec::new();
    for secret in 0..sks.len() {
        let (verdict, tag) = stated([(secret, 7); 2], [None; 2]);
        assert_eq!(verdict, Ok(()), "coins derived from a secret key");
        assert!(!tags.contains(&tag), "two secret keys give one tag");
        tags.push(tag);
        assert_eq!(stated([(secret, 7); 2], [None, Some([9; 32])]).0, Err(VHEError::Rejected));
        assert_eq!(stated([(secret, 7); 2], [Some([9; 32]), None]).0, Err(VHEError::Rejected));
        let other: usize = (secret + 1) % sks.len();
        if other != secret {
            assert_eq!(stated([(secret, 7), (other, 7)], [None; 2]).0, Err(VHEError::Circuit));
        }
    }
}

/// The generations under secret keys of a switching key, of an automorphism key and of a tensor key, with coins,
/// are proven on a run by the oracle, as [`key_generation_with_coins_is_proven`]
/// states it, on layouts of [`generated_keys`].
#[test]
fn the_key_generations_with_coins_are_proven_on_a_run() {
    fn proven<K: GGLWEToBackendRef<BE, Rg>>(
        module: &Module<BE>,
        circuit: &Circuit<Rg>,
        rounds: &[Option<usize>],
        generate: CoinedRun<'_, K>,
        sks: &SecretKeys<'_>,
    ) {
        key_generation_with_coins_is_proven::<VHEOracle<Sums>, K>(&(), module, circuit, rounds, generate, sks);
    }

    let (n, base2k): (usize, usize) = (64, 12);
    let tracer: Module<Tracer> = Module::<Tracer>::with_prng::<Poseidon2>(n as u64);
    let module: Module<BE> = Module::<BE>::with_prng::<Poseidon2>(n as u64);
    for (generated, key_infos) in generated_keys(n, base2k) {
        let circuit: Circuit<Rg> = written_key_generation(generated, &key_infos, module.prng());
        let Traced { rounds, .. } = traced_key_generation(&tracer, generated, &key_infos);
        let secret = |rank: usize, seed: u8| -> GLWESecret<Buf, i64, Rg> {
            let mut sk: GLWESecret<Buf, i64, Rg> = module.glwe_secret_alloc(rank.into());
            module.glwe_secret_fill_ternary_hw(&mut sk, n / 2, &mut module.source([seed; 32]));
            sk
        };
        let (sk_in, sk_out) = (secret(key_infos.rank_in.into(), 1), secret(key_infos.rank_out.into(), 2));
        match generated {
            GeneratedKey::Switching => {
                type Key = GLWESwitchingKey<Buf, i64, Rg>;
                let generate = |captured: &Module<Capturing<BE>>, source_xe: &mut Source, source_xa: &mut Source| -> Key {
                    let mut key: Key = module.glwe_switching_key_alloc_from_infos(&key_infos);
                    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                        GLWESwitchingKeyEncryptSk::<Capturing<BE>, Rg>::glwe_switching_key_encrypt_sk_tmp_bytes(
                            captured, &key_infos,
                        ),
                    );
                    captured.glwe_switching_key_encrypt_sk(
                        &mut key,
                        &sk_in,
                        &sk_out,
                        source_xe,
                        source_xa,
                        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                    );
                    key
                };
                proven(&module, &circuit, &rounds, &generate, &[&sk_in, &sk_out]);
            }
            GeneratedKey::Automorphism(p) => {
                type Key = GLWEAutomorphismKey<Buf, i64, Rg>;
                let generate = |captured: &Module<Capturing<BE>>, source_xe: &mut Source, source_xa: &mut Source| -> Key {
                    let mut key: Key = module.glwe_automorphism_key_alloc_from_infos(&key_infos);
                    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                        GLWEAutomorphismKeyEncryptSk::<Capturing<BE>, Rg>::glwe_automorphism_key_encrypt_sk_tmp_bytes(
                            captured, &key_infos,
                        ),
                    );
                    captured.glwe_automorphism_key_encrypt_sk(
                        &mut key,
                        p,
                        &sk_out,
                        source_xe,
                        source_xa,
                        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                    );
                    key
                };
                proven(&module, &circuit, &rounds, &generate, &[&sk_out]);
            }
            GeneratedKey::Tensor => {
                type Key = GLWETensorKey<Buf, i64, Rg>;
                let generate = |captured: &Module<Capturing<BE>>, source_xe: &mut Source, source_xa: &mut Source| -> Key {
                    let mut key: Key = module.glwe_tensor_key_alloc_from_infos(&key_infos);
                    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                        GLWETensorKeyEncryptSk::<Capturing<BE>, Rg>::glwe_tensor_key_encrypt_sk_tmp_bytes(captured, &key_infos),
                    );
                    captured.glwe_tensor_key_encrypt_sk(
                        &mut key,
                        &sk_out,
                        source_xe,
                        source_xa,
                        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                    );
                    key
                };
                proven(&module, &circuit, &rounds, &generate, &[&sk_out]);
            }
        }
    }
}

/// Limbs of the operands of [`program`].
const SIZE: usize = 3;

/// The limbs of each operand of [`program`], its inputs `a`, `b`, `c`, `d`, `e` and `s` then its outputs.
const SIZES: [usize; 10] = [SIZE, SIZE - 1, SIZE, SIZE, 2, 1, SIZE, 4, SIZE, SIZE];

/// The inputs among the operands of [`program`].
const INPUTS: usize = 6;

/// A computation written once, for any backend, over the operands `x` of limbs [`SIZES`]:
///
/// ```text
/// t       = tau_5(X^3 * (a + b)) - c                    b of fewer limbs than a
/// linear  = canon(2^-5 * t)
/// placed  = canon(b on limbs 0..2, e on limbs 2..4)     a value read below limb 0 of the sum
/// wide    = canon(t)                                    from wide words, with no product
/// product = canon((X^2 * linear) * (X^7 * s) + d)       from wide words
/// ```
///
/// On [`Tracer`] it renders its circuit, and on a backend that computes it writes the values of that circuit.
fn program<B>(module: &Module<B>, base2k: usize, x: &mut [VecZnx<B::OwnedBuf, i64, Rg>])
where
    B: Backend<ZnxWord = i64>
        + HalVecZnxImpl<Rg>
        + HalVecZnxMonomialImpl
        + HalVecZnxBigImpl<Rg>
        + HalVecZnxDftImpl<Rg>
        + HalSvpImpl<Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let n: usize = x[0].n();
    let k: usize = SIZE * base2k;
    let (inputs, outputs) = x.split_at_mut(INPUTS);
    let [a, b, c, d, e, s] = inputs else { unreachable!() };
    let [linear, placed, wide, product] = outputs else {
        unreachable!()
    };
    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(1 << 20);
    let scratch = &mut scratch.borrow();
    let small = |size: usize| -> VecZnx<B::OwnedBuf, i64, Rg> { module.vec_znx_alloc(n, 1, size) };
    let (r, m) = (vec_znx_backend_ref::<B, Rg>, vec_znx_backend_mut::<B, Rg>);

    let (mut sum, mut t) = (small(SIZE), small(SIZE));
    B::vec_znx_add(module, &mut m(&mut sum), 0, &r(a), 0, &r(b), 0);
    B::vec_znx_rotate_assign(module, 3, &mut m(&mut sum), 0, scratch);
    B::vec_znx_automorphism(module, 5, &mut m(&mut t), 0, &r(&sum), 0);
    B::vec_znx_sub_assign(module, &mut m(&mut t), 0, &r(c), 0);
    B::vec_znx_normalize(module, &mut m(linear), base2k, k, -5, 0, &r(&t), base2k, 0, scratch);

    let mut w = small(4);
    B::vec_znx_copy(module, &mut m(&mut w).window_limbs(0, 1, 2), 0, &r(b), 0);
    B::vec_znx_copy(module, &mut m(&mut w).window_limbs(2, 1, 2), 0, &r(e), 0);
    B::vec_znx_normalize(module, &mut m(placed), base2k, 4 * base2k, 0, 0, &r(&w), base2k, 0, scratch);

    let mut big = module.vec_znx_big_alloc::<Rg>(n, 1, SIZE);
    B::vec_znx_big_from_small(&mut big.to_backend_mut(), 0, &r(&t), 0);
    B::vec_znx_big_normalize(
        module,
        &mut m(wide),
        base2k,
        k,
        0,
        0,
        &big.to_backend_ref(),
        base2k,
        0,
        None,
        scratch,
    );

    let (mut rotated, mut turned) = (small(SIZE), small(1));
    B::vec_znx_rotate(module, 2, &mut m(&mut rotated), 0, &r(linear), 0);
    B::vec_znx_rotate(module, 7, &mut m(&mut turned), 0, &r(s), 0);
    let mut prepared = module.svp_ppol_alloc::<Rg>(n, 1, PrepareHint::Reuse);
    let scalar = VecZnxAsScalarBackendRef::<B, Rg>::as_scalar_znx_backend_ref(&turned, 0, 0);
    B::svp_ppol_prepare(module, &mut prepared.to_backend_mut(), 0, &scalar, 0);
    let (mut dft, mut dft_product) = (
        module.vec_znx_dft_alloc::<Rg>(n, 1, SIZE),
        module.vec_znx_dft_alloc::<Rg>(n, 1, SIZE),
    );
    B::vec_znx_dft_apply(module, 1, 0, &mut dft.to_backend_mut(), 0, &r(&rotated), 0);
    B::svp_apply_dft_to_dft(
        module,
        &mut dft_product.to_backend_mut(),
        0,
        &prepared.to_backend_ref(),
        0,
        &dft.to_backend_ref(),
        0,
    );
    B::vec_znx_idft_apply(
        module,
        &mut big.to_backend_mut(),
        0,
        &dft_product.to_backend_ref(),
        0,
        scratch,
    );
    B::vec_znx_big_add_small_assign(module, &mut big.to_backend_mut(), 0, &r(d), 0);
    B::vec_znx_big_normalize(
        module,
        &mut m(product),
        base2k,
        k,
        0,
        0,
        &big.to_backend_ref(),
        base2k,
        0,
        None,
        scratch,
    );
}

/// A computation written once runs on the tracer, which renders its circuit, and on the capturing backend of
/// `NTT4x30Portable`, which writes its values and fills a trace as the tracer scheduled it: the trace, with the
/// operands, is a proof of the traced circuit that verifies, whatever the trace keeps and the proof system asks
/// for. A verifier given another value for any output refuses it.
///
/// The computation adds a shorter vector, rotates, applies an automorphism to what it rotated, writes a window of
/// limbs, rounds a sum on wide words that has no product, and rounds a product of two rotated factors with an addend.
#[test]
fn a_computation_written_once_is_traced_then_proven() {
    let (n, base2k): (usize, usize) = (64, 12);
    let tracer: Module<Tracer> = <Tracer as HalModuleImpl>::new(n as u64);
    tracer.begin();
    let mut symbols: Vec<VecZnx<<Tracer as Backend>::OwnedBuf, i64, Rg>> =
        SIZES.iter().map(|&size| tracer.vec_znx_alloc(n, 1, size)).collect();
    for input in &mut symbols[..INPUTS] {
        let mut view = vec_znx_backend_mut::<Tracer, Rg>(input);
        tracer.declare_vec_znx(CircuitOperandRole::Input, Holder::Public, base2k, &mut view, 0..1);
    }
    program(&tracer, base2k, &mut symbols);
    let outputs: Vec<_> = symbols[INPUTS..]
        .iter()
        .map(|output| Output::vec_znx(&vec_znx_backend_ref::<Tracer, Rg>(output), base2k, 0..1))
        .collect();
    let Traced { circuit, rounds } = tracer.end::<Rg>(&outputs);
    // The sum without a product has no place in a trace, and the product the first.
    assert_eq!(rounds, [None, Some(0)]);
    assert_eq!((circuit.nodes().len(), circuit.products().len()), (4, 1));

    let module: Module<BE> = Module::<BE>::new(n as u64);
    let mut source: Source = module.source([11; 32]);
    let mut values: Vec<VecZnx<Buf, i64, Rg>> = SIZES.iter().map(|&size| module.vec_znx_alloc(n, 1, size)).collect();
    for (input, &size) in values[..INPUTS].iter_mut().zip(&SIZES) {
        for j in 0..size {
            fill(input.at_mut(0, j), j, base2k, size * base2k, &mut source);
        }
    }
    let traces: [Trace<BE, Rg>; 3] = traces(&module, &circuit, &rounds, |captured| program(captured, base2k, &mut values));

    // The operands of the circuit are those of the program, in order.
    let column = |value: usize| -> Option<(VecZnxBackendRef<'_, BE, Rg>, usize)> {
        let operand: usize = circuit
            .operands()
            .iter()
            .position(|operand| (operand.start..operand.start + operand.cols).contains(&value))?;
        Some((vec_znx_backend_ref::<BE, Rg>(&values[operand]), 0))
    };
    assert_eq!(verdict(&module, &circuit, &traces, &column, &[], None, None), Ok(()));
    for output in 0..SIZES.len() - INPUTS {
        let value: usize = circuit.column(CircuitOperandRole::Output, output, 0);
        assert_eq!(
            verdict(&module, &circuit, &traces, &column, &[], Some(value), None),
            Err(VHEError::Rejected),
            "output {output}"
        );
    }
}

/// Limbs of the operands of [`convolution_program`], its inputs `a` and `b` then its output.
const CNV_SIZES: [usize; 3] = [SIZE, 2, SIZE + 1];

/// A convolution written once, for any backend, over the operands `x` of limbs [`CNV_SIZES`]:
///
/// ```text
/// product = canon(window(a * tau_5(b), 1) + window(a * b, 2))      from wide words
/// ```
///
/// where `window(p, o)` is the limb window of the convolution of the limbs of `p` from limb `o`, as `cnv_apply_dft`
/// and the `cnv_apply_dft_add` it composes write it.
fn convolution_program<B>(
    module: &Module<B>,
    base2k: usize,
    x: &mut [VecZnx<B::OwnedBuf, i64, Rg>],
    c: &VecZnx<B::OwnedBuf, i64, Rg>,
) where
    B: Backend<ZnxWord = i64> + HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxDftImpl<Rg> + HalCnvImpl<Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let n: usize = x[0].n();
    let [a, b, product, scalar] = x else { unreachable!() };
    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(1 << 20);
    let scratch = &mut scratch.borrow();
    let (r, m) = (vec_znx_backend_ref::<B, Rg>, vec_znx_backend_mut::<B, Rg>);
    let size: usize = CNV_SIZES[2];
    let mut left = module.cnv_pvec_left_alloc::<Rg>(n, 1, CNV_SIZES[0], PrepareHint::Reuse);
    let mut right = module.cnv_pvec_right_alloc::<Rg>(n, 1, CNV_SIZES[1], PrepareHint::Reuse);
    B::cnv_pvec_left_prepare(module, &mut left.to_backend_mut(), &r(a), scratch);
    B::cnv_pvec_right_prepare(module, &mut right.to_backend_mut(), &r(b), scratch);
    let mut dft = module.vec_znx_dft_alloc::<Rg>(n, 1, size);
    B::cnv_apply_dft(
        module,
        1,
        &mut dft.to_backend_mut(),
        0,
        &left.to_backend_ref(),
        0,
        &right.to_backend_ref(),
        0,
        5,
        scratch,
    );
    B::cnv_apply_dft_add(
        module,
        2,
        &mut dft.to_backend_mut(),
        0,
        &left.to_backend_ref(),
        0,
        &right.to_backend_ref(),
        0,
        1,
        scratch,
    );
    let mut big = module.vec_znx_big_alloc::<Rg>(n, 1, size);
    B::vec_znx_idft_apply(module, &mut big.to_backend_mut(), 0, &dft.to_backend_ref(), 0, scratch);
    let normalize = |out: &mut VecZnx<B::OwnedBuf, i64, Rg>, offset, big: &VecZnxBigOwned<B, Rg>, scratch: &mut _| {
        B::vec_znx_big_normalize(
            module,
            &mut m(out),
            base2k,
            size * base2k,
            offset,
            0,
            &big.to_backend_ref(),
            base2k,
            0,
            None,
            scratch,
        );
    };
    normalize(product, -3, &big, scratch);
    B::cnv_by_const_apply(module, 1, &mut big.to_backend_mut(), 0, &r(a), 0, &r(c), 0, scratch);
    normalize(scalar, -5, &big, scratch);
}

/// A sum of windowed DFT products and a degree-one product at a signed offset, sharing one replay.
#[test]
fn a_traced_convolution_is_proven_on_a_run() {
    let (n, base2k) = (16, 8);
    let [a, b, output] = CNV_SIZES;
    let sizes = [a, b, output, output];
    let tracer = Module::<Tracer>::new(n as u64);
    let mut symbols = sizes.map(|size| tracer.vec_znx_alloc(n, 1, size));
    let mut constant = tracer.vec_znx_alloc(1, 1, 2);
    for (column, role) in symbols[..2]
        .iter_mut()
        .zip([CircuitOperandRole::Input; 2])
        .chain([(&mut constant, CircuitOperandRole::Constant)])
    {
        tracer.declare_vec_znx(
            role,
            Holder::Public,
            base2k,
            &mut vec_znx_backend_mut::<Tracer, Rg>(column),
            0..1,
        );
    }
    convolution_program(&tracer, base2k, &mut symbols, &constant);
    let outputs = symbols[2..]
        .iter()
        .map(|x| Output::vec_znx(&vec_znx_backend_ref::<Tracer, Rg>(x), base2k, 0..1))
        .collect::<Vec<_>>();
    let (Traced { circuit, rounds }, plan) = tracer.end_with_replay::<Rg>(&outputs);
    assert_eq!(rounds, [Some(0), Some(1)]);

    let module = Module::<BE>::new(n as u64);
    let mut random = module.source([13; 32]);
    let mut plain: [VecZnx<Buf, i64, Rg>; 4] = sizes.map(|size| module.vec_znx_alloc(n, 1, size));
    for (input, size) in plain.iter_mut().zip([a, b]) {
        for j in 0..size {
            fill(input.at_mut(0, j), j, base2k, size * base2k, &mut random);
        }
    }
    let mut c = module.vec_znx_alloc(1, 1, 2);
    c.at_mut(0, 0)[0] = 123;
    c.at_mut(0, 1)[0] = -87;
    let inputs = plain.clone();
    convolution_program(&module, base2k, &mut plain, &c);
    for kept in [Rounding::Sum, Rounding::Carry] {
        let mut values = inputs.clone();
        let mut trace = plan.clone().prepare(&circuit, kept, &[]).unwrap().allocate(&module);
        trace.replay(&module, |m| convolution_program(m, base2k, &mut values, &c));
        for (expected, actual) in plain[2..].iter().zip(&values[2..]) {
            assert_eq!(expected.raw(), actual.raw());
        }
        let columns = [&values[0], &values[1], &c, &values[2], &values[3]];
        let read = |v| columns.get(v).map(|a| (vec_znx_backend_ref::<BE, Rg>(*a), 0));
        let verdict = match kept {
            Rounding::Sum => verdict_as::<VHEOracle<Sums>>,
            Rounding::Carry => verdict_as::<VHEOracle<Carries>>,
            _ => unreachable!(),
        };
        assert_eq!(verdict(&(), &module, &circuit, &trace, &read, &[], None, None), Ok(()));
        match kept {
            Rounding::Sum => trace.sum_mut(1).unwrap().at_mut(0, 0)[0] += 1,
            Rounding::Carry => trace.carry_mut(1).unwrap().quotient.0.at_mut(0, 0)[0] ^= 1,
            _ => unreachable!(),
        }
        assert_eq!(
            verdict(&(), &module, &circuit, &trace, &read, &[], None, None),
            Err(VHEError::Rejected)
        );
    }
}

#[cfg(feature = "enable-ckks")]
mod ckks_fixtures;

#[cfg(feature = "enable-ckks")]
mod ckks;

mod bindings;
mod coins;
mod maps;
mod programs;
mod secrets;

#[cfg(feature = "enable-ckks")]
mod paco;

#[cfg(feature = "enable-bin-fhe")]
mod tfhe;

#[test]
fn test_replay_discarded_product() {
    fn run<B>(m: &Module<B>, a: &VecZnx<Buf, i64>, c: &VecZnx<Buf, i64>, out: &mut VecZnx<Buf, i64>, offset: i64)
    where
        B: Backend<OwnedBuf = Buf, ZnxWord = i64> + HalCnvImpl<Rg> + HalVecZnxBigImpl<Rg>,
    {
        let mut big = m.vec_znx_big_alloc::<Rg>(16, 1, 1);
        let mut scratch =
            ScratchOwned::<B>::alloc(B::cnv_by_const_apply_tmp_bytes(m, 0, 1, 1, 1).max(B::vec_znx_big_normalize_tmp_bytes(m)));
        let r = vec_znx_backend_ref::<B, Rg>;
        B::cnv_by_const_apply(m, 0, &mut big.to_backend_mut(), 0, &r(a), 0, &r(c), 0, &mut scratch.borrow());
        B::vec_znx_big_normalize(
            m,
            &mut vec_znx_backend_mut::<B, Rg>(out),
            8,
            8,
            offset,
            0,
            &big.to_backend_ref(),
            8,
            0,
            None,
            &mut scratch.borrow(),
        );
    }
    let m = Module::<BE>::new(16);
    let t = Module::<Tracer>::new(16);
    for offset in [8, 9, 24] {
        let mut a = t.vec_znx_alloc(16, 1, 1);
        let mut c = t.vec_znx_alloc(1, 1, 1);
        let mut out = t.vec_znx_alloc(16, 1, 1);
        for x in [&mut a, &mut c] {
            t.declare_vec_znx(
                CircuitOperandRole::Constant,
                Holder::Public,
                8,
                &mut vec_znx_backend_mut::<Tracer, Rg>(x),
                0..1,
            );
        }
        run(&t, &a, &c, &mut out, offset);
        let (Traced { circuit, .. }, plan) =
            t.end_with_replay::<Rg>(&[Output::vec_znx(&vec_znx_backend_ref::<Tracer, Rg>(&out), 8, 0..1)]);
        assert_eq!(circuit.products(), [0]);
        a.raw_mut().fill(2);
        c.raw_mut().fill(3);
        for kept in KEPT {
            out.raw_mut().fill(1);
            let mut trace = plan.clone().prepare(&circuit, kept, &[]).unwrap().allocate(&m);
            trace.replay(&m, |m| run(m, &a, &c, &mut out, offset));
            assert_eq!(out.raw(), &[0; 16]);
            let columns = [&a, &c, &out];
            let read = |v| columns.get(v).map(|a| (vec_znx_backend_ref::<BE, Rg>(*a), 0));
            let verdict = match kept {
                Rounding::Sum => verdict_as::<VHEOracle<Sums>>,
                Rounding::Carry => verdict_as::<VHEOracle<Carries>>,
                Rounding::Values => verdict_as::<VHEOracle<Values>>,
            };
            verdict(&(), &m, &circuit, &trace, &read, &[], None, None).unwrap();
        }
    }
}

#[test]
fn test_replay_binding_destinations() {
    let m = Module::<BE>::new(16);
    let t = Module::<Tracer>::new(16);
    let mut col = t.vec_znx_alloc(16, 1, 1);
    for role in [EncodedRole::Constant, EncodedRole::Constant, EncodedRole::Plaintext] {
        Tracer::declare_encoded(&t, role, 8, &mut vec_znx_backend_mut::<Tracer, Rg>(&mut col), 0);
    }
    let traced = t.end_chain(&[]);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    for dest in [0, 2] {
        let mut bad = traced.replay.clone();
        bad.plans[0].events[1].value = Some(dest);
        if dest == 2 {
            // Keep each destination unique when checking operand roles.
            bad.plans[0].events[2].value = Some(1);
        }
        assert_eq!(
            bindings.write_encodings(&m, &bad, |_, _| panic!("invalid plan entered the encoder")),
            Err(VHEError::Circuit)
        );
    }
    let mut plan = traced.replay.clone();
    plan.plans.push(plan.plans[0].clone());
    plan.order.extend([1; 3]);
    let chain = CircuitChain::new(
        traced.chain.circuits().to_vec(),
        [traced.chain.blocks(), traced.chain.blocks()].concat(),
    );
    assert_eq!(
        ChainBindings::alloc(&chain).write_encodings(&m, &plan, |_, _| panic!("shared column was bound twice")),
        Err(VHEError::Circuit)
    );
}

#[test]
fn test_replay_uniform_precision() {
    let m = Module::<BE>::new(16);
    let t = Module::<Tracer>::new(16);
    let mut col = t.vec_znx_alloc(16, 1, 1);
    Tracer::vec_znx_fill_uniform_source(
        &t,
        8,
        7,
        &mut vec_znx_backend_mut::<Tracer, Rg>(&mut col),
        0,
        &mut t.source([1; 32]),
    );
    let traced = t.end_chain(&[]);
    let mut bindings = ChainBindings::alloc(&traced.chain);
    let mut bad = traced.replay.clone();
    bad.plans[0].events[0].kind = ColumnEvent::Uniform { base2k: 8, k: 9 };
    assert_eq!(
        bindings.write_encodings(&m, &bad, |_, _| panic!("invalid precision entered the encoder")),
        Err(VHEError::Circuit)
    );
    for k in [7, 8] {
        let result = bindings.write_encodings(&m, &traced.replay, |m, _| {
            Capturing::<BE>::vec_znx_fill_uniform_source(
                m,
                8,
                k,
                &mut vec_znx_backend_mut::<Capturing<BE>, Rg>(&mut col),
                0,
                &mut t.source([1; 32]),
            );
        });
        assert_eq!(result, if k == 7 { Ok(()) } else { Err(VHEError::Circuit) });
    }
}
