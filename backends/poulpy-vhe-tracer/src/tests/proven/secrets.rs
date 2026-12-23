//! Fresh secret draws are either anchored under their distribution or supplied as bounded private values.

use std::fmt::{Debug, Display};

use poulpy_core::layouts::GLWESwitchingKeyLayout;
use poulpy_hal::{
    alloc_aligned,
    api::ScalarZnxFillDistribution,
    layouts::{MAX_RING_DEGREE, ScalarZnx, ScalarZnxToBackendMut},
};
use poulpy_vhe::{AnchorDisclosure, ProverBackend};

use super::*;
use crate::{CoreTracing, SampledSecret};

const N: usize = 16;
const RANK: usize = 2;
const WEIGHT: usize = 5;
const FIXED: Distribution = Distribution::TernaryFixed(WEIGHT);
const DECLARED: Distribution = Distribution::TernaryFixed(N / 2);

type Secret = GLWESecret<Buf, i64, Rg>;
type Key = GLWESwitchingKey<Buf, i64, Rg>;
type Committed<W> = Vec<(Anchor, Opening<VHEOracle<W>>)>;

#[test]
fn test_sampled_secret_disclosure() {
    // Either formatting implementation would make the type parameter of this call ambiguous.
    trait Unformatted<Tag> {
        fn check() {}
    }
    impl<T> Unformatted<()> for T {}
    impl<T: Debug> Unformatted<u8> for T {}
    impl<T: Display> Unformatted<u16> for T {}
    let _ = <SampledSecret<'static, BE> as Unformatted<_>>::check;

    assert_eq!(VHEOracle::<Values>::ANCHOR_DISCLOSURE, AnchorDisclosure::PublicColumns);
}

fn column(sk: &Secret) -> VecZnxBackendRef<'_, BE, Rg> {
    ScalarZnxAsVecZnxBackendRef::<BE, Rg>::as_vec_znx_backend(sk.data())
}

/// Commits to `sk`, if supplied, and to the anchored secrets the run sampled, which `traces` hold. The
/// verifier checks the law of each.
pub(super) fn commit_secrets<W: OracleRounding>(
    m: &Module<BE>,
    traced: &TracedChain,
    traces: &[BlockTrace<BE>],
    sk: Option<&Secret>,
) -> Committed<W> {
    let (prover, verifier) = (Prover::<VHEOracle<W>>::new(&()), Verifier::<VHEOracle<W>>::new(&()));
    let anchors = traced.chain.anchors().iter().enumerate();
    anchors
        .map(|(anchor, operand)| {
            let (layouts, law) = (&operand.layouts, traced.anchor_law(anchor).unwrap());
            let committed = match (anchor, sk) {
                (0, Some(sk)) => commit(&prover, m, layouts, &column(sk), law),
                _ => match traced.sampled_secret(traces, anchor).unwrap() {
                    SampledSecret::Standard(columns) => commit_views(m, &prover, law, &columns, layouts),
                    SampledSecret::Invariant(columns) => commit_views(m, &prover, law, &columns, layouts),
                },
            };
            let mut arena = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(layouts));
            verifier.vhe_anchor_verify(law, &committed.0, layouts, &mut arena).unwrap();
            committed
        })
        .collect()
}

/// The proof of `traces` under `committed`. The prover reads `sk` itself, and the traces give it the secrets of the run.
pub(super) fn prove_secrets<W: OracleRounding>(
    m: &Module<BE>,
    traces: &[BlockTrace<BE>],
    bindings: &ChainBindings<BE>,
    committed: &Committed<W>,
    sk: Option<&Secret>,
) -> Proof {
    let chain = bindings.chain();
    let read = |block, value| match chain.anchored_column(block, value) {
        Some((anchor, col)) => {
            assert_eq!(anchor, 0, "the traces hold the secrets of the run");
            Some(ByRing::Standard((
                column(sk.expect("the caller supplies the declared secret")),
                col,
            )))
        }
        None => bindings.feed(block, value),
    };
    replay_proof(m, &Prover::<VHEOracle<W>>::new(&()), traces, chain, committed, &read)
}

pub(super) fn verify_secrets<W: OracleRounding>(
    m: &Module<BE>,
    bindings: &ChainBindings<BE>,
    committed: &Committed<W>,
    proof: &Proof,
) -> Result<(), VHEError> {
    let anchors: Vec<_> = committed.iter().map(|(anchor, _)| anchor).collect();
    verify_chain::<W>(m, bindings, &anchors, proof)
}

fn infos() -> GLWESecretLayout {
    GLWESecretLayout {
        n: N.into(),
        rank: RANK.into(),
    }
}

fn key_layout(base2k: usize) -> GLWESwitchingKeyLayout {
    GLWESwitchingKeyLayout {
        n: N.into(),
        base2k: base2k.into(),
        dnum: 2usize.into(),
        k_aux: base2k.into(),
        rank_in: RANK.into(),
        rank_out: RANK.into(),
        k_digit: base2k.into(),
        k_offset: 0usize.into(),
    }
}

/// Samples a secret from `dist` and generates two switching keys, from `sk` to it and back, each at a radix of its own.
fn generate<B>(
    m: &Module<B>,
    sk: &Secret,
    dist: Distribution,
    sampled_first: bool,
    [mut secrets, mut noise, mut masks]: [Source; 3],
) -> [Key; 2]
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<B>: GLWESecretSampling<B> + GLWESwitchingKeyEncryptSk<B>,
{
    let mut sampled: Secret = m.glwe_secret_alloc_from_infos(&infos());
    match dist {
        Distribution::TernaryFixed(weight) => m.glwe_secret_fill_ternary_hw(&mut sampled, weight, &mut secrets),
        Distribution::TernaryProb(prob) => m.glwe_secret_fill_ternary_prob(&mut sampled, prob, &mut secrets),
        Distribution::BinaryFixed(weight) => m.glwe_secret_fill_binary_hw(&mut sampled, weight, &mut secrets),
        Distribution::BinaryProb(prob) => m.glwe_secret_fill_binary_prob(&mut sampled, prob, &mut secrets),
        Distribution::BinaryBlock(block) => m.glwe_secret_fill_binary_block(&mut sampled, block, &mut secrets),
        _ => unreachable!("no test samples another distribution"),
    }
    let mut key = |base2k: usize, from: &Secret, to: &Secret| {
        let layout = key_layout(base2k);
        let mut key: Key = m.glwe_switching_key_alloc_from_infos(&layout);
        let mut scratch = ScratchOwned::<B>::alloc(m.glwe_switching_key_encrypt_sk_tmp_bytes(&layout));
        m.glwe_switching_key_encrypt_sk(&mut key, from, to, &mut noise, &mut masks, &mut scratch.borrow());
        key
    };
    if sampled_first {
        [key(12, &sampled, sk), key(8, sk, &sampled)]
    } else {
        [key(8, sk, &sampled), key(12, &sampled, sk)]
    }
}

fn sources<B: Backend>(m: &Module<B>, secret: u8) -> [Source; 3] {
    [secret, 3, 4].map(|seed| m.source([seed; 32]))
}

fn given(m: &Module<BE>) -> Secret {
    let mut sk = m.glwe_secret_alloc_from_infos(&infos());
    m.glwe_secret_fill_ternary_hw(&mut sk, N / 2, &mut m.source([1; 32]));
    sk
}

fn traced_generation(t: &Module<Tracer>, dist: Distribution, sampled_first: bool) -> TracedChain {
    t.begin();
    let sk = t.declare_secret(DECLARED, 8usize.into(), &infos());
    let keys = generate(t, &sk, dist, sampled_first, sources(t, 2));
    t.end_chain(&keys.each_ref().map(Output::gglwe))
}

fn bind_keys<'a>(m: &Module<BE>, traced: &'a TracedChain, keys: &[Key; 2]) -> ChainBindings<'a, BE> {
    let mut bindings = ChainBindings::alloc(&traced.chain);
    for (index, key) in keys.iter().enumerate() {
        let role = CircuitOperandRole::Output;
        traced.bind_gglwe(m, &mut bindings, role, index, key).unwrap();
    }
    bindings
}

/// One anchor covers all columns of a fresh anchored secret. Each fresh probabilistic ternary column is a
/// private value bounded by one. Both are read at two radices and proven for every witness of the oracle.
#[test]
fn test_sampled_secret_distributions() {
    fn check<W: OracleRounding>(m: &Module<BE>, traced: &TracedChain, dist: Distribution, sampled_first: bool) {
        let sk = given(m);
        let mut traces = traced.replay.allocate(m, &traced.chain, W::ROUNDING);
        let keys = traced
            .replay
            .run(m, &mut traces, |m| generate(m, &sk, dist, sampled_first, sources(m, 2)));
        assert!(keys == generate(m, &sk, dist, sampled_first, sources(m, 2)));
        let bindings = bind_keys(m, traced, &keys);
        let committed = commit_secrets::<W>(m, traced, &traces, Some(&sk));
        let proof = prove_secrets(m, &traces, &bindings, &committed, Some(&sk));
        assert_eq!(verify_secrets(m, &bindings, &committed, &proof), Ok(()), "{dist:?}");
    }
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let laws = [
        FIXED,
        Distribution::BinaryFixed(WEIGHT),
        Distribution::BinaryProb(0.5),
        Distribution::BinaryBlock(4),
        Distribution::TernaryProb(0.5),
    ];
    for dist in laws {
        // A draw can first serve as the encrypting key or as the plaintext of a gadget row.
        for sampled_first in [false, true] {
            let traced = traced_generation(&t, dist, sampled_first);
            let law = |anchor| traced.anchor_law(anchor);
            assert_eq!(law(0), Some(AnchorLaw::Secret(DECLARED)));
            if matches!(dist, Distribution::TernaryProb(_)) {
                assert_eq!(law(1), None);
                let private = traced.operands.iter().filter(|op| op.role == CircuitOperandRole::Plaintext);
                assert_eq!(private.clone().count(), RANK);
                for op in private {
                    assert_eq!(op.cols, 1);
                    let (block, value) = traced.locations[op.start];
                    let column = traced.chain.circuit(block).values()[value];
                    assert_eq!(
                        column.kind,
                        CircuitValueKind::Private {
                            k: column.layout.base2k,
                            bound: Some(1)
                        }
                    );
                }
            } else {
                let layouts = &traced.chain.anchors()[1].layouts;
                let base2k = if sampled_first { 2 } else { 8 };
                assert_eq!(layouts.as_slice(), &[CircuitValueLayout { n: N, base2k, size: 1 }; RANK]);
                assert_eq!((law(1), law(2)), (Some(AnchorLaw::Secret(dist)), None));
            }
            check::<Values>(&m, &traced, dist, sampled_first);
            check::<Sums>(&m, &traced, dist, sampled_first);
            check::<Carries>(&m, &traced, dist, sampled_first);
        }
    }
}

/// A proof is refused for another key and under an anchor to another secret of the same law, and an anchor for another
/// law. A run that samples from another distribution is not the traced one.
#[test]
fn test_sampled_secret_refusals() {
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let mut traced = traced_generation(&t, FIXED, false);
    let sk = given(&m);
    let run = |seed: u8| {
        let mut traces = traced.replay.allocate(&m, &traced.chain, Rounding::Values);
        let keys = traced
            .replay
            .run(&m, &mut traces, |m| generate(m, &sk, FIXED, false, sources(m, seed)));
        (traces, keys)
    };
    let ((mut traces, keys), (other, _)) = (run(2), run(9));
    let committed = commit_secrets::<Values>(&m, &traced, &traces, Some(&sk));
    let mut bindings = bind_keys(&m, &traced, &keys);
    let proof = prove_secrets(&m, &traces, &bindings, &committed, Some(&sk));
    assert_eq!(verify_secrets(&m, &bindings, &committed, &proof), Ok(()));
    let swapped = [&committed[1].0, &committed[0].0];
    assert_eq!(verify_chain::<Values>(&m, &bindings, &swapped, &proof), Err(VHEError::Anchor));
    for operand in traced.operands.iter().filter(|op| op.role == CircuitOperandRole::Output) {
        let place = traced.locations[operand.start];
        change_binding(&m, &mut bindings, place, |words| words[0] ^= 1);
        assert_eq!(verify_secrets(&m, &bindings, &committed, &proof), Err(VHEError::Rejected));
        change_binding(&m, &mut bindings, place, |words| words[0] ^= 1);
    }
    let elsewhere = commit_secrets::<Values>(&m, &traced, &other, Some(&sk));
    let proof = prove_secrets(&m, &traces, &bindings, &elsewhere, Some(&sk));
    assert_eq!(verify_secrets(&m, &bindings, &elsewhere, &proof), Err(VHEError::Rejected));

    let verifier = Verifier::<VHEOracle<Values>>::new(&());
    let layouts = &traced.chain.anchors()[1].layouts;
    let mut arena = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(layouts));
    let heavier = AnchorLaw::Secret(Distribution::TernaryFixed(WEIGHT + 1));
    assert_eq!(
        verifier.vhe_anchor_verify(heavier, &committed[1].0, layouts, &mut arena),
        Err(VHEError::Anchor)
    );
    let mut changed = layouts.clone();
    changed[0].base2k += 1;
    assert_eq!(
        verifier.vhe_anchor_verify(AnchorLaw::Secret(FIXED), &committed[1].0, &changed, &mut arena),
        Err(VHEError::Anchor)
    );

    // The declared secret, an anchor the chain does not have, and the traces of another chain.
    for (traces, anchor) in [(&traces[..], 0), (&traces[..], 2), (&[], 1)] {
        assert_eq!(traced.sampled_secret(traces, anchor).err(), Some(VHEError::Circuit));
    }
    let heavier = Distribution::TernaryFixed(WEIGHT + 1);
    assert_eq!(
        refusal(|| {
            traced
                .replay
                .run(&m, &mut traces, |m| generate(m, &sk, heavier, false, sources(m, 2)));
        }),
        "misordered or mismatched replay event"
    );
    // Renaming the two secrets changes anchor order. The laws and draws follow the original local operands.
    let block = traced.chain.blocks()[0].clone().with_secrets(vec![1, 0]);
    traced.chain = CircuitChain::new(traced.chain.circuits().to_vec(), vec![block]);
    assert_eq!(traced.anchor_law(0), Some(AnchorLaw::Secret(FIXED)));
    assert_eq!(traced.anchor_law(1), Some(AnchorLaw::Secret(DECLARED)));
    assert_eq!(traced.sampled_secret(&other, 0).err(), Some(VHEError::Circuit));
    let mut traces = traced.replay.allocate(&m, &traced.chain, Rounding::Values);
    traced
        .replay
        .run(&m, &mut traces, |m| generate(m, &sk, FIXED, false, sources(m, 2)));
    assert!(traced.sampled_secret(&traces, 0).is_ok());
    assert_eq!(traced.sampled_secret(&traces, 1).err(), Some(VHEError::Circuit));
}

/// An unused declaration and two different distributions give the same circuit. Only a completed run of the
/// right schedule can lend the sampled columns, including after a partial refill.
#[test]
fn test_sampled_secret_refill() {
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let sample = |weight| {
        t.begin();
        let mut sk: Secret = t.glwe_secret_alloc_from_infos(&infos());
        t.glwe_secret_fill_ternary_hw(&mut sk, weight, &mut t.source([2; 32]));
        t.end_chain(&[])
    };
    let (sampled, mut heavier) = (sample(WEIGHT), sample(WEIGHT + 1));
    t.begin();
    let _: Secret = t.declare_secret(FIXED, 2usize.into(), &infos());
    let mut declared = t.end_chain(&[]);
    assert!(sampled.chain == declared.chain && sampled.chain == heavier.chain);
    let mut traces = sampled.replay.allocate(&m, &sampled.chain, Rounding::Values);
    let refused = |traced: &TracedChain, traces: &[BlockTrace<BE>]| {
        assert_eq!(traced.sampled_secret(traces, 0).err(), Some(VHEError::Circuit));
    };
    let draw = |m: &Module<Capturing<BE>>, seed| {
        let mut sk: Secret = m.glwe_secret_alloc_from_infos(&infos());
        m.glwe_secret_fill_ternary_hw(&mut sk, WEIGHT, &mut m.source([seed; 32]));
        sk
    };
    let run = |traces: &mut [BlockTrace<BE>], seed| {
        let sk = sampled.replay.run(&m, traces, |m| draw(m, seed));
        let SampledSecret::Standard(columns) = sampled.sampled_secret(traces, 0).unwrap() else {
            panic!()
        };
        assert_eq!(columns.len(), RANK);
        for (i, view) in columns.iter().enumerate() {
            assert!(view.at(0, 0) == column(&sk).at(i, 0));
            assert_eq!(view.at(0, 0).iter().filter(|&&c| c != 0).count(), WEIGHT);
        }
    };
    refused(&sampled, &traces);
    run(&mut traces, 2);
    for other in [&mut declared, &mut heavier] {
        refused(other, &traces);
        // Even swapping the public schedule cannot change the traced origin of an operand.
        other.replay = sampled.replay.clone();
        refused(other, &traces);
    }
    let different = traced_generation(&t, FIXED, false);
    refused(&different, &traces);
    assert_eq!(
        refusal(|| different.sampled_secret(&traces, 1)),
        "trace belongs to another circuit"
    );
    let partial = || {
        sampled.replay.run(&m, &mut traces, |m| {
            let mut sk: Secret = m.glwe_secret_alloc_from_infos(&infos());
            let data = &mut ScalarZnxToBackendMut::<Capturing<BE>, Rg>::to_backend_mut(sk.data_mut());
            m.scalar_znx_fill_distribution(data, 0, FIXED, &m.source([9; 32]).new_private_seed());
            panic!("interrupted after one column")
        });
    };
    assert_eq!(refusal(partial), "interrupted after one column");
    refused(&sampled, &traces);
    run(&mut traces, 9);
    // A failure after the last draw must not make the new columns available for commitment.
    let result = sampled.replay.try_run(&m, &mut traces, |m| {
        let _ = draw(m, 3);
        Err::<(), _>("generation failed")
    });
    assert_eq!(result, Err("generation failed"));
    refused(&sampled, &traces);
    run(&mut traces, 9);
    let ByRing::Standard(trace) = &mut traces[0] else { panic!() };
    trace.replay(&m, |m| draw(m, 2));
    refused(&sampled, &traces);
    run(&mut traces, 2);
}

/// Commit to the anchored draws and supply the private inputs before deriving coins. Only the second run, from
/// the original secret source position and the session's noise and masks, supplies the evidence.
#[test]
fn test_sampled_secret_with_coins() {
    let (t, m) = (
        Module::<Tracer>::with_prng::<Poseidon2>(N as u64),
        Module::<BE>::with_prng::<Poseidon2>(N as u64),
    );
    for dist in [FIXED, Distribution::TernaryProb(0.5)] {
        let mut traced = traced_generation(&t, dist, false);
        let block = traced.chain.blocks()[0].clone().with_coins(0, 7);
        traced.chain = CircuitChain::new(traced.chain.circuits().to_vec(), vec![block]);
        let (chain, sk) = (&traced.chain, given(&m));
        let mut traces = traced.replay.allocate(&m, chain, Rounding::Values);
        traced
            .replay
            .run(&m, &mut traces, |m| generate(m, &sk, dist, false, sources(m, 2)));
        let committed = commit_secrets::<Values>(&m, &traced, &traces, Some(&sk));

        let prover = Prover::<VHEOracle<Values>>::new(&());
        let prepared = prover.vhe_prover_circuit_prepare(&chain.circuits()[0]);
        let circuits = [&prepared];
        let (anchors, openings): (Vec<_>, Vec<_>) = committed.iter().map(|(a, o)| (a, o)).unzip();
        let mut prove = |secret: u8| {
            let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, chain));
            let mut source = m.source([5; 32]);
            let mut session = prover.vhe_session_open(&circuits, chain, &anchors, &openings, &mut source, &mut arena);
            let (mut tag, mut seed) = (PublicSeed::from([0; 32]), PrivateSeed::from([0; 32]));
            if matches!(dist, Distribution::TernaryProb(_)) {
                assert_eq!(committed.len(), 1);
                let ByRing::Standard(saved) = &traces[0] else { panic!() };
                for i in 0..RANK {
                    assert_eq!(
                        refusal(|| prover.vhe_session_coins(&mut tag, &mut seed, &mut session)),
                        "a session derives the coins of a block before it holds its private inputs"
                    );
                    let value = chain.circuit(0).column(CircuitOperandRole::Plaintext, i, 0);
                    let column = saved.saved(value).unwrap();
                    prover.vhe_session_feed(&m, &mut session, value, &column, 0);
                }
            }
            prover.vhe_session_coins(&mut tag, &mut seed, &mut session);
            let coins = [
                m.source([secret; 32]),
                m.source(*seed.as_bytes()),
                m.public_mask_source((*tag.as_bytes()).into()),
            ];
            let keys = traced.replay.run(&m, &mut traces, |m| generate(m, &sk, dist, false, coins));
            let bindings = bind_keys(&m, &traced, &keys);
            let read = |block, value| match chain.anchored_column(block, value) {
                Some((0, col)) => Some(ByRing::Standard((column(&sk), col))),
                Some(_) => panic!("replay reads the generated secret from the trace"),
                None => bindings.feed(block, value),
            };
            let mut scratch = ScratchOwned::alloc(prover.vhe_session_replay_tmp_bytes(&m, chain, &traces));
            prover.vhe_session_replay(&m, &mut session, &traces, &read, &mut scratch.borrow());
            let mut proof = Proof::default();
            prover.vhe_session_finish(&mut proof, session);
            verify_secrets(&m, &bindings, &committed, &proof)
        };
        assert_eq!(prove(2), Ok(()));
        // The second run samples a different secret from the one committed or fed.
        assert_eq!(prove(9), Err(VHEError::Rejected));
    }
}

/// A fill the statement cannot hold is refused before it writes, and a secret no key uses still has its anchor.
#[test]
fn test_sampled_secret_layouts() {
    let t = Module::<Tracer>::new(N as u64);
    let declare = |n: usize, rank: usize, base2k: usize, dist| -> Secret {
        let layout = GLWESecretLayout {
            n: n.into(),
            rank: rank.into(),
        };
        t.declare_secret(dist, base2k.into(), &layout)
    };
    t.begin();
    for (n, rank, base2k, message) in [
        (N, 0, 2, "a declared secret requires a positive rank"),
        (12, RANK, 2, "a circuit value's degree is not a power of two"),
        (
            2 * MAX_RING_DEGREE as usize,
            RANK,
            2,
            "circuit value exceeds the maximum ring degree",
        ),
        (N, RANK, 0, "a circuit value's base2k is outside 1..=62"),
        (N, RANK, 63, "a circuit value's base2k is outside 1..=62"),
    ] {
        assert_eq!(refusal(|| declare(n, rank, base2k, FIXED)), message);
    }
    for dist in [
        Distribution::NONE,
        Distribution::TernaryFixed(N + 1),
        Distribution::BinaryBlock(0),
    ] {
        assert_eq!(
            refusal(|| declare(N, RANK, 2, dist)),
            "an anchor is to a distribution that has no law at the degree of its columns"
        );
    }
    let declared = Distribution::TernaryProb(0.5);
    declare(N, RANK, 2, declared);
    declare(N, RANK, 1, Distribution::ZERO);
    let traced = t.end_chain(&[]);
    assert_eq!(traced.chain.anchors().len(), 2);
    assert_eq!(traced.anchor_law(0), Some(AnchorLaw::Secret(declared)));
    assert_eq!(traced.anchor_law(1), Some(AnchorLaw::Secret(Distribution::ZERO)));

    let fill = |n: usize, dist: Distribution| {
        let mut res: ScalarZnx<Buf, i64, Rg> = ScalarZnx::from_data(alloc_aligned::<u8>(8 * n), n, 1);
        let res = &mut ScalarZnxToBackendMut::<Tracer, Rg>::to_backend_mut(&mut res);
        t.scalar_znx_fill_distribution(res, 0, dist, &PrivateSeed::from([1; 32]));
    };
    for (n, dist, message) in [
        (12, FIXED, "the tracer states a sampled secret of a power-of-two degree"),
        (
            N,
            Distribution::NONE,
            "scalar_znx_fill_distribution: not a sampleable distribution",
        ),
        (
            N,
            Distribution::TernaryFixed(N + 1),
            "scalar_znx_fill_distribution: Hamming weight above the degree",
        ),
    ] {
        t.begin();
        assert_eq!(refusal(|| fill(n, dist)), message);
    }
    t.begin();
    fill(N, FIXED);
    let traced = t.end_chain(&[]);
    assert_eq!(traced.anchor_law(0), Some(AnchorLaw::Secret(FIXED)));
}
