//! Secrets a run samples. The prover commits to them once it has run, and their anchors state their distribution.

use poulpy_core::layouts::GLWESwitchingKeyLayout;
use poulpy_hal::{
    alloc_aligned,
    api::ScalarZnxFillDistribution,
    layouts::{ScalarZnx, ScalarZnxToBackendMut},
};

use super::*;
use crate::CoreTracing;

const N: usize = 16;
const RANK: usize = 2;
const WEIGHT: usize = 5;
const FIXED: Distribution = Distribution::TernaryFixed(WEIGHT);
const DECLARED: Distribution = Distribution::TernaryFixed(N / 2);

type Secret = GLWESecret<Buf, i64, Rg>;
type Key = GLWESwitchingKey<Buf, i64, Rg>;
type Committed<W> = Vec<(Anchor, Opening<VHEOracle<W>>)>;

fn column(sk: &Secret) -> VecZnxBackendRef<'_, BE, Rg> {
    ScalarZnxAsVecZnxBackendRef::<BE, Rg>::as_vec_znx_backend(sk.data())
}

/// Commits to `sk`, the one secret given to the run, and to the secrets the run sampled, which `traces` hold. The
/// verifier checks the law of each.
pub(super) fn commit_secrets<W: OracleRounding>(
    m: &Module<BE>,
    traced: &TracedChain,
    traces: &[BlockTrace<BE>],
    sk: &Secret,
) -> Committed<W> {
    let (prover, verifier) = (Prover::<VHEOracle<W>>::new(&()), Verifier::<VHEOracle<W>>::new(&()));
    let anchors = traced.chain.anchors().iter().enumerate();
    anchors
        .map(|(anchor, operand)| {
            let (layouts, law) = (&operand.layouts, traced.anchor_law(anchor).unwrap());
            let committed = match anchor {
                0 => commit(&prover, m, layouts, &column(sk), law),
                _ => match traced.sampled_secret(traces, anchor).unwrap() {
                    ByRing::Standard(columns) => commit_views(m, &prover, law, &columns, layouts),
                    ByRing::Invariant(columns) => commit_views(m, &prover, law, &columns, layouts),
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
    sk: &Secret,
) -> Proof {
    let chain = bindings.chain();
    let read = |block, value| match chain.anchored_column(block, value) {
        Some((anchor, col)) => {
            assert_eq!(anchor, 0, "the traces hold the secrets of the run");
            Some(ByRing::Standard((column(sk), col)))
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
fn generate<B>(m: &Module<B>, sk: &Secret, dist: Distribution, [mut secrets, mut noise, mut masks]: [Source; 3]) -> [Key; 2]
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
    [key(8, sk, &sampled), key(12, &sampled, sk)]
}

fn sources<B: Backend>(m: &Module<B>, secret: u8) -> [Source; 3] {
    [secret, 3, 4].map(|seed| m.source([seed; 32]))
}

fn given(m: &Module<BE>) -> Secret {
    let mut sk = m.glwe_secret_alloc_from_infos(&infos());
    m.glwe_secret_fill_ternary_hw(&mut sk, N / 2, &mut m.source([1; 32]));
    sk
}

fn traced_generation(t: &Module<Tracer>, dist: Distribution) -> TracedChain {
    t.begin();
    let sk = t.declare_secret(DECLARED, 8usize.into(), &infos());
    let keys = generate(t, &sk, dist, sources(t, 2));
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

/// One anchor commits to a sampled secret, whatever its rank, and its law is the distribution drawn from. A probabilistic
/// ternary secret has none: each column is a private value within one. Both are read at two radices, and the keys
/// are proven for every witness of the oracle.
#[test]
fn test_sampled_secret_distributions() {
    fn check<W: OracleRounding>(m: &Module<BE>, traced: &TracedChain, dist: Distribution) {
        let sk = given(m);
        let mut traces = traced.replay.allocate(m, &traced.chain, W::ROUNDING);
        let keys = traced.replay.run(m, &mut traces, |m| generate(m, &sk, dist, sources(m, 2)));
        assert!(keys == generate(m, &sk, dist, sources(m, 2)));
        let bindings = bind_keys(m, traced, &keys);
        let committed = commit_secrets::<W>(m, traced, &traces, &sk);
        let proof = prove_secrets(m, &traces, &bindings, &committed, &sk);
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
        let traced = traced_generation(&t, dist);
        let law = |anchor| traced.anchor_law(anchor);
        assert_eq!(law(0), Some(AnchorLaw::Secret(DECLARED)));
        if matches!(dist, Distribution::TernaryProb(_)) {
            assert_eq!(law(1), None);
            let private = |op: &&poulpy_vhe::layouts::CircuitOperand| op.role == CircuitOperandRole::Plaintext;
            assert_eq!(traced.operands.iter().filter(private).count(), RANK);
        } else {
            assert_eq!(traced.chain.anchors()[1].layouts.len(), RANK);
            assert_eq!((law(1), law(2)), (Some(AnchorLaw::Secret(dist)), None));
        }
        check::<Values>(&m, &traced, dist);
        check::<Sums>(&m, &traced, dist);
        check::<Carries>(&m, &traced, dist);
    }
}

/// A proof is refused for another key and under an anchor to another secret of the same law, and an anchor for another
/// law. A run that samples from another distribution is not the traced one.
#[test]
fn test_sampled_secret_refusals() {
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let traced = traced_generation(&t, FIXED);
    let sk = given(&m);
    let run = |seed: u8| {
        let mut traces = traced.replay.allocate(&m, &traced.chain, Rounding::Values);
        let keys = traced
            .replay
            .run(&m, &mut traces, |m| generate(m, &sk, FIXED, sources(m, seed)));
        (traces, keys)
    };
    let ((mut traces, keys), (other, _)) = (run(2), run(9));
    let committed = commit_secrets::<Values>(&m, &traced, &traces, &sk);
    let mut bindings = bind_keys(&m, &traced, &keys);
    let proof = prove_secrets(&m, &traces, &bindings, &committed, &sk);
    assert_eq!(verify_secrets(&m, &bindings, &committed, &proof), Ok(()));
    for operand in traced.operands.iter().filter(|op| op.role == CircuitOperandRole::Output) {
        let place = traced.locations[operand.start];
        change_binding(&m, &mut bindings, place, |words| words[0] ^= 1);
        assert_eq!(verify_secrets(&m, &bindings, &committed, &proof), Err(VHEError::Rejected));
        change_binding(&m, &mut bindings, place, |words| words[0] ^= 1);
    }
    let elsewhere = commit_secrets::<Values>(&m, &traced, &other, &sk);
    let proof = prove_secrets(&m, &traces, &bindings, &elsewhere, &sk);
    assert_eq!(verify_secrets(&m, &bindings, &elsewhere, &proof), Err(VHEError::Rejected));

    let verifier = Verifier::<VHEOracle<Values>>::new(&());
    let layouts = &traced.chain.anchors()[1].layouts;
    let mut arena = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(layouts));
    let heavier = AnchorLaw::Secret(Distribution::TernaryFixed(WEIGHT + 1));
    assert_eq!(
        verifier.vhe_anchor_verify(heavier, &committed[1].0, layouts, &mut arena),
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
                .run(&m, &mut traces, |m| generate(m, &sk, heavier, sources(m, 2)));
        }),
        "misordered or mismatched replay event"
    );
}

/// The coins of a block follow from its anchors, and so from the secret the run samples. The prover runs the generation
/// once for that secret, then again on the coins, from the same seed of the secret.
#[test]
fn test_sampled_secret_with_coins() {
    let (t, m) = (
        Module::<Tracer>::with_prng::<Poseidon2>(N as u64),
        Module::<BE>::with_prng::<Poseidon2>(N as u64),
    );
    let mut traced = traced_generation(&t, FIXED);
    let block = traced.chain.blocks()[0].clone().with_coins(0, 7);
    traced.chain = CircuitChain::new(traced.chain.circuits().to_vec(), vec![block]);
    let (chain, sk) = (&traced.chain, given(&m));
    let mut traces = traced.replay.allocate(&m, chain, Rounding::Values);
    traced.replay.run(&m, &mut traces, |m| generate(m, &sk, FIXED, sources(m, 2)));
    let committed = commit_secrets::<Values>(&m, &traced, &traces, &sk);

    let prover = Prover::<VHEOracle<Values>>::new(&());
    let prepared = prover.vhe_prover_circuit_prepare(&chain.circuits()[0]);
    let circuits = [&prepared];
    let (anchors, openings): (Vec<_>, Vec<_>) = committed.iter().map(|(a, o)| (a, o)).unzip();
    let mut prove = |secret: u8| {
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, chain));
        let mut source = m.source([5; 32]);
        let mut session = prover.vhe_session_open(&circuits, chain, &anchors, &openings, &mut source, &mut arena);
        let (mut tag, mut seed) = (PublicSeed::from([0; 32]), PrivateSeed::from([0; 32]));
        prover.vhe_session_coins(&mut tag, &mut seed, &mut session);
        let coins = [
            m.source([secret; 32]),
            m.source(*seed.as_bytes()),
            m.public_mask_source((*tag.as_bytes()).into()),
        ];
        let keys = traced.replay.run(&m, &mut traces, |m| generate(m, &sk, FIXED, coins));
        let bindings = bind_keys(&m, &traced, &keys);
        let read = |block, value| match chain.anchored_column(block, value) {
            Some((_, col)) => Some(ByRing::Standard((column(&sk), col))),
            None => bindings.feed(block, value),
        };
        let mut scratch = ScratchOwned::alloc(prover.vhe_session_replay_tmp_bytes(&m, chain, &traces));
        prover.vhe_session_replay(&m, &mut session, &traces, &read, &mut scratch.borrow());
        let mut proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        verify_secrets(&m, &bindings, &committed, &proof)
    };
    assert_eq!(prove(2), Ok(()));
    // The second run samples another secret than the one committed to.
    assert_eq!(prove(9), Err(VHEError::Rejected));
}

/// A fill the statement cannot hold is refused before it writes, and a secret no key uses still has its anchor.
#[test]
fn test_sampled_secret_layouts() {
    let t = Module::<Tracer>::new(N as u64);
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
