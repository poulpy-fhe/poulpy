//! A block of a traced chain with coins: the run draws its masks and its noise from what the session states.

use poulpy_core::GetDistributionMut;
use poulpy_hal::{
    api::VecZnxCITrace,
    layouts::{ScalarZnxToBackendMut, VecZnxOwned, vec_znx_alloc_zeroed},
};

use super::*;
use crate::CoreTracing;

const N: usize = 16;
const BASE2K: usize = 12;

/// Encrypts `pt` under `sk` and discloses the trace of `pt` into the conjugate-invariant ring.
fn encrypt_and_disclose<B>(
    m: &Module<B>,
    infos: &GLWELayout,
    pt: &GLWEPlaintext<AlignedBuf, i64>,
    sk: &GLWESecret<AlignedBuf, i64>,
    mut noise: Source,
    mut masks: Source,
) -> (Ct, VecZnxOwned<i64, ConjugateInvariant>)
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<B>: GLWESecretPreparedFactory<B> + GLWEEncryptSk<B> + VecZnxCITrace<B>,
{
    let mut prepared = m.glwe_secret_prepared_alloc(infos.rank);
    m.glwe_secret_prepare(&mut prepared, sk);
    let mut ct = m.glwe_alloc_from_infos(infos);
    let mut scratch = ScratchOwned::<B>::alloc(m.glwe_encrypt_sk_tmp_bytes(infos));
    m.glwe_encrypt_sk(&mut ct, pt, &prepared, &mut noise, &mut masks, &mut scratch.borrow());
    let mut disclosed = vec_znx_alloc_zeroed::<B, ConjugateInvariant>(N / 2, 1, pt.data().size());
    m.vec_znx_ci_trace(
        &mut vec_znx_backend_mut::<B, _>(&mut disclosed),
        0,
        &vec_znx_backend_ref::<B, _>(pt.data()),
        0,
    );
    (ct, disclosed)
}

/// The encryption and the disclosed trace are a chain of two rings whose first block has coins. Its proof verifies when
/// the run draws from them. It is refused for another sequence number, for a mask or a noise of another seed, and for
/// another ciphertext or disclosed value.
#[test]
fn test_traced_chain_with_coins() {
    use CircuitOperandRole::{Output as Out, Plaintext, Secret};
    let infos = GLWELayout {
        n: N.into(),
        base2k: BASE2K.into(),
        k: (3 * BASE2K).into(),
        rank: 2usize.into(),
    };
    let pt_infos = GLWEPlaintextLayout {
        n: N.into(),
        base2k: BASE2K.into(),
        k: (2 * BASE2K).into(),
    };

    let t = Module::<Tracer>::with_prng::<Poseidon2>(N as u64);
    let mut sk: GLWESecret<AlignedBuf, i64> = t.glwe_secret_alloc(infos.rank);
    *GetDistributionMut::dist_mut(&mut sk) = Distribution::TernaryFixed(N / 2);
    t.begin();
    let secret = &mut ScalarZnxToBackendMut::<Tracer, Standard>::to_backend_mut(sk.data_mut());
    t.declare_scalar_znx(Secret, Holder::Anchored, BASE2K, secret, 0..2);
    let mut pt = t.glwe_plaintext_alloc_from_infos(&pt_infos);
    let hidden = Holder::Private {
        k: 2 * BASE2K,
        bound: None,
    };
    t.declare_glwe(Plaintext, hidden, &mut pt);
    let (ct, disclosed) = encrypt_and_disclose(&t, &infos, &pt, &sk, t.source([2; 32]), t.source([3; 32]));
    let disclosed = Output::vec_znx(&vec_znx_backend_ref::<Tracer, _>(&disclosed), BASE2K, 0..1);
    let mut traced = t.end_chain(&[Output::glwe(&ct), disclosed]);
    let masks: Vec<_> = traced.chain.circuits().iter().map(|circuit| circuit.masks().len()).collect();
    assert_eq!(masks, [2, 0], "a mask per rank in the block that encrypts");
    let coined = |chain: &CircuitChain, sequence| {
        let mut blocks = chain.blocks().to_vec();
        blocks[0] = blocks[0].clone().with_coins(0, sequence);
        CircuitChain::new(chain.circuits().to_vec(), blocks)
    };
    let other_sequence = coined(&traced.chain, 8);
    traced.chain = coined(&traced.chain, 7);
    let chain = &traced.chain;
    let place = |role, index| {
        let operand = traced.operands.iter().filter(|operand| operand.role == role).nth(index);
        traced.locations[operand.expect("the run declares this operand").start]
    };

    let m = Module::<BE>::with_prng::<Poseidon2>(N as u64);
    let (sk, _, pt) = encrypted(&m, 2, &pt_infos);
    let prover = Prover::<VHEOracle<Values>>::new(&());
    let secrets = ScalarZnxAsVecZnxBackendRef::<BE, Standard>::as_vec_znx_backend(sk.data());
    let law = AnchorLaw::Secret(*sk.dist());
    let (anchor, opening) = commit(&prover, &m, &chain.anchors()[0].layouts, &secrets, law);

    let prepared: Vec<_> = chain
        .circuits()
        .iter()
        .map(|c| prover.vhe_prover_circuit_prepare(c))
        .collect();
    let circuits: Vec<_> = prepared.iter().collect();
    // Another seed replaces the one of the coins for the noise or for the masks.
    let prove = |noise: Option<[u8; 32]>, masks: Option<[u8; 32]>| {
        let mut arena = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, chain));
        let (anchors, openings) = ([&anchor], [&opening]);
        let mut session = prover.vhe_session_open(&circuits, chain, &anchors, &openings, &mut m.source([3; 32]), &mut arena);
        let hidden = vec_znx_backend_ref::<BE, Standard>(pt.data());
        prover.vhe_session_feed(&m, &mut session, place(Plaintext, 0).1, &hidden, 0);
        let (mut tag, mut seed) = (PublicSeed::from([0; 32]), PrivateSeed::from([0; 32]));
        prover.vhe_session_coins(&mut tag, &mut seed, &mut session);

        let mut traces = traced.replay.allocate(&m, chain, Rounding::Values);
        let (ct, disclosed) = traced.replay.run(&m, &mut traces, |m| {
            let noise = m.source(noise.unwrap_or(*seed.as_bytes()));
            let masks = m.public_mask_source(masks.unwrap_or(*tag.as_bytes()).into());
            encrypt_and_disclose(m, &infos, &pt, &sk, noise, masks)
        });
        let mut bindings = ChainBindings::alloc(chain);
        traced.bind_glwe(&m, &mut bindings, Out, 0, &ct).unwrap();
        let (block, value) = place(Out, 1);
        let disclosed = vec_znx_backend_ref::<BE, ConjugateInvariant>(&disclosed);
        bindings.write(&m, block, value, BASE2K, &disclosed, 0).unwrap();

        let read = |block, value| match (block, value) == place(Plaintext, 0) {
            true => Some(ByRing::Standard((vec_znx_backend_ref::<BE, Standard>(pt.data()), 0))),
            false => bindings.feed(block, value),
        };
        // A fresh proof cannot recover the coins drawn from the open session. Refuse it before
        // drawing from a new source, then resume the session which supplied the coins.
        let capture = CapturedChain::new(chain, &traces, &read);
        let mut source = m.source([4; 32]);
        let mut fresh = ProofArena::alloc(prover.vhe_prove_chain_arena_bytes(&m, &circuits, &capture));
        let mut scratch = ScratchOwned::alloc(prover.vhe_prove_chain_tmp_bytes(&m, &circuits, &capture));
        let result = prover.vhe_prove_chain(
            &m,
            &circuits,
            capture,
            &anchors,
            &openings,
            &mut source,
            &mut fresh,
            &mut scratch.borrow(),
        );
        assert_eq!(result.err(), Some(VHEError::SessionRequired));
        assert!(source.new_private_seed().as_bytes() == m.source([4; 32]).new_private_seed().as_bytes());

        let mut scratch = ScratchOwned::alloc(prover.vhe_session_replay_tmp_bytes(&m, chain, &traces));
        prover.vhe_session_replay(&m, &mut session, &traces, &read, &mut scratch.borrow());
        let mut proof = Proof::default();
        prover.vhe_session_finish(&mut proof, session);
        assert_eq!(proof.tags(), [tag]);
        (bindings, proof)
    };
    let verify = |bindings: &ChainBindings<BE>, proof: &Proof| verify_chain::<Values>(&m, bindings, &[&anchor], proof);

    let (mut bindings, proof) = prove(None, None);
    assert_eq!(verify(&bindings, &proof), Ok(()));
    let other = &mut ChainBindings::alloc(&other_sequence);
    assert_eq!(verify(other, &proof), Err(VHEError::Circuit));
    let (block, body) = place(Out, 0);
    for endpoint in [(block, body), (block, body + 1), (block, body + 2), place(Out, 1)] {
        change_binding(&m, &mut bindings, endpoint, |words| words[1] ^= 1);
        assert_eq!(verify(&bindings, &proof), Err(VHEError::Rejected), "{endpoint:?}");
        change_binding(&m, &mut bindings, endpoint, |words| words[1] ^= 1);
    }
    assert_eq!(verify(&bindings, &proof), Ok(()));
    for (noise, masks) in [(Some([9; 32]), None), (None, Some([9; 32]))] {
        let (bindings, proof) = prove(noise, masks);
        assert_eq!(verify(&bindings, &proof), Err(VHEError::Rejected));
    }
}
