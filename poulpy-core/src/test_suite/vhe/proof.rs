//! Proofs of the operations of the crate. Each operation runs once on the capturing backend, its trace and its
//! operands go to a session of a proof system, and a verifier decides from the operands it holds.
//!
//! Every statement is proven for the values of the run, which the verifier accepts, and for an output one unit away
//! from it in one coefficient, held by both sides, which it rejects.

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{
        Backend, Module, Ring, ScratchOwned, VecZnxBackendRef, ZnxViewMut, mat_znx_at_backend_ref_from_ref,
        scalar_znx_as_vec_znx_backend_ref_from_ref, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    test_suite::{download_mat_znx, download_vec_znx, upload_mat_znx, upload_vec_znx},
};
use poulpy_vhe::{
    api::{
        VHEAnchorVerify, VHECommit, VHECommitSize, VHEProverCircuitPrepare, VHESession, VHESessionDerive, VHESessionFeed,
        VHEVerifierCircuitPrepare, VHEVerify,
    },
    capture::{Capturing, trace_run},
    error::{Result, VHEError},
    layouts::{
        Anchor, AnchorLaw, ByRing, ChainBindings, Circuit, CircuitChain, CircuitChainBlock, CircuitOperandRole, Opening, Proof,
        ProofArena, Prover, ProverSession, Trace, Verifier,
    },
    oep::{
        VHECircuitPrepareImpl, VHECommitImpl, VHECommitSizeImpl, VHEHandleImpl, VHESessionFeedImpl, VHESessionImpl, VHEVerifyImpl,
    },
};

use crate::{
    GLWEAutomorphismKeyEncryptSk, GLWEEncryptSk, GLWEFill, GLWEKeyswitch, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk,
    GetDistribution,
    api::{GGLWEPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    capture::{CaptureBase, Captured, CapturedSecret, captured_key},
    layouts::{
        GGLWE, GGLWEAlloc, GGLWELayout, GGLWEToBackendRef, GLWEAlloc, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc,
        GLWEAutomorphismKeyLayout, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWESecret, GLWESecretAlloc,
        GLWESecretToBackendRef, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout, GLWETensorKey,
        GLWETensorKeyAlloc, GLWETensorKeyLayout, LWEInfos, SetK,
        prepared::{GGLWEPreparedToBackendRef, GLWESecretPrepared, GLWESecretPreparedToBackendRef},
    },
    test_suite::{
        capture::{Ct, cases, layouts, operands},
        refusal::assert_refusal,
        with_scratch,
    },
    vhe::{
        GGLWEBind, GGLWECommit, GGLWECommitSize, GGLWESessionFeed, GLWEBind, GLWESessionFeed, gglwe_circuit_layouts,
        glwe_automorphism_key_encrypt_sk_circuit, glwe_encrypt_sk_circuit, glwe_keyswitch_circuit,
        glwe_switching_key_encrypt_sk_circuit, glwe_tensor_key_encrypt_sk_circuit,
    },
};

type Secret<BE, Rg> = GLWESecret<<BE as Backend>::OwnedBuf, i64, Rg>;
type Key<BE, Rg> = GGLWE<<BE as Backend>::OwnedBuf, i64, Rg>;

/// A proof system that proves the operations of the crate on the values of `BE` on the ring `Rg`.
pub trait CoreTestProver<BE: Backend, Rg: Ring>:
    VHEHandleImpl
    + VHECircuitPrepareImpl
    + VHESessionImpl
    + VHECommitSizeImpl<BE>
    + VHECommitImpl<BE, Rg>
    + VHESessionFeedImpl<BE, Rg>
    + VHEVerifyImpl<BE>
{
}

impl<P, BE: Backend, Rg: Ring> CoreTestProver<BE, Rg> for P where
    P: VHEHandleImpl
        + VHECircuitPrepareImpl
        + VHESessionImpl
        + VHECommitSizeImpl<BE>
        + VHECommitImpl<BE, Rg>
        + VHESessionFeedImpl<BE, Rg>
        + VHEVerifyImpl<BE>
{
}

/// The verdict on the proof of a run of `circuit` that left `trace`, relative to anchors to `secrets`, each a secret
/// of its distribution, or to `key`, a key the prover commits to. `read` gives the derivation the columns it reads,
/// `feed` feeds the operands left and `hold` writes what the verifier holds.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn verdict<'r, P: CoreTestProver<BE, Rg>, BE: CaptureBase<Rg>, Rg: Ring>(
    module: &Module<BE>,
    params: &P::Params,
    circuit: &Circuit<Rg>,
    trace: &Trace<BE, Rg>,
    secrets: &[&Secret<BE, Rg>],
    key: Option<&Key<BE, Rg>>,
    read: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'r, BE, Rg>, usize)>,
    feed: &dyn Fn(&Prover<P>, &mut ProverSession<'_, P>),
    hold: &dyn Fn(&mut ChainBindings<'_, BE>),
) -> Result<()> {
    let (prover, verifier) = (Prover::<P>::new(params), Verifier::<P>::new(params));
    let mut anchors: Vec<Anchor> = Vec::new();
    let mut openings: Vec<Opening<P>> = Vec::new();
    for sk in secrets {
        let (mut anchor, mut opening) = (Anchor::default(), Opening::default());
        let layouts = circuit.anchor_layouts(anchors.len());
        let law = AnchorLaw::Secret(*sk.dist());
        let view = GLWESecretToBackendRef::<BE, Rg>::to_backend_ref(*sk);
        with_scratch::<BE, _>(prover.vhe_commit_tmp_bytes(module, &layouts), |scratch| {
            prover.vhe_commit(
                module,
                law,
                &mut anchor,
                &mut opening,
                &[scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(&view.data)],
                &layouts,
                &mut module.source([9; 32]),
                &mut ProofArena::alloc(prover.vhe_commit_arena_bytes(module, &layouts)),
                scratch,
            )
        });
        let mut arena = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(&layouts));
        verifier.vhe_anchor_verify(law, &anchor, &layouts, &mut arena)?;
        anchors.push(anchor);
        openings.push(opening);
    }
    if let Some(key) = key {
        let (mut anchor, mut opening) = (Anchor::default(), Opening::default());
        with_scratch::<BE, _>(prover.gglwe_commit_tmp_bytes(module, key), |scratch| {
            prover.gglwe_commit(
                module,
                &mut anchor,
                &mut opening,
                key,
                &mut module.source([9; 32]),
                &mut ProofArena::alloc(prover.gglwe_commit_arena_bytes(module, key)),
                scratch,
            )
        });
        let layouts = gglwe_circuit_layouts(key);
        assert_eq!(layouts, circuit.anchor_layouts(anchors.len()));
        let mut arena = ProofArena::alloc(verifier.vhe_anchor_verify_arena_bytes(&layouts));
        verifier.vhe_anchor_verify(AnchorLaw::Canonical, &anchor, &layouts, &mut arena)?;
        anchors.push(anchor);
        openings.push(opening);
    }
    let anchors: Vec<&Anchor> = anchors.iter().collect();
    let openings: Vec<&Opening<P>> = openings.iter().collect();

    let chain: CircuitChain = CircuitChain::new(
        vec![circuit.clone()],
        vec![CircuitChainBlock::in_order(0, circuit, Vec::new())],
    );
    let prepared = prover.vhe_prover_circuit_prepare(circuit);
    let circuits = [&prepared];
    let mut arena: ProofArena<P> = ProofArena::alloc(prover.vhe_session_arena_bytes(&circuits, &chain));
    let mut session = prover.vhe_session_open(
        &circuits,
        &chain,
        &anchors,
        &openings,
        &mut module.source([10; 32]),
        &mut arena,
    );
    with_scratch::<BE, _>(prover.vhe_session_derive_tmp_bytes(module, circuit, trace), |scratch| {
        prover.vhe_session_derive(module, &mut session, trace, read, scratch)
    });
    feed(&prover, &mut session);
    let mut proof = Proof::default();
    prover.vhe_session_finish(&mut proof, session);

    let mut bindings = ChainBindings::alloc(&chain);
    hold(&mut bindings);
    let prepared = verifier.vhe_verifier_circuit_prepare(circuit);
    let circuits = [&prepared];
    let mut arena: ProofArena<P> = ProofArena::alloc(verifier.vhe_verify_arena_bytes(module, &circuits, &chain));
    with_scratch::<BE, _>(verifier.vhe_verify_tmp_bytes(module, &circuits, &chain), |scratch| {
        verifier.vhe_verify(module, &circuits, &bindings, &anchors, &proof, &mut arena, scratch)
    })
}

/// The trace of `run`, each of whose roundings is a product of `circuit`, in order.
fn traced<P: CoreTestProver<BE, Rg>, BE: CaptureBase<Rg>, Rg: Ring>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    run: impl FnOnce(&Module<Capturing<BE>>),
) -> Trace<BE, Rg> {
    let mut trace: Trace<BE, Rg> = Trace::alloc(module, circuit, P::ROUNDING);
    let rounds: Vec<Option<usize>> = (0..circuit.products().len()).map(Some).collect();
    trace_run(module, &mut trace, &rounds, run);
    trace
}

/// `verdict` accepts the output of a run and rejects each of `altered`.
fn assert_verdicts<T>(case: &str, output: &T, altered: impl IntoIterator<Item = T>, verdict: impl Fn(&T) -> Result<()>) {
    let accepted = verdict(output);
    assert!(accepted.is_ok(), "{case}: the proof of the run is refused, {accepted:?}");
    for (i, altered) in altered.into_iter().enumerate() {
        assert_eq!(
            verdict(&altered),
            Err(VHEError::Rejected),
            "{case}: the proof of altered output {i} is not rejected"
        );
    }
}

/// `ct` with one coefficient of its first limb one unit away, in its body and in its last column.
fn altered_glwe<BE: CaptureBase<Rg>, Rg: Ring>(module: &Module<BE>, ct: &Ct<BE, Rg>) -> [Ct<BE, Rg>; 2] {
    [0, ct.data().cols() - 1].map(|col| {
        let mut host = download_vec_znx::<BE, Rg>(ct.data());
        host.at_mut(col, 0)[1] ^= 1;
        let mut altered: Ct<BE, Rg> = module.glwe_alloc(ct.base2k, ct.max_k(), ct.rank());
        altered.set_k(ct.k);
        altered.data = upload_vec_znx::<BE, Rg>(&host);
        altered.canonical = ct.canonical;
        altered
    })
}

/// `key` with one coefficient of a first limb one unit away, in its first body and in the last column of its last row.
fn altered_gglwe<BE: CaptureBase<Rg>, Rg: Ring>(module: &Module<BE>, key: &Key<BE, Rg>) -> [Key<BE, Rg>; 2] {
    let shape = key.data().shape();
    [(0, 0, 0), (shape.rows() - 1, shape.cols_in() - 1, shape.cols_out() - 1)].map(|(row, col_in, col_out)| {
        let mut host = download_mat_znx::<BE, Rg>(key.data());
        host.at_mut(row, col_in).at_mut(col_out, 0)[1] ^= 1;
        let mut altered: Key<BE, Rg> = module.gglwe_alloc_from_infos(key);
        altered.data = upload_mat_znx::<BE, Rg>(&host);
        altered
    })
}

fn secret<BE: CaptureBase<Rg>, Rg: Ring>(module: &Module<BE>, rank: usize, seed: u8) -> Secret<BE, Rg>
where
    Module<BE>: GLWESecretSampling<BE, Rg>,
{
    let mut sk: Secret<BE, Rg> = module.glwe_secret_alloc(rank.into());
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source([seed; 32]));
    sk
}

/// The proof of a secret-key encryption: of a public plaintext and of one the prover hides within a bound, at ranks
/// 1 and 2, into a ciphertext at a precision of whole limbs or not, and into one allocated past its precision. The
/// plaintext can be more precise than the ciphertext, or be allocated past the limbs of both precisions.
pub fn test_glwe_encrypt_sk_proven<P: CoreTestProver<BE, Rg>, BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    BE: CaptureBase<Rg>,
    Module<BE>: GLWESecretSampling<BE, Rg> + GLWESecretPreparedFactory<BE, Rg>,
    Module<Capturing<BE>>: GLWEEncryptSk<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    for rank in [1usize, 2] {
        let sk: Secret<BE, Rg> = secret(module, rank, 1);
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);
        for (k, capacity) in [
            (3 * base2k, 3 * base2k),
            (3 * base2k + 1, 3 * base2k + 1),
            (2 * base2k + 1, 4 * base2k),
            (2 * base2k, 4 * base2k),
        ] {
            for (k_pt, bound) in [(2 * base2k, None), (base2k + base2k / 2, Some(1)), (3 * base2k, Some(1))] {
                let case = format!("rank {rank}, k {k} of {capacity}, plaintext at {k_pt} within {bound:?}");
                let mut ct: Ct<BE, Rg> = module.glwe_alloc(base2k.into(), capacity.into(), rank.into());
                ct.set_k(k.into());
                let mut pt: GLWEPlaintext<BE::OwnedBuf, i64, Rg> =
                    module.glwe_plaintext_alloc(base2k.into(), (3 * base2k).into());
                pt.set_k(k_pt.into());
                let mut host = download_vec_znx::<BE, Rg>(pt.data());
                let last: usize = k_pt.div_ceil(base2k) - 1;
                for (i, x) in host.at_mut(0, last).iter_mut().enumerate() {
                    *x = ((i % 3) as i64 - 1) << ((last + 1) * base2k - k_pt);
                }
                pt.data = upload_vec_znx::<BE, Rg>(&host);

                let circuit: Circuit<Rg> = glwe_encrypt_sk_circuit(&ct, &pt, bound, module.prng());
                let trace = traced::<P, BE, Rg>(module, &circuit, |captured| {
                    with_scratch::<BE, _>(captured.glwe_encrypt_sk_with_plaintext_tmp_bytes(&ct, &pt), |scratch| {
                        captured.glwe_encrypt_sk(
                            &mut Captured::new(&mut ct),
                            &Captured::new(&pt),
                            &CapturedSecret::new(GLWESecretPreparedToBackendRef::<BE, Rg>::to_backend_ref(&sk_prepared)),
                            &mut module.source([2; 32]),
                            &mut module.source([3; 32]),
                            &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                        )
                    })
                });
                let plaintext: usize = circuit.column(CircuitOperandRole::Plaintext, 0, 0);
                assert_verdicts(&case, &ct, altered_glwe::<BE, Rg>(module, &ct), |ct| {
                    verdict::<P, BE, Rg>(
                        module,
                        params,
                        &circuit,
                        &trace,
                        &[&sk],
                        None,
                        &|_| None,
                        &|prover, session| {
                            let pt = vec_znx_backend_ref::<BE, Rg>(pt.data());
                            prover.vhe_session_feed(module, session, plaintext, &pt, 0);
                            prover.glwe_session_feed(module, session, CircuitOperandRole::Output, 0, ct);
                        },
                        &|bindings| {
                            if bound.is_none() {
                                module.glwe_bind(bindings, 0, CircuitOperandRole::Plaintext, 0, &pt);
                            }
                            module.glwe_bind(bindings, 0, CircuitOperandRole::Output, 0, ct);
                        },
                    )
                });
            }
        }
    }
}

/// The verdicts on the generation of `key` under `secrets`, whose run on `circuit` left `trace`.
#[allow(clippy::type_complexity)]
fn assert_key_verdicts<P: CoreTestProver<BE, Rg>, BE: CaptureBase<Rg>, Rg: Ring>(
    module: &Module<BE>,
    params: &P::Params,
    case: &str,
    circuit: &Circuit<Rg>,
    trace: &Trace<BE, Rg>,
    secrets: &[&Secret<BE, Rg>],
    key: &Key<BE, Rg>,
) {
    let views: Vec<_> = secrets
        .iter()
        .map(|sk| GLWESecretToBackendRef::<BE, Rg>::to_backend_ref(*sk))
        .collect();
    let columns: Vec<_> = views
        .iter()
        .flat_map(|view| (0..view.data.cols()).map(move |col| (view, col)))
        .collect();
    let start: usize = circuit.column(CircuitOperandRole::Output, 0, 0);
    // The columns of the generated key, an output of the circuit, as it lays them out.
    let each = |key: &Key<BE, Rg>, visit: &mut dyn FnMut(usize, &VecZnxBackendRef<'_, BE, Rg>, usize)| {
        let key = GGLWEToBackendRef::<BE, Rg>::to_backend_ref(key);
        let mut value: usize = start;
        for row in 0..key.data.rows() {
            for col_in in 0..key.data.cols_in() {
                let entry = mat_znx_at_backend_ref_from_ref::<BE, Rg>(&key.data, row, col_in);
                for col_out in 0..key.data.cols_out() {
                    visit(value, &entry, col_out);
                    value += 1;
                }
            }
        }
    };
    assert_verdicts(case, key, altered_gglwe::<BE, Rg>(module, key), |key| {
        verdict::<P, BE, Rg>(
            module,
            params,
            circuit,
            trace,
            secrets,
            None,
            &|value| {
                columns
                    .get(value)
                    .map(|(view, col)| (scalar_znx_as_vec_znx_backend_ref_from_ref::<BE, Rg>(&view.data), *col))
            },
            &|prover, session| {
                each(key, &mut |value, entry, col| {
                    prover.vhe_session_feed(module, session, value, entry, col)
                })
            },
            &|bindings| {
                each(key, &mut |value, entry, col| {
                    let written = bindings.write(module, 0, value, key.base2k().into(), entry, col);
                    assert_eq!(written, Ok(()))
                })
            },
        )
    });
}

/// The proof of the generation of a switching key, at several ranks, with digits of whole limbs and not and with a
/// row offset.
pub fn test_glwe_switching_key_encrypt_sk_proven<P: CoreTestProver<BE, Rg>, BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    BE: CaptureBase<Rg>,
    Module<BE>: GLWESecretSampling<BE, Rg>,
    Module<Capturing<BE>>: GLWESwitchingKeyEncryptSk<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    for (rank_in, rank_out, k_digit, k_offset, dnum) in [
        (1usize, 1usize, base2k, 0usize, 2usize),
        (2, 1, 2 * base2k, 0, 2),
        (1, 2, base2k + base2k / 2, 0, 2),
        (2, 2, base2k, 3, 3),
    ] {
        let case = format!("ranks {rank_in} to {rank_out}, digits of {k_digit}, offset {k_offset}");
        let (sk_in, sk_out) = (secret::<BE, Rg>(module, rank_in, 1), secret::<BE, Rg>(module, rank_out, 4));
        let mut key: GLWESwitchingKey<BE::OwnedBuf, i64, Rg> =
            module.glwe_switching_key_alloc_from_infos(&GLWESwitchingKeyLayout {
                n: module.n().into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_aux: (k_digit + module.log_n()).into(),
                k_digit: k_digit.into(),
                k_offset: k_offset.into(),
                rank_in: rank_in.into(),
                rank_out: rank_out.into(),
            });
        let circuit: Circuit<Rg> = glwe_switching_key_encrypt_sk_circuit(&key, module.prng());
        let trace = traced::<P, BE, Rg>(module, &circuit, |captured| {
            with_scratch::<BE, _>(captured.glwe_switching_key_encrypt_sk_tmp_bytes(&key), |scratch| {
                captured.glwe_switching_key_encrypt_sk(
                    &mut key,
                    &sk_in,
                    &sk_out,
                    &mut module.source([2; 32]),
                    &mut module.source([3; 32]),
                    &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                )
            })
        });
        assert_key_verdicts::<P, BE, Rg>(module, params, &case, &circuit, &trace, &[&sk_in, &sk_out], &key.key);
    }
}

/// The proof of the generation of an automorphism key, for Galois elements of both signs whose inverses fall in
/// both halves of the cyclotomic order of the ring.
pub fn test_glwe_automorphism_key_encrypt_sk_proven<P: CoreTestProver<BE, Rg>, BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    BE: CaptureBase<Rg>,
    Module<BE>: GLWESecretSampling<BE, Rg>,
    Module<Capturing<BE>>: GLWEAutomorphismKeyEncryptSk<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let order: i64 = Rg::CYCLOTOMIC_ORDER_FACTOR * module.n() as i64;
    let elements = (0..6).scan(1i64, |p, _| {
        let element = *p;
        *p = *p * 5 % order;
        Some(element)
    });
    for (index, p) in elements.flat_map(|p| [p, -p]).enumerate() {
        let rank: usize = 1 + index / 2 % 2;
        let sk: Secret<BE, Rg> = secret(module, rank, 1);
        let mut key: GLWEAutomorphismKey<BE::OwnedBuf, i64, Rg> =
            module.glwe_automorphism_key_alloc_from_infos(&GLWEAutomorphismKeyLayout {
                n: module.n().into(),
                base2k: base2k.into(),
                dnum: 2usize.into(),
                k_aux: (base2k + module.log_n()).into(),
                k_digit: base2k.into(),
                rank: rank.into(),
            });
        let circuit: Circuit<Rg> = glwe_automorphism_key_encrypt_sk_circuit(&key, p, module.prng());
        let trace = traced::<P, BE, Rg>(module, &circuit, |captured| {
            with_scratch::<BE, _>(captured.glwe_automorphism_key_encrypt_sk_tmp_bytes(&key), |scratch| {
                captured.glwe_automorphism_key_encrypt_sk(
                    &mut key,
                    p,
                    &sk,
                    &mut module.source([2; 32]),
                    &mut module.source([3; 32]),
                    &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                )
            })
        });
        let case = format!("rank {rank}, Galois element {p}");
        assert_key_verdicts::<P, BE, Rg>(module, params, &case, &circuit, &trace, &[&sk], &key.key);
    }
}

/// The proof of the generation of a tensor key, at ranks 1 and 2.
pub fn test_glwe_tensor_key_encrypt_sk_proven<P: CoreTestProver<BE, Rg>, BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    params: &P::Params,
) where
    BE: CaptureBase<Rg>,
    Module<BE>: GLWESecretSampling<BE, Rg>,
    Module<Capturing<BE>>: GLWETensorKeyEncryptSk<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    for rank in [1usize, 2] {
        let sk: Secret<BE, Rg> = secret(module, rank, 1);
        let mut key: GLWETensorKey<BE::OwnedBuf, i64, Rg> = module.glwe_tensor_key_alloc_from_infos(&GLWETensorKeyLayout {
            n: module.n().into(),
            base2k: base2k.into(),
            dnum: 2usize.into(),
            k_aux: (base2k + module.log_n()).into(),
            k_digit: base2k.into(),
            rank: rank.into(),
        });
        let circuit: Circuit<Rg> = glwe_tensor_key_encrypt_sk_circuit(&key, module.prng());
        let trace = traced::<P, BE, Rg>(module, &circuit, |captured| {
            with_scratch::<BE, _>(captured.glwe_tensor_key_encrypt_sk_tmp_bytes(&key), |scratch| {
                captured.glwe_tensor_key_encrypt_sk(
                    &mut key,
                    &sk,
                    &mut module.source([2; 32]),
                    &mut module.source([3; 32]),
                    &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                )
            })
        });
        let case = format!("rank {rank}");
        assert_key_verdicts::<P, BE, Rg>(module, params, &case, &circuit, &trace, &[&sk], &key.0);
    }
}

/// The proof of the key switches of
/// [`test_glwe_keyswitch_captured`](crate::test_suite::capture::test_glwe_keyswitch_captured), under a key the
/// verifier holds and under one it has an anchor to, with an input and an output allocated past their precisions.
pub fn test_glwe_keyswitch_proven<P: CoreTestProver<BE, Rg>, BE, Rg: Ring>(module: &Module<BE>, base2k: usize, params: &P::Params)
where
    BE: CaptureBase<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
    Module<Capturing<BE>>: GLWEKeyswitch<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    for (index, case) in cases(base2k).iter().enumerate() {
        let (a_infos, res_infos, key_infos, read) = layouts(module.n(), module.log_n(), base2k, case);
        let view_infos = key_infos.at_k_digit(read).unwrap();
        let (tight, key, key_prepared) = operands::<BE, Rg>(module, &a_infos, &key_infos);
        let view = key_prepared.with_k_digit(read).unwrap();
        // A negated input holds the digit `+2^(base2k - 1)`, canonical but no output of a normalization.
        for (spare, anchored, negated) in [(0, false, false), (0, true, false), (base2k, false, false), (0, false, true)] {
            let mut a: Ct<BE, Rg> = module.glwe_alloc(a_infos.base2k, (a_infos.k.as_usize() + spare).into(), a_infos.rank);
            a.set_k(a_infos.k);
            for col in 0..=a_infos.rank.as_usize() {
                let tight = vec_znx_backend_ref::<BE, Rg>(tight.data());
                BE::vec_znx_copy(module, &mut vec_znx_backend_mut::<BE, Rg>(&mut a.data), col, &tight, col);
                if negated {
                    BE::vec_znx_negate_assign(module, &mut vec_znx_backend_mut::<BE, Rg>(&mut a.data), col);
                }
            }
            a.set_canonical(true);
            let mut res: Ct<BE, Rg> =
                module.glwe_alloc(res_infos.base2k, (res_infos.k.as_usize() + spare).into(), res_infos.rank);
            res.set_k(res_infos.k);
            let circuit: Circuit<Rg> = glwe_keyswitch_circuit(&res, &a, &key_infos, read, anchored);
            let trace = traced::<P, BE, Rg>(module, &circuit, |captured| {
                with_scratch::<BE, _>(captured.glwe_keyswitch_tmp_bytes(&res, &a, &view_infos), |scratch| {
                    captured.glwe_keyswitch(
                        &mut Captured::new(&mut res),
                        &Captured::new(&a),
                        &captured_key(&view),
                        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                    )
                })
            });
            let case = format!("case {index}, {spare} spare bits, key anchored: {anchored}, input negated: {negated}");
            assert_verdicts(&case, &res, altered_glwe::<BE, Rg>(module, &res), |res| {
                verdict::<P, BE, Rg>(
                    module,
                    params,
                    &circuit,
                    &trace,
                    &[],
                    anchored.then_some(&key),
                    &|value| (value <= a_infos.rank.as_usize()).then(|| (vec_znx_backend_ref::<BE, Rg>(a.data()), value)),
                    &|prover, session| {
                        prover.glwe_session_feed(module, session, CircuitOperandRole::Input, 0, &a);
                        if !anchored {
                            prover.gglwe_session_feed(module, session, 0, &key);
                        }
                        prover.glwe_session_feed(module, session, CircuitOperandRole::Output, 0, res);
                    },
                    &|bindings| {
                        module.glwe_bind(bindings, 0, CircuitOperandRole::Input, 0, &a);
                        if !anchored {
                            module.gglwe_bind(bindings, 0, &key);
                        }
                        module.glwe_bind(bindings, 0, CircuitOperandRole::Output, 0, res);
                    },
                )
            });
        }
    }
}

/// What the operands of a proof refuse on the key switch of
/// [`test_glwe_keyswitch_proven`], before any write: the session still waits for what it waited for, the bindings
/// hold what they held, and the proof is accepted.
pub fn test_core_operands_refused<P: CoreTestProver<BE, Rg>, BE, Rg: Ring>(module: &Module<BE>, base2k: usize, params: &P::Params)
where
    BE: CaptureBase<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
    Module<Capturing<BE>>: GLWEKeyswitch<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (a_infos, res_infos, key_infos, read) = layouts(module.n(), module.log_n(), base2k, &cases(base2k)[0]);
    let (a, key, key_prepared) = operands::<BE, Rg>(module, &a_infos, &key_infos);
    let mut res: Ct<BE, Rg> = module.glwe_alloc_from_infos(&res_infos);
    let circuit: Circuit<Rg> = glwe_keyswitch_circuit(&res, &a, &key_infos, read, false);
    let trace = traced::<P, BE, Rg>(module, &circuit, |captured| {
        with_scratch::<BE, _>(captured.glwe_keyswitch_tmp_bytes(&res, &a, &key_infos), |scratch| {
            captured.glwe_keyswitch(
                &mut Captured::new(&mut res),
                &Captured::new(&a),
                &captured_key(&GGLWEPreparedToBackendRef::<BE, Rg>::to_backend_ref(&key_prepared)),
                &mut scratch.borrow().into_backend::<Capturing<BE>>(),
            )
        })
    });

    // A limb wider than the operands of the circuit, then an input whose digits are not canonical.
    let wide: Ct<BE, Rg> = module.glwe_alloc(a_infos.base2k, (a_infos.k.as_usize() + base2k).into(), a_infos.rank);
    let wide_key: Key<BE, Rg> = module.gglwe_alloc_from_infos(&GGLWELayout {
        k_aux: (key_infos.k_aux.as_usize() + base2k).into(),
        ..key_infos
    });
    let mut lazy: Ct<BE, Rg> = module.glwe_alloc_from_infos(&a_infos);
    lazy.set_canonical(false);

    let accepted = verdict::<P, BE, Rg>(
        module,
        params,
        &circuit,
        &trace,
        &[],
        None,
        &|value| (value <= a_infos.rank.as_usize()).then(|| (vec_znx_backend_ref::<BE, Rg>(a.data()), value)),
        &|prover, session| {
            let mut refuse = |message: &str, feed: &dyn Fn(&mut ProverSession<'_, P>)| {
                let state = |s: &ProverSession<'_, P>| (s.block(), s.pending(), s.pending_accumulators(), s.pending_carries());
                assert_refusal(message, session, |s| state(s), |s| feed(s));
            };
            for (role, index, ct) in [
                (CircuitOperandRole::Input, 1, &a),
                (CircuitOperandRole::Input, 0, &wide),
                (CircuitOperandRole::Output, 0, &a),
            ] {
                refuse(
                    "the circuit of the block in progress has no such operand at the layout of this ciphertext",
                    &|s| prover.glwe_session_feed(module, s, role, index, ct),
                );
            }
            refuse("a ciphertext the circuit reads as it is fed is not canonical", &|s| {
                prover.glwe_session_feed(module, s, CircuitOperandRole::Input, 0, &lazy)
            });
            const KEY: &str = "the session does not wait for the columns of this evaluation key";
            refuse(KEY, &|s| prover.gglwe_session_feed(module, s, 1, &key));
            refuse(KEY, &|s| prover.gglwe_session_feed(module, s, 0, &wide_key));
            prover.gglwe_session_feed(module, session, 0, &key);
            prover.glwe_session_feed(module, session, CircuitOperandRole::Input, 0, &a);
            prover.glwe_session_feed(module, session, CircuitOperandRole::Output, 0, &res);
        },
        &|bindings| {
            module.glwe_bind(bindings, 0, CircuitOperandRole::Input, 0, &a);
            module.glwe_bind(bindings, 0, CircuitOperandRole::Output, 0, &res);
            module.gglwe_bind(bindings, 0, &key);
            let mut refuse = |message: &str, bind: &dyn Fn(&mut ChainBindings<'_, BE>)| {
                let held = |bindings: &ChainBindings<'_, BE>| -> Vec<Vec<u8>> {
                    let columns = (0..circuit.values().len()).filter_map(|value| bindings.get(0, value));
                    columns
                        .map(|column| match column {
                            ByRing::Standard(a) => BE::to_host_bytes(a.data()),
                            ByRing::Invariant(a) => BE::to_host_bytes(a.data()),
                        })
                        .collect()
                };
                assert_refusal(message, bindings, |bindings| held(bindings), |bindings| bind(bindings));
            };
            const OPERAND: &str = "the bindings do not hold this operand at the layout of this ciphertext";
            refuse(OPERAND, &|b| module.glwe_bind(b, 0, CircuitOperandRole::Input, 0, &wide));
            refuse(OPERAND, &|b| module.glwe_bind(b, 0, CircuitOperandRole::Input, 1, &a));
            refuse("a ciphertext the circuit reads as it is held is not canonical", &|b| {
                module.glwe_bind(b, 0, CircuitOperandRole::Input, 0, &lazy)
            });
            const KEY: &str = "the bindings do not hold this evaluation key";
            refuse(KEY, &|b| module.gglwe_bind(b, 0, &wide_key));
            refuse(KEY, &|b| module.gglwe_bind(b, 1, &key));
        },
    );
    assert!(accepted.is_ok(), "the proof of the run is refused, {accepted:?}");
}

/// Registers the proofs of the operations of the crate by `prover` on the values of `backend`, on `ring`.
///
/// `base2k` is at least 8, and a product of two digits at that radix and degree `n` is exact on `backend`.
#[macro_export]
macro_rules! core_vhe_test_suite {
    (
        mod $modname:ident,
        prover = $prover:ty,
        params = $params:expr,
        backend = $backend:ty,
        ring = $ring:ty,
        n = $n:expr,
        base2k = $base2k:expr $(,)?
    ) => {
        mod $modname {
            use ::poulpy_hal::layouts::Module;
            use $crate::test_suite::vhe::proof;

            #[test]
            fn test_glwe_encrypt_sk_proven() {
                proof::test_glwe_encrypt_sk_proven::<$prover, $backend, $ring>(&Module::new($n), $base2k, &$params);
            }

            #[test]
            fn test_glwe_switching_key_encrypt_sk_proven() {
                proof::test_glwe_switching_key_encrypt_sk_proven::<$prover, $backend, $ring>(&Module::new($n), $base2k, &$params);
            }

            #[test]
            fn test_glwe_automorphism_key_encrypt_sk_proven() {
                proof::test_glwe_automorphism_key_encrypt_sk_proven::<$prover, $backend, $ring>(
                    &Module::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_glwe_tensor_key_encrypt_sk_proven() {
                proof::test_glwe_tensor_key_encrypt_sk_proven::<$prover, $backend, $ring>(&Module::new($n), $base2k, &$params);
            }

            #[test]
            fn test_glwe_keyswitch_proven() {
                proof::test_glwe_keyswitch_proven::<$prover, $backend, $ring>(&Module::new($n), $base2k, &$params);
            }

            #[test]
            fn test_core_operands_refused() {
                proof::test_core_operands_refused::<$prover, $backend, $ring>(&Module::new($n), $base2k, &$params);
            }
        }
    };
}
