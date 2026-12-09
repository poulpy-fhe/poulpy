//! Collective public key over three parties: a ciphertext encrypted
//! under the finalized key decrypts under the ideal secret.

use poulpy_core::{
    DEFAULT_SIGMA_XE, Distribution, GLWEEncryptPk, GLWEEncryptPkSmudged, GLWEEncryptSk, GLWENoise, GLWEPublicKeyGenerate,
    GetDistributionMut, Noise,
    api::{GLWEPublicKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPublicKey, GLWEPublicKeyAlloc,
        GLWEPublicKeyCompressedSeedMut, GLWEPublicKeyPrepared, GLWESecret, GLWESecretAlloc, GLWESecretPrepared, LWEInfos, Rank,
        TorusPrecision,
    },
    test_suite::with_scratch,
};
use poulpy_hal::{
    AlignedBuf,
    api::{ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddScalarAssign, VecZnxFillUniformSource},
    layouts::{DataViewMut, HostBackend, HostDataMut, HostDataRef, Module, ReaderFrom, ScratchOwned, Standard, WriterTo},
    source::Source,
    test_suite::vec_znx_backend_mut,
};

use super::fixtures::{
    BASE2K, K, PARTIES, RANK, SEEDS, Secret, assert_refuses_with, assert_short_scratch_panics, collective_public_key,
    ideal_secret, party_secrets,
};
use crate::{api::MHEGLWEPublicKeyProtocol, layouts::MHEGLWEPublicKeyShareAlloc};

pub fn test_glwe_public_key<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE>
        + MHEGLWEPublicKeyProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + VecZnxAddScalarAssign<BE>
        + GLWEPublicKeyPreparedFactory<BE>
        + GLWEEncryptPk<BE>
        + GLWENoise<BE>
        + VecZnxFillUniformSource<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k: K,
        rank: RANK,
    };

    let parties = party_secrets(module);
    let sk_ideal = ideal_secret(module, &parties);
    let pk_prepared = collective_public_key(module, &parties, &layout);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_noise_tmp_bytes(&layout));

    // A mismatch in the last entry must be rejected before an earlier entry
    // changes, including its coefficients and the aggregate's provenance.
    let mut acc = module.mhe_glwe_public_key_share_alloc_from_infos(&layout);
    let mut share = module.mhe_glwe_public_key_share_alloc_from_infos(&layout);
    for (i, dst) in [&mut acc, &mut share].into_iter().enumerate() {
        let gen_bytes = module.mhe_glwe_public_key_share_gen_tmp_bytes(&layout);
        if i == 0 {
            let before = dst.clone();
            let mut source_xe = Source::new([70u8; 32]);
            // The core generation, the body's only call, checks the same query.
            assert_short_scratch_panics::<BE>(
                gen_bytes,
                "insufficient scratch for compressed GLWE public key generation",
                |s| module.mhe_glwe_public_key_share_gen(dst, &parties[0].1, SEEDS[0].into(), &mut source_xe, s),
            );
            assert!(*dst == before);
            assert_eq!(source_xe.next_i64(), Source::new([70u8; 32]).next_i64());
        }
        with_scratch::<BE, _>(gen_bytes, |s| {
            module.mhe_glwe_public_key_share_gen(dst, &parties[i].1, SEEDS[0].into(), &mut Source::new([70 + i as u8; 32]), s)
        });
    }
    let mut flipped = *share.seed_mut()[RANK.as_usize() - 1].as_bytes();
    flipped[0] ^= 1;
    share.seed_mut()[RANK.as_usize() - 1] = flipped.into();
    let unchanged = acc.clone();
    super::fixtures::assert_panics_with("invalid aggregation: seeds differ", || {
        module.mhe_glwe_public_key_share_aggregate(&mut acc, &share);
    });
    assert!(acc == unchanged);
    super::fixtures::assert_collective_metadata(&acc, 1);

    let mut pt: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&layout);
    module.vec_znx_fill_uniform_source(
        BASE2K.as_usize(),
        K.as_usize(),
        &mut vec_znx_backend_mut::<BE, Standard>(pt.data_mut()),
        0,
        &mut Source::new([30u8; 32]),
    );
    let mut ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    with_scratch::<BE, _>(module.glwe_encrypt_pk_tmp_bytes(&layout, &layout), |s| {
        module.glwe_encrypt_pk(
            &mut ct,
            &pt,
            &pk_prepared,
            &mut Source::new([31u8; 32]),
            &mut Source::new([32u8; 32]),
            s,
        )
    });

    super::fixtures::assert_collective_metadata(&ct, PARTIES);

    // Sum_l u_l e_l over rank entries whose errors sum PARTIES errors, plus <e_1, s> with ideal-secret variance PARTIES / 2.
    let n = module.n() as f64;
    let rank = RANK.as_usize() as f64;
    let variance = 2.0 * rank * n * 0.5 * PARTIES as f64 * DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE;
    super::fixtures::assert_fresh_noise(&ct, variance + DEFAULT_SIGMA_XE.powi(2), K);
    let mut components = vec![DEFAULT_SIGMA_XE.powi(2); RANK.as_usize() + 1];
    components[0] += rank * n * 0.5 * PARTIES as f64 * DEFAULT_SIGMA_XE.powi(2);
    super::fixtures::assert_noise_components(&ct, &components);
    let bound = variance.sqrt().log2() - K.as_usize() as f64 + 1.25_f64.log2();
    let noise: f64 = module.glwe_noise(&ct, &pt, &sk_ideal, &mut scratch.borrow()).std().log2();
    assert!(noise <= bound, "noise {noise} above bound {bound}");
}

/// Actual SK, single-PK and collective-PK producers replace a reused
/// ciphertext's component noise metadata, including its precision and secret.
pub fn test_ciphertext_encryption_noise_tags<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE>
        + MHEGLWEPublicKeyProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWEPublicKeyPreparedFactory<BE>
        + GLWEPublicKeyGenerate<BE>
        + GLWEEncryptSk<BE>
        + GLWEEncryptPk<BE>
        + GLWEEncryptPkSmudged<BE>
        + GLWENoise<BE>
        + VecZnxAddScalarAssign<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let key_k = TorusPrecision(K.0 + 2 * BASE2K.0);
    let key_layout = GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k: key_k,
        rank: RANK,
    };
    let sigma2 = DEFAULT_SIGMA_XE.powi(2);
    let rank_n = RANK.as_usize() as f64 * module.n() as f64;
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .glwe_noise_tmp_bytes(&key_layout)
            .max(module.glwe_public_key_generate_tmp_bytes(&key_layout))
            .max(module.glwe_public_key_prepare_tmp_bytes(&key_layout)),
    );

    for base in [
        Distribution::TernaryProb(0.5),
        Distribution::TernaryProb(2.0 / 3.0),
        Distribution::BinaryProb(0.5),
    ] {
        let second = match base {
            Distribution::TernaryProb(p) | Distribution::BinaryProb(p) => p,
            _ => unreachable!(),
        };
        let mut secrets = Vec::new();
        let mut aggregate = module.mhe_glwe_public_key_share_alloc_from_infos(&key_layout);
        let mut share = module.mhe_glwe_public_key_share_alloc_from_infos(&key_layout);
        for i in 0..PARTIES {
            let mut sk: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(RANK);
            let mut source = Source::new([100 + i as u8; 32]);
            match base {
                Distribution::TernaryProb(p) => module.glwe_secret_fill_ternary_prob(&mut sk, p, &mut source),
                Distribution::BinaryProb(p) => module.glwe_secret_fill_binary_prob(&mut sk, p, &mut source),
                _ => unreachable!(),
            }
            let mut prepared: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(RANK);
            module.glwe_secret_prepare(&mut prepared, &sk);
            let dst = if i == 0 { &mut aggregate } else { &mut share };
            with_scratch::<BE, _>(module.mhe_glwe_public_key_share_gen_tmp_bytes(&key_layout), |s| {
                module.mhe_glwe_public_key_share_gen(dst, &prepared, SEEDS[0].into(), &mut Source::new([110 + i as u8; 32]), s)
            });
            if i > 0 {
                module.mhe_glwe_public_key_share_aggregate(&mut aggregate, &share);
            }
            assert_noise_tag(&aggregate, base, i + 1, (i + 1) as f64 * sigma2, key_k);
            let mut components = vec![0.0; RANK.as_usize() + 1];
            components[0] = (i + 1) as f64 * sigma2;
            super::fixtures::assert_noise_components(&aggregate, &components);
            secrets.push((sk, prepared));
        }

        let mut encoded = Vec::new();
        aggregate.write_to(&mut encoded).unwrap();
        let mut decoded = module.mhe_glwe_public_key_share_alloc_from_infos(&key_layout);
        decoded.read_from(&mut encoded.as_slice()).unwrap();
        assert!(decoded == aggregate);
        let mut collective: GLWEPublicKey<AlignedBuf, i64> = module.glwe_public_key_alloc_from_infos(&key_layout);
        let finalize_bytes = module.mhe_glwe_public_key_share_finalize_tmp_bytes();
        let before: GLWEPublicKey<AlignedBuf, i64> = module.glwe_public_key_alloc_from_infos(&key_layout);
        assert_short_scratch_panics::<BE>(finalize_bytes, "invalid finalization: insufficient scratch", |s| {
            module.mhe_glwe_public_key_share_finalize(&mut collective, &decoded, s)
        });
        assert!(collective == before);
        with_scratch::<BE, _>(finalize_bytes, |s| {
            module.mhe_glwe_public_key_share_finalize(&mut collective, &decoded, s)
        });
        assert_noise_tag(&collective, base, PARTIES, PARTIES as f64 * sigma2, key_k);
        let mut collective_prepared: GLWEPublicKeyPrepared<AlignedBuf, BE> =
            module.glwe_public_key_prepared_alloc_from_infos(&key_layout);
        module.glwe_public_key_prepare(&mut collective_prepared, &collective, &mut scratch.borrow());
        assert_noise_tag(&collective_prepared, base, PARTIES, PARTIES as f64 * sigma2, key_k);

        let mut single: GLWEPublicKey<AlignedBuf, i64> = module.glwe_public_key_alloc_from_infos(&key_layout);
        module.glwe_public_key_generate(
            &mut single,
            &secrets[0].1,
            Noise::ENCRYPTION,
            &mut Source::new([120; 32]),
            &mut Source::new([121; 32]),
            &mut scratch.borrow(),
        );
        let mut single_prepared: GLWEPublicKeyPrepared<AlignedBuf, BE> =
            module.glwe_public_key_prepared_alloc_from_infos(&key_layout);
        module.glwe_public_key_prepare(&mut single_prepared, &single, &mut scratch.borrow());
        assert_noise_tag(&single_prepared, base, 1, sigma2, key_k);

        for k in [key_k, TorusPrecision(key_k.0 - 1), TorusPrecision(K.0 - BASE2K.0)] {
            let layout = GLWELayout { k, ..key_layout };
            let mut ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
            let mut pt: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&layout);
            pt.encode_vec_i64(&vec![1; module.n()], k);
            let zero_pt: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&layout);
            let mut source_xu = Source::new([130; 32]);
            let mut source_xe = Source::new([131; 32]);
            let mut source_xa = Source::new([132; 32]);
            let mut source_smudge = Source::new([133; 32]);
            let sk_bytes = module.glwe_encrypt_sk_tmp_bytes(&layout);
            with_scratch::<BE, _>(sk_bytes, |s| {
                module.glwe_encrypt_sk(
                    &mut ct,
                    &pt,
                    &secrets[0].1,
                    Noise::ENCRYPTION,
                    &mut source_xe,
                    &mut source_xa,
                    s,
                )
            });
            assert_noise_tag(&ct, base, 1, sigma2, k);
            let mut sk_components = vec![0.0; RANK.as_usize() + 1];
            sk_components[0] = sigma2;
            super::fixtures::assert_noise_components(&ct, &sk_components);

            for (parties, pk) in [(1, &single_prepared), (PARTIES, &collective_prepared)] {
                let count = parties as f64;
                // E[S^2] = N E[s^2] + N(N-1) E[s]^2. Binary secrets
                // include the cross-party mean term, unlike centered ternary.
                let mean = if matches!(base, Distribution::BinaryProb(_)) {
                    0.5
                } else {
                    0.0
                };
                let secret_second = count * second + count * (count - 1.0) * mean * mean;
                let key_grid_scale = (2.0 * (k.as_usize() as f64 - key_k.as_usize() as f64)).exp2();
                let inherited = rank_n * second * count * sigma2 * key_grid_scale;
                let mask_error = rank_n * secret_second * sigma2;
                let phase_fold = 1.0 + rank_n * secret_second;
                let extra_bits = (key_k.0 - k.0) as usize;
                // Fresh errors are drawn one limb past `k`. Dropped key limbs
                // leave a tail on every key component whose noncentered mean
                // adds up along ring products.
                let sample = super::fixtures::pk_sample(k.as_usize(), key_k.as_usize());
                let fresh_scale = (-2.0 * (sample - k.as_usize()) as f64).exp2();
                let (tau, v_t) = super::fixtures::pk_tail(k.as_usize(), key_k.as_usize());
                let component_rounding = super::fixtures::pk_rounding(k.as_usize(), key_k.as_usize());
                let excess = super::fixtures::pk_coherent_excess(
                    module.n(),
                    RANK.as_usize(),
                    (mean, second),
                    (count * mean, secret_second),
                    (tau, v_t),
                );
                let tail_and_rounding =
                    rank_n * second * phase_fold * (tau * tau + v_t) + phase_fold * component_rounding + excess;
                let ordinary = inherited + (mask_error + sigma2) * fresh_scale + tail_and_rounding;
                let without_body = inherited + mask_error * fresh_scale + tail_and_rounding;
                let pk_bytes = module.glwe_encrypt_pk_tmp_bytes(&layout, &key_layout);
                with_scratch::<BE, _>(pk_bytes, |s| {
                    module.glwe_encrypt_pk(&mut ct, &pt, pk, &mut source_xu, &mut source_xe, s)
                });
                assert_noise_tag(&ct, base, parties, ordinary, k);
                // The estimate is a mean over keys, and at this degree one key sits up
                // to a fifth away from it: each trial draws fresh secrets and a fresh
                // key. Binary secrets are measured by the core suite.
                if extra_bits <= 1 && mean == 0.0 {
                    const TRIALS: usize = 64;
                    let mut trial_seeds = Source::new([140; 32]);
                    let mut trial_ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
                    let mut measured = 0.0;
                    for _ in 0..TRIALS {
                        let trial: Vec<Secret<BE>> = (0..parties)
                            .map(|_| {
                                let mut sk: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc(RANK);
                                module.glwe_secret_fill_ternary_prob(
                                    &mut sk,
                                    second,
                                    &mut Source::new(*trial_seeds.new_public_seed().as_bytes()),
                                );
                                let mut prepared: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(RANK);
                                module.glwe_secret_prepare(&mut prepared, &sk);
                                (sk, prepared)
                            })
                            .collect();
                        let mut trial_pk: GLWEPublicKey<AlignedBuf, i64> = module.glwe_public_key_alloc_from_infos(&key_layout);
                        if parties == 1 {
                            module.glwe_public_key_generate(
                                &mut trial_pk,
                                &trial[0].1,
                                Noise::ENCRYPTION,
                                &mut Source::new(*trial_seeds.new_public_seed().as_bytes()),
                                &mut Source::new(*trial_seeds.new_public_seed().as_bytes()),
                                &mut scratch.borrow(),
                            );
                        } else {
                            let common = trial_seeds.new_public_seed();
                            let mut acc = module.mhe_glwe_public_key_share_alloc_from_infos(&key_layout);
                            let mut share = module.mhe_glwe_public_key_share_alloc_from_infos(&key_layout);
                            for (i, (_, sk)) in trial.iter().enumerate() {
                                let dst = if i == 0 { &mut acc } else { &mut share };
                                let mut source_share = Source::new(*trial_seeds.new_public_seed().as_bytes());
                                with_scratch::<BE, _>(module.mhe_glwe_public_key_share_gen_tmp_bytes(&key_layout), |s| {
                                    module.mhe_glwe_public_key_share_gen(dst, sk, common, &mut source_share, s)
                                });
                                if i > 0 {
                                    module.mhe_glwe_public_key_share_aggregate(&mut acc, &share);
                                }
                            }
                            with_scratch::<BE, _>(finalize_bytes, |s| {
                                module.mhe_glwe_public_key_share_finalize(&mut trial_pk, &acc, s)
                            });
                        }
                        let mut trial_prepared: GLWEPublicKeyPrepared<AlignedBuf, BE> =
                            module.glwe_public_key_prepared_alloc_from_infos(&key_layout);
                        module.glwe_public_key_prepare(&mut trial_prepared, &trial_pk, &mut scratch.borrow());
                        with_scratch::<BE, _>(pk_bytes, |s| {
                            module.glwe_encrypt_pk(&mut trial_ct, &pt, &trial_prepared, &mut source_xu, &mut source_xe, s)
                        });
                        measured += module
                            .glwe_noise(&trial_ct, &pt, &ideal_secret(module, &trial), &mut scratch.borrow())
                            .second_moment();
                    }
                    let estimate = ct.noise().unwrap().phase_noise(module.n()).variance_at(0u32.into());
                    let ratio = measured / (TRIALS as f64 * estimate);
                    assert!(
                        ratio > 0.85 && ratio < 1.15,
                        "collective phase ratio={ratio}, base={base:?}, parties={parties}, gap={extra_bits}"
                    );
                }

                // No limb is dropped this close: each component carries the
                // rounding and an even share of the coherent excess.
                let component_rounding = component_rounding + excess / phase_fold;
                if extra_bits <= 1 {
                    let mut components = vec![sigma2 * fresh_scale + component_rounding; RANK.as_usize() + 1];
                    components[0] += inherited;
                    super::fixtures::assert_noise_components(&ct, &components);
                }
                with_scratch::<BE, _>(pk_bytes, |s| {
                    module.glwe_encrypt_pk_at_col(&mut ct, &zero_pt, RANK.as_usize(), pk, &mut source_xu, &mut source_xe, s)
                });
                assert_noise_tag(&ct, base, parties, ordinary, k);
                with_scratch::<BE, _>(pk_bytes, |s| {
                    module.glwe_encrypt_zero_pk(&mut ct, pk, &mut source_xu, &mut source_xe, s)
                });
                assert_noise_tag(&ct, base, parties, ordinary, k);
                for (flood, variance) in [
                    // Even the encryption noise is a flood at `k`, not a body error at `sample`.
                    (Noise::ENCRYPTION, sigma2),
                    (Noise::Uniform { bits: 4 }, 21.25),
                    (Noise::Gaussian { sigma: 128.0 }, 16384.0),
                ] {
                    let smudged_bytes = module.glwe_encrypt_pk_smudged_tmp_bytes(&layout, &key_layout);
                    with_scratch::<BE, _>(smudged_bytes, |s| {
                        module.glwe_encrypt_pk_smudged(
                            &mut ct,
                            &pt,
                            pk,
                            flood,
                            &mut source_xu,
                            &mut source_xe,
                            &mut source_smudge,
                            s,
                        )
                    });
                    assert_noise_tag(&ct, base, parties, without_body + variance, k);
                    if extra_bits <= 1 {
                        let mut components = vec![sigma2 * fresh_scale + component_rounding; RANK.as_usize() + 1];
                        components[0] = inherited + variance + component_rounding;
                        super::fixtures::assert_noise_components(&ct, &components);
                    }
                }
            }
            // Reusing a collective-PK ciphertext for SK encryption must clear
            // both its amplified estimate and its collective party count.
            with_scratch::<BE, _>(sk_bytes, |s| {
                module.glwe_encrypt_sk(
                    &mut ct,
                    &pt,
                    &secrets[0].1,
                    Noise::ENCRYPTION,
                    &mut source_xe,
                    &mut source_xa,
                    s,
                )
            });
            assert_noise_tag(&ct, base, 1, sigma2, k);
        }
    }
}

fn assert_noise_tag(value: &impl LWEInfos, base: Distribution, parties: usize, variance: f64, k: TorusPrecision) {
    let metadata = value.noise().expect("fresh encryption must record provenance");
    assert_eq!(metadata.secret_distribution().base(), base);
    assert_eq!(metadata.parties(), parties as u64);
    super::fixtures::assert_fresh_noise(value, variance, k);
    assert!((metadata.phase_noise(value.n().as_usize()).std_dev() - variance.sqrt()).abs() <= variance.sqrt() * 1e-12);
}

/// Finalizing a share without a samplable distribution panics; a fresh share has `NONE`.
pub fn test_mhe_glwe_public_key_share_finalize_rejects_dist_none<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE> + MHEGLWEPublicKeyProtocol<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k: K,
        rank: RANK,
    };
    let share = module.mhe_glwe_public_key_share_alloc_from_infos(&layout);
    let mut pk = dirty_public_key(module, &layout);
    let before = dirty_public_key(module, &layout);
    super::fixtures::assert_panics_with("invalid distribution: a public key needs a samplable distribution", || {
        with_scratch::<BE, _>(module.mhe_glwe_public_key_share_finalize_tmp_bytes(), |s| {
            module.mhe_glwe_public_key_share_finalize(&mut pk, &share, s)
        })
    });
    assert!(pk == before);
}

/// Entries sharing a seed share their masks, which makes encryption rank 1 in the ephemerals; a fresh share has zero seeds.
pub fn test_mhe_glwe_public_key_share_finalize_rejects_shared_seed<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE> + MHEGLWEPublicKeyProtocol<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k: K,
        rank: RANK,
    };
    let mut share = module.mhe_glwe_public_key_share_alloc_from_infos(&layout);
    *share.dist_mut() = Distribution::TernaryProb(0.5);
    let mut pk = dirty_public_key(module, &layout);
    let before = dirty_public_key(module, &layout);
    super::fixtures::assert_panics_with("invalid finalization: public key entries share a seed", || {
        with_scratch::<BE, _>(module.mhe_glwe_public_key_share_finalize_tmp_bytes(), |s| {
            module.mhe_glwe_public_key_share_finalize(&mut pk, &share, s)
        })
    });
    assert!(pk == before);
}

/// A public key of `layout` holding other content than a finalization writes, the same on every call.
fn dirty_public_key<BE>(module: &Module<BE>, layout: &GLWELayout) -> GLWEPublicKey<AlignedBuf, i64>
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
{
    let mut pk: GLWEPublicKey<AlignedBuf, i64> = module.glwe_public_key_alloc_from_infos(layout);
    pk.data_mut()
        .data_mut()
        .iter_mut()
        .enumerate()
        .for_each(|(i, x)| *x = (i as u8).wrapping_mul(29).wrapping_add(11));
    *pk.dist_mut() = Distribution::BinaryProb(0.5);
    pk
}

/// Reading a share of another rank fails.
pub fn test_glwe_public_key_share_read_rank_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE>,
{
    let share = module.mhe_glwe_public_key_share_alloc(BASE2K, K, RANK);
    let mut bytes = Vec::new();
    share.write_to(&mut bytes).unwrap();
    let mut res = module.mhe_glwe_public_key_share_alloc(BASE2K, K, Rank(1));
    assert!(res.read_from(&mut bytes.as_slice()).is_err());
}

/// Aggregating shares of different ranks panics.
pub fn test_mhe_glwe_public_key_share_aggregate_rejects_rank_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE> + MHEGLWEPublicKeyProtocol<BE>,
{
    let mut a = module.mhe_glwe_public_key_share_alloc(BASE2K, K, RANK);
    let b = module.mhe_glwe_public_key_share_alloc(BASE2K, K, Rank(1));
    let before = a.clone();
    super::fixtures::assert_panics_with("invalid aggregation: layouts differ", || {
        module.mhe_glwe_public_key_share_aggregate(&mut a, &b);
    });
    assert!(a == before);
}

/// Aggregating shares generated under secrets of different distributions panics.
pub fn test_mhe_glwe_public_key_share_aggregate_rejects_dist_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE> + MHEGLWEPublicKeyProtocol<BE>,
{
    let layout = GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k: K,
        rank: RANK,
    };
    let mut a = module.mhe_glwe_public_key_share_alloc_from_infos(&layout);
    let mut b = module.mhe_glwe_public_key_share_alloc_from_infos(&layout);
    *b.dist_mut() = Distribution::TernaryProb(0.5);
    let before = a.clone();
    super::fixtures::assert_panics_with("invalid aggregation: secret distributions differ", || {
        module.mhe_glwe_public_key_share_aggregate(&mut a, &b);
    });
    assert!(a == before);
}

/// Sharing under a secret without a samplable distribution panics.
pub fn test_mhe_glwe_public_key_share_gen_rejects_secret_none<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWEPublicKeyShareAlloc<BE> + MHEGLWEPublicKeyProtocol<BE> + GLWESecretPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k: K,
        rank: RANK,
    };

    let sk: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(RANK);
    let mut res = module.mhe_glwe_public_key_share_alloc_from_infos(&layout);
    let before = res.clone();
    let mut source_xe = Source::new([10u8; 32]);
    assert_refuses_with::<BE>(
        module.mhe_glwe_public_key_share_gen_tmp_bytes(&layout),
        "invalid secret: a public key share needs a samplable distribution",
        |s| module.mhe_glwe_public_key_share_gen(&mut res, &sk, SEEDS[0].into(), &mut source_xe, s),
    );
    assert!(res == before);
    assert_eq!(source_xe.next_i64(), Source::new([10u8; 32]).next_i64());
}

/// Generating into a share of another degree than the module's, or under a secret of another degree or rank, panics
/// before any draw, and the scratch query panics on a layout of another degree than the module's.
pub fn test_mhe_glwe_public_key_share_gen_rejects_shape<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: ModuleNew<BE> + MHEGLWEPublicKeyShareAlloc<BE> + MHEGLWEPublicKeyProtocol<BE> + GLWESecretPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k: K,
        rank: RANK,
    };

    let small_module = Module::<BE>::new((module.n() / 2) as u64);
    let secrets: [(GLWESecretPrepared<AlignedBuf, BE>, &str); 2] = [
        (
            small_module.glwe_secret_prepared_alloc(RANK),
            "invalid share: secret degree differs from the share's",
        ),
        (
            module.glwe_secret_prepared_alloc(Rank(1)),
            "invalid share: secret rank differs from the share's",
        ),
    ];
    for (sk, expected) in &secrets {
        let mut res = module.mhe_glwe_public_key_share_alloc_from_infos(&layout);
        let before = res.clone();
        let mut source_xe = Source::new([10u8; 32]);
        assert_refuses_with::<BE>(module.mhe_glwe_public_key_share_gen_tmp_bytes(&layout), expected, |s| {
            module.mhe_glwe_public_key_share_gen(&mut res, sk, SEEDS[0].into(), &mut source_xe, s)
        });
        assert!(res == before);
        assert_eq!(source_xe.next_i64(), Source::new([10u8; 32]).next_i64());
    }
    let sk: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(RANK);
    let mut res = small_module.mhe_glwe_public_key_share_alloc_from_infos(&GLWELayout {
        n: small_module.n().into(),
        ..layout
    });
    let before = res.clone();
    let mut source_xe = Source::new([10u8; 32]);
    assert_refuses_with::<BE>(
        module.mhe_glwe_public_key_share_gen_tmp_bytes(&layout),
        "invalid share: degree differs from the module's",
        |s| module.mhe_glwe_public_key_share_gen(&mut res, &sk, SEEDS[0].into(), &mut source_xe, s),
    );
    assert!(res == before);
    assert_eq!(source_xe.next_i64(), Source::new([10u8; 32]).next_i64());
    super::fixtures::assert_panics_with("invalid layout: degree differs from the module's", || {
        module.mhe_glwe_public_key_share_gen_tmp_bytes(&GLWELayout {
            n: (module.n() / 2).into(),
            ..layout
        });
    });
}
