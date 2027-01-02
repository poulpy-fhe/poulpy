//! Collective key switching over three parties: the finalized ciphertext
//! decrypts under the ideal output secret, and its noise carries the parties'
//! smudging noise.

use poulpy_core::{
    DEFAULT_SIGMA_XE, Distribution, GLWEAdd, GLWEDecrypt, GLWEEncryptSk, GLWENoise, GLWENormalize, GetDistributionMut, Noise,
    api::{GLWEPublicKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        Base2K, GLWE, GLWEAlloc, GLWEInfos, GLWELayout, GLWEMask, GLWEMaskAlloc, GLWEPlaintext, GLWEPlaintextAlloc,
        GLWEPublicKeyPrepared, GLWESecretLayout, GLWESecretPrepared, LWEInfos, Rank, TorusPrecision,
    },
    test_suite::with_scratch,
};
use poulpy_hal::{
    AlignedBuf,
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddScalarAssign, VecZnxCopy, VecZnxFillUniformSource},
    layouts::{HostBackend, HostDataMut, HostDataRef, Module, ScratchOwned, Standard},
    test_suite::{vec_znx_backend_mut, vec_znx_backend_ref},
};

use super::fixtures::{
    BASE2K, K, PARTIES, RANK, Secret, assert_panics_with, assert_refuses_with, assert_short_scratch_panics,
    collective_public_key, ideal_secret, party_secrets, secret_from_seed, secret_from_seed_at,
};
use crate::{
    MHEGLWEPublicKeyswitchShareAlloc,
    api::{MHEGLWEPrivateKeyswitchProtocol, MHEGLWEPublicKeyProtocol, MHEGLWEPublicKeyswitchProtocol},
    layouts::MHEGLWEPrivateKeyswitchShareAlloc,
    layouts::{MHEGLWEPrivateKeyswitchShare, MHEGLWEPublicKeyswitchShare},
};

/// Smudging noise sigma of every party, well above the fresh noise.
const SIGMA_FLOOD: f64 = 1024.0;
const FLOOD: Noise = Noise::Gaussian { sigma: SIGMA_FLOOD };

pub fn test_glwe_private_keyswitch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWEPrivateKeyswitchProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWEEncryptSk<BE>
        + GLWEAdd<BE>
        + GLWENormalize<BE>
        + GLWENoise<BE>
        + VecZnxAddScalarAssign<BE>
        + VecZnxCopy<BE>
        + VecZnxFillUniformSource<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);

    let parties_in = input_secrets(module);
    let parties_out = party_secrets(module);
    let sk_out = ideal_secret(module, &parties_out);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .glwe_encrypt_sk_tmp_bytes(&layout)
            .max(module.glwe_normalize_tmp_bytes())
            .max(module.glwe_noise_tmp_bytes(&layout)),
    );
    let (pt, ct) = encrypted_plaintext(module, &ideal_secret(module, &parties_in), &mut scratch);
    let mask = ciphertext_mask(module, &ct);

    for share_k in [K, TorusPrecision(K.0 - BASE2K.0)] {
        let share_layout = GLWELayout { k: share_k, ..layout };
        let mut acc = module.mhe_glwe_private_keyswitch_share_alloc_from_infos(&share_layout);
        let mut share = module.mhe_glwe_private_keyswitch_share_alloc_from_infos(&share_layout);
        for (i, ((_, sk_in), (_, sk_out_i))) in parties_in.iter().zip(&parties_out).enumerate() {
            let dst = if i == 0 { &mut acc } else { &mut share };
            dst.inner.set_canonical(false);
            let mut source_smudge = module.source([10 + i as u8; 32]);
            let gen_bytes = module.mhe_glwe_private_keyswitch_share_gen_tmp_bytes(&layout);
            if i == 0 {
                let before = dst.clone();
                assert_short_scratch_panics::<BE>(gen_bytes, "invalid share: insufficient scratch", |s| {
                    module.mhe_glwe_private_keyswitch_share_gen(dst, &mask, sk_in, sk_out_i, FLOOD, &mut source_smudge, s)
                });
                assert!(*dst == before);
                assert_eq!(source_smudge.next_i64(), module.source([10u8; 32]).next_i64());
                source_smudge = module.source([10u8; 32]);
            }
            // The inner products with both secrets would be left in the scratch.
            poulpy_core::test_suite::assert_wipes_scratch::<BE>(gen_bytes, |scratch| {
                module.mhe_glwe_private_keyswitch_share_gen(dst, &mask, sk_in, sk_out_i, FLOOD, &mut source_smudge, scratch)
            });
            assert!(dst.inner.is_canonical());
            if i > 0 {
                module.mhe_glwe_private_keyswitch_share_aggregate(&mut acc, &share);
            }
        }
        assert!(!acc.inner.is_canonical());
        super::fixtures::assert_collective_metadata(&acc, PARTIES);
        let rounding = if share_k < layout.k { 1.0 } else { 0.0 };
        super::fixtures::assert_fresh_noise(&acc, PARTIES as f64 * (SIGMA_FLOOD.powi(2) + rounding), share_k);
        super::fixtures::assert_noise_components(&acc, &[PARTIES as f64 * (SIGMA_FLOOD.powi(2) + rounding)]);

        let mut res: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
        let finalize_bytes = module.mhe_glwe_private_keyswitch_share_finalize_tmp_bytes();
        let before = res.clone();
        assert_short_scratch_panics::<BE>(finalize_bytes, "invalid finalization: insufficient scratch", |s| {
            module.mhe_glwe_private_keyswitch_share_finalize(&mut res, &ct, &acc, s)
        });
        assert!(res == before);
        with_scratch::<BE, _>(finalize_bytes, |s| {
            module.mhe_glwe_private_keyswitch_share_finalize(&mut res, &ct, &acc, s)
        });
        assert_eq!(res.noise(), None);
        assert!(res.is_canonical());
        assert_flooded_noise(module, &res, &pt, &sk_out, 0.0, share_k, &mut scratch);
    }
}

pub fn test_glwe_public_keyswitch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWEPublicKeyswitchShareAlloc<BE>
        + MHEGLWEPublicKeyswitchProtocol<BE>
        + MHEGLWEPublicKeyProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWEPublicKeyPreparedFactory<BE>
        + GLWEEncryptSk<BE>
        + GLWEDecrypt<BE>
        + GLWEAdd<BE>
        + GLWENormalize<BE>
        + GLWENoise<BE>
        + VecZnxAddScalarAssign<BE>
        + VecZnxCopy<BE>
        + VecZnxFillUniformSource<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    // Public key switching also supports a different destination rank and precision.
    for (rank_out, k_out, key_gap) in [
        (RANK, K, BASE2K.0),
        (Rank(1), TorusPrecision(K.0 + BASE2K.0), BASE2K.0),
        (RANK, TorusPrecision(K.0 - BASE2K.0), 0),
    ] {
        let layout = glwe_layout(module);
        let share_layout = GLWELayout {
            rank: rank_out,
            k: k_out,
            ..layout
        };
        // A public key more precise than the share exercises the share scratch query for real.
        let pk_layout = GLWELayout {
            k: TorusPrecision(k_out.0 + key_gap),
            ..share_layout
        };

        let parties_in = input_secrets(module);
        let parties_out: Vec<Secret<BE>> = (0..PARTIES)
            .map(|i| secret_from_seed_at(module, rank_out, [100 + i as u8; 32]))
            .collect();
        let sk_out = ideal_secret(module, &parties_out);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .glwe_encrypt_sk_tmp_bytes(&layout)
                .max(module.glwe_decrypt_tmp_bytes(&layout))
                .max(module.glwe_normalize_tmp_bytes())
                .max(module.glwe_noise_tmp_bytes(&share_layout)),
        );
        let share_bytes = module.mhe_glwe_public_keyswitch_share_gen_tmp_bytes(&layout, &share_layout, &pk_layout);

        let mut pk_out = collective_public_key(module, &parties_out, &pk_layout);

        let (pt, ct) = encrypted_plaintext(module, &ideal_secret(module, &parties_in), &mut scratch);
        let mask = ciphertext_mask(module, &ct);

        let mut acc = module.mhe_glwe_public_keyswitch_share_alloc_from_infos(&share_layout);
        let mut share = module.mhe_glwe_public_keyswitch_share_alloc_from_infos(&share_layout);
        for (i, (_, sk_in)) in parties_in.iter().enumerate() {
            let dst = if i == 0 { &mut acc } else { &mut share };
            dst.inner.set_canonical(false);
            let mut source_xu = module.source([20 + i as u8; 32]);
            let mut source_xe = module.source([10 + i as u8; 32]);
            let mut source_smudge = module.source([30 + i as u8; 32]);
            if i == 0 {
                let before = dst.clone();
                assert_short_scratch_panics::<BE>(share_bytes, "invalid share: insufficient scratch", |s| {
                    module.mhe_glwe_public_keyswitch_share_gen(
                        dst,
                        &mask,
                        sk_in,
                        &pk_out,
                        FLOOD,
                        &mut source_xu,
                        &mut source_xe,
                        &mut source_smudge,
                        s,
                    )
                });
                assert!(*dst == before);
                assert_eq!(source_xu.next_i64(), module.source([20u8; 32]).next_i64());
                assert_eq!(source_xe.next_i64(), module.source([10u8; 32]).next_i64());
                assert_eq!(source_smudge.next_i64(), module.source([30u8; 32]).next_i64());
                (source_xu, source_xe, source_smudge) = (
                    module.source([20u8; 32]),
                    module.source([10u8; 32]),
                    module.source([30u8; 32]),
                );
            }
            // The inner product with the input secret would be left in the scratch.
            poulpy_core::test_suite::assert_wipes_scratch::<BE>(share_bytes, |scratch| {
                module.mhe_glwe_public_keyswitch_share_gen(
                    dst,
                    &mask,
                    sk_in,
                    &pk_out,
                    FLOOD,
                    &mut source_xu,
                    &mut source_xe,
                    &mut source_smudge,
                    scratch,
                )
            });
            // The flood is the body's only error: one encryption error per mask column, one flood.
            let mut want_xe = module.source([10 + i as u8; 32]);
            (0..rank_out.as_usize()).for_each(|_| {
                want_xe.new_public_seed();
            });
            assert_eq!(source_xe.new_public_seed(), want_xe.new_public_seed());
            let mut want_smudge = module.source([30 + i as u8; 32]);
            want_smudge.new_public_seed();
            assert_eq!(source_smudge.new_public_seed(), want_smudge.new_public_seed());
            assert!(dst.inner.is_canonical());
            if i > 0 {
                module.mhe_glwe_public_keyswitch_share_aggregate(&mut acc, &share);
            }
        }
        assert!(!acc.inner.is_canonical());
        super::fixtures::assert_collective_metadata(&acc, PARTIES);

        let mut res: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&share_layout);
        let finalize_bytes = module.mhe_glwe_public_keyswitch_share_finalize_tmp_bytes();
        let before = res.clone();
        assert_short_scratch_panics::<BE>(finalize_bytes, "invalid finalization: insufficient scratch", |s| {
            module.mhe_glwe_public_keyswitch_share_finalize(&mut res, &ct, &acc, s)
        });
        assert!(res == before);
        with_scratch::<BE, _>(finalize_bytes, |s| {
            module.mhe_glwe_public_keyswitch_share_finalize(&mut res, &ct, &acc, s)
        });
        assert_eq!(res.noise(), None);
        assert!(res.is_canonical());
        let mut body = module.glwe_plaintext_alloc_from_infos(&ct);
        module.vec_znx_copy(
            1,
            &mut vec_znx_backend_mut::<BE, Standard>(body.data_mut()),
            0,
            &vec_znx_backend_ref::<BE, Standard>(ct.data()),
            0,
        );
        let mut expected = module.glwe_alloc_from_infos(&share_layout);
        module.glwe_normalize(&mut expected, &acc.inner, &mut scratch.borrow());
        module.glwe_add_assign(&mut expected, &body);
        module.glwe_normalize_assign(&mut expected, &mut scratch.borrow());
        assert!(res == expected);
        // Each party's pk encryption adds 2 * rank * n * 0.5 * PARTIES * sigma^2, as in the pk test.
        let n = module.n() as f64;
        let rank = rank_out.as_usize() as f64;
        let pk_noise = PARTIES as f64 * 2.0 * rank * n * 0.5 * PARTIES as f64 * DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE;
        let secret_fold = rank * n * 0.5 * PARTIES as f64;
        let sigma2 = DEFAULT_SIGMA_XE.powi(2);
        let inherited = secret_fold * sigma2 * (2.0 * (k_out.as_usize() as f64 - pk_layout.k.as_usize() as f64)).exp2();
        let per_share = super::fixtures::expected_pk_variance(
            inherited,
            secret_fold * sigma2,
            1.0 + secret_fold,
            rank * n * 0.5 * (1.0 + secret_fold),
            k_out.as_usize(),
            pk_layout.k.as_usize(),
        );
        let conversion = if k_out < K && key_gap == 0 { 1.0 } else { 0.0 };
        let fresh = PARTIES as f64 * (per_share + SIGMA_FLOOD.powi(2) + conversion);
        super::fixtures::assert_fresh_noise(&acc, fresh, k_out);
        assert_flooded_noise(module, &res, &pt, &sk_out, pk_noise, share_layout.k, &mut scratch);
        // The share estimate excludes the input ciphertext's existing error.
        let mut input_phase = module.glwe_plaintext_alloc_from_infos(&share_layout);
        module.glwe_decrypt(
            &ct,
            &mut input_phase,
            &ideal_secret(module, &parties_in),
            &mut scratch.borrow(),
        );
        let measured = module
            .glwe_noise(&res, &input_phase, &sk_out, &mut scratch.borrow())
            .second_moment();
        let estimate = acc.noise().unwrap().phase_noise(module.n()).variance_at(0u32.into());
        assert!(
            measured > 0.4 * estimate && measured < 1.8 * estimate,
            "public key-switch residual/model={}",
            measured / estimate
        );

        // Changing a valid ephemeral law must not invalidate the aggregation
        // covariance model or mutate an existing transcript on rejection.
        *pk_out.dist_mut() = Distribution::BinaryProb(0.5);
        let before = share.clone();
        let mut source_xu = module.source([20u8; 32]);
        let mut source_xe = module.source([10u8; 32]);
        let mut source_smudge = module.source([30u8; 32]);
        assert_refuses_with::<BE>(
            share_bytes,
            "invalid public key: ephemeral distribution differs from its secret provenance",
            |s| {
                module.mhe_glwe_public_keyswitch_share_gen(
                    &mut share,
                    &mask,
                    &parties_in[0].1,
                    &pk_out,
                    FLOOD,
                    &mut source_xu,
                    &mut source_xe,
                    &mut source_smudge,
                    s,
                )
            },
        );
        assert!(share == before);
        assert_eq!(source_xu.next_i64(), module.source([20u8; 32]).next_i64());
        assert_eq!(source_xe.next_i64(), module.source([10u8; 32]).next_i64());
        assert_eq!(source_smudge.next_i64(), module.source([30u8; 32]).next_i64());
    }
}

/// Finalizing into an output whose radix differs from the ciphertext's, or with a share whose rank or degree differs
/// from the output's, panics.
pub fn test_mhe_glwe_public_keyswitch_share_finalize_rejects_layout_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyswitchProtocol<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    let foreign_ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&GLWELayout {
        base2k: Base2K(BASE2K.0 + 1),
        ..layout
    });
    for (ct, share_layout, expected) in [
        (
            &foreign_ct,
            layout,
            "invalid finalization: ciphertext and output layouts differ",
        ),
        (
            &ct,
            GLWELayout { rank: Rank(1), ..layout },
            "invalid finalization: share and output layouts differ",
        ),
        (
            &ct,
            GLWELayout {
                n: (module.n() / 2).into(),
                ..layout
            },
            "invalid finalization: share and output layouts differ",
        ),
    ] {
        let share = MHEGLWEPublicKeyswitchShare {
            inner: module.glwe_alloc_from_infos(&share_layout),
        };
        let mut res: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
        let before = res.clone();
        assert_panics_with(expected, || {
            with_scratch::<BE, _>(module.mhe_glwe_public_keyswitch_share_finalize_tmp_bytes(), |s| {
                module.mhe_glwe_public_keyswitch_share_finalize(&mut res, ct, &share, s)
            })
        });
        assert!(res == before);
    }
}

/// Aggregating key switching shares of different layouts panics.
pub fn test_mhe_glwe_private_keyswitch_share_aggregate_rejects_layout_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPrivateKeyswitchShareAlloc<BE> + MHEGLWEPrivateKeyswitchProtocol<BE>,
{
    let mut a = module.mhe_glwe_private_keyswitch_share_alloc(BASE2K, K);
    let b = module.mhe_glwe_private_keyswitch_share_alloc(BASE2K, TorusPrecision(K.0 + BASE2K.0));
    let before = a.clone();
    assert_panics_with("invalid aggregation: layouts differ", || {
        module.mhe_glwe_private_keyswitch_share_aggregate(&mut a, &b);
    });
    assert!(a == before);
}

/// Sharing under a public key less precise than the share panics.
pub fn test_mhe_glwe_public_keyswitch_share_gen_rejects_pk_precision<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyswitchProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWEPublicKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let pk_layout = GLWELayout {
        k: TorusPrecision(K.0 - BASE2K.0),
        ..layout
    };

    let (_, sk_in) = secret_from_seed(module, [150u8; 32]);
    let pk_out: GLWEPublicKeyPrepared<AlignedBuf, BE> = module.glwe_public_key_prepared_alloc_from_infos(&pk_layout);
    let ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    let mut res = MHEGLWEPublicKeyswitchShare {
        inner: module.glwe_alloc_from_infos(&layout),
    };
    let before = res.inner.clone();
    let mut source_a = module.source([20u8; 32]);
    let mut source_b = module.source([10u8; 32]);
    let mut source_c = module.source([30u8; 32]);
    assert_refuses_with::<BE>(
        module.mhe_glwe_public_keyswitch_share_gen_tmp_bytes(&layout, &layout, &pk_layout),
        "invalid share: public key less precise than the share",
        |s| {
            module.mhe_glwe_public_keyswitch_share_gen(
                &mut res,
                &ct,
                &sk_in,
                &pk_out,
                FLOOD,
                &mut source_a,
                &mut source_b,
                &mut source_c,
                s,
            )
        },
    );
    assert!(res.inner == before);
    for (source, seed) in [
        (&mut source_a, [20u8; 32]),
        (&mut source_b, [10u8; 32]),
        (&mut source_c, [30u8; 32]),
    ] {
        assert_eq!(source.next_i64(), module.source(seed).next_i64());
    }
}

/// Generating from a mask of another degree than the module's or of rank 0, into a share that is not a body of the
/// mask's layout, or under a secret of another degree or rank, panics.
pub fn test_mhe_glwe_private_keyswitch_share_gen_rejects_layout_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPrivateKeyswitchProtocol<BE> + GLWESecretPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let body = GLWELayout { rank: Rank(0), ..layout };
    let half = GLWELayout {
        n: (module.n() / 2).into(),
        ..layout
    };
    let (n, half_n) = (module.n(), module.n() / 2);
    for (mask_layout, res_layout, (n_in, rank_in), (n_out, rank_out), expected) in [
        (
            half,
            GLWELayout { rank: Rank(0), ..half },
            (half_n, RANK),
            (half_n, RANK),
            "invalid share: mask degree differs from the module's",
        ),
        (
            layout,
            layout,
            (n, RANK),
            (n, RANK),
            "invalid share: share rank differs from 0",
        ),
        (
            layout,
            GLWELayout {
                base2k: Base2K(BASE2K.0 + 1),
                ..body
            },
            (n, RANK),
            (n, RANK),
            "invalid share: share and mask layouts differ",
        ),
        (
            layout,
            body,
            (half_n, RANK),
            (n, RANK),
            "invalid share: input secret degree differs from the mask's",
        ),
        (
            layout,
            body,
            (n, RANK),
            (half_n, RANK),
            "invalid share: output secret degree differs from the mask's",
        ),
        (
            layout,
            body,
            (n, Rank(1)),
            (n, RANK),
            "invalid share: input secret rank differs from the mask's",
        ),
        (
            layout,
            body,
            (n, RANK),
            (n, Rank(1)),
            "invalid share: output secret rank differs from the mask's",
        ),
        (body, body, (n, Rank(0)), (n, Rank(0)), "GLWE mask rank must be positive"),
    ] {
        let ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&mask_layout);
        let mut res = MHEGLWEPrivateKeyswitchShare {
            inner: module.glwe_alloc_from_infos(&res_layout),
        };
        let sk_in = module.glwe_secret_prepared_alloc_from_infos(&secret_layout(n_in, rank_in));
        let sk_out = module.glwe_secret_prepared_alloc_from_infos(&secret_layout(n_out, rank_out));
        let gen_bytes = module.mhe_glwe_private_keyswitch_share_gen_tmp_bytes(&GLWELayout {
            n: layout.n,
            ..mask_layout
        });
        let before = res.clone();
        let mut source_smudge = module.source([10u8; 32]);
        assert_refuses_with::<BE>(gen_bytes, expected, |s| {
            module.mhe_glwe_private_keyswitch_share_gen(&mut res, &ct, &sk_in, &sk_out, FLOOD, &mut source_smudge, s)
        });
        assert!(res == before);
        assert_eq!(source_smudge.next_i64(), module.source([10u8; 32]).next_i64());
    }
}

/// Generating from a mask of another degree than the module's, into a share of another radix, under a secret of another
/// degree or rank or a public key of another layout, panics.
pub fn test_mhe_glwe_public_keyswitch_share_gen_rejects_layout_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyswitchProtocol<BE> + GLWESecretPreparedFactory<BE> + GLWEPublicKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let half = GLWELayout {
        n: (module.n() / 2).into(),
        ..layout
    };
    let (n, half_n) = (module.n(), module.n() / 2);

    let gen_bytes = module.mhe_glwe_public_keyswitch_share_gen_tmp_bytes(&layout, &layout, &layout);
    for (mask_layout, res_layout, (n_in, rank_in), pk_layout, expected) in [
        (
            half,
            half,
            (half_n, RANK),
            half,
            "invalid share: mask degree differs from the module's",
        ),
        (
            layout,
            GLWELayout {
                base2k: Base2K(BASE2K.0 + 1),
                ..layout
            },
            (n, RANK),
            layout,
            "invalid share: share and mask layouts differ",
        ),
        (
            layout,
            layout,
            (half_n, RANK),
            layout,
            "invalid share: input secret degree differs from the mask's",
        ),
        (
            layout,
            layout,
            (n, Rank(1)),
            layout,
            "invalid share: input secret rank differs from the mask's",
        ),
        (
            layout,
            layout,
            (n, RANK),
            GLWELayout { rank: Rank(1), ..layout },
            "invalid share: public key and share layouts differ",
        ),
    ] {
        let ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&mask_layout);
        let mut res = MHEGLWEPublicKeyswitchShare {
            inner: module.glwe_alloc_from_infos(&res_layout),
        };
        let sk_in = module.glwe_secret_prepared_alloc_from_infos(&secret_layout(n_in, rank_in));
        let pk_out: GLWEPublicKeyPrepared<AlignedBuf, BE> = module.glwe_public_key_prepared_alloc_from_infos(&pk_layout);
        let before = res.clone();
        let mut source_xu = module.source([20u8; 32]);
        let mut source_xe = module.source([10u8; 32]);
        let mut source_smudge = module.source([30u8; 32]);
        assert_refuses_with::<BE>(gen_bytes, expected, |s| {
            module.mhe_glwe_public_keyswitch_share_gen(
                &mut res,
                &ct,
                &sk_in,
                &pk_out,
                FLOOD,
                &mut source_xu,
                &mut source_xe,
                &mut source_smudge,
                s,
            )
        });
        assert!(res == before);
        assert_eq!(source_xu.next_i64(), module.source([20u8; 32]).next_i64());
        assert_eq!(source_xe.next_i64(), module.source([10u8; 32]).next_i64());
        assert_eq!(source_smudge.next_i64(), module.source([30u8; 32]).next_i64());
    }
}

/// Generating under a public key whose ephemeral law is unset, encapsulated or zero panics before the secret's inner
/// product reaches the scratch.
pub fn test_mhe_glwe_public_keyswitch_share_gen_rejects_pk_distribution<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyswitchProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWEPublicKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    let (_, sk_in) = secret_from_seed(module, [150u8; 32]);
    let gen_bytes = module.mhe_glwe_public_keyswitch_share_gen_tmp_bytes(&layout, &layout, &layout);
    for (dist, expected) in [
        (Distribution::NONE, "invalid share: public key needs a samplable distribution"),
        (
            Distribution::ENCAPSULATED("private distribution label"),
            "invalid share: public key needs a samplable distribution",
        ),
        (Distribution::ZERO, "invalid public key: zero ephemeral distribution"),
    ] {
        let mut pk_out: GLWEPublicKeyPrepared<AlignedBuf, BE> = module.glwe_public_key_prepared_alloc_from_infos(&layout);
        *pk_out.dist_mut() = dist;
        let mut res = module.mhe_glwe_public_keyswitch_share_alloc_from_infos(&layout);
        let before = res.clone();
        let mut source_xu = module.source([20u8; 32]);
        let mut source_xe = module.source([10u8; 32]);
        let mut source_smudge = module.source([30u8; 32]);
        assert_refuses_with::<BE>(gen_bytes, expected, |s| {
            module.mhe_glwe_public_keyswitch_share_gen(
                &mut res,
                &ct,
                &sk_in,
                &pk_out,
                FLOOD,
                &mut source_xu,
                &mut source_xe,
                &mut source_smudge,
                s,
            )
        });
        assert!(res == before);
        assert_eq!(source_xu.next_i64(), module.source([20u8; 32]).next_i64());
        assert_eq!(source_xe.next_i64(), module.source([10u8; 32]).next_i64());
        assert_eq!(source_smudge.next_i64(), module.source([30u8; 32]).next_i64());
    }
}

/// Finalizing into an output whose layout differs from the ciphertext's, or with a share that is not the ciphertext
/// body, panics.
pub fn test_mhe_glwe_private_keyswitch_share_finalize_rejects_layout_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPrivateKeyswitchProtocol<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let body = GLWELayout { rank: Rank(0), ..layout };
    let wrong_rank = GLWELayout { rank: Rank(1), ..layout };
    let ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    for (res_layout, share_layout, expected) in [
        (wrong_rank, body, "invalid finalization: ciphertext and output layouts differ"),
        (
            layout,
            wrong_rank,
            "invalid finalization: share layout differs from the ciphertext body",
        ),
    ] {
        let mut res: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&res_layout);
        let share = MHEGLWEPrivateKeyswitchShare {
            inner: module.glwe_alloc_from_infos(&share_layout),
        };
        let before = res.clone();
        assert_panics_with(expected, || {
            with_scratch::<BE, _>(module.mhe_glwe_private_keyswitch_share_finalize_tmp_bytes(), |s| {
                module.mhe_glwe_private_keyswitch_share_finalize(&mut res, &ct, &share, s)
            });
        });
        assert!(res == before);
    }
}

/// A flood too wide for the precision the share is sampled at, the narrower body here, panics before any draw.
pub fn test_mhe_glwe_private_keyswitch_share_gen_rejects_flood_bound<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPrivateKeyswitchProtocol<BE> + GLWESecretPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let body_layout = GLWELayout {
        rank: Rank(0),
        k: TorusPrecision(K.0 - BASE2K.0),
        ..layout
    };
    let ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    let sk: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(RANK);
    let mut res = MHEGLWEPrivateKeyswitchShare {
        inner: module.glwe_alloc_from_infos(&body_layout),
    };
    let before = res.clone();
    let mut source_smudge = module.source([30u8; 32]);
    assert_refuses_with::<BE>(
        module.mhe_glwe_private_keyswitch_share_gen_tmp_bytes(&layout),
        "invalid noise: Gaussian bound outside the precision",
        |s| module.mhe_glwe_private_keyswitch_share_gen(&mut res, &ct, &sk, &sk, too_wide(body_layout.k), &mut source_smudge, s),
    );
    assert!(res == before);
    assert_eq!(source_smudge.next_i64(), module.source([30u8; 32]).next_i64());
}

/// A flood too wide for the precision the share is sampled at, the wider share here, not the ciphertext's, panics
/// before any draw.
pub fn test_mhe_glwe_public_keyswitch_share_gen_rejects_flood_bound<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyswitchProtocol<BE> + GLWESecretPreparedFactory<BE> + GLWEPublicKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let public_layout = GLWELayout {
        k: TorusPrecision(K.0 + BASE2K.0),
        ..layout
    };
    let ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    let sk: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(RANK);
    let pk: GLWEPublicKeyPrepared<AlignedBuf, BE> = module.glwe_public_key_prepared_alloc_from_infos(&public_layout);
    let mut res = MHEGLWEPublicKeyswitchShare {
        inner: module.glwe_alloc_from_infos(&public_layout),
    };
    let before = res.clone();
    let mut source_xu = module.source([20u8; 32]);
    let mut source_xe = module.source([10u8; 32]);
    let mut source_smudge = module.source([30u8; 32]);
    assert_refuses_with::<BE>(
        module.mhe_glwe_public_keyswitch_share_gen_tmp_bytes(&layout, &public_layout, &public_layout),
        "invalid noise: Gaussian bound outside the precision",
        |s| {
            module.mhe_glwe_public_keyswitch_share_gen(
                &mut res,
                &ct,
                &sk,
                &pk,
                too_wide(public_layout.k),
                &mut source_xu,
                &mut source_xe,
                &mut source_smudge,
                s,
            )
        },
    );
    assert!(res == before);
    assert_eq!(source_xu.next_i64(), module.source([20u8; 32]).next_i64());
    assert_eq!(source_xe.next_i64(), module.source([10u8; 32]).next_i64());
    assert_eq!(source_smudge.next_i64(), module.source([30u8; 32]).next_i64());
}

/// A Gaussian flood with a `k`-bit bound, which a wider precision accepts.
fn too_wide(k: TorusPrecision) -> Noise {
    Noise::Gaussian {
        sigma: 2.0f64.powi((k.as_usize() - 3) as i32),
    }
}

fn secret_layout(n: usize, rank: Rank) -> GLWESecretLayout {
    GLWESecretLayout { n: n.into(), rank }
}

fn glwe_layout<BE: poulpy_hal::layouts::Backend>(module: &Module<BE>) -> GLWELayout {
    GLWELayout {
        n: module.n().into(),
        base2k: BASE2K,
        k: K,
        rank: RANK,
    }
}

/// Input secret shares, drawn apart from the output ones.
fn input_secrets<BE>(module: &Module<BE>) -> Vec<Secret<BE>>
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWESecretSampling<BE> + GLWESecretPreparedFactory<BE>,
{
    (0..PARTIES).map(|i| secret_from_seed(module, [150 + i as u8; 32])).collect()
}

/// A uniform plaintext and its encryption under `sk`.
fn encrypted_plaintext<BE>(
    module: &Module<BE>,
    sk: &GLWESecretPrepared<AlignedBuf, BE>,
    scratch: &mut ScratchOwned<BE>,
) -> (GLWEPlaintext<AlignedBuf, i64>, GLWE<AlignedBuf, i64>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWEEncryptSk<BE> + VecZnxFillUniformSource<BE>,
    ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let mut pt: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&layout);
    module.vec_znx_fill_uniform_source(
        1,
        BASE2K.as_usize(),
        K.as_usize(),
        &mut vec_znx_backend_mut::<BE, Standard>(pt.data_mut()),
        0,
        &mut module.source([30u8; 32]),
    );
    let mut ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    module.glwe_encrypt_sk(
        &mut ct,
        &pt,
        sk,
        &mut module.source([31u8; 32]),
        &mut module.source([32u8; 32]),
        &mut scratch.borrow(),
    );
    (pt, ct)
}

/// The noise of `ct` lies between the parties' flood noise, sampled at
/// `k_flood`, and the sum of the fresh, flood and `other` variances.
fn assert_flooded_noise<BE>(
    module: &Module<BE>,
    ct: &GLWE<AlignedBuf, i64>,
    pt: &GLWEPlaintext<AlignedBuf, i64>,
    sk: &GLWESecretPrepared<AlignedBuf, BE>,
    other: f64,
    k_flood: TorusPrecision,
    scratch: &mut ScratchOwned<BE>,
) where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWENoise<BE>,
    ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
{
    let (k, k_flood) = (K.as_usize() as f64, k_flood.as_usize() as f64);
    let flood = PARTIES as f64 * SIGMA_FLOOD * SIGMA_FLOOD * (-2.0 * k_flood).exp2();
    let rest = (DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE + other) * (-2.0 * k).exp2();
    let lower = 0.5 * flood.log2() - 0.5;
    let upper = 0.5 * (flood + rest).log2() + 0.5;
    let noise: f64 = module.glwe_noise(ct, pt, sk, &mut scratch.borrow()).std().log2();
    assert!(noise >= lower && noise <= upper, "noise {noise} outside [{lower}, {upper}]");
}

/// The mask of `ct` alone, as the parties of a key switch receive it.
fn ciphertext_mask<BE>(module: &Module<BE>, ct: &GLWE<AlignedBuf, i64>) -> GLWEMask<AlignedBuf, i64>
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: VecZnxCopy<BE>,
{
    let mut mask = module.glwe_mask_alloc_from_infos(ct);
    for j in 0..ct.rank().as_usize() {
        module.vec_znx_copy(
            1,
            &mut vec_znx_backend_mut::<BE, Standard>(mask.data_mut()),
            j,
            &vec_znx_backend_ref::<BE, Standard>(ct.data()),
            j + 1,
        );
    }
    mask
}

/// A private key switching share of a flag-clear mask is rejected before any draw.
pub fn test_mhe_glwe_private_keyswitch_share_gen_rejects_flag_clear_mask<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPrivateKeyswitchProtocol<BE> + GLWESecretPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let mut ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    ct.set_canonical(false);
    let mut res = module.mhe_glwe_private_keyswitch_share_alloc_from_infos(&layout);
    let before = res.clone();
    let sk: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(RANK);
    let gen_bytes = module.mhe_glwe_private_keyswitch_share_gen_tmp_bytes(&layout);
    let mut source_smudge = module.source([30u8; 32]);
    assert_refuses_with::<BE>(gen_bytes, "invalid share: mask not canonical", |s| {
        module.mhe_glwe_private_keyswitch_share_gen(&mut res, &ct, &sk, &sk, FLOOD, &mut source_smudge, s)
    });
    assert!(res == before);
    assert_eq!(source_smudge.next_i64(), module.source([30u8; 32]).next_i64());
}

/// A public key switching share of a flag-clear mask is rejected before any draw.
pub fn test_mhe_glwe_public_keyswitch_share_gen_rejects_flag_clear_mask<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEPublicKeyswitchProtocol<BE> + GLWESecretPreparedFactory<BE> + GLWEPublicKeyPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = glwe_layout(module);
    let mut ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&layout);
    ct.set_canonical(false);
    let mut res = module.mhe_glwe_public_keyswitch_share_alloc_from_infos(&layout);
    let before = res.clone();
    let sk: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(RANK);
    let pk: GLWEPublicKeyPrepared<AlignedBuf, BE> = module.glwe_public_key_prepared_alloc_from_infos(&layout);
    let gen_bytes = module.mhe_glwe_public_keyswitch_share_gen_tmp_bytes(&layout, &layout, &layout);
    let mut source_xu = module.source([20u8; 32]);
    let mut source_xe = module.source([10u8; 32]);
    let mut source_smudge = module.source([30u8; 32]);
    assert_refuses_with::<BE>(gen_bytes, "invalid share: mask not canonical", |s| {
        module.mhe_glwe_public_keyswitch_share_gen(
            &mut res,
            &ct,
            &sk,
            &pk,
            FLOOD,
            &mut source_xu,
            &mut source_xe,
            &mut source_smudge,
            s,
        )
    });
    assert!(res == before);
    assert_eq!(source_xu.next_i64(), module.source([20u8; 32]).next_i64());
    assert_eq!(source_xe.next_i64(), module.source([10u8; 32]).next_i64());
    assert_eq!(source_smudge.next_i64(), module.source([30u8; 32]).next_i64());
}
