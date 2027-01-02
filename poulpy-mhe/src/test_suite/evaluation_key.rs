//! Collective evaluation keys over three parties: the finalized aggregate is a
//! key of the ideal secrets.

use poulpy_core::{
    GGLWENoise,
    api::{GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::{
        Degree, GGLWELayout, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEInfos, GLWESecret, GLWESecretAlloc,
        GLWESecretLayout, GLWESecretPrepared, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyDegrees, LWEInfos, Rank,
    },
    test_suite::with_scratch,
};
use poulpy_hal::{
    AlignedBuf,
    api::{ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddScalarAssign, VecZnxAutomorphism},
    layouts::{
        GaloisElement, HostBackend, HostDataMut, HostDataRef, Module, ReaderFrom, ScalarZnxAsVecZnxBackendMut,
        ScalarZnxAsVecZnxBackendRef, ScratchOwned, Standard, WriterTo,
    },
};

use super::{
    fixtures::{
        P, PARTIES, SEEDS, Secret, UNSET_SECRET, assert_refuses_with, assert_short_scratch_panics, gglwe_layout, ideal_secret,
        party_secrets, secret_from_seed, secret_sum,
    },
    pat::assert_gglwe_noise,
};
use crate::{
    MHEGLWESwitchingKeyShareAlloc,
    api::{MHEGLWEAutomorphismKeyProtocol, MHEGLWESwitchingKeyProtocol},
    layouts::MHEGLWEAutomorphismKeyShareAlloc,
};

pub fn test_glwe_switching_key<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWESwitchingKeyShareAlloc<BE>
        + MHEGLWESwitchingKeyProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GGLWENoise<BE>
        + VecZnxAddScalarAssign<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = gglwe_layout(module);

    let parties_in: Vec<Secret<BE>> = (0..PARTIES).map(|i| secret_from_seed(module, [150 + i as u8; 32])).collect();
    let parties_out = party_secrets(module);
    let pt_want = secret_sum(module, &parties_in);
    let sk_out_ideal = ideal_secret(module, &parties_out);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.gglwe_noise_tmp_bytes(&layout));

    let mut acc = module.mhe_glwe_switching_key_share_alloc_from_infos(&layout);
    let mut share = module.mhe_glwe_switching_key_share_alloc_from_infos(&layout);
    for (i, ((sk_in, _), (sk_out, _))) in parties_in.iter().zip(&parties_out).enumerate() {
        let dst = if i == 0 { &mut acc } else { &mut share };
        let mut source_xe = module.source([10 + i as u8; 32]);
        let gen_bytes = module.mhe_glwe_switching_key_share_gen_tmp_bytes(&layout);
        if i == 0 {
            let before = dst.clone();
            // The core encryption, the body's only call, checks the same query.
            let expected =
                "scratch.available() < GLWESwitchingKeyCompressedEncryptSk::glwe_switching_key_compressed_encrypt_sk_tmp_bytes";
            assert_short_scratch_panics::<BE>(gen_bytes, expected, |s| {
                module.mhe_glwe_switching_key_share_gen(dst, sk_in, sk_out, SEEDS[0].into(), &mut source_xe, s)
            });
            assert!(*dst == before);
            assert_eq!(source_xe.next_i64(), module.source([10u8; 32]).next_i64());
            source_xe = module.source([10u8; 32]);
        }
        with_scratch::<BE, _>(gen_bytes, |s| {
            module.mhe_glwe_switching_key_share_gen(dst, sk_in, sk_out, SEEDS[0].into(), &mut source_xe, s)
        });
        if i > 0 {
            module.mhe_glwe_switching_key_share_aggregate(&mut acc, &share);
        }
    }

    let mut res: GLWESwitchingKey<AlignedBuf, i64> = module.glwe_switching_key_alloc_from_infos(&layout);
    let finalize_bytes = module.mhe_glwe_switching_key_share_finalize_tmp_bytes();
    let before = res.clone();
    assert_short_scratch_panics::<BE>(finalize_bytes, "invalid finalization: insufficient scratch", |s| {
        module.mhe_glwe_switching_key_share_finalize(&mut res, &acc, s)
    });
    assert!(res == before);
    with_scratch::<BE, _>(finalize_bytes, |s| {
        module.mhe_glwe_switching_key_share_finalize(&mut res, &acc, s)
    });
    super::fixtures::assert_collective_metadata(&res, PARTIES);
    let n = Degree(module.n() as u32);
    assert_eq!((*res.input_degree(), *res.output_degree()), (n, n));
    assert_gglwe_noise(module, &res, &pt_want, &sk_out_ideal, &mut scratch);
}

pub fn test_glwe_automorphism_key<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: MHEGLWEAutomorphismKeyShareAlloc<BE>
        + MHEGLWEAutomorphismKeyProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GGLWENoise<BE>
        + GaloisElement
        + VecZnxAddScalarAssign<BE>
        + VecZnxAutomorphism<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = gglwe_layout(module);

    let parties = party_secrets(module);
    let pt_want = secret_sum(module, &parties);
    let sk_out = automorphism_inv_prepared(module, &pt_want, P);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.gglwe_noise_tmp_bytes(&layout));

    let mut acc = module.mhe_glwe_automorphism_key_share_alloc_from_infos(&layout);
    let mut share = module.mhe_glwe_automorphism_key_share_alloc_from_infos(&layout);
    for (i, (sk, _)) in parties.iter().enumerate() {
        let dst = if i == 0 { &mut acc } else { &mut share };
        let mut source_xe = module.source([10 + i as u8; 32]);
        let gen_bytes = module.mhe_glwe_automorphism_key_share_gen_tmp_bytes(&layout);
        if i == 0 {
            let before = dst.clone();
            // The core encryption, the body's only call, checks the same query.
            let expected = "scratch.available() < GLWEAutomorphismKeyCompressedEncryptSk::glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes";
            assert_short_scratch_panics::<BE>(gen_bytes, expected, |s| {
                module.mhe_glwe_automorphism_key_share_gen(dst, P, sk, SEEDS[0].into(), &mut source_xe, s)
            });
            assert!(*dst == before);
            assert_eq!(source_xe.next_i64(), module.source([10u8; 32]).next_i64());
            source_xe = module.source([10u8; 32]);
        }
        with_scratch::<BE, _>(gen_bytes, |s| {
            module.mhe_glwe_automorphism_key_share_gen(dst, P, sk, SEEDS[0].into(), &mut source_xe, s)
        });
        if i > 0 {
            module.mhe_glwe_automorphism_key_share_aggregate(&mut acc, &share);
        }
    }

    let mut encoded = Vec::new();
    acc.write_to(&mut encoded).unwrap();
    let mut decoded = module.mhe_glwe_automorphism_key_share_alloc_from_infos(&layout);
    decoded.read_from(&mut encoded.as_slice()).unwrap();
    assert!(decoded == acc);
    assert!(decoded.noise().is_some());
    // A Galois element even or not below the cyclotomic order `2n`.
    for p in [2, 2 * module.n() as i64 + 1] {
        encoded[..8].copy_from_slice(&p.to_le_bytes());
        let err = decoded.read_from(&mut encoded.as_slice()).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(decoded.p, P);
        assert!(decoded.noise().is_none());
    }
    decoded.p = 2;
    let mut refused = Vec::new();
    assert_eq!(
        decoded.write_to(&mut refused).unwrap_err().kind(),
        std::io::ErrorKind::InvalidInput
    );
    assert!(refused.is_empty());

    let mut res: GLWEAutomorphismKey<AlignedBuf, i64> = module.glwe_automorphism_key_alloc_from_infos(&layout);
    let finalize_bytes = module.mhe_glwe_automorphism_key_share_finalize_tmp_bytes();
    let before = res.clone();
    assert_short_scratch_panics::<BE>(finalize_bytes, "invalid finalization: insufficient scratch", |s| {
        module.mhe_glwe_automorphism_key_share_finalize(&mut res, &acc, s)
    });
    assert!(res == before);
    with_scratch::<BE, _>(finalize_bytes, |s| {
        module.mhe_glwe_automorphism_key_share_finalize(&mut res, &acc, s)
    });
    super::fixtures::assert_collective_metadata(&res, PARTIES);
    assert_eq!(res.p(), P);
    assert_gglwe_noise(module, &res, &pt_want, &sk_out, &mut scratch);
}

/// Aggregating switching key shares of different degrees panics.
pub fn test_mhe_glwe_switching_key_share_aggregate_rejects_degree_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWESwitchingKeyShareAlloc<BE> + MHEGLWESwitchingKeyProtocol<BE>,
{
    let layout = gglwe_layout(module);
    let mut a = module.mhe_glwe_switching_key_share_alloc_from_infos(&layout);
    let mut b = module.mhe_glwe_switching_key_share_alloc_from_infos(&layout);
    b.input_degree = Degree(module.n() as u32);
    let before = a.clone();
    super::fixtures::assert_panics_with("invalid aggregation: degrees differ", || {
        module.mhe_glwe_switching_key_share_aggregate(&mut a, &b);
    });
    assert!(a == before);
}

/// Aggregating switching key shares of different output degrees panics.
pub fn test_mhe_glwe_switching_key_share_aggregate_rejects_out_degree_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWESwitchingKeyShareAlloc<BE> + MHEGLWESwitchingKeyProtocol<BE>,
{
    let layout = gglwe_layout(module);
    let mut a = module.mhe_glwe_switching_key_share_alloc_from_infos(&layout);
    let mut b = module.mhe_glwe_switching_key_share_alloc_from_infos(&layout);
    b.output_degree = Degree(module.n() as u32);
    let before = a.clone();
    super::fixtures::assert_panics_with("invalid aggregation: degrees differ", || {
        module.mhe_glwe_switching_key_share_aggregate(&mut a, &b);
    });
    assert!(a == before);
}

/// Aggregating automorphism key shares of different Galois elements panics.
pub fn test_mhe_glwe_automorphism_key_share_aggregate_rejects_p_mismatch<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: MHEGLWEAutomorphismKeyShareAlloc<BE> + MHEGLWEAutomorphismKeyProtocol<BE>,
{
    let layout = gglwe_layout(module);
    let mut a = module.mhe_glwe_automorphism_key_share_alloc_from_infos(&layout);
    let mut b = module.mhe_glwe_automorphism_key_share_alloc_from_infos(&layout);
    b.p = P;
    let before = a.clone();
    super::fixtures::assert_panics_with("invalid aggregation: Galois elements differ", || {
        module.mhe_glwe_automorphism_key_share_aggregate(&mut a, &b);
    });
    assert!(a == before);
}

/// `sigma_{p^-1}(sk)` prepared: the secret core's automorphism key encrypts under.
fn automorphism_inv_prepared<BE>(
    module: &Module<BE>,
    sk: &GLWESecret<AlignedBuf, i64>,
    p: i64,
) -> GLWESecretPrepared<AlignedBuf, BE>
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: GLWESecretPreparedFactory<BE> + GaloisElement + VecZnxAutomorphism<BE>,
{
    let mut sigma: GLWESecret<AlignedBuf, i64> = sk.clone();
    {
        let src = ScalarZnxAsVecZnxBackendRef::<BE>::as_vec_znx_backend(sk.data());
        let mut dst = ScalarZnxAsVecZnxBackendMut::<BE>::as_vec_znx_backend_mut(sigma.data_mut());
        module.vec_znx_automorphism(
            sk.rank().as_usize(),
            module.galois_element_inv::<Standard>(p),
            &mut dst,
            0,
            &src,
            0,
        );
    }
    let mut prepared: GLWESecretPrepared<AlignedBuf, BE> = module.glwe_secret_prepared_alloc(sk.rank());
    module.glwe_secret_prepare(&mut prepared, &sigma);
    prepared
}

/// Generating into a share of another degree than the module's, under a secret of another rank than the key's, of a
/// degree above the module's or an unset output secret, panics before any draw, and a key whose input degree and rank
/// differ from its output's is generated.
pub fn test_mhe_glwe_switching_key_share_gen_rejects_shape<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: ModuleNew<BE>
        + MHEGLWESwitchingKeyShareAlloc<BE>
        + MHEGLWESwitchingKeyProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = gglwe_layout(module);

    let (sk, _) = secret_from_seed(module, [100u8; 32]);
    let rank_one = module.glwe_secret_alloc(Rank(1));
    let large_module = Module::<BE>::new((module.n() * 2) as u64);
    let large_sk = large_module.glwe_secret_alloc(layout.rank_in);
    let unset = module.glwe_secret_alloc(layout.rank_out);
    let small_module = Module::<BE>::new((module.n() / 2) as u64);
    for (case, (sk_in, sk_out, expected)) in [
        (&sk, &sk, "invalid share: degree differs from the module's"),
        (&rank_one, &sk, "invalid share: input secret rank differs from the key's"),
        (&sk, &rank_one, "invalid share: output secret rank differs from the key's"),
        (&large_sk, &sk, "invalid share: unsupported input secret degree"),
        (&sk, &large_sk, "invalid share: unsupported output secret degree"),
        (&sk, &unset, UNSET_SECRET),
    ]
    .into_iter()
    .enumerate()
    {
        let mut share = if case == 0 {
            small_module.mhe_glwe_switching_key_share_alloc_from_infos(&GGLWELayout {
                n: small_module.n().into(),
                ..layout
            })
        } else {
            module.mhe_glwe_switching_key_share_alloc_from_infos(&layout)
        };
        let before = share.clone();
        let mut source_xe = small_module.source([10u8; 32]);
        assert_refuses_with::<BE>(module.mhe_glwe_switching_key_share_gen_tmp_bytes(&layout), expected, |s| {
            module.mhe_glwe_switching_key_share_gen(&mut share, sk_in, sk_out, SEEDS[0].into(), &mut source_xe, s)
        });
        assert!(share == before);
        assert_eq!(source_xe.next_i64(), small_module.source([10u8; 32]).next_i64());
    }

    let mut sk_in = module.glwe_secret_alloc_from_infos(&GLWESecretLayout {
        n: (module.n() / 2).into(),
        rank: Rank(1),
    });
    module.glwe_secret_fill_ternary_prob(&mut sk_in, 0.5, &mut small_module.source([150u8; 32]));
    let mut key_layout = layout;
    key_layout.rank_in = Rank(1);
    let mut share = module.mhe_glwe_switching_key_share_alloc_from_infos(&key_layout);
    with_scratch::<BE, _>(module.mhe_glwe_switching_key_share_gen_tmp_bytes(&key_layout), |s| {
        module.mhe_glwe_switching_key_share_gen(
            &mut share,
            &sk_in,
            &sk,
            SEEDS[0].into(),
            &mut small_module.source([10u8; 32]),
            s,
        )
    });
    assert_eq!(*share.input_degree(), Degree((module.n() / 2) as u32));
    assert_eq!(*share.output_degree(), Degree(module.n() as u32));
}

/// Generating into a share of another degree than the module's, under a secret of another degree or rank than the
/// key's or an unset one, into a key whose input and output ranks differ, or for an even Galois element, panics before
/// any draw.
pub fn test_mhe_glwe_automorphism_key_share_gen_rejects_shape<BE>(module: &Module<BE>)
where
    BE: HostBackend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    Module<BE>: ModuleNew<BE>
        + MHEGLWEAutomorphismKeyShareAlloc<BE>
        + MHEGLWEAutomorphismKeyProtocol<BE>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let layout = gglwe_layout(module);

    let (sk, _) = secret_from_seed(module, [100u8; 32]);
    let small_sk = module.glwe_secret_alloc_from_infos(&GLWESecretLayout {
        n: (module.n() / 2).into(),
        rank: layout.rank_out,
    });
    let mixed_ranks = GGLWELayout {
        rank_in: Rank(1),
        ..layout
    };
    let rank_one = module.glwe_secret_alloc(Rank(1));
    let unset = module.glwe_secret_alloc(layout.rank_out);
    let small_module = Module::<BE>::new((module.n() / 2) as u64);
    let small_layout = GGLWELayout {
        n: small_module.n().into(),
        ..layout
    };
    for (key_layout, p, secret, expected) in [
        (small_layout, P, &sk, "invalid share: degree differs from the module's"),
        (layout, P, &small_sk, "invalid share: secret degree differs from the key's"),
        (
            mixed_ranks,
            P,
            &sk,
            "invalid share: automorphism key input and output ranks differ",
        ),
        (layout, P, &rank_one, "invalid share: secret rank differs from the key's"),
        (layout, 2, &sk, "invalid share: Galois element must be odd"),
        (layout, P, &unset, UNSET_SECRET),
    ] {
        let mut share = if key_layout.n == layout.n {
            module.mhe_glwe_automorphism_key_share_alloc_from_infos(&key_layout)
        } else {
            small_module.mhe_glwe_automorphism_key_share_alloc_from_infos(&key_layout)
        };
        let before = share.clone();
        let mut source_xe = small_module.source([10u8; 32]);
        assert_refuses_with::<BE>(
            module.mhe_glwe_automorphism_key_share_gen_tmp_bytes(&GGLWELayout {
                n: layout.n,
                ..key_layout
            }),
            expected,
            |s| module.mhe_glwe_automorphism_key_share_gen(&mut share, p, secret, SEEDS[0].into(), &mut source_xe, s),
        );
        assert!(share == before);
        assert_eq!(source_xe.next_i64(), small_module.source([10u8; 32]).next_i64());
    }
}
