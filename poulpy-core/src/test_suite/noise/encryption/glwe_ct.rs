use poulpy_hal::AlignedBuf;
use poulpy_hal::{
    api::{
        ScalarZnxAlloc, ScalarZnxFillDistribution, ScratchOwnedAlloc, ScratchOwnedBorrow, SvpApplyDftToDft, SvpPPolAlloc,
        SvpPPolPrepare, VecZnxAddNoise, VecZnxBigAddNoise, VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigNormalize,
        VecZnxBigNormalizeTmpBytes, VecZnxDftAddAssign, VecZnxDftAlloc, VecZnxDftBytesOf, VecZnxDftZero, VecZnxFillUniformSource,
        VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VmpApplyDftToDftTmpBytes,
    },
    layouts::{
        Module, PrepareHint, ReaderFrom, Ring, ScratchOwned, SvpPPolToBackendMut, SvpPPolToBackendRef, ToOwnedDeep,
        VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDftToBackendMut, VecZnxDftToBackendRef, WriterTo, ZnxView,
        ZnxViewMut,
    },
    source::{PublicSeed, Source},
    test_suite::{TestParams, scalar_znx_backend_mut, scalar_znx_backend_ref, vec_znx_backend_mut, vec_znx_backend_ref},
};

use crate::api::GLWESecretSampling;
use crate::test_suite::noise::glwe_noise_checked;
use crate::test_suite::poisoned_scratch;
use crate::test_suite::refusal::{assert_refused_untouched, glwe_state};
use crate::{
    GLWECompressedEncryptSk, GLWEDecompress, GLWEDecrypt, GLWEEncryptPk, GLWEEncryptPkSmudged, GLWEEncryptSk, GLWEFill,
    GLWENoise, GLWENormalize, GLWEPublicKeyCompressedGenerate, GLWEPublicKeyDecompress, GLWEPublicKeyGenerate, GLWESub,
    GetDistribution, GetDistributionMut, Noise,
    api::{GLWEPreparedFactory, GLWEPublicKeyPreparedFactory, GLWESecretPreparedFactory},
    dist::Distribution,
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        GLWE, GLWEAlloc, GLWECompressedAlloc, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout,
        GLWEPrepared, GLWEPublicKey, GLWEPublicKeyAlloc, GLWEPublicKeyCompressedAlloc, GLWESecret, GLWESecretAlloc, LWEInfos,
        Rank, SetK,
        compressed::GLWECompressed,
        prepared::{GLWEPublicKeyPrepared, GLWESecretPrepared},
    },
};

fn assert_canonical<Rg: Ring>(ct: &GLWE<AlignedBuf, i64, Rg>) {
    assert!(ct.is_canonical());
    crate::test_suite::noise::glwe_tensor::assert_canonical(ct.data(), ct.base2k().as_usize(), ct.k().as_usize());
}

/// Encryption over caller-set masks equals `glwe_encrypt_sk` drawing the same masks.
pub fn test_glwe_encrypt_sk_with_mask<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg> + GLWEFill<BE, Rg> + GLWESecretPreparedFactory<BE, Rg> + VecZnxFillUniformSource<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    for rank in 1_usize..3 {
        let n: usize = module.n();
        let glwe_infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: (base2k * 4 + 1).into(),
            rank: rank.into(),
        };
        let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
            n: n.into(),
            base2k: base2k.into(),
            k: (base2k * 2 + 1).into(),
        });
        module.vec_znx_fill_uniform_source(
            1,
            base2k,
            pt.k().as_usize(),
            &mut vec_znx_backend_mut::<BE, Rg>(&mut pt.data),
            0,
            &mut module.source([1u8; 32]),
        );
        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&glwe_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source([2u8; 32]));
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);

        // A wider allocation must use the same scratch and clear every spare limb.
        let mut want: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&GLWELayout {
            k: (base2k * 7).into(),
            ..glwe_infos
        });
        want.set_k(glwe_infos.k);
        want.data_mut().raw_mut().fill(7);
        crate::test_suite::assert_wipes_scratch::<BE>(module.glwe_encrypt_sk_tmp_bytes(&glwe_infos), |scratch| {
            module.glwe_encrypt_sk(
                &mut want,
                &pt,
                &sk_prepared,
                &mut module.source([3u8; 32]),
                &mut module.source([4u8; 32]),
                scratch,
            )
        });
        assert_canonical(&want);
        let mut have: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
        module.glwe_fill_mask_from_source(&mut have, &mut module.source([4u8; 32]));
        module.glwe_encrypt_sk_with_mask(
            &mut have,
            &pt,
            &sk_prepared,
            &mut module.source([3u8; 32]),
            &mut poisoned_scratch::<BE>(module.glwe_encrypt_sk_tmp_bytes(&glwe_infos)).borrow(),
        );
        for col in 0..rank + 1 {
            for limb in 0..have.size() {
                assert_eq!(
                    have.data().at(col, limb),
                    want.data().at(col, limb),
                    "rank={rank} col={col} limb={limb}"
                );
            }
        }
    }
}

pub fn test_glwe_encrypt_sk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWENoise<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + GLWESub<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k_ct: usize = base2k * 4 + 1;
    let k_pt: usize = base2k * 2 + 1;

    for rank in 1_usize..3 {
        let n: usize = module.n();

        let glwe_infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k_ct.into(),
            rank: rank.into(),
        };

        let pt_infos: GLWEPlaintextLayout = GLWEPlaintextLayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k_pt.into(),
        };

        let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
        let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&pt_infos);

        let mut source_xs: Source = module.source([0u8; 32]);
        let mut source_xe: Source = module.source([0u8; 32]);
        let mut source_xa: Source = module.source([0u8; 32]);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_noise_tmp_bytes(&glwe_infos));

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&glwe_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);

        module.vec_znx_fill_uniform_source(
            1,
            base2k,
            pt_want.k().as_usize(),
            &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_want.data),
            0,
            &mut source_xa,
        );

        module.glwe_encrypt_sk(
            &mut ct,
            &pt_want,
            &sk_prepared,
            &mut source_xe,
            &mut source_xa,
            &mut poisoned_scratch::<BE>(module.glwe_encrypt_sk_tmp_bytes(&glwe_infos)).borrow(),
        );
        assert_canonical(&ct);
        assert_eq!(
            ct.noise(),
            Some(crate::ComponentNoise::from_secret_at(sk.dist, ct.k(), ct.rank().as_usize()))
        );

        let noise_have: f64 = glwe_noise_checked(module, &ct, &pt_want, &sk_prepared, &mut scratch.borrow())
            .std()
            .log2();
        let noise_want: f64 = DEFAULT_SIGMA_XE.log2() - (k_ct as f64) + 0.5;

        assert!(
            noise_have <= noise_want,
            "noise_have: {noise_have} > noise_want: {noise_want}"
        );

        crate::test_suite::assert_wipes_scratch::<BE>(module.glwe_noise_tmp_bytes(&glwe_infos), |scratch| {
            glwe_noise_checked(module, &ct, &pt_want, &sk_prepared, scratch);
        });

        // The products of the masks and the secret would reveal it from the scratch.
        crate::test_suite::assert_wipes_scratch::<BE>(module.glwe_encrypt_sk_tmp_bytes(&glwe_infos), |scratch| {
            module.glwe_encrypt_sk(&mut ct, &pt_want, &sk_prepared, &mut source_xe, &mut source_xa, scratch)
        });
        let mut pt_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&pt_infos);
        crate::test_suite::assert_wipes_scratch::<BE>(module.glwe_decrypt_tmp_bytes(&ct), |scratch| {
            module.glwe_decrypt(&ct, &mut pt_have, &sk_prepared, scratch)
        });
    }
}

pub fn test_glwe_compressed_encrypt_sk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWECompressedEncryptSk<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWENoise<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + GLWESub<BE, Rg>
        + GLWEDecompress<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k_ct: usize = base2k * 4 + 1;
    let k_pt: usize = base2k * 2 + 1;

    for rank in 1_usize..3 {
        let n: usize = module.n();

        let glwe_infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k_ct.into(),
            rank: rank.into(),
        };

        let pt_infos: GLWEPlaintextLayout = GLWEPlaintextLayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k_pt.into(),
        };

        let mut ct_compressed: GLWECompressed<BE::OwnedBuf, BE::ZnxWord, Rg> =
            module.glwe_compressed_alloc_from_infos(&glwe_infos);

        let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&pt_infos);

        let mut source_xs: Source = module.source([0u8; 32]);
        let mut source_xe: Source = module.source([0u8; 32]);
        let mut source_xa: Source = module.source([0u8; 32]);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_noise_tmp_bytes(&glwe_infos));

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&glwe_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);

        module.vec_znx_fill_uniform_source(
            1,
            base2k,
            pt_want.k().as_usize(),
            &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_want.data),
            0,
            &mut source_xa,
        );

        let seed_xa: PublicSeed = [1u8; 32].into();

        module.glwe_compressed_encrypt_sk(
            &mut ct_compressed,
            &pt_want,
            &sk_prepared,
            seed_xa,
            &mut source_xe,
            &mut poisoned_scratch::<BE>(module.glwe_compressed_encrypt_sk_tmp_bytes(&glwe_infos)).borrow(),
        );

        // Decompression restores every metadata field, the statement included, over the destination's.
        let statement = crate::layouts::Statement::from(&b"statement"[..]);
        ct_compressed.set_statement(Some(statement.clone()));
        let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
        ct.set_statement(Some(crate::layouts::Statement::from(&b"stale"[..])));
        module.glwe_decompress(&mut ct, &ct_compressed);
        assert_eq!(ct.statement(), Some(&statement));
        assert_eq!(ct.noise(), ct_compressed.noise());
        assert_canonical(&ct);
        assert_eq!(
            ct.noise(),
            Some(crate::ComponentNoise::from_secret_at(sk.dist, ct.k(), ct.rank().as_usize()))
        );

        let noise_have: f64 = glwe_noise_checked(module, &ct, &pt_want, &sk_prepared, &mut scratch.borrow())
            .std()
            .log2();
        let noise_want: f64 = DEFAULT_SIGMA_XE.log2() - (k_ct as f64) + 0.5;
        assert!(
            noise_have <= noise_want,
            "noise_have: {noise_have} > noise_want: {noise_want}"
        );

        // An empty plaintext contributes zero without opening a zero-length limb window.
        let pt_zero: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&GLWELayout {
            k: if rank == 1 { 0usize.into() } else { glwe_infos.k },
            ..glwe_infos
        });
        let mut source_xe_want: Source = module.source([2u8; 32]);
        module.glwe_compressed_encrypt_sk(
            &mut ct_compressed,
            &pt_zero,
            &sk_prepared,
            seed_xa,
            &mut source_xe_want,
            &mut poisoned_scratch::<BE>(module.glwe_compressed_encrypt_sk_tmp_bytes(&glwe_infos)).borrow(),
        );
        let mut ct_zero: GLWECompressed<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_compressed_alloc_from_infos(&glwe_infos);
        let mut source_xe_have: Source = module.source([2u8; 32]);
        module.glwe_compressed_encrypt_zero_sk(
            &mut ct_zero,
            &sk_prepared,
            seed_xa,
            &mut source_xe_have,
            &mut poisoned_scratch::<BE>(module.glwe_compressed_encrypt_sk_tmp_bytes(&glwe_infos)).borrow(),
        );
        assert!(
            ct_zero == ct_compressed,
            "zero encryption differs from encrypting a zero plaintext"
        );
        assert_eq!(source_xe_have.new_public_seed(), source_xe_want.new_public_seed());

        // A lower plaintext digit puts the sum on either side of a midpoint.
        // With identical draws the two bodies must differ by one output unit.
        let narrow = GLWELayout {
            k: (base2k - 1).into(),
            ..glwe_infos
        };
        ct.set_k(narrow.k);
        let mut compressed = module.glwe_compressed_alloc_from_infos::<_, Rg>(&narrow);
        let plain_bytes = module.glwe_encrypt_sk_with_plaintext_tmp_bytes(&narrow, &pt_want);
        let compressed_bytes = module.glwe_compressed_encrypt_sk_with_plaintext_tmp_bytes(&narrow, &pt_want);
        let mut body = |sign| {
            pt_want.data_mut().raw_mut().fill(0);
            pt_want.data_mut().at_mut(0, 0).fill(1);
            pt_want.data_mut().at_mut(0, 1).fill(sign);
            crate::test_suite::assert_wipes_scratch::<BE>(plain_bytes, |s| {
                module.glwe_encrypt_sk(
                    &mut ct,
                    &pt_want,
                    &sk_prepared,
                    &mut module.source([3; 32]),
                    &mut module.public_mask_source(seed_xa),
                    s,
                );
            });
            crate::test_suite::assert_wipes_scratch::<BE>(compressed_bytes, |s| {
                module.glwe_compressed_encrypt_sk(
                    &mut compressed,
                    &pt_want,
                    &sk_prepared,
                    seed_xa,
                    &mut module.source([3; 32]),
                    s,
                );
            });
            assert_canonical(&ct);
            assert_eq!(ct.data().at(0, 0), compressed.data().at(0, 0));
            ct.data().at(0, 0).to_vec()
        };
        let below = body(-1);
        let above = body(1);
        assert!(below.iter().zip(above).all(|(&x, y)| (y - x).rem_euclid(1i64 << base2k) == 2));
    }
}

pub fn test_glwe_encrypt_zero_sk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg>
        + GLWENoise<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + GLWESub<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k_ct: usize = base2k * 4 + 1;

    for rank in 1_usize..3 {
        let n: usize = module.n();

        let glwe_infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k_ct.into(),
            rank: rank.into(),
        };

        let pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);

        let mut source_xs: Source = module.source([0u8; 32]);
        let mut source_xe: Source = module.source([1u8; 32]);
        let mut source_xa: Source = module.source([0u8; 32]);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .glwe_noise_tmp_bytes(&glwe_infos)
                .max(module.glwe_decrypt_tmp_bytes(&glwe_infos))
                .max(module.glwe_normalize_tmp_bytes()),
        );

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&glwe_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);

        let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);

        module.glwe_encrypt_zero_sk(
            &mut ct,
            &sk_prepared,
            &mut source_xe,
            &mut source_xa,
            &mut poisoned_scratch::<BE>(module.glwe_encrypt_sk_tmp_bytes(&glwe_infos)).borrow(),
        );
        assert_canonical(&ct);
        assert_eq!(
            ct.noise(),
            Some(crate::ComponentNoise::from_secret_at(sk.dist, ct.k(), ct.rank().as_usize()))
        );

        // Reproduce the error independently at the ciphertext's partial-limb
        // precision. This detects placement above its least significant bit.
        let mut error_expected = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        module.vec_znx_add_noise(
            1,
            base2k,
            k_ct,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut error_expected.data),
            0,
            Noise::ENCRYPTION,
            &mut module.source([1u8; 32]),
        );
        module.glwe_normalize_assign(&mut error_expected, &mut scratch.borrow());
        let mut error_actual = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        module.glwe_decrypt(&ct, &mut error_actual, &sk_prepared, &mut scratch.borrow());
        for limb in 0..error_expected.size() {
            assert_eq!(error_actual.data.at(0, limb), error_expected.data.at(0, limb));
        }

        let noise_have: f64 = glwe_noise_checked(module, &ct, &pt, &sk_prepared, &mut scratch.borrow())
            .std()
            .log2();
        let noise_want: f64 = DEFAULT_SIGMA_XE.log2() - (k_ct as f64) + 0.5;
        assert!(
            noise_have <= noise_want,
            "noise_have: {noise_have} > noise_want: {noise_want}"
        );
    }
}

/// FNV-1a digests of the serialized rank-1 public key and its two encryptions under fixed seeds.
pub fn glwe_public_key_rank1_digests<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
) -> [u64; 3]
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptPk<BE, Rg>
        + GLWEPublicKeyPreparedFactory<BE, Rg>
        + GLWEPublicKeyGenerate<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    fn fnv1a(write: impl FnOnce(&mut Vec<u8>) -> std::io::Result<()>) -> u64 {
        let mut bytes: Vec<u8> = Vec::new();
        write(&mut bytes).unwrap();
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    let infos = GLWELayout {
        n: module.n().into(),
        base2k: base2k.into(),
        k: (3 * base2k + 1).into(),
        rank: 1_usize.into(),
    };

    let mut source_xs: Source = module.source([1u8; 32]);
    let mut source_xe: Source = module.source([2u8; 32]);
    let mut source_xa: Source = module.source([3u8; 32]);
    let mut source_xu: Source = module.source([4u8; 32]);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_public_key_prepare_tmp_bytes(&infos));

    let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&infos);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
    let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(1_usize.into());
    module.glwe_secret_prepare(&mut sk_prepared, &sk);

    let mut pk: GLWEPublicKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_public_key_alloc_from_infos(&infos);
    module.glwe_public_key_generate(
        &mut pk,
        &sk_prepared,
        &mut source_xe,
        &mut source_xa,
        &mut poisoned_scratch::<BE>(module.glwe_public_key_generate_tmp_bytes(&infos)).borrow(),
    );

    let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&infos);
    module.vec_znx_fill_uniform_source(
        1,
        base2k,
        pt.k().as_usize(),
        &mut vec_znx_backend_mut::<BE, Rg>(&mut pt.data),
        0,
        &mut source_xa,
    );

    let mut pk_prepared: GLWEPublicKeyPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_public_key_prepared_alloc_from_infos(&infos);
    module.glwe_public_key_prepare(&mut pk_prepared, &pk, &mut scratch.borrow());

    let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
    module.glwe_encrypt_pk(
        &mut ct,
        &pt,
        &pk_prepared,
        &mut source_xu,
        &mut source_xe,
        &mut poisoned_scratch::<BE>(module.glwe_encrypt_pk_tmp_bytes(&infos, &infos)).borrow(),
    );
    let mut ct_zero: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
    module.glwe_encrypt_zero_pk(
        &mut ct_zero,
        &pk_prepared,
        &mut source_xu,
        &mut source_xe,
        &mut poisoned_scratch::<BE>(module.glwe_encrypt_pk_tmp_bytes(&infos, &infos)).borrow(),
    );

    // Hash the public-key distribution and first entry, then the message and zero ciphertexts.
    [
        fnv1a(|b| {
            pk.dist().write_to(b)?;
            pk.at(0).write_to(b)
        }),
        fnv1a(|b| ct.write_to(b)),
        fnv1a(|b| ct_zero.write_to(b)),
    ]
}

pub fn test_glwe_encrypt_pk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptPk<BE, Rg>
        + GLWEPublicKeyPreparedFactory<BE, Rg>
        + GLWEPublicKeyGenerate<BE, Rg>
        + GLWEPublicKeyCompressedGenerate<BE, Rg>
        + GLWEPublicKeyDecompress<BE, Rg>
        + GLWENoise<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + GLWESub<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWENormalize<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k_ct: usize = base2k * 4 + 1;

    for law in [
        Distribution::TernaryProb(0.5),
        Distribution::TernaryProb(2.0 / 3.0),
        Distribution::BinaryProb(0.5),
    ] {
        let binary = matches!(law, Distribution::BinaryProb(_));
        for rank in 1_usize..3 {
            let n: usize = module.n();
            let layout = |k: usize| GLWELayout {
                n: n.into(),
                base2k: base2k.into(),
                k: k.into(),
                rank: rank.into(),
            };
            let glwe_infos = layout(k_ct);

            // A public key more precise than the output needs scratch past the output's width; a
            // decompressed key encrypts as a generated one. Three extra limbs drop key limbs.
            for (k_pk, compressed) in [
                (k_ct, false),
                (k_ct + 1, false),
                (k_ct + base2k, false),
                (k_ct + 3 * base2k, false),
                (k_ct, true),
                (k_ct + 1, true),
                (k_ct + base2k, true),
            ] {
                let pk_infos = layout(k_pk);

                // Pool independent encryptions so one polynomial's sampling variation
                // does not decide the test. Every random role uses a distinct child stream.
                const TRIALS: usize = 64;
                let mut trial_seeds = module.source([0u8; 32]);
                let mut noise_variance = 0.0;
                let mut modeled_variance = 0.0;
                let mut coefficient_zero = 0.0;
                let mut trial_ratios: Vec<f64> = Vec::with_capacity(TRIALS);
                for _ in 0..TRIALS {
                    let (noise_before, model_before) = (noise_variance, modeled_variance);
                    let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
                    let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> =
                        module.glwe_plaintext_alloc_from_infos(&glwe_infos);

                    let mut role_source = || module.source(*trial_seeds.new_public_seed().as_bytes());
                    let mut source_xs = role_source();
                    let mut source_xe = role_source();
                    let mut source_xa = role_source();
                    let mut source_xu = role_source();
                    let mask_seed = trial_seeds.new_public_seed();

                    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                        module
                            .glwe_noise_tmp_bytes(&glwe_infos)
                            .max(module.glwe_decrypt_tmp_bytes(&glwe_infos))
                            .max(module.glwe_normalize_tmp_bytes()),
                    );
                    let encrypt_bytes = module.glwe_encrypt_pk_tmp_bytes(&glwe_infos, &pk_infos);

                    let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&glwe_infos);
                    if binary {
                        module.glwe_secret_fill_binary_prob(&mut sk, 0.5, &mut source_xs);
                    } else {
                        if let Distribution::TernaryProb(p) = law {
                            module.glwe_secret_fill_ternary_prob(&mut sk, p, &mut source_xs);
                        }
                    }

                    let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> =
                        module.glwe_secret_prepared_alloc(rank.into());
                    module.glwe_secret_prepare(&mut sk_prepared, &sk);

                    let mut pk: GLWEPublicKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_public_key_alloc_from_infos(&pk_infos);
                    if compressed {
                        let mut pk_compressed = module.glwe_public_key_compressed_alloc_from_infos(&pk_infos);
                        module.glwe_public_key_compressed_generate(
                            &mut pk_compressed,
                            &sk_prepared,
                            mask_seed,
                            &mut source_xe,
                            &mut poisoned_scratch::<BE>(module.glwe_public_key_compressed_generate_tmp_bytes(&pk_infos)).borrow(),
                        );
                        let mut bytes = Vec::new();
                        pk_compressed.write_to(&mut bytes).unwrap();
                        let mut restored = module.glwe_public_key_compressed_alloc_from_infos(&pk_infos);
                        restored.read_from(&mut bytes.as_slice()).unwrap();
                        assert!(restored == pk_compressed);
                        module.glwe_public_key_decompress(&mut pk, &restored);
                        assert!(pk.dist() == sk_prepared.dist());
                    } else {
                        module.glwe_public_key_generate(
                            &mut pk,
                            &sk_prepared,
                            &mut source_xe,
                            &mut source_xa,
                            &mut poisoned_scratch::<BE>(module.glwe_public_key_generate_tmp_bytes(&pk_infos)).borrow(),
                        );
                    }

                    let mut bytes = Vec::new();
                    pk.write_to(&mut bytes).unwrap();
                    let mut restored = module.glwe_public_key_alloc_from_infos(&pk_infos);
                    restored.read_from(&mut bytes.as_slice()).unwrap();
                    assert!(restored == pk);
                    pk = restored;

                    module.vec_znx_fill_uniform_source(
                        1,
                        base2k,
                        pt_want.k().as_usize(),
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_want.data),
                        0,
                        &mut source_xa,
                    );

                    let mut pk_prepared: GLWEPublicKeyPrepared<BE::OwnedBuf, BE, Rg> =
                        module.glwe_public_key_prepared_alloc_from_infos(&pk_infos);
                    module.glwe_public_key_prepare(
                        &mut pk_prepared,
                        &pk,
                        &mut poisoned_scratch::<BE>(module.glwe_public_key_prepare_tmp_bytes(&pk_infos)).borrow(),
                    );

                    module.glwe_encrypt_pk(
                        &mut ct,
                        &pt_want,
                        &pk_prepared,
                        &mut source_xu,
                        &mut source_xe,
                        &mut poisoned_scratch::<BE>(encrypt_bytes).borrow(),
                    );
                    assert_canonical(&ct);

                    let factor = Rg::CYCLOTOMIC_ORDER_FACTOR as usize / 2;
                    let model = |ct: &GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>| {
                        let metadata = ct.noise().unwrap();
                        assert_eq!(metadata.precision(), ct.k());
                        metadata.weighted_phase_noise(n, n * factor).variance_at(0u32.into())
                    };
                    let stats = glwe_noise_checked(module, &ct, &pt_want, &sk_prepared, &mut scratch.borrow());
                    noise_variance += stats.second_moment();
                    modeled_variance += model(&ct);
                    let mut phase = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
                    module.glwe_decrypt(&ct, &mut phase, &sk_prepared, &mut scratch.borrow());
                    module.glwe_sub_assign(&mut phase, &pt_want);
                    module.glwe_normalize_assign(&mut phase, &mut scratch.borrow());
                    let mut residual = vec![0i64; n];
                    phase.decode_vec_i64(&mut residual, ct.k());
                    coefficient_zero += (residual[0] as f64 * (-(k_ct as f64)).exp2()).powi(2);

                    // Encryption of zero follows its own metadata.
                    module.glwe_encrypt_zero_pk(
                        &mut ct,
                        &pk_prepared,
                        &mut source_xu,
                        &mut source_xe,
                        &mut poisoned_scratch::<BE>(encrypt_bytes).borrow(),
                    );
                    assert_canonical(&ct);
                    let zero = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
                    let stats = glwe_noise_checked(module, &ct, &zero, &sk_prepared, &mut scratch.borrow());
                    noise_variance += stats.second_moment();
                    modeled_variance += model(&ct);
                    trial_ratios.push((noise_variance - noise_before) / (modeled_variance - model_before));
                }
                let ratio = noise_variance / modeled_variance;
                // A binary secret's mean shares error across coefficients on the CI ring: four standard errors of the trials.
                let mean = trial_ratios.iter().sum::<f64>() / TRIALS as f64;
                let spread =
                    4.0 * (trial_ratios.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / ((TRIALS - 1) * TRIALS) as f64).sqrt();
                if Rg::CYCLOTOMIC_ORDER_FACTOR == 4 {
                    assert!(
                        // Coefficient zero weighs about twice the average; the
                        // model counts two encryptions per trial, coefficient zero one.
                        coefficient_zero <= 3.5 * modeled_variance / 2.0,
                        "CI coefficient-zero second moment exceeds twice the metadata: {}",
                        2.0 * coefficient_zero / modeled_variance
                    );
                }
                // The metadata is the expected second moment averaged over coefficients.
                let lower = 0.88_f64.min(1.0 - spread);
                let upper = 1.1_f64.max(1.0 + spread);
                assert!(
                    ratio >= lower && ratio <= upper,
                    "empirical/model second moment={ratio}, binary={binary}, rank={rank}, key gap={}",
                    k_pk - k_ct
                );
            }
        }
    }
}

/// Encrypting under a public key that is another radix, unprepared or less precise than the output is refused with the
/// destination left as it was.
pub fn test_glwe_encrypt_pk_rejects_imprecise_key<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptPk<BE, Rg> + GLWEPublicKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let layout = |k: usize| GLWELayout {
        n: module.n().into(),
        base2k: base2k.into(),
        k: k.into(),
        rank: 1_usize.into(),
    };
    let glwe_infos = layout(base2k * 4 + 1);
    for (label, pk_layout, message) in [
        (
            "radix mismatch",
            GLWELayout {
                base2k: (base2k - 1).into(),
                ..glwe_infos
            },
            "the ciphertext base2k differs from the public key's base2k".to_string(),
        ),
        (
            "unprepared public key",
            glwe_infos,
            "invalid public key: SecretDistribution::NONE, ensure it has been correctly intialized through Self::generate"
                .to_string(),
        ),
        (
            "imprecise public key",
            layout(base2k * 3 + 1),
            "invalid public key: less precise than the output".to_string(),
        ),
    ] {
        let mut ct = module.glwe_alloc_from_infos(&glwe_infos);
        ct.noise = Some(crate::ComponentNoise::from_secret_at(
            Distribution::TernaryProb(0.5),
            glwe_infos.k,
            1,
        ));
        ct.canonical = false;
        let pt = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
        let pk = module.glwe_public_key_prepared_alloc_from_infos(&pk_layout);
        assert_refused_untouched(
            module,
            &message,
            module.glwe_encrypt_pk_tmp_bytes(&glwe_infos, &pk_layout),
            &mut ct,
            glwe_state::<BE, Rg>,
            |ct, source_xu, source_xe, scratch| module.glwe_encrypt_pk(ct, &pt, &pk, source_xu, source_xe, scratch),
        );
        assert!(!ct.is_canonical(), "{label} changed the canonical flag");
    }
}

// Raw components of a public-key encryption at `k` under a fresh ternary
// probability-1/2 key at `k_pk`, with fresh errors drawn at `sample_k`.
fn expected_public_key_components(rank: usize, weight: f64, base2k: usize, k: usize, k_pk: usize, sample_k: usize) -> Vec<f64> {
    let sigma2 = DEFAULT_SIGMA_XE.powi(2);
    let at_k = |variance: f64, precision: usize| variance * (-2.0 * (precision - k) as f64).exp2();
    let scale = (-2.0 * (sample_k - k) as f64).exp2();
    // A dropped-limb tail is uniform over one ulp of the sampling grid; the
    // output rounding drops `sample_k - k` uniform bits, ties to even.
    let tail = if sample_k < k_pk {
        let mean = -0.5 * (-(base2k as f64)).exp2() / (1.0 - (-(base2k as f64)).exp2()) * scale.sqrt();
        mean * mean + scale / 12.0
    } else {
        0.0
    };
    let rounding = if sample_k > k { (1.0 + 2.0 * scale) / 12.0 } else { 0.0 };
    (0..=rank)
        .map(|i| {
            let key = if i == 0 { at_k(sigma2, k_pk) } else { 0.0 };
            (key + tail) * (0.5 * (rank as f64 * weight)) + at_k(sigma2, sample_k) + rounding
        })
        .collect()
}

/// `glwe_public_key_generate` and `glwe_encrypt_pk` equal their per-entry formulas replayed from the same sources.
pub fn test_glwe_encrypt_pk_replay<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptPk<BE, Rg>
        + GLWEEncryptPkSmudged<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWENormalize<BE, Rg>
        + GLWEPreparedFactory<BE, Rg>
        + GLWEPublicKeyPreparedFactory<BE, Rg>
        + GLWEPublicKeyGenerate<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + ScalarZnxAlloc<BE>
        + ScalarZnxFillDistribution<BE, Rg>
        + SvpPPolAlloc<BE>
        + SvpPPolPrepare<BE, Rg>
        + SvpApplyDftToDft<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxDftBytesOf
        + VmpApplyDftToDftTmpBytes
        + VecZnxDftZero<BE, Rg>
        + VecZnxDftAddAssign<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAlloc<BE>
        + VecZnxBigAddNoise<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k: usize = base2k * 3 + 1;
    let n: usize = module.n();

    for rank in 1_usize..3 {
        let infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };

        for extra in [0, 1, base2k, 3 * base2k] {
            let pk_infos = GLWELayout {
                k: (k + extra).into(),
                ..infos
            };
            // One limb past the output, at most the key's precision.
            let sample_k = ((k.div_ceil(base2k) + 1) * base2k).min(k + extra);
            let expected_components =
                expected_public_key_components(rank, Rg::product_moments(n).weight, base2k, k, k + extra, sample_k);
            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                module
                    .glwe_encrypt_sk_tmp_bytes(&pk_infos)
                    .max(module.glwe_normalize_tmp_bytes())
                    .max(module.glwe_prepare_tmp_bytes(&pk_infos))
                    .max(module.vec_znx_big_normalize_tmp_bytes())
                    .max(module.vec_znx_idft_apply_tmp_bytes()),
            );

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&infos);
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source([1u8; 32]));
            let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
            module.glwe_secret_prepare(&mut sk_prepared, &sk);

            let mut pk: GLWEPublicKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_public_key_alloc_from_infos(&pk_infos);
            crate::test_suite::assert_wipes_scratch::<BE>(module.glwe_public_key_generate_tmp_bytes(&pk_infos), |scratch| {
                module.glwe_public_key_generate(
                    &mut pk,
                    &sk_prepared,
                    &mut module.source([2u8; 32]),
                    &mut module.source([3u8; 32]),
                    scratch,
                )
            });

            let (mut xe, mut xa) = (module.source([2u8; 32]), module.source([3u8; 32]));
            let keys_want: Vec<GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>> = (0..rank)
                .map(|_| {
                    let mut key: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&pk_infos);
                    module.glwe_encrypt_zero_sk(&mut key, &sk_prepared, &mut xe, &mut xa, &mut scratch.borrow());
                    key
                })
                .collect();
            for (l, key) in keys_want.iter().enumerate() {
                assert_eq!(pk.at(l).to_owned_deep(), key.to_owned_deep(), "rank={rank} entry={l}");
            }

            let mut pk_prepared: GLWEPublicKeyPrepared<BE::OwnedBuf, BE, Rg> =
                module.glwe_public_key_prepared_alloc_from_infos(&pk_infos);
            module.glwe_public_key_prepare(
                &mut pk_prepared,
                &pk,
                &mut poisoned_scratch::<BE>(module.glwe_public_key_prepare_tmp_bytes(&pk_infos)).borrow(),
            );

            let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&pk_infos);
            module.vec_znx_fill_uniform_source(
                1,
                base2k,
                pt.k().as_usize(),
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt.data),
                0,
                &mut module.source([4u8; 32]),
            );

            let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);

            let mut source_xu: Source = module.source([5u8; 32]);
            let mut source_xe: Source = module.source([6u8; 32]);
            let entries: Vec<GLWEPrepared<BE::OwnedBuf, BE, Rg>> = keys_want
                .iter()
                .map(|entry| {
                    let mut prepared: GLWEPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_prepared_alloc_from_infos(entry);
                    module.glwe_prepare(&mut prepared, entry, &mut scratch.borrow());
                    prepared
                })
                .collect();
            let mut u = module.scalar_znx_alloc(n, rank);
            let mut u_prepared = module.svp_ppol_alloc(n, rank, PrepareHint::Reuse);
            for l in 0..rank {
                module.scalar_znx_fill_distribution(
                    1,
                    &mut scalar_znx_backend_mut::<BE, Rg>(&mut u),
                    l,
                    *pk.dist(),
                    &mut source_xu,
                );
                module.svp_ppol_prepare(
                    1,
                    &mut u_prepared.to_backend_mut(),
                    l,
                    &scalar_znx_backend_ref::<BE, Rg>(&u),
                    l,
                );
            }

            // Independent scalar products consume only the leading key limbs,
            // exercising the narrower matrix product without the library's selection.
            let size: usize = sample_k.div_ceil(base2k);
            if extra == 3 * base2k {
                assert!(size < pk.size(), "high-precision replay must discard PK limbs");
            }
            let mut want: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
            let mut acc = module.vec_znx_dft_alloc(n, 1, size);
            let mut prod = module.vec_znx_dft_alloc(n, 1, size);
            // The plaintext retains full PK precision, including discarded
            // product limbs, so its rounding tail must survive the addition.
            let mut big = module.vec_znx_big_alloc(n, 1, pk.size());
            for col in 0..rank + 1 {
                module.vec_znx_dft_zero(1, &mut acc.to_backend_mut(), 0);
                for (l, key) in entries.iter().enumerate() {
                    module.svp_apply_dft_to_dft(
                        1,
                        &mut prod.to_backend_mut(),
                        0,
                        &u_prepared.to_backend_ref(),
                        l,
                        0,
                        &key.data.to_backend_ref(),
                        col,
                    );
                    module.vec_znx_dft_add_assign(1, &mut acc.to_backend_mut(), 0, &prod.to_backend_ref(), 0);
                }
                module.vec_znx_idft_apply(
                    1,
                    &mut big.to_backend_mut(),
                    0,
                    &acc.to_backend_ref(),
                    0,
                    &mut scratch.borrow(),
                );
                module.vec_znx_big_add_noise(
                    1,
                    base2k,
                    sample_k,
                    &mut big.to_backend_mut(),
                    0,
                    Noise::ENCRYPTION,
                    &mut source_xe,
                );
                if col == 0 {
                    if size < pk.size() {
                        // Force a rounding boundary: cancel the product and
                        // fresh error, add half an output ulp, then a negative
                        // tail beyond the chosen product prefix. Losing that
                        // plaintext tail changes the encrypted coefficient.
                        module.vec_znx_big_normalize(
                            1,
                            &mut vec_znx_backend_mut::<BE, Rg>(&mut pt.data),
                            base2k,
                            pk.k().as_usize(),
                            0,
                            0,
                            &big.to_backend_ref(),
                            base2k,
                            0,
                            &mut [],
                            &mut scratch.borrow(),
                        );
                        for limb in 0..pt.size() {
                            for coefficient in pt.data.at_mut(0, limb) {
                                *coefficient = -*coefficient;
                            }
                        }
                        pt.data.at_mut(0, k / base2k)[0] += 1i64 << (base2k - k % base2k - 1);
                        pt.data.at_mut(0, size)[0] -= 1i64 << (base2k - 1);
                        module.glwe_normalize_assign(&mut pt, &mut scratch.borrow());
                    }
                    module.vec_znx_big_add_small_assign(
                        1,
                        &mut big.to_backend_mut(),
                        0,
                        &vec_znx_backend_ref::<BE, Rg>(&pt.data),
                        0,
                    );
                }
                module.vec_znx_big_normalize(
                    1,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut want.data),
                    base2k,
                    k,
                    0,
                    col,
                    &big.to_backend_ref(),
                    base2k,
                    0,
                    &mut [],
                    &mut scratch.borrow(),
                );
            }
            if size < pk.size() {
                for limb in 0..want.size() {
                    assert_eq!(
                        want.data.at(0, limb)[0],
                        0,
                        "negative plaintext tail must round below the half ulp"
                    );
                }
            }
            module.glwe_encrypt_pk(
                &mut ct,
                &pt,
                &pk_prepared,
                &mut module.source([5u8; 32]),
                &mut module.source([6u8; 32]),
                &mut poisoned_scratch::<BE>(module.glwe_encrypt_pk_tmp_bytes(&infos, &pk_infos)).borrow(),
            );
            want.noise = Some(
                crate::ComponentNoise::from_secret_at(*sk.dist(), infos.k, rank).with_components(
                    expected_components
                        .into_iter()
                        .map(|variance| crate::FreshNoiseEstimate::new(variance, infos.k))
                        .collect(),
                ),
            );
            assert!(
                ct == want,
                "rank={rank}, pk extra precision={extra}, sample precision={sample_k}"
            );

            // Changing the ephemeral law would invalidate the recorded collective
            // secret/noise model. Reject it before changing coefficients or provenance.
            *pk_prepared.dist_mut() = Distribution::BinaryProb(0.5);
            let before = ct.to_owned_deep();
            let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                module.glwe_encrypt_pk(
                    &mut ct,
                    &pt,
                    &pk_prepared,
                    &mut module.source([5u8; 32]),
                    &mut module.source([6u8; 32]),
                    &mut poisoned_scratch::<BE>(module.glwe_encrypt_pk_tmp_bytes(&infos, &pk_infos)).borrow(),
                );
            }));
            assert!(rejected.is_err());
            assert_eq!(ct, before, "invalid public-key provenance must not mutate the destination");
            *pk_prepared.dist_mut() = *sk.dist();

            // The ephemerals and their products would decrypt `ct` from the scratch.
            crate::test_suite::assert_wipes_scratch::<BE>(module.glwe_encrypt_pk_tmp_bytes(&infos, &pk_infos), |scratch| {
                module.glwe_encrypt_pk(
                    &mut ct,
                    &pt,
                    &pk_prepared,
                    &mut module.source([5u8; 32]),
                    &mut module.source([6u8; 32]),
                    scratch,
                )
            });
            crate::test_suite::assert_wipes_scratch::<BE>(
                module.glwe_encrypt_pk_smudged_tmp_bytes(&infos, &pk_infos),
                |scratch| {
                    module.glwe_encrypt_pk_smudged(
                        &mut ct,
                        &pt,
                        &pk_prepared,
                        Noise::Gaussian { sigma: 1024.0 },
                        &mut module.source([5u8; 32]),
                        &mut module.source([6u8; 32]),
                        &mut module.source([7u8; 32]),
                        scratch,
                    )
                },
            );
        }
    }
}

/// A key tagged with a zero-weight distribution would encrypt with `u = 0`.
pub fn test_glwe_encrypt_zero_pk_rejects_zero_ephemeral<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptPk<BE, Rg> + GLWEPublicKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    encrypt_zero_pk_with_ephemeral(params, module, Distribution::TernaryProb(0.0));
}

/// A NaN probability draws only zero ephemerals.
pub fn test_glwe_encrypt_zero_pk_rejects_nan_ephemeral<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptPk<BE, Rg> + GLWEPublicKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    encrypt_zero_pk_with_ephemeral(params, module, Distribution::BinaryProb(f64::NAN));
}

fn encrypt_zero_pk_with_ephemeral<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
    dist: Distribution,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptPk<BE, Rg> + GLWEPublicKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let infos = GLWELayout {
        n: module.n().into(),
        base2k: params.base2k.into(),
        k: (params.base2k * 3 + 1).into(),
        rank: 2_usize.into(),
    };
    let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
    let mut pk: GLWEPublicKeyPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_public_key_prepared_alloc_from_infos(&infos);
    *pk.dist_mut() = dist;
    assert_refused_untouched(
        module,
        "invalid public key: zero ephemeral distribution",
        module.glwe_encrypt_pk_tmp_bytes(&infos, &infos),
        &mut ct,
        glwe_state::<BE, Rg>,
        |ct, source_xu, source_xe, scratch| module.glwe_encrypt_zero_pk(ct, &pk, source_xu, source_xe, scratch),
    );
}

/// A public key has one entry per rank, so rank 0 has none.
pub fn test_glwe_public_key_alloc_rejects_rank_zero<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
{
    let _: GLWEPublicKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
        module.glwe_public_key_alloc(params.base2k.into(), (params.base2k * 3 + 1).into(), Rank(0));
}
