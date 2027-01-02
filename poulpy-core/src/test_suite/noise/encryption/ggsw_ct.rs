use poulpy_hal::{
    api::{ScalarZnxFillDistribution, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, Ring, ScalarZnx, ScratchOwned, ZnxViewMut},
    source::Source,
    test_suite::TestParams,
};

use crate::Distribution;
use crate::api::GLWESecretSampling;
use crate::test_suite::{noise::glwe_tensor::assert_canonical, poisoned_scratch};
use crate::{
    GGSWCompressedEncryptSk, GGSWDecompress, GGSWEncryptPk, GGSWEncryptSk, GGSWNoise, GLWEPublicKeyGenerate,
    api::{GGSWPreparedFactory, GLWEPublicKeyPreparedFactory, GLWESecretPreparedFactory},
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        GGSW, GGSWAlloc, GGSWCompressedAlloc, GGSWInfos, GGSWLayout, GLWEInfos, GLWELayout, GLWEPublicKey, GLWEPublicKeyAlloc,
        GLWESecret, GLWESecretAlloc, LWEInfos,
        compressed::GGSWCompressed,
        prepared::{GLWEPublicKeyPrepared, GLWESecretPrepared},
    },
};
use poulpy_hal::test_suite::scalar_znx_backend_mut;

pub fn test_ggsw_encrypt_sk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: GGSWEncryptSk<BE, Rg> + GLWESecretPreparedFactory<BE, Rg> + GGSWNoise<BE, Rg>,
{
    let base2k: usize = params.base2k;
    let k: usize = 4 * base2k + 1;
    let dsize: usize = k / base2k;
    for rank in 1_usize..3 {
        for di in 1..dsize + 1 {
            let n: usize = module.n();
            let dnum: usize = (k - di * base2k) / (di * base2k);

            let ggsw_infos = GGSWLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_aux: (di * base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(base2k, di),
                rank: rank.into(),
            };

            let mut ct: GGSW<BE::OwnedBuf, BE::ZnxWord, Rg> = module.ggsw_alloc_from_infos(&ggsw_infos);

            let mut pt_scalar: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.scalar_znx_alloc(module.n(), 1);

            let mut source_xs: Source = module.source([0u8; 32]);
            let mut source_xe: Source = module.source([0u8; 32]);
            let mut source_xa: Source = module.source([0u8; 32]);

            module.scalar_znx_fill_distribution(
                1,
                &mut scalar_znx_backend_mut::<BE, Rg>(&mut pt_scalar),
                0,
                Distribution::TernaryFixed(n),
                &mut source_xs,
            );

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.ggsw_noise_tmp_bytes(&ggsw_infos));

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&ggsw_infos);
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

            let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
            module.glwe_secret_prepare(&mut sk_prepared, &sk);

            module.ggsw_encrypt_sk(
                &mut ct,
                &pt_scalar,
                &sk_prepared,
                &mut source_xe,
                &mut source_xa,
                &mut poisoned_scratch::<BE>(module.ggsw_encrypt_sk_tmp_bytes(&ggsw_infos)).borrow(),
            );

            let noise_f = |_col_i: usize| -(ggsw_infos.k().as_usize() as f64) + DEFAULT_SIGMA_XE.log2() + 0.5;

            for row in 0..ct.dnum().as_usize() {
                for col in 0..ct.rank().as_usize() + 1 {
                    assert_canonical(ct.at(row, col).data(), base2k, ct.k().as_usize());
                    assert!(
                        ct.noise_stats(module, row, col, &pt_scalar.to_ref(), &sk_prepared, &mut scratch.borrow())
                            .std()
                            .log2()
                            <= noise_f(col)
                    )
                }
            }

            if ct.dnum().as_usize() > 0 {
                crate::test_suite::assert_wipes_scratch::<BE>(module.ggsw_noise_tmp_bytes(&ggsw_infos), |scratch| {
                    ct.noise_stats(module, 0, ct.rank().as_usize(), &pt_scalar.to_ref(), &sk_prepared, scratch);
                });
            }
        }
    }
}

pub fn test_ggsw_encrypt_pk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: GGSWEncryptPk<BE, Rg>
        + GLWEPublicKeyGenerate<BE, Rg>
        + GLWEPublicKeyPreparedFactory<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GGSWNoise<BE, Rg>
        + GGSWPreparedFactory<BE, Rg>,
{
    let base2k: usize = params.base2k;
    let k: usize = 4 * base2k + 1;
    let dsize: usize = k / base2k;
    for rank in 1_usize..3 {
        for di in 1..dsize + 1 {
            let n: usize = module.n();
            let dnum: usize = (k - di * base2k) / (di * base2k);

            let ggsw_infos = GGSWLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_aux: (di * base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(base2k, di),
                rank: rank.into(),
            };
            let pk_infos = GLWELayout {
                n: n.into(),
                base2k: base2k.into(),
                k: ggsw_infos.k(),
                rank: rank.into(),
            };

            let mut ct: GGSW<BE::OwnedBuf, BE::ZnxWord, Rg> = module.ggsw_alloc_from_infos(&ggsw_infos);
            let mut pt_scalar: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.scalar_znx_alloc(module.n(), 1);

            let mut source_xs: Source = module.source([0u8; 32]);
            let mut source_xe: Source = module.source([0u8; 32]);
            let mut source_xa: Source = module.source([0u8; 32]);
            let mut source_xu: Source = module.source([0u8; 32]);

            module.scalar_znx_fill_distribution(
                1,
                &mut scalar_znx_backend_mut::<BE, Rg>(&mut pt_scalar),
                0,
                Distribution::TernaryFixed(n),
                &mut source_xs,
            );

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.ggsw_noise_tmp_bytes(&ggsw_infos));

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&ggsw_infos);
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
            let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
            module.glwe_secret_prepare(&mut sk_prepared, &sk);

            let mut pk: GLWEPublicKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_public_key_alloc_from_infos(&pk_infos);
            module.glwe_public_key_generate(
                &mut pk,
                &sk_prepared,
                &mut source_xe,
                &mut source_xa,
                &mut poisoned_scratch::<BE>(module.glwe_public_key_generate_tmp_bytes(&pk_infos)).borrow(),
            );
            let mut pk_prepared: GLWEPublicKeyPrepared<BE::OwnedBuf, BE, Rg> =
                module.glwe_public_key_prepared_alloc_from_infos(&pk_infos);
            module.glwe_public_key_prepare(
                &mut pk_prepared,
                &pk,
                &mut poisoned_scratch::<BE>(module.glwe_public_key_prepare_tmp_bytes(&pk_infos)).borrow(),
            );

            module.ggsw_encrypt_pk(
                &mut ct,
                &pt_scalar,
                &pk_prepared,
                &mut source_xu,
                &mut source_xe,
                &mut poisoned_scratch::<BE>(module.ggsw_encrypt_pk_tmp_bytes(&ggsw_infos, &pk_infos)).borrow(),
            );

            let metadata = LWEInfos::noise(&ct).unwrap();
            assert_eq!(metadata.precision(), ct.k());
            assert_eq!(metadata.rank(), rank);
            assert!(metadata.masks().iter().all(|term| term.variance() > 0.0));
            assert!(metadata.phase_noise(n).variance() > DEFAULT_SIGMA_XE.powi(2));
            let mut prepared = module.ggsw_prepared_alloc_from_infos(&ct);
            module.ggsw_prepare(
                &mut prepared,
                &ct,
                &mut poisoned_scratch::<BE>(module.ggsw_prepare_tmp_bytes(&ggsw_infos)).borrow(),
            );
            assert_eq!(prepared.noise(), Some(metadata));

            // Sum_l u_l e_l has rank terms, as Sum_j e_j s_j does.
            let noise_want: f64 =
                ((2.0 * rank as f64 * Rg::product_moments(n).weight * 0.5 * DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE).sqrt()).log2()
                    - (ggsw_infos.k().as_usize() as f64)
                    + 0.5;
            for row in 0..ct.dnum().as_usize() {
                for col in 0..ct.rank().as_usize() + 1 {
                    let noise_have: f64 = ct
                        .noise_stats(module, row, col, &pt_scalar.to_ref(), &sk_prepared, &mut scratch.borrow())
                        .std()
                        .log2();
                    assert!(
                        noise_have <= noise_want,
                        "row {row} col {col}: noise {noise_have} > {noise_want}"
                    );
                }
            }
        }
    }
}

/// A message with coefficients past the radix encrypts as its reduction modulo `2^base2k`.
pub fn test_ggsw_encrypt_pk_unnormalized_plaintext<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: GGSWEncryptPk<BE, Rg>
        + GLWEPublicKeyGenerate<BE, Rg>
        + GLWEPublicKeyPreparedFactory<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>,
{
    let base2k: usize = params.base2k;
    let n: usize = module.n();
    let rank: usize = 2;
    let ggsw_infos = GGSWLayout {
        n: n.into(),
        base2k: base2k.into(),
        dnum: 1_usize.into(),
        k_aux: (base2k + module.log_n()).into(),
        k_digit: crate::layouts::k_digit_of(base2k, 1_usize),
        rank: rank.into(),
    };
    let pk_infos = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: ggsw_infos.k(),
        rank: rank.into(),
    };

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .glwe_public_key_generate_tmp_bytes(&pk_infos)
            .max(module.glwe_public_key_prepare_tmp_bytes(&pk_infos)),
    );
    let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&ggsw_infos);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source([0u8; 32]));
    let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
    module.glwe_secret_prepare(&mut sk_prepared, &sk);
    let mut pk: GLWEPublicKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_public_key_alloc_from_infos(&pk_infos);
    module.glwe_public_key_generate(
        &mut pk,
        &sk_prepared,
        &mut module.source([1u8; 32]),
        &mut module.source([2u8; 32]),
        &mut scratch.borrow(),
    );
    let mut pk_prepared: GLWEPublicKeyPrepared<BE::OwnedBuf, BE, Rg> =
        module.glwe_public_key_prepared_alloc_from_infos(&pk_infos);
    module.glwe_public_key_prepare(&mut pk_prepared, &pk, &mut scratch.borrow());

    let mut pt_wide: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.scalar_znx_alloc(n, 1);
    let mut pt_reduced: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.scalar_znx_alloc(n, 1);
    let (modulus, half) = (1i128 << base2k, 1i128 << (base2k - 1));
    for (i, (wide, reduced)) in pt_wide.at_mut(0, 0).iter_mut().zip(pt_reduced.at_mut(0, 0)).enumerate() {
        *wide = i64::MAX - i as i64;
        *reduced = ((*wide as i128 + half).rem_euclid(modulus) - half) as i64;
    }

    let encrypt = |pt: &ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg>| {
        let mut ct: GGSW<BE::OwnedBuf, BE::ZnxWord, Rg> = module.ggsw_alloc_from_infos(&ggsw_infos);
        module.ggsw_encrypt_pk(
            &mut ct,
            pt,
            &pk_prepared,
            &mut module.source([3u8; 32]),
            &mut module.source([4u8; 32]),
            &mut poisoned_scratch::<BE>(module.ggsw_encrypt_pk_tmp_bytes(&ggsw_infos, &pk_infos)).borrow(),
        );
        ct
    };
    assert!(
        encrypt(&pt_wide) == encrypt(&pt_reduced),
        "unnormalized message changed the ciphertext"
    );
}

pub fn test_ggsw_compressed_encrypt_sk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    Module<BE>: GGSWCompressedEncryptSk<BE, Rg> + GLWESecretPreparedFactory<BE, Rg> + GGSWNoise<BE, Rg> + GGSWDecompress<BE, Rg>,
{
    let base2k: usize = params.base2k;
    let k: usize = 4 * base2k + 1;
    let dsize: usize = k / base2k;
    for rank in 1_usize..3 {
        for di in 1..dsize + 1 {
            let n: usize = module.n();
            let dnum: usize = (k - di * base2k) / (di * base2k);

            let ggsw_infos = GGSWLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_aux: (di * base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(base2k, di),
                rank: rank.into(),
            };

            let mut ct_compressed: GGSWCompressed<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.ggsw_compressed_alloc_from_infos(&ggsw_infos);

            let mut pt_scalar: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.scalar_znx_alloc(module.n(), 1);

            let mut source_xs: Source = module.source([0u8; 32]);
            let mut source_xe: Source = module.source([0u8; 32]);

            module.scalar_znx_fill_distribution(
                1,
                &mut scalar_znx_backend_mut::<BE, Rg>(&mut pt_scalar),
                0,
                Distribution::TernaryFixed(n),
                &mut source_xs,
            );

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.ggsw_noise_tmp_bytes(&ggsw_infos));

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&ggsw_infos);
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

            let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
            module.glwe_secret_prepare(&mut sk_prepared, &sk);

            let seed_xa: [u8; 32] = [1u8; 32];

            module.ggsw_compressed_encrypt_sk(
                &mut ct_compressed,
                &pt_scalar,
                &sk_prepared,
                seed_xa.into(),
                &mut source_xe,
                &mut poisoned_scratch::<BE>(module.ggsw_compressed_encrypt_sk_tmp_bytes(&ggsw_infos)).borrow(),
            );

            let noise_f = |_col_i: usize| -(ggsw_infos.k().as_usize() as f64) + DEFAULT_SIGMA_XE.log2() + 0.5;

            let statement = crate::layouts::Statement::from(&b"statement"[..]);
            ct_compressed.set_statement(Some(statement.clone()));
            let mut ct: GGSW<BE::OwnedBuf, BE::ZnxWord, Rg> = module.ggsw_alloc_from_infos(&ggsw_infos);
            ct.set_statement(Some(crate::layouts::Statement::from(&b"stale"[..])));
            module.ggsw_decompress(&mut ct, &ct_compressed);
            assert_eq!(ct.statement(), Some(&statement));

            for row in 0..ct.dnum().as_usize() {
                for col in 0..ct.rank().as_usize() + 1 {
                    assert_canonical(ct.at(row, col).data(), base2k, ct.k().as_usize());
                    assert!(
                        ct.noise_stats(module, row, col, &pt_scalar.to_ref(), &sk_prepared, &mut scratch.borrow())
                            .std()
                            .log2()
                            <= noise_f(col)
                    )
                }
            }
        }
    }
}
