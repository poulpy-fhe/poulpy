use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, Ring, ScratchOwned},
    source::Source,
    test_suite::TestParams,
};

use crate::api::GLWESecretSampling;
use crate::test_suite::poisoned_scratch;
use crate::{
    GGLWENoise, GLWETensorKeyCompressedEncryptSk, GLWETensorKeyDecompress, GLWETensorKeyEncryptSk, Noise,
    api::{GLWESecretPreparedFactory, GLWESecretTensorFromGLWESecret},
    decryption::GLWEDecrypt,
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        Dsize, GGLWEInfos, GLWESecret, GLWESecretAlloc, GLWESecretTensor, GLWESecretTensorAlloc, GLWETensorKey,
        GLWETensorKeyAlloc, GLWETensorKeyCompressed, GLWETensorKeyCompressedAlloc, GLWETensorKeyLayout, LWEInfos,
        prepared::GLWESecretPrepared,
    },
};

pub fn test_gglwe_tensor_key_encrypt_sk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWETensorKeyEncryptSk<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWESecretTensorFromGLWESecret<BE, Rg>
        + GGLWENoise<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k: usize = 4 * base2k + 1;

    for rank in 2_usize..3 {
        let n: usize = module.n();
        let dnum: usize = k / base2k;

        let tensor_key_infos = GLWETensorKeyLayout {
            n: n.into(),
            base2k: base2k.into(),
            dnum: dnum.into(),
            k_aux: (base2k + module.log_n()).into(),
            k_digit: crate::layouts::k_digit_of(base2k, Dsize(1)),
            rank: rank.into(),
        };

        let mut tensor_key: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
            module.glwe_tensor_key_alloc_from_infos(&tensor_key_infos);

        let mut source_xs: Source = Source::new([0u8; 32]);
        let mut source_xe: Source = Source::new([0u8; 32]);
        let mut source_xa: Source = Source::new([0u8; 32]);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .glwe_secret_tensor_from_glwe_secret_tmp_bytes(rank.into())
                .max(module.gglwe_noise_tmp_bytes(&tensor_key_infos)),
        );

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&tensor_key_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);

        module.glwe_tensor_key_encrypt_sk(
            &mut tensor_key,
            &sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut poisoned_scratch::<BE>(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&tensor_key_infos)).borrow(),
        );

        let mut sk_tensor: GLWESecretTensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_tensor_alloc_from_infos(&sk);
        module.glwe_secret_tensor_from_glwe_secret(
            &mut sk_tensor,
            &sk,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );

        let max_noise: f64 = DEFAULT_SIGMA_XE.log2() - (tensor_key_infos.k().as_usize() as f64) + 0.5;

        for row in 0..tensor_key.dnum().as_usize() {
            for col in 0..tensor_key.rank_in().as_usize() {
                let noise_have = tensor_key
                    .0
                    .noise_stats(
                        module,
                        row,
                        col,
                        &sk_tensor.data.to_ref(),
                        &sk_prepared,
                        &mut scratch.borrow(),
                    )
                    .std()
                    .log2();
                assert!(noise_have <= max_noise, "noise_have: {noise_have} > max_noise: {max_noise}")
            }
        }
    }
}

pub fn test_gglwe_tensor_key_compressed_encrypt_sk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWETensorKeyEncryptSk<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWETensorKeyCompressedEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWESecretTensorFromGLWESecret<BE, Rg>
        + GGLWENoise<BE, Rg>
        + GLWETensorKeyDecompress<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k: usize = 4 * base2k + 1;

    for rank in 1_usize..3 {
        let n: usize = module.n();
        let dnum: usize = k / base2k;

        let tensor_key_infos = GLWETensorKeyLayout {
            n: n.into(),
            base2k: base2k.into(),
            dnum: dnum.into(),
            k_aux: (base2k + module.log_n()).into(),
            k_digit: crate::layouts::k_digit_of(base2k, Dsize(1)),
            rank: rank.into(),
        };

        let mut tensor_key_compressed: GLWETensorKeyCompressed<BE::OwnedBuf, BE::ZnxWord, Rg> =
            module.glwe_tensor_key_compressed_alloc_from_infos(&tensor_key_infos);

        let mut source_xs: Source = Source::new([0u8; 32]);
        let mut source_xe: Source = Source::new([0u8; 32]);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .glwe_secret_tensor_from_glwe_secret_tmp_bytes(rank.into())
                .max(module.gglwe_noise_tmp_bytes(&tensor_key_infos)),
        );

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&tensor_key_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);

        let seed_xa: [u8; 32] = [1u8; 32];

        module.glwe_tensor_key_compressed_encrypt_sk(
            &mut tensor_key_compressed,
            &sk,
            Noise::ENCRYPTION,
            seed_xa.into(),
            &mut source_xe,
            &mut poisoned_scratch::<BE>(module.glwe_tensor_key_compressed_encrypt_sk_tmp_bytes(&tensor_key_infos)).borrow(),
        );

        let mut tensor_key: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
            module.glwe_tensor_key_alloc_from_infos(&tensor_key_infos);
        module.glwe_tensor_key_decompress(&mut tensor_key, &tensor_key_compressed);

        let mut sk_tensor: GLWESecretTensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_tensor_alloc_from_infos(&sk);
        module.glwe_secret_tensor_from_glwe_secret(
            &mut sk_tensor,
            &sk,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );

        let max_noise: f64 = DEFAULT_SIGMA_XE.log2() - (tensor_key_infos.k().as_usize() as f64) + 0.5;

        for row in 0..tensor_key.dnum().as_usize() {
            for col in 0..tensor_key.rank_in().as_usize() {
                let noise_have = tensor_key
                    .0
                    .noise_stats(
                        module,
                        row,
                        col,
                        &sk_tensor.data.to_ref(),
                        &sk_prepared,
                        &mut scratch.borrow(),
                    )
                    .std()
                    .log2();
                assert!(noise_have <= max_noise, "noise_have: {noise_have} > max_noise: {max_noise}")
            }
        }
    }
}
