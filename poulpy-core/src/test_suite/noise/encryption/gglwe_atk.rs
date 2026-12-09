use poulpy_hal::AlignedBuf;
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAutomorphism, VecZnxFillUniformSource},
    layouts::{Backend, GaloisElement, Module, Ring, ScalarZnx, ScratchOwned},
    source::Source,
    test_suite::TestParams,
};

use crate::api::GLWESecretSampling;
use crate::test_suite::poisoned_scratch;
use crate::{
    GGLWEKeyswitch, GLWEAutomorphismKeyCompressedEncryptSk, GLWEAutomorphismKeyDecompress, GLWEAutomorphismKeyEncryptSk,
    GLWESwitchingKeyCompressedEncryptSk, GLWESwitchingKeyEncryptSk, Noise,
    api::GLWESecretPreparedFactory,
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        GGLWEInfos, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyCompressedAlloc, GLWEAutomorphismKeyLayout,
        GLWEInfos, GLWESecret, GLWESecretAlloc, LWEInfos, compressed::GLWEAutomorphismKeyCompressed,
        prepared::GLWESecretPrepared,
    },
    noise::GGLWENoise,
};

pub fn test_gglwe_automorphism_key_encrypt_sk<
    BE: crate::test_suite::noise::TestBackend<Rg> + Backend<OwnedBuf = AlignedBuf>,
    Rg: Ring,
>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEAutomorphismKeyEncryptSk<BE, Rg>
        + GGLWEKeyswitch<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESwitchingKeyEncryptSk<BE, Rg>
        + GLWESwitchingKeyCompressedEncryptSk<BE, Rg>
        + GGLWENoise<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + VecZnxAutomorphism<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k_ksk: usize = 4 * base2k + 1;
    let dsize: usize = k_ksk.div_ceil(base2k) - 1;
    for rank in 1_usize..3 {
        for di in 1..dsize + 1 {
            let n: usize = module.n();
            let dnum: usize = (k_ksk - di * base2k) / (di * base2k);

            let atk_infos = GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_aux: (di * base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(base2k, di),
                rank: rank.into(),
            };

            let mut atk: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.glwe_automorphism_key_alloc_from_infos(&atk_infos);

            let mut source_xs: Source = Source::new([0u8; 32]);
            let mut source_xe: Source = Source::new([0u8; 32]);
            let mut source_xa: Source = Source::new([0u8; 32]);

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.gglwe_noise_tmp_bytes(&atk_infos));

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&atk_infos);
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

            let p = -5;

            module.glwe_automorphism_key_encrypt_sk(
                &mut atk,
                p,
                &sk,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut poisoned_scratch::<BE>(module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&atk_infos)).borrow(),
            );

            let mut sk_out: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = sk.clone();
            let sk_backend = ScalarZnx::from_data(BE::from_host_bytes(sk.data().data.as_ref()), sk.data().n(), sk.data().cols());
            let mut sk_out_backend = ScalarZnx::from_data(
                BE::from_host_bytes(sk_out.data().data.as_ref()),
                sk_out.data().n(),
                sk_out.data().cols(),
            );
            {
                let sk_backend_as_vec = crate::test_suite::noise::scalar_znx_as_vec_znx_backend_ref::<BE, Rg>(&sk_backend);
                let mut sk_out_backend_as_vec =
                    crate::test_suite::noise::scalar_znx_as_vec_znx_backend_mut::<BE, Rg>(&mut sk_out_backend);
                for i in 0..atk.rank().into() {
                    module.vec_znx_automorphism(
                        module.galois_element_inv::<Rg>(p),
                        &mut sk_out_backend_as_vec,
                        i,
                        &sk_backend_as_vec,
                        i,
                    );
                }
            }
            BE::copy_to_host(&sk_out_backend.data, sk_out.data_mut().data.as_mut());
            let mut sk_out_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(sk_out.rank());
            module.glwe_secret_prepare(&mut sk_out_prepared, &sk_out);

            let max_noise: f64 = DEFAULT_SIGMA_XE.log2() - (atk_infos.k().as_usize() as f64) + 0.5;

            for row in 0..atk.dnum().as_usize() {
                for col in 0..atk.rank().as_usize() {
                    let noise_have = atk
                        .key
                        .noise_stats(module, row, col, &sk.data().to_ref(), &sk_out_prepared, &mut scratch.borrow())
                        .std()
                        .log2();
                    assert!(
                        noise_have <= max_noise,
                        "row:{row} col:{col} noise_have:{noise_have} > max_noise:{max_noise}",
                    );
                }
            }
        }
    }
}

pub fn test_gglwe_automorphism_key_compressed_encrypt_sk<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEAutomorphismKeyCompressedEncryptSk<BE, Rg>
        + GGLWEKeyswitch<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESwitchingKeyEncryptSk<BE, Rg>
        + GLWESwitchingKeyCompressedEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyDecompress<BE, Rg>
        + VecZnxAutomorphism<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + GGLWENoise<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k_ksk: usize = 4 * base2k + 1;
    let max_dsize: usize = k_ksk.div_ceil(base2k) - 1;
    for rank in 2_usize..3 {
        for dsize in 1..max_dsize + 1 {
            let n: usize = module.n();
            let dnum: usize = (k_ksk - dsize * base2k) / (dsize * base2k);

            let atk_infos = GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: base2k.into(),
                dnum: dnum.into(),
                k_aux: (dsize * base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(base2k, dsize),
                rank: rank.into(),
            };

            let mut atk_compressed: GLWEAutomorphismKeyCompressed<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.glwe_automorphism_key_compressed_alloc_from_infos(&atk_infos);

            let mut source_xs: Source = Source::new([0u8; 32]);
            let mut source_xe: Source = Source::new([0u8; 32]);

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.gglwe_noise_tmp_bytes(&atk_infos));

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&atk_infos);
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

            let p: i64 = -5;

            let seed_xa: [u8; 32] = [1u8; 32];

            module.glwe_automorphism_key_compressed_encrypt_sk(
                &mut atk_compressed,
                p,
                &sk,
                Noise::ENCRYPTION,
                seed_xa.into(),
                &mut source_xe,
                &mut poisoned_scratch::<BE>(module.glwe_automorphism_key_compressed_encrypt_sk_tmp_bytes(&atk_infos)).borrow(),
            );

            let mut sk_out: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = sk.clone();
            let sk_backend = ScalarZnx::from_data(BE::from_host_bytes(sk.data().data.as_ref()), sk.data().n(), sk.data().cols());
            let mut sk_out_backend = ScalarZnx::from_data(
                BE::from_host_bytes(sk_out.data().data.as_ref()),
                sk_out.data().n(),
                sk_out.data().cols(),
            );
            {
                let sk_backend_as_vec = crate::test_suite::noise::scalar_znx_as_vec_znx_backend_ref::<BE, Rg>(&sk_backend);
                let mut sk_out_backend_as_vec =
                    crate::test_suite::noise::scalar_znx_as_vec_znx_backend_mut::<BE, Rg>(&mut sk_out_backend);
                for i in 0..atk_compressed.rank().into() {
                    module.vec_znx_automorphism(
                        module.galois_element_inv::<Rg>(p),
                        &mut sk_out_backend_as_vec,
                        i,
                        &sk_backend_as_vec,
                        i,
                    );
                }
            }
            BE::copy_to_host(&sk_out_backend.data, sk_out.data_mut().data.as_mut());
            let mut sk_out_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(sk_out.rank());
            module.glwe_secret_prepare(&mut sk_out_prepared, &sk_out);

            let mut atk: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.glwe_automorphism_key_alloc_from_infos(&atk_infos);
            module.glwe_automorphism_key_decompress(&mut atk, &atk_compressed);

            let max_noise: f64 = DEFAULT_SIGMA_XE.log2() - (atk_infos.k().as_usize() as f64) + 0.5;

            for row in 0..atk.dnum().as_usize() {
                for col in 0..atk.rank().as_usize() {
                    let noise_have = atk
                        .key
                        .noise_stats(module, row, col, &sk.data().to_ref(), &sk_out_prepared, &mut scratch.borrow())
                        .std()
                        .log2();

                    assert!(
                        noise_have <= max_noise,
                        "row:{row} col:{col} noise_have:{noise_have} > max_noise:{max_noise}",
                    );
                }
            }
        }
    }
}
