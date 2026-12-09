use poulpy_hal::{
    api::{ScalarZnxFillDistribution, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAutomorphismAssign},
    layouts::{Module, ScalarZnx, ScratchOwned, Standard},
    source::Source,
    test_suite::TestParams,
};

use crate::Distribution;
use crate::api::GLWESecretSampling;
use crate::layouts::LWEInfos;
use crate::layouts::prepared::{GGLWEToGGSWKeyPreparedToBackendRef, GLWEAutomorphismKeyPreparedToBackendRef};
use crate::test_suite::poisoned_scratch;
use crate::{
    GGSWAutomorphism, GGSWEncryptSk, GGSWNoise, GLWEAutomorphismKeyEncryptSk, GLWETensorKeyEncryptSk, Noise,
    api::{GGLWEToGGSWKeyPreparedFactory, GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory},
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        GGSW, GGSWAlloc, GGSWInfos, GGSWLayout, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout,
        GLWEInfos, GLWESecret, GLWESecretAlloc, GLWETensorKey, GLWETensorKeyAlloc, GLWETensorKeyLayout,
        prepared::{GGLWEToGGSWKeyPrepared, GLWEAutomorphismKeyPrepared, GLWESecretPrepared},
    },
    noise::GGLWENoiseModel,
    test_suite::noise::{
        download_scalar_znx, upload_ggsw, upload_glwe_automorphism_key, upload_glwe_secret, upload_glwe_tensor_key,
        upload_scalar_znx,
    },
};
use poulpy_hal::test_suite::scalar_znx_backend_mut;

/// On standard-ring operands: the GGSW key-switch noise model it is bounded by takes the standard ring's product weight.
pub fn test_ggsw_automorphism<BE: crate::test_suite::noise::TestBackend>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GGSWEncryptSk<BE, Standard>
        + GLWEAutomorphismKeyEncryptSk<BE, Standard>
        + GLWEAutomorphismKeyPreparedFactory<BE, Standard>
        + GGSWAutomorphism<BE, Standard>
        + GGLWEToGGSWKeyPreparedFactory<BE, Standard>
        + GLWETensorKeyEncryptSk<BE, Standard>
        + GLWESecretPreparedFactory<BE, Standard>
        + VecZnxAutomorphismAssign<BE, Standard>
        + GGSWNoise<BE, Standard>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let in_base2k: usize = base2k - 1;
    let key_base2k: usize = base2k;
    let out_base2k: usize = in_base2k; // MUST BE SAME
    let k_in: usize = 4 * in_base2k + 1;
    let max_dsize: usize = k_in.div_ceil(key_base2k);

    let p: i64 = -5;
    for rank in 1_usize..3 {
        for dsize in 1..max_dsize + 1 {
            let n: usize = module.n();
            let dnum_in: usize = k_in / in_base2k;

            let dsize_in: usize = 1;

            let ggsw_in_layout = GGSWLayout {
                n: n.into(),
                base2k: in_base2k.into(),
                dnum: dnum_in.into(),
                k_aux: (dsize_in * in_base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(in_base2k, dsize_in),
                rank: rank.into(),
            };

            let ggsw_out_layout = GGSWLayout {
                n: n.into(),
                base2k: out_base2k.into(),
                dnum: dnum_in.into(),
                k_aux: (dsize_in * out_base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(out_base2k, dsize_in),
                rank: rank.into(),
            };

            // Decomposes the rows it switches whole, their guard included.
            let dnum_ksk: usize = ggsw_in_layout
                .k()
                .max(ggsw_out_layout.k())
                .as_usize()
                .div_ceil(key_base2k * dsize);

            let tsk_layout = GLWETensorKeyLayout {
                n: n.into(),
                base2k: key_base2k.into(),
                dnum: dnum_ksk.into(),
                k_aux: (dsize * key_base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
                rank: rank.into(),
            };

            let auto_key_layout = GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: key_base2k.into(),
                dnum: dnum_ksk.into(),
                k_aux: (dsize * key_base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
                rank: rank.into(),
            };

            let ct_in_template: GGSW<BE::OwnedBuf, BE::ZnxWord, Standard> = module.ggsw_alloc_from_infos(&ggsw_in_layout);
            let ct_out_template: GGSW<BE::OwnedBuf, BE::ZnxWord, Standard> = module.ggsw_alloc_from_infos(&ggsw_out_layout);
            let tsk_template: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Standard> =
                module.glwe_tensor_key_alloc_from_infos(&tsk_layout);
            let auto_key_template: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Standard> =
                module.glwe_automorphism_key_alloc_from_infos(&auto_key_layout);
            let mut pt_scalar: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Standard> = module.scalar_znx_alloc(module.n(), 1);

            let mut source_xs: Source = Source::new([0u8; 32]);
            let mut source_xe: Source = Source::new([0u8; 32]);
            let mut source_xa: Source = Source::new([0u8; 32]);

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                (module).ggsw_encrypt_sk_tmp_bytes(&ggsw_in_layout)
                    | (module).glwe_automorphism_key_encrypt_sk_tmp_bytes(&auto_key_layout)
                    | (module).glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_layout)
                    | module.glwe_automorphism_key_prepare_tmp_bytes(&auto_key_layout)
                    | module.gglwe_to_ggsw_key_prepare_tmp_bytes(&tsk_layout)
                    | module.ggsw_noise_tmp_bytes(&ggsw_out_layout),
            );

            let var_xs: f64 = 0.5;

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_secret_alloc_from_infos(&ct_out_template);
            module.glwe_secret_fill_ternary_prob(&mut sk, var_xs, &mut source_xs);
            let sk_backend = upload_glwe_secret(module, &sk);

            let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Standard> =
                module.glwe_secret_prepared_alloc_from_infos(&sk);
            module.glwe_secret_prepare(&mut sk_prepared, &sk_backend);

            let mut auto_key = upload_glwe_automorphism_key(module, &auto_key_template);
            let mut tsk = upload_glwe_tensor_key(module, &tsk_template);

            module.glwe_automorphism_key_encrypt_sk(
                &mut auto_key,
                p,
                &sk_backend,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
            );
            module.glwe_tensor_key_encrypt_sk(
                &mut tsk,
                &sk_backend,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
            );

            module.scalar_znx_fill_distribution(
                &mut scalar_znx_backend_mut::<BE, Standard>(&mut pt_scalar),
                0,
                Distribution::TernaryFixed(n),
                &source_xs.new_private_seed(),
            );
            let mut pt_scalar_backend = upload_scalar_znx::<BE, Standard>(&pt_scalar);
            let mut ct_in = upload_ggsw(module, &ct_in_template);

            module.ggsw_encrypt_sk(
                &mut ct_in,
                &pt_scalar_backend,
                &sk_prepared,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut scratch.borrow(),
            );

            let mut auto_key_prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Standard> =
                module.glwe_automorphism_key_prepared_alloc_from_infos(&auto_key_layout);
            module.glwe_automorphism_key_prepare(&mut auto_key_prepared, &auto_key, &mut scratch.borrow());

            let mut tsk_prepared: GGLWEToGGSWKeyPrepared<BE::OwnedBuf, BE, Standard> =
                module.gglwe_to_ggsw_key_prepared_alloc_from_infos(&tsk);
            module.gglwe_to_ggsw_key_prepare(&mut tsk_prepared, &tsk, &mut scratch.borrow());

            let mut ct_out = upload_ggsw(module, &ct_out_template);
            module.ggsw_automorphism(
                &mut ct_out,
                &ct_in,
                &auto_key_prepared.to_backend_ref(),
                &tsk_prepared.to_backend_ref(),
                &mut poisoned_scratch::<BE>(module.ggsw_automorphism_tmp_bytes(
                    &ggsw_out_layout,
                    &ggsw_in_layout,
                    &auto_key_layout,
                    &tsk_layout,
                ))
                .borrow(),
            );

            {
                let mut pt_scalar_backend_as_vec =
                    crate::test_suite::noise::scalar_znx_as_vec_znx_backend_mut::<BE, Standard>(&mut pt_scalar_backend);
                module.vec_znx_automorphism_assign(p, &mut pt_scalar_backend_as_vec, 0, &mut scratch.borrow());
            }
            let pt_scalar_noise = download_scalar_znx::<BE, Standard>(&pt_scalar_backend);

            let max_noise = |col_j: usize| -> f64 {
                auto_key_layout.log2_std_noise_ggsw_keyswitch(
                    &tsk_layout,
                    col_j,
                    &ggsw_in_layout,
                    &ggsw_out_layout,
                    var_xs,
                    var_xs,
                    DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                    DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                    0f64,
                ) + 0.5
            };

            for row in 0..ct_out_template.dnum().as_usize() {
                for col in 0..ct_out_template.rank().as_usize() + 1 {
                    let noise = ct_out
                        .noise_stats(
                            module,
                            row,
                            col,
                            &pt_scalar_noise.to_ref(),
                            &sk_prepared,
                            &mut scratch.borrow(),
                        )
                        .std()
                        .log2();
                    let max_noise = max_noise(col);
                    assert!(noise <= max_noise, "noise: {noise} > max_noise: {max_noise}")
                }
            }
        }
    }
}

/// On standard-ring operands: the GGSW key-switch noise model it is bounded by takes the standard ring's product weight.
#[allow(clippy::too_many_arguments)]
pub fn test_ggsw_automorphism_assign<BE: crate::test_suite::noise::TestBackend>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GGSWEncryptSk<BE, Standard>
        + GLWEAutomorphismKeyEncryptSk<BE, Standard>
        + GLWEAutomorphismKeyPreparedFactory<BE, Standard>
        + GGSWAutomorphism<BE, Standard>
        + GGLWEToGGSWKeyPreparedFactory<BE, Standard>
        + GLWETensorKeyEncryptSk<BE, Standard>
        + GLWESecretPreparedFactory<BE, Standard>
        + VecZnxAutomorphismAssign<BE, Standard>
        + GGSWNoise<BE, Standard>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let out_base2k: usize = base2k - 1;
    let key_base2k: usize = base2k;
    let k_out: usize = 4 * out_base2k + 1;
    let max_dsize: usize = k_out.div_ceil(key_base2k);

    let p: i64 = -1;
    for rank in 1_usize..3 {
        for dsize in 1..max_dsize + 1 {
            let n: usize = module.n();
            let dnum_in: usize = k_out / out_base2k;
            let dsize_in: usize = 1;

            let ggsw_out_layout = GGSWLayout {
                n: n.into(),
                base2k: out_base2k.into(),
                dnum: dnum_in.into(),
                k_aux: (dsize_in * out_base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(out_base2k, dsize_in),
                rank: rank.into(),
            };

            // Decomposes the rows it switches whole, their guard included.
            let dnum_ksk: usize = ggsw_out_layout.k().as_usize().div_ceil(key_base2k * dsize);

            let tsk_layout = GLWETensorKeyLayout {
                n: n.into(),
                base2k: key_base2k.into(),
                dnum: dnum_ksk.into(),
                k_aux: (dsize * key_base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
                rank: rank.into(),
            };

            let auto_key_layout = GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: key_base2k.into(),
                dnum: dnum_ksk.into(),
                k_aux: (dsize * key_base2k + module.log_n()).into(),
                k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
                rank: rank.into(),
            };

            let ct_template: GGSW<BE::OwnedBuf, BE::ZnxWord, Standard> = module.ggsw_alloc_from_infos(&ggsw_out_layout);
            let tsk_template: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Standard> =
                module.glwe_tensor_key_alloc_from_infos(&tsk_layout);
            let auto_key_template: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Standard> =
                module.glwe_automorphism_key_alloc_from_infos(&auto_key_layout);
            let mut pt_scalar: ScalarZnx<BE::OwnedBuf, BE::ZnxWord, Standard> = module.scalar_znx_alloc(module.n(), 1);

            let mut source_xs: Source = Source::new([0u8; 32]);
            let mut source_xe: Source = Source::new([0u8; 32]);
            let mut source_xa: Source = Source::new([0u8; 32]);

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                (module).ggsw_encrypt_sk_tmp_bytes(&ggsw_out_layout)
                    | (module).glwe_automorphism_key_encrypt_sk_tmp_bytes(&auto_key_layout)
                    | (module).glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_layout)
                    | module.glwe_automorphism_key_prepare_tmp_bytes(&auto_key_layout)
                    | module.gglwe_to_ggsw_key_prepare_tmp_bytes(&tsk_layout)
                    | module.ggsw_noise_tmp_bytes(&ggsw_out_layout),
            );

            let var_xs: f64 = 0.5;

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_secret_alloc_from_infos(&ct_template);
            module.glwe_secret_fill_ternary_prob(&mut sk, var_xs, &mut source_xs);
            let sk_backend = upload_glwe_secret(module, &sk);

            let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Standard> =
                module.glwe_secret_prepared_alloc_from_infos(&sk);
            module.glwe_secret_prepare(&mut sk_prepared, &sk_backend);

            let mut auto_key = upload_glwe_automorphism_key(module, &auto_key_template);
            let mut tsk = upload_glwe_tensor_key(module, &tsk_template);

            module.glwe_automorphism_key_encrypt_sk(
                &mut auto_key,
                p,
                &sk_backend,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
            );
            module.glwe_tensor_key_encrypt_sk(
                &mut tsk,
                &sk_backend,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
            );

            module.scalar_znx_fill_distribution(
                &mut scalar_znx_backend_mut::<BE, Standard>(&mut pt_scalar),
                0,
                Distribution::TernaryFixed(n),
                &source_xs.new_private_seed(),
            );
            let mut pt_scalar_backend = upload_scalar_znx::<BE, Standard>(&pt_scalar);
            let mut ct = upload_ggsw(module, &ct_template);

            module.ggsw_encrypt_sk(
                &mut ct,
                &pt_scalar_backend,
                &sk_prepared,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut scratch.borrow(),
            );

            let mut auto_key_prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Standard> =
                module.glwe_automorphism_key_prepared_alloc_from_infos(&auto_key_layout);
            module.glwe_automorphism_key_prepare(&mut auto_key_prepared, &auto_key, &mut scratch.borrow());

            let mut tsk_prepared: GGLWEToGGSWKeyPrepared<BE::OwnedBuf, BE, Standard> =
                module.gglwe_to_ggsw_key_prepared_alloc_from_infos(&tsk);
            module.gglwe_to_ggsw_key_prepare(&mut tsk_prepared, &tsk, &mut scratch.borrow());

            module.ggsw_automorphism_assign(
                &mut ct,
                &auto_key_prepared.to_backend_ref(),
                &tsk_prepared.to_backend_ref(),
                &mut poisoned_scratch::<BE>(module.ggsw_automorphism_tmp_bytes(
                    &ggsw_out_layout,
                    &ggsw_out_layout,
                    &auto_key_layout,
                    &tsk_layout,
                ))
                .borrow(),
            );

            {
                let mut pt_scalar_backend_as_vec =
                    crate::test_suite::noise::scalar_znx_as_vec_znx_backend_mut::<BE, Standard>(&mut pt_scalar_backend);
                module.vec_znx_automorphism_assign(p, &mut pt_scalar_backend_as_vec, 0, &mut scratch.borrow());
            }
            let pt_scalar_noise = download_scalar_znx::<BE, Standard>(&pt_scalar_backend);

            let max_noise = |col_j: usize| -> f64 {
                auto_key_layout.log2_std_noise_ggsw_keyswitch(
                    &tsk_layout,
                    col_j,
                    &ggsw_out_layout,
                    &ggsw_out_layout,
                    var_xs,
                    var_xs,
                    DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                    DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                    0f64,
                ) + 4.0
            };

            for row in 0..ct.dnum().as_usize() {
                for col in 0..ct.rank().as_usize() + 1 {
                    let noise_have: f64 = ct
                        .noise_stats(
                            module,
                            row,
                            col,
                            &pt_scalar_noise.to_ref(),
                            &sk_prepared,
                            &mut scratch.borrow(),
                        )
                        .std()
                        .log2();
                    let noise_max: f64 = max_noise(col);
                    assert!(noise_have <= noise_max, "noise_have:{noise_have} > noise_max:{noise_max}")
                }
            }
        }
    }
}
