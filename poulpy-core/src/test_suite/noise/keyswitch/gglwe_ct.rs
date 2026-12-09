use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, Ring, ScratchOwned},
    source::Source,
    test_suite::TestParams,
};

use crate::api::GLWESecretSampling;
use crate::layouts::prepared::GGLWEPreparedToBackendRef;
use crate::test_suite::poisoned_scratch;
use crate::{
    GGLWECopy, GGLWEKeyswitch, GGLWENoise, GLWESwitchingKeyEncryptSk, Noise,
    api::{GLWESecretPreparedFactory, GLWESwitchingKeyPreparedFactory},
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        GGLWEInfos, GLWESecret, GLWESecretAlloc, GLWESwitchingKey, GLWESwitchingKeyAlloc, GLWESwitchingKeyLayout, LWEInfos,
        prepared::{GLWESecretPrepared, GLWESwitchingKeyPrepared},
    },
    noise::GGLWENoiseModel,
};

pub fn test_gglwe_switching_key_keyswitch<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWESwitchingKeyEncryptSk<BE, Rg>
        + GGLWEKeyswitch<BE, Rg>
        + GLWESwitchingKeyPreparedFactory<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GGLWENoise<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let in_base2k: usize = base2k - 1;
    let key_base2k: usize = base2k;
    let out_base2k: usize = in_base2k; // MUST BE SAME
    let k_in: usize = 4 * in_base2k + 1;
    let max_dsize: usize = k_in.div_ceil(key_base2k);

    for rank_in_s0s1 in 1_usize..2 {
        for rank_out_s0s1 in 1_usize..3 {
            for rank_out_s1s2 in 1_usize..3 {
                for dsize in 1_usize..max_dsize + 1 {
                    let n: usize = module.n();
                    let dsize_in: usize = 1;
                    let dnum_in: usize = k_in / in_base2k;

                    let gglwe_s0s1_infos = GLWESwitchingKeyLayout {
                        n: n.into(),
                        base2k: in_base2k.into(),
                        dnum: dnum_in.into(),
                        k_aux: (dsize_in * in_base2k + module.log_n()).into(),
                        k_digit: crate::layouts::k_digit_of(in_base2k, dsize_in),
                        k_offset: crate::layouts::TorusPrecision(0),
                        rank_in: rank_in_s0s1.into(),
                        rank_out: rank_out_s0s1.into(),
                    };

                    // Decomposes the rows it switches whole, their guard included.
                    let dnum_ksk: usize = gglwe_s0s1_infos.k().as_usize().div_ceil(key_base2k * dsize);

                    let gglwe_s1s2_infos = GLWESwitchingKeyLayout {
                        n: n.into(),
                        base2k: key_base2k.into(),
                        dnum: dnum_ksk.into(),
                        k_aux: (dsize * key_base2k + module.log_n()).into(),
                        k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
                        k_offset: crate::layouts::TorusPrecision(0),
                        rank_in: rank_out_s0s1.into(),
                        rank_out: rank_out_s1s2.into(),
                    };

                    let gglwe_s0s2_infos: GLWESwitchingKeyLayout = GLWESwitchingKeyLayout {
                        n: n.into(),
                        base2k: out_base2k.into(),
                        dnum: dnum_in.into(),
                        k_aux: (dsize_in * out_base2k + module.log_n()).into(),
                        k_digit: crate::layouts::k_digit_of(out_base2k, dsize_in),
                        k_offset: crate::layouts::TorusPrecision(0),
                        rank_in: rank_in_s0s1.into(),
                        rank_out: rank_out_s1s2.into(),
                    };

                    let mut gglwe_s0s1: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                        module.glwe_switching_key_alloc_from_infos(&gglwe_s0s1_infos);
                    let mut gglwe_s1s2: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                        module.glwe_switching_key_alloc_from_infos(&gglwe_s1s2_infos);
                    let mut gglwe_s0s2: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                        module.glwe_switching_key_alloc_from_infos(&gglwe_s0s2_infos);

                    let mut source_xs: Source = Source::new([0u8; 32]);
                    let mut source_xe: Source = Source::new([0u8; 32]);
                    let mut source_xa: Source = Source::new([0u8; 32]);

                    let mut scratch_enc: ScratchOwned<BE> = ScratchOwned::alloc(
                        (module).glwe_switching_key_encrypt_sk_tmp_bytes(&gglwe_s0s1_infos)
                            | (module).glwe_switching_key_encrypt_sk_tmp_bytes(&gglwe_s1s2_infos)
                            | (module).glwe_switching_key_encrypt_sk_tmp_bytes(&gglwe_s0s2_infos),
                    );
                    let mut scratch_prep: ScratchOwned<BE> = ScratchOwned::alloc(
                        module.glwe_switching_key_prepare_tmp_bytes(&gglwe_s1s2_infos)
                            | module.gglwe_noise_tmp_bytes(&gglwe_s0s2_infos),
                    );

                    let mut sk0: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank_in_s0s1.into());
                    module.glwe_secret_fill_ternary_prob(&mut sk0, 0.5, &mut source_xs);

                    let mut sk1: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank_out_s0s1.into());
                    module.glwe_secret_fill_ternary_prob(&mut sk1, 0.5, &mut source_xs);

                    let mut sk2: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank_out_s1s2.into());
                    module.glwe_secret_fill_ternary_prob(&mut sk2, 0.5, &mut source_xs);

                    let mut sk2_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> =
                        module.glwe_secret_prepared_alloc(rank_out_s1s2.into());
                    module.glwe_secret_prepare(&mut sk2_prepared, &sk2);

                    // gglwe_{s1}(s0) = s0 -> s1
                    module.glwe_switching_key_encrypt_sk(
                        &mut gglwe_s0s1,
                        &sk0,
                        &sk1,
                        Noise::ENCRYPTION,
                        &mut source_xe,
                        &mut source_xa,
                        &mut scratch_enc.arena(),
                    );

                    // gglwe_{s2}(s1) -> s1 -> s2
                    module.glwe_switching_key_encrypt_sk(
                        &mut gglwe_s1s2,
                        &sk1,
                        &sk2,
                        Noise::ENCRYPTION,
                        &mut source_xe,
                        &mut source_xa,
                        &mut scratch_enc.arena(),
                    );

                    let mut gglwe_s1s2_prepared: GLWESwitchingKeyPrepared<BE::OwnedBuf, BE, Rg> =
                        module.glwe_switching_key_prepared_alloc_from_infos(&gglwe_s1s2);
                    module.glwe_switching_key_prepare(&mut gglwe_s1s2_prepared, &gglwe_s1s2, &mut scratch_prep.borrow());

                    // gglwe_{s1}(s0) (x) gglwe_{s2}(s1) = gglwe_{s2}(s0)
                    module.gglwe_keyswitch(
                        &mut gglwe_s0s2,
                        &gglwe_s0s1,
                        &gglwe_s1s2_prepared.to_backend_ref(),
                        &mut poisoned_scratch::<BE>(module.gglwe_keyswitch_tmp_bytes(
                            &gglwe_s0s2_infos,
                            &gglwe_s0s1_infos,
                            &gglwe_s1s2_infos,
                        ))
                        .borrow(),
                    );

                    let max_noise: f64 = gglwe_s1s2_infos.log2_std_noise_keyswitch(
                        &gglwe_s0s2_infos,
                        &gglwe_s0s1_infos,
                        0.5,
                        0.5,
                        DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                        DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                        0f64,
                    ) + 0.5;

                    for row in 0..gglwe_s0s2.dnum().as_usize() {
                        for col in 0..gglwe_s0s2.rank_in().as_usize() {
                            let noise_have: f64 = gglwe_s0s2
                                .key
                                .noise_stats(
                                    module,
                                    row,
                                    col,
                                    &sk0.data.to_ref(),
                                    &sk2_prepared,
                                    &mut scratch_prep.borrow(),
                                )
                                .std()
                                .log2();
                            assert!(noise_have <= max_noise, "noise_have: {noise_have} > max_noise: {max_noise}")
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn test_gglwe_switching_key_keyswitch_assign<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWESwitchingKeyEncryptSk<BE, Rg>
        + GGLWEKeyswitch<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GGLWENoise<BE, Rg>
        + GLWESwitchingKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let out_base2k: usize = base2k - 1;
    let key_base2k: usize = base2k;
    let k_out: usize = 4 * out_base2k + 1;
    let max_dsize: usize = k_out.div_ceil(key_base2k);

    for rank_in in 1_usize..3 {
        for rank_out in 1_usize..3 {
            for dsize in 1_usize..max_dsize + 1 {
                let n: usize = module.n();
                let dsize_in: usize = 1;

                let dnum_in: usize = k_out / out_base2k;

                let gglwe_s0s1_infos = GLWESwitchingKeyLayout {
                    n: n.into(),
                    base2k: out_base2k.into(),
                    dnum: dnum_in.into(),
                    k_aux: (dsize_in * out_base2k + module.log_n()).into(),
                    k_digit: crate::layouts::k_digit_of(out_base2k, dsize_in),
                    k_offset: crate::layouts::TorusPrecision(0),
                    rank_in: rank_in.into(),
                    rank_out: rank_out.into(),
                };

                // Decomposes the rows it switches whole, their guard included.
                let dnum_ksk: usize = gglwe_s0s1_infos.k().as_usize().div_ceil(key_base2k * dsize);

                let gglwe_s1s2_infos = GLWESwitchingKeyLayout {
                    n: n.into(),
                    base2k: key_base2k.into(),
                    dnum: dnum_ksk.into(),
                    k_aux: (dsize * key_base2k + module.log_n()).into(),
                    k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
                    k_offset: crate::layouts::TorusPrecision(0),
                    rank_in: rank_out.into(),
                    rank_out: rank_out.into(),
                };

                let mut gglwe_s0s1: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                    module.glwe_switching_key_alloc_from_infos(&gglwe_s0s1_infos);
                let mut gglwe_s1s2: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                    module.glwe_switching_key_alloc_from_infos(&gglwe_s1s2_infos);

                let mut source_xs: Source = Source::new([0u8; 32]);
                let mut source_xe: Source = Source::new([0u8; 32]);
                let mut source_xa: Source = Source::new([0u8; 32]);

                let mut scratch_enc: ScratchOwned<BE> = ScratchOwned::alloc(
                    (module).glwe_switching_key_encrypt_sk_tmp_bytes(&gglwe_s0s1_infos)
                        | (module).glwe_switching_key_encrypt_sk_tmp_bytes(&gglwe_s1s2_infos),
                );
                let mut scratch_prep: ScratchOwned<BE> = ScratchOwned::alloc(
                    module.glwe_switching_key_prepare_tmp_bytes(&gglwe_s1s2_infos)
                        | module.gglwe_noise_tmp_bytes(&gglwe_s0s1_infos),
                );

                println!(
                    "{} {} {}",
                    gglwe_s0s1_infos.base2k(),
                    gglwe_s0s1_infos.k(),
                    gglwe_s0s1_infos.size()
                );
                println!(
                    "{} {} {}",
                    gglwe_s1s2_infos.base2k(),
                    gglwe_s1s2_infos.k(),
                    gglwe_s1s2_infos.size()
                );
                println!(
                    "{}",
                    module.gglwe_keyswitch_tmp_bytes(&gglwe_s0s1_infos, &gglwe_s0s1_infos, &gglwe_s1s2_infos)
                );

                let var_xs: f64 = 0.5;

                let mut sk0: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank_in.into());
                module.glwe_secret_fill_ternary_prob(&mut sk0, var_xs, &mut source_xs);

                let mut sk1: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank_out.into());
                module.glwe_secret_fill_ternary_prob(&mut sk1, var_xs, &mut source_xs);

                let mut sk2: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank_out.into());
                module.glwe_secret_fill_ternary_prob(&mut sk2, var_xs, &mut source_xs);

                let mut sk2_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> =
                    module.glwe_secret_prepared_alloc(rank_out.into());
                module.glwe_secret_prepare(&mut sk2_prepared, &sk2);

                // gglwe_{s1}(s0) = s0 -> s1
                module.glwe_switching_key_encrypt_sk(
                    &mut gglwe_s0s1,
                    &sk0,
                    &sk1,
                    Noise::ENCRYPTION,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch_enc.arena(),
                );

                // gglwe_{s2}(s1) -> s1 -> s2
                module.glwe_switching_key_encrypt_sk(
                    &mut gglwe_s1s2,
                    &sk1,
                    &sk2,
                    Noise::ENCRYPTION,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch_enc.arena(),
                );

                let mut gglwe_s1s2_prepared: GLWESwitchingKeyPrepared<BE::OwnedBuf, BE, Rg> =
                    module.glwe_switching_key_prepared_alloc_from_infos(&gglwe_s1s2);
                module.glwe_switching_key_prepare(&mut gglwe_s1s2_prepared, &gglwe_s1s2, &mut scratch_prep.borrow());

                // gglwe_{s1}(s0) (x) gglwe_{s2}(s1) = gglwe_{s2}(s0)
                println!("{} {} {}", gglwe_s0s1.base2k(), gglwe_s0s1.k(), gglwe_s0s1.size());
                println!(
                    "{} {} {}",
                    gglwe_s1s2_prepared.base2k(),
                    gglwe_s1s2_prepared.k(),
                    gglwe_s1s2_prepared.size()
                );
                module.gglwe_keyswitch_assign(
                    &mut gglwe_s0s1,
                    &gglwe_s1s2_prepared.to_backend_ref(),
                    &mut poisoned_scratch::<BE>(module.gglwe_keyswitch_tmp_bytes(
                        &gglwe_s0s1_infos,
                        &gglwe_s0s1_infos,
                        &gglwe_s1s2_infos,
                    ))
                    .borrow(),
                );

                let gglwe_s0s2: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> = gglwe_s0s1;

                let max_noise: f64 = gglwe_s1s2_infos.log2_std_noise_keyswitch(
                    &gglwe_s0s1_infos,
                    &gglwe_s0s1_infos,
                    var_xs,
                    var_xs,
                    DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                    DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                    0f64,
                ) + 0.5;

                for row in 0..gglwe_s0s2.dnum().as_usize() {
                    for col in 0..gglwe_s0s2.rank_in().as_usize() {
                        let noise_have = gglwe_s0s2
                            .key
                            .noise_stats(
                                module,
                                row,
                                col,
                                &sk0.data.to_ref(),
                                &sk2_prepared,
                                &mut scratch_prep.borrow(),
                            )
                            .std()
                            .log2();
                        assert!(noise_have <= max_noise, "noise_have: {noise_have} > max_noise: {max_noise}")
                    }
                }
            }
        }
    }
}

/// A switching key switches a key of its own layout once `gglwe_copy` narrows
/// it into a key of fewer digits, which the key covers, in place: the rows
/// decrypt within the noise model of the copy's width.
pub fn test_gglwe_switching_key_keyswitch_own_layout<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWESwitchingKeyEncryptSk<BE, Rg>
        + GGLWEKeyswitch<BE, Rg>
        + GLWESwitchingKeyPreparedFactory<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GGLWECopy<BE, Rg>
        + GGLWENoise<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let n: usize = module.n();
    let dnum: usize = 4;
    for rank in 1_usize..3 {
        let layout = GLWESwitchingKeyLayout {
            n: n.into(),
            base2k: base2k.into(),
            dnum: dnum.into(),
            k_aux: (base2k + module.log_n()).into(),
            k_digit: crate::layouts::k_digit_of(base2k, 1_usize),
            k_offset: crate::layouts::TorusPrecision(0),
            rank_in: rank.into(),
            rank_out: rank.into(),
        };
        let at = |d: usize| GLWESwitchingKeyLayout {
            dnum: d.into(),
            ..layout
        };
        let max_input_k = layout.gglwe_layout().max_input_k();
        let digits: usize = (1..dnum).rev().find(|&d| at(d).k() <= max_input_k).unwrap();
        let res_layout = at(digits);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .glwe_switching_key_encrypt_sk_tmp_bytes(&layout)
                .max(module.glwe_switching_key_prepare_tmp_bytes(&layout))
                .max(module.gglwe_copy_tmp_bytes(&res_layout, &layout))
                .max(module.gglwe_noise_tmp_bytes(&res_layout)),
        );
        let mut source_xs: Source = Source::new([1u8; 32]);
        let mut source_xe: Source = Source::new([2u8; 32]);
        let mut source_xa: Source = Source::new([3u8; 32]);
        let mut sks: Vec<GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg>> =
            (0..3).map(|_| module.glwe_secret_alloc(rank.into())).collect();
        for sk in sks.iter_mut() {
            module.glwe_secret_fill_ternary_prob(sk, 0.5, &mut source_xs);
        }
        let mut sk2_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk2_prepared, &sks[2]);

        let mut s0s1: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_switching_key_alloc_from_infos(&layout);
        let mut s1s2: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_switching_key_alloc_from_infos(&layout);
        module.glwe_switching_key_encrypt_sk(
            &mut s0s1,
            &sks[0],
            &sks[1],
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.arena(),
        );
        module.glwe_switching_key_encrypt_sk(
            &mut s1s2,
            &sks[1],
            &sks[2],
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.arena(),
        );
        let mut s1s2_prepared: GLWESwitchingKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_switching_key_prepared_alloc_from_infos(&s1s2);
        module.glwe_switching_key_prepare(&mut s1s2_prepared, &s1s2, &mut scratch.borrow());

        let mut s0s2: GLWESwitchingKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_switching_key_alloc_from_infos(&res_layout);
        module.gglwe_copy(&mut s0s2, &s0s1, &mut scratch.borrow());
        module.gglwe_keyswitch_assign(
            &mut s0s2,
            &s1s2_prepared.to_backend_ref(),
            &mut poisoned_scratch::<BE>(module.gglwe_keyswitch_tmp_bytes(&res_layout, &res_layout, &layout)).borrow(),
        );

        let max_noise: f64 = layout.log2_std_noise_keyswitch(
            &res_layout,
            &res_layout,
            0.5,
            0.5,
            DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
            DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
            0f64,
        ) + 0.5;
        for row in 0..digits {
            for col in 0..rank {
                let noise_have: f64 = module
                    .gglwe_noise(&s0s2, row, col, &sks[0].data.to_ref(), &sk2_prepared, &mut scratch.borrow())
                    .std()
                    .log2();
                assert!(
                    noise_have <= max_noise,
                    "rank={rank}: noise_have: {noise_have} > max_noise: {max_noise}"
                );
            }
        }
    }
}
