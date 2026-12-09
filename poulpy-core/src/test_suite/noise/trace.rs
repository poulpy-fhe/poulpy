use poulpy_hal::AlignedBuf;
use std::collections::HashMap;

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAddAssign, VecZnxAutomorphism, VecZnxNormalizeAssign, VecZnxSubAssign},
    layouts::{
        CyclotomicOrder, GaloisElement, Module, Ring, ScratchOwned, Standard, VecZnxToBackendMut, VecZnxToBackendRef, ZnxViewMut,
    },
    source::Source,
    test_suite::{TestParams, vec_znx_backend_mut, vec_znx_backend_ref},
};

use crate::api::GLWESecretSampling;
use crate::test_suite::noise::glwe_decrypt_checked;
use crate::test_suite::poisoned_scratch;
use crate::{
    GLWEAutomorphismKeyEncryptSk, GLWEDecrypt, GLWEEncryptSk, GLWETrace, Noise,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory},
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        GLWE, GLWEAlloc, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWELayout, GLWEPlaintext,
        GLWEPlaintextAlloc, GLWESecret, GLWESecretAlloc, LWEInfos,
        prepared::{GLWEAutomorphismKeyPrepared, GLWESecretPrepared},
    },
    noise::GGLWENoiseModel,
    test_suite::noise::{
        download_glwe_plaintext, upload_glwe, upload_glwe_automorphism_key, upload_glwe_plaintext, upload_glwe_secret,
    },
};

pub fn test_glwe_trace_assign<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWETrace<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWEAutomorphismKeyEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyPreparedFactory<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxSubAssign<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let out_base2k: usize = base2k;
    let key_base2k: usize = base2k - 1;
    let k: usize = 4 * base2k + 1;

    for rank in 1_usize..3 {
        let n: usize = module.n();

        let dsize: usize = 1;
        let dnum: usize = k.div_ceil(key_base2k * dsize);
        let k_aux: usize = dsize * key_base2k + module.log_n();

        let glwe_out_infos = GLWELayout {
            n: n.into(),
            base2k: out_base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };

        let key_infos = GLWEAutomorphismKeyLayout {
            n: n.into(),
            base2k: key_base2k.into(),
            dnum: dnum.into(),
            k_aux: k_aux.into(),
            rank: rank.into(),
            k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
        };

        let glwe_out_template: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_out_infos);
        let pt_template: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg>;

        let mut source_xs: Source = Source::new([0u8; 32]);
        let mut source_xe: Source = Source::new([0u8; 32]);
        let mut source_xa: Source = Source::new([0u8; 32]);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            (module).glwe_encrypt_sk_tmp_bytes(&glwe_out_infos)
                | (module).glwe_decrypt_tmp_bytes(&glwe_out_infos)
                | (module).glwe_automorphism_key_encrypt_sk_tmp_bytes(&key_infos)
                | module.glwe_automorphism_key_prepare_tmp_bytes(&key_infos),
        );

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&glwe_out_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        let sk_backend = upload_glwe_secret(module, &sk);

        let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut sk_dft, &sk_backend);

        let mut data_want: Vec<i64> = vec![0i64; n];

        data_want.iter_mut().for_each(|x| *x = source_xa.next_i64() & 0xFF);

        pt_want = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        for j in 0..pt_want.data.size() {
            pt_want.data.at_mut(0, j).fill(0);
        }
        pt_want.data.at_mut(0, 0)[0] = data_want[0];
        let pt_input = upload_glwe_plaintext(module, &pt_want);

        let mut glwe_out = upload_glwe(module, &glwe_out_template);
        module.glwe_encrypt_sk(
            &mut glwe_out,
            &pt_input,
            &sk_dft,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );

        // The conjugate-invariant ring is fixed by the conjugation: its trace starts at level 1.
        let first = usize::from(Rg::CYCLOTOMIC_ORDER_FACTOR != Standard::CYCLOTOMIC_ORDER_FACTOR);
        let levels = first..module.cyclotomic_order::<Rg>().ilog2() as usize - 1;
        let mut auto_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg>> = HashMap::new();
        let gal_els: Vec<i64> = module.glwe_trace_galois_elements(module.n().into(), levels.clone(), false);
        let tmp_template: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
            module.glwe_automorphism_key_alloc_from_infos(&key_infos);
        gal_els.iter().for_each(|gal_el| {
            let mut tmp = upload_glwe_automorphism_key(module, &tmp_template);
            module.glwe_automorphism_key_encrypt_sk(
                &mut tmp,
                *gal_el,
                &sk_backend,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
            );
            let mut atk_prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg> =
                module.glwe_automorphism_key_prepared_alloc_from_infos(&tmp);
            module.glwe_automorphism_key_prepare(&mut atk_prepared, &tmp, &mut scratch.borrow());
            auto_keys.insert(*gal_el, atk_prepared);
        });

        module.glwe_trace_assign(
            &mut glwe_out,
            levels,
            false,
            true,
            &auto_keys,
            &mut poisoned_scratch::<BE>(module.glwe_trace_assign_tmp_bytes(&glwe_out_infos, &key_infos)).borrow(),
        );
        let mut pt_have_backend = upload_glwe_plaintext(module, &pt_template);
        glwe_decrypt_checked(module, &glwe_out, &mut pt_have_backend, &sk_dft, &mut scratch.borrow());
        let pt_have: GLWEPlaintext<AlignedBuf, BE::ZnxWord, Rg> = download_glwe_plaintext(module, &pt_have_backend);

        {
            let mut pt_want_data =
                <poulpy_hal::layouts::VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendMut<BE, Rg>>::to_backend_mut(
                    &mut pt_want.data,
                );
            let pt_have_data =
                <poulpy_hal::layouts::VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendRef<BE, Rg>>::to_backend_ref(
                    &pt_have.data,
                );
            module.vec_znx_sub_assign(&mut pt_want_data, 0, &pt_have_data, 0);
        }
        let mut pt_noise = upload_glwe_plaintext(module, &pt_want);
        module.vec_znx_normalize_assign(
            pt_noise.base2k().as_usize(),
            pt_noise.data.size() * pt_noise.base2k().as_usize(),
            0,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_noise.data),
            0,
            &mut scratch.borrow(),
        );
        pt_want = download_glwe_plaintext(module, &pt_noise);

        let noise_have: f64 = pt_want.stats().std().log2();

        let mut noise_want: f64 = key_infos.var_noise_keyswitch(
            &glwe_out_infos,
            &glwe_out_infos,
            0.5,
            0.5,
            DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
            DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
            0.0,
        );
        // Residue left by the decomposition of the mask, folded against the secret.
        let weight: f64 = Rg::product_moments(n).weight;
        noise_want += weight / 12.0 * 0.5 * rank as f64 * (-2.0 * (k) as f64).exp2();
        // Each rotation halves the running sum with `glwe_rsh_assign(1)`, which rounds
        // at precision `k`: one uniform rounding of variance `2^-2k / 12` on the
        // body and on each mask polynomial, the latter folded against the
        // secret. Later halvings shrink the earlier roundings, so the geometric
        // sum over the rotations is bounded by `4/3` of one step.
        noise_want += 4.0 / 3.0 * (1.0 + weight * 0.5 * rank as f64) / 12.0 * (-2.0 * (k) as f64).exp2();
        noise_want = noise_want.sqrt().log2();

        // The model is an upper bound, so only the upper side is asserted.
        let noise_max: f64 = noise_want + 1.0;
        assert!(noise_have <= noise_max, "noise_have: {noise_have} > noise_max: {noise_max}");
    }
}

/// The summed trace over a window of levels, forward and reversed, decrypts to the same doublings applied to the
/// plaintext, `x <- x + phi(x)` per visited level, within `2^levels` times the noise of one key switch, on either ring.
/// The forward elements are the conjugation on the standard ring, then `5^(2^(i-1))`, and the reversed ones their
/// inverses, visited from the last level down.
pub fn test_glwe_trace_sum<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWETrace<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWEAutomorphismKeyEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyPreparedFactory<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxAutomorphism<BE, Rg>
        + VecZnxAddAssign<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxSubAssign<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let key_base2k: usize = base2k - 1;
    let k: usize = 4 * base2k + 1;
    let n: usize = module.n();
    let log_n = module.log_n();
    let order = module.cyclotomic_order::<Rg>();
    // The conjugate-invariant ring is fixed by the conjugation: its trace starts at level 1.
    let first = usize::from(Rg::CYCLOTOMIC_ORDER_FACTOR != Standard::CYCLOTOMIC_ORDER_FACTOR);
    let end = order.ilog2() as usize - 1;

    let forward = module.glwe_trace_galois_elements(n.into(), first..end, false);
    let reversed = module.glwe_trace_galois_elements(n.into(), first..end, true);
    for (level, &element) in (first..end).zip(&forward) {
        let want = if level == 0 {
            -1
        } else {
            module.galois_element::<Rg>(1 << (level - 1))
        };
        assert_eq!(element, want, "level {level}");
    }
    for (f, r) in forward.iter().rev().zip(&reversed) {
        assert_eq!(
            (f * r).rem_euclid(order),
            1,
            "reverse visits the inverses from the last level down"
        );
    }

    let glwe_infos = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: k.into(),
        rank: 1usize.into(),
    };
    let dnum: usize = k.div_ceil(key_base2k);
    let key_infos = GLWEAutomorphismKeyLayout {
        n: n.into(),
        base2k: key_base2k.into(),
        dnum: dnum.into(),
        k_aux: (key_base2k + log_n).into(),
        rank: 1usize.into(),
        k_digit: crate::layouts::k_digit_of(key_base2k, 1usize),
    };
    let mut source_xs: Source = Source::new([1u8; 32]);
    let mut source_xe: Source = Source::new([2u8; 32]);
    let mut source_xa: Source = Source::new([3u8; 32]);
    let mut source_pt: Source = Source::new([4u8; 32]);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .glwe_encrypt_sk_tmp_bytes(&glwe_infos)
            .max(module.glwe_decrypt_tmp_bytes(&glwe_infos))
            .max(module.glwe_automorphism_key_encrypt_sk_tmp_bytes(&key_infos)),
    );
    let trace_bytes = module.glwe_trace_assign_tmp_bytes(&glwe_infos, &key_infos);

    let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&glwe_infos);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
    let sk_backend = upload_glwe_secret(module, &sk);
    let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
    module.glwe_secret_prepare(&mut sk_dft, &sk_backend);

    let mut auto_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg>> = HashMap::new();
    let key_template: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
        module.glwe_automorphism_key_alloc_from_infos(&key_infos);
    for &gal_el in forward.iter().chain(&reversed) {
        if auto_keys.contains_key(&gal_el) {
            continue;
        }
        let mut key = upload_glwe_automorphism_key(module, &key_template);
        module.glwe_automorphism_key_encrypt_sk(
            &mut key,
            gal_el,
            &sk_backend,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );
        let mut prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_automorphism_key_prepared_alloc_from_infos(&key);
        module.glwe_automorphism_key_prepare(&mut prepared, &key, &mut scratch.borrow());
        auto_keys.insert(gal_el, prepared);
    }

    let pt_template: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
    let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
    for j in 0..pt.data.size() {
        pt.data.at_mut(0, j).fill(0);
    }
    pt.data.at_mut(0, 0).iter_mut().for_each(|x| *x = source_pt.next_i64() & 0xF);

    for (levels, reverse) in [(1..3, false), (1..3, true), (2..end, false), (first..end, true)] {
        let label = format!("levels={levels:?} reverse={reverse}");
        let mut want = upload_glwe_plaintext(module, &pt);
        let mut conjugate = upload_glwe_plaintext(module, &pt_template);
        for gal_el in module.glwe_trace_galois_elements(module.n().into(), levels.clone(), reverse) {
            module.vec_znx_automorphism(
                gal_el,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut conjugate.data),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&want.data),
                0,
            );
            module.vec_znx_add_assign(
                &mut vec_znx_backend_mut::<BE, Rg>(&mut want.data),
                0,
                &vec_znx_backend_ref::<BE, Rg>(&conjugate.data),
                0,
            );
        }

        let mut ct = upload_glwe(module, &module.glwe_alloc_from_infos(&glwe_infos));
        module.glwe_encrypt_sk(
            &mut ct,
            &upload_glwe_plaintext(module, &pt),
            &sk_dft,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        module.glwe_trace_assign(
            &mut ct,
            levels.clone(),
            reverse,
            false,
            &auto_keys,
            &mut crate::test_suite::poisoned_scratch::<BE>(trace_bytes).borrow(),
        );
        let mut have = upload_glwe_plaintext(module, &pt_template);
        glwe_decrypt_checked(module, &ct, &mut have, &sk_dft, &mut scratch.borrow());

        module.vec_znx_sub_assign(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut want.data),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&have.data),
            0,
        );
        module.vec_znx_normalize_assign(
            base2k,
            want.data.size() * base2k,
            0,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut want.data),
            0,
            &mut scratch.borrow(),
        );
        let noise_have: f64 = download_glwe_plaintext(module, &want).stats().std().log2();

        let mut var_level: f64 = key_infos.var_noise_keyswitch(
            &glwe_infos,
            &glwe_infos,
            0.5,
            0.5,
            DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
            DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
            0.0,
        );
        var_level += n as f64 * 1.0 / 12.0 * 0.5 * (-2.0 * k as f64).exp2();
        // Each level doubles the running noise and adds one key switch's.
        let noise_max: f64 = ((levels.len() as f64).exp2() * var_level).sqrt().log2() + 1.0;
        assert!(
            noise_have <= noise_max,
            "{label}: noise_have: {noise_have} > noise_max: {noise_max}"
        );
    }
}
