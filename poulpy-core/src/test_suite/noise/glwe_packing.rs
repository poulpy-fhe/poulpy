use std::collections::HashMap;

use itertools::Itertools;
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Module, ScratchOwned},
    source::Source,
    test_suite::TestParams,
};

use crate::api::GLWESecretSampling;
use crate::test_suite::noise::glwe_noise_checked;
use crate::test_suite::poisoned_scratch;
use crate::{
    GLWEAutomorphismKeyEncryptSk, GLWEDecrypt, GLWEEncryptSk, GLWENoise, GLWEPack, GLWERotate, GLWESub,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory},
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        GLWE, GLWEAlloc, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWELayout, GLWEPlaintext,
        GLWEPlaintextAlloc, GLWESecret, GLWESecretAlloc,
        prepared::{GLWEAutomorphismKeyPrepared, GLWESecretPrepared},
    },
    noise::GGLWENoiseModel,
};

pub fn test_glwe_packing<BE: crate::test_suite::noise::TestBackend + crate::oep::GLWEPackImpl>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWEPack<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWESub<BE>
        + GLWEDecrypt<BE>
        + GLWERotate<BE>
        + GLWENoise<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let mut source_xs: Source = module.source([0u8; 32]);
    let mut source_xe: Source = module.source([0u8; 32]);
    let mut source_xa: Source = module.source([0u8; 32]);

    let n: usize = module.n();
    let base2k: usize = params.base2k;
    let out_base2k: usize = base2k - 1;
    let key_base2k: usize = base2k;
    let k_ct: usize = 4 * base2k + 1;
    let pt_k: usize = 2 * base2k + 1;
    let rank: usize = 3;
    let dsize: usize = 1;

    let dnum: usize = k_ct.div_ceil(key_base2k * dsize);

    let glwe_out_infos = GLWELayout {
        n: n.into(),
        base2k: out_base2k.into(),
        k: k_ct.into(),
        rank: rank.into(),
    };

    let key_infos = GLWEAutomorphismKeyLayout {
        n: n.into(),
        base2k: key_base2k.into(),
        dnum: dnum.into(),
        k_aux: (dsize * key_base2k + module.log_n()).into(),
        rank: rank.into(),
        k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
    };

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        (module)
            .glwe_encrypt_sk_tmp_bytes(&glwe_out_infos)
            .max((module).glwe_automorphism_key_encrypt_sk_tmp_bytes(&key_infos))
            .max(module.glwe_automorphism_key_prepare_tmp_bytes(&key_infos))
            .max(module.glwe_noise_tmp_bytes(&glwe_out_infos)),
    );

    let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord> = module.glwe_secret_alloc_from_infos(&glwe_out_infos);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

    let mut sk_prep: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc_from_infos(&sk);
    module.glwe_secret_prepare(&mut sk_prep, &sk);

    let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
    let mut data: Vec<i64> = vec![0i64; n];
    data.iter_mut().enumerate().for_each(|(i, x)| {
        *x = i as i64;
    });

    pt.encode_vec_i64(&data, pt_k.into());

    let gal_els: Vec<i64> = module.glwe_pack_galois_elements(glwe_out_infos.n);

    let mut auto_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE>> = HashMap::new();
    let mut tmp: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord> = module.glwe_automorphism_key_alloc_from_infos(&key_infos);
    gal_els.iter().for_each(|gal_el| {
        module.glwe_automorphism_key_encrypt_sk(
            &mut tmp,
            *gal_el,
            &sk,
            &mut source_xe,
            &mut source_xa,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );
        let mut atk_prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE> =
            module.glwe_automorphism_key_prepared_alloc_from_infos(&tmp);
        module.glwe_automorphism_key_prepare(&mut atk_prepared, &tmp, &mut scratch.borrow());
        auto_keys.insert(*gal_el, atk_prepared);
    });

    // Each level switches a key once and rounds three times at `k_ct`: two halvings and a normalization.
    let var_key: f64 = DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE;
    let ulp2: f64 = (-2.0 * k_ct as f64).exp2();
    let var_level: f64 = key_infos.var_noise_keyswitch(&glwe_out_infos, &glwe_out_infos, 0.5, 0.5, 0.0, var_key, var_key)
        + 3.0 * (1.0 + (rank * n) as f64 * 0.5) / 12.0 * ulp2;
    let noise_max: f64 = 0.5 * (var_key * ulp2 + module.log_n() as f64 * var_level).log2() + 1.0;

    // Every slot, slots whose pair is absent at some level, and single slots of the upper half.
    for slots in [
        (0..n).collect_vec(),
        (0..n).step_by(5).collect_vec(),
        vec![n / 2],
        vec![n - 1],
    ] {
        let mut cts = slots
            .iter()
            .map(|&slot| {
                let mut pt_slot: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> =
                    module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
                module.glwe_rotate(-(slot as i64), &mut pt_slot, &pt);
                let mut ct = module.glwe_alloc_from_infos(&glwe_out_infos);
                module.glwe_encrypt_sk(
                    &mut ct,
                    &pt_slot,
                    &sk_prep,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch.borrow(),
                );
                ct
            })
            .collect_vec();
        let cts_map: HashMap<usize, &mut GLWE<BE::OwnedBuf, BE::ZnxWord>> = slots.iter().copied().zip(cts.iter_mut()).collect();

        let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord> = module.glwe_alloc_from_infos(&glwe_out_infos);
        module.glwe_pack(
            &mut res,
            cts_map,
            0,
            &auto_keys,
            &mut poisoned_scratch::<BE>(module.glwe_pack_tmp_bytes(&glwe_out_infos, &glwe_out_infos, &key_infos)).borrow(),
        );

        let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        let mut data_want: Vec<i64> = vec![0i64; n];
        slots.iter().for_each(|&slot| data_want[slot] = data[slot]);
        pt_want.encode_vec_i64(&data_want, pt_k.into());

        let noise_have: f64 = glwe_noise_checked(module, &res, &pt_want, &sk_prep, &mut scratch.borrow())
            .std()
            .log2();
        assert!(
            noise_have <= noise_max,
            "{} slots from {}: noise_have {noise_have} > noise_max {noise_max}",
            slots.len(),
            slots[0]
        );
    }
}
