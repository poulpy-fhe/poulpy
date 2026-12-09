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
    GLWEAutomorphismKeyEncryptSk, GLWEDecrypt, GLWEEncryptSk, GLWENoise, GLWEPack, GLWERotate, GLWESub, Noise,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory},
    layouts::{
        GLWE, GLWEAlloc, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWELayout, GLWEPlaintext,
        GLWEPlaintextAlloc, GLWESecret, GLWESecretAlloc,
        prepared::{GLWEAutomorphismKeyPrepared, GLWESecretPrepared},
    },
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
    let mut source_xs: Source = Source::new([0u8; 32]);
    let mut source_xe: Source = Source::new([0u8; 32]);
    let mut source_xa: Source = Source::new([0u8; 32]);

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
            .max(module.glwe_automorphism_key_prepare_tmp_bytes(&key_infos)),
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
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );
        let mut atk_prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE> =
            module.glwe_automorphism_key_prepared_alloc_from_infos(&tmp);
        module.glwe_automorphism_key_prepare(&mut atk_prepared, &tmp, &mut scratch.borrow());
        auto_keys.insert(*gal_el, atk_prepared);
    });

    let mut cts = (0..n)
        .step_by(5)
        .map(|_| {
            let mut ct = module.glwe_alloc_from_infos(&glwe_out_infos);
            module.glwe_encrypt_sk(
                &mut ct,
                &pt,
                &sk_prep,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut scratch.borrow(),
            );
            module.glwe_rotate_assign(-5, &mut pt, &mut scratch.borrow());
            ct
        })
        .collect_vec();

    let mut cts_map: HashMap<usize, &mut GLWE<BE::OwnedBuf, BE::ZnxWord>> = HashMap::new();

    for (i, ct) in cts.iter_mut().enumerate() {
        cts_map.insert(5 * i, ct);
    }

    let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord> = module.glwe_alloc_from_infos(&glwe_out_infos);

    module.glwe_pack(
        &mut res,
        cts_map,
        0,
        &auto_keys,
        &mut poisoned_scratch::<BE>(module.glwe_pack_tmp_bytes(&glwe_out_infos, &glwe_out_infos, &key_infos)).borrow(),
    );

    let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
    let mut data: Vec<i64> = vec![0i64; n];
    data.iter_mut().enumerate().for_each(|(i, x)| {
        if i.is_multiple_of(5) {
            *x = i as i64;
        }
    });

    pt_want.encode_vec_i64(&data, pt_k.into());

    assert!(
        glwe_noise_checked(module, &res, &pt_want, &sk_prep, &mut scratch.borrow())
            .std()
            .log2()
            <= ((k_ct - out_base2k) as f64)
    );
}
