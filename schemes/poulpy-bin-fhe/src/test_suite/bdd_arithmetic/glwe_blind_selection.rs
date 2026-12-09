use poulpy_hal::layouts::{HostDataMut, HostDataRef};
use std::collections::HashMap;

use poulpy_core::test_suite::noise::glwe_decrypt_checked;
use poulpy_core::{
    GGSWEncryptSk, GLWEDecrypt, GLWEEncryptSk, Noise,
    api::{GGSWPreparedFactory, GLWESecretPreparedFactory},
    layouts::{
        Base2K, Dnum, GGSWLayout, GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWESecretPrepared, Rank,
        TorusPrecision,
    },
};
use poulpy_hal::{
    api::{ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBackend, Module, ScratchOwned},
    source::Source,
};
use rand::Rng;

use crate::test_suite::bdd_arithmetic::{TEST_FHEUINT_BASE2K, TEST_RANK, TestContext};
use crate::test_suite::parity::{assert_short_scratch_panics, snapshot_glwe};
use crate::{
    bdd_arithmetic::{FheUintPrepared, GLWEBlindSelection},
    blind_rotation::BlindRotationAlgo,
};
use poulpy_core::test_suite::with_scratch;

pub fn test_glwe_blind_selection<BRA, BE>(test_context: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + ModuleNew<BE>
        + GLWESecretPreparedFactory<BE>
        + GGSWPreparedFactory<BE>
        + GGSWEncryptSk<BE>
        + GLWEBlindSelection<u32, BE>
        + GLWEDecrypt<BE>
        + GLWEEncryptSk<BE>,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let module: &Module<BE> = &test_context.module;
    let sk_glwe_prep: &GLWESecretPrepared<BE::OwnedBuf, BE> = &test_context.sk_glwe;

    let base2k: Base2K = TEST_FHEUINT_BASE2K.into();
    let rank: Rank = TEST_RANK.into();
    let k_glwe: TorusPrecision = TorusPrecision(26);
    let k_ggsw: TorusPrecision = TorusPrecision(39);
    let dnum: Dnum = Dnum(2);

    let glwe_infos: GLWELayout = GLWELayout {
        n: module.n().into(),
        base2k,
        k: k_glwe,
        rank,
    };
    let ggsw_infos: GGSWLayout = GGSWLayout {
        n: module.n().into(),
        base2k,
        k_aux: TorusPrecision(k_ggsw.0 - 2 * base2k.0),
        rank,
        dnum,
        k_digit: TorusPrecision::from(base2k),
    };

    let mut source: Source = Source::new([6u8; 32]);
    let mut source_xa: Source = Source::new([2u8; 32]);
    let mut source_xe: Source = Source::new([3u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord> = module.glwe_alloc_from_infos(&glwe_infos);

    let k: u32 = source.next_u32();

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        crate::api::FheUintPreparedEncryptSk::<u32, BE>::fhe_uint_prepared_encrypt_sk_tmp_bytes(module, &ggsw_infos)
            .max(module.glwe_encrypt_sk_tmp_bytes(&glwe_infos))
            .max(module.glwe_decrypt_tmp_bytes(&glwe_infos)),
    );

    let mut k_enc_prep: FheUintPrepared<BE::OwnedBuf, u32, BE> =
        FheUintPrepared::<BE::OwnedBuf, u32, BE>::alloc_from_infos(module, &ggsw_infos);
    k_enc_prep.encrypt_sk(module, k, sk_glwe_prep, &mut source_xe, &mut source_xa, &mut scratch.borrow());

    let digit = 5;
    let mask: u32 = (1 << digit) - 1;

    // Starting bit
    let mut bit_start: usize = 0;

    let mut data = vec![0i64; 1 << digit];
    data.iter_mut().enumerate().for_each(|(i, x)| *x = i as i64);

    for _ in 0..32_usize.div_ceil(digit) {
        let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);

        let mut cts: Vec<GLWE<BE::OwnedBuf, BE::ZnxWord>> = Vec::new();

        for value in data.iter().take(1 << digit) {
            pt.encode_coeff_i64(*value, TorusPrecision(base2k.as_u32()), 0);
            let mut ct = module.glwe_alloc_from_infos(&glwe_infos);
            module.glwe_encrypt_sk(
                &mut ct,
                &pt,
                sk_glwe_prep,
                Noise::ENCRYPTION,
                &mut source_xe,
                &mut source_xa,
                &mut scratch.borrow(),
            );
            cts.push(ct);
        }

        // How many bits to take
        let bit_size: usize = (32 - bit_start).min(digit);
        let input_infos: Vec<_> = cts.iter().step_by(3).collect();
        let selection_bytes = module.glwe_blind_selection_tmp_bytes(&res, &input_infos, &ggsw_infos);

        let before = (
            snapshot_glwe::<BE, _>(&res),
            cts.iter().map(snapshot_glwe::<BE, _>).collect::<Vec<_>>(),
        );
        let cts_map: HashMap<usize, &mut GLWE<BE::OwnedBuf, BE::ZnxWord>> =
            cts.iter_mut().enumerate().filter(|(i, _)| i.is_multiple_of(3)).collect();
        assert_short_scratch_panics::<BE, _>(selection_bytes, "glwe_blind_selection: insufficient scratch", |s| {
            module.glwe_blind_selection(bit_start, bit_size, &mut res, cts_map, &k_enc_prep, s)
        });
        assert_eq!(
            before,
            (
                snapshot_glwe::<BE, _>(&res),
                cts.iter().map(snapshot_glwe::<BE, _>).collect::<Vec<_>>()
            )
        );

        let cts_map: HashMap<usize, &mut GLWE<BE::OwnedBuf, BE::ZnxWord>> =
            cts.iter_mut().enumerate().filter(|(i, _)| i.is_multiple_of(3)).collect();
        with_scratch::<BE, _>(selection_bytes, |s| {
            module.glwe_blind_selection(bit_start, bit_size, &mut res, cts_map, &k_enc_prep, s)
        });

        glwe_decrypt_checked(module, &res, &mut pt, sk_glwe_prep, &mut scratch.borrow());

        let idx = ((k >> bit_start) & mask) as usize;
        if !idx.is_multiple_of(3) {
            assert_eq!(0, pt.decode_coeff_i64(TorusPrecision(base2k.as_u32()), 0));
        } else {
            assert_eq!(data[idx], pt.decode_coeff_i64(TorusPrecision(base2k.as_u32()), 0));
        }

        bit_start += digit;

        if bit_start >= 32 {
            break;
        }
    }
}
