use poulpy_core::test_suite::noise::glwe_decrypt_checked;
use poulpy_core::{
    GGSWEncryptSk, GLWEDecrypt, GLWEEncryptSk,
    api::{GGSWPreparedFactory, GLWESecretPreparedFactory},
    layouts::{
        Base2K, Dnum, GGSWLayout, GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWESecretPrepared, Rank,
        TorusPrecision,
    },
};
use poulpy_hal::layouts::HostDataRef;
use poulpy_hal::{
    api::{ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostBackend, HostDataMut, Module, ScratchOwned},
    source::Source,
};
use rand::Rng;

use crate::test_suite::bdd_arithmetic::{TEST_FHEUINT_BASE2K, TEST_RANK, TestContext};
use crate::test_suite::parity::{assert_short_scratch_panics, snapshot_glwe};
use crate::{
    bdd_arithmetic::{FheUintPrepared, GLWEBlindRotation},
    blind_rotation::BlindRotationAlgo,
};
use poulpy_core::test_suite::with_scratch;

pub fn test_glwe_to_glwe_blind_rotation<BRA, BE>(test_context: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + ModuleNew<BE>
        + GLWESecretPreparedFactory<BE>
        + GGSWPreparedFactory<BE>
        + GGSWEncryptSk<BE>
        + GLWEBlindRotation<BE>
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

    let mut source: Source = module.source([6u8; 32]);
    let mut source_xa: Source = module.source([2u8; 32]);
    let mut source_xe: Source = module.source([3u8; 32]);

    let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord> = module.glwe_alloc_from_infos(&glwe_infos);

    let mut test_glwe: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
    let mut data: Vec<i64> = vec![0i64; module.n()];
    data.iter_mut().enumerate().for_each(|(i, x)| *x = i as i64);
    test_glwe.encode_vec_i64(&data, base2k.as_usize().into());

    let k: u32 = source.next_u32();

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        crate::api::FheUintPreparedEncryptSk::<u32, BE>::fhe_uint_prepared_encrypt_sk_tmp_bytes(module, &ggsw_infos)
            .max(module.glwe_decrypt_tmp_bytes(&glwe_infos)),
    );

    let mut k_enc_prep: FheUintPrepared<BE::OwnedBuf, u32, BE> =
        FheUintPrepared::<BE::OwnedBuf, u32, BE>::alloc_from_infos(module, &ggsw_infos);
    k_enc_prep.encrypt_sk(module, k, sk_glwe_prep, &mut source_xe, &mut source_xa, &mut scratch.borrow());

    let base: [usize; 2] = [module.log_n() >> 1, module.log_n() - (module.log_n() >> 1)];

    assert_eq!(base.iter().sum::<usize>(), module.log_n());

    // Starting bit
    let mut bit_start: usize = 0;

    let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);

    for _ in 0..32_usize.div_ceil(module.log_n()) {
        // By how many bits to left shift
        let mut bit_step: usize = 0;

        for digit in base {
            let mask: u32 = (1 << digit) - 1;

            // How many bits to take
            let bit_size: usize = (32 - bit_start).min(digit);

            let rotation_bytes = module.glwe_blind_rotation_tmp_bytes(&res, &test_glwe, &ggsw_infos);
            let before = snapshot_glwe::<BE, _>(&res);
            assert_short_scratch_panics::<BE, _>(rotation_bytes, "glwe_blind_rotation: insufficient scratch", |s| {
                module.glwe_blind_rotation(false, bit_start, bit_size, bit_step, &mut res, &test_glwe, &k_enc_prep, s)
            });
            assert_eq!(before, snapshot_glwe::<BE, _>(&res));
            with_scratch::<BE, _>(rotation_bytes, |s| {
                module.glwe_blind_rotation(false, bit_start, bit_size, bit_step, &mut res, &test_glwe, &k_enc_prep, s)
            });

            glwe_decrypt_checked(module, &res, &mut pt, sk_glwe_prep, &mut scratch.borrow());

            assert_eq!(
                (((k >> bit_start) & mask) << bit_step) as i64,
                pt.decode_coeff_i64(base2k.as_usize().into(), 0)
            );

            bit_step += digit;
            bit_start += digit;

            if bit_start >= 32 {
                break;
            }
        }
    }
}
