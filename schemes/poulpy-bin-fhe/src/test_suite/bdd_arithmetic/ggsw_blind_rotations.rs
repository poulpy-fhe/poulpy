use poulpy_core::{
    DEFAULT_SIGMA_XE, GGSWEncryptSk, GGSWNoise, GLWEDecrypt, GLWEEncryptSk,
    api::{GGSWPreparedFactory, GLWESecretPreparedFactory},
    layouts::{
        Base2K, Dnum, GGSW, GGSWAlloc, GGSWInfos, GGSWLayout, GLWEInfos, GLWESecretPrepared, LWEInfos, Rank, TorusPrecision,
    },
};
use poulpy_hal::{
    api::{ModuleNew, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxRotateAssign, VecZnxRotateAssignTmpBytes},
    layouts::{
        Backend, HostBackend, HostDataMut, HostDataRef, Module, ScalarZnx, ScratchOwned, VecZnx, VecZnxToBackendMut, ZnxView,
        ZnxViewMut,
    },
    source::Source,
};
use rand::Rng;

use crate::test_suite::bdd_arithmetic::{TEST_FHEUINT_BASE2K, TEST_RANK, TestContext};
use crate::test_suite::parity::{assert_short_scratch_panics, snapshot_ggsw};
use crate::{
    bdd_arithmetic::{FheUintPrepared, GGSWBlindRotation},
    blind_rotation::BlindRotationAlgo,
};
use poulpy_core::test_suite::with_scratch;

pub fn test_ggsw_blind_rotation_from_scalar<BRA, BE>(test_context: &TestContext<BRA, BE>)
where
    BRA: BlindRotationAlgo,
    Module<BE>: crate::api::FheUintPreparedEncryptSk<u32, BE>
        + ModuleNew<BE>
        + GLWESecretPreparedFactory<BE>
        + GGSWPreparedFactory<BE>
        + GGSWEncryptSk<BE>
        + GGSWBlindRotation<u32, BE>
        + GGSWNoise<BE>
        + GLWEDecrypt<BE>
        + GLWEEncryptSk<BE>
        + VecZnxRotateAssign<BE>
        + VecZnxRotateAssignTmpBytes,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    for<'a> BE::BufMut<'a>: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
{
    let module: &Module<BE> = &test_context.module;
    let sk_glwe_prep: &GLWESecretPrepared<BE::OwnedBuf, BE> = &test_context.sk_glwe;

    let base2k: Base2K = TEST_FHEUINT_BASE2K.into();
    let rank: Rank = TEST_RANK.into();
    let k_ggsw_res: TorusPrecision = TorusPrecision(39);
    let k_ggsw_apply: TorusPrecision = TorusPrecision(52);

    let ggsw_res_infos: GGSWLayout = GGSWLayout {
        n: module.n().into(),
        base2k,
        k_aux: TorusPrecision(k_ggsw_res.0 - 2 * base2k.0),
        rank,
        dnum: Dnum(2),
        k_digit: TorusPrecision::from(base2k),
    };

    let ggsw_k_infos: GGSWLayout = GGSWLayout {
        n: module.n().into(),
        base2k,
        k_aux: TorusPrecision(k_ggsw_apply.0 - 3 * base2k.0),
        rank,
        dnum: Dnum(3),
        k_digit: TorusPrecision::from(base2k),
    };

    let mut source: Source = module.source([6u8; 32]);
    let mut source_xa: Source = module.source([2u8; 32]);
    let mut source_xe: Source = module.source([3u8; 32]);

    let mut res: GGSW<BE::OwnedBuf, BE::ZnxWord> = module.ggsw_alloc_from_infos(&ggsw_res_infos);

    let mut scalar: ScalarZnx<BE::OwnedBuf, BE::ZnxWord> = module.scalar_znx_alloc(module.n(), 1);
    scalar.raw_mut().iter_mut().enumerate().for_each(|(i, x)| *x = i as i64);

    let k: u32 = source.next_u32();

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        crate::api::FheUintPreparedEncryptSk::<u32, BE>::fhe_uint_prepared_encrypt_sk_tmp_bytes(module, &ggsw_k_infos)
            .max(module.vec_znx_rotate_assign_tmp_bytes())
            .max(module.ggsw_noise_tmp_bytes(&ggsw_res_infos)),
    );

    let mut k_enc_prep: FheUintPrepared<BE::OwnedBuf, u32, BE> =
        FheUintPrepared::<BE::OwnedBuf, u32, BE>::alloc_from_infos(module, &ggsw_k_infos);
    k_enc_prep.encrypt_sk(module, k, sk_glwe_prep, &mut source_xe, &mut source_xa, &mut scratch.borrow());

    let base: [usize; 2] = [module.log_n() >> 1, module.log_n() - (module.log_n() >> 1)];

    assert_eq!(base.iter().sum::<usize>(), module.log_n());

    // Starting bit
    let mut bit_start: usize = 0;

    let max_noise = |col_i: usize| {
        // Noise floor sits at the semantic precision `k()` (gadget + guard), not at the
        // physical limb capacity `size * base2k`, the two only coincide when `k()`
        // happens to be limb-aligned.
        let mut noise: f64 = -(ggsw_res_infos.k().as_usize() as f64) + DEFAULT_SIGMA_XE.log2() + 3.0;
        noise += 0.5 * ggsw_res_infos.log_n() as f64;
        if col_i != 0 {
            noise += 0.5 * ggsw_res_infos.log_n() as f64
        }
        noise
    };

    for _ in 0..32_usize.div_ceil(module.log_n()) {
        // By how many bits to left shift
        let mut bit_step: usize = 0;

        for digit in base {
            let mask: u32 = (1 << digit) - 1;

            // How many bits to take
            let bit_size: usize = (32 - bit_start).min(digit);

            let rotation_bytes = module.ggsw_blind_rotation_from_scalar_tmp_bytes(&ggsw_res_infos, &ggsw_k_infos);
            let before = snapshot_ggsw::<BE, _>(&res);
            assert_short_scratch_panics::<BE, _>(rotation_bytes, "ggsw_blind_rotation_from_scalar: insufficient scratch", |s| {
                module.ggsw_blind_rotation_from_scalar(false, bit_start, bit_size, bit_step, &mut res, &scalar, &k_enc_prep, s)
            });
            assert_eq!(before, snapshot_ggsw::<BE, _>(&res));
            with_scratch::<BE, _>(rotation_bytes, |s| {
                module.ggsw_blind_rotation_from_scalar(false, bit_start, bit_size, bit_step, &mut res, &scalar, &k_enc_prep, s)
            });

            let rot: i64 = (((k >> bit_start) & mask) << bit_step) as i64;

            let mut scalar_want: ScalarZnx<BE::OwnedBuf, BE::ZnxWord> = module.scalar_znx_alloc(module.n(), 1);
            scalar_want.raw_mut().copy_from_slice(scalar.raw());

            let mut scalar_want_vec: VecZnx<BE::OwnedBuf, BE::ZnxWord> = module.vec_znx_alloc(module.n(), 1, 1);
            scalar_want_vec.raw_mut().copy_from_slice(scalar_want.raw());
            {
                let mut scalar_want_backend =
                    <VecZnx<BE::OwnedBuf, BE::ZnxWord> as VecZnxToBackendMut<BE>>::to_backend_mut(&mut scalar_want_vec);
                module.vec_znx_rotate_assign(1, -rot, &mut scalar_want_backend, 0, &mut scratch.borrow());
            }
            scalar_want.raw_mut().copy_from_slice(scalar_want_vec.raw());

            for row in 0..res.dnum().as_usize() {
                for col in 0..res.rank().as_usize() + 1 {
                    assert!(
                        res.noise_stats(module, row, col, &scalar_want.to_ref(), sk_glwe_prep, &mut scratch.borrow())
                            .std()
                            .log2()
                            <= max_noise(col)
                    )
                }
            }

            bit_step += digit;
            bit_start += digit;

            if bit_start >= 32 {
                break;
            }
        }
    }
}
