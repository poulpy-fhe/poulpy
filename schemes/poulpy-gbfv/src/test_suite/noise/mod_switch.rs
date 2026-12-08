//! The modulus switch to another torus precision.

use dashu_int::IBig;
use poulpy_core::layouts::{GLWELayout, IntPolyInfos, LWEInfos, TorusPrecision};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVModSwitchOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared},
    oep::{GBFVEncryptionImpl, GBFVModSwitchImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts,
        encoding::binomial_modulus,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
            assert_decrypts_to_at, decrypt, noise_budget,
        },
        mod_switch::ModSwitchTestOps,
        mul::MulTestOps,
        noise_model::{ModelNoise, NoiseModel, assert_within_model, fresh_secret},
    },
};

/// The modulus switch keeps the message: a ciphertext of 8 limbs switched down to 5 limbs, to a
/// precision of a partial limb, and up to 10 limbs, decrypts to its message, for an integer and a
/// polynomial `t`, at rank 1 on 17-bit and 13-bit digits and at rank 2 on 13-bit digits; the result
/// records the ciphertext's `t` and no noise estimate. Switching to the same precision copies the
/// ciphertext; a switch to its precision or above keeps its noise budget, and every switch keeps
/// the budget of the average-case model of its rounding (`NoiseModel::switch`) within one bit, and
/// at most the budget before it. The in-place form gives the same bits, metadata and precision as the switch into a
/// destination. The switch of an encrypted ciphertext refuses, leaving the destination, dirtied
/// first, unchanged, a destination of another rank and an arena below its query, and refuses a
/// ciphertext that records no plaintext modulus; the in-place form refuses the same, and a
/// precision of zero or above the ciphertext's.
pub fn test_gbfv_mod_switch<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVModSwitchImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_mod_switch";
    let mut sources: EncryptionSources = EncryptionSources::new(0xA7);
    let n: usize = module.n();
    for (rank, base2k) in RANK_RADIX {
        let layout: GLWELayout = TestLayouts::ct_in(n, base2k, rank, 8 * CT_BASE2K);
        let sk = &module.secret(&layout, 1);
        for (index, t) in [GBFVPlaintextModulus::new(&[65_537]).unwrap(), binomial_modulus()]
            .iter()
            .enumerate()
        {
            let (pt, flat) = module.flattened_plaintext_at(t, &Host::pseudo_random(n, 0xA0 + index as u64, 52), base2k);
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(t, &layout, pt.encoded_k());
            module.encrypt(&mut ct, &pt, &prepared, sk, &mut sources);
            let fresh: f64 = noise_budget(module, &ct, sk);
            let model: NoiseModel = NoiseModel::new(&prepared, &layout, fresh_secret(&ct));
            let noise: ModelNoise = model.fresh(&ct);
            for k in [5 * CT_BASE2K, 5 * CT_BASE2K - 7, 8 * CT_BASE2K, 10 * CT_BASE2K] {
                let context: String = format!("rank={rank}, base2k={base2k}, t={:?}, k={k}", t.ptxt_mod());
                let out_layout: GLWELayout = TestLayouts::ct_in(n, base2k, rank, k);
                let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
                HostCiphertext::dirty::<BE>(&mut dst, 0x3C);
                module.mod_switch(&mut dst, &ct, None).unwrap();
                assert_eq!(dst.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
                assert!(dst.noise().is_none(), "{context}: no noise estimate");
                let decrypted: Vec<IBig> = decrypt(
                    module,
                    &dst,
                    &module.prepare_ptxt_mod(t, &out_layout, pt.encoded_k()),
                    sk,
                    base2k,
                );
                assert_decrypts_to_at(t, &decrypted, &flat, base2k, &context);
                if k == 8 * CT_BASE2K {
                    assert!(
                        HostCiphertext::digits::<BE>(&dst) == HostCiphertext::digits::<BE>(&ct),
                        "{context}: a switch to the same precision copies"
                    );
                }
                if k <= 8 * CT_BASE2K {
                    // In place: the same bits, metadata and precision as into a destination.
                    let mut assigned: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct);
                    module.mod_switch_assign(&mut assigned, k, None).unwrap();
                    assert_eq!(assigned.k(), TorusPrecision(k as u32), "{context}: the precision in place");
                    assert!(
                        CiphertextState::live::<BE>(&assigned) == CiphertextState::live::<BE>(&dst),
                        "{context}: in place differs from into a destination"
                    );
                }
                let budget: f64 = noise_budget(module, &dst, sk);
                assert_within_model(
                    &model,
                    &model.switch(&noise, layout.k.as_usize(), k),
                    k,
                    budget,
                    0.0,
                    &context,
                );
                if k >= 8 * CT_BASE2K {
                    assert!(
                        (budget - fresh).abs() < 0.5,
                        "{context}: budget {budget} after the switch, {fresh} before"
                    );
                } else {
                    assert!(
                        budget <= fresh + 0.5,
                        "{context}: budget {budget} after the switch, {fresh} before"
                    );
                }
            }
        }
    }

    let layout: GLWELayout = TestLayouts::ct_at(n, 1, 8 * CT_BASE2K);
    let sk = &module.secret(&layout, 1);

    let refused = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, bytes: Option<usize>, message: &str| {
        HostCiphertext::dirty::<BE>(dst, 0x3C);
        let before = CiphertextState::of::<BE>(dst);
        let err = module.mod_switch(dst, a, bytes).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(CiphertextState::of::<BE>(dst) == before, "{message}: wrote the destination");
    };
    let unrecorded_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 1, 5 * CT_BASE2K));
    refused(
        &mut dst,
        &unrecorded_a,
        Some(0),
        "the ciphertext records no plaintext modulus",
    );
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
    let (pt, _) = module.flattened_plaintext(&t, &Host::pseudo_random(n, 0xAF, 52));
    let mut a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(
        &mut a,
        &pt,
        &module.prepare_ptxt_mod(&t, &layout, pt.encoded_k()),
        sk,
        &mut sources,
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 2, 5 * CT_BASE2K));
    refused(&mut rank2, &a, Some(0), "ciphertext operand and destination ranks differ");
    let bytes: usize = module.gbfv_mod_switch_tmp_bytes(&dst, &a);
    if bytes > 0 {
        refused(&mut dst, &a, Some(bytes - 1), "scratch below its query");
    }
    let recorded = a.ptxt_mod().unwrap().clone();
    HostCiphertext::assert_matches_below_floor(module, 8 * CT_BASE2K, 5 * CT_BASE2K, &recorded, OP, |dst, a| {
        module.mod_switch(dst, a, None)
    });

    // The in-place form refuses, leaving the ciphertext unchanged, the same operands, a
    // precision of zero or above the ciphertext's, and an arena below its query.
    const OP_ASSIGN: &str = "gbfv_mod_switch_assign";
    let refused_assign = |ct: &mut GBFVCiphertextOwned<BE>, k: usize, bytes: Option<usize>, message: &str| {
        let before = CiphertextState::of::<BE>(ct);
        let err = module.mod_switch_assign(ct, k, bytes).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP_ASSIGN}: {message}"));
        assert!(CiphertextState::of::<BE>(ct) == before, "{message}: wrote the ciphertext");
    };
    let mut unrecorded: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused_assign(
        &mut unrecorded,
        5 * CT_BASE2K,
        Some(0),
        "the ciphertext records no plaintext modulus",
    );
    let precision: &str = "the precision must be positive and at most the ciphertext's";
    refused_assign(&mut a, 0, Some(0), precision);
    refused_assign(&mut a, 8 * CT_BASE2K + 1, Some(0), precision);
    let bytes: usize = module.gbfv_mod_switch_tmp_bytes(&TestLayouts::ct_at(n, 1, 5 * CT_BASE2K), &a);
    if bytes > 0 {
        refused_assign(&mut a, 5 * CT_BASE2K, Some(bytes - 1), "scratch below its query");
    }
}
