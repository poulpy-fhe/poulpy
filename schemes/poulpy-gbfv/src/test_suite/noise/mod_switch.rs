//! The modulus switch to another torus precision.

use std::sync::Arc;

use dashu_int::IBig;
use poulpy_core::layouts::{GLWELayout, IntPolyInfos, LWEInfos, TorusPrecision};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVModSwitchOps,
    layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus, SetGBFVInfos},
    oep::{GBFVEncryptionImpl, GBFVModSwitchImpl},
    test_suite::helpers::{
        encoding::pseudo_random,
        encryption::{
            CT_BASE2K, EncryptionSources, GBFVEncryptionTestModule, assert_decrypts_to, ciphertext_digits, ciphertext_state,
            ct_layout_at, decrypt, dirty, encrypt, flattened_plaintext, noise_budget, prepare, secret,
        },
        magma_modulus,
        mod_switch::{live_state, mod_switch, mod_switch_assign},
        mul::copy_ciphertext,
    },
};

/// The modulus switch keeps the message: a ciphertext of 8 limbs switched down to 5 limbs, to a
/// precision of a partial limb, and up to 10 limbs, decrypts to its message, for an integer and
/// a polynomial `t`; the result records the ciphertext's `t` and no noise estimate. Switching
/// to the same precision copies the ciphertext; a switch to its precision or above keeps its
/// noise budget, one below leaves it positive. The in-place form gives the same bits, metadata
/// and precision as the switch into a destination. The switch refuses, leaving the destination
/// unchanged, a ciphertext that records no plaintext modulus, a destination of another rank and
/// an arena below its query; the in-place form refuses the same, and a precision of zero or
/// above the ciphertext's.
pub fn test_gbfv_mod_switch<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVModSwitchImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "gbfv_mod_switch_into";
    let mut sources: EncryptionSources = EncryptionSources::new(0xA7);
    let n: usize = module.n();
    let layout: GLWELayout = ct_layout_at(n, 1, 8 * CT_BASE2K);
    let sk = &secret(module, &layout, 1);
    for (index, t) in [GBFVPlaintextModulus::new(&[65_537]).unwrap(), magma_modulus()]
        .iter()
        .enumerate()
    {
        let (pt, flat) = flattened_plaintext(module, t, &pseudo_random(n, 0xA0 + index as u64, 52));
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        encrypt(
            module,
            &mut ct,
            &pt,
            &prepare(module, t, &layout, pt.encoded_k()),
            sk,
            &mut sources,
        )
        .unwrap();
        let fresh: f64 = noise_budget(module, &ct, sk).unwrap();
        for k in [5 * CT_BASE2K, 5 * CT_BASE2K - 7, 8 * CT_BASE2K, 10 * CT_BASE2K] {
            let context: String = format!("t={:?}, k={k}", t.ptxt_mod());
            let out_layout: GLWELayout = ct_layout_at(n, 1, k);
            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
            dirty::<BE>(&mut dst, 0x3C);
            mod_switch(module, &mut dst, &ct, None).unwrap();
            assert_eq!(dst.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
            assert!(dst.noise().is_none(), "{context}: no noise estimate");
            let decrypted: Vec<IBig> =
                decrypt(module, &dst, &prepare(module, t, &out_layout, pt.encoded_k()), sk, CT_BASE2K).unwrap();
            assert_decrypts_to(t, &decrypted, &flat, &context);
            if k == 8 * CT_BASE2K {
                assert!(
                    ciphertext_digits::<BE>(&dst) == ciphertext_digits::<BE>(&ct),
                    "{context}: a switch to the same precision copies"
                );
            }
            if k <= 8 * CT_BASE2K {
                // In place: the same bits, metadata and precision as into a destination.
                let mut assigned: GBFVCiphertextOwned<BE> = copy_ciphertext(module, &ct);
                mod_switch_assign(module, &mut assigned, k, None).unwrap();
                assert_eq!(assigned.k(), TorusPrecision(k as u32), "{context}: the precision in place");
                assert!(
                    live_state::<BE>(&assigned) == live_state::<BE>(&dst),
                    "{context}: in place differs from into a destination"
                );
            }
            let budget: f64 = noise_budget(module, &dst, sk).unwrap();
            if k >= 8 * CT_BASE2K {
                assert!(
                    (budget - fresh).abs() < 0.5,
                    "{context}: budget {budget} after the switch, {fresh} before"
                );
            } else {
                assert!(
                    budget > 0.0 && budget <= fresh + 0.5,
                    "{context}: budget {budget} after the switch, {fresh} before"
                );
            }
        }
    }

    let t: Arc<GBFVPlaintextModulus> = Arc::new(GBFVPlaintextModulus::new(&[65_537]).unwrap());
    let refused = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, bytes: Option<usize>, message: &str| {
        let before = ciphertext_state::<BE>(dst);
        let err = mod_switch(module, dst, a, bytes).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(ciphertext_state::<BE>(dst) == before, "{message}: wrote the destination");
    };
    let a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 1, 5 * CT_BASE2K));
    refused(&mut dst, &a, None, "the ciphertext records no plaintext modulus");
    let mut a = a;
    a.set_ptxt_mod(t);
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct_layout_at(n, 2, 5 * CT_BASE2K));
    refused(&mut rank2, &a, None, "ciphertext operand and destination ranks differ");
    let bytes: usize = module.gbfv_mod_switch_tmp_bytes(&dst, &a);
    if bytes > 0 {
        refused(&mut dst, &a, Some(bytes - 1), "scratch below its query");
    }

    // The in-place form refuses, leaving the ciphertext unchanged, the same operands, a
    // precision of zero or above the ciphertext's, and an arena below its query.
    const OP_ASSIGN: &str = "gbfv_mod_switch_assign";
    let refused_assign = |ct: &mut GBFVCiphertextOwned<BE>, k: usize, bytes: Option<usize>, message: &str| {
        let before = ciphertext_state::<BE>(ct);
        let err = mod_switch_assign(module, ct, k, bytes).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP_ASSIGN}: {message}"));
        assert!(ciphertext_state::<BE>(ct) == before, "{message}: wrote the ciphertext");
    };
    let mut unrecorded: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    refused_assign(
        &mut unrecorded,
        5 * CT_BASE2K,
        None,
        "the ciphertext records no plaintext modulus",
    );
    let precision: &str = "the precision must be positive and at most the ciphertext's";
    refused_assign(&mut a, 0, Some(1 << 20), precision);
    refused_assign(&mut a, 8 * CT_BASE2K + 1, Some(1 << 20), precision);
    let bytes: usize = module.gbfv_mod_switch_tmp_bytes(&a, &a);
    refused_assign(&mut a, 5 * CT_BASE2K, Some(bytes - 1), "scratch below its query");
}
