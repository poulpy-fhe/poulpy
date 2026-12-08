//! Plaintext and ciphertext multiplication, squaring, their prepared forms and their refusals.

use std::sync::Arc;

use anyhow::Result;
use dashu_int::{IBig, ops::UnsignedAbs};
use poulpy_core::{
    GLWEMulPlain, GLWEMulPreparedPlainSum, GLWENormalize, GLWERotate,
    api::GLWEBytesOf,
    layouts::{GLWELayout, GLWETensorKeyPrepared, GLWEToBackendRef, IntPolyInfos, LWEInfos, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf},
    layouts::{DataView, Module},
};

use crate::{
    api::{
        GBFVAddOps, GBFVLeftOperandPreparedFactory, GBFVMulOps, GBFVPlaintextModulusPreparedFactory,
        GBFVRightOperandPreparedFactory,
    },
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVLeftOperandPrepared, GBFVPlaintextModulus,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned, GBFVPlaintextScaled,
        GBFVPlaintextScaledAlloc, GBFVPlaintextScaledBytesOf, GBFVRightOperandPrepared, ScratchArenaTakeGBFVPlaintextScaled,
        SetGBFVInfos,
    },
    oep::{GBFVAddImpl, GBFVEncryptionImpl, GBFVMulImpl},
    test_suite::helpers::{
        BASE2K, Host, HostCiphertext, TestLayouts, TestModuli,
        add::AddTestOps,
        encoding::{EncodingTestOps, binomial_modulus},
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
            assert_decrypts_to, assert_decrypts_to_at, decrypt, noise_budget,
        },
        mul::{MUL_K, MulTestOps, assert_product_within_model},
        noise_model::{ModelNoise, NoiseModel, fresh_secret},
    },
};

/// Multiplying by a plaintext encrypts the product of the messages modulo `t`, for every test
/// modulus and a plaintext at the ciphertext degree, one of a quarter of it and ones of degrees 4
/// and 1, below the backend's minimum degree, given unreduced on 52 bits: `gbfv_mul_pt` into a
/// dirtied destination, which leaves its ciphertext unchanged, `gbfv_mul_pt_assign`, bit for bit
/// that product, and `gbfv_mul_pt` into a destination of a lower precision from an unnormalized
/// sum. The prepared plaintext is the reduced representative: preparing the flattened plaintext
/// gives the same products digit for digit, and a product costs at most `log2(n |t|_1)` bits of
/// noise budget, where the unreduced plaintext would cost more than 52 for the small moduli. Every
/// product is canonical and records `t` and no noise estimate. Every case runs at rank 1 on 17-bit
/// and 13-bit digits and at rank 2 on 13-bit digits.
pub fn test_gbfv_mul_pt<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0E);
    let n: usize = module.n();
    for (rank, base2k) in RANK_RADIX {
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            TestLayouts::ct_in(n, base2k, rank, MUL_K),
            TestLayouts::ct_in(n, base2k, rank, 7 * CT_BASE2K),
        );
        let sk = module.secret(&layout, 1);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            let norm_1: f64 = ptxt_mod.ptxt_mod().iter().map(|c| c.unsigned_abs().to_f64().value()).sum();
            for pt_n in [n, n / 4, 4, 1] {
                let (m_a, m_b): (Vec<IBig>, Vec<IBig>) = (
                    Host::pseudo_random(n, index as u64, 52),
                    Host::pseudo_random(pt_n, 300 + index as u64, 52),
                );
                let pt_a: GBFVPlaintextOwned<BE> = module.plaintext_holding(&m_a, base2k);
                let pt_b: GBFVPlaintextOwned<BE> = module.plaintext_holding(&m_b, base2k);
                let (pt_b_flat, _) = module.flattened_plaintext_at(ptxt_mod, &m_b, base2k);
                let pt_k: TorusPrecision = pt_a.encoded_k().max(pt_b.encoded_k());
                let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt_k);
                let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &narrow, pt_k);
                let pt_b_prepared: GBFVRightOperandPrepared<BE> = module.prepare_plaintext(&pt_b, &prepared);
                let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module.encrypt(&mut ct_a, &pt_a, &prepared, &sk, &mut sources);
                let m_ab: Vec<IBig> = Host::negacyclic_product(&m_a, &Host::embedded(&m_b, n));
                let context = |form: &str| {
                    format!(
                        "rank={rank}, base2k={base2k}, t={:?}, pt_n={pt_n}, {form}",
                        ptxt_mod.ptxt_mod()
                    )
                };
                let check =
                    |ct: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
                        let context: String = context(form);
                        assert_eq!(
                            ct.ptxt_mod().map(|t| &**t),
                            Some(ptxt_mod),
                            "{context}: the product must record t"
                        );
                        assert!(ct.noise().is_none(), "{context}: the product keeps no noise estimate");
                        assert!(
                            GLWEToBackendRef::<BE>::is_canonical(ct),
                            "{context}: the product is normalized"
                        );
                        assert_decrypts_to_at(
                            ptxt_mod,
                            &decrypt(module, ct, prepared, &sk, base2k),
                            &ptxt_mod.flatten(message).unwrap(),
                            base2k,
                            &context,
                        );
                    };

                let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                HostCiphertext::dirty::<BE>(&mut res, 0x5A);
                let a_before: CiphertextState = CiphertextState::of::<BE>(&ct_a);
                module.mul_pt_into(&mut res, &ct_a, &pt_b_prepared).unwrap();
                assert!(
                    CiphertextState::of::<BE>(&ct_a) == a_before,
                    "{}: the product wrote its operand",
                    context("into")
                );
                check(&res, &prepared, &m_ab, "into");
                let drop: f64 = noise_budget(module, &ct_a, &sk) - noise_budget(module, &res, &sk);
                assert!(
                    drop <= (n as f64 * norm_1).log2() + 1e-9,
                    "{}: the product costs {drop} bits of budget",
                    context("into")
                );

                let mut res_flat: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module
                    .mul_pt_into(&mut res_flat, &ct_a, &module.prepare_plaintext(&pt_b_flat, &prepared))
                    .unwrap();
                assert!(
                    CiphertextState::of::<BE>(&res_flat) == CiphertextState::of::<BE>(&res),
                    "{}: the flattened plaintext must prepare to the same multiplier",
                    context("into")
                );

                let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct_a);
                module.mul_pt_assign(&mut acc, &pt_b_prepared).unwrap();
                assert!(
                    CiphertextState::of::<BE>(&acc) == CiphertextState::of::<BE>(&res),
                    "{}: not the product into a destination",
                    context("assign")
                );

                // `twice` is unnormalized and wider than the narrow destination.
                let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module.add_into(&mut twice, &ct_a, &ct_a).unwrap();
                assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
                let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
                HostCiphertext::dirty::<BE>(&mut res_narrow, 0xA5);
                module.mul_pt_into(&mut res_narrow, &twice, &pt_b_prepared).unwrap();
                check(
                    &res_narrow,
                    &prepared_narrow,
                    &Host::sum(&m_ab, &m_ab),
                    "into a narrower destination",
                );
            }
        }
    }
}

/// Preparing a plaintext refuses, before writing: a plaintext modulus not prepared, a
/// plaintext wider than it is prepared for or of another digit width than its ciphertext
/// layout, a prepared plaintext allocated for another layout, and an arena below its query.
/// Multiplying refuses, before writing: a ciphertext without a plaintext modulus or under
/// another one than the plaintext is reduced modulo, a plaintext not prepared or of another
/// degree than the ciphertext, a destination of another rank than the ciphertext, and an arena
/// below its query.
pub fn test_gbfv_mul_pt_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0F);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, MUL_K);
    let sk = module.secret(&layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&seven, &layout, pt.encoded_k());

    // Preparation, into a destination holding a prepared plaintext, which a refusal leaves as the
    // product by it shows; the operand checks precede the scratch check.
    let mut probe: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut probe, &pt, &prepared, &sk, &mut sources);
    let product_by = |pt: &GBFVRightOperandPrepared<BE>| {
        let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.mul_pt_into(&mut out, &probe, pt).unwrap();
        CiphertextState::of::<BE>(&out)
    };
    let prepare_bytes: usize = module.gbfv_right_operand_prepare_tmp_bytes(&pt, &prepared);
    let assert_prepare_refused = |res: &mut GBFVRightOperandPrepared<BE>,
                                  pt: &GBFVPlaintextOwned<BE>,
                                  ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                                  bytes: usize,
                                  message: &str| {
        let recorded = res.ptxt_mod().cloned();
        let err =
            with_scratch::<BE, _>(bytes, |scratch| module.gbfv_right_operand_prepare(res, pt, ptxt_mod, scratch)).unwrap_err();
        assert_eq!(err.to_string(), message);
        assert!(
            res.ptxt_mod().cloned() == recorded,
            "{message}: a refused preparation changed the recorded t"
        );
    };
    let mut res: GBFVRightOperandPrepared<BE> = module.prepare_plaintext(&pt, &prepared);
    let product: CiphertextState = product_by(&res);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    assert_prepare_refused(
        &mut res,
        &pt,
        &unprepared,
        0,
        "gbfv_right_operand_prepare: plaintext modulus not prepared",
    );
    let wide_pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 2, 52), CT_BASE2K);
    assert_prepare_refused(
        &mut res,
        &wide_pt,
        &prepared,
        0,
        "gbfv_right_operand_prepare: plaintext wider than the plaintext modulus is prepared for",
    );
    let pt50: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), BASE2K[1]);
    assert_prepare_refused(
        &mut res,
        &pt50,
        &prepared,
        0,
        "gbfv_right_operand_prepare: plaintext and ciphertext base2k differ",
    );
    let wide_t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let mut res_wide_t: GBFVRightOperandPrepared<BE> =
        module.gbfv_right_operand_prepared_alloc_from_infos(&wide_t.prepared_layout(&layout, pt.encoded_k()));
    assert_prepare_refused(
        &mut res_wide_t,
        &pt,
        &prepared,
        0,
        "gbfv_right_operand_prepare: prepared plaintext allocated for another layout than the plaintext modulus serves",
    );
    assert_prepare_refused(
        &mut res,
        &pt,
        &prepared,
        prepare_bytes - 1,
        "gbfv_right_operand_prepare: scratch below its query",
    );
    assert!(
        product_by(&res) == product,
        "a refused preparation wrote the prepared plaintext"
    );

    // Multiplication.
    let pt_prepared: GBFVRightOperandPrepared<BE> = module.prepare_plaintext(&pt, &prepared);
    let encrypted = |prepared: &GBFVPlaintextModulusPrepared<BE>, sources: &mut EncryptionSources| {
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, prepared, &sk, sources);
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let ct_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_mul_pt_tmp_bytes(&layout, &layout, &pt_prepared);
    let into = |dst: &mut GBFVCiphertextOwned<BE>,
                a: &GBFVCiphertextOwned<BE>,
                pt: &GBFVRightOperandPrepared<BE>,
                bytes: usize| { with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mul_pt(dst, a, pt, scratch)) };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_pt: the ciphertext records no plaintext modulus",
        |dst| into(dst, &fresh, &pt_prepared, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_pt: the ciphertext records another plaintext modulus than the plaintext is reduced modulo",
        |dst| into(dst, &ct_seven, &pt_prepared, 0),
    );
    let pt_unprepared: GBFVRightOperandPrepared<BE> = module.gbfv_right_operand_prepared_alloc_from_infos(&prepared);
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_mul_pt: plaintext not prepared", |dst| {
        into(dst, &ct, &pt_unprepared, 0)
    });
    let half: GLWELayout = TestLayouts::ct_at(n / 2, 1, MUL_K);
    let pt_half: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n / 2, 1, 20), CT_BASE2K);
    let prepared_half: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &half, pt_half.encoded_k());
    let pt_prepared_half: GBFVRightOperandPrepared<BE> = module.prepare_plaintext(&pt_half, &prepared_half);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_pt: plaintext and ciphertext degrees differ",
        |dst| into(dst, &ct, &pt_prepared_half, 0),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 2, MUL_K));
    CiphertextState::assert_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_mul_pt: ciphertext operand and destination ranks differ",
        |dst| into(dst, &ct, &pt_prepared, 0),
    );
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_mul_pt: scratch below its query", |dst| {
        into(dst, &ct, &pt_prepared, bytes - 1)
    });
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    CiphertextState::assert_refused::<BE>(
        &mut acc,
        true,
        "gbfv_mul_pt_assign: the ciphertext records another plaintext modulus than the plaintext is reduced modulo",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_mul_pt_assign(dst, &pt_prepared, scratch)),
    );
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    CiphertextState::assert_refused::<BE>(&mut acc, true, "gbfv_mul_pt_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(bytes - 1, |scratch| module.gbfv_mul_pt_assign(dst, &pt_prepared, scratch))
    });
}

/// `pt` prepared from its scaled message through `ptxt_mod`, in an arena of exactly its query.
fn prepare_scaled_plaintext<BE>(
    module: &Module<BE>,
    pt: &GBFVPlaintextScaled<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> Result<GBFVRightOperandPrepared<BE>>
where
    BE: GBFVMulImpl,
    Module<BE>: GBFVRightOperandPreparedFactory<BE>,
{
    let mut res: GBFVRightOperandPrepared<BE> = module.gbfv_right_operand_prepared_alloc_from_infos(ptxt_mod);
    with_scratch::<BE, _>(module.gbfv_right_operand_prepare_scaled_tmp_bytes(ptxt_mod), |scratch| {
        module.gbfv_right_operand_prepare_scaled(&mut res, pt, ptxt_mod, scratch)
    })?;
    Ok(res)
}

/// Preparing a scaled plaintext is the last step of preparing a plaintext: for every test
/// modulus and a plaintext at the ciphertext degree and one of a quarter of it, unreduced on 52
/// bits, scaling it with `gbfv_plaintext_scale` and preparing the scaled plaintext gives the
/// multiplier `gbfv_right_operand_prepare` gives, digit for digit in the products, and records `t`;
/// so do both steps through a scaled plaintext carved from the arena, which records `t`.
/// It refuses, before writing: a plaintext modulus not prepared, a plaintext not scaled,
/// scaled for another ciphertext layout or by another plaintext modulus, a prepared plaintext
/// allocated for another layout, and an arena below its query.
pub fn test_gbfv_right_operand_prepare_scaled<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x1E);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, MUL_K);
    let sk = module.secret(&layout, 1);
    for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
        for pt_n in [n, n / 4] {
            let context: String = format!("t={:?}, pt_n={pt_n}", ptxt_mod.ptxt_mod());
            let pt_a: GBFVPlaintextOwned<BE> =
                module.plaintext_holding(&Host::pseudo_random(n, 700 + index as u64, 52), CT_BASE2K);
            let pt_b: GBFVPlaintextOwned<BE> =
                module.plaintext_holding(&Host::pseudo_random(pt_n, 800 + index as u64, 52), CT_BASE2K);
            let prepared: GBFVPlaintextModulusPrepared<BE> =
                module.prepare_ptxt_mod(ptxt_mod, &layout, pt_a.encoded_k().max(pt_b.encoded_k()));
            let from_scaled: GBFVRightOperandPrepared<BE> =
                prepare_scaled_plaintext(module, &module.scale_plaintext(&pt_b, &prepared), &prepared).unwrap();
            assert_eq!(
                from_scaled.ptxt_mod(),
                prepared.ptxt_mod(),
                "{context}: the prepared plaintext records t"
            );
            let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.encrypt(&mut ct_a, &pt_a, &prepared, &sk, &mut sources);
            let mut want: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module
                .mul_pt_into(&mut want, &ct_a, &module.prepare_plaintext(&pt_b, &prepared))
                .unwrap();
            let mut got: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut got, 0x5A);
            module.mul_pt_into(&mut got, &ct_a, &from_scaled).unwrap();
            assert!(
                CiphertextState::of::<BE>(&got) == CiphertextState::of::<BE>(&want),
                "{context}: the scaled plaintext must prepare to the multiplier of the plaintext"
            );

            // Both steps through a scaled plaintext carved beside their queries.
            let mut from_view: GBFVRightOperandPrepared<BE> = module.gbfv_right_operand_prepared_alloc_from_infos(&prepared);
            let carved: usize = BE::scratch_aligned(module.gbfv_plaintext_scaled_bytes_of_from_infos(&prepared));
            let steps: usize = module
                .gbfv_plaintext_scale_tmp_bytes(&pt_b, &prepared)
                .max(module.gbfv_right_operand_prepare_scaled_tmp_bytes(&prepared));
            with_scratch::<BE, _>(carved + steps, |scratch| -> Result<()> {
                let (mut scaled, mut rest) = scratch.borrow().take_gbfv_plaintext_scaled_scratch(&prepared);
                module.gbfv_plaintext_scale(&mut scaled, &pt_b, &prepared, &mut rest)?;
                assert_eq!(
                    scaled.ptxt_mod(),
                    prepared.ptxt_mod(),
                    "{context}: the carved scaled plaintext records t"
                );
                module.gbfv_right_operand_prepare_scaled(&mut from_view, &scaled, &prepared, &mut rest)
            })
            .unwrap();
            let mut got_view: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut got_view, 0xA5);
            module.mul_pt_into(&mut got_view, &ct_a, &from_view).unwrap();
            assert!(
                CiphertextState::of::<BE>(&got_view) == CiphertextState::of::<BE>(&want),
                "{context}: the carved scaled plaintext must prepare to the multiplier of the plaintext"
            );
        }
    }

    // Refusals.
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), CT_BASE2K);
    let narrow: GLWELayout = TestLayouts::ct_at(n, 1, 7 * CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &narrow, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&seven, &layout, pt.encoded_k());
    let scaled: GBFVPlaintextScaled<BE> = module.scale_plaintext(&pt, &prepared);
    let bytes: usize = module.gbfv_right_operand_prepare_scaled_tmp_bytes(&prepared);
    let refused = |res: &mut GBFVRightOperandPrepared<BE>,
                   pt: &GBFVPlaintextScaled<BE>,
                   ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                   bytes: usize,
                   message: &str| {
        let recorded = res.ptxt_mod().cloned();
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_right_operand_prepare_scaled(res, pt, ptxt_mod, scratch)
        })
        .expect_err(message);
        assert_eq!(err.to_string(), message);
        assert!(
            res.ptxt_mod().cloned() == recorded,
            "{message}: a refused preparation changed the recorded t"
        );
    };
    const OP: &str = "gbfv_right_operand_prepare_scaled";
    // Into a destination holding a prepared plaintext, which a refusal leaves as the product by
    // it shows; the operand checks precede the scratch check.
    let mut probe: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.encrypt(&mut probe, &pt, &prepared, &sk, &mut sources);
    let product_by = |pt: &GBFVRightOperandPrepared<BE>| {
        let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.mul_pt_into(&mut out, &probe, pt).unwrap();
        CiphertextState::of::<BE>(&out)
    };
    let mut res: GBFVRightOperandPrepared<BE> = prepare_scaled_plaintext(module, &scaled, &prepared).unwrap();
    let product: CiphertextState = product_by(&res);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    refused(
        &mut res,
        &scaled,
        &unprepared,
        0,
        &format!("{OP}: plaintext modulus not prepared"),
    );
    let unscaled: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(&prepared);
    refused(&mut res, &unscaled, &prepared, 0, &format!("{OP}: plaintext not scaled"));
    refused(
        &mut res,
        &module.scale_plaintext(&pt, &prepared_narrow),
        &prepared,
        0,
        &format!("{OP}: plaintext scaled for another ciphertext layout than the plaintext modulus serves"),
    );
    refused(
        &mut res,
        &module.scale_plaintext(&pt, &prepared_seven),
        &prepared,
        0,
        &format!("{OP}: the plaintext is scaled by another plaintext modulus than the one prepared"),
    );
    let wide_t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
    let mut res_wide_t: GBFVRightOperandPrepared<BE> =
        module.gbfv_right_operand_prepared_alloc_from_infos(&wide_t.prepared_layout(&layout, pt.encoded_k()));
    refused(
        &mut res_wide_t,
        &scaled,
        &prepared,
        0,
        &format!("{OP}: prepared plaintext allocated for another layout than the plaintext modulus serves"),
    );
    refused(
        &mut res,
        &scaled,
        &prepared,
        bytes - 1,
        &format!("{OP}: scratch below its query"),
    );
    assert!(
        product_by(&res) == product,
        "a refused preparation wrote the prepared plaintext"
    );
}

/// Multiplying two ciphertexts encrypts the product of the messages modulo `t`, for every test
/// modulus and unreduced 52-bit messages: `gbfv_mul` into a dirtied destination, which leaves its
/// operands unchanged, `gbfv_mul_assign`, bit for bit that product, `gbfv_mul` from an unnormalized
/// first operand, and into a destination of a lower precision from an unnormalized second operand.
/// Every product is canonical, records `t` and no noise estimate, and keeps the noise budget of the
/// average-case model of the product of its operands (`NoiseModel::product`) within one bit. Every
/// case runs at rank 1 on 17-bit and 13-bit digits, the only rank the product
/// supports.
pub fn test_gbfv_mul<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x10);
    let n: usize = module.n();
    for (rank, base2k) in RANK_RADIX.into_iter().filter(|(rank, _)| *rank == 1) {
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            TestLayouts::ct_in(n, base2k, rank, MUL_K),
            TestLayouts::ct_in(n, base2k, rank, 7 * CT_BASE2K),
        );
        let sk = module.secret(&layout, 1);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            let (m_a, m_b): (Vec<IBig>, Vec<IBig>) = (
                Host::pseudo_random(n, index as u64, 52),
                Host::pseudo_random(n, 400 + index as u64, 52),
            );
            let pt_a: GBFVPlaintextOwned<BE> = module.plaintext_holding(&m_a, base2k);
            let pt_b: GBFVPlaintextOwned<BE> = module.plaintext_holding(&m_b, base2k);
            let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt_a.encoded_k());
            let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &narrow, pt_a.encoded_k());
            let tsk = module.tensor_key(&layout, 1, MUL_K + prepared.t_k().as_usize());
            let encrypted = |pt: &GBFVPlaintextOwned<BE>, sources: &mut EncryptionSources| {
                let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module.encrypt(&mut ct, pt, &prepared, &sk, sources);
                ct
            };
            let (ct_a, ct_b) = (encrypted(&pt_a, &mut sources), encrypted(&pt_b, &mut sources));
            let model: NoiseModel = NoiseModel::new(&prepared, &layout, fresh_secret(&ct_a));
            let (noise_a, noise_b): (ModelNoise, ModelNoise) = (model.fresh(&ct_a), model.fresh(&ct_b));
            let noise_twice: ModelNoise = noise_a.times(2);
            let m_ab: Vec<IBig> = Host::negacyclic_product(&m_a, &m_b);
            let context = |form: &str| format!("rank={rank}, base2k={base2k}, t={:?}, {form}", ptxt_mod.ptxt_mod());
            let check = |ct: &GBFVCiphertextOwned<BE>,
                         operands: (&ModelNoise, Option<&ModelNoise>),
                         decrypt_with: &GBFVPlaintextModulusPrepared<BE>,
                         message: &[IBig],
                         form: &str| {
                let context: String = context(form);
                assert_eq!(
                    ct.ptxt_mod().map(|t| &**t),
                    Some(ptxt_mod),
                    "{context}: the product must record t"
                );
                assert!(ct.noise().is_none(), "{context}: the product keeps no noise estimate");
                assert!(
                    GLWEToBackendRef::<BE>::is_canonical(ct),
                    "{context}: the product is normalized"
                );
                assert_product_within_model(module, ct, &model, operands, MUL_K, &prepared, &tsk, &sk, &context);
                assert_decrypts_to_at(
                    ptxt_mod,
                    &decrypt(module, ct, decrypt_with, &sk, base2k),
                    &ptxt_mod.flatten(message).unwrap(),
                    base2k,
                    &context,
                );
            };

            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut res, 0x5A);
            let operands_before: [CiphertextState; 2] = [CiphertextState::of::<BE>(&ct_a), CiphertextState::of::<BE>(&ct_b)];
            module.mul_into(&mut res, &ct_a, &ct_b, &prepared, &tsk).unwrap();
            assert!(
                [CiphertextState::of::<BE>(&ct_a), CiphertextState::of::<BE>(&ct_b)] == operands_before,
                "{}: the product wrote an operand",
                context("into")
            );
            check(&res, (&noise_a, Some(&noise_b)), &prepared, &m_ab, "into");

            let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct_a);
            module.mul_assign(&mut acc, &ct_b, &prepared, &tsk).unwrap();
            assert!(
                CiphertextState::of::<BE>(&acc) == CiphertextState::of::<BE>(&res),
                "{}: not the product into a destination",
                context("assign")
            );

            let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.add_into(&mut twice, &ct_a, &ct_a).unwrap();
            assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
            let m_2ab: Vec<IBig> = Host::sum(&m_ab, &m_ab);
            let mut res_unnormalized: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module
                .mul_into(&mut res_unnormalized, &twice, &ct_b, &prepared, &tsk)
                .unwrap();
            check(
                &res_unnormalized,
                (&noise_twice, Some(&noise_b)),
                &prepared,
                &m_2ab,
                "into from an unnormalized operand",
            );

            let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            HostCiphertext::dirty::<BE>(&mut res_narrow, 0xA5);
            module.mul_into(&mut res_narrow, &ct_b, &twice, &prepared, &tsk).unwrap();
            check(
                &res_narrow,
                (&noise_b, Some(&noise_twice)),
                &prepared_narrow,
                &m_2ab,
                "into a narrower destination",
            );
        }
    }
}

/// Multiplying two ciphertexts refuses, before writing: operands without a plaintext modulus
/// or under different ones, a destination of another rank than the operands, operands of rank
/// 2, a plaintext modulus not prepared, prepared for another digit width or another modulus
/// than the operands record, a tensor key that does not cover the product, and an arena below
/// its query.
pub fn test_gbfv_mul_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x11);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, MUL_K);
    let sk = module.secret(&layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&seven, &layout, pt.encoded_k());
    let tsk = module.tensor_key(&layout, 1, MUL_K + prepared.t_k().as_usize());
    let encrypted = |prepared: &GBFVPlaintextModulusPrepared<BE>, sources: &mut EncryptionSources| {
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, prepared, &sk, sources);
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let ct_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let bytes: usize = module.gbfv_mul_tmp_bytes(&layout, &layout, &layout, &prepared, &tsk);
    let into =
        |dst: &mut GBFVCiphertextOwned<BE>,
         a: &GBFVCiphertextOwned<BE>,
         b: &GBFVCiphertextOwned<BE>,
         prepared: &GBFVPlaintextModulusPrepared<BE>,
         tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
         bytes: usize| { with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mul(dst, a, b, prepared, tsk, scratch)) };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_mul: an operand records no plaintext modulus", |dst| {
        into(dst, &ct, &fresh, &prepared, &tsk, 0)
    });
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul: operands record different plaintext moduli",
        |dst| into(dst, &ct, &ct_seven, &prepared, &tsk, 0),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 2, MUL_K));
    CiphertextState::assert_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_mul: first operand and destination ranks differ",
        |dst| into(dst, &ct, &ct, &prepared, &tsk, 0),
    );
    let mut rank2_operand: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 2, MUL_K));
    rank2_operand.set_ptxt_mod(Arc::new(ptxt_mod.clone()));
    CiphertextState::assert_refused::<BE>(&mut rank2, false, "gbfv_mul: only rank 1 is supported", |dst| {
        into(dst, &rank2_operand, &rank2_operand, &prepared, &tsk, 0)
    });
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_mul: plaintext modulus not prepared", |dst| {
        into(dst, &ct, &ct, &unprepared, &tsk, 0)
    });
    let layout50: GLWELayout = GLWELayout {
        base2k: BASE2K[1].into(),
        ..layout
    };
    let prepared50: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout50, pt.encoded_k());
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul: plaintext modulus prepared for another degree or base2k than the ciphertexts",
        |dst| into(dst, &ct, &ct, &prepared50, &tsk, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul: the ciphertexts record another plaintext modulus than the prepared one",
        |dst| into(dst, &ct, &ct, &prepared_seven, &tsk, 0),
    );
    let short_tsk = module.tensor_key(&layout, 1, MUL_K);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul: the tensor key does not cover the product",
        |dst| into(dst, &ct, &ct, &prepared, &short_tsk, 0),
    );
    let tsk50 = module.tensor_key(&layout50, 1, MUL_K + prepared.t_k().as_usize());
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_mul: tensor key and ciphertext base2k differ", |dst| {
        into(dst, &ct, &ct, &prepared, &tsk50, 0)
    });
    let tsk_rank2 = module.tensor_key(&TestLayouts::ct_at(n, 2, MUL_K), 1, MUL_K + prepared.t_k().as_usize());
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_mul: tensor key and ciphertext ranks differ", |dst| {
        into(dst, &ct, &ct, &prepared, &tsk_rank2, 0)
    });
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_mul: scratch below its query", |dst| {
        into(dst, &ct, &ct, &prepared, &tsk, bytes - 1)
    });
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    CiphertextState::assert_refused::<BE>(
        &mut acc,
        true,
        "gbfv_mul_assign: operands record different plaintext moduli",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_mul_assign(dst, &ct_seven, &prepared, &tsk, scratch)),
    );
    CiphertextState::assert_refused::<BE>(&mut acc, true, "gbfv_mul_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(bytes - 1, |scratch| {
            module.gbfv_mul_assign(dst, &ct, &prepared, &tsk, scratch)
        })
    });
}

/// Multiplying by a prepared ciphertext gives, digit for digit and in its metadata, the
/// product of [`GBFVMulOps::gbfv_mul`] with the prepared ciphertext as its first operand,
/// for every test modulus: `gbfv_mul_prepared` into a dirtied destination, reusing the
/// prepared ciphertext for a second product, `gbfv_mul_prepared_assign`, and into a narrower
/// destination from an unnormalized operand. Every product decrypts to the product of the
/// messages modulo `t` and keeps the noise budget of the average-case model of the product of
/// its operands within one bit.
pub fn test_gbfv_mul_prepared<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x12);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (TestLayouts::ct_at(n, 1, MUL_K), TestLayouts::ct_at(n, 1, 7 * CT_BASE2K));
    let sk = module.secret(&layout, 1);
    for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
        let messages: Vec<Vec<IBig>> = (0..3)
            .map(|i| Host::pseudo_random(n, 500 + 10 * i + index as u64, 52))
            .collect();
        let pts: Vec<GBFVPlaintextOwned<BE>> = messages.iter().map(|m| module.plaintext_holding(m, CT_BASE2K)).collect();
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pts[0].encoded_k());
        let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &narrow, pts[0].encoded_k());
        let tsk = module.tensor_key(&layout, 1, MUL_K + prepared.t_k().as_usize());
        let cts: Vec<GBFVCiphertextOwned<BE>> = pts
            .iter()
            .map(|pt| {
                let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module.encrypt(&mut ct, pt, &prepared, &sk, &mut sources);
                ct
            })
            .collect();
        let (ct_a, ct_b, ct_c) = (&cts[0], &cts[1], &cts[2]);
        let model: NoiseModel = NoiseModel::new(&prepared, &layout, fresh_secret(ct_a));
        let noise_b: ModelNoise = model.fresh(ct_b);
        let b: GBFVLeftOperandPrepared<BE> = module.prepare_ciphertext(ct_b, &prepared);
        let check = |got: &GBFVCiphertextOwned<BE>,
                     (want, a): (&GBFVCiphertextOwned<BE>, &ModelNoise),
                     decrypt_with: &GBFVPlaintextModulusPrepared<BE>,
                     message: &[IBig],
                     form: &str| {
            let context: String = format!("t={:?}, {form}", ptxt_mod.ptxt_mod());
            assert!(
                CiphertextState::of::<BE>(got) == CiphertextState::of::<BE>(want),
                "{context}: not the unprepared product"
            );
            assert_product_within_model(
                module,
                got,
                &model,
                (&noise_b, Some(a)),
                MUL_K,
                &prepared,
                &tsk,
                &sk,
                &context,
            );
            assert_decrypts_to(
                ptxt_mod,
                &decrypt(module, got, decrypt_with, &sk, CT_BASE2K),
                &ptxt_mod.flatten(message).unwrap(),
                &context,
            );
        };
        let unprepared = |dst_layout: &GLWELayout, a: &GBFVCiphertextOwned<BE>| {
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(dst_layout);
            module.mul_into(&mut res, ct_b, a, &prepared, &tsk).unwrap();
            res
        };

        for (a, m, form) in [
            (ct_a, &messages[0], "into"),
            (ct_c, &messages[2], "into, reusing the prepared ciphertext"),
        ] {
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut res, 0x5A);
            let a_before: CiphertextState = CiphertextState::of::<BE>(a);
            module.mul_prepared_into(&mut res, a, &b, &prepared, &tsk).unwrap();
            assert!(
                CiphertextState::of::<BE>(a) == a_before,
                "{form}: the product wrote its operand"
            );
            check(
                &res,
                (&unprepared(&layout, a), &model.fresh(a)),
                &prepared,
                &Host::negacyclic_product(m, &messages[1]),
                form,
            );
        }

        let m_ab: Vec<IBig> = Host::negacyclic_product(&messages[0], &messages[1]);
        let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(ct_a);
        module.mul_prepared_assign(&mut acc, &b, &prepared, &tsk).unwrap();
        check(
            &acc,
            (&unprepared(&layout, ct_a), &model.fresh(ct_a)),
            &prepared,
            &m_ab,
            "assign",
        );

        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.add_into(&mut twice, ct_a, ct_a).unwrap();
        assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
        let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
        HostCiphertext::dirty::<BE>(&mut res_narrow, 0xA5);
        module
            .mul_prepared_into(&mut res_narrow, &twice, &b, &prepared, &tsk)
            .unwrap();
        check(
            &res_narrow,
            (&unprepared(&narrow, &twice), &model.fresh(ct_a).times(2)),
            &prepared_narrow,
            &Host::sum(&m_ab, &m_ab),
            "into a narrower destination from an unnormalized operand",
        );
    }
}

/// Squaring gives, digit for digit and in its metadata, the product of
/// [`GBFVMulOps::gbfv_mul`] of the ciphertext by itself, for every test modulus:
/// `gbfv_square` into a dirtied destination and `gbfv_square_assign`, of a fresh and of an
/// unnormalized ciphertext. Every square decrypts to the square of the message modulo `t` and
/// keeps the noise budget of the average-case model of the square of its operand within one bit.
pub fn test_gbfv_square<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x13);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, MUL_K);
    let sk = module.secret(&layout, 1);
    for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
        let m: Vec<IBig> = Host::pseudo_random(n, 600 + index as u64, 52);
        let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&m, CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt.encoded_k());
        let tsk = module.tensor_key(&layout, 1, MUL_K + prepared.t_k().as_usize());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.add_into(&mut twice, &ct, &ct).unwrap();
        assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
        let model: NoiseModel = NoiseModel::new(&prepared, &layout, fresh_secret(&ct));
        let noise: ModelNoise = model.fresh(&ct);
        let m_sq: Vec<IBig> = Host::negacyclic_product(&m, &m);
        let m_2sq: Vec<IBig> = Host::sum(&m_sq, &m_sq);
        for (a, a_noise, message, form) in [
            (&ct, noise.clone(), m_sq.clone(), "fresh"),
            (&twice, noise.times(2), Host::sum(&m_2sq, &m_2sq), "unnormalized"),
        ] {
            let context: String = format!("t={:?}, {form}", ptxt_mod.ptxt_mod());
            let mut want: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.mul_into(&mut want, a, a, &prepared, &tsk).unwrap();
            assert_product_within_model(module, &want, &model, (&a_noise, None), MUL_K, &prepared, &tsk, &sk, &context);
            assert_decrypts_to(
                ptxt_mod,
                &decrypt(module, &want, &prepared, &sk, CT_BASE2K),
                &ptxt_mod.flatten(&message).unwrap(),
                &context,
            );

            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut res, 0x5A);
            let a_before: CiphertextState = CiphertextState::of::<BE>(a);
            module.square_into(&mut res, a, &prepared, &tsk).unwrap();
            assert!(
                CiphertextState::of::<BE>(a) == a_before,
                "{context}: the square wrote its operand"
            );
            assert!(
                CiphertextState::of::<BE>(&res) == CiphertextState::of::<BE>(&want),
                "{context}: square_into is not the product by itself"
            );

            let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(a);
            module.square_assign(&mut acc, &prepared, &tsk).unwrap();
            assert!(
                CiphertextState::of::<BE>(&acc) == CiphertextState::of::<BE>(&want),
                "{context}: square_assign is not the product by itself"
            );
        }
    }
}

/// Preparing a ciphertext refuses, before writing: a ciphertext without a plaintext modulus,
/// a plaintext modulus not prepared or another than the ciphertext records, a prepared
/// ciphertext allocated for another layout, and an arena below its query. Multiplying by a
/// prepared ciphertext refuses: a ciphertext without a plaintext modulus or under another one,
/// a prepared ciphertext not prepared or of another degree, a destination of another rank, a
/// tensor key that does not cover the product, and an arena below its query. Squaring refuses
/// a plaintext modulus another than the ciphertext records, a tensor key that does not cover
/// the product and an arena below its query.
pub fn test_gbfv_mul_prepared_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x14);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (TestLayouts::ct_at(n, 1, MUL_K), TestLayouts::ct_at(n, 1, 7 * CT_BASE2K));
    let sk = module.secret(&layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&seven, &layout, pt.encoded_k());
    let tsk = module.tensor_key(&layout, 1, MUL_K + prepared.t_k().as_usize());
    let short_tsk = module.tensor_key(&layout, 1, MUL_K);
    let encrypted = |prepared: &GBFVPlaintextModulusPrepared<BE>, sources: &mut EncryptionSources| {
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, prepared, &sk, sources);
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let ct_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    // Preparation.
    let prepare_bytes: usize = module.gbfv_left_operand_prepare_tmp_bytes(&layout, &prepared);
    let assert_prepare_refused = |res: &mut GBFVLeftOperandPrepared<BE>,
                                  a: &GBFVCiphertextOwned<BE>,
                                  ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                                  bytes: usize,
                                  message: &str| {
        let recorded = res.ptxt_mod().cloned();
        let err =
            with_scratch::<BE, _>(bytes, |scratch| module.gbfv_left_operand_prepare(res, a, ptxt_mod, scratch)).unwrap_err();
        assert_eq!(err.to_string(), message);
        assert!(
            res.ptxt_mod().cloned() == recorded,
            "{message}: a refused preparation changed the recorded t"
        );
    };
    // Into a destination holding a prepared ciphertext, which a refusal leaves as the product by
    // it shows; the operand checks precede the scratch check.
    let product_by = |b: &GBFVLeftOperandPrepared<BE>| {
        let mut out: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.mul_prepared_into(&mut out, &ct, b, &prepared, &tsk).unwrap();
        CiphertextState::of::<BE>(&out)
    };
    let mut res: GBFVLeftOperandPrepared<BE> = module.prepare_ciphertext(&ct, &prepared);
    let product: CiphertextState = product_by(&res);
    assert_prepare_refused(
        &mut res,
        &fresh,
        &prepared,
        0,
        "gbfv_left_operand_prepare: an operand records no plaintext modulus",
    );
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    assert_prepare_refused(
        &mut res,
        &ct,
        &unprepared,
        0,
        "gbfv_left_operand_prepare: plaintext modulus not prepared",
    );
    assert_prepare_refused(
        &mut res,
        &ct,
        &prepared_seven,
        0,
        "gbfv_left_operand_prepare: the ciphertexts record another plaintext modulus than the prepared one",
    );
    let mut res_narrow: GBFVLeftOperandPrepared<BE> = module.gbfv_left_operand_prepared_alloc_from_infos(&narrow, &prepared);
    assert_prepare_refused(
        &mut res_narrow,
        &ct,
        &prepared,
        0,
        "gbfv_left_operand_prepare: prepared ciphertext allocated for another layout",
    );
    assert_prepare_refused(
        &mut res,
        &ct,
        &prepared,
        prepare_bytes - 1,
        "gbfv_left_operand_prepare: scratch below its query",
    );
    assert!(
        product_by(&res) == product,
        "a refused preparation wrote the prepared ciphertext"
    );

    // Multiplication by a prepared ciphertext.
    let b: GBFVLeftOperandPrepared<BE> = module.prepare_ciphertext(&ct, &prepared);
    let bytes: usize = module.gbfv_mul_prepared_tmp_bytes(&layout, &layout, &b, &prepared, &tsk);
    let into =
        |dst: &mut GBFVCiphertextOwned<BE>,
         a: &GBFVCiphertextOwned<BE>,
         b: &GBFVLeftOperandPrepared<BE>,
         tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
         bytes: usize| { with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mul_prepared(dst, a, b, tsk, scratch)) };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared: the ciphertext records no plaintext modulus",
        |dst| into(dst, &fresh, &b, &tsk, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared: the ciphertexts record different plaintext moduli",
        |dst| into(dst, &ct_seven, &b, &tsk, 0),
    );
    let b_unprepared: GBFVLeftOperandPrepared<BE> = module.gbfv_left_operand_prepared_alloc_from_infos(&layout, &prepared);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared: prepared ciphertext not prepared",
        |dst| into(dst, &ct, &b_unprepared, &tsk, 0),
    );
    let half: GLWELayout = TestLayouts::ct_at(n / 2, 1, MUL_K);
    let prepared_half: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &half, pt.encoded_k());
    let mut zero_half: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&half);
    zero_half.set_ptxt_mod(Arc::new(ptxt_mod.clone()));
    let b_half: GBFVLeftOperandPrepared<BE> = module.prepare_ciphertext(&zero_half, &prepared_half);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared: prepared ciphertext and ciphertext degrees, base2k or ranks differ",
        |dst| into(dst, &ct, &b_half, &tsk, 0),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(n, 2, MUL_K));
    CiphertextState::assert_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_mul_prepared: ciphertext operand and destination ranks differ",
        |dst| into(dst, &ct, &b, &tsk, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_mul_prepared: the tensor key does not cover the product",
        |dst| into(dst, &ct, &b, &short_tsk, 0),
    );
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_mul_prepared: scratch below its query", |dst| {
        into(dst, &ct, &b, &tsk, bytes - 1)
    });
    let mut acc_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    CiphertextState::assert_refused::<BE>(
        &mut acc_seven,
        true,
        "gbfv_mul_prepared_assign: the ciphertexts record different plaintext moduli",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_mul_prepared_assign(dst, &b, &tsk, scratch)),
    );
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    CiphertextState::assert_refused::<BE>(&mut acc, true, "gbfv_mul_prepared_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(bytes - 1, |scratch| module.gbfv_mul_prepared_assign(dst, &b, &tsk, scratch))
    });

    // Squaring.
    let square_bytes: usize = module.gbfv_square_tmp_bytes(&layout, &layout, &prepared, &tsk);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_square: the ciphertexts record another plaintext modulus than the prepared one",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_square(dst, &ct, &prepared_seven, &tsk, scratch)),
    );
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_square: scratch below its query", |dst| {
        with_scratch::<BE, _>(square_bytes - 1, |scratch| {
            module.gbfv_square(dst, &ct, &prepared, &tsk, scratch)
        })
    });
    CiphertextState::assert_refused::<BE>(
        &mut acc,
        true,
        "gbfv_square_assign: the tensor key does not cover the product",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_square_assign(dst, &prepared, &short_tsk, scratch)),
    );
    CiphertextState::assert_refused::<BE>(&mut acc, true, "gbfv_square_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(square_bytes - 1, |scratch| {
            module.gbfv_square_assign(dst, &prepared, &tsk, scratch)
        })
    });
}

/// The two products by `t` of the ciphertext multiplication agree digit for digit and in their
/// metadata: term by term in the coefficient domain and through the transform domain, for every
/// test modulus with at most three terms and a three-term `X^3 + X^2 - 5`, on a fresh and an
/// unnormalized ciphertext, both flagged canonical. The prepared modulus records the terms of `t`.
pub fn test_gbfv_mul_scale_by_t_paths<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GLWERotate<BE>
        + GLWEMulPreparedPlainSum<BE>
        + CnvOps<BE>
        + CnvPVecBytesOf
        + GLWEMulPlain<BE>
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>,
{
    use crate::{
        layouts::SPARSE_T_MAX_TERMS,
        reference::mul::{scale_by_t_dense, scale_by_t_dense_tmp_bytes, scale_by_t_sparse, scale_by_t_sparse_tmp_bytes},
    };
    let mut sources: EncryptionSources = EncryptionSources::new(0x15);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct_at(n, 1, MUL_K);
    let sk = module.secret(&layout, 1);
    let three_terms: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-5, 0, 1, 1]).unwrap();
    for ptxt_mod in TestModuli::encryption().iter().chain([&three_terms]) {
        let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 7, 52), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt.encoded_k());
        let stride: usize = n / ptxt_mod.n();
        let terms: Vec<usize> = (0..ptxt_mod.n())
            .filter(|&i| ptxt_mod.ptxt_mod()[i] != IBig::ZERO)
            .map(|i| i * stride)
            .collect();
        assert_eq!(prepared.t_terms(), terms.as_slice(), "t={:?}: terms", ptxt_mod.ptxt_mod());
        if terms.len() > SPARSE_T_MAX_TERMS {
            continue;
        }
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, &prepared, &sk, &mut sources);
        let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.add_into(&mut twice, &ct, &ct).unwrap();
        for (a, form) in [(&ct, "fresh"), (&twice, "unnormalized")] {
            let scaled = prepared.scaled_by_t_layout(a);
            let mut sparse: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&scaled);
            let mut dense: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&scaled);
            HostCiphertext::dirty::<BE>(&mut sparse, 0x5A);
            HostCiphertext::dirty::<BE>(&mut dense, 0xA5);
            with_scratch::<BE, _>(scale_by_t_sparse_tmp_bytes(module, a, &prepared), |scratch| {
                scale_by_t_sparse(module, &mut sparse, a, &prepared, scratch)
            });
            with_scratch::<BE, _>(scale_by_t_dense_tmp_bytes(module, a, &prepared), |scratch| {
                scale_by_t_dense(module, &mut dense, a, &prepared, scratch)
            });
            assert!(
                CiphertextState::of::<BE>(&sparse) == CiphertextState::of::<BE>(&dense),
                "t={:?}, {form}: the coefficient-domain product by t differs in its digits or metadata",
                ptxt_mod.ptxt_mod()
            );
            assert!(
                GLWEToBackendRef::<BE>::is_canonical(&sparse) && GLWEToBackendRef::<BE>::is_canonical(&dense),
                "t={:?}, {form}: not normalized",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// The bytes [`GBFVRightOperandPreparedFactory::gbfv_right_operand_prepared_bytes_of_from_infos`]
/// reports are those the allocation holds, for every test modulus and ciphertexts of the module
/// degree and of a quarter of it.
pub fn test_gbfv_right_operand_prepared_bytes_of_from_infos<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let n: usize = module.n();
    for ptxt_mod in TestModuli::encryption().iter().filter(|t| t.n() <= n / 4) {
        for layout in [TestLayouts::ct_at(n, 1, MUL_K), TestLayouts::ct_at(n / 4, 1, 7 * CT_BASE2K)] {
            let infos = ptxt_mod.prepared_layout(&layout, TorusPrecision(3 * CT_BASE2K as u32));
            let res: GBFVRightOperandPrepared<BE> = module.gbfv_right_operand_prepared_alloc_from_infos(&infos);
            assert_eq!(
                module.gbfv_right_operand_prepared_bytes_of_from_infos(&infos),
                BE::len_bytes(res.cnv().data()),
                "t={:?}, n={}",
                ptxt_mod.ptxt_mod(),
                layout.n.as_usize()
            );
        }
    }
}

/// The bytes [`GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepared_bytes_of_from_infos`]
/// reports are those the allocation holds, for every test modulus and ciphertexts of the module
/// degree and of a quarter of it, of ranks 1 and 2.
pub fn test_gbfv_left_operand_prepared_bytes_of_from_infos<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVMulImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let n: usize = module.n();
    for ptxt_mod in TestModuli::encryption().iter().filter(|t| t.n() <= n / 4) {
        for layout in [
            TestLayouts::ct_at(n, 1, MUL_K),
            TestLayouts::ct_at(n / 4, 1, 7 * CT_BASE2K),
            TestLayouts::ct_at(n, 2, MUL_K),
        ] {
            let infos = ptxt_mod.prepared_layout(&layout, TorusPrecision(3 * CT_BASE2K as u32));
            let res: GBFVLeftOperandPrepared<BE> = module.gbfv_left_operand_prepared_alloc_from_infos(&layout, &infos);
            assert_eq!(
                module.gbfv_left_operand_prepared_bytes_of_from_infos(&layout, &infos),
                BE::len_bytes(res.cnv().data()),
                "t={:?}, n={}, rank={}",
                ptxt_mod.ptxt_mod(),
                layout.n.as_usize(),
                layout.rank.as_usize()
            );
        }
    }
}
