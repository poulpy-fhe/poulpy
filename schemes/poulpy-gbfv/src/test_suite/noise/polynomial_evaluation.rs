//! Polynomial evaluation: digit removal, the precision drop and its refusals.

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::{GLWELayout, GLWEToBackendRef, LWEInfos, Parity, TorusPrecision};
use poulpy_hal::layouts::{DataView, Module};

use crate::{
    api::{GBFVPlaintextModulusPreparedFactory, GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory},
    bootstrapping::polynomial::lowest_digit_removal_polynomial,
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextModulusPreparedLayout, GBFVPlaintextOwned, GBFVPolynomialCoefficient, GBFVPolynomialPrepared,
    },
    oep::{GBFVAddImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVMulImpl, GBFVPolynomialEvaluationImpl},
    test_suite::helpers::{
        BASE2K, Host, HostCiphertext, TestLayouts, TestModuli,
        encoding::EncodingTestOps,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, decrypt, noise_budget,
        },
        polynomial_evaluation::{DIGIT_P, DigitRemovalCase, DigitRemovalPlain, POLY_K, PolynomialEvaluationTestOps},
    },
};

/// Evaluating the lowest digit removal polynomial modulo `p^2`, `p = 2^16 + 1`, `B = 2`, removes
/// the lowest digit of every slot `p m + e`, `|e| <= B`, of a BFV ciphertext under `t = p^2`
/// and of a GBFV ciphertext under `t = (X^32 - 2)^2`, both of characteristic `p^2`: the slots of
/// the result are `p m` modulo `p^2`. The polynomial, of degree at most 9, is precomputed odd,
/// its coefficients flattened modulo `t` beforehand. The same polynomial plus `7`, precomputed
/// of full parity, adds the constant: the slots are `p m + 7`. Both composed with a ring
/// element `el` of random slots `s` modulo `p^2`, folded into the precomputation, give the
/// slots `s p m` and `s (p m + 7)`, also for an `el` of degree 4, below the backend's minimum
/// degree. Every result records `t`, has
/// no noise estimate and a positive noise budget.
pub fn test_gbfv_polynomial_eval_digit_removal<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x18);
    let q: UBig = UBig::from(DIGIT_P) * UBig::from(DIGIT_P);
    for (index, (label, t0, t)) in TestModuli::digit_removal().iter().enumerate() {
        let case: DigitRemovalCase<BE> = DigitRemovalCase::new(module, t0, t, 900 + 10 * index as u64, &mut sources);
        let mut g: Vec<IBig> = case.f.clone();
        g[0] += 7;
        // An `el` of degree 4, below the backend's minimum degree, standing for its embedding.
        let small: Vec<IBig> = Host::pseudo_random(4, 950 + index as u64, 20);
        let small_el: GBFVPlaintextOwned<BE> = module.plaintext_holding(&small, CT_BASE2K);
        let small_slots: Vec<UBig> = module
            .retrieve(&case.encoder, &Host::embedded(&small, 512), case.sparsity)
            .unwrap();
        for (coeffs, el, parity, constant, form) in [
            (&case.f, None, Parity::Odd, 0u64, "digit removal, odd"),
            (&g, None, Parity::Full, 7, "digit removal plus 7, full parity"),
            (
                &case.f,
                Some((&case.el, &case.el_slots)),
                Parity::Odd,
                0,
                "el times digit removal, odd",
            ),
            (
                &g,
                Some((&case.el, &case.el_slots)),
                Parity::Full,
                7,
                "el times digit removal plus 7, full parity",
            ),
            (
                &g,
                Some((&small_el, &small_slots)),
                Parity::Full,
                7,
                "el of degree 4 times digit removal plus 7, full parity",
            ),
        ] {
            let context: String = format!("{label}, {form}");
            let poly: GBFVPolynomialPrepared<BE> = module
                .prepare_polynomial(coeffs, el.map(|(el, _)| el), parity, &case.prepared)
                .unwrap();
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&case.ct);
            HostCiphertext::dirty::<BE>(&mut res, 0x5A);
            module
                .evaluate_polynomial(&mut res, &case.ct, &poly, &case.prepared, &case.tsk)
                .unwrap();
            assert_eq!(res.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
            assert!(res.noise().is_none(), "{context}: keeps no noise estimate");
            let budget: f64 = noise_budget(module, &res, &case.sk);
            assert!(budget > 0.0, "{context}: no noise budget left ({budget})");
            let decrypted: Vec<IBig> = decrypt(module, &res, &case.prepared, &case.sk, CT_BASE2K);
            let want: Vec<UBig> = case
                .messages
                .iter()
                .enumerate()
                .map(|(slot, &m)| {
                    let removed: UBig = UBig::from(DIGIT_P) * UBig::from(m) + UBig::from(constant);
                    match el {
                        Some((_, slots)) => (&slots[slot] * removed) % &q,
                        None => removed % &q,
                    }
                })
                .collect();
            assert_eq!(
                module.retrieve(&case.encoder, &decrypted, case.sparsity).unwrap(),
                want,
                "{context}: the slots are not (el) (p m + {constant})"
            );
        }
    }
}

/// Precomputing a polynomial refuses a plaintext modulus not prepared, a polynomial of degree
/// below 1, coefficients that break the parity, one wider than the plaintexts the modulus
/// serves (`|c| > 2^(pt_k - 2)`, the bound itself being accepted), and an `el` of another digit
/// width; evaluating refuses a ciphertext without a plaintext modulus, a plaintext modulus
/// prepared for another layout, and a polynomial precomputed for another plaintext modulus.
pub fn test_gbfv_polynomial_eval_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x19);
    let [(_, t0, t), (_, other_t0, other_t)] = TestModuli::digit_removal();
    let case: DigitRemovalCase<BE> = DigitRemovalCase::new(module, &t0, &t, 950, &mut sources);
    let refused = |coeffs: &[IBig], parity: Parity, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>, message: &str| {
        let err = module
            .prepare_polynomial(coeffs, None, parity, ptxt_mod)
            .err()
            .expect("refused");
        assert_eq!(err.to_string(), message);
    };
    let layout: GLWELayout = TestLayouts::ct_at(512, 1, POLY_K);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&t.prepared_layout(&layout, case.prepared.pt_k()));
    refused(
        &case.f,
        Parity::Odd,
        &unprepared,
        "gbfv_polynomial_prepare_host: plaintext modulus not prepared",
    );
    refused(
        &[IBig::from(3)],
        Parity::Full,
        &case.prepared,
        "gbfv_polynomial_prepare_host: the polynomial must have degree at least 1",
    );
    refused(
        &case.f,
        Parity::Even,
        &case.prepared,
        "gbfv_polynomial_prepare_host: the coefficient of x^1 breaks the parity of the polynomial",
    );
    // `|c| <= 2^(pt_k - 2)` is accepted, one more refused.
    let bound: IBig = IBig::ONE << (case.prepared.pt_k().as_usize() - 2);
    module
        .prepare_polynomial(&[IBig::ZERO, -&bound], None, Parity::Odd, &case.prepared)
        .unwrap();
    let wide: Vec<IBig> = vec![IBig::ZERO, &bound + IBig::ONE];
    refused(
        &wide,
        Parity::Odd,
        &case.prepared,
        "gbfv_polynomial_prepare_host: a coefficient is wider than the plaintext modulus is prepared for",
    );

    let el50: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(512, 3, 20), BASE2K[1]);
    let err = module
        .prepare_polynomial(&case.f, Some(&el50), Parity::Odd, &case.prepared)
        .err()
        .expect("refused");
    assert_eq!(
        err.to_string(),
        "gbfv_polynomial_prepare_host: plaintext and ciphertext base2k differ"
    );

    let poly: GBFVPolynomialPrepared<BE> = module.prepare_polynomial(&case.f, None, Parity::Odd, &case.prepared).unwrap();
    let other: DigitRemovalCase<BE> = DigitRemovalCase::new(module, &other_t0, &other_t, 960, &mut sources);
    let poly_other: GBFVPolynomialPrepared<BE> = module
        .prepare_polynomial(&other.f, None, Parity::Odd, &other.prepared)
        .unwrap();
    let eval =
        |dst: &mut GBFVCiphertextOwned<BE>,
         x: &GBFVCiphertextOwned<BE>,
         poly: &GBFVPolynomialPrepared<BE>,
         ptxt_mod: &GBFVPlaintextModulusPrepared<BE>| { module.evaluate_polynomial(dst, x, poly, ptxt_mod, &case.tsk) };
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_eval: the ciphertext records no plaintext modulus",
        |dst| eval(dst, &fresh, &poly, &case.prepared),
    );
    let elsewhere: GBFVPlaintextModulusPrepared<BE> =
        module.prepare_ptxt_mod(&t, &TestLayouts::ct_at(512, 1, POLY_K - CT_BASE2K), case.prepared.pt_k());
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_eval: plaintext modulus prepared for another ciphertext layout",
        |dst| eval(dst, &case.ct, &poly, &elsewhere),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_eval: the polynomial is precomputed for another plaintext modulus",
        |dst| eval(dst, &case.ct, &poly_other, &case.prepared),
    );
}

/// A polynomial evaluated with a precision drop per product, the powers and the giant-step
/// products at the lower precision of their factors less the drop, gives the same slots as
/// without one and keeps its noise budget: the digit removal polynomial, times `el`, for both
/// moduli of the digit removal tests, with drops of 4 and 8 bits. The budget a drop costs,
/// averaged over 8 independent draws (messages, secret, tensor key and encryption), is at most
/// 1 bit: per draw the cost has a mean within 0.1 bit of zero and a standard deviation of about
/// 0.45 bits (64 draws per modulus and drop), so 1 bit lies over 5 standard deviations of the
/// average above its mean.
pub fn test_gbfv_polynomial_eval_level_drop<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
{
    const DRAWS: u8 = 8;
    for (index, (label, t0, t)) in TestModuli::digit_removal().iter().enumerate() {
        let mut cost: [f64; 2] = [0.0; 2];
        for draw in 0..DRAWS {
            let tag: u8 = 0x1D + DRAWS * index as u8 + draw;
            let seed: u64 = 1900 + 10 * u64::from(DRAWS * index as u8 + draw);
            let (plain, pt) = DigitRemovalPlain::new(module, t0, t, seed);
            let layout: GLWELayout = TestLayouts::ct_at(512, 1, POLY_K);
            let sk = module.secret(&layout, tag);
            let tsk = module.tensor_key(&layout, tag, POLY_K + plain.prepared.t_k().as_usize());
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.encrypt(&mut ct, &pt, &plain.prepared, &sk, &mut EncryptionSources::new(tag));
            let mut poly: GBFVPolynomialPrepared<BE> = module
                .prepare_polynomial(&plain.f, Some(&plain.el), Parity::Odd, &plain.prepared)
                .unwrap();
            assert_eq!(poly.level_drop(), TorusPrecision(0), "no drop by default");
            let mut reference: Option<(Vec<UBig>, f64)> = None;
            for (step, drop) in [0u32, 4, 8].into_iter().enumerate() {
                let context: String = format!("{label}, draw {draw}, drop {drop}");
                poly.set_level_drop(TorusPrecision(drop));
                let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct);
                module
                    .evaluate_polynomial(&mut res, &ct, &poly, &plain.prepared, &tsk)
                    .unwrap();
                assert_eq!(res.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
                let budget: f64 = noise_budget(module, &res, &sk);
                let decrypted: Vec<IBig> = decrypt(module, &res, &plain.prepared, &sk, CT_BASE2K);
                let slots: Vec<UBig> = module.retrieve(&plain.encoder, &decrypted, plain.sparsity).unwrap();
                match &reference {
                    None => reference = Some((slots, budget)),
                    Some((want, base)) => {
                        assert_eq!(&slots, want, "{context}: other slots than without a drop");
                        cost[step - 1] += (base - budget) / f64::from(DRAWS);
                    }
                }
            }
        }
        for (drop, cost) in [4, 8].into_iter().zip(cost) {
            assert!(
                cost <= 1.0,
                "{label}, drop {drop}: costs {cost} bits of budget on average over {DRAWS} draws"
            );
        }
    }
}

/// The bytes [`GBFVPolynomialPreparedFactory::gbfv_polynomial_prepared_bytes_of_from_infos`]
/// reports are those [`GBFVPolynomialPreparedFactory::gbfv_polynomial_prepared_alloc_from_infos`]
/// allocates, for both moduli of the digit removal tests, the digit removal polynomial (odd), it
/// plus a constant (full parity), a polynomial whose blocks have zeros and a constant.
pub fn test_gbfv_polynomial_prepared_bytes_of_from_infos<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
{
    let layout: GLWELayout = TestLayouts::ct_at(module.n(), 1, POLY_K);
    let f: Vec<IBig> = Host::centered(
        &lowest_digit_removal_polynomial(&UBig::from(DIGIT_P), 2).unwrap(),
        &(UBig::from(DIGIT_P) * UBig::from(DIGIT_P)),
    );
    let mut g: Vec<IBig> = f.clone();
    g[0] += 7;
    let gaps: Vec<IBig> = [0, 3, 0, 0, 0, 0, 0, -5, 0, 0, 0, 0, 1].map(IBig::from).to_vec();
    for (_, _, t) in TestModuli::digit_removal() {
        let infos: GBFVPlaintextModulusPreparedLayout = t.prepared_layout(&layout, TorusPrecision(3 * CT_BASE2K as u32));
        for (coeffs, parity) in [
            (&f, Parity::Odd),
            (&g, Parity::Full),
            (&gaps, Parity::Full),
            (&vec![IBig::from(3)], Parity::Full),
        ] {
            let poly: GBFVPolynomialPrepared<BE> = module.gbfv_polynomial_prepared_alloc_from_infos(coeffs, parity, &infos);
            let allocated: usize = poly
                .baby_steps()
                .iter()
                .flat_map(|block| block.coefficients())
                .map(|coeff| match coeff {
                    GBFVPolynomialCoefficient::Zero => 0,
                    GBFVPolynomialCoefficient::Constant(scaled) => {
                        BE::len_bytes_ref(GLWEToBackendRef::<BE>::to_backend_ref(scaled).data().data())
                    }
                    GBFVPolynomialCoefficient::Term(prepared) => BE::len_bytes(prepared.cnv().data()),
                })
                .sum();
            assert_eq!(
                module.gbfv_polynomial_prepared_bytes_of_from_infos(coeffs, parity, &infos),
                allocated,
                "t={:?}, {} coefficients, {parity:?}",
                t.ptxt_mod(),
                coeffs.len()
            );
        }
    }
}
