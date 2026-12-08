//! Polynomial evaluation: digit removal, the precision drop and its refusals.

use dashu_int::{IBig, UBig, ops::UnsignedAbs};
use poulpy_core::{
    layouts::{
        BSGSProgram, Factor, FactorUpdate, GLWEInfos, GLWELayout, GLWESecretPrepared, GLWETensorKeyPrepared, GLWEToBackendRef,
        LWEInfos, Parity, TorusPrecision,
    },
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, DataView, Module};

use crate::{
    api::{GBFVPlaintextModulusPreparedFactory, GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory},
    bootstrapping::polynomial::lowest_digit_removal_polynomial,
    layouts::{
        GBFVBatchEncoder, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextModulusPreparedLayout, GBFVPlaintextOwned,
        GBFVPolynomialCoefficient, GBFVPolynomialPrepared,
    },
    oep::{GBFVAddImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVMulImpl, GBFVPolynomialEvaluationImpl},
    test_suite::helpers::{
        BASE2K, Host, HostCiphertext, TestLayouts, TestModuli,
        encoding::EncodingTestOps,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, decrypt, noise_budget,
        },
        mul::ProductNoiseModel,
        polynomial_evaluation::{DigitRemovalPlain, POLY_K, PolynomialEvaluationTestOps},
    },
};

/// A digit removal case: the encoder of `t0` with Hensel exponent 2, slots `p m + e` with
/// `|e| <= B`, encrypted under `t`, the plaintext modulus prepared, a secret and a tensor key
/// covering the products, and the digit removal polynomial precomputed odd.
struct DigitRemovalCase<BE: GBFVEncodingImpl> {
    encoder: GBFVBatchEncoder<BE>,
    sparsity: usize,
    messages: Vec<u64>,
    prepared: GBFVPlaintextModulusPrepared<BE>,
    sk: GLWESecretPrepared<BE::OwnedBuf, BE>,
    tsk: GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ct: GBFVCiphertextOwned<BE>,
    f: Vec<IBig>,
    /// A ring element of random slots modulo `p^2`, to compose with `f`.
    el: GBFVPlaintextOwned<BE>,
    el_slots: Vec<UBig>,
}

impl<BE: GBFVEncodingImpl> DigitRemovalCase<BE> {
    /// The case of `seed` for `t0` and `t`, encrypted from `sources`.
    fn new(
        module: &Module<BE>,
        t0: &GBFVPlaintextModulus,
        t: &GBFVPlaintextModulus,
        seed: u64,
        sources: &mut EncryptionSources,
    ) -> Self
    where
        BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let (plain, pt) = DigitRemovalPlain::new(module, t0, t, seed);
        let layout: GLWELayout = TestLayouts::ct_at(512, 1, POLY_K);
        let sk = module.secret(&layout, 1);
        let tsk = module.tensor_key(&layout, 1, POLY_K + plain.prepared.t_k().as_usize());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, &plain.prepared, &sk, sources);
        let DigitRemovalPlain {
            encoder,
            sparsity,
            messages,
            prepared,
            f,
            el,
            el_slots,
        } = plain;
        DigitRemovalCase {
            encoder,
            sparsity,
            messages,
            prepared,
            sk,
            tsk,
            ct,
            f,
            el,
            el_slots,
        }
    }
}

/// The worst-case bound on `|t e|_inf`, `e` the noise, of `poly` evaluated without a drop at a
/// ciphertext of noise bound and lift `x`, at the precision `k`, its coefficients at most
/// `coeff_max` in absolute value: the [`ProductNoiseModel`] of each product composed through the
/// BSGS program of `poly`. A power of `x` is a product of depth `ceil(log2(power))`, bounded as a
/// product of two values of the depth below. A plaintext multiplier, the representative `r` of
/// its coefficient times `el`, has `|r|_1 <= n (|t|_1 (1/2 + 2^-base2k) + 1/2)` and multiplies the
/// bound by that; a scaled constant term adds at most `|t|_1 coeff_max (2^-(k + 1) + 2^-(k + 10))`
/// to `t e`; a sum adds the bounds and the lifts of its terms; products and weighted sums leave
/// their output canonical.
fn polynomial_noise<BE: Backend>(
    poly: &GBFVPolynomialPrepared<BE>,
    model: &ProductNoiseModel,
    x: (f64, f64),
    k: usize,
    coeff_max: f64,
) -> f64 {
    let program: &BSGSProgram = poly.program().expect("a polynomial of degree at least 1 has a program");
    let canonical: f64 = model.canonical_lift;
    let multiplier: f64 = model.n * (model.t_1 * canonical + 0.5);
    let constant: f64 = model.t_1 * coeff_max * ((-(k as f64 + 1.0)).exp2() + (-(k as f64 + 10.0)).exp2());
    let depth = |power: usize| power.next_power_of_two().trailing_zeros() as usize;
    let mut by_depth: Vec<(f64, f64)> = vec![x];
    for _ in 0..program.powers().iter().map(|&power| depth(power)).max().unwrap_or(0) {
        let below: (f64, f64) = *by_depth.last().unwrap();
        by_depth.push((model.product(below, below, k), canonical));
    }
    let mut values: Vec<(f64, f64)> = program.powers().iter().map(|&power| by_depth[depth(power)]).collect();
    for step in program.program().steps() {
        let mut value: (f64, f64) = match &step.factor {
            Factor::Value(v) | Factor::PrepareRight(v) => values[*v],
            Factor::Zero(_) => (0.0, 0.0),
            Factor::Square(v) => (model.product(values[*v], values[*v], k), canonical),
            Factor::Product(a, b) | Factor::PreparedProduct(a, b) => (model.product(values[*a], values[*b], k), canonical),
            Factor::WeightedSum {
                values: terms,
                constant: added,
                ..
            } => (
                terms.iter().map(|&v| multiplier * values[v].0).sum::<f64>() + if added.is_some() { constant } else { 0.0 },
                canonical,
            ),
        };
        for update in &step.updates {
            match *update {
                FactorUpdate::Add(v) | FactorUpdate::Sub(v) => value = (value.0 + values[v].0, value.1 + values[v].1),
                FactorUpdate::AddPlaintext(_) => value = (value.0 + constant, value.1 + canonical),
                FactorUpdate::MulAddPlaintext(v, _) => value = (value.0 + multiplier * values[v].0, value.1 + canonical),
                FactorUpdate::MulPow2(bits) => value = (value.0 * f64::from(bits).exp2(), value.1 * f64::from(bits).exp2()),
            }
        }
        values.push(value);
    }
    values.last().expect("a program has a step").0
}

/// Evaluating the lowest digit removal polynomial modulo `p^2`, `p = 2^16 + 1`, `B = 2`, removes
/// the lowest digit of every slot `p m + e`, `|e| <= B`, of a BFV ciphertext under `t = p^2`
/// and of a GBFV ciphertext under `t = (X^32 - 2)^2`, both of characteristic `p^2`: the slots of
/// the result are `p m` modulo `p^2`. The polynomial, of degree at most 9, is precomputed odd,
/// its coefficients flattened modulo `t` beforehand. The same polynomial plus `7`, precomputed
/// of full parity, adds the constant: the slots are `p m + 7`. Both composed with a ring
/// element `el` of random slots `s` modulo `p^2`, folded into the precomputation, give the
/// slots `s p m` and `s (p m + 7)`, also for an `el` of degree 4, below the backend's minimum
/// degree, and one of degree 128, a quarter of the ciphertext degree. Every result records `t`,
/// has no noise estimate and keeps the noise budget of the worst-case model of the evaluation
/// (`polynomial_noise`), and the input is left unchanged.
pub fn test_gbfv_polynomial_eval_digit_removal<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x18);
    for (index, (label, t0, t)) in TestModuli::digit_removal().iter().enumerate() {
        let p: &UBig = t0.characteristic();
        let q: UBig = p * p;
        let case: DigitRemovalCase<BE> = DigitRemovalCase::new(module, t0, t, 900 + 10 * index as u64, &mut sources);
        let mut g: Vec<IBig> = case.f.clone();
        g[0] += 7;
        // An `el` of degree 4, below the backend's minimum degree, standing for its embedding.
        let small: Vec<IBig> = Host::pseudo_random(4, 950 + index as u64, 20);
        let small_el: GBFVPlaintextOwned<BE> = module.plaintext_holding(&small, CT_BASE2K);
        let small_slots: Vec<UBig> = module
            .retrieve(&case.encoder, &Host::embedded(&small, 512), case.sparsity)
            .unwrap();
        // An `el` of degree 128, a quarter of the ciphertext degree.
        let quarter: Vec<IBig> = Host::pseudo_random(128, 960 + index as u64, 20);
        let quarter_el: GBFVPlaintextOwned<BE> = module.plaintext_holding(&quarter, CT_BASE2K);
        let quarter_slots: Vec<UBig> = module
            .retrieve(&case.encoder, &Host::embedded(&quarter, 512), case.sparsity)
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
            (
                &case.f,
                Some((&quarter_el, &quarter_slots)),
                Parity::Odd,
                0,
                "el of degree 128 times digit removal, odd",
            ),
        ] {
            let context: String = format!("{label}, {form}");
            let poly: GBFVPolynomialPrepared<BE> = module
                .prepare_polynomial(coeffs, el.map(|(el, _)| el), parity, &case.prepared)
                .unwrap();
            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&case.ct);
            HostCiphertext::dirty::<BE>(&mut res, 0x5A);
            let x_before: CiphertextState = CiphertextState::of::<BE>(&case.ct);
            module
                .evaluate_polynomial(&mut res, &case.ct, &poly, &case.prepared, &case.tsk)
                .unwrap();
            assert!(CiphertextState::of::<BE>(&case.ct) == x_before, "{context}: wrote its input");
            assert_eq!(res.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
            assert!(res.noise().is_none(), "{context}: keeps no noise estimate");
            let budget: f64 = noise_budget(module, &res, &case.sk);
            let coeff_max: f64 = coeffs.iter().map(|c| c.unsigned_abs().to_f64().value()).fold(0.0, f64::max);
            let x: (f64, f64) = (
                Host::noise_bound(noise_budget(module, &case.ct, &case.sk)),
                HostCiphertext::lift::<BE>(&case.ct),
            );
            let want: f64 = Host::guaranteed_budget(
                polynomial_noise(
                    &poly,
                    &ProductNoiseModel::new(t, &case.ct.glwe_layout()),
                    x,
                    POLY_K,
                    coeff_max,
                ),
                t,
                POLY_K,
            );
            assert!(
                budget >= want - 1e-9,
                "{context}: a noise budget of {budget} bits, below the {want} of the model"
            );
            let decrypted: Vec<IBig> = decrypt(module, &res, &case.prepared, &case.sk, CT_BASE2K);
            let want: Vec<UBig> = case
                .messages
                .iter()
                .enumerate()
                .map(|(slot, &m)| {
                    let removed: UBig = p * UBig::from(m) + UBig::from(constant);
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
/// serves (`|c| > 2^(pt_k - 2)`, the bound itself being accepted), a destination allocated for
/// other coefficients or another layout, an `el` of another digit width, wider than the
/// plaintexts the modulus serves or of a degree not dividing the ciphertext degree, and an arena
/// below its query, each into a polynomial already prepared, which then evaluates as before.
/// Evaluating refuses a ciphertext without a plaintext modulus, a destination of another rank, a
/// plaintext modulus not prepared, prepared for another layout or another modulus than the
/// ciphertext records, a polynomial precomputed for another plaintext modulus or prepared for
/// another layout than the plaintext modulus, with a multiplier and with a constant term at half
/// the degree, and an arena below its query, each leaving the destination untouched. Every check
/// but the arena's runs on an empty arena.
pub fn test_gbfv_polynomial_eval_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
    BE: GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE> + GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x19);
    let [(_, t0, t), (_, other_t0, other_t)] = TestModuli::digit_removal();
    let case: DigitRemovalCase<BE> = DigitRemovalCase::new(module, &t0, &t, 950, &mut sources);
    let layout: GLWELayout = TestLayouts::ct_at(512, 1, POLY_K);
    let evaluated = |poly: &GBFVPolynomialPrepared<BE>| {
        let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module
            .evaluate_polynomial(&mut res, &case.ct, poly, &case.prepared, &case.tsk)
            .unwrap();
        CiphertextState::of::<BE>(&res)
    };
    let refused = |res: &mut GBFVPolynomialPrepared<BE>,
                   coeffs: &[IBig],
                   el: Option<&GBFVPlaintextOwned<BE>>,
                   ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                   bytes: usize,
                   message: &str| {
        let recorded = res.ptxt_mod().cloned();
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_polynomial_prepare_host(res, coeffs, el, ptxt_mod, scratch)
        })
        .expect_err(message);
        assert_eq!(err.to_string(), message);
        assert!(
            res.ptxt_mod().cloned() == recorded,
            "{message}: a refused preparation changed the recorded t"
        );
    };
    const OP: &str = "gbfv_polynomial_prepare_host";
    let mut res: GBFVPolynomialPrepared<BE> = module.prepare_polynomial(&case.f, None, Parity::Odd, &case.prepared).unwrap();
    let want: CiphertextState = evaluated(&res);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&t.prepared_layout(&layout, case.prepared.pt_k()));
    refused(
        &mut res,
        &case.f,
        None,
        &unprepared,
        0,
        &format!("{OP}: plaintext modulus not prepared"),
    );
    refused(
        &mut res,
        &[IBig::from(3)],
        None,
        &case.prepared,
        0,
        &format!("{OP}: the polynomial must have degree at least 1"),
    );
    let mut g: Vec<IBig> = case.f.clone();
    g[0] += 7;
    refused(
        &mut res,
        &g,
        None,
        &case.prepared,
        0,
        &format!("{OP}: the coefficient of x^0 breaks the parity of the polynomial"),
    );
    // `|c| <= 2^(pt_k - 2)` is accepted, one more refused.
    let bound: IBig = IBig::ONE << (case.prepared.pt_k().as_usize() - 2);
    module
        .prepare_polynomial(&[IBig::ZERO, -&bound], None, Parity::Odd, &case.prepared)
        .unwrap();
    refused(
        &mut res,
        &[IBig::ZERO, &bound + IBig::ONE],
        None,
        &case.prepared,
        0,
        &format!("{OP}: a coefficient is wider than the plaintext modulus is prepared for"),
    );
    let mut longer: Vec<IBig> = case.f.clone();
    longer.resize(12, IBig::ZERO);
    longer[11] = IBig::ONE;
    let allocated_for_other: String =
        format!("{OP}: the prepared polynomial was allocated for other coefficients or another layout");
    refused(&mut res, &longer, None, &case.prepared, 0, &allocated_for_other);
    let half_degree: GBFVPlaintextModulusPrepared<BE> =
        module.prepare_ptxt_mod(&t, &TestLayouts::ct_at(256, 1, POLY_K), case.prepared.pt_k());
    refused(&mut res, &case.f, None, &half_degree, 0, &allocated_for_other);
    let elsewhere: GBFVPlaintextModulusPrepared<BE> =
        module.prepare_ptxt_mod(&t, &TestLayouts::ct_at(512, 1, POLY_K - CT_BASE2K), case.prepared.pt_k());
    for (el, message) in [
        (
            module.plaintext_holding(&Host::pseudo_random(512, 3, 20), BASE2K[1]),
            "plaintext and ciphertext base2k differ",
        ),
        (
            module.plaintext_holding(&Host::pseudo_random(512, 4, case.prepared.pt_k().as_usize() + 8), CT_BASE2K),
            "plaintext wider than the plaintext modulus is prepared for",
        ),
        (
            module.plaintext_holding(&Host::pseudo_random(1024, 5, 20), CT_BASE2K),
            "plaintext degree must divide the ciphertext degree",
        ),
    ] {
        refused(&mut res, &case.f, Some(&el), &case.prepared, 0, &format!("{OP}: {message}"));
    }
    refused(
        &mut res,
        &case.f,
        None,
        &case.prepared,
        module.gbfv_polynomial_prepare_host_tmp_bytes(&case.f, &case.prepared) - 1,
        &format!("{OP}: scratch below its query"),
    );
    assert!(evaluated(&res) == want, "a refused preparation wrote the polynomial");

    let poly: GBFVPolynomialPrepared<BE> = res;
    let other: DigitRemovalCase<BE> = DigitRemovalCase::new(module, &other_t0, &other_t, 960, &mut sources);
    let poly_other: GBFVPolynomialPrepared<BE> = module
        .prepare_polynomial(&other.f, None, Parity::Odd, &other.prepared)
        .unwrap();
    let eval_bytes: usize = module.gbfv_polynomial_eval_tmp_bytes(&layout, &case.ct, &poly, &case.prepared, &case.tsk);
    let eval = |dst: &mut GBFVCiphertextOwned<BE>,
                x: &GBFVCiphertextOwned<BE>,
                poly: &GBFVPolynomialPrepared<BE>,
                ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                bytes: usize| {
        with_scratch::<BE, _>(bytes, |scratch| {
            module.gbfv_polynomial_eval(dst, x, poly, ptxt_mod, &case.tsk, scratch)
        })
    };
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_eval: the ciphertext records no plaintext modulus",
        |dst| eval(dst, &fresh, &poly, &case.prepared, 0),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(512, 2, POLY_K));
    CiphertextState::assert_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_polynomial_eval: ciphertext operand and destination ranks differ",
        |dst| eval(dst, &case.ct, &poly, &case.prepared, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_eval: plaintext modulus not prepared",
        |dst| eval(dst, &case.ct, &poly, &unprepared, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_eval: plaintext modulus prepared for another ciphertext layout",
        |dst| eval(dst, &case.ct, &poly, &elsewhere, 0),
    );
    let prepared_other: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&other_t, &layout, case.prepared.pt_k());
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_eval: the ciphertext records another plaintext modulus than the prepared one",
        |dst| eval(dst, &case.ct, &poly, &prepared_other, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_polynomial_eval: the polynomial is precomputed for another plaintext modulus",
        |dst| eval(dst, &case.ct, &poly_other, &case.prepared, 0),
    );
    // Of the same `t`, prepared at half the degree: its multipliers, and for `g` its constant
    // term, are of another layout than the plaintext modulus of the evaluation prepares.
    for (coeffs, parity) in [(&case.f, Parity::Odd), (&g, Parity::Full)] {
        let poly_half: GBFVPolynomialPrepared<BE> = module.prepare_polynomial(coeffs, None, parity, &half_degree).unwrap();
        CiphertextState::assert_refused::<BE>(
            &mut dst,
            false,
            "gbfv_polynomial_eval: the polynomial is prepared for another degree, base2k or width than the plaintext modulus",
            |dst| eval(dst, &case.ct, &poly_half, &case.prepared, 0),
        );
    }
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_polynomial_eval: scratch below its query", |dst| {
        eval(dst, &case.ct, &poly, &case.prepared, eval_bytes - 1)
    });
}

/// A polynomial evaluated with a precision drop per product, the powers and the giant-step
/// products at the lower precision of their factors less the drop, gives the same slots as
/// without one, in other digits, as the products round at another precision, and keeps its noise
/// budget: the digit removal polynomial, times `el`, for both
/// moduli of the digit removal tests, with drops of 4 and 8 bits. The budget a drop costs,
/// averaged over 8 independent draws (messages, secret, tensor key and encryption), is at most
/// 1 bit: per draw the cost has a mean within 0.1 bit of zero and a standard deviation of about
/// 0.45 bits (64 draws per modulus and drop), so 1 bit lies over 5 standard deviations of the
/// average above its mean. The query does not depend on the drop, so an arena sized before the
/// drop is set serves the evaluation with it.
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
            let bytes: usize = module.gbfv_polynomial_eval_tmp_bytes(&ct, &ct, &poly, &plain.prepared, &tsk);
            let mut reference: Option<(Vec<UBig>, f64, Vec<Vec<i64>>)> = None;
            for (step, drop) in [0u32, 4, 8].into_iter().enumerate() {
                let context: String = format!("{label}, draw {draw}, drop {drop}");
                poly.set_level_drop(TorusPrecision(drop));
                assert_eq!(
                    module.gbfv_polynomial_eval_tmp_bytes(&ct, &ct, &poly, &plain.prepared, &tsk),
                    bytes,
                    "{context}: the query depends on the drop"
                );
                let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&ct);
                module
                    .evaluate_polynomial(&mut res, &ct, &poly, &plain.prepared, &tsk)
                    .unwrap();
                assert_eq!(res.ptxt_mod().map(|t| &**t), Some(t), "{context}: must record t");
                let budget: f64 = noise_budget(module, &res, &sk);
                let decrypted: Vec<IBig> = decrypt(module, &res, &plain.prepared, &sk, CT_BASE2K);
                let slots: Vec<UBig> = module.retrieve(&plain.encoder, &decrypted, plain.sparsity).unwrap();
                let digits: Vec<Vec<i64>> = HostCiphertext::digits::<BE>(&res);
                match &reference {
                    None => reference = Some((slots, budget, digits)),
                    Some((want, base, undropped)) => {
                        assert_eq!(&slots, want, "{context}: other slots than without a drop");
                        assert!(
                            digits != *undropped,
                            "{context}: the drop is ignored, the digits are those without one"
                        );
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
    let p: UBig = TestModuli::digit_removal()[0].1.characteristic().clone();
    let f: Vec<IBig> = Host::centered(&lowest_digit_removal_polynomial(&p, 2).unwrap(), &(&p * &p));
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
