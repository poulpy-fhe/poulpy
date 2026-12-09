//! Polynomial evaluation: digit removal, the precision drop and its refusals.

use std::collections::BTreeMap;

use dashu_int::{IBig, UBig};
use poulpy_core::{
    layouts::{
        BSGSProgram, Factor, FactorUpdate, GLWELayout, GLWESecretPrepared, GLWETensorKeyPrepared, GLWEToBackendRef, LWEInfos,
        Parity, TorusPrecision,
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
        BASE2K, Host, HostCiphertext, HostPlaintext, TestLayouts, TestModuli,
        encoding::EncodingTestOps,
        encryption::{
            CT_BASE2K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, decrypt, noise_budget,
        },
        noise_model::{ModelNoise, NoiseModel, assert_within_model, fresh_secret},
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
    /// The coefficients of the secret, as drawn.
    secret: Vec<Vec<i64>>,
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
        let (raw, sk) = module.secret_pair(&layout, 1);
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
            secret: Host::secret_coefficients::<BE>(&raw),
            tsk,
            ct,
            f,
            el,
            el_slots,
        }
    }
}

/// The two powers `a^power` is the product of in the evaluation, `power / 2` twice for a power of
/// two, else the top power of two below `power` and the rest: the factors of the reference's
/// power generator, which core's `power_basis_gen_count` replays.
fn power_factors(power: usize) -> (usize, usize) {
    if power.is_power_of_two() {
        (power / 2, power / 2)
    } else {
        let top: usize = 1 << (usize::BITS - 1 - power.leading_zeros());
        (top, power - top)
    }
}

/// Why [`polynomial_noise`] refuses a block of a constant alone: `gbfv_add_pt_assign` adds the
/// scaled constant to a zero value, whose columns, the scaled message, are not canonical under a
/// polynomial `t`. The test polynomials have none.
const UNMODELED: &str = "the model covers no block of a constant alone, which no test polynomial has";

/// The modeled noise of `poly` evaluated without a drop at a fresh ciphertext of modeled noise `x`
/// at the precision `k`, `errors` the variance of [`NoiseModel::product_errors`] of each
/// product and `multipliers[b][i]` the integer polynomial the coefficient `i` of the baby step `b`
/// multiplies its power by, at the ciphertext degree. It interprets the BSGS program of `poly` as
/// the evaluation runs it: each power the product or square of its [`power_factors`], computed
/// once; a weighted sum of baby powers by their multipliers, exact, the very columns of its power
/// for a single multiplier `1`; a product by a prepared giant power, the giant power its first
/// operand, as `gbfv_mul_prepared` scales it by `t`; and the unnormalized sum of the giant steps.
/// The model tracks which ciphertext's columns and which errors each noise term carries, so the
/// powers of one lift and of the secret along a chain of powers weigh their moments, not the
/// products of their variances. The constant term of a weighted sum adds the rounding of its
/// scaled message, of variance `2^-2k / 12` times its square, far below the products' noise,
/// which the model leaves out. A block of a constant alone is refused ([`UNMODELED`]).
fn polynomial_noise<BE: Backend>(
    poly: &GBFVPolynomialPrepared<BE>,
    model: &NoiseModel,
    x: &ModelNoise,
    k: usize,
    errors: f64,
    multipliers: &[Vec<Vec<f64>>],
) -> ModelNoise {
    let program: &BSGSProgram = poly.program().expect("a polynomial of degree at least 1 has a program");
    let mut powers: BTreeMap<usize, ModelNoise> = BTreeMap::from([(1, x.clone())]);
    fn power(model: &NoiseModel, powers: &mut BTreeMap<usize, ModelNoise>, p: usize, k: usize, errors: f64) -> ModelNoise {
        if let Some(noise) = powers.get(&p) {
            return noise.clone();
        }
        let (top, rest): (usize, usize) = power_factors(p);
        let top_noise: ModelNoise = power(model, powers, top, k, errors);
        let noise: ModelNoise = if top == rest {
            model.product(&top_noise, None, k, errors)
        } else {
            let rest_noise: ModelNoise = power(model, powers, rest, k, errors);
            model.product(&top_noise, Some(&rest_noise), k, errors)
        };
        powers.insert(p, noise.clone());
        noise
    }
    let mut values: Vec<ModelNoise> = program
        .powers()
        .iter()
        .map(|&p| power(model, &mut powers, p, k, errors))
        .collect();
    for step in program.program().steps() {
        let mut value: ModelNoise = match &step.factor {
            Factor::Value(v) | Factor::PrepareRight(v) => values[*v].clone(),
            Factor::Zero(_) => panic!("{UNMODELED}"),
            Factor::Square(v) => model.product(&values[*v], None, k, errors),
            Factor::Product(a, b) => model.product(&values[*a], Some(&values[*b]), k, errors),
            Factor::PreparedProduct(a, b) => model.product(&values[*b], Some(&values[*a]), k, errors),
            Factor::WeightedSum {
                table,
                values: terms,
                coefficients,
                ..
            } => model.weighted_sum(
                &terms
                    .iter()
                    .zip(coefficients)
                    .map(|(&v, &c)| (&values[v], multipliers[*table][c].as_slice()))
                    .collect::<Vec<_>>(),
            ),
        };
        for update in &step.updates {
            match *update {
                FactorUpdate::Add(v) => value = model.sum(&[&value, &values[v]]),
                FactorUpdate::AddPlaintext(_) => panic!("{UNMODELED}"),
                _ => panic!("a monomial BSGS program of GBFV subtracts, scales and multiplies-adds no value"),
            }
        }
        values.push(value);
    }
    values.pop().expect("a program has a step")
}

/// The integer polynomials the coefficients of `poly`, of the coefficients `coeffs`, multiply
/// their powers by, per baby step and coefficient: the representative modulo `t` of the
/// coefficient times `el`, `1` when absent, at the degree `n`, as the preparation computes it.
fn multipliers<BE: Backend>(
    poly: &GBFVPolynomialPrepared<BE>,
    coeffs: &[IBig],
    el: &[IBig],
    t: &GBFVPlaintextModulus,
    n: usize,
) -> Vec<Vec<Vec<f64>>> {
    let mut start: usize = 0;
    poly.baby_steps()
        .iter()
        .map(|block| {
            let block_start: usize = start;
            start += block.len();
            (0..block.len())
                .map(|i| {
                    let c: IBig = coeffs.get(block_start + i).cloned().unwrap_or(IBig::ZERO);
                    let scaled: Vec<IBig> = el.iter().map(|x| x * &c).collect();
                    t.flatten(&Host::embedded(&scaled, n))
                        .unwrap()
                        .iter()
                        .map(|x| x.to_f64().value())
                        .collect()
                })
                .collect()
        })
        .collect()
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
/// has no noise estimate and keeps the noise budget of the average-case model of the evaluation
/// (`polynomial_noise`), at the secret the test drew, within one bit, and the input is left
/// unchanged.
pub fn test_gbfv_eval_poly_digit_removal<BE>(module: &Module<BE>)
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
            let model: NoiseModel = NoiseModel::new(&case.prepared, &case.ct, fresh_secret(&case.ct)).with_secret(&case.secret);
            let el_host: Vec<IBig> = el.map_or(vec![IBig::ONE], |(el, _)| HostPlaintext::download::<BE>(el));
            let t_k: usize = case.prepared.t_k().as_usize();
            let noise: ModelNoise = polynomial_noise(
                &poly,
                &model,
                &model.fresh(&case.ct),
                POLY_K,
                model.product_errors(&case.tsk, t_k, POLY_K),
                &multipliers(&poly, coeffs, &el_host, t, 512),
            );
            assert_within_model(&model, &noise, POLY_K, noise_budget(module, &res, &case.sk), &context);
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
/// the degree, a tensor key that does not cover the square of the operand, of another `base2k` and
/// of another rank, and an arena below its query, each leaving the destination untouched. Every
/// check but the arena's runs on an empty arena.
pub fn test_gbfv_eval_poly_rejects_invalid_operands<BE>(module: &Module<BE>)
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
    let eval_bytes: usize = module.gbfv_eval_poly_tmp_bytes(&layout, &case.ct, &poly, &case.prepared, &case.tsk);
    let eval = |dst: &mut GBFVCiphertextOwned<BE>,
                x: &GBFVCiphertextOwned<BE>,
                poly: &GBFVPolynomialPrepared<BE>,
                ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
                bytes: usize| {
        with_scratch::<BE, _>(bytes, |scratch| module.gbfv_eval_poly(dst, x, poly, ptxt_mod, tsk, scratch))
    };
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_eval_poly: the ciphertext records no plaintext modulus",
        |dst| eval(dst, &fresh, &poly, &case.prepared, &case.tsk, 0),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct_at(512, 2, POLY_K));
    CiphertextState::assert_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_eval_poly: ciphertext operand and destination ranks differ",
        |dst| eval(dst, &case.ct, &poly, &case.prepared, &case.tsk, 0),
    );
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_eval_poly: plaintext modulus not prepared", |dst| {
        eval(dst, &case.ct, &poly, &unprepared, &case.tsk, 0)
    });
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_eval_poly: plaintext modulus prepared for another ciphertext layout",
        |dst| eval(dst, &case.ct, &poly, &elsewhere, &case.tsk, 0),
    );
    let prepared_other: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&other_t, &layout, case.prepared.pt_k());
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_eval_poly: the ciphertext records another plaintext modulus than the prepared one",
        |dst| eval(dst, &case.ct, &poly, &prepared_other, &case.tsk, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_eval_poly: the polynomial is precomputed for another plaintext modulus",
        |dst| eval(dst, &case.ct, &poly_other, &case.prepared, &case.tsk, 0),
    );
    // Of the same `t`, prepared at half the degree: its multipliers, and for `g` its constant
    // term, are of another layout than the plaintext modulus of the evaluation prepares.
    for (coeffs, parity) in [(&case.f, Parity::Odd), (&g, Parity::Full)] {
        let poly_half: GBFVPolynomialPrepared<BE> = module.prepare_polynomial(coeffs, None, parity, &half_degree).unwrap();
        CiphertextState::assert_refused::<BE>(
            &mut dst,
            false,
            "gbfv_eval_poly: the polynomial is prepared for another degree, base2k or width than the plaintext modulus",
            |dst| eval(dst, &case.ct, &poly_half, &case.prepared, &case.tsk, 0),
        );
    }
    let t_k: usize = case.prepared.t_k().as_usize();
    let short_tsk = module.tensor_key(&layout, 1, POLY_K);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_eval_poly: the tensor key does not cover the product",
        |dst| eval(dst, &case.ct, &poly, &case.prepared, &short_tsk, 0),
    );
    let layout50: GLWELayout = GLWELayout {
        base2k: BASE2K[1].into(),
        ..layout
    };
    let tsk50 = module.tensor_key(&layout50, 1, POLY_K + t_k);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_eval_poly: tensor key and ciphertext base2k differ",
        |dst| eval(dst, &case.ct, &poly, &case.prepared, &tsk50, 0),
    );
    let tsk_rank2 = module.tensor_key(&TestLayouts::ct_at(512, 2, POLY_K), 1, POLY_K + t_k);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_eval_poly: tensor key and ciphertext ranks differ",
        |dst| eval(dst, &case.ct, &poly, &case.prepared, &tsk_rank2, 0),
    );
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_eval_poly: scratch below its query", |dst| {
        eval(dst, &case.ct, &poly, &case.prepared, &case.tsk, eval_bytes - 1)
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
pub fn test_gbfv_eval_poly_level_drop<BE>(module: &Module<BE>)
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
            let bytes: usize = module.gbfv_eval_poly_tmp_bytes(&ct, &ct, &poly, &plain.prepared, &tsk);
            let mut reference: Option<(Vec<UBig>, f64, Vec<Vec<i64>>)> = None;
            for (step, drop) in [0u32, 4, 8].into_iter().enumerate() {
                let context: String = format!("{label}, draw {draw}, drop {drop}");
                poly.set_level_drop(TorusPrecision(drop));
                assert_eq!(
                    module.gbfv_eval_poly_tmp_bytes(&ct, &ct, &poly, &plain.prepared, &tsk),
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
