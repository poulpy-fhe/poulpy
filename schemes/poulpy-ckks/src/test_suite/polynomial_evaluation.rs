use std::collections::HashMap;

use crate::{Scale, ckks_log_delta};
use poulpy_core::{
    layouts::GLWETensorKeyPrepared,
    layouts::{
        BSGSProgram, BackendGLWEAutomorphismKeyPrepared, GGLWEInfos, GLWEPlaintextInfos, GLWEToBackendMut, GLWEToBackendRef,
        IntPolyInfos, LWEInfos, prepared::GLWETensorKeyPreparedToBackendRef,
    },
};
use poulpy_hal::{
    api::{ReimFFT, ReimIFFT, ReimNew, ScratchOwnedBorrow},
    layouts::{HostBytesBackend, Module, Ring, ScratchArena, Standard},
};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSInfos, CKKSResult, GLWEPlaintextMeta, SetCKKSInfos, SlotLayout,
    api::{BSGSPolynomialInfos, CKKSFactoredPolynomialEvaluationOps, CKKSMulOps, CKKSPolynomialEvaluationOps},
    error::DIVISOR,
    layouts::{CKKSCiphertextOwned, CKKSPlaintextOwned, CKKSPlaintextVecHostCodec},
    polynomial::{
        BSGSPolynomial, Basis, CKKSFactoredPolynomialEncode, CKKSPolynomialEncode, ComplexPolynomial, DEFAULT_SPLIT_STRATEGY,
        EncodedFactoredPolynomial, Factor, FactorStep, FactorUpdate, FactoredPolynomial, Parity, Polynomial,
        PolynomialInputTransform, SplitStrategy,
    },
    power_basis::{CKKSPowerBasisGen, CKKSPowerBasisInsert, PowerBasis},
    prelude::CKKSEncodingOps,
    test_suite::CKKSTestParams,
    test_suite::reference_encoder::ReferenceEncoder,
};

use super::helpers::{
    PT_PREC, TestContextBackend, TestContextModule, TestContextSharedModule, TestScalar, alloc_ct, alloc_scratch,
    assert_ckks_error, assert_ckks_internal, assert_ct_meta, assert_decrypt_precision, assert_invalid_operand,
    assert_precision_for_log_delta, ckks_encrypt, ckks_encrypt_with_prec, ckks_pt_cst_full, ckks_spec, dirty_ct, gen_sk_with_raw,
    gen_tsk, precision_at, quantized_const, quantized_slots, test_vector_1, upload_pt,
};
use super::parity::helpers::{snapshot, with_scratch};
use super::replicated::{LOG_DELTA, PolynomialSetup, decrypt_batch, encrypt_batch, layout, polynomial_setup};
use crate::SlotsKind;
use crate::api::CKKSAllOpsTmpBytes;
use crate::layouts::{CKKSCiphertextAlloc, CKKSPlaintextAlloc};

/// The documented query of a power basis: the shared all-operations bound, at the test layout.
fn basis_scratch_bytes<BE, Rg: Ring>(params: &CKKSTestParams, module: &Module<BE>) -> usize
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, Rg>,
{
    let mut ct = module.ckks_ciphertext_alloc_from_glwe_infos::<_, Rg>(&params.glwe_layout());
    ct.set_meta(params.prec().meta);
    module.ckks_all_ops_tmp_bytes(&ct, &PT_PREC, &params.tsk_layout())
}

/// Asserts that `eval` of a polynomial into `res` refuses an arena one byte below `bytes`, its query, with the
/// `Internal` arena refusal of `op`, before writing `res`.
fn assert_refuses_below_query<BE>(
    label: &str,
    op: &str,
    bytes: usize,
    res: &mut CKKSCiphertextOwned<BE, Standard>,
    eval: impl FnOnce(&mut CKKSCiphertextOwned<BE, Standard>, &mut ScratchArena<'_, BE>) -> CKKSResult<()>,
) where
    BE: TestContextBackend,
    CKKSCiphertextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard>,
{
    let before = snapshot::<BE, _, Standard>(res);
    let err = with_scratch::<BE, _>(bytes - 1, |s| eval(res, s)).expect_err("an arena below the query");
    assert_ckks_internal(
        label,
        &err,
        &format!("{op} needs a scratch arena of {bytes} bytes, got {}", bytes - 1),
    );
    assert_eq!(
        snapshot::<BE, _, Standard>(res),
        before,
        "{label}: the arena refusal wrote res"
    );
}

/// Asserts the eval consumed exactly `bsgs.consumed_bits(input_ld, coeff_ld)`
/// of `log_budget` and preserved `log_delta`. `input_log_budget`/`input_log_delta`
/// are the original input ciphertext's metadata (level 0).
fn assert_consumed_bits<BE, C, Rg: Ring>(
    label: &str,
    bsgs: &BSGSPolynomial<C>,
    input_log_delta: usize,
    input_log_budget: usize,
    coeff_log_delta: usize,
    res: &CKKSCiphertextOwned<BE, Rg>,
) where
    BE: poulpy_hal::layouts::Backend,
{
    let expected = bsgs.consumed_bits(input_log_delta, coeff_log_delta);
    assert_eq!(
        res.log_delta(),
        input_log_delta,
        "{label}: result log_delta should equal input"
    );
    assert_eq!(
        input_log_budget - res.log_budget(),
        expected,
        "{label}: consumed bits mismatch (depth={}, input_ld={input_log_delta}, coeff_ld={coeff_log_delta})",
        bsgs.eval_depth(),
    );
}

fn scale_add<F: TestScalar>(acc: &mut [F], src: &[F], scale: F) {
    for (a, s) in acc.iter_mut().zip(src.iter()) {
        *a = *a + *s * scale;
    }
}

fn pointwise_mul<F: TestScalar>(a: &[F], b: &[F]) -> Vec<F> {
    a.iter().zip(b.iter()).map(|(x, y)| *x * *y).collect()
}

fn pointwise_pow<F: TestScalar>(x: &[F], power: usize) -> Vec<F> {
    let mut acc = vec![F::one(); x.len()];
    for _ in 0..power {
        for (a, x_i) in acc.iter_mut().zip(x.iter()) {
            *a = *a * *x_i;
        }
    }
    acc
}

fn chebyshev_values<F: TestScalar>(x: &[F], degree: usize) -> Vec<Vec<F>> {
    let two = F::one() + F::one();
    let mut values = Vec::with_capacity(degree + 1);
    values.push(vec![F::one(); x.len()]);
    if degree == 0 {
        return values;
    }
    values.push(x.to_vec());
    for i in 2..=degree {
        let next = x
            .iter()
            .zip(values[i - 1].iter())
            .zip(values[i - 2].iter())
            .map(|((&x_i, &t_prev), &t_prev_prev)| two * x_i * t_prev - t_prev_prev)
            .collect();
        values.push(next);
    }
    values
}

fn chebyshev_value<F: TestScalar>(x: F, degree: usize) -> F {
    if degree == 0 {
        return F::one();
    }
    if degree == 1 {
        return x;
    }
    let two = F::one() + F::one();
    let mut t_prev_prev = F::one();
    let mut t_prev = x;
    for _ in 2..=degree {
        let t = two * x * t_prev - t_prev_prev;
        t_prev_prev = t_prev;
        t_prev = t;
    }
    t_prev
}

fn eval_encoded_bsgs<F: TestScalar, Rg: Ring>(poly: &BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>, x: F) -> F {
    #[derive(Clone, Copy)]
    struct Step<F> {
        degree: usize,
        value: F,
    }

    let mut steps = Vec::with_capacity(poly.baby_steps().len());
    for coeffs_pt in poly.baby_steps().iter() {
        let degree = coeffs_pt.len() - 1;
        let coeffs: Vec<F> = coeffs_pt
            .iter()
            .map(|pt| {
                let mut values = vec![F::zero(); pt.n().as_usize()];
                pt.decode_host_floats(&mut values).unwrap();
                values[0]
            })
            .collect();
        let value = coeffs.iter().enumerate().fold(F::zero(), |acc, (i, &c)| {
            let basis_value = match poly.basis() {
                Basis::Monomial => x.powi(i as i32),
                Basis::Chebyshev => chebyshev_value(x, i),
            };
            acc + c * basis_value
        });
        steps.push(Step { degree, value });
    }

    while steps.len() > 1 {
        let mut i = 0;
        while i < steps.len() {
            let is_last = i + 1 == steps.len();
            if !is_last && steps[i].degree == steps[i + 1].degree {
                let gsp = (steps[i].degree + 1).next_power_of_two();
                let low = steps.remove(i);
                let giant_value = match poly.basis() {
                    Basis::Monomial => x.powi(gsp as i32),
                    Basis::Chebyshev => chebyshev_value(x, gsp),
                };
                steps[i].value = steps[i].value * giant_value + low.value;
                steps[i].degree = 2 * gsp - 1;
            } else if is_last && i > 0 {
                steps[i].degree = steps[i - 1].degree;
            }
            i += 1;
        }
    }

    steps[0].value
}

fn upload_bsgs<BE, Rg: Ring>(
    module: &Module<BE>,
    poly: &BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>,
) -> BSGSPolynomial<CKKSPlaintextOwned<BE, Rg>>
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextSharedModule<BE, Rg>,
{
    poly.map_baby_steps_ref(|pt| upload_pt(module, pt))
}

pub fn test_power_basis_populate_degree7<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (x_re_raw, _x_im_raw) = test_vector_1::<F>(m);
    let x_im_raw = vec![F::zero(); x_re_raw.len()];
    let (x_re, _) = quantized_slots(
        host_module,
        &encoder,
        params.base2k.into(),
        params.prec(),
        &x_re_raw,
        &x_im_raw,
    );

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x_ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let mut power_basis = PowerBasis::new(Basis::Monomial, x_ct);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        power_basis.populate(7, 2, Parity::Full, module, &tsk, s)
    })
    .expect("populate power basis for degree 7");

    let zero_im = vec![F::zero(); x_re.len()];
    for power in 1..=4 {
        let want_re = pointwise_pow(&x_re, power);
        let ct = power_basis
            .get_stored(power)
            .unwrap_or_else(|| panic!("missing power-basis entry X^{power}"));
        assert_decrypt_precision(
            &format!("power_basis_x{power}"),
            &params,
            module,
            &encoder,
            ct,
            &sk,
            &want_re,
            &zero_im,
            &mut scratch.borrow(),
        );
    }
}

pub fn test_power_basis_populate_chebyshev_degree7<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (x_re_raw, _x_im_raw) = test_vector_1::<F>(m);
    let x_im_raw = vec![F::zero(); x_re_raw.len()];
    let (x_re, _) = quantized_slots(
        host_module,
        &encoder,
        params.base2k.into(),
        params.prec(),
        &x_re_raw,
        &x_im_raw,
    );

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x_ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let mut power_basis = PowerBasis::new(Basis::Chebyshev, x_ct);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        power_basis.populate(7, 2, Parity::Full, module, &tsk, s)
    })
    .expect("populate Chebyshev power basis for degree 7");

    let want = chebyshev_values(&x_re, 4);
    let zero_im = vec![F::zero(); x_re.len()];
    for (power, want_re) in want.iter().enumerate().take(5).skip(1) {
        let ct = power_basis
            .get_stored(power)
            .unwrap_or_else(|| panic!("missing Chebyshev power-basis entry T_{power}"));
        assert_decrypt_precision(
            &format!("power_basis_chebyshev_t{power}"),
            &params,
            module,
            &encoder,
            ct,
            &sk,
            want_re,
            &zero_im,
            &mut scratch.borrow(),
        );
    }
}

pub fn test_chebyshev_interpolation_quadratic<BE, F, E>(
    _params: CKKSTestParams,
    _module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    E: ReimFFT<F> + ReimIFFT<F>,
{
    let zero = F::zero();
    let one = F::one();
    let two = one + one;
    let poly = Polynomial::chebyshev_interpolate(4, zero, two, |x: F| x * x - two * x + one)
        .expect("Chebyshev interpolation should succeed");

    for i in 0..17 {
        let x = two * F::from_usize(i).unwrap() / F::from_usize(16).unwrap();
        let want = x * x - two * x + one;
        let got = poly.evaluate_on_interval(x);
        let err = (got - want).abs();
        assert!(
            err < F::epsilon() * F::from_usize(256).unwrap(),
            "chebyshev interpolation mismatch at {:?}: got {:?}, want {:?}, err {:?}",
            x,
            got,
            want,
            err
        );
    }
}

pub fn test_encode_bsgs_preserves_chebyshev_eval<BE, F, E>(
    params: CKKSTestParams,
    _module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    E: ReimFFT<F> + ReimIFFT<F>,
{
    let poly = Polynomial::chebyshev_interpolate(31, -F::one(), F::one(), |x: F| x.sin())
        .expect("degree-31 Chebyshev interpolation of sin(x) should succeed");
    let coeff_meta = crate::CoeffsMeta::from_delta_budget(40, 8);
    let bsgs = poly
        .encode_bsgs::<Standard>(host_module, params.base2k.into(), coeff_meta)
        .expect("encode_bsgs should succeed for degree-31 Chebyshev polynomial");
    let tolerance = (-F::from_usize(ckks_log_delta(&coeff_meta.meta)).unwrap()).exp2() * F::from_usize(1024).unwrap();

    for i in 0..=64 {
        let x = -F::one() + (F::one() + F::one()) * F::from_usize(i).unwrap() / F::from_usize(64).unwrap();
        let got = eval_encoded_bsgs(&bsgs, x);
        let want = poly.evaluate(x);
        let err = (got - want).abs();
        assert!(
            err <= tolerance,
            "encoded BSGS evaluation mismatch at {:?}: got {:?}, want {:?}, err {:?}, tolerance {:?}",
            x,
            got,
            want,
            err,
            tolerance
        );
    }
}

pub fn test_eval_poly_cubic<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();

    let quarter = F::from_f64(0.25).unwrap();
    let (re1, _im1) = test_vector_1::<F>(m);
    let x_re_raw: Vec<F> = re1.iter().copied().map(|x| x * quarter).collect();
    let x_im_raw = vec![F::zero(); x_re_raw.len()];
    let (x_re, x_im) = quantized_slots(
        host_module,
        &encoder,
        params.base2k.into(),
        params.prec(),
        &x_re_raw,
        &x_im_raw,
    );

    let raw_coeffs = [0.125f64, -0.25, 0.0625, 0.03125];
    let c0 = quantized_const::<F>(raw_coeffs[0], 0.0, PT_PREC.log_delta()).0;
    let c1 = quantized_const::<F>(raw_coeffs[1], 0.0, PT_PREC.log_delta()).0;
    let c2 = quantized_const::<F>(raw_coeffs[2], 0.0, PT_PREC.log_delta()).0;
    let c3 = quantized_const::<F>(raw_coeffs[3], 0.0, PT_PREC.log_delta()).0;

    let poly_ref = Polynomial::new(Basis::Monomial, raw_coeffs.to_vec());
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for cubic monomial polynomial");
    let poly = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x.log_delta(), x.log_budget());
    let mut x2 = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_square_tmp_bytes(&x2, &x, &tsk), |s| {
        module.ckks_square_into(&mut x2, &x, &tsk, s)
    })
    .unwrap();

    let mut power_basis = PowerBasis::new(Basis::Monomial, x);
    power_basis.insert(2, x2).expect("insert pre-computed X^2");

    let x2_re = pointwise_mul(&x_re, &x_re);
    let x3_re = pointwise_mul(&x2_re, &x_re);
    let mut want_re = vec![c0; x_re.len()];
    let want_im = vec![F::zero(); x_im.len()];
    scale_add(&mut want_re, &x_re, c1);
    scale_add(&mut want_re, &x2_re, c2);
    scale_add(&mut want_re, &x3_re, c3);

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, power_basis.get_stored(1).unwrap(), &poly, &tsk);
    assert_refuses_below_query(
        "cubic",
        "ckks_eval_poly_from_power_basis",
        bytes,
        &mut dirty_ct(module, &res, params.k),
        |res, s| {
            module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(
                res,
                &power_basis,
                &poly,
                &tsk,
                s,
            )
        },
    );
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(
            &mut res,
            &power_basis,
            &poly,
            &tsk,
            s,
        )
    })
    .unwrap();

    assert_consumed_bits::<BE, _, Standard>("cubic", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_cubic",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

pub fn test_eval_poly_rejects_power_basis_mismatch<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (x_re_raw, _x_im_raw) = test_vector_1::<F>(m);
    let x_im_raw = vec![F::zero(); x_re_raw.len()];

    let poly_ref = Polynomial::new(Basis::Monomial, vec![0.125f64, -0.25, 0.0625]);
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for monomial polynomial");
    let bsgs = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());
    let x_ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let mut res = dirty_ct(module, &x_ct, params.k);
    let power_basis = PowerBasis::new(Basis::Chebyshev, x_ct);
    let before = snapshot::<BE, _, Standard>(&res);
    let err = with_scratch::<BE, _>(0, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(
            &mut res,
            &power_basis,
            &bsgs,
            &tsk,
            s,
        )
    })
    .expect_err("basis mismatch should be rejected");
    assert_ckks_error(
        "eval_poly_rejects_power_basis_mismatch",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_eval_poly_from_power_basis",
            reason: "polynomial basis Monomial does not match power basis Chebyshev".into(),
        },
    );
    assert_eq!(snapshot::<BE, _, Standard>(&res), before, "a refused evaluation wrote res");

    // A power the basis lacks, then a power of another degree than the first, refused before any write.
    let mut power_basis = power_basis;
    let x_ct = power_basis.take_power(1).expect("the basis holds X");
    let mut monomial = PowerBasis::new(Basis::Monomial, x_ct);
    let refuse = |basis: &PowerBasis<CKKSCiphertextOwned<BE, Standard>>, res: &mut CKKSCiphertextOwned<BE, Standard>| {
        with_scratch::<BE, _>(0, |s| module.ckks_eval_poly_from_power_basis(res, basis, &bsgs, &tsk, s))
            .expect_err("the basis cannot serve the polynomial")
    };
    let err = refuse(&monomial, &mut res);
    assert_ckks_error(
        "eval_poly_rejects_power_basis_mismatch: missing power",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_eval_poly_from_power_basis",
            reason: "the power basis lacks a power the polynomial reads".into(),
        },
    );
    assert_eq!(snapshot::<BE, _, Standard>(&res), before, "a refused evaluation wrote res");
    let half = CKKSTestParams {
        n: params.n / 2,
        ..params
    };
    monomial.set_power(2, alloc_ct::<BE, Standard>(&half, module, params.k));
    let err = refuse(&monomial, &mut res);
    assert_ckks_error(
        "eval_poly_rejects_power_basis_mismatch: power of another degree",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_eval_poly_from_power_basis",
            reason: "a power differs from the first in degree or slot layout".into(),
        },
    );
    assert_eq!(snapshot::<BE, _, Standard>(&res), before, "a refused evaluation wrote res");
}

/// A real polynomial reporting no baby step, or its baby steps without constant, which a custom
/// [`BSGSPolynomialInfos`] may.
struct Malformed<'a, C> {
    poly: &'a BSGSPolynomial<C>,
    empty_steps: bool,
}

impl<BE, C, Rg: Ring> BSGSPolynomialInfos<BE, Rg> for Malformed<'_, C>
where
    BE: poulpy_hal::layouts::Backend,
    C: poulpy_core::layouts::GLWEInfos + poulpy_core::layouts::BSGSMeta + IntPolyInfos,
{
    type Coeffs = C;

    fn degree(&self) -> usize {
        self.poly.degree()
    }

    fn baby_steps(&self) -> usize {
        if self.empty_steps { self.poly.baby_steps().len() } else { 0 }
    }

    fn baby_step(&self, i: usize) -> &[C] {
        if self.empty_steps { &[] } else { self.poly.baby_step(i) }
    }

    fn basis(&self) -> Basis {
        self.poly.basis()
    }

    fn parity(&self) -> Parity {
        self.poly.parity()
    }

    fn log_split(&self) -> usize {
        self.poly.log_split()
    }

    fn split_strategy(&self) -> SplitStrategy {
        BSGSPolynomialInfos::<BE, Rg>::split_strategy(self.poly)
    }

    fn program(&self, folded: bool) -> Option<&BSGSProgram> {
        self.poly.program(folded)
    }
}

/// Polynomials the evaluation cannot run are refused on an empty arena, `res` untouched: `InvalidOperand` of the
/// invoked method for a polynomial without baby step or with a baby step without constant; `PlaintextDegreeMismatch`
/// for constants above the input's degree, the input untouched too.
pub fn test_eval_poly_rejects_malformed_polynomials<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    const REAL: &str = "ckks_eval_poly";
    const REAL_FROM_BASIS: &str = "ckks_eval_poly_from_power_basis";
    let (sk_raw, _) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());
    let x = alloc_ct(&params, module, params.k);
    let mut res = dirty_ct(module, &x, params.k);
    let encode = |basis: Basis, coeffs: &[f64]| {
        Polynomial::new(basis, coeffs.to_vec())
            .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
            .unwrap()
    };
    let upload = |poly: &BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend>>| upload_bsgs(module, poly);
    let mut refused =
        |label: &str, op: &'static str, reason: &str, call: &dyn Fn(&mut CKKSCiphertextOwned<BE>) -> CKKSResult<()>| {
            let before = snapshot::<BE, _, Standard>(&res);
            let err = call(&mut res).expect_err(label);
            assert_ckks_error(
                label,
                &err,
                CKKSCompositionError::InvalidOperand {
                    op,
                    reason: reason.into(),
                },
            );
            assert_eq!(
                snapshot::<BE, _, Standard>(&res),
                before,
                "{label}: a refused evaluation wrote res"
            );
        };

    // Degree 3: two baby steps of two coefficients.
    let cubic = [0.125, -0.25, 0.0625, 0.03125];
    let mono3 = upload(&encode(Basis::Monomial, &cubic));
    let monomial_basis = PowerBasis::new(Basis::Monomial, alloc_ct(&params, module, params.k));
    let no_baby_steps = Malformed {
        poly: &mono3,
        empty_steps: false,
    };
    refused("no baby step", REAL_FROM_BASIS, "the polynomial has no baby step", &|res| {
        with_scratch::<BE, _>(0, |s| {
            module.ckks_eval_poly_from_power_basis(res, &monomial_basis, &no_baby_steps, &tsk, s)
        })
    });
    refused("no baby step, one-shot", REAL, "the polynomial has no baby step", &|res| {
        with_scratch::<BE, _>(0, |s| module.ckks_eval_poly(res, &x, &no_baby_steps, &tsk, s))
    });
    let empty = Malformed {
        poly: &mono3,
        empty_steps: true,
    };
    const EMPTY: &str = "a baby step holds no constant";
    refused("empty baby step", REAL_FROM_BASIS, EMPTY, &|res| {
        with_scratch::<BE, _>(0, |s| {
            module.ckks_eval_poly_from_power_basis(res, &monomial_basis, &empty, &tsk, s)
        })
    });
    refused("empty baby step, one-shot", REAL, EMPTY, &|res| {
        with_scratch::<BE, _>(0, |s| module.ckks_eval_poly(res, &x, &empty, &tsk, s))
    });

    // Constants of the module's degree for an input of half of it.
    let half = CKKSTestParams {
        n: params.n / 2,
        ..params
    };
    let wide = Polynomial::new(Basis::Monomial, cubic.to_vec())
        .decompose_bsgs_with(DEFAULT_SPLIT_STRATEGY, |values: &[f64]| {
            Ok(values
                .iter()
                .map(|&value| {
                    ckks_pt_cst_full::<BE, F, Standard>(
                        host_module,
                        module,
                        params.base2k.into(),
                        PT_PREC,
                        params.n / 2,
                        Some(value),
                        None,
                    )
                })
                .collect())
        })
        .unwrap();
    let sub_basis = PowerBasis::new(
        Basis::Monomial,
        dirty_ct(module, &alloc_ct(&half, module, params.k), params.k),
    );
    let sub_x = sub_basis.get_stored(1).unwrap();
    let mut sub_res = dirty_ct(module, sub_x, params.k);
    for op in [REAL_FROM_BASIS, REAL] {
        let before = (snapshot::<BE, _, Standard>(&sub_res), snapshot::<BE, _, Standard>(sub_x));
        let err = with_scratch::<BE, _>(0, |s| {
            if op == REAL {
                module.ckks_eval_poly(&mut sub_res, sub_x, &wide, &tsk, s)
            } else {
                module.ckks_eval_poly_from_power_basis(&mut sub_res, &sub_basis, &wide, &tsk, s)
            }
        })
        .expect_err(op);
        assert_ckks_error(
            op,
            &err,
            CKKSCompositionError::PlaintextDegreeMismatch {
                op,
                ct_n: half.n,
                pt_n: params.n,
                rule: DIVISOR,
            },
        );
        assert_eq!(
            (snapshot::<BE, _, Standard>(&sub_res), snapshot::<BE, _, Standard>(sub_x)),
            before,
            "{op}: a refused evaluation wrote res or the input"
        );
    }
}

pub fn test_eval_poly_exp7<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let raw_coeffs: [f64; 8] = [
        1.0,
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
    ];

    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (x_re_raw, _x_im_raw) = test_vector_1::<F>(m);
    let x_im_raw = vec![F::zero(); x_re_raw.len()];

    let encoded_coeffs: Vec<F> = raw_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();
    let want_re: Vec<F> = x_re_raw
        .iter()
        .map(|&x| encoded_coeffs.iter().rev().fold(F::zero(), |acc, &c| acc * x + c))
        .collect();
    let want_im = vec![F::zero(); x_re_raw.len()];

    let poly_ref = Polynomial::new(Basis::Monomial, raw_coeffs.to_vec());
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for degree-7 monomial polynomial");
    let bsgs = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x_ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x_ct.log_delta(), x_ct.log_budget());
    let mut pb = PowerBasis::new(Basis::Monomial, x_ct);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        pb.populate(7, bsgs_host.log_split(), Parity::Full, module, &tsk, s)
    })
    .expect("populate power basis for degree 7");

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &bsgs, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(&mut res, &pb, &bsgs, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis should succeed");

    assert_consumed_bits::<BE, _, Standard>("exp7", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_exp7",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );

    // Constants at the fewest limbs that hold them give the ciphertext of the same constants at the limbs of their `k`.
    let wide = crate::CoeffsMeta {
        k: (2 * params.base2k + 2).into(),
        ..PT_PREC.into()
    };
    let eval = |coeff_meta: crate::CoeffsMeta| {
        let host = poly_ref
            .encode_bsgs::<Standard>(host_module, params.base2k.into(), coeff_meta)
            .unwrap();
        let mut limbs = Vec::new();
        let bsgs = host.map_baby_steps_ref(|pt| {
            limbs.push(pt.max_size());
            upload_pt(module, pt)
        });
        let mut res = alloc_ct(&params, module, params.k);
        let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &bsgs, &tsk);
        with_scratch::<BE, _>(bytes, |s| {
            module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(&mut res, &pb, &bsgs, &tsk, s)
        })
        .unwrap();
        (limbs, res)
    };
    let (limbs_at_k, res_at_k) = eval(wide);
    let (limbs_fewest, res_fewest) = eval(wide.with_fewest_limbs());
    assert!(limbs_at_k.iter().all(|&limbs| limbs == 3) && limbs_fewest.iter().all(|&limbs| limbs == 1));
    assert_eq!(
        snapshot::<BE, _, Standard>(&res_fewest),
        snapshot::<BE, _, Standard>(&res_at_k)
    );
}

pub fn test_eval_poly_even_monomial<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    // f(x) = 0.5 + 0.25·x² + 0.125·x⁴  (is_even: all odd coefficients zero)
    let raw_coeffs = [0.5f64, 0.0, 0.25, 0.0, 0.125];

    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let quarter = F::from_f64(0.25).unwrap();
    let (re1, _) = test_vector_1::<F>(m);
    let x_re_raw: Vec<F> = re1.iter().map(|&x| x * quarter).collect();
    let x_im_raw = vec![F::zero(); x_re_raw.len()];

    let encoded_coeffs: Vec<F> = raw_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();
    let want_re: Vec<F> = x_re_raw
        .iter()
        .map(|&x| encoded_coeffs.iter().rev().fold(F::zero(), |acc, &c| acc * x + c))
        .collect();
    let want_im = vec![F::zero(); x_re_raw.len()];

    let poly_ref = Polynomial::new(Basis::Monomial, raw_coeffs.to_vec());
    assert_eq!(poly_ref.parity, Parity::Even, "polynomial should be detected as even");
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed");
    assert_eq!(bsgs_host.parity(), Parity::Even, "BSGSPolynomial should carry Even parity");
    let bsgs = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x_ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x_ct.log_delta(), x_ct.log_budget());
    let mut pb = PowerBasis::new(Basis::Monomial, x_ct);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        pb.populate(4, bsgs_host.log_split(), bsgs_host.parity(), module, &tsk, s)
    })
    .expect("populate power basis for degree 4");

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &bsgs, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(&mut res, &pb, &bsgs, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis should succeed");

    assert_consumed_bits::<BE, _, Standard>("even_monomial", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_even_monomial",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

pub fn test_eval_poly_odd_monomial<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    // f(x) = 0.25·x + 0.125·x³ + 0.0625·x⁵  (is_odd: all even coefficients zero)
    let raw_coeffs = [0.0f64, 0.25, 0.0, 0.125, 0.0, 0.0625];

    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let quarter = F::from_f64(0.25).unwrap();
    let (re1, _) = test_vector_1::<F>(m);
    let x_re_raw: Vec<F> = re1.iter().map(|&x| x * quarter).collect();
    let x_im_raw = vec![F::zero(); x_re_raw.len()];

    let encoded_coeffs: Vec<F> = raw_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();
    let want_re: Vec<F> = x_re_raw
        .iter()
        .map(|&x| encoded_coeffs.iter().rev().fold(F::zero(), |acc, &c| acc * x + c))
        .collect();
    let want_im = vec![F::zero(); x_re_raw.len()];

    let poly_ref = Polynomial::new(Basis::Monomial, raw_coeffs.to_vec());
    assert_eq!(poly_ref.parity, Parity::Odd, "polynomial should be detected as odd");
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed");
    assert_eq!(bsgs_host.parity(), Parity::Odd, "BSGSPolynomial should carry Odd parity");
    let bsgs = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x_ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x_ct.log_delta(), x_ct.log_budget());
    let mut pb = PowerBasis::new(Basis::Monomial, x_ct);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        pb.populate(5, bsgs_host.log_split(), bsgs_host.parity(), module, &tsk, s)
    })
    .expect("populate power basis for degree 5");

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &bsgs, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(&mut res, &pb, &bsgs, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis should succeed");

    assert_consumed_bits::<BE, _, Standard>("odd_monomial", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_odd_monomial",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

pub fn test_eval_poly_chebyshev_degree31<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (x_re_raw, _x_im_raw) = test_vector_1::<F>(m);
    let x_im_raw = vec![F::zero(); x_re_raw.len()];
    let input_meta = precision_at(&params, params.prec().log_delta().min(20));
    let (x_re, _) = quantized_slots(host_module, &encoder, params.base2k.into(), input_meta, &x_re_raw, &x_im_raw);

    let poly = Polynomial::chebyshev_interpolate(31, -F::one(), F::one(), |x: F| x.sin())
        .expect("degree-31 Chebyshev interpolation of sin(x) should succeed");
    let bsgs_host = poly
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for degree-31 Chebyshev polynomial");
    let want_re: Vec<F> = x_re.iter().map(|&x| eval_encoded_bsgs(&bsgs_host, x)).collect();
    let want_im = vec![F::zero(); x_re.len()];
    let bsgs = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x_ct = ckks_encrypt_with_prec(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        input_meta,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x_ct.log_delta(), x_ct.log_budget());
    let mut pb = PowerBasis::new(Basis::Chebyshev, x_ct);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        pb.populate(31, bsgs_host.log_split(), bsgs_host.parity(), module, &tsk, s)
    })
    .expect("populate Chebyshev power basis for degree 31");

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &bsgs, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(&mut res, &pb, &bsgs, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis should succeed");

    assert_consumed_bits::<BE, _, Standard>("chebyshev31", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_chebyshev_degree31",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

pub fn test_eval_poly_chebyshev_degree31_min_mult<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (x_re_raw, _x_im_raw) = test_vector_1::<F>(m);
    let x_im_raw = vec![F::zero(); x_re_raw.len()];
    let input_meta = precision_at(&params, params.prec().log_delta().min(20));
    let (x_re, _) = quantized_slots(host_module, &encoder, params.base2k.into(), input_meta, &x_re_raw, &x_im_raw);

    let poly = Polynomial::chebyshev_interpolate(31, -F::one(), F::one(), |x: F| x.sin())
        .expect("degree-31 Chebyshev interpolation of sin(x) should succeed");
    let bsgs_host = poly
        .encode_bsgs_with(host_module, params.base2k.into(), PT_PREC.into(), SplitStrategy::MinMult)
        .expect("encode_bsgs_with MinMult should succeed for degree-31 Chebyshev polynomial");
    let want_re: Vec<F> = x_re.iter().map(|&x| eval_encoded_bsgs(&bsgs_host, x)).collect();
    let want_im = vec![F::zero(); x_re.len()];
    let bsgs = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x_ct = ckks_encrypt_with_prec(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        input_meta,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x_ct.log_delta(), x_ct.log_budget());
    let mut pb = PowerBasis::new(Basis::Chebyshev, x_ct);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        pb.populate(31, bsgs_host.log_split(), bsgs_host.parity(), module, &tsk, s)
    })
    .expect("populate Chebyshev power basis for degree 31 with MinMult split");

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &bsgs, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(&mut res, &pb, &bsgs, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis should succeed with MinMult split");

    assert_consumed_bits::<BE, _, Standard>("chebyshev31_min_mult", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_chebyshev_degree31_min_mult",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

pub fn test_eval_poly_parity_folds<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    eval_poly_parity_folds::<BE, F, E>(params, module, host_module);
    // Inputs of half the module's degree take working ciphertexts of their own degree.
    eval_poly_parity_folds::<BE, F, E>(params, &Module::<BE>::new(2 * params.n as u64), host_module);
}

fn eval_poly_parity_folds<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let quarter = F::from_f64(0.25).unwrap();
    let (input, _) = test_vector_1::<F>(m);
    let input_re: Vec<F> = input.iter().map(|&x| x * quarter).collect();
    let input_im = vec![F::zero(); m];
    let input_meta = precision_at(&params, params.prec().log_delta().min(20));
    let (quantized_re, _) = quantized_slots(host_module, &encoder, params.base2k.into(), input_meta, &input_re, &input_im);

    let even_coeffs: Vec<F> = (0_usize..=14)
        .map(|i| {
            if i.is_multiple_of(2) {
                F::from_f64(1.0 / (i + 1) as f64).unwrap()
            } else {
                F::zero()
            }
        })
        .collect();
    let chebyshev_even = Polynomial::new_with_parity(Basis::Chebyshev, even_coeffs.clone(), Parity::Even)
        .encode_bsgs_folded_with(host_module, params.base2k.into(), PT_PREC.into(), SplitStrategy::MinDepth)
        .expect("even Chebyshev T₂ encoding should succeed");
    assert_eq!(chebyshev_even.input_transform(), PolynomialInputTransform::ChebyshevT2);
    let monomial_even = Polynomial::new_with_parity(Basis::Monomial, even_coeffs, Parity::Even)
        .encode_bsgs_folded_with(host_module, params.base2k.into(), PT_PREC.into(), SplitStrategy::MinDepth)
        .expect("even monomial square encoding should succeed");
    assert_eq!(monomial_even.input_transform(), PolynomialInputTransform::Square);

    let odd_coeffs: Vec<F> = (0_usize..=7)
        .map(|i| {
            if !i.is_multiple_of(2) {
                F::from_f64(1.0 / i as f64).unwrap()
            } else {
                F::zero()
            }
        })
        .collect();
    let chebyshev_odd = Polynomial::new_with_parity(Basis::Chebyshev, odd_coeffs.clone(), Parity::Odd)
        .encode_bsgs_folded_with(host_module, params.base2k.into(), PT_PREC.into(), SplitStrategy::MinMult)
        .expect("odd Chebyshev T₂ encoding should succeed");
    assert_eq!(
        chebyshev_odd.input_transform(),
        PolynomialInputTransform::ChebyshevT2TimesInput
    );
    let monomial_odd = Polynomial::new_with_parity(Basis::Monomial, odd_coeffs, Parity::Odd)
        .encode_bsgs_folded_with(host_module, params.base2k.into(), PT_PREC.into(), SplitStrategy::MinMult)
        .expect("odd monomial square encoding should succeed");
    assert_eq!(monomial_odd.input_transform(), PolynomialInputTransform::SquareTimesInput);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());
    let input_ct = ckks_encrypt_with_prec(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &input_re,
        &input_im,
        input_meta,
        &mut scratch.borrow(),
    );
    let (input_log_delta, input_log_budget) = (input_ct.log_delta(), input_ct.log_budget());
    for (label, bsgs_host) in [
        ("chebyshev_even", chebyshev_even),
        ("chebyshev_odd", chebyshev_odd),
        ("monomial_even", monomial_even),
        ("monomial_odd", monomial_odd),
    ] {
        let want_re: Vec<F> = quantized_re
            .iter()
            .map(|&x| {
                let (input, multiply_input) = match bsgs_host.input_transform() {
                    PolynomialInputTransform::Square => (x * x, false),
                    PolynomialInputTransform::SquareTimesInput => (x * x, true),
                    PolynomialInputTransform::ChebyshevT2 => ((F::one() + F::one()) * x * x - F::one(), false),
                    PolynomialInputTransform::ChebyshevT2TimesInput => ((F::one() + F::one()) * x * x - F::one(), true),
                    PolynomialInputTransform::Identity => unreachable!("test only contains folded polynomials"),
                };
                let value = eval_encoded_bsgs(&bsgs_host, input);
                if multiply_input { x * value } else { value }
            })
            .collect();
        let want_im = vec![F::zero(); m];
        let bsgs = upload_bsgs(module, &bsgs_host);
        let mut res = alloc_ct(&params, module, params.k);
        let bytes = module.ckks_eval_poly_tmp_bytes(&res, &input_ct, &bsgs, &tsk);
        assert_refuses_below_query(
            label,
            "ckks_eval_poly",
            bytes,
            &mut dirty_ct(module, &res, params.k),
            |res, s| module.ckks_eval_poly(res, &input_ct, &bsgs, &tsk, s),
        );
        with_scratch::<BE, _>(bytes, |s| module.ckks_eval_poly(&mut res, &input_ct, &bsgs, &tsk, s))
            .expect("parity-folded evaluation should succeed");

        assert_consumed_bits::<BE, _, Standard>(
            label,
            &bsgs_host,
            input_log_delta,
            input_log_budget,
            PT_PREC.log_delta(),
            &res,
        );
        assert_decrypt_precision(
            label,
            &params,
            module,
            &encoder,
            &res,
            &sk,
            &want_re,
            &want_im,
            &mut scratch.borrow(),
        );
    }
}

pub fn test_eval_poly_complex_cubic<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    // p(z) = Σ_k (a_k + i·b_k)·z^k, evaluated on complex slot values z.
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();

    let quarter = F::from_f64(0.25).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let x_re_raw: Vec<F> = re1.iter().copied().map(|x| x * quarter).collect();
    let x_im_raw: Vec<F> = im1.iter().copied().map(|x| x * quarter).collect();
    let (x_re, x_im) = quantized_slots(
        host_module,
        &encoder,
        params.base2k.into(),
        params.prec(),
        &x_re_raw,
        &x_im_raw,
    );

    let re_coeffs = [0.125f64, -0.25, 0.0625, 0.03125];
    let im_coeffs = [0.0625f64, 0.125, -0.03125, 0.25];
    let cre: Vec<F> = re_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();
    let cim: Vec<F> = im_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();

    let poly_ref = ComplexPolynomial::new(Basis::Monomial, re_coeffs.to_vec(), im_coeffs.to_vec());
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for complex cubic monomial polynomial");
    let poly = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let mut x2 = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_square_tmp_bytes(&x2, &x, &tsk), |s| {
        module.ckks_square_into(&mut x2, &x, &tsk, s)
    })
    .unwrap();

    let (x_ld, x_lb) = (x.log_delta(), x.log_budget());
    let mut power_basis = PowerBasis::new(Basis::Monomial, x);
    power_basis.insert(2, x2).expect("insert pre-computed X^2");

    // Host complex reference: per slot, Horner over the complex coefficients.
    let mut want_re = vec![F::zero(); m];
    let mut want_im = vec![F::zero(); m];
    for slot in 0..m {
        let (zr, zi) = (x_re[slot], x_im[slot]);
        let (mut acc_re, mut acc_im) = (F::zero(), F::zero());
        for k in (0..cre.len()).rev() {
            // acc = acc·z + (cre[k] + i·cim[k])
            let nr = acc_re * zr - acc_im * zi + cre[k];
            let ni = acc_re * zi + acc_im * zr + cim[k];
            acc_re = nr;
            acc_im = ni;
        }
        want_re[slot] = acc_re;
        want_im[slot] = acc_im;
    }

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, power_basis.get_stored(1).unwrap(), &poly, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE>, _, _>(&mut res, &power_basis, &poly, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis should succeed");

    assert_consumed_bits::<BE, _, Standard>("complex_cubic", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_complex_cubic",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

pub fn test_eval_poly_complex_chebyshev<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    // p(z) = Σ_k (a_k + i·b_k)·T_k(z), Chebyshev basis, on complex slot values z.
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();

    let quarter = F::from_f64(0.25).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let x_re_raw: Vec<F> = re1.iter().copied().map(|x| x * quarter).collect();
    let x_im_raw: Vec<F> = im1.iter().copied().map(|x| x * quarter).collect();
    let (x_re, x_im) = quantized_slots(
        host_module,
        &encoder,
        params.base2k.into(),
        params.prec(),
        &x_re_raw,
        &x_im_raw,
    );

    let re_coeffs = [0.125f64, 0.1875, -0.0625, 0.15625, 0.0625, -0.03125, 0.09375, 0.03125];
    let im_coeffs = [0.0625f64, -0.125, 0.1875, 0.03125, -0.0625, 0.09375, -0.03125, 0.0625];
    let cre: Vec<F> = re_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();
    let cim: Vec<F> = im_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();

    let poly_ref = ComplexPolynomial::new(Basis::Chebyshev, re_coeffs.to_vec(), im_coeffs.to_vec());
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for complex degree-7 Chebyshev polynomial");
    let poly = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x.log_delta(), x.log_budget());
    let mut pb = PowerBasis::new(Basis::Chebyshev, x);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        pb.populate(7, bsgs_host.log_split(), bsgs_host.parity(), module, &tsk, s)
    })
    .expect("populate complex Chebyshev power basis for degree 7");

    // Host complex reference: per slot, Σ_k (cre_k + i·cim_k)·T_k(z) via the
    // complex Chebyshev recurrence T_k = 2·z·T_{k-1} − T_{k-2}.
    let two = F::one() + F::one();
    let mut want_re = vec![F::zero(); m];
    let mut want_im = vec![F::zero(); m];
    for slot in 0..m {
        let (zr, zi) = (x_re[slot], x_im[slot]);
        let (mut tpp_re, mut tpp_im) = (F::one(), F::zero());
        let (mut tp_re, mut tp_im) = (zr, zi);
        let (mut acc_re, mut acc_im) = (cre[0], cim[0]);
        if cre.len() > 1 {
            acc_re = acc_re + cre[1] * tp_re - cim[1] * tp_im;
            acc_im = acc_im + cre[1] * tp_im + cim[1] * tp_re;
        }
        for k in 2..cre.len() {
            let zt_re = zr * tp_re - zi * tp_im;
            let zt_im = zr * tp_im + zi * tp_re;
            let tk_re = two * zt_re - tpp_re;
            let tk_im = two * zt_im - tpp_im;
            acc_re = acc_re + cre[k] * tk_re - cim[k] * tk_im;
            acc_im = acc_im + cre[k] * tk_im + cim[k] * tk_re;
            tpp_re = tp_re;
            tpp_im = tp_im;
            tp_re = tk_re;
            tp_im = tk_im;
        }
        want_re[slot] = acc_re;
        want_im[slot] = acc_im;
    }

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &poly, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE>, _, _>(&mut res, &pb, &poly, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis (Chebyshev) should succeed");

    assert_consumed_bits::<BE, _, Standard>("complex_chebyshev", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_complex_chebyshev",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

// Host complex Horner: per slot, acc = acc·z + (cre[k] + i·cim[k]).
fn complex_horner<F: TestScalar>(zr: F, zi: F, cre: &[F], cim: &[F]) -> (F, F) {
    let (mut acc_re, mut acc_im) = (F::zero(), F::zero());
    for k in (0..cre.len()).rev() {
        let nr = acc_re * zr - acc_im * zi + cre[k];
        let ni = acc_re * zi + acc_im * zr + cim[k];
        acc_re = nr;
        acc_im = ni;
    }
    (acc_re, acc_im)
}

pub fn test_eval_poly_complex_even<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    // Even-parity complex monomial: only even-degree complex coeffs nonzero.
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();

    let quarter = F::from_f64(0.25).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let x_re_raw: Vec<F> = re1.iter().copied().map(|x| x * quarter).collect();
    let x_im_raw: Vec<F> = im1.iter().copied().map(|x| x * quarter).collect();
    let (x_re, x_im) = quantized_slots(
        host_module,
        &encoder,
        params.base2k.into(),
        params.prec(),
        &x_re_raw,
        &x_im_raw,
    );

    let re_coeffs = [0.5f64, 0.0, 0.25, 0.0, 0.125];
    let im_coeffs = [0.1875f64, 0.0, -0.0625, 0.0, 0.09375];
    let cre: Vec<F> = re_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();
    let cim: Vec<F> = im_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();

    let poly_ref = ComplexPolynomial::new(Basis::Monomial, re_coeffs.to_vec(), im_coeffs.to_vec());
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for even complex monomial polynomial");
    assert_eq!(
        bsgs_host.parity(),
        Parity::Even,
        "complex BSGS polynomial should carry Even parity"
    );
    let poly = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x.log_delta(), x.log_budget());
    let mut pb = PowerBasis::new(Basis::Monomial, x);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        pb.populate(4, bsgs_host.log_split(), bsgs_host.parity(), module, &tsk, s)
    })
    .expect("populate complex even power basis for degree 4");

    let mut want_re = vec![F::zero(); m];
    let mut want_im = vec![F::zero(); m];
    for slot in 0..m {
        let (acc_re, acc_im) = complex_horner(x_re[slot], x_im[slot], &cre, &cim);
        want_re[slot] = acc_re;
        want_im[slot] = acc_im;
    }

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &poly, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE>, _, _>(&mut res, &pb, &poly, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis (even) should succeed");

    assert_consumed_bits::<BE, _, Standard>("complex_even", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_complex_even",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

pub fn test_eval_poly_complex_odd<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    // Odd-parity complex monomial: only odd-degree complex coeffs nonzero.
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();

    let quarter = F::from_f64(0.25).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let x_re_raw: Vec<F> = re1.iter().copied().map(|x| x * quarter).collect();
    let x_im_raw: Vec<F> = im1.iter().copied().map(|x| x * quarter).collect();
    let (x_re, x_im) = quantized_slots(
        host_module,
        &encoder,
        params.base2k.into(),
        params.prec(),
        &x_re_raw,
        &x_im_raw,
    );

    let re_coeffs = [0.0f64, 0.25, 0.0, 0.125, 0.0, 0.0625];
    let im_coeffs = [0.0f64, -0.0625, 0.0, 0.1875, 0.0, -0.03125];
    let cre: Vec<F> = re_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();
    let cim: Vec<F> = im_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();

    let poly_ref = ComplexPolynomial::new(Basis::Monomial, re_coeffs.to_vec(), im_coeffs.to_vec());
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for odd complex monomial polynomial");
    assert_eq!(
        bsgs_host.parity(),
        Parity::Odd,
        "complex BSGS polynomial should carry Odd parity"
    );
    let poly = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );
    let (x_ld, x_lb) = (x.log_delta(), x.log_budget());
    let mut pb = PowerBasis::new(Basis::Monomial, x);
    with_scratch::<BE, _>(basis_scratch_bytes(&params, module), |s| {
        pb.populate(5, bsgs_host.log_split(), bsgs_host.parity(), module, &tsk, s)
    })
    .expect("populate complex odd power basis for degree 5");

    let mut want_re = vec![F::zero(); m];
    let mut want_im = vec![F::zero(); m];
    for slot in 0..m {
        let (acc_re, acc_im) = complex_horner(x_re[slot], x_im[slot], &cre, &cim);
        want_re[slot] = acc_re;
        want_im[slot] = acc_im;
    }

    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &poly, &tsk);
    with_scratch::<BE, _>(bytes, |s| {
        module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE>, _, _>(&mut res, &pb, &poly, &tsk, s)
    })
    .expect("ckks_eval_poly_from_power_basis (odd) should succeed");

    assert_consumed_bits::<BE, _, Standard>("complex_odd", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_complex_odd",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

pub fn test_eval_poly_complex_fold<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    eval_poly_complex_fold::<BE, F, E>(params, module, host_module);
    // Inputs of half the module's degree take working ciphertexts of their own degree.
    eval_poly_complex_fold::<BE, F, E>(params, &Module::<BE>::new(2 * params.n as u64), host_module);
}

fn eval_poly_complex_fold<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    // Degree-8 Full complex monomial: the BSGS decomposition leaves a lone
    // trailing constant and `populate` generates X^8, so the complex fold path
    // is exercised. Uses the one-shot convenience entry point.
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();

    let quarter = F::from_f64(0.25).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let x_re_raw: Vec<F> = re1.iter().copied().map(|x| x * quarter).collect();
    let x_im_raw: Vec<F> = im1.iter().copied().map(|x| x * quarter).collect();
    let (x_re, x_im) = quantized_slots(
        host_module,
        &encoder,
        params.base2k.into(),
        params.prec(),
        &x_re_raw,
        &x_im_raw,
    );

    let re_coeffs = [0.125f64, -0.0625, 0.09375, 0.03125, -0.0625, 0.125, 0.03125, -0.0625, 0.0625];
    let im_coeffs = [
        0.0625f64, 0.125, -0.03125, 0.0625, 0.03125, -0.0625, 0.09375, 0.03125, -0.03125,
    ];
    let cre: Vec<F> = re_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();
    let cim: Vec<F> = im_coeffs
        .iter()
        .map(|&c| quantized_const::<F>(c, 0.0, PT_PREC.log_delta()).0)
        .collect();

    let poly_ref = ComplexPolynomial::new(Basis::Monomial, re_coeffs.to_vec(), im_coeffs.to_vec());
    let bsgs_host = poly_ref
        .encode_bsgs(host_module, params.base2k.into(), PT_PREC.into())
        .expect("encode_bsgs should succeed for degree-8 complex monomial polynomial");
    assert_eq!(bsgs_host.degree(), 8, "fold test requires degree 8");
    let n_baby = bsgs_host.baby_steps().len();
    assert!(n_baby >= 2, "fold requires at least two baby steps");
    assert_eq!(
        bsgs_host.baby_step(n_baby - 1).len(),
        1,
        "fold requires a lone trailing constant baby step"
    );
    let poly = upload_bsgs(module, &bsgs_host);

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());

    let x = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &x_re_raw,
        &x_im_raw,
        &mut scratch.borrow(),
    );

    let mut want_re = vec![F::zero(); m];
    let mut want_im = vec![F::zero(); m];
    for slot in 0..m {
        let (acc_re, acc_im) = complex_horner(x_re[slot], x_im[slot], &cre, &cim);
        want_re[slot] = acc_re;
        want_im[slot] = acc_im;
    }

    let (x_ld, x_lb) = (x.log_delta(), x.log_budget());
    let mut res = alloc_ct(&params, module, params.k);
    let bytes = module.ckks_eval_poly_tmp_bytes(&res, &x, &poly, &tsk);
    with_scratch::<BE, _>(bytes, |s| module.ckks_eval_poly(&mut res, &x, &poly, &tsk, s))
        .expect("ckks_eval_poly (fold) should succeed");

    assert_consumed_bits::<BE, _, Standard>("complex_fold", &bsgs_host, x_ld, x_lb, PT_PREC.log_delta(), &res);

    assert_decrypt_precision(
        "eval_poly_complex_fold",
        &params,
        module,
        &encoder,
        &res,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );
}

/// Sweeps degree `2..=511` for both split strategies and checks the *actual*
/// `log_budget` consumed by a homomorphic evaluation equals the analytic
/// [`BSGSPolynomial::consumed_bits`], and that the output scale is preserved.
///
/// Uses distinct input (`6`) and coefficient (`3`) scales so the input/coeff
/// distinction is exercised: `MinDepth` charges the deepest level at `Δ_input`
/// (`max(6,3)`), `MinMult` at `Δ_coeffs` (`3`). Toy parameters (`n = 16`) keep
/// the full sweep cheap.
pub fn test_eval_poly_consumed_bits_sweep<BE, F, E>(
    _params: CKKSTestParams,
    _module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSPolynomialEvaluationOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let n = 16usize;
    let base2k = 16usize;
    let m = n / 2;
    let (input_log_delta, coeff_log_delta) = (6usize, 3usize);

    let module = Module::<BE>::new(n as u64);
    let host_module = Module::<HostBytesBackend>::new(n as u64);
    let encoder = ReferenceEncoder::<E>::new::<F>(m).unwrap();

    // Budget comfortably above the worst-case consumption (degree 511, MinMult).
    let k = (input_log_delta + 12 * input_log_delta + 16).next_multiple_of(base2k);
    let params = CKKSTestParams {
        n,
        base2k,
        k,
        prec_meta: GLWEPlaintextMeta {
            scale: Scale::Log(input_log_delta),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
        prec_log_budget: k - input_log_delta,
        hw: m,
        dsize: 1,
        rank: 1,
    };
    let coeff_meta = ckks_spec(n, base2k, coeff_log_delta, 10);

    let (sk_raw, sk) = gen_sk_with_raw(&params, &module, &host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, &module);
    let tsk = gen_tsk(&params, &module, &sk_raw, &mut scratch.borrow());

    let (re, im) = test_vector_1::<F>(m);
    let src = ckks_encrypt_with_prec(
        &params,
        &module,
        &host_module,
        &encoder,
        &sk,
        k,
        &re,
        &im,
        params.prec(),
        &mut scratch.borrow(),
    );
    let (in_ld, in_lb) = (src.log_delta(), src.log_budget());

    for strategy in [SplitStrategy::MinDepth, SplitStrategy::MinMult] {
        for degree in 2..=511usize {
            let coeffs: Vec<F> = (0..=degree)
                .map(|i| F::from_f64(((i % 7) + 1) as f64 / 16.0).unwrap())
                .collect();
            let bsgs_host = Polynomial::new(Basis::Monomial, coeffs)
                .encode_bsgs_with(&host_module, base2k.into(), coeff_meta.into(), strategy)
                .expect("encode_bsgs_with");
            let bsgs = upload_bsgs(&module, &bsgs_host);

            let mut pb = PowerBasis::new(Basis::Monomial, src.clone());
            with_scratch::<BE, _>(basis_scratch_bytes(&params, &module), |s| {
                pb.populate(degree, bsgs_host.log_split(), bsgs_host.parity(), &module, &tsk, s)
            })
            .expect("populate power basis");

            let mut res = alloc_ct(&params, &module, k);
            let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&res, pb.get_stored(1).unwrap(), &bsgs, &tsk);
            with_scratch::<BE, _>(bytes, |s| {
                module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(
                    &mut res, &pb, &bsgs, &tsk, s,
                )
            })
            .expect("eval poly");

            assert_eq!(
                res.log_delta(),
                in_ld,
                "degree {degree} {strategy:?}: log_delta not preserved"
            );
            assert_eq!(
                in_lb - res.log_budget(),
                bsgs_host.consumed_bits(in_ld, coeff_log_delta),
                "degree {degree} {strategy:?}: consumed-bits mismatch (depth={})",
                bsgs_host.eval_depth(),
            );
        }
    }
}

/// An input whose budget cannot pay the approximation is `InsufficientHomomorphicCapacity` of `ckks_polynomial_approximation_eval`
/// before any write, on an empty arena and on the query.
pub fn test_polynomial_approximation_eval_rejects_insufficient_capacity<BE, F, E>(
    params: crate::test_suite::CKKSTestParams,
    module: &poulpy_hal::layouts::Module<BE>,
    host_module: &poulpy_hal::layouts::Module<poulpy_hal::layouts::HostBytesBackend>,
) where
    BE: crate::test_suite::helpers::TestContextBackend,
    poulpy_hal::layouts::Module<BE>:
        crate::test_suite::helpers::TestContextModule<BE> + crate::api::CKKSApproximationOps<BE, Standard>,
    F: crate::test_suite::helpers::TestScalar,
    E: ReimNew<F>,
{
    use crate::test_suite::{
        helpers::{alloc_scratch, assert_ckks_error, gen_sk_with_raw, gen_tsk},
        parity::{
            helpers::{fixture_ciphertext, snapshot, with_scratch},
            layout,
        },
    };
    use crate::{
        CKKSCompositionError, CKKSInfos, CoeffsMeta, GLWEPlaintextMeta, Scale, SetCKKSInfos, SlotsKind,
        api::CKKSApproximationOps,
        layouts::{CKKSPlaintextAlloc, CKKSPlaintextOwned, PolynomialApproximation},
        polynomial::{Basis, CKKSPolynomialEncode, Polynomial, SplitStrategy},
        test_suite::helpers::upload_pt,
    };
    let b = params.base2k;
    let coeffs = |count: usize| -> anyhow::Result<CKKSPlaintextOwned<BE, Standard>> {
        let mut pt = module.ckks_plaintext_alloc(count.into(), b.into(), (2 * b).into());
        pt.set_meta(GLWEPlaintextMeta {
            scale: Scale::Log(b / 2),
            ..Default::default()
        });
        Ok(pt)
    };
    let coeff_meta = CoeffsMeta {
        k: (2 * b).into(),
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(b / 2),
            ..Default::default()
        },
        fewest_limbs: false,
    };
    let poly = Polynomial::new(Basis::Monomial, vec![0.0f64, 1.0])
        .encode_bsgs_with::<Standard>(host_module, b.into(), coeff_meta, SplitStrategy::MinDepth)
        .unwrap()
        .map_baby_steps_ref(|pt| upload_pt(module, pt));
    let approximation = PolynomialApproximation {
        poly,
        affine: Some([coeffs(1).unwrap(), coeffs(1).unwrap()]),
        scale_pow2: None,
        coeff_log_delta: b / 2,
    };
    let mut scratch = alloc_scratch(&params, module);
    let (sk_raw, _) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());
    let input = fixture_ciphertext(module, &layout(params, params.rank, b - 1, b - 1, 0, SlotsKind::Complex), 41);
    let required = approximation.consumed_bits(input.log_delta());
    assert!(required > 0, "the approximation consumes no budget");
    let mut res = fixture_ciphertext(
        module,
        &layout(params, params.rank, 3 * b + 5, b - 1, 0, SlotsKind::Complex),
        31,
    );
    for bytes in [
        0,
        module.ckks_polynomial_approximation_eval_tmp_bytes(&res, &input, &approximation, &params.tsk_layout()),
    ] {
        let before = snapshot::<BE, _, Standard>(&res);
        let err = with_scratch::<BE, _>(bytes, |s| {
            module.ckks_polynomial_approximation_eval(&mut res, &input, &approximation, &tsk, s)
        })
        .unwrap_err();
        assert_ckks_error(
            "polynomial_approximation_eval: input without budget",
            &err,
            CKKSCompositionError::InsufficientHomomorphicCapacity {
                op: "ckks_polynomial_approximation_eval",
                available_log_budget: 0,
                required_bits: required,
            },
        );
        assert_eq!(snapshot::<BE, _, Standard>(&res), before, "a refused approximation wrote res");
    }
}

fn quarter<F: TestScalar>() -> F {
    F::from_f64(0.25).unwrap()
}

fn three_quarters<F: TestScalar>() -> F {
    quarter::<F>() * F::from_f64(3.0).unwrap()
}

fn factored_value<F: TestScalar>(x: F) -> F {
    let square = x * x;
    let cube = square * x;
    (three_quarters::<F>() * cube * cube + F::one()) * (square - quarter::<F>())
}

/// The budget a factored program leaves from inputs of one scale `log_delta` and of the budgets `budgets`, with
/// constants at `coeff_log_delta`: a product spends the larger scale of its operands from their smaller budget, a
/// product by a constant the constant's scale, and a sum keeps the smaller budget of its terms.
fn program_log_budget(program: &FactoredPolynomial, budgets: &[usize], log_delta: usize, coeff_log_delta: usize) -> usize {
    let mut left = budgets.to_vec();
    for step in program.steps() {
        let mut budget = match &step.factor {
            Factor::Value(v) | Factor::Zero(v) | Factor::PrepareRight(v) => left[*v],
            Factor::Square(v) => left[*v] - log_delta,
            Factor::Product(a, b) | Factor::PreparedProduct(a, b) => left[*a].min(left[*b]) - log_delta,
            Factor::WeightedSum { values, .. } => values.iter().map(|&v| left[v]).min().unwrap_or(0) - coeff_log_delta,
        };
        for update in &step.updates {
            match *update {
                FactorUpdate::Add(v) | FactorUpdate::Sub(v) => budget = budget.min(left[v]),
                FactorUpdate::MulAddPlaintext(v, _) => budget = budget.min(left[v] - coeff_log_delta),
                FactorUpdate::AddPlaintext(_) | FactorUpdate::MulPow2(_) => {}
            }
        }
        left.push(budget);
    }
    left[left.len() - 1]
}

/// A factored program, the constants of its tables, its value on the inputs `x` and `y`, and the input whose square is
/// its widest product.
struct FactoredCase<F> {
    plan: FactoredPolynomial,
    coefficients: Vec<Vec<F>>,
    value: fn(F, F) -> F,
    squared: usize,
}

/// `(0.75 x^6 + 1)(x^2 - 0.25)`: a square, a product of two distinct values, a square of a temporary in place, a
/// weighted sum with its constant, an update in place, a prepared right operand and a prepared product into the
/// result.
fn single_input_case<F: TestScalar>() -> anyhow::Result<FactoredCase<F>> {
    use Factor::{PrepareRight, PreparedProduct, Product, Square, Value, WeightedSum};
    use FactorUpdate::AddPlaintext;
    let plan = FactoredPolynomial::new(
        1,
        vec![2, 1],
        vec![
            FactorStep::new(Square(0), []),
            FactorStep::new(Product(0, 1), []),
            FactorStep::new(Square(2), []),
            FactorStep::new(
                WeightedSum {
                    table: 0,
                    values: vec![3],
                    coefficients: vec![0],
                    constant: Some(1),
                },
                [],
            ),
            FactorStep::new(Value(1), [AddPlaintext((1, 0))]),
            FactorStep::new(PrepareRight(5), []),
            FactorStep::new(PreparedProduct(4, 6), []),
        ],
    )?;
    Ok(FactoredCase {
        plan,
        coefficients: vec![vec![three_quarters::<F>(), F::one()], vec![-quarter::<F>()]],
        value: |x, _| factored_value(x),
        squared: 0,
    })
}

/// `0.25 · 2(x - y^3) - 0.5 y + 0.125 + 0.75 x` on a `y` narrower than `x`, every product reading only `y`: a square of
/// `y`, a product taking over its left operand, a copy of `x` with a subtraction and a doubling in place, and a weighted
/// sum of two values of different widths with its constant and a product by a constant added in place.
fn two_input_case<F: TestScalar>() -> anyhow::Result<FactoredCase<F>> {
    use Factor::{Product, Square, Value, WeightedSum};
    use FactorUpdate::{MulAddPlaintext, MulPow2, Sub};
    let plan = FactoredPolynomial::new(
        2,
        vec![4],
        vec![
            FactorStep::new(Square(1), []),
            FactorStep::new(Product(2, 1), []),
            FactorStep::new(Value(0), [Sub(3), MulPow2(1)]),
            FactorStep::new(
                WeightedSum {
                    table: 0,
                    values: vec![4, 1],
                    coefficients: vec![0, 1],
                    constant: Some(2),
                },
                [MulAddPlaintext(0, (0, 3))],
            ),
        ],
    )?;
    let f = |v: f64| F::from_f64(v).unwrap();
    Ok(FactoredCase {
        plan,
        coefficients: vec![vec![f(0.25), f(-0.5), f(0.125), f(0.75)]],
        value: |x, y| {
            let f = |v: f64| F::from_f64(v).unwrap();
            f(0.5) * (x - y * y * y) - f(0.5) * y + f(0.125) + f(0.75) * x
        },
        squared: 1,
    })
}

/// Runs `body` on `case` bound to its encoded tables, once per slot layout at the degree of `params` and once below it,
/// with a second input `y` of values `ys`, as wide as the first less a scale and three bits, and the query of its
/// evaluation on the inputs the program reads.
fn for_each_factored_layout<BE, F, Rg: Ring>(
    params: &CKKSTestParams,
    module: &Module<BE>,
    host: &Module<HostBytesBackend>,
    case: &FactoredCase<F>,
    mut body: impl FnMut(
        &str,
        &CKKSTestParams,
        &mut PolynomialSetup<BE, F, Rg>,
        (&CKKSCiphertextOwned<BE, Rg>, &[F]),
        &EncodedFactoredPolynomial<'_, CKKSPlaintextOwned<BE, Rg>>,
        usize,
    ) -> anyhow::Result<()>,
) -> anyhow::Result<()>
where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg> + CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
{
    let plan = &case.plan;
    let coefficients: Vec<&[F]> = case.coefficients.iter().map(Vec::as_slice).collect();
    for n in [params.n, params.n / 2] {
        // The secret of the leg below the module's degree keeps a weight its degree holds.
        let leg = CKKSTestParams {
            n,
            hw: params.hw.min(n / 2),
            ..*params
        };
        for slots in [SlotLayout::Full, SlotLayout::Replicated(layout())] {
            let mut setup = polynomial_setup::<BE, F, Rg>(&leg, module, host, slots)?;
            let ys: Vec<F> = (0..setup.xs.len())
                .map(|i| F::from_f64(0.8 * (1.1 * i as f64 + 0.3).sin()).unwrap())
                .collect();
            let zero = vec![F::zero(); ys.len()];
            let y_k = setup.x.k().as_usize() - LOG_DELTA - 3;
            let y = encrypt_batch(&leg, module, &setup.sk, slots, (&ys, &zero), LOG_DELTA, y_k, 2)?;
            let encoded = plan.encode::<BE, F, Rg>(
                module,
                leg.base2k.into(),
                setup.coeff_meta,
                &coefficients,
                &mut setup.encoding.borrow(),
            )?;
            let rebound = plan.bind((0..coefficients.len()).map(|t| encoded.table(t)).collect())?;
            let inputs = [&setup.x, &y];
            let inputs = &inputs[..plan.input_count()];
            let bytes = module.ckks_eval_poly_factored_tmp_bytes(&setup.out, inputs, &rebound, &setup.tsk);
            let label = format!("{}-input factored polynomial on {slots:?} at degree {n}", plan.input_count());
            body(&label, &leg, &mut setup, (&y, &ys), &rebound, bytes)?;
        }
    }
    Ok(())
}

/// The public factored-polynomial evaluator on one input and on two of different widths, on the full and the
/// replicated slot layout, at the module's degree and below it, on exactly its query: precision, output metadata,
/// budget consumed and inputs unchanged.
pub fn test_eval_poly_factored<BE, F, Rg: Ring>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host: &Module<HostBytesBackend>,
) -> anyhow::Result<()>
where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg> + CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
{
    for case in [single_input_case::<F>()?, two_input_case::<F>()?] {
        let count = case.plan.input_count();
        for_each_factored_layout::<BE, F, Rg>(&params, module, host, &case, |label, leg, setup, (y, ys), rebound, bytes| {
            let before = (snapshot::<BE, _, Rg>(&setup.x), snapshot::<BE, _, Rg>(y));
            let log_delta = setup.x.log_delta();
            let budget = program_log_budget(
                &case.plan,
                &[setup.x.log_budget(), y.log_budget()][..count],
                log_delta,
                setup.coeff_meta.log_delta(),
            );
            let slots = setup.x.slot_layout();
            let inputs = [&setup.x, y];
            with_scratch::<BE, _>(bytes, |s| {
                module.ckks_eval_poly_factored(&mut setup.out, &inputs[..count], rebound, &setup.tsk, s)
            })?;

            assert_ct_meta(label, &setup.out, log_delta, budget);
            assert_eq!(setup.out.slot_layout(), slots, "{label}: slot layout");
            assert_eq!(
                before,
                (snapshot::<BE, _, Rg>(&setup.x), snapshot::<BE, _, Rg>(y)),
                "{label}: input changed"
            );
            let (got, _) = decrypt_batch::<BE, F, Rg>(leg, module, &setup.sk, &setup.out, setup.xs.len());
            let want: Vec<F> = setup.xs.iter().zip(ys).map(|(&x, &y)| (case.value)(x, y)).collect();
            assert_precision_for_log_delta(label, &got, &want, setup.out.log_delta(), leg.n);
            Ok(())
        })?;
    }
    Ok(())
}

/// An arena one byte below the query of the factored evaluator refuses with `Internal`, and a source without a tensor
/// key refuses at entry with `MissingRelinearizationKey` at the width of its widest product, that of the square of the
/// input it squares, both on an empty arena too and with `res` unchanged.
pub fn test_eval_poly_factored_rejects_scratch_below_query<BE, F, Rg: Ring>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host: &Module<HostBytesBackend>,
) -> anyhow::Result<()>
where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg> + CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
{
    for case in [single_input_case::<F>()?, two_input_case::<F>()?] {
        let count = case.plan.input_count();
        for_each_factored_layout::<BE, F, Rg>(&params, module, host, &case, |label, _, setup, (y, _), rebound, bytes| {
            let inputs = [&setup.x, y];
            let inputs = &inputs[..count];
            let mut refused = dirty_ct(module, &setup.out, setup.out.k().as_usize());
            let unchanged = snapshot::<BE, _, Rg>(&refused);
            let err = with_scratch::<BE, _>(bytes - 1, |s| {
                module.ckks_eval_poly_factored(&mut refused, inputs, rebound, &setup.tsk, s)
            })
            .unwrap_err();
            assert_ckks_internal(
                label,
                &err,
                &format!(
                    "ckks_eval_poly_factored needs a scratch arena of {bytes} bytes, got {}",
                    bytes - 1
                ),
            );

            let squared = inputs[case.squared];
            let (k, log_delta) = (squared.k().as_usize(), squared.log_delta());
            let lambda = crate::shaping::product_depth(squared.slot_layout(), log_delta).unwrap_or(0);
            let width = k.max(k - log_delta + lambda);
            let no_key: HashMap<i64, BackendGLWEAutomorphismKeyPrepared<BE, Rg>> = HashMap::new();
            let err = with_scratch::<BE, _>(0, |s| {
                module.ckks_eval_poly_factored(&mut refused, inputs, rebound, &no_key, s)
            })
            .unwrap_err();
            assert!(
                matches!(
                    err.composition(),
                    Some(CKKSCompositionError::MissingRelinearizationKey {
                        op: "ckks_eval_poly_factored",
                        k,
                        ..
                    }) if *k as usize == width
                ),
                "{label}: expected MissingRelinearizationKey at {width}, got {err}"
            );
            assert_eq!(
                unchanged,
                snapshot::<BE, _, Rg>(&refused),
                "{label}: a refusal changed the output"
            );
            Ok(())
        })?;
    }
    Ok(())
}

/// A missing input of the factored evaluator refuses with `InvalidOperand` and leaves the output unchanged.
pub fn test_eval_poly_factored_rejects_input_count<BE, F, Rg: Ring>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host: &Module<HostBytesBackend>,
) -> anyhow::Result<()>
where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg> + CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
{
    for_each_factored_layout::<BE, F, Rg>(
        &params,
        module,
        host,
        &single_input_case()?,
        |label, _, setup, _, rebound, _| {
            let mut refused = dirty_ct(module, &setup.out, setup.out.k().as_usize());
            let unchanged = snapshot::<BE, _, Rg>(&refused);
            let missing: &[&CKKSCiphertextOwned<BE, Rg>] = &[];
            let err = with_scratch::<BE, _>(0, |s| {
                module.ckks_eval_poly_factored(&mut refused, missing, rebound, &setup.tsk, s)
            })
            .unwrap_err();
            assert_invalid_operand(label, &err, "ckks_eval_poly_factored", "wrong number of program inputs");
            assert_eq!(
                unchanged,
                snapshot::<BE, _, Rg>(&refused),
                "{label}: refusal changed the output"
            );
            Ok(())
        },
    )
}

/// Operands the factored evaluator cannot take are refused before any write, on an empty arena, with the result
/// unchanged: inputs of another degree, rank, radix or slot layout than the first, a result of another degree or
/// rank, or of a degree the module does not serve, constants of another slot layout, radix or a degree that does not
/// embed, and a product of two ciphertexts or of a ciphertext by a constant the inputs' budgets cannot pay.
pub fn test_eval_poly_factored_rejects_operands<BE, F, Rg: Ring>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host: &Module<HostBytesBackend>,
) -> anyhow::Result<()>
where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg> + CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
{
    const OP: &str = "ckks_eval_poly_factored";
    // Two inputs added, and one input summed with one constant.
    let pair = FactoredPolynomial::new(2, vec![], vec![FactorStep::new(Factor::Value(0), [FactorUpdate::Add(1)])])?;
    let pair = pair.bind::<CKKSPlaintextOwned<BE, Rg>>(vec![])?;
    let single = FactoredPolynomial::new(
        1,
        vec![1],
        vec![FactorStep::new(
            Factor::WeightedSum {
                table: 0,
                values: vec![0],
                coefficients: vec![0],
                constant: None,
            },
            [],
        )],
    )?;
    for_each_factored_layout::<BE, F, Rg>(
        &params,
        module,
        host,
        &single_input_case()?,
        |label, leg, setup, _, rebound, _| {
            let like = |n: usize, base2k: usize, rank: usize, slot_layout: SlotLayout| {
                let mut ct = module.ckks_ciphertext_alloc_from_glwe_infos(&poulpy_core::layouts::GLWELayout {
                    n: n.into(),
                    base2k: base2k.into(),
                    k: setup.x.k(),
                    rank: rank.into(),
                });
                ct.set_meta(GLWEPlaintextMeta {
                    slot_layout,
                    ..setup.x.meta()
                });
                ct
            };
            let (n, base2k, rank, slots) = (leg.n, leg.base2k, leg.rank, setup.x.slot_layout());
            let other_slots = match slots {
                SlotLayout::Full => SlotLayout::Replicated(layout()),
                SlotLayout::Replicated(_) => SlotLayout::Full,
            };
            let mut res = dirty_ct(module, &setup.out, setup.out.k().as_usize());
            let unchanged = snapshot::<BE, _, Rg>(&res);
            let refuse = |res: &mut CKKSCiphertextOwned<BE, Rg>,
                          inputs: &[&CKKSCiphertextOwned<BE, Rg>],
                          poly: &EncodedFactoredPolynomial<'_, CKKSPlaintextOwned<BE, Rg>>,
                          case: &str,
                          expected: CKKSCompositionError| {
                let before = snapshot::<BE, _, Rg>(res);
                let err = with_scratch::<BE, _>(0, |s| module.ckks_eval_poly_factored(res, inputs, poly, &setup.tsk, s))
                    .expect_err("the operands are refused");
                assert_ckks_error(&format!("{label}: {case}"), &err, expected);
                assert_eq!(before, snapshot::<BE, _, Rg>(res), "{label}: {case}: the refusal wrote res");
            };
            let invalid = |reason: &str| CKKSCompositionError::InvalidOperand {
                op: OP,
                reason: reason.into(),
            };

            let input = "input degree, rank, radix or slot layout differs";
            for (case, other) in [
                ("an input of another degree", like(n / 2, base2k, rank, slots)),
                ("an input of another rank", like(n, base2k, rank + 1, slots)),
                ("an input of another radix", like(n, base2k - 1, rank, slots)),
                ("an input of another slot layout", like(n, base2k, rank, other_slots)),
            ] {
                refuse(&mut res, &[&setup.x, &other], &pair, case, invalid(input));
            }
            let result = "the result differs from the inputs in degree or rank";
            refuse(
                &mut like(n / 2, base2k, rank, slots),
                &[&setup.x],
                rebound,
                "a result of another degree",
                invalid(result),
            );
            refuse(
                &mut like(n, base2k, rank + 1, slots),
                &[&setup.x],
                rebound,
                "a result of another rank",
                invalid(result),
            );
            refuse(
                &mut like(2 * module.n(), base2k, rank, slots),
                &[&setup.x],
                rebound,
                "a result above the module degree",
                invalid("operand degree exceeds the module degree"),
            );

            let mut constant = |base2k: usize, slot_layout: SlotLayout| -> anyhow::Result<_> {
                let mut meta = setup.coeff_meta;
                meta.meta.slot_layout = slot_layout;
                single.encode::<BE, F, Rg>(module, base2k.into(), meta, &[&[F::one()]], &mut setup.encoding.borrow())
            };
            let other_layout = constant(base2k, other_slots)?;
            refuse(
                &mut res,
                &[&setup.x],
                &other_layout,
                "constants of another slot layout",
                invalid("the constants are encoded for another slot layout than the input's"),
            );
            let other_radix = constant(base2k - 1, slots)?;
            refuse(
                &mut res,
                &[&setup.x],
                &other_radix,
                "a constant of another radix",
                CKKSCompositionError::PlaintextBase2KMismatch {
                    op: OP,
                    ct_base2k: base2k,
                    pt_base2k: base2k - 1,
                },
            );
            let mut wide = module.ckks_plaintext_alloc(n.into(), base2k.into(), setup.coeff_meta.k);
            wide.set_meta_checked(GLWEPlaintextMeta {
                slot_layout: slots,
                ..setup.coeff_meta.meta
            })?;
            let wide = single.bind(vec![std::slice::from_ref(&wide)])?;
            let narrow = like(n / 2, base2k, rank, slots);
            refuse(
                &mut like(n / 2, base2k, rank, slots),
                &[&narrow],
                &wide,
                "a constant of a degree above the inputs'",
                CKKSCompositionError::PlaintextDegreeMismatch {
                    op: OP,
                    ct_n: n / 2,
                    pt_n: n,
                    rule: DIVISOR,
                },
            );

            let delta = setup.x.log_delta();
            let short = dirty_ct(module, &setup.x, delta + delta / 2);
            refuse(
                &mut res,
                &[&short],
                rebound,
                "a product the input's budget cannot pay",
                CKKSCompositionError::MultiplicationPrecisionUnderflow {
                    op: OP,
                    lhs_log_budget: delta / 2,
                    rhs_log_budget: delta / 2,
                    lhs_log_delta: delta,
                    rhs_log_delta: delta,
                },
            );
            let same = constant(base2k, slots)?;
            let pt = same.plaintext((0, 0));
            let (pt_delta, pt_budget) = (pt.log_delta(), pt.log_budget());
            let short = dirty_ct(module, &setup.x, delta + pt_delta - 1);
            refuse(
                &mut res,
                &[&short],
                &same,
                "a product by a constant the input's budget cannot pay",
                CKKSCompositionError::MultiplicationPrecisionUnderflow {
                    op: OP,
                    lhs_log_budget: pt_delta - 1,
                    rhs_log_budget: pt_budget,
                    lhs_log_delta: delta,
                    rhs_log_delta: pt_delta,
                },
            );
            assert_eq!(unchanged, snapshot::<BE, _, Rg>(&res), "{label}: a refusal wrote res");
            Ok(())
        },
    )
}

/// Values [`CKKSFactoredPolynomialEncode::encode`] cannot encode are refused with `InvalidOperand` before any encoding:
/// a zero radix or width, tables of other lengths than the program's, and a nonfinite value.
pub fn test_factored_polynomial_encode_rejects_unencodable_constants<BE, F, Rg: Ring>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host: &Module<HostBytesBackend>,
) -> anyhow::Result<()>
where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg> + CKKSFactoredPolynomialEvaluationOps<BE, Rg>,
{
    const OP: &str = "CKKSFactoredPolynomialEncode::encode";
    let plan = single_input_case::<F>()?.plan;
    let mut setup = polynomial_setup::<BE, F, Rg>(&params, module, host, SlotLayout::Full)?;
    let meta = setup.coeff_meta;
    let base2k = params.base2k.into();
    let (one, nan) = (F::one(), F::from_f64(f64::NAN).unwrap());
    let mut encode = |base2k, meta, values: &[&[F]]| {
        let error = plan
            .encode::<BE, F, Rg>(module, base2k, meta, values, &mut setup.encoding.borrow())
            .err()
            .expect("the values are refused");
        error.downcast::<crate::CKKSError>().expect("a CKKS error")
    };
    let mut narrow = meta;
    narrow.k = 0usize.into();
    let invalid = |reason: &str| CKKSCompositionError::InvalidOperand {
        op: OP,
        reason: reason.into(),
    };
    for (case, error, expected) in [
        (
            "a zero width",
            encode(base2k, narrow, &[&[one, one], &[one]]),
            invalid("the operands' torus width, k, is 0"),
        ),
        (
            "a zero radix",
            encode(0usize.into(), meta, &[&[one, one], &[one]]),
            invalid("the radix, base2k, is 0"),
        ),
        (
            "tables of other lengths",
            encode(base2k, meta, &[&[one], &[one]]),
            invalid("coefficient table lengths differ"),
        ),
        (
            "a nonfinite value",
            encode(base2k, meta, &[&[one, nan], &[one]]),
            invalid("nonfinite coefficient"),
        ),
    ] {
        assert_ckks_error(case, &error, expected);
    }
    Ok(())
}
