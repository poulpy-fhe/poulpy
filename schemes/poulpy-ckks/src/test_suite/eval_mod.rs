use crate::Scale;
use crate::api::{CKKSCopyOps, CKKSEncodingOps};
use poulpy_core::layouts::{
    GGLWEInfos, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, SetK,
    prepared::GLWETensorKeyPreparedToBackendRef,
};
use poulpy_hal::{
    api::{ReimNew, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{HostBytesBackend, Module, ScratchOwned, Standard},
};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSInfos, CoeffsMeta, GLWEPlaintextMeta, SetCKKSInfos, SlotLayout,
    api::{CKKSAllOpsTmpBytes, CKKSEncodingHostOps, CKKSEvalModOps},
    layouts::{
        CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSPlaintextOwned,
        eval_mod::{EvalMod, EvalModBase, EvalModPlan, EvalModPoly, EvalModType, ckks_eval_mod_compile},
    },
    polynomial::SplitStrategy,
    test_suite::CKKSTestParams,
    test_suite::reference_encoder::ReferenceEncoder,
};

use super::helpers::{
    TestContextBackend, TestContextModule, TestScalar, assert_ckks_error, ckks_decrypt_decode, ckks_encrypt_with_prec, ckks_spec,
    gen_sk_with_raw, gen_tsk, precision_stats,
};
use super::parity::helpers::{fixture_ciphertext, snapshot, with_scratch};
use crate::SlotsKind;

fn alloc_scratch_eval_mod<BE>(params: &super::CKKSTestParams, module: &Module<BE>, res_k: usize) -> ScratchOwned<BE>
where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
{
    let mut ct = module.ckks_ciphertext_alloc::<Standard>(params.base2k.into(), params.k.into());
    ct.set_meta(params.prec().meta);
    let mut res = module.ckks_ciphertext_alloc::<Standard>(params.base2k.into(), res_k.into());
    res.set_meta(params.prec().meta);
    let pt_prec = ckks_spec(params.n, params.base2k, 8, 10);
    let tsk_layout = super::CKKSTestParams { k: res_k, ..*params }.tsk_layout();
    ScratchOwned::<BE>::alloc(module.ckks_all_ops_tmp_bytes(&res, &pt_prec, &tsk_layout))
}

#[derive(Clone, Copy, Debug)]
enum Reference {
    /// The retained circuit polynomials — isolates FHE/BSGS fidelity.
    Polynomial,
    /// The ideal trigonometric `x mod 1` — tests approximation + noise end-to-end.
    Ideal,
}

fn two_pi<F: TestScalar>() -> F {
    F::PI() + F::PI()
}

/// Reference evaluation of the `x mod 1` pipeline at the normalized Chebyshev
/// variable `t` (the encrypted value, in `[-1, 1]`).
fn oracle<F, P>(params: &EvalMod<F, P>, lit: &EvalModPlan, t: F, reference: Reference) -> (F, F)
where
    F: TestScalar,
{
    match reference {
        Reference::Polynomial => oracle_polynomial(params, lit, t),
        Reference::Ideal => oracle_ideal(params, lit, t),
    }
}

/// Replays the circuit on its retained polynomials: base polynomial, then the
/// range-extension squarings, then the optional arcsine post-composition. The
/// centred variants first apply their input offset.
fn oracle_polynomial<F, P>(params: &EvalMod<F, P>, _lit: &EvalModPlan, t: F) -> (F, F)
where
    F: TestScalar,
{
    let two = F::one() + F::one();
    let t = t + params.plan.input_offset::<F>().unwrap_or_else(F::zero);
    match &params.f_mod_poly {
        EvalModPoly::Complex(poly) => {
            let (mut re, mut im) = poly.evaluate(t);
            for _ in 0..params.plan.f_mod_log_interval_reduction {
                (re, im) = (re * re - im * im, two * re * im);
            }
            (re, im)
        }
        EvalModPoly::Real(poly) => {
            let mut p = poly.evaluate(t);
            let s = params.range_extension_scale();
            for i in 0..params.plan.f_mod_log_interval_reduction {
                let dac = F::from_f64(s.powi(1i32 << (i + 1))).unwrap();
                p = two * p * p - dac;
            }
            if let Some(inv) = &params.f_mod_inv_poly {
                p = inv.evaluate(p);
            }
            (p, F::zero())
        }
    }
}

/// The exact target the pipeline approximates. The encrypted value `t` is the
/// normalized Chebyshev variable; the modular coordinate is `x = interval·t =
/// I + m/MessageRatio`. Regardless of the variant, the final
/// amplitude is `(1/2π)·scaling` and the function reduces to `sin(2π·x)`
/// (`exp` returns the complex exponential), post-composed with `asin` when an
/// arcsine inverse is configured.
fn oracle_ideal<F, P>(params: &EvalMod<F, P>, lit: &EvalModPlan, t: F) -> (F, F)
where
    F: TestScalar,
{
    let amp = F::from_f64(params.plan.scaling.unwrap_or(1.0) * std::f64::consts::TAU.recip()).unwrap();
    let x = t / F::from_f64(lit.input_scaling().unwrap()).unwrap();
    let theta = two_pi::<F>() * x;
    if matches!(lit.eval_mod_type, EvalModType::ExpCmplx) {
        return (amp * theta.cos(), amp * theta.sin());
    }
    let mut y = theta.sin();
    if params.f_mod_inv_poly.is_some() {
        y = y.asin();
    }
    (amp * y, F::zero())
}

/// The one [`EvalModType::CompactCos`] plan at the evaluation scale `2^f_mod_log_delta`.
pub(crate) fn compact_cosine_plan(f_mod_log_delta: usize) -> EvalModPlan {
    EvalModPlan {
        eval_mod_type: EvalModType::CompactCos,
        log_msg_ratio: 13,
        f_mod_degree: 32,
        f_mod_interval: 16,
        f_mod_log_interval_reduction: 3,
        f_mod_inv_degree: None,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: CoeffsMeta::from_delta_budget(44, 8),
        f_mod_log_delta,
        packed: false,
    }
}

fn run_eval_mod_case<BE, F, E>(
    params: super::CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
    label: &str,
    lit: EvalModPlan,
    required_log2_prec: f64,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F> + CKKSEvalModOps<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    // Coefficients are encoded at the scale EvalMod runs at (`f_mod_log_delta`), the fixed ones of the compact cosine at
    // their own.
    let mut lit = lit;
    if lit.eval_mod_type != EvalModType::CompactCos {
        lit.coeffs_meta = CoeffsMeta::from_delta_budget(lit.f_mod_log_delta, params.base2k);
    }
    let compile_bytes = CKKSEncodingHostOps::<BE, F>::ckks_encoding_host_tmp_bytes(module, params.n / 2);
    let mut params_be = with_scratch::<BE, _>(compile_bytes, |s| {
        ckks_eval_mod_compile::<BE, F, Standard>(params.base2k.into(), lit, module, s)
    })
    .expect("ckks_eval_mod_compile");
    assert_eq!(lit.consumed_bits(), params_be.consumed_bits(), "{label}: consumed bits");
    assert_eq!(lit.eval_depth(), params_be.eval_depth(), "{label}: eval depth");

    // Input message scale, below the plan scale so EvalMod's internal raise to
    // `f_mod_log_delta` is exercised, and holding the message ratio above the precision asked for.
    let input_log_delta = 40.max(32 + lit.log_msg_ratio);
    let dsize = 2;
    let test_params = CKKSTestParams {
        n: params.n,
        base2k: params.base2k,
        // Budget for the evaluation (charged at `f_mod_log_delta`) + head-room,
        // rounded to `dsize·base2k` so the tensor-key gadget layout stays valid.
        k: (lit.consumed_bits() + input_log_delta + 2 * params.base2k).next_multiple_of(dsize * params.base2k),
        hw: 192,
        prec_meta: GLWEPlaintextMeta {
            scale: Scale::Log(input_log_delta),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
        prec_log_budget: 10,
        dsize,
        rank: 1,
    };

    let slots = test_params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(slots).unwrap();

    // Sample I·q + m over the input range represented by the plan scaling.
    let mr = (1u64 << lit.log_msg_ratio) as f64;
    let input_scaling = lit.input_scaling().unwrap();
    let integer_bound = (lit.f_mod_interval as f64 - mr.recip()).floor().max(0.0);
    let mut source = module.source([0u8; 32]);
    let mut x_re_raw: Vec<F> = (0..slots)
        .map(|_| {
            let value = source.next_f64(-integer_bound, integer_bound).round() * mr + source.next_f64(-1.0, 1.0);
            F::from_f64(value * input_scaling / mr).unwrap()
        })
        .collect();
    // Worst-case slots: both outer integer multiples plus a half-message.
    x_re_raw[0] = F::from_f64((integer_bound * mr + 0.5) * input_scaling / mr).unwrap();
    x_re_raw[1] = F::from_f64(-(integer_bound * mr + 0.5) * input_scaling / mr).unwrap();
    let x_im_raw = vec![F::zero(); x_re_raw.len()];

    let (sk_raw, sk) = gen_sk_with_raw(&test_params, module, host_module, [0u8; 32]);
    // `res` must span the raised scale EvalMod evaluates at (`f_mod_log_delta`),
    // which is wider than the input scale by `f_mod_log_delta - input_log_delta`.
    let res_k = test_params.k + lit.f_mod_log_delta.saturating_sub(input_log_delta);
    let mut scratch = alloc_scratch_eval_mod(&test_params, module, res_k);
    // The tensor key covers the width EvalMod multiplies at.
    let tsk = gen_tsk(
        &CKKSTestParams { k: res_k, ..test_params },
        module,
        &sk_raw,
        &mut scratch.borrow(),
    );

    let ct_input = ckks_encrypt_with_prec(
        &test_params,
        module,
        host_module,
        &encoder,
        &sk,
        test_params.k,
        &x_re_raw,
        &x_im_raw,
        test_params.prec(),
        &mut scratch.borrow(),
    );

    let (in_ld, in_lb) = (ct_input.log_delta(), ct_input.log_budget());
    let mut res = module.ckks_ciphertext_alloc(test_params.base2k.into(), res_k.into());
    let eval_bytes = module.ckks_eval_mod_tmp_bytes(&res, &ct_input, &params_be, &tsk);

    // An input of rank 2, or of less budget than the evaluation consumes, is refused on an empty arena.
    let consumed = params_be.consumed_bits();
    let mut rank2 = test_params.prec();
    rank2.glwe_layout.rank = 2usize.into();
    let short = ckks_spec(test_params.n, test_params.base2k, input_log_delta, consumed - 1);
    for (case, mut input, want) in [
        (
            "rank 2",
            fixture_ciphertext(module, &rank2, 71),
            CKKSCompositionError::InvalidOperand {
                op: "ckks_eval_mod",
                reason: "supports rank-1 ciphertexts only, got rank 2".into(),
            },
        ),
        (
            "short budget",
            fixture_ciphertext(module, &short, 72),
            CKKSCompositionError::InsufficientHomomorphicCapacity {
                op: "ckks_eval_mod",
                available_log_budget: consumed - 1,
                required_bits: consumed,
            },
        ),
    ] {
        let before = (snapshot::<BE, _, Standard>(&res), snapshot::<BE, _, Standard>(&input));
        let err = with_scratch::<BE, _>(0, |s| module.ckks_eval_mod(&mut res, &mut input, &params_be, &tsk, s)).unwrap_err();
        assert_ckks_error(&format!("{label}: {case}"), &err, want);
        assert_eq!(
            (snapshot::<BE, _, Standard>(&res), snapshot::<BE, _, Standard>(&input)),
            before,
            "{label}: {case}: a refused EvalMod wrote an operand"
        );
    }
    // A real EvalMod short of a range-extension constant is refused on an empty arena.
    if let Some(last) = params_be.range_extension_consts.as_mut().and_then(Vec::pop) {
        let steps = params_be.plan.f_mod_log_interval_reduction;
        let mut input = fixture_ciphertext(module, &test_params.prec(), 74);
        let before = (snapshot::<BE, _, Standard>(&res), snapshot::<BE, _, Standard>(&input));
        let err = with_scratch::<BE, _>(0, |s| module.ckks_eval_mod(&mut res, &mut input, &params_be, &tsk, s)).unwrap_err();
        let want = CKKSCompositionError::InvalidOperand {
            op: "ckks_eval_mod",
            reason: format!(
                "the range extension takes one constant per step, got {} for {steps} steps",
                steps - 1
            ),
        };
        assert_ckks_error(&format!("{label}: a short range extension"), &err, want);
        assert_eq!(
            (snapshot::<BE, _, Standard>(&res), snapshot::<BE, _, Standard>(&input)),
            before,
            "{label}: a short range extension: a refused EvalMod wrote an operand"
        );
        params_be.range_extension_consts.as_mut().expect("popped above").push(last);
    }
    // A program short of a constant is refused on an empty arena.
    if let EvalModBase::Factored { constants, .. } = &mut params_be.f_mod_base {
        let last = constants.pop().expect("a table of constants");
        let short = constants.len();
        let mut input = fixture_ciphertext(module, &test_params.prec(), 76);
        let before = (snapshot::<BE, _, Standard>(&res), snapshot::<BE, _, Standard>(&input));
        let err = with_scratch::<BE, _>(0, |s| module.ckks_eval_mod(&mut res, &mut input, &params_be, &tsk, s)).unwrap_err();
        let want = CKKSCompositionError::InvalidOperand {
            op: "ckks_eval_mod",
            reason: format!(
                "the base program takes one input and one table holding its constants, got 1 inputs and {short} constants \
                 for tables of [{}]",
                short + 1
            ),
        };
        assert_ckks_error(&format!("{label}: a short table"), &err, want);
        assert_eq!(
            (snapshot::<BE, _, Standard>(&res), snapshot::<BE, _, Standard>(&input)),
            before,
            "{label}: a short table: a refused EvalMod wrote an operand"
        );
        if let EvalModBase::Factored { constants, .. } = &mut params_be.f_mod_base {
            constants.push(last);
        }
    }
    // A tensor key of one digit, narrower than the width EvalMod relinearizes at, is refused before `ct` or `res` is
    // written.
    let narrow_tsk = gen_tsk(
        &CKKSTestParams {
            k: test_params.dsize * test_params.base2k,
            ..test_params
        },
        module,
        &sk_raw,
        &mut scratch.borrow(),
    );
    let mut input = fixture_ciphertext(
        module,
        &ckks_spec(
            test_params.n,
            test_params.base2k,
            input_log_delta,
            test_params.k - input_log_delta,
        ),
        73,
    );
    let before = (snapshot::<BE, _, Standard>(&res), snapshot::<BE, _, Standard>(&input));
    let err = with_scratch::<BE, _>(0, |s| module.ckks_eval_mod(&mut res, &mut input, &params_be, &narrow_tsk, s)).unwrap_err();
    assert!(
        matches!(
            err.composition(),
            Some(CKKSCompositionError::RelinearizationKeyTooNarrow { op: "ckks_eval_mod", .. })
        ),
        "{label}: a narrow tensor key: {err}"
    );
    assert_eq!(
        (snapshot::<BE, _, Standard>(&res), snapshot::<BE, _, Standard>(&input)),
        before,
        "{label}: a narrow tensor key: a refused EvalMod wrote an operand"
    );
    with_scratch::<BE, _>(eval_bytes, |s| {
        module.ckks_eval_mod(&mut res, &mut ct_input.clone(), &params_be, &tsk, s)
    })
    .expect("ckks_eval_mod");

    // `ct` is working storage in place when its allocation holds the working width, and a carved copy stands in for it
    // otherwise: the same output on either side of that width.
    let plan_scale = params_be.plan.f_mod_log_delta;
    let past_allocation = plan_scale + ct_input.k().as_usize() - ct_input.max_k().as_usize() - 1;
    for scale in [past_allocation, plan_scale + 1] {
        let mut narrow = ct_input.clone();
        narrow.set_meta(GLWEPlaintextMeta {
            scale: Scale::Log(scale),
            ..narrow.meta()
        });
        let width = narrow.log_budget() + plan_scale;
        assert_eq!(
            width > narrow.max_k().as_usize(),
            scale == past_allocation,
            "{label}: the case at scale {scale}"
        );
        let mut wide = module.ckks_ciphertext_alloc(test_params.base2k.into(), width.max(narrow.k().as_usize()).into());
        wide.set_meta(narrow.meta());
        wide.set_k(narrow.k());
        with_scratch::<BE, _>(module.ckks_copy_tmp_bytes(&wide, &narrow), |s| {
            module.ckks_copy(&mut wide, &narrow, s)
        })
        .unwrap();
        let res_layout = ckks_spec(test_params.n, test_params.base2k, input_log_delta, res_k - input_log_delta);
        let mut copied = fixture_ciphertext(module, &res_layout, 74);
        let mut in_place = fixture_ciphertext(module, &res_layout, 75);
        let copy_bytes = module.ckks_eval_mod_tmp_bytes(&copied, &narrow, &params_be, &tsk);
        let in_place_bytes = module.ckks_eval_mod_tmp_bytes(&in_place, &wide, &params_be, &tsk);
        with_scratch::<BE, _>(copy_bytes, |s| {
            module.ckks_eval_mod(&mut copied, &mut narrow, &params_be, &tsk, s)
        })
        .unwrap();
        with_scratch::<BE, _>(in_place_bytes, |s| {
            module.ckks_eval_mod(&mut in_place, &mut wide, &params_be, &tsk, s)
        })
        .unwrap();
        assert_eq!(
            snapshot::<BE, _, Standard>(&in_place),
            snapshot::<BE, _, Standard>(&copied),
            "{label}: EvalMod at scale {scale}"
        );
    }

    // Exact externally visible bit-consumption: EvalMod arithmetic is charged at
    // the plan scale. Returning from that raised scale to the input scale
    // preserves the remaining budget, matching `ckks_set_log_delta`.
    assert_eq!(res.log_delta(), in_ld, "{label}: eval_mod should preserve log_delta");
    assert_eq!(
        in_lb - res.log_budget(),
        params_be.consumed_bits(),
        "{label}: eval_mod consumed bits mismatch"
    );

    let (re_out, im_out) =
        ckks_decrypt_decode::<BE, F, E, Standard>(&test_params, module, &encoder, &res, &sk, &mut scratch.borrow());

    // The eval_mod output recovers the message scaled by 1/message_ratio (the
    // amplitude folds in `scaling`, which is 1 here). Scale the output and the
    // references back up by message_ratio so precision is measured on the recovered
    // message at its true magnitude rather than on the down-scaled slot value.
    let mr_f = F::from_f64(mr).unwrap();
    let got_re: Vec<F> = re_out.iter().map(|&v| v * mr_f).collect();

    // Compare the FHE output against both references: the circuit's own
    // polynomials (FHE fidelity) and the ideal x mod 1 (approximation + noise).
    for reference in [Reference::Polynomial, Reference::Ideal] {
        let want: Vec<(F, F)> = x_re_raw.iter().map(|&t| oracle(&params_be, &lit, t, reference)).collect();
        let want_re: Vec<F> = want.iter().map(|&(re, _)| re * mr_f).collect();

        let stats = precision_stats(&got_re, &want_re, test_params.prec().log_delta());

        println!(
            "PREC {label} [{reference:?}]: avg={:.2} min={:.2}",
            stats.avg_log2_prec, stats.min_log2_prec
        );

        assert!(
            stats.avg_log2_prec >= required_log2_prec,
            "{label} [{reference:?}]: avg precision {:.1} bits < {required_log2_prec:.1} (worst_err={}, worst_idx={}, got={}, want={})",
            stats.avg_log2_prec,
            stats.worst_err,
            stats.worst_idx,
            stats.worst_got,
            stats.worst_want
        );

        if matches!(lit.eval_mod_type, EvalModType::ExpCmplx) {
            let want_im: Vec<F> = want.iter().map(|&(_, im)| im * mr_f).collect();
            let got_im: Vec<F> = im_out.iter().map(|&v| v * mr_f).collect();
            let stats_im = precision_stats(&got_im, &want_im, test_params.prec().log_delta());
            assert!(
                stats_im.avg_log2_prec >= required_log2_prec,
                "{label} [{reference:?}] (imag): avg precision {:.1} bits < {required_log2_prec:.1} (worst_err={}, worst_idx={}, got={}, want={})",
                stats_im.avg_log2_prec,
                stats_im.worst_err,
                stats_im.worst_idx,
                stats_im.worst_got,
                stats_im.worst_want
            );
        }
    }
}

pub fn test_eval_mod_sin_continuous_minimal<BE, F, E>(
    params: super::CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSEvalModOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let lit = EvalModPlan {
        eval_mod_type: EvalModType::SinCheby,
        log_msg_ratio: 8,
        f_mod_degree: 127,
        f_mod_interval: 14,
        f_mod_log_interval_reduction: 0,
        f_mod_inv_degree: None,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: CoeffsMeta::from_delta_budget(0, 0), // overwritten by run_eval_mod_case
        f_mod_log_delta: 60,
        packed: false,
    };
    run_eval_mod_case::<BE, F, E>(params, module, host_module, "eval_mod_sin_continuous_minimal", lit, 18.0);
}

pub fn test_eval_mod_sin_continuous_with_arcsine<BE, F, E>(
    params: super::CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSEvalModOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let lit = EvalModPlan {
        eval_mod_type: EvalModType::SinCheby,
        log_msg_ratio: 8,
        f_mod_degree: 127,
        f_mod_interval: 14,
        f_mod_log_interval_reduction: 0,
        f_mod_inv_degree: Some(3),
        f_mod_log_delta: 60,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: CoeffsMeta::from_delta_budget(0, 0), // overwritten by run_eval_mod_case
        packed: false,
    };
    run_eval_mod_case::<BE, F, E>(params, module, host_module, "eval_mod_sin_continuous_arcsine", lit, 18.0);
}

pub fn test_eval_mod_cos_discrete<BE, F, E>(
    params: super::CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSEvalModOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let lit = EvalModPlan {
        eval_mod_type: EvalModType::CosHK,
        log_msg_ratio: 8,
        f_mod_degree: 30,
        f_mod_interval: 16,
        f_mod_log_interval_reduction: 3,
        f_mod_inv_degree: None,
        f_mod_log_delta: 60,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: CoeffsMeta::from_delta_budget(0, 0), // overwritten by run_eval_mod_case
        packed: false,
    };
    run_eval_mod_case::<BE, F, E>(params, module, host_module, "eval_mod_cos_discrete", lit, 18.0);
}

pub fn test_eval_mod_cos_continuous<BE, F, E>(
    params: super::CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSEvalModOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let lit = EvalModPlan {
        eval_mod_type: EvalModType::CosCheby,
        log_msg_ratio: 4,
        f_mod_degree: 31,
        f_mod_interval: 16,
        f_mod_log_interval_reduction: 3,
        f_mod_inv_degree: None,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: CoeffsMeta::from_delta_budget(0, 0), // overwritten by run_eval_mod_case
        f_mod_log_delta: 60,
        packed: false,
    };
    run_eval_mod_case::<BE, F, E>(params, module, host_module, "eval_mod_cos_continuous", lit, 18.0);
}

pub fn test_eval_mod_exp<BE, F, E>(params: super::CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSEvalModOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let lit = EvalModPlan {
        eval_mod_type: EvalModType::ExpCmplx,
        log_msg_ratio: 4,
        f_mod_degree: 31,
        f_mod_interval: 16,
        f_mod_log_interval_reduction: 3,
        f_mod_inv_degree: None,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: CoeffsMeta::from_delta_budget(0, 0), // overwritten by run_eval_mod_case
        f_mod_log_delta: 60,
        packed: false,
    };
    run_eval_mod_case::<BE, F, E>(params, module, host_module, "eval_mod_exp", lit, 18.0);
}

pub fn test_eval_mod_cos_discrete_even<BE, F, E>(
    params: super::CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSEvalModOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let lit = EvalModPlan {
        eval_mod_type: EvalModType::CosHKEven,
        log_msg_ratio: 8,
        f_mod_degree: 30,
        f_mod_interval: 16,
        f_mod_log_interval_reduction: 3,
        f_mod_inv_degree: None,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: CoeffsMeta::from_delta_budget(0, 0),
        f_mod_log_delta: 60,
        packed: false,
    };
    assert!(lit.folds_even_base());
    run_eval_mod_case::<BE, F, E>(params, module, host_module, "eval_mod_cos_discrete_even", lit, 18.0);
}

pub fn test_eval_mod_compact_cos<BE, F, E>(
    params: super::CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSEvalModOps<BE, Standard>,
    CKKSCiphertextOwned<BE, Standard>:
        GLWEToBackendMut<BE, Standard> + GLWEToBackendRef<BE, Standard> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE, Standard>: GLWEToBackendRef<BE, Standard> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard>: GLWETensorKeyPreparedToBackendRef<BE, Standard> + GGLWEInfos,
    F: TestScalar,
    E: ReimNew<F>,
{
    let lit = compact_cosine_plan(58);
    assert_eq!((lit.eval_depth(), lit.max_ciphertext_products()), (8, 9));
    run_eval_mod_case::<BE, F, E>(params, module, host_module, "eval_mod_compact_cos", lit, 18.0);
}
