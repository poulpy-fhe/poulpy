//! Paired polynomial engines, one-shot derived schedules, and EvalMod.
use super::{
    helpers::{Snapshot, assert_untagged, fixture_ciphertext, fixture_operand, fixture_plaintext, snapshot, with_scratch},
    keys::{key_layout, prepared_tensor_key},
};
use crate::Scale;
use crate::{
    CKKSInfos, CKKSLayout, CoeffsMeta, GLWEPlaintextMeta, SlotLayout, SlotsKind,
    api::{CKKSAllOpsTmpBytes, CKKSEncodingHostOps, CKKSEncodingScalar, CKKSEvalModOps, CKKSPolynomialEvaluationOps},
    layouts::{
        CKKSCiphertextOwned, CKKSPlaintextAlloc, CKKSPlaintextOwned,
        eval_mod::{EvalModPlan, EvalModType, ckks_eval_mod_compile},
    },
    oep::{CKKSEncodingImpl, CKKSImpl, CKKSPolynomialEvaluationImpl},
    polynomial::{Basis, CKKSPolynomialEncode, ComplexPolynomial, Parity, Polynomial, SplitStrategy},
    power_basis::{CKKSPowerBasisGen, CKKSPowerBasisInsert, PowerBasis},
    test_suite::{CKKSTestParams, eval_mod::compact_cosine_plan},
};
use poulpy_core::{
    GLWEAdd, GLWEFill,
    api::GLWETensorKeyPreparedFactory,
    layouts::{GGLWEInfos, GGLWELayout, GLWEInfos, GLWELayout, GLWETensorKeyPrepared, LWEInfos},
};
use poulpy_hal::{
    layouts::{Backend, HostBytesBackend, Module, Ring, Standard},
    test_suite::upload_vec_znx,
};

fn upload<BE: Backend<ZnxWord = i64>, Rg: Ring>(
    module: &Module<BE>,
    pt: &CKKSPlaintextOwned<HostBytesBackend, Rg>,
) -> CKKSPlaintextOwned<BE, Rg> {
    let mut out = module.ckks_plaintext_alloc_from_infos(pt);
    *out.data_mut() = upload_vec_znx::<BE, Rg>(pt.data());
    out
}

/// Shape, tensor key and scratch shared by the polynomial runs.
struct Setup<BE: Backend, Rg: Ring = Standard> {
    layout: CKKSLayout,
    key: GGLWELayout,
    prepared_key: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg>,
    coeff_meta: CoeffsMeta,
    bytes: usize,
    host: Module<HostBytesBackend>,
}

fn setup<BE, Rg: Ring>(params: CKKSTestParams, module: &Module<BE>) -> Setup<BE, Rg>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: CKKSAllOpsTmpBytes<BE> + GLWETensorKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
{
    let b = params.base2k;
    let layout = CKKSLayout {
        glwe_layout: GLWELayout {
            n: module.n().into(),
            base2k: b.into(),
            k: (12 * b + 1).into(),
            rank: 1usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(10),
            slots: SlotsKind::Real,
            log_sparsity: 1,
            slot_layout: SlotLayout::Full,
        },
    };
    let key = key_layout(module.n(), b, layout.k().as_usize(), 1, 1, 1);
    let prepared_key = prepared_tensor_key(module, &key, 113);
    let coeff_meta = CoeffsMeta::from_delta_budget(10, 10);
    let pt_layout = CKKSLayout {
        glwe_layout: GLWELayout {
            k: coeff_meta.k,
            rank: 0usize.into(),
            ..layout.glwe_layout
        },
        meta: coeff_meta.meta,
    };
    let bytes = module.ckks_all_ops_tmp_bytes(&layout, &pt_layout, &key);
    let host = Module::<HostBytesBackend>::new(module.n() as u64);
    Setup {
        layout,
        key,
        prepared_key,
        coeff_meta,
        bytes,
        host,
    }
}

fn polynomial<F: CKKSEncodingScalar>(basis: Basis) -> Polynomial<F> {
    Polynomial::new(
        basis,
        [0.125, -0.25, 0.0625, 0.125]
            .into_iter()
            .map(|v| F::from_f64(v).unwrap())
            .collect(),
    )
}

fn folded<F: CKKSEncodingScalar>(basis: Basis, parity: Parity) -> Polynomial<F> {
    let coeffs = match parity {
        Parity::Even => vec![0.125, 0.0, 0.0625, 0.0, 0.03125],
        _ => vec![0.0, 0.125, 0.0, 0.0625, 0.0, 0.03125],
    };
    Polynomial::new_with_parity(basis, coeffs.into_iter().map(|v| F::from_f64(v).unwrap()).collect(), parity)
}

fn real_polynomials<BE, F, Rg: Ring>(params: CKKSTestParams, module: &Module<BE>) -> Vec<Snapshot>
where
    BE: Backend<ZnxWord = i64> + CKKSPolynomialEvaluationImpl<Rg>,
    F: CKKSEncodingScalar,
    Module<BE>: CKKSAllOpsTmpBytes<BE> + GLWETensorKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
{
    let b = params.base2k;
    let Setup {
        layout,
        key: _,
        prepared_key,
        coeff_meta,
        bytes: setup_bytes,
        host,
    } = setup(params, module);
    let mut results = Vec::new();
    for basis in [Basis::Monomial, Basis::Chebyshev] {
        let encoded = polynomial::<F>(basis)
            .encode_bsgs_with(&host, b.into(), coeff_meta, SplitStrategy::MinDepth)
            .unwrap()
            .map_baby_steps_ref(|pt| upload(module, pt));
        let input = fixture_ciphertext(module, &layout, 127);
        let before = snapshot::<BE, _, Rg>(&input);
        let mut powers = PowerBasis::new(basis, fixture_ciphertext(module, &layout, 127));
        with_scratch::<BE, _>(setup_bytes, |scratch| {
            powers.populate(
                encoded.degree(),
                encoded.log_split(),
                encoded.parity(),
                module,
                &prepared_key,
                scratch,
            )
        })
        .unwrap();
        let mut prepared_out = fixture_ciphertext(module, &layout, 131);
        let x = powers.get_stored(1).unwrap();
        let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&prepared_out, x, &encoded, &prepared_key);
        with_scratch::<BE, _>(bytes, |scratch| {
            module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Rg>, _, _>(
                &mut prepared_out,
                &powers,
                &encoded,
                &prepared_key,
                scratch,
            )
        })
        .unwrap();
        let mut one_shot = fixture_ciphertext(module, &layout, 131);
        let bytes = module.ckks_eval_poly_tmp_bytes(&one_shot, &input, &encoded, &prepared_key);
        with_scratch::<BE, _>(bytes, |scratch| {
            module.ckks_eval_poly(&mut one_shot, &input, &encoded, &prepared_key, scratch)
        })
        .unwrap();
        assert_eq!(
            snapshot::<BE, _, Rg>(&prepared_out),
            snapshot::<BE, _, Rg>(&one_shot),
            "prepared and one-shot real evaluation differ"
        );
        results.push(snapshot::<BE, _, Rg>(&one_shot));
        // A prepared evaluation must consume the caller's stored power.
        let square = powers.take_power(2).unwrap();
        let replacement_layout = CKKSLayout {
            glwe_layout: square.glwe_layout(),
            meta: square.meta(),
        };
        powers
            .insert(2, fixture_ciphertext(module, &replacement_layout, 163))
            .unwrap();
        let mut replacement_out = fixture_ciphertext(module, &layout, 131);
        let x = powers.get_stored(1).unwrap();
        let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&replacement_out, x, &encoded, &prepared_key);
        with_scratch::<BE, _>(bytes, |scratch| {
            module.ckks_eval_poly_from_power_basis(&mut replacement_out, &powers, &encoded, &prepared_key, scratch)
        })
        .unwrap();
        let with_replacement = snapshot::<BE, _, Rg>(&replacement_out);
        assert_ne!(with_replacement, snapshot::<BE, _, Rg>(&one_shot));
        results.push(with_replacement);
        // Exercise x², x²·x, T₂, and T₂·x input folds through production dispatch.
        for parity in [Parity::Even, Parity::Odd] {
            let encoded = folded::<F>(basis, parity)
                .encode_bsgs_folded_with(&host, b.into(), coeff_meta, SplitStrategy::MinDepth)
                .unwrap()
                .map_baby_steps_ref(|pt| upload(module, pt));
            let mut out = fixture_ciphertext(module, &layout, 139);
            let bytes = module.ckks_eval_poly_tmp_bytes(&out, &input, &encoded, &prepared_key);
            with_scratch::<BE, _>(bytes, |scratch| {
                module.ckks_eval_poly(&mut out, &input, &encoded, &prepared_key, scratch)
            })
            .unwrap();
            results.push(snapshot::<BE, _, Rg>(&out));
        }
        assert_eq!(before, snapshot::<BE, _, Rg>(&input));
    }
    results
}

fn complex_polynomials_and_eval_mod<BE, F>(params: CKKSTestParams, module: &Module<BE>) -> Vec<Snapshot>
where
    BE: Backend<ZnxWord = i64> + CKKSImpl + CKKSEncodingImpl<F>,
    F: CKKSEncodingScalar,
    Module<BE>: CKKSAllOpsTmpBytes<BE>
        + CKKSEvalModOps<BE, Standard>
        + GLWETensorKeyPreparedFactory<BE, Standard>
        + GLWEFill<BE, Standard>,
{
    let b = params.base2k;
    let Setup {
        layout,
        key,
        prepared_key,
        coeff_meta,
        bytes: setup_bytes,
        host,
    } = setup(params, module);
    let mut results = Vec::new();
    let complex = |poly: Polynomial<F>| ComplexPolynomial::new(poly.basis, poly.coeffs.clone(), poly.coeffs);
    for basis in [Basis::Monomial, Basis::Chebyshev] {
        let complex_poly = complex(polynomial::<F>(basis))
            .encode_bsgs_with(&host, b.into(), coeff_meta, SplitStrategy::MinDepth)
            .unwrap()
            .map_baby_steps_ref(|pt| upload(module, pt));
        let input = fixture_ciphertext(module, &layout, 127);
        let before = snapshot::<BE, _, Standard>(&input);
        let mut powers = PowerBasis::new(basis, fixture_ciphertext(module, &layout, 127));
        with_scratch::<BE, _>(setup_bytes, |scratch| {
            powers.populate(
                complex_poly.degree(),
                complex_poly.log_split(),
                complex_poly.parity(),
                module,
                &prepared_key,
                scratch,
            )
        })
        .unwrap();
        let mut prepared_out = fixture_ciphertext(module, &layout, 137);
        let x = powers.get_stored(1).unwrap();
        let bytes = module.ckks_eval_poly_from_power_basis_tmp_bytes(&prepared_out, x, &complex_poly, &prepared_key);
        with_scratch::<BE, _>(bytes, |scratch| {
            module.ckks_eval_poly_from_power_basis::<_, _, CKKSCiphertextOwned<BE, Standard>, _, _>(
                &mut prepared_out,
                &powers,
                &complex_poly,
                &prepared_key,
                scratch,
            )
        })
        .unwrap();
        let mut one_shot = fixture_ciphertext(module, &layout, 137);
        let bytes = module.ckks_eval_poly_tmp_bytes(&one_shot, &input, &complex_poly, &prepared_key);
        with_scratch::<BE, _>(bytes, |scratch| {
            module.ckks_eval_poly(&mut one_shot, &input, &complex_poly, &prepared_key, scratch)
        })
        .unwrap();
        assert_eq!(
            snapshot::<BE, _, Standard>(&prepared_out),
            snapshot::<BE, _, Standard>(&one_shot),
            "prepared and one-shot complex evaluation differ"
        );
        results.push(snapshot::<BE, _, Standard>(&one_shot));
        for parity in [Parity::Even, Parity::Odd] {
            let complex_poly = complex(folded::<F>(basis, parity))
                .encode_bsgs_folded_with(&host, b.into(), coeff_meta, SplitStrategy::MinDepth)
                .unwrap()
                .map_baby_steps_ref(|pt| upload(module, pt));
            let mut out = fixture_ciphertext(module, &layout, 143);
            let bytes = module.ckks_eval_poly_tmp_bytes(&out, &input, &complex_poly, &prepared_key);
            with_scratch::<BE, _>(bytes, |scratch| {
                module.ckks_eval_poly(&mut out, &input, &complex_poly, &prepared_key, scratch)
            })
            .unwrap();
            results.push(snapshot::<BE, _, Standard>(&out));
        }
        assert_eq!(before, snapshot::<BE, _, Standard>(&input));
    }
    for kind in [
        EvalModType::SinCheby,
        EvalModType::CosCheby,
        EvalModType::CosHK,
        EvalModType::CompactCos,
        EvalModType::ExpCmplx,
    ] {
        for inverse in [None, Some(3)] {
            if matches!(kind, EvalModType::CompactCos | EvalModType::ExpCmplx) && inverse.is_some() {
                continue;
            }
            let fitted = EvalModPlan {
                eval_mod_type: kind,
                log_msg_ratio: 3,
                f_mod_degree: 7,
                f_mod_interval: 2,
                f_mod_log_interval_reduction: if kind == EvalModType::SinCheby { 0 } else { 1 },
                f_mod_inv_degree: inverse,
                scaling: None,
                split_strategy: SplitStrategy::MinDepth,
                coeffs_meta: coeff_meta,
                f_mod_log_delta: 10,
                packed: false,
            };
            let plan = match kind {
                EvalModType::CompactCos => compact_cosine_plan(fitted.f_mod_log_delta),
                _ => fitted,
            };
            let encoding =
                <Module<BE> as CKKSEncodingHostOps<BE, F, Standard>>::ckks_encoding_host_tmp_bytes(module, module.n() / 2);
            let compiled = with_scratch::<BE, _>(encoding, |scratch| {
                ckks_eval_mod_compile::<BE, F, Standard>(b.into(), plan, module, scratch)
            })
            .unwrap();
            let mut input = fixture_ciphertext(module, &layout, 149);
            let mut out = fixture_ciphertext(module, &layout, 151);
            let eval_bytes = module.ckks_eval_mod_tmp_bytes(&out, &input, &compiled, &key);
            with_scratch::<BE, _>(eval_bytes, |scratch| {
                module.ckks_eval_mod(&mut out, &mut input, &compiled, &prepared_key, scratch)
            })
            .unwrap();
            results.push(snapshot::<BE, _, Standard>(&out));
        }
    }
    results
}

/// Two programs on both layouts, also below the module degree. In the first, two distinct inputs share a prepared
/// square, beside a product of two values, a square and a product in place, a subtraction, a final copy and a doubling.
/// In the second, weighted sums of a square and both inputs, with and without their constant, one constant at half the
/// degree, a zero step, plaintext additions and products by constants added in place. Each runs into an aligned, a
/// narrower off-grid and a wider destination, from inputs of one scale, from inputs of unequal scales, one sparse, from
/// a complex input, from a flag-clear input and from a second input a limb wider, which a preparation reads; the second
/// takes no inputs of unequal scales on the replicated layout, which adds at one scale.
fn factored_polynomials<BE, Rg: Ring>(params: CKKSTestParams, module: &Module<BE>) -> Vec<Snapshot>
where
    BE: Backend<ZnxWord = i64> + CKKSPolynomialEvaluationImpl<Rg>,
    Module<BE>: GLWETensorKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg> + GLWEAdd<BE, Rg>,
{
    use crate::{
        api::CKKSFactoredPolynomialEvaluationOps,
        polynomial::{Factor, FactorStep, FactorUpdate, FactoredPolynomial},
    };
    let plan = FactoredPolynomial::new(
        2,
        vec![],
        vec![
            FactorStep::new(Factor::Square(0), []),
            FactorStep::new(Factor::PrepareRight(2), []),
            FactorStep::new(Factor::PreparedProduct(0, 3), []),
            FactorStep::new(Factor::PreparedProduct(1, 3), [FactorUpdate::Sub(4)]),
            FactorStep::new(Factor::Product(0, 1), []),
            FactorStep::new(Factor::Square(5), []),
            FactorStep::new(Factor::Product(7, 6), []),
            FactorStep::new(Factor::PrepareRight(1), []),
            FactorStep::new(Factor::PreparedProduct(8, 9), []),
            FactorStep::new(Factor::Value(10), [FactorUpdate::MulPow2(1)]),
        ],
    )
    .unwrap();
    let poly = plan.bind::<CKKSPlaintextOwned<BE, Rg>>(vec![]).unwrap();
    let weighted = FactoredPolynomial::new(
        2,
        vec![3, 1],
        vec![
            FactorStep::new(Factor::Square(0), []),
            FactorStep::new(
                Factor::WeightedSum {
                    table: 0,
                    values: vec![2, 1, 0],
                    coefficients: vec![0, 1, 2],
                    constant: None,
                },
                [FactorUpdate::AddPlaintext((1, 0))],
            ),
            FactorStep::new(
                Factor::Zero(1),
                [FactorUpdate::MulAddPlaintext(3, (0, 1)), FactorUpdate::Add(2)],
            ),
            FactorStep::new(
                Factor::WeightedSum {
                    table: 0,
                    values: vec![4, 3],
                    coefficients: vec![2, 0],
                    constant: Some(1),
                },
                [],
            ),
        ],
    )
    .unwrap();
    let mut outputs = Vec::new();
    for n in [module.n(), module.n() / 2] {
        // A shaped product relinearizes its shaping depth above the inputs' `k`, which two more digits cover.
        let ranks = CKKSTestParams { n, ..params }.tsk_layout().gglwe_layout();
        let key = key_layout(
            n,
            params.base2k,
            14 * params.base2k + 1,
            1,
            ranks.rank_in.as_usize(),
            ranks.rank_out.as_usize(),
        );
        let tsk = prepared_tensor_key(module, &key, 113);
        for slots in [
            SlotLayout::Full,
            SlotLayout::Replicated(crate::ReplicatedLayout::new(0, 1, &[1, -1, 0, 1]).unwrap()),
        ] {
            // The constants at the coefficient scale, the last at half the degree.
            let coeff_meta = CoeffsMeta::from_delta_budget(10, 10);
            let constant = |n: usize, seed: u8| {
                let layout = CKKSLayout {
                    glwe_layout: GLWELayout {
                        n: n.into(),
                        base2k: params.base2k.into(),
                        k: coeff_meta.k,
                        rank: 0usize.into(),
                    },
                    meta: GLWEPlaintextMeta {
                        slot_layout: slots,
                        ..coeff_meta.meta
                    },
                };
                fixture_plaintext::<BE, Rg>(module, &layout, seed)
            };
            let tables = [
                vec![constant(n, 41), constant(n, 43), constant(n / 2, 47)],
                vec![constant(n, 53)],
            ];
            let weighted = weighted.bind(tables.iter().map(Vec::as_slice).collect()).unwrap();
            let input_k = 12 * params.base2k + 1;
            let layout = |k: usize, log_delta: usize, log_sparsity: usize, kind: SlotsKind| CKKSLayout {
                glwe_layout: GLWELayout {
                    n: n.into(),
                    rank: params.rank.into(),
                    base2k: params.base2k.into(),
                    k: k.into(),
                },
                meta: GLWEPlaintextMeta {
                    scale: Scale::Log(log_delta),
                    slots: kind,
                    slot_layout: slots,
                    log_sparsity,
                },
            };
            for (b_k, b_log_delta, a_log_sparsity, b_kind, a_lazy) in [
                (input_k, 10, 0, SlotsKind::Real, false),
                (input_k, 12, 1, SlotsKind::Real, false),
                (input_k, 10, 0, SlotsKind::Complex, false),
                (input_k, 10, 0, SlotsKind::Real, true),
                (input_k + params.base2k, 10, 0, SlotsKind::Real, false),
            ] {
                let a = fixture_operand(module, &layout(input_k, 10, a_log_sparsity, SlotsKind::Real), 33, a_lazy);
                let b = fixture_ciphertext(module, &layout(b_k, b_log_delta, 0, b_kind), 97);
                let inputs = [&a, &b];
                // A replicated layout adds at one scale: its weighted sums take inputs of one scale.
                let sums = slots == SlotLayout::Full || b_log_delta == 10;
                for poly in [Some(&poly), sums.then_some(&weighted)].into_iter().flatten() {
                    for out_k in [input_k, input_k - params.base2k - 3, input_k + 2 * params.base2k] {
                        let mut out = fixture_ciphertext(module, &layout(out_k, 10, 0, SlotsKind::Real), 129);
                        let bytes = module.ckks_eval_poly_factored_tmp_bytes(&out, &inputs, poly, &key);
                        with_scratch::<BE, _>(bytes, |s| module.ckks_eval_poly_factored(&mut out, &inputs, poly, &tsk, s))
                            .unwrap();
                        outputs.push(snapshot::<BE, _, Rg>(&out));
                    }
                }
            }
        }
    }
    outputs
}

/// Checks real prepared-basis and one-shot evaluation and folded inputs.
pub fn test_real_polynomial_parity<BR, BT, F, Rg: Ring>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSPolynomialEvaluationImpl<Rg>,
    BT: Backend<ZnxWord = i64> + CKKSPolynomialEvaluationImpl<Rg>,
    F: CKKSEncodingScalar,
    Module<BR>: CKKSAllOpsTmpBytes<BR> + GLWETensorKeyPreparedFactory<BR, Rg> + GLWEFill<BR, Rg>,
    Module<BT>: CKKSAllOpsTmpBytes<BT> + GLWETensorKeyPreparedFactory<BT, Rg> + GLWEFill<BT, Rg>,
{
    assert_eq!(module_ref.n(), module_test.n());
    let want = real_polynomials::<BR, F, Rg>(params, module_ref);
    assert_untagged("real polynomial", &want);
    assert_eq!(
        want,
        real_polynomials::<BT, F, Rg>(params, module_test),
        "real polynomial parity differs"
    );
}

/// Checks the public factored evaluator on programs of products and of weighted sums by constants.
pub fn test_eval_poly_factored_parity<BR, BT, F, Rg: Ring>(
    params: CKKSTestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: Backend<ZnxWord = i64> + CKKSPolynomialEvaluationImpl<Rg>,
    BT: Backend<ZnxWord = i64> + CKKSPolynomialEvaluationImpl<Rg>,
    Module<BR>: GLWETensorKeyPreparedFactory<BR, Rg> + GLWEFill<BR, Rg> + GLWEAdd<BR, Rg>,
    Module<BT>: GLWETensorKeyPreparedFactory<BT, Rg> + GLWEFill<BT, Rg> + GLWEAdd<BT, Rg>,
{
    let _scalar = std::marker::PhantomData::<F>;
    assert_eq!(module_ref.n(), module_test.n());
    let want = factored_polynomials::<BR, Rg>(params, module_ref);
    assert_untagged("factored polynomial", &want);
    assert_eq!(
        want,
        factored_polynomials::<BT, Rg>(params, module_test),
        "factored polynomial parity differs"
    );
}

/// Checks complex prepared-basis and one-shot evaluation, folded inputs, and
/// every EvalMod family with its selected scratch query and unchanged input.
pub fn test_polynomial_eval_mod_parity<BR, BT, F>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSImpl + CKKSEncodingImpl<F>,
    BT: Backend<ZnxWord = i64> + CKKSImpl + CKKSEncodingImpl<F>,
    F: CKKSEncodingScalar,
    Module<BR>: CKKSAllOpsTmpBytes<BR>
        + CKKSEvalModOps<BR, Standard>
        + GLWETensorKeyPreparedFactory<BR, Standard>
        + GLWEFill<BR, Standard>,
    Module<BT>: CKKSAllOpsTmpBytes<BT>
        + CKKSEvalModOps<BT, Standard>
        + GLWETensorKeyPreparedFactory<BT, Standard>
        + GLWEFill<BT, Standard>,
{
    assert_eq!(module_ref.n(), module_test.n());
    let want = complex_polynomials_and_eval_mod::<BR, F>(params, module_ref);
    assert_untagged("complex polynomial or EvalMod", &want);
    assert_eq!(
        want,
        complex_polynomials_and_eval_mod::<BT, F>(params, module_test),
        "complex polynomial or EvalMod parity differs"
    );
}
