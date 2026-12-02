//! Linear transformation (BSGS) test.
//!
//! Minimal correctness check: `dec(lt(enc(a), B)) ≈ B·a`, where `a` is the
//! encrypted complex slot vector and `B` is a complex matrix supplied as a raw
//! diagonal map. The transform applies the matrix on the *left*
//! (`(B·a)[j] = Σ_k B[j][k]·a[k]`); the expected value is computed by the
//! scheme-agnostic plaintext evaluator [`ComplexDiagonals`] / [`Evaluate`],
//! which the homomorphic engine must match up to CKKS precision.

use crate::api::CKKSEncodingOps;
use poulpy_core::layouts::PlainRing;
use poulpy_core::test_suite::keys::TransformKeys;
use std::collections::{HashMap, HashSet};

use poulpy_core::{
    GLWELinearTransformationBabyStepsBytesOf,
    layouts::{
        BackendGLWESecret, Diagonals, Evaluate, GGLWEInfos, GLWEInfos, GLWELayout, GLWEPlaintextInfos, GLWEToBackendRef,
        GetAutomorphismKey, GetTensorKey, LWEInfos, LinearTransformationDiagonal, LinearTransformationGiantStep,
        LinearTransformationPlan, LinearTransformationStrategy, Rank, SetGLWEPlaintextInfos, TorusPrecision, galois_at,
        galois_is_identity, galois_of_rotation, k_digit_of,
        prepared::{
            GLWEAutomorphismKeyPrepared, GLWEAutomorphismKeyPreparedBackendRef, GLWEAutomorphismKeyPreparedToBackendRef,
            GLWESecretPrepared, GLWETensorKeyPreparedBackendRef,
        },
    },
};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf, ReimFFT, ReimIFFT, ReimNew, ScratchAvailable, ScratchOwnedBorrow},
    layouts::{
        Backend, CyclotomicOrder, DataView, DataViewMut, HostBytesBackend, Module, PrepareHint, Ring, ScratchArena, Standard,
        ZnxView,
    },
};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSInfos, CoeffsMeta, GLWEPlaintextMeta, Scale, SetCKKSInfos, SlotsKind,
    api::{
        CKKSCopyOps, CKKSLinearTransformationOps, LinearTransformation, LinearTransformationBabySteps,
        LinearTransformationPrepared,
    },
    layouts::{CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSPlaintextOwned, ComplexDiagonals},
    test_suite::reference_encoder::ReferenceEncoder,
    test_suite::{
        CKKSTestParams,
        dot_product::TensorKeyAt,
        helpers::{
            QueryLog, TestContextBackend, TestContextModule, TestContextSharedModule, TestScalar, alloc_ct, alloc_scratch,
            assert_ckks_error, assert_ckks_internal, assert_decrypt_precision, assert_invalid_operand, assert_mul_ct_output_meta,
            ckks_encrypt, dirty_ct, download_pt, gen_atk, gen_sk_with_raw, gen_tsk, pt_eval_tmp_bytes, pt_self_into_tmp_bytes,
            test_vector_1, test_vector_2, want_add,
        },
        parity::helpers::{snapshot, with_scratch},
    },
};

/// One complex diagonal of the test matrix at index `i`.
fn diagonal<F: TestScalar>(i: usize, m: usize) -> (Vec<F>, Vec<F>) {
    let re: Vec<F> = (0..m)
        .map(|j| F::from_f64(0.25 * (i as f64 + 1.0) / (1.0 + (j % 8) as f64)).unwrap())
        .collect();
    let im: Vec<F> = (0..m)
        .map(|j| F::from_f64(0.125 * (i as f64 + 1.0) / (1.0 + ((j + 3) % 8) as f64)).unwrap())
        .collect();
    (re, im)
}

/// Builds the complex matrix `B` as a raw diagonal map over the given non-zero
/// diagonal indices (no pre-rotation, that is the encoder's job). Diagonal `i`
/// carries the values of test diagonal `i + shift`, so matrices with one set of
/// indices, hence one BSGS schedule, can differ.
fn complex_diagonals<F: TestScalar>(diag_indices: &[usize], m: usize, shift: usize) -> ComplexDiagonals<F> {
    let mut re = Diagonals::<F>::new(m);
    let mut im = Diagonals::<F>::new(m);
    for &i in diag_indices {
        let (dr, di) = diagonal::<F>(i + shift, m);
        re.set(galois_of_rotation(i as i64), dr);
        im.set(galois_of_rotation(i as i64), di);
    }
    ComplexDiagonals::new(re, im)
}

/// Encodes the diagonal map `b` into a `LinearTransformation<CKKSPlaintext>`
/// under the BSGS schedule for `n1`, via the production helper. `transpose`
/// picks the matrix-vector orientation: `false` → `B·a`, `true` → `a·B`.
fn encode_lt<BE, F, Rg: Ring>(
    module: &Module<BE>,
    params: &CKKSTestParams,
    b: &ComplexDiagonals<F>,
    n1: usize,
    transpose: bool,
    scratch: &mut ScratchArena<'_, BE>,
) -> LinearTransformation<CKKSPlaintextOwned<BE, Rg>>
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg>,
    F: TestScalar,
{
    encode_lt_at(module, params, params.prec().into(), b, n1, transpose, scratch)
}

/// [`encode_lt`] at `coeffs_meta`.
fn encode_lt_at<BE, F, Rg: Ring>(
    module: &Module<BE>,
    params: &CKKSTestParams,
    coeffs_meta: CoeffsMeta,
    b: &ComplexDiagonals<F>,
    n1: usize,
    transpose: bool,
    scratch: &mut ScratchArena<'_, BE>,
) -> LinearTransformation<CKKSPlaintextOwned<BE, Rg>>
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg>,
    F: TestScalar,
{
    crate::encoding::ckks_linear_transformation_encode_from_diagonals(
        module,
        params.base2k.into(),
        coeffs_meta,
        b,
        LinearTransformationStrategy::Bsgs { giant_step: n1 },
        transpose,
        scratch,
    )
    .unwrap()
}

/// The diagonals of `lt` share the fewest limbs that hold their coefficients: one, or a top limb some coefficient fills.
fn assert_fewest_limbs<BE: TestContextBackend, Rg: Ring>(lt: &LinearTransformation<CKKSPlaintextOwned<BE, Rg>>) {
    let diagonals = || lt.giant_steps.iter().flat_map(|gs| &gs.diagonals).map(|d| &d.plaintext);
    let limbs = diagonals().next().expect("a transform has a diagonal").max_size();
    assert!(diagonals().all(|pt| pt.max_size() == limbs), "the diagonals differ in limbs");
    let fills_top = |pt: &CKKSPlaintextOwned<BE, Rg>| download_pt::<BE, Rg>(pt).data().at(0, 0).iter().any(|&digit| digit != 0);
    assert!(limbs == 1 || diagonals().any(fills_top), "no diagonal fills the top limb");
}

/// Materializes the prepared (resident-RHS) form of a linear transformation of plaintext or ciphertext diagonals, so
/// the same unified evaluator can be exercised on both the resident (`P = PreparedDiagonal`) and streamed
/// (`P = CKKSPlaintext`) paths.
fn prepare_lt<BE, P, Rg: Ring>(module: &Module<BE>, lt: &LinearTransformation<P>) -> LinearTransformationPrepared<BE, Rg>
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSLinearTransformationOps<BE, Rg> + CnvPVecAlloc<BE>,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
{
    let first = lt.first_diagonal_plaintext().expect("linear transformation has no diagonals");
    let mut prepared = LinearTransformationPrepared::<BE, Rg>::alloc_prepared_from_index(module, &lt.index(), first);
    with_scratch::<BE, _>(module.ckks_linear_transformation_rhs_prepare_tmp_bytes(first), |s| {
        module.ckks_linear_transformation_rhs_prepare(&mut prepared, lt, s)
    })
    .unwrap();
    prepared
}

/// `dec(lt(enc(a), B)) ≈ B·a` for a complex matrix `B` in BSGS form.
pub fn test_linear_transformation<BE, F, E>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (a_re, a_im) = test_vector_1::<F>(m);
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    // Exercise multi-limb automorphism products and multiple non-identity
    // giant rotations, so the shortened shared accumulator is covered.
    let key_params = CKKSTestParams {
        dsize: params.dsize.max(4),
        ..params
    };
    let mut scratch = alloc_scratch(&key_params, module);

    // Complex matrix B (six diagonals), decomposed with n1 = 2 baby steps.
    // Encode both orientations through the `transpose` flag and check each one.
    let n1 = 2;
    let strategy = LinearTransformationStrategy::Bsgs { giant_step: n1 };
    let b = complex_diagonals::<F>(&[0, 1, 2, 3, 4, 5], m, 0);
    let lt_left = encode_lt(module, &params, &b, n1, false, &mut scratch.borrow());
    let lt_right = encode_lt(module, &params, &b, n1, true, &mut scratch.borrow());

    // Automorphism keys are indexed by Galois element throughout the engine.
    let order = module.cyclotomic_order::<Standard>();
    let mut atks = HashMap::new();
    for p in lt_left
        .galois_elements(order)
        .into_iter()
        .chain(lt_right.galois_elements(order))
    {
        atks.entry(p)
            .or_insert_with(|| gen_atk(&key_params, module, p, &sk_raw, &mut scratch.borrow()));
    }

    let ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &a_re,
        &a_im,
        &mut scratch.borrow(),
    );

    let self_into_bytes = |plan: &LinearTransformationPlan, streamed: bool| {
        pt_self_into_tmp_bytes(module, streamed, &ct, plan, &key_params.atk_layout())
    };

    // transpose = false: dec(lt(enc(a), B)) ≈ B·a. Resident path (prepared RHS).
    let prepared_left = prepare_lt(module, &lt_left);
    let mut ct_left = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(self_into_bytes(&lt_left.index(), false), |s| {
        module.ckks_linear_transformation_eval_self_into(&mut ct_left, &ct, &prepared_left, &atks, s)
    })
    .unwrap();
    let (want_left_re, want_left_im) = b.evaluate((a_re.as_slice(), a_im.as_slice()), strategy, &PlainRing);
    assert_decrypt_precision(
        "linear_transformation_B_times_a",
        &params,
        module,
        &encoder,
        &ct_left,
        &sk,
        &want_left_re,
        &want_left_im,
        &mut scratch.borrow(),
    );

    // The matrix scaled to entries whose coefficients fit one limb: where the radix is below the scale, diagonals
    // of fewer bits than their scale.
    let log_delta = params.prec().log_delta();
    let shrink = F::from_f64(2f64.powi(-((log_delta + 4).saturating_sub(params.base2k) as i32))).unwrap();
    let mut b_small = ComplexDiagonals::new(Diagonals::<F>::new(m), Diagonals::<F>::new(m));
    for galois in b.galois() {
        let small = |part: &Diagonals<F>| part.get(galois).map(|values| values.iter().map(|&v| v * shrink).collect());
        if let Some(values) = small(&b.re) {
            b_small.re.set(galois, values);
        }
        if let Some(values) = small(&b.im) {
            b_small.im.set(galois, values);
        }
    }
    let fewest = CoeffsMeta::from(params.prec()).with_fewest_limbs();
    let lt_small = encode_lt_at(module, &params, fewest, &b_small, n1, false, &mut scratch.borrow());
    assert_fewest_limbs::<BE, Standard>(&lt_small);
    let small = lt_small.first_diagonal_plaintext().unwrap();
    assert_eq!(small.max_size(), 1);
    assert_eq!(
        crate::encoding::ckks_linear_transformation_fewest_k(
            module,
            params.base2k.into(),
            log_delta,
            &b_small,
            strategy,
            &mut scratch.borrow()
        )
        .unwrap(),
        small.max_k()
    );
    let eval = |lt: &LinearTransformation<CKKSPlaintextOwned<BE, Standard>>| {
        let prepared = prepare_lt(module, lt);
        let mut res = alloc_ct(&params, module, params.k);
        with_scratch::<BE, _>(self_into_bytes(&lt.index(), false), |s| {
            module.ckks_linear_transformation_eval_self_into(&mut res, &ct, &prepared, &atks, s)
        })
        .unwrap();
        res
    };
    let ct_small = eval(&lt_small);
    // The same diagonals at the limbs of their `k` give the same ciphertext.
    let lt_wide = encode_lt(module, &params, &b_small, n1, false, &mut scratch.borrow());
    assert_eq!(
        lt_wide.first_diagonal_plaintext().unwrap().max_size(),
        params.prec().k().as_usize().div_ceil(params.base2k)
    );
    assert_eq!(
        snapshot::<BE, _, Standard>(&ct_small),
        snapshot::<BE, _, Standard>(&eval(&lt_wide))
    );
    // So does the matrix itself, at the fewest limbs that hold it.
    let lt_fewest = encode_lt_at(module, &params, fewest, &b, n1, false, &mut scratch.borrow());
    assert_fewest_limbs::<BE, Standard>(&lt_fewest);
    assert_eq!(
        snapshot::<BE, _, Standard>(&eval(&lt_fewest)),
        snapshot::<BE, _, Standard>(&ct_left)
    );
    let (want_small_re, want_small_im) = b_small.evaluate((a_re.as_slice(), a_im.as_slice()), strategy, &PlainRing);
    assert_decrypt_precision(
        "linear_transformation_small_B_times_a",
        &params,
        module,
        &encoder,
        &ct_small,
        &sk,
        &want_small_re,
        &want_small_im,
        &mut scratch.borrow(),
    );

    // Streamed (plaintext-RHS) path must match the resident path against the
    // same reference — same unified evaluator, different `P`.
    let mut ct_left_streamed = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(self_into_bytes(&lt_left.index(), true), |s| {
        module.ckks_linear_transformation_eval_self_into(&mut ct_left_streamed, &ct, &lt_left, &atks, s)
    })
    .unwrap();
    assert_decrypt_precision(
        "linear_transformation_B_times_a_streamed",
        &params,
        module,
        &encoder,
        &ct_left_streamed,
        &sk,
        &want_left_re,
        &want_left_im,
        &mut scratch.borrow(),
    );

    // transpose = true: dec(lt(enc(a), Bᵀ)) ≈ Bᵀ·a = a·B. Resident path.
    let prepared_right = prepare_lt(module, &lt_right);
    let mut ct_right = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(self_into_bytes(&lt_right.index(), false), |s| {
        module.ckks_linear_transformation_eval_self_into(&mut ct_right, &ct, &prepared_right, &atks, s)
    })
    .unwrap();
    let mut b_t = b.clone();
    b_t.transpose();
    let (want_right_re, want_right_im) = b_t.evaluate((a_re.as_slice(), a_im.as_slice()), strategy, &PlainRing);
    assert_decrypt_precision(
        "linear_transformation_a_times_B",
        &params,
        module,
        &encoder,
        &ct_right,
        &sk,
        &want_right_re,
        &want_right_im,
        &mut scratch.borrow(),
    );
}

/// The summed transform with shared giant steps, `Σ_t M_t·a_t`, on its exact
/// poisoned budget.
///
/// One term is the single transform bit for bit. Distinct terms decrypt to the
/// sum of the single transforms and carry the single transform's metadata, and their streamed diagonals give the same
/// bits on the streamed query's budget. A mismatched term is rejected, for its own reason, before `dst` is written.
pub fn test_linear_transformation_sum<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE>
        + CKKSEncodingOps<BE, F, Standard>
        + CKKSLinearTransformationOps<BE, Standard>
        + poulpy_core::api::GLWELinearTransformationOps<BE, Standard>
        + CnvPVecAlloc<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);

    // Three matrices on the same diagonals, hence one schedule, with distinct values.
    let n1 = 2;
    let strategy = LinearTransformationStrategy::Bsgs { giant_step: n1 };
    let bs: Vec<ComplexDiagonals<F>> = (0..3).map(|t| complex_diagonals(&[0, 1, 2, 3, 4, 5], m, t)).collect();
    let lts: Vec<_> = bs
        .iter()
        .map(|b| encode_lt(module, &params, b, n1, false, &mut scratch.borrow()))
        .collect();
    let prepared: Vec<_> = lts.iter().map(|lt| prepare_lt(module, lt)).collect();
    let keys: HashMap<i64, _> = lts[0]
        .galois_elements(module.cyclotomic_order::<Standard>())
        .into_iter()
        .map(|p| (p, gen_atk(&params, module, p, &sk_raw, &mut scratch.borrow())))
        .collect();

    let inputs = [test_vector_1::<F>(m), test_vector_2::<F>(m)];
    let cts: Vec<_> = inputs
        .iter()
        .map(|(re, im)| {
            ckks_encrypt(
                &params,
                module,
                host_module,
                &encoder,
                &sk,
                params.k,
                re,
                im,
                &mut scratch.borrow(),
            )
        })
        .collect();
    let babies: Vec<_> = cts
        .iter()
        .map(|ct| {
            let mut babies = LinearTransformationBabySteps::alloc(module, prepared[0].baby_galois(), ct);
            with_scratch::<BE, _>(
                module.ckks_linear_transformation_baby_steps_prepare_tmp_bytes(ct, &prepared[0].index(), &params.atk_layout()),
                |s| module.ckks_linear_transformation_baby_steps_prepare(&mut babies, ct, &keys, s),
            )
            .unwrap();
            babies
        })
        .collect();
    let sum_bytes = module.ckks_linear_transformation_eval_sum_tmp_bytes(
        &cts[0],
        &crate::api::ckks_plaintext_diagonal_layout(&cts[0]),
        &prepared[0].index(),
        &params.atk_layout(),
        &params.atk_layout(),
    );

    // One term: the single transform, bit for bit.
    let mut single = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(
        pt_eval_tmp_bytes(module, &cts[0], &prepared[0].index(), &params.atk_layout()),
        |s| module.ckks_linear_transformation_eval_into(&mut single, &cts[0], &babies[0], &prepared[0], &keys, s),
    )
    .unwrap();
    let single = snapshot::<BE, _, Standard>(&single);
    let mut one = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(sum_bytes, |scratch| {
        module.ckks_linear_transformation_eval_sum_into(&mut one, &[&cts[0]], &[&babies[0]], &[&prepared[0]], &keys, scratch)
    })
    .unwrap();
    assert_eq!(
        snapshot::<BE, _, Standard>(&one),
        single,
        "a one-term sum is not the single transform"
    );

    // Distinct terms, as (source, matrix): the sum of the single transforms.
    let terms = [(0, 0), (1, 1), (0, 2)];
    let term_srcs: Vec<_> = terms.iter().map(|&(s, _)| &cts[s]).collect();
    let term_babies: Vec<_> = terms.iter().map(|&(s, _)| &babies[s]).collect();
    let term_lts: Vec<_> = terms.iter().map(|&(_, l)| &prepared[l]).collect();
    let mut sum = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(sum_bytes, |scratch| {
        module.ckks_linear_transformation_eval_sum_into(&mut sum, &term_srcs, &term_babies, &term_lts, &keys, scratch)
    })
    .unwrap();
    let have = snapshot::<BE, _, Standard>(&sum);
    assert_eq!(
        (&have.layout, have.canonical, &have.noise),
        (&single.layout, single.canonical, &single.noise),
        "the sum's metadata is not the single transform's"
    );
    let (want_re, want_im) = terms
        .iter()
        .map(|&(s, l)| bs[l].evaluate((inputs[s].0.as_slice(), inputs[s].1.as_slice()), strategy, &PlainRing))
        .reduce(|(re, im), (re_t, im_t)| want_add(&re, &im, &re_t, &im_t))
        .unwrap();
    assert_decrypt_precision(
        "linear_transformation_sum",
        &params,
        module,
        &encoder,
        &sum,
        &sk,
        &want_re,
        &want_im,
        &mut scratch.borrow(),
    );

    // The same terms streamed, plaintext diagonals: the resident sum, bit for bit.
    let streamed_lts: Vec<_> = terms.iter().map(|&(_, l)| &lts[l]).collect();
    let mut streamed = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(
        module.ckks_linear_transformation_eval_sum_streamed_tmp_bytes(
            &cts[0],
            &crate::api::ckks_plaintext_diagonal_layout(&cts[0]),
            &prepared[0].index(),
            &params.atk_layout(),
            &params.atk_layout(),
        ),
        |scratch| {
            module.ckks_linear_transformation_eval_sum_into(
                &mut streamed,
                &term_srcs,
                &term_babies,
                &streamed_lts,
                &keys,
                scratch,
            )
        },
    )
    .unwrap();
    assert_eq!(
        snapshot::<BE, _, Standard>(&streamed),
        have,
        "the streamed sum is not the resident one"
    );
    // Streamed terms of two diagonal scales reach core's own sum check, which reads the scale each plaintext records.
    let mut shifted = encode_lt(module, &params, &bs[1], n1, false, &mut scratch.borrow());
    for diagonal in shifted.giant_steps.iter_mut().flat_map(|gs| gs.diagonals.iter_mut()) {
        let mut meta = diagonal.plaintext.meta();
        let Scale::Log(scale) = meta.scale;
        meta.scale = Scale::Log(scale + 1);
        diagonal.plaintext.set_meta(meta);
    }
    let mut core_sum = alloc_ct(&params, module, params.k);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        poulpy_core::api::GLWELinearTransformationOps::glwe_linear_transformation_eval_sum_into(
            module,
            0,
            &mut core_sum,
            &term_babies[..2],
            &[&lts[terms[0].1], &shifted],
            &keys,
            &mut scratch.borrow(),
        )
    }))
    .unwrap_err();
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str));
    assert_eq!(
        message,
        Some("summed linear transformation 1 does not share the first one's diagonal layout, width and scale"),
        "streamed terms of two scales"
    );

    // A mismatched term: rejected as `InvalidOperand` for `reason`, with `sum` untouched.
    let mut reject = |srcs: &[&CKKSCiphertextOwned<BE, Standard>],
                      cache: &[&LinearTransformationBabySteps<BE>],
                      lts: &[&LinearTransformationPrepared<BE, Standard>],
                      reason: &str| {
        let before = snapshot::<BE, _, Standard>(&sum);
        let err = with_scratch::<BE, _>(0, |scratch| {
            module.ckks_linear_transformation_eval_sum_into(&mut sum, srcs, cache, lts, &keys, scratch)
        })
        .unwrap_err();
        assert_invalid_operand(reason, &err, "ckks_linear_transformation_eval_sum_into", reason);
        assert_eq!(
            snapshot::<BE, _, Standard>(&sum),
            before,
            "a rejected sum wrote dst ({reason})"
        );
    };
    let two = [&cts[0], &cts[1]];
    reject(&[], &[], &[], "has no terms");
    reject(&two, &[&babies[0]], &[&prepared[0], &prepared[1]], "differ in length");
    let empty: LinearTransformationPrepared<BE, Standard> = LinearTransformation {
        baby_galois: vec![galois_of_rotation(0)],
        giant_steps: Vec::new(),
        rotations: Default::default(),
    };
    reject(&[&cts[0]], &[&babies[0]], &[&empty], "has no diagonals");
    let other_schedule = prepare_lt(
        module,
        &encode_lt(module, &params, &bs[1], 2 * n1, false, &mut scratch.borrow()),
    );
    reject(
        &two,
        &[&babies[0], &babies[1]],
        &[&prepared[0], &other_schedule],
        "giant schedule",
    );
    let mut bad = prepare_lt(module, &lts[1]);
    let meta = bad.plaintext_meta();
    let Scale::Log(scale) = meta.scale;
    let shifted = GLWEPlaintextMeta {
        scale: Scale::Log(scale + 1),
        ..meta
    };
    bad.set_plaintext_meta(shifted);
    reject(
        &two,
        &[&babies[0], &babies[1]],
        &[&prepared[0], &bad],
        "diagonal layout, width, scale and slot kind",
    );
    // Only a later diagonal differs, which core's first-diagonal check misses.
    bad.set_plaintext_meta(meta);
    bad.giant_steps.last_mut().unwrap().diagonals[0]
        .plaintext
        .set_plaintext_meta(shifted);
    reject(&two, &[&babies[0], &babies[1]], &[&prepared[0], &bad], "not uniform");
    let narrow = alloc_ct(&params, module, params.k - params.base2k);
    reject(
        &[&cts[0], &narrow],
        &[&babies[0], &babies[1]],
        &[&prepared[0], &prepared[1]],
        "source layout and scale",
    );
    // Core reads the sources through their caches: one built from a narrower source is rejected here, not there.
    let narrow_babies = LinearTransformationBabySteps::alloc(module, prepared[1].baby_galois(), &narrow);
    reject(
        &two,
        &[&babies[0], &narrow_babies],
        &[&prepared[0], &prepared[1]],
        "baby-step cache layout",
    );
    // An empty cache holds no limb to read a layout from.
    let empty_babies = LinearTransformationBabySteps::alloc(module, &[], &cts[1]);
    reject(
        &two,
        &[&babies[0], &empty_babies],
        &[&prepared[0], &prepared[1]],
        "missing prepared baby step of Galois element",
    );
    let no_babies = LinearTransformationBabySteps::alloc(module, &[galois_of_rotation(0)], &cts[1]);
    reject(
        &two,
        &[&babies[0], &no_babies],
        &[&prepared[0], &prepared[1]],
        "missing prepared baby step of Galois element",
    );

    // The single transform refuses the same transform without diagonals and cache without baby steps.
    let mut dst = dirty_ct(module, &cts[1], params.k);
    for (label, cache, lt, reason) in [
        ("no diagonals", &babies[1], &empty, "linear transformation has no diagonals"),
        (
            "missing baby step",
            &no_babies,
            &prepared[1],
            "missing prepared baby step of Galois element",
        ),
    ] {
        let before = snapshot::<BE, _, Standard>(&dst);
        let err = with_scratch::<BE, _>(0, |s| {
            module.ckks_linear_transformation_eval_into(&mut dst, &cts[1], cache, lt, &keys, s)
        })
        .unwrap_err();
        assert_invalid_operand(label, &err, "ckks_linear_transformation_eval_into", reason);
        assert_eq!(
            snapshot::<BE, _, Standard>(&dst),
            before,
            "{label}: a refused transform wrote dst"
        );
    }
}

/// Prepares `lt` into `res` on an empty arena, which must be refused as `InvalidOperand` for `reason` before any write,
/// `res` staying equal to `want`.
fn assert_prepare_refused<BE, P, Rg: Ring>(
    module: &Module<BE>,
    res: &mut LinearTransformationPrepared<BE, Rg>,
    want: &LinearTransformationPrepared<BE, Rg>,
    lt: &LinearTransformation<P>,
    reason: &str,
) where
    BE: TestContextBackend,
    Module<BE>: CKKSLinearTransformationOps<BE, Rg>,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
{
    let err = with_scratch::<BE, _>(0, |scratch| module.ckks_linear_transformation_rhs_prepare(res, lt, scratch)).unwrap_err();
    assert!(
        matches!(
            err.composition(),
            Some(CKKSCompositionError::InvalidOperand {
                op: "ckks_linear_transformation_rhs_prepare",
                ..
            })
        ),
        "{reason}: {err:?}"
    );
    assert!(err.to_string().contains(reason), "expected {reason:?}, got: {err}");
    assert_prepared_unchanged(res, want, reason);
}

/// Asserts that a refused preparation left `res` equal to `want`.
fn assert_prepared_unchanged<BE, Rg: Ring>(
    res: &LinearTransformationPrepared<BE, Rg>,
    want: &LinearTransformationPrepared<BE, Rg>,
    reason: &str,
) where
    BE: TestContextBackend,
{
    let diagonals = |lt: &LinearTransformationPrepared<BE, Rg>| {
        lt.giant_steps
            .iter()
            .flat_map(|gs| gs.diagonals.iter().map(move |d| (gs.galois, d.baby_galois)))
            .collect::<Vec<_>>()
    };
    let stashes = |lt: &LinearTransformationPrepared<BE, Rg>| {
        lt.giant_steps
            .iter()
            .flat_map(|gs| &gs.diagonals)
            .map(|d| d.plaintext.plaintext_meta())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (diagonals(res), stashes(res)),
        (diagonals(want), stashes(want)),
        "{reason}: a rejected preparation wrote the destination"
    );
    assert!(
        res.giant_steps
            .iter()
            .flat_map(|gs| &gs.diagonals)
            .zip(want.giant_steps.iter().flat_map(|gs| &gs.diagonals))
            .all(|(have, want)| have.plaintext.cnv() == want.plaintext.cnv()),
        "{reason}: a rejected preparation wrote the destination"
    );
}

/// A transform whose diagonals do not share one scale or slot kind is refused by its preparation as `InvalidOperand`,
/// before any write and any scratch, with the destination unchanged.
pub fn test_linear_transformation_rhs_prepare_rejects_mixed_diagonals<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
{
    let m = params.n / 2;
    let mut scratch = alloc_scratch(&params, module);
    let indices = [0, 1, 2, 3, 4, 5];
    let lt = encode_lt(
        module,
        &params,
        &complex_diagonals::<F>(&indices, m, 0),
        2,
        false,
        &mut scratch.borrow(),
    );
    let want = prepare_lt(module, &lt);
    let mut res = prepare_lt(module, &lt);
    for case in ["scale", "slot kind"] {
        // Other values on the same schedule, so a write would show in the destination.
        let mut mixed = encode_lt(
            module,
            &params,
            &complex_diagonals::<F>(&indices, m, 1),
            2,
            false,
            &mut scratch.borrow(),
        );
        let last = &mut mixed.giant_steps.last_mut().unwrap().diagonals.last_mut().unwrap().plaintext;
        if case == "scale" {
            let mut meta = last.meta();
            meta.scale = Scale::Log(last.log_delta() + 1);
            last.set_meta(meta);
        } else {
            last.set_slots(SlotsKind::Real);
        }
        assert_prepare_refused(module, &mut res, &want, &mixed, "not uniform");
    }
}

/// An arena one byte below the preparation's query is refused as `CKKSError::Internal` before any write, the
/// destination, prepared from other values, unchanged.
pub fn test_linear_transformation_rhs_prepare_rejects_short_scratch<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
{
    let m = params.n / 2;
    let mut scratch = alloc_scratch(&params, module);
    let indices = [0, 1, 2, 3, 4, 5];
    let mut encode = |offset| {
        encode_lt(
            module,
            &params,
            &complex_diagonals::<F>(&indices, m, offset),
            2,
            false,
            &mut scratch.borrow(),
        )
    };
    let (lt, other) = (encode(0), encode(1));
    let want = prepare_lt(module, &other);
    let mut res = prepare_lt(module, &other);
    let bytes = module.ckks_linear_transformation_rhs_prepare_tmp_bytes(lt.first_diagonal_plaintext().unwrap());
    if bytes == 0 {
        eprintln!("test_linear_transformation_rhs_prepare_rejects_short_scratch: the preparation takes no scratch here");
        return;
    }
    let err = with_scratch::<BE, _>(bytes - 1, |s| module.ckks_linear_transformation_rhs_prepare(&mut res, &lt, s)).unwrap_err();
    assert_ckks_internal(
        "one byte short",
        &err,
        "ckks_linear_transformation_rhs_prepare: scratch below its query",
    );
    assert_prepared_unchanged(&res, &want, "one byte short");
}

/// A destination allocated for another schedule or diagonal layout is refused by the preparation as `InvalidOperand`,
/// before any write and any scratch, with the destination unchanged.
pub fn test_linear_transformation_rhs_prepare_rejects_foreign_layout<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
{
    let m = params.n / 2;
    let mut scratch = alloc_scratch(&params, module);
    let indices = [0, 1, 2, 3, 4, 5];
    let lt = encode_lt(
        module,
        &params,
        &complex_diagonals::<F>(&indices, m, 0),
        2,
        false,
        &mut scratch.borrow(),
    );
    let want = prepare_lt(module, &lt);
    let mut res = prepare_lt(module, &lt);
    // Other values, so a write would show in the destination.
    let other = complex_diagonals::<F>(&indices, m, 1);
    let other_schedule = encode_lt(module, &params, &other, 4, false, &mut scratch.borrow());
    assert_prepare_refused(module, &mut res, &want, &other_schedule, "schedule");
    let other_radix = crate::encoding::ckks_linear_transformation_encode_from_diagonals(
        module,
        (params.base2k - 1).into(),
        params.prec().into(),
        &other,
        LinearTransformationStrategy::Bsgs { giant_step: 2 },
        false,
        &mut scratch.borrow(),
    )
    .unwrap();
    assert_prepare_refused(module, &mut res, &want, &other_radix, "diagonal's layout");
}

/// A prepared pair sharing one schedule and diagonal layout is refused by the preparation as `InvalidOperand` before
/// any write and any scratch when it holds no diagonal, or when its baby steps do not start with the identity.
pub fn test_linear_transformation_rhs_prepare_rejects_malformed_schedule<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
{
    const OP: &str = "ckks_linear_transformation_rhs_prepare";
    let refused = |res: &mut LinearTransformationPrepared<BE, Standard>,
                   want: &LinearTransformationPrepared<BE, Standard>,
                   lt: &LinearTransformation<CKKSPlaintextOwned<BE, Standard>>,
                   reason: &str| {
        let err = with_scratch::<BE, _>(0, |s| module.ckks_linear_transformation_rhs_prepare(res, lt, s)).unwrap_err();
        assert_ckks_error(
            reason,
            &err,
            CKKSCompositionError::InvalidOperand {
                op: OP,
                reason: reason.into(),
            },
        );
        assert_prepared_unchanged(res, want, reason);
    };

    let empty_prepared = || LinearTransformationPrepared::<BE, Standard> {
        baby_galois: vec![galois_of_rotation(0)],
        giant_steps: Vec::new(),
        rotations: Default::default(),
    };
    let empty = LinearTransformation::<CKKSPlaintextOwned<BE, Standard>> {
        baby_galois: vec![galois_of_rotation(0)],
        giant_steps: Vec::new(),
        rotations: Default::default(),
    };
    let (mut res, want) = (empty_prepared(), empty_prepared());
    refused(&mut res, &want, &empty, "the prepared transformation has no diagonal");

    let m = params.n / 2;
    let mut scratch = alloc_scratch(&params, module);
    let indices = [0, 1, 2, 3, 4, 5];
    let encode = |offset, scratch: &mut ScratchArena<'_, BE>| {
        encode_lt(
            module,
            &params,
            &complex_diagonals::<F>(&indices, m, offset),
            2,
            false,
            scratch,
        )
    };
    let want = prepare_lt(module, &encode(0, &mut scratch.borrow()));
    let mut res = prepare_lt(module, &encode(0, &mut scratch.borrow()));
    // Other values on the same schedule, the baby steps of both reordered alike, so only their first entry is wrong.
    let mut lt = encode(1, &mut scratch.borrow());
    lt.baby_galois.rotate_left(1);
    res.baby_galois.rotate_left(1);
    refused(&mut res, &want, &lt, "the baby steps do not start with the identity");
}

/// Both prepared sides of a transformation, the right side of prepared diagonals and the left baby-step cache, under
/// `PrepareHint::Reuse`, the only hint their allocations take: an allocation holds the bytes the convolution queries
/// give, preparing into one already prepared from other values gives the bits of preparing into a fresh one, and a
/// `0xA5`-poisoned refill gives them again without reallocating. A right side of another schedule or radix is refused
/// with `InvalidOperand`, and a left side missing a key with `MissingAutomorphismKey`, on an empty arena, bytes and
/// infos unchanged.
pub fn test_linear_transformation_rhs_prepare_lifecycle<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let mut scratch = alloc_scratch(&params, module);
    let indices = [0, 1, 2, 3, 4, 5];
    let lt = encode_lt(
        module,
        &params,
        &complex_diagonals::<F>(&indices, m, 0),
        2,
        false,
        &mut scratch.borrow(),
    );
    let other = encode_lt(
        module,
        &params,
        &complex_diagonals::<F>(&indices, m, 1),
        2,
        false,
        &mut scratch.borrow(),
    );
    let first = lt.first_diagonal_plaintext().unwrap();
    let rhs_bytes = module.ckks_linear_transformation_rhs_prepare_tmp_bytes(first);

    let buffers = |p: &LinearTransformationPrepared<BE, Standard>| -> Vec<Vec<u8>> {
        p.giant_steps
            .iter()
            .flat_map(|gs| &gs.diagonals)
            .map(|d| d.plaintext.cnv().data().to_vec())
            .collect()
    };
    let addresses = |p: &LinearTransformationPrepared<BE, Standard>| -> Vec<*const u8> {
        p.giant_steps
            .iter()
            .flat_map(|gs| &gs.diagonals)
            .map(|d| d.plaintext.cnv().data().as_ptr())
            .collect()
    };
    let infos = |p: &LinearTransformationPrepared<BE, Standard>| -> (LinearTransformationPlan, Vec<GLWEPlaintextMeta>) {
        let stashes = p
            .giant_steps
            .iter()
            .flat_map(|gs| &gs.diagonals)
            .map(|d| d.plaintext.plaintext_meta())
            .collect();
        (p.index(), stashes)
    };

    let fresh = prepare_lt(module, &lt);
    let mut res = LinearTransformationPrepared::<BE, Standard>::alloc_prepared_from_index(module, &lt.index(), first);
    let diagonal_count: usize = lt.index().index.iter().map(Vec::len).sum();
    assert_eq!(
        buffers(&res).iter().map(Vec::len).sum::<usize>(),
        diagonal_count * module.cnv_pvec_right_bytes_of(first.n().as_usize(), 1, first.size(), PrepareHint::Reuse),
        "right side: bytes_of"
    );
    for lt in [&other, &lt] {
        with_scratch::<BE, _>(rhs_bytes, |s| module.ckks_linear_transformation_rhs_prepare(&mut res, lt, s)).unwrap();
    }
    assert!(
        buffers(&res) == buffers(&fresh),
        "right side: prepare-into over other values differs from a fresh preparation"
    );
    assert_eq!(infos(&res), infos(&fresh), "right side: prepare-into infos differ");
    let before = addresses(&res);
    for diagonal in res.giant_steps.iter_mut().flat_map(|gs| &mut gs.diagonals) {
        diagonal.plaintext.cnv_mut().data_mut().as_mut().fill(0xA5);
    }
    with_scratch::<BE, _>(rhs_bytes, |s| module.ckks_linear_transformation_rhs_prepare(&mut res, &lt, s)).unwrap();
    assert_eq!(addresses(&res), before, "right side: the refill reallocated");
    assert!(
        buffers(&res) == buffers(&fresh),
        "right side: the refill differs from prepare"
    );

    let other_schedule = encode_lt(
        module,
        &params,
        &complex_diagonals::<F>(&indices, m, 1),
        4,
        false,
        &mut scratch.borrow(),
    );
    let other_radix = crate::encoding::ckks_linear_transformation_encode_from_diagonals(
        module,
        (params.base2k - 1).into(),
        params.prec().into(),
        &complex_diagonals::<F>(&indices, m, 1),
        LinearTransformationStrategy::Bsgs { giant_step: 2 },
        false,
        &mut scratch.borrow(),
    )
    .unwrap();
    for (foreign, reason) in [
        (
            &other_schedule,
            "the transformation's schedule differs from the prepared one's",
        ),
        (&other_radix, "a diagonal's layout differs from the prepared transformation's"),
    ] {
        let err = with_scratch::<BE, _>(0, |s| module.ckks_linear_transformation_rhs_prepare(&mut res, foreign, s)).unwrap_err();
        assert_ckks_error(
            reason,
            &err,
            CKKSCompositionError::InvalidOperand {
                op: "ckks_linear_transformation_rhs_prepare",
                reason: reason.into(),
            },
        );
        assert!(
            buffers(&res) == buffers(&fresh),
            "{reason}: a refused preparation changed the bytes"
        );
        assert_eq!(
            infos(&res),
            infos(&fresh),
            "{reason}: a refused preparation changed the infos"
        );
    }

    // Left side: the baby-step cache of a ciphertext.
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut keys = HashMap::new();
    for p in lt.galois_elements(module.cyclotomic_order::<Standard>()) {
        keys.entry(p)
            .or_insert_with(|| gen_atk(&params, module, p, &sk_raw, &mut scratch.borrow()));
    }
    let (re1, im1) = test_vector_1::<F>(m);
    let (re2, im2) = test_vector_2::<F>(m);
    let ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &re1,
        &im1,
        &mut scratch.borrow(),
    );
    let ct_other = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &re2,
        &im2,
        &mut scratch.borrow(),
    );
    let baby_bytes = module.ckks_linear_transformation_baby_steps_prepare_tmp_bytes(&ct, &lt.index(), &params.atk_layout());
    let baby_buffers = |b: &LinearTransformationBabySteps<BE>| -> Vec<Vec<u8>> {
        b.baby_galois().map(|galois| b.baby(galois).data().to_vec()).collect()
    };
    let baby_addresses = |b: &LinearTransformationBabySteps<BE>| -> Vec<*const u8> {
        b.baby_galois().map(|galois| b.baby(galois).data().as_ptr()).collect()
    };
    let mut fresh = LinearTransformationBabySteps::alloc_for(module, &lt, &ct);
    with_scratch::<BE, _>(baby_bytes, |s| {
        module.ckks_linear_transformation_baby_steps_prepare(&mut fresh, &ct, &keys, s)
    })
    .unwrap();
    let mut babies = LinearTransformationBabySteps::alloc_for(module, &lt, &ct);
    assert_eq!(
        baby_buffers(&babies).iter().map(Vec::len).sum::<usize>(),
        babies.len() * module.cnv_pvec_left_bytes_of(ct.n().as_usize(), ct.rank().as_usize() + 1, ct.size(), PrepareHint::Reuse),
        "left side: bytes_of"
    );
    for src in [&ct_other, &ct] {
        with_scratch::<BE, _>(baby_bytes, |s| {
            module.ckks_linear_transformation_baby_steps_prepare(&mut babies, src, &keys, s)
        })
        .unwrap();
    }
    assert!(
        baby_buffers(&babies) == baby_buffers(&fresh),
        "left side: prepare-into over other values differs from a fresh preparation"
    );
    let before = baby_addresses(&babies);
    for (_, mut operand) in babies.babies_mut() {
        operand.data_mut().as_mut().fill(0xA5);
    }
    with_scratch::<BE, _>(baby_bytes, |s| {
        module.ckks_linear_transformation_baby_steps_prepare(&mut babies, &ct, &keys, s)
    })
    .unwrap();
    assert_eq!(baby_addresses(&babies), before, "left side: the refill reallocated");
    assert!(
        baby_buffers(&babies) == baby_buffers(&fresh),
        "left side: the refill differs from prepare"
    );
    let no_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Standard>> = HashMap::new();
    let err = with_scratch::<BE, _>(0, |s| {
        module.ckks_linear_transformation_baby_steps_prepare(&mut babies, &ct_other, &no_keys, s)
    })
    .unwrap_err();
    assert!(
        matches!(
            err.composition(),
            Some(CKKSCompositionError::MissingAutomorphismKey {
                op: "ckks_linear_transformation_baby_steps_prepare",
                ..
            })
        ),
        "left side without keys: unexpected error: {err}"
    );
    assert!(
        baby_buffers(&babies) == baby_buffers(&fresh),
        "left side: a refused preparation changed the bytes"
    );
}

/// The stored keys, with the Galois elements listed in `coarse_ps` answered
/// through a coarser `dsize`: one key set carrying two different layouts.
struct MixedDsize<BE: Backend, Rg: Ring = Standard> {
    keys: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg>>,
    coarse: TorusPrecision,
    coarse_ps: HashSet<i64>,
}

impl<BE: Backend, Rg: Ring> GetAutomorphismKey<BE, Rg> for MixedDsize<BE, Rg> {
    fn lookup_automorphism_key(
        &self,
        p: i64,
        k: TorusPrecision,
    ) -> poulpy_core::Result<GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>> {
        let key = self.keys.get(&p).ok_or(poulpy_core::CoreError::GGLWEKeyUse {
            op: "get_automorphism_key",
            detail: format!("no automorphism key for p={p}"),
        })?;
        let _ = k;
        if self.coarse_ps.contains(&p) {
            key.with_k_digit(self.coarse)
        } else {
            Ok(key.to_backend_ref())
        }
    }
}

impl<BE: Backend, Rg: Ring> GetTensorKey<BE, Rg> for MixedDsize<BE, Rg> {
    fn lookup_tensor_key(&self, k: TorusPrecision) -> poulpy_core::Result<GLWETensorKeyPreparedBackendRef<'_, BE, Rg>> {
        self.keys.lookup_tensor_key(k)
    }
}

/// Baby rotations resolve at the source precision, giant rotations at the
/// destination one.
///
/// The two sides of a factor operate on different values: baby steps rotate the
/// input, giant steps rotate the post-product accumulator. The destination is
/// narrower than the input here, so a giant step resolving at `ct.k()` would
/// size its product for a value that no longer exists.
pub fn test_linear_transformation_pins_operation_precisions<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (a_re, a_im) = test_vector_1::<F>(m);
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let key_params = CKKSTestParams {
        dsize: params.dsize.max(4),
        ..params
    };
    let mut scratch = alloc_scratch(&key_params, module);

    let n1 = 2;
    let b = complex_diagonals::<F>(&[0, 1, 2, 3, 4, 5], m, 0);
    let lt = encode_lt(module, &params, &b, n1, false, &mut scratch.borrow());

    let order = module.cyclotomic_order::<Standard>();
    let mut keys = HashMap::new();
    for p in lt.galois_elements(order) {
        keys.entry(p)
            .or_insert_with(|| gen_atk(&key_params, module, p, &sk_raw, &mut scratch.borrow()));
    }
    let keys = QueryLog::new(&keys);

    let ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &a_re,
        &a_im,
        &mut scratch.borrow(),
    );

    let prepared = prepare_lt(module, &lt);
    let mut res = alloc_ct(&params, module, params.k - params.base2k);
    with_scratch::<BE, _>(
        pt_self_into_tmp_bytes(module, false, &ct, &lt.index(), &key_params.atk_layout()),
        |s| module.ckks_linear_transformation_eval_self_into(&mut res, &ct, &prepared, &keys, s),
    )
    .unwrap();
    let dst_k = res.k();

    let baby_elements: HashSet<i64> = lt
        .baby_galois()
        .iter()
        .copied()
        .filter(|&galois| !galois_is_identity(galois))
        .map(|galois| galois_at(galois, order))
        .collect();
    let giant_elements: HashSet<i64> = lt
        .giant_steps
        .iter()
        .filter(|gs| !galois_is_identity(gs.galois) && !gs.diagonals.is_empty())
        .map(|gs| galois_at(gs.galois, order))
        .collect();

    let seen = keys.take();
    assert!(!seen.is_empty(), "the factor consulted no key");
    for &(p, k) in seen.iter() {
        match (baby_elements.contains(&p), giant_elements.contains(&p)) {
            (true, false) => assert_eq!(k, ct.k(), "baby key p={p} resolved at {k}, not at the source precision"),
            (false, true) => assert_eq!(k, dst_k, "giant key p={p} resolved at {k}, not at the destination precision"),
            (true, true) => assert!(
                k == ct.k() || k == dst_k,
                "shared baby/giant key p={p} resolved at unrelated precision {k}"
            ),
            (false, false) => panic!("unexpected key lookup p={p} at k={k}"),
        }
    }
}

/// A key set carrying two layouts must fit the scratch the public query
/// promises: a caller holding several key layouts can only take the max over
/// the per-layout queries, so no route may cost more than that.
pub fn test_linear_transformation_mixed_key_layouts<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>:
        TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
    E: ReimNew<F>,
    for<'a> ScratchArena<'a, BE>: ScratchAvailable,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (a_re, a_im) = test_vector_1::<F>(m);
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    // Stored at the smallest `dsize` that still leaves a digit when read at
    // twice that value, so the coarsened twin below is always reachable, with
    // rows enough that this read still covers the ciphertext: it keeps one
    // stored digit as guard.
    let dsize = params.dsize.max(2);
    let k_digit = dsize * params.base2k;
    let key_params = CKKSTestParams {
        dsize,
        k: (2 * params.k.div_ceil(2 * k_digit) + 1) * k_digit,
        ..params
    };
    let mut scratch = alloc_scratch(&key_params, module);

    let n1 = 2;
    let b = complex_diagonals::<F>(&[0, 1, 2, 3, 4, 5], m, 0);
    let lt = encode_lt(module, &params, &b, n1, false, &mut scratch.borrow());

    // Half the rotations answer through twice their stored `dsize`, so baby and
    // giant steps both see a key set that is not of one shape.
    let order = module.cyclotomic_order::<Standard>();
    let mut keys = HashMap::new();
    for p in lt.galois_elements(order) {
        keys.entry(p)
            .or_insert_with(|| gen_atk(&key_params, module, p, &sk_raw, &mut scratch.borrow()));
    }
    let mut elements: Vec<i64> = keys.keys().copied().collect();
    elements.sort_unstable();
    let coarse_ps: HashSet<i64> = elements.iter().copied().step_by(2).collect();
    let stored_infos = key_params.atk_layout();
    let coarse_k_digit = k_digit_of(key_params.base2k, 2 * key_params.dsize);
    let coarse_infos = stored_infos.gglwe_layout().at_k_digit(coarse_k_digit).unwrap();
    let keys = MixedDsize::<BE, Standard> {
        keys,
        coarse: coarse_k_digit,
        coarse_ps,
    };

    let ct = ckks_encrypt(
        &params,
        module,
        host_module,
        &encoder,
        &sk,
        params.k,
        &a_re,
        &a_im,
        &mut scratch.borrow(),
    );
    let prepared = prepare_lt(module, &lt);
    let mut res = alloc_ct(&params, module, params.k - params.base2k);

    // One call reading both layouts takes the larger of the baby-step and evaluation queries at each.
    let eval_bytes = pt_self_into_tmp_bytes(module, false, &ct, &prepared.index(), &stored_infos).max(pt_self_into_tmp_bytes(
        module,
        false,
        &ct,
        &prepared.index(),
        &coarse_infos,
    ));
    with_scratch::<BE, _>(eval_bytes, |s| {
        module.ckks_linear_transformation_eval_self_into(&mut res, &ct, &prepared, &keys, s)
    })
    .unwrap();
}

/// The secret side of the tests of ciphertext diagonals: encrypts sources and diagonals, and checks results.
struct Secret<'a, BE: Backend, E, Rg: Ring = Standard> {
    params: &'a CKKSTestParams,
    module: &'a Module<BE>,
    host_module: &'a Module<HostBytesBackend>,
    encoder: ReferenceEncoder<E>,
    sk: GLWESecretPrepared<BE::OwnedBuf, BE, Rg>,
    sk_raw: BackendGLWESecret<BE, Rg>,
}

impl<'a, BE, E, Rg: Ring> Secret<'a, BE, E, Rg>
where
    BE: TestContextBackend,
    for<'b> <BE as Backend>::BufRef<'b>: poulpy_hal::layouts::HostDataRef,
    for<'b> <BE as Backend>::BufMut<'b>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextSharedModule<BE, Rg>,
{
    fn new<F: TestScalar>(params: &'a CKKSTestParams, module: &'a Module<BE>, host_module: &'a Module<HostBytesBackend>) -> Self
    where
        E: ReimNew<F>,
    {
        let (sk_raw, sk) = gen_sk_with_raw(params, module, host_module, [0u8; 32]);
        Self {
            params,
            module,
            host_module,
            encoder: ReferenceEncoder::new(params.n / 2).unwrap(),
            sk,
            sk_raw,
        }
    }

    /// `(re, im)` encrypted at `k` bits, labelled `log_sparsity`.
    fn encrypt<F: TestScalar>(
        &self,
        re: &[F],
        im: &[F],
        k: usize,
        log_sparsity: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> CKKSCiphertextOwned<BE, Rg>
    where
        E: ReimFFT<F> + ReimIFFT<F>,
    {
        let mut ct = ckks_encrypt(
            self.params,
            self.module,
            self.host_module,
            &self.encoder,
            &self.sk,
            k,
            re,
            im,
            scratch,
        );
        ct.set_log_sparsity(log_sparsity);
        ct
    }

    /// Asserts that `dst`, of `dst_k` bits before the call, is `Σ_t M_t·srcs[t]` for transforms of the ciphertext
    /// diagonals `diagonals[t]`: the rule of `ckks_mul_into` between a source and a diagonal, the slots of every
    /// operand joined, the smallest of their sparsities, and a decryption to `want`.
    #[allow(clippy::too_many_arguments)]
    fn assert_transform<F: TestScalar>(
        &self,
        label: &str,
        dst: &CKKSCiphertextOwned<BE, Rg>,
        dst_k: usize,
        srcs: &[&CKKSCiphertextOwned<BE, Rg>],
        diagonals: &[&CKKSCiphertextOwned<BE, Rg>],
        (want_re, want_im): &(Vec<F>, Vec<F>),
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        E: ReimFFT<F> + ReimIFFT<F>,
    {
        assert_mul_ct_output_meta(label, dst, dst_k, srcs[0], diagonals[0]);
        let operands = || srcs.iter().chain(diagonals);
        assert_eq!(
            (dst.slots(), dst.log_sparsity()),
            (
                operands().map(|ct| ct.slots()).reduce(SlotsKind::join).unwrap(),
                operands().map(|ct| ct.log_sparsity()).min().unwrap()
            ),
            "{label}: slots and sparsity"
        );
        assert_decrypt_precision(
            label,
            self.params,
            self.module,
            &self.encoder,
            dst,
            &self.sk,
            want_re,
            want_im,
            scratch,
        );
    }
}

/// The baby cache of `src` for `lt`, prepared on its query.
fn prepare_babies<BE, P, H, Rg: Ring>(
    module: &Module<BE>,
    params: &CKKSTestParams,
    lt: &LinearTransformation<P>,
    src: &CKKSCiphertextOwned<BE, Rg>,
    keys: &H,
) -> LinearTransformationBabySteps<BE, Rg>
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSLinearTransformationOps<BE, Rg> + CnvPVecAlloc<BE>,
    H: GetAutomorphismKey<BE, Rg>,
{
    let mut babies = LinearTransformationBabySteps::alloc_for(module, lt, src);
    with_scratch::<BE, _>(
        module.ckks_linear_transformation_baby_steps_prepare_tmp_bytes(src, &lt.index(), &params.atk_layout()),
        |s| module.ckks_linear_transformation_baby_steps_prepare(&mut babies, src, keys, s),
    )
    .unwrap();
    babies
}

/// `dec(lt(enc(a), M)) ≈ B·a` for `M` the encrypted, pre-rotated diagonals of `B`, on its exact poisoned budget, with
/// diagonals narrower or wider than the source and with a tensor key the one-pass product cannot take. The `_assign` and
/// `_self_` forms give the bits of `_into`. Keys without the tensor key at the larger width are refused as
/// `MissingRelinearizationKey` before `dst` is written.
pub fn test_linear_transformation_ct<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
    E: ReimNew<F>,
{
    const OP: &str = "ckks_linear_transformation_eval_into";
    let m = params.n / 2;
    let (a_re, a_im) = test_vector_1::<F>(m);
    let secret = Secret::<BE, E, Standard>::new::<F>(&params, module, host_module);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &secret.sk_raw, &mut scratch.borrow());
    // At another `base2k`, which the one-pass product cannot take: relinearized as a tensor.
    let tensor_params = CKKSTestParams {
        base2k: params.base2k - 1,
        ..params
    };
    let tensor_tsk = gen_tsk(&tensor_params, module, &secret.sk_raw, &mut scratch.borrow());
    let b = complex_diagonals::<F>(&[0, 1, 2, 3, 4, 5], m, 0);
    let order = module.cyclotomic_order::<Standard>();
    let narrow = params.k - params.base2k;
    let (bsgs, pow2) = (
        LinearTransformationStrategy::Bsgs { giant_step: 2 },
        LinearTransformationStrategy::BsgsPowersOfTwo { giant_step: 2 },
    );

    for (strategy, src_k, diagonal_k, tsk, tsk_layout) in [
        (bsgs, params.k, narrow, &tsk, params.tsk_layout()),
        (pow2, narrow, params.k, &tsk, params.tsk_layout()),
        (bsgs, params.k, narrow, &tensor_tsk, tensor_params.tsk_layout()),
    ] {
        let label = format!("linear_transformation_ct {strategy:?}, key base2k {}", tsk_layout.base2k());
        let src = secret.encrypt(&a_re, &a_im, src_k, 1, &mut scratch.borrow());
        let Ok(lt) = b.build_transform(strategy, |re, im| {
            Ok::<_, std::convert::Infallible>(secret.encrypt(re, im, diagonal_k, 1, &mut scratch.borrow()))
        });
        let atks: HashMap<_, _> = lt
            .galois_elements(order)
            .into_iter()
            .map(|p| (p, gen_atk(&params, module, p, &secret.sk_raw, &mut scratch.borrow())))
            .collect();
        let key_k = TorusPrecision(src_k.max(diagonal_k) as u32);
        let at_key_k = TensorKeyAt(tsk, key_k);
        let keys = TransformKeys {
            automorphism: &atks,
            tensor: &at_key_k,
        };
        let prepared = prepare_lt(module, &lt);
        let babies = prepare_babies(module, &params, &prepared, &src, &atks);
        let first = lt.first_diagonal_plaintext().unwrap();
        let plan = lt.index();
        let bytes = module.ckks_linear_transformation_eval_tmp_bytes(&src, first, &plan, &tsk_layout, &params.atk_layout());

        let mut dst = alloc_ct(&params, module, src_k);
        with_scratch::<BE, _>(bytes, |s| {
            module.ckks_linear_transformation_eval_into(&mut dst, &src, &babies, &prepared, &keys, s)
        })
        .unwrap();
        let want = b.evaluate((a_re.as_slice(), a_im.as_slice()), strategy, &PlainRing);
        secret.assert_transform(&label, &dst, src_k, &[&src], &[first], &want, &mut scratch.borrow());
        let have = snapshot::<BE, _, Standard>(&dst);

        let mut assigned = src.clone();
        with_scratch::<BE, _>(bytes, |s| {
            module.ckks_linear_transformation_eval_assign(&mut assigned, &babies, &prepared, &keys, s)
        })
        .unwrap();
        // One byte short of its baby-step cache, `self_into` refuses at entry.
        let self_into_bytes =
            module.ckks_linear_transformation_eval_self_tmp_bytes(false, &src, first, &plan, &tsk_layout, &params.atk_layout());
        let cache_bytes = module.glwe_linear_transformation_baby_steps_bytes_of(&plan, &src);
        let mut self_into = alloc_ct(&params, module, src_k);
        let before = snapshot::<BE, _, Standard>(&self_into);
        let err = with_scratch::<BE, _>(cache_bytes - 1, |s| {
            module.ckks_linear_transformation_eval_self_into(&mut self_into, &src, &prepared, &keys, s)
        })
        .unwrap_err();
        assert_ckks_internal(
            &label,
            &err,
            "ckks_linear_transformation_eval_self_into: scratch below its baby-step cache",
        );
        assert_eq!(
            snapshot::<BE, _, Standard>(&self_into),
            before,
            "{label}: a refused self_into wrote dst"
        );
        with_scratch::<BE, _>(self_into_bytes, |s| {
            module.ckks_linear_transformation_eval_self_into(&mut self_into, &src, &prepared, &keys, s)
        })
        .unwrap();
        let mut self_assigned = src.clone();
        with_scratch::<BE, _>(self_into_bytes, |s| {
            module.ckks_linear_transformation_eval_self_assign(&mut self_assigned, &prepared, &keys, s)
        })
        .unwrap();
        // The unprepared diagonals, prepared in the call.
        let mut streamed = alloc_ct(&params, module, src_k);
        with_scratch::<BE, _>(
            module.ckks_linear_transformation_eval_streamed_tmp_bytes(&src, first, &plan, &tsk_layout, &params.atk_layout()),
            |s| module.ckks_linear_transformation_eval_into(&mut streamed, &src, &babies, &lt, &keys, s),
        )
        .unwrap();
        // Diagonals allocated wider than their width, as a copy into a larger ciphertext leaves them, read as theirs.
        let wide_lt = LinearTransformation {
            baby_galois: lt.baby_galois.clone(),
            rotations: lt.rotations,
            giant_steps: lt
                .giant_steps
                .iter()
                .map(|gs| LinearTransformationGiantStep {
                    galois: gs.galois,
                    diagonals: gs
                        .diagonals
                        .iter()
                        .map(|d| {
                            let mut wide = alloc_ct(&params, module, diagonal_k + params.base2k);
                            with_scratch::<BE, _>(module.ckks_copy_tmp_bytes(&wide, &d.plaintext), |s| {
                                module.ckks_copy(&mut wide, &d.plaintext, s)
                            })
                            .unwrap();
                            LinearTransformationDiagonal {
                                baby_galois: d.baby_galois,
                                plaintext: wide,
                            }
                        })
                        .collect(),
                })
                .collect(),
        };
        let wide_prepared = prepare_lt(module, &wide_lt);
        let mut wide_resident = alloc_ct(&params, module, src_k);
        with_scratch::<BE, _>(bytes, |s| {
            module.ckks_linear_transformation_eval_into(&mut wide_resident, &src, &babies, &wide_prepared, &keys, s)
        })
        .unwrap();
        let mut wide_streamed = alloc_ct(&params, module, src_k);
        with_scratch::<BE, _>(
            module.ckks_linear_transformation_eval_streamed_tmp_bytes(&src, first, &plan, &tsk_layout, &params.atk_layout()),
            |s| module.ckks_linear_transformation_eval_into(&mut wide_streamed, &src, &babies, &wide_lt, &keys, s),
        )
        .unwrap();
        for (form, out) in [
            ("_assign", &assigned),
            ("_self_into", &self_into),
            ("_self_assign", &self_assigned),
            ("streamed _into", &streamed),
            ("wide diagonals _into", &wide_resident),
            ("wide streamed diagonals _into", &wide_streamed),
        ] {
            assert_eq!(snapshot::<BE, _, Standard>(out), have, "{label}: {form} differs from _into");
        }

        for (case, k) in [("no tensor key", 1), ("smaller width", src_k.min(diagonal_k))] {
            let at_k = TensorKeyAt(tsk, TorusPrecision(k as u32));
            let keys = TransformKeys {
                automorphism: &atks,
                tensor: &at_k,
            };
            let err = with_scratch::<BE, _>(0, |s| {
                module.ckks_linear_transformation_eval_into(&mut dst, &src, &babies, &prepared, &keys, s)
            })
            .unwrap_err();
            assert!(
                matches!(
                    err.composition(),
                    Some(CKKSCompositionError::MissingRelinearizationKey { op, k, .. }) if *op == OP && *k == key_k.as_u32()
                ),
                "{label}, {case}: unexpected error: {err}"
            );
            assert_eq!(
                snapshot::<BE, _, Standard>(&dst),
                have,
                "{label}, {case}: a refused call wrote into dst"
            );
        }
    }
}

/// The summed transform of ciphertext diagonals, `Σ_t M_t·a_t`, over terms sharing one schedule, on its exact poisoned
/// budget: one term is the single transform bit for bit, two decrypt to the sum of the single transforms.
pub fn test_linear_transformation_sum_ct<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let secret = Secret::<BE, E, Standard>::new::<F>(&params, module, host_module);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &secret.sk_raw, &mut scratch.borrow());

    // Two matrices on the same diagonals, hence one schedule, with distinct values.
    let strategy = LinearTransformationStrategy::Bsgs { giant_step: 2 };
    let bs: Vec<_> = (0..2).map(|t| complex_diagonals::<F>(&[0, 1, 2, 3, 4, 5], m, t)).collect();
    let inputs = [test_vector_1::<F>(m), test_vector_2::<F>(m)];
    let srcs: Vec<_> = inputs
        .iter()
        .map(|(re, im)| secret.encrypt(re, im, params.k, 1, &mut scratch.borrow()))
        .collect();
    let lts: Vec<_> = bs
        .iter()
        .zip([1, 0])
        .map(|(b, log_sparsity)| {
            let Ok(lt) = b.build_transform(strategy, |re, im| {
                Ok::<_, std::convert::Infallible>(secret.encrypt(re, im, params.k, log_sparsity, &mut scratch.borrow()))
            });
            lt
        })
        .collect();
    let atks: HashMap<_, _> = lts[0]
        .galois_elements(module.cyclotomic_order::<Standard>())
        .into_iter()
        .map(|p| (p, gen_atk(&params, module, p, &secret.sk_raw, &mut scratch.borrow())))
        .collect();
    let keys = TransformKeys {
        automorphism: &atks,
        tensor: &tsk,
    };
    let prepared: Vec<_> = lts.iter().map(|lt| prepare_lt(module, lt)).collect();
    let babies: Vec<_> = srcs
        .iter()
        .map(|src| prepare_babies(module, &params, &prepared[0], src, &atks))
        .collect();
    let diagonals: Vec<_> = lts.iter().map(|lt| lt.first_diagonal_plaintext().unwrap()).collect();
    let plan = lts[0].index();

    let mut single = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(
        module.ckks_linear_transformation_eval_tmp_bytes(
            &srcs[0],
            diagonals[0],
            &plan,
            &params.tsk_layout(),
            &params.atk_layout(),
        ),
        |s| module.ckks_linear_transformation_eval_into(&mut single, &srcs[0], &babies[0], &prepared[0], &keys, s),
    )
    .unwrap();
    let sum_bytes = module.ckks_linear_transformation_eval_sum_tmp_bytes(
        &srcs[0],
        diagonals[0],
        &plan,
        &params.tsk_layout(),
        &params.atk_layout(),
    );
    let mut one = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(sum_bytes, |s| {
        module.ckks_linear_transformation_eval_sum_into(&mut one, &[&srcs[0]], &[&babies[0]], &[&prepared[0]], &keys, s)
    })
    .unwrap();
    assert_eq!(
        snapshot::<BE, _, Standard>(&one),
        snapshot::<BE, _, Standard>(&single),
        "a one-term sum is not the single transform"
    );

    let mut sum = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(sum_bytes, |s| {
        module.ckks_linear_transformation_eval_sum_into(
            &mut sum,
            &[&srcs[0], &srcs[1]],
            &[&babies[0], &babies[1]],
            &[&prepared[0], &prepared[1]],
            &keys,
            s,
        )
    })
    .unwrap();
    let want = inputs
        .iter()
        .zip(&bs)
        .map(|((re, im), b)| b.evaluate((re.as_slice(), im.as_slice()), strategy, &PlainRing))
        .reduce(|(re, im), (re_t, im_t)| want_add(&re, &im, &re_t, &im_t))
        .unwrap();
    secret.assert_transform(
        "linear_transformation_sum_ct",
        &sum,
        params.k,
        &[&srcs[0], &srcs[1]],
        &diagonals,
        &want,
        &mut scratch.borrow(),
    );
}

/// A transform of ciphertext diagonals is refused before any write or key read: a destination of another degree,
/// `base2k` or rank than the diagonals, `base2k` past 62, a baby cache of another width than the source, and the
/// preparation of ciphertext diagonals into a cache allocated for plaintext ones.
pub fn test_linear_transformation_ct_rejects_foreign_layouts<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE> + CKKSLinearTransformationOps<BE, Standard> + CnvPVecAlloc<BE>,
    F: TestScalar,
{
    const OP: &str = "ckks_linear_transformation_eval_into";
    let p = &params;
    let Ok(lt) = complex_diagonals::<F>(&[0, 1, 2, 3, 4, 5], p.n / 2, 0)
        .build_transform(LinearTransformationStrategy::Bsgs { giant_step: 2 }, |_, _| {
            Ok::<_, std::convert::Infallible>(alloc_ct(p, module, p.k))
        });
    let plan = lt.index();
    let prepared = LinearTransformationPrepared::<BE, Standard>::alloc_prepared_from_index(
        module,
        &plan,
        lt.first_diagonal_plaintext().unwrap(),
    );
    let src = alloc_ct(p, module, p.k);
    let babies = LinearTransformationBabySteps::alloc_for(module, &prepared, &src);
    let no_keys: HashMap<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Standard>> = HashMap::new();
    let refused = |dst: &mut CKKSCiphertextOwned<BE, Standard>, babies: &_, lt: &LinearTransformationPrepared<BE, Standard>| {
        let before = snapshot::<BE, _, Standard>(&*dst);
        let err = with_scratch::<BE, _>(0, |s| {
            module.ckks_linear_transformation_eval_into(dst, &src, babies, lt, &no_keys, s)
        })
        .unwrap_err();
        assert_eq!(
            snapshot::<BE, _, Standard>(&*dst),
            before,
            "a refused transform wrote dst: {err}"
        );
        err
    };

    for layout in [
        GLWELayout {
            n: (p.n / 2).into(),
            ..p.glwe_layout()
        },
        GLWELayout {
            base2k: (p.base2k - 1).into(),
            ..p.glwe_layout()
        },
        GLWELayout {
            rank: Rank((p.rank % 2 + 1) as u32),
            ..p.glwe_layout()
        },
    ] {
        let err = refused(&mut module.ckks_ciphertext_alloc_from_glwe_infos(&layout), &babies, &prepared);
        assert_ckks_error(
            &format!("{layout:?}"),
            &err,
            CKKSCompositionError::PreparedOperandLayoutMismatch {
                op: OP,
                dst_n: layout.n.as_usize(),
                dst_base2k: layout.base2k.as_usize(),
                dst_rank: layout.rank.as_usize(),
                prep_n: p.n,
                prep_base2k: p.base2k,
                prep_rank: p.rank,
            },
        );
    }

    let narrow = LinearTransformationBabySteps::alloc_for(module, &prepared, &alloc_ct::<_, Standard>(p, module, p.k - p.base2k));
    let err = refused(&mut alloc_ct(p, module, p.k), &narrow, &prepared);
    assert_invalid_operand(
        "baby cache width",
        &err,
        OP,
        "the baby cache was prepared from a source of another width",
    );

    let wide = GLWELayout {
        base2k: 63_usize.into(),
        k: (2 * 63_usize).into(),
        ..p.glwe_layout()
    };
    let wide_lt = LinearTransformationPrepared::<BE, Standard>::alloc_prepared_from_index(module, &plan, &wide);
    let err = refused(&mut module.ckks_ciphertext_alloc_from_glwe_infos(&wide), &babies, &wide_lt);
    assert_invalid_operand("base2k 63", &err, OP, "base2k 63 > 62");

    let proxy = crate::api::ckks_plaintext_diagonal_layout(&src);
    let want = LinearTransformationPrepared::<BE, Standard>::alloc_prepared_from_index(module, &plan, &proxy);
    let mut res = LinearTransformationPrepared::<BE, Standard>::alloc_prepared_from_index(module, &plan, &proxy);
    assert_prepare_refused(
        module,
        &mut res,
        &want,
        &lt,
        "a diagonal's layout differs from the prepared transformation's",
    );
}
