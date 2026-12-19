use crate::CKKSModuleInfos;
use crate::{
    CKKSCompositionError, CKKSError, CKKSInfos, CoeffsMeta, Scale, SetCKKSInfos, SlotLayout,
    api::{CKKSAddOps, CKKSEncodingOps, LinearTransformation},
    encoding::{
        ckks_linear_transformation_encode_from_diagonals, ckks_linear_transformation_encode_into,
        ckks_linear_transformation_encode_tmp_bytes,
    },
    layouts::{
        CKKSPlaintextAlloc, CKKSPlaintextOwned, ComplexDiagonals, EvalModPlan, ckks_encode_host_constants, ckks_eval_mod_compile,
    },
    polynomial::{Basis, CKKSPolynomialEncode, Polynomial, SplitStrategy},
    shaping::ShapingUnit,
};
use poulpy_core::layouts::{Diagonals, GLWEPlaintextMeta, IntPolyInfos, LWEInfos, LinearTransformationStrategy, TorusPrecision};
use poulpy_hal::{
    AlignedBuf,
    api::{ReimNew, ScratchOwnedBorrow},
    layouts::{HostBytesBackend, Module, Standard, VecZnx},
};

use super::{
    helpers::{
        TestContextBackend, TestContextModule, TestScalar, alloc_scratch, assert_ckks_error, assert_ckks_internal,
        assert_invalid_operand, ckks_encrypt, download_pt, gen_sk, test_vector_1,
    },
    parity::helpers::{snapshot, with_scratch},
};

use crate::{test_suite::CKKSTestParams, test_suite::reference_encoder::ReferenceEncoder};

pub fn test_add_assign_pt_rejects_alignment<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: TestContextModule<BE>,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let encoder = ReferenceEncoder::<E>::new(m).unwrap();
    let (re1, im1) = test_vector_1::<F>(m);
    let sk = gen_sk(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);

    let mut ct = ckks_encrypt(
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
    ct.set_log_budget(0);
    let mut pt =
        module.ckks_plaintext_alloc_from_slots(module.ckks_max_slots::<Standard>(), params.base2k.into(), params.prec().k());
    pt.set_meta(params.prec().meta());
    let before = snapshot::<BE, _, Standard>(&ct);
    let err = with_scratch::<BE, _>(0, |s| module.ckks_add_assign(&mut ct, &pt, s)).unwrap_err();
    assert_ckks_error(
        "add_pt_alignment",
        &err,
        CKKSCompositionError::PlaintextAlignmentImpossible {
            op: "ckks_add_assign",
            ct_log_budget: 0,
            pt_log_delta: params.prec().log_delta(),
            // Alignment is checked against the plaintext's effective (meaningful)
            // precision `log_delta + log_budget`, not its physical `max_k`.
            pt_k: params.prec().log_delta() + params.prec().log_budget(),
        },
    );
    assert_eq!(
        snapshot::<BE, _, Standard>(&ct),
        before,
        "a refused ckks_add_assign wrote res"
    );
}

/// `ckks_linear_transformation_encode_from_diagonals` rejects a zero torus width, `coeffs_meta.k = 0`, with
/// `InvalidOperand` before it allocates or writes anything: here on an empty scratch, on which encoding a diagonal
/// fails with another error.
pub fn test_linear_transformation_encode_from_diagonals_rejects_zero_k<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
{
    let slots = params.n / 2;
    let mut re = Diagonals::new(slots);
    re.set(
        poulpy_core::layouts::galois_of_rotation(0),
        vec![F::from_f64(1.0).unwrap(); slots],
    );
    let identity = ComplexDiagonals::new(re, Diagonals::new(slots));
    let err = with_scratch::<BE, _>(0, |scratch| {
        ckks_linear_transformation_encode_from_diagonals(
            module,
            params.base2k.into(),
            CoeffsMeta::from_delta_budget(0, 0),
            &identity,
            LinearTransformationStrategy::Direct,
            false,
            scratch,
        )
        .map(drop)
    })
    .unwrap_err();
    assert_ckks_error(
        "linear_transformation_encode_zero_k",
        &err.into(),
        CKKSCompositionError::InvalidOperand {
            op: "ckks_linear_transformation_encode_from_diagonals",
            reason: "the operands' torus width, k, is 0".into(),
        },
    );
}

/// `ckks_linear_transformation_encode_into` rejects a malformed strategy with an error, a transform of another
/// schedule or of another degree than the diagonals' period with `InvalidOperand`, on a replicated layout a period
/// past their degree, and a scale above the diagonals whose entries pass their limbs with
/// `PlaintextCoefficientOverflow`, all before any write, and refills a transform with the bits
/// `ckks_linear_transformation_encode_from_diagonals` encodes. The allocating encoder rejects a `CoeffsMeta` whose
/// scale exceeds its `k` with `LimbReallocationShrinksBelowMetadata`, and one whose coefficients pass its limbs with
/// the quantizer's `PlaintextCoefficientOverflow`, through its context.
pub fn test_linear_transformation_encode_into<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
{
    let slots = params.n / 2;
    let map = |indexes: &[i64], value: f64| {
        let mut re = Diagonals::new(slots);
        for &index in indexes {
            re.set(
                poulpy_core::layouts::galois_of_rotation(index),
                vec![F::from_f64(value).unwrap(); slots],
            );
        }
        ComplexDiagonals::new(re, Diagonals::new(slots))
    };
    let digits = |lt: &LinearTransformation<CKKSPlaintextOwned<BE, Standard>>| -> Vec<(VecZnx<AlignedBuf, i64, Standard>, GLWEPlaintextMeta)> {
        lt.giant_steps
            .iter()
            .flat_map(|gs| &gs.diagonals)
            .map(|d| (download_pt::<BE, Standard>(&d.plaintext).inner.data().clone(), d.plaintext.meta()))
            .collect()
    };
    // At the fewest limbs that hold the entries, which a scale within `i128` passes.
    let prec = params.prec();
    let coeffs_meta = CoeffsMeta {
        k: ((prec.log_delta() + 3).div_ceil(params.base2k) * params.base2k).into(),
        ..prec.into()
    };
    let strategy = LinearTransformationStrategy::Bsgs { giant_step: 2 };
    let (ones, twos) = (map(&[0, 1, 2, 3], 1.0), map(&[0, 1, 2, 3], 2.0));
    let bytes = |diagonals: &ComplexDiagonals<F>| {
        ckks_linear_transformation_encode_tmp_bytes::<BE, _, F, Standard>(module, diagonals.period())
    };
    let encode = |diagonals: &ComplexDiagonals<F>, coeffs_meta: CoeffsMeta| {
        with_scratch::<BE, _>(bytes(diagonals), |scratch| {
            ckks_linear_transformation_encode_from_diagonals(
                module,
                params.base2k.into(),
                coeffs_meta,
                diagonals,
                strategy,
                false,
                scratch,
            )
        })
    };

    let mut lt = encode(&ones, coeffs_meta).unwrap();
    let before = digits(&lt);
    let other = map(&[0, 1, 2], 2.0);
    let err = with_scratch::<BE, _>(0, |scratch| {
        ckks_linear_transformation_encode_into(module, &mut lt, coeffs_meta.meta, &other, strategy, scratch)
    })
    .unwrap_err();
    assert_ckks_error(
        "linear_transformation_encode_into",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_linear_transformation_encode_into",
            reason: "the transform's schedule is not the diagonals'".into(),
        },
    );
    assert_eq!(digits(&lt), before, "a rejected schedule wrote the transform");
    let zero_giant_step = LinearTransformationStrategy::Bsgs { giant_step: 0 };
    let err = with_scratch::<BE, _>(0, |scratch| {
        ckks_linear_transformation_encode_into(module, &mut lt, coeffs_meta.meta, &twos, zero_giant_step, scratch)
    })
    .unwrap_err();
    assert_ckks_error(
        "a zero giant step",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_linear_transformation_encode_into",
            reason: "linear-transformation giant step must be non-zero".into(),
        },
    );
    assert_eq!(digits(&lt), before, "a rejected encoding wrote the transform");
    // The transform of diagonals of `slots` slots, above the degree of diagonals stored at a period of 2.
    let mut short_re = Diagonals::new(slots);
    for index in 0..4 {
        short_re.set(poulpy_core::layouts::galois_of_rotation(index), vec![F::one(), F::zero()]);
    }
    let short = ComplexDiagonals::new(short_re, Diagonals::new(slots));
    let mut wide = encode(&ones, coeffs_meta).unwrap();
    let wide_before = digits(&wide);
    let err = with_scratch::<BE, _>(0, |scratch| {
        ckks_linear_transformation_encode_into(module, &mut wide, coeffs_meta.meta, &short, strategy, scratch)
    })
    .unwrap_err();
    assert_ckks_error(
        "a transform above the period's degree",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_linear_transformation_encode_into",
            reason: "the transform's diagonals are not of the degree of the diagonals' period".into(),
        },
    );
    assert_eq!(digits(&wide), wide_before, "a rejected degree wrote the transform");
    // On a replicated layout, a period past the degree of the diagonals, before any write.
    let mut periodic = encode(&short, coeffs_meta).unwrap();
    let periodic_before = digits(&periodic);
    let wide_period = GLWEPlaintextMeta {
        slot_layout: SlotLayout::Replicated(ShapingUnit::U32_45.layout(1).unwrap()),
        ..coeffs_meta.meta
    };
    let err = with_scratch::<BE, _>(0, |scratch| {
        ckks_linear_transformation_encode_into(module, &mut periodic, wide_period, &short, strategy, scratch)
    })
    .unwrap_err();
    assert_invalid_operand(
        "a period past the diagonals",
        &err,
        "ckks_linear_transformation_encode_into",
        "needs a multiple of",
    );
    assert_eq!(digits(&periodic), periodic_before, "a rejected encoding wrote the transform");
    // A scale above the diagonals whose entries pass their limbs, before any write.
    let encoded_k = periodic.first_diagonal_plaintext().unwrap().encoded_k().as_usize();
    let too_fine = GLWEPlaintextMeta {
        scale: Scale::Log(encoded_k + 1),
        ..coeffs_meta.meta
    };
    let err = with_scratch::<BE, _>(0, |scratch| {
        ckks_linear_transformation_encode_into(module, &mut periodic, too_fine, &short, strategy, scratch)
    })
    .unwrap_err();
    assert_ckks_error(
        "a scale past the diagonals",
        &err,
        CKKSCompositionError::PlaintextCoefficientOverflow {
            op: "ckks_linear_transformation_encode_into",
            encoded_k,
        },
    );
    assert_eq!(digits(&periodic), periodic_before, "a rejected scale wrote the transform");

    let changed = GLWEPlaintextMeta {
        scale: Scale::Log(coeffs_meta.log_delta() - 1),
        ..coeffs_meta.meta
    };
    let err = with_scratch::<BE, _>(bytes(&twos) - 1, |scratch| {
        ckks_linear_transformation_encode_into(module, &mut lt, changed, &twos, strategy, scratch)
    })
    .unwrap_err();
    assert_ckks_internal(
        "short scratch",
        &err,
        "ckks_linear_transformation_encode_into needs a scratch arena",
    );
    assert!(digits(&lt) == before, "short scratch changed the transform");

    with_scratch::<BE, _>(bytes(&twos), |scratch| {
        ckks_linear_transformation_encode_into(module, &mut lt, coeffs_meta.meta, &twos, strategy, scratch)
    })
    .unwrap();
    let want = encode(&twos, coeffs_meta).unwrap();
    assert_eq!(digits(&lt), digits(&want), "encoding again does not refill the transform");

    let base2k = params.base2k;
    let narrow = CoeffsMeta {
        k: TorusPrecision(1),
        ..coeffs_meta
    };
    let err: CKKSError = encode(&ones, narrow).map(drop).unwrap_err().into();
    assert_ckks_error(
        "a scale above k",
        &err,
        CKKSCompositionError::LimbReallocationShrinksBelowMetadata {
            max_k: base2k,
            log_delta: coeffs_meta.log_delta(),
            base2k,
            requested_limbs: 1,
        },
    );
    // Entries of one at a scale of one limb: coefficients of `2^base2k`.
    let one_limb = CoeffsMeta {
        k: base2k.into(),
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(base2k),
            ..coeffs_meta.meta
        },
        ..coeffs_meta
    };
    let err: CKKSError = encode(&ones, one_limb).map(drop).unwrap_err().into();
    assert_ckks_error(
        "a coefficient past one limb",
        &err,
        CKKSCompositionError::PlaintextCoefficientOverflow {
            op: "ckks_linear_transformation_encode_from_diagonals",
            encoded_k: base2k,
        },
    );
}

/// `ckks_encode_host_constants` rejects a scale above `coeff_meta.k` with `LimbReallocationShrinksBelowMetadata`, and a
/// constant whose coefficient passes the limbs of `coeff_meta.k` with `PlaintextCoefficientOverflow`.
pub fn test_encode_host_constants_rejects_narrow_k<BE, F, E>(
    params: CKKSTestParams,
    _module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
{
    let base2k = params.base2k;
    let one_limb = |log_delta: usize| CoeffsMeta {
        k: base2k.into(),
        ..CoeffsMeta::from_delta_budget(log_delta, 0)
    };
    let encode = |coeff_meta: CoeffsMeta| -> CKKSError {
        ckks_encode_host_constants::<F, Standard>(host_module, base2k.into(), coeff_meta, &[F::one()])
            .map(drop)
            .unwrap_err()
            .into()
    };
    assert_ckks_error(
        "a scale above k",
        &encode(one_limb(base2k + 1)),
        CKKSCompositionError::LimbReallocationShrinksBelowMetadata {
            max_k: base2k,
            log_delta: base2k + 1,
            base2k,
            requested_limbs: 1,
        },
    );
    // A constant of one at a scale of one limb: the coefficient `2^base2k`.
    assert_ckks_error(
        "a coefficient past one limb",
        &encode(one_limb(base2k)),
        CKKSCompositionError::PlaintextCoefficientOverflow {
            op: "ckks_encode_host_constants",
            encoded_k: base2k,
        },
    );
}

/// `CKKSPolynomialEncode::encode_bsgs_with`, `encode_bsgs_folded_with` and `ckks_eval_mod_compile` reject a zero torus width,
/// `coeff_meta.k = 0`, with `InvalidOperand` before they allocate anything: here on an odd polynomial the encoders
/// would otherwise encode, panicking on the first baby step, and on an empty scratch for `ckks_eval_mod_compile`.
pub fn test_encode_bsgs_with_rejects_zero_k<BE, F, E>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    Module<BE>: TestContextModule<BE> + CKKSEncodingOps<BE, F, Standard>,
    F: TestScalar,
    E: ReimNew<F>,
{
    // x + x³: odd, so the folded entry folds it.
    let poly = Polynomial::new(Basis::Monomial, vec![F::zero(), F::one(), F::zero(), F::one()]);
    let base2k = params.base2k.into();
    let zero_k = CoeffsMeta::from_delta_budget(0, 0);
    let split = SplitStrategy::MinDepth;
    let with = poly
        .encode_bsgs_with::<Standard>(host_module, base2k, zero_k, split)
        .map(drop);
    let folded = poly
        .encode_bsgs_folded_with::<Standard>(host_module, base2k, zero_k, split)
        .map(drop);
    let plan = EvalModPlan::complex_exponential(4, 2, 0, split, zero_k, params.prec().log_delta());
    let eval_mod = with_scratch::<BE, _>(0, |scratch| {
        ckks_eval_mod_compile::<BE, F, Standard>(base2k, plan, module, scratch).map(drop)
    });
    for (op, res) in [
        ("encode_bsgs_with", with),
        ("encode_bsgs_folded_with", folded),
        ("ckks_eval_mod_compile", eval_mod),
    ] {
        assert_ckks_error(
            op,
            &res.unwrap_err().into(),
            CKKSCompositionError::InvalidOperand {
                op,
                reason: "the operands' torus width, k, is 0".into(),
            },
        );
    }
}
