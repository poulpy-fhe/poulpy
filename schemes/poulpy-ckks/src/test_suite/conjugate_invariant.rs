use crate::{Scale, ckks_log_delta};
use poulpy_core::layouts::GLWEPlaintextInfos;
use poulpy_core::layouts::PlainRing;
use poulpy_hal::layouts::{Backend, ZnxView};
use std::collections::HashMap;

use crate::{
    CKKSCompositionError, CKKSInfos, CKKSLayout, CoeffsMeta, GLWEPlaintextMeta, ReplicatedLayout, SetCKKSInfos, SlotLayout,
    SlotsKind,
    api::{
        CKKSAddOps, CKKSCIRingMapOps, CKKSCopyOps, CKKSDecryptOps, CKKSEncodingHostOps, CKKSEncodingOps, CKKSEncodingScalar,
        CKKSEvalModOps, CKKSFoldLayoutOps, CKKSFoldOps, CKKSInnerSumOps, CKKSLinearTransformationOps, CKKSModuleInfos,
        CKKSMulOps, CKKSNegOps, CKKSPolynomialEvaluationOps, CKKSPow2Ops, CKKSRotateOps, CKKSSubOps,
        LinearTransformationPrepared,
    },
    layouts::{
        CKKSCiphertextAlloc, CKKSFoldKeysLayout, CKKSPlaintextAlloc, RingSwitchKeys,
        eval_mod::{EvalMod, EvalModPlan, EvalModType, ckks_eval_mod_compile},
    },
    polynomial::SplitStrategy,
    shaping::product_depth,
};
use poulpy_core::{
    GLWECIKeyEncryptSk, GLWECITrace,
    api::{GLWECIKeyPreparedFactory, GLWESecretCIEmbed, GLWESecretPreparedFactory},
    layouts::{
        GGLWEInfos, GLWEAutomorphismKeyPrepared, GLWECIEmbedKeyPrepared, GLWECITraceKeyPrepared, GLWEInfos, GLWELayout,
        GLWESecretAlloc, LWEInfos,
    },
};
use poulpy_hal::{
    api::ScratchOwnedBorrow,
    layouts::{ConjugateInvariant, HostBytesBackend, HostDataMut, HostDataRef, Module, Standard},
};

use super::{
    CKKSTestParams,
    eval_mod::compact_cosine_plan,
    fold::{decrypt_coeffs, folded_message, message},
    helpers::{
        TestContextBackend, TestContextModule, TestContextSharedModule, alloc_ct, alloc_scratch, assert_ckks_error,
        assert_ckks_internal, assert_invalid_operand, assert_precision, ckks_decrypt_with_prec, ckks_encrypt_coeffs,
        ckks_encrypt_pt, gen_atk, gen_ci_keys, gen_sk_with_raw, gen_tsk, next_test_seed, precision_at, precision_stats,
        pt_self_into_tmp_bytes,
    },
    parity::helpers::{fixture_ciphertext, snapshot, with_scratch},
};
use crate::encoding::ckks_linear_transformation_encode_from_diagonals;
use poulpy_hal::api::CnvPVecAlloc;

pub fn test_conjugate_invariant_leveled<BE>(
    mut params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + CKKSEncodingHostOps<BE, f64, ConjugateInvariant>
        + CKKSLinearTransformationOps<BE, ConjugateInvariant>
        + CKKSPolynomialEvaluationOps<BE, ConjugateInvariant>
        + CnvPVecAlloc<BE>,
{
    params.prec_meta.slots = SlotsKind::Real;
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&params, module, &sk_raw, &mut scratch.borrow());
    let slots = params.n;
    let re1 = (0..slots).map(|i| (i as f64 + 1.0) / 521.0).collect::<Vec<_>>();
    let re2 = (0..slots).map(|i| (slots - i) as f64 / 389.0).collect::<Vec<_>>();
    let im = vec![0.0; slots];

    let mut pt1 = module.ckks_plaintext_alloc_from_slots(
        module.ckks_max_slots::<ConjugateInvariant>(),
        params.base2k.into(),
        params.prec().k(),
    );
    pt1.set_meta(params.prec().meta());
    module
        .ckks_encode_slots_host_into(&mut pt1, &re1, &im, &mut scratch.borrow())
        .unwrap();
    let ct1 = ckks_encrypt_pt(
        &params,
        module,
        &sk,
        params.k,
        &pt1.to_host_owned::<BE>(),
        &mut scratch.borrow(),
    );

    let mut pt2 = module.ckks_plaintext_alloc_from_slots(
        module.ckks_max_slots::<ConjugateInvariant>(),
        params.base2k.into(),
        params.prec().k(),
    );
    pt2.set_meta(params.prec().meta());
    module
        .ckks_encode_slots_host_into(&mut pt2, &re2, &im, &mut scratch.borrow())
        .unwrap();
    let ct2 = ckks_encrypt_pt(
        &params,
        module,
        &sk,
        params.k,
        &pt2.to_host_owned::<BE>(),
        &mut scratch.borrow(),
    );

    let mut decrypted = module.ckks_plaintext_alloc_from_slots(
        module.ckks_max_slots::<ConjugateInvariant>(),
        params.base2k.into(),
        params.prec().k(),
    );
    let mut got_re = vec![0.0; slots];
    let mut got_im = vec![0.0; slots];
    macro_rules! assert_output {
        ($ct:expr, $want:expr) => {{
            decrypted.set_meta(params.prec().meta());
            module.ckks_decrypt(&mut decrypted, $ct, &sk, &mut scratch.borrow()).unwrap();
            module
                .ckks_decode_slots_host_into(&decrypted, &mut got_re, &mut got_im, &mut scratch.borrow())
                .unwrap();
            assert_reim_close(&got_re, &got_im, $want);
            assert_eq!($ct.slots(), SlotsKind::Real);
        }};
    }
    assert_output!(&ct1, &re1);

    let mut sum = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_add_tmp_bytes(sum.max_size()), |s| {
        module.ckks_add_into(&mut sum, &ct1, &ct2, s)
    })
    .unwrap();
    let want_sum = re1.iter().zip(&re2).map(|(a, b)| a + b).collect::<Vec<_>>();
    assert_output!(&sum, &want_sum);

    let mut difference = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_sub_tmp_bytes(difference.max_size()), |s| {
        module.ckks_sub_into(&mut difference, &ct1, &ct2, s)
    })
    .unwrap();
    let want_difference = re1.iter().zip(&re2).map(|(a, b)| a - b).collect::<Vec<_>>();
    assert_output!(&difference, &want_difference);

    let mut negated = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_neg_tmp_bytes(negated.max_size()), |s| {
        module.ckks_neg_into(&mut negated, &ct1, s)
    })
    .unwrap();
    let want_negated = re1.iter().map(|value| -value).collect::<Vec<_>>();
    assert_output!(&negated, &want_negated);

    let mut copied = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_copy_tmp_bytes(&copied, &ct1), |s| {
        module.ckks_copy(&mut copied, &ct1, s)
    })
    .unwrap();
    assert_output!(&copied, &re1);

    let mut add_plaintext = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_add_tmp_bytes(add_plaintext.max_size()), |s| {
        module.ckks_add_into(&mut add_plaintext, &ct1, &pt2, s)
    })
    .unwrap();
    assert_output!(&add_plaintext, &want_sum);

    let mut multiply_plaintext = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_mul_pt_tmp_bytes(&multiply_plaintext, &ct1, &pt2), |s| {
        module.ckks_mul_pt_into(&mut multiply_plaintext, &ct1, &pt2, s)
    })
    .unwrap();
    let want_product = re1.iter().zip(&re2).map(|(a, b)| a * b).collect::<Vec<_>>();
    assert_output!(&multiply_plaintext, &want_product);

    let mut product = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_mul_tmp_bytes(&product, &ct1, &ct2, &tsk), |s| {
        module.ckks_mul_into(&mut product, &ct1, &ct2, &tsk, s)
    })
    .unwrap();
    assert_output!(&product, &want_product);

    let mut square = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_square_tmp_bytes(&square, &ct1, &tsk), |s| {
        module.ckks_square_into(&mut square, &ct1, &tsk, s)
    })
    .unwrap();
    let want_square = re1.iter().map(|value| value * value).collect::<Vec<_>>();
    assert_output!(&square, &want_square);

    let mut scaled = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_mul_pow2_tmp_bytes(scaled.max_size()), |s| {
        module.ckks_mul_pow2_into(2, &mut scaled, &ct1, s)
    })
    .unwrap();
    let want_scaled = re1.iter().map(|value| 4.0 * value).collect::<Vec<_>>();
    assert_output!(&scaled, &want_scaled);

    let rotations = [
        3,
        -2,
        (slots / 2) as i64,
        slots as i64 + 3,
        -(slots as i64) - 2,
        i64::MIN + 1,
        i64::MAX,
    ];
    let mut keys = HashMap::new();
    for rotation in rotations {
        let p = module.ckks_galois_element::<ConjugateInvariant>(rotation);
        keys.insert(p, gen_atk(&params, module, p, &sk_raw, &mut scratch.borrow()));
    }
    for rotation in rotations {
        let mut rotated = alloc_ct(&params, module, params.k);
        with_scratch::<BE, _>(module.ckks_rotate_tmp_bytes(&ct1, &params.atk_layout()), |s| {
            module.ckks_rotate_into(rotation, &mut rotated, &ct1, &keys, s)
        })
        .unwrap();
        let want = (0..slots)
            .map(|i| re1[(i + rotation.rem_euclid(slots as i64) as usize) % slots])
            .collect::<Vec<_>>();
        assert_output!(&rotated, &want);
        let mut assigned = ct1.clone();
        with_scratch::<BE, _>(module.ckks_rotate_tmp_bytes(&assigned, &params.atk_layout()), |s| {
            module.ckks_rotate_assign(rotation, &mut assigned, &keys, s)
        })
        .unwrap();
        assert_output!(&assigned, &want);
    }

    let empty = HashMap::<i64, GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, ConjugateInvariant>>::new();
    let rotation_bytes = module.ckks_rotate_tmp_bytes(&ct1, &params.atk_layout());
    for rotation in [0, slots as i64, -(slots as i64), i64::MIN] {
        let mut rotated = ct1.clone();
        with_scratch::<BE, _>(rotation_bytes, |s| {
            module.ckks_rotate_into(rotation, &mut rotated, &ct1, &empty, s)
        })
        .unwrap();
        with_scratch::<BE, _>(rotation_bytes, |s| {
            module.ckks_rotate_assign(rotation, &mut rotated, &empty, s)
        })
        .unwrap();
        assert_output!(&rotated, &re1);
    }
    let mut narrowed = alloc_ct(&params, module, params.k - params.base2k);
    with_scratch::<BE, _>(rotation_bytes, |s| {
        module.ckks_rotate_into(slots as i64, &mut narrowed, &ct1, &empty, s)
    })
    .unwrap();
    assert_eq!(narrowed.log_budget(), ct1.log_budget() - params.base2k);
    assert_eq!(narrowed.meta(), ct1.meta());
    assert_output!(&narrowed, &re1);
    let mut exhausted = alloc_ct(&params, module, ct1.log_delta() - 1);
    let exhausted_before = exhausted.clone();
    let err = with_scratch::<BE, _>(0, |s| module.ckks_rotate_into(0, &mut exhausted, &ct1, &empty, s)).unwrap_err();
    assert!(
        matches!(
            err.composition(),
            Some(CKKSCompositionError::InsufficientHomomorphicCapacity { op: "ckks_copy", .. })
        ),
        "identity rotation into a destination below the scale: {err}"
    );
    assert_eq!(exhausted.meta(), exhausted_before.meta());
    assert_eq!(exhausted.k(), exhausted_before.k());
    assert_eq!(exhausted.data(), exhausted_before.data());

    let pt_slots = slots / 4;
    let mut pt = module.ckks_plaintext_alloc_from_slots(pt_slots, params.base2k.into(), params.prec().k());
    pt.set_meta(params.prec().meta());
    module
        .ckks_encode_slots_host_into(&mut pt, &re2[..pt_slots], &im[..pt_slots], &mut scratch.arena())
        .unwrap();
    let ct2 = ckks_encrypt_pt(
        &params,
        module,
        &sk,
        params.k,
        &pt.to_host_owned::<BE>(),
        &mut scratch.arena(),
    );
    let want2 = (0..slots).map(|i| re2[i % pt_slots]).collect::<Vec<_>>();
    assert_output!(&ct2, &want2);
    let mut mixed = alloc_ct(&params, module, params.k);
    with_scratch::<BE, _>(module.ckks_mul_pt_tmp_bytes(&mixed, &ct1, &pt), |s| {
        module.ckks_mul_pt_into(&mut mixed, &ct1, &pt, s)
    })
    .unwrap();
    let mixed_want = (0..slots).map(|i| re1[i] * want2[i]).collect::<Vec<_>>();
    assert_output!(&mixed, &mixed_want);

    use crate::polynomial::{Basis, CKKSPolynomialEncode, Polynomial};
    for basis in [Basis::Monomial, Basis::Chebyshev] {
        let poly = Polynomial::new(basis, vec![0.125f64, 0.25, 0.125, -0.0625]);
        let host_poly = poly
            .encode_bsgs(host_module, params.base2k.into(), params.prec().into())
            .unwrap();
        let encoded = host_poly.map_baby_steps_ref(|pt| super::helpers::upload_pt(module, pt));
        let mut result = alloc_ct(&params, module, params.k);
        let bytes = module.ckks_eval_poly_tmp_bytes(&result, &ct1, &encoded, &params.tsk_layout());
        with_scratch::<BE, _>(bytes, |s| module.ckks_eval_poly(&mut result, &ct1, &encoded, &tsk, s)).unwrap();
        let want = re1
            .iter()
            .map(|&x| match basis {
                Basis::Monomial => 0.125 + 0.25 * x + 0.125 * x * x - 0.0625 * x * x * x,
                Basis::Chebyshev => 0.125 + 0.25 * x + 0.125 * (2.0 * x * x - 1.0) - 0.0625 * (4.0 * x * x * x - 3.0 * x),
            })
            .collect::<Vec<_>>();
        assert_output!(&result, &want);
    }

    use crate::layouts::ComplexDiagonals;
    use poulpy_core::layouts::{Diagonals, Evaluate, LinearTransformationStrategy};
    use poulpy_hal::layouts::CyclotomicOrder;
    for diagonal_slots in [slots, pt_slots] {
        let mut re = Diagonals::new(diagonal_slots);
        for d in [0, 1, 3, 5] {
            re.set(
                poulpy_core::layouts::galois_of_rotation(d),
                (0..diagonal_slots).map(|i| ((i + d as usize) % 7) as f64 / 16.0).collect(),
            );
        }
        let diagonals = ComplexDiagonals::new(re, Diagonals::new(diagonal_slots));
        let mut complex = diagonals.clone();
        complex
            .im
            .set(poulpy_core::layouts::galois_of_rotation(0), vec![0.25; diagonal_slots]);
        let err = with_scratch::<BE, _>(0, |s| {
            ckks_linear_transformation_encode_from_diagonals(
                module,
                params.base2k.into(),
                params.prec().into(),
                &complex,
                LinearTransformationStrategy::Direct,
                false,
                s,
            )
            .map(drop)
        })
        .unwrap_err();
        assert_ckks_error(
            "complex diagonals on the invariant ring",
            &crate::CKKSError::from(err),
            CKKSCompositionError::InvalidOperand {
                op: "ckks_linear_transformation_encode_from_diagonals",
                reason: "complex linear-transformation diagonals cannot be encoded into real slots".into(),
            },
        );
        for strategy in [
            LinearTransformationStrategy::Direct,
            LinearTransformationStrategy::Bsgs { giant_step: 2 },
        ] {
            let lt = ckks_linear_transformation_encode_from_diagonals(
                module,
                params.base2k.into(),
                params.prec().into(),
                &diagonals,
                strategy,
                false,
                &mut scratch.arena(),
            )
            .unwrap();
            let mut keys = HashMap::new();
            for p in lt.galois_elements(module.cyclotomic_order::<ConjugateInvariant>()) {
                keys.entry(p)
                    .or_insert_with(|| gen_atk(&params, module, p, &sk_raw, &mut scratch.arena()));
            }
            let input = if diagonal_slots == slots { &ct1 } else { &ct2 };
            let values = if diagonal_slots == slots { &re1[..] } else { &re2[..pt_slots] };
            let (want, _) = diagonals.evaluate((values, &im[..diagonal_slots]), strategy, &PlainRing);
            let want = (0..slots).map(|i| want[i % diagonal_slots]).collect::<Vec<_>>();
            let mut result = alloc_ct(&params, module, params.k);
            let streamed_bytes = pt_self_into_tmp_bytes(module, true, input, &lt.index(), &params.atk_layout());
            with_scratch::<BE, _>(streamed_bytes, |s| {
                module.ckks_linear_transformation_eval_self_into(&mut result, input, &lt, &keys, s)
            })
            .unwrap();
            assert_output!(&result, &want);
            let first = lt.first_diagonal_plaintext().unwrap();
            let mut prepared =
                LinearTransformationPrepared::<BE, ConjugateInvariant>::alloc_prepared_from_index(module, &lt.index(), first);
            let prepare_bytes = module.ckks_linear_transformation_rhs_prepare_tmp_bytes(first);
            with_scratch::<BE, _>(prepare_bytes, |s| {
                module.ckks_linear_transformation_rhs_prepare(&mut prepared, &lt, s)
            })
            .unwrap();
            let resident_bytes = pt_self_into_tmp_bytes(module, false, input, &lt.index(), &params.atk_layout());
            with_scratch::<BE, _>(resident_bytes, |s| {
                module.ckks_linear_transformation_eval_self_into(&mut result, input, &prepared, &keys, s)
            })
            .unwrap();
            assert_output!(&result, &want);
        }
    }
}

/// Inner sums, means and replicates of the invariant ring's real slots decode to their cleartext sums, the keys being
/// those of their Galois queries, and each `_assign` form equals its out-of-place form, each on exactly its query.
pub fn test_conjugate_invariant_inner_sum<BE>(
    mut params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant> + CKKSEncodingHostOps<BE, f64, ConjugateInvariant>,
{
    params.prec_meta.slots = SlotsKind::Real;
    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [0u8; 32]);
    let mut scratch = alloc_scratch(&params, module);
    let slots = params.n;
    let re = (0..slots).map(|i| (i as f64 + 1.0) / 521.0).collect::<Vec<_>>();
    let im = vec![0.0; slots];
    let mut pt = module.ckks_plaintext_alloc_from_slots(
        module.ckks_max_slots::<ConjugateInvariant>(),
        params.base2k.into(),
        params.prec().k(),
    );
    pt.set_meta(params.prec().meta());
    module
        .ckks_encode_slots_host_into(&mut pt, &re, &im, &mut scratch.borrow())
        .unwrap();
    let ct = ckks_encrypt_pt(
        &params,
        module,
        &sk,
        params.k,
        &pt.to_host_owned::<BE>(),
        &mut scratch.borrow(),
    );

    let log_count = 2;
    let windows = [(0, log_count), (slots.ilog2() as usize - log_count, log_count)];
    let mut keys = HashMap::new();
    for (log_batch, log_count) in windows {
        let inner = module.ckks_inner_sum_galois_elements(ct.n(), log_batch, log_count);
        for p in inner
            .into_iter()
            .chain(module.ckks_replicate_galois_elements(ct.n(), log_batch, log_count))
        {
            keys.entry(p)
                .or_insert_with(|| gen_atk(&params, module, p, &sk_raw, &mut scratch.borrow()));
        }
    }
    let atk = params.atk_layout();
    let mut decrypted = module.ckks_plaintext_alloc_from_slots(
        module.ckks_max_slots::<ConjugateInvariant>(),
        params.base2k.into(),
        params.prec().k(),
    );
    let (mut got_re, mut got_im) = (vec![0.0; slots], vec![0.0; slots]);
    for (log_batch, log_count) in windows {
        for (replicate, normalize) in [(false, false), (false, true), (true, false)] {
            let label = format!("log_batch={log_batch} replicate={replicate} normalize={normalize}");
            let sign = if replicate { -1 } else { 1 };
            let scale = if normalize { 1.0 / (1 << log_count) as f64 } else { 1.0 };
            let want = (0..slots as i64)
                .map(|i| {
                    let sum: f64 = (0..1i64 << log_count)
                        .map(|j| re[(i + sign * (j << log_batch)).rem_euclid(slots as i64) as usize])
                        .sum();
                    scale * sum
                })
                .collect::<Vec<_>>();

            let mut res = alloc_ct(&params, module, params.k);
            with_scratch::<BE, _>(module.ckks_inner_sum_tmp_bytes(&res, &ct, &atk), |s| {
                if replicate {
                    module.ckks_replicate(log_batch, log_count, &mut res, &ct, &keys, s)
                } else {
                    module.ckks_inner_sum(log_batch, log_count, normalize, &mut res, &ct, &keys, s)
                }
            })
            .unwrap();
            decrypted.set_meta(params.prec().meta());
            module.ckks_decrypt(&mut decrypted, &res, &sk, &mut scratch.borrow()).unwrap();
            module
                .ckks_decode_slots_host_into(&decrypted, &mut got_re, &mut got_im, &mut scratch.borrow())
                .unwrap();
            assert_reim_close(&got_re, &got_im, &want);
            assert_eq!(res.slots(), SlotsKind::Real, "{label}: slot kind");

            let mut assigned = ct.clone();
            with_scratch::<BE, _>(module.ckks_inner_sum_tmp_bytes(&assigned, &assigned, &atk), |s| {
                if replicate {
                    module.ckks_replicate_assign(log_batch, log_count, &mut assigned, &keys, s)
                } else {
                    module.ckks_inner_sum_assign(log_batch, log_count, normalize, &mut assigned, &keys, s)
                }
            })
            .unwrap();
            assert!(
                snapshot::<BE, _, ConjugateInvariant>(&assigned) == snapshot::<BE, _, ConjugateInvariant>(&res),
                "{label}: in place differs from out of place"
            );
        }
    }
}

fn assert_reim_close(re: &[f64], im: &[f64], want: &[f64]) {
    for (actual, expected) in re.iter().zip(want) {
        assert!((actual - expected).abs() < 1e-5, "actual={actual}, expected={expected}");
    }
    assert!(im.iter().all(|&value| value == 0.0));
}

pub fn test_conjugate_invariant_encoding<BE, F>(module: &Module<BE>, log_delta: usize, tolerance: f64)
where
    BE: TestContextBackend,
    F: CKKSEncodingScalar,
    Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F, ConjugateInvariant>,
{
    use crate::{GLWEPlaintextMeta, api::CKKSEncodingOps, layouts::CKKSEncodingBuffer};
    use poulpy_hal::AlignedBuf;

    assert_eq!(module.ckks_max_slots::<ConjugateInvariant>(), module.n());
    for log_slots in 0..=module.n().ilog2() {
        let slots = 1usize << log_slots;
        let reim_bytes = module.ckks_encoding_host_tmp_bytes(slots);
        let re = (0..slots)
            .map(|i| F::from_f64(((17 * i + 3) % 31) as f64 / 37.0).unwrap())
            .collect::<Vec<_>>();
        let im = vec![F::from_f64(0.25).unwrap(); slots];
        if slots >= BE::MIN_DEGREE {
            let mut pt = module.ckks_plaintext_alloc_from_slots(slots, 19usize.into(), (log_delta + 36).into());
            pt.set_meta(GLWEPlaintextMeta {
                scale: Scale::Log(log_delta),
                slots: SlotsKind::Complex,
                log_sparsity: 0,
                slot_layout: SlotLayout::Full,
            });
            with_scratch::<BE, _>(reim_bytes, |s| module.ckks_encode_slots_host_into(&mut pt, &re, &im, s)).unwrap();
            assert_eq!(pt.slots(), SlotsKind::Real);
            let mut got_re = vec![F::zero(); slots];
            let mut got_im = vec![F::one(); slots];
            with_scratch::<BE, _>(reim_bytes, |s| {
                module.ckks_decode_slots_host_into(&pt, &mut got_re, &mut got_im, s)
            })
            .unwrap();
            for (got, expected) in got_re.iter().zip(&re) {
                assert!((*got - *expected).abs().to_f64().unwrap() < tolerance);
            }
            assert!(got_im.iter().all(|&value| value == F::zero()));

            let mut coefficients = vec![F::zero(); slots];
            // A coefficient adapter stages one value per coefficient, half a slot adapter's planar buffer.
            let coeffs_bytes = CKKSEncodingBuffer::<<BE as Backend>::OwnedBuf, F>::bytes_of(slots);
            with_scratch::<BE, _>(coeffs_bytes, |s| {
                module.ckks_decode_coeffs_host_into(&pt, &mut coefficients, s)
            })
            .unwrap();
            let mut power = 1usize;
            for value in &re {
                let expected = coefficients[0].to_f64().unwrap()
                    + coefficients
                        .iter()
                        .enumerate()
                        .skip(1)
                        .map(|(j, c)| {
                            2.0 * c.to_f64().unwrap() * (std::f64::consts::TAU * (power * j) as f64 / (4 * slots) as f64).cos()
                        })
                        .sum::<f64>();
                assert!((value.to_f64().unwrap() - expected).abs() < 1e-8);
                power = (power * 5) % (4 * slots);
            }

            let mut raw = module.ckks_plaintext_alloc(pt.n(), pt.base2k(), pt.k());
            raw.set_meta(pt.meta());
            with_scratch::<BE, _>(coeffs_bytes, |s| {
                module.ckks_encode_coeffs_host_into(&mut raw, &coefficients, s)
            })
            .unwrap();
            with_scratch::<BE, _>(reim_bytes, |s| {
                module.ckks_decode_slots_host_into(&raw, &mut got_re, &mut got_im, s)
            })
            .unwrap();
            for (got, expected) in got_re.iter().zip(&re) {
                assert!((*got - *expected).abs().to_f64().unwrap() < tolerance);
            }
        }
        let mut values = CKKSEncodingBuffer::<AlignedBuf, F>::from_host::<BE>(&re.iter().chain(&im).copied().collect::<Vec<_>>());
        module.ckks_encoding_buffer_slots_to_coeffs_assign(&mut values).unwrap();
        module.ckks_encoding_buffer_coeffs_to_slots_assign(&mut values).unwrap();
        let values = values.to_host::<BE>();
        for (got, expected) in values[..slots].iter().zip(&re) {
            assert!((*got - *expected).abs().to_f64().unwrap() < tolerance);
        }
        assert!(values[slots..].iter().all(|&value| value == F::zero()));
    }
    let mut oversized = CKKSEncodingBuffer::<AlignedBuf, F>::from_host::<BE>(&vec![F::zero(); 4 * module.n()]);
    assert!(module.ckks_encoding_buffer_slots_to_coeffs_assign(&mut oversized).is_err());
    let mut pt = module.ckks_plaintext_alloc_from_slots(
        module.ckks_max_slots::<ConjugateInvariant>(),
        19usize.into(),
        (log_delta + 36).into(),
    );
    assert!(module.ckks_encode_coeffs_into(&mut pt, &oversized).is_err());
}

/// Instantiates the conjugate-invariant encoding, ring-map, fold and leveled-operation
/// tests of one backend. CPU backends pass `observer = shaping_observer` to
/// exercise the optional shaped-rounding observer on both rings.
#[macro_export]
macro_rules! conjugate_invariant_ckks_test_suite {
    ($name:ident, $backend:ty, $params:expr $(, observer = $observer:ident)?) => {
        mod $name {
            use ::poulpy_hal::{
                api::ModuleNew,
                layouts::{ConjugateInvariant, HostBytesBackend, Module},
            };
            #[test]
            fn ckks_ci_encoding_f64() {
                let module = Module::<$backend>::new(256);
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_encoding::<$backend, f64>(&module, 40, 1e-8);
            }
            #[test]
            fn ckks_ci_encoding_quad() {
                let module = Module::<$backend>::new(256);
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_encoding::<$backend, $crate::Quad>(
                    &module, 80, 1e-20,
                );
            }
            #[test]
            fn ckks_ci_ring_map() {
                let params = $params;
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_ring_map(
                    params,
                    Module::<$backend>::new(params.n as u64),
                    Module::<$backend>::new((2 * params.n) as u64),
                );
            }
            #[test]
            fn ckks_ci_ring_map_sub_degree() {
                let params = $params;
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_ring_map(
                    params,
                    Module::<$backend>::new(params.n as u64),
                    Module::<$backend>::new((4 * params.n) as u64),
                );
            }
            #[test]
            fn ckks_ci_bootstrap_replicated() -> anyhow::Result<()> {
                let params = $params;
                $crate::test_suite::replicated::test_ckks_bootstrap_replicated_ci::<$backend>(
                    params,
                    &Module::<$backend>::new((2 * params.n) as u64),
                )
            }
            #[test]
            fn ckks_ci_fold() {
                let params = $params;
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_fold(
                    params,
                    Module::<$backend>::new(params.n as u64),
                    Module::<$backend>::new((4 * params.n) as u64),
                );
            }
            #[test]
            fn ckks_ci_eval_mod() {
                let params = $params;
                let module = Module::<$backend>::new(params.n as u64);
                let host = Module::<HostBytesBackend>::new(params.n as u64);
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_eval_mod(params, &module, &host);
            }
            #[test]
            fn ckks_ci_eval_mod_sub_degree() {
                let params = $params;
                let module = Module::<$backend>::new((2 * params.n) as u64);
                let host = Module::<HostBytesBackend>::new(params.n as u64);
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_eval_mod(params, &module, &host);
            }
            #[test]
            fn ckks_ci_inner_sum() {
                let params = $params;
                let module = Module::<$backend>::new(params.n as u64);
                let host = Module::<HostBytesBackend>::new(params.n as u64);
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_inner_sum(params, &module, &host);
            }
            // Replicated-layout and factored polynomial tests shared with the standard suites.
            macro_rules! run_shared {
                ($suite:ident, $test:ident) => {
                    #[test]
                    fn $test() -> anyhow::Result<()> {
                        let params = $params;
                        let module = Module::<$backend>::new(params.n as u64);
                        let host = Module::<HostBytesBackend>::new(params.n as u64);
                        $crate::test_suite::$suite::$test::<$backend, f64, ConjugateInvariant>(params, &module, &host)
                    }
                };
            }
            run_shared!(encoding, test_checked_encoding);
            run_shared!(replicated, test_replicated_encoding_is_shaped);
            run_shared!(replicated, test_replicated_unit_shaping_encodes_plainly);
            run_shared!(replicated, test_replicated_encryption_is_shaped);
            run_shared!(replicated, test_replicated_encoding_rejects_batch_size);
            run_shared!(replicated, test_replicated_products_are_shaped);
            run_shared!(replicated, test_replicated_units_shape_products);
            run_shared!(replicated, test_replicated_encryption_refuses_before_drawing);
            run_shared!(replicated, test_replicated_round_then_add);
            run_shared!(replicated, test_replicated_layouts_do_not_mix);
            run_shared!(replicated, test_replicated_plain_rounding_is_rejected);
            run_shared!(replicated, test_replicated_rotations_are_shaped);
            run_shared!(replicated, test_replicated_rotations_are_admissible);
            run_shared!(replicated, test_replicated_masked_constants);
            run_shared!(replicated, test_replicated_product_key_width);
            run_shared!(replicated, test_replicated_inner_sums_are_shaped);
            run_shared!(replicated, test_replicated_polynomials_are_shaped);
            run_shared!(replicated, test_replicated_polynomial_fallback_is_shaped);
            run_shared!(replicated, test_replicated_eval_mod_is_shaped);
            run_shared!(replicated, test_ckks_to_and_from_replicated);
            run_shared!(replicated, test_ckks_to_and_from_replicated_apply_matrices);
            run_shared!(replicated, test_replicated_linear_transformations_are_shaped);
            run_shared!(polynomial_evaluation, test_eval_poly_factored);
            run_shared!(
                polynomial_evaluation,
                test_eval_poly_factored_rejects_scratch_below_query
            );
            run_shared!(polynomial_evaluation, test_eval_poly_factored_rejects_input_count);
            run_shared!(polynomial_evaluation, test_eval_poly_factored_rejects_operands);
            run_shared!(
                polynomial_evaluation,
                test_factored_polynomial_encode_rejects_unencodable_constants
            );
            #[test]
            fn ckks_ci_round_error_is_shaped() {
                let params = $params;
                let module = Module::<$backend>::new(params.n as u64);
                let host = Module::<HostBytesBackend>::new(params.n as u64);
                $crate::test_suite::round::test_round_error_is_shaped_conjugate_invariant(params, &module, &host).unwrap();
            }
            $(
                #[test]
                fn $observer() {
                    let module = Module::<$backend>::new(64);
                    $crate::test_suite::round::test_shaping_observer::<_, ::poulpy_hal::layouts::Standard>(&module);
                    $crate::test_suite::round::test_shaping_observer::<_, ConjugateInvariant>(&module);
                }
            )?
            #[test]
            fn ckks_ci_leveled() {
                let params = $params;
                let module = Module::<$backend>::new(params.n as u64);
                let host = Module::<HostBytesBackend>::new(params.n as u64);
                $crate::test_suite::conjugate_invariant::test_conjugate_invariant_leveled(params, &module, &host);
            }
        }
    };
}

/// EvalMod on the conjugate-invariant ring, by the even Han–Ki fit and by the compact cosine: one ciphertext reduces
/// `n` real slots, against the ideal `sin(2π·x)/(2π)`, and the complex-exponential variant, which
/// needs complex slots, is rejected by the compiler and, built by hand, by the
/// evaluation. `module` may exceed the operands' degree `params.n`,
/// as on the module of degree `2n` of the bootstrap.
pub fn test_conjugate_invariant_eval_mod<BE>(params: CKKSTestParams, module: &Module<BE>, host_module: &Module<HostBytesBackend>)
where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + CKKSEncodingHostOps<BE, f64, ConjugateInvariant>
        + CKKSEvalModOps<BE, ConjugateInvariant>,
{
    let han_ki = EvalModPlan {
        eval_mod_type: EvalModType::CosHKEven,
        log_msg_ratio: 8,
        f_mod_degree: 30,
        f_mod_interval: 16,
        f_mod_log_interval_reduction: 3,
        f_mod_inv_degree: None,
        scaling: None,
        split_strategy: SplitStrategy::MinDepth,
        coeffs_meta: CoeffsMeta::from_delta_budget(60, params.base2k),
        f_mod_log_delta: 60,
        packed: false,
    };
    // On average on the portable FFT64 and NTT backends, 18.5 and 22.0 bits measured: half a bit of margin.
    eval_mod_case(params, module, host_module, han_ki, 40, 18.0);
    eval_mod_case(params, module, host_module, compact_cosine_plan(60), 45, 21.5);
}

/// [`test_conjugate_invariant_eval_mod`] by the plan `lit` on an input at scale `2^input_log_delta`, to
/// `required_log2_prec` bits on average.
fn eval_mod_case<BE>(
    params: CKKSTestParams,
    module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
    lit: EvalModPlan,
    input_log_delta: usize,
    required_log2_prec: f64,
) where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + CKKSEncodingHostOps<BE, f64, ConjugateInvariant>
        + CKKSEvalModOps<BE, ConjugateInvariant>,
{
    let dsize = 2;
    let params = CKKSTestParams {
        k: (lit.consumed_bits() + input_log_delta + 2 * params.base2k).next_multiple_of(dsize * params.base2k),
        hw: 192,
        prec_meta: GLWEPlaintextMeta {
            scale: Scale::Log(input_log_delta),
            slots: SlotsKind::Real,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
        prec_log_budget: 10,
        dsize,
        rank: 1,
        ..params
    };
    let compile_bytes = module.ckks_encoding_host_tmp_bytes(params.n);
    let eval_mod = with_scratch::<BE, _>(compile_bytes, |s| {
        ckks_eval_mod_compile::<BE, f64, ConjugateInvariant>(params.base2k.into(), lit, module, s)
    })
    .unwrap();

    let (sk_raw, sk) = gen_sk_with_raw(&params, module, host_module, [3u8; 32]);
    let res_k = params.k + lit.f_mod_log_delta - input_log_delta;
    let mut res = alloc_ct(&params, module, res_k);
    let ct_layout = alloc_ct::<_, ConjugateInvariant>(&params, module, params.k);
    // The tensor key covers the width EvalMod multiplies at.
    let tsk_params = CKKSTestParams { k: res_k, ..params };
    let bytes = module.ckks_eval_mod_tmp_bytes(&res, &ct_layout, &eval_mod, &tsk_params.tsk_layout());
    // Key generation and encryption on an arena of their own, EvalMod on exactly its query.
    let mut scratch = alloc_scratch(&params, module);
    let tsk = gen_tsk(&tsk_params, module, &sk_raw, &mut scratch.borrow());

    // `I·ratio + m` over the interval, at the input scaling of the plan.
    let slots = params.n;
    let ratio = (1u64 << lit.log_msg_ratio) as f64;
    let bound = (lit.f_mod_interval as f64 - ratio.recip()).floor();
    let mut source = module.source(next_test_seed(5));
    let x: Vec<f64> = (0..slots)
        .map(|_| {
            (source.next_f64(-bound, bound).round() * ratio + source.next_f64(-1.0, 1.0)) * lit.input_scaling().unwrap() / ratio
        })
        .collect();
    let mut pt = module.ckks_plaintext_alloc_from_slots(slots, params.base2k.into(), params.prec().k());
    pt.set_meta(params.prec().meta());
    module
        .ckks_encode_slots_host_into(&mut pt, &x, &vec![0.0; slots], &mut scratch.borrow())
        .unwrap();
    let ct = ckks_encrypt_pt(
        &params,
        module,
        &sk,
        params.k,
        &pt.to_host_owned::<BE>(),
        &mut scratch.borrow(),
    );

    with_scratch::<BE, _>(bytes, |scratch| {
        module.ckks_eval_mod(&mut res, &mut ct.clone(), &eval_mod, &tsk, scratch)
    })
    .unwrap();
    assert_eq!(res.slots(), SlotsKind::Real);
    let mut prec = precision_at(&params, res.log_delta());
    prec.meta = res.meta();
    let decrypted = ckks_decrypt_with_prec(module, &res, &sk, prec, &mut scratch.borrow()).unwrap();
    let (mut re, mut im) = (vec![0.0; slots], vec![0.0; slots]);
    module
        .ckks_decode_slots_host_into(&decrypted, &mut re, &mut im, &mut scratch.borrow())
        .unwrap();
    let tau = std::f64::consts::TAU;
    let want: Vec<f64> = x
        .iter()
        .map(|&t| (tau * t / lit.input_scaling().unwrap()).sin() / tau * ratio)
        .collect();
    let got: Vec<f64> = re.iter().map(|v| v * ratio).collect();
    let stats = precision_stats(&got, &want, input_log_delta);
    assert!(
        stats.avg_log2_prec >= required_log2_prec,
        "CI EvalMod by {:?}: avg precision {:.1} bits",
        lit.eval_mod_type,
        stats.avg_log2_prec
    );

    // The complex exponential has constants with imaginary parts, which this ring's encoder refuses.
    let complex = EvalModPlan {
        eval_mod_type: EvalModType::ExpCmplx,
        f_mod_degree: 64,
        f_mod_log_interval_reduction: 2,
        ..lit
    };
    let err = with_scratch::<BE, _>(compile_bytes, |s| {
        ckks_eval_mod_compile::<BE, f64, ConjugateInvariant>(params.base2k.into(), complex, module, s)
    })
    .err()
    .expect("an ExpCmplx compile on the CI ring");
    assert_invalid_operand(
        "ExpCmplx compile on the CI ring",
        &crate::CKKSError::from(err),
        "ckks_eval_mod_compile",
        "the conjugate-invariant ring holds no imaginary part",
    );
    // A hand-built EvalMod of that plan is refused by the evaluation.
    let complex = EvalMod {
        plan: complex,
        ..eval_mod
    };
    let mut input = ct.clone();
    let (before, input_before) = (res.to_host_owned::<BE>(), input.to_host_owned::<BE>());
    let err = with_scratch::<BE, _>(0, |s| module.ckks_eval_mod(&mut res, &mut input, &complex, &tsk, s)).unwrap_err();
    assert!(
        matches!(
            err.composition(),
            Some(crate::CKKSCompositionError::InvalidPlan { plan: "EvalModPlan", .. })
        ),
        "ExpCmplx on the CI ring: {err}"
    );
    let (after, input_after) = (res.to_host_owned::<BE>(), input.to_host_owned::<BE>());
    assert!(
        (after.meta(), after.k(), after.data()) == (before.meta(), before.k(), before.data()),
        "the refusal wrote the output"
    );
    assert!(
        (input_after.meta(), input_after.k(), input_after.data()) == (input_before.meta(), input_before.k(), input_before.data()),
        "the refusal wrote the input"
    );
}

/// Embeds a CI ciphertext into the standard ring of twice its degree, switches
/// it to the standard secret and decrypts it there, then switches back and takes the trace;
/// then pins the refusals of both maps.
pub fn test_conjugate_invariant_ring_map<BE>(mut params: CKKSTestParams, ci: Module<BE>, standard: Module<BE>)
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + CKKSEncodingOps<BE, f64, ConjugateInvariant>
        + TestContextSharedModule<BE>
        + CKKSEncodingOps<BE, f64>
        + CKKSCIRingMapOps<BE>
        + GLWECIKeyEncryptSk<BE>
        + GLWECIKeyPreparedFactory<BE>
        + GLWECITrace<BE>,
{
    params.prec_meta.slots = SlotsKind::Real;
    // One bit above the radix grid, so the trace output (`k − 1` bits) can fill `back` exactly.
    params.k += 1;
    let standard_params = CKKSTestParams {
        n: 2 * params.n,
        ..params
    };
    let ci_host = Module::<HostBytesBackend>::new(params.n as u64);
    let standard_host = Module::<HostBytesBackend>::new(standard_params.n as u64);
    let (ci_sk_raw, ci_sk) = gen_sk_with_raw(&params, &ci, &ci_host, [21; 32]);
    let (standard_sk_raw, standard_sk) = gen_sk_with_raw(&standard_params, &standard, &standard_host, [22; 32]);
    let mut scratch = alloc_scratch::<_, ConjugateInvariant>(&params, &ci);
    let mut standard_scratch = alloc_scratch::<_, Standard>(&standard_params, &standard);

    let (embed_key, trace_key) = gen_ci_keys(
        &standard_params,
        &standard,
        &ci_sk_raw,
        &standard_sk_raw,
        params.k,
        &mut standard_scratch.borrow(),
    );

    let slots = params.n;
    let want = (0..slots).map(|i| (i as f64 + 1.0) / 521.0).collect::<Vec<_>>();
    let zeros = vec![0.0; slots];
    let mut pt = ci.ckks_plaintext_alloc_from_slots(
        ci.ckks_max_slots::<ConjugateInvariant>(),
        params.base2k.into(),
        params.prec().k(),
    );
    pt.set_meta(params.prec().meta());
    ci.ckks_encode_slots_host_into(&mut pt, &want, &zeros, &mut scratch.borrow())
        .unwrap();
    let ct = ckks_encrypt_pt(
        &params,
        &ci,
        &ci_sk,
        params.k,
        &pt.to_host_owned::<BE>(),
        &mut scratch.borrow(),
    );

    macro_rules! assert_output {
        ($module:ident, $params:ident, $ct:ident, $sk:ident, $scratch:ident) => {{
            let mut prec = precision_at(&$params, $ct.log_delta());
            prec.meta = $ct.meta();
            let pt = ckks_decrypt_with_prec(&$module, &$ct, &$sk, prec, &mut $scratch.borrow()).unwrap();
            let (mut re, mut im) = (vec![0.0; slots], vec![0.0; slots]);
            $module
                .ckks_decode_slots_host_into(&pt, &mut re, &mut im, &mut $scratch.borrow())
                .unwrap();
            assert_precision(concat!(stringify!($ct), " re"), &re, &want, $ct.log_delta(), $params.n);
            assert_precision(concat!(stringify!($ct), " im"), &im, &zeros, $ct.log_delta(), $params.n);
        }};
    }

    let mut extended = alloc_ct(&standard_params, &standard, params.k);
    with_scratch::<BE, _>(standard.ckks_ci_embed_tmp_bytes(&extended, &ct, &embed_key), |s| {
        standard.ckks_ci_embed(&mut extended, &ct, &embed_key, s)
    })
    .unwrap();
    assert_eq!((extended.meta(), extended.k()), (ct.meta(), ct.k()));
    assert!(extended.is_canonical());
    assert_eq!(extended.noise(), None);
    // Decoding follows the module's slots, so the standard side is decoded only at its own degree.
    if standard.n() == standard_params.n {
        assert_output!(standard, standard_params, extended, standard_sk, standard_scratch);
    }

    let mut back = alloc_ct(&params, &ci, params.k - 1);
    with_scratch::<BE, _>(standard.ckks_ci_trace_tmp_bytes(&back, &extended, &trace_key), |s| {
        standard.ckks_ci_trace(&mut back, &extended, &trace_key, s)
    })
    .unwrap();
    assert_eq!(
        (back.log_delta(), back.k(), back.slots()),
        (ct.log_delta(), ct.k() - 1, SlotsKind::Real)
    );
    assert!(back.is_canonical());
    assert_eq!(back.noise(), None);
    assert_output!(ci, params, back, ci_sk, scratch);

    // Rounding the halving's ties one way biases every coefficient alike, which shows
    // as an outlier error in the first slots; ties to even leave them like the others.
    {
        let mut prec = precision_at(&params, back.log_delta());
        prec.meta = back.meta();
        let pt = ckks_decrypt_with_prec(&ci, &back, &ci_sk, prec, &mut scratch.borrow()).unwrap();
        let (mut re, mut im) = (vec![0.0; slots], vec![0.0; slots]);
        ci.ckks_decode_slots_host_into(&pt, &mut re, &mut im, &mut scratch.borrow())
            .unwrap();
        let mut errors: Vec<f64> = re.iter().zip(&want).map(|(got, want)| (got - want).abs()).collect();
        let first = errors[..4].iter().cloned().fold(0.0, f64::max);
        errors.sort_by(|a, b| a.total_cmp(b));
        let median = errors[slots / 2];
        assert!(
            first <= 8.0 * median,
            "trace error in the first slots 2^{:.1} is an outlier against the median 2^{:.1}",
            first.log2(),
            median.log2()
        );
    }

    // Exactly: every coefficient of both columns is the exact trace halved, its odd
    // values to the even neighbour, which the first slots alone would not show.
    {
        let mut exact = alloc_ct(&params, &ci, params.k);
        GLWECITrace::glwe_ci_trace(&standard, &mut exact.inner, &extended, &mut standard_scratch.borrow());
        let mut halved = alloc_ct(&params, &ci, params.k - 1);
        crate::reference::ring_map::ckks_ci_trace_keyless(
            "ckks_ci_trace",
            &standard,
            &mut halved,
            &extended,
            &mut standard_scratch.borrow(),
        )
        .unwrap();
        // The coefficient `i` of column `col` at `k` bits, modulo `2^128`.
        let low_bits =
            |ct: &crate::layouts::CKKSCiphertext<_, i64, ConjugateInvariant>, col: usize, k: usize, i: usize| -> i128 {
                let (base2k, data) = (params.base2k, ct.inner.data());
                let mut value = 0i128;
                for limb in 0..k.div_ceil(base2k) {
                    let digit = ZnxView::at(data, col, limb)[i] as i128;
                    let bits = (k - limb * base2k).min(base2k);
                    value = value.wrapping_shl(bits as u32).wrapping_add(digit >> (base2k - bits));
                }
                value
            };
        let mask = (1i128 << 100) - 1;
        for col in 0..2 {
            for i in 0..params.n {
                let t = low_bits(&exact, col, params.k, i);
                let floor = t >> 1;
                let want = if t & 1 == 0 || floor & 1 == 0 { floor } else { floor + 1 };
                let got = low_bits(&halved, col, params.k - 1, i);
                assert_eq!(got.wrapping_sub(want) & mask, 0, "column {col}, coefficient {i}: trace {t}");
            }
        }
    }

    // Refusals, each before any write: the destination keeps its fixture digits and labels.
    let ci_layout = |k: usize, base2k: usize| CKKSLayout {
        glwe_layout: GLWELayout {
            k: k.into(),
            base2k: base2k.into(),
            ..params.glwe_layout()
        },
        meta: ct.meta(),
    };
    let standard_layout = |k: usize, base2k: usize| CKKSLayout {
        glwe_layout: GLWELayout {
            k: k.into(),
            base2k: base2k.into(),
            ..standard_params.glwe_layout()
        },
        meta: ct.meta(),
    };
    let invalid = |label: &str, err: &crate::CKKSError, want: &str| {
        assert!(
            matches!(err.composition(), Some(CKKSCompositionError::InvalidOperand { op, .. }) if *op == want),
            "{label}: {err}"
        );
    };
    let embed_refused = |label: &str,
                         res: &CKKSLayout,
                         src: &crate::layouts::CKKSCiphertextOwned<BE, ConjugateInvariant>,
                         key: &GLWECIEmbedKeyPrepared<BE::OwnedBuf, BE>,
                         bytes: usize| {
        let mut res = fixture_ciphertext(&standard, res, 61);
        let before = snapshot::<BE, _, Standard>(&res);
        let err = with_scratch::<BE, _>(bytes, |s| standard.ckks_ci_embed(&mut res, src, key, s)).unwrap_err();
        assert_eq!(
            snapshot::<BE, _, Standard>(&res),
            before,
            "{label}: the refusal wrote the output"
        );
        err
    };
    let trace_refused = |label: &str,
                         res: &CKKSLayout,
                         src: &crate::layouts::CKKSCiphertextOwned<BE>,
                         key: &GLWECITraceKeyPrepared<BE::OwnedBuf, BE>,
                         bytes: usize| {
        let mut res = fixture_ciphertext(&ci, res, 62);
        let before = snapshot::<BE, _, ConjugateInvariant>(&res);
        let err = with_scratch::<BE, _>(bytes, |s| standard.ckks_ci_trace(&mut res, src, key, s)).unwrap_err();
        assert_eq!(
            snapshot::<BE, _, ConjugateInvariant>(&res),
            before,
            "{label}: the refusal wrote the output"
        );
        err
    };
    let (k, base2k) = (params.k, params.base2k);
    let err = embed_refused("conjugate-invariant degree", &ci_layout(k, base2k), &ct, &embed_key, 0);
    invalid("conjugate-invariant degree", &err, "ckks_ci_embed");
    let err = embed_refused("narrow storage", &standard_layout(k - base2k, base2k), &ct, &embed_key, 0);
    invalid("narrow storage", &err, "ckks_ci_embed");
    let err = embed_refused("other radix", &standard_layout(k + base2k, base2k - 1), &ct, &embed_key, 0);
    invalid("other radix", &err, "ckks_ci_embed");
    let past_key = embed_key.gglwe_layout().max_input_k().as_usize() + 1;
    let wide = fixture_ciphertext(&ci, &ci_layout(past_key, base2k), 63);
    let err = embed_refused("past the key", &standard_layout(past_key, base2k), &wide, &embed_key, 0);
    invalid("past the key", &err, "ckks_ci_embed");
    // A replicated source switches at its shaping depth: the suite's keys fall short of it, and keys covering it reach
    // the arena check of the replicated query.
    let replicated = crate::SlotLayout::Replicated(crate::shaping::ShapingUnit::U16_20.layout(1).unwrap());
    let mut replicated_ct = ct.clone();
    crate::SetGLWEPlaintextInfos::set_slot_layout(&mut replicated_ct, replicated);
    let depth = product_depth(replicated, replicated_ct.log_delta()).unwrap();
    let wide_k = replicated_ct.k().as_usize() + depth;
    for key_k in [embed_key.gglwe_layout().max_input_k(), trace_key.gglwe_layout().max_input_k()] {
        assert!(key_k.as_usize() < wide_k, "a suite key covers the shaping depth");
    }
    let wide_layout = standard_params.ksk_layout(wide_k);
    let keygen_bytes = standard
        .glwe_ci_key_encrypt_sk_tmp_bytes(&wide_layout)
        .max(standard.glwe_ci_key_prepare_tmp_bytes(&wide_layout));
    let (wide_embed_key, wide_trace_key) = with_scratch::<BE, _>(keygen_bytes, |s| {
        gen_ci_keys(&standard_params, &standard, &ci_sk_raw, &standard_sk_raw, wide_k, s)
    });
    let short_key = |name: &str, op: &'static str| CKKSCompositionError::InvalidOperand {
        op,
        reason: format!("the input is wider than the {name} key's max_input_k"),
    };
    let err = embed_refused(
        "replicated, short key",
        &standard_layout(k, base2k),
        &replicated_ct,
        &embed_key,
        0,
    );
    assert_ckks_error("replicated, short key", &err, short_key("embed", "ckks_ci_embed"));
    let bytes = standard.ckks_ci_embed_tmp_bytes(&extended, &replicated_ct, &wide_embed_key);
    let err = embed_refused(
        "replicated, short arena",
        &standard_layout(k, base2k),
        &replicated_ct,
        &wide_embed_key,
        bytes - 1,
    );
    assert_ckks_internal("replicated, short arena", &err, "ckks_ci_embed: scratch below its query");
    // The key check is exact: a source at the key's `max_input_k` less its shaping depth passes it, one bit wider not.
    let edge = wide_embed_key.gglwe_layout().max_input_k().as_usize() - depth;
    for (src_k, past) in [(edge, false), (edge + 1, true)] {
        let mut src = fixture_ciphertext(&ci, &ci_layout(src_k, base2k), 67);
        crate::SetGLWEPlaintextInfos::set_slot_layout(&mut src, replicated);
        let err = embed_refused(
            "replicated, at the key",
            &standard_layout(src_k, base2k),
            &src,
            &wide_embed_key,
            0,
        );
        match past {
            true => assert_ckks_error("replicated, past the key", &err, short_key("embed", "ckks_ci_embed")),
            false => assert_ckks_internal("replicated, at the key", &err, "ckks_ci_embed: scratch below its query"),
        }
    }
    let bytes = standard.ckks_ci_embed_tmp_bytes(&extended, &ct, &embed_key);
    let err = embed_refused("short arena", &standard_layout(k, base2k), &ct, &embed_key, bytes - 1);
    assert_ckks_internal("short arena", &err, "ckks_ci_embed: scratch below its query");

    let ci_degree = fixture_ciphertext(&standard, &ci_layout(k, base2k), 66);
    let err = trace_refused(
        "conjugate-invariant source degree",
        &ci_layout(k - 1, base2k),
        &ci_degree,
        &trace_key,
        0,
    );
    invalid("conjugate-invariant source degree", &err, "ckks_ci_trace");
    let err = trace_refused("narrow storage", &ci_layout(k - 1 - base2k, base2k), &extended, &trace_key, 0);
    invalid("narrow storage", &err, "ckks_ci_trace");
    let past_key = trace_key.gglwe_layout().max_input_k().as_usize() + 1;
    let wide = fixture_ciphertext(&standard, &standard_layout(past_key, base2k), 64);
    let err = trace_refused("past the key", &ci_layout(past_key, base2k), &wide, &trace_key, 0);
    invalid("past the key", &err, "ckks_ci_trace");
    let mut replicated_extended = extended.clone();
    crate::SetGLWEPlaintextInfos::set_slot_layout(&mut replicated_extended, replicated);
    let err = trace_refused(
        "replicated, short key",
        &ci_layout(k - 1, base2k),
        &replicated_extended,
        &trace_key,
        0,
    );
    assert_ckks_error("replicated, short key", &err, short_key("trace", "ckks_ci_trace"));
    let bytes = standard.ckks_ci_trace_tmp_bytes(&back, &replicated_extended, &wide_trace_key);
    let err = trace_refused(
        "replicated, short arena",
        &ci_layout(k - 1, base2k),
        &replicated_extended,
        &wide_trace_key,
        bytes - 1,
    );
    assert_ckks_internal("replicated, short arena", &err, "ckks_ci_trace: scratch below its query");
    let edge = wide_trace_key.gglwe_layout().max_input_k().as_usize() - depth;
    for (src_k, past) in [(edge, false), (edge + 1, true)] {
        let mut src = fixture_ciphertext(&standard, &standard_layout(src_k, base2k), 68);
        crate::SetGLWEPlaintextInfos::set_slot_layout(&mut src, replicated);
        let err = trace_refused(
            "replicated, at the key",
            &ci_layout(src_k - 1, base2k),
            &src,
            &wide_trace_key,
            0,
        );
        match past {
            true => assert_ckks_error("replicated, past the key", &err, short_key("trace", "ckks_ci_trace")),
            false => assert_ckks_internal("replicated, at the key", &err, "ckks_ci_trace: scratch below its query"),
        }
    }
    // `U = 3 + 2Y^2` has no conjugate-invariant shift, so the trace cannot round into the conjugate-invariant ring.
    let no_shift = SlotLayout::Replicated(ReplicatedLayout::new(1, 1, &[3, 0, 2, 0]).unwrap());
    let no_shift_k = wide_trace_key.gglwe_layout().max_input_k().as_usize() - product_depth(no_shift, ct.log_delta()).unwrap();
    let mut src = fixture_ciphertext(&standard, &standard_layout(no_shift_k, base2k), 69);
    crate::SetGLWEPlaintextInfos::set_slot_layout(&mut src, no_shift);
    let err = trace_refused(
        "replicated, no conjugate-invariant shift",
        &ci_layout(no_shift_k - 1, base2k),
        &src,
        &wide_trace_key,
        0,
    );
    assert_ckks_error(
        "replicated, no conjugate-invariant shift",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_ci_trace",
            reason: "no power of Y shifts the shaping polynomial onto a conjugate-invariant one".into(),
        },
    );
    let spent = fixture_ciphertext(&standard, &standard_layout(ct.log_delta(), base2k), 65);
    let err = trace_refused("no budget", &ci_layout(k - 1, base2k), &spent, &trace_key, 0);
    assert!(
        matches!(
            err.composition(),
            Some(CKKSCompositionError::InsufficientHomomorphicCapacity { op: "ckks_ci_trace", .. })
        ),
        "no budget: {err}"
    );
    let bytes = standard.ckks_ci_trace_tmp_bytes(&back, &extended, &trace_key);
    let err = trace_refused("short arena", &ci_layout(k - 1, base2k), &extended, &trace_key, bytes - 1);
    assert_ckks_internal("short arena", &err, "ckks_ci_trace: scratch below its query");
}

/// Folds five CI inputs on a module of four times their degree at the input
/// width, checks the folded messages against the embedded inputs, re-encrypts them
/// wider as a bootstrap would, then unfolds and checks the inputs return: under the
/// embedded CI secret at twice the CI degree, dense and sparse, and switched to a
/// standard secret at four times it, two pairs per folded ciphertext.
pub fn test_conjugate_invariant_fold<BE>(params: CKKSTestParams, ci: Module<BE>, standard: Module<BE>)
where
    BE: TestContextBackend,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: TestContextSharedModule<BE, ConjugateInvariant>
        + TestContextModule<BE>
        + GLWESecretCIEmbed<BE>
        + CKKSFoldLayoutOps<BE>
        + CKKSFoldOps<BE, ConjugateInvariant>,
{
    let n = ci.n();
    let ci_host = Module::<HostBytesBackend>::new(n as u64);
    let std_host = Module::<HostBytesBackend>::new(standard.n() as u64);
    let ci_params = CKKSTestParams { n, ..params };
    let embedded_params = CKKSTestParams { n: 2 * n, ..params };
    let std_params = CKKSTestParams {
        n: standard.n(),
        ..params
    };
    let k_in = params.prec().k().as_usize();
    let k_out = 2 * k_in;
    let log_delta = ckks_log_delta(&params.prec_meta);
    let mut ci_scratch = alloc_scratch::<_, ConjugateInvariant>(&ci_params, &ci);
    let mut scratch = alloc_scratch::<_, Standard>(&std_params, &standard);
    let (ci_sk_raw, ci_sk) = gen_sk_with_raw(&ci_params, &ci, &ci_host, [41; 32]);
    let mut embedded = standard.glwe_secret_alloc_from_infos(&embedded_params.glwe_layout());
    standard.glwe_secret_ci_embed(&mut embedded, &ci_sk_raw);
    let mut embedded_sk = standard.glwe_secret_prepared_alloc_from_infos(&embedded);
    standard.glwe_secret_prepare(&mut embedded_sk, &embedded);
    let (std_sk_raw, std_sk) = gen_sk_with_raw(&std_params, &standard, &std_host, [42; 32]);
    let ring_switch = RingSwitchKeys {
        inbound: std_params.ksk_layout(k_in),
        outbound: std_params.ksk_layout(k_out),
    }
    .generate(
        &standard,
        &embedded,
        &std_sk_raw,
        &mut standard.source([43; 32]),
        &mut standard.source([44; 32]),
        &mut scratch.borrow(),
    )
    .unwrap()
    .prepare(&standard, &mut scratch.borrow())
    .unwrap();
    // Pairs split keylessly; two sparse elements of the embedded secret exercise both split levels.
    let sparse = CKKSLayout {
        meta: GLWEPlaintextMeta {
            slots: SlotsKind::Real,
            log_sparsity: 2,
            ..params.prec_meta
        },
        ..ci_params.prec()
    };
    let automorphisms: HashMap<i64, _> = CKKSFoldOps::<_, ConjugateInvariant>::ckks_unfold_galois_elements(&standard, &sparse)
        .into_iter()
        .map(|p| (p, gen_atk(&embedded_params, &standard, p, &embedded, &mut scratch.borrow())))
        .collect();
    for (fold_params, fold_sk, ring_switch, automorphisms, log_sparsity) in [
        (&embedded_params, &embedded_sk, None, None, 0),
        (&embedded_params, &embedded_sk, None, Some(&automorphisms), 2),
        (&std_params, &std_sk, Some(&ring_switch), None, 0),
    ] {
        let label = format!("degree {}, sparsity {log_sparsity}", fold_params.n);
        // Any CI polynomial: the embedding makes it self-conjugate.
        let msgs: Vec<Vec<f64>> = (0..5)
            .map(|seed| message(n, SlotsKind::Complex, log_sparsity, seed))
            .collect();
        let prec = CKKSLayout {
            meta: GLWEPlaintextMeta {
                slots: SlotsKind::Real,
                log_sparsity,
                ..params.prec_meta
            },
            ..ci_params.prec()
        };
        let ins: Vec<_> = msgs
            .iter()
            .map(|msg| ckks_encrypt_coeffs(&ci_params, &ci, &ci_host, &ci_sk, k_in, msg, prec, &mut ci_scratch.borrow()))
            .collect();

        // CI inputs pair in order; a folded ciphertext holds `g` positions of
        // `2^log_sparsity` pairs each.
        let units = [(0, Some(1)), (2, Some(3)), (4, None)];
        let g = fold_params.n / (2 * n);
        let span = g << log_sparsity;
        let degree = fold_params.n.into();
        let count = standard.ckks_fold_count(degree, &ins);
        assert_eq!(count, units.len().div_ceil(span), "folded count, {label}");
        let keys_layout = CKKSFoldKeysLayout {
            ring_switch: ring_switch.map(RingSwitchKeys::gglwe_layout),
            automorphism: automorphisms
                .and_then(|keys: &HashMap<i64, _>| keys.values().next())
                .map(|key| key.gglwe_layout()),
        };
        let output = CKKSLayout {
            glwe_layout: GLWELayout {
                k: k_out.into(),
                ..ins[0].glwe_layout()
            },
            meta: ins[0].meta(),
        };
        let folded_layout = standard.ckks_fold_layout(degree, &ins[0], &keys_layout);
        let fold_bytes = standard.ckks_fold_tmp_bytes(degree, &output, &ins[0], &keys_layout);
        let mut folded: Vec<_> = (0..count)
            .map(|_| standard.ckks_ciphertext_alloc_from_glwe_infos(&folded_layout))
            .collect();
        with_scratch::<BE, _>(fold_bytes, |s| {
            standard.ckks_fold(&mut folded, &ins, ring_switch.map(|keys| &keys.inbound), s)
        })
        .unwrap();

        for ct in &folded {
            assert_eq!(ct.noise(), None, "folded provenance, {label}");
        }

        let embedded_msgs: Vec<Vec<f64>> = msgs.iter().map(|msg| embed(msg)).collect();
        let mut refreshed: Vec<_> = folded
            .iter()
            .zip(units.chunks(span))
            .map(|(ct, group)| {
                let got = decrypt_coeffs::<BE, f64, Standard>(&standard, fold_params, ct, fold_sk, &mut scratch);
                assert_precision(
                    &format!("folded, {label}"),
                    &got,
                    &folded_message(&embedded_msgs, group, g, fold_params.n),
                    log_delta,
                    fold_params.n,
                );
                let prec = CKKSLayout {
                    meta: ct.meta(),
                    ..fold_params.prec()
                };
                ckks_encrypt_coeffs(
                    fold_params,
                    &standard,
                    &std_host,
                    fold_sk,
                    k_out,
                    &got,
                    prec,
                    &mut scratch.borrow(),
                )
            })
            .collect();

        let mut outs: Vec<_> = ins
            .iter()
            .map(|ct| {
                let mut out = ci.ckks_ciphertext_alloc_from_glwe_infos(&output);
                out.set_meta(ct.meta());
                out
            })
            .collect();
        with_scratch::<BE, _>(fold_bytes, |s| {
            standard.ckks_unfold(
                &mut outs,
                &mut refreshed,
                automorphisms,
                ring_switch.map(|keys| &keys.outbound),
                s,
            )
        })
        .unwrap();
        for (i, (out, msg)) in outs.iter().zip(&msgs).enumerate() {
            assert_eq!(
                (out.meta(), out.log_sparsity()),
                (ins[i].meta(), ins[i].log_sparsity()),
                "unfolded {i}, {label}"
            );
            assert_eq!(out.noise(), None, "unfolded provenance {i}, {label}");
            let got = decrypt_coeffs::<BE, f64, ConjugateInvariant>(&ci, &ci_params, out, &ci_sk, &mut ci_scratch);
            assert_precision(&format!("unfolded {i}, {label}"), &got, msg, log_delta, n);
        }
    }
}

/// `c_0 + Σ c_i (X^i + X^(−i))` of twice the degree of `c`, with `X^(−i) = −X^(2n−i)`.
fn embed(c: &[f64]) -> Vec<f64> {
    let n = c.len();
    let mut e = vec![0.0; 2 * n];
    e[..n].copy_from_slice(c);
    for i in 1..n {
        e[2 * n - i] = -c[i];
    }
    e
}
