//! Production encoding parity with caller-selected backends and scalar precision.
//!
//! Scalar buffers cross the boundary through explicit transfers. Integer
//! plaintexts are compared after downloading and decoding their canonical
//! coefficients, independently of either backend's floating-point decoder.

use crate::{Scale, SetCKKSInfos};
use poulpy_core::layouts::GLWEPlaintextInfos;
use poulpy_core::test_suite::{assert_wipes_scratch, refuse_before_scratch};
use poulpy_core::{
    GLWEFill,
    layouts::{Diagonals, GLWELayout, GLWEToBackendMut, IntPolyInfos, LWEInfos, LinearTransformationStrategy, SetK},
};
use poulpy_hal::layouts::{Backend, Module, Ring, Standard, ZnxView};

use crate::{
    CKKSError, CKKSInfos, CKKSLayout, CoeffsMeta, GLWEPlaintextMeta, SlotLayout, SlotsKind,
    api::{CKKSEncodingHostOps, CKKSEncodingOps, CKKSEncodingScalar, CKKSModuleInfos, CKKSPaCoScalar, CKKSShipScalar},
    encoding::{ckks_linear_transformation_encode_from_diagonals, ckks_linear_transformation_encode_tmp_bytes},
    layouts::{
        CKKSCiphertextAlloc, CKKSEncodingBuffer, CKKSEncodingBufferToBackendMut, CKKSPlaintextAlloc, CKKSPlaintextOwned,
        ComplexDiagonals, PaCoContext, PaCoDFTPlan, PaCoPlan, PaCoSecretSpec, PaCoSlotOrder, ShipPlan, slot_coeff_count,
    },
    oep::{CKKSEncodingImpl, CKKSPaCoCoeffEncodingImpl, CKKSShipCoeffEncodingImpl},
    reference::encoding::CKKSSlotEmbedding,
    test_suite::{CKKSTestParams, encoding::checked_encoding_input},
};

use super::helpers::{Snapshot, fixture_ciphertext, fixture_plaintext, snapshot, with_scratch};

fn scalar_close<F: CKKSEncodingScalar>(expected: &[F], actual: &[F], tolerance: F) {
    assert_eq!(expected.len(), actual.len(), "encoding scalar count differs");
    assert!(
        expected.iter().zip(actual).all(|(&a, &b)| (a - b).abs() <= tolerance),
        "encoding numerical parity failed"
    );
}

fn transform_tolerance<F: CKKSEncodingScalar>(n: usize) -> F {
    // A conservative allowance for the permutation/FFT accumulation; preserve
    // the selected scalar precision instead of reducing comparison to f64.
    F::epsilon() * F::from_usize(64 * n).unwrap()
}

fn coefficients<BE, F, Rg: Ring>(pt: &CKKSPlaintextOwned<BE, Rg>) -> Vec<F>
where
    BE: Backend<ZnxWord = i64>,
    F: CKKSEncodingScalar,
{
    let host = pt.to_host_owned::<BE>();
    let mut raw = vec![F::zero(); host.n().as_usize()];
    let base2k = host.base2k().as_usize();
    let radix = F::from_usize(base2k).unwrap().exp2();
    // Plaintexts are integer polynomials across their whole allocation. Fold
    // every limb so high-width corruption cannot disappear through truncation
    // to a fixed-width host integer.
    assert_eq!(host.encoded_k().as_usize(), host.data().size() * base2k);
    for limb in 0..host.data().size() {
        for (out, &digit) in raw.iter_mut().zip(host.data().at(0, limb)) {
            *out = *out * radix + F::from_i64(digit).unwrap();
        }
    }
    let inverse_scale = (-F::from_usize(pt.log_delta()).unwrap()).exp2();
    raw.into_iter().map(|x| x * inverse_scale).collect()
}

fn compare_plaintexts<BR, BT, F, Rg: Ring>(r: &CKKSPlaintextOwned<BR, Rg>, t: &CKKSPlaintextOwned<BT, Rg>)
where
    BR: Backend<ZnxWord = i64>,
    BT: Backend<ZnxWord = i64>,
    F: CKKSEncodingScalar,
{
    assert!(
        snapshot::<BR, _, Rg>(r).layout == snapshot::<BT, _, Rg>(t).layout,
        "encoding metadata differs"
    );
    let quantization = F::from_f64(2.0).unwrap() * (-F::from_usize(r.log_delta()).unwrap()).exp2();
    scalar_close(
        &coefficients::<BR, F, Rg>(r),
        &coefficients::<BT, F, Rg>(t),
        transform_tolerance::<F>(r.n().as_usize()) + quantization,
    );
}

fn encoding_transforms<BE, F, Rg: Ring>(module: &Module<BE>) -> Vec<Vec<F>>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
{
    // The final division by two happens after the butterfly has overflowed.
    let max = F::max_value();
    let mut overflowing = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&[max, max, F::zero(), F::zero()]);
    <Module<BE> as CKKSEncodingOps<BE, F, Rg>>::ckks_encoding_buffer_slots_to_coeffs_assign(module, &mut overflowing).unwrap();
    assert_eq!(overflowing.to_host::<BE>()[0], F::infinity());

    let plans = BE::ckks_encoding_plans_create(module).unwrap();
    // Repeat the geometric family in reverse order to reuse the same cached
    // plans after their first production-dispatch construction.
    let cap = 2 * module.ckks_max_slots::<Rg>();
    let dimensions: Vec<_> = (1..=cap.ilog2()).map(|log| 1usize << log).collect();
    let mut observed = Vec::new();
    for len in dimensions.iter().chain(dimensions.iter().rev()).copied() {
        for real in [true, false] {
            let input: Vec<F> = (0..len)
                .map(|i| {
                    if real && i >= len / 2 {
                        F::zero()
                    } else {
                        F::from_i64((i % 19) as i64 - 9).unwrap() / F::from_f64(32.0).unwrap()
                    }
                })
                .collect();
            let mut cached = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&input);
            let mut fresh = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&input);
            <Module<BE> as CKKSEncodingOps<BE, F, Rg>>::ckks_encoding_buffer_slots_to_coeffs_assign(module, &mut cached).unwrap();
            BE::ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(
                module,
                &plans,
                &mut CKKSEncodingBufferToBackendMut::<BE, F>::to_backend_mut(&mut fresh),
            )
            .unwrap();
            let got = cached.to_host::<BE>();
            scalar_close(&got, &fresh.to_host::<BE>(), transform_tolerance::<F>(len));
            observed.push(got);
            <Module<BE> as CKKSEncodingOps<BE, F, Rg>>::ckks_encoding_buffer_coeffs_to_slots_assign(module, &mut cached).unwrap();
            BE::ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(
                module,
                &plans,
                &mut CKKSEncodingBufferToBackendMut::<BE, F>::to_backend_mut(&mut fresh),
            )
            .unwrap();
            scalar_close(&cached.to_host::<BE>(), &fresh.to_host::<BE>(), transform_tolerance::<F>(len));
            // Real slots round-trip on every ring; the invariant ring drops imaginary parts.
            if real {
                scalar_close(&input, &cached.to_host::<BE>(), transform_tolerance::<F>(len));
            }
            observed.push(cached.to_host::<BE>());
        }
    }
    for len in [0, 1, 3, 2 * cap] {
        let input = vec![F::from_f64(0.375).unwrap(); len];
        let mut values = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&input);
        assert!(
            <Module<BE> as CKKSEncodingOps<BE, F, Rg>>::ckks_encoding_buffer_slots_to_coeffs_assign(module, &mut values).is_err()
        );
        assert!(values.to_host::<BE>() == input, "invalid transform changed its input");
        assert!(
            <Module<BE> as CKKSEncodingOps<BE, F, Rg>>::ckks_encoding_buffer_coeffs_to_slots_assign(module, &mut values).is_err()
        );
        assert!(values.to_host::<BE>() == input, "invalid transform changed its input");
    }
    observed
}

fn coefficient_codec<BE, F, Rg>(module: &Module<BE>, params: CKKSTestParams) -> Vec<Snapshot>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    Rg: CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    Module<BE>: GLWEFill<BE, Rg>,
{
    // A full-word digit is already a signed integer at scale one.
    let mut full_word = module.ckks_plaintext_alloc_from_slots::<Rg>(2, 64usize.into(), 64usize.into());
    let n = full_word.n().as_usize();
    let digits: Vec<i64> = (0..n).map(|i| if i % 2 == 0 { -17 } else { 23 }).collect();
    {
        let mut view = GLWEToBackendMut::<BE, Rg>::to_backend_mut(&mut full_word);
        BE::copy_host_to_view(view.data_mut().data_mut(), bytemuck::cast_slice(&digits));
    }
    let mut decoded = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&vec![F::nan(); n]);
    module.ckks_decode_coeffs_into(&full_word, &mut decoded).unwrap();
    assert_eq!(
        decoded.to_host::<BE>(),
        digits.into_iter().map(|d| F::from_i64(d).unwrap()).collect::<Vec<_>>()
    );

    if let Ok(scale) = usize::try_from(1u64 << 32) {
        let mut pt = module.ckks_plaintext_alloc_from_slots::<Rg>(2, 13usize.into(), 26usize.into());
        let mut meta = pt.meta();
        meta.scale = Scale::Log(scale);
        pt.set_meta(meta);
        let n = pt.n().as_usize();
        let mut values = vec![F::zero(); n];
        values[n - 1] = F::one();
        let input = CKKSEncodingBuffer::from_host::<BE>(&values);
        BE::copy_host_to_view(
            GLWEToBackendMut::<BE, Rg>::to_backend_mut(&mut pt).data_mut().data_mut(),
            &1i64.to_ne_bytes(),
        );
        let before = snapshot::<BE, _, Rg>(&pt);
        assert!(module.ckks_encode_coeffs_into(&mut pt, &input).is_err());
        assert!(snapshot::<BE, _, Rg>(&pt) == before);
    }

    let mut observations = Vec::new();
    for (k, log_delta) in [(31usize, 20usize), (65, 40), (91, 70)] {
        for slots in [SlotsKind::Real, SlotsKind::Complex] {
            let layout = CKKSLayout {
                glwe_layout: GLWELayout {
                    n: params.n.into(),
                    base2k: params.base2k.into(),
                    k: k.into(),
                    rank: 0usize.into(),
                },
                meta: GLWEPlaintextMeta {
                    scale: Scale::Log(log_delta),
                    slots,
                    log_sparsity: 0,
                    slot_layout: SlotLayout::Full,
                },
            };
            let count = params.n;
            let scale = F::from_usize(log_delta).unwrap().exp2();
            // Dyadic inputs include positive and negative ties. Both scalar
            // integer widths run, as do non-limb-aligned plaintext widths.
            let input: Vec<F> = (0..count)
                .map(|i| {
                    F::from_i64((i % 17) as i64 - 8).unwrap() / F::from_f64(32.0).unwrap()
                        + F::from_f64(if i % 2 == 0 { 0.5 } else { -0.5 }).unwrap() / scale
                })
                .collect();
            let buffer = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&input);
            let mut pt = fixture_plaintext(module, &layout, 47);
            let mut expected_layout = snapshot::<BE, _, Rg>(&pt).layout;
            expected_layout.meta.slots = slots.meet(Rg::SLOTS);
            module.ckks_encode_coeffs_into(&mut pt, &buffer).unwrap();
            assert!(buffer.to_host::<BE>() == input, "coefficient encoding changed its input");
            let encoded = snapshot::<BE, _, Rg>(&pt);
            assert!(
                encoded.layout == expected_layout,
                "coefficient encoding changed metadata other than the ring's slot kind"
            );
            let want: Vec<F> = input.iter().map(|&x| (x * scale).round() / scale).collect();
            let canonical = coefficients::<BE, F, Rg>(&pt);
            assert!(canonical == want, "coefficient quantization differs");
            let mut decoded = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&vec![F::nan(); count]);
            module.ckks_decode_coeffs_into(&pt, &mut decoded).unwrap();
            assert!(decoded.to_host::<BE>() == want, "coefficient decoding differs");
            assert!(
                snapshot::<BE, _, Rg>(&pt) == encoded,
                "coefficient decoding changed plaintext"
            );
            observations.push(encoded);
            for invalid_count in [0, 3, params.n / 2, params.n + 1] {
                let bad_input = vec![F::one(); invalid_count];
                let mut bad = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&bad_input);
                let before = snapshot::<BE, _, Rg>(&pt);
                assert!(module.ckks_encode_coeffs_into(&mut pt, &bad).is_err());
                assert!(
                    snapshot::<BE, _, Rg>(&pt) == before,
                    "invalid coefficient encoding changed plaintext"
                );
                assert!(module.ckks_decode_coeffs_into(&pt, &mut bad).is_err());
                assert!(
                    bad.to_host::<BE>() == bad_input,
                    "invalid coefficient decoding changed destination"
                );
            }
            let integer_limit = F::from_usize(if k <= 63 { 63 } else { 127 }).unwrap().exp2();
            for invalid_value in [
                F::nan(),
                F::infinity(),
                F::neg_infinity(),
                integer_limit / scale,
                F::max_value(),
                -F::max_value(),
            ] {
                let mut invalid = input.clone();
                invalid[count - 1] = invalid_value;
                let bad = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&invalid);
                let before = snapshot::<BE, _, Rg>(&pt);
                assert!(module.ckks_encode_coeffs_into(&mut pt, &bad).is_err());
                assert!(snapshot::<BE, _, Rg>(&pt) == before, "failed quantization changed plaintext");
            }
        }
    }
    observations
}

/// Encodes and decodes planar slots through the two slot-composition OEP
/// methods, for every slot count up to the module's capacity.
fn slot_codec<BE, F, Rg: Ring>(module: &Module<BE>, params: CKKSTestParams) -> Vec<(CKKSPlaintextOwned<BE, Rg>, Vec<F>)>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    Module<BE>: GLWEFill<BE, Rg>,
{
    let layout = CKKSLayout {
        glwe_layout: GLWELayout {
            n: params.n.into(),
            base2k: params.base2k.into(),
            k: 65usize.into(),
            rank: 0usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(40),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
    };
    let max_slots = module.ckks_max_slots::<Rg>();
    (0..=max_slots.ilog2())
        .map(|log| 2 << log)
        .map(|len| {
            let layout = CKKSLayout {
                glwe_layout: GLWELayout {
                    n: slot_coeff_count::<Rg>(len).into(),
                    ..layout.glwe_layout
                },
                ..layout
            };
            let input: Vec<F> = (0..len)
                .map(|i| F::from_i64((i % 13) as i64 - 6).unwrap() / F::from_f64(32.0).unwrap())
                .collect();
            let mut slots = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&input);
            let mut pt = fixture_plaintext(module, &layout, 53);
            if len == 16 {
                let invalid = vec![F::max_value(); len];
                slots.copy_from_host::<BE>(&invalid);
                let before = snapshot::<BE, _, Rg>(&pt);
                assert!(BE::ckks_encode_slots_into(module, &mut pt, &mut slots).is_err());
                assert!(snapshot::<BE, _, Rg>(&pt) == before);
                assert!(slots.to_host::<BE>() == invalid);
                slots.copy_from_host::<BE>(&input);
            }
            BE::ckks_encode_slots_into(module, &mut pt, &mut slots).unwrap();
            let mut decoded = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&vec![F::nan(); len]);
            let before = snapshot::<BE, _, Rg>(&pt);
            BE::ckks_decode_slots_into(module, &pt, &mut decoded).unwrap();
            assert!(snapshot::<BE, _, Rg>(&pt) == before, "slot decoding changed plaintext");
            (pt, decoded.to_host::<BE>())
        })
        .collect()
}

/// Pairs every encoding OEP, including plan creation/cache reuse and both
/// coefficient codecs. The independently decoded integer representation,
/// quantization ties, metadata, and failure preservation are
/// checked before comparing the two supplied implementations.
pub fn test_encoding_parity<BR, BT, F, Rg>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    BT: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    Rg: CKKSSlotEmbedding,
    F: CKKSEncodingScalar,
    Module<BR>: GLWEFill<BR, Rg>,
    Module<BT>: GLWEFill<BT, Rg>,
{
    assert!(params.n >= 8 && params.n.is_power_of_two());
    // The forward transform can overflow during a butterfly even for entirely finite coefficients.
    let input = [F::max_value(); 4];
    let mut r = CKKSEncodingBuffer::<BR::OwnedBuf, F>::from_host::<BR>(&input);
    let mut t = CKKSEncodingBuffer::<BT::OwnedBuf, F>::from_host::<BT>(&input);
    <Module<BR> as CKKSEncodingOps<BR, F, Rg>>::ckks_encoding_buffer_coeffs_to_slots_assign(module_ref, &mut r).unwrap();
    <Module<BT> as CKKSEncodingOps<BT, F, Rg>>::ckks_encoding_buffer_coeffs_to_slots_assign(module_test, &mut t).unwrap();
    for (expected, actual) in r.to_host::<BR>().into_iter().zip(t.to_host::<BT>()) {
        assert!(
            expected == actual || (expected.is_nan() && actual.is_nan()),
            "forward butterfly overflow differs"
        );
    }
    let reference = encoding_transforms::<BR, F, Rg>(module_ref);
    let tested = encoding_transforms::<BT, F, Rg>(module_test);
    assert_eq!(reference.len(), tested.len());
    let tolerance = transform_tolerance::<F>(2 * module_ref.ckks_max_slots::<Rg>());
    for (reference, tested) in reference.iter().zip(&tested) {
        scalar_close(reference, tested, tolerance);
    }
    assert!(
        coefficient_codec::<BR, F, Rg>(module_ref, params) == coefficient_codec::<BT, F, Rg>(module_test, params),
        "coefficient codec parity failed"
    );
    diagonal_within_query::<BR, F, Rg>(module_ref, params);
    diagonal_within_query::<BT, F, Rg>(module_test, params);
}

/// A map of period 1 encodes within [`ckks_linear_transformation_encode_tmp_bytes`] exactly, on a plaintext of one slot.
fn diagonal_within_query<BE, F, Rg: Ring>(module: &Module<BE>, params: CKKSTestParams)
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
{
    let slots = module.ckks_max_slots::<Rg>();
    let mut re = Diagonals::new(slots);
    re.set(poulpy_core::layouts::galois_of_rotation(0), vec![F::from_f64(0.5).unwrap()]);
    let map = ComplexDiagonals::new(re, Diagonals::new(slots));
    let bytes = ckks_linear_transformation_encode_tmp_bytes::<BE, _, F, Rg>(module, map.period());
    let lt = with_scratch::<BE, _>(bytes, |scratch| {
        ckks_linear_transformation_encode_from_diagonals::<BE, F, Rg>(
            module,
            params.base2k.into(),
            CoeffsMeta::from_delta_budget(8, 12),
            &map,
            LinearTransformationStrategy::Direct,
            false,
            scratch,
        )
    })
    .unwrap();
    assert_eq!(lt.first_diagonal_plaintext().unwrap().n().as_usize(), module.n() / slots);
}

fn checked_slot_codec<BE, F, Rg: Ring>(module: &Module<BE>, layout: &CKKSLayout, re: &[F], im: &[F], seed: u8) -> Snapshot
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    Module<BE>: GLWEFill<BE, Rg>,
{
    let mut plain = fixture_plaintext(module, layout, 57);
    with_scratch::<BE, _>(module.ckks_encoding_host_tmp_bytes(re.len()), |scratch| {
        module.ckks_encode_all_slots_host_into(&mut plain, re, im, scratch)
    })
    .unwrap();
    let mut pt = fixture_plaintext(module, layout, seed);
    with_scratch::<BE, _>(module.ckks_encode_slots_checked_host_tmp_bytes(re.len()), |scratch| {
        module.ckks_encode_slots_checked_host_into(&mut pt, re, im, scratch)
    })
    .unwrap();
    let nearest = snapshot::<BE, _, Rg>(&plain);
    let checked = snapshot::<BE, _, Rg>(&pt);
    assert_eq!(checked.layout, nearest.layout, "checked encoding changed the slot metadata");
    // On both rings the 3m/8 perturbation first exceeds the component bound at degree 64.
    let n = layout.glwe_layout.n.as_usize();
    assert_eq!(checked.digits != nearest.digits, n >= 64, "unexpected rounding at degree {n}");
    checked
}

/// Pairs both slot-composition OEP methods and the checked host encoder at every
/// slot count. Plaintexts, including redraws, and decoded slots must be bit-identical.
pub fn test_slot_encoding_parity<BR, BT, F, Rg: Ring>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    BT: Backend<ZnxWord = i64> + CKKSEncodingImpl<F, Rg>,
    F: CKKSEncodingScalar,
    Module<BR>: GLWEFill<BR, Rg>,
    Module<BT>: GLWEFill<BT, Rg>,
{
    // Every slot count, below the backends' floors too.
    let reference = slot_codec::<BR, F, Rg>(module_ref, params);
    let tested = slot_codec::<BT, F, Rg>(module_test, params);
    assert_eq!(reference.len(), tested.len());
    for ((pt_r, slots_r), (pt_t, slots_t)) in reference.iter().zip(&tested) {
        let encoded = snapshot::<BR, _, Rg>(pt_r);
        assert_eq!(encoded, snapshot::<BT, _, Rg>(pt_t), "slot encoding differs");
        assert!(
            bytemuck::cast_slice::<F, u8>(slots_r) == bytemuck::cast_slice::<F, u8>(slots_t),
            "slot decoding differs"
        );
        let slots = slots_r.len() / 2;
        let mut layout = encoded.layout;
        layout.meta.slots = SlotsKind::Complex;
        let parts = if layout.glwe_layout.n.as_usize() == slots { 1 } else { 2 };
        for &imaginary in &[false, true][..parts] {
            let (log_delta, re, im) = checked_encoding_input::<F>(slots, imaginary);
            layout.meta.scale = Scale::Log(log_delta);
            layout.glwe_layout.k = (log_delta + 12).into();
            assert_eq!(
                checked_slot_codec::<BR, F, Rg>(module_ref, &layout, &re, &im, 59),
                checked_slot_codec::<BT, F, Rg>(module_test, &layout, &re, &im, 61),
                "checked encoding differs at {slots} slots, imaginary perturbation = {imaginary}"
            );
        }
    }
}

fn paco_context<BE, F>(module: &Module<BE>, params: CKKSTestParams, plan: &PaCoPlan) -> PaCoContext<BE, F>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F> + CKKSPaCoCoeffEncodingImpl,
    F: CKKSPaCoScalar,
{
    let bytes = ckks_linear_transformation_encode_tmp_bytes::<BE, _, F, Standard>(module, module.ckks_max_slots::<Standard>());
    let context = with_scratch::<BE, _>(bytes, |s| PaCoContext::compile(module, params.base2k.into(), plan.clone(), s)).unwrap();
    let spec = PaCoSecretSpec::sample(plan, &mut module.source([73; 32])).unwrap();
    let bytes = CKKSEncodingOps::<BE, F>::ckks_encoding_buffer_tmp_bytes(module, 4 * plan.c());
    let short = refuse_before_scratch::<BE, _>(bytes - 1, |s| spec.sigma_slots_reim(module, &context, 0, s));
    assert!(short.unwrap().is_err());
    assert_wipes_scratch::<BE>(bytes, |s| {
        spec.sigma_slots_reim(module, &context, 0, s).unwrap();
    });
    context
}

/// Pairs PaCo coefficient embedding for both slot-order conventions. Each
/// backend receives equivalent exhausted ciphertexts and its own scratch bound;
/// prepared plaintexts are compared by decoded canonical coefficients.
pub fn test_paco_encoding_parity<BR, BT, F>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSEncodingImpl<F> + CKKSPaCoCoeffEncodingImpl,
    BT: Backend<ZnxWord = i64> + CKKSEncodingImpl<F> + CKKSPaCoCoeffEncodingImpl,
    F: CKKSPaCoScalar,
    Module<BR>: GLWEFill<BR>,
    Module<BT>: GLWEFill<BT>,
{
    for (order, lazy) in [
        (PaCoSlotOrder::Natural, false),
        (PaCoSlotOrder::BitRevLow, false),
        (PaCoSlotOrder::Natural, true),
    ] {
        let plan = PaCoPlan::new(params.log_n(), 2, 2, 17)
            .unwrap()
            .with_evaluation(
                40,
                5,
                PaCoDFTPlan::uniform(3, 1, 1, 30, 8).unwrap(),
                PaCoDFTPlan::uniform(1, 1, 1, 30, 8).unwrap(),
            )
            .unwrap()
            .with_slot_order(order);
        let layout = CKKSLayout {
            glwe_layout: GLWELayout {
                n: params.n.into(),
                base2k: params.base2k.into(),
                k: 17usize.into(),
                rank: 1usize.into(),
            },
            meta: GLWEPlaintextMeta {
                scale: Scale::Log(10),
                slots: SlotsKind::Complex,
                log_sparsity: 0,
                slot_layout: SlotLayout::Full,
            },
        };
        // One extra bit before narrowing makes every odd coefficient a half-unit tie.
        let mut source = layout;
        if lazy {
            source.glwe_layout.k = 18usize.into();
        }
        let mut cr = fixture_ciphertext(module_ref, &source, 72);
        let mut ct = fixture_ciphertext(module_test, &source, 72);
        cr.set_k(layout.k());
        ct.set_k(layout.k());
        let sr = snapshot::<BR, _, Standard>(&cr);
        let st = snapshot::<BT, _, Standard>(&ct);
        let ctx_r = paco_context::<BR, F>(module_ref, params, &plan);
        let ctx_t = paco_context::<BT, F>(module_test, params, &plan);
        let bytes_r = BR::ckks_paco_coeff_encodings_tmp_bytes::<F, _>(module_ref, &ctx_r, &cr).unwrap();
        let bytes_t = BT::ckks_paco_coeff_encodings_tmp_bytes::<F, _>(module_test, &ctx_t, &ct).unwrap();
        let pr = with_scratch::<BR, _>(bytes_r, |s| BR::ckks_paco_coeff_encodings::<F, _>(module_ref, &cr, &ctx_r, s)).unwrap();
        let pt = with_scratch::<BT, _>(bytes_t, |s| {
            BT::ckks_paco_coeff_encodings::<F, _>(module_test, &ct, &ctx_t, s)
        })
        .unwrap();
        if let Some(short) = bytes_t.checked_sub(1) {
            assert!(matches!(
                with_scratch::<BT, _>(short, |s| BT::ckks_paco_coeff_encodings::<F, _>(module_test, &ct, &ctx_t, s)),
                Err(CKKSError::Internal(_))
            ));
        }
        for (a, b) in pr.iter().zip(&pt) {
            compare_plaintexts::<BR, BT, F, Standard>(a, b);
            assert!(a.n().as_usize() == plan.n(), "PaCo degree differs");
            assert!(a.log_delta() == plan.log_delta_bsk(), "PaCo scale differs");
            assert!(a.log_budget() == plan.log_beta_budget(), "PaCo budget differs");
            assert!(a.slots() == SlotsKind::Complex);
        }
        assert!(
            snapshot::<BR, _, Standard>(&cr) == sr && snapshot::<BT, _, Standard>(&ct) == st,
            "PaCo encoding changed its input"
        );
        let mut invalid = layout;
        invalid.glwe_layout.rank = 2usize.into();
        let ir = fixture_ciphertext(module_ref, &invalid, 73);
        let it = fixture_ciphertext(module_test, &invalid, 73);
        let before_r = snapshot::<BR, _, Standard>(&ir);
        let before_t = snapshot::<BT, _, Standard>(&it);
        assert!(with_scratch::<BR, _>(bytes_r, |s| BR::ckks_paco_coeff_encodings::<F, _>(module_ref, &ir, &ctx_r, s)).is_err());
        assert!(
            with_scratch::<BT, _>(bytes_t, |s| BT::ckks_paco_coeff_encodings::<F, _>(
                module_test,
                &it,
                &ctx_t,
                s
            ))
            .is_err()
        );
        assert!(
            snapshot::<BR, _, Standard>(&ir) == before_r && snapshot::<BT, _, Standard>(&it) == before_t,
            "failed PaCo encoding changed its input"
        );
    }
}

/// Pairs SHIP's real and complex coefficient embeddings, including both pt0
/// halves and every rotated pi vector. Shape failures preserve the bottom
/// ciphertext, and each backend executes with its own advertised scratch.
pub fn test_ship_encoding_parity<BR, BT, F>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSEncodingImpl<F> + CKKSShipCoeffEncodingImpl,
    BT: Backend<ZnxWord = i64> + CKKSEncodingImpl<F> + CKKSShipCoeffEncodingImpl,
    F: CKKSShipScalar,
    Module<BR>: GLWEFill<BR>,
    Module<BT>: GLWEFill<BT>,
{
    // A zero body has phase zero, so every imaginary slot is -gamma/(4 pi).
    // Check the formula as well as the refusal when the destination is too narrow.
    fn check_gap<BE, F>(module: &Module<BE>) -> CKKSError
    where
        BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F> + CKKSShipCoeffEncodingImpl,
        F: CKKSShipScalar,
    {
        let radix = 8usize.into();
        let layout = GLWELayout {
            n: 16usize.into(),
            base2k: radix,
            k: 8usize.into(),
            rank: 1usize.into(),
        };
        let ct = module.ckks_ciphertext_alloc_from_glwe_infos::<_, Standard>(&layout);
        let encode = |exponent, budget| {
            let plan = ShipPlan::new(4, exponent, 10, budget, 1, 1, 2, 1).unwrap();
            let bytes = BE::ckks_ship_coeff_encodings_tmp_bytes::<F>(module, radix, false, &plan).unwrap();
            with_scratch::<BE, _>(bytes, |s| {
                BE::ckks_ship_coeff_encodings::<F, _>(module, radix, false, &ct, &plan, s)
            })
        };
        for exponent in [63, 64] {
            let encoded = encode(exponent, 70).unwrap();
            let (mut re, mut im) = ([F::zero(); 8], [F::zero(); 8]);
            with_scratch::<BE, _>(module.ckks_encoding_host_tmp_bytes(8), |s| {
                module.ckks_decode_slots_host_into(&encoded.pt0, &mut re, &mut im, s)
            })
            .unwrap();
            let expected = -F::from_u128(1u128 << exponent).unwrap() / (F::from_u32(4).unwrap() * F::PI());
            // Account for coefficient quantization at scale 2^10.
            let expected = F::ckks_dequantize(expected.ckks_quantize(10).unwrap(), 10);
            assert_eq!(im, [expected; 8]);
            assert_eq!(re, [F::zero(); 8]);
        }
        encode(63, 1).err().expect("oversized SHIP coefficient must be refused")
    }
    let reference = check_gap::<BR, F>(module_ref);
    let tested = check_gap::<BT, F>(module_test);
    assert!(matches!(reference, CKKSError::Internal(_)) && matches!(tested, CKKSError::Internal(_)));
    assert_eq!(reference.to_string(), tested.to_string());

    let plan = ShipPlan::new(params.log_n(), 4, 40, 3, 2, 2, 2, 2).unwrap();
    let base2k = params.base2k;
    let layout = CKKSLayout {
        glwe_layout: GLWELayout {
            n: params.n.into(),
            base2k: base2k.into(),
            k: base2k.into(),
            rank: 1usize.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(base2k - 4),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
    };
    let cr = fixture_ciphertext(module_ref, &layout, 83);
    let ct = fixture_ciphertext(module_test, &layout, 83);
    let sr = snapshot::<BR, _, Standard>(&cr);
    let st = snapshot::<BT, _, Standard>(&ct);
    for complex in [false, true] {
        let bytes_r = BR::ckks_ship_coeff_encodings_tmp_bytes::<F>(module_ref, base2k.into(), complex, &plan).unwrap();
        let bytes_t = BT::ckks_ship_coeff_encodings_tmp_bytes::<F>(module_test, base2k.into(), complex, &plan).unwrap();
        let pr = with_scratch::<BR, _>(bytes_r, |s| {
            BR::ckks_ship_coeff_encodings::<F, _>(module_ref, base2k.into(), complex, &cr, &plan, s)
        })
        .unwrap();
        let pt = with_scratch::<BT, _>(bytes_t, |s| {
            BT::ckks_ship_coeff_encodings::<F, _>(module_test, base2k.into(), complex, &ct, &plan, s)
        })
        .unwrap();
        compare_plaintexts::<BR, BT, F, Standard>(&pr.pt0, &pt.pt0);
        // The input is canonical, and one byte below the query is refused all the same.
        if let Some(short) = bytes_t.checked_sub(1) {
            let refused = with_scratch::<BT, _>(short, |s| {
                BT::ckks_ship_coeff_encodings::<F, _>(module_test, base2k.into(), complex, &ct, &plan, s)
            });
            assert!(
                matches!(refused, Err(CKKSError::Internal(_))),
                "SHIP encoding ran below its scratch query"
            );
        }
        assert!(pr.pt0.k().as_usize() == plan.raised_k(base2k), "SHIP width differs");
        assert!(pr.pt0.log_delta() == plan.log_delta_work(), "SHIP scale differs");
        assert!(pr.pt0_2.is_some() == complex && pt.pt0_2.is_some() == complex);
        if let (Some(a), Some(b)) = (&pr.pt0_2, &pt.pt0_2) {
            compare_plaintexts::<BR, BT, F, Standard>(a, b);
        }
        assert_eq!(pr.pi.len(), plan.sparse_hamming_weight());
        assert_eq!(pt.pi.len(), pr.pi.len());
        for (a, b) in pr.pi.iter().zip(&pt.pi) {
            assert_eq!(a.len(), 4 * plan.theta());
            assert_eq!(b.len(), a.len());
            for (a, b) in a.iter().zip(b) {
                compare_plaintexts::<BR, BT, F, Standard>(a, b);
                assert!(a.k().as_usize() == plan.log_delta_work() + base2k, "SHIP pi width differs");
                assert!(a.log_delta() == plan.log_delta_work(), "SHIP pi scale differs");
            }
        }
        assert!(
            snapshot::<BR, _, Standard>(&cr) == sr && snapshot::<BT, _, Standard>(&ct) == st,
            "SHIP encoding changed its input"
        );
        for (width, scale) in [(base2k + 1, base2k - 4), (base2k, base2k + 1)] {
            let mut invalid = layout;
            invalid.glwe_layout.k = width.into();
            invalid.meta.scale = Scale::Log(scale);
            let ir = fixture_ciphertext(module_ref, &invalid, 84);
            let it = fixture_ciphertext(module_test, &invalid, 84);
            let before_r = snapshot::<BR, _, Standard>(&ir);
            let before_t = snapshot::<BT, _, Standard>(&it);
            assert!(
                with_scratch::<BR, _>(bytes_r, |s| BR::ckks_ship_coeff_encodings::<F, _>(
                    module_ref,
                    base2k.into(),
                    complex,
                    &ir,
                    &plan,
                    s
                ))
                .is_err()
            );
            assert!(
                with_scratch::<BT, _>(bytes_t, |s| BT::ckks_ship_coeff_encodings::<F, _>(
                    module_test,
                    base2k.into(),
                    complex,
                    &it,
                    &plan,
                    s
                ))
                .is_err()
            );
            assert!(
                snapshot::<BR, _, Standard>(&ir) == before_r && snapshot::<BT, _, Standard>(&it) == before_t,
                "failed SHIP encoding changed its input"
            );
        }
    }
}
