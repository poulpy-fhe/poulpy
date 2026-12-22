//! Reim encoder encode/decode round-trip test.

use poulpy_core::layouts::{Base2K, LWEInfos, SetBase2k};
#[cfg(feature = "capture")]
use poulpy_hal::layouts::EncodedRole;
use poulpy_hal::{
    api::ReimNew,
    layouts::{HostBytesBackend, Module, Ring, Standard, ZnxView},
};

use crate::{
    CKKSCompositionError, CKKSInfos, CKKSLayout, CKKSModuleInfos, CKKSResult, CoeffsMeta, GLWEPlaintextMeta, ReplicatedLayout,
    Scale, SetCKKSInfos, SlotLayout, SlotsKind,
    api::{CKKSEncodingHostOps, CKKSEncodingOps},
    layouts::{CKKSEncodingBuffer, CKKSPlaintextAlloc, CKKSPlaintextOwned, ckks_encode_host_constants},
    test_suite::{
        CKKSTestParams,
        helpers::{
            TestContextBackend, TestContextSharedModule, TestScalar, assert_ckks_error, assert_ckks_internal,
            assert_precision_for_log_delta, test_vector_1,
        },
        parity::{
            helpers::{fixture_plaintext, snapshot, with_scratch},
            layout,
        },
        reference_encoder::ReferenceEncoder,
    },
};

/// The reim [`ReferenceEncoder`] is its own inverse: `decode_reim(encode_reim(re, im))`
/// recovers `(re, im)` up to the encoding (`log_delta`) quantization, with no
/// encryption involved. Backend-generic over the scalar `F` and FFT engine `E`.
pub fn test_encode_decode_slots_host_roundtrip<BE, F, E>(
    params: CKKSTestParams,
    _module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> <BE as poulpy_hal::layouts::Backend>::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    F: TestScalar,
    E: ReimNew<F>,
{
    let m = params.n / 2;
    let log_delta = params.prec().log_delta();
    let encoder = ReferenceEncoder::<E>::new::<F>(m).unwrap();

    let (re_in, im_in) = test_vector_1::<F>(m);

    let mut pt = host_module.ckks_plaintext_alloc_from_slots::<Standard>(
        host_module.ckks_max_slots::<Standard>(),
        Base2K(params.base2k as u32),
        poulpy_core::layouts::TorusPrecision((log_delta + 10) as u32),
    );
    pt.set_meta(GLWEPlaintextMeta {
        scale: Scale::Log(log_delta),
        slots: SlotsKind::Complex,
        log_sparsity: 0,
        slot_layout: SlotLayout::Full,
    });
    encoder.encode_reim(&mut pt, &re_in, &im_in).unwrap();

    let mut re_out = vec![F::from_f64(0.0).unwrap(); m];
    let mut im_out = vec![F::from_f64(0.0).unwrap(); m];
    encoder.decode_reim(&pt, &mut re_out, &mut im_out).unwrap();

    assert_precision_for_log_delta("encode_decode_slots_host re", &re_out, &re_in, log_delta, params.n);
    assert_precision_for_log_delta("encode_decode_slots_host im", &im_out, &im_in, log_delta, params.n);
}

/// Constants far below their scale, encoded once at their `k` and once under [`CoeffsMeta::fewest_limbs`]: the limbs the
/// flag keeps are identical, and the limbs it drops are zero.
pub fn test_encode_host_constants_fewest_limbs<BE, F, E>(
    params: CKKSTestParams,
    _module: &Module<BE>,
    host_module: &Module<HostBytesBackend>,
) where
    BE: TestContextBackend,
    F: TestScalar,
    E: ReimNew<F>,
{
    let base2k = params.base2k;
    // A scale of `2^(base2k + 4)` and constants of at most `2^-8`: coefficients of at most `2^(base2k - 4)`.
    let at_k = CoeffsMeta::from_delta_budget(base2k + 4, base2k - 4);
    let values = [1.0, -0.75, 0.3].map(|v| F::from_f64(v * 2f64.powi(-8)).unwrap());
    let limbs = |coeffs_meta: CoeffsMeta| -> Vec<Vec<Vec<i64>>> {
        ckks_encode_host_constants::<F, Standard>(host_module, base2k.into(), coeffs_meta, &values)
            .unwrap()
            .iter()
            .map(|pt| (0..pt.size()).map(|limb| pt.data().at(0, limb).to_vec()).collect())
            .collect()
    };
    let fewest = limbs(at_k.with_fewest_limbs());
    for (at_k, fewest) in limbs(at_k).iter().zip(&fewest) {
        let dropped = at_k.len() - fewest.len();
        assert_eq!((at_k.len(), dropped), (2, 1), "the flag does not drop one limb of two");
        assert_eq!(fewest.as_slice(), &at_k[dropped..], "the limbs the flag keeps differ");
        assert!(
            at_k[..dropped].iter().flatten().all(|&c| c == 0),
            "a limb the flag drops is not zero"
        );
    }
}

/// A coefficient buffer of another length than the plaintext's degree is `InvalidOperand` of `ckks_encode_coeffs_into`
/// before any write.
pub fn test_encode_coeffs_into_rejects_coefficient_count<BE, F, E>(
    params: crate::test_suite::CKKSTestParams,
    module: &poulpy_hal::layouts::Module<BE>,
    host_module: &poulpy_hal::layouts::Module<poulpy_hal::layouts::HostBytesBackend>,
) where
    BE: crate::test_suite::helpers::TestContextBackend,
    poulpy_hal::layouts::Module<BE>:
        crate::test_suite::helpers::TestContextModule<BE> + crate::api::CKKSEncodingOps<BE, F, Standard>,
    F: crate::test_suite::helpers::TestScalar,
    E: ReimNew<F>,
{
    let _ = host_module;
    let b = params.base2k;
    let mut pt = fixture_plaintext(module, &layout(params, 0, b + 3, b - 1, 0, SlotsKind::Complex), 43);
    let n = pt.n().as_usize();
    let coeffs = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&vec![F::from_f64(0.0).unwrap(); n - 1]);
    let before = snapshot::<BE, _, Standard>(&pt);
    let check = |op, result: CKKSResult<()>, pt: &CKKSPlaintextOwned<BE>| {
        assert_ckks_error(
            op,
            &result.unwrap_err(),
            CKKSCompositionError::InvalidOperand {
                op,
                reason: format!("coefficient count {} must equal plaintext degree {n}", n - 1),
            },
        );
        assert_eq!(snapshot::<BE, _, Standard>(pt), before, "{op} wrote the plaintext on failure");
    };
    check(
        "ckks_encode_coeffs_into",
        module.ckks_encode_coeffs_into(&mut pt, &coeffs),
        &pt,
    );
    #[cfg(feature = "capture")]
    check(
        "ckks_encode_coeffs_with_role",
        module.ckks_encode_coeffs_with_role(&mut pt, &coeffs, EncodedRole::Constant),
        &pt,
    );
}

/// The host slot adapters refuse real and imaginary slices of two lengths, and a slot count that is not a nonzero
/// power of two, as `InvalidOperand` of the invoked adapter on an empty arena, the plaintext and slices untouched.
pub fn test_encode_slots_host_into_rejects_slot_counts<BE, F, E>(
    params: crate::test_suite::CKKSTestParams,
    module: &poulpy_hal::layouts::Module<BE>,
    host_module: &poulpy_hal::layouts::Module<poulpy_hal::layouts::HostBytesBackend>,
) where
    BE: crate::test_suite::helpers::TestContextBackend,
    poulpy_hal::layouts::Module<BE>:
        crate::test_suite::helpers::TestContextModule<BE> + crate::api::CKKSEncodingOps<BE, F, Standard>,
    F: crate::test_suite::helpers::TestScalar,
    E: ReimNew<F>,
{
    let _ = host_module;
    let b = params.base2k;
    let mut pt = fixture_plaintext(module, &layout(params, 0, b + 3, b - 1, 0, SlotsKind::Complex), 47);
    // A power of two can still disagree with the plaintext degree.
    let short = vec![F::from_f64(0.0).unwrap(); params.n / 4];
    let err = with_scratch::<BE, _>(0, |s| module.ckks_encode_slots_host_into(&mut pt, &short, &short, s)).unwrap_err();
    assert_ckks_error(
        "short slots before staging",
        &err,
        CKKSCompositionError::InvalidOperand {
            op: "ckks_encode_slots_host_into",
            reason: format!("coefficient count {} must equal plaintext degree {}", params.n / 2, params.n),
        },
    );
    let value = |i: usize| F::from_f64(i as f64 / 64.0).unwrap();
    for (case, re_len, im_len, reason) in [
        ("two lengths", 4, 2, "real and imaginary slot counts differ".to_string()),
        ("no slot", 0, 0, "slot count must be a non-zero power of two, got 0".into()),
        (
            "three slots",
            3,
            3,
            "slot count must be a non-zero power of two, got 3".into(),
        ),
    ] {
        let (mut re, mut im): (Vec<F>, Vec<F>) = ((0..re_len).map(value).collect(), (0..im_len).map(value).collect());
        let before = (snapshot::<BE, _, Standard>(&pt), re.clone(), im.clone());
        let err = with_scratch::<BE, _>(0, |s| module.ckks_encode_slots_host_into(&mut pt, &re, &im, s)).unwrap_err();
        assert_ckks_error(
            &format!("encode_slots_host_into: {case}"),
            &err,
            CKKSCompositionError::InvalidOperand {
                op: "ckks_encode_slots_host_into",
                reason: reason.clone(),
            },
        );
        let err = with_scratch::<BE, _>(0, |s| module.ckks_decode_slots_host_into(&pt, &mut re, &mut im, s)).unwrap_err();
        assert_ckks_error(
            &format!("decode_slots_host_into: {case}"),
            &err,
            CKKSCompositionError::InvalidOperand {
                op: "ckks_decode_slots_host_into",
                reason,
            },
        );
        assert_eq!(
            (snapshot::<BE, _, Standard>(&pt), re, im),
            before,
            "{case}: a refused adapter wrote the plaintext or slices"
        );
    }
}

/// Moving one slot by 3/8 of a unit per coefficient keeps every coefficient inside the same rounding cell,
/// yet exceeds the slot error bound on both rings from degree 64 onwards.
pub(crate) fn checked_encoding_input<F: TestScalar>(slots: usize, imaginary: bool) -> (usize, Vec<F>, Vec<F>) {
    let log_delta = if F::SIGNIFICAND_BITS < 53 { 14 } else { 40 };
    let step = F::from_f64(0.375 * slots as f64 * 2f64.powi(-(log_delta as i32))).unwrap();
    let mut re = vec![F::one(); slots];
    let mut im = vec![F::zero(); slots];
    if imaginary {
        im[0] = step;
    } else {
        re[0] = F::one() - step;
    }
    (log_delta, re, im)
}

/// The checked encoder preserves passing nearest results, retries deterministically within the component
/// error bound, and leaves digits and metadata untouched on every refusal.
pub fn test_checked_encoding<BE, F, Rg: Ring>(
    params: CKKSTestParams,
    module: &Module<BE>,
    _host_module: &Module<HostBytesBackend>,
) -> anyhow::Result<()>
where
    BE: TestContextBackend,
    Module<BE>: TestContextSharedModule<BE, Rg> + CKKSEncodingOps<BE, F, Rg>,
    F: TestScalar,
{
    let op = "ckks_encode_slots_checked_host_into";
    let slots = module.ckks_slots_of_degree::<Rg>(params.n);
    let real = slots == params.n;
    let (log_delta, re, im) = checked_encoding_input::<F>(slots, false);
    let shape = layout(params, 0, log_delta + 20, log_delta, 0, SlotsKind::Complex);
    let encode = |shape: &CKKSLayout, re: &[F], im: &[F], checked: bool| -> CKKSResult<_> {
        let mut pt = fixture_plaintext::<BE, Rg>(module, shape, if checked { 51 } else { 52 });
        if checked {
            with_scratch::<BE, _>(module.ckks_encode_slots_checked_host_tmp_bytes(re.len()), |scratch| {
                module.ckks_encode_slots_checked_host_into(&mut pt, re, im, scratch)
            })?;
        } else {
            with_scratch::<BE, _>(module.ckks_encoding_host_tmp_bytes(re.len()), |scratch| {
                module.ckks_encode_all_slots_host_into(&mut pt, re, im, scratch)
            })?;
        }
        let mut expected = *shape;
        if real {
            expected.meta.slots = SlotsKind::Real;
        }
        let encoded = snapshot::<BE, _, Rg>(&pt);
        assert_eq!(encoded.layout, expected);
        Ok((pt, encoded))
    };

    let (generic_re, generic_im) = test_vector_1::<F>(slots);
    for k in [log_delta + 20, 128, 156] {
        let spec = layout(params, 0, k, log_delta, 0, SlotsKind::Complex);
        assert_eq!(
            encode(&spec, &generic_re, &generic_im, true)?.1,
            encode(&spec, &generic_re, &generic_im, false)?.1,
            "a passing nearest result changed at k = {k}"
        );
    }

    // Maximum error in units of 1/Δ.
    let error = |pt: &CKKSPlaintextOwned<BE, Rg>, re: &[F], im: &[F]| -> CKKSResult<f64> {
        let (mut got_re, mut got_im) = (vec![F::zero(); re.len()], vec![F::zero(); im.len()]);
        with_scratch::<BE, _>(module.ckks_encoding_host_tmp_bytes(re.len()), |scratch| {
            module.ckks_decode_all_slots_host_into(pt, &mut got_re, &mut got_im, scratch)
        })?;
        let parts = if real { 1 } else { 2 };
        Ok([(&got_re, re), (&got_im, im)][..parts]
            .iter()
            .flat_map(|(got, want)| got.iter().zip(want.iter()))
            .map(|(&g, &w)| (g - w).abs().to_f64().unwrap() * 2f64.powi(pt.log_delta() as i32))
            .fold(0.0, f64::max))
    };
    let bound = |m: usize| {
        let (rows, components) = if real { (2 * m - 1, m) } else { (m, 2 * m) };
        (rows as f64 * (4.0 * components as f64).ln() / 2.0).sqrt()
    };
    assert_eq!(error(&encode(&shape, &re, &im, false)?.0, &re, &im)?, slots as f64 * 0.375);
    let (pt, first) = encode(&shape, &re, &im, true)?;
    let within = error(&pt, &re, &im)?;
    assert!(within <= bound(slots), "checked slot error {within} exceeds {}", bound(slots));
    assert_eq!(first, encode(&shape, &re, &im, true)?.1, "two checked encodings differ");

    // The scaled constant 127.375 fits one limb at nearest. The first retry rounds to 128, the next fits.
    let narrow = layout(CKKSTestParams { base2k: 8, ..params }, 0, 8, 4, 0, SlotsKind::Complex);
    if !real && params.n >= 256 {
        let mut shape = narrow;
        shape.glwe_layout.n = 256usize.into();
        let mut input = vec![F::from_f64(127.0 / 16.0).unwrap(); 128];
        input[0] = F::from_f64(175.0 / 16.0).unwrap();
        let (pt, _) = encode(&shape, &input, &im[..128], true)?;
        assert!(error(&pt, &input, &im[..128])? <= bound(128));
    }

    let dirty = |spec: &CKKSLayout| fixture_plaintext::<BE, Rg>(module, spec, 53);
    let refuse = |mut pt: CKKSPlaintextOwned<BE, Rg>, re: &[F], im: &[F], bytes: usize| {
        let before = snapshot::<BE, _, Rg>(&pt);
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            module.ckks_encode_slots_checked_host_into(&mut pt, re, im, scratch)
        })
        .unwrap_err();
        assert_eq!(snapshot::<BE, _, Rg>(&pt), before, "refusal changed the plaintext: {err}");
        err
    };
    let bytes = module.ckks_encode_slots_checked_host_tmp_bytes(slots);
    let err = refuse(dirty(&shape), &re, &im, bytes - 1);
    assert_ckks_internal("one byte short", &err, "CKKS checked encoding needs");
    let mut bad_radix = dirty(&shape);
    bad_radix.set_base2k(Base2K(64));
    let empty = module.ckks_plaintext_alloc_from_infos(&layout(params, 0, 0, log_delta, 0, SlotsKind::Complex));
    for (pt, reason) in [
        (bad_radix, "plaintext base2k must be in [1, 63], got 64"),
        (empty, "checked encoding requires whole limbs within the plaintext allocation"),
    ] {
        let err = refuse(pt, &re, &im, bytes);
        assert_ckks_error(
            "invalid storage",
            &err,
            CKKSCompositionError::InvalidOperand {
                op,
                reason: reason.into(),
            },
        );
    }

    let invalid = |label: &str, spec: &CKKSLayout, re: &[F], im: &[F], reason: String| {
        let err = refuse(dirty(spec), re, im, module.ckks_encode_slots_checked_host_tmp_bytes(re.len()));
        assert_ckks_error(label, &err, CKKSCompositionError::InvalidOperand { op, reason });
    };
    invalid(
        "one slot short",
        &shape,
        &re[1..],
        &im[1..],
        format!(
            "a plaintext of degree {} encodes {slots} slots, got {} and {}",
            params.n,
            slots - 1,
            slots - 1
        ),
    );
    let mut replicated = shape;
    replicated.meta.slot_layout = SlotLayout::Replicated(ReplicatedLayout::new(2, 1, &[1, -1, 0, 1])?);
    invalid(
        "replicated layout",
        &replicated,
        &re,
        &im,
        "checked encoding takes the full slot layout".into(),
    );
    let mut bad_degree = shape;
    if !real {
        bad_degree.glwe_layout.n = 3usize.into();
        invalid(
            "odd degree",
            &bad_degree,
            &re[..1],
            &im[..1],
            "coefficient count 2 must equal plaintext degree 3".into(),
        );
    }
    bad_degree.glwe_layout.n = 6usize.into();
    let count = module.ckks_slots_of_degree::<Rg>(6);
    invalid(
        "non-power-of-two slots",
        &bad_degree,
        &re[..count],
        &im[..count],
        format!("encoding buffer length must be a power of two >= 2, got {}", 2 * count),
    );
    let mut bad_scale = shape;
    bad_scale.meta.scale = Scale::Log(128);
    invalid(
        "scale too high",
        &bad_scale,
        &re,
        &im,
        "checked encoding requires log_delta <= 127".into(),
    );
    invalid(
        "non-finite",
        &shape,
        &vec![F::nan(); slots],
        &im,
        "coefficient is not representable at the plaintext scale".into(),
    );
    let err = refuse(dirty(&narrow), &vec![F::from_f64(8.0).unwrap(); slots], &im, bytes);
    assert_ckks_error(
        "outside one limb",
        &err,
        CKKSCompositionError::PlaintextCoefficientOverflow { op, encoded_k: 8 },
    );

    if !real {
        // At 128 limbs the sentinel returned by fewest_limbs for an impossible positive value looks like a fit.
        let binary = layout(
            CKKSTestParams {
                n: 2,
                base2k: 1,
                ..params
            },
            0,
            128,
            0,
            0,
            SlotsKind::Complex,
        );
        invalid(
            "one-bit digits cannot hold a positive coefficient",
            &binary,
            &[F::one()],
            &im[..1],
            "coefficient exceeds the signed digit codec range".into(),
        );
        // A signed word just below its upper limit fits the allocation but subtracting its low digit wraps.
        for (k, scale, gap) in [(63, 62, 20), (156, 126, 100)] {
            if F::SIGNIFICAND_BITS > gap {
                let spec = layout(
                    CKKSTestParams {
                        n: 2,
                        base2k: 52,
                        ..params
                    },
                    0,
                    k,
                    scale,
                    0,
                    SlotsKind::Complex,
                );
                let almost_two = F::one() + F::one() - F::from_f64(2f64.powi(-(gap as i32))).unwrap();
                invalid(
                    "overflowing signed carry",
                    &spec,
                    &[almost_two],
                    &im[..1],
                    "coefficient exceeds the signed digit codec range".into(),
                );
            }
        }
    }

    // The smaller slot disappears in both the sum and difference. The scaled coefficients are already
    // integral at this magnitude, so all retries miss by at least eight units.
    if !real && F::SIGNIFICAND_BITS == 53 {
        let spec = layout(CKKSTestParams { n: 4, ..params }, 0, 60, 40, 0, SlotsKind::Complex);
        let input = [
            F::from_f64(2f64.powi(18)).unwrap(),
            F::from_f64(8.0 * 2f64.powi(-40)).unwrap(),
        ];
        invalid(
            "retry exhaustion",
            &spec,
            &input,
            &im[..2],
            "no representable rounding meets the slot error bound after 64 retries".into(),
        );
    }
    Ok(())
}
