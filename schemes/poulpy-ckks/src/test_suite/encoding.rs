//! Reim encoder encode/decode round-trip test.

use crate::CKKSModuleInfos;
use crate::Scale;
use crate::{CKKSResult, layouts::CKKSPlaintextOwned};
use poulpy_core::layouts::{Base2K, LWEInfos};
#[cfg(feature = "capture")]
use poulpy_hal::layouts::EncodedRole;
use poulpy_hal::{
    api::ReimNew,
    layouts::{HostBytesBackend, Module, Standard, ZnxView},
};

use crate::SlotsKind;
use crate::{
    CKKSInfos, CoeffsMeta, GLWEPlaintextMeta, SetCKKSInfos, SlotLayout,
    layouts::{CKKSPlaintextAlloc, ckks_encode_host_constants},
    test_suite::reference_encoder::ReferenceEncoder,
    test_suite::{
        CKKSTestParams,
        helpers::{TestContextBackend, TestScalar, assert_precision_for_log_delta, test_vector_1},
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
    use crate::test_suite::{
        helpers::assert_ckks_error,
        parity::{
            helpers::{fixture_plaintext, snapshot},
            layout,
        },
    };
    use crate::{CKKSCompositionError, SlotsKind, api::CKKSEncodingOps, layouts::CKKSEncodingBuffer};
    use poulpy_core::layouts::LWEInfos;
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
    use crate::test_suite::{
        helpers::assert_ckks_error,
        parity::{
            helpers::{fixture_plaintext, snapshot, with_scratch},
            layout,
        },
    };
    use crate::{CKKSCompositionError, SlotsKind, api::CKKSEncodingHostOps};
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
