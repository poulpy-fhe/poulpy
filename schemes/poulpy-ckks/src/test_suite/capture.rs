//! Tests of the kernels of the scheme on the capturing backend: each writes what the backend writes, with a tap and
//! without one, and reports to the tap the columns it declares.

use poulpy_core::{
    GLWEFill,
    capture::{CaptureBase, Captured},
    layouts::{GLWELayout, GLWEToBackendRef},
};
use poulpy_hal::{
    layouts::{EncodedRole, Module, Ring, VecZnxBackendRef, ZnxView, vec_znx_alloc_zeroed, vec_znx_backend_mut},
    test_suite::download_vec_znx,
};
use poulpy_vhe::capture::{Capturing, ColumnEvent, Tap, capture_ring};

use crate::{
    CKKSLayout, CKKSModuleInfos, GLWEPlaintextMeta, Scale, SlotLayout, SlotsKind,
    api::{CKKSEncodingOps, CKKSRoundOps},
    layouts::{CKKSCiphertextAlloc, CKKSCiphertextOwned, CKKSEncodingBuffer, CKKSPlaintextAlloc, CKKSPlaintextOwned},
    oep::{CKKSEncodingImpl, CKKSRoundImpl, CKKSShapedRoundingObserveImpl},
    shaping::{ShapingProfile, ShapingUnit},
    test_suite::parity::helpers::{fixture_ciphertext, snapshot, with_scratch},
};

/// Column `col` of `a`, on the host.
fn words<BE: CaptureBase<Rg>, Rg: Ring>(module: &Module<BE>, a: &VecZnxBackendRef<'_, BE, Rg>, col: usize) -> Vec<i64> {
    let mut column = vec_znx_alloc_zeroed::<BE, Rg>(a.n(), 1, a.size());
    BE::vec_znx_copy(module, &mut vec_znx_backend_mut::<BE, Rg>(&mut column), 0, a, col);
    download_vec_znx::<BE, Rg>(&column).raw().to_vec()
}

/// A tap that keeps every column a run reports, in order.
struct Reports(Vec<(ColumnEvent, Vec<i64>)>);

impl<BE: CaptureBase<Rg>, Rg: Ring> Tap<BE, Rg> for Reports {
    fn column(&mut self, module: &Module<BE>, event: ColumnEvent, column: &VecZnxBackendRef<'_, BE, Rg>, col: usize) {
        self.0.push((event, words(module, column, col)));
    }
}

/// The column of the next report, a normalization.
fn normalized(reports: &mut impl Iterator<Item = (ColumnEvent, Vec<i64>)>) -> Vec<i64> {
    match reports.next() {
        Some((ColumnEvent::Normalize(_), words)) => words,
        other => panic!("a rounding reports {other:?} in place of a normalization"),
    }
}

/// What `run` reports on the capturing backend of `module`, or nothing when it runs without a tap.
fn reported<BE: CaptureBase<Rg>, Rg: Ring>(
    module: &Module<BE>,
    tapped: bool,
    run: impl FnOnce(&Module<Capturing<BE>>),
) -> Vec<(ColumnEvent, Vec<i64>)> {
    let mut reports = Reports(Vec::new());
    let captured = module.reinterpret::<Capturing<BE>>();
    if tapped {
        capture_ring::<BE, Rg, _>(&mut reports, || run(captured));
    } else {
        run(captured);
    }
    reports.0
}

fn layout(n: usize, base2k: usize, rank: usize, k: usize, slot_layout: SlotLayout) -> CKKSLayout {
    CKKSLayout {
        glwe_layout: GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(base2k - 1),
            slots: SlotsKind::Real,
            log_sparsity: 0,
            slot_layout,
        },
    }
}

/// The rounding of a ciphertext, plain and shaped. A plain rounding reports one normalization per column. A shaped
/// one reports per column the digits it drops, the preimage of the shaping polynomial and their exact product, the
/// correction and the output, and declares the polynomial once, before it is first used.
pub fn test_ckks_round_captured<BE, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    BE: CaptureBase<Rg> + CKKSRoundImpl<Rg> + CKKSShapedRoundingObserveImpl<Rg>,
    Module<BE>: GLWEFill<BE, Rg>,
    Module<Capturing<BE>>: CKKSRoundOps<Capturing<BE>, Rg>,
{
    let (n, rank, lambda): (usize, usize, usize) = (module.n(), 2, base2k / 2);
    let replicated = ShapingUnit::U4_10.layout(2).unwrap();
    let profile = ShapingProfile::<Rg>::try_new(&replicated).unwrap();
    assert!(lambda <= profile.max_pass_bits());
    for slot_layout in [SlotLayout::Full, SlotLayout::Replicated(replicated)] {
        let a: CKKSCiphertextOwned<BE, Rg> =
            fixture_ciphertext(module, &layout(n, base2k, rank, 3 * base2k + 1, slot_layout), 11);
        let res_infos = layout(n, base2k, rank, 3 * base2k + 1 - lambda, slot_layout);
        let mut plain: CKKSCiphertextOwned<BE, Rg> = module.ckks_ciphertext_alloc_from_infos(&res_infos);
        with_scratch::<BE, _>(module.ckks_round_tmp_bytes(&plain, &a), |scratch| {
            module.ckks_round(&mut plain, &a, scratch)
        })
        .unwrap();

        for tapped in [false, true] {
            let mut res: CKKSCiphertextOwned<BE, Rg> = module.ckks_ciphertext_alloc_from_infos(&res_infos);
            let reports = reported::<BE, Rg>(module, tapped, |captured| {
                with_scratch::<BE, _>(captured.ckks_round_tmp_bytes(&res, &a), |scratch| {
                    captured.ckks_round(
                        &mut Captured::new(&mut res),
                        &Captured::new(&a),
                        &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                    )
                })
                .unwrap();
            });
            assert_eq!(snapshot::<BE, _, Rg>(&res), snapshot::<BE, _, Rg>(&plain));
            if !tapped {
                continue;
            }
            let res = GLWEToBackendRef::<BE, Rg>::to_backend_ref(&res);
            let mut reports = reports.into_iter();
            for col in 0..=rank {
                if slot_layout != SlotLayout::Full {
                    let low = normalized(&mut reports);
                    let (mut h, mut gh) = (vec![0; n], vec![0; n]);
                    profile.shaped_multiple_host(lambda, &low, &mut h, &mut gh);
                    let constant = ColumnEvent::Encoded {
                        role: EncodedRole::Constant,
                        base2k: lambda,
                    };
                    let private = ColumnEvent::Private {
                        base2k: lambda,
                        k: lambda,
                    };
                    let declared = (col == 0).then(|| (constant, profile.polynomial().to_vec()));
                    let shaped = [(private, h), (ColumnEvent::Limbs { base2k: lambda }, gh)];
                    for expected in declared.into_iter().chain(shaped) {
                        assert_eq!(reports.next(), Some(expected));
                    }
                    normalized(&mut reports);
                }
                assert_eq!(normalized(&mut reports), words(module, res.data(), col));
            }
            assert_eq!(reports.next(), None);
        }
    }
}

/// The encodings of slots and of coefficients. Each declares its column once, with the role it is given or as a
/// plaintext, once it succeeds. A materialized plaintext is not declared.
pub fn test_ckks_encoding_captured<BE, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    BE: CaptureBase<Rg> + CKKSEncodingImpl<f64, Rg>,
{
    type C<BE> = Capturing<BE>;
    let n: usize = module.n();
    let buffer = |len: usize| {
        let values: Vec<f64> = (0..len).map(|i| (i % 7) as f64 / 8.0 - 0.375).collect();
        CKKSEncodingBuffer::<BE::OwnedBuf, f64>::from_host::<BE>(&values)
    };
    let infos = layout(n, base2k, 0, 2 * base2k + 1, SlotLayout::Full);
    let fresh = || -> CKKSPlaintextOwned<BE, Rg> { module.ckks_plaintext_alloc_from_infos(&infos) };
    for role in [None, Some(EncodedRole::Plaintext), Some(EncodedRole::Constant)] {
        for slots in [false, true] {
            // Planar slots, or coefficients.
            let len: usize = if slots { 2 * module.ckks_max_slots::<Rg>() } else { n };
            let mut plain = fresh();
            if slots {
                CKKSEncodingOps::<BE, f64, Rg>::ckks_encode_slots_into(module, &mut plain, &mut buffer(len)).unwrap();
            } else {
                CKKSEncodingOps::<BE, f64, Rg>::ckks_encode_coeffs_into(module, &mut plain, &buffer(len)).unwrap();
            }
            for tapped in [false, true] {
                let mut res = fresh();
                let reports = reported::<BE, Rg>(module, tapped, |captured| {
                    let (mut pt, mut values) = (Captured::new(&mut res), buffer(len));
                    match (slots, role) {
                        (false, None) => CKKSEncodingOps::<C<BE>, f64, Rg>::ckks_encode_coeffs_into(captured, &mut pt, &values),
                        (false, Some(role)) => {
                            CKKSEncodingOps::<C<BE>, f64, Rg>::ckks_encode_coeffs_with_role(captured, &mut pt, &values, role)
                        }
                        (true, None) => CKKSEncodingOps::<C<BE>, f64, Rg>::ckks_encode_slots_into(captured, &mut pt, &mut values),
                        (true, Some(role)) => {
                            CKKSEncodingOps::<C<BE>, f64, Rg>::ckks_encode_slots_with_role(captured, &mut pt, &mut values, role)
                        }
                    }
                    .unwrap();
                });
                assert_eq!(snapshot::<BE, _, Rg>(&res), snapshot::<BE, _, Rg>(&plain));
                let declared = tapped.then(|| {
                    let role = role.unwrap_or(EncodedRole::Plaintext);
                    let res = GLWEToBackendRef::<BE, Rg>::to_backend_ref(&res);
                    (ColumnEvent::Encoded { role, base2k }, words(module, res.data(), 0))
                });
                assert_eq!(reports, Vec::from_iter(declared));
            }
        }
    }
    let mut res = fresh();
    let reports = reported::<BE, Rg>(module, true, |captured| {
        let mut pt = Captured::new(&mut res);
        CKKSEncodingOps::<C<BE>, f64, Rg>::ckks_encode_coeffs_into(captured, &mut pt, &buffer(n - 1)).unwrap_err();
        <C<BE> as CKKSEncodingImpl<f64, Rg>>::ckks_materialize_coeffs_into(captured, &mut pt, &buffer(n)).unwrap();
        <C<BE> as CKKSEncodingImpl<f64, Rg>>::ckks_materialize_slots_into(
            captured,
            &mut pt,
            &mut buffer(2 * module.ckks_max_slots::<Rg>()),
        )
        .unwrap();
    });
    assert_eq!(reports, []);
}

/// Registers the captured roundings and encodings of a backend on both rings at the given degree and radix.
#[macro_export]
macro_rules! ckks_capture_test_suite {
    ($($(#[$attr:meta])* $name:ident: $be:ty, n = $n:expr, base2k = $base2k:expr;)+) => {$(
        $(#[$attr])*
        mod $name {
            use ::poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};
            use $crate::test_suite::capture;

            #[test]
            fn test_ckks_round_captured() {
                let module = Module::<$be>::new($n);
                capture::test_ckks_round_captured::<$be, Standard>(&module, $base2k);
                capture::test_ckks_round_captured::<$be, ConjugateInvariant>(&module, $base2k);
            }

            #[test]
            fn test_ckks_encoding_captured() {
                let module = Module::<$be>::new($n);
                capture::test_ckks_encoding_captured::<$be, Standard>(&module, $base2k);
                capture::test_ckks_encoding_captured::<$be, ConjugateInvariant>(&module, $base2k);
            }
        }
    )+};
}
