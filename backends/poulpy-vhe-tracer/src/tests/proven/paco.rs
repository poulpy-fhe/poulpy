use super::*;
use poulpy_ckks::layouts::{CKKSCiphertextAlloc, PaCoDFTPlan, PaCoPlan};
use poulpy_core::layouts::{GLWEToBackendMut, GLWEToBackendRef};

pub(super) fn plan() -> PaCoPlan {
    let factor = |units| PaCoDFTPlan::new(vec![units], vec![1], 12, 4, 1.0).unwrap();
    PaCoPlan::new(4, 2, 2, 8)
        .unwrap()
        .with_evaluation(12, 4, factor(3), factor(1))
        .unwrap()
}

#[test]
fn ship_intermediate_is_refused() {
    use poulpy_ckks::{api::CKKSShipOps, layouts::ShipPlan};
    let plan = ShipPlan::new(4, 1, 12, 4, 2, 2, 2, 1).unwrap();
    let m = Module::<Tracer>::new(plan.n() as u64);
    let b = 8usize.into();
    let src = m.ckks_ciphertext_alloc::<Standard>(b, 8usize.into());
    let complex = false;
    let err = CKKSShipOps::<Tracer, f64>::ckks_ship_coeff_encodings_tmp_bytes(&m, b, complex, &plan).unwrap_err();
    ckks::refused(err, "ckks_ship_coeff_encodings");
    let err =
        CKKSShipOps::<Tracer, f64>::ckks_ship_coeff_encodings(&m, b, complex, &src, &plan, &mut ScratchOwned::alloc(0).borrow())
            .err()
            .unwrap();
    ckks::refused(err, "ckks_ship_coeff_encodings");
}

#[test]
fn staged_encoders_check_scratch_before_reading_input() {
    use poulpy_ckks::{
        CKKSError, Scale, SetGLWEPlaintextInfos,
        api::{CKKSEncodingHostOps, CKKSShipOps},
        layouts::{PaCoContext, ShipPlan},
        oep::CKKSPaCoCoeffEncodingImpl,
        reference::paco::{paco_branch_encodings, paco_branch_encodings_tmp_bytes},
    };
    use poulpy_core::layouts::SetK;
    let m = Module::<BE>::new(16);
    let b = 8usize.into();
    let plan = plan();
    let bytes = CKKSEncodingHostOps::<BE, f64>::ckks_encoding_host_tmp_bytes(&m, 8);
    let ctx = PaCoContext::<BE, f64>::compile(&m, b, plan, &mut ScratchOwned::alloc(bytes).borrow()).unwrap();
    let ship = ShipPlan::new(4, 1, 12, 4, 2, 2, 2, 1).unwrap();
    for extended in [false, true] {
        let mut src = m.ckks_ciphertext_alloc::<Standard>(b, if extended { 16usize.into() } else { 8usize.into() });
        src.set_k(8usize.into());
        src.set_scale(Scale::Log(6));
        src.set_log_sparsity(2);
        GLWEToBackendMut::<BE>::set_canonical(&mut src, !extended);
        src.data_mut().raw_mut().fill(7);
        let before = src.data().raw().to_vec();
        macro_rules! short {
            ($bytes:expr,|$s:ident|$call:expr) => {{
                let bytes = $bytes.unwrap();
                let mut scratch = ScratchOwned::<BE>::alloc(bytes);
                let (mut arena, _) = scratch.borrow().split_at(bytes - 1);
                let $s = &mut arena;
                assert!(matches!($call, Err(CKKSError::Internal(_))));
                assert_eq!(before, src.data().raw());
                assert_eq!(GLWEToBackendRef::<BE>::is_canonical(&src), !extended);
            }};
        }
        short!(BE::ckks_paco_coeff_encodings_tmp_bytes(&m, &ctx, &src), |s| {
            BE::ckks_paco_coeff_encodings(&m, &src, &ctx, s)
        });
        short!(
            CKKSShipOps::<BE, f64>::ckks_ship_coeff_encodings_tmp_bytes(&m, b, false, &ship),
            |s| CKKSShipOps::<BE, f64>::ckks_ship_coeff_encodings(&m, b, false, &src, &ship, s)
        );
        for shift in [0, ctx.branch_shifts(2).unwrap().nth(1).unwrap()] {
            short!(paco_branch_encodings_tmp_bytes(&m, &src, &ctx, shift != 0), |s| {
                paco_branch_encodings(&m, &src, &ctx, shift, s)
            });
        }
    }
}
