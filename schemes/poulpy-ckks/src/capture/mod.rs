//! CKKS kernel adapters and metadata on the two core operand views.
use poulpy_core::{capture::BaseOperand, layouts::IntPolyInfos};
use poulpy_hal::layouts::{Backend, Module, ModulePlanCache, Ring, VecZnxBackendMut, VecZnxBackendRef};
use poulpy_vhe::capture::Capturing;

use crate::{
    CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, CKKSResult as Result, SetCKKSInfos,
    api::CKKSEncodingScalar,
    layouts::{CKKSEncodingBufferBackendMut, CKKSEncodingBufferBackendRef},
    oep::{CKKSEncodingImpl, CKKSShapedRoundingImpl, CKKSShapedRoundingObserveImpl},
    shaping::ShapingProfile,
};

impl<T: std::ops::Deref<Target: crate::CKKSInfos>, B> crate::CKKSInfos for poulpy_core::capture::Captured<T, B> {}
impl<T: std::ops::Deref<Target: crate::CKKSInfos>, B> crate::CKKSInfos for BaseOperand<T, B> {}

// SAFETY: the base kernel receives the original module and views.
unsafe impl<B: Backend<ZnxWord = i64> + CKKSShapedRoundingObserveImpl<Rg> + 'static, Rg: Ring> CKKSShapedRoundingImpl<Rg>
    for Capturing<B>
{
    fn ckks_shaped_round_correction(
        module: &Module<Self>,
        carry: &mut VecZnxBackendMut<'_, Self, Rg>,
        h: &mut VecZnxBackendMut<'_, Self, Rg>,
        low: &VecZnxBackendRef<'_, Self, Rg>,
        profile: &ShapingProfile<Rg>,
        lambda: usize,
    ) {
        use poulpy_vhe::capture::{ColumnEvent, report, report_constant};
        let base = module.reinterpret::<B>();
        report_constant::<B, Rg>(base, lambda, profile.polynomial());
        if report::<B, Rg, _>(|tap| {
            B::ckks_shaped_round_observe(base, carry, h, low, profile, lambda, |preimage, product| {
                tap.column(
                    base,
                    ColumnEvent::Private {
                        base2k: lambda,
                        k: lambda,
                    },
                    &preimage,
                    0,
                );
                tap.column(base, ColumnEvent::Limbs { base2k: lambda }, &product, 0);
            });
        })
        .is_none()
        {
            B::ckks_shaped_round_correction(base, carry, h, low, profile, lambda);
        }
    }
}

// SAFETY: the base encoder runs on its own module, plans and storage.
unsafe impl<B: CKKSEncodingImpl<F, Rg> + 'static, F: CKKSEncodingScalar, Rg: Ring> CKKSEncodingImpl<F, Rg> for Capturing<B> {
    type Plans = B::Plans;
    fn ckks_encoding_plan_cache(module: &Module<Self>) -> &ModulePlanCache {
        B::ckks_encoding_plan_cache(module.reinterpret())
    }
    fn ckks_encoding_plans_create(module: &Module<Self>) -> Result<Self::Plans> {
        B::ckks_encoding_plans_create(module.reinterpret())
    }
    fn ckks_quantize_coeffs_into<P>(
        module: &Module<Self>,
        pt: &mut P,
        coeffs: &CKKSEncodingBufferBackendRef<'_, Self, F>,
    ) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<Self, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        B::ckks_quantize_coeffs_into(module.reinterpret(), &mut BaseOperand::<_, B>::new(pt), coeffs)
    }
    fn ckks_dequantize_coeffs_into<P>(
        module: &Module<Self>,
        pt: &P,
        coeffs: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<Self, Rg> + IntPolyInfos,
    {
        B::ckks_dequantize_coeffs_into(module.reinterpret(), &BaseOperand::<_, B>::new(pt), coeffs)
    }
    fn ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(
        module: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> Result<()> {
        B::ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(module.reinterpret(), plans, values)
    }
    fn ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(
        module: &Module<Self>,
        plans: &Self::Plans,
        values: &mut CKKSEncodingBufferBackendMut<'_, Self, F>,
    ) -> Result<()> {
        B::ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(module.reinterpret(), plans, values)
    }
}
