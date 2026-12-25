//! Registration of the `poulpy-gbfv` extension points.
//!
//! The homomorphic families, the grid rounding included, are the reference bodies, on the
//! device. The encoding runs the kernels of [`crate::gbfv_codec`] on every runtime, and its
//! results are those of the CPU backends bit for bit.

use dashu_int::UBig;
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, LWEInfos};
use poulpy_gbfv::{
    layouts::{GBFVResiduesBackendMut, GBFVResiduesBackendRef, GBFVResiduesInfos},
    oep::GBFVEncodingImpl,
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    NTT4x30Gpu,
    gbfv_codec::GBFVDevicePlans,
    hal_impl::{column_mut, column_ref},
    runtime::GpuRuntime,
};

unsafe impl<RT: GpuRuntime> GBFVEncodingImpl for NTT4x30Gpu<RT> {
    type Plans = GBFVDevicePlans<RT>;

    fn gbfv_encoding_plans_create(_module: &Module<Self>, q: &UBig, roots: &[UBig]) -> Self::Plans {
        GBFVDevicePlans::new(q, roots)
    }

    fn gbfv_encoding_with_plan_tmp_bytes(_module: &Module<Self>, n: usize, plans: &Self::Plans) -> usize {
        plans.bytes(n)
    }

    fn gbfv_encode_slots_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GBFVResiduesBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let base2k = res.base2k().as_usize();
        let bytes = plans.bytes(a.n());
        let (work, _) = scratch.borrow().take_region(bytes);
        let Some(column) = column_mut(res.data_mut(), 0) else { return };
        let a = a.data().binding().expect("residue storage");
        plans.encode(
            &column,
            base2k,
            &a,
            &work.binding_overwritten(bytes).expect("scratch storage"),
        );
    }

    fn gbfv_decode_slots_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GBFVResiduesBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let base2k = a.base2k().as_usize();
        let bytes = plans.bytes(res.n());
        let (work, _) = scratch.borrow().take_region(bytes);
        let Some(column) = column_ref(a.data(), 0) else {
            // No limbs, so every slot is zero.
            res.data_mut().region_mut(0, bytes).write_prefix(&[]);
            return;
        };
        let res = res.data().binding_overwritten(bytes).expect("residue storage");
        plans.decode(
            &res,
            &column,
            base2k,
            &work.binding_overwritten(bytes).expect("scratch storage"),
        );
    }
}

// The reference families, on the device.
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
::poulpy_gbfv::impl_gbfv_reference_full!(crate::NTT4x30Wgpu);
#[cfg(feature = "enable-cuda")]
::poulpy_gbfv::impl_gbfv_reference_full!(crate::NTT4x30Cuda);
#[cfg(feature = "enable-hip")]
::poulpy_gbfv::impl_gbfv_reference_full!(crate::NTT4x30Hip);
