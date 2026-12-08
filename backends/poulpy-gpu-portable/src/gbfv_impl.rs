//! Registration of the `poulpy-gbfv` extension points.
//!
//! The homomorphic families, the grid rounding included, are the reference bodies, on the
//! device. The encoding is exact big-integer work whose result every backend reaches bit for
//! bit, staged through the host and computed by the portable kernels, [`GBFVEncodingPlans`].

use dashu_int::UBig;
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, LWEInfos};
use poulpy_cpu_portable::gbfv_encoding::GBFVEncodingPlans;
use poulpy_gbfv::{
    layouts::{GBFVResidues, GBFVResiduesBackendMut, GBFVResiduesBackendRef, GBFVResiduesInfos},
    oep::GBFVEncodingImpl,
};
use poulpy_hal::{
    AlignedBuf,
    layouts::{
        HostBytesBackend, Module, ScratchArena, Standard, VecZnx, ZnxView, ZnxViewMut, transfer_buf_into, vec_znx_alloc_zeroed,
    },
};

use crate::{
    NTT4x30Gpu,
    runtime::{GpuMut, GpuRef, GpuRuntime},
};

/// A dense host copy of the device view `a`: one transfer when the view is
/// dense, one per limb of a column otherwise.
fn download<RT: GpuRuntime>(a: &VecZnx<GpuRef<'_, RT>, i64>) -> VecZnx<AlignedBuf, i64> {
    let shape = a.shape();
    let mut host = vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(shape.n(), shape.cols(), shape.size());
    if shape.is_dense() {
        let bytes = host.data().len().min(a.data().len());
        transfer_buf_into(&a.data().region(0, bytes), &mut &mut host.data_mut()[..bytes]);
        return host;
    }
    let limb_bytes = shape.n() * size_of::<i64>();
    for col in 0..shape.cols() {
        for limb in 0..shape.size() {
            let offset = shape.scalar_offset(col, limb) * size_of::<i64>();
            transfer_buf_into(
                &a.data().region(offset, limb_bytes),
                &mut bytemuck::cast_slice_mut::<i64, u8>(host.at_mut(col, limb)),
            );
        }
    }
    host
}

/// Writes column 0 of the dense host container `host` into the device view `res`, of the same
/// shape: one transfer when the view is dense with one column, one per limb otherwise.
fn upload<RT: GpuRuntime>(res: &mut VecZnx<GpuMut<'_, RT>, i64>, host: &VecZnx<AlignedBuf, i64>) {
    let shape = res.shape();
    assert!(
        shape.n() == host.n() && shape.size() == host.size() && shape.cols() == host.cols(),
        "staged container differs from the device view"
    );
    if shape.is_dense() && shape.cols() == 1 {
        let bytes = host.data().len().min(res.data().len());
        transfer_buf_into(&&host.data()[..bytes], &mut res.data_mut().region_mut(0, bytes));
        return;
    }
    let limb_bytes = shape.n() * size_of::<i64>();
    for limb in 0..shape.size() {
        let offset = shape.scalar_offset(0, limb) * size_of::<i64>();
        res.data_mut()
            .region_mut(offset, limb_bytes)
            .write_prefix(bytemuck::cast_slice(host.at(0, limb)));
    }
}

unsafe impl<RT: GpuRuntime> GBFVEncodingImpl for NTT4x30Gpu<RT> {
    type Plans = GBFVEncodingPlans;

    fn gbfv_encoding_plans_create(_module: &Module<Self>, q: &UBig, roots: &[UBig]) -> Self::Plans {
        GBFVEncodingPlans::new(q, roots)
    }

    fn gbfv_encoding_with_plan_tmp_bytes(_module: &Module<Self>, _n: usize, _plans: &Self::Plans) -> usize {
        0
    }

    fn gbfv_encode_slots_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GBFVResiduesBackendRef<'_, Self>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let base2k: usize = LWEInfos::base2k(res).as_usize();
        let bytes: usize = GBFVResidues::<AlignedBuf>::bytes_of(a.n(), a.limbs());
        let mut residues: Vec<u8> = vec![0u8; bytes];
        transfer_buf_into(&a.data().region(0, bytes), &mut residues);
        let data = res.data_mut();
        // The encoder writes every limb of column 0: nothing is read back first.
        let mut host = vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(data.n(), data.cols(), data.size());
        plans.encode_slots(&mut host, base2k, &residues, &mut vec![0; plans.tmp_words(data.n())]);
        upload(data, &host);
    }

    fn gbfv_decode_slots_with_plan(
        _module: &Module<Self>,
        plans: &Self::Plans,
        res: &mut GBFVResiduesBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let base2k: usize = LWEInfos::base2k(a).as_usize();
        let host_a = download(a.data());
        let bytes: usize = GBFVResidues::<AlignedBuf>::bytes_of(res.n(), res.limbs());
        let mut residues: Vec<u8> = vec![0u8; bytes];
        plans.decode_slots(&mut residues, &host_a, base2k, &mut vec![0; plans.tmp_words(host_a.n())]);
        transfer_buf_into(&residues, &mut res.data_mut().region_mut(0, bytes));
    }
}

// The reference families, on the device.
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
::poulpy_gbfv::impl_gbfv_reference_full!(crate::NTT4x30Wgpu);
#[cfg(feature = "enable-cuda")]
::poulpy_gbfv::impl_gbfv_reference_full!(crate::NTT4x30Cuda);
#[cfg(feature = "enable-hip")]
::poulpy_gbfv::impl_gbfv_reference_full!(crate::NTT4x30Hip);
