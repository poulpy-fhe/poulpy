//! Registration of the `poulpy-gbfv` extension points.
//!
//! The homomorphic families are the reference and derived bodies, on the
//! device. Encoding and grid rounding are exact big-integer work whose result
//! every backend reaches bit for bit: they are staged through the host and
//! computed by the portable kernels, [`GBFVEncodingPlans`] and
//! [`GBFVGridPlan`]. No big-integer kernel runs on the device.

use dashu_int::UBig;
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, LWEInfos};
use poulpy_cpu_portable::{gbfv_encoding::GBFVEncodingPlans, gbfv_grid::GBFVGridPlan};
use poulpy_gbfv::{
    layouts::{GBFVResidues, GBFVResiduesBackendMut, GBFVResiduesBackendRef, GBFVResiduesInfos},
    oep::{GBFVEncodingImpl, GBFVGridImpl},
};
use poulpy_hal::{
    AlignedBuf,
    layouts::{Module, ScratchArena, VecZnx, ZnxViewMut},
};

use crate::{
    NTT4x30Gpu,
    runtime::{GpuMut, GpuRef, GpuRuntime},
};

/// A zeroed dense host container of `n` coefficients, `cols` columns and `size` limbs.
fn host_zeroed(n: usize, cols: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
    VecZnx::from_data(
        AlignedBuf::from(vec![0u8; VecZnx::<AlignedBuf, i64>::bytes_of(n, cols, size)]),
        n,
        cols,
        size,
    )
}

/// A dense host copy of the device view `a`: one transfer when the view is
/// dense, one per limb of a column otherwise.
fn download<RT: GpuRuntime>(a: &VecZnx<GpuRef<'_, RT>, i64>) -> VecZnx<AlignedBuf, i64> {
    let shape = a.shape();
    let mut host = host_zeroed(shape.n(), shape.cols(), shape.size());
    if shape.is_dense() {
        let bytes = host.data().len().min(a.data().len());
        a.data().region(0, bytes).read_prefix(&mut host.data_mut()[..bytes]);
        return host;
    }
    let limb_bytes = shape.n() * size_of::<i64>();
    for col in 0..shape.cols() {
        for limb in 0..shape.size() {
            let offset = shape.scalar_offset(col, limb) * size_of::<i64>();
            a.data()
                .region(offset, limb_bytes)
                .read_prefix(bytemuck::cast_slice_mut(host.at_mut(col, limb)));
        }
    }
    host
}

/// Writes the columns `cols` of the dense host container `host` into the device view `res`, of
/// the same degree and limb count: one transfer when the view is dense and every column is
/// written, one per limb of a column otherwise.
fn upload<RT: GpuRuntime>(res: &mut VecZnx<GpuMut<'_, RT>, i64>, host: &VecZnx<AlignedBuf, i64>, cols: std::ops::Range<usize>) {
    let shape = res.shape();
    assert!(
        shape.n() == host.n() && shape.size() == host.size() && shape.cols() == host.cols(),
        "staged container differs from the device view"
    );
    if shape.is_dense() && cols == (0..shape.cols()) {
        let bytes = host.data().len().min(res.data().len());
        res.data_mut().region_mut(0, bytes).write_prefix(&host.data()[..bytes]);
        return;
    }
    let limb_bytes = shape.n() * size_of::<i64>();
    for col in cols {
        for limb in 0..shape.size() {
            let offset = shape.scalar_offset(col, limb) * size_of::<i64>();
            res.data_mut()
                .region_mut(offset, limb_bytes)
                .write_prefix(bytemuck::cast_slice(poulpy_hal::layouts::ZnxView::at(host, col, limb)));
        }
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
        let residues: Vec<u8> = a
            .data
            .region(0, GBFVResidues::<AlignedBuf>::bytes_of(a.n(), a.limbs()))
            .to_host();
        let data = res.data_mut();
        // The encoder writes every limb of column 0: nothing is read back first.
        let mut host = host_zeroed(data.n(), data.cols(), data.size());
        plans.encode_slots(&mut host, base2k, &residues);
        upload(data, &host, 0..1);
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
        plans.decode_slots(&mut residues, &host_a, base2k);
        res.data.region_mut(0, bytes).write_prefix(&residues);
    }
}

unsafe impl<RT: GpuRuntime> GBFVGridImpl for NTT4x30Gpu<RT> {
    type GridPlan = GBFVGridPlan;

    fn gbfv_grid_plan_create(_module: &Module<Self>, m: &UBig) -> Self::GridPlan {
        GBFVGridPlan::new(m)
    }

    fn gbfv_round_to_grid_with_plan_tmp_bytes(_module: &Module<Self>, _n: usize, _plan: &Self::GridPlan) -> usize {
        0
    }

    fn gbfv_round_to_grid_with_plan(
        _module: &Module<Self>,
        plan: &Self::GridPlan,
        res: &mut GLWEBackendMut<'_, Self>,
        a: &GLWEBackendRef<'_, Self>,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        let res_base2k: usize = LWEInfos::base2k(res).as_usize();
        let res_k: usize = LWEInfos::k(res).as_usize();
        let a_base2k: usize = LWEInfos::base2k(a).as_usize();
        let host_a = download(a.data());
        let data = res.data_mut();
        // The rounding writes every limb of every column: nothing is read back first.
        let mut host = host_zeroed(data.n(), data.cols(), data.size());
        plan.round_to_grid(&mut host, res_base2k, res_k, &host_a, a_base2k);
        let cols = 0..data.cols();
        upload(data, &host, cols);
    }
}

/// The reference and derived families, on the device.
macro_rules! impl_gbfv {
    ($be:ty) => {
        ::poulpy_gbfv::impl_gbfv_encryption_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_add_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_mul_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_automorphism_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_linear_map_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_polynomial_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_keyswitch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_mod_switch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_inner_product_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!($be);
    };
}

#[cfg(feature = "enable-cuda")]
impl_gbfv!(crate::NTT4x30Cuda);
#[cfg(feature = "enable-hip")]
impl_gbfv!(crate::NTT4x30Hip);
#[cfg(any(feature = "enable-metal", feature = "enable-vulkan", feature = "enable-wgpu"))]
impl_gbfv!(crate::NTT4x30Wgpu);
