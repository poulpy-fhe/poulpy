use bytemuck::cast_slice_mut;
use poulpy_cpu_portable::kernels::SendPtr;
use poulpy_cpu_portable::kernels::ntt4x30::{fused, primes::Primes30};
use poulpy_cpu_portable::kernels::vec_znx::embedding_gap_portable;
use poulpy_hal::execution::TaskExecutor;
use poulpy_hal::layouts::{
    Backend, CnvPVecLBackendMut, CnvPVecRBackendMut, CrtWord, HostDataMut, HostDataRef, Module, Ring, VecZnxBackendRef, ZnxView,
    ZnxViewMut, check_degree,
};
use std::mem::size_of;

use super::NTT4x30Avx;

const GROUP: usize = 8;

#[inline(always)]
fn packed_row_offset(size: usize, limb: usize, group: usize) -> usize {
    (group * size + limb) * 4 * GROUP
}

#[inline(always)]
fn col_slice_mut(raw: &mut [u32], n: usize, size: usize, col: usize) -> &mut [u32] {
    let stride = 4 * n * size;
    &mut raw[col * stride..(col + 1) * stride]
}

pub(crate) fn cnv_pvec_prepare_tmp_bytes(n: usize) -> usize {
    4 * n * size_of::<u64>()
}

/// The checks of the prepare of `a` into `left`, `right`, or both, made before any write. Returns the degree, columns
/// and limbs of the prepared forms.
pub(crate) fn check_prepare<BE: Backend, Rg: Ring>(
    module: &Module<BE>,
    left: Option<&CnvPVecLBackendMut<'_, BE, Rg>>,
    right: Option<&CnvPVecRBackendMut<'_, BE, Rg>>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
) -> (usize, usize, usize) {
    poulpy_hal::layouts::assert_dense(a, "prepare");
    let (n, cols, size) = if let Some(res) = left {
        (res.n(), res.cols(), res.size())
    } else {
        let res = right.unwrap();
        (res.n(), res.cols(), res.size())
    };
    check_degree::<BE>(module.n(), n);
    if left.is_some() {
        assert_eq!(a.n(), n, "prepare: a.n():{} != res.n():{n}", a.n());
    } else {
        embedding_gap_portable(n, a.n());
    }
    assert_eq!(a.cols(), cols, "a.cols():{} != res.cols():{cols}", a.cols());
    if let (Some(l), Some(r)) = (left, right) {
        assert_eq!(r.n(), n, "prepare: right.n():{} != left.n():{n}", r.n());
        assert_eq!(r.cols(), l.cols(), "right.cols():{} != left.cols():{}", r.cols(), l.cols());
        assert_eq!(r.size(), l.size(), "right.size():{} != left.size():{}", r.size(), l.size());
    }
    (n, cols, size)
}

/// Prepares `a` into `left`, `right`, or both; `right` alone takes `a` of any power-of-two degree dividing its own.
/// `base` is the module of `NTT4x30Avx` that `module` shares its handle with.
fn prepare<BE, E: TaskExecutor, Rg: Ring>(
    base: &Module<NTT4x30Avx>,
    module: &Module<BE>,
    left: Option<&mut CnvPVecLBackendMut<'_, BE, Rg>>,
    right: Option<&mut CnvPVecRBackendMut<'_, BE, Rg>>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, cols, size) = check_prepare(module, left.as_deref(), right.as_deref(), a);
    let min_size = size.min(a.size());
    let tables = super::split_tables(base);
    let mut left = left.map(|res| cast_slice_mut::<_, u32>(res.raw_mut()));
    let mut right = right.map(|res| cast_slice_mut::<_, u32>(res.raw_mut()));
    let task_count = cols * size;
    if E::is_parallel() && task_count > 1 {
        let stride = 4 * n * size;
        let col_ptr = |data: &mut [u32]| {
            assert!(data.len() >= cols * stride);
            SendPtr(data.as_mut_ptr())
        };
        let left_ptr = left.as_deref_mut().map(col_ptr);
        let right_ptr = right.as_deref_mut().map(col_ptr);
        // Tasks write the rows of distinct limbs of distinct columns: the rows of one limb interleave with the others.
        // SAFETY: the columns lie within the buffers, checked above, and each task is the only one on the rows of its limb.
        E::for_each_chunked(task_count, tmp, 4 * n, |tmp, task| unsafe {
            let col = task / size;
            let limb = task % size;
            let dst_l = left_ptr.map(|ptr| (ptr.get().add(col * stride), limb));
            let dst_r = right_ptr.map(|ptr| (ptr.get().add(col * stride), size - 1 - limb));
            if limb < min_size {
                fused::forward_ring::<NTT4x30Avx, Rg>(tables, n, a.at(col, limb), tmp);
                for (dst, row) in dst_l.into_iter().chain(dst_r) {
                    super::split::pack(dst.add(32 * row), tmp, n, size);
                }
            } else {
                for (dst, row) in dst_l.into_iter().chain(dst_r) {
                    for group in 0..n / GROUP {
                        std::slice::from_raw_parts_mut(dst.add(packed_row_offset(size, row, group)), 4 * GROUP).fill(0);
                    }
                }
            }
        });
        return;
    }

    let tmp = &mut tmp[..4 * n];
    for col in 0..cols {
        let mut dst_l = left.as_deref_mut().map(|data| col_slice_mut(data, n, size, col));
        let mut dst_r = right.as_deref_mut().map(|data| col_slice_mut(data, n, size, col));
        for limb in 0..min_size {
            fused::forward_ring::<NTT4x30Avx, Rg>(tables, n, a.at(col, limb), tmp);
            // SAFETY: each column holds `size` rows of 4 * n words; `pack` writes row `row` of every group.
            for (dst, row) in [(dst_l.as_deref_mut(), limb), (dst_r.as_deref_mut(), size - 1 - limb)] {
                if let Some(dst) = dst {
                    unsafe { super::split::pack(dst.as_mut_ptr().add(32 * row), tmp, n, size) };
                }
            }
        }
        for limb in min_size..size {
            for group in 0..n / GROUP {
                if let Some(dst) = dst_l.as_deref_mut() {
                    let off = packed_row_offset(size, limb, group);
                    dst[off..off + 4 * GROUP].fill(0);
                }
                if let Some(dst) = dst_r.as_deref_mut() {
                    let off = packed_row_offset(size, size - 1 - limb, group);
                    dst[off..off + 4 * GROUP].fill(0);
                }
            }
        }
    }
}

pub(crate) fn cnv_pvec_left_prepare<BE, E: TaskExecutor, Rg: Ring>(
    base: &Module<NTT4x30Avx>,
    module: &Module<BE>,
    res: &mut CnvPVecLBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    prepare::<BE, E, Rg>(base, module, Some(res), None, a, tmp);
}

pub(crate) fn cnv_pvec_right_prepare<BE, E: TaskExecutor, Rg: Ring>(
    base: &Module<NTT4x30Avx>,
    module: &Module<BE>,
    res: &mut CnvPVecRBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    prepare::<BE, E, Rg>(base, module, None, Some(res), a, tmp);
}

pub(crate) fn cnv_pvec_self_prepare<BE, E: TaskExecutor, Rg: Ring>(
    base: &Module<NTT4x30Avx>,
    module: &Module<BE>,
    left: &mut CnvPVecLBackendMut<'_, BE, Rg>,
    right: &mut CnvPVecRBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    prepare::<BE, E, Rg>(base, module, Some(left), Some(right), a, tmp);
}

pub(crate) fn cnv_apply_dft_tmp_bytes(_res_size: usize, _a_size: usize, _b_size: usize) -> usize {
    0
}
pub(crate) fn cnv_by_const_apply_tmp_bytes(_res_size: usize, _a_size: usize, _b_size: usize) -> usize {
    0
}
