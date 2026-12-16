use bytemuck::{cast_slice, cast_slice_mut};
use core::arch::x86_64::{
    __m256i, __m512i, _mm_cvtsi64_si128, _mm256_loadu_si256, _mm256_storeu_si256, _mm512_add_epi64, _mm512_and_si512,
    _mm512_cvtepi64_epi32, _mm512_cvtepu32_epi64, _mm512_mul_epu32, _mm512_set1_epi64, _mm512_setzero_si512, _mm512_srl_epi64,
    _mm512_srli_epi64, _mm512_sub_epi64,
};
use poulpy_cpu_portable::kernels::SendPtr;
use poulpy_cpu_portable::kernels::ntt4x30::{fused, mat_vec::BbcMeta, primes::Primes30, vec_znx_dft::NttMetaHandle};
use poulpy_cpu_portable::kernels::vec_znx::embedding_gap_portable;
use poulpy_hal::execution::TaskExecutor;
use poulpy_hal::layouts::{
    Backend, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, CrtWord, DataView, DataViewMut,
    HostDataMut, HostDataRef, Module, Ring, VecZnxBackendRef, VecZnxDftBackendMut, ZnxView, ZnxViewMut, check_degree,
};
use std::mem::size_of;

use super::{
    NTT4x30Avx512,
    arithmetic_avx512::{BARRETT_MU, POW32, Q_VEC, bcast_quad, canonical, cond_sub_512},
};

const GROUP: usize = 8;

#[inline(always)]
fn packed_row_offset(size: usize, limb: usize, group: usize) -> usize {
    (group * size + limb) * 4 * GROUP
}

#[inline(always)]
fn col_slice(raw: &[u32], n: usize, size: usize, col: usize) -> &[u32] {
    let stride = 4 * n * size;
    &raw[col * stride..(col + 1) * stride]
}

#[inline(always)]
fn col_slice_mut(raw: &mut [u32], n: usize, size: usize, col: usize) -> &mut [u32] {
    let stride = 4 * n * size;
    &mut raw[col * stride..(col + 1) * stride]
}

fn zero_res_limb<BE, Rg: Ring>(res: &mut VecZnxDftBackendMut<'_, BE, Rg>, col: usize, limb: usize)
where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    cast_slice_mut::<_, u32>(res.at_mut(col, limb)).fill(0);
}

#[inline(always)]
unsafe fn reduce_accum(meta: &BbcMeta<Primes30>, lo: __m512i, hi: __m512i) -> __m512i {
    unsafe {
        let mask = _mm512_set1_epi64(((1u64 << meta.h) - 1) as i64);
        let s2l = bcast_quad(meta.s2l_pow_red.as_ptr());
        let s2h = bcast_quad(meta.s2h_pow_red.as_ptr());
        let hi_lo = _mm512_and_si512(hi, mask);
        let hi_hi = _mm512_srl_epi64(hi, _mm_cvtsi64_si128(meta.h as i64));
        let x = _mm512_add_epi64(lo, _mm512_mul_epu32(hi_lo, s2l));
        let x = _mm512_add_epi64(x, _mm512_mul_epu32(hi_hi, s2h));
        canonical(
            x,
            bcast_quad(Q_VEC.as_ptr()),
            bcast_quad(BARRETT_MU.as_ptr()),
            bcast_quad(POW32.as_ptr()),
        )
    }
}

#[inline(always)]
unsafe fn accumulate_product(lo: &mut __m512i, hi: &mut __m512i, a: __m512i, b: __m512i) {
    unsafe {
        let mask32 = _mm512_set1_epi64(u32::MAX as i64);
        let product = _mm512_mul_epu32(a, b);
        *lo = _mm512_add_epi64(*lo, _mm512_and_si512(product, mask32));
        *hi = _mm512_add_epi64(*hi, _mm512_srli_epi64::<32>(product));
    }
}

#[inline(always)]
unsafe fn load_pair(row: *const u32, pair: usize) -> __m512i {
    unsafe { _mm512_cvtepu32_epi64(_mm256_loadu_si256(row.add(8 * pair) as *const __m256i)) }
}

#[derive(Clone, Copy)]
struct Rank1Dst {
    ptr: SendPtr<u32>,
    cols: usize,
    col: usize,
}

/// Stores `a0 * b0`, the cross term `a0 * b1 + a1 * b0` as `(a0 + a1) * (b0 + b1) - a0 * b0 - a1 * b1`, and
/// `a1 * b1` into `dst`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
unsafe fn conv_rank1_group(
    meta: &BbcMeta<Primes30>,
    dst: [Rank1Dst; 3],
    n: usize,
    min_size: usize,
    offset: usize,
    group: usize,
    a0: &[u32],
    a1: &[u32],
    a_size: usize,
    b0: &[u32],
    b1: &[u32],
    b_size: usize,
) {
    unsafe {
        let q = bcast_quad(Q_VEC.as_ptr());
        let q2 = _mm512_add_epi64(q, q);
        for k in 0..min_size {
            let k_abs = k + offset;
            let j_min = k_abs.saturating_sub(a_size - 1);
            let j_max = (k_abs + 1).min(b_size);
            let a_start = k_abs + 1 - j_max;
            let b_start = b_size - j_max;
            for pair in 0..GROUP / 2 {
                let mut d0_lo = _mm512_setzero_si512();
                let mut d0_hi = _mm512_setzero_si512();
                let mut ps_lo = _mm512_setzero_si512();
                let mut ps_hi = _mm512_setzero_si512();
                let mut d1_lo = _mm512_setzero_si512();
                let mut d1_hi = _mm512_setzero_si512();
                for row in 0..j_max - j_min {
                    let ao = packed_row_offset(a_size, a_start + row, group);
                    let bo = packed_row_offset(b_size, b_start + row, group);
                    let av0 = load_pair(a0.as_ptr().add(ao), pair);
                    let av1 = load_pair(a1.as_ptr().add(ao), pair);
                    let bv0 = load_pair(b0.as_ptr().add(bo), pair);
                    let bv1 = load_pair(b1.as_ptr().add(bo), pair);
                    accumulate_product(&mut d0_lo, &mut d0_hi, av0, bv0);
                    accumulate_product(&mut d1_lo, &mut d1_hi, av1, bv1);
                    accumulate_product(
                        &mut ps_lo,
                        &mut ps_hi,
                        cond_sub_512(_mm512_add_epi64(av0, av1), q),
                        cond_sub_512(_mm512_add_epi64(bv0, bv1), q),
                    );
                }
                let d0 = reduce_accum(meta, d0_lo, d0_hi);
                let d1 = reduce_accum(meta, d1_lo, d1_hi);
                let ps = reduce_accum(meta, ps_lo, ps_hi);
                // `ps + 2q - d0 - d1` lies in `(0, 3q)` for canonical inputs.
                let t = _mm512_sub_epi64(_mm512_add_epi64(ps, q2), _mm512_add_epi64(d0, d1));
                let ps = cond_sub_512(cond_sub_512(t, q), q);
                for (out, value) in dst.into_iter().zip([d0, ps, d1]) {
                    let ptr = out
                        .ptr
                        .get()
                        .add((k * out.cols + out.col) * 4 * n + group * 4 * GROUP + pair * 8);
                    _mm256_storeu_si256(ptr as *mut __m256i, _mm512_cvtepi64_epi32(value));
                }
            }
        }
    }
}

pub(crate) fn cnv_pvec_prepare_tmp_bytes(n: usize) -> usize {
    4 * n * size_of::<u64>()
}

/// Prepares `a` into `left`, `right`, or both; `right` alone takes `a` of any power-of-two degree dividing its own.
/// `base` is the module of `NTT4x30Avx512` that `module` shares its handle with.
fn prepare<BE, E: TaskExecutor, Rg: Ring>(
    base: &Module<NTT4x30Avx512>,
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
    poulpy_hal::layouts::assert_dense(a, "prepare");
    let (n, cols, size) = if let Some(res) = left.as_ref() {
        (res.n(), res.cols(), res.size())
    } else {
        let res = right.as_ref().unwrap();
        (res.n(), res.cols(), res.size())
    };
    check_degree::<BE>(module.n(), n);
    if left.is_some() {
        assert_eq!(a.n(), n, "prepare: a.n():{} != res.n():{n}", a.n());
    } else {
        embedding_gap_portable(n, a.n());
    }
    assert_eq!(a.cols(), cols, "a.cols():{} != res.cols():{cols}", a.cols());
    if let (Some(l), Some(r)) = (left.as_ref(), right.as_ref()) {
        assert_eq!(r.n(), n, "prepare: right.n():{} != left.n():{n}", r.n());
        assert_eq!(r.cols(), l.cols(), "right.cols():{} != left.cols():{}", r.cols(), l.cols());
        assert_eq!(r.size(), l.size(), "right.size():{} != left.size():{}", r.size(), l.size());
    }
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
                fused::forward_ring::<NTT4x30Avx512, Rg>(tables, n, a.at(col, limb), tmp);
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
            fused::forward_ring::<NTT4x30Avx512, Rg>(tables, n, a.at(col, limb), tmp);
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
    base: &Module<NTT4x30Avx512>,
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
    base: &Module<NTT4x30Avx512>,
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
    base: &Module<NTT4x30Avx512>,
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
/// `d0 = a0 * b0` and `d2 = a1 * b1` into columns 0 and 1 of `diag`, `d1 = a0 * b1 + a1 * b0` into
/// column 0 of `cross`.
pub(crate) unsafe fn cnv_tensor_rank1_cross_dft<R: Ring, E: TaskExecutor>(
    module: &Module<NTT4x30Avx512>,
    diag: &mut VecZnxDftBackendMut<'_, NTT4x30Avx512, R>,
    cross: &mut VecZnxDftBackendMut<'_, NTT4x30Avx512, R>,
    cnv_offset: usize,
    a: &CnvPVecLBackendRef<'_, NTT4x30Avx512, R>,
    b: &CnvPVecRBackendRef<'_, NTT4x30Avx512, R>,
) {
    assert!(diag.cols() >= 2 && cross.cols() >= 1);
    assert_eq!(
        cross.n(),
        diag.n(),
        "cnv_tensor_rank1_cross_dft: cross and diag degrees differ"
    );
    assert_eq!(
        cross.size(),
        diag.size(),
        "cnv_tensor_rank1_cross_dft: cross and diag sizes differ"
    );
    let (res_size, diag_cols, cross_cols) = (diag.size(), diag.cols(), cross.cols());
    let diag_ptr = SendPtr(cast_slice_mut::<_, u32>(diag.data_mut()).as_mut_ptr());
    let cross_ptr = SendPtr(cast_slice_mut::<_, u32>(cross.data_mut()).as_mut_ptr());
    let dst = [
        Rank1Dst {
            ptr: diag_ptr,
            cols: diag_cols,
            col: 0,
        },
        Rank1Dst {
            ptr: cross_ptr,
            cols: cross_cols,
            col: 0,
        },
        Rank1Dst {
            ptr: diag_ptr,
            cols: diag_cols,
            col: 1,
        },
    ];
    let min_size = unsafe { rank1_dft::<_, E>(module, dst, diag.n(), res_size, cnv_offset, a, b) };
    for limb in min_size..res_size {
        zero_res_limb(diag, 0, limb);
        zero_res_limb(diag, 1, limb);
        zero_res_limb(cross, 0, limb);
    }
}

/// Runs [`conv_rank1_group`] over every group and returns the number of limbs written: the
/// caller zeroes the limbs of `dst` from there to `res_size`.
unsafe fn rank1_dft<R: Ring, E: TaskExecutor>(
    module: &Module<NTT4x30Avx512>,
    dst: [Rank1Dst; 3],
    n: usize,
    res_size: usize,
    cnv_offset: usize,
    a: &CnvPVecLBackendRef<'_, NTT4x30Avx512, R>,
    b: &CnvPVecRBackendRef<'_, NTT4x30Avx512, R>,
) -> usize {
    assert!(a.cols() >= 2 && b.cols() >= 2);
    assert_eq!(a.n(), n, "cnv_tensor_rank1_dft: a.n():{} != res.n():{}", a.n(), n);
    assert_eq!(b.n(), n, "cnv_tensor_rank1_dft: b.n():{} != res.n():{}", b.n(), n);
    let (a_size, b_size) = (a.size(), b.size());
    if res_size == 0 || a_size == 0 || b_size == 0 {
        return 0;
    }
    let bound = a_size + b_size - 1;
    let offset = cnv_offset.min(bound);
    let min_size = res_size.min(bound - offset);
    let a_raw: &[u32] = cast_slice(a.data());
    let b_raw: &[u32] = cast_slice(b.data());
    let (a0, a1) = (col_slice(a_raw, n, a_size, 0), col_slice(a_raw, n, a_size, 1));
    let (b0, b1) = (col_slice(b_raw, n, b_size, 0), col_slice(b_raw, n, b_size, 1));
    E::for_each(n / GROUP, |group| unsafe {
        conv_rank1_group(
            module.get_bbc_meta(),
            dst,
            n,
            min_size,
            offset,
            group,
            a0,
            a1,
            a_size,
            b0,
            b1,
            b_size,
        )
    });
    min_size
}

pub(crate) fn cnv_tensor_rank1_dft_avx512_tmp_bytes(_res_size: usize, _a_size: usize, _b_size: usize) -> usize {
    0
}

pub(crate) fn cnv_by_const_apply_tmp_bytes(_res_size: usize, _a_size: usize, _b_size: usize) -> usize {
    0
}
