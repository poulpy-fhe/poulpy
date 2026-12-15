use bytemuck::{cast_slice, cast_slice_mut};
use core::arch::x86_64::{
    __m256i, _mm256_add_epi64, _mm256_and_si256, _mm256_castsi256_si128, _mm256_cvtepu32_epi64, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_mul_epu32, _mm256_set1_epi64x, _mm256_setzero_si256, _mm256_srli_epi64, _mm256_storeu_si256,
};
use poulpy_cpu_portable::kernels::SendPtr;
use poulpy_cpu_portable::kernels::ntt4x30::{mat_vec::BbcMeta, primes::Primes30};
use poulpy_cpu_portable::kernels::{RightRead, right_read_ntt, vec_znx::embedding_gap_portable};
use poulpy_hal::execution::TaskExecutor;
use poulpy_hal::layouts::{
    Backend, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, CrtWord, HostDataMut, HostDataRef,
    Module, Ring, VecZnxBackendRef, VecZnxDftBackendMut, ZnxView, ZnxViewMut, check_degree,
};
use std::mem::size_of;

use super::{
    arithmetic_avx::{BARRETT_MU, POW32, Q_VEC, cond_sub, reduce_b_to_canonical},
    mat_vec_avx::reduce_bbc,
    vec_znx_dft::pack_two_q120,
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
unsafe fn reduce_accum(meta: &BbcMeta<Primes30>, lo: __m256i, hi: __m256i) -> __m256i {
    unsafe {
        let x = reduce_bbc(
            lo,
            hi,
            _mm256_set1_epi64x(((1u64 << meta.h) - 1) as i64),
            meta.h,
            _mm256_loadu_si256(meta.s2l_pow_red.as_ptr() as *const __m256i),
            _mm256_loadu_si256(meta.s2h_pow_red.as_ptr() as *const __m256i),
        );
        reduce_b_to_canonical(
            x,
            _mm256_loadu_si256(Q_VEC.as_ptr() as *const __m256i),
            _mm256_loadu_si256(BARRETT_MU.as_ptr() as *const __m256i),
            _mm256_loadu_si256(POW32.as_ptr() as *const __m256i),
        )
    }
}

#[inline(always)]
unsafe fn accumulate_product(lo: &mut __m256i, hi: &mut __m256i, a: __m256i, b: __m256i) {
    unsafe {
        let mask32 = _mm256_set1_epi64x(u32::MAX as i64);
        let product = _mm256_mul_epu32(a, b);
        *lo = _mm256_add_epi64(*lo, _mm256_and_si256(product, mask32));
        *hi = _mm256_add_epi64(*hi, _mm256_srli_epi64::<32>(product));
    }
}

#[inline(always)]
unsafe fn load_coeff(row: *const u32, coeff: usize) -> __m256i {
    unsafe { _mm256_cvtepu32_epi64(core::arch::x86_64::_mm_loadu_si128(row.add(4 * coeff) as *const _)) }
}

/// `b` is read through `b_read`, whose [`RightRead::lane_table`] is `b_lanes`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
unsafe fn conv_group<const ACC: bool, const PAIRWISE: bool>(
    meta: &BbcMeta<Primes30>,
    res: SendPtr<u32>,
    res_col: usize,
    n: usize,
    res_cols: usize,
    min_size: usize,
    offset: usize,
    group: usize,
    a0: &[u32],
    a1: &[u32],
    a_size: usize,
    b0: &[u32],
    b1: &[u32],
    b_size: usize,
    b_read: RightRead,
    b_lanes: &[[u8; GROUP]; GROUP],
) {
    unsafe {
        let q = _mm256_loadu_si256(Q_VEC.as_ptr() as *const __m256i);
        // Row-0 offset of the slot each slot of the group reads; limb rows are `4 * GROUP` u32 apart.
        let (src, key) = b_read.block::<GROUP>(group);
        let (base, lanes) = (packed_row_offset(b_size, 0, src), &b_lanes[key]);
        let b_slots: [usize; GROUP] = std::array::from_fn(|l| base + 4 * lanes[l] as usize);
        for k in 0..min_size {
            let k_abs = k + offset;
            let j_min = k_abs.saturating_sub(a_size - 1);
            let j_max = (k_abs + 1).min(b_size);
            let a_start = k_abs + 1 - j_max;
            let b_start = b_size - j_max;
            for pair in 0..GROUP / 2 {
                let row0 = b_start * 4 * GROUP;
                let (b_off0, b_off1) = (b_slots[2 * pair] + row0, b_slots[2 * pair + 1] + row0);
                let mut lo0 = _mm256_setzero_si256();
                let mut hi0 = _mm256_setzero_si256();
                let mut lo1 = _mm256_setzero_si256();
                let mut hi1 = _mm256_setzero_si256();
                for row in 0..j_max - j_min {
                    let ao = packed_row_offset(a_size, a_start + row, group);
                    let ro = row * 4 * GROUP;
                    let mut av0 = load_coeff(a0.as_ptr().add(ao), 2 * pair);
                    let mut av1 = load_coeff(a0.as_ptr().add(ao), 2 * pair + 1);
                    let mut bv0 = load_coeff(b0.as_ptr().add(b_off0 + ro), 0);
                    let mut bv1 = load_coeff(b0.as_ptr().add(b_off1 + ro), 0);
                    if PAIRWISE {
                        av0 = cond_sub(_mm256_add_epi64(av0, load_coeff(a1.as_ptr().add(ao), 2 * pair)), q);
                        av1 = cond_sub(_mm256_add_epi64(av1, load_coeff(a1.as_ptr().add(ao), 2 * pair + 1)), q);
                        bv0 = cond_sub(_mm256_add_epi64(bv0, load_coeff(b1.as_ptr().add(b_off0 + ro), 0)), q);
                        bv1 = cond_sub(_mm256_add_epi64(bv1, load_coeff(b1.as_ptr().add(b_off1 + ro), 0)), q);
                    }
                    accumulate_product(&mut lo0, &mut hi0, av0, bv0);
                    accumulate_product(&mut lo1, &mut hi1, av1, bv1);
                }
                let value0 = reduce_accum(meta, lo0, hi0);
                let value1 = reduce_accum(meta, lo1, hi1);
                let dst = res.get().add((k * res_cols + res_col) * 4 * n + group * 4 * GROUP + pair * 8);
                if ACC {
                    let old = _mm256_loadu_si256(dst as *const __m256i);
                    let old0 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(old));
                    let old1 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(old));
                    _mm256_storeu_si256(
                        dst as *mut __m256i,
                        pack_two_q120(
                            cond_sub(_mm256_add_epi64(old0, value0), q),
                            cond_sub(_mm256_add_epi64(old1, value1), q),
                        ),
                    );
                } else {
                    _mm256_storeu_si256(dst as *mut __m256i, pack_two_q120(value0, value1));
                }
            }
        }
    }
}

pub(crate) fn cnv_pvec_prepare_tmp_bytes(n: usize) -> usize {
    4 * n * size_of::<u64>()
}

#[target_feature(enable = "avx2")]
unsafe fn pack_prepared_limb(dst: *mut u32, src: &[u64], n: usize, size: usize, limb: usize) {
    unsafe {
        let q = _mm256_loadu_si256(super::arithmetic_avx::Q_VEC.as_ptr() as *const __m256i);
        let mu = _mm256_loadu_si256(super::arithmetic_avx::BARRETT_MU.as_ptr() as *const __m256i);
        let pow32 = _mm256_loadu_si256(super::arithmetic_avx::POW32.as_ptr() as *const __m256i);
        for group in 0..n / GROUP {
            let dst_off = packed_row_offset(size, limb, group);
            for pair in 0..GROUP / 2 {
                let src_off = group * 4 * GROUP + pair * 8;
                let a = super::arithmetic_avx::reduce_b_to_canonical(
                    _mm256_loadu_si256(src.as_ptr().add(src_off) as *const __m256i),
                    q,
                    mu,
                    pow32,
                );
                let b = super::arithmetic_avx::reduce_b_to_canonical(
                    _mm256_loadu_si256(src.as_ptr().add(src_off + 4) as *const __m256i),
                    q,
                    mu,
                    pow32,
                );
                _mm256_storeu_si256(dst.add(dst_off + pair * 8) as *mut __m256i, pack_two_q120(a, b));
            }
        }
    }
}

/// Prepares `a` into `left`, `right`, or both; `right` alone takes `a` of any power-of-two degree dividing its own.
///
/// `dft(n, dst, src)` is the forward transform of `src`, embedded at degree `n`, into `dst`, one `u64` per residue.
fn prepare<BE, E: TaskExecutor, Rg: Ring>(
    module: &Module<BE>,
    left: Option<&mut CnvPVecLBackendMut<'_, BE, Rg>>,
    right: Option<&mut CnvPVecRBackendMut<'_, BE, Rg>>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
    dft: impl Fn(usize, &mut [u64], &[i64]) + Send + Sync,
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
    // A full-degree input at 2^16 or 2^17 takes the split transform; an embedded one takes `dft`.
    let split = matches!(n, 65536 | 131072) && a.n() == n;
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
                if split {
                    super::split::forward_ring::<Rg>(a.at(col,limb),tmp);
                    for (dst,row) in dst_l.into_iter().chain(dst_r) {
                        super::split::pack(dst.add(32*row),tmp,n,size);
                    }
                    return;
                }
                dft(n, tmp, a.at(col, limb));
                for (dst, row) in dst_l.into_iter().chain(dst_r) {
                    pack_prepared_limb(dst, tmp, n, size, row);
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
            if split {
                super::split::forward_ring::<Rg>(a.at(col, limb), tmp);
                // SAFETY: each column holds `size` rows of 4 * n words; `pack` writes row `row` of every group.
                for (dst, row) in [(dst_l.as_deref_mut(), limb), (dst_r.as_deref_mut(), size - 1 - limb)] {
                    if let Some(dst) = dst {
                        unsafe { super::split::pack(dst.as_mut_ptr().add(32 * row), tmp, n, size) };
                    }
                }
                continue;
            }
            dft(n, tmp, a.at(col, limb));
            if let Some(dst) = dst_l.as_deref_mut() {
                unsafe { pack_prepared_limb(dst.as_mut_ptr(), tmp, n, size, limb) };
            }
            if let Some(dst) = dst_r.as_deref_mut() {
                unsafe { pack_prepared_limb(dst.as_mut_ptr(), tmp, n, size, size - 1 - limb) };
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
    module: &Module<BE>,
    res: &mut CnvPVecLBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
    dft: impl Fn(usize, &mut [u64], &[i64]) + Send + Sync,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    prepare::<BE, E, Rg>(module, Some(res), None, a, tmp, dft);
}

pub(crate) fn cnv_pvec_right_prepare<BE, E: TaskExecutor, Rg: Ring>(
    module: &Module<BE>,
    res: &mut CnvPVecRBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
    dft: impl Fn(usize, &mut [u64], &[i64]) + Send + Sync,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    prepare::<BE, E, Rg>(module, None, Some(res), a, tmp, dft);
}

pub(crate) fn cnv_pvec_self_prepare<BE, E: TaskExecutor, Rg: Ring>(
    module: &Module<BE>,
    left: &mut CnvPVecLBackendMut<'_, BE, Rg>,
    right: &mut CnvPVecRBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    tmp: &mut [u64],
    dft: impl Fn(usize, &mut [u64], &[i64]) + Send + Sync,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    prepare::<BE, E, Rg>(module, Some(left), Some(right), a, tmp, dft);
}

pub(crate) fn cnv_apply_dft_tmp_bytes(_res_size: usize, _a_size: usize, _b_size: usize) -> usize {
    0
}

#[allow(clippy::too_many_arguments)]
unsafe fn apply<BE, E: TaskExecutor, const ACC: bool, const PAIRWISE: bool, Rg: Ring>(
    module: &Module<BE>,
    meta: &BbcMeta<Primes30>,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    a0_col: usize,
    a1_col: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    b0_col: usize,
    b1_col: usize,
    b_galois: i64,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, res_size, a_size, b_size) = (res.n(), res.size(), a.size(), b.size());
    check_degree::<BE>(module.n(), n);
    assert_eq!(a.n(), n, "a.n():{} != res.n():{n}", a.n());
    let b_read = right_read_ntt::<Rg>(n, b.n(), b_galois, BE::MIN_DEGREE);
    if res_size == 0 || a_size == 0 || b_size == 0 {
        if !ACC {
            for limb in 0..res_size {
                zero_res_limb(res, res_col, limb);
            }
        }
        return;
    }
    let bound = a_size + b_size - 1;
    let offset = cnv_offset.min(bound);
    let min_size = res_size.min(bound - offset);
    let a_raw: &[u32] = cast_slice(a.raw());
    let b_raw: &[u32] = cast_slice(b.raw());
    let a0 = col_slice(a_raw, n, a_size, a0_col);
    let a1 = col_slice(a_raw, n, a_size, a1_col);
    let b0 = col_slice(b_raw, b.n(), b_size, b0_col);
    let b1 = col_slice(b_raw, b.n(), b_size, b1_col);
    let res_cols = res.cols();
    assert!(res_col < res_cols, "convolution: result column out of range");
    let res_ptr = SendPtr(cast_slice_mut::<_, u32>(res.raw_mut()).as_mut_ptr());
    let b_lanes = b_read.lane_table::<GROUP>();
    E::for_each(n / GROUP, |group| unsafe {
        conv_group::<ACC, PAIRWISE>(
            meta, res_ptr, res_col, n, res_cols, min_size, offset, group, a0, a1, a_size, b0, b1, b_size, b_read, &b_lanes,
        )
    });
    if !ACC {
        for limb in min_size..res_size {
            zero_res_limb(res, res_col, limb);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn cnv_apply_dft<BE, E: TaskExecutor, Rg: Ring>(
    module: &Module<BE>,
    meta: &BbcMeta<Primes30>,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    b_col: usize,
    b_galois: i64,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    unsafe {
        apply::<BE, E, false, false, Rg>(
            module, meta, cnv_offset, res, res_col, a, a_col, a_col, b, b_col, b_col, b_galois,
        )
    };
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn cnv_apply_dft_add<BE, E: TaskExecutor, Rg: Ring>(
    module: &Module<BE>,
    meta: &BbcMeta<Primes30>,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    a_col: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    b_col: usize,
    b_galois: i64,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    unsafe {
        apply::<BE, E, true, false, Rg>(
            module, meta, cnv_offset, res, res_col, a, a_col, a_col, b, b_col, b_col, b_galois,
        )
    };
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn cnv_pairwise_apply_dft<BE, E: TaskExecutor, Rg: Ring>(
    module: &Module<BE>,
    meta: &BbcMeta<Primes30>,
    cnv_offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    res_col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    i: usize,
    j: usize,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    if i == j {
        unsafe { apply::<BE, E, false, false, Rg>(module, meta, cnv_offset, res, res_col, a, i, i, b, i, i, 1) };
    } else {
        unsafe { apply::<BE, E, false, true, Rg>(module, meta, cnv_offset, res, res_col, a, i, j, b, i, j, 1) };
    }
}

pub(crate) fn cnv_by_const_apply_tmp_bytes(_res_size: usize, _a_size: usize, _b_size: usize) -> usize {
    0
}
