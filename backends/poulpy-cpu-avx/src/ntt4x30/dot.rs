//! Sum a complete diagonal bucket, or a full limb convolution, before
//! reducing. All inputs are in the stock packed AVX layout.
use super::{
    arithmetic_avx::{BARRETT_MU, POW32, Q_VEC},
    center::canonical,
};
use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30;
use poulpy_cpu_portable::kernels::{RightRead, SendPtr, right_read_ntt};
use poulpy_hal::{execution::TaskExecutor, layouts::*};
use std::arch::x86_64::*;
type V = __m256i;
#[inline(always)]
unsafe fn load(q: &[u64; 4]) -> V {
    unsafe { _mm256_loadu_si256(q.as_ptr().cast()) }
}
#[inline(always)]
unsafe fn pack(x: V, y: V) -> V {
    unsafe {
        let r = |z| canonical(z, load(&Q_VEC), load(&BARRETT_MU), load(&POW32));
        let v = _mm256_blend_epi32::<0xaa>(r(x), _mm256_slli_epi64::<32>(r(y)));
        _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7))
    }
}
/// Fast case of cnv_apply_dft_sum for one-limb plaintext diagonals.
///
/// Each right operand is read as the stock convolution reads it, through [`right_read_ntt`]:
/// a diagonal stored at a smaller degree, or under a Galois element, takes this path too.
pub(crate) fn diagonal<Rg: Ring, BE, E: TaskExecutor>(
    offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    col: usize,
    terms: &[CnvDftAccTerm<'_, BE, Rg>],
) -> bool
where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, o, cols) = (res.n(), res.size(), res.cols());
    if offset != 0
        || n % 8 != 0
        || !(1..=4).contains(&terms.len())
        || terms.iter().any(|t| t.a.n() != n || t.a.size() != o || t.b.size() != 1)
    {
        return false;
    }
    assert!(col < cols);
    check_cnv_dft_terms::<BE, Rg>(n, terms);
    let mut inputs = [(&[][..], &[][..]); 4];
    let mut reads = [RightRead::IDENTITY; 4];
    let mut lanes = [[[0u8; 8]; 8]; 4];
    for (i, t) in terms.iter().enumerate() {
        let x = cast_slice::<_, u32>(t.a.raw());
        let y = cast_slice::<_, u32>(t.b.raw());
        let b_n = t.b.n();
        let (p, q) = (t.a_col * 4 * n * o, t.b_col * 4 * b_n);
        inputs[i] = (&x[p..p + 4 * n * o], &y[q..q + 4 * b_n]);
        reads[i] = right_read_ntt::<Rg>(n, b_n, t.b_galois, BE::MIN_DEGREE);
        lanes[i] = reads[i].lane_table::<8>();
    }
    let buf = cast_slice_mut::<_, u32>(res.raw_mut());
    assert!(buf.len() >= 4 * n * cols * o);
    let dst = SendPtr::new(buf.as_mut_ptr());
    let mut slots = [0u8; 6];
    E::for_each_chunked(n / 8, &mut slots, 1, |_, g| unsafe {
        let ptr = dst.get().add(32 * g);
        // The offset of the stored coefficient each coefficient of group g reads, per term.
        let mut at = [[0usize; 8]; 4];
        for t in 0..terms.len() {
            let (src, key) = reads[t].block::<8>(g);
            at[t] = std::array::from_fn(|l| 32 * src + 4 * lanes[t][key][l] as usize);
        }
        match terms.len() {
            4 => diag::<4>(n, o, cols, col, ptr, g, &inputs, &at),
            3 => diag::<3>(n, o, cols, col, ptr, g, &inputs, &at),
            2 => diag::<2>(n, o, cols, col, ptr, g, &inputs, &at),
            _ => diag::<1>(n, o, cols, col, ptr, g, &inputs, &at),
        }
    });
    true
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn diag<const T: usize>(
    n: usize,
    o: usize,
    cols: usize,
    col: usize,
    dst: *mut u32,
    g: usize,
    inputs: &[(&[u32], &[u32]); 4],
    at: &[[usize; 8]; 4],
) {
    unsafe {
        // A group holds eight coefficients; `at` locates the right operand's.
        // Distinct output groups, sizes checked above.
        let read = |s: &[u32], i| _mm256_cvtepu32_epi64(_mm_loadu_si128(s.as_ptr().add(i).cast()));
        for k in 0..o {
            let z = dst.add(4 * n * (k * cols + col));
            for i in 0..4 {
                // <=4*(q-1)^2 < 2^62.
                let mut a = _mm256_setzero_si256();
                let mut b = a;
                for t in 0..T {
                    let l = (g * o + k) * 32 + 8 * i;
                    let (x, y) = inputs[t];
                    a = _mm256_add_epi64(a, _mm256_mul_epu32(read(x, l), read(y, at[t][2 * i])));
                    b = _mm256_add_epi64(b, _mm256_mul_epu32(read(x, l + 4), read(y, at[t][2 * i + 1])));
                }
                _mm256_storeu_si256(z.add(8 * i).cast(), pack(a, b));
            }
        }
    }
}

/// Expand four coefficients per row. Pairwise sums are reduced before centering.
#[inline(always)]
unsafe fn fill<const PAIR: bool>(dst: &mut [[V; 4]; 32], x: &[u32], y: &[u32], count: usize, group: usize, off: usize) {
    unsafe {
        let q = _mm256_setr_epi32(
            Q_VEC[0] as i32,
            Q_VEC[1] as i32,
            Q_VEC[2] as i32,
            Q_VEC[3] as i32,
            Q_VEC[0] as i32,
            Q_VEC[1] as i32,
            Q_VEC[2] as i32,
            Q_VEC[3] as i32,
        );
        for (j, row) in dst.iter_mut().enumerate().take(count) {
            for p in 0..2 {
                let idx = (group * count + j) * 32 + off + 8 * p;
                let mut v = _mm256_loadu_si256(x.as_ptr().add(idx).cast());
                if PAIR {
                    v = _mm256_add_epi32(v, _mm256_loadu_si256(y.as_ptr().add(idx).cast()));
                    v = _mm256_min_epu32(v, _mm256_sub_epi32(v, q));
                }
                v = _mm256_sub_epi32(v, _mm256_and_si256(q, _mm256_cmpgt_epi32(v, _mm256_srli_epi32::<1>(q))));
                row[p * 2] = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(v));
                row[p * 2 + 1] = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(v));
            }
        }
    }
}
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv4<const PAIR: bool>(
    n: usize,
    rcols: usize,
    min_size: usize,
    offset: usize,
    group: usize,
    off: usize,
    a0: &[u32],
    a1: &[u32],
    al: usize,
    b0: &[u32],
    b1: &[u32],
    bl: usize,
    dst: *mut u32,
) {
    unsafe {
        let mut x = [[_mm256_setzero_si256(); 4]; 32];
        let mut y = x;
        fill::<PAIR>(&mut x, a0, a1, al, group, off);
        fill::<PAIR>(&mut y, b0, b1, bl, group, off);
        let bias = _mm256_slli_epi64::<33>(load(&Q_VEC));
        for k in 0..min_size {
            let end = (k + offset + 1).min(bl);
            let start = (k + offset + 1).saturating_sub(al);
            let l = k + offset + 1 - end;
            let r = bl - end;
            // Each lane accumulates <=32 centered products. As in
            // center.rs, the biased result is a non-wrapping u64.
            let mut z = [bias; 4];
            for i in 0..end - start {
                for (h, zh) in z.iter_mut().enumerate() {
                    let a = x.get_unchecked(l + i)[h];
                    let b = y.get_unchecked(r + i)[h];
                    *zh = _mm256_add_epi64(*zh, _mm256_mul_epi32(a, b));
                }
            }
            let ptr = dst.add(k * rcols * 4 * n + group * 32 + off);
            _mm256_storeu_si256(ptr.cast(), pack(z[0], z[1]));
            _mm256_storeu_si256(ptr.add(8).cast(), pack(z[2], z[3]));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dense<E: TaskExecutor, const PAIR: bool>(
    n: usize,
    rcols: usize,
    col: usize,
    min_size: usize,
    offset: usize,
    a0: &[u32],
    a1: &[u32],
    al: usize,
    b0: &[u32],
    b1: &[u32],
    bl: usize,
    out: &mut [u32],
) {
    assert!(n.is_multiple_of(8) && col < rcols && al <= 32 && bl <= 32 && min_size > 0 && offset + min_size < al + bl);
    assert!(a0.len() >= 4 * n * al && a1.len() >= 4 * n * al && b0.len() >= 4 * n * bl && b1.len() >= 4 * n * bl);
    assert!(out.len() >= 4 * n * rcols * min_size);
    let dst = SendPtr::new(out.as_mut_ptr());
    let mut slots = [0u8; 6];
    // Output groups are disjoint. The checked slices hold 32*u32
    // per limb of each group. RHS limb order is already reversed.
    E::for_each_chunked(n / 8, &mut slots, 1, |_, g| unsafe {
        let ptr = dst.get().add(col * 4 * n);
        for off in [0, 16] {
            conv4::<PAIR>(n, rcols, min_size, offset, g, off, a0, a1, al, b0, b1, bl, ptr);
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_dense<Rg: Ring, BE, E: TaskExecutor, const PAIR: bool>(
    m: &Module<BE>,
    offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    col: usize,
    a: &CnvPVecLBackendRef<'_, BE, Rg>,
    i: usize,
    j: usize,
    b: &CnvPVecRBackendRef<'_, BE, Rg>,
    u: usize,
    v: usize,
) -> bool
where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, o, cols, al, bl) = (res.n(), res.size(), res.cols(), a.size(), b.size());
    if n % 8 != 0
        || n != a.n()
        || n != b.n()
        || o == 0
        || al == 0
        || bl < 2
        || al > 32
        || bl > 32
        || offset >= al + bl
        || o >= al + bl - offset
    {
        return false;
    }
    check_degree::<BE>(m.n(), n);
    assert!(i < a.cols() && j < a.cols() && u < b.cols() && v < b.cols());
    let xs = cast_slice::<_, u32>(a.raw());
    let ys = cast_slice::<_, u32>(b.raw());
    let x = |t: usize| &xs[4 * n * al * t..4 * n * al * (t + 1)];
    let y = |t: usize| &ys[4 * n * bl * t..4 * n * bl * (t + 1)];
    dense::<E, PAIR>(
        n,
        cols,
        col,
        o,
        offset,
        x(i),
        x(j),
        al,
        y(u),
        y(v),
        bl,
        cast_slice_mut(res.raw_mut()),
    );
    true
}
