//! Convolutions and sums of convolutions that reduce each output once. All inputs are in the
//! packed AVX layout, and every output equals the reference convolution's.
use super::{
    arithmetic_avx::{BARRETT_MU, POW32, Q_VEC, canonical, cond_sub},
    center::{CENTERED_TERMS, LAZY},
};
use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30;
use poulpy_cpu_portable::kernels::{RightRead, SendPtr, right_read_ntt};
use poulpy_hal::{
    execution::{TaskExecutor, worker_count},
    layouts::*,
};
use std::arch::x86_64::*;
type V = __m256i;

/// Runs `task` on every index below `count`, one contiguous span of indices per worker of the executor, so that
/// tasks of equal cost keep a pool of any width busy.
pub(super) fn spans<E: TaskExecutor>(count: usize, task: impl Fn(usize) + Send + Sync) {
    if count == 0 {
        return;
    }
    let workers = worker_count::<E>(count, count);
    let span = count.div_ceil(workers);
    E::for_each(workers, |worker| {
        for index in worker * span..((worker + 1) * span).min(count) {
            task(index);
        }
    });
}

/// Terms of a sum gathered on the stack for one pass of [`sum`] over the result, about 3 KiB: each further
/// batch costs one more read and write of the result column.
const TERMS_PER_PASS: usize = 16;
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
/// `cnv_apply_dft_sum`: one-limb diagonals of the result's width at offset 0, four at most, take
/// [`diag`]; every other sum takes [`sum`], [`TERMS_PER_PASS`] terms at a time. Each right operand is read
/// through [`right_read_ntt`], as a convolution reads it.
pub(crate) fn cnv_apply_dft_sum<Rg: Ring, BE, E: TaskExecutor>(
    m: &Module<BE>,
    offset: usize,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    col: usize,
    terms: &[CnvDftAccTerm<'_, BE, Rg>],
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, o, cols) = (res.n(), res.size(), res.cols());
    check_degree::<BE>(m.n(), n);
    check_cnv_dft_terms::<BE, Rg>(n, terms);
    assert!(col < cols, "convolution: result column out of range");
    let read = |t: &CnvDftAccTerm<'_, BE, Rg>| right_read_ntt::<Rg>(n, t.b.n(), t.b_galois, BE::MIN_DEGREE);
    let fast = offset == 0 && (1..=4).contains(&terms.len()) && terms.iter().all(|t| t.a.size() == o && t.b.size() == 1);
    if !fast {
        let term = |t| Term::of(n, t, read(t));
        let buf = cast_slice_mut::<_, u32>(res.raw_mut());
        assert!(buf.len() >= 4 * n * cols * o);
        let dst = SendPtr::new(buf.as_mut_ptr());
        if terms.is_empty() {
            // SAFETY: the buffer holds `cols * o` limbs of `4 * n` words.
            unsafe { sum::<E, false, false>(n, dst, cols, col, o, offset, &[]) };
        }
        for (pass, batch) in terms.chunks(TERMS_PER_PASS).enumerate() {
            let mut parts = [term(&batch[0]); TERMS_PER_PASS];
            for (part, t) in parts.iter_mut().zip(batch) {
                *part = term(t);
            }
            let parts = &parts[..batch.len()];
            // SAFETY: the buffer holds `cols * o` limbs of `4 * n` words.
            unsafe {
                if pass == 0 {
                    sum::<E, false, false>(n, dst, cols, col, o, offset, parts)
                } else {
                    sum::<E, false, true>(n, dst, cols, col, o, offset, parts)
                }
            };
        }
        return;
    }
    let mut reads = [RightRead::IDENTITY; 4];
    let mut inputs = [(&[][..], &[][..]); 4];
    let mut lanes = [[[0u8; 8]; 8]; 4];
    for (i, t) in terms.iter().enumerate() {
        reads[i] = read(t);
        let x = cast_slice::<_, u32>(t.a.raw());
        let y = cast_slice::<_, u32>(t.b.raw());
        let b_n = t.b.n();
        let (p, q) = (t.a_col * 4 * n * o, t.b_col * 4 * b_n);
        inputs[i] = (&x[p..p + 4 * n * o], &y[q..q + 4 * b_n]);
        lanes[i] = reads[i].lane_table::<8>();
    }
    let buf = cast_slice_mut::<_, u32>(res.raw_mut());
    assert!(buf.len() >= 4 * n * cols * o);
    let dst = SendPtr::new(buf.as_mut_ptr());
    spans::<E>(n / 8, |g| unsafe {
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
}

/// One term of a sum of convolutions: `a[a0] (+ a[a1])` against `b[b0] (+ b[b1])`, columns of
/// packed operands, `b` read through `read`.
#[derive(Clone, Copy)]
pub(super) struct Term<'a> {
    a0: &'a [u32],
    a1: &'a [u32],
    a_size: usize,
    b0: &'a [u32],
    b1: &'a [u32],
    b_size: usize,
    read: RightRead,
    lanes: [[u8; 8]; 8],
}

impl<'a> Term<'a> {
    /// The term `t` of a sum, `b` read through `read`.
    fn of<BE, Rg: Ring>(n: usize, t: &'a CnvDftAccTerm<'_, BE, Rg>, read: RightRead) -> Self
    where
        BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
        for<'b> BE::BufRef<'b>: HostDataRef,
    {
        Self::new(
            n,
            t.a.raw(),
            t.a.size(),
            t.a_col,
            t.a_col,
            t.b.raw(),
            t.b.n(),
            t.b.size(),
            t.b_col,
            t.b_col,
            read,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new<W: bytemuck::Pod>(
        n: usize,
        a: &'a [W],
        a_size: usize,
        a0: usize,
        a1: usize,
        b: &'a [W],
        b_n: usize,
        b_size: usize,
        b0: usize,
        b1: usize,
        read: RightRead,
    ) -> Self {
        let (a, b) = (cast_slice::<_, u32>(a), cast_slice::<_, u32>(b));
        let (sa, sb) = (4 * n * a_size, 4 * b_n * b_size);
        Self {
            a0: &a[a0 * sa..(a0 + 1) * sa],
            a1: &a[a1 * sa..(a1 + 1) * sa],
            a_size,
            b0: &b[b0 * sb..(b0 + 1) * sb],
            b1: &b[b1 * sb..(b1 + 1) * sb],
            b_size,
            read,
            lanes: read.lane_table::<8>(),
        }
    }
}

/// Limb `k` of `res[res_col]` gets `Σ_t a_t ⊛ b_t` at limb `k`, plus its old value with `ACC`, and 0 past
/// every term's product. With `PAIR` each operand is the sum of its two columns. Limbs, offsets and
/// zeroed limbs follow the reference convolution term by term.
///
/// # Safety
/// `res` holds `res_cols * res_size` limbs of `4 * n` words and no other thread writes them.
#[allow(clippy::too_many_arguments)]
unsafe fn sum<E: TaskExecutor, const PAIR: bool, const ACC: bool>(
    n: usize,
    res: SendPtr<u32>,
    res_cols: usize,
    res_col: usize,
    res_size: usize,
    cnv_offset: usize,
    terms: &[Term],
) {
    spans::<E>(n / 8, |g| unsafe {
        let (q, mu, pow) = (load(&Q_VEC), load(&BARRETT_MU), load(&POW32));
        let read = |s: &[u32], i: usize| _mm256_cvtepu32_epi64(_mm_loadu_si128(s.as_ptr().add(i).cast()));
        let operand = |s0: &[u32], s1: &[u32], i: usize| {
            if PAIR {
                cond_sub(_mm256_add_epi64(read(s0, i), read(s1, i)), q)
            } else {
                read(s0, i)
            }
        };
        for k in 0..res_size {
            let dst = res.get().add((k * res_cols + res_col) * 4 * n + 32 * g);
            let mut acc = [_mm256_setzero_si256(); 8];
            if ACC {
                for (c, z) in acc.iter_mut().enumerate() {
                    *z = _mm256_cvtepu32_epi64(_mm_loadu_si128(dst.add(4 * c).cast()));
                }
            }
            let mut lazy = 0;
            for t in terms {
                if t.a_size == 0 || t.b_size == 0 {
                    continue;
                }
                let bound = t.a_size + t.b_size - 1;
                let offset = cnv_offset.min(bound);
                if k >= res_size.min(bound - offset) {
                    continue;
                }
                let k_abs = k + offset;
                let j_min = k_abs.saturating_sub(t.a_size - 1);
                let j_max = (k_abs + 1).min(t.b_size);
                let (a_start, b_start) = (k_abs + 1 - j_max, t.b_size - j_max);
                let (src, key) = t.read.block::<8>(g);
                let slots: [usize; 8] = std::array::from_fn(|c| 32 * src * t.b_size + 4 * t.lanes[key][c] as usize);
                for row in 0..j_max - j_min {
                    let a_row = (g * t.a_size + a_start + row) * 32;
                    let b_row = (b_start + row) * 32;
                    for (c, z) in acc.iter_mut().enumerate() {
                        let x = operand(t.a0, t.a1, a_row + 4 * c);
                        let y = operand(t.b0, t.b1, slots[c] + b_row);
                        *z = _mm256_add_epi64(*z, _mm256_mul_epu32(x, y));
                    }
                    lazy += 1;
                    if lazy == LAZY {
                        for z in acc.iter_mut() {
                            *z = canonical(*z, q, mu, pow);
                        }
                        lazy = 0;
                    }
                }
            }
            for p in 0..4 {
                _mm256_storeu_si256(dst.add(8 * p).cast(), pack(acc[2 * p], acc[2 * p + 1]));
            }
        }
    });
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
        const { assert!(T <= LAZY) };
        // A group holds eight coefficients; `at` locates the right operand's.
        // Distinct output groups, sizes checked above.
        let read = |s: &[u32], i| _mm256_cvtepu32_epi64(_mm_loadu_si128(s.as_ptr().add(i).cast()));
        for k in 0..o {
            let z = dst.add(4 * n * (k * cols + col));
            for i in 0..4 {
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
unsafe fn fill<const PAIR: bool>(
    dst: &mut [[V; 4]; CENTERED_TERMS],
    x: &[u32],
    y: &[u32],
    count: usize,
    group: usize,
    off: usize,
) {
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
        let mut x = [[_mm256_setzero_si256(); 4]; CENTERED_TERMS];
        let mut y = x;
        fill::<PAIR>(&mut x, a0, a1, al, group, off);
        fill::<PAIR>(&mut y, b0, b1, bl, group, off);
        let bias = _mm256_slli_epi64::<33>(load(&Q_VEC));
        for k in 0..min_size {
            let end = (k + offset + 1).min(bl);
            let start = (k + offset + 1).saturating_sub(al);
            let l = k + offset + 1 - end;
            let r = bl - end;
            // At most CENTERED_TERMS centred products, so the biased sum stays within u64.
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
    assert!(
        n.is_multiple_of(8)
            && col < rcols
            && al <= CENTERED_TERMS
            && bl <= CENTERED_TERMS
            && min_size > 0
            && offset + min_size < al + bl
    );
    assert!(a0.len() >= 4 * n * al && a1.len() >= 4 * n * al && b0.len() >= 4 * n * bl && b1.len() >= 4 * n * bl);
    assert!(out.len() >= 4 * n * rcols * min_size);
    let dst = SendPtr::new(out.as_mut_ptr());
    // Output groups are disjoint. The checked slices hold 32*u32
    // per limb of each group. RHS limb order is already reversed.
    spans::<E>(n / 8, |g| unsafe {
        let ptr = dst.get().add(col * 4 * n);
        for off in [0, 16] {
            conv4::<PAIR>(n, rcols, min_size, offset, g, off, a0, a1, al, b0, b1, bl, ptr);
        }
    });
}

/// `cnv_apply_dft` (`a[i]` against `b[u]`), `cnv_apply_dft_add` with `ACC`, and with `PAIR`
/// `cnv_pairwise_apply_dft` (`a[i] + a[j]` against `b[u] + b[v]`). A full-degree right operand without a
/// Galois element, of 32 limbs at most on each side and a result within the product, takes [`dense`];
/// every other shape takes [`sum`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn convolve<Rg: Ring, BE, E: TaskExecutor, const PAIR: bool, const ACC: bool>(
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
    b_galois: i64,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, o, cols, al, bl) = (res.n(), res.size(), res.cols(), a.size(), b.size());
    check_degree::<BE>(m.n(), n);
    check_cnv_dft_term::<BE, Rg>(n, a, i, b, u, b_galois);
    if PAIR {
        check_cnv_dft_term::<BE, Rg>(n, a, j, b, v, b_galois);
    }
    assert!(col < cols, "convolution: result column out of range");
    let read = right_read_ntt::<Rg>(n, b.n(), b_galois, BE::MIN_DEGREE);
    let dense_shape = read.is_direct()
        && (1..=CENTERED_TERMS).contains(&al)
        && (2..=CENTERED_TERMS).contains(&bl)
        && o > 0
        && offset + o < al + bl;
    if !ACC && dense_shape {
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
        return;
    }
    let term = Term::new(n, a.raw(), al, i, j, b.raw(), b.n(), bl, u, v, read);
    let buf = cast_slice_mut::<_, u32>(res.raw_mut());
    assert!(buf.len() >= 4 * n * cols * o);
    // SAFETY: the buffer holds `cols * o` limbs of `4 * n` words.
    unsafe {
        sum::<E, PAIR, ACC>(
            n,
            SendPtr::new(buf.as_mut_ptr()),
            cols,
            col,
            o,
            offset,
            std::slice::from_ref(&term),
        )
    };
}
