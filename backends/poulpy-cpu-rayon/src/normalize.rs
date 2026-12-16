//! Coefficient-range-parallel normalization and gadget digit layout: carries
//! propagate across limbs per coefficient, so disjoint coefficient ranges split
//! freely.

use poulpy_cpu_portable::kernels::{
    vec_znx::{
        vec_znx_gadget_decompose_portable, vec_znx_gadget_decompose_range_raw_portable, vec_znx_normalize_assign_portable,
        vec_znx_normalize_assign_range_raw_portable, vec_znx_normalize_portable, vec_znx_normalize_range_raw_portable,
    },
    vec_znx_big_normalize::{
        CarryLimbs, vec_znx_big_normalize_carry_portable, vec_znx_big_normalize_carry_range_raw_portable,
        vec_znx_big_normalize_portable, vec_znx_big_normalize_range_raw_portable, vec_znx_idft_normalize_witness_portable,
    },
    znx_normalize::ZnxNormalize,
};
use poulpy_hal::layouts::{
    Backend, Ring, RoundingCarry, RoundingWitness, VecZnx, VecZnxBackendMut, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendRef,
    ZnxView, ZnxViewMut,
};
use rayon::prelude::*;

use crate::{RayonTaskExecutor, RayonTuning, SendPtr};

/// Coefficient-range tasks for one normalize over `n` coefficients.
pub fn normalize_tasks<B: RayonTuning>(n: usize) -> usize {
    if RayonTaskExecutor::should_serialize_inner() {
        return 1;
    }
    (n / B::NORMALIZE_MIN_TASK).clamp(1, ::rayon::current_num_threads())
}

/// Runs `run` in parallel over `tasks` coefficient ranges, each starting at a multiple of 8.
///
/// `n` is the visible degree of the destination, so ranges index a window, not
/// the buffer. The split path (`tasks >= 2`) is pinned on windows by the
/// `window_rayon` suites that run at degree `1 << 13` (`poulpy-cpu-avx` NTT4x30,
/// `poulpy-cpu-avx512` FFT64); suites at `1 << 8` only reach the serial fallback.
fn for_each_range<F>(n: usize, tasks: usize, run: F)
where
    F: Fn(usize, usize) + Send + Sync,
{
    if n == 0 {
        return;
    }
    let chunk = n.div_ceil(tasks).next_multiple_of(8);
    (0..n.div_ceil(chunk)).into_par_iter().for_each(|t| {
        let start = t * chunk;
        run(start, chunk.min(n - start));
    });
}

/// Parallel [`vec_znx_gadget_decompose`](poulpy_hal::api::VecZnxGadgetDecompose),
/// split over coefficient ranges as normalization is: every coefficient's digits
/// depend on that coefficient alone, so the result is the serial one bit for bit.
pub fn vec_znx_gadget_decompose_par<B, T, Rg: Ring>(
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_col: usize,
    a: &VecZnxBackendRef<'_, B, Rg>,
    a_col: usize,
    base2k: usize,
    k_digit: usize,
) where
    B: Backend<ZnxWord = i64>,
    for<'x> B: Backend<BufRef<'x> = &'x [u8], BufMut<'x> = &'x mut [u8]>,
    B: 'static,
    T: RayonTuning,
{
    let n = res.n();
    let tasks = normalize_tasks::<T>(n);
    if tasks < 2 {
        return vec_znx_gadget_decompose_portable::<B, Rg>(res, res_col, a, a_col, base2k, k_digit);
    }

    assert!(res_col < res.cols(), "operand column out of range");
    if res.size() > 0 {
        let _ = res.at_ptr(res_col, res.size() - 1);
    }
    let res_shape = res.shape();
    let a_shape = a.shape();
    let res_ptr = SendPtr::new(res.base_mut_ptr());
    let a_data: &[u8] = a.data();
    for_each_range(n, tasks, |start, len| {
        let a_view: VecZnxBackendRef<'_, B, Rg> = VecZnx::from_shape(a_data, a_shape);
        // SAFETY: `res` is bounds-checked above and exclusive, and does not alias `a`; tasks
        // write disjoint coefficient ranges.
        unsafe {
            vec_znx_gadget_decompose_range_raw_portable::<B, Rg>(
                res_ptr.get(),
                res_shape,
                res_col,
                &a_view,
                a_col,
                base2k,
                k_digit,
                start,
                len,
            )
        }
    });
}

/// Parallel [`vec_znx_normalize`](poulpy_hal::api::VecZnxNormalize::vec_znx_normalize), `B` being the serial kernel backend.
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_normalize_par<B, T, Rg: Ring>(
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBackendRef<'_, B, Rg>,
    a_base2k: usize,
    a_col: usize,
) where
    B: ZnxNormalize,
    for<'x> B: Backend<BufRef<'x> = &'x [u8], BufMut<'x> = &'x mut [u8]>,
    B: 'static,
    T: RayonTuning,
{
    let n = res.n();
    let tasks = normalize_tasks::<T>(n);
    if tasks < 2 {
        return vec_znx_normalize_portable::<B, Rg>(res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col);
    }

    assert!(res_col < res.cols(), "operand column out of range");
    if res.size() > 0 {
        let _ = res.at_ptr(res_col, res.size() - 1);
    }
    let res_shape = res.shape();
    let a_shape = a.shape();
    let res_ptr = SendPtr::new(res.base_mut_ptr());
    let a_data: &[u8] = a.data();
    for_each_range(n, tasks, |start, len| {
        let a_view: VecZnxBackendRef<'_, B, Rg> = VecZnx::from_shape(a_data, a_shape);
        // SAFETY: `res` is bounds-checked above and exclusive; tasks write disjoint coefficient ranges.
        unsafe {
            vec_znx_normalize_range_raw_portable::<B, Rg>(
                res_ptr.get(),
                res_shape,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &a_view,
                a_base2k,
                a_col,
                start,
                len,
            )
        }
    });
}

/// Parallel [`vec_znx_normalize_assign`](poulpy_hal::api::VecZnxNormalizeAssign::vec_znx_normalize_assign), `B` being the serial kernel backend.
pub fn vec_znx_normalize_assign_par<B, T, Rg: Ring>(
    base2k: usize,
    k: usize,
    res_offset: i64,
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_col: usize,
) where
    B: ZnxNormalize,
    for<'x> B: Backend<BufRef<'x> = &'x [u8], BufMut<'x> = &'x mut [u8]>,
    B: 'static,
    T: RayonTuning,
{
    let n = res.n();
    let tasks = normalize_tasks::<T>(n);
    if tasks < 2 {
        return vec_znx_normalize_assign_portable::<B, Rg>(base2k, k, res_offset, res, res_col);
    }

    assert!(res_col < res.cols(), "operand column out of range");
    if res.size() > 0 {
        let _ = res.at_ptr(res_col, res.size() - 1);
    }
    let res_shape = res.shape();
    let res_ptr = SendPtr::new(res.base_mut_ptr());
    // SAFETY: `res` is bounds-checked above and exclusive; tasks write disjoint coefficient ranges.
    for_each_range(n, tasks, |start, len| unsafe {
        vec_znx_normalize_assign_range_raw_portable::<B>(res_ptr.get(), res_shape, base2k, k, res_offset, res_col, start, len)
    });
}

/// Parallel [`vec_znx_big_normalize`](poulpy_hal::api::VecZnxBigNormalize::vec_znx_big_normalize), `B` being the serial kernel backend.
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_normalize_par<B, T, Rg: Ring>(
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    a: &VecZnxBigBackendRef<'_, B, Rg>,
    a_base2k: usize,
    a_col: usize,
) where
    B: ZnxNormalize,
    for<'x> B: Backend<BufRef<'x> = &'x [u8], BufMut<'x> = &'x mut [u8]>,
    B: 'static,
    T: RayonTuning,
{
    let n = res.n();
    let tasks = normalize_tasks::<T>(n);
    if tasks < 2 {
        return vec_znx_big_normalize_portable::<B, Rg>(res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col);
    }

    assert!(res_col < res.cols(), "operand column out of range");
    if res.size() > 0 {
        let _ = res.at_ptr(res_col, res.size() - 1);
    }
    let res_shape = res.shape();
    let a_shape = a.shape();
    let res_ptr = SendPtr::new(res.base_mut_ptr());
    let a_data: &[u8] = a.data;
    for_each_range(n, tasks, |start, len| {
        let a_view: VecZnxBigBackendRef<'_, B, Rg> = VecZnxBig::from_shape(a_data, a_shape);
        // SAFETY: `res` is bounds-checked above and exclusive; tasks write disjoint coefficient ranges.
        unsafe {
            vec_znx_big_normalize_range_raw_portable::<B, Rg>(
                res_ptr.get(),
                res_shape,
                res_base2k,
                res_k,
                res_offset,
                res_col,
                &a_view,
                a_base2k,
                a_col,
                start,
                len,
            )
        }
    });
}

/// Parallel [`vec_znx_big_normalize`](poulpy_hal::api::VecZnxBigNormalize::vec_znx_big_normalize) with a carry, `B`
/// being the serial kernel backend: the carry of a coefficient is its own, so the columns are the serial ones bit
/// for bit.
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_normalize_carry_par<B, T, Rg: Ring>(
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    carry: RoundingCarry<'_, B, Rg>,
    a: &VecZnxBigBackendRef<'_, B, Rg>,
    a_base2k: usize,
    a_col: usize,
) where
    B: ZnxNormalize,
    for<'x> B: Backend<BufRef<'x> = &'x [u8], BufMut<'x> = &'x mut [u8]>,
    B: 'static,
    T: RayonTuning,
{
    let n = a.n();
    let tasks = normalize_tasks::<T>(n);
    if tasks < 2 {
        return vec_znx_big_normalize_carry_portable::<B, Rg>(
            res, res_base2k, res_k, res_offset, res_col, carry, a, a_base2k, a_col,
        );
    }

    let limbs = CarryLimbs::new(res, res_col, carry, n);
    let a_shape = a.shape();
    let a_data: &[u8] = a.data;
    for_each_range(n, tasks, |start, len| {
        let a_view: VecZnxBigBackendRef<'_, B, Rg> = VecZnxBig::from_shape(a_data, a_shape);
        // SAFETY: `limbs` are columns of degree `n`, bounds-checked by `CarryLimbs::new`, exclusive and apart from
        // one another and from `a`; tasks write disjoint coefficient ranges.
        unsafe {
            vec_znx_big_normalize_carry_range_raw_portable::<B, Rg>(
                limbs, res_base2k, res_k, res_offset, &a_view, a_base2k, a_col, start, len,
            )
        }
    });
}

/// The witness `witness` of the parallel backend `T`, as its serial kernel backend `B` writes it: the same columns.
pub fn base_witness<'a, B, T, Rg: Ring>(witness: RoundingWitness<'a, T, Rg>) -> RoundingWitness<'a, B, Rg>
where
    B: Backend,
    T: Backend<ZnxWord = B::ZnxWord, BigWord = B::BigWord>,
    for<'x> B: Backend<BufMut<'x> = &'x mut [u8]>,
    for<'x> T: Backend<BufMut<'x> = &'x mut [u8]>,
{
    match witness {
        RoundingWitness::Sum(sum, col) => {
            let shape = sum.shape();
            RoundingWitness::Sum(VecZnxBig::from_shape(sum.data, shape), col)
        }
        RoundingWitness::Carry(carry) => RoundingWitness::Carry(RoundingCarry {
            quotient: carry.quotient,
            remainder: carry.remainder,
        }),
    }
}

/// The normalization that ends a fused inverse transform, in parallel: `res = normalize(sum)`, and what `witness`
/// takes of that rounding, the column of the sum or its carry. `witness` is one
/// [`assert_rounding_witness`](poulpy_hal::layouts::assert_rounding_witness) accepted.
#[allow(clippy::too_many_arguments)]
pub fn vec_znx_big_normalize_witness_par<B, T, Rg: Ring>(
    res: &mut VecZnxBackendMut<'_, B, Rg>,
    res_base2k: usize,
    res_k: usize,
    res_offset: i64,
    res_col: usize,
    sum: &VecZnxBigBackendRef<'_, B, Rg>,
    sum_base2k: usize,
    sum_col: usize,
    witness: Option<RoundingWitness<'_, B, Rg>>,
) where
    B: ZnxNormalize,
    for<'x> B: Backend<BufRef<'x> = &'x [u8], BufMut<'x> = &'x mut [u8]>,
    B: 'static,
    T: RayonTuning,
{
    match witness {
        Some(RoundingWitness::Carry(carry)) => vec_znx_big_normalize_carry_par::<B, T, Rg>(
            res, res_base2k, res_k, res_offset, res_col, carry, sum, sum_base2k, sum_col,
        ),
        witness => {
            vec_znx_big_normalize_par::<B, T, Rg>(res, res_base2k, res_k, res_offset, res_col, sum, sum_base2k, sum_col);
            if let Some(RoundingWitness::Sum(mut witness, witness_col)) = witness {
                vec_znx_idft_normalize_witness_portable(&mut witness, witness_col, sum, sum_col);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::for_each_range;

    #[test]
    fn test_normalization_ranges_cover_once() {
        rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
            for n in 0..=129 {
                for tasks in 1..=17 {
                    let visits: Vec<_> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                    for_each_range(n, tasks, |start, len| {
                        assert!(len > 0 && start + len <= n && start % 8 == 0);
                        for visit in &visits[start..start + len] {
                            assert_eq!(visit.fetch_add(1, Ordering::Relaxed), 0);
                        }
                    });
                    assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
                }
            }
        });
    }
}
