//! The AVX-512 kernels behind the fused drivers of `poulpy-cpu-portable`.
use poulpy_cpu_portable::kernels::{
    SendPtr,
    ntt4x30::fused::{FusedKernels, SplitPlan, Term},
};
use poulpy_hal::execution::TaskExecutor;

use super::{NTT4x30Avx512, center, dot, split};

// SAFETY: every safe kernel asserts its bounds at entry, the transforms through `SplitPlan::check`, the gadget products
// through `check_rank_one` and `check_gadget_general`, `dense` through `check_dense` and the others by length, and the
// unsafe ones take the bounds their trait docs state. Their outputs are those `FusedKernels` documents, which
// `test_fused_split_transform`, hal's convolution suites and core's `test_gglwe_product_digits_strided` check.
unsafe impl FusedKernels for NTT4x30Avx512 {
    fn forward<const CI: bool>(plan: &SplitPlan<'_>, n: usize, src: &[i64], tmp: &mut [u64]) {
        split::forward::<CI>(plan, n, src, tmp)
    }

    fn inverse<const CI: bool>(plan: &SplitPlan<'_>, src: &[u32], tmp: &mut [u64]) {
        split::inverse::<CI>(plan, src, tmp)
    }

    unsafe fn pack(dst: *mut u32, src: &[u64], n: usize, stride: usize) {
        // SAFETY: the bounds are the caller's, as the trait states them.
        unsafe { split::pack(dst, src, n, stride) }
    }

    fn canonicalize(x: &mut [u64], n: usize) {
        split::canonicalize(x, n)
    }

    fn reconstruct(tmp: &[u64], dst: &mut [i128]) {
        split::reconstruct(tmp, dst)
    }

    fn gadget_rank_one<E: TaskExecutor>(
        n: usize,
        rows: usize,
        dsize: usize,
        a_size: usize,
        key_size: usize,
        res_size: usize,
        src: &[u32],
        key: &[u32],
        out: &mut [u32],
    ) -> bool {
        center::apply::<E>(n, rows, dsize, a_size, key_size, res_size, src, key, out)
    }

    fn gadget_general<E: TaskExecutor>(
        n: usize,
        out: &mut [u32],
        res_cols: usize,
        res_size: usize,
        src: &[u32],
        a_cols: usize,
        a_size: usize,
        dsize: usize,
        digits: &[u64],
        key: &[u64],
        rows: usize,
        cols_in: usize,
        cols_out: usize,
        key_size: usize,
        workers: &mut [u64],
    ) {
        center::general::<E>(
            n, out, res_cols, res_size, src, a_cols, a_size, dsize, digits, key, rows, cols_in, cols_out, key_size, workers,
        )
    }

    unsafe fn sum<E: TaskExecutor, const PAIR: bool, const ACC: bool>(
        n: usize,
        res: SendPtr<u32>,
        res_cols: usize,
        res_col: usize,
        res_size: usize,
        cnv_offset: usize,
        terms: &[Term<'_>],
    ) {
        // SAFETY: the bounds are the caller's, as the trait states them.
        unsafe { dot::sum::<E, PAIR, ACC>(n, res, res_cols, res_col, res_size, cnv_offset, terms) }
    }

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
        // SAFETY: the bounds are the caller's, as the trait states them.
        unsafe { dot::diag::<T>(n, o, cols, col, dst, g, inputs, at) }
    }

    fn dense<E: TaskExecutor, const PAIR: bool>(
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
        dot::dense::<E, PAIR>(n, rcols, col, min_size, offset, a0, a1, al, b0, b1, bl, out)
    }
}
