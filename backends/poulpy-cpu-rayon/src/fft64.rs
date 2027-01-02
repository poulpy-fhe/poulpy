//! Shared Rayon-scheduled wrapper for the FFT64 CPU backends.

#[macro_export]
macro_rules! rayon_parallel_binary {
    ($rayon:ty, $base:ty, $trait:ident, $method:ident) => {
        impl $trait for $rayon {
            #[inline(always)]
            fn $method(res: &mut [i64], a: &[i64], b: &[i64]) {
                let Some(chunk) = $crate::parallel_chunk_len::<$rayon>(res.len()) else {
                    return <$base as $trait>::$method(res, a, b);
                };
                res.par_chunks_mut(chunk)
                    .zip(a.par_chunks(chunk))
                    .zip(b.par_chunks(chunk))
                    .for_each(|((res, a), b)| <$base as $trait>::$method(res, a, b));
            }
        }
    };
}

#[macro_export]
macro_rules! rayon_parallel_assign {
    ($rayon:ty, $base:ty, $trait:ident, $method:ident) => {
        impl $trait for $rayon {
            #[inline(always)]
            fn $method(res: &mut [i64], a: &[i64]) {
                let Some(chunk) = $crate::parallel_chunk_len::<$rayon>(res.len()) else {
                    return <$base as $trait>::$method(res, a);
                };
                res.par_chunks_mut(chunk)
                    .zip(a.par_chunks(chunk))
                    .for_each(|(res, a)| <$base as $trait>::$method(res, a));
            }
        }
    };
}

#[macro_export]
macro_rules! rayon_parallel_unary {
    ($rayon:ty, $base:ty, $trait:ident, $method:ident) => {
        impl $trait for $rayon {
            #[inline(always)]
            fn $method(res: &mut [i64]) {
                let Some(chunk) = $crate::parallel_chunk_len::<$rayon>(res.len()) else {
                    return <$base as $trait>::$method(res);
                };
                res.par_chunks_mut(chunk)
                    .for_each(|res| <$base as $trait>::$method(res));
            }
        }
    };
}

#[macro_export]
macro_rules! rayon_parallel_shift {
    ($rayon:ty, $base:ty, $trait:ident, $method:ident) => {
        impl $trait for $rayon {
            #[inline(always)]
            fn $method(k: i64, res: &mut [i64], a: &[i64]) {
                let Some(chunk) = $crate::parallel_chunk_len::<$rayon>(res.len()) else {
                    return <$base as $trait>::$method(k, res, a);
                };
                res.par_chunks_mut(chunk)
                    .zip(a.par_chunks(chunk))
                    .for_each(|(res, a)| <$base as $trait>::$method(k, res, a));
            }
        }
    };
}

#[macro_export]
macro_rules! rayon_forward_znx {
    ($rayon:ty, $base:ty, $trait:ident, $method:ident($($arg:ident: $atype:ty),* $(,)?)) => {
        impl $trait for $rayon {
            #[inline(always)]
            fn $method($($arg: $atype),*) {
                <$base as $trait>::$method($($arg),*)
            }
        }
    };
}

/// Implements the Rayon-scheduled FFT64 backend `$rayon` on top of the serial
/// backend `$base`.
///
/// `$base` implements `poulpy_hal::layouts::MaxBase2k`; the wrapper
/// forwards that query along with the arithmetic it preserves.
#[macro_export]
macro_rules! impl_fft64_rayon_backend {
    ($rayon:ty, $base:ty) => {
        mod fft64_rayon_backend {
            #[allow(unused_imports)]
            use super::*;

use $crate::__private::rayon::prelude::*;

use $crate::__private::poulpy_cpu_portable::{
    hal_defaults::{
        BigWordHadamardProduct, FFT64ConvolutionDefault, FFT64ModuleDefault, FFT64SvpDefault, FFT64VmpDefault, HalVecZnxDefault,
    },
    kernels::{
        RightRead,
        fft64::{
            convolution::I64Ops,
            module::FFTModuleHandle,
            reim::{ReimArith, ReimFFTExecute, ReimFFTTable, ReimIFFTTable},
            ring_arith::Fft64RingArith,
            vec_znx_big::vec_znx_big_add_small_assign_portable,
            vec_znx_dft::Fft64AutomorphismPlan,
            reim4::{
                Reim4BlkMatVec, Reim4Convolution, reim4_gather_block_portable, reim4_gather_block_sum_portable,
                reim4_real_gather_block_portable, reim4_real_gather_block_sum_portable,
            },
            vmp::{vmp_pmat_prepare_portable as fft64_vmp_pmat_prepare, vmp_pmat_prepare_tmp_bytes_portable as fft64_vmp_pmat_prepare_tmp_bytes},
        },
        znx::{
            ZnxAdd, ZnxAddAssign, ZnxAutomorphism, ZnxCopy, ZnxMulAddPowerOfTwo, ZnxMulPowerOfTwo, ZnxMulPowerOfTwoAssign,
            ZnxNegate, ZnxNegateAssign, ZnxRotate, ZnxSub, ZnxSubAssign, ZnxSubNegateAssign, ZnxSwitchRing, ZnxZero,
        },
        znx_normalize::{Limbs, LimbsMut, ZnxNormalize},
    },
};
use $crate::__private::poulpy_hal::execution::{SerialTaskExecutor, TaskExecutor};
use $crate::__private::poulpy_hal::{
    layouts::{
        Backend, DataView, DataViewMut, MatZnxBackendRef, Module, Ring, ScalarZnxBackendRef, ScratchArena, Standard, VecZnx,
        VecZnxBackendMut, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxDft, VecZnxDftBackendMut,
        VecZnxDftBackendRef, VmpPMatBackendMut, VmpPMatBackendRef, ZnxView, ZnxViewMut,
    },
    oep::{
        HalCnvImpl, HalModuleImpl, HalSvpImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl, HalVmpImpl,
    },
};

use $crate::{RayonTaskExecutor, SendPtr};

$crate::__private::poulpy_hal::impl_backend_from!($rayon, $base, $crate::RayonTaskExecutor);

impl $crate::__private::poulpy_hal::layouts::MaxBase2k for $rayon {
    fn max_base2k<Rg: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize {
        <$base as $crate::__private::poulpy_hal::layouts::MaxBase2k>::max_base2k::<Rg>(n, products, failure_bits, squaring)
    }

    fn max_base2k_squares<Rg: Ring>(n: usize, products: usize, squares: usize, failure_bits: usize) -> usize {
        <$base as $crate::__private::poulpy_hal::layouts::MaxBase2k>::max_base2k_squares::<Rg>(n, products, squares, failure_bits)
    }
}

fn base_module(module: &Module<$rayon>) -> &Module<$base> {
    module.reinterpret()
}

fn base_dft_ref<'a, Rg: Ring>(a: &'a VecZnxDftBackendRef<'_, $rayon, Rg>) -> VecZnxDftBackendRef<'a, $base, Rg> {
    VecZnxDft::from_shape(&**a.data(), a.shape())
}

fn base_dft_mut<'a, Rg: Ring>(a: &'a mut VecZnxDftBackendMut<'_, $rayon, Rg>) -> VecZnxDftBackendMut<'a, $base, Rg> {
    let shape = a.shape();
    VecZnxDft::from_shape(&mut **a.data_mut(), shape)
}

fn base_big_mut<'a, Rg: Ring>(a: &'a mut VecZnxBigBackendMut<'_, $rayon, Rg>) -> VecZnxBigBackendMut<'a, $base, Rg> {
    let shape = a.shape();
    VecZnxBig::from_shape(&mut **a.data_mut(), shape)
}

fn base_big_ref<'a, Rg: Ring>(a: &'a VecZnxBigBackendRef<'_, $rayon, Rg>) -> VecZnxBigBackendRef<'a, $base, Rg> {
    VecZnxBig::from_shape(&**a.data(), a.shape())
}

$crate::rayon_parallel_binary!($rayon, $base, ZnxAdd, znx_add);
$crate::rayon_parallel_assign!($rayon, $base, ZnxAddAssign, znx_add_assign);
$crate::rayon_parallel_binary!($rayon, $base, ZnxSub, znx_sub);
$crate::rayon_parallel_assign!($rayon, $base, ZnxSubAssign, znx_sub_assign);
$crate::rayon_parallel_assign!($rayon, $base, ZnxSubNegateAssign, znx_sub_negate_assign);
$crate::rayon_parallel_shift!($rayon, $base, ZnxMulAddPowerOfTwo, znx_muladd_power_of_two);
$crate::rayon_parallel_shift!($rayon, $base, ZnxMulPowerOfTwo, znx_mul_power_of_two);
impl ZnxMulPowerOfTwoAssign for $rayon {
    #[inline(always)]
    fn znx_mul_power_of_two_assign(k: i64, res: &mut [i64]) {
        let Some(chunk) = $crate::parallel_chunk_len::<$rayon>(res.len()) else {
            return <$base as ZnxMulPowerOfTwoAssign>::znx_mul_power_of_two_assign(k, res);
        };
        res.par_chunks_mut(chunk)
            .for_each(|res| <$base as ZnxMulPowerOfTwoAssign>::znx_mul_power_of_two_assign(k, res));
    }
}
impl<Rg: Ring> ZnxAutomorphism<Rg> for $rayon
where
    $base: ZnxAutomorphism<Rg>,
{
    #[inline(always)]
    fn znx_automorphism(p: i64, res: &mut [i64], a: &[i64]) {
        <$base as ZnxAutomorphism<Rg>>::znx_automorphism(p, res, a)
    }

    #[inline(always)]
    fn znx_automorphism_i128(p: i64, res: &mut [i128], a: &[i128]) {
        <$base as ZnxAutomorphism<Rg>>::znx_automorphism_i128(p, res, a)
    }
}
$crate::rayon_parallel_assign!($rayon, $base, ZnxCopy, znx_copy);
$crate::rayon_parallel_assign!($rayon, $base, ZnxNegate, znx_negate);
$crate::rayon_parallel_unary!($rayon, $base, ZnxNegateAssign, znx_negate_assign);
$crate::rayon_forward_znx!($rayon, $base, ZnxRotate, znx_rotate(p: i64, res: &mut [i64], src: &[i64]));
$crate::rayon_parallel_unary!($rayon, $base, ZnxZero, znx_zero);
$crate::rayon_forward_znx!($rayon, $base, ZnxSwitchRing, znx_switch_ring(res: &mut [i64], a: &[i64]));

impl ZnxNormalize for $rayon {
    unsafe fn znx_normalize(res: LimbsMut<i64>, res_base2k: usize, res_k: usize, offset: i64, a: Limbs<i64>, a_base2k: usize, len: usize) {
        unsafe { <$base as ZnxNormalize>::znx_normalize(res, res_base2k, res_k, offset, a, a_base2k, len) }
    }
    unsafe fn znx_normalize_big(
        res: LimbsMut<i64>,
        res_base2k: usize,
        res_k: usize,
        offset: i64,
        a: Limbs<<$base as Backend>::BigWord>,
        a_base2k: usize,
        len: usize,
    ) {
        unsafe { <$base as ZnxNormalize>::znx_normalize_big(res, res_base2k, res_k, offset, a, a_base2k, len) }
    }
}

impl ReimFFTExecute<ReimFFTTable<f64>, f64> for $rayon {
    #[inline(always)]
    fn reim_dft_execute(table: &ReimFFTTable<f64>, data: &mut [f64]) {
        <$base as ReimFFTExecute<ReimFFTTable<f64>, f64>>::reim_dft_execute(table, data)
    }
}

impl ReimFFTExecute<ReimIFFTTable<f64>, f64> for $rayon {
    #[inline(always)]
    fn reim_dft_execute(table: &ReimIFFTTable<f64>, data: &mut [f64]) {
        <$base as ReimFFTExecute<ReimIFFTTable<f64>, f64>>::reim_dft_execute(table, data)
    }
}

impl ReimArith for $rayon {
    #[inline(always)]
    fn reim_from_znx(res: &mut [f64], a: &[i64]) {
        <$base as ReimArith>::reim_from_znx(res, a)
    }
    #[inline(always)]
    fn reim_to_znx(res: &mut [i64], divisor: f64, a: &[f64]) {
        <$base as ReimArith>::reim_to_znx(res, divisor, a)
    }
    #[inline(always)]
    fn reim_to_znx_assign(res: &mut [f64], divisor: f64) {
        <$base as ReimArith>::reim_to_znx_assign(res, divisor)
    }
    #[inline(always)]
    fn reim_add(res: &mut [f64], a: &[f64], b: &[f64]) {
        <$base as ReimArith>::reim_add(res, a, b)
    }
    #[inline(always)]
    fn reim_add_assign(res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_add_assign(res, a)
    }
    #[inline(always)]
    fn reim_sub(res: &mut [f64], a: &[f64], b: &[f64]) {
        <$base as ReimArith>::reim_sub(res, a, b)
    }
    #[inline(always)]
    fn reim_sub_assign(res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_sub_assign(res, a)
    }
    #[inline(always)]
    fn reim_sub_negate_assign(res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_sub_negate_assign(res, a)
    }
    #[inline(always)]
    fn reim_negate(res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_negate(res, a)
    }
    #[inline(always)]
    fn reim_negate_assign(res: &mut [f64]) {
        <$base as ReimArith>::reim_negate_assign(res)
    }
    #[inline(always)]
    fn reim_mul(res: &mut [f64], a: &[f64], b: &[f64]) {
        <$base as ReimArith>::reim_mul(res, a, b)
    }
    #[inline(always)]
    fn reim_mul_assign(res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_mul_assign(res, a)
    }
    #[inline(always)]
    fn reim_real_mul(res: &mut [f64], a: &[f64], b: &[f64]) {
        <$base as ReimArith>::reim_real_mul(res, a, b)
    }
    #[inline(always)]
    fn reim_real_mul_assign(res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_real_mul_assign(res, a)
    }
    #[inline(always)]
    fn reim_real_addmul(res: &mut [f64], a: &[f64], b: &[f64]) {
        <$base as ReimArith>::reim_real_addmul(res, a, b)
    }
    #[inline(always)]
    fn reim_addmul(res: &mut [f64], a: &[f64], b: &[f64]) {
        <$base as ReimArith>::reim_addmul(res, a, b)
    }
    #[inline(always)]
    fn reim_copy(res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_copy(res, a)
    }
    #[inline(always)]
    fn reim_zero(res: &mut [f64]) {
        <$base as ReimArith>::reim_zero(res)
    }
    #[inline(always)]
    fn reim_automorphism(plan: &Fft64AutomorphismPlan<Standard>, res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_automorphism(plan, res, a)
    }
    #[inline(always)]
    fn reim_automorphism_add(plan: &Fft64AutomorphismPlan<Standard>, res: &mut [f64], a: &[f64]) {
        <$base as ReimArith>::reim_automorphism_add(plan, res, a)
    }
}

impl Reim4BlkMatVec for $rayon {
    #[inline(always)]
    fn reim4_extract_1blk_contiguous(m: usize, rows: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_extract_1blk_contiguous(m, rows, blk, dst, src)
    }
    #[inline(always)]
    fn reim4_save_1blk_contiguous(m: usize, rows: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_save_1blk_contiguous(m, rows, blk, dst, src)
    }
    #[inline(always)]
    fn reim4_save_1blk<const OVERWRITE: bool>(m: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_save_1blk::<OVERWRITE>(m, blk, dst, src)
    }
    #[inline(always)]
    fn reim4_save_2blks<const OVERWRITE: bool>(m: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_save_2blks::<OVERWRITE>(m, blk, dst, src)
    }
    #[inline(always)]
    fn reim4_mat1col_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_mat1col_prod(nrows, dst, u, v)
    }
    #[inline(always)]
    fn reim4_mat2cols_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_mat2cols_prod(nrows, dst, u, v)
    }
    #[inline(always)]
    fn reim4_mat2cols_2ndcol_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_mat2cols_2ndcol_prod(nrows, dst, u, v)
    }
    #[inline(always)]
    fn reim4_real_mat1col_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_real_mat1col_prod(nrows, dst, u, v)
    }
    #[inline(always)]
    fn reim4_real_mat2cols_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_real_mat2cols_prod(nrows, dst, u, v)
    }
    #[inline(always)]
    fn reim4_real_mat2cols_2ndcol_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        <$base as Reim4BlkMatVec>::reim4_real_mat2cols_2ndcol_prod(nrows, dst, u, v)
    }
}

#[allow(clippy::too_many_arguments)]
fn parallel_reim4_convolution_apply<const PAIRWISE: bool, const ACC: bool, const REAL: bool>(
    convolution: fn(&mut [f64], usize, usize, &[f64], usize, &[f64], usize),
    m: usize,
    min_size: usize,
    offset: usize,
    dst: &mut [f64],
    dst_stride: usize,
    a0: &[f64],
    a1: &[f64],
    a_size: usize,
    b0: &[f64],
    b1: &[f64],
    b_size: usize,
    b_read: RightRead,
    tmp: &mut [f64],
) {
    let block_count = m / 4;
    // An operand is staged per task when it is summed (pairwise) or gathered (an embedded `b`).
    let stage_a = PAIRWISE;
    let stage_b = PAIRWISE || !b_read.is_direct();
    let task_tmp_len = 8 * (min_size + a_size * stage_a as usize + b_size * stage_b as usize);
    let dst_ptr = SendPtr::new(dst.as_mut_ptr());
    RayonTaskExecutor::for_each_chunked(block_count, tmp, task_tmp_len, |tmp, block| {
            let (a_buf, rest) = tmp.split_at_mut(8 * a_size * stage_a as usize);
            let (b_buf, out) = rest.split_at_mut(8 * b_size * stage_b as usize);
            let out: &mut [f64] = &mut out[..8 * min_size];
            let a: &[f64] = if PAIRWISE {
                <$base as ReimArith>::reim_add(
                    a_buf,
                    &a0[block * 8 * a_size..][..8 * a_size],
                    &a1[block * 8 * a_size..][..8 * a_size],
                );
                &*a_buf
            } else {
                &a0[block * 8 * a_size..]
            };
            let b: &[f64] = if !b_read.is_direct() {
                match (PAIRWISE, REAL) {
                    (true, true) => reim4_real_gather_block_sum_portable(b_buf, b0, b1, b_size, block, m, b_read),
                    (true, false) => reim4_gather_block_sum_portable(b_buf, b0, b1, b_size, block, b_read),
                    (false, true) => reim4_real_gather_block_portable(b_buf, b0, b_size, block, m, b_read),
                    (false, false) => reim4_gather_block_portable(b_buf, b0, b_size, block, b_read),
                }
                &*b_buf
            } else if PAIRWISE {
                <$base as ReimArith>::reim_add(
                    b_buf,
                    &b0[block * 8 * b_size..][..8 * b_size],
                    &b1[block * 8 * b_size..][..8 * b_size],
                );
                &*b_buf
            } else {
                &b0[block * 8 * b_size..]
            };
            convolution(out, min_size, offset, a, a_size, b, b_size);
            unsafe {
                let dst = dst_ptr.get();
                for k in 0..min_size {
                    let base = dst.add(dst_stride * k + 4 * block);
                    if ACC {
                        for i in 0..4 {
                            *base.add(i) += out[8 * k + i];
                            *base.add(m + i) += out[8 * k + 4 + i];
                        }
                    } else {
                        std::ptr::copy_nonoverlapping(out.as_ptr().add(8 * k), base, 4);
                        std::ptr::copy_nonoverlapping(out.as_ptr().add(8 * k + 4), base.add(m), 4);
                    }
                }
            }
    });
}

impl Reim4Convolution for $rayon {
    #[inline(always)]
    fn reim4_convolution_1coeff(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        <$base as Reim4Convolution>::reim4_convolution_1coeff(k, dst, a, a_size, b, b_size)
    }
    #[inline(always)]
    fn reim4_convolution_2coeffs(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        <$base as Reim4Convolution>::reim4_convolution_2coeffs(k, dst, a, a_size, b, b_size)
    }
    #[inline(always)]
    fn reim4_convolution(dst: &mut [f64], dst_size: usize, offset: usize, a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        <$base as Reim4Convolution>::reim4_convolution(dst, dst_size, offset, a, a_size, b, b_size)
    }
    #[inline(always)]
    fn reim4_convolution_apply(
        m: usize,
        min_size: usize,
        offset: usize,
        dst: &mut [f64],
        dst_stride: usize,
        a: &[f64],
        a_size: usize,
        b: &[f64],
        b_size: usize,
        b_read: RightRead,
        tmp: &mut [f64],
    ) {
        if !RayonTaskExecutor::is_parallel() {
            return <$base as Reim4Convolution>::reim4_convolution_apply(
                m, min_size, offset, dst, dst_stride, a, a_size, b, b_size, b_read, tmp,
            );
        }
        parallel_reim4_convolution_apply::<false, false, false>(
            <$base as Reim4Convolution>::reim4_convolution,
            m, min_size, offset, dst, dst_stride, a, a, a_size, b, b, b_size, b_read, tmp,
        );
    }
    #[inline(always)]
    fn reim4_convolution_apply_accumulate(
        m: usize,
        min_size: usize,
        offset: usize,
        dst: &mut [f64],
        dst_stride: usize,
        a: &[f64],
        a_size: usize,
        b: &[f64],
        b_size: usize,
        b_read: RightRead,
        tmp: &mut [f64],
    ) {
        if !RayonTaskExecutor::is_parallel() {
            return <$base as Reim4Convolution>::reim4_convolution_apply_accumulate(
                m, min_size, offset, dst, dst_stride, a, a_size, b, b_size, b_read, tmp,
            );
        }
        parallel_reim4_convolution_apply::<false, true, false>(
            <$base as Reim4Convolution>::reim4_convolution,
            m, min_size, offset, dst, dst_stride, a, a, a_size, b, b, b_size, b_read, tmp,
        );
    }
    #[inline(always)]
    fn reim4_convolution_pairwise_apply(
        m: usize,
        min_size: usize,
        offset: usize,
        dst: &mut [f64],
        dst_stride: usize,
        a0: &[f64],
        a1: &[f64],
        a_size: usize,
        b0: &[f64],
        b1: &[f64],
        b_size: usize,
        b_read: RightRead,
        tmp: &mut [f64],
    ) {
        if !RayonTaskExecutor::is_parallel() {
            return <$base as Reim4Convolution>::reim4_convolution_pairwise_apply(
                m, min_size, offset, dst, dst_stride, a0, a1, a_size, b0, b1, b_size, b_read, tmp,
            );
        }
        parallel_reim4_convolution_apply::<true, false, false>(
            <$base as Reim4Convolution>::reim4_convolution,
            m, min_size, offset, dst, dst_stride, a0, a1, a_size, b0, b1, b_size, b_read, tmp,
        );
    }
    #[inline(always)]
    fn reim4_real_convolution_1coeff(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        <$base as Reim4Convolution>::reim4_real_convolution_1coeff(k, dst, a, a_size, b, b_size)
    }
    #[inline(always)]
    fn reim4_real_convolution_2coeffs(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        <$base as Reim4Convolution>::reim4_real_convolution_2coeffs(k, dst, a, a_size, b, b_size)
    }
    #[inline(always)]
    fn reim4_real_convolution(dst: &mut [f64], dst_size: usize, offset: usize, a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        <$base as Reim4Convolution>::reim4_real_convolution(dst, dst_size, offset, a, a_size, b, b_size)
    }
    #[inline(always)]
    fn reim4_real_convolution_apply(
        m: usize,
        min_size: usize,
        offset: usize,
        dst: &mut [f64],
        dst_stride: usize,
        a: &[f64],
        a_size: usize,
        b: &[f64],
        b_size: usize,
        b_read: RightRead,
        tmp: &mut [f64],
    ) {
        if !RayonTaskExecutor::is_parallel() {
            return <$base as Reim4Convolution>::reim4_real_convolution_apply(
                m, min_size, offset, dst, dst_stride, a, a_size, b, b_size, b_read, tmp,
            );
        }
        parallel_reim4_convolution_apply::<false, false, true>(
            <$base as Reim4Convolution>::reim4_real_convolution,
            m, min_size, offset, dst, dst_stride, a, a, a_size, b, b, b_size, b_read, tmp,
        );
    }
    #[inline(always)]
    fn reim4_real_convolution_apply_accumulate(
        m: usize,
        min_size: usize,
        offset: usize,
        dst: &mut [f64],
        dst_stride: usize,
        a: &[f64],
        a_size: usize,
        b: &[f64],
        b_size: usize,
        b_read: RightRead,
        tmp: &mut [f64],
    ) {
        if !RayonTaskExecutor::is_parallel() {
            return <$base as Reim4Convolution>::reim4_real_convolution_apply_accumulate(
                m, min_size, offset, dst, dst_stride, a, a_size, b, b_size, b_read, tmp,
            );
        }
        parallel_reim4_convolution_apply::<false, true, true>(
            <$base as Reim4Convolution>::reim4_real_convolution,
            m, min_size, offset, dst, dst_stride, a, a, a_size, b, b, b_size, b_read, tmp,
        );
    }
    #[inline(always)]
    fn reim4_real_convolution_pairwise_apply(
        m: usize,
        min_size: usize,
        offset: usize,
        dst: &mut [f64],
        dst_stride: usize,
        a0: &[f64],
        a1: &[f64],
        a_size: usize,
        b0: &[f64],
        b1: &[f64],
        b_size: usize,
        b_read: RightRead,
        tmp: &mut [f64],
    ) {
        if !RayonTaskExecutor::is_parallel() {
            return <$base as Reim4Convolution>::reim4_real_convolution_pairwise_apply(
                m, min_size, offset, dst, dst_stride, a0, a1, a_size, b0, b1, b_size, b_read, tmp,
            );
        }
        parallel_reim4_convolution_apply::<true, false, true>(
            <$base as Reim4Convolution>::reim4_real_convolution,
            m, min_size, offset, dst, dst_stride, a0, a1, a_size, b0, b1, b_size, b_read, tmp,
        );
    }
    #[inline(always)]
    fn reim4_convolution_by_real_const_1coeff(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64]) {
        <$base as Reim4Convolution>::reim4_convolution_by_real_const_1coeff(k, dst, a, a_size, b)
    }
    #[inline(always)]
    fn reim4_convolution_by_real_const_2coeffs(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64]) {
        <$base as Reim4Convolution>::reim4_convolution_by_real_const_2coeffs(k, dst, a, a_size, b)
    }
}

impl I64Ops for $rayon {
    #[inline(always)]
    fn i64_hadamard_product(res: &mut [i64], a: &[i64], b: &[i64]) {
        <$base as I64Ops>::i64_hadamard_product(res, a, b)
    }
    #[inline(always)]
    fn i64_extract_1blk_contiguous(n: usize, offset: usize, rows: usize, blk: usize, dst: &mut [i64], src: &[i64]) {
        <$base as I64Ops>::i64_extract_1blk_contiguous(n, offset, rows, blk, dst, src)
    }
    #[inline(always)]
    fn i64_save_1blk_contiguous(n: usize, offset: usize, rows: usize, blk: usize, dst: &mut [i64], src: &[i64]) {
        <$base as I64Ops>::i64_save_1blk_contiguous(n, offset, rows, blk, dst, src)
    }
    #[inline(always)]
    fn i64_convolution_by_const_1coeff(k: usize, dst: &mut [i64; 8], a: &[i64], a_size: usize, b: &[i64]) {
        <$base as I64Ops>::i64_convolution_by_const_1coeff(k, dst, a, a_size, b)
    }
    #[inline(always)]
    fn i64_convolution_by_const_2coeffs(k: usize, dst: &mut [i64; 16], a: &[i64], a_size: usize, b: &[i64]) {
        <$base as I64Ops>::i64_convolution_by_const_2coeffs(k, dst, a, a_size, b)
    }
}

impl BigWordHadamardProduct for $rayon {
    #[inline(always)]
    fn big_word_hadamard_product(res: &mut [i64], a: &[i64], b: &[i64]) {
        <$base as BigWordHadamardProduct>::big_word_hadamard_product(res, a, b)
    }
}

$crate::__private::poulpy_cpu_portable::impl_sampling_host!($rayon, fft64);

unsafe impl<Rg: Ring> $crate::__private::poulpy_hal::oep::HalScalarZnxImpl<Rg> for $rayon
where
    Self: HalVecZnxImpl<Rg>,
{
    $crate::__private::poulpy_cpu_portable::hal_impl_scalar_znx!(Rg);
}
unsafe impl<Rg: Ring> $crate::__private::poulpy_hal::oep::HalMatZnxImpl<Rg> for $rayon
where
    Self: HalVecZnxImpl<Rg>,
{}

unsafe impl<Rg: Ring> HalVecZnxImpl<Rg> for $rayon
where
    Self: ZnxAutomorphism<Rg>,
    $base: ZnxAutomorphism<Rg>,
{
    poulpy_cpu_portable::hal_impl_vec_znx_without_normalize_or_decompose!(Rg);

    fn vec_znx_gadget_decompose_tmp_bytes(module: &Module<Self>) -> usize {
        <Self as HalVecZnxDefault<Rg>>::vec_znx_gadget_decompose_tmp_bytes_default(module)
    }

    fn vec_znx_gadget_decompose(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        $crate::__private::poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
            |[res_col, a_col]| {
                $crate::normalize::vec_znx_gadget_decompose_par::<Self, Self, Rg>(res, res_col, a, a_col, base2k, k_digit);
            },
        );
    }

    fn vec_znx_normalize(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        $crate::__private::poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
            |[res_col, a_col]| {
                $crate::normalize::vec_znx_normalize_par::<$base, $rayon, Rg>(
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    a,
                    a_base2k,
                    a_col,
                );
            },
        );
    }

    fn vec_znx_normalize_assign(
        _module: &Module<Self>,
        cols: usize,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) {
        $crate::__private::poulpy_hal::oep::for_each_column(cols, [(a_col, 1, a.cols())], |[a_col]| {
            $crate::normalize::vec_znx_normalize_assign_par::<$base, $rayon, Rg>(base2k, k, a_offset, a, a_col);
        });
    }
}
unsafe impl HalModuleImpl for $rayon {
    poulpy_cpu_portable::hal_impl_module!(FFT64ModuleDefault);
}
unsafe impl<Rg: Ring> HalVmpImpl<Rg> for $rayon
where
    Self: Fft64RingArith<Rg> + ZnxAutomorphism<Rg>,
    $base: Fft64RingArith<Rg> + ZnxAutomorphism<Rg>,
{
    fn vmp_pmat_prepare_tmp_bytes(module: &Module<Self>, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize {
        <$rayon as $crate::__private::poulpy_hal::execution::ScratchWorkers>::PREPARE
            * <Self as FFT64VmpDefault<Rg>>::vmp_pmat_prepare_tmp_bytes_default(module, rows, cols_in, cols_out, size)
    }

    fn vmp_pmat_prepare(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let n = res.n();
        $crate::__private::poulpy_hal::layouts::check_degree::<Self>(module.n(), n);
        assert_eq!(a.n(), n, "vmp_pmat_prepare: a.n():{} != res.n():{n}", a.n());
        let per_worker = fft64_vmp_pmat_prepare_tmp_bytes(n);
        let rows = a.cols_in() * a.rows();
        let workers = $crate::workers_within(
            rows.min(<$rayon as $crate::__private::poulpy_hal::execution::ScratchWorkers>::PREPARE),
            per_worker,
            scratch.available(),
        );
        let (tmp, _) = $crate::take_scratch::<Self, f64>(scratch.borrow(), workers * per_worker / core::mem::size_of::<f64>());
        fft64_vmp_pmat_prepare::<Self, Rg>(module.get_fft_plan(n), res, a, tmp);
    }

    fn vmp_apply_dft_to_dft_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        b_cols_out: usize,
        b_size: usize,
    ) -> usize {
        <$rayon as $crate::__private::poulpy_hal::execution::ScratchWorkers>::VMP
            * <Self as FFT64VmpDefault<Rg>>::vmp_apply_dft_to_dft_tmp_bytes_default(
                module, res_size, a_size, b_rows, b_cols_in, b_cols_out, b_size,
            )
    }

    fn vmp_apply_dft_to_dft(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        if RayonTaskExecutor::should_serialize_inner() {
            return <Self as FFT64VmpDefault<Rg>>::vmp_apply_dft_to_dft_with_kernel_default::<$base, SerialTaskExecutor>(
                module,
                res,
                a,
                b,
                limb_offset,
                1,
                scratch,
            );
        }
        let mut scratch = scratch.borrow();
        <Self as FFT64VmpDefault<Rg>>::vmp_apply_dft_to_dft_with_kernel_default::<$base, RayonTaskExecutor>(
            module,
            res,
            a,
            b,
            limb_offset,
            <$rayon as $crate::__private::poulpy_hal::execution::ScratchWorkers>::VMP,
            &mut scratch,
        )
    }

    fn vmp_apply_dft_to_dft_add_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_rows: usize,
        b_cols_in: usize,
        b_cols_out: usize,
        b_size: usize,
    ) -> usize {
        // The add accumulates into `res`, so it takes the scratch of the product,
        // already scaled by `ScratchWorkers::VMP`.
        <Self as HalVmpImpl<Rg>>::vmp_apply_dft_to_dft_tmp_bytes(module, res_size, a_size, b_rows, b_cols_in, b_cols_out, b_size)
    }

    fn vmp_apply_dft_to_dft_add(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        if RayonTaskExecutor::should_serialize_inner() {
            return <Self as FFT64VmpDefault<Rg>>::vmp_apply_dft_to_dft_add_with_kernel_default::<$base, SerialTaskExecutor>(
                module,
                res,
                a,
                b,
                limb_offset,
                1,
                scratch,
            );
        }
        let mut scratch = scratch.borrow();
        <Self as FFT64VmpDefault<Rg>>::vmp_apply_dft_to_dft_add_with_kernel_default::<$base, RayonTaskExecutor>(
            module,
            res,
            a,
            b,
            limb_offset,
            <$rayon as $crate::__private::poulpy_hal::execution::ScratchWorkers>::VMP,
            &mut scratch,
        )
    }

    fn vmp_extract_selected_rows(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &VmpPMatBackendRef<'_, Self, Rg>,
        first_row: usize,
        row_step: usize,
    ) {
        <Self as FFT64VmpDefault<Rg>>::vmp_extract_selected_rows_default(module, res, a, first_row, row_step)
    }

    fn vmp_zero(module: &Module<Self>, res: &mut VmpPMatBackendMut<'_, Self, Rg>) {
        <Self as FFT64VmpDefault<Rg>>::vmp_zero_default(module, res)
    }
}
unsafe impl<Rg: Ring> HalCnvImpl<Rg> for $rayon
where
    Self: Fft64RingArith<Rg> + ZnxAutomorphism<Rg>,
    $base: Fft64RingArith<Rg> + ZnxAutomorphism<Rg>,
{
    poulpy_cpu_portable::hal_impl_cnv!(FFT64ConvolutionDefault, Rg);
}
unsafe impl<Rg: Ring> HalVecZnxBigImpl<Rg> for $rayon
where
    Self: ZnxAutomorphism<Rg>,
    $base: ZnxAutomorphism<Rg>,
{
    fn vec_znx_big_from_small(
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_from_small(cols, &mut base_big_mut(res), res_col, a, a_col)
    }

    fn vec_znx_big_add(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_add(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
            &base_big_ref(b),
            b_col,
        )
    }

    fn vec_znx_big_add_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_assign(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
        )
    }

    fn vec_znx_big_add_small(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_small(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
            b,
            b_col,
        )
    }

    fn vec_znx_big_add_small_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_small_assign(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            a,
            a_col,
        )
    }

    fn vec_znx_big_sub(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
            &base_big_ref(b),
            b_col,
        )
    }

    fn vec_znx_big_sub_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_assign(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
        )
    }

    fn vec_znx_big_sub_negate_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_negate_assign(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
        )
    }

    fn vec_znx_big_sub_small_a(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_small_a(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            a,
            a_col,
            &base_big_ref(b),
            b_col,
        )
    }

    fn vec_znx_big_sub_small_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_small_assign(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            a,
            a_col,
        )
    }

    fn vec_znx_big_sub_small_b(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_small_b(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
            b,
            b_col,
        )
    }

    fn vec_znx_big_sub_small_negate_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_sub_small_negate_assign(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            a,
            a_col,
        )
    }

    fn vec_znx_big_inner_sum(
        module: &Module<Self>,
        cols: usize,        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        res_coeff: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_inner_sum(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            res_coeff,
            &base_big_ref(a),
            a_col,
        )
    }

    fn vec_znx_big_col_weighted_sum(
        module: &Module<Self>,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        weights: &ScalarZnxBackendRef<'_, Self, Rg>,
        weights_col: usize,
        cols: usize,
        coeffs: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_col_weighted_sum(
            base_module(module),
            &mut base_big_mut(res),
            res_col,
            a,
            weights,
            weights_col,
            cols,
            coeffs,
        )
    }

    fn vec_znx_big_scalar_product(
        module: &Module<Self>,
        cols: usize,        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &ScalarZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_scalar_product(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            a,
            a_col,
            b,
            b_col,
        )
    }

    fn vec_znx_big_negate(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_negate(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
        )
    }

    fn vec_znx_big_negate_assign(module: &Module<Self>, cols: usize, res: &mut VecZnxBigBackendMut<'_, Self, Rg>, res_col: usize) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_negate_assign(
            base_module(module),
            cols,
            &mut base_big_mut(res),
            res_col,
        )
    }

    fn vec_znx_big_normalize_tmp_bytes(_module: &Module<Self>) -> usize {
        0
    }

    // The native carry kernel needs no scratch per worker.
    fn vec_znx_big_normalize_carry_tmp_bytes(
        _module: &Module<Self>,
        _res_size: usize,
        _quotient_size: usize,
        _remainder_size: usize,
    ) -> usize {
        0
    }

    fn vec_znx_big_normalize(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        witnesses: &mut [$crate::__private::poulpy_hal::layouts::RoundingWitness<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        $crate::__private::poulpy_hal::oep::vec_znx_big_normalize_each(
            module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witnesses, scratch,
            |res, res_col, a_col, witness, scratch| {
                // One shared check, with or without a witness, so that every backend refuses an invalid call alike before any write.
                $crate::__private::poulpy_hal::oep::check_big_normalize::<Self, Rg>(
                    module,
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    a,
                    a_base2k,
                    a_col,
                    witness.as_ref(),
                    <Self as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes,
                    scratch,
                );
                match witness {
                    Some($crate::__private::poulpy_hal::layouts::RoundingWitness::Carry(carry)) => {
                        return $crate::normalize::vec_znx_big_normalize_carry_par::<$base, Self, Rg>(
                            res,
                            res_base2k,
                            res_k,
                            res_offset,
                            res_col,
                            $crate::__private::poulpy_hal::layouts::RoundingCarry {
                                quotient: carry.quotient,
                                remainder: carry.remainder,
                            },
                            &base_big_ref(a),
                            a_base2k,
                            a_col,
                        );
                    }
                    // The sum is the source.
                    Some($crate::__private::poulpy_hal::layouts::RoundingWitness::Sum(mut sum, sum_col)) => {
                        $crate::__private::poulpy_hal::oep::vec_znx_big_sum_witness_derived::<Self, Rg>(module, &mut sum, sum_col, a, a_col)
                    }
                    None => {}
                }
                let a_vec: VecZnxBackendRef<'_, $base, Rg> = VecZnx::from_shape(&**a.data(), a.shape());
                $crate::normalize::vec_znx_normalize_par::<$base, $rayon, Rg>(
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &a_vec,
                    a_base2k,
                    a_col,
                );
            },
        );
    }

    fn vec_znx_big_automorphism(
        module: &Module<Self>,
        cols: usize,
        k: i64,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_automorphism(
            base_module(module),
            cols,
            k,
            &mut base_big_mut(res),
            res_col,
            &base_big_ref(a),
            a_col,
        )
    }

    fn vec_znx_big_automorphism_assign_tmp_bytes(module: &Module<Self>) -> usize {
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_automorphism_assign_tmp_bytes(base_module(module))
    }

    fn vec_znx_big_automorphism_assign(
        module: &Module<Self>,
        cols: usize,
        k: i64,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let mut scratch = scratch.borrow().into_backend::<$base>();
        <$base as HalVecZnxBigImpl<Rg>>::vec_znx_big_automorphism_assign(
            base_module(module),
            cols,
            k,
            &mut base_big_mut(res),
            res_col,
            &mut scratch,
        )
    }

    $crate::__private::poulpy_cpu_portable::hal_impl_vec_znx_big_add_noise!(Rg);
}
unsafe impl<Rg: Ring> HalSvpImpl<Rg> for $rayon
where
    Self: Fft64RingArith<Rg> + ZnxAutomorphism<Rg>,
    $base: Fft64RingArith<Rg> + ZnxAutomorphism<Rg>,
{
    poulpy_cpu_portable::hal_impl_svp!(FFT64SvpDefault, Rg);
}
unsafe impl<Rg: Ring> HalVecZnxDftImpl<Rg> for $rayon
where
    Self: Fft64RingArith<Rg> + ZnxAutomorphism<Rg>,
    $base: Fft64RingArith<Rg> + ZnxAutomorphism<Rg>,
{

    fn vec_znx_idft_normalize_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        0
    }

    // The transform's scratch is free again when the carrying normalization runs.
    fn vec_znx_idft_normalize_carry_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize {
        <Self as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(module, res_size, a_size).max(
            <Self as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(module, res_size, quotient_size, remainder_size),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize, res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, Self, Rg>, std::ops::Range<usize>)>,
        witnesses: &mut [$crate::__private::poulpy_hal::layouts::RoundingWitness<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        $crate::__private::poulpy_hal::oep::vec_znx_idft_normalize_each(
            module, cols, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witnesses, scratch,
            |res, res_col, a, a_col, addend, witness, scratch| {
                $crate::__private::poulpy_hal::oep::check_idft_normalize::<Self, Rg>(
                    module, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witness.as_ref(),
                    <Self as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes,
                    <Self as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_carry_tmp_bytes, scratch,
                );
                let n = a.n();
                let a_cols = a.cols();
                let a_size = a.size();
                let plan: &$crate::__private::poulpy_cpu_portable::kernels::fft64::module::FFT64Plan<f64, Rg> = module.get_fft_plan(n);
                let divisor = <$base as Fft64RingArith<Rg>>::fft64_divisor(plan);
                // In-place inverse FFT per limb; the buffer becomes `VecZnx` layout.
                if $crate::parallel_limb_tasks(a_size) {
                    a.raw_mut().par_chunks_mut(n * a_cols).for_each(|group| {
                        let slot = &mut group[n * a_col..][..n];
                        <$base as Fft64RingArith<Rg>>::fft64_inverse(plan, slot);
                        <$base as ReimArith>::reim_to_znx_assign(slot, divisor);
                    });
                } else {
                    for group in a.raw_mut().chunks_mut(n * a_cols) {
                        let slot = &mut group[n * a_col..][..n];
                        <$base as Fft64RingArith<Rg>>::fft64_inverse(plan, slot);
                        <$base as ReimArith>::reim_to_znx_assign(slot, divisor);
                    }
                }
                let a_shape = a.shape();
                if let Some((add, add_col)) = addend {
                    let mut big: VecZnxBigBackendMut<'_, $base, Rg> = VecZnxBig::from_shape(&mut **a.data_mut(), a_shape);
                    let mut big_ref = &mut big;
                    vec_znx_big_add_small_assign_portable::<_, _, $base, Rg>(
                        &mut big_ref,
                        a_col,
                        &add,
                        add_col,
                    );
                }
                if let Some(witness) = witness {
                    let big: VecZnxBigBackendRef<'_, Self, Rg> = VecZnxBig::from_shape(&**a.data(), a_shape);
                    return Self::vec_znx_big_normalize(
                        module,
                        1,
                        res,
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        &big,
                        a_base2k,
                        a_col,
                        &mut [witness],
                        scratch,
                    );
                }
                let a_vec: VecZnxBackendRef<'_, $base, Rg> = VecZnx::from_shape(&**a.data(), a_shape);
                $crate::normalize::vec_znx_normalize_par::<$base, $rayon, Rg>(
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &a_vec,
                    a_base2k,
                    a_col,
                );
            },
        );
    }
    fn vec_znx_dft_apply(
        module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        $crate::__private::poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
            |[res_col, a_col]| {
                $crate::__private::poulpy_cpu_portable::kernels::fft64::vec_znx_dft::check_operand(res.n(), res, res_col);
                $crate::__private::poulpy_cpu_portable::kernels::fft64::vec_znx_dft::check_operand(res.n(), a, a_col);
                $crate::__private::poulpy_hal::layouts::assert_dense(a, "vec_znx_dft_apply");
                assert!(step >= 1, "vec_znx_dft_apply: step must be >= 1");
                if !$crate::parallel_limb_tasks(res.size()) {
                    return <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_apply(
                        base_module(module),
                        1,
                        step,
                        offset,
                        &mut base_dft_mut(res),
                        res_col,
                        a,
                        a_col,
                    );
                }

                let n = res.n();
                $crate::__private::poulpy_hal::layouts::check_degree::<Self>(module.n(), n);
                let cols = res.cols();
                let a_size = a.size();
                let plan: &$crate::__private::poulpy_cpu_portable::kernels::fft64::module::FFT64Plan<f64, Rg> = module.get_fft_plan(n);
                res.raw_mut().par_chunks_mut(n * cols).enumerate().for_each(|(j, group)| {
                    let dst = &mut group[n * res_col..][..n];
                    let limb = offset + j * step;
                    if limb < a_size {
                        <$base as ReimArith>::reim_from_znx(dst, a.at(a_col, limb));
                        <$base as Fft64RingArith<Rg>>::fft64_forward(plan, dst);
                    } else {
                        <$base as ReimArith>::reim_zero(dst);
                    }
                });
            },
        );
    }

    fn vec_znx_idft_apply_tmp_bytes(module: &Module<Self>) -> usize {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_idft_apply_tmp_bytes(base_module(module))
    }

    fn vec_znx_idft_apply(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        $crate::__private::poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
            |[res_col, a_col]| {
                $crate::__private::poulpy_cpu_portable::kernels::fft64::vec_znx_dft::check_operand(res.n(), res, res_col);
                $crate::__private::poulpy_cpu_portable::kernels::fft64::vec_znx_dft::check_operand(res.n(), a, a_col);
                if !$crate::parallel_limb_tasks(res.size()) {
                    let mut scratch = scratch.borrow().into_backend::<$base>();
                    return <$base as HalVecZnxDftImpl<Rg>>::vec_znx_idft_apply(
                        base_module(module),
                        1,
                        &mut base_big_mut(res),
                        res_col,
                        &base_dft_ref(a),
                        a_col,
                        &mut scratch,
                    );
                }

                let n = res.n();
                $crate::__private::poulpy_hal::layouts::check_degree::<Self>(module.n(), n);
                let res_cols = res.cols();
                let a_cols = a.cols();
                let min_size = res.size().min(a.size());
                let a_raw = a.raw();
                let plan: &$crate::__private::poulpy_cpu_portable::kernels::fft64::module::FFT64Plan<f64, Rg> = module.get_fft_plan(n);
                let divisor = <$base as Fft64RingArith<Rg>>::fft64_divisor(plan);
                res.raw_mut().par_chunks_mut(n * res_cols).enumerate().for_each(|(j, group)| {
                    let dst = &mut group[n * res_col..][..n];
                    if j < min_size {
                        let dst_f64 = $crate::__private::bytemuck::cast_slice_mut(dst);
                        let src = &a_raw[n * (j * a_cols + a_col)..][..n];
                        <$base as ReimArith>::reim_copy(dst_f64, src);
                        <$base as Fft64RingArith<Rg>>::fft64_inverse(plan, dst_f64);
                        <$base as ReimArith>::reim_to_znx_assign(dst_f64, divisor);
                    } else {
                        <$base as ZnxZero>::znx_zero(dst);
                    }
                });
            },
        );
    }

    fn vec_znx_dft_add(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_add(
            base_module(module),
            cols,
            &mut base_dft_mut(res),
            res_col,
            &base_dft_ref(a),
            a_col,
            &base_dft_ref(b),
            b_col,
        )
    }

    fn vec_znx_dft_add_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_add_assign(
            base_module(module),
            cols,
            &mut base_dft_mut(res),
            res_col,
            &base_dft_ref(a),
            a_col,
        )
    }

    fn vec_znx_dft_sub(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_sub(
            base_module(module),
            cols,
            &mut base_dft_mut(res),
            res_col,
            &base_dft_ref(a),
            a_col,
            &base_dft_ref(b),
            b_col,
        )
    }

    fn vec_znx_dft_sub_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_sub_assign(
            base_module(module),
            cols,
            &mut base_dft_mut(res),
            res_col,
            &base_dft_ref(a),
            a_col,
        )
    }

    fn vec_znx_dft_sub_negate_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_sub_negate_assign(
            base_module(module),
            cols,
            &mut base_dft_mut(res),
            res_col,
            &base_dft_ref(a),
            a_col,
        )
    }

    fn vec_znx_dft_copy(
        module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_copy(
            base_module(module),
            cols,
            step,
            offset,
            &mut base_dft_mut(res),
            res_col,
            &base_dft_ref(a),
            a_col,
        )
    }

    fn vec_znx_dft_zero(module: &Module<Self>, cols: usize, res: &mut VecZnxDftBackendMut<'_, Self, Rg>, res_col: usize) {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_zero(base_module(module), cols, &mut base_dft_mut(res), res_col)
    }

    type AutomorphismPlan = <$base as HalVecZnxDftImpl<Rg>>::AutomorphismPlan;

    fn vec_znx_dft_automorphism_plan(module: &Module<Self>, n: usize, p: i64) -> Self::AutomorphismPlan {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_automorphism_plan(base_module(module), n, p)
    }

    fn vec_znx_dft_automorphism_with_plan(
        module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <$base as HalVecZnxDftImpl<Rg>>::vec_znx_dft_automorphism_with_plan(
            base_module(module),
            cols,
            plan,
            &mut base_dft_mut(res),
            res_col,
            &base_dft_ref(a),
            a_col,
        )
    }

    fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes(
        _module: &Module<Self>,
        _res_size: usize,
        _a_size: usize,
    ) -> usize {
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_automorphism_add_with_plan(
        _module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let _ = scratch;
        $crate::__private::poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols())],
            |[res_col, a_col]| {
                if $crate::RayonTaskExecutor::should_serialize_inner() {
                    $crate::__private::poulpy_cpu_portable::kernels::fft64::vec_znx_dft::vec_znx_dft_automorphism_add_portable::<
                        $base,
                        poulpy_hal::execution::SerialTaskExecutor,
                        Rg,
                    >(plan, &mut base_dft_mut(res), res_col, &base_dft_ref(a), a_col);
                } else {
                    $crate::__private::poulpy_cpu_portable::kernels::fft64::vec_znx_dft::vec_znx_dft_automorphism_add_portable::<
                        $base,
                        $crate::RayonTaskExecutor,
                        Rg,
                    >(plan, &mut base_dft_mut(res), res_col, &base_dft_ref(a), a_col);
                }
            },
        );
    }
}

#[cfg(test)]
mod fft64_rayon_tests {
    #[allow(unused_imports)]
    use super::*;
    use $crate::__private::poulpy_cpu_portable::kernels::znx::ZnxAdd;

    $crate::rayon_carry_test_suite!($base, $rayon);

    #[test]
    fn coefficient_add_matches_wrapping_arithmetic() {
        let a = vec![i64::MAX; 1 << 16];
        let b = vec![1; 1 << 16];
        let mut actual = vec![0; 1 << 16];
        <$rayon as ZnxAdd>::znx_add(&mut actual, &a, &b);
        assert!(actual.iter().all(|&x| x == i64::MIN));
    }
}

        }
    };
}
