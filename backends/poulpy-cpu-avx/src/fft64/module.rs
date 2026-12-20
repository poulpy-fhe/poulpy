use std::ptr::NonNull;

use poulpy_cpu_portable::hal_defaults::BigWordHadamardProduct;
use poulpy_cpu_portable::kernels::{
    FFT64Plans, PerRing, RightRead,
    fft64::{
        convolution::I64Ops,
        module::{FFT64HandleFactory, FFT64Plan, FFT64PlanNew, FFTHandleProvider},
        reim::{ReimArith, ReimFFTExecute, ReimFFTTable, ReimIFFTTable, reim_copy_portable, reim_zero_portable},
        reim4::{Reim4BlkMatVec, Reim4Convolution},
    },
    znx::{
        ZnxAdd, ZnxAddAssign, ZnxCopy, ZnxMulAddPowerOfTwo, ZnxMulPowerOfTwo, ZnxMulPowerOfTwoAssign, ZnxNegate, ZnxNegateAssign,
        ZnxRotate, ZnxSub, ZnxSubAssign, ZnxSubNegateAssign, ZnxSwitchRing, ZnxZero, znx_copy_portable, znx_rotate_portable,
        znx_zero_portable,
    },
};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    layouts::{Backend, Host, Ring, VecZnxShape},
};

use crate::{
    FFT64Avx,
    fft64::{
        convolution::{
            i64_convolution_by_const_1coeff_avx, i64_convolution_by_real_const_2coeffs_avx, i64_extract_1blk_contiguous_avx,
            i64_save_1blk_contiguous_avx,
        },
        reim::{
            ReimFFTAvx, ReimIFFTAvx, reim_add_assign_avx2_fma, reim_add_avx2_fma, reim_addmul_avx2_fma,
            reim_from_znx_i64_bnd50_fma, reim_mul_assign_avx2_fma, reim_mul_avx2_fma, reim_negate_assign_avx2_fma,
            reim_negate_avx2_fma, reim_sub_assign_avx2_fma, reim_sub_avx2_fma, reim_sub_negate_assign_avx2_fma,
            reim_to_znx_i64_assign_bnd63_avx2_fma, reim_to_znx_i64_bnd63_avx2_fma,
        },
        reim4::{
            reim4_convolution_1coeff_avx, reim4_convolution_2coeffs_avx, reim4_convolution_apply_accumulate_avx,
            reim4_convolution_apply_avx, reim4_convolution_avx, reim4_convolution_by_real_const_1coeff_avx,
            reim4_convolution_by_real_const_2coeffs_avx, reim4_convolution_pairwise_apply_avx,
            reim4_extract_1blk_from_reim_contiguous_avx, reim4_save_1blk_to_reim_avx, reim4_save_1blk_to_reim_contiguous_avx,
            reim4_save_2blk_to_reim_avx, reim4_vec_mat1col_product_avx, reim4_vec_mat2cols_2ndcol_product_avx,
            reim4_vec_mat2cols_product_avx,
        },
    },
    znx_avx::{
        znx_add_assign_avx, znx_add_avx, znx_mul_add_power_of_two_avx, znx_mul_power_of_two_assign_avx, znx_mul_power_of_two_avx,
        znx_negate_assign_avx, znx_negate_avx, znx_sub_assign_avx, znx_sub_avx, znx_sub_negate_assign_avx, znx_switch_ring_avx,
    },
};

/// Backend-specific handle storing precomputed FFT/IFFT twiddle factors of both rings.
///
/// This structure is allocated once during [`Module::new()`](poulpy_hal::layouts::Module::new)
/// and persists for the lifetime of the module. It contains the precomputed complex roots of unity
/// (twiddle factors) of the FFT and inverse FFT of both rings for every degree the module serves,
/// all built at construction.
///
/// # Memory layout
///
/// - **Alignment**: Natural alignment for `f64` arrays (8 bytes).
/// - **Size**: `O(n)` storage for `n`-degree polynomial ring (twiddle tables scale linearly).
/// - **Ownership**: Managed via `Box` and leaked to obtain a stable `NonNull` pointer stored in `Module`.
///
/// # Thread safety
///
/// Twiddle tables are **immutable** after construction, making this type safe to share across threads
/// via `&Module<FFT64Avx>`. The `Module` type enforces `Send + Sync` bounds.
///
/// # Destruction
///
/// The handle is destroyed via [`Backend::destroy()`](poulpy_hal::layouts::Backend::destroy)
/// when the module is dropped, which reconstructs the `Box` from the raw pointer and drops it.
#[repr(C)]
pub struct FFT64AvxHandle {
    ring_plans: PerRing<FFT64Plans>,
    table_cache: ::poulpy_cpu_portable::table_cache::ModuleTableCache,
}

impl poulpy_hal::execution::ScratchWorkers for FFT64Avx {}

impl poulpy_hal::layouts::MaxBase2k for FFT64Avx {
    fn max_base2k<Rg: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize {
        poulpy_hal::layouts::max_base2k_fft64::<Self, Rg>(n, products, failure_bits, squaring)
    }
}

impl Backend for FFT64Avx {
    const DFT_LIMBS_CONTIGUOUS: bool = true;

    type TaskExecutor = poulpy_hal::execution::SerialTaskExecutor;
    type DftWord = f64;
    type ZnxWord = i64;
    type BigWord = i64;
    type OwnedBuf = AlignedBuf;
    type BufRef<'a> = &'a [u8];
    type BufMut<'a> = &'a mut [u8];
    type Handle = FFT64AvxHandle;
    type Location = Host;

    fn source(
        _module: &poulpy_hal::layouts::Module<Self>,
        prng: poulpy_hal::prng::PRNGId,
        seed: [u8; 32],
    ) -> poulpy_hal::source::Source {
        poulpy_cpu_portable::source_under(prng, seed)
    }
    fn alloc_bytes(len: usize) -> Self::OwnedBuf {
        alloc_aligned::<u8>(len)
    }
    fn from_host_bytes(bytes: &[u8]) -> Self::OwnedBuf {
        AlignedBuf::from(bytes)
    }
    fn to_host_bytes(buf: &Self::OwnedBuf) -> Vec<u8> {
        buf.to_vec()
    }
    fn copy_to_host(buf: &Self::OwnedBuf, dst: &mut [u8]) {
        assert!(buf.len() >= dst.len());
        dst.copy_from_slice(&buf[..dst.len()]);
    }
    fn copy_from_host(buf: &mut Self::OwnedBuf, src: &[u8]) {
        assert!(buf.len() >= src.len());
        let src_len = src.len();
        buf[..src_len].copy_from_slice(src);
        buf[src_len..].fill(0);
    }
    fn copy_view_to_host(buf: &Self::BufRef<'_>, dst: &mut [u8]) {
        assert!(buf.len() >= dst.len());
        dst.copy_from_slice(&buf[..dst.len()]);
    }
    fn copy_host_to_view(buf: &mut Self::BufMut<'_>, src: &[u8]) {
        assert!(buf.len() >= src.len());
        let src_len = src.len();
        buf[..src_len].copy_from_slice(src);
        buf[src_len..].fill(0);
    }

    fn wipe_view(buf: &mut Self::BufMut<'_>) {
        poulpy_hal::wipe_bytes(buf);
    }
    fn len_bytes(buf: &Self::OwnedBuf) -> usize {
        buf.len()
    }

    fn try_check_znx_column<W>(view: &Self::BufRef<'_>, shape: VecZnxShape, col: usize) -> std::result::Result<(), &'static str> {
        shape.try_check_host_column::<W>(view, col)
    }

    fn len_bytes_ref(buf: &Self::BufRef<'_>) -> usize {
        buf.len()
    }

    fn len_bytes_mut(buf: &Self::BufMut<'_>) -> usize {
        buf.len()
    }
    fn view(buf: &Self::OwnedBuf) -> Self::BufRef<'_> {
        buf.as_slice()
    }
    fn view_ref<'a, 'b>(buf: &'a Self::BufRef<'b>) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        buf
    }
    fn view_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        &buf[..]
    }
    fn view_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>) -> Self::BufMut<'a>
    where
        Self: 'b,
    {
        &mut buf[..]
    }
    fn view_mut(buf: &mut Self::OwnedBuf) -> Self::BufMut<'_> {
        buf.as_mut_slice()
    }
    fn region(buf: &Self::OwnedBuf, offset: usize, len: usize) -> Self::BufRef<'_> {
        &buf[offset..offset + len]
    }
    fn region_mut(buf: &mut Self::OwnedBuf, offset: usize, len: usize) -> Self::BufMut<'_> {
        buf.region_mut(offset, len)
    }
    fn region_ref<'a, 'b>(buf: &'a Self::BufRef<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        &buf[offset..offset + len]
    }
    fn region_ref_mut<'a, 'b>(buf: &'a Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufRef<'a>
    where
        Self: 'b,
    {
        &buf[offset..offset + len]
    }
    fn region_mut_ref<'a, 'b>(buf: &'a mut Self::BufMut<'b>, offset: usize, len: usize) -> Self::BufMut<'a>
    where
        Self: 'b,
    {
        &mut buf[offset..offset + len]
    }
    unsafe fn destroy(handle: NonNull<Self::Handle>) {
        unsafe {
            drop(Box::from_raw(handle.as_ptr()));
        }
    }
}

/// # Safety
///
/// The returned handle must be fully initialized for `n`.
unsafe impl FFT64HandleFactory for FFT64AvxHandle {
    fn create_fft64_handle(n: usize) -> Self {
        FFT64AvxHandle {
            table_cache: Default::default(),
            ring_plans: PerRing::new(FFT64Avx::MIN_DEGREE, n, FFT64Plan::new, |_, n| FFT64Plan::new(n)),
        }
    }

    fn assert_fft64_runtime_support() {
        if !std::arch::is_x86_feature_detected!("avx")
            || !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            panic!("arch must support avx2, avx and fma")
        }
    }
}

/// # Safety
///
/// The returned references are valid for the lifetime of `&self`: the plans of both rings are built in
/// [`FFT64HandleFactory::create_fft64_handle`] and never change.
unsafe impl<Rg: Ring> FFTHandleProvider<f64, Rg> for FFT64AvxHandle {
    fn get_fft_plan(&self, n: usize) -> &FFT64Plan<f64, Rg> {
        self.ring_plans.on_ring::<Rg>(n)
    }
}

impl ZnxAdd for FFT64Avx {
    #[inline(always)]
    fn znx_add(res: &mut [i64], a: &[i64], b: &[i64]) {
        unsafe {
            znx_add_avx(res, a, b);
        }
    }
}

impl ZnxAddAssign for FFT64Avx {
    #[inline(always)]
    fn znx_add_assign(res: &mut [i64], a: &[i64]) {
        unsafe {
            znx_add_assign_avx(res, a);
        }
    }
}

impl ZnxSub for FFT64Avx {
    #[inline(always)]
    fn znx_sub(res: &mut [i64], a: &[i64], b: &[i64]) {
        unsafe {
            znx_sub_avx(res, a, b);
        }
    }
}

impl ZnxSubAssign for FFT64Avx {
    #[inline(always)]
    fn znx_sub_assign(res: &mut [i64], a: &[i64]) {
        unsafe {
            znx_sub_assign_avx(res, a);
        }
    }
}

impl ZnxSubNegateAssign for FFT64Avx {
    #[inline(always)]
    fn znx_sub_negate_assign(res: &mut [i64], a: &[i64]) {
        unsafe {
            znx_sub_negate_assign_avx(res, a);
        }
    }
}

impl ZnxCopy for FFT64Avx {
    #[inline(always)]
    fn znx_copy(res: &mut [i64], a: &[i64]) {
        znx_copy_portable(res, a);
    }
}

impl ZnxNegate for FFT64Avx {
    #[inline(always)]
    fn znx_negate(res: &mut [i64], src: &[i64]) {
        unsafe {
            znx_negate_avx(res, src);
        }
    }
}

impl ZnxNegateAssign for FFT64Avx {
    #[inline(always)]
    fn znx_negate_assign(res: &mut [i64]) {
        unsafe {
            znx_negate_assign_avx(res);
        }
    }
}

impl ZnxMulAddPowerOfTwo for FFT64Avx {
    #[inline(always)]
    fn znx_muladd_power_of_two(k: i64, res: &mut [i64], a: &[i64]) {
        unsafe {
            znx_mul_add_power_of_two_avx(k, res, a);
        }
    }
}

impl ZnxMulPowerOfTwo for FFT64Avx {
    #[inline(always)]
    fn znx_mul_power_of_two(k: i64, res: &mut [i64], a: &[i64]) {
        unsafe {
            znx_mul_power_of_two_avx(k, res, a);
        }
    }
}

impl ZnxMulPowerOfTwoAssign for FFT64Avx {
    #[inline(always)]
    fn znx_mul_power_of_two_assign(k: i64, res: &mut [i64]) {
        unsafe {
            znx_mul_power_of_two_assign_avx(k, res);
        }
    }
}

impl ZnxRotate for FFT64Avx {
    #[inline(always)]
    fn znx_rotate(p: i64, res: &mut [i64], src: &[i64]) {
        znx_rotate_portable::<Self>(p, res, src);
    }
}

impl ZnxZero for FFT64Avx {
    #[inline(always)]
    fn znx_zero(res: &mut [i64]) {
        znx_zero_portable(res);
    }
}

impl ZnxSwitchRing for FFT64Avx {
    #[inline(always)]
    fn znx_switch_ring(res: &mut [i64], a: &[i64]) {
        unsafe {
            znx_switch_ring_avx(res, a);
        }
    }
}

impl poulpy_cpu_portable::kernels::znx_normalize::ZnxNormalize for FFT64Avx {
    type WideLanes = poulpy_cpu_portable::kernels::znx_normalize::SimdLanes<16>;
    type BigWideLanes = poulpy_cpu_portable::kernels::znx_normalize::SimdLanes<16>;
}

impl ReimFFTExecute<ReimFFTTable<f64>, f64> for FFT64Avx {
    #[inline(always)]
    fn reim_dft_execute(table: &ReimFFTTable<f64>, data: &mut [f64]) {
        ReimFFTAvx::reim_dft_execute(table, data);
    }
}

impl ReimFFTExecute<ReimIFFTTable<f64>, f64> for FFT64Avx {
    #[inline(always)]
    fn reim_dft_execute(table: &ReimIFFTTable<f64>, data: &mut [f64]) {
        ReimIFFTAvx::reim_dft_execute(table, data);
    }
}

impl ReimArith for FFT64Avx {
    #[inline(always)]
    fn reim_from_znx(res: &mut [f64], a: &[i64]) {
        unsafe { reim_from_znx_i64_bnd50_fma(res, a) }
    }

    #[inline(always)]
    fn reim_to_znx(res: &mut [i64], divisor: f64, a: &[f64]) {
        unsafe { reim_to_znx_i64_bnd63_avx2_fma(res, divisor, a) }
    }

    #[inline(always)]
    fn reim_to_znx_assign(res: &mut [f64], divisor: f64) {
        unsafe { reim_to_znx_i64_assign_bnd63_avx2_fma(res, divisor) }
    }

    #[inline(always)]
    fn reim_add(res: &mut [f64], a: &[f64], b: &[f64]) {
        unsafe { reim_add_avx2_fma(res, a, b) }
    }

    #[inline(always)]
    fn reim_add_assign(res: &mut [f64], a: &[f64]) {
        unsafe { reim_add_assign_avx2_fma(res, a) }
    }

    #[inline(always)]
    fn reim_sub(res: &mut [f64], a: &[f64], b: &[f64]) {
        unsafe { reim_sub_avx2_fma(res, a, b) }
    }

    #[inline(always)]
    fn reim_sub_assign(res: &mut [f64], a: &[f64]) {
        unsafe { reim_sub_assign_avx2_fma(res, a) }
    }

    #[inline(always)]
    fn reim_sub_negate_assign(res: &mut [f64], a: &[f64]) {
        unsafe { reim_sub_negate_assign_avx2_fma(res, a) }
    }

    #[inline(always)]
    fn reim_negate(res: &mut [f64], a: &[f64]) {
        unsafe { reim_negate_avx2_fma(res, a) }
    }

    #[inline(always)]
    fn reim_negate_assign(res: &mut [f64]) {
        unsafe { reim_negate_assign_avx2_fma(res) }
    }

    #[inline(always)]
    fn reim_mul(res: &mut [f64], a: &[f64], b: &[f64]) {
        unsafe { reim_mul_avx2_fma(res, a, b) }
    }

    #[inline(always)]
    fn reim_mul_assign(res: &mut [f64], a: &[f64]) {
        unsafe { reim_mul_assign_avx2_fma(res, a) }
    }

    #[inline(always)]
    fn reim_addmul(res: &mut [f64], a: &[f64], b: &[f64]) {
        unsafe { reim_addmul_avx2_fma(res, a, b) }
    }

    #[inline(always)]
    fn reim_copy(res: &mut [f64], a: &[f64]) {
        reim_copy_portable(res, a)
    }

    #[inline(always)]
    fn reim_zero(res: &mut [f64]) {
        reim_zero_portable(res)
    }

    #[inline(always)]
    fn reim_automorphism(
        plan: &poulpy_cpu_portable::kernels::fft64::vec_znx_dft::Fft64AutomorphismPlan<poulpy_hal::layouts::Standard>,
        res: &mut [f64],
        a: &[f64],
    ) {
        super::automorphism::reim_automorphism_avx(plan, res, a)
    }
}

impl Reim4BlkMatVec for FFT64Avx {
    #[inline(always)]
    fn reim4_extract_1blk_contiguous(m: usize, rows: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
        unsafe { reim4_extract_1blk_from_reim_contiguous_avx(m, rows, blk, dst, src) }
    }

    #[inline(always)]
    fn reim4_save_1blk_contiguous(m: usize, rows: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
        unsafe { reim4_save_1blk_to_reim_contiguous_avx(m, rows, blk, dst, src) }
    }

    #[inline(always)]
    fn reim4_save_1blk<const OVERWRITE: bool>(m: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
        unsafe { reim4_save_1blk_to_reim_avx::<OVERWRITE>(m, blk, dst, src) }
    }

    #[inline(always)]
    fn reim4_save_2blks<const OVERWRITE: bool>(m: usize, blk: usize, dst: &mut [f64], src: &[f64]) {
        unsafe { reim4_save_2blk_to_reim_avx::<OVERWRITE>(m, blk, dst, src) }
    }

    #[inline(always)]
    fn reim4_mat1col_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        unsafe { reim4_vec_mat1col_product_avx(nrows, dst, u, v) }
    }

    #[inline(always)]
    fn reim4_mat2cols_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        unsafe { reim4_vec_mat2cols_product_avx(nrows, dst, u, v) }
    }

    #[inline(always)]
    fn reim4_mat2cols_2ndcol_prod(nrows: usize, dst: &mut [f64], u: &[f64], v: &[f64]) {
        unsafe { reim4_vec_mat2cols_2ndcol_product_avx(nrows, dst, u, v) }
    }
}

impl Reim4Convolution for FFT64Avx {
    #[inline(always)]
    fn reim4_convolution_1coeff(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        unsafe { reim4_convolution_1coeff_avx(k, dst, a, a_size, b, b_size) }
    }

    #[inline(always)]
    fn reim4_convolution_2coeffs(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        unsafe { reim4_convolution_2coeffs_avx(k, dst, a, a_size, b, b_size) }
    }

    #[inline(always)]
    fn reim4_convolution(dst: &mut [f64], dst_size: usize, offset: usize, a: &[f64], a_size: usize, b: &[f64], b_size: usize) {
        assert!(a_size > 0);
        assert!(b_size > 0);
        unsafe { reim4_convolution_avx(dst, dst_size, offset, a, a_size, b, b_size) }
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
        assert!(a_size > 0);
        assert!(b_size > 0);
        assert!(tmp.len() >= 8 * (a_size + 4 + b_size + 16 * min_size));
        unsafe { reim4_convolution_apply_avx(m, min_size, offset, dst, dst_stride, a, a_size, b, b_size, b_read, tmp) }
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
        assert!(a_size > 0);
        assert!(b_size > 0);
        assert!(tmp.len() >= 8 * (a_size + 4 + b_size + 16 * min_size));
        unsafe { reim4_convolution_apply_accumulate_avx(m, min_size, offset, dst, dst_stride, a, a_size, b, b_size, b_read, tmp) }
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
        assert!(a_size > 0);
        assert!(b_size > 0);
        assert!(tmp.len() >= 8 * (a_size + 4 + b_size + 16 * min_size));
        unsafe {
            reim4_convolution_pairwise_apply_avx(
                m, min_size, offset, dst, dst_stride, a0, a1, a_size, b0, b1, b_size, b_read, tmp,
            )
        }
    }

    #[inline(always)]
    fn reim4_convolution_by_real_const_1coeff(k: usize, dst: &mut [f64; 8], a: &[f64], a_size: usize, b: &[f64]) {
        unsafe { reim4_convolution_by_real_const_1coeff_avx(k, dst, a, a_size, b) }
    }

    #[inline(always)]
    fn reim4_convolution_by_real_const_2coeffs(k: usize, dst: &mut [f64; 16], a: &[f64], a_size: usize, b: &[f64]) {
        unsafe { reim4_convolution_by_real_const_2coeffs_avx(k, dst, a, a_size, b) }
    }
}

impl I64Ops for FFT64Avx {
    #[inline(always)]
    fn i64_hadamard_product(res: &mut [i64], a: &[i64], b: &[i64]) {
        unsafe { crate::znx_avx::znx_hadamard_product_i64_avx2(res, a, b) }
    }

    #[inline(always)]
    fn i64_extract_1blk_contiguous(n: usize, offset: usize, rows: usize, blk: usize, dst: &mut [i64], src: &[i64]) {
        unsafe { i64_extract_1blk_contiguous_avx(n, offset, rows, blk, dst, src) }
    }

    #[inline(always)]
    fn i64_save_1blk_contiguous(n: usize, offset: usize, rows: usize, blk: usize, dst: &mut [i64], src: &[i64]) {
        unsafe { i64_save_1blk_contiguous_avx(n, offset, rows, blk, dst, src) }
    }

    #[inline(always)]
    fn i64_convolution_by_const_1coeff(k: usize, dst: &mut [i64; 8], a: &[i64], a_size: usize, b: &[i64]) {
        unsafe { i64_convolution_by_const_1coeff_avx(k, dst, a, a_size, b) }
    }

    #[inline(always)]
    fn i64_convolution_by_const_2coeffs(k: usize, dst: &mut [i64; 16], a: &[i64], a_size: usize, b: &[i64]) {
        unsafe { i64_convolution_by_real_const_2coeffs_avx(k, dst, a, a_size, b) }
    }
}

impl BigWordHadamardProduct for FFT64Avx {
    #[inline(always)]
    fn big_word_hadamard_product(res: &mut [i64], a: &[i64], b: &[i64]) {
        Self::i64_hadamard_product(res, a, b)
    }
}

unsafe impl ::poulpy_cpu_portable::table_cache::ModuleTableCacheProvider for FFT64AvxHandle {
    fn module_plan_cache(&self) -> &::poulpy_cpu_portable::table_cache::ModuleTableCache {
        &self.table_cache
    }
}
