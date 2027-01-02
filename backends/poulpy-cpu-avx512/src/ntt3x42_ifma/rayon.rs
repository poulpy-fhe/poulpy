use std::mem::{ManuallyDrop, size_of};

use ::rayon::prelude::*;
use bytemuck::{cast_slice, cast_slice_mut};

use poulpy_cpu_portable::{
    hal_defaults::{BigWordHadamardProduct, HalVecZnxDefault, NTT4x30VecZnxBigDefault},
    kernels::{
        ntt4x30::I128BigOps,
        znx::{
            ZnxAdd, ZnxAddAssign, ZnxAutomorphism, ZnxAutomorphismRotate, ZnxCopy, ZnxMulAddPowerOfTwo, ZnxMulPowerOfTwo,
            ZnxMulPowerOfTwoAssign, ZnxNegate, ZnxNegateAssign, ZnxRotate, ZnxSub, ZnxSubAssign, ZnxSubNegateAssign,
            ZnxSwitchRing, ZnxZero,
        },
        znx_normalize::{Limbs, LimbsMut, ZnxNormalize},
    },
};
use poulpy_hal::{
    execution::{SerialTaskExecutor, TaskExecutor},
    layouts::{
        CnvDftAccTerm, CnvPVecL, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecR, CnvPVecRBackendMut, CnvPVecRBackendRef,
        DataView, DataViewMut, MatZnxBackendRef, Module, Ring, RoundingWitness, ScalarZnxBackendRef, ScratchArena, Standard,
        SvpPPol, SvpPPolBackendMut, SvpPPolBackendRef, VecZnxBackendMut, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendMut,
        VecZnxBigBackendRef, VecZnxDft, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMat, VmpPMatBackendMut, VmpPMatBackendRef,
        ZnxView, ZnxViewMut,
    },
    oep::{
        HalCnvImpl, HalModuleImpl, HalSvpImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl, HalVmpImpl,
        check_idft_normalize,
    },
};

use super::{NTT3x42Ifma, NTT3x42IfmaRayon, NTT3x42IfmaRayonExecutor};
use super::{
    primes::Primes42,
    tables::{Ntt3x42IfmaTable, Ntt3x42IfmaTableInv},
    traits::Ntt3x42IfmaDFTExecute,
};
use poulpy_cpu_rayon::{RayonTaskExecutor, SendPtr};

fn base_module(module: &Module<NTT3x42IfmaRayon>) -> &Module<NTT3x42Ifma> {
    module.reinterpret()
}

fn base_dft_ref<'a, R: Ring>(a: &'a VecZnxDftBackendRef<'_, NTT3x42IfmaRayon, R>) -> VecZnxDftBackendRef<'a, NTT3x42Ifma, R> {
    VecZnxDft::from_shape(&**a.data(), a.shape())
}

pub(crate) fn base_dft_mut<'a, R: Ring>(
    a: &'a mut VecZnxDftBackendMut<'_, NTT3x42IfmaRayon, R>,
) -> VecZnxDftBackendMut<'a, NTT3x42Ifma, R> {
    let shape = a.shape();
    VecZnxDft::from_shape(&mut **a.data_mut(), shape)
}

fn base_big_mut<'a, R: Ring>(a: &'a mut VecZnxBigBackendMut<'_, NTT3x42IfmaRayon, R>) -> VecZnxBigBackendMut<'a, NTT3x42Ifma, R> {
    let shape = a.shape();
    VecZnxBig::from_shape(&mut **a.data_mut(), shape)
}

fn base_big_ref<'a, R: Ring>(a: &'a VecZnxBigBackendRef<'_, NTT3x42IfmaRayon, R>) -> VecZnxBigBackendRef<'a, NTT3x42Ifma, R> {
    VecZnxBig::from_shape(&**a.data(), a.shape())
}

fn base_svp_ref<'a, R: Ring>(a: &'a SvpPPolBackendRef<'_, NTT3x42IfmaRayon, R>) -> SvpPPolBackendRef<'a, NTT3x42Ifma, R> {
    SvpPPol::from_data(&**a.data(), a.n(), a.cols(), a.hint())
}

fn base_svp_mut<'a, R: Ring>(a: &'a mut SvpPPolBackendMut<'_, NTT3x42IfmaRayon, R>) -> SvpPPolBackendMut<'a, NTT3x42Ifma, R> {
    let (n, cols, hint) = (a.n(), a.cols(), a.hint());
    SvpPPol::from_data(&mut **a.data_mut(), n, cols, hint)
}

fn base_vmp_ref<'a, R: Ring>(a: &'a VmpPMatBackendRef<'_, NTT3x42IfmaRayon, R>) -> VmpPMatBackendRef<'a, NTT3x42Ifma, R> {
    VmpPMat::from_data(&**a.data(), a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size(), a.hint())
}

fn base_vmp_mut<'a, R: Ring>(a: &'a mut VmpPMatBackendMut<'_, NTT3x42IfmaRayon, R>) -> VmpPMatBackendMut<'a, NTT3x42Ifma, R> {
    let (n, rows, cols_in, cols_out, size, hint) = (a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size(), a.hint());
    VmpPMat::from_data(&mut **a.data_mut(), n, rows, cols_in, cols_out, size, hint)
}

pub(crate) fn base_cnv_l_ref<'a, R: Ring>(
    a: &'a CnvPVecLBackendRef<'_, NTT3x42IfmaRayon, R>,
) -> CnvPVecLBackendRef<'a, NTT3x42Ifma, R> {
    CnvPVecL::from_data(&**a.data(), a.n(), a.cols(), a.size(), a.hint())
}

fn base_cnv_l_mut<'a, R: Ring>(a: &'a mut CnvPVecLBackendMut<'_, NTT3x42IfmaRayon, R>) -> CnvPVecLBackendMut<'a, NTT3x42Ifma, R> {
    let (n, cols, size, hint) = (a.n(), a.cols(), a.size(), a.hint());
    CnvPVecL::from_data(&mut **a.data_mut(), n, cols, size, hint)
}

pub(crate) fn base_cnv_r_ref<'a, R: Ring>(
    a: &'a CnvPVecRBackendRef<'_, NTT3x42IfmaRayon, R>,
) -> CnvPVecRBackendRef<'a, NTT3x42Ifma, R> {
    CnvPVecR::from_data(&**a.data(), a.n(), a.cols(), a.size(), a.hint())
}

fn base_cnv_r_mut<'a, R: Ring>(a: &'a mut CnvPVecRBackendMut<'_, NTT3x42IfmaRayon, R>) -> CnvPVecRBackendMut<'a, NTT3x42Ifma, R> {
    let (n, cols, size, hint) = (a.n(), a.cols(), a.size(), a.hint());
    CnvPVecR::from_data(&mut **a.data_mut(), n, cols, size, hint)
}

macro_rules! forward_znx {
    ($trait:ident, $method:ident($($arg:ident: $ty:ty),* $(,)?)) => {
        impl $trait for NTT3x42IfmaRayon {
            #[inline(always)]
            fn $method($($arg: $ty),*) {
                <NTT3x42Ifma as $trait>::$method($($arg),*)
            }
        }
    };
}

use poulpy_cpu_rayon::{parallel_chunk_len, parallel_limb_tasks};

macro_rules! parallel_binary {
    ($trait:ident, $method:ident) => {
        impl $trait for NTT3x42IfmaRayon {
            fn $method(res: &mut [i64], a: &[i64], b: &[i64]) {
                let Some(chunk) = parallel_chunk_len::<Self>(res.len()) else {
                    return <NTT3x42Ifma as $trait>::$method(res, a, b);
                };
                res.par_chunks_mut(chunk)
                    .zip(a.par_chunks(chunk))
                    .zip(b.par_chunks(chunk))
                    .for_each(|((res, a), b)| <NTT3x42Ifma as $trait>::$method(res, a, b));
            }
        }
    };
}

macro_rules! parallel_assign {
    ($trait:ident, $method:ident) => {
        impl $trait for NTT3x42IfmaRayon {
            fn $method(res: &mut [i64], a: &[i64]) {
                let Some(chunk) = parallel_chunk_len::<Self>(res.len()) else {
                    return <NTT3x42Ifma as $trait>::$method(res, a);
                };
                res.par_chunks_mut(chunk)
                    .zip(a.par_chunks(chunk))
                    .for_each(|(res, a)| <NTT3x42Ifma as $trait>::$method(res, a));
            }
        }
    };
}

macro_rules! parallel_unary {
    ($trait:ident, $method:ident) => {
        impl $trait for NTT3x42IfmaRayon {
            fn $method(res: &mut [i64]) {
                let Some(chunk) = parallel_chunk_len::<Self>(res.len()) else {
                    return <NTT3x42Ifma as $trait>::$method(res);
                };
                res.par_chunks_mut(chunk)
                    .for_each(|res| <NTT3x42Ifma as $trait>::$method(res));
            }
        }
    };
}

macro_rules! parallel_shift {
    ($trait:ident, $method:ident) => {
        impl $trait for NTT3x42IfmaRayon {
            fn $method(k: i64, res: &mut [i64], a: &[i64]) {
                let Some(chunk) = parallel_chunk_len::<Self>(res.len()) else {
                    return <NTT3x42Ifma as $trait>::$method(k, res, a);
                };
                res.par_chunks_mut(chunk)
                    .zip(a.par_chunks(chunk))
                    .for_each(|(res, a)| <NTT3x42Ifma as $trait>::$method(k, res, a));
            }
        }
    };
}

parallel_binary!(ZnxAdd, znx_add);
parallel_assign!(ZnxAddAssign, znx_add_assign);
parallel_binary!(ZnxSub, znx_sub);
parallel_assign!(ZnxSubAssign, znx_sub_assign);
parallel_assign!(ZnxSubNegateAssign, znx_sub_negate_assign);
parallel_shift!(ZnxMulAddPowerOfTwo, znx_muladd_power_of_two);
parallel_shift!(ZnxMulPowerOfTwo, znx_mul_power_of_two);

impl ZnxMulPowerOfTwoAssign for NTT3x42IfmaRayon {
    fn znx_mul_power_of_two_assign(k: i64, res: &mut [i64]) {
        let Some(chunk) = parallel_chunk_len::<Self>(res.len()) else {
            return <NTT3x42Ifma as ZnxMulPowerOfTwoAssign>::znx_mul_power_of_two_assign(k, res);
        };
        res.par_chunks_mut(chunk)
            .for_each(|res| <NTT3x42Ifma as ZnxMulPowerOfTwoAssign>::znx_mul_power_of_two_assign(k, res));
    }
}
impl<Rg: Ring> ZnxAutomorphism<Rg> for NTT3x42IfmaRayon
where
    NTT3x42Ifma: ZnxAutomorphism<Rg>,
{
    #[inline(always)]
    fn znx_automorphism(p: i64, res: &mut [i64], a: &[i64]) {
        <NTT3x42Ifma as ZnxAutomorphism<Rg>>::znx_automorphism(p, res, a)
    }

    #[inline(always)]
    fn znx_automorphism_i128(p: i64, res: &mut [i128], a: &[i128]) {
        <NTT3x42Ifma as ZnxAutomorphism<Rg>>::znx_automorphism_i128(p, res, a)
    }
}
impl ZnxAutomorphismRotate<Standard> for NTT3x42IfmaRayon {
    #[inline(always)]
    fn znx_automorphism_rotate(p: i64, k: i64, res: &mut [i64], a: &[i64]) {
        <NTT3x42Ifma as ZnxAutomorphismRotate<Standard>>::znx_automorphism_rotate(p, k, res, a)
    }
}
parallel_assign!(ZnxCopy, znx_copy);
parallel_assign!(ZnxNegate, znx_negate);
parallel_unary!(ZnxNegateAssign, znx_negate_assign);
forward_znx!(ZnxRotate, znx_rotate(p: i64, res: &mut [i64], src: &[i64]));
parallel_unary!(ZnxZero, znx_zero);
forward_znx!(ZnxSwitchRing, znx_switch_ring(res: &mut [i64], a: &[i64]));

impl ZnxNormalize for NTT3x42IfmaRayon {
    unsafe fn znx_normalize(
        res: LimbsMut<i64>,
        res_base2k: usize,
        res_k: usize,
        offset: i64,
        a: Limbs<i64>,
        a_base2k: usize,
        len: usize,
    ) {
        unsafe { <NTT3x42Ifma as ZnxNormalize>::znx_normalize(res, res_base2k, res_k, offset, a, a_base2k, len) }
    }

    unsafe fn znx_normalize_big(
        res: LimbsMut<i64>,
        res_base2k: usize,
        res_k: usize,
        offset: i64,
        a: Limbs<i128>,
        a_base2k: usize,
        len: usize,
    ) {
        unsafe { <NTT3x42Ifma as ZnxNormalize>::znx_normalize_big(res, res_base2k, res_k, offset, a, a_base2k, len) }
    }
}

unsafe impl HalModuleImpl for NTT3x42IfmaRayon {
    fn new(n: u64) -> Module<NTT3x42IfmaRayon> {
        let module = ManuallyDrop::new(super::module::module_new(n));
        unsafe { Module::from_raw_parts(module.as_mut_ptr(), n) }
    }
}

poulpy_cpu_portable::impl_sampling_host!(NTT3x42IfmaRayon, ntt4x30);

unsafe impl poulpy_hal::oep::HalVecZnxMonomialImpl for NTT3x42IfmaRayon {
    poulpy_cpu_portable::hal_impl_vec_znx_monomial!();
}

unsafe impl poulpy_hal::oep::HalVecZnxCIImpl for NTT3x42IfmaRayon {
    poulpy_cpu_portable::hal_impl_vec_znx_ci!();
}

unsafe impl poulpy_hal::oep::HalScalarZnxCIImpl for NTT3x42IfmaRayon {}

unsafe impl<Rg: Ring> poulpy_hal::oep::HalScalarZnxImpl<Rg> for NTT3x42IfmaRayon
where
    Self: HalVecZnxImpl<Rg>,
{
    poulpy_cpu_portable::hal_impl_scalar_znx!(Rg);
}

unsafe impl<Rg: Ring> poulpy_hal::oep::HalMatZnxImpl<Rg> for NTT3x42IfmaRayon where Self: HalVecZnxImpl<Rg> {}

unsafe impl<Rg: Ring> HalVecZnxImpl<Rg> for NTT3x42IfmaRayon
where
    NTT3x42Ifma: Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTable<Primes42, Rg>>
        + Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTableInv<Primes42, Rg>>
        + ZnxAutomorphism<Rg>,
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
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            poulpy_cpu_rayon::normalize::vec_znx_gadget_decompose_par::<Self, Self, Rg>(res, res_col, a, a_col, base2k, k_digit);
        });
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
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            poulpy_cpu_rayon::normalize::vec_znx_normalize_par::<NTT3x42Ifma, Self, Rg>(
                res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col,
            );
        });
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
        poulpy_hal::oep::for_each_column(cols, [(a_col, 1, a.cols())], |[a_col]| {
            poulpy_cpu_rayon::normalize::vec_znx_normalize_assign_par::<NTT3x42Ifma, Self, Rg>(base2k, k, a_offset, a, a_col);
        });
    }
}

macro_rules! forward_i128_big {
    ($method:ident($($arg:ident: $ty:ty),* $(,)?)) => {
        #[inline(always)]
        fn $method($($arg: $ty),*) {
            <NTT3x42Ifma as I128BigOps>::$method($($arg),*)
        }
    };
}

impl I128BigOps for NTT3x42IfmaRayon {
    forward_i128_big!(i128_hadamard_product_i64(res: &mut [i128], a: &[i64], b: &[i64]));
    forward_i128_big!(i128_add(res: &mut [i128], a: &[i128], b: &[i128]));
    forward_i128_big!(i128_add_assign(res: &mut [i128], a: &[i128]));
    forward_i128_big!(i128_add_small(res: &mut [i128], a: &[i128], b: &[i64]));
    forward_i128_big!(i128_add_small_assign(res: &mut [i128], a: &[i64]));
    forward_i128_big!(i128_sub(res: &mut [i128], a: &[i128], b: &[i128]));
    forward_i128_big!(i128_sub_assign(res: &mut [i128], a: &[i128]));
    forward_i128_big!(i128_sub_negate_assign(res: &mut [i128], a: &[i128]));
    forward_i128_big!(i128_sub_small_a(res: &mut [i128], a: &[i64], b: &[i128]));
    forward_i128_big!(i128_sub_small_b(res: &mut [i128], a: &[i128], b: &[i64]));
    forward_i128_big!(i128_sub_small_assign(res: &mut [i128], a: &[i64]));
    forward_i128_big!(i128_sub_small_negate_assign(res: &mut [i128], a: &[i64]));
    forward_i128_big!(i128_negate(res: &mut [i128], a: &[i128]));
    forward_i128_big!(i128_negate_assign(res: &mut [i128]));
    forward_i128_big!(i128_neg_from_small(res: &mut [i128], a: &[i64]));
    forward_i128_big!(i128_from_small(res: &mut [i128], a: &[i64]));
}

impl BigWordHadamardProduct for NTT3x42IfmaRayon {
    fn big_word_hadamard_product(res: &mut [i128], a: &[i64], b: &[i64]) {
        <Self as I128BigOps>::i128_hadamard_product_i64(res, a, b)
    }
}

unsafe impl<Rg: Ring> HalVecZnxBigImpl<Rg> for NTT3x42IfmaRayon
where
    NTT3x42Ifma: Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTable<Primes42, Rg>>
        + Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTableInv<Primes42, Rg>>
        + ZnxAutomorphism<Rg>,
{
    poulpy_cpu_portable::hal_impl_vec_znx_big_without_normalize!(NTT4x30VecZnxBigDefault, Rg);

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
        witnesses: &mut [RoundingWitness<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::vec_znx_big_normalize_each(
            module,
            cols,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            a,
            a_base2k,
            a_col,
            witnesses,
            scratch,
            |res, res_col, a_col, witness, scratch| {
                // One shared check, with or without a witness, so that every backend refuses an invalid call alike before any write.
                poulpy_hal::oep::check_big_normalize::<Self, Rg>(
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
                    Some(poulpy_hal::layouts::RoundingWitness::Carry(carry)) => {
                        return poulpy_cpu_rayon::normalize::vec_znx_big_normalize_carry_par::<NTT3x42Ifma, Self, Rg>(
                            res,
                            res_base2k,
                            res_k,
                            res_offset,
                            res_col,
                            poulpy_hal::layouts::RoundingCarry {
                                quotient: carry.quotient,
                                remainder: carry.remainder,
                            },
                            &base_big_ref::<Rg>(a),
                            a_base2k,
                            a_col,
                        );
                    }
                    // The sum is the source.
                    Some(poulpy_hal::layouts::RoundingWitness::Sum(mut sum, sum_col)) => {
                        poulpy_hal::oep::vec_znx_big_sum_witness_derived::<Self, Rg>(module, &mut sum, sum_col, a, a_col)
                    }
                    None => {}
                }
                poulpy_cpu_rayon::normalize::vec_znx_big_normalize_par::<NTT3x42Ifma, Self, Rg>(
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &base_big_ref::<Rg>(a),
                    a_base2k,
                    a_col,
                );
            },
        );
    }
}

unsafe impl<Rg: Ring> HalVecZnxDftImpl<Rg> for NTT3x42IfmaRayon
where
    NTT3x42Ifma: Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTable<Primes42, Rg>>
        + Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTableInv<Primes42, Rg>>
        + ZnxAutomorphism<Rg>,
{
    fn vec_znx_idft_normalize_tmp_bytes(module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::IDFT) * 3 * module.n() * size_of::<u64>()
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
            <Self as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(
                module,
                res_size,
                quotient_size,
                remainder_size,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, Self, Rg>, std::ops::Range<usize>)>,
        witnesses: &mut [RoundingWitness<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::vec_znx_idft_normalize_each(
            module,
            cols,
            res,
            res_base2k,
            res_k,
            res_offset,
            res_col,
            a,
            a_col,
            a_base2k,
            addend,
            witnesses,
            scratch,
            |res, res_col, a, a_col, addend, witness, scratch| {
                check_idft_normalize::<Self, Rg>(
                    module,
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    a,
                    a_col,
                    a_base2k,
                    addend,
                    witness.as_ref(),
                    <Self as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes,
                    <Self as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_carry_tmp_bytes,
                    scratch,
                );
                let n = a.n();
                let workers = poulpy_cpu_rayon::workers_within(
                    a.size().min(<Self as poulpy_hal::execution::ScratchWorkers>::IDFT),
                    3 * n * size_of::<u64>(),
                    scratch.available(),
                );
                let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), workers * 3 * n);
                let mut a_base = base_dft_mut::<Rg>(a);
                let add_base =
                    addend.map(|(add, col)| (poulpy_hal::layouts::VecZnx::from_shape(&**add.data(), add.shape()), col));
                if let Some(witness) = witness {
                    super::vec_znx_dft::idft_add_assign_ifma::<_, NTT3x42IfmaRayonExecutor>(
                        base_module(module),
                        &mut a_base,
                        a_col,
                        add_base.as_ref().map(|(add, col)| (add, *col)),
                        tmp,
                    );
                    let big: VecZnxBigBackendRef<'_, Self, Rg> = VecZnxBig::from_shape(&**a.data(), a.shape());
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
                super::vec_znx_dft::idft_normalize_ifma::<_, NTT3x42IfmaRayonExecutor>(
                    base_module(module),
                    res,
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &mut a_base,
                    a_col,
                    a_base2k,
                    add_base.as_ref().map(|(add, col)| (add, *col)),
                    tmp,
                );
            },
        );
    }
    #[inline(always)]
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
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            poulpy_hal::layouts::assert_dense(a, "vec_znx_dft_apply");
            assert!(step >= 1, "vec_znx_dft_apply: step must be >= 1");
            poulpy_hal::layouts::check_degree::<NTT3x42Ifma>(module.n(), res.n());
            assert!(a.n() == res.n(), "vec_znx_dft_apply: a.n() != res.n()");
            assert!(res_col < res.cols(), "result column out of range");
            assert!(a_col < a.cols(), "operand column out of range");
            if parallel_limb_tasks(res.size()) {
                let n = res.n();
                let cols = res.cols();
                let res_size = res.size();
                let a_size = a.size();
                let min_steps = res_size.min(a_size.div_ceil(step));
                let limb_group_words = 2 * n * cols;
                let res = cast_slice_mut::<_, u64>(res.data_mut());
                res.par_chunks_mut(limb_group_words).enumerate().for_each_init(
                    || vec![0u64; 3 * n],
                    |scratch, (j, group)| {
                        let dst = &mut group[2 * n * res_col..][..2 * n];
                        let limb = offset + j * step;
                        let src = (j < min_steps && limb < a_size).then(|| a.at(a_col, limb));
                        super::vec_znx_dft::vec_znx_dft_apply_limb(base_module(module), n, dst, src, scratch);
                    },
                );
                return;
            }
            let mut res = base_dft_mut::<Rg>(res);
            <NTT3x42Ifma as HalVecZnxDftImpl<Rg>>::vec_znx_dft_apply(
                base_module(module),
                1,
                step,
                offset,
                &mut res,
                res_col,
                a,
                a_col,
            )
        });
    }

    fn vec_znx_idft_apply_tmp_bytes(module: &Module<Self>) -> usize {
        <NTT3x42Ifma as HalVecZnxDftImpl<Rg>>::vec_znx_idft_apply_tmp_bytes(base_module(module)).max(
            poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::IDFT) * 3 * module.n() * size_of::<u64>(),
        )
    }

    #[inline(always)]
    fn vec_znx_idft_apply(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            poulpy_hal::layouts::check_degree::<NTT3x42Ifma>(module.n(), res.n());
            assert_eq!(a.n(), res.n(), "vec_znx_idft_apply: a.n():{} != res.n():{}", a.n(), res.n());
            assert!(res_col < res.cols(), "result column out of range");
            assert!(a_col < a.cols(), "operand column out of range");
            if parallel_limb_tasks(res.size()) {
                let n = res.n();
                let res_cols = res.cols();
                let min_size = res.size().min(a.size());
                let a_cols = a.cols();
                let src = cast_slice::<_, u64>(a.data());
                let size = res.size();
                let per_worker = 3 * n;
                let workers = poulpy_cpu_rayon::workers_within(
                    size.min(<Self as poulpy_hal::execution::ScratchWorkers>::IDFT),
                    per_worker * size_of::<u64>(),
                    scratch.available(),
                );
                let (worker_tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), workers * per_worker);
                let res_ptr = SendPtr::new(res.raw_mut().as_mut_ptr());
                RayonTaskExecutor::for_each_chunked(size, worker_tmp, per_worker, |scratch, j| {
                    let dst = unsafe { std::slice::from_raw_parts_mut(res_ptr.get().add(n * (j * res_cols + res_col)), n) };
                    let src = (j < min_size).then(|| &src[2 * n * (j * a_cols + a_col)..][..2 * n]);
                    super::vec_znx_dft::vec_znx_idft_apply_limb(base_module(module), n, dst, src, scratch);
                });
                return;
            }
            let mut res = base_big_mut::<Rg>(res);
            let a = base_dft_ref::<Rg>(a);
            let mut scratch = scratch.borrow().into_backend::<NTT3x42Ifma>();
            <NTT3x42Ifma as HalVecZnxDftImpl<Rg>>::vec_znx_idft_apply(
                base_module(module),
                1,
                &mut res,
                res_col,
                &a,
                a_col,
                &mut scratch,
            )
        });
    }

    fn vec_znx_dft_add(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
            |[res_col, a_col, b_col]| {
                let mut res = base_dft_mut::<Rg>(res);
                super::vec_znx_dft::vec_znx_dft_add::<_, NTT3x42IfmaRayonExecutor>(
                    &mut res,
                    res_col,
                    &base_dft_ref::<Rg>(a),
                    a_col,
                    &base_dft_ref::<Rg>(b),
                    b_col,
                )
            },
        );
    }

    fn vec_znx_dft_add_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let mut res = base_dft_mut::<Rg>(res);
            super::vec_znx_dft::vec_znx_dft_add_assign::<_, NTT3x42IfmaRayonExecutor>(
                &mut res,
                res_col,
                &base_dft_ref::<Rg>(a),
                a_col,
            )
        });
    }

    fn vec_znx_dft_sub(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
            |[res_col, a_col, b_col]| {
                let mut res = base_dft_mut::<Rg>(res);
                super::vec_znx_dft::vec_znx_dft_sub::<_, NTT3x42IfmaRayonExecutor>(
                    &mut res,
                    res_col,
                    &base_dft_ref::<Rg>(a),
                    a_col,
                    &base_dft_ref::<Rg>(b),
                    b_col,
                )
            },
        );
    }

    fn vec_znx_dft_sub_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let mut res = base_dft_mut::<Rg>(res);
            super::vec_znx_dft::vec_znx_dft_sub_assign::<_, NTT3x42IfmaRayonExecutor>(
                &mut res,
                res_col,
                &base_dft_ref::<Rg>(a),
                a_col,
            )
        });
    }

    fn vec_znx_dft_sub_negate_assign(
        _module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let mut res = base_dft_mut::<Rg>(res);
            super::vec_znx_dft::vec_znx_dft_sub_negate_assign::<_, NTT3x42IfmaRayonExecutor>(
                &mut res,
                res_col,
                &base_dft_ref::<Rg>(a),
                a_col,
            )
        });
    }

    fn vec_znx_dft_copy(
        _module: &Module<Self>,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let mut res = base_dft_mut::<Rg>(res);
            super::vec_znx_dft::vec_znx_dft_copy::<_, NTT3x42IfmaRayonExecutor>(
                step,
                offset,
                &mut res,
                res_col,
                &base_dft_ref::<Rg>(a),
                a_col,
            )
        });
    }

    fn vec_znx_dft_zero(_module: &Module<Self>, cols: usize, res: &mut VecZnxDftBackendMut<'_, Self, Rg>, res_col: usize) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols())], |[res_col]| {
            let mut res = base_dft_mut::<Rg>(res);
            super::vec_znx_dft::vec_znx_dft_zero::<_, NTT3x42IfmaRayonExecutor>(&mut res, res_col)
        });
    }

    type AutomorphismPlan = <NTT3x42Ifma as HalVecZnxDftImpl<Rg>>::AutomorphismPlan;

    fn vec_znx_dft_automorphism_plan(module: &Module<Self>, n: usize, p: i64) -> Self::AutomorphismPlan {
        <NTT3x42Ifma as HalVecZnxDftImpl<Rg>>::vec_znx_dft_automorphism_plan(base_module(module), n, p)
    }

    fn vec_znx_dft_automorphism_with_plan(
        _module: &Module<Self>,
        cols: usize,
        plan: &Self::AutomorphismPlan,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let mut res = base_dft_mut::<Rg>(res);
            super::vec_znx_dft::vec_znx_dft_automorphism::<_, NTT3x42IfmaRayonExecutor>(
                plan,
                &mut res,
                res_col,
                &base_dft_ref::<Rg>(a),
                a_col,
            )
        });
    }

    fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes(_module: &Module<Self>, _res_size: usize, _a_size: usize) -> usize {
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
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let mut res = base_dft_mut::<Rg>(res);
            super::vec_znx_dft::vec_znx_dft_automorphism_add::<_, NTT3x42IfmaRayonExecutor>(
                plan,
                &mut res,
                res_col,
                &base_dft_ref::<Rg>(a),
                a_col,
            );
        });
    }
}

unsafe impl<Rg: Ring> HalSvpImpl<Rg> for NTT3x42IfmaRayon
where
    NTT3x42Ifma: Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTable<Primes42, Rg>>
        + Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTableInv<Primes42, Rg>>
        + ZnxAutomorphism<Rg>,
{
    fn svp_ppol_prepare(
        module: &Module<Self>,
        cols: usize,
        res: &mut SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <NTT3x42Ifma as HalSvpImpl<Rg>>::svp_ppol_prepare(
            base_module(module),
            cols,
            &mut base_svp_mut::<Rg>(res),
            res_col,
            a,
            a_col,
        )
    }

    fn svp_ppol_copy(
        module: &Module<Self>,
        cols: usize,
        res: &mut SvpPPolBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) {
        <NTT3x42Ifma as HalSvpImpl<Rg>>::svp_ppol_copy(
            base_module(module),
            cols,
            &mut base_svp_mut::<Rg>(res),
            res_col,
            &base_svp_ref::<Rg>(a),
            a_col,
        )
    }

    fn svp_apply_dft_tmp_bytes(module: &Module<Self>, _b_size: usize) -> usize {
        super::svp::svp_apply_dft_tmp_bytes(module.n())
    }

    #[allow(clippy::too_many_arguments)]
    fn svp_apply_dft(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, 1, a.cols()), (b_col, 1, b.cols())],
            |[res_col, a_col, b_col]| {
                let bytes = super::svp::svp_apply_dft_tmp_bytes(res.n());
                let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
                super::svp::svp_apply_dft::<_, NTT3x42IfmaRayonExecutor>(
                    base_module(module),
                    &mut base_dft_mut::<Rg>(res),
                    res_col,
                    &base_svp_ref::<Rg>(a),
                    a_col,
                    b,
                    b_col,
                    tmp,
                )
            },
        );
    }

    fn svp_apply_dft_to_dft(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        a_step: usize,
        b: &VecZnxDftBackendRef<'_, Self, Rg>,
        b_col: usize,
    ) {
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, a_step, a.cols()), (b_col, 1, b.cols())],
            |[res_col, a_col, b_col]| {
                super::svp::svp_apply_dft_to_dft::<_, NTT3x42IfmaRayonExecutor>(
                    base_module(module),
                    &mut base_dft_mut::<Rg>(res),
                    res_col,
                    &base_svp_ref::<Rg>(a),
                    a_col,
                    &base_dft_ref::<Rg>(b),
                    b_col,
                )
            },
        );
    }

    fn svp_apply_dft_to_dft_assign(
        module: &Module<Self>,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, Self, Rg>,
        a_col: usize,
        a_step: usize,
    ) {
        poulpy_hal::oep::for_each_column(
            cols,
            [(res_col, 1, res.cols()), (a_col, a_step, a.cols())],
            |[res_col, a_col]| {
                super::svp::svp_apply_dft_to_dft_assign::<_, NTT3x42IfmaRayonExecutor>(
                    base_module(module),
                    &mut base_dft_mut::<Rg>(res),
                    res_col,
                    &base_svp_ref::<Rg>(a),
                    a_col,
                )
            },
        );
    }
}

unsafe impl<Rg: Ring> HalVmpImpl<Rg> for NTT3x42IfmaRayon
where
    NTT3x42Ifma: Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTable<Primes42, Rg>>
        + Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTableInv<Primes42, Rg>>
        + ZnxAutomorphism<Rg>,
{
    fn vmp_pmat_prepare_tmp_bytes(module: &Module<Self>, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize {
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::PREPARE)
            * <NTT3x42Ifma as HalVmpImpl<Rg>>::vmp_pmat_prepare_tmp_bytes(base_module(module), rows, cols_in, cols_out, size)
    }

    fn vmp_pmat_prepare(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &MatZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let per_worker = super::vmp::vmp_pmat_prepare_tmp_bytes_ifma(res.n());
        let rows = a.cols_in() * a.rows();
        let workers = poulpy_cpu_rayon::workers_within(
            rows.min(<Self as poulpy_hal::execution::ScratchWorkers>::PREPARE),
            per_worker,
            scratch.available(),
        );
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), workers * per_worker / size_of::<u64>());
        super::vmp::vmp_pmat_prepare_ifma::<_, NTT3x42IfmaRayonExecutor>(
            base_module(module),
            &mut base_vmp_mut::<Rg>(res),
            a,
            tmp,
        );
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
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::VMP)
            * <NTT3x42Ifma as HalVmpImpl<Rg>>::vmp_apply_dft_to_dft_tmp_bytes(
                base_module(module),
                res_size,
                a_size,
                b_rows,
                b_cols_in,
                b_cols_out,
                b_size,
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
        let per_worker = super::vmp::vmp_apply_tmp_bytes_ifma(a.size(), b.rows(), b.cols_in());
        let bytes = poulpy_cpu_rayon::workers_within(
            <Self as poulpy_hal::execution::ScratchWorkers>::VMP,
            per_worker,
            scratch.available(),
        ) * per_worker;
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        if NTT3x42IfmaRayonExecutor::should_serialize_inner() {
            super::vmp::vmp_apply_dft_to_dft_ifma::<_, SerialTaskExecutor>(
                base_module(module),
                &mut base_dft_mut::<Rg>(res),
                &base_dft_ref::<Rg>(a),
                &base_vmp_ref::<Rg>(b),
                limb_offset,
                tmp,
            )
        } else {
            super::vmp::vmp_apply_dft_to_dft_ifma::<_, NTT3x42IfmaRayonExecutor>(
                base_module(module),
                &mut base_dft_mut::<Rg>(res),
                &base_dft_ref::<Rg>(a),
                &base_vmp_ref::<Rg>(b),
                limb_offset,
                tmp,
            )
        }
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
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::VMP)
            * <NTT3x42Ifma as HalVmpImpl<Rg>>::vmp_apply_dft_to_dft_add_tmp_bytes(
                base_module(module),
                res_size,
                a_size,
                b_rows,
                b_cols_in,
                b_cols_out,
                b_size,
            )
    }

    fn vmp_apply_dft_to_dft_add(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        b: &VmpPMatBackendRef<'_, Self, Rg>,
        limb_offset: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let per_worker = super::vmp::vmp_apply_tmp_bytes_ifma(a.size(), b.rows(), b.cols_in());
        let bytes = poulpy_cpu_rayon::workers_within(
            <Self as poulpy_hal::execution::ScratchWorkers>::VMP,
            per_worker,
            scratch.available(),
        ) * per_worker;
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        if NTT3x42IfmaRayonExecutor::should_serialize_inner() {
            super::vmp::vmp_apply_dft_to_dft_add_ifma::<_, SerialTaskExecutor>(
                base_module(module),
                &mut base_dft_mut::<Rg>(res),
                &base_dft_ref::<Rg>(a),
                &base_vmp_ref::<Rg>(b),
                limb_offset,
                tmp,
            )
        } else {
            super::vmp::vmp_apply_dft_to_dft_add_ifma::<_, NTT3x42IfmaRayonExecutor>(
                base_module(module),
                &mut base_dft_mut::<Rg>(res),
                &base_dft_ref::<Rg>(a),
                &base_vmp_ref::<Rg>(b),
                limb_offset,
                tmp,
            )
        }
    }

    fn vmp_extract_selected_rows(
        module: &Module<Self>,
        res: &mut VmpPMatBackendMut<'_, Self, Rg>,
        a: &VmpPMatBackendRef<'_, Self, Rg>,
        first_row: usize,
        row_step: usize,
    ) {
        <NTT3x42Ifma as HalVmpImpl<Rg>>::vmp_extract_selected_rows(
            base_module(module),
            &mut base_vmp_mut::<Rg>(res),
            &base_vmp_ref::<Rg>(a),
            first_row,
            row_step,
        )
    }

    fn vmp_zero(module: &Module<Self>, res: &mut VmpPMatBackendMut<'_, Self, Rg>) {
        <NTT3x42Ifma as HalVmpImpl<Rg>>::vmp_zero(base_module(module), &mut base_vmp_mut::<Rg>(res))
    }
}

unsafe impl<Rg: Ring> poulpy_core::oep::GGLWEProductDigitsStridedImpl<Rg> for NTT3x42IfmaRayon
where
    NTT3x42Ifma: Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTable<Primes42, Rg>>
        + Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTableInv<Primes42, Rg>>
        + ZnxAutomorphism<Rg>,
{
    fn gglwe_product_digits_strided_tmp_bytes(
        _module: &Module<Self>,
        _res_size: usize,
        a_cols: usize,
        a_size: usize,
        dsize: usize,
        pmat_rows: usize,
        pmat_cols_in: usize,
        _pmat_cols_out: usize,
        _pmat_size: usize,
    ) -> usize {
        super::vmp::vmp_apply_digits_strided_tmp_bytes_ifma(
            a_cols,
            a_size,
            dsize,
            pmat_rows,
            pmat_cols_in,
            poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::VMP),
        )
    }

    fn gglwe_product_digits_strided(
        module: &Module<Self>,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &VecZnxDftBackendRef<'_, Self, Rg>,
        dsize: usize,
        product_limbs: usize,
        pmat: &VmpPMatBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let metadata_bytes = 4 * dsize * size_of::<u64>();
        let per_worker =
            super::vmp::vmp_apply_digits_strided_tmp_bytes_ifma(a.cols(), a.size(), dsize, pmat.rows(), pmat.cols_in(), 1)
                - metadata_bytes;
        let workers = poulpy_cpu_rayon::workers_within(
            <Self as poulpy_hal::execution::ScratchWorkers>::VMP,
            per_worker,
            scratch.available().saturating_sub(metadata_bytes),
        );
        let bytes = metadata_bytes + workers * per_worker;
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        super::vmp::vmp_apply_dft_to_dft_digits_strided_ifma::<_, NTT3x42IfmaRayonExecutor>(
            base_module(module),
            &mut base_dft_mut::<Rg>(res),
            &base_dft_ref::<Rg>(a),
            dsize,
            product_limbs,
            &base_vmp_ref::<Rg>(pmat),
            tmp,
        );
    }

    ::poulpy_core::impl_gglwe_product_digits_strided_reference!(Rg);
}

unsafe impl<Rg: Ring> HalCnvImpl<Rg> for NTT3x42IfmaRayon
where
    NTT3x42Ifma: Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTable<Primes42, Rg>>
        + Ntt3x42IfmaDFTExecute<Ntt3x42IfmaTableInv<Primes42, Rg>>
        + ZnxAutomorphism<Rg>,
{
    fn cnv_pvec_left_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::PREPARE)
            * <NTT3x42Ifma as HalCnvImpl<Rg>>::cnv_pvec_left_prepare_tmp_bytes(base_module(module), res_size, a_size)
    }

    fn cnv_pvec_left_prepare(
        module: &Module<Self>,
        res: &mut CnvPVecLBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let per_worker = super::convolution::cnv_pvec_left_prepare_tmp_bytes(res.n());
        let bytes = poulpy_cpu_rayon::workers_within(
            res.size().min(<Self as poulpy_hal::execution::ScratchWorkers>::PREPARE),
            per_worker,
            scratch.available(),
        ) * per_worker;
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u8>(scratch.borrow(), bytes);
        super::convolution::cnv_pvec_left_prepare::<_, NTT3x42IfmaRayonExecutor>(
            base_module(module),
            &mut base_cnv_l_mut::<Rg>(res),
            a,
            tmp,
        )
    }

    fn cnv_pvec_right_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::PREPARE)
            * <NTT3x42Ifma as HalCnvImpl<Rg>>::cnv_pvec_right_prepare_tmp_bytes(base_module(module), res_size, a_size)
    }

    fn cnv_pvec_right_prepare(
        module: &Module<Self>,
        res: &mut CnvPVecRBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let per_worker = super::convolution::cnv_pvec_right_prepare_tmp_bytes(res.n());
        let bytes = poulpy_cpu_rayon::workers_within(
            res.size().min(<Self as poulpy_hal::execution::ScratchWorkers>::PREPARE),
            per_worker,
            scratch.available(),
        ) * per_worker;
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u64>(scratch.borrow(), bytes / size_of::<u64>());
        super::convolution::cnv_pvec_right_prepare::<_, NTT3x42IfmaRayonExecutor>(
            base_module(module),
            &mut base_cnv_r_mut::<Rg>(res),
            a,
            tmp,
        )
    }

    fn cnv_apply_dft_tmp_bytes(module: &Module<Self>, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::APPLY)
            * <NTT3x42Ifma as HalCnvImpl<Rg>>::cnv_apply_dft_tmp_bytes(base_module(module), cnv_offset, res_size, a_size, b_size)
    }

    fn cnv_by_const_apply_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        <NTT3x42Ifma as HalCnvImpl<Rg>>::cnv_by_const_apply_tmp_bytes(base_module(module), cnv_offset, res_size, a_size, b_size)
    }

    fn cnv_by_const_apply(
        _module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let bytes = super::convolution::cnv_by_const_apply_tmp_bytes(res.size(), a.size(), b.size());
            let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u8>(scratch.borrow(), bytes);
            if NTT3x42IfmaRayonExecutor::should_serialize_inner() {
                poulpy_cpu_portable::kernels::ntt4x30::convolution::ntt4x30_cnv_by_const_apply_portable::<
                    NTT3x42Ifma,
                    SerialTaskExecutor,
                    Rg,
                >(cnv_offset, &mut base_big_mut::<Rg>(res), res_col, a, a_col, b, b_col, tmp)
            } else {
                poulpy_cpu_portable::kernels::ntt4x30::convolution::ntt4x30_cnv_by_const_apply_portable::<
                    NTT3x42Ifma,
                    NTT3x42IfmaRayonExecutor,
                    Rg,
                >(cnv_offset, &mut base_big_mut::<Rg>(res), res_col, a, a_col, b, b_col, tmp)
            }
        });
    }

    fn cnv_by_const_apply_add_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        Self::cnv_by_const_apply_tmp_bytes(module, cnv_offset, res_size, a_size, b_size)
    }

    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply_add(
        _module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, Self, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_column(cols, [(res_col, 1, res.cols()), (a_col, 1, a.cols())], |[res_col, a_col]| {
            let bytes = super::convolution::cnv_by_const_apply_tmp_bytes(res.size(), a.size(), b.size());
            let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u8>(scratch.borrow(), bytes);
            if NTT3x42IfmaRayonExecutor::should_serialize_inner() {
                poulpy_cpu_portable::kernels::ntt4x30::convolution::ntt4x30_cnv_by_const_apply_add_portable::<
                    NTT3x42Ifma,
                    SerialTaskExecutor,
                    Rg,
                >(cnv_offset, &mut base_big_mut::<Rg>(res), res_col, a, a_col, b, b_col, tmp)
            } else {
                poulpy_cpu_portable::kernels::ntt4x30::convolution::ntt4x30_cnv_by_const_apply_add_portable::<
                    NTT3x42Ifma,
                    NTT3x42IfmaRayonExecutor,
                    Rg,
                >(cnv_offset, &mut base_big_mut::<Rg>(res), res_col, a, a_col, b, b_col, tmp)
            }
        });
    }

    fn cnv_apply_dft(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_cnv_column(
            cols,
            (res_col, res.cols()),
            (a_col, a.cols()),
            (b_col, b_step, b.cols()),
            |[res_col, a_col, b_col]| {
                let per_worker = super::convolution::cnv_apply_dft_ifma_tmp_bytes(res.size(), a.size(), b.size());
                let bytes = poulpy_cpu_rayon::workers_within(
                    <Self as poulpy_hal::execution::ScratchWorkers>::APPLY,
                    per_worker,
                    scratch.available(),
                ) * per_worker;
                let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u8>(scratch.borrow(), bytes);
                unsafe {
                    super::convolution::cnv_apply_dft_ifma::<_, NTT3x42IfmaRayonExecutor>(
                        base_module(module),
                        &mut base_dft_mut::<Rg>(res),
                        cnv_offset,
                        res_col,
                        &base_cnv_l_ref::<Rg>(a),
                        a_col,
                        &base_cnv_r_ref::<Rg>(b),
                        b_col,
                        b_galois,
                        tmp,
                    );
                }
            },
        );
    }

    fn cnv_apply_dft_add_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        Self::cnv_apply_dft_tmp_bytes(module, cnv_offset, res_size, a_size, b_size)
    }

    fn cnv_apply_dft_add(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, Self, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::for_each_cnv_column(
            cols,
            (res_col, res.cols()),
            (a_col, a.cols()),
            (b_col, b_step, b.cols()),
            |[res_col, a_col, b_col]| {
                let per_worker = super::convolution::cnv_apply_dft_ifma_tmp_bytes(res.size(), a.size(), b.size());
                let bytes = poulpy_cpu_rayon::workers_within(
                    <Self as poulpy_hal::execution::ScratchWorkers>::APPLY,
                    per_worker,
                    scratch.available(),
                ) * per_worker;
                let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u8>(scratch.borrow(), bytes);
                unsafe {
                    super::convolution::cnv_apply_dft_add_ifma::<_, NTT3x42IfmaRayonExecutor>(
                        base_module(module),
                        &mut base_dft_mut::<Rg>(res),
                        cnv_offset,
                        res_col,
                        &base_cnv_l_ref::<Rg>(a),
                        a_col,
                        &base_cnv_r_ref::<Rg>(b),
                        b_col,
                        b_galois,
                        tmp,
                    );
                }
            },
        );
    }

    fn cnv_apply_dft_sum_tmp_bytes(
        _module: &Module<Self>,
        _cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::APPLY)
            * super::convolution::cnv_apply_dft_sum_ifma_tmp_bytes(res_size, a_size, b_size)
    }

    fn cnv_apply_dft_sum(
        module: &Module<Self>,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        terms: &mut [CnvDftAccTerm<'_, Self, Rg>],
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        poulpy_hal::oep::cnv_apply_dft_sum_each(cols, res, res_col, terms, scratch, |res, res_col, terms, scratch| {
            let base_terms: Vec<_> = terms
                .iter()
                .map(|term| CnvDftAccTerm {
                    a: base_cnv_l_ref::<Rg>(&term.a),
                    a_col: term.a_col,
                    b: base_cnv_r_ref::<Rg>(&term.b),
                    b_col: term.b_col,
                    b_galois: term.b_galois,
                })
                .collect();
            let a_size = base_terms.iter().map(|term| term.a.size()).max().unwrap_or(0);
            let b_size = base_terms.iter().map(|term| term.b.size()).max().unwrap_or(0);
            let per_worker = super::convolution::cnv_apply_dft_sum_ifma_tmp_bytes(res.size(), a_size, b_size);
            let bytes = poulpy_cpu_rayon::workers_within(
                <Self as poulpy_hal::execution::ScratchWorkers>::APPLY,
                per_worker,
                scratch.available(),
            ) * per_worker;
            let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u8>(scratch.borrow(), bytes);
            unsafe {
                super::convolution::cnv_apply_dft_sum_ifma::<_, NTT3x42IfmaRayonExecutor>(
                    base_module(module),
                    &mut base_dft_mut::<Rg>(res),
                    cnv_offset,
                    res_col,
                    &base_terms,
                    tmp,
                );
            }
        });
    }

    fn cnv_pairwise_apply_dft_tmp_bytes(
        module: &Module<Self>,
        cnv_offset: usize,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize {
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::APPLY)
            * <NTT3x42Ifma as HalCnvImpl<Rg>>::cnv_pairwise_apply_dft_tmp_bytes(
                base_module(module),
                cnv_offset,
                res_size,
                a_size,
                b_size,
            )
    }

    fn cnv_pairwise_apply_dft(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, Self, Rg>,
        b: &CnvPVecRBackendRef<'_, Self, Rg>,
        i: usize,
        j: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let per_worker = super::convolution::cnv_pairwise_apply_dft_ifma_tmp_bytes(res.size(), a.size(), b.size());
        let bytes = poulpy_cpu_rayon::workers_within(
            <Self as poulpy_hal::execution::ScratchWorkers>::APPLY,
            per_worker,
            scratch.available(),
        ) * per_worker;
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u8>(scratch.borrow(), bytes);
        unsafe {
            super::convolution::cnv_pairwise_apply_dft_ifma::<_, NTT3x42IfmaRayonExecutor>(
                base_module(module),
                &mut base_dft_mut::<Rg>(res),
                cnv_offset,
                res_col,
                &base_cnv_l_ref::<Rg>(a),
                &base_cnv_r_ref::<Rg>(b),
                i,
                j,
                tmp,
            );
        }
    }

    fn cnv_pvec_self_prepare_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize) -> usize {
        poulpy_cpu_rayon::workers(<Self as poulpy_hal::execution::ScratchWorkers>::PREPARE)
            * <NTT3x42Ifma as HalCnvImpl<Rg>>::cnv_pvec_self_prepare_tmp_bytes(base_module(module), res_size, a_size)
    }

    fn cnv_pvec_self_prepare(
        module: &Module<Self>,
        left: &mut CnvPVecLBackendMut<'_, Self, Rg>,
        right: &mut CnvPVecRBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        let per_worker = super::convolution::cnv_pvec_self_prepare_tmp_bytes(left.n());
        let bytes = poulpy_cpu_rayon::workers_within(
            left.size().min(<Self as poulpy_hal::execution::ScratchWorkers>::PREPARE),
            per_worker,
            scratch.available(),
        ) * per_worker;
        let (tmp, _) = crate::hal_impl::take_host_typed::<Self, u8>(scratch.borrow(), bytes);
        super::convolution::cnv_pvec_self_prepare::<_, NTT3x42IfmaRayonExecutor>(
            base_module(module),
            &mut base_cnv_l_mut::<Rg>(left),
            &mut base_cnv_r_mut::<Rg>(right),
            a,
            tmp,
        )
    }
}

impl poulpy_hal::execution::ScratchWorkers for NTT3x42IfmaRayon {
    const PREPARE: usize = 4;
    const APPLY: usize = 8;
    const VMP: usize = 8;
    const IDFT: usize = 8;
}

impl poulpy_cpu_rayon::RayonTuning for NTT3x42IfmaRayon {
    const COEFF_MIN_LEN: usize = 1 << 15;
    const COEFF_MIN_TASK: usize = 1 << 13;
    const NORMALIZE_MIN_TASK: usize = 1 << 12;
}

#[cfg(test)]
mod tests {
    use poulpy_cpu_portable::kernels::znx::{ZnxAdd, ZnxMulPowerOfTwo};

    use super::NTT3x42IfmaRayon;

    poulpy_cpu_rayon::rayon_carry_test_suite!(super::NTT3x42Ifma, NTT3x42IfmaRayon);

    #[test]
    fn parallel_coefficient_ops_match_wrapping_arithmetic() {
        let len = (1 << 15) + 17;
        let a: Vec<i64> = (0..len).map(|i| i as i64 * 17 - 31).collect();
        let b: Vec<i64> = (0..len).map(|i| i as i64 * -7 + 19).collect();
        let mut actual = vec![0; len];
        <NTT3x42IfmaRayon as ZnxAdd>::znx_add(&mut actual, &a, &b);
        let expected: Vec<_> = a.iter().zip(&b).map(|(&a, &b)| a.wrapping_add(b)).collect();
        assert_eq!(actual, expected);

        <NTT3x42IfmaRayon as ZnxMulPowerOfTwo>::znx_mul_power_of_two(11, &mut actual, &a);
        let expected: Vec<_> = a.iter().map(|&a| a.wrapping_mul(1 << 11)).collect();
        assert_eq!(actual, expected);
    }
}
