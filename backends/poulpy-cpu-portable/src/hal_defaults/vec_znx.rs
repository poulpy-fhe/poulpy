//! Backend extension points for coefficient-domain [`VecZnx`](poulpy_hal::layouts::VecZnx) operations.

use poulpy_hal::layouts::Ring;
use std::mem::size_of;

use crate::kernels::vec_znx::{
    vec_znx_add_assign_portable, vec_znx_add_portable, vec_znx_automorphism_assign_portable,
    vec_znx_automorphism_assign_tmp_bytes_portable, vec_znx_automorphism_portable, vec_znx_copy_portable,
    vec_znx_fill_uniform_words_portable, vec_znx_gadget_decompose_portable, vec_znx_lsh_assign_portable,
    vec_znx_mul_xp_minus_one_assign_portable, vec_znx_mul_xp_minus_one_assign_tmp_bytes_portable, vec_znx_negate_assign_portable,
    vec_znx_negate_portable, vec_znx_normalize_assign_portable, vec_znx_normalize_portable, vec_znx_normalize_tmp_bytes_portable,
    vec_znx_rotate_assign_portable, vec_znx_rotate_assign_tmp_bytes_portable, vec_znx_rotate_portable,
    vec_znx_sub_assign_portable, vec_znx_sub_negate_assign_portable, vec_znx_sub_portable, vec_znx_switch_ring_portable,
    vec_znx_zero_portable,
};
use crate::kernels::znx::{
    ZnxAdd, ZnxAddAssign, ZnxAutomorphism, ZnxCopy, ZnxNegate, ZnxNegateAssign, ZnxRotate, ZnxSub, ZnxSubAssign,
    ZnxSubNegateAssign, ZnxSwitchRing, ZnxZero,
};
use crate::kernels::{fft64::convolution::I64Ops, ntt4x30::I128BigOps, znx_normalize::ZnxNormalize};
use poulpy_hal::{
    api::HostBufMut,
    layouts::{Backend, HostDataMut, HostDataRef, Module, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef},
    prng::{PRNG, PRNGId},
    sampling::check_fill_uniform,
    source::Source,
};

use super::take_host_typed;

#[doc(hidden)]
pub trait BigWordHadamardProduct: Backend<ZnxWord = i64> {
    fn big_word_hadamard_product(res: &mut [Self::BigWord], a: &[i64], b: &[i64]);
}

impl BigWordHadamardProduct for crate::FFT64Portable {
    #[inline(always)]
    fn big_word_hadamard_product(res: &mut [i64], a: &[i64], b: &[i64]) {
        Self::i64_hadamard_product(res, a, b)
    }
}

impl BigWordHadamardProduct for crate::NTT4x30Portable {
    #[inline(always)]
    fn big_word_hadamard_product(res: &mut [i128], a: &[i64], b: &[i64]) {
        Self::i128_hadamard_product_i64(res, a, b)
    }
}

#[doc(hidden)]
pub trait HalVecZnxDefault<Rg: Ring = Standard>: Backend<ZnxWord = i64>
where
    Self::OwnedBuf: poulpy_hal::layouts::HostDataMut,
{
    fn vec_znx_zero_default(_module: &Module<Self>, res: &mut VecZnxBackendMut<'_, Self, Rg>, res_col: usize)
    where
        Self: ZnxZero,
        for<'x> Self::BufMut<'x>: HostDataMut,
    {
        vec_znx_zero_portable::<Self, Rg>(res, res_col);
    }

    fn vec_znx_normalize_tmp_bytes_default(module: &Module<Self>) -> usize {
        vec_znx_normalize_tmp_bytes_portable(module.n())
    }

    /// The portable kernel keeps its carries on the stack.
    fn vec_znx_gadget_decompose_tmp_bytes_default(_module: &Module<Self>) -> usize {
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_gadget_decompose_default(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) where
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_gadget_decompose_portable::<Self, Rg>(res, res_col, a, a_col, base2k, k_digit);
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_normalize_default(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_base2k: usize,
        a_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) where
        Self: ZnxNormalize,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: HostDataRef,
    {
        vec_znx_normalize_portable::<Self, Rg>(res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col);
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_znx_normalize_assign_default(
        _module: &Module<Self>,
        base2k: usize,
        k: usize,
        res_offset: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) where
        Self: ZnxNormalize,
        for<'x> Self::BufMut<'x>: HostDataMut,
    {
        vec_znx_normalize_assign_portable::<Self, Rg>(base2k, k, res_offset, res, res_col);
    }

    fn vec_znx_add_default<'a>(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'a, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'a, Self, Rg>,
        b_col: usize,
    ) where
        Self: ZnxAdd + ZnxCopy + ZnxZero,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: PartialEq + Eq + Sized + Default + AsRef<[u8]> + Sync,
    {
        vec_znx_add_portable::<Self, Rg>(res, res_col, a, a_col, b, b_col);
    }

    fn vec_znx_add_assign_default(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) where
        Self: ZnxAddAssign,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_add_assign_portable::<Self, Rg>(res, res_col, a, a_col);
    }

    fn vec_znx_sub_default<'a>(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'a, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'a, Self, Rg>,
        b_col: usize,
    ) where
        Self: ZnxSub + ZnxNegate + ZnxZero + ZnxCopy,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_sub_portable::<Self, Rg>(res, res_col, a, a_col, b, b_col);
    }

    fn vec_znx_sub_assign_default(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) where
        Self: ZnxSubAssign,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_sub_assign_portable::<Self, Rg>(res, res_col, a, a_col);
    }

    fn vec_znx_sub_negate_assign_default(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) where
        Self: ZnxSubNegateAssign + ZnxNegateAssign,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_sub_negate_assign_portable::<Self, Rg>(res, res_col, a, a_col);
    }

    fn vec_znx_negate_default(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) where
        Self: ZnxNegate + ZnxZero,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_negate_portable::<Self, Rg>(res, res_col, a, a_col);
    }

    fn vec_znx_negate_assign_default(_module: &Module<Self>, res: &mut VecZnxBackendMut<'_, Self, Rg>, res_col: usize)
    where
        Self: ZnxNegateAssign,
        for<'x> Self::BufMut<'x>: HostDataMut,
    {
        vec_znx_negate_assign_portable::<Self, Rg>(res, res_col);
    }

    /// CPU override of [`poulpy_hal::oep::vec_znx_lsh_assign_derived`]: the
    /// fused in-place kernel, bit-exact with the default.
    fn vec_znx_lsh_assign_default(
        _module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        _scratch: &mut ScratchArena<'_, Self>,
    ) where
        Self: ZnxNormalize,
        for<'x> Self::BufMut<'x>: HostDataMut,
    {
        vec_znx_lsh_assign_portable::<Self, Rg>(base2k, k, res, res_col);
    }

    fn vec_znx_automorphism_default(
        _module: &Module<Self>,
        p: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) where
        Self: ZnxAutomorphism<Rg> + ZnxZero,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_automorphism_portable::<Self, Rg>(p, res, res_col, a, a_col);
    }

    fn vec_znx_automorphism_assign_tmp_bytes_default(module: &Module<Self>) -> usize {
        vec_znx_automorphism_assign_tmp_bytes_portable(module.n())
    }

    fn vec_znx_automorphism_assign_default(
        _module: &Module<Self>,
        p: i64,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Self: ZnxAutomorphism<Rg> + ZnxCopy,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufMut<'x>: HostBufMut<'x>,
    {
        let (tmp, _) = take_host_typed::<Self, i64>(
            scratch.borrow(),
            vec_znx_automorphism_assign_tmp_bytes_portable(res.n()) / size_of::<i64>(),
        );
        vec_znx_automorphism_assign_portable::<Self, Rg>(p, res, res_col, tmp);
    }

    fn vec_znx_switch_ring_default(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) where
        Self: ZnxCopy + ZnxSwitchRing + ZnxZero,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_switch_ring_portable::<Self, Rg>(res, res_col, a, a_col);
    }

    fn vec_znx_copy_default(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        a_col: usize,
    ) where
        Self: ZnxCopy + ZnxZero,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_copy_portable::<Self, Rg>(res, res_col, a, a_col);
    }

    /// Refuses through [`check_fill_uniform`] before it draws its seed from `source`. The seed and the stream it opens
    /// are erased when the fill ends: a mask may be a secret share.
    fn vec_znx_fill_uniform_source_default(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        source: &mut Source,
    ) where
        for<'x> Self::BufMut<'x>: HostDataMut,
    {
        check_fill_uniform(1, base2k, k, res, res_col);
        match module.uniform_prng(source) {
            PRNGId::ChaCha8 => {
                let mut stream = crate::ChaCha8::stream(&source.new_private_seed(), 0);
                vec_znx_fill_uniform_words_portable(base2k, k, res, res_col, || stream.next_u64());
            }
            PRNGId::Poseidon2 => crate::dispatch_poseidon2!({
                let mut stream = crate::Poseidon2::stream(&source.new_private_seed(), 0);
                vec_znx_fill_uniform_words_portable(base2k, k, res, res_col, || stream.next_u64());
            }),
        }
    }
}

impl<BE: Backend<ZnxWord = i64>, Rg: Ring> HalVecZnxDefault<Rg> for BE where BE::OwnedBuf: poulpy_hal::layouts::HostDataMut {}

/// Standard-only `VecZnx` defaults, the monomial family's kernels.
#[doc(hidden)]
pub trait HalVecZnxMonomialDefault: Backend<ZnxWord = i64>
where
    Self::OwnedBuf: poulpy_hal::layouts::HostDataMut,
{
    fn vec_znx_rotate_default(
        _module: &Module<Self>,
        p: i64,
        res: &mut VecZnxBackendMut<'_, Self, Standard>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, Self, Standard>,
        a_col: usize,
    ) where
        Self: ZnxRotate + ZnxZero,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: poulpy_hal::layouts::HostDataRef,
    {
        vec_znx_rotate_portable::<Self>(p, res, res_col, a, a_col);
    }

    fn vec_znx_rotate_assign_tmp_bytes_default(module: &Module<Self>) -> usize {
        vec_znx_rotate_assign_tmp_bytes_portable(module.n())
    }

    fn vec_znx_rotate_assign_default(
        _module: &Module<Self>,
        p: i64,
        res: &mut VecZnxBackendMut<'_, Self, Standard>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Self: ZnxRotate + ZnxCopy,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufMut<'x>: HostBufMut<'x>,
    {
        let (tmp, _) = take_host_typed::<Self, i64>(
            scratch.borrow(),
            vec_znx_rotate_assign_tmp_bytes_portable(res.n()) / size_of::<i64>(),
        );
        vec_znx_rotate_assign_portable::<Self>(p, res, res_col, tmp);
    }

    fn vec_znx_mul_xp_minus_one_assign_tmp_bytes_default(module: &Module<Self>) -> usize {
        vec_znx_mul_xp_minus_one_assign_tmp_bytes_portable(module.n())
    }

    /// CPU override of [`poulpy_hal::oep::vec_znx_mul_xp_minus_one_assign_derived`]:
    /// a per-limb rotate through the one-limb temporary that
    /// [`Self::vec_znx_mul_xp_minus_one_assign_tmp_bytes_default`] reports,
    /// bit-exact with the default.
    fn vec_znx_mul_xp_minus_one_assign_default(
        _module: &Module<Self>,
        p: i64,
        res: &mut VecZnxBackendMut<'_, Self, Standard>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Self: ZnxRotate + ZnxNegate + ZnxSubNegateAssign,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufMut<'x>: HostBufMut<'x>,
    {
        let (tmp, _) = take_host_typed::<Self, i64>(
            scratch.borrow(),
            vec_znx_mul_xp_minus_one_assign_tmp_bytes_portable(res.n()) / size_of::<i64>(),
        );
        vec_znx_mul_xp_minus_one_assign_portable::<Self>(p, res, res_col, tmp);
    }
}

impl<BE: Backend<ZnxWord = i64>> HalVecZnxMonomialDefault for BE where BE::OwnedBuf: poulpy_hal::layouts::HostDataMut {}
