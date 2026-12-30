use crate::layouts::IntPolyInfos;
use std::{collections::HashMap, ops::Range};

use poulpy_hal::layouts::{Backend, CnvPVecLToBackendRef, CnvPVecRToBackendRef, Module, Ring, ScratchArena, VecZnxDftBackendMut};

use crate::{
    api::{
        GGLWECopy, GGSWCopy, GGSWRotate, GLWEAdd, GLWECopy, GLWELeftOperandRef, GLWEMulMonomialSum, GLWEMulPlain,
        GLWEMulPreparedPlainSum, GLWEMulRelinearizeSum, GLWEMulXpMinusOne, GLWENegate, GLWENormalize, GLWEPack,
        GLWEPreparedTensoring, GLWERotate, GLWEShift, GLWESub, GLWETensoring, GLWETrace, GLWEZero,
    },
    layouts::{
        Degree, GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef, GGSWAtViewMut, GGSWAtViewRef, GGSWInfos, GGSWToBackendMut,
        GGSWToBackendRef, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, TorusPrecision,
    },
    oep::{
        GGLWECopyImpl, GGSWCopyImpl, GGSWRotateImpl, GLWEAddImpl, GLWECopyImpl, GLWEMulMonomialSumImpl, GLWEMulPlainImpl,
        GLWEMulPreparedPlainSumImpl, GLWEMulXpMinusOneImpl, GLWENegateImpl, GLWENormalizeImpl, GLWEPackImpl, GLWERotateImpl,
        GLWEShiftImpl, GLWESubImpl, GLWETensoringImpl, GLWETraceImpl, GLWEZeroImpl,
    },
};

macro_rules! impl_operations_delegate {
    (free $trait:ty, $impl_trait:path, $($body:item),+ $(,)?) => {
        impl<BE> $trait for Module<BE>
        where
            BE: Backend + $impl_trait,
        {
            $($body)+
        }
    };
    ($trait:ty, $impl_trait:path, $($body:item),+ $(,)?) => {
        impl<BE, Rg: Ring> $trait for Module<BE>
        where
            BE: Backend + $impl_trait,
        {
            $($body)+
        }
    };
}

impl_operations_delegate!(
    GLWEAdd<BE, Rg>,
    GLWEAddImpl<Rg>,
    fn glwe_add_into<R, A, B>(&self, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
        B: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_add_into(self, res, a, b)
    },
    fn glwe_add_assign<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_add_assign(self, res, a)
    }
);

impl_operations_delegate!(
    GLWENegate<BE, Rg>,
    GLWENegateImpl<Rg>,
    fn glwe_negate<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_negate(self, res, a)
    },
    fn glwe_negate_assign<R>(&self, res: &mut R)
    where
        R: GLWEToBackendMut<BE, Rg>,
    {
        BE::glwe_negate_assign(self, res)
    }
);

impl_operations_delegate!(
    GLWESub<BE, Rg>,
    GLWESubImpl<Rg>,
    fn glwe_sub<R, A, B>(&self, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
        B: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_sub(self, res, a, b)
    },
    fn glwe_sub_assign<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_sub_assign(self, res, a)
    },
    fn glwe_sub_negate_assign<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_sub_negate_assign(self, res, a)
    }
);

impl_operations_delegate!(
    GLWEZero<BE, Rg>,
    GLWEZeroImpl<Rg>,
    fn glwe_zero<R>(&self, res: &mut R)
    where
        R: GLWEToBackendMut<BE, Rg>,
    {
        BE::glwe_zero(self, res)
    }
);

impl_operations_delegate!(
    GLWECopy<BE, Rg>,
    GLWECopyImpl<Rg>,
    fn glwe_copy_tmp_bytes<R: GLWEInfos, A: GLWEInfos>(&self, res: &R, a: &A) -> usize {
        BE::glwe_copy_tmp_bytes(self, res, a)
    },
    fn glwe_copy<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_copy(self, res, a, scratch)
    },
    fn glwe_extract_int_tmp_bytes(&self) -> usize {
        BE::glwe_extract_int_tmp_bytes(self)
    },
    fn glwe_extract_int<R, A>(&self, res: &mut R, a: &A, a_k: TorusPrecision, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + IntPolyInfos,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_extract_int(self, res, a, a_k, scratch)
    }
);

impl_operations_delegate!(
    GGLWECopy<BE, Rg>,
    GGLWECopyImpl<Rg>,
    fn gglwe_copy_tmp_bytes<R: GGLWEInfos, A: GGLWEInfos>(&self, res: &R, a: &A) -> usize {
        BE::gglwe_copy_tmp_bytes(self, res, a)
    },
    fn gglwe_copy<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGLWEToBackendMut<BE, Rg> + GGLWEInfos,
        A: GGLWEToBackendRef<BE, Rg> + GGLWEInfos,
    {
        BE::gglwe_copy(self, res, a, scratch)
    }
);

impl_operations_delegate!(
    GGSWCopy<BE, Rg>,
    GGSWCopyImpl<Rg>,
    fn ggsw_copy_tmp_bytes<R: GGSWInfos, A: GGSWInfos>(&self, res: &R, a: &A) -> usize {
        BE::ggsw_copy_tmp_bytes(self, res, a)
    },
    fn ggsw_copy<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos,
        A: GGSWToBackendRef<BE, Rg> + GGSWInfos,
    {
        BE::ggsw_copy(self, res, a, scratch)
    }
);

impl_operations_delegate!(
    GLWEMulPlain<BE, Rg>,
    GLWEMulPlainImpl<Rg>,
    fn glwe_mul_plain_tmp_bytes<R, A, B>(&self, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
    {
        BE::glwe_mul_plain_tmp_bytes(self, res, a, b)
    },
    fn glwe_mul_plain<R, A, B>(&self, cnv_offset: usize, res: &mut R, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        B: GLWEToBackendRef<BE, Rg> + IntPolyInfos + GLWEInfos,
    {
        BE::glwe_mul_plain(self, cnv_offset, res, a, b, scratch)
    },
    fn glwe_mul_plain_assign<R, A>(&self, cnv_offset: usize, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + IntPolyInfos + GLWEInfos,
    {
        BE::glwe_mul_plain_assign(self, cnv_offset, res, a, scratch)
    },
    fn glwe_mul_plain_sum_tmp_bytes<R, A, B>(&self, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: IntPolyInfos + GLWEInfos,
    {
        BE::glwe_mul_plain_sum_tmp_bytes(self, res, a, b)
    },
    fn glwe_mul_plain_sum<R, A, B>(
        &self,
        res: &mut R,
        a: &[&A],
        b: &[&B],
        offsets: &[usize],
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWELeftOperandRef<BE, Rg>,
        B: GLWEToBackendRef<BE, Rg> + IntPolyInfos + GLWEInfos,
    {
        BE::glwe_mul_plain_sum(self, res, a, b, offsets, scratch)
    }
);

impl_operations_delegate!(
    GLWEMulPreparedPlainSum<BE, Rg>,
    GLWEMulPreparedPlainSumImpl<Rg>,
    fn glwe_mul_prepared_plain_sum_tmp_bytes<R>(&self, res: &R, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos,
    {
        BE::glwe_mul_prepared_plain_sum_tmp_bytes(self, res, a_size, b_size)
    },
    fn glwe_mul_prepared_plain_sum<R, AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>,
    {
        BE::glwe_mul_prepared_plain_sum(self, cnv_offset, res, a, a_size, b, b_size, galois, base2k, scratch)
    },
    fn glwe_mul_prepared_plain_sum_add_tmp_bytes<R>(&self, res: &R, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos,
    {
        BE::glwe_mul_prepared_plain_sum_add_tmp_bytes(self, res, a_size, b_size)
    },
    fn glwe_mul_prepared_plain_sum_add<R, AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>,
    {
        BE::glwe_mul_prepared_plain_sum_add(self, cnv_offset, res, a, a_size, b, b_size, galois, base2k, scratch)
    },
    fn glwe_mul_prepared_plain_sum_dft_tmp_bytes(&self, res_size: usize, a_size: usize, b_size: usize) -> usize {
        BE::glwe_mul_prepared_plain_sum_dft_tmp_bytes(self, res_size, a_size, b_size)
    },
    fn glwe_mul_prepared_plain_sum_dft<AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>,
    {
        BE::glwe_mul_prepared_plain_sum_dft(self, cnv_offset, res, a, a_size, b, b_size, galois, base2k, scratch)
    },
    fn glwe_mul_prepared_plain_sum_dft_add_tmp_bytes(&self, res_size: usize, a_size: usize, b_size: usize) -> usize {
        BE::glwe_mul_prepared_plain_sum_dft_add_tmp_bytes(self, res_size, a_size, b_size)
    },
    fn glwe_mul_prepared_plain_sum_dft_add<AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>,
    {
        BE::glwe_mul_prepared_plain_sum_dft_add(self, cnv_offset, res, a, a_size, b, b_size, galois, base2k, scratch)
    }
);

impl_operations_delegate!(
    GLWETensoring<BE, Rg>,
    GLWETensoringImpl<Rg>,
    fn glwe_tensor_apply_prepared_right_tmp_bytes<R, A>(&self, res: &R, a: &A, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::glwe_tensor_apply_prepared_right_tmp_bytes(self, res, a, a_size, b_size)
    },
    fn glwe_tensor_apply_prepared_right<R, A, BP>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        b: &BP,
        b_size: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        BP: CnvPVecRToBackendRef<BE, Rg>,
    {
        BE::glwe_tensor_apply_prepared_right(self, cnv_offset, res, a, b, b_size, scratch)
    },
    fn glwe_tensor_apply_tmp_bytes<R, A, B>(&self, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
    {
        BE::glwe_tensor_apply_tmp_bytes(self, res, a, b)
    },
    fn glwe_tensor_square_apply_tmp_bytes<R, A>(&self, res: &R, a: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
    {
        BE::glwe_tensor_square_apply_tmp_bytes(self, res, a)
    },
    fn glwe_tensor_apply<R, A, B>(&self, cnv_offset: usize, res: &mut R, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        B: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    {
        BE::glwe_tensor_apply(self, cnv_offset, res, a, b, scratch)
    },
    fn glwe_tensor_square_apply<R, A>(&self, cnv_offset: usize, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    {
        BE::glwe_tensor_square_apply(self, cnv_offset, res, a, scratch)
    },
    fn glwe_tensor_relinearize<R, A, H>(&self, res: &mut R, a: &A, tsk: &H, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_tensor_relinearize(self, res, a, tsk, scratch)
    },
    fn glwe_tensor_relinearize_tmp_bytes<R, A, B>(&self, res: &R, a: &A, tsk: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GGLWEInfos,
    {
        BE::glwe_tensor_relinearize_tmp_bytes(self, res, a, tsk)
    },
    fn glwe_mul_relinearize_tmp_bytes<R, B>(
        &self,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos,
    {
        BE::glwe_mul_relinearize_tmp_bytes(self, res, a_size, b_size, tensor_k, tsk)
    },
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_relinearize<R, A, B, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        B: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_mul_relinearize(self, cnv_offset, res, res_k, a, b, tsk, scratch)
    },
    fn glwe_mul_relinearize_assign<R, A, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_mul_relinearize_assign(self, cnv_offset, res, res_k, a, tsk, scratch)
    },
    fn glwe_square_relinearize<R, A, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_square_relinearize(self, cnv_offset, res, res_k, a, tsk, scratch)
    },
    fn glwe_square_relinearize_assign<R, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_square_relinearize_assign(self, cnv_offset, res, res_k, tsk, scratch)
    },
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_relinearize<R, A, BP, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        b: &BP,
        b_size: usize,
        b_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        BP: CnvPVecRToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_mul_prepared_relinearize(self, cnv_offset, res, res_k, a, b, b_size, b_k, tsk, scratch)
    },
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_relinearize_assign<R, AP, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &AP,
        a_size: usize,
        a_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecRToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_mul_prepared_relinearize_assign(self, cnv_offset, res, res_k, a, a_size, a_k, tsk, scratch)
    }
);

impl_operations_delegate!(
    GLWEMulRelinearizeSum<BE, Rg>,
    GLWETensoringImpl<Rg>,
    fn glwe_mul_relinearize_sum_tmp_bytes<R, B>(
        &self,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos,
    {
        BE::glwe_mul_relinearize_sum_tmp_bytes(self, res, a_size, b_size, tensor_k, tsk)
    },
    fn glwe_mul_relinearize_sum<R, A, B, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &[&A],
        b: &[&B],
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        B: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_mul_relinearize_sum(self, cnv_offset, res, res_k, a, b, tsk, scratch)
    }
);

impl_operations_delegate!(
    GLWEPreparedTensoring<BE, Rg>,
    GLWETensoringImpl<Rg>,
    fn glwe_mul_prepared_relinearize_sum_tmp_bytes<R, B>(
        &self,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos,
    {
        BE::glwe_mul_prepared_relinearize_sum_tmp_bytes(self, res, a_size, b_size, tensor_k, tsk)
    },
    fn glwe_mul_prepared_relinearize_sum<'a, R, AP, BP, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: impl IntoIterator<Item = &'a AP, IntoIter: ExactSizeIterator + Clone>,
        a_size: usize,
        a_k: crate::layouts::TorusPrecision,
        b: impl IntoIterator<Item = &'a BP, IntoIter: ExactSizeIterator + Clone>,
        b_size: usize,
        b_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<BE, Rg> + 'a,
        BP: CnvPVecRToBackendRef<BE, Rg> + 'a,
        H: GetTensorKey<BE, Rg>,
    {
        BE::glwe_mul_prepared_relinearize_sum(self, cnv_offset, res, res_k, a, a_size, a_k, b, b_size, b_k, tsk, scratch)
    },
    fn glwe_tensor_apply_prepared_tmp_bytes<R>(
        &self,
        res: &R,
        a_size: usize,
        b_size: usize,
        base2k: crate::layouts::Base2K,
    ) -> usize
    where
        R: GLWEInfos,
    {
        BE::glwe_tensor_apply_prepared_tmp_bytes(self, res, a_size, b_size, base2k)
    },
    fn glwe_tensor_apply_prepared<R, AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &AP,
        a_size: usize,
        b: &BP,
        b_size: usize,
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>,
    {
        BE::glwe_tensor_apply_prepared(self, cnv_offset, res, a, a_size, b, b_size, base2k, scratch)
    }
);

impl_operations_delegate!(
    free GLWERotate<BE>,
    GLWERotateImpl,
    fn glwe_rotate_tmp_bytes(&self) -> usize {
        BE::glwe_rotate_tmp_bytes(self)
    },
    fn glwe_rotate<R, A>(&self, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE>,
        A: GLWEToBackendRef<BE>,
    {
        BE::glwe_rotate(self, k, res, a)
    },
    fn glwe_rotate_assign<R>(&self, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE>,
    {
        BE::glwe_rotate_assign(self, k, res, scratch);
    }
);

impl_operations_delegate!(
    free GLWEMulMonomialSum<BE>,
    GLWEMulMonomialSumImpl,
    fn glwe_mul_monomial_sum_tmp_bytes<R, A, B>(&self, res: &R, a: &A, b: &B, terms: usize) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: IntPolyInfos + GLWEInfos,
    {
        BE::glwe_mul_monomial_sum_tmp_bytes(self, res, a, b, terms)
    },
    fn glwe_mul_monomial_sum<R, A, B>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        exponents: &[usize],
        b: &[&B],
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos,
        B: GLWEToBackendRef<BE> + IntPolyInfos + GLWEInfos,
    {
        BE::glwe_mul_monomial_sum(self, cnv_offset, res, a, exponents, b, scratch)
    }
);

impl_operations_delegate!(
    free GGSWRotate<BE>,
    GGSWRotateImpl,
    fn ggsw_rotate_tmp_bytes(&self) -> usize {
        BE::ggsw_rotate_tmp_bytes(self)
    },
    fn ggsw_rotate<R, A>(&self, k: i64, res: &mut R, a: &A)
    where
        R: GGSWToBackendMut<BE> + GGSWAtViewMut<BE> + GGSWInfos,
        A: GGSWToBackendRef<BE> + GGSWAtViewRef<BE> + GGSWInfos,
    {
        BE::ggsw_rotate(self, k, res, a)
    },
    fn ggsw_rotate_assign<R>(&self, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGSWToBackendMut<BE> + GGSWInfos,
    {
        BE::ggsw_rotate_assign(self, k, res, scratch)
    }
);

impl_operations_delegate!(
    free GLWEMulXpMinusOne<BE>,
    GLWEMulXpMinusOneImpl,
    fn glwe_mul_xp_minus_one_assign_tmp_bytes(&self, res_size: usize) -> usize {
        BE::glwe_mul_xp_minus_one_assign_tmp_bytes(self, res_size)
    },
    fn glwe_mul_xp_minus_one<R, A>(&self, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE>,
        A: GLWEToBackendRef<BE>,
    {
        BE::glwe_mul_xp_minus_one(self, k, res, a)
    },
    fn glwe_mul_xp_minus_one_assign<R>(&self, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE>,
    {
        BE::glwe_mul_xp_minus_one_assign(self, k, res, scratch)
    }
);

impl_operations_delegate!(
    GLWEShift<BE, Rg>,
    GLWEShiftImpl<Rg>,
    fn glwe_shift_tmp_bytes(&self, res_size: usize) -> usize {
        BE::glwe_shift_tmp_bytes(self, res_size)
    },
    fn glwe_rsh_assign<R>(&self, k: usize, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
    {
        BE::glwe_rsh_assign(self, k, res, scratch)
    },
    fn glwe_lsh_assign<R>(&self, res: &mut R, k: usize, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
    {
        BE::glwe_lsh_assign(self, res, k, scratch)
    },
    fn glwe_lsh<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_lsh(self, res, a, k, scratch)
    },
    fn glwe_lsh_add<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_lsh_add(self, res, a, k, scratch)
    },
    fn glwe_lsh_sub<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_lsh_sub(self, res, a, k, scratch)
    }
);

impl_operations_delegate!(
    GLWENormalize<BE, Rg>,
    GLWENormalizeImpl<Rg>,
    fn glwe_normalize_tmp_bytes(&self) -> usize {
        BE::glwe_normalize_tmp_bytes(self)
    },
    fn glwe_normalize<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
    {
        BE::glwe_normalize(self, res, a, scratch)
    },
    fn glwe_normalize_assign<R>(&self, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
    {
        BE::glwe_normalize_assign(self, res, scratch)
    }
);

impl_operations_delegate!(
    GLWETrace<BE, Rg>,
    GLWETraceImpl<Rg>,
    fn glwe_trace_galois_elements(&self, n: Degree, levels: Range<usize>, reverse: bool) -> Vec<i64> {
        BE::glwe_trace_galois_elements(self, n, levels, reverse)
    },
    fn glwe_trace_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        BE::glwe_trace_tmp_bytes(self, res_infos, a_infos, key_infos)
    },
    fn glwe_trace_assign_tmp_bytes<A, K>(&self, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        BE::glwe_trace_assign_tmp_bytes(self, a_infos, key_infos)
    },
    fn glwe_trace<R, A, H>(
        &self,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetAutomorphismKey<BE, Rg>,
    {
        BE::glwe_trace(self, res, levels, reverse, normalize, a, keys, scratch)
    },
    fn glwe_trace_assign<R, H>(
        &self,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        H: GetAutomorphismKey<BE, Rg>,
    {
        BE::glwe_trace_assign(self, res, levels, reverse, normalize, keys, scratch)
    }
);

impl_operations_delegate!(
    free GLWEPack<BE>,
    GLWEPackImpl,
    fn glwe_pack_galois_elements_iter(&self, n: Degree) -> impl Iterator<Item = i64> {
        BE::glwe_pack_galois_elements_iter(self, n)
    },
    fn glwe_pack_galois_elements(&self, n: Degree) -> Vec<i64> {
        BE::glwe_pack_galois_elements(self, n)
    },
    fn glwe_pack_tmp_bytes<R, A, K>(&self, res: &R, a: &A, key: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        BE::glwe_pack_tmp_bytes(self, res, a, key)
    },
    fn glwe_pack<R, A, H>(
        &self,
        res: &mut R,
        a: HashMap<usize, &mut A>,
        log_gap_out: usize,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendMut<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>,
    {
        BE::glwe_pack(self, res, a, log_gap_out, keys, scratch)
    },
    fn glwe_pack_slice<R, A, H>(
        &self,
        res: &mut R,
        a: &mut [(usize, &mut A)],
        log_gap_out: usize,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendMut<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>,
    {
        BE::glwe_pack_slice(self, res, a, log_gap_out, keys, scratch)
    }
);
