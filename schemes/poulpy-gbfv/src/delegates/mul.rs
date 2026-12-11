use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GetTensorKey};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{GBFVLeftOperandPreparedFactory, GBFVMulOps, GBFVRightOperandPreparedFactory},
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVLeftOperandPreparedToBackendMut,
        GBFVLeftOperandPreparedToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextScaledToBackendRef, GBFVPlaintextToBackendRef, GBFVRightOperandPrepared,
    },
    oep::GBFVMulImpl,
};

impl<BE: GBFVMulImpl> GBFVMulOps<BE> for Module<BE> {
    fn gbfv_mul_pt_tmp_bytes<R, A, P>(&self, res_infos: &R, a_infos: &A, pt_infos: &P) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        P: GLWEInfos,
    {
        BE::gbfv_mul_pt_tmp_bytes(self, res_infos, a_infos, pt_infos)
    }

    fn gbfv_mul_pt<D, A>(
        &self,
        res: &mut D,
        a: &A,
        pt: &GBFVRightOperandPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_mul_pt(self, res, a, pt, scratch)
    }

    fn gbfv_mul_pt_assign<D>(
        &self,
        res: &mut D,
        pt: &GBFVRightOperandPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
    {
        BE::gbfv_mul_pt_assign(self, res, pt, scratch)
    }

    fn gbfv_mul_tmp_bytes<R, A, B, M, T>(&self, res_infos: &R, a_infos: &A, b_infos: &B, ptxt_mod_infos: &M, tsk: &T) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_mul_tmp_bytes(self, res_infos, a_infos, b_infos, ptxt_mod_infos, tsk)
    }

    fn gbfv_mul<D, A, B, H>(
        &self,
        res: &mut D,
        a: &A,
        b: &B,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul(self, res, a, b, ptxt_mod, tsk, scratch)
    }

    fn gbfv_mul_assign<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_assign(self, res, a, ptxt_mod, tsk, scratch)
    }

    fn gbfv_square_tmp_bytes<R, A, M, T>(&self, res_infos: &R, a_infos: &A, ptxt_mod_infos: &M, tsk: &T) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_square_tmp_bytes(self, res_infos, a_infos, ptxt_mod_infos, tsk)
    }

    fn gbfv_square<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_square(self, res, a, ptxt_mod, tsk, scratch)
    }

    fn gbfv_square_assign<D, H>(
        &self,
        res: &mut D,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_square_assign(self, res, ptxt_mod, tsk, scratch)
    }

    fn gbfv_mul_prepared_tmp_bytes<R, A, B, M, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_mul_prepared_tmp_bytes(self, res_infos, a_infos, b_infos, ptxt_mod_infos, tsk)
    }

    fn gbfv_mul_prepared<D, A, B, H>(&self, res: &mut D, a: &A, b: &B, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        B: GBFVLeftOperandPreparedToBackendRef<BE>,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_prepared(self, res, a, b, tsk, scratch)
    }

    fn gbfv_mul_prepared_assign<D, B, H>(&self, res: &mut D, b: &B, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        B: GBFVLeftOperandPreparedToBackendRef<BE>,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_prepared_assign(self, res, b, tsk, scratch)
    }
}

impl<BE: GBFVMulImpl> GBFVRightOperandPreparedFactory<BE> for Module<BE>
where
    Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    fn gbfv_right_operand_prepare_tmp_bytes<P, M>(&self, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_right_operand_prepare_tmp_bytes(self, pt_infos, ptxt_mod_infos)
    }

    fn gbfv_right_operand_prepare<P>(
        &self,
        res: &mut GBFVRightOperandPrepared<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_right_operand_prepare(self, res, pt, ptxt_mod, scratch)
    }

    fn gbfv_right_operand_prepare_scaled_tmp_bytes<M>(&self, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_right_operand_prepare_scaled_tmp_bytes(self, ptxt_mod_infos)
    }

    fn gbfv_right_operand_prepare_scaled<P>(
        &self,
        res: &mut GBFVRightOperandPrepared<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextScaledToBackendRef<BE>,
    {
        BE::gbfv_right_operand_prepare_scaled(self, res, pt, ptxt_mod, scratch)
    }
}

impl<BE: GBFVMulImpl> GBFVLeftOperandPreparedFactory<BE> for Module<BE>
where
    Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    fn gbfv_left_operand_prepare_tmp_bytes<C, M>(&self, ct_infos: &C, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_left_operand_prepare_tmp_bytes(self, ct_infos, ptxt_mod_infos)
    }

    fn gbfv_left_operand_prepare<R, A>(
        &self,
        res: &mut R,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVLeftOperandPreparedToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_left_operand_prepare(self, res, a, ptxt_mod, scratch)
    }
}
