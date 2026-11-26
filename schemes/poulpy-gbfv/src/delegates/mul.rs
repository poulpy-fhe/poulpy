use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GetTensorKey};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{GBFVCiphertextPreparedFactory, GBFVMulOps, GBFVPlaintextPreparedFactory},
    layouts::{
        GBFVCiphertextPrepared, GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared,
        GBFVPlaintextPrepared, GBFVPlaintextScaled, GBFVPlaintextToBackendRef,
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
        pt: &GBFVPlaintextPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_mul_pt(self, res, a, pt, scratch)
    }

    fn gbfv_mul_pt_assign<D>(&self, res: &mut D, pt: &GBFVPlaintextPrepared<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
    {
        BE::gbfv_mul_pt_assign(self, res, pt, scratch)
    }

    fn gbfv_mul_tmp_bytes<R, A, B, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_mul_tmp_bytes(self, res_infos, a_infos, b_infos, ptxt_mod, tsk)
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

    fn gbfv_square_tmp_bytes<R, A, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_square_tmp_bytes(self, res_infos, a_infos, ptxt_mod, tsk)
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

    fn gbfv_mul_prepared_tmp_bytes<R, A, T>(&self, res_infos: &R, a_infos: &A, b: &GBFVCiphertextPrepared<BE>, tsk: &T) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_mul_prepared_tmp_bytes(self, res_infos, a_infos, b, tsk)
    }

    fn gbfv_mul_prepared<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        b: &GBFVCiphertextPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_prepared(self, res, a, b, tsk, scratch)
    }

    fn gbfv_mul_prepared_assign<D, H>(
        &self,
        res: &mut D,
        b: &GBFVCiphertextPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_prepared_assign(self, res, b, tsk, scratch)
    }
}

impl<BE: GBFVMulImpl> GBFVPlaintextPreparedFactory<BE> for Module<BE>
where
    Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    fn gbfv_plaintext_prepare_tmp_bytes<P>(&self, pt_infos: &P, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        P: GLWEInfos,
    {
        BE::gbfv_plaintext_prepare_tmp_bytes(self, pt_infos, ptxt_mod)
    }

    fn gbfv_plaintext_prepare<P>(
        &self,
        res: &mut GBFVPlaintextPrepared<BE>,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_plaintext_prepare(self, res, pt, ptxt_mod, scratch)
    }

    fn gbfv_plaintext_scaled_prepare_tmp_bytes(&self, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize {
        BE::gbfv_plaintext_scaled_prepare_tmp_bytes(self, ptxt_mod)
    }

    fn gbfv_plaintext_scaled_prepare(
        &self,
        res: &mut GBFVPlaintextPrepared<BE>,
        pt: &GBFVPlaintextScaled<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        BE::gbfv_plaintext_scaled_prepare(self, res, pt, ptxt_mod, scratch)
    }
}

impl<BE: GBFVMulImpl> GBFVCiphertextPreparedFactory<BE> for Module<BE>
where
    Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    fn gbfv_ciphertext_prepare_tmp_bytes<C>(&self, ct_infos: &C, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        C: GLWEInfos,
    {
        BE::gbfv_ciphertext_prepare_tmp_bytes(self, ct_infos, ptxt_mod)
    }

    fn gbfv_ciphertext_prepare<A>(
        &self,
        res: &mut GBFVCiphertextPrepared<BE>,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        A: GBFVCiphertextToBackendRef<BE>,
    {
        BE::gbfv_ciphertext_prepare(self, res, a, ptxt_mod, scratch)
    }
}
