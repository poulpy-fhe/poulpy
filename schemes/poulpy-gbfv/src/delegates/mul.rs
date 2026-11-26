use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{GBFVCiphertextPreparedFactory, GBFVMulOps, GBFVPlaintextPreparedFactory},
    layouts::{
        GBFVCiphertextPrepared, GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextPrepared, GBFVPlaintextScaled,
        GBFVPlaintextToBackendRef, SetGBFVInfos,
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

    fn gbfv_mul_pt_into<D, A>(
        &self,
        dst: &mut D,
        a: &A,
        pt: &GBFVPlaintextPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_mul_pt_into(self, dst, a, pt, scratch)
    }

    fn gbfv_mul_pt_assign<D>(&self, dst: &mut D, pt: &GBFVPlaintextPrepared<BE>, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    {
        BE::gbfv_mul_pt_assign(self, dst, pt, scratch)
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

    fn gbfv_mul_into<D, A, B, H>(
        &self,
        dst: &mut D,
        a: &A,
        b: &B,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        B: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_into(self, dst, a, b, ptxt_mod, tsk, scratch)
    }

    fn gbfv_mul_assign<D, A, H>(
        &self,
        dst: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_assign(self, dst, a, ptxt_mod, tsk, scratch)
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

    fn gbfv_square_into<D, A, H>(
        &self,
        dst: &mut D,
        a: &A,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_square_into(self, dst, a, ptxt_mod, tsk, scratch)
    }

    fn gbfv_square_assign<D, H>(
        &self,
        dst: &mut D,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + SetGBFVInfos,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_square_assign(self, dst, ptxt_mod, tsk, scratch)
    }

    fn gbfv_mul_prepared_tmp_bytes<R, A, T>(&self, res_infos: &R, a_infos: &A, b: &GBFVCiphertextPrepared<BE>, tsk: &T) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_mul_prepared_tmp_bytes(self, res_infos, a_infos, b, tsk)
    }

    fn gbfv_mul_prepared_into<D, A, H>(
        &self,
        dst: &mut D,
        a: &A,
        b: &GBFVCiphertextPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_prepared_into(self, dst, a, b, tsk, scratch)
    }

    fn gbfv_mul_prepared_assign<D, H>(
        &self,
        dst: &mut D,
        b: &GBFVCiphertextPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos + SetGBFVInfos,
        H: GetTensorKey<BE>,
    {
        BE::gbfv_mul_prepared_assign(self, dst, b, tsk, scratch)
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
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    {
        BE::gbfv_ciphertext_prepare(self, res, a, ptxt_mod, scratch)
    }
}
