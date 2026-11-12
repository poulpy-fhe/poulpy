use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVMulOps,
    layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextPrepared, GBFVPlaintextToBackendRef, SetGBFVInfos},
    oep::GBFVMulImpl,
};

impl<BE: GBFVMulImpl> GBFVMulOps<BE> for Module<BE> {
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
}
