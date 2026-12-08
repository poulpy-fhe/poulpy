use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEPlaintextAlloc, GetTensorKey, ModuleCoreAlloc};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory},
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
        GBFVPlaintextScaledBytesOf, GBFVPlaintextToBackendRef, GBFVPolynomialPrepared,
    },
    oep::GBFVPolynomialEvaluationImpl,
};

impl<BE: GBFVPolynomialEvaluationImpl> GBFVPolynomialEvaluationOps<BE> for Module<BE> {
    fn gbfv_polynomial_eval_tmp_bytes<R, A, M, T>(
        &self,
        res_infos: &R,
        a_infos: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_polynomial_eval_tmp_bytes(self, res_infos, a_infos, poly, ptxt_mod_infos, tsk)
    }

    fn gbfv_polynomial_eval<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetTensorKey<BE> + GGLWEInfos,
    {
        BE::gbfv_polynomial_eval(self, res, a, poly, ptxt_mod, tsk, scratch)
    }
}

impl<BE: GBFVPolynomialEvaluationImpl> GBFVPolynomialPreparedFactory<BE> for Module<BE>
where
    Module<BE>: CnvPVecAlloc<BE>
        + CnvPVecBytesOf
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEPlaintextAlloc
        + GBFVPlaintextScaledBytesOf<BE>,
{
    fn gbfv_polynomial_prepare_host_tmp_bytes<M>(&self, coeffs: &[IBig], ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_polynomial_prepare_host_tmp_bytes(self, coeffs, ptxt_mod_infos)
    }

    fn gbfv_polynomial_prepare_host<P>(
        &self,
        res: &mut GBFVPolynomialPrepared<BE>,
        coeffs: &[IBig],
        el: Option<&P>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_polynomial_prepare_host(self, res, coeffs, el, ptxt_mod, scratch)
    }
}
