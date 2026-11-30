use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    GLWEMulPlain, GLWEMulPreparedPlainSum, GLWENormalize, GLWEShift, GLWEZero,
    api::{GLWEBytesOf, GLWEPlaintextBytesOf, GLWEPolynomialEvaluation},
    layouts::{GGLWEInfos, GLWEInfos, GLWEPlaintextAlloc, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, ModuleCoreAlloc},
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{
        GBFVAddOps, GBFVLeftOperandPreparedFactory, GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory,
        GBFVRightOperandPreparedFactory,
    },
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextAlloc,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextScaledAlloc, GBFVPlaintextToBackendRef,
        GBFVPolynomialPrepared,
    },
    oep::GBFVPolynomialEvaluationImpl,
};

impl<BE: GBFVPolynomialEvaluationImpl> GBFVPolynomialEvaluationOps<BE> for Module<BE>
where
    Module<BE>: GBFVCiphertextAlloc<BE>
        + GBFVLeftOperandPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>
        + GBFVRightOperandPreparedFactory<BE>
        + GBFVPlaintextScaledAlloc<BE>
        + GBFVAddOps<BE>
        + GLWEPlaintextAlloc
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEZero<BE>
        + GLWEShift<BE>
        + GLWEPolynomialEvaluation<BE>
        + GLWEMulPlain<BE>
        + GLWEMulPreparedPlainSum<BE>
        + CnvOps<BE>
        + CnvPVecBytesOf
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>
        + GLWEPlaintextBytesOf<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
{
    fn gbfv_polynomial_eval_tmp_bytes<R, A, M, T>(
        &self,
        res_infos: &R,
        x_infos: &A,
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
        BE::gbfv_polynomial_eval_tmp_bytes(self, res_infos, x_infos, poly, ptxt_mod_infos, tsk)
    }

    fn gbfv_polynomial_eval<D, A, H>(
        &self,
        res: &mut D,
        x: &A,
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
        BE::gbfv_polynomial_eval(self, res, x, poly, ptxt_mod, tsk, scratch)
    }
}

impl<BE: GBFVPolynomialEvaluationImpl> GBFVPolynomialPreparedFactory<BE> for Module<BE>
where
    Module<BE>: GBFVCiphertextAlloc<BE>
        + GBFVLeftOperandPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>
        + GBFVRightOperandPreparedFactory<BE>
        + GBFVPlaintextScaledAlloc<BE>
        + GBFVAddOps<BE>
        + GLWEPlaintextAlloc
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEZero<BE>
        + GLWEShift<BE>
        + GLWEPolynomialEvaluation<BE>
        + GLWEMulPlain<BE>
        + GLWEMulPreparedPlainSum<BE>
        + CnvOps<BE>
        + CnvPVecBytesOf
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>
        + GLWEPlaintextBytesOf<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
{
    fn gbfv_polynomial_prepare_host_tmp_bytes<M>(&self, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_polynomial_prepare_host_tmp_bytes(self, ptxt_mod_infos)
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
