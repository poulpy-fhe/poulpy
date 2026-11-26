use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    GLWEMulConst, GLWEMulPreparedPlainSum, GLWENormalize, GLWEShift, GLWEZero,
    api::{GLWEBytesOf, GLWEPlaintextBytesOf, GLWEPolynomialEvaluation},
    layouts::{
        GGLWEInfos, GLWEInfos, GLWEPlaintextAlloc, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, ModuleCoreAlloc, Parity,
    },
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{GBFVCiphertextPreparedFactory, GBFVPlaintextPreparedFactory, GBFVPlaintextScaledFactory, GBFVPolynomialOps},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextAlloc, GBFVPlaintextModulusPrepared,
        GBFVPlaintextToBackendRef, GBFVPolynomialPrepared, SetGBFVInfos,
    },
    oep::GBFVPolynomialImpl,
};

impl<BE: GBFVPolynomialImpl> GBFVPolynomialOps<BE> for Module<BE>
where
    Module<BE>: GBFVCiphertextAlloc<BE>
        + GBFVCiphertextPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>
        + GBFVPlaintextPreparedFactory<BE>
        + GBFVPlaintextScaledFactory<BE>
        + GLWEPlaintextAlloc
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEZero<BE>
        + GLWEShift<BE>
        + GLWEPolynomialEvaluation<BE>
        + GLWEMulConst<BE>
        + GLWEMulPreparedPlainSum<BE>
        + CnvOps<BE>
        + CnvPVecBytesOf
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>
        + GLWEPlaintextBytesOf<BE>,
    GBFVCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
{
    fn gbfv_polynomial_prepare_host_tmp_bytes(&self, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize {
        BE::gbfv_polynomial_prepare_host_tmp_bytes(self, ptxt_mod)
    }

    fn gbfv_polynomial_prepare_host<P>(
        &self,
        coeffs: &[IBig],
        el: Option<&P>,
        parity: Parity,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVPolynomialPrepared<BE>>
    where
        P: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_polynomial_prepare_host(self, coeffs, el, parity, ptxt_mod, scratch)
    }

    fn gbfv_polynomial_evaluate_tmp_bytes<R, A, T>(
        &self,
        res_infos: &R,
        x_infos: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &T,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        T: GGLWEInfos,
    {
        BE::gbfv_polynomial_evaluate_tmp_bytes(self, res_infos, x_infos, poly, ptxt_mod, tsk)
    }

    fn gbfv_polynomial_evaluate<D, A, H>(
        &self,
        dst: &mut D,
        x: &A,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<BE> + GGLWEInfos,
    {
        BE::gbfv_polynomial_evaluate(self, dst, x, poly, ptxt_mod, tsk, scratch)
    }
}
