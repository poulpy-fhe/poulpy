use crate::CKKSResult as Result;
use poulpy_core::layouts::GetTensorKey;
use poulpy_core::layouts::{BSGSMeta, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, SetBSGSMeta};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena};

use crate::{
    CKKSCtBounds, SetCKKSInfos,
    api::{BSGSPolynomialInfos, CKKSPolynomialEvaluationOps, PowerBasisHelper},
    oep::CKKSPolynomialEvaluationImpl,
};

impl<BE: Backend + CKKSPolynomialEvaluationImpl<Rg>, Rg: Ring> CKKSPolynomialEvaluationOps<BE, Rg> for Module<BE> {
    fn ckks_eval_poly_from_power_basis_tmp_bytes<R, A, B, T>(&self, res: &R, x: &A, poly: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        B: BSGSPolynomialInfos<BE, Rg>,
        B::Coeffs: CKKSCtBounds,
        T: GGLWEInfos,
    {
        BE::ckks_eval_poly_from_power_basis_tmp_bytes(self, res, x, poly, tsk)
    }

    fn ckks_eval_poly_tmp_bytes<R, S, B, T>(&self, dst: &R, src: &S, poly: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        S: CKKSCtBounds,
        B: BSGSPolynomialInfos<BE, Rg>,
        B::Coeffs: CKKSCtBounds,
        T: GGLWEInfos,
    {
        BE::ckks_eval_poly_tmp_bytes(self, dst, src, poly, tsk)
    }

    fn ckks_eval_poly_from_power_basis<R, B, A, G, H>(
        &self,
        res: &mut R,
        power_basis: &G,
        poly: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        B: BSGSPolynomialInfos<BE, Rg>,
        B::Coeffs: CKKSCtBounds + GLWEToBackendRef<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + BSGSMeta,
        G: PowerBasisHelper<BE, A, Rg>,
        H: GetTensorKey<BE, Rg>,
    {
        BE::ckks_eval_poly_from_power_basis::<R, B, A, G, H>(self, res, power_basis, poly, tsk, scratch)
    }

    fn ckks_eval_poly<R, S, B, H>(
        &self,
        dst: &mut R,
        src: &S,
        bsgs: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
        S: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: BSGSPolynomialInfos<BE, Rg>,
        B::Coeffs: CKKSCtBounds + GLWEToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>,
    {
        BE::ckks_eval_poly::<R, S, B, H>(self, dst, src, bsgs, tsk, scratch)
    }
}
