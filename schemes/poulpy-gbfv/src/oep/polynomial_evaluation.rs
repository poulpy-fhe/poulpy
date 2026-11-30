use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    GLWEMulPlain, GLWEShift, GLWEZero,
    api::GLWEPolynomialEvaluation,
    layouts::{GGLWEInfos, GLWEInfos, GLWEPlaintextAlloc, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, ModuleCoreAlloc},
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::{GBFVAddOps, GBFVLeftOperandPreparedFactory, GBFVRightOperandPreparedFactory},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextAlloc,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos, GBFVPlaintextScaledAlloc, GBFVPlaintextToBackendRef,
        GBFVPolynomialPrepared,
    },
    oep::{
        GBFVAddImpl, GBFVModSwitchImpl, GBFVMulImpl,
        derived::polynomial_evaluation::{
            gbfv_polynomial_eval_derived, gbfv_polynomial_eval_tmp_bytes_derived, gbfv_polynomial_prepare_host_derived,
            gbfv_polynomial_prepare_host_tmp_bytes_derived,
        },
    },
};

/// Backend contract of [`GBFVPolynomialEvaluationOps`](crate::api::GBFVPolynomialEvaluationOps): a composition of
/// GBFV operations, so every method is derived and a backend takes them all with
/// [`impl_gbfv_polynomial_evaluation_derived_full!`](crate::impl_gbfv_polynomial_evaluation_derived_full). The
/// defaults dispatch every operation they compose through the selected backend.
///
/// # Safety
/// Implementations reproduce the default bodies bit for bit, report for each `_tmp_bytes`
/// query a bound that covers the body, and refuse as the default does. The memory, layout,
/// synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVPolynomialEvaluationImpl: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl {
    /// Default body: `gbfv_polynomial_prepare_host_tmp_bytes_derived`, the largest query of the
    /// operations [`Self::gbfv_polynomial_prepare_host`] runs.
    fn gbfv_polynomial_prepare_host_tmp_bytes<M>(module: &Module<Self>, ptxt_mod_infos: &M) -> usize
    where
        M: GBFVPlaintextModulusPreparedInfos,
        Module<Self>: GLWEMulPlain<Self>,
    {
        gbfv_polynomial_prepare_host_tmp_bytes_derived(module, ptxt_mod_infos)
    }

    /// Default body: `gbfv_polynomial_prepare_host_derived`, which scales `el` with
    /// `gbfv_plaintext_scale`, multiplies its message by each coefficient with the core
    /// `glwe_mul_plain`, and prepares the products with `gbfv_right_operand_prepare_scaled`.
    fn gbfv_polynomial_prepare_host<P>(
        module: &Module<Self>,
        res: &mut GBFVPolynomialPrepared<Self>,
        coeffs: &[IBig],
        el: Option<&P>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendRef<Self>,
        Module<Self>: GBFVPlaintextAlloc<Self>
            + GBFVRightOperandPreparedFactory<Self>
            + GBFVPlaintextScaledAlloc<Self>
            + GBFVAddOps<Self>
            + GLWEPlaintextAlloc
            + ModuleCoreAlloc<OwnedBuf = Self::OwnedBuf, ZnxWord = Self::ZnxWord>
            + GLWEMulPlain<Self>,
    {
        gbfv_polynomial_prepare_host_derived(module, res, coeffs, el, ptxt_mod, scratch)
    }

    /// Default body: `gbfv_polynomial_eval_tmp_bytes_derived`, the copy of `x` and the
    /// powers the evaluation of `poly` stores beside the largest query of the operations
    /// [`Self::gbfv_polynomial_eval`] runs.
    fn gbfv_polynomial_eval_tmp_bytes<R, A, M, T>(
        module: &Module<Self>,
        res_infos: &R,
        x_infos: &A,
        poly: &GBFVPolynomialPrepared<Self>,
        ptxt_mod_infos: &M,
        tsk: &T,
    ) -> usize
    where
        Module<Self>: GBFVLeftOperandPreparedFactory<Self> + GLWEShift<Self>,
        R: GLWEInfos,
        A: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
        T: GGLWEInfos,
    {
        gbfv_polynomial_eval_tmp_bytes_derived(module, res_infos, x_infos, poly, ptxt_mod_infos, tsk)
    }

    /// Default body: `gbfv_polynomial_eval_derived`, the powers by `gbfv_square` and
    /// `gbfv_mul`, the baby steps by `gbfv_mul_pt` and `gbfv_add_pt_assign`, and the
    /// giant steps by `gbfv_left_operand_prepare` and `gbfv_mul_prepared_assign`, scheduled by the
    /// core BSGS engine; with a precision drop, the giant-step products by
    /// `gbfv_mul_prepared` and `gbfv_mod_switch`, and the baby steps narrowed by
    /// `gbfv_mod_switch_assign`.
    fn gbfv_polynomial_eval<D, A, H>(
        module: &Module<Self>,
        res: &mut D,
        x: &A,
        poly: &GBFVPolynomialPrepared<Self>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Module<Self>: GBFVCiphertextAlloc<Self>
            + GBFVLeftOperandPreparedFactory<Self>
            + GLWEZero<Self>
            + GLWEShift<Self>
            + GLWEPolynomialEvaluation<Self>,
        GBFVCiphertextOwned<Self>: GLWEToBackendMut<Self> + GLWEToBackendRef<Self>,
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        H: GetTensorKey<Self> + GGLWEInfos,
    {
        gbfv_polynomial_eval_derived(module, res, x, poly, ptxt_mod, tsk, scratch)
    }
}

/// Selects the derived implementation of `GBFVPolynomialEvaluationImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_polynomial_evaluation_derived_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVPolynomialEvaluationImpl for $be {}
    };
}
pub use crate::impl_gbfv_polynomial_evaluation_derived_full;
