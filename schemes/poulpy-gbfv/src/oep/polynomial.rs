use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    GLWEMulConst, GLWEShift, GLWEZero,
    api::GLWEPolynomialEvaluation,
    layouts::{
        GGLWEInfos, GLWEInfos, GLWEPlaintextAlloc, GLWEToBackendMut, GLWEToBackendRef, GetTensorKey, ModuleCoreAlloc, Parity,
    },
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::{GBFVCiphertextPreparedFactory, GBFVPlaintextPreparedFactory, GBFVPlaintextScaledFactory},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextAlloc, GBFVPlaintextModulusPrepared,
        GBFVPlaintextToBackendRef, GBFVPolynomialPrepared, SetGBFVInfos,
    },
    oep::{
        GBFVAddImpl, GBFVModSwitchImpl, GBFVMulImpl,
        derived::polynomial::{
            gbfv_polynomial_evaluate_derived, gbfv_polynomial_evaluate_tmp_bytes_derived, gbfv_polynomial_prepare_host_derived,
            gbfv_polynomial_prepare_host_tmp_bytes_derived,
        },
    },
};

/// Backend contract of [`GBFVPolynomialOps`](crate::api::GBFVPolynomialOps): a composition of
/// GBFV operations, so every method is derived and a backend takes them all with
/// [`impl_gbfv_polynomial_derived_full!`](crate::impl_gbfv_polynomial_derived_full). The
/// defaults dispatch every operation they compose through the selected backend.
///
/// # Safety
/// Implementations reproduce the default bodies bit for bit, report for each `_tmp_bytes`
/// query a bound that covers the body, and refuse as the default does. The memory, layout,
/// synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVPolynomialImpl: GBFVMulImpl + GBFVAddImpl + GBFVModSwitchImpl {
    /// Default body: `gbfv_polynomial_prepare_host_tmp_bytes_derived`, the largest query of the
    /// operations [`Self::gbfv_polynomial_prepare_host`] runs.
    fn gbfv_polynomial_prepare_host_tmp_bytes(module: &Module<Self>, ptxt_mod: &GBFVPlaintextModulusPrepared<Self>) -> usize
    where
        Module<Self>: GLWEMulConst<Self>,
    {
        gbfv_polynomial_prepare_host_tmp_bytes_derived(module, ptxt_mod)
    }

    /// Default body: `gbfv_polynomial_prepare_host_derived`, which scales `el` with
    /// `gbfv_plaintext_scale`, multiplies its message by each coefficient with the core
    /// `glwe_mul_const`, and prepares the products with `gbfv_plaintext_scaled_prepare`.
    fn gbfv_polynomial_prepare_host<P>(
        module: &Module<Self>,
        coeffs: &[IBig],
        el: Option<&P>,
        parity: Parity,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<GBFVPolynomialPrepared<Self>>
    where
        P: GBFVPlaintextToBackendRef<Self>,
        Module<Self>: GBFVPlaintextAlloc<Self>
            + GBFVPlaintextPreparedFactory<Self>
            + GBFVPlaintextScaledFactory<Self>
            + GLWEPlaintextAlloc
            + ModuleCoreAlloc<OwnedBuf = Self::OwnedBuf, ZnxWord = Self::ZnxWord>
            + GLWEMulConst<Self>,
    {
        gbfv_polynomial_prepare_host_derived(module, coeffs, el, parity, ptxt_mod, scratch)
    }

    /// Default body: `gbfv_polynomial_evaluate_tmp_bytes_derived`, the copy of `x` and the
    /// powers the evaluation of `poly` stores beside the largest query of the operations
    /// [`Self::gbfv_polynomial_evaluate`] runs.
    fn gbfv_polynomial_evaluate_tmp_bytes<R, A, T>(
        module: &Module<Self>,
        res_infos: &R,
        x_infos: &A,
        poly: &GBFVPolynomialPrepared<Self>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &T,
    ) -> usize
    where
        Module<Self>: GBFVCiphertextPreparedFactory<Self> + GLWEShift<Self>,
        R: GLWEInfos,
        A: GLWEInfos,
        T: GGLWEInfos,
    {
        gbfv_polynomial_evaluate_tmp_bytes_derived(module, res_infos, x_infos, poly, ptxt_mod, tsk)
    }

    /// Default body: `gbfv_polynomial_evaluate_derived`, the powers by `gbfv_square_into` and
    /// `gbfv_mul_into`, the baby steps by `gbfv_mul_pt_into` and `gbfv_add_pt_assign`, and the
    /// giant steps by `gbfv_ciphertext_prepare` and `gbfv_mul_prepared_assign`, scheduled by the
    /// core BSGS engine; with a precision drop, the giant-step products by
    /// `gbfv_mul_prepared_into` and `gbfv_mod_switch_into`, and the baby steps narrowed by
    /// `gbfv_mod_switch_assign`.
    fn gbfv_polynomial_evaluate<D, A, H>(
        module: &Module<Self>,
        dst: &mut D,
        x: &A,
        poly: &GBFVPolynomialPrepared<Self>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Module<Self>: GBFVCiphertextAlloc<Self>
            + GBFVCiphertextPreparedFactory<Self>
            + GLWEZero<Self>
            + GLWEShift<Self>
            + GLWEPolynomialEvaluation<Self>,
        GBFVCiphertextOwned<Self>: GLWEToBackendMut<Self> + GLWEToBackendRef<Self>,
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        H: GetTensorKey<Self> + GGLWEInfos,
    {
        gbfv_polynomial_evaluate_derived(module, dst, x, poly, ptxt_mod, tsk, scratch)
    }
}

/// Selects the derived implementation of `GBFVPolynomialImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_polynomial_derived_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVPolynomialImpl for $be {}
    };
}
pub use crate::impl_gbfv_polynomial_derived_full;
