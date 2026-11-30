use anyhow::Result;
use poulpy_core::{
    GLWEShift, GLWEZero,
    api::GLWEPolynomialEvaluation,
    layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef},
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVLeftOperandPreparedFactory,
    layouts::{
        GBFVBootstrappingKeySource, GBFVBootstrappingKeysLayout, GBFVBootstrappingSetupPrepared, GBFVCiphertextAlloc,
        GBFVCiphertextOwned, GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef,
    },
    oep::{
        GBFVEncodingImpl, GBFVInnerProductImpl, GBFVLinearTransformationImpl, GBFVModSwitchImpl, GBFVPolynomialEvaluationImpl,
        GBFVScaledTraceImpl,
        derived::bootstrapping::{gbfv_bootstrap_derived, gbfv_bootstrap_tmp_bytes_derived},
    },
};

/// Backend contract of [`GBFVBootstrappingOps`](crate::api::GBFVBootstrappingOps).
///
/// Both methods are derived defaults composing the modulus switch, the linear transformations, the inner
/// product, the scaled trace and the polynomial evaluation through the selected backend;
/// [`impl_gbfv_bootstrapping_derived_full!`](crate::impl_gbfv_bootstrapping_derived_full)
/// selects them.
///
/// # Safety
/// An override reproduces the default bodies bit for bit, reports in
/// [`Self::gbfv_bootstrap_tmp_bytes`] a bound that covers its body, and refuses as the
/// defaults do. The memory, layout, synchrony and aliasing rules of
/// `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVBootstrappingImpl:
    GBFVEncodingImpl
    + GBFVModSwitchImpl
    + GBFVLinearTransformationImpl
    + GBFVInnerProductImpl
    + GBFVScaledTraceImpl
    + GBFVPolynomialEvaluationImpl
{
    /// Default body: `gbfv_bootstrap_tmp_bytes_derived`, two ciphertexts carved at the setup's
    /// layout beside the largest query of the steps, the automorphism keys at each layout of
    /// `keys_layout`, and the modulus switches of the schedule.
    fn gbfv_bootstrap_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        Module<Self>: GBFVLeftOperandPreparedFactory<Self> + GLWEShift<Self>,
        R: GLWEInfos,
        A: GLWEInfos,
    {
        gbfv_bootstrap_tmp_bytes_derived(module, res_infos, a_infos, setup, keys_layout)
    }

    /// Default body: `gbfv_bootstrap_derived`, the checks of every step, then Magma's
    /// `RingBootstrapping` or `FieldBootstrapping`, as the variant of `setup`, on its precision
    /// schedule ([`GBFVBootstrappingSetupPrepared::levels`]) in `gbfv_bootstrap_steps`:
    /// [`GBFVModSwitchImpl::gbfv_mod_switch`] of the input to `leading_k` in the arena,
    /// the relabeling to `p`
    /// ([`GBFVBootstrappingModuli::switch_ptxt_mod`](crate::layouts::GBFVBootstrappingModuli::switch_ptxt_mod)),
    /// [`GBFVLinearTransformationImpl::gbfv_linear_transformation_eval`] for the leading SlotToCoeff stages (or,
    /// for a field setup without any, [`GBFVMulImpl::gbfv_mul_pt_assign`] by its multiplier),
    /// [`GBFVInnerProductImpl::gbfv_inner_product`] on the grid of `p^2` (ring) or `p` (field),
    /// [`GBFVScaledTraceImpl::gbfv_scaled_trace_assign`], the CoeffToSlot stages (or
    /// [`GBFVMulImpl::gbfv_mul_pt_assign`] by `beta^2`, `beta` for a field setup, without any),
    /// the switch to `t^2` (ring) or `t` (field),
    /// [`GBFVPolynomialEvaluationImpl::gbfv_polynomial_eval`] of the digit removal or lookup table
    /// polynomial and, for a ring setup, the
    /// switch to `p`, the deferred SlotToCoeff stages and the switch to `t`, each step written at
    /// its precision of the schedule, [`GBFVModSwitchImpl::gbfv_mod_switch`] to `poly_k`
    /// before the polynomial when the precision differs, and the last step into `res`.
    ///
    /// [`GBFVMulImpl::gbfv_mul_pt_assign`]: crate::oep::GBFVMulImpl::gbfv_mul_pt_assign
    fn gbfv_bootstrap<D, A, K>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        keys: &K,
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
        K: GBFVBootstrappingKeySource<Self>,
    {
        gbfv_bootstrap_derived(module, res, a, setup, keys, scratch)
    }
}

/// Selects the derived bootstrapping of `GBFVBootstrappingImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_bootstrapping_derived_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVBootstrappingImpl for $be {}
    };
}
pub use crate::impl_gbfv_bootstrapping_derived_full;
