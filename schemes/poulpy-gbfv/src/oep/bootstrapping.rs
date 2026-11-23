use anyhow::Result;
use poulpy_core::{
    GLWEShift, GLWEZero,
    api::GLWEPolynomialEvaluation,
    layouts::{GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, TorusPrecision},
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVCiphertextPreparedFactory,
    layouts::{
        GBFVBootstrappingKeys, GBFVBootstrappingKeysLayout, GBFVBootstrappingSetupPrepared, GBFVCiphertextAlloc,
        GBFVCiphertextOwned, GBFVInfos, SetGBFVInfos,
    },
    oep::{
        GBFVEncodingImpl, GBFVInnerProductImpl, GBFVLinearMapImpl, GBFVModSwitchImpl, GBFVMulImpl, GBFVPolynomialImpl,
        GBFVPtxtModSwitchImpl, GBFVScaledTraceImpl,
        derived::bootstrapping::{gbfv_bootstrap_tmp_bytes_derived, gbfv_field_bootstrap_derived, gbfv_ring_bootstrap_derived},
    },
};

/// Backend contract of [`GBFVBootstrappingOps`](crate::api::GBFVBootstrappingOps).
///
/// Both methods are derived defaults composing the plaintext modulus switch, the modulus switch,
/// the linear maps, the inner product, the scaled trace, the product by a plaintext and the
/// polynomial evaluation through the selected backend;
/// [`impl_gbfv_bootstrapping_derived_full!`](crate::impl_gbfv_bootstrapping_derived_full)
/// selects them.
///
/// # Safety
/// An override reproduces the default bodies bit for bit, reports in
/// [`Self::gbfv_ring_bootstrap_tmp_bytes`] a bound that covers its body, and refuses as the
/// defaults do. The memory, layout, synchrony and aliasing rules of
/// `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVBootstrappingImpl:
    GBFVEncodingImpl
    + GBFVPtxtModSwitchImpl
    + GBFVModSwitchImpl
    + GBFVLinearMapImpl
    + GBFVInnerProductImpl
    + GBFVScaledTraceImpl
    + GBFVMulImpl
    + GBFVPolynomialImpl
{
    /// Default body: `gbfv_bootstrap_tmp_bytes_derived`, the carved ciphertext beside the
    /// largest query of the steps, the automorphism keys at each layout of `keys_layout`; with a
    /// precision schedule, two carved ciphertexts at the setup's layout beside the largest step
    /// and the modulus switches of the schedule.
    fn gbfv_ring_bootstrap_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        sparse_k: TorusPrecision,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        Module<Self>: GBFVCiphertextPreparedFactory<Self> + GLWEShift<Self>,
        R: GLWEInfos,
        A: GLWEInfos,
    {
        gbfv_bootstrap_tmp_bytes_derived(module, res_infos, a_infos, setup, sparse_k, keys_layout)
    }

    /// Default body: `gbfv_ring_bootstrap_derived`, the checks of every step, then Magma's
    /// `RingBootstrapping`: [`GBFVPtxtModSwitchImpl::gbfv_switch_ptxt_mod_assign`] to `p`,
    /// [`GBFVLinearMapImpl::gbfv_linear_map_apply_into`] for the leading SlotToCoeff stages,
    /// [`GBFVInnerProductImpl::gbfv_inner_product`] on the grid of `p^2`,
    /// [`GBFVScaledTraceImpl::gbfv_scaled_trace_assign`], the CoeffToSlot stages (or
    /// [`GBFVMulImpl::gbfv_mul_pt_assign`] by `beta^2` without any), the switch to `t^2`,
    /// [`GBFVPolynomialImpl::gbfv_polynomial_evaluate`] of the digit removal polynomial, the
    /// switch to `p`, the deferred SlotToCoeff stages and the switch to `t`. With a precision
    /// schedule ([`GBFVBootstrappingSetupPrepared::levels`]), the body is
    /// `gbfv_bootstrap_leveled` after the same checks: [`GBFVModSwitchImpl::gbfv_mod_switch_into`]
    /// of the input to `leading_k` in the arena, then the same steps, each written at its
    /// precision of the schedule, [`GBFVModSwitchImpl::gbfv_mod_switch_into`] to `poly_k` before
    /// the polynomial when the precision differs, and the last step into `dst`.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_ring_bootstrap<D, A, K>(
        module: &Module<Self>,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        dst: &mut D,
        a: &mut A,
        sparse_k: TorusPrecision,
        keys: &K,
        keys_layout: &GBFVBootstrappingKeysLayout,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Module<Self>: GBFVCiphertextAlloc<Self>
            + GBFVCiphertextPreparedFactory<Self>
            + GLWEZero<Self>
            + GLWEShift<Self>
            + GLWEPolynomialEvaluation<Self>,
        GBFVCiphertextOwned<Self>: GLWEToBackendMut<Self> + GLWEToBackendRef<Self>,
        D: GLWEToBackendMut<Self> + GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        A: GLWEToBackendMut<Self> + GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        K: GBFVBootstrappingKeys<Self>,
    {
        gbfv_ring_bootstrap_derived(module, setup, dst, a, sparse_k, keys, keys_layout, scratch)
    }

    /// Default body: `gbfv_bootstrap_tmp_bytes_derived`, as [`Self::gbfv_ring_bootstrap_tmp_bytes`].
    fn gbfv_field_bootstrap_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        sparse_k: TorusPrecision,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        Module<Self>: GBFVCiphertextPreparedFactory<Self> + GLWEShift<Self>,
        R: GLWEInfos,
        A: GLWEInfos,
    {
        gbfv_bootstrap_tmp_bytes_derived(module, res_infos, a_infos, setup, sparse_k, keys_layout)
    }

    /// Default body: `gbfv_field_bootstrap_derived`, the checks of every step, then Magma's
    /// `FieldBootstrapping`: [`GBFVPtxtModSwitchImpl::gbfv_switch_ptxt_mod_assign`] to `p`, the
    /// SlotToCoeff stages (or [`GBFVMulImpl::gbfv_mul_pt_into`] by the multiplier without any),
    /// [`GBFVInnerProductImpl::gbfv_inner_product`] on the grid of `p`,
    /// [`GBFVScaledTraceImpl::gbfv_scaled_trace_assign`], the CoeffToSlot stages (or
    /// [`GBFVMulImpl::gbfv_mul_pt_assign`] by `beta` without any), the switch to `t` and
    /// [`GBFVPolynomialImpl::gbfv_polynomial_evaluate`] of the lookup table polynomial. With a
    /// precision schedule, the body is `gbfv_bootstrap_leveled`, as for
    /// [`Self::gbfv_ring_bootstrap`].
    #[allow(clippy::too_many_arguments)]
    fn gbfv_field_bootstrap<D, A, K>(
        module: &Module<Self>,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        dst: &mut D,
        a: &mut A,
        sparse_k: TorusPrecision,
        keys: &K,
        keys_layout: &GBFVBootstrappingKeysLayout,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Module<Self>: GBFVCiphertextAlloc<Self>
            + GBFVCiphertextPreparedFactory<Self>
            + GLWEZero<Self>
            + GLWEShift<Self>
            + GLWEPolynomialEvaluation<Self>,
        GBFVCiphertextOwned<Self>: GLWEToBackendMut<Self> + GLWEToBackendRef<Self>,
        D: GLWEToBackendMut<Self> + GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        A: GLWEToBackendMut<Self> + GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos + SetGBFVInfos,
        K: GBFVBootstrappingKeys<Self>,
    {
        gbfv_field_bootstrap_derived(module, setup, dst, a, sparse_k, keys, keys_layout, scratch)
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
