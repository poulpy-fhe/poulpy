use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    layouts::{GBFVBootstrappingModuli, GBFVBootstrappingModulus, SetGBFVInfos},
    oep::GBFVEncodingImpl,
};

/// Backend contract of [`GBFVPtxtModSwitchOps`](crate::api::GBFVPtxtModSwitchOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit and refuse as the
/// reference does. The memory, layout, synchrony and aliasing rules of
/// `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVPtxtModSwitchImpl: Backend {
    /// Reproduces
    /// [`gbfv_switch_ptxt_mod_assign_reference`](crate::reference::ptxt_mod_switch::GBFVPtxtModSwitchReference::gbfv_switch_ptxt_mod_assign_reference)
    /// bit for bit.
    fn gbfv_switch_ptxt_mod_assign<D>(
        module: &Module<Self>,
        dst: &mut D,
        moduli: &GBFVBootstrappingModuli<Self>,
        target: GBFVBootstrappingModulus,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        Self: GBFVEncodingImpl;
}

/// Selects the reference implementation of `GBFVPtxtModSwitchImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_ptxt_mod_switch_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVPtxtModSwitchImpl for $be {
            fn gbfv_switch_ptxt_mod_assign<D>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut D,
                moduli: &$crate::layouts::GBFVBootstrappingModuli<Self>,
                target: $crate::layouts::GBFVBootstrappingModulus,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                Self: $crate::oep::GBFVEncodingImpl,
            {
                $crate::reference::ptxt_mod_switch::GBFVPtxtModSwitchReference::gbfv_switch_ptxt_mod_assign_reference(
                    module, dst, moduli, target,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_ptxt_mod_switch_reference_full;
