use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    layouts::{
        GBFVBootstrappingKeySource, GBFVBootstrappingKeysLayout, GBFVBootstrappingSetupPrepared, GBFVCiphertextToBackendMut,
        GBFVCiphertextToBackendRef,
    },
    oep::GBFVEncodingImpl,
};

/// Backend contract of [`GBFVBootstrappingOps`](crate::api::GBFVBootstrappingOps).
///
/// The reference of the bootstrapping composes the modulus switch, the linear transformations,
/// the mod raise, the scaled trace, the product by a plaintext and the polynomial evaluation
/// through the selected backend; that of the mod raise composes the core key switch and the mod
/// up of [`GBFVModUpImpl`](crate::oep::GBFVModUpImpl).
/// [`impl_gbfv_bootstrapping_reference_full!`](crate::impl_gbfv_bootstrapping_reference_full)
/// selects them. The encoding hooks are a supertrait because every method takes the prepared
/// setup, which holds an encoder and so names the hooks' plans.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVBootstrappingImpl: GBFVEncodingImpl<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_bootstrap`]; may report less than the reference, never less
    /// than the body takes.
    fn gbfv_bootstrap_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_bootstrap_reference`](crate::reference::bootstrapping::GBFVBootstrappingReference::gbfv_bootstrap_reference)
    /// bit for bit, within [`Self::gbfv_bootstrap_tmp_bytes`].
    fn gbfv_bootstrap<D, A, K>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        keys: &K,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        K: GBFVBootstrappingKeySource<Self>;

    /// Scratch bound of [`Self::gbfv_mod_raise`]; may report less than the reference, never less
    /// than the body takes.
    fn gbfv_mod_raise_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_mod_raise_reference`](crate::reference::mod_raise::GBFVModRaiseReference::gbfv_mod_raise_reference)
    /// bit for bit, within [`Self::gbfv_mod_raise_tmp_bytes`].
    fn gbfv_mod_raise<D, A, K>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        setup: &GBFVBootstrappingSetupPrepared<Self>,
        keys: &K,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        K: GBFVBootstrappingKeySource<Self>;
}

/// Selects the reference implementation of `GBFVBootstrappingImpl` for `$be`. The backend also
/// implements [`GBFVModUpImpl`](crate::oep::GBFVModUpImpl), the mod up its mod raise runs.
#[macro_export]
macro_rules! impl_gbfv_bootstrapping_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVBootstrappingImpl for $be {
            fn gbfv_bootstrap_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                setup: &$crate::layouts::GBFVBootstrappingSetupPrepared<Self>,
                keys_layout: &$crate::layouts::GBFVBootstrappingKeysLayout,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::bootstrapping::GBFVBootstrappingReference::gbfv_bootstrap_tmp_bytes_reference(
                    module,
                    res_infos,
                    a_infos,
                    setup,
                    keys_layout,
                )
            }

            fn gbfv_bootstrap<D, A, K>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                setup: &$crate::layouts::GBFVBootstrappingSetupPrepared<Self>,
                keys: &K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                K: $crate::layouts::GBFVBootstrappingKeySource<Self>,
            {
                $crate::reference::bootstrapping::GBFVBootstrappingReference::gbfv_bootstrap_reference(
                    module, res, a, setup, keys, scratch,
                )
            }

            fn gbfv_mod_raise_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                setup: &$crate::layouts::GBFVBootstrappingSetupPrepared<Self>,
                keys_layout: &$crate::layouts::GBFVBootstrappingKeysLayout,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::mod_raise::GBFVModRaiseReference::gbfv_mod_raise_tmp_bytes_reference(
                    module,
                    res_infos,
                    a_infos,
                    setup,
                    keys_layout,
                )
            }

            fn gbfv_mod_raise<D, A, K>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                setup: &$crate::layouts::GBFVBootstrappingSetupPrepared<Self>,
                keys: &K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                K: $crate::layouts::GBFVBootstrappingKeySource<Self>,
            {
                $crate::reference::mod_raise::GBFVModRaiseReference::gbfv_mod_raise_reference(
                    module, res, a, setup, keys, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_bootstrapping_reference_full;
