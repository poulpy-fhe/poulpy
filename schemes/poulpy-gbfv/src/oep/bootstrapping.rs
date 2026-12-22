use anyhow::Result;
use poulpy_core::layouts::GLWEInfos;
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    layouts::{
        GBFVBootstrappingContextPrepared, GBFVBootstrappingKeySource, GBFVBootstrappingKeysLayout, GBFVCiphertextToBackendMut,
        GBFVCiphertextToBackendRef, GBFVModRaisePrepared,
    },
    oep::GBFVEncodingImpl,
};

/// Backend contract of [`GBFVBootstrappingOps`](crate::api::GBFVBootstrappingOps).
///
/// The reference of the bootstrapping composes the modulus switch, the linear transformations,
/// the mod raise, the scaled trace, the product by a plaintext and the polynomial evaluation
/// through the selected backend; that of the mod raise composes the core key switch and the mod
/// up of [`GBFVModUpImpl`].
/// [`impl_gbfv_bootstrapping_reference_full!`](crate::impl_gbfv_bootstrapping_reference_full)
/// selects them. The encoding hooks are a supertrait because every method takes the prepared
/// context, which holds an encoder and so names the hooks' plans.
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
        context: &GBFVBootstrappingContextPrepared<Self>,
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
        context: &GBFVBootstrappingContextPrepared<Self>,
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
        context: &GBFVBootstrappingContextPrepared<Self>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_mod_raise_reference`](crate::reference::bootstrapping::GBFVModRaiseReference::gbfv_mod_raise_reference)
    /// bit for bit, within [`Self::gbfv_mod_raise_tmp_bytes`].
    fn gbfv_mod_raise<D, A, K>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        context: &GBFVBootstrappingContextPrepared<Self>,
        keys: &K,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>,
        K: GBFVBootstrappingKeySource<Self>;
}

/// Selects the reference implementation of `GBFVBootstrappingImpl` for `$be`. The backend also
/// implements [`GBFVModUpImpl`], the mod up its mod raise runs.
#[macro_export]
macro_rules! impl_gbfv_bootstrapping_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVBootstrappingImpl for $be {
            fn gbfv_bootstrap_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                context: &$crate::layouts::GBFVBootstrappingContextPrepared<Self>,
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
                    context,
                    keys_layout,
                )
            }

            fn gbfv_bootstrap<D, A, K>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                context: &$crate::layouts::GBFVBootstrappingContextPrepared<Self>,
                keys: &K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                K: $crate::layouts::GBFVBootstrappingKeySource<Self>,
            {
                $crate::reference::bootstrapping::GBFVBootstrappingReference::gbfv_bootstrap_reference(
                    module, res, a, context, keys, scratch,
                )
            }

            fn gbfv_mod_raise_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                context: &$crate::layouts::GBFVBootstrappingContextPrepared<Self>,
                keys_layout: &$crate::layouts::GBFVBootstrappingKeysLayout,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::bootstrapping::GBFVModRaiseReference::gbfv_mod_raise_tmp_bytes_reference(
                    module,
                    res_infos,
                    a_infos,
                    context,
                    keys_layout,
                )
            }

            fn gbfv_mod_raise<D, A, K>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                context: &$crate::layouts::GBFVBootstrappingContextPrepared<Self>,
                keys: &K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
                K: $crate::layouts::GBFVBootstrappingKeySource<Self>,
            {
                $crate::reference::bootstrapping::GBFVModRaiseReference::gbfv_mod_raise_reference(
                    module, res, a, context, keys, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_bootstrapping_reference_full;

/// The mod up of the mod raise of bootstrapping
/// ([`GBFVBootstrappingOps::gbfv_mod_raise`](crate::api::GBFVBootstrappingOps::gbfv_mod_raise)),
/// a backend seam with no public operation, as ModUp is of the CKKS mod raise: the rounding of a
/// GBFV ciphertext to the grid `(1 / M) Z` of an integer modulus `M`, a modulus switch to `M`
/// followed by a scaling back to the ciphertext precision.
///
/// Every coefficient `x` of the ciphertext, on the torus, becomes `round(M x) / M`, rounded to the
/// precision of the destination. A ciphertext of phase `c_0 + c_1 s = m / p + e` becomes one of
/// phase `(p m + e') / M` modulo 1 under `M = p^2` (or `(m + e') / M` under `M = p`): the rounding
/// errors of the coefficients, times the secret, form `e'`, and the multiple of `M` that
/// `M (c_0 + c_1 s)` carries becomes an integer and disappears modulo 1. So `e'` is small when the
/// secret is sparse, the reason for the sparse-secret encapsulation around it. The result records
/// `M`, canonical and with no noise estimate.
///
/// The rounding is two core products by the constants of
/// [`GBFVModRaisePrepared`], whose reference derives the
/// result: at a tie of `M x`, `x` is its centred representative. The products accumulate digit
/// products as every GBFV product does, so the ciphertext's `base2k` keeps them exact on the
/// backend (`Module::max_base2k`). It refuses, before writing, a ciphertext that records no
/// plaintext modulus or is of another `base2k` than the mod raise's, a destination and a
/// ciphertext that differ in degree, `base2k` or rank or exceed the module degree, a destination
/// below the backend's minimum degree or more precise than the mod raise's precision, and an
/// arena below [`Self::gbfv_mod_up_tmp_bytes`].
/// [`impl_gbfv_mod_up_reference_full!`](crate::impl_gbfv_mod_up_reference_full) selects the
/// reference.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVModUpImpl: Backend<ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_mod_up`]; may report less than the reference, never
    /// less than the body takes.
    fn gbfv_mod_up_tmp_bytes<R, A>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        mod_raise: &GBFVModRaisePrepared<Self>,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`gbfv_mod_up_reference`](crate::reference::bootstrapping::GBFVModUpReference::gbfv_mod_up_reference)
    /// bit for bit, within [`Self::gbfv_mod_up_tmp_bytes`].
    fn gbfv_mod_up<D, A>(
        module: &Module<Self>,
        res: &mut D,
        a: &A,
        mod_raise: &GBFVModRaisePrepared<Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<Self>,
        A: GBFVCiphertextToBackendRef<Self>;
}

/// Selects the reference implementation of `GBFVModUpImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_mod_up_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVModUpImpl for $be {
            fn gbfv_mod_up_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res_infos: &R,
                a_infos: &A,
                mod_raise: &$crate::layouts::GBFVModRaisePrepared<Self>,
            ) -> usize
            where
                R: ::poulpy_core::layouts::GLWEInfos,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::bootstrapping::GBFVModUpReference::gbfv_mod_up_tmp_bytes_reference(
                    module, res_infos, a_infos, mod_raise,
                )
            }

            fn gbfv_mod_up<D, A>(
                module: &::poulpy_hal::layouts::Module<Self>,
                res: &mut D,
                a: &A,
                mod_raise: &$crate::layouts::GBFVModRaisePrepared<Self>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                D: $crate::layouts::GBFVCiphertextToBackendMut<Self>,
                A: $crate::layouts::GBFVCiphertextToBackendRef<Self>,
            {
                $crate::reference::bootstrapping::GBFVModUpReference::gbfv_mod_up_reference(module, res, a, mod_raise, scratch)
            }
        }
    };
}
pub use crate::impl_gbfv_mod_up_reference_full;
