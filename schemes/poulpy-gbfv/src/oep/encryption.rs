#![allow(clippy::too_many_arguments)]

use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef};
use poulpy_hal::{
    layouts::{Backend, Module, ScratchArena, Standard},
    source::Source,
};

use crate::layouts::{
    GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, SetGBFVInfos,
};

/// Backend contract of [`GBFVEncryptOps`](crate::api::GBFVEncryptOps) and
/// [`GBFVDecryptOps`](crate::api::GBFVDecryptOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The
/// memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md`
/// apply.
pub unsafe trait GBFVEncryptionImpl: Backend<Ring = Standard, ZnxWord = i64> {
    /// Scratch bound of [`Self::gbfv_encrypt_sk`]; may report less than the reference, never
    /// less than the body takes.
    fn gbfv_encrypt_sk_tmp_bytes<C, P>(
        module: &Module<Self>,
        ct_infos: &C,
        pt_infos: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
    ) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos;

    /// Reproduces
    /// [`gbfv_encrypt_sk_reference`](crate::reference::encryption::GBFVEncryptionReference::gbfv_encrypt_sk_reference)
    /// bit for bit, within [`Self::gbfv_encrypt_sk_tmp_bytes`].
    fn gbfv_encrypt_sk<C, P, S>(
        module: &Module<Self>,
        ct: &mut C,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        C: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        P: GBFVPlaintextToBackendRef<Self>,
        S: GLWESecretPreparedToBackendRef<Self> + GLWEInfos;

    /// Scratch bound of [`Self::gbfv_decrypt`]; may report less than the reference, never less
    /// than the body takes.
    fn gbfv_decrypt_tmp_bytes<C>(module: &Module<Self>, ct_infos: &C, ptxt_mod: &GBFVPlaintextModulusPrepared<Self>) -> usize
    where
        C: GLWEInfos;

    /// Reproduces
    /// [`gbfv_decrypt_reference`](crate::reference::encryption::GBFVEncryptionReference::gbfv_decrypt_reference)
    /// bit for bit, within [`Self::gbfv_decrypt_tmp_bytes`].
    fn gbfv_decrypt<P, C, S>(
        module: &Module<Self>,
        pt: &mut P,
        ct: &C,
        ptxt_mod: &GBFVPlaintextModulusPrepared<Self>,
        sk: &S,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<Self>,
        C: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
        S: GLWESecretPreparedToBackendRef<Self> + GLWEInfos;
}

/// Selects the reference implementation of `GBFVEncryptionImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_encryption_reference_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVEncryptionImpl for $be {
            fn gbfv_encrypt_sk_tmp_bytes<C, P>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct_infos: &C,
                pt_infos: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
            ) -> usize
            where
                C: ::poulpy_core::layouts::GLWEInfos,
                P: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::encryption::GBFVEncryptionReference::gbfv_encrypt_sk_tmp_bytes_reference(
                    module, ct_infos, pt_infos, ptxt_mod,
                )
            }

            fn gbfv_encrypt_sk<C, P, S>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct: &mut C,
                pt: &P,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                sk: &S,
                source_xe: &mut ::poulpy_hal::source::Source,
                source_xa: &mut ::poulpy_hal::source::Source,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                C: ::poulpy_core::layouts::GLWEToBackendMut<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::SetGBFVInfos,
                P: $crate::layouts::GBFVPlaintextToBackendRef<Self>,
                S: ::poulpy_core::layouts::GLWESecretPreparedToBackendRef<Self> + ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::encryption::GBFVEncryptionReference::gbfv_encrypt_sk_reference(
                    module, ct, pt, ptxt_mod, sk, source_xe, source_xa, scratch,
                )
            }

            fn gbfv_decrypt_tmp_bytes<C>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct_infos: &C,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
            ) -> usize
            where
                C: ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::encryption::GBFVEncryptionReference::gbfv_decrypt_tmp_bytes_reference(
                    module, ct_infos, ptxt_mod,
                )
            }

            fn gbfv_decrypt<P, C, S>(
                module: &::poulpy_hal::layouts::Module<Self>,
                pt: &mut P,
                ct: &C,
                ptxt_mod: &$crate::layouts::GBFVPlaintextModulusPrepared<Self>,
                sk: &S,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::__private::anyhow::Result<()>
            where
                P: $crate::layouts::GBFVPlaintextToBackendMut<Self>,
                C: ::poulpy_core::layouts::GLWEToBackendRef<Self>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::layouts::GBFVInfos,
                S: ::poulpy_core::layouts::GLWESecretPreparedToBackendRef<Self> + ::poulpy_core::layouts::GLWEInfos,
            {
                $crate::reference::encryption::GBFVEncryptionReference::gbfv_decrypt_reference(
                    module, pt, ct, ptxt_mod, sk, scratch,
                )
            }
        }
    };
}
pub use crate::impl_gbfv_encryption_reference_full;
