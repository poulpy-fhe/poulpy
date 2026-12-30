use crate::CKKSResult as Result;

use poulpy_core::layouts::{
    GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey,
    prepared::GLWEAutomorphismKeyPreparedBackendRef,
};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard};

use crate::{
    CKKSCtBounds, SetCKKSInfos,
    oep::derived::rotate::{
        ckks_rotate_assign_derived, ckks_rotate_into_derived, ckks_rotate_into_tmp_bytes_derived, ckks_rotate_tmp_bytes_derived,
    },
};

/// Backend contract of [`CKKSRotateOps`](crate::api::CKKSRotateOps).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait CKKSRotateImpl<Rg: Ring = Standard>: Backend + super::CKKSCopyImpl<Rg> {
    /// Scratch bound of [`Self::ckks_rotate_with_key_assign`] and a keyed
    /// rotation between identical operand layouts. May report less than the
    /// reference, never less than the body takes.
    fn ckks_rotate_with_key_tmp_bytes<C: CKKSCtBounds, K: GGLWEInfos>(
        module: &Module<Self>,
        ct_infos: &C,
        key_infos: &K,
    ) -> usize;

    /// Scratch bound of the keyed out-of-place rotation for the two operand layouts.
    fn ckks_rotate_with_key_into_tmp_bytes<Dst: CKKSCtBounds, Src: CKKSCtBounds, K: GGLWEInfos>(
        module: &Module<Self>,
        dst: &Dst,
        src: &Src,
        key: &K,
    ) -> usize;

    /// Hook without an API twin. Reproduces
    /// [`ckks_rotate_with_key_into_reference`](crate::reference::rotate::CKKSRotateReference::ckks_rotate_with_key_into_reference)
    /// bit for bit, within [`Self::ckks_rotate_with_key_into_tmp_bytes`]; free in kernels and scratch use. The caller hands
    /// the automorphism key it looked up, and the hook stamps the output metadata as the reference does.
    fn ckks_rotate_with_key_into<Dst, Src>(
        module: &Module<Self>,
        dst: &mut Dst,
        src: &Src,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<Self, Rg> + GLWEInfos + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<Self, Rg> + GLWEInfos + CKKSCtBounds;

    /// Hook without an API twin. Reproduces
    /// [`ckks_rotate_with_key_assign_reference`](crate::reference::rotate::CKKSRotateReference::ckks_rotate_with_key_assign_reference)
    /// bit for bit, within [`Self::ckks_rotate_with_key_tmp_bytes`]; free in kernels and scratch use. The caller hands
    /// the automorphism key it looked up, and the hook stamps the output metadata as the reference does.
    fn ckks_rotate_with_key_assign<Dst>(
        module: &Module<Self>,
        dst: &mut Dst,
        key: &GLWEAutomorphismKeyPreparedBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<Self, Rg> + GLWEInfos + CKKSCtBounds + SetCKKSInfos;

    /// Default body: `ckks_rotate_tmp_bytes_derived`, the larger of [`Self::ckks_rotate_with_key_tmp_bytes`] and the
    /// selected `ckks_copy_tmp_bytes` of `ct_infos` onto itself, the copy serving the identity shift. Bounds
    /// [`Self::ckks_rotate_assign`] by the maximum over the key layouts in use.
    fn ckks_rotate_tmp_bytes<C: CKKSCtBounds, K: GGLWEInfos>(module: &Module<Self>, ct_infos: &C, key_infos: &K) -> usize {
        ckks_rotate_tmp_bytes_derived(module, ct_infos, key_infos)
    }

    /// Default body: `ckks_rotate_into_tmp_bytes_derived`, the maximum of the
    /// selected keyed out-of-place rotation and the selected identity copy.
    fn ckks_rotate_into_tmp_bytes<Dst: CKKSCtBounds, Src: CKKSCtBounds, K: GGLWEInfos>(
        module: &Module<Self>,
        dst: &Dst,
        src: &Src,
        key: &K,
    ) -> usize {
        ckks_rotate_into_tmp_bytes_derived(module, dst, src, key)
    }

    /// Default body: `ckks_rotate_into_derived`. A shift whose Galois element `ckks_galois_element(k)` is `1` (a
    /// multiple of the slot count) is the selected `ckks_copy` then the noise record cleared, with no key lookup. Any
    /// other shift uses [`Self::ckks_rotate_with_key_into`] at the input width required by the
    /// source layout and destination precision. Narrowing requires equal radices. For a change
    /// of radix check the scratch bound for the operand pair before writing. If the direct key is missing, resolve the binary
    /// steps in [`CKKSRotateOps`](crate::api::CKKSRotateOps) order and check scratch before writing.
    /// The first step uses [`Self::ckks_rotate_with_key_into`] and subsequent steps use
    /// [`Self::ckks_rotate_with_key_assign`] at the output width.
    fn ckks_rotate_into<Dst, Src, H>(
        module: &Module<Self>,
        k: i64,
        dst: &mut Dst,
        src: &Src,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        H: GetAutomorphismKey<Self, Rg>,
        Dst: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendRef<Self, Rg> + CKKSCtBounds,
    {
        ckks_rotate_into_derived(module, k, dst, src, keys, scratch)
    }

    /// Default body: `ckks_rotate_assign_derived`. A shift whose Galois element is `1` clears the noise record and does
    /// nothing else. Other shifts use the same key selection as [`Self::ckks_rotate_into`], with
    /// [`Self::ckks_rotate_with_key_assign`] at `dst.k()` for every step.
    fn ckks_rotate_assign<Dst, H>(
        module: &Module<Self>,
        k: i64,
        dst: &mut Dst,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        H: GetAutomorphismKey<Self, Rg>,
        Dst: GLWEToBackendMut<Self, Rg> + CKKSCtBounds + SetCKKSInfos,
    {
        ckks_rotate_assign_derived(module, k, dst, keys, scratch)
    }
}

poulpy_core::reference_family! {
    /// Selects the reference implementation of `CKKSRotateImpl` for `$be`.
    crate::impl_ckks_rotate_reference_full<Rg>
    [
        + crate::oep::CKKSRoundImpl<Rg> + poulpy_core::oep::GLWEShiftImpl<Rg> + poulpy_core::oep::AutomorphismImpl<Rg>
    ]
    ($be:ty, $ring:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSRotateImpl<$ring> for $be {
            fn ckks_rotate_with_key_tmp_bytes<C: $crate::CKKSCtBounds, K: ::poulpy_core::layouts::GGLWEInfos>(
                module: &::poulpy_hal::layouts::Module<Self>,
                ct_infos: &C,
                key_infos: &K,
            ) -> usize {
                $crate::reference::rotate::CKKSRotateReference::<Self, $ring>::ckks_rotate_with_key_tmp_bytes_reference(
                    module, ct_infos, key_infos,
                )
            }

            fn ckks_rotate_with_key_into_tmp_bytes<
                Dst: $crate::CKKSCtBounds,
                Src: $crate::CKKSCtBounds,
                K: ::poulpy_core::layouts::GGLWEInfos,
            >(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &Dst,
                src: &Src,
                key: &K,
            ) -> usize {
                $crate::reference::rotate::CKKSRotateReference::<Self, $ring>::ckks_rotate_with_key_into_tmp_bytes_reference(
                    module, dst, src, key,
                )
            }

            fn ckks_rotate_with_key_into<Dst, Src>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut Dst,
                src: &Src,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, Self, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                Dst: ::poulpy_core::layouts::GLWEToBackendMut<Self, $ring>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::CKKSCtBounds
                    + $crate::SetCKKSInfos,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<Self, $ring>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::CKKSCtBounds,
            {
                $crate::reference::rotate::CKKSRotateReference::<Self, $ring>::ckks_rotate_with_key_into_reference(
                    module, dst, src, key, scratch,
                )
            }

            fn ckks_rotate_with_key_assign<Dst>(
                module: &::poulpy_hal::layouts::Module<Self>,
                dst: &mut Dst,
                key: &::poulpy_core::layouts::prepared::GLWEAutomorphismKeyPreparedBackendRef<'_, Self, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, Self>,
            ) -> $crate::CKKSResult<()>
            where
                Dst: ::poulpy_core::layouts::GLWEToBackendMut<Self, $ring>
                    + ::poulpy_core::layouts::GLWEInfos
                    + $crate::CKKSCtBounds
                    + $crate::SetCKKSInfos,
            {
                $crate::reference::rotate::CKKSRotateReference::<Self, $ring>::ckks_rotate_with_key_assign_reference(
                    module, dst, key, scratch,
                )
            }
        }
    };
}
