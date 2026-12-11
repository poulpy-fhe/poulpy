//! The GBFV plaintext scaled onto the torus as the addend of a ciphertext.

use std::fmt;

use poulpy_core::{
    ComponentNoise, GLWEPlaintextBytesOf, ScratchArenaTakeGLWEPlaintext,
    layouts::{
        Base2K, Degree, GLWE, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextViewMut, GLWEToBackendMut,
        GLWEToBackendRef, LWEInfos, ModuleCoreAlloc, Rank, Statement, TorusPrecision,
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use super::{GBFVInfos, GBFVPlaintextModulusId, GBFVPlaintextModulusPreparedInfos, sealed};

/// A GBFV plaintext scaled onto the torus as the addend of the ciphertexts of one layout
/// under the plaintext modulus `t`.
///
/// It holds the message `round_k(pt tau)` of the plaintext `pt`, the product by the inverse
/// `tau` of `t` that encryption adds to a zero encryption, at the degree, `base2k` and
/// precision `k` of the ciphertext layout the plaintext modulus was prepared for, and it
/// records `t`. An addition reads it as it is, limb by limb.
///
/// Allocated by
/// [`gbfv_plaintext_scaled_alloc_from_infos`](GBFVPlaintextScaledAlloc::gbfv_plaintext_scaled_alloc_from_infos)
/// without a plaintext, and filled on the backend by
/// [`gbfv_scale_pt`](crate::api::GBFVAddOps::gbfv_scale_pt).
/// [`GBFVPlaintextScaledViewMut`] is the same plaintext carved from an arena.
pub struct GBFVPlaintextScaled<BE: Backend> {
    ptxt_mod_id: Option<GBFVPlaintextModulusId>,
    inner: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
}

/// A [`GBFVPlaintextScaled`] carved from a [`ScratchArena`], for a message scaled and read
/// within one call.
pub struct GBFVPlaintextScaledViewMut<'a, BE: Backend> {
    ptxt_mod_id: Option<GBFVPlaintextModulusId>,
    inner: GLWEPlaintextViewMut<'a, BE>,
}

/// A scaled plaintext read on the backend: its layout, the plaintext modulus it records and its
/// torus plaintext. Implemented for [`GBFVPlaintextScaled`] and [`GBFVPlaintextScaledViewMut`]
/// only, so neither a plain GLWE plaintext nor a ciphertext passes for one.
pub trait GBFVPlaintextScaledToBackendRef<BE: Backend>: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos {}

/// A scaled plaintext written on the backend, which records the plaintext modulus of its
/// scaling: [`GBFVPlaintextScaled`] and [`GBFVPlaintextScaledViewMut`].
pub trait GBFVPlaintextScaledToBackendMut<BE: Backend>:
    GBFVPlaintextScaledToBackendRef<BE> + GLWEToBackendMut<BE> + sealed::RecordPtxtMod
{
}

impl<BE: Backend> GBFVPlaintextScaled<BE> {
    /// The scaled plaintext of the ciphertext layout of `infos`, holding none yet.
    pub(crate) fn alloc_from_infos<M, A>(module: &M, infos: &A) -> Self
    where
        M: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        Self {
            ptxt_mod_id: None,
            inner: module.glwe_plaintext_alloc_from_infos(&infos.scaled_layout()),
        }
    }
}

/// Allocates [`GBFVPlaintextScaled`]s on a [`Module`].
pub trait GBFVPlaintextScaledAlloc<BE: Backend>:
    Sized + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc
{
    /// The scaled plaintext of the ciphertext layout of `infos`, a plaintext modulus prepared
    /// or its layout, holding none yet: the addition refuses it until it is scaled.
    fn gbfv_plaintext_scaled_alloc_from_infos<A>(&self, infos: &A) -> GBFVPlaintextScaled<BE>
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPlaintextScaled::alloc_from_infos(self, infos)
    }
}

impl<BE: Backend> GBFVPlaintextScaledAlloc<BE> for Module<BE> where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
{
}

/// Sizes [`GBFVPlaintextScaled`]s on a [`Module`].
pub trait GBFVPlaintextScaledBytesOf<BE: Backend>: GLWEPlaintextBytesOf<BE> {
    fn gbfv_plaintext_scaled_bytes_of_from_infos<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        self.glwe_plaintext_bytes_of_from_infos(&infos.scaled_layout())
    }
}

impl<BE: Backend> GBFVPlaintextScaledBytesOf<BE> for Module<BE> {}

/// Carves [`GBFVPlaintextScaledViewMut`] workspaces from a [`ScratchArena`].
pub trait ScratchArenaTakeGBFVPlaintextScaled<'a, BE: Backend>: Sized {
    /// Carves the scaled plaintext of the ciphertext layout of `infos`, a plaintext modulus
    /// prepared or its layout, sized as
    /// [`gbfv_plaintext_scaled_bytes_of_from_infos`](GBFVPlaintextScaledBytesOf::gbfv_plaintext_scaled_bytes_of_from_infos),
    /// holding none yet.
    fn take_gbfv_plaintext_scaled_scratch<A>(self, infos: &A) -> (GBFVPlaintextScaledViewMut<'a, BE>, Self)
    where
        BE: 'a,
        A: GBFVPlaintextModulusPreparedInfos;
}

impl<'a, BE: Backend + 'a> ScratchArenaTakeGBFVPlaintextScaled<'a, BE> for ScratchArena<'a, BE> {
    fn take_gbfv_plaintext_scaled_scratch<A>(self, infos: &A) -> (GBFVPlaintextScaledViewMut<'a, BE>, Self)
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let (inner, scratch) = self.take_glwe_plaintext_scratch(&infos.scaled_layout());
        (
            GBFVPlaintextScaledViewMut {
                ptxt_mod_id: None,
                inner,
            },
            scratch,
        )
    }
}

macro_rules! impl_plaintext_scaled {
    ($($ty:ident$(<$lt:lifetime>)?),+) => {$(
        impl<$($lt,)? BE: Backend> GBFVInfos for $ty<$($lt,)? BE> {
            /// The plaintext modulus the plaintext is scaled by the inverse of, once scaled.
            fn ptxt_mod_id(&self) -> Option<GBFVPlaintextModulusId> {
                self.ptxt_mod_id
            }
        }

        impl<$($lt,)? BE: Backend> sealed::RecordPtxtMod for $ty<$($lt,)? BE> {
            fn record_ptxt_mod_id(&mut self, id: GBFVPlaintextModulusId) {
                self.ptxt_mod_id = Some(id);
            }
        }

        impl<$($lt,)? BE: Backend> LWEInfos for $ty<$($lt,)? BE> {
            fn n(&self) -> Degree {
                self.inner.n()
            }

            fn base2k(&self) -> Base2K {
                self.inner.base2k()
            }

            fn max_size(&self) -> usize {
                self.inner.max_size()
            }

            fn k(&self) -> TorusPrecision {
                self.inner.k()
            }
        }

        impl<$($lt,)? BE: Backend> GLWEInfos for $ty<$($lt,)? BE> {
            fn rank(&self) -> Rank {
                Rank(0)
            }
        }

        // The core additions and products read the scaled plaintext where it is, and the scaling
        // writes it there.
        impl<$($lt,)? BE: Backend> GLWEToBackendRef<BE> for $ty<$($lt,)? BE> {
            fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
                GLWEToBackendRef::<BE>::to_backend_ref(&self.inner)
            }
        }

        impl<$($lt,)? BE: Backend> GLWEToBackendMut<BE> for $ty<$($lt,)? BE> {
            fn to_backend_mut(&mut self) -> GLWE<BE::BufMut<'_>, BE::ZnxWord> {
                GLWEToBackendMut::<BE>::to_backend_mut(&mut self.inner)
            }

            fn set_canonical(&mut self, canonical: bool) {
                GLWEToBackendMut::<BE>::set_canonical(&mut self.inner, canonical)
            }

            fn set_noise(&mut self, metadata: Option<ComponentNoise>) {
                GLWEToBackendMut::<BE>::set_noise(&mut self.inner, metadata)
            }

            fn set_statement(&mut self, statement: Option<Statement>) {
                GLWEToBackendMut::<BE>::set_statement(&mut self.inner, statement)
            }
        }

        impl<$($lt,)? BE: Backend> GBFVPlaintextScaledToBackendRef<BE> for $ty<$($lt,)? BE> {}

        impl<$($lt,)? BE: Backend> GBFVPlaintextScaledToBackendMut<BE> for $ty<$($lt,)? BE> {}

        impl<$($lt,)? BE: Backend> fmt::Debug for $ty<$($lt,)? BE> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($ty))
                    .field("n", &self.n().as_usize())
                    .field("base2k", &self.base2k().as_usize())
                    .field("k", &self.k().as_usize())
                    .field("ptxt_mod_id", &self.ptxt_mod_id)
                    .finish()
            }
        }
    )+};
}

impl_plaintext_scaled!(GBFVPlaintextScaled, GBFVPlaintextScaledViewMut<'a>);
