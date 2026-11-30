//! The GBFV plaintext scaled onto the torus as the addend of a ciphertext.

use std::{fmt, sync::Arc};

use poulpy_core::{
    GLWEPlaintextBytesOf,
    layouts::{
        Base2K, Degree, GLWE, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWEToBackendRef, LWEInfos, ModuleCoreAlloc, Rank,
        TorusPrecision,
    },
};
use poulpy_hal::layouts::{Backend, Module};

use super::{GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPreparedInfos};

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
/// [`gbfv_plaintext_scale`](crate::api::GBFVAddOps::gbfv_plaintext_scale).
pub struct GBFVPlaintextScaled<BE: Backend> {
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    inner: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
}

impl<BE: Backend> fmt::Debug for GBFVPlaintextScaled<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVPlaintextScaled")
            .field("n", &self.n().as_usize())
            .field("base2k", &self.base2k().as_usize())
            .field("k", &self.k().as_usize())
            .field("ptxt_mod", &self.ptxt_mod.as_deref())
            .finish()
    }
}

impl<BE: Backend> GBFVPlaintextScaled<BE> {
    /// The scaled plaintext of the ciphertext layout of `infos`, holding none yet.
    pub(crate) fn alloc_from_infos<M, A>(module: &M, infos: &A) -> Self
    where
        M: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        Self {
            ptxt_mod: None,
            inner: module.glwe_plaintext_alloc_from_infos(&infos.scaled_layout()),
        }
    }

    /// Records `t` once the plaintext holds a message scaled by its inverse.
    pub(crate) fn set_ptxt_mod(&mut self, ptxt_mod: Arc<GBFVPlaintextModulus>) {
        self.ptxt_mod = Some(ptxt_mod);
    }

    /// The torus plaintext, for the scaling to write.
    pub(crate) fn inner_mut(&mut self) -> &mut GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> {
        &mut self.inner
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

impl<BE: Backend> GBFVInfos for GBFVPlaintextScaled<BE> {
    /// The plaintext modulus the plaintext is scaled by the inverse of, once scaled.
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }
}

impl<BE: Backend> LWEInfos for GBFVPlaintextScaled<BE> {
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

impl<BE: Backend> GLWEInfos for GBFVPlaintextScaled<BE> {
    fn rank(&self) -> Rank {
        Rank(0)
    }
}

// The core additions read the scaled plaintext where it is.
impl<BE: Backend> GLWEToBackendRef<BE> for GBFVPlaintextScaled<BE> {
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
        GLWEToBackendRef::<BE>::to_backend_ref(&self.inner)
    }
}
