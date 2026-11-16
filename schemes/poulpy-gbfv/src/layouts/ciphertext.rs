//! The GBFV ciphertext: a GLWE ciphertext that records its plaintext modulus.

use std::{
    fmt,
    ops::{Deref, DerefMut},
    sync::Arc,
};

use poulpy_core::{
    ComponentNoise,
    layouts::{
        BSGSMeta, Base2K, Degree, GLWE, GLWEAlloc, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, ModuleCoreAlloc,
        Rank, SetBSGSMeta, TorusPrecision,
    },
};
use poulpy_hal::layouts::{Backend, Data, Module, ZnxWord};

use super::GBFVPlaintextModulus;

/// A GBFV ciphertext: a [`GLWE`] ciphertext of a message modulo the plaintext modulus `t`,
/// which it records.
///
/// Encryption sets `t`; a freshly allocated ciphertext has none, and decryption refuses it.
pub struct GBFVCiphertext<D: Data, W: ZnxWord> {
    inner: GLWE<D, W>,
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
}

/// Backend-owned GBFV ciphertext: the backend's buffer type and its coefficient word.
pub type GBFVCiphertextOwned<BE> = GBFVCiphertext<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;

/// The plaintext modulus a GBFV ciphertext records.
pub trait GBFVInfos {
    /// The plaintext modulus the ciphertext encrypts under, if it has been set.
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>>;
}

/// Sets the plaintext modulus a GBFV ciphertext records.
pub trait SetGBFVInfos: GBFVInfos {
    /// Records `ptxt_mod` as the plaintext modulus of the ciphertext. The data is unchanged.
    fn set_ptxt_mod(&mut self, ptxt_mod: Arc<GBFVPlaintextModulus>);
}

impl<D: Data, W: ZnxWord> GBFVInfos for GBFVCiphertext<D, W> {
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }
}

impl<D: Data, W: ZnxWord> SetGBFVInfos for GBFVCiphertext<D, W> {
    fn set_ptxt_mod(&mut self, ptxt_mod: Arc<GBFVPlaintextModulus>) {
        self.ptxt_mod = Some(ptxt_mod);
    }
}

impl<D: Data, W: ZnxWord> PartialEq for GBFVCiphertext<D, W>
where
    GLWE<D, W>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner && self.ptxt_mod == other.ptxt_mod
    }
}

impl<D: Data, W: ZnxWord> Eq for GBFVCiphertext<D, W> where GLWE<D, W>: Eq {}

impl<D: Data, W: ZnxWord> Deref for GBFVCiphertext<D, W> {
    type Target = GLWE<D, W>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<D: Data, W: ZnxWord> DerefMut for GBFVCiphertext<D, W> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<D: Data, W: ZnxWord> fmt::Debug for GBFVCiphertext<D, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVCiphertext")
            .field("n", &self.n().as_usize())
            .field("base2k", &self.base2k().as_usize())
            .field("k", &self.k().as_usize())
            .field("rank", &self.rank().as_usize())
            .field("ptxt_mod", &self.ptxt_mod.as_deref().map(GBFVPlaintextModulus::ptxt_mod))
            .finish()
    }
}

impl<D: Data, W: ZnxWord> LWEInfos for GBFVCiphertext<D, W> {
    fn noise(&self) -> Option<ComponentNoise> {
        self.inner.noise()
    }

    fn base2k(&self) -> Base2K {
        self.inner.base2k()
    }

    fn max_size(&self) -> usize {
        self.inner.max_size()
    }

    fn n(&self) -> Degree {
        self.inner.n()
    }

    fn k(&self) -> TorusPrecision {
        self.inner.k()
    }
}

impl<D: Data, W: ZnxWord> GLWEInfos for GBFVCiphertext<D, W> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<BE: Backend, D: Data> GLWEToBackendRef<BE> for GBFVCiphertext<D, BE::ZnxWord>
where
    GLWE<D, BE::ZnxWord>: GLWEToBackendRef<BE>,
{
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
        GLWEToBackendRef::to_backend_ref(&self.inner)
    }
}

impl<BE: Backend, D: Data> GLWEToBackendMut<BE> for GBFVCiphertext<D, BE::ZnxWord>
where
    GLWE<D, BE::ZnxWord>: GLWEToBackendMut<BE>,
{
    fn to_backend_mut(&mut self) -> GLWE<BE::BufMut<'_>, BE::ZnxWord> {
        GLWEToBackendMut::to_backend_mut(&mut self.inner)
    }

    fn set_canonical(&mut self, canonical: bool) {
        GLWEToBackendMut::<BE>::set_canonical(&mut self.inner, canonical);
    }

    fn set_noise(&mut self, metadata: Option<ComponentNoise>) {
        GLWEToBackendMut::<BE>::set_noise(&mut self.inner, metadata);
    }
}

/// Allocates [`GBFVCiphertext`]s on a [`Module`].
pub trait GBFVCiphertextAlloc<BE: Backend>: GLWEAlloc + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> {
    /// Allocates the zero ciphertext with the layout of `infos`, without a plaintext modulus.
    fn gbfv_ciphertext_alloc_from_infos<A: GLWEInfos>(&self, infos: &A) -> GBFVCiphertextOwned<BE> {
        GBFVCiphertext {
            inner: self.glwe_alloc_from_infos(infos),
            ptxt_mod: None,
        }
    }
}

impl<BE: Backend> GBFVCiphertextAlloc<BE> for Module<BE> where
    Module<BE>: GLWEAlloc + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
{
}

// The core BSGS engine bounds its values by the CKKS precision metadata but neither reads nor
// writes it. A GBFV ciphertext carries no scale: it reports its precision `k` as its budget
// and no scale bits, and ignores writes.
impl<D: Data, W: ZnxWord> BSGSMeta for GBFVCiphertext<D, W> {
    fn bsgs_log_budget(&self) -> usize {
        self.inner.k().as_usize()
    }

    fn bsgs_log_delta(&self) -> usize {
        0
    }
}

impl<D: Data, W: ZnxWord> SetBSGSMeta for GBFVCiphertext<D, W> {
    fn set_bsgs_log_budget(&mut self, _log_budget: usize) {}

    fn set_bsgs_log_delta(&mut self, _log_delta: usize) {}
}
