//! The GBFV ciphertext: a GLWE ciphertext that records its plaintext modulus.

use std::{
    fmt,
    ops::{Deref, DerefMut},
    sync::Arc,
};

use poulpy_core::{
    ComponentNoise, ScratchArenaTakeGLWE,
    layouts::{
        BSGSMeta, Base2K, Degree, GLWE, GLWEAlloc, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GLWEViewMut,
        LWEInfos, ModuleCoreAlloc, Rank, SetBSGSMeta, TorusPrecision,
    },
};
use poulpy_hal::layouts::{Backend, Data, Module, ScratchArena, ZnxWord};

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

/// A GBFV ciphertext carved from a [`ScratchArena`]: core's scratch view of a GLWE ciphertext and
/// the plaintext modulus it records.
pub struct GBFVCiphertextViewMut<'a, BE: Backend> {
    inner: GLWEViewMut<'a, BE>,
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
}

impl<BE: Backend> fmt::Debug for GBFVCiphertextViewMut<'_, BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVCiphertextViewMut")
            .field("n", &self.n().as_usize())
            .field("base2k", &self.base2k().as_usize())
            .field("k", &self.k().as_usize())
            .field("rank", &self.rank().as_usize())
            .field("ptxt_mod", &self.ptxt_mod.as_deref().map(GBFVPlaintextModulus::ptxt_mod))
            .finish()
    }
}

impl<BE: Backend> GBFVInfos for GBFVCiphertextViewMut<'_, BE> {
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }
}

impl<BE: Backend> SetGBFVInfos for GBFVCiphertextViewMut<'_, BE> {
    fn set_ptxt_mod(&mut self, ptxt_mod: Arc<GBFVPlaintextModulus>) {
        self.ptxt_mod = Some(ptxt_mod);
    }
}

impl<BE: Backend> LWEInfos for GBFVCiphertextViewMut<'_, BE> {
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

/// Narrows or widens the precision of the ciphertext within its allocation, as core's
/// [`SetK`](poulpy_core::layouts::SetK) does: narrowing drops the canonical flag and the noise
/// estimate.
impl<D: Data, W: ZnxWord> poulpy_core::layouts::SetK for GBFVCiphertext<D, W> {
    fn set_k(&mut self, k: TorusPrecision) {
        self.inner.set_k(k);
    }
}

/// Narrows or widens the precision of the carved ciphertext within its allocation, as core's
/// [`SetK`](poulpy_core::layouts::SetK) does: narrowing drops the canonical flag and the noise
/// estimate.
impl<BE: Backend> poulpy_core::layouts::SetK for GBFVCiphertextViewMut<'_, BE> {
    fn set_k(&mut self, k: TorusPrecision) {
        self.inner.set_k(k);
    }
}

impl<BE: Backend> GLWEInfos for GBFVCiphertextViewMut<'_, BE> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<'a, BE: Backend + 'a> GLWEToBackendRef<BE> for GBFVCiphertextViewMut<'a, BE> {
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
        GLWEToBackendRef::to_backend_ref(&self.inner)
    }
}

impl<'a, BE: Backend + 'a> GLWEToBackendMut<BE> for GBFVCiphertextViewMut<'a, BE> {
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

/// Carves [`GBFVCiphertextViewMut`] workspaces from a [`ScratchArena`].
pub trait ScratchArenaTakeGBFVCiphertext<'a, BE: Backend>: Sized {
    /// Carves a ciphertext of the layout of `infos`, of arbitrary digits, not canonical and
    /// without a plaintext modulus.
    fn take_gbfv_ciphertext_scratch<A: GLWEInfos>(self, infos: &A) -> (GBFVCiphertextViewMut<'a, BE>, Self)
    where
        BE: 'a;
}

impl<'a, BE: Backend + 'a> ScratchArenaTakeGBFVCiphertext<'a, BE> for ScratchArena<'a, BE> {
    fn take_gbfv_ciphertext_scratch<A: GLWEInfos>(self, infos: &A) -> (GBFVCiphertextViewMut<'a, BE>, Self) {
        let (inner, scratch) = self.take_glwe_scratch(infos);
        (GBFVCiphertextViewMut { inner, ptxt_mod: None }, scratch)
    }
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

/// A GBFV ciphertext operand read on the backend: its GLWE view and layout and the plaintext
/// modulus it records. Implemented for every type with the three.
pub trait GBFVCiphertextToBackendRef<BE: Backend>: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos {}

impl<BE: Backend, T> GBFVCiphertextToBackendRef<BE> for T where T: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos {}

/// A GBFV ciphertext operand written on the backend, which records the plaintext modulus of the
/// result. Implemented for every type with these bounds.
pub trait GBFVCiphertextToBackendMut<BE: Backend>: GBFVCiphertextToBackendRef<BE> + GLWEToBackendMut<BE> + SetGBFVInfos {}

impl<BE: Backend, T> GBFVCiphertextToBackendMut<BE> for T where T: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos {}

/// The GLWE layout of `infos` at the precision `k`: its degree, `base2k` and rank.
pub(crate) fn layout_at<A: GLWEInfos>(infos: &A, k: TorusPrecision) -> GLWELayout {
    GLWELayout {
        k,
        ..infos.glwe_layout()
    }
}
