//! The GBFV plaintext: an integer polynomial in backend storage.

use std::{
    fmt,
    ops::{Deref, DerefMut},
};

use poulpy_core::{
    ScratchArenaTakeGLWEPlaintext,
    layouts::{
        Base2K, Degree, GLWE, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEPlaintextViewMut,
        GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, LWEInfos, ModuleCoreAlloc, Rank, TorusPrecision,
    },
};
use poulpy_hal::layouts::{Backend, Data, Module, ScratchArena, VecZnx, ZnxWord};

/// A GBFV plaintext: an integer polynomial, wrapping a [`GLWEPlaintext`].
///
/// Column 0 holds each coefficient `v` as an integer anchored at the last limb, in
/// balanced digits in `[-2^(base2k-1), 2^(base2k-1))` with limb 0 most significant. With
/// `E` the [encoded width](IntPolyInfos::encoded_k), values wrap modulo `2^E` into the
/// window those digits span, which holds every `|v| <= 2^(E-2)` for `base2k >= 2`.
///
/// The batch encoder writes coefficients modulo `p^e`, in `[0, p^e)`, not reduced modulo
/// the plaintext modulus.
pub struct GBFVPlaintext<D: Data, W: ZnxWord> {
    inner: GLWEPlaintext<D, W>,
}

/// Backend-owned GBFV plaintext: the backend's buffer type and its coefficient word.
pub type GBFVPlaintextOwned<BE> = GBFVPlaintext<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;

impl<D: Data, W: ZnxWord> Deref for GBFVPlaintext<D, W> {
    type Target = GLWEPlaintext<D, W>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<D: Data, W: ZnxWord> DerefMut for GBFVPlaintext<D, W> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<D: Data, W: ZnxWord> fmt::Debug for GBFVPlaintext<D, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVPlaintext")
            .field("n", &self.n().as_usize())
            .field("base2k", &self.base2k().as_usize())
            .field("k", &self.k().as_usize())
            .field("size", &self.max_size())
            .finish()
    }
}

impl<D: Data, W: ZnxWord> PartialEq for GBFVPlaintext<D, W>
where
    VecZnx<D, W>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.base2k() == other.base2k() && self.k() == other.k() && self.inner.data() == other.inner.data()
    }
}

impl<D: Data, W: ZnxWord> Eq for GBFVPlaintext<D, W> where VecZnx<D, W>: Eq {}

impl<D: Data, W: ZnxWord> LWEInfos for GBFVPlaintext<D, W> {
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

impl<D: Data, W: ZnxWord> GLWEInfos for GBFVPlaintext<D, W> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<D: Data, W: ZnxWord> IntPolyInfos for GBFVPlaintext<D, W> {
    fn encoded_k(&self) -> TorusPrecision {
        self.inner.encoded_k()
    }
}

impl<BE: Backend, D: Data> GLWEToBackendRef<BE> for GBFVPlaintext<D, BE::ZnxWord>
where
    GLWEPlaintext<D, BE::ZnxWord>: GLWEToBackendRef<BE>,
{
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
        GLWEToBackendRef::to_backend_ref(&self.inner)
    }
}

impl<BE: Backend, D: Data> GLWEToBackendMut<BE> for GBFVPlaintext<D, BE::ZnxWord>
where
    GLWEPlaintext<D, BE::ZnxWord>: GLWEToBackendMut<BE>,
{
    fn to_backend_mut(&mut self) -> GLWE<BE::BufMut<'_>, BE::ZnxWord> {
        GLWEToBackendMut::to_backend_mut(&mut self.inner)
    }

    fn set_canonical(&mut self, _canonical: bool) {}

    fn set_noise(&mut self, _metadata: Option<poulpy_core::ComponentNoise>) {}

    fn set_statement(&mut self, _: Option<poulpy_core::layouts::Statement>) {}
}

/// Shared backend view of a [`GBFVPlaintext`]. Not implemented for a plain GLWE.
pub trait GBFVPlaintextToBackendRef<BE: Backend>: GLWEToBackendRef<BE> + GLWEInfos + IntPolyInfos {}

/// Mutable backend view of a [`GBFVPlaintext`]. Not implemented for a plain GLWE.
pub trait GBFVPlaintextToBackendMut<BE: Backend>: GBFVPlaintextToBackendRef<BE> + GLWEToBackendMut<BE> {}

impl<BE: Backend, D: Data> GBFVPlaintextToBackendRef<BE> for GBFVPlaintext<D, BE::ZnxWord> where
    GLWEPlaintext<D, BE::ZnxWord>: GLWEToBackendRef<BE>
{
}

impl<BE: Backend, D: Data> GBFVPlaintextToBackendMut<BE> for GBFVPlaintext<D, BE::ZnxWord> where
    GLWEPlaintext<D, BE::ZnxWord>: GLWEToBackendRef<BE> + GLWEToBackendMut<BE>
{
}

/// Allocates [`GBFVPlaintext`]s on a [`Module`].
pub trait GBFVPlaintextAlloc<BE: Backend>:
    ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc
{
    /// Allocates the zero polynomial of degree `n`, in `ceil(k / base2k)` limbs of
    /// `base2k` bits.
    fn gbfv_plaintext_alloc(&self, n: Degree, base2k: Base2K, k: TorusPrecision) -> GBFVPlaintextOwned<BE> {
        GBFVPlaintext {
            inner: self.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout { n, base2k, k }),
        }
    }
}

impl<BE: Backend> GBFVPlaintextAlloc<BE> for Module<BE> where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
{
}

/// A [`GBFVPlaintext`] carved from a [`ScratchArena`], over core's plaintext scratch view, for
/// call-local plaintexts.
pub struct GBFVPlaintextViewMut<'a, BE: Backend> {
    inner: GLWEPlaintextViewMut<'a, BE>,
}

impl<BE: Backend> fmt::Debug for GBFVPlaintextViewMut<'_, BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVPlaintextViewMut")
            .field("n", &self.n().as_usize())
            .field("base2k", &self.base2k().as_usize())
            .field("k", &self.k().as_usize())
            .finish()
    }
}

impl<BE: Backend> LWEInfos for GBFVPlaintextViewMut<'_, BE> {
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

impl<BE: Backend> GLWEInfos for GBFVPlaintextViewMut<'_, BE> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<BE: Backend> IntPolyInfos for GBFVPlaintextViewMut<'_, BE> {
    fn encoded_k(&self) -> TorusPrecision {
        self.inner.encoded_k()
    }
}

impl<'a, BE: Backend + 'a> GLWEToBackendRef<BE> for GBFVPlaintextViewMut<'a, BE> {
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
        GLWEToBackendRef::to_backend_ref(&self.inner)
    }
}

impl<'a, BE: Backend + 'a> GLWEToBackendMut<BE> for GBFVPlaintextViewMut<'a, BE> {
    fn to_backend_mut(&mut self) -> GLWE<BE::BufMut<'_>, BE::ZnxWord> {
        GLWEToBackendMut::to_backend_mut(&mut self.inner)
    }

    fn set_canonical(&mut self, _canonical: bool) {}

    fn set_noise(&mut self, _metadata: Option<poulpy_core::ComponentNoise>) {}

    fn set_statement(&mut self, _: Option<poulpy_core::layouts::Statement>) {}
}

impl<'a, BE: Backend + 'a> GBFVPlaintextToBackendRef<BE> for GBFVPlaintextViewMut<'a, BE> {}

impl<'a, BE: Backend + 'a> GBFVPlaintextToBackendMut<BE> for GBFVPlaintextViewMut<'a, BE> {}

/// Carves [`GBFVPlaintextViewMut`] workspaces from a [`ScratchArena`].
pub trait ScratchArenaTakeGBFVPlaintext<'a, BE: Backend>: Sized {
    /// Carves a plaintext of degree `n` in `ceil(k / base2k)` limbs of `base2k` bits, of arbitrary
    /// digits, sized as [`GLWEPlaintextLayout`]'s byte count.
    fn take_gbfv_plaintext_scratch(self, n: Degree, base2k: Base2K, k: TorusPrecision) -> (GBFVPlaintextViewMut<'a, BE>, Self)
    where
        BE: 'a;
}

impl<'a, BE: Backend + 'a> ScratchArenaTakeGBFVPlaintext<'a, BE> for ScratchArena<'a, BE> {
    fn take_gbfv_plaintext_scratch(self, n: Degree, base2k: Base2K, k: TorusPrecision) -> (GBFVPlaintextViewMut<'a, BE>, Self) {
        let (inner, scratch) = self.take_glwe_plaintext_scratch(&GLWEPlaintextLayout { n, base2k, k });
        (GBFVPlaintextViewMut { inner }, scratch)
    }
}
