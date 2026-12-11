//! The GBFV plaintext: an integer polynomial in backend storage.

use std::{fmt, ops::Deref};

use poulpy_core::{
    ComponentNoise, GLWEPlaintextBytesOf, ScratchArenaTakeGLWEPlaintext,
    layouts::{
        Base2K, Degree, GLWE, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEPlaintextViewMut,
        GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, LWEInfos, ModuleCoreAlloc, Rank, Statement, TorusPrecision,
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

    fn set_noise(&mut self, _metadata: Option<ComponentNoise>) {}

    fn set_statement(&mut self, _: Option<Statement>) {}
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
        self.gbfv_plaintext_alloc_from_infos(&GLWEPlaintextLayout { n, base2k, k })
    }

    /// Allocates the zero polynomial of the degree, `base2k` and precision of `infos`.
    fn gbfv_plaintext_alloc_from_infos<A: GLWEInfos>(&self, infos: &A) -> GBFVPlaintextOwned<BE> {
        GBFVPlaintext {
            inner: self.glwe_plaintext_alloc_from_infos(infos),
        }
    }
}

impl<BE: Backend> GBFVPlaintextAlloc<BE> for Module<BE> where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
{
}

/// Sizes [`GBFVPlaintext`]s on a [`Module`]: the bytes of their GLWE plaintext.
pub trait GBFVPlaintextBytesOf<BE: Backend>: GLWEPlaintextBytesOf<BE> {
    /// Bytes of a polynomial of degree `n` in `ceil(k / base2k)` limbs of `base2k` bits.
    fn gbfv_plaintext_bytes_of(&self, n: Degree, base2k: Base2K, k: TorusPrecision) -> usize {
        self.gbfv_plaintext_bytes_of_from_infos(&GLWEPlaintextLayout { n, base2k, k })
    }

    /// Bytes of a polynomial of the degree, `base2k` and precision of `infos`.
    fn gbfv_plaintext_bytes_of_from_infos<A: GLWEInfos>(&self, infos: &A) -> usize {
        self.glwe_plaintext_bytes_of_from_infos(infos)
    }
}

impl<BE: Backend> GBFVPlaintextBytesOf<BE> for Module<BE> {}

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

    fn set_noise(&mut self, _metadata: Option<ComponentNoise>) {}

    fn set_statement(&mut self, _: Option<Statement>) {}
}

impl<'a, BE: Backend + 'a> GBFVPlaintextToBackendRef<BE> for GBFVPlaintextViewMut<'a, BE> {}

impl<'a, BE: Backend + 'a> GBFVPlaintextToBackendMut<BE> for GBFVPlaintextViewMut<'a, BE> {}

/// Carves [`GBFVPlaintextViewMut`] workspaces from a [`ScratchArena`].
pub trait ScratchArenaTakeGBFVPlaintext<'a, BE: Backend>: Sized {
    /// Carves a plaintext of degree `n` in `ceil(k / base2k)` limbs of `base2k` bits, of arbitrary
    /// digits, sized as [`gbfv_plaintext_bytes_of`](GBFVPlaintextBytesOf::gbfv_plaintext_bytes_of).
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

#[cfg(test)]
mod tests {
    use poulpy_hal::layouts::HostBytesBackend;

    use super::*;

    type BE = HostBytesBackend;

    /// Both allocators give the zero polynomial of one layout, holding the bytes the queries give.
    #[test]
    fn allocators_and_byte_counts_agree() {
        let module: Module<BE> = Module::new(16);
        let layout: GLWEPlaintextLayout = GLWEPlaintextLayout {
            n: Degree(8),
            base2k: Base2K(13),
            k: TorusPrecision(40),
        };
        let a: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(layout.n, layout.base2k, layout.k);
        let b: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc_from_infos(&layout);
        assert!(a == b, "the allocators differ");
        assert_eq!(
            (b.n(), b.base2k(), b.k(), b.max_size()),
            (layout.n, layout.base2k, layout.k, 4)
        );
        let bytes: usize = module.gbfv_plaintext_bytes_of(layout.n, layout.base2k, layout.k);
        assert_eq!(bytes, module.gbfv_plaintext_bytes_of_from_infos(&layout));
        assert!(b.data().data().len() >= bytes);
    }
}
