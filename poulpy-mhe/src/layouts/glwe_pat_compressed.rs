use std::fmt;

use poulpy_core::{
    TransferInto,
    layouts::{
        Base2K, Degree, GLWEInfos, LWEInfos, Rank, TorusPrecision,
        compressed::{
            GLWECompressed, GLWECompressedBackendMut, GLWECompressedBackendRef, GLWECompressedSeed, GLWECompressedSeedMut,
            GLWECompressedToBackendMut, GLWECompressedToBackendRef,
        },
    },
};
use poulpy_hal::{
    layouts::{Backend, CopyFromHost, CopyToHost, Data, HostDataMut, HostDataRef, ReaderFrom, VecZnx, WriterTo, ZnxWord},
    source::PublicSeed,
};

pub type MHEGLWEPatCompressedOwned<BE> = MHEGLWEPatCompressed<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;

/// Seeded public aggregatable transcript of a GLWE: the body of a
/// [`GLWECompressed`] whose mask every party regenerates from the common seed.
///
/// Aggregation adds limbs without normalizing; finalization produces canonical
/// digits and leaves the PAT unchanged.
#[derive(Clone)]
pub struct MHEGLWEPatCompressed<D: Data, W: ZnxWord> {
    pub(crate) inner: GLWECompressed<D, W>,
}

impl<D: Data, W: ZnxWord> MHEGLWEPatCompressed<D, W> {
    pub fn data(&self) -> &VecZnx<D, W> {
        self.inner.data()
    }

    pub fn data_mut(&mut self) -> &mut VecZnx<D, W> {
        self.inner.data_mut()
    }
}

impl<D: Data, W: ZnxWord> PartialEq for MHEGLWEPatCompressed<D, W>
where
    GLWECompressed<D, W>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

impl<D: Data, W: ZnxWord> Eq for MHEGLWEPatCompressed<D, W> where GLWECompressed<D, W>: Eq {}

impl<D: Data, W: ZnxWord> LWEInfos for MHEGLWEPatCompressed<D, W> {
    fn noise(&self) -> Option<poulpy_core::ComponentNoise> {
        self.inner.noise()
    }

    fn n(&self) -> Degree {
        self.inner.n()
    }

    fn k(&self) -> TorusPrecision {
        self.inner.k()
    }

    fn base2k(&self) -> Base2K {
        self.inner.base2k()
    }

    fn max_size(&self) -> usize {
        self.inner.max_size()
    }
}

impl<D: Data, W: ZnxWord> GLWEInfos for MHEGLWEPatCompressed<D, W> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<D: Data, W: ZnxWord> GLWECompressedSeed for MHEGLWEPatCompressed<D, W> {
    fn seed(&self) -> &PublicSeed {
        self.inner.seed()
    }
}

impl<D: Data, W: ZnxWord> GLWECompressedSeedMut for MHEGLWEPatCompressed<D, W> {
    fn seed_mut(&mut self) -> &mut PublicSeed {
        self.inner.seed_mut()
    }
}

impl<BE: Backend, D: Data> GLWECompressedToBackendRef<BE> for MHEGLWEPatCompressed<D, BE::ZnxWord>
where
    GLWECompressed<D, BE::ZnxWord>: GLWECompressedToBackendRef<BE>,
{
    fn to_backend_ref(&self) -> GLWECompressedBackendRef<'_, BE> {
        self.inner.to_backend_ref()
    }
}

impl<BE: Backend, D: Data> GLWECompressedToBackendMut<BE> for MHEGLWEPatCompressed<D, BE::ZnxWord>
where
    GLWECompressed<D, BE::ZnxWord>: GLWECompressedToBackendMut<BE>,
{
    fn set_noise(&mut self, metadata: Option<poulpy_core::ComponentNoise>) {
        GLWECompressedToBackendMut::<BE>::set_noise(&mut self.inner, metadata);
    }

    fn to_backend_mut(&mut self) -> GLWECompressedBackendMut<'_, BE> {
        self.inner.to_backend_mut()
    }
}

impl<D: HostDataRef, W: ZnxWord> fmt::Debug for MHEGLWEPatCompressed<D, W> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: HostDataRef, W: ZnxWord> fmt::Display for MHEGLWEPatCompressed<D, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MHEGLWEPatCompressed: {}", self.inner)
    }
}

impl<D: HostDataMut, W: ZnxWord> ReaderFrom for MHEGLWEPatCompressed<D, W> {
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        self.inner.read_from(reader)
    }
}

impl<D: HostDataRef, W: ZnxWord> WriterTo for MHEGLWEPatCompressed<D, W> {
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        self.inner.write_to(writer)
    }
}

impl<D1, D2, W> TransferInto<MHEGLWEPatCompressed<D2, W>> for MHEGLWEPatCompressed<D1, W>
where
    D1: Data + CopyToHost,
    D2: Data + CopyFromHost,
    W: ZnxWord,
{
    fn transfer_into(&self, dst: &mut MHEGLWEPatCompressed<D2, W>) {
        self.inner.transfer_into(&mut dst.inner);
    }
}

#[deprecated(note = "renamed MHEGLWEPatCompressed")]
pub type GLWEPatCompressed<D, W> = MHEGLWEPatCompressed<D, W>;

#[deprecated(note = "renamed MHEGLWEPatCompressedOwned")]
pub type GLWEPatCompressedOwned<BE> = MHEGLWEPatCompressedOwned<BE>;
