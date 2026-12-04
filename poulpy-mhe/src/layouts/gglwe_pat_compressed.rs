use std::fmt;

use poulpy_core::{
    TransferInto,
    layouts::{
        Base2K, Degree, Dnum, GGLWEInfos, GLWEInfos, LWEInfos, Rank, TorusPrecision,
        compressed::{
            GGLWECompressed, GGLWECompressedBackendMut, GGLWECompressedBackendRef, GGLWECompressedSeed, GGLWECompressedSeedMut,
            GGLWECompressedToBackendMut, GGLWECompressedToBackendRef,
        },
    },
};
use poulpy_hal::{
    layouts::{Backend, CopyFromHost, CopyToHost, Data, HostDataMut, HostDataRef, ReaderFrom, WriterTo, ZnxWord},
    source::PublicSeed,
};

pub type MHEGGLWEPatCompressedOwned<BE> = MHEGGLWEPatCompressed<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;

/// Seeded public aggregatable transcript of a GGLWE: the bodies of a
/// [`GGLWECompressed`] whose masks every party regenerates from the common seed.
///
/// Aggregation adds limbs without normalizing; finalization produces canonical
/// digits and leaves the PAT unchanged.
#[derive(Clone)]
pub struct MHEGGLWEPatCompressed<D: Data, W: ZnxWord> {
    pub(crate) inner: GGLWECompressed<D, W>,
}

impl<D: Data, W: ZnxWord> PartialEq for MHEGGLWEPatCompressed<D, W>
where
    GGLWECompressed<D, W>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

impl<D: Data, W: ZnxWord> Eq for MHEGGLWEPatCompressed<D, W> where GGLWECompressed<D, W>: Eq {}

impl<D: Data, W: ZnxWord> LWEInfos for MHEGGLWEPatCompressed<D, W> {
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

impl<D: Data, W: ZnxWord> GLWEInfos for MHEGGLWEPatCompressed<D, W> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<D: Data, W: ZnxWord> GGLWEInfos for MHEGGLWEPatCompressed<D, W> {
    fn k_aux(&self) -> TorusPrecision {
        self.inner.k_aux()
    }

    fn dnum(&self) -> Dnum {
        self.inner.dnum()
    }

    fn k_digit(&self) -> TorusPrecision {
        self.inner.k_digit()
    }

    fn k_offset(&self) -> TorusPrecision {
        self.inner.k_offset()
    }

    fn rank_in(&self) -> Rank {
        self.inner.rank_in()
    }

    fn rank_out(&self) -> Rank {
        self.inner.rank_out()
    }
}

impl<D: Data, W: ZnxWord> GGLWECompressedSeed for MHEGGLWEPatCompressed<D, W> {
    fn seed(&self) -> &Vec<PublicSeed> {
        self.inner.seed()
    }
}

impl<D: Data, W: ZnxWord> GGLWECompressedSeedMut for MHEGGLWEPatCompressed<D, W> {
    fn seed_mut(&mut self) -> &mut Vec<PublicSeed> {
        self.inner.seed_mut()
    }
}

impl<BE: Backend, D: Data> GGLWECompressedToBackendRef<BE> for MHEGGLWEPatCompressed<D, BE::ZnxWord>
where
    GGLWECompressed<D, BE::ZnxWord>: GGLWECompressedToBackendRef<BE>,
{
    fn to_backend_ref(&self) -> GGLWECompressedBackendRef<'_, BE> {
        self.inner.to_backend_ref()
    }
}

impl<BE: Backend, D: Data> GGLWECompressedToBackendMut<BE> for MHEGGLWEPatCompressed<D, BE::ZnxWord>
where
    GGLWECompressed<D, BE::ZnxWord>: GGLWECompressedToBackendMut<BE>,
{
    fn set_noise(&mut self, metadata: Option<poulpy_core::ComponentNoise>) {
        GGLWECompressedToBackendMut::<BE>::set_noise(&mut self.inner, metadata);
    }

    fn to_backend_mut(&mut self) -> GGLWECompressedBackendMut<'_, BE> {
        self.inner.to_backend_mut()
    }
}

impl<D: HostDataRef, W: ZnxWord> fmt::Debug for MHEGGLWEPatCompressed<D, W> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: HostDataRef, W: ZnxWord> fmt::Display for MHEGGLWEPatCompressed<D, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MHEGGLWEPatCompressed: {}", self.inner)
    }
}

impl<D: HostDataMut, W: ZnxWord> ReaderFrom for MHEGGLWEPatCompressed<D, W> {
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        self.inner.read_from(reader)
    }
}

impl<D: HostDataRef, W: ZnxWord> WriterTo for MHEGGLWEPatCompressed<D, W> {
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        self.inner.write_to(writer)
    }
}

impl<D1, D2, W> TransferInto<MHEGGLWEPatCompressed<D2, W>> for MHEGGLWEPatCompressed<D1, W>
where
    D1: Data + CopyToHost,
    D2: Data + CopyFromHost,
    W: ZnxWord,
{
    fn transfer_into(&self, dst: &mut MHEGGLWEPatCompressed<D2, W>) {
        self.inner.transfer_into(&mut dst.inner);
    }
}

#[deprecated(note = "renamed MHEGGLWEPatCompressed")]
pub type GGLWEPatCompressed<D, W> = MHEGGLWEPatCompressed<D, W>;

#[deprecated(note = "renamed MHEGGLWEPatCompressedOwned")]
pub type GGLWEPatCompressedOwned<BE> = MHEGGLWEPatCompressedOwned<BE>;
