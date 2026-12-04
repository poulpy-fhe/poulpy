use poulpy_hal::AlignedBuf;
use poulpy_hal::layouts::{Backend, Data, HostDataMut, HostDataRef, ReaderFrom, Ring, Standard, WriterTo};
use poulpy_hal::source::PublicSeed;

use crate::layouts::{
    Base2K, Degree, Dnum, GGLWECompressed, GGLWECompressedSeedMut, GGLWEInfos, GLWEInfos, GLWESwitchingKeyDegrees,
    GLWESwitchingKeyDegreesMut, LWEInfos, Rank, TorusPrecision,
    compressed::{
        GGLWECompressedBackendMut, GGLWECompressedBackendRef, GGLWECompressedToBackendMut, GGLWECompressedToBackendRef,
    },
};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_hal::layouts::ZnxWord;
use std::fmt;

/// Seed-compressed GLWE switching key layout.
///
/// Wraps a [`GGLWECompressed`] with additional input/output degree metadata
/// for key-switching between GLWE ciphertexts with different ring degrees.
#[derive(PartialEq, Eq, Clone)]
pub struct GLWESwitchingKeyCompressed<D: Data, W: ZnxWord, Rg: Ring = Standard> {
    pub(crate) key: GGLWECompressed<D, W, Rg>,
    pub(crate) input_degree: Degree,  // Degree of sk_in
    pub(crate) output_degree: Degree, // Degree of sk_out
}

impl<D: Data, W: ZnxWord, Rg: Ring> crate::layouts::GGLWECompressedSeed for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn seed(&self) -> &Vec<PublicSeed> {
        &self.key.seed
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GGLWECompressedSeedMut for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn seed_mut(&mut self) -> &mut Vec<PublicSeed> {
        &mut self.key.seed
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWESwitchingKeyDegrees for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn output_degree(&self) -> &Degree {
        &self.output_degree
    }

    fn input_degree(&self) -> &Degree {
        &self.input_degree
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWESwitchingKeyDegreesMut for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn output_degree(&mut self) -> &mut Degree {
        &mut self.output_degree
    }

    fn input_degree(&mut self) -> &mut Degree {
        &mut self.input_degree
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> LWEInfos for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn noise(&self) -> Option<crate::ComponentNoise> {
        self.key.noise()
    }

    fn n(&self) -> Degree {
        self.key.n()
    }

    fn base2k(&self) -> Base2K {
        self.key.base2k()
    }

    fn max_size(&self) -> usize {
        self.key.max_size()
    }
    fn k(&self) -> TorusPrecision {
        self.key.k()
    }
}
impl<D: Data, W: ZnxWord, Rg: Ring> GLWEInfos for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn rank(&self) -> Rank {
        self.rank_out()
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GGLWEInfos for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn k_aux(&self) -> TorusPrecision {
        self.key.k_aux()
    }

    fn rank_in(&self) -> Rank {
        self.key.rank_in()
    }

    fn rank_out(&self) -> Rank {
        self.key.rank_out()
    }

    fn k_digit(&self) -> TorusPrecision {
        self.key.k_digit()
    }

    fn k_offset(&self) -> TorusPrecision {
        self.key.k_offset()
    }

    fn dnum(&self) -> Dnum {
        self.key.dnum()
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Debug for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Display for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "(GLWESwitchingKeyCompressed: sk_in_n={} sk_out_n={}) {}",
            self.input_degree, self.output_degree, self.key.data
        )
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWESwitchingKeyCompressed<D, W, Rg> {
    /// Allocates a new compressed GLWE switching key by copying parameters from an existing info provider.
    pub(crate) fn alloc_from_infos<B: Backend<OwnedBuf = D, ZnxWord = W>, A>(infos: &A) -> Self
    where
        A: GGLWEInfos,
    {
        GLWESwitchingKeyCompressed {
            key: GGLWECompressed::alloc_from_infos::<B, _>(infos),
            input_degree: Degree(0),
            output_degree: Degree(0),
        }
    }

    /// Allocates a new compressed GLWE switching key with the given parameters.
    pub(crate) fn alloc<B: Backend<OwnedBuf = D, ZnxWord = W>>(
        n: Degree,
        base2k: Base2K,
        dnum: Dnum,
        k_digit: TorusPrecision,
        k_aux: TorusPrecision,
        rank_in: Rank,
        rank_out: Rank,
    ) -> Self {
        GLWESwitchingKeyCompressed {
            key: GGLWECompressed::alloc::<B>(n, base2k, dnum, k_digit, k_aux, rank_in, rank_out),
            input_degree: Degree(0),
            output_degree: Degree(0),
        }
    }

    /// Returns the serialized byte size by copying parameters from an existing info provider.
    pub fn bytes_of_from_infos<A>(infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        GGLWECompressed::<AlignedBuf, W, Rg>::bytes_of_from_infos(infos)
    }

    /// Returns the serialized byte size for a compressed GLWE switching key with the given parameters.
    pub fn bytes_of(
        n: Degree,
        base2k: Base2K,
        dnum: Dnum,
        k_digit: TorusPrecision,
        k_aux: TorusPrecision,
        rank_in: Rank,
    ) -> usize {
        GGLWECompressed::<AlignedBuf, W, Rg>::bytes_of(n, base2k, dnum, k_digit, k_aux, rank_in)
    }
}

impl<D: HostDataMut, W: ZnxWord, Rg: Ring> ReaderFrom for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        self.key.noise = None;
        let input_degree = Degree(reader.read_u32::<LittleEndian>()?);
        let output_degree = Degree(reader.read_u32::<LittleEndian>()?);
        self.key.read_from(reader)?;
        self.input_degree = input_degree;
        self.output_degree = output_degree;
        Ok(())
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> WriterTo for GLWESwitchingKeyCompressed<D, W, Rg> {
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        if let Some(noise) = &self.key.noise {
            noise.validate_wire()?;
            noise.validate_components(self.key.rank_out.as_usize() + 1)?;
        }
        writer.write_u32::<LittleEndian>(self.input_degree.into())?;
        writer.write_u32::<LittleEndian>(self.output_degree.into())?;
        self.key.write_to(writer)
    }
}

impl_gglwe_compressed_to_backend_for_field!(GLWESwitchingKeyCompressed<BE::OwnedBuf, BE::ZnxWord, Rg>, key, GGLWECompressed<BE::OwnedBuf, BE::ZnxWord, Rg>);
