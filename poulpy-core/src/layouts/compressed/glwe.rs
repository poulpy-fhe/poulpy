use poulpy_hal::AlignedBuf;
use poulpy_hal::layouts::{
    Backend, Data, HostDataMut, HostDataRef, ReaderFrom, Ring, Standard, VecZnx, VecZnxToBackendMut, VecZnxToBackendRef,
    WriterTo, vec_znx_alloc_zeroed,
};
use poulpy_hal::source::PublicSeed;

use crate::layouts::{
    Base2K, Degree, GLWEInfos, GLWEPlaintextInfos, GLWEPlaintextMeta, LWEInfos, Rank, SetGLWEPlaintextInfos, TorusPrecision,
};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_hal::layouts::ZnxWord;
use std::fmt;
use std::ops::{Deref, DerefMut};

/// Seed-compressed GLWE ciphertext layout.
///
/// Stores only the compressed [`VecZnx`] data of a [`GLWE`](crate::layouts::GLWE) ciphertext; the mask
/// polynomials are regenerated deterministically from a 32-byte PRNG
/// seed during decompression. This reduces the serialized size by a
/// factor proportional to the rank.
#[derive(PartialEq, Eq, Clone)]
pub struct GLWECompressed<D: Data, W: ZnxWord, Rg: Ring = Standard> {
    pub(crate) noise: Option<crate::ComponentNoise>,
    pub(crate) statement: Option<crate::layouts::Statement>,
    pub(crate) data: VecZnx<D, W, Rg>,
    pub(crate) k: TorusPrecision,
    pub(crate) base2k: Base2K,
    pub(crate) rank: Rank,
    pub(crate) seed: PublicSeed,
    pub(crate) plaintext_meta: Option<GLWEPlaintextMeta>,
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWECompressed<D, W, Rg> {
    /// The statement this ciphertext carries, `None` for none.
    pub fn statement(&self) -> Option<&crate::layouts::Statement> {
        self.statement.as_ref()
    }

    /// Sets the statement this ciphertext carries, which stays until the next mutable access to the ciphertext. An
    /// empty statement is stored as `None`.
    pub fn set_statement(&mut self, statement: Option<crate::layouts::Statement>) {
        self.statement = crate::layouts::Statement::stored(statement)
    }
}

pub type GLWECompressedBackendRef<'a, BE, Rg = Standard> =
    GLWECompressed<<BE as Backend>::BufRef<'a>, <BE as Backend>::ZnxWord, Rg>;
pub type GLWECompressedBackendMut<'a, BE, Rg = Standard> =
    GLWECompressed<<BE as Backend>::BufMut<'a>, <BE as Backend>::ZnxWord, Rg>;

pub struct GLWECompressedViewRef<'a, BE: Backend + 'a, Rg: Ring = Standard> {
    inner: GLWECompressedBackendRef<'a, BE, Rg>,
}

pub struct GLWECompressedViewMut<'a, BE: Backend + 'a, Rg: Ring = Standard> {
    inner: GLWECompressedBackendMut<'a, BE, Rg>,
}

impl<'a, BE: Backend + 'a, Rg: Ring> GLWECompressedViewRef<'a, BE, Rg> {
    pub fn from_inner(inner: GLWECompressedBackendRef<'a, BE, Rg>) -> Self {
        Self { inner }
    }

    pub fn into_inner(self) -> GLWECompressedBackendRef<'a, BE, Rg> {
        self.inner
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> GLWECompressedViewMut<'a, BE, Rg> {
    pub fn from_inner(inner: GLWECompressedBackendMut<'a, BE, Rg>) -> Self {
        Self { inner }
    }

    pub fn into_inner(self) -> GLWECompressedBackendMut<'a, BE, Rg> {
        self.inner
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> Deref for GLWECompressedViewRef<'a, BE, Rg> {
    type Target = GLWECompressedBackendRef<'a, BE, Rg>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> Deref for GLWECompressedViewMut<'a, BE, Rg> {
    type Target = GLWECompressedBackendMut<'a, BE, Rg>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<BE: Backend, Rg: Ring> DerefMut for GLWECompressedViewMut<'_, BE, Rg> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<BE: Backend, Rg: Ring> LWEInfos for GLWECompressedViewRef<'_, BE, Rg> {
    fn noise(&self) -> Option<crate::ComponentNoise> {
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

impl<BE: Backend, Rg: Ring> LWEInfos for GLWECompressedViewMut<'_, BE, Rg> {
    fn noise(&self) -> Option<crate::ComponentNoise> {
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

impl<BE: Backend, Rg: Ring> GLWEInfos for GLWECompressedViewRef<'_, BE, Rg> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<BE: Backend, Rg: Ring> GLWEInfos for GLWECompressedViewMut<'_, BE, Rg> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

/// Provides mutable access to the PRNG seed of a compressed GLWE.
pub trait GLWECompressedSeedMut {
    /// Returns a mutable reference to the 32-byte PRNG seed.
    fn seed_mut(&mut self) -> &mut PublicSeed;
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWECompressedSeedMut for GLWECompressed<D, W, Rg> {
    fn seed_mut(&mut self) -> &mut PublicSeed {
        &mut self.seed
    }
}

/// Writes the view's copy: the seed of the entry it views is written on its owner.
impl<BE: Backend, Rg: Ring> GLWECompressedSeedMut for GLWECompressedViewMut<'_, BE, Rg> {
    fn seed_mut(&mut self) -> &mut PublicSeed {
        &mut self.inner.seed
    }
}

/// Provides read access to the PRNG seed of a compressed GLWE.
pub trait GLWECompressedSeed {
    /// Returns a reference to the 32-byte PRNG seed.
    fn seed(&self) -> &PublicSeed;
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWECompressedSeed for GLWECompressed<D, W, Rg> {
    fn seed(&self) -> &PublicSeed {
        &self.seed
    }
}

impl<BE: Backend, Rg: Ring> GLWECompressedSeed for GLWECompressedViewRef<'_, BE, Rg> {
    fn seed(&self) -> &PublicSeed {
        &self.inner.seed
    }
}

impl<BE: Backend, Rg: Ring> GLWECompressedSeed for GLWECompressedViewMut<'_, BE, Rg> {
    fn seed(&self) -> &PublicSeed {
        &self.inner.seed
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> LWEInfos for GLWECompressed<D, W, Rg> {
    fn noise(&self) -> Option<crate::ComponentNoise> {
        self.noise.clone()
    }

    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn max_size(&self) -> usize {
        self.data.size()
    }

    fn n(&self) -> Degree {
        Degree(self.data.n() as u32)
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }
}
impl<D: Data, W: ZnxWord, Rg: Ring> GLWEPlaintextInfos for GLWECompressed<D, W, Rg> {
    fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
        self.plaintext_meta
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetGLWEPlaintextInfos for GLWECompressed<D, W, Rg> {
    fn set_plaintext_meta(&mut self, meta: Option<GLWEPlaintextMeta>) {
        self.plaintext_meta = meta
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWEInfos for GLWECompressed<D, W, Rg> {
    fn rank(&self) -> Rank {
        self.rank
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Debug for GLWECompressed<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWECompressed<D, W, Rg> {
    /// Returns a shared reference to the underlying [`VecZnx`] storage.
    pub fn data(&self) -> &VecZnx<D, W, Rg> {
        &self.data
    }

    /// Returns a mutable reference to the underlying [`VecZnx`] storage.
    pub fn data_mut(&mut self) -> &mut VecZnx<D, W, Rg> {
        self.noise = None;
        self.statement = None;
        &mut self.data
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Display for GLWECompressed<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GLWECompressed: base2k={} k={} rank={} seed={:?}: {}",
            self.base2k(),
            self.k(),
            self.rank(),
            self.seed.as_bytes(),
            self.data
        )
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWECompressed<D, W, Rg> {
    /// Allocates a new compressed GLWE by copying parameters from an existing info provider.
    pub(crate) fn alloc_from_infos<B: Backend<OwnedBuf = D, ZnxWord = W>, A>(infos: &A) -> Self
    where
        A: GLWEInfos,
    {
        Self::alloc::<B>(infos.n(), infos.base2k(), infos.k(), infos.rank())
    }

    /// Allocates a new compressed GLWE with the given parameters.
    ///
    /// The underlying `VecZnx` is sized to hold one column of
    /// `ceil(k / base2k)` limbs at ring degree `n`.
    pub(crate) fn alloc<B: Backend<OwnedBuf = D, ZnxWord = W>>(n: Degree, base2k: Base2K, k: TorusPrecision, rank: Rank) -> Self {
        let size: usize = k.0.div_ceil(base2k.0) as usize;
        GLWECompressed {
            noise: None,
            statement: None,
            data: vec_znx_alloc_zeroed::<B, Rg>(n.into(), 1, size),
            base2k,
            k,
            rank,
            seed: PublicSeed::from([0u8; 32]),
            plaintext_meta: None,
        }
    }

    /// Returns the serialized byte size by copying parameters from an existing info provider.
    pub fn bytes_of_from_infos<A>(infos: &A) -> usize
    where
        A: GLWEInfos,
    {
        Self::bytes_of(infos.n(), infos.base2k(), infos.k())
    }

    /// Returns the serialized byte size for a compressed GLWE with the given parameters.
    pub fn bytes_of(n: Degree, base2k: Base2K, k: TorusPrecision) -> usize {
        VecZnx::<AlignedBuf, W, Rg>::bytes_of(n.into(), 1, k.0.div_ceil(base2k.0) as usize)
    }
}

/// Deserializes the metadata (statement, base2k, k, rank, seed, plaintext) followed by the stored data. A stream of
/// fewer limbs than its `k` needs is [`std::io::ErrorKind::InvalidData`], refused before its limbs.
impl<D: HostDataMut, W: ZnxWord, Rg: Ring> ReaderFrom for GLWECompressed<D, W, Rg> {
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        self.noise = None;
        self.statement = None;
        let noise = crate::ComponentNoise::read_optional(reader, self.rank.as_usize() + 1)?;
        let statement = crate::layouts::Statement::read_optional(reader)?;
        let base2k = Base2K(reader.read_u32::<LittleEndian>()?);
        let k = TorusPrecision(reader.read_u32::<LittleEndian>()?);
        let live = crate::layouts::serialized_live_limbs(base2k, k)?;
        let rank = Rank(reader.read_u32::<LittleEndian>()?);
        if rank != self.rank {
            return Err(crate::layouts::invalid_serialized_shape());
        }
        let mut seed = [0u8; 32];
        reader.read_exact(&mut seed)?;
        let plaintext_meta = GLWEPlaintextMeta::read_from(reader)?;
        crate::layouts::read_vec_znx_with_shape(&mut self.data, reader, None, 1, None, live)?;
        if let Some(meta) = plaintext_meta {
            meta.validate_degree::<Rg>(self.data.n())?;
        }
        crate::layouts::validate_noise_components(noise.as_ref(), self.rank.as_usize() + 1)?;
        self.base2k = base2k;
        self.k = k;
        self.seed = seed.into();
        self.noise = noise;
        self.statement = statement;
        self.plaintext_meta = plaintext_meta;
        Ok(())
    }
}

/// Serializes the metadata (statement, base2k, k, rank, seed, plaintext) followed by the stored data. A `k` past the
/// limbs is [`std::io::ErrorKind::InvalidInput`], refused before any write.
impl<D: HostDataRef, W: ZnxWord, Rg: Ring> WriterTo for GLWECompressed<D, W, Rg> {
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        crate::layouts::validate_writable_precision(self.base2k, self.k, self.data.size())?;
        crate::layouts::validate_noise_components(self.noise.as_ref(), self.rank.as_usize() + 1)?;
        crate::ComponentNoise::write_optional(self.noise.as_ref(), writer)?;
        crate::layouts::Statement::write_optional(self.statement.as_ref(), writer)?;
        writer.write_u32::<LittleEndian>(self.base2k.into())?;
        writer.write_u32::<LittleEndian>(self.k.into())?;
        writer.write_u32::<LittleEndian>(self.rank.into())?;
        writer.write_all(self.seed.as_bytes())?;
        GLWEPlaintextMeta::write_to(&self.plaintext_meta, writer)?;
        self.data.write_to(writer)
    }
}

pub trait GLWECompressedToBackendRef<BE: Backend, Rg: Ring = Standard> {
    fn to_backend_ref(&self) -> GLWECompressedBackendRef<'_, BE, Rg>;
}

impl<BE: Backend, Rg: Ring> GLWECompressedToBackendRef<BE, Rg> for GLWECompressed<BE::OwnedBuf, BE::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> GLWECompressedBackendRef<'_, BE, Rg> {
        GLWECompressed {
            noise: crate::layouts::LWEInfos::noise(&self),
            statement: self.statement.clone(),
            seed: self.seed,
            plaintext_meta: self.plaintext_meta,
            k: self.k,
            base2k: self.base2k,
            rank: self.rank,
            data: <VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendRef<BE, Rg>>::to_backend_ref(&self.data),
        }
    }
}

impl<BE: Backend, Rg: Ring> GLWECompressedToBackendRef<BE, Rg> for GLWECompressedViewRef<'_, BE, Rg> {
    fn to_backend_ref(&self) -> GLWECompressedBackendRef<'_, BE, Rg> {
        GLWECompressed {
            noise: crate::layouts::LWEInfos::noise(&self.inner),
            statement: self.inner.statement.clone(),
            seed: self.inner.seed,
            plaintext_meta: self.inner.plaintext_meta,
            k: self.k,
            base2k: self.inner.base2k,
            rank: self.inner.rank,
            data: poulpy_hal::layouts::vec_znx_backend_ref_from_ref::<BE, Rg>(&self.inner.data),
        }
    }
}

impl<BE: Backend, Rg: Ring> GLWECompressedToBackendRef<BE, Rg> for GLWECompressedViewMut<'_, BE, Rg> {
    fn to_backend_ref(&self) -> GLWECompressedBackendRef<'_, BE, Rg> {
        GLWECompressed {
            noise: crate::layouts::LWEInfos::noise(&self.inner),
            statement: self.inner.statement.clone(),
            seed: self.inner.seed,
            plaintext_meta: self.inner.plaintext_meta,
            k: self.k,
            base2k: self.inner.base2k,
            rank: self.inner.rank,
            data: poulpy_hal::layouts::vec_znx_backend_ref_from_mut::<BE, Rg>(&self.inner.data),
        }
    }
}

pub trait GLWECompressedToBackendMut<BE: Backend, Rg: Ring = Standard>: GLWECompressedToBackendRef<BE, Rg> {
    /// Backend hook for recording or propagating component noise metadata.
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>);

    /// Borrows coefficients mutably and clears the owner's component noise metadata.
    fn to_backend_mut(&mut self) -> GLWECompressedBackendMut<'_, BE, Rg>;
}

impl<BE: Backend, Rg: Ring> GLWECompressedToBackendMut<BE, Rg> for GLWECompressed<BE::OwnedBuf, BE::ZnxWord, Rg> {
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.noise = crate::layouts::checked_noise(metadata, crate::layouts::GLWEInfos::rank(self).as_usize() + 1);
    }

    fn to_backend_mut(&mut self) -> GLWECompressedBackendMut<'_, BE, Rg> {
        self.noise = None;
        self.statement = None;
        GLWECompressed {
            noise: None,
            statement: None,
            seed: self.seed,
            plaintext_meta: self.plaintext_meta,
            k: self.k,
            base2k: self.base2k,
            rank: self.rank,
            data: <VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendMut<BE, Rg>>::to_backend_mut(&mut self.data),
        }
    }
}

impl<BE: Backend, Rg: Ring> GLWECompressedToBackendMut<BE, Rg> for GLWECompressedViewMut<'_, BE, Rg> {
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.inner.noise = crate::layouts::checked_noise(metadata, crate::layouts::GLWEInfos::rank(self).as_usize() + 1);
    }

    fn to_backend_mut(&mut self) -> GLWECompressedBackendMut<'_, BE, Rg> {
        self.inner.noise = None;
        self.inner.statement = None;
        GLWECompressed {
            noise: None,
            statement: None,
            seed: self.inner.seed,
            plaintext_meta: self.inner.plaintext_meta,
            k: self.inner.k,
            base2k: self.inner.base2k,
            rank: self.inner.rank,
            data: poulpy_hal::layouts::vec_znx_backend_mut_from_mut::<BE, Rg>(&mut self.inner.data),
        }
    }
}

#[cfg(test)]
mod tests {
    use poulpy_hal::layouts::{HostBytesBackend, Module, Standard};

    use crate::layouts::{
        GLWECompressedAlloc, TorusPrecision,
        glwe::tests::{assert_accepts_larger_serialized_degree, assert_rejects_sparsity_exceeding_serialized_degree, layout},
    };

    #[test]
    fn compressed_glwe_reader_takes_the_precision_of_the_stream() {
        use crate::layouts::LWEInfos;
        use poulpy_hal::layouts::{ReaderFrom, WriterTo};

        let module = Module::<HostBytesBackend>::new(64);
        let source = module.glwe_compressed_alloc_from_infos::<_, Standard>(&layout(64, 16));
        let mut receiver = module.glwe_compressed_alloc_from_infos::<_, Standard>(&layout(64, 32));
        let mut bytes = Vec::new();
        source.write_to(&mut bytes).unwrap();
        receiver.read_from(&mut bytes.as_slice()).unwrap();
        assert_eq!(receiver.k(), TorusPrecision(16));
        let mut back = Vec::new();
        receiver.write_to(&mut back).unwrap();
        assert!(back == bytes);

        // One limb at radix 16 holds at most `k = 16`: the statement, eight bytes for none, then `base2k`, then `k`.
        let mut noise = Vec::new();
        crate::ComponentNoise::write_optional(None, &mut noise).unwrap();
        let k = noise.len() + 12..noise.len() + 16;
        assert_eq!(bytes[k.clone()], 16u32.to_le_bytes());
        bytes[k].copy_from_slice(&17u32.to_le_bytes());
        assert_eq!(
            receiver.read_from(&mut bytes.as_slice()).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        assert_eq!(receiver.k(), TorusPrecision(16));

        // The writer refuses that precision too, before any write.
        receiver.k = TorusPrecision(17);
        let mut bytes = Vec::new();
        assert_eq!(
            receiver.write_to(&mut bytes).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(bytes.is_empty());
    }

    #[test]
    fn compressed_glwe_reader_accepts_sparsity_for_larger_serialized_degree() {
        let module = Module::<HostBytesBackend>::new(128);
        let source = module.glwe_compressed_alloc_from_infos::<_, Standard>(&layout(128, 16));
        let mut receiver = module.glwe_compressed_alloc_from_infos(&layout(64, 32));
        receiver.k = TorusPrecision(16);
        assert_accepts_larger_serialized_degree(source, receiver);
    }

    #[test]
    fn compressed_glwe_reader_rejects_sparsity_exceeding_smaller_serialized_degree() {
        let module = Module::<HostBytesBackend>::new(128);
        let source = module.glwe_compressed_alloc_from_infos::<_, Standard>(&layout(64, 16));
        let receiver = module.glwe_compressed_alloc_from_infos(&layout(128, 16));
        assert_rejects_sparsity_exceeding_serialized_degree(source, receiver);
    }
}
