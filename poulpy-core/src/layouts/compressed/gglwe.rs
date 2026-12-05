use poulpy_hal::AlignedBuf;
use poulpy_hal::layouts::ZnxWord;
use poulpy_hal::layouts::{
    Backend, Data, HostDataMut, HostDataRef, MatZnx, MatZnxToBackendMut, MatZnxToBackendRef, ReaderFrom, Ring, Standard,
    WriterTo, mat_znx_at_backend_mut_from_mut, mat_znx_at_backend_ref_from_ref, mat_znx_backend_mut_from_mut,
    mat_znx_backend_ref_from_mut,
};
use poulpy_hal::source::PublicSeed;

use crate::layouts::{
    Base2K, Degree, Dnum, GGLWE, GGLWEInfos, GLWEInfos, LWEInfos, Rank, TorusPrecision,
    compressed::{GLWECompressed, GLWECompressedBackendMut, GLWECompressedViewMut, GLWECompressedViewRef},
};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::{
    fmt,
    ops::{Deref, DerefMut},
};

/// Seed-compressed GGLWE (gadget GLWE) ciphertext layout.
///
/// Stores only the body components of a [`GGLWE`] ciphertext matrix;
/// the mask polynomials are regenerated deterministically from 32-byte
/// PRNG seeds during decompression.
#[derive(PartialEq, Eq, Clone)]
pub struct GGLWECompressed<D: Data, W: ZnxWord, Rg: Ring = Standard> {
    pub(crate) noise: Option<crate::ComponentNoise>,
    pub(crate) data: MatZnx<D, W, Rg>,
    pub(crate) base2k: Base2K,
    pub(crate) k_aux: TorusPrecision,
    pub(crate) rank_out: Rank,
    pub(crate) k_digit: TorusPrecision,
    pub(crate) k_offset: TorusPrecision,
    pub(crate) seed: Vec<PublicSeed>,
}

pub struct GGLWECompressedBackendRef<'a, BE: Backend + 'a, Rg: Ring = Standard> {
    inner: GGLWECompressed<BE::BufRef<'a>, BE::ZnxWord, Rg>,
}

impl<'a, BE: Backend + 'a, Rg: Ring> GGLWECompressedBackendRef<'a, BE, Rg> {
    pub fn from_inner(inner: GGLWECompressed<BE::BufRef<'a>, BE::ZnxWord, Rg>) -> Self {
        Self { inner }
    }

    pub fn into_inner(self) -> GGLWECompressed<BE::BufRef<'a>, BE::ZnxWord, Rg> {
        self.inner
    }

    pub fn at_view(&self, row: usize, col: usize) -> GLWECompressedViewRef<'_, BE, Rg> {
        GLWECompressedViewRef::from_inner(gglwe_compressed_at_backend_ref_from_ref::<BE, Rg>(&self.inner, row, col))
    }

    /// Views the stored compressed bodies as a rank-0 GGLWE.
    ///
    /// Compressed GGLWE data stores exactly the body column. Callers that need to
    /// prepare or copy only that body can use this view without expanding seeded
    /// mask columns.
    pub fn body_as_gglwe(&self) -> GGLWE<BE::BufRef<'_>, BE::ZnxWord, Rg> {
        GGLWE {
            noise: self
                .inner
                .noise
                .as_ref()
                .map(|noise| noise.with_components(vec![noise.body()])),
            data: poulpy_hal::layouts::mat_znx_backend_ref_from_ref::<BE, Rg>(&self.inner.data),
            k_aux: self.inner.k_aux,
            base2k: self.inner.base2k,
            k_digit: self.inner.k_digit,
            k_offset: self.inner.k_offset,
        }
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> Deref for GGLWECompressedBackendRef<'a, BE, Rg> {
    type Target = GGLWECompressed<BE::BufRef<'a>, BE::ZnxWord, Rg>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

pub struct GGLWECompressedBackendMut<'a, BE: Backend + 'a, Rg: Ring = Standard> {
    inner: GGLWECompressed<BE::BufMut<'a>, BE::ZnxWord, Rg>,
}

impl<'a, BE: Backend + 'a, Rg: Ring> GGLWECompressedBackendMut<'a, BE, Rg> {
    pub fn from_inner(inner: GGLWECompressed<BE::BufMut<'a>, BE::ZnxWord, Rg>) -> Self {
        Self { inner }
    }

    pub fn into_inner(self) -> GGLWECompressed<BE::BufMut<'a>, BE::ZnxWord, Rg> {
        self.inner
    }

    pub fn at_view_mut(&mut self, row: usize, col: usize) -> GLWECompressedViewMut<'_, BE, Rg> {
        GLWECompressedViewMut::from_inner(gglwe_compressed_at_backend_mut_from_mut::<BE, Rg>(&mut self.inner, row, col))
    }
}

impl<'a, BE: Backend + 'a, Rg: Ring> Deref for GGLWECompressedBackendMut<'a, BE, Rg> {
    type Target = GGLWECompressed<BE::BufMut<'a>, BE::ZnxWord, Rg>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<BE: Backend, Rg: Ring> DerefMut for GGLWECompressedBackendMut<'_, BE, Rg> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl_gglwe_infos_for_inner!(GGLWECompressedBackendRef<'a, BE, Rg>, ['a, BE: Backend + 'a, Rg: Ring]; inner);
impl_gglwe_infos_for_inner!(GGLWECompressedBackendMut<'a, BE, Rg>, ['a, BE: Backend + 'a, Rg: Ring]; inner);

impl<BE: Backend, Rg: Ring> GGLWECompressedSeedMut for GGLWECompressedBackendMut<'_, BE, Rg> {
    fn seed_mut(&mut self) -> &mut Vec<PublicSeed> {
        &mut self.inner.seed
    }
}

impl<BE: Backend, Rg: Ring> GGLWECompressedToBackendRef<BE, Rg> for GGLWECompressedBackendRef<'_, BE, Rg> {
    fn to_backend_ref(&self) -> GGLWECompressedBackendRef<'_, BE, Rg> {
        GGLWECompressedBackendRef::from_inner(GGLWECompressed {
            noise: crate::layouts::LWEInfos::noise(&self.inner),
            k_aux: self.inner.k_aux,
            base2k: self.inner.base2k,
            k_digit: self.inner.k_digit,
            k_offset: self.inner.k_offset,
            seed: self.inner.seed.clone(),
            rank_out: self.inner.rank_out,
            data: poulpy_hal::layouts::mat_znx_backend_ref_from_ref::<BE, Rg>(&self.inner.data),
        })
    }
}

impl<BE: Backend, Rg: Ring> GGLWECompressedToBackendRef<BE, Rg> for GGLWECompressedBackendMut<'_, BE, Rg> {
    fn to_backend_ref(&self) -> GGLWECompressedBackendRef<'_, BE, Rg> {
        GGLWECompressedBackendRef::from_inner(GGLWECompressed {
            noise: crate::layouts::LWEInfos::noise(&self.inner),
            k_aux: self.inner.k_aux,
            base2k: self.inner.base2k,
            k_digit: self.inner.k_digit,
            k_offset: self.inner.k_offset,
            seed: self.inner.seed.clone(),
            rank_out: self.inner.rank_out,
            data: mat_znx_backend_ref_from_mut::<BE, Rg>(&self.inner.data),
        })
    }
}

impl<BE: Backend, Rg: Ring> GGLWECompressedToBackendMut<BE, Rg> for GGLWECompressedBackendMut<'_, BE, Rg> {
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.inner.noise = crate::layouts::checked_noise(metadata, crate::layouts::GLWEInfos::rank(self).as_usize() + 1);
    }

    fn to_backend_mut(&mut self) -> GGLWECompressedBackendMut<'_, BE, Rg> {
        self.inner.noise = None;
        GGLWECompressedBackendMut::from_inner(GGLWECompressed {
            noise: None,
            k_aux: self.inner.k_aux,
            base2k: self.inner.base2k,
            k_digit: self.inner.k_digit,
            k_offset: self.inner.k_offset,
            seed: self.inner.seed.clone(),
            rank_out: self.inner.rank_out,
            data: mat_znx_backend_mut_from_mut::<BE, Rg>(&mut self.inner.data),
        })
    }
}

/// Provides mutable access to the PRNG seeds of a compressed GGLWE.
pub trait GGLWECompressedSeedMut {
    /// Returns a mutable reference to the vector of 32-byte PRNG seeds.
    fn seed_mut(&mut self) -> &mut Vec<PublicSeed>;
}

impl<D: Data, W: ZnxWord, Rg: Ring> GGLWECompressedSeedMut for GGLWECompressed<D, W, Rg> {
    fn seed_mut(&mut self) -> &mut Vec<PublicSeed> {
        &mut self.seed
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GGLWECompressedSeedMut for &mut GGLWECompressed<D, W, Rg> {
    fn seed_mut(&mut self) -> &mut Vec<PublicSeed> {
        &mut self.seed
    }
}

/// Provides read access to the PRNG seeds of a compressed GGLWE.
pub trait GGLWECompressedSeed {
    /// Returns a reference to the vector of 32-byte PRNG seeds.
    fn seed(&self) -> &Vec<PublicSeed>;
}

impl<D: Data, W: ZnxWord, Rg: Ring> GGLWECompressedSeed for GGLWECompressed<D, W, Rg> {
    fn seed(&self) -> &Vec<PublicSeed> {
        &self.seed
    }
}
impl<D: Data, W: ZnxWord, Rg: Ring> LWEInfos for GGLWECompressed<D, W, Rg> {
    fn noise(&self) -> Option<crate::ComponentNoise> {
        self.noise.clone()
    }

    fn n(&self) -> Degree {
        Degree(self.data.n() as u32)
    }

    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn max_size(&self) -> usize {
        crate::layouts::offset_key_size(self.base2k, self.k_offset, self.dnum(), self.k_digit, self.k_aux)
    }

    fn k(&self) -> TorusPrecision {
        crate::layouts::offset_key_k(self.k_offset, self.dnum(), self.k_digit, self.k_aux)
    }
}
impl<D: Data, W: ZnxWord, Rg: Ring> GLWEInfos for GGLWECompressed<D, W, Rg> {
    fn rank(&self) -> Rank {
        self.rank_out()
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GGLWEInfos for GGLWECompressed<D, W, Rg> {
    fn k_aux(&self) -> TorusPrecision {
        self.k_aux
    }

    fn rank_in(&self) -> Rank {
        Rank(self.data.cols_in() as u32)
    }

    fn rank_out(&self) -> Rank {
        self.rank_out
    }

    fn k_digit(&self) -> TorusPrecision {
        self.k_digit
    }

    fn k_offset(&self) -> TorusPrecision {
        self.k_offset
    }

    fn dnum(&self) -> Dnum {
        Dnum(self.data.rows() as u32)
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Debug for GGLWECompressed<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Display for GGLWECompressed<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "(GGLWECompressed: base2k={} k={} k_digit={}) {}",
            self.base2k.0,
            self.k().0,
            self.k_digit.0,
            self.data
        )
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GGLWECompressed<D, W, Rg> {
    /// Returns a shared reference to the stored bodies, one column per entry.
    pub fn data(&self) -> &MatZnx<D, W, Rg> {
        &self.data
    }

    /// Returns a mutable reference to the stored bodies, one column per entry.
    pub fn data_mut(&mut self) -> &mut MatZnx<D, W, Rg> {
        self.noise = None;
        &mut self.data
    }

    /// Clears the component noise metadata, as a reader refusing a stream after reading it does.
    pub fn clear_noise(&mut self) {
        self.noise = None;
    }

    /// Allocates a new compressed GGLWE by copying parameters from an existing info provider.
    pub(crate) fn alloc_from_infos<B: Backend<OwnedBuf = D, ZnxWord = W>, A>(infos: &A) -> Self
    where
        A: GGLWEInfos,
    {
        let mut res = Self::alloc_sized::<B>(
            infos.n(),
            crate::layouts::offset_key_size(infos.base2k(), infos.k_offset(), infos.dnum(), infos.k_digit(), infos.k_aux()),
            infos.base2k(),
            infos.dnum(),
            infos.k_digit(),
            infos.k_aux(),
            infos.rank_in(),
            infos.rank_out(),
        );
        res.k_offset = infos.k_offset();
        res
    }

    /// Allocates a new compressed GGLWE with the given parameters.
    pub(crate) fn alloc<B: Backend<OwnedBuf = D, ZnxWord = W>>(
        n: Degree,
        base2k: Base2K,
        dnum: Dnum,
        k_digit: TorusPrecision,
        k_aux: TorusPrecision,
        rank_in: Rank,
        rank_out: Rank,
    ) -> Self {
        let size: usize = crate::layouts::key_size(base2k, dnum, k_digit, k_aux);
        Self::alloc_sized::<B>(n, size, base2k, dnum, k_digit, k_aux, rank_in, rank_out)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the compressed GGLWE shape is its dimensions and the limb count they size"
    )]
    fn alloc_sized<B: Backend<OwnedBuf = D, ZnxWord = W>>(
        n: Degree,
        size: usize,
        base2k: Base2K,
        dnum: Dnum,
        k_digit: TorusPrecision,
        k_aux: TorusPrecision,
        rank_in: Rank,
        rank_out: Rank,
    ) -> Self {
        GGLWECompressed {
            noise: None,
            data: MatZnx::from_data(
                B::alloc_zeroed_bytes(B::mat_znx_bytes_of(n.into(), dnum.into(), rank_in.into(), 1, size)),
                n.into(),
                dnum.into(),
                rank_in.into(),
                1,
                size,
            ),
            k_offset: TorusPrecision(0),
            k_aux,
            base2k,
            k_digit,
            rank_out,
            seed: vec![PublicSeed::from([0u8; 32]); (dnum.0 * rank_in.0) as usize],
        }
    }

    /// Returns the serialized byte size by copying parameters from an existing info provider.
    pub fn bytes_of_from_infos<A>(infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        let size: usize =
            crate::layouts::offset_key_size(infos.base2k(), infos.k_offset(), infos.dnum(), infos.k_digit(), infos.k_aux());
        MatZnx::<AlignedBuf, W, Rg>::bytes_of(infos.n().into(), infos.dnum().into(), infos.rank_in().into(), 1, size)
    }

    /// Returns the serialized byte size for a compressed GGLWE with the given parameters.
    pub fn bytes_of(
        n: Degree,
        base2k: Base2K,
        dnum: Dnum,
        k_digit: TorusPrecision,
        k_aux: TorusPrecision,
        rank_in: Rank,
    ) -> usize {
        let size: usize = crate::layouts::key_size(base2k, dnum, k_digit, k_aux);

        MatZnx::<AlignedBuf, W, Rg>::bytes_of(n.into(), dnum.into(), rank_in.into(), 1, size)
    }
}

impl<D: HostDataMut, W: ZnxWord, Rg: Ring> ReaderFrom for GGLWECompressed<D, W, Rg> {
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        self.noise = None;
        let noise = crate::ComponentNoise::read_optional(reader, self.rank_out.as_usize() + 1)?;
        let k_aux = TorusPrecision(reader.read_u32::<LittleEndian>()?);
        let base2k = Base2K(reader.read_u32::<LittleEndian>()?);
        let k_digit = TorusPrecision(reader.read_u32::<LittleEndian>()?);
        let k_offset = TorusPrecision(reader.read_u32::<LittleEndian>()?);
        let rank_out = Rank(reader.read_u32::<LittleEndian>()?);
        if rank_out != self.rank_out {
            return Err(crate::layouts::invalid_serialized_shape());
        }
        let seed_len = reader.read_u32::<LittleEndian>()? as usize;
        if seed_len != self.seed.len() {
            return Err(crate::layouts::invalid_serialized_shape());
        }
        let mut seed = vec![[0u8; 32]; seed_len];
        for s in &mut seed {
            reader.read_exact(s)?;
        }
        let (rows, cols_in) = (self.data.rows(), self.data.cols_in());
        crate::layouts::read_mat_znx_with_shape(&mut self.data, reader, Some(rows), Some(cols_in), 1)?;
        crate::layouts::validate_noise_components(noise.as_ref(), self.rank_out.as_usize() + 1)?;
        self.k_aux = k_aux;
        self.k_offset = k_offset;
        self.base2k = base2k;
        self.k_digit = k_digit;
        self.seed = seed.into_iter().map(PublicSeed::from).collect();
        self.noise = noise;
        Ok(())
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> WriterTo for GGLWECompressed<D, W, Rg> {
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        crate::layouts::validate_noise_components(self.noise.as_ref(), self.rank_out.as_usize() + 1)?;
        crate::ComponentNoise::write_optional(self.noise.as_ref(), writer)?;
        writer.write_u32::<LittleEndian>(self.k_aux.into())?;
        writer.write_u32::<LittleEndian>(self.base2k.into())?;
        writer.write_u32::<LittleEndian>(self.k_digit.into())?;
        writer.write_u32::<LittleEndian>(self.k_offset.into())?;
        writer.write_u32::<LittleEndian>(self.rank_out.into())?;
        writer.write_u32::<LittleEndian>(self.seed.len() as u32)?;
        for s in &self.seed {
            writer.write_all(s.as_bytes())?;
        }
        self.data.write_to(writer)
    }
}

pub trait GGLWECompressedToBackendRef<BE: Backend, Rg: Ring = Standard> {
    fn to_backend_ref(&self) -> GGLWECompressedBackendRef<'_, BE, Rg>;
}

impl<BE: Backend, Rg: Ring> GGLWECompressedToBackendRef<BE, Rg> for GGLWECompressed<BE::OwnedBuf, BE::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> GGLWECompressedBackendRef<'_, BE, Rg> {
        GGLWECompressedBackendRef::from_inner(GGLWECompressed {
            noise: crate::layouts::LWEInfos::noise(&self),
            k_aux: self.k_aux(),
            base2k: self.base2k(),
            k_digit: self.k_digit(),
            k_offset: self.k_offset(),
            seed: self.seed.clone(),
            rank_out: self.rank_out,
            data: <MatZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as MatZnxToBackendRef<BE, Rg>>::to_backend_ref(&self.data),
        })
    }
}

impl<BE: Backend, Rg: Ring> GGLWECompressedToBackendRef<BE, Rg> for &GGLWECompressed<BE::BufRef<'_>, BE::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> GGLWECompressedBackendRef<'_, BE, Rg> {
        GGLWECompressedBackendRef::from_inner(GGLWECompressed {
            noise: crate::layouts::LWEInfos::noise(&self),
            k_aux: self.k_aux(),
            base2k: self.base2k(),
            k_digit: self.k_digit(),
            k_offset: self.k_offset(),
            seed: self.seed.clone(),
            rank_out: self.rank_out,
            data: poulpy_hal::layouts::mat_znx_backend_ref_from_ref::<BE, Rg>(&self.data),
        })
    }
}

impl<BE: Backend, Rg: Ring> GGLWECompressedToBackendRef<BE, Rg> for &mut GGLWECompressed<BE::BufMut<'_>, BE::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> GGLWECompressedBackendRef<'_, BE, Rg> {
        GGLWECompressedBackendRef::from_inner(GGLWECompressed {
            noise: crate::layouts::LWEInfos::noise(&self),
            k_aux: self.k_aux(),
            base2k: self.base2k(),
            k_digit: self.k_digit(),
            k_offset: self.k_offset(),
            seed: self.seed.clone(),
            rank_out: self.rank_out,
            data: mat_znx_backend_ref_from_mut::<BE, Rg>(&self.data),
        })
    }
}

pub trait GGLWECompressedToBackendMut<BE: Backend, Rg: Ring = Standard>: GGLWECompressedToBackendRef<BE, Rg> {
    /// Backend hook for recording or propagating component noise metadata.
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>);

    /// Borrows coefficients mutably and clears the owner's component noise metadata.
    fn to_backend_mut(&mut self) -> GGLWECompressedBackendMut<'_, BE, Rg>;
}

impl<BE: Backend, Rg: Ring> GGLWECompressedToBackendMut<BE, Rg> for GGLWECompressed<BE::OwnedBuf, BE::ZnxWord, Rg> {
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.noise = crate::layouts::checked_noise(metadata, crate::layouts::GLWEInfos::rank(self).as_usize() + 1);
    }

    fn to_backend_mut(&mut self) -> GGLWECompressedBackendMut<'_, BE, Rg> {
        self.noise = None;
        GGLWECompressedBackendMut::from_inner(GGLWECompressed {
            noise: None,
            k_aux: self.k_aux(),
            base2k: self.base2k(),
            k_digit: self.k_digit(),
            k_offset: self.k_offset(),
            seed: self.seed.clone(),
            rank_out: self.rank_out,
            data: <MatZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as MatZnxToBackendMut<BE, Rg>>::to_backend_mut(&mut self.data),
        })
    }
}

impl<BE: Backend, Rg: Ring> GGLWECompressedToBackendMut<BE, Rg> for &mut GGLWECompressed<BE::BufMut<'_>, BE::ZnxWord, Rg> {
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.noise = crate::layouts::checked_noise(metadata, crate::layouts::GLWEInfos::rank(self).as_usize() + 1);
    }

    fn to_backend_mut(&mut self) -> GGLWECompressedBackendMut<'_, BE, Rg> {
        self.noise = None;
        GGLWECompressedBackendMut::from_inner(GGLWECompressed {
            noise: None,
            k_aux: self.k_aux(),
            base2k: self.base2k(),
            k_digit: self.k_digit(),
            k_offset: self.k_offset(),
            seed: self.seed.clone(),
            rank_out: self.rank_out,
            data: mat_znx_backend_mut_from_mut::<BE, Rg>(&mut self.data),
        })
    }
}

fn gglwe_compressed_at_backend_mut_from_mut<'a, 'b, BE: Backend, Rg: Ring>(
    gglwe: &'a mut GGLWECompressed<BE::BufMut<'b>, BE::ZnxWord, Rg>,
    row: usize,
    col: usize,
) -> GLWECompressedBackendMut<'a, BE, Rg> {
    let rank_in: usize = gglwe.rank_in().into();
    gglwe.noise = None;
    GLWECompressed {
        noise: None,
        statement: None,
        base2k: gglwe.base2k,
        k: gglwe.k(),
        rank: gglwe.rank_out,
        data: mat_znx_at_backend_mut_from_mut::<BE, Rg>(&mut gglwe.data, row, col),
        seed: gglwe.seed[rank_in * row + col],
        plaintext_meta: None,
    }
}

fn gglwe_compressed_at_backend_ref_from_ref<'a, 'b, BE: Backend, Rg: Ring>(
    gglwe: &'a GGLWECompressed<BE::BufRef<'b>, BE::ZnxWord, Rg>,
    row: usize,
    col: usize,
) -> crate::layouts::compressed::GLWECompressedBackendRef<'a, BE, Rg> {
    let rank_in: usize = gglwe.rank_in().into();
    GLWECompressed {
        noise: crate::layouts::LWEInfos::noise(&gglwe),
        statement: None,
        base2k: gglwe.base2k,
        k: gglwe.k(),
        rank: gglwe.rank_out,
        data: mat_znx_at_backend_ref_from_ref::<BE, Rg>(&gglwe.data, row, col),
        seed: gglwe.seed[rank_in * row + col],
        plaintext_meta: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ComponentNoise, Distribution};
    use poulpy_hal::layouts::HostBytesBackend;

    #[test]
    fn body_view_keeps_only_its_component_estimate() {
        let mut ciphertext = GGLWECompressed::<AlignedBuf, i64>::alloc::<HostBytesBackend>(
            Degree(8),
            Base2K(12),
            Dnum(2),
            TorusPrecision(12),
            TorusPrecision(15),
            Rank(2),
            Rank(2),
        );
        let noise = ComponentNoise::from_secret_at(Distribution::TernaryProb(0.3), ciphertext.k(), 2);
        ciphertext.noise = Some(noise.clone());
        let view = GGLWECompressedToBackendRef::<HostBytesBackend>::to_backend_ref(&ciphertext);
        let body = view.body_as_gglwe();
        assert_eq!(body.rank_out(), Rank(0));
        assert_eq!(*body.noise().unwrap().components(), [noise.body()]);
    }
}
