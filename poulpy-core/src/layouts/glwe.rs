use poulpy_hal::layouts::{
    Backend, Data, HostDataMut, HostDataRef, ReaderFrom, Ring, Standard, ToOwnedDeep, VecZnx, VecZnxToBackendMut,
    VecZnxToBackendRef, WriterTo,
};
use poulpy_hal::{AlignedBuf, alloc_aligned};

use crate::layouts::{
    Base2K, Degree, GLWEPlaintextInfos, GLWEPlaintextMeta, LWEInfos, Rank, SetBase2k, SetGLWEPlaintextInfos, SetK, TorusPrecision,
};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_hal::layouts::ZnxWord;
use std::fmt;

/// Trait providing the parameter accessors for a GLWE (Generalised LWE) ciphertext.
///
/// A GLWE ciphertext is a polynomial-ring LWE ciphertext consisting of
/// a body polynomial and `rank` mask polynomials, all in the [ring](crate::layouts#rings)
/// of the ciphertext; the accessors read the same parameters on either ring.
/// Extends [`LWEInfos`] with the GLWE rank.
pub trait GLWEInfos
where
    Self: LWEInfos,
{
    /// Returns the GLWE rank (number of mask polynomials).
    fn rank(&self) -> Rank;
    /// Returns a plain-data [`GLWELayout`] snapshot of the current parameters.
    fn glwe_layout(&self) -> GLWELayout {
        GLWELayout {
            n: self.n(),
            base2k: self.base2k(),
            k: self.k(),
            rank: self.rank(),
        }
    }
}

impl<T: GLWEInfos + ?Sized> GLWEInfos for &T {
    fn rank(&self) -> Rank {
        (**self).rank()
    }
}

impl<T: GLWEInfos + ?Sized> GLWEInfos for &mut T {
    fn rank(&self) -> Rank {
        (**self).rank()
    }
}

/// Plain-data snapshot of the parameters that describe a [`GLWE`] ciphertext.
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
pub struct GLWELayout {
    /// Ring degree.
    pub n: Degree,
    /// Base-2-log of the limb width.
    pub base2k: Base2K,
    /// Torus precision.
    pub k: TorusPrecision,
    /// Number of mask polynomials.
    pub rank: Rank,
}

impl LWEInfos for GLWELayout {
    fn n(&self) -> Degree {
        self.n
    }

    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn max_size(&self) -> usize {
        self.k.div_ceil(self.base2k) as usize
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }
}

impl GLWEInfos for GLWELayout {
    fn rank(&self) -> Rank {
        self.rank
    }
}

/// Parameters of a [`GLWE`] narrowed with [`SetK::set_k`]: a [`GLWELayout`] at the lowered
/// precision and the allocated width, which narrowing keeps and a [`GLWELayout`] alone drops.
///
/// A scratch query takes it for an operand its body narrows in place, as queries may size their
/// temporaries off [`LWEInfos::max_size`]. It carries no noise estimate.
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
pub struct GLWENarrowedLayout {
    layout: GLWELayout,
    max_size: usize,
}

impl GLWENarrowedLayout {
    /// The parameters of `infos` at the precision `k`, on its allocated width.
    pub fn new<A: GLWEInfos>(infos: &A, k: TorusPrecision) -> Self {
        Self {
            layout: GLWELayout {
                k,
                ..infos.glwe_layout()
            },
            max_size: infos.max_size(),
        }
    }
}

impl LWEInfos for GLWENarrowedLayout {
    fn n(&self) -> Degree {
        self.layout.n
    }

    fn base2k(&self) -> Base2K {
        self.layout.base2k
    }

    fn max_size(&self) -> usize {
        self.max_size
    }

    fn k(&self) -> TorusPrecision {
        self.layout.k
    }
}

impl GLWEInfos for GLWENarrowedLayout {
    fn rank(&self) -> Rank {
        self.layout.rank
    }
}

/// A GLWE (Generalised LWE) ciphertext over the [ring](crate::layouts#rings) `Rg`,
/// `Z[X]/(X^n + 1)` on the default [`Standard`].
///
/// Wraps a [`VecZnx`] with `rank + 1` columns: the first column is the body
/// polynomial, and the remaining `rank` columns are the mask polynomials.
///
/// `D: Data` is the storage backend (e.g. `AlignedBuf`, `&[u8]`, `&mut [u8]`).
///
/// # Normalized form
///
/// A normalized GLWE is canonical at its `k`: its `ceil(k / base2k)` live limbs
/// hold digits in `[-2^(base2k - 1), 2^(base2k - 1)]`, the low
/// `(base2k - k % base2k) % base2k` bits of the bottom live limb are zero and
/// every limb past the live ones is zero. That is what normalizing at `k`
/// produces.
///
/// # Canonical flag
///
/// [`GLWE::is_canonical`] states that the data is in normalized form.
/// Normalizing operations set it, additions and subtractions clear it, digit
/// permutations keep the source's, lowering `k` clears it. Operations that read
/// the digits through a DFT normalize a flag-clear operand first, unless their
/// API asserts a documented canonical precondition. Serialization
/// rejects a flag-clear GLWE, so a loaded GLWE is flagged canonical; equality
/// ignores the flag.
///
/// # Serialized form
///
/// A stream holds the noise metadata, the [`Statement`](crate::layouts::Statement),
/// `base2k`, `k`, the plaintext metadata and the limbs. A read takes the statement,
/// `base2k` and `k` from the stream.
///
/// # Statement
///
/// The statement is `None` for none, and for an empty one. It is cleared wherever
/// the noise estimate is: by mutable access to the limbs and by narrowing `k`.
/// Equality includes it.
/// Only a `GLWE` stores it: the GLWE views of GGLWE and GGSW rows, tensors and
/// plaintexts report it set and drop a clear, so their data must stay canonical;
/// normalize after writing a flag-clearing result into one.
///
/// # Plaintext metadata
///
/// [`GLWEPlaintextMeta`] records what the plaintext is, for the scheme that
/// manages it; core operations never read or write it.
#[derive(Clone)]
pub struct GLWE<D: Data, W: ZnxWord, Rg: Ring = Standard> {
    pub(crate) noise: Option<crate::ComponentNoise>,
    pub(crate) statement: Option<crate::layouts::Statement>,
    pub(crate) data: VecZnx<D, W, Rg>,
    pub(crate) k: TorusPrecision,
    pub(crate) base2k: Base2K,
    pub(crate) canonical: bool,
    pub(crate) plaintext_meta: Option<GLWEPlaintextMeta>,
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWE<D, W, Rg> {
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

impl<D: Data, W: ZnxWord, Rg: Ring> PartialEq for GLWE<D, W, Rg>
where
    VecZnx<D, W, Rg>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.noise == other.noise
            && self.statement == other.statement
            && self.data == other.data
            && self.k == other.k
            && self.base2k == other.base2k
            && self.plaintext_meta == other.plaintext_meta
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> Eq for GLWE<D, W, Rg> where VecZnx<D, W, Rg>: Eq {}

pub type GLWEBackendRef<'a, BE, Rg = Standard> = GLWE<<BE as Backend>::BufRef<'a>, <BE as Backend>::ZnxWord, Rg>;
pub type GLWEBackendMut<'a, BE, Rg = Standard> = GLWE<<BE as Backend>::BufMut<'a>, <BE as Backend>::ZnxWord, Rg>;

impl<D: Data, W: ZnxWord, Rg: Ring> SetBase2k for GLWE<D, W, Rg> {
    fn set_base2k(&mut self, base2k: Base2K) {
        self.base2k = base2k
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetBase2k for &mut GLWE<D, W, Rg> {
    fn set_base2k(&mut self, base2k: Base2K) {
        self.base2k = base2k
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetK for GLWE<D, W, Rg> {
    /// Narrowing drops the canonical flag and the noise estimate.
    fn set_k(&mut self, k: TorusPrecision) {
        if k < self.k {
            self.canonical = false;
            self.noise = None;
            self.statement = None;
        }
        self.k = k
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetK for &mut GLWE<D, W, Rg> {
    fn set_k(&mut self, k: TorusPrecision) {
        (**self).set_k(k)
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWE<D, W, Rg> {
    /// Returns a shared reference to the underlying [`VecZnx`].
    pub fn data(&self) -> &VecZnx<D, W, Rg> {
        &self.data
    }

    pub fn is_canonical(&self) -> bool {
        self.canonical
    }

    /// For data written directly into the limbs, or to feed tolerated
    /// non-canonical digits to a DFT operation without its normalization.
    pub fn set_canonical(&mut self, canonical: bool) {
        self.canonical = canonical
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWE<D, W, Rg> {
    /// Returns a mutable reference to the underlying [`VecZnx`].
    pub fn data_mut(&mut self) -> &mut VecZnx<D, W, Rg> {
        self.noise = None;
        self.statement = None;
        &mut self.data
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> LWEInfos for GLWE<D, W, Rg> {
    fn noise(&self) -> Option<crate::ComponentNoise> {
        self.noise.clone()
    }

    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn n(&self) -> Degree {
        Degree(self.data.n() as u32)
    }

    fn max_size(&self) -> usize {
        self.data.size()
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWEPlaintextInfos for GLWE<D, W, Rg> {
    fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
        self.plaintext_meta
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetGLWEPlaintextInfos for GLWE<D, W, Rg> {
    fn set_plaintext_meta(&mut self, meta: Option<GLWEPlaintextMeta>) {
        self.plaintext_meta = meta
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWEInfos for GLWE<D, W, Rg> {
    fn rank(&self) -> Rank {
        Rank(self.data.cols() as u32 - 1)
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> ToOwnedDeep for GLWE<D, W, Rg> {
    type Owned = GLWE<AlignedBuf, W, Rg>;
    fn to_owned_deep(&self) -> Self::Owned {
        GLWE {
            noise: self.noise.clone(),
            statement: self.statement.clone(),
            data: self.data.to_owned_deep(),
            base2k: self.base2k,
            k: self.k,
            canonical: self.canonical,
            plaintext_meta: self.plaintext_meta,
        }
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWE<D, W, Rg> {
    /// Rebuilds this backend-owned ciphertext as a host-owned [`GLWE<AlignedBuf, W>`].
    pub fn to_host_owned<BE>(&self) -> GLWE<AlignedBuf, W, Rg>
    where
        BE: Backend<OwnedBuf = D, ZnxWord = W>,
    {
        GLWE {
            noise: self.noise.clone(),
            statement: self.statement.clone(),
            data: self.data.to_host_owned::<BE>(),
            base2k: self.base2k,
            k: self.k,
            canonical: self.canonical,
            plaintext_meta: self.plaintext_meta,
        }
    }

    /// Formats this backend-owned ciphertext through the existing host [`fmt::Display`] implementation.
    pub fn display_host<BE>(&self) -> String
    where
        BE: Backend<OwnedBuf = D, ZnxWord = W>,
    {
        self.to_host_owned::<BE>().to_string()
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWE<D, W, Rg> {
    /// Zero-cost rename when both backends share the same `OwnedBuf`.
    pub fn reinterpret<To>(self) -> GLWE<To::OwnedBuf, To::ZnxWord, Rg>
    where
        To: Backend<OwnedBuf = D, ZnxWord = W>,
    {
        let shape = self.data.shape();
        let data = self.data.into_data();
        GLWE {
            noise: self.noise.clone(),
            statement: self.statement.clone(),
            data: VecZnx::from_shape(data, shape),
            base2k: self.base2k,
            k: self.k,
            canonical: self.canonical,
            plaintext_meta: self.plaintext_meta,
        }
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Debug for GLWE<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Display for GLWE<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GLWE: base2k={} k={}: {}", self.base2k().0, self.k().0, self.data)
    }
}

impl<W: ZnxWord, Rg: Ring> GLWE<AlignedBuf, W, Rg> {
    /// Allocates a new [`GLWE`] with the given parameters.
    pub(crate) fn alloc_from_infos<A>(infos: &A) -> Self
    where
        A: GLWEInfos,
    {
        Self::alloc(infos.n(), infos.base2k(), infos.k(), infos.rank())
    }

    /// Allocates a new [`GLWE`] with the given parameters.
    ///
    /// * `n` -- ring degree.
    /// * `base2k` -- base-2-log of the limb width.
    /// * `k` -- torus precision.
    /// * `rank` -- number of mask polynomials.
    pub(crate) fn alloc(n: Degree, base2k: Base2K, k: TorusPrecision, rank: Rank) -> Self {
        let size: usize = k.0.div_ceil(base2k.0) as usize;
        GLWE {
            noise: None,
            statement: None,
            data: VecZnx::from_data(
                alloc_aligned::<u8>(VecZnx::<AlignedBuf, W, Rg>::bytes_of(n.into(), (rank + 1).into(), size)),
                n.into(),
                (rank + 1).into(),
                size,
            ),
            base2k,
            k,
            canonical: true,
            plaintext_meta: None,
        }
    }

    /// Returns the byte count required for a [`GLWE`] with the given parameters.
    pub fn bytes_of_from_infos<A>(infos: &A) -> usize
    where
        A: GLWEInfos,
    {
        Self::bytes_of(infos.n(), infos.base2k(), infos.k(), infos.rank())
    }

    /// Returns the byte count required for a [`GLWE`] with the given parameters.
    ///
    /// * `n` -- ring degree.
    /// * `base2k` -- base-2-log of the limb width.
    /// * `k` -- torus precision.
    /// * `rank` -- number of mask polynomials.
    pub fn bytes_of(n: Degree, base2k: Base2K, k: TorusPrecision, rank: Rank) -> usize {
        VecZnx::<AlignedBuf, W, Rg>::bytes_of(n.into(), (rank + 1).into(), k.0.div_ceil(base2k.0) as usize)
    }
}

impl<D: HostDataMut, W: ZnxWord, Rg: Ring> ReaderFrom for GLWE<D, W, Rg> {
    /// Deserialises a [`GLWE`] in little-endian binary format, which takes the stream's statement, `base2k` and `k`.
    /// A stream of another ring or of fewer limbs than its `k` needs is [`std::io::ErrorKind::InvalidData`], refused
    /// before its limbs.
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        self.read_expecting(reader, None)
    }
}

impl<D: HostDataMut, W: ZnxWord, Rg: Ring> GLWE<D, W, Rg> {
    /// Deserialises a stream of [`Self::write_live_to`] as [`ReaderFrom::read_from`] does, at this [`GLWE`]'s `base2k`,
    /// `k`, degree, column count and `ceil(k / base2k)` limbs, which it then holds: a stream of others, or of another
    /// ring, is [`std::io::ErrorKind::InvalidData`] before its limbs are read.
    pub fn read_live_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        let live = self.k.as_usize().div_ceil(self.base2k.as_usize());
        self.read_expecting(reader, Some((self.base2k, self.k, self.data.n(), live)))
    }

    /// [`ReaderFrom::read_from`], refusing a stream not of `expected` `(base2k, k, degree, limbs)` before its limbs.
    fn read_expecting<R: std::io::Read>(
        &mut self,
        reader: &mut R,
        expected: Option<(Base2K, TorusPrecision, usize, usize)>,
    ) -> std::io::Result<()> {
        self.noise = None;
        self.statement = None;
        let components = self.data.cols();
        let noise = crate::ComponentNoise::read_optional(reader, components)?;
        let statement = crate::layouts::Statement::read_optional(reader)?;
        let base2k = Base2K(reader.read_u32::<LittleEndian>()?);
        let k = TorusPrecision(reader.read_u32::<LittleEndian>()?);
        if expected.is_some_and(|(want_base2k, want_k, ..)| want_base2k != base2k || want_k != k) {
            return Err(crate::layouts::invalid_serialized_shape());
        }
        let live = crate::layouts::serialized_live_limbs(base2k, k)?;
        let plaintext_meta = GLWEPlaintextMeta::read_from(reader)?;
        let (degree, size) = (expected.map(|(_, _, n, _)| n), expected.map(|(.., size)| size));
        crate::layouts::read_vec_znx_with_shape(&mut self.data, reader, degree, components, size, live)?;
        if let Some(meta) = plaintext_meta {
            meta.validate_degree::<Rg>(self.data.n())?;
        }
        crate::layouts::validate_noise_components(noise.as_ref(), self.data.cols())?;
        self.set_base2k(base2k);
        self.k = k;
        self.noise = noise;
        self.statement = statement;
        self.canonical = true;
        self.plaintext_meta = plaintext_meta;
        Ok(())
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> WriterTo for GLWE<D, W, Rg> {
    /// Serialises the [`GLWE`] in little-endian binary format.
    ///
    /// Fails with [`std::io::ErrorKind::InvalidInput`], writing nothing, when the
    /// canonical flag is clear (normalize first) or when `k` is past the limbs
    /// (narrow it first): a reader would refuse that stream.
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        self.write_metadata_to(writer)?;
        self.data.write_to(writer)
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> GLWE<D, W, Rg> {
    /// Serialises the [`GLWE`] as [`WriterTo::write_to`] does, its first `ceil(k / base2k)` limbs alone, past which a
    /// canonical value is zero: the stream follows `k`, not the allocation, and reads into a [`GLWE`] of that many limbs
    /// or more, of which it keeps that many.
    ///
    /// Fails as [`WriterTo::write_to`] does.
    pub fn write_live_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        poulpy_hal::layouts::assert_dense(&self.data, "GLWE::write_live_to");
        self.write_metadata_to(writer)?;
        let (data, live) = (&self.data, self.k.as_usize().div_ceil(self.base2k.as_usize()));
        VecZnx::<&[u8], W, Rg>::from_data(data.data().as_ref(), data.n(), data.cols(), live).write_to(writer)
    }

    /// Everything [`WriterTo::write_to`] writes before the limbs, after refusing a [`GLWE`] that a reader would refuse.
    fn write_metadata_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        if !self.canonical {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "GLWE is not canonical: normalize it before serializing",
            ));
        }
        crate::layouts::validate_writable_precision(self.base2k, self.k, self.data.size())?;
        crate::layouts::validate_noise_components(self.noise.as_ref(), self.data.cols())?;
        crate::ComponentNoise::write_optional(self.noise.as_ref(), writer)?;
        crate::layouts::Statement::write_optional(self.statement.as_ref(), writer)?;
        writer.write_u32::<LittleEndian>(self.base2k.0)?;
        writer.write_u32::<LittleEndian>(self.k.0)?;
        GLWEPlaintextMeta::write_to(&self.plaintext_meta, writer)
    }
}

pub trait GLWEToBackendRef<BE: Backend, Rg: Ring = Standard>: Sized {
    fn to_backend_ref(&self) -> GLWEBackendRef<'_, BE, Rg>;

    fn is_canonical(&self) -> bool {
        self.to_backend_ref().is_canonical()
    }

    /// Whether a limb-wise operation can read `a` into `self` without normalizing it first:
    /// `a` is canonical, so the limbs `self` drops carry no pending carry, or `self` holds
    /// every limb of `a`.
    fn holds_limbs<A: GLWEToBackendRef<BE, Rg>>(&self, a: &A) -> bool {
        a.is_canonical() || self.to_backend_ref().max_size() >= a.to_backend_ref().max_size()
    }
}

impl<BE: Backend, D: Data, Rg: Ring> GLWEToBackendRef<BE, Rg> for GLWE<D, BE::ZnxWord, Rg>
where
    VecZnx<D, BE::ZnxWord, Rg>: VecZnxToBackendRef<BE, Rg>,
{
    fn to_backend_ref(&self) -> GLWEBackendRef<'_, BE, Rg> {
        GLWE {
            noise: self.noise.clone(),
            statement: self.statement.clone(),
            base2k: self.base2k,
            k: self.k,
            canonical: self.canonical,
            plaintext_meta: self.plaintext_meta,
            data: self.data.to_backend_ref(),
        }
    }
}

pub fn glwe_backend_ref_from_ref<'a, 'b, BE: Backend, Rg: Ring>(
    glwe: &'a GLWE<BE::BufRef<'b>, BE::ZnxWord, Rg>,
) -> GLWEBackendRef<'a, BE, Rg> {
    GLWE {
        noise: crate::layouts::LWEInfos::noise(&glwe),
        statement: glwe.statement.clone(),
        base2k: glwe.base2k,
        k: glwe.k,
        canonical: glwe.canonical,
        plaintext_meta: glwe.plaintext_meta,
        data: poulpy_hal::layouts::vec_znx_backend_ref_from_ref::<BE, Rg>(&glwe.data),
    }
}

impl<BE: Backend, Rg: Ring> GLWEToBackendRef<BE, Rg> for &GLWE<BE::BufRef<'_>, BE::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> GLWEBackendRef<'_, BE, Rg> {
        glwe_backend_ref_from_ref::<BE, Rg>(self)
    }
}

pub fn glwe_backend_ref_from_mut<'a, 'b, BE: Backend, Rg: Ring>(
    glwe: &'a GLWE<BE::BufMut<'b>, BE::ZnxWord, Rg>,
) -> GLWEBackendRef<'a, BE, Rg> {
    GLWE {
        noise: crate::layouts::LWEInfos::noise(&glwe),
        statement: glwe.statement.clone(),
        base2k: glwe.base2k,
        k: glwe.k,
        canonical: glwe.canonical,
        plaintext_meta: glwe.plaintext_meta,
        data: poulpy_hal::layouts::vec_znx_backend_ref_from_mut::<BE, Rg>(&glwe.data),
    }
}

pub trait GLWEToBackendMut<BE: Backend, Rg: Ring = Standard>: GLWEToBackendRef<BE, Rg> {
    /// Backend hook for recording or propagating component noise metadata.
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>);

    /// Sets the owner's statement, stored as `None` when empty; a statement set on the view returned by
    /// [`Self::to_backend_mut`] is lost. Types that carry none ignore it.
    fn set_statement(&mut self, statement: Option<crate::layouts::Statement>);

    /// Borrows coefficients mutably and clears the owner's component noise metadata and statement.
    fn to_backend_mut(&mut self) -> GLWEBackendMut<'_, BE, Rg>;

    /// Sets the owner's canonical flag; a flag set on the view returned by
    /// [`Self::to_backend_mut`] is lost. Types without a flag ignore it.
    fn set_canonical(&mut self, canonical: bool);
}

impl<BE: Backend, D: Data, Rg: Ring> GLWEToBackendMut<BE, Rg> for GLWE<D, BE::ZnxWord, Rg>
where
    VecZnx<D, BE::ZnxWord, Rg>: VecZnxToBackendRef<BE, Rg> + VecZnxToBackendMut<BE, Rg>,
{
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.noise = crate::layouts::checked_noise(metadata, crate::layouts::GLWEInfos::rank(self).as_usize() + 1);
    }

    fn set_statement(&mut self, statement: Option<crate::layouts::Statement>) {
        self.statement = crate::layouts::Statement::stored(statement);
    }

    fn to_backend_mut(&mut self) -> GLWEBackendMut<'_, BE, Rg> {
        self.noise = None;
        self.statement = None;
        GLWE {
            noise: None,
            statement: None,
            base2k: self.base2k,
            k: self.k,
            canonical: self.canonical,
            plaintext_meta: self.plaintext_meta,
            data: self.data.to_backend_mut(),
        }
    }

    fn set_canonical(&mut self, canonical: bool) {
        self.canonical = canonical
    }
}

impl<BE: Backend, Rg: Ring> GLWEToBackendRef<BE, Rg> for &mut GLWE<BE::BufMut<'_>, BE::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> GLWEBackendRef<'_, BE, Rg> {
        glwe_backend_ref_from_mut::<BE, Rg>(self)
    }
}

impl<BE: Backend, Rg: Ring> GLWEToBackendMut<BE, Rg> for &mut GLWE<BE::BufMut<'_>, BE::ZnxWord, Rg> {
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.noise = crate::layouts::checked_noise(metadata, crate::layouts::GLWEInfos::rank(self).as_usize() + 1);
    }

    fn set_statement(&mut self, statement: Option<crate::layouts::Statement>) {
        self.statement = crate::layouts::Statement::stored(statement);
    }

    fn to_backend_mut(&mut self) -> GLWEBackendMut<'_, BE, Rg> {
        glwe_backend_mut_from_mut::<BE, Rg>(self)
    }

    fn set_canonical(&mut self, canonical: bool) {
        self.canonical = canonical
    }
}

pub fn glwe_backend_mut_from_mut<'a, 'b, BE: Backend, Rg: Ring>(
    glwe: &'a mut GLWE<BE::BufMut<'b>, BE::ZnxWord, Rg>,
) -> GLWEBackendMut<'a, BE, Rg> {
    glwe.noise = None;
    glwe.statement = None;
    GLWE {
        noise: None,
        statement: None,
        base2k: glwe.base2k,
        k: glwe.k,
        canonical: glwe.canonical,
        plaintext_meta: glwe.plaintext_meta,
        data: poulpy_hal::layouts::vec_znx_backend_mut_from_mut::<BE, Rg>(&mut glwe.data),
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> GLWE<D, W, Rg> {
    pub(crate) fn record_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.noise = crate::layouts::checked_noise(metadata, self.data.cols());
    }

    pub(crate) fn record_statement(&mut self, statement: Option<crate::layouts::Statement>) {
        self.statement = crate::layouts::Statement::stored(statement);
    }

    pub(crate) fn recorded_statement(&self) -> Option<crate::layouts::Statement> {
        self.statement.clone()
    }
}

#[cfg(test)]
pub(in crate::layouts) mod tests {
    use std::io::ErrorKind;

    use poulpy_hal::layouts::{ConjugateInvariant, HostBytesBackend, Module};

    use super::*;
    use crate::layouts::{GLWEAlloc, GLWELayout, Scale, SlotsKind};

    #[test]
    fn mutable_access_clears_metadata() {
        use poulpy_hal::layouts::HostBytesBackend;
        let mut glwe = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(33), Rank(1));
        let fresh = Some(crate::ComponentNoise::from_secret(crate::Distribution::TernaryProb(0.5), 1));
        GLWEToBackendMut::<HostBytesBackend>::set_noise(&mut glwe, fresh.clone());
        assert_eq!(GLWEToBackendRef::<HostBytesBackend>::to_backend_ref(&glwe).noise(), fresh);
        assert_eq!(GLWEToBackendMut::<HostBytesBackend>::to_backend_mut(&mut glwe).noise(), None);
        assert_eq!(glwe.noise(), None);
        GLWEToBackendMut::<HostBytesBackend>::set_noise(&mut glwe, fresh.clone());
        glwe.data_mut();
        assert_eq!(glwe.noise(), None);
        GLWEToBackendMut::<HostBytesBackend>::set_noise(&mut glwe, fresh.clone());
        glwe.set_k(TorusPrecision(40));
        assert_eq!(glwe.noise(), fresh);
        glwe.set_k(TorusPrecision(30));
        assert_eq!(glwe.noise(), None);

        // The statement is cleared where the noise estimate is.
        let statement = crate::layouts::Statement::from(&b"statement"[..]);
        glwe.set_statement(Some(statement.clone()));
        assert_eq!(
            GLWEToBackendRef::<HostBytesBackend>::to_backend_ref(&glwe).statement(),
            Some(&statement)
        );
        assert_eq!(
            GLWEToBackendMut::<HostBytesBackend>::to_backend_mut(&mut glwe).statement(),
            None
        );
        assert_eq!(glwe.statement(), None);
        glwe.set_statement(Some(statement.clone()));
        glwe.data_mut();
        assert_eq!(glwe.statement(), None);
        glwe.set_statement(Some(statement.clone()));
        glwe.set_k(TorusPrecision(40));
        assert_eq!(glwe.statement(), Some(&statement));
        glwe.set_k(TorusPrecision(20));
        assert_eq!(glwe.statement(), None);
        // An empty statement is none.
        glwe.set_statement(Some(crate::layouts::Statement::default()));
        assert_eq!(glwe.statement(), None);
    }

    #[test]
    fn failed_rank_change_read_clears_old_metadata() {
        use crate::{ComponentNoise, Distribution};
        let mut source = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(33), Rank(1));
        source.noise = Some(ComponentNoise::from_secret_at(Distribution::TernaryProb(0.3), source.k(), 1));
        let mut receiver = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(33), Rank(2));
        receiver.noise = Some(ComponentNoise::from_secret_at(
            Distribution::TernaryProb(0.3),
            receiver.k(),
            2,
        ));
        let mut bytes = Vec::new();
        source.write_to(&mut bytes).unwrap();
        assert!(receiver.read_from(&mut bytes.as_slice()).is_err());
        assert!(receiver.noise().is_none());
        receiver.write_to(&mut Vec::new()).unwrap();
    }

    #[test]
    fn serialization_rejects_noise_with_a_different_component_count() {
        let mut glwe = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(33), Rank(1));
        let invalid = crate::ComponentNoise::from_secret_at(crate::Distribution::TernaryProb(0.5), glwe.k(), 2);

        let mut no_noise = Vec::new();
        crate::ComponentNoise::write_optional(None, &mut no_noise).unwrap();
        let mut valid = Vec::new();
        glwe.write_to(&mut valid).unwrap();
        let mut invalid_stream = Vec::new();
        crate::ComponentNoise::write_optional(Some(&invalid), &mut invalid_stream).unwrap();
        invalid_stream.extend_from_slice(&valid[no_noise.len()..]);
        assert_eq!(
            glwe.read_from(&mut invalid_stream.as_slice()).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        assert!(glwe.noise().is_none());

        glwe.noise = Some(invalid);
        let mut output = Vec::new();
        assert_eq!(
            glwe.write_to(&mut output).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        assert!(output.is_empty());
    }

    #[test]
    fn write_to_rejects_flag_clear_glwe() {
        let mut glwe = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(33), Rank(1));
        glwe.set_canonical(false);
        let mut bytes = Vec::new();
        let err = glwe.write_to(&mut bytes).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(bytes.is_empty());
        glwe.set_canonical(true);
        glwe.write_to(&mut bytes).unwrap();
    }

    #[test]
    fn write_live_to_writes_the_limbs_of_k() {
        use poulpy_hal::layouts::{ZnxView, ZnxViewMut};
        let mut glwe = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(33), Rank(1));
        for col in 0..2 {
            for limb in 0..2 {
                let values = glwe.data_mut().at_mut(col, limb);
                values
                    .iter_mut()
                    .enumerate()
                    .for_each(|(i, x)| *x = (i + col + limb) as i64 % 7 - 3);
            }
        }
        // Two live limbs at `k = 20`, the third zero as a canonical value's.
        glwe.set_k(TorusPrecision(20));
        glwe.set_canonical(true);
        let (mut live, mut full) = (Vec::new(), Vec::new());
        glwe.write_live_to(&mut live).unwrap();
        glwe.write_to(&mut full).unwrap();
        // The receiver takes the precision of the stream, not the one it was allocated at.
        let mut back = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(24), Rank(1));
        back.data_mut().at_mut(0, 0)[0] = 9;
        back.read_from(&mut live.as_slice()).unwrap();
        assert_eq!(back.data().size(), 2);
        assert_eq!(back.k(), TorusPrecision(20));
        for col in 0..2 {
            for limb in 0..2 {
                assert_eq!(back.data().at(col, limb), glwe.data().at(col, limb), "col {col} limb {limb}");
            }
        }
        // The stream of every allocated limb does not fit the live allocation.
        assert_eq!(
            back.read_from(&mut full.as_slice()).unwrap_err().kind(),
            ErrorKind::InvalidData
        );
        glwe.set_canonical(false);
        assert_eq!(
            glwe.write_live_to(&mut Vec::new()).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn read_live_from_refuses_another_shape_before_its_limbs() {
        use poulpy_hal::layouts::{ZnxView, ZnxViewMut};
        let live = |n: u32, base2k: u32, k: u32| {
            let mut glwe = GLWE::<AlignedBuf, i64>::alloc(Degree(n), Base2K(base2k), TorusPrecision(k), Rank(1));
            glwe.set_canonical(true);
            let mut bytes = Vec::new();
            glwe.write_live_to(&mut bytes).unwrap();
            bytes
        };
        let mut receiver = GLWE::<AlignedBuf, i64>::alloc(Degree(16), Base2K(12), TorusPrecision(24), Rank(1));
        receiver.data_mut().at_mut(0, 0)[0] = 9;
        let before = (receiver.data().raw().to_vec(), receiver.data().size());
        let other_ring = {
            let mut glwe =
                GLWE::<AlignedBuf, i64, ConjugateInvariant>::alloc(Degree(16), Base2K(12), TorusPrecision(24), Rank(1));
            glwe.set_canonical(true);
            let mut bytes = Vec::new();
            glwe.write_live_to(&mut bytes).unwrap();
            bytes
        };
        for (label, bytes) in [
            ("degree", live(8, 12, 24)),
            ("radix", live(16, 11, 24)),
            ("limbs", live(16, 12, 36)),
            ("precision", live(16, 12, 20)),
            ("ring", other_ring),
        ] {
            let err = receiver.read_live_from(&mut bytes.as_slice()).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidData, "{label}");
            assert!(
                (receiver.data().raw().to_vec(), receiver.data().size()) == before,
                "{label}: the limbs changed"
            );
        }
        receiver.read_live_from(&mut live(16, 12, 24).as_slice()).unwrap();

        // At `k = 0` no limb is live: the stream holds none.
        let mut zero = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(0), Rank(1));
        zero.read_live_from(&mut live(8, 12, 0).as_slice()).unwrap();
        assert_eq!(zero.data().size(), 0);
    }

    #[test]
    fn write_to_refuses_what_a_reader_refuses() {
        // Three limbs at radix 12 hold at most `k = 36`.
        let mut glwe = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(33), Rank(1));
        glwe.set_k(TorusPrecision(37));
        for write in [GLWE::write_to::<Vec<u8>>, GLWE::write_live_to::<Vec<u8>>] {
            let mut bytes = Vec::new();
            assert_eq!(write(&glwe, &mut bytes).unwrap_err().kind(), ErrorKind::InvalidInput);
            assert!(bytes.is_empty());
        }
        glwe.set_k(TorusPrecision(36));
        glwe.set_canonical(true);
        glwe.write_to(&mut Vec::new()).unwrap();
    }

    #[test]
    fn read_from_refuses_a_precision_past_the_limbs() {
        let mut glwe = GLWE::<AlignedBuf, i64>::alloc(Degree(8), Base2K(12), TorusPrecision(33), Rank(1));
        let mut noise = Vec::new();
        crate::ComponentNoise::write_optional(None, &mut noise).unwrap();
        // The statement, eight bytes for none, follows the noise metadata, then `base2k` and `k`.
        let (base2k, k) = (noise.len() + 8..noise.len() + 12, noise.len() + 12..noise.len() + 16);
        let mut valid = Vec::new();
        glwe.write_to(&mut valid).unwrap();
        assert_eq!(valid[k.clone()], 33u32.to_le_bytes());
        let limbs = 8 * 2 * 3 * size_of::<i64>();

        // Three limbs at radix 12 hold at most `k = 36`.
        let mut wide = valid.clone();
        wide[k.clone()].copy_from_slice(&37u32.to_le_bytes());
        let mut reader = wide.as_slice();
        assert_eq!(glwe.read_from(&mut reader).unwrap_err().kind(), ErrorKind::InvalidData);
        assert_eq!(reader.len(), limbs, "the precision must be refused before the limbs");
        assert_eq!(glwe.k(), TorusPrecision(33));

        let mut zero_radix = valid.clone();
        zero_radix[base2k].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            glwe.read_from(&mut zero_radix.as_slice()).unwrap_err().kind(),
            ErrorKind::InvalidData
        );

        let mut narrow = valid;
        narrow[k].copy_from_slice(&30u32.to_le_bytes());
        glwe.read_from(&mut narrow.as_slice()).unwrap();
        assert_eq!(glwe.k(), TorusPrecision(30));
        assert_eq!(glwe.data().size(), 3);
    }

    pub(in crate::layouts) fn layout(n: u32, k: u32) -> GLWELayout {
        GLWELayout {
            n: Degree(n),
            base2k: Base2K(16),
            k: TorusPrecision(k),
            rank: Rank(1),
        }
    }

    pub(in crate::layouts) const SPARSE_META: GLWEPlaintextMeta = GLWEPlaintextMeta {
        slot_layout: crate::layouts::SlotLayout::Full,
        scale: Scale::Log(8),
        slots: SlotsKind::Real,
        log_sparsity: 7,
    };

    pub(in crate::layouts) fn assert_accepts_larger_serialized_degree<T>(mut source: T, mut receiver: T)
    where
        T: ReaderFrom + WriterTo + LWEInfos + SetGLWEPlaintextInfos,
    {
        assert_eq!(source.n(), Degree(128));
        assert_eq!(receiver.n(), Degree(64));
        assert_eq!(receiver.k(), source.k());
        source.set_plaintext_meta(Some(SPARSE_META));
        let mut bytes = Vec::new();
        source.write_to(&mut bytes).unwrap();

        receiver.read_from(&mut bytes.as_slice()).unwrap();

        assert_eq!(receiver.n(), source.n());
        assert_eq!(receiver.k(), source.k());
        assert_eq!(receiver.plaintext_meta(), Some(SPARSE_META));
        let mut round_trip = Vec::new();
        receiver.write_to(&mut round_trip).unwrap();
        assert!(round_trip == bytes, "a read plaintext serializes as the original");
    }

    pub(in crate::layouts) fn assert_rejects_sparsity_exceeding_serialized_degree<T>(mut source: T, mut receiver: T)
    where
        T: ReaderFrom + WriterTo + LWEInfos + SetGLWEPlaintextInfos,
    {
        assert_eq!(source.n(), Degree(64));
        assert_eq!(receiver.n(), Degree(128));
        assert_eq!(receiver.k(), source.k());
        // Sparsity 7 fits the receiver's initial degree, but not the stream's degree.
        source.set_plaintext_meta(Some(SPARSE_META));
        let mut bytes = Vec::new();
        source.write_to(&mut bytes).unwrap();

        let error = receiver.read_from(&mut bytes.as_slice()).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert!(error.to_string().contains("sparsity"));
        assert!(receiver.plaintext_meta().is_none());
    }

    #[test]
    fn glwe_reader_accepts_sparsity_for_larger_serialized_degree() {
        let module = Module::<HostBytesBackend>::new(128);
        let source = module.glwe_alloc_from_infos::<_, Standard>(&layout(128, 16));
        // Two limbs at degree 64 reserve the same space as one limb at degree 128.
        let mut receiver = module.glwe_alloc_from_infos(&layout(64, 32));
        receiver.set_k(TorusPrecision(16));
        assert_accepts_larger_serialized_degree(source, receiver);
    }

    #[test]
    fn glwe_reader_rejects_sparsity_exceeding_smaller_serialized_degree() {
        let module = Module::<HostBytesBackend>::new(128);
        let source = module.glwe_alloc_from_infos::<_, Standard>(&layout(64, 16));
        let receiver = module.glwe_alloc_from_infos(&layout(128, 16));
        assert_rejects_sparsity_exceeding_serialized_degree(source, receiver);
    }
}
