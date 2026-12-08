//! The GBFV ciphertext: a GLWE ciphertext that records its plaintext modulus.

use std::{
    fmt,
    io::{self, Read},
    ops::{Deref, DerefMut},
    sync::Arc,
};

use dashu_int::{
    IBig, UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    ComponentNoise, GLWEBytesOf, ScratchArenaTakeGLWE, TransferInto,
    layouts::{
        Base2K, Degree, GLWE, GLWEAlloc, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GLWEViewMut,
        GLWEViewRef, LWEInfos, ModuleCoreAlloc, Rank, SetK, Statement, TorusPrecision, glwe_backend_ref_from_ref,
    },
};
use poulpy_hal::layouts::{
    Backend, CopyFromHost, CopyToHost, Data, HostDataMut, HostDataRef, Module, ReaderFrom, ScratchArena, Standard, WriterTo,
    ZnxWord,
};

use super::GBFVPlaintextModulus;

/// A GBFV ciphertext: a [`GLWE`] ciphertext of a message modulo the plaintext modulus `t`,
/// which it records.
///
/// Encryption sets `t`; a freshly allocated ciphertext has none, and decryption refuses it.
///
/// # Serialization
///
/// [`WriterTo`] writes the recorded `t`, then the format of the inner [`GLWE`], every field
/// little-endian: the `u32` count `n_t` of the coefficients of `t` in its smallest subring, the
/// `u32` width `w` in bytes of each coefficient, then the `n_t` coefficients, lowest degree
/// first, each in `w` bytes of two's complement. The format holds a `t` of at most
/// [`PTXT_MOD_MAX_DEGREE`] coefficients and [`PTXT_MOD_MAX_BYTES`] bytes of them. It refuses,
/// writing nothing, a ciphertext that records no `t`, a `t` past those bounds, or a ciphertext
/// whose canonical flag is clear, with [`std::io::ErrorKind::InvalidInput`].
///
/// [`ReaderFrom`] reads `t` first and refuses with [`std::io::ErrorKind::InvalidData`], before
/// the inner [`GLWE`] is read and the receiver changed, a count `n_t` that is not a power of two
/// at most the receiver's degree, a zero width, a `t` past the bounds of the format, checked on
/// the header before its coefficients are read, or coefficients that are not a plaintext modulus
/// (zero or a unit); it then reads the inner [`GLWE`] as core does, which refuses a stream of
/// another shape or ring, and records `t` once that payload is read.
pub struct GBFVCiphertext<D: Data, W: ZnxWord> {
    inner: GLWE<D, W>,
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
}

/// The most coefficients `n_t` of a `t` the [serialization format](GBFVCiphertext) holds. Reading
/// rebuilds the inverse of `t`, at a cost growing with the cube of `n_t` times the width of its
/// coefficients: this bound and [`PTXT_MOD_MAX_BYTES`] cap the work a stream can ask of a reader.
/// It holds `X - 2` at degree 512, which already has a characteristic of 513 bits.
pub const PTXT_MOD_MAX_DEGREE: usize = 512;

/// The most bytes of coefficients, `n_t w`, of a `t` the [serialization format](GBFVCiphertext)
/// holds, for the reason given on [`PTXT_MOD_MAX_DEGREE`]: 256 coefficients of 256 bits.
pub const PTXT_MOD_MAX_BYTES: usize = 8192;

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

// Without this, `ct.clone()` silently resolves through `Deref` to `GLWE::clone`.
impl<D: Data, W: ZnxWord> Clone for GBFVCiphertext<D, W>
where
    GLWE<D, W>: Clone,
{
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            ptxt_mod: self.ptxt_mod.clone(),
        }
    }
}

impl<D1, D2, W> TransferInto<GBFVCiphertext<D2, W>> for GBFVCiphertext<D1, W>
where
    D1: Data + CopyToHost,
    D2: Data + CopyFromHost,
    W: ZnxWord,
{
    /// Moves the inner [`GLWE`], which asserts every layout parameter and shape equal and copies
    /// its metadata, and records the plaintext modulus of `self`, or none.
    fn transfer_into(&self, dst: &mut GBFVCiphertext<D2, W>) {
        self.inner.transfer_into(&mut dst.inner);
        dst.ptxt_mod = self.ptxt_mod.clone();
    }
}

impl<D: HostDataRef, W: ZnxWord> WriterTo for GBFVCiphertext<D, W> {
    /// The format documented on [`GBFVCiphertext`]: `t`, then the inner [`GLWE`].
    fn write_to<Wr: io::Write>(&self, writer: &mut Wr) -> io::Result<()> {
        let refused = |what: &str| io::Error::new(io::ErrorKind::InvalidInput, format!("GBFV ciphertext: {what}"));
        let ptxt_mod: &GBFVPlaintextModulus = self
            .ptxt_mod
            .as_deref()
            .ok_or_else(|| refused("it records no plaintext modulus"))?;
        if !self.inner.is_canonical() {
            return Err(refused("it is not canonical: normalize it before serializing"));
        }
        // Two's complement holds `c` in `bits(|c|) + 1` bits.
        let width: usize = ptxt_mod
            .ptxt_mod()
            .iter()
            .map(|c| (c.unsigned_abs().bit_len() + 1).div_ceil(8))
            .max()
            .unwrap_or(1);
        if !within_format(ptxt_mod.n(), width) {
            return Err(refused(PTXT_MOD_PAST_FORMAT));
        }
        let header: [u32; 2] = [ptxt_mod.n() as u32, width as u32];
        for field in header {
            writer.write_all(&field.to_le_bytes())?;
        }
        let modulus: IBig = IBig::ONE << (8 * width);
        for c in ptxt_mod.ptxt_mod() {
            let wrapped: IBig = if *c < IBig::ZERO { c + &modulus } else { c.clone() };
            let mut bytes: Vec<u8> = UBig::try_from(wrapped)
                .expect("a wrapped coefficient is non-negative")
                .to_le_bytes()
                .into_vec();
            bytes.resize(width, 0);
            writer.write_all(&bytes)?;
        }
        self.inner.write_to(writer)
    }
}

/// The refusal of a `t` past the bounds of the format, by the writer and the reader alike.
const PTXT_MOD_PAST_FORMAT: &str = "the plaintext modulus exceeds the degree or byte bound of the format";

/// Whether `count` coefficients of `width` bytes are within [`PTXT_MOD_MAX_DEGREE`] and
/// [`PTXT_MOD_MAX_BYTES`].
fn within_format(count: usize, width: usize) -> bool {
    count <= PTXT_MOD_MAX_DEGREE && count.checked_mul(width).is_some_and(|len| len <= PTXT_MOD_MAX_BYTES)
}

impl<D: HostDataMut, W: ZnxWord> ReaderFrom for GBFVCiphertext<D, W> {
    /// Reads the format documented on [`GBFVCiphertext`], refusing a malformed `t` before
    /// reading the inner [`GLWE`] and recording `t` after it.
    fn read_from<Rd: io::Read>(&mut self, reader: &mut Rd) -> io::Result<()> {
        let malformed = |what: String| io::Error::new(io::ErrorKind::InvalidData, format!("GBFV ciphertext: {what}"));
        let mut field = [0u8; 4];
        reader.read_exact(&mut field)?;
        let count: u32 = u32::from_le_bytes(field);
        reader.read_exact(&mut field)?;
        let width: u32 = u32::from_le_bytes(field);
        let (count, width): (usize, usize) = (
            usize::try_from(count).map_err(|_| malformed("the plaintext modulus degree overflows usize".into()))?,
            usize::try_from(width).map_err(|_| malformed("the coefficient width overflows usize".into()))?,
        );
        if !count.is_power_of_two() || count > self.n().as_usize() {
            return Err(malformed(
                "the plaintext modulus degree must be a power of two at most the ciphertext degree".into(),
            ));
        }
        if width == 0 {
            return Err(malformed("the coefficient width must be positive".into()));
        }
        if !within_format(count, width) {
            return Err(malformed(PTXT_MOD_PAST_FORMAT.into()));
        }
        let len: usize = count * width;
        let mut bytes: Vec<u8> = Vec::new();
        reader.by_ref().take(len as u64).read_to_end(&mut bytes)?;
        if bytes.len() != len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let (modulus, half): (IBig, UBig) = (IBig::ONE << (8 * width), UBig::ONE << (8 * width - 1));
        let coeffs: Vec<IBig> = bytes
            .chunks_exact(width)
            .map(|chunk| {
                let value: UBig = UBig::from_le_bytes(chunk);
                if value >= half {
                    IBig::from(value) - &modulus
                } else {
                    IBig::from(value)
                }
            })
            .collect();
        let ptxt_mod: GBFVPlaintextModulus = GBFVPlaintextModulus::from_coeffs(coeffs).map_err(|e| malformed(e.to_string()))?;
        self.inner.read_from(reader)?;
        self.ptxt_mod = Some(Arc::new(ptxt_mod));
        Ok(())
    }
}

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
            .field("ptxt_mod", &self.ptxt_mod.as_deref())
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

    fn set_statement(&mut self, statement: Option<Statement>) {
        GLWEToBackendMut::<BE>::set_statement(&mut self.inner, statement);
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

    /// Allocates the zero ciphertext of the module degree, `base2k`, precision `k` and `rank`,
    /// without a plaintext modulus.
    fn gbfv_ciphertext_alloc(&self, base2k: Base2K, k: TorusPrecision, rank: Rank) -> GBFVCiphertextOwned<BE> {
        GBFVCiphertext {
            inner: self.glwe_alloc(base2k, k, rank),
            ptxt_mod: None,
        }
    }
}

impl<BE: Backend> GBFVCiphertextAlloc<BE> for Module<BE> where
    Module<BE>: GLWEAlloc + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
{
}

/// Sizes [`GBFVCiphertext`]s on a [`Module`]: the bytes of their GLWE ciphertext.
pub trait GBFVCiphertextBytesOf<BE: Backend>: GLWEBytesOf<BE> {
    /// Bytes of a ciphertext of degree `n`, `base2k`, precision `k` and `rank`.
    fn gbfv_ciphertext_bytes_of(&self, n: Degree, base2k: Base2K, k: TorusPrecision, rank: Rank) -> usize {
        self.glwe_bytes_of(n, base2k, k, rank)
    }

    /// Bytes of a ciphertext of the layout of `infos`.
    fn gbfv_ciphertext_bytes_of_from_infos<A: GLWEInfos>(&self, infos: &A) -> usize {
        self.glwe_bytes_of_from_infos(infos)
    }
}

impl<BE: Backend> GBFVCiphertextBytesOf<BE> for Module<BE> {}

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
            .field("ptxt_mod", &self.ptxt_mod.as_deref())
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
/// [`SetK`] does: narrowing drops the canonical flag and the noise
/// estimate.
impl<D: Data, W: ZnxWord> SetK for GBFVCiphertext<D, W> {
    fn set_k(&mut self, k: TorusPrecision) {
        self.inner.set_k(k);
    }
}

/// Narrows or widens the precision of the carved ciphertext within its allocation, as core's
/// [`SetK`] does: narrowing drops the canonical flag and the noise
/// estimate.
impl<BE: Backend> SetK for GBFVCiphertextViewMut<'_, BE> {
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

    fn set_statement(&mut self, statement: Option<Statement>) {
        GLWEToBackendMut::<BE>::set_statement(&mut self.inner, statement);
    }
}

/// A GLWE ciphertext core hands over as a view, read as a GBFV ciphertext of the plaintext modulus
/// the caller knows it to encrypt under, its data borrowed.
pub(crate) struct GBFVCiphertextViewRef<'a, BE: Backend> {
    inner: GLWEViewRef<'a, BE>,
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
}

impl<'a, BE: Backend + 'a> GBFVCiphertextViewRef<'a, BE> {
    /// `ct` read as a ciphertext of `ptxt_mod`.
    pub(crate) fn of(ct: &'a GLWEBackendRef<'_, BE>, ptxt_mod: Arc<GBFVPlaintextModulus>) -> Self {
        Self {
            inner: GLWEViewRef::from_inner(glwe_backend_ref_from_ref::<BE, Standard>(ct)),
            ptxt_mod: Some(ptxt_mod),
        }
    }
}

impl<BE: Backend> GBFVInfos for GBFVCiphertextViewRef<'_, BE> {
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }
}

impl<BE: Backend> LWEInfos for GBFVCiphertextViewRef<'_, BE> {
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

impl<BE: Backend> GLWEInfos for GBFVCiphertextViewRef<'_, BE> {
    fn rank(&self) -> Rank {
        self.inner.rank()
    }
}

impl<'a, BE: Backend + 'a> GLWEToBackendRef<BE> for GBFVCiphertextViewRef<'a, BE> {
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
        GLWEToBackendRef::to_backend_ref(&self.inner)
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

/// A GBFV ciphertext operand read on the backend: its GLWE view and layout and the plaintext
/// modulus it records. Implemented for every type with the three.
pub trait GBFVCiphertextToBackendRef<BE: Backend>: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos {}

impl<BE: Backend, T> GBFVCiphertextToBackendRef<BE> for T where T: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos {}

/// A GBFV ciphertext operand written on the backend, which records the plaintext modulus of the
/// result and whose precision an operation may lower. Implemented for every type with these bounds.
pub trait GBFVCiphertextToBackendMut<BE: Backend>:
    GBFVCiphertextToBackendRef<BE> + GLWEToBackendMut<BE> + SetGBFVInfos + SetK
{
}

impl<BE: Backend, T> GBFVCiphertextToBackendMut<BE> for T where T: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos + SetK {}

/// The GLWE layout of `infos` at the precision `k`: its degree, `base2k` and rank.
pub(crate) fn layout_at<A: GLWEInfos>(infos: &A, k: TorusPrecision) -> GLWELayout {
    GLWELayout {
        k,
        ..infos.glwe_layout()
    }
}

#[cfg(test)]
mod tests {
    use poulpy_core::layouts::Rank;
    use poulpy_hal::layouts::{HostBytesBackend, ZnxViewMut};

    use super::*;

    type BE = HostBytesBackend;

    fn layout(n: usize) -> GLWELayout {
        GLWELayout {
            n: n.into(),
            base2k: 12usize.into(),
            k: 36usize.into(),
            rank: Rank(1),
        }
    }

    /// A ciphertext of `layout(n)` holding balanced digits from `seed`, recording `t` when given.
    fn ciphertext(module: &Module<BE>, n: usize, seed: i64, t: Option<&[i64]>) -> GBFVCiphertextOwned<BE> {
        let mut ct = module.gbfv_ciphertext_alloc_from_infos(&layout(n));
        ct.data_mut()
            .raw_mut()
            .iter_mut()
            .enumerate()
            .for_each(|(i, x)| *x = (i as i64 * 7 + seed) % 11 - 5);
        if let Some(t) = t {
            ct.set_ptxt_mod(Arc::new(GBFVPlaintextModulus::new(t).unwrap()));
        }
        ct
    }

    fn bytes_of(ct: &GBFVCiphertextOwned<BE>) -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::new();
        ct.write_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn round_trip_carries_t_into_a_receiver_holding_another() {
        let module: Module<BE> = Module::new(16);
        let moduli: [&[i64]; 4] = [&[-7], &[-2, 1], &[3, -2, 0, -2], &[4_179_340_454_199_820_289, -1]];
        for t in moduli {
            let ct = ciphertext(&module, 16, 3, Some(t));
            let bytes: Vec<u8> = bytes_of(&ct);
            let mut back = ciphertext(&module, 16, 8, Some(&[65_537]));
            back.read_from(&mut bytes.as_slice()).unwrap();
            assert!(back == ct, "t={t:?}: the read ciphertext differs");
            assert!(
                bytes_of(&back) == bytes,
                "t={t:?}: a read ciphertext serializes as the original"
            );
        }
    }

    #[test]
    fn t_precedes_the_glwe_format_in_two_s_complement() {
        let module: Module<BE> = Module::new(16);
        let ct = ciphertext(&module, 16, 3, Some(&[-2, 1]));
        let bytes: Vec<u8> = bytes_of(&ct);
        assert_eq!(bytes[..10], [2, 0, 0, 0, 1, 0, 0, 0, 0xFE, 0x01]);
        let mut inner: Vec<u8> = Vec::new();
        ct.inner.write_to(&mut inner).unwrap();
        assert!(bytes[10..] == inner[..], "the GLWE format follows t");
    }

    #[test]
    fn writer_refuses_a_ciphertext_without_t_or_flag_clear() {
        let module: Module<BE> = Module::new(16);
        let mut bytes: Vec<u8> = Vec::new();
        let err = ciphertext(&module, 16, 3, None).write_to(&mut bytes).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(err.to_string(), "GBFV ciphertext: it records no plaintext modulus");
        let mut flag_clear = ciphertext(&module, 16, 3, Some(&[-7]));
        GLWEToBackendMut::<BE>::set_canonical(&mut flag_clear, false);
        let err = flag_clear.write_to(&mut bytes).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            err.to_string(),
            "GBFV ciphertext: it is not canonical: normalize it before serializing"
        );
        assert!(bytes.is_empty(), "a refused write wrote bytes");
    }

    #[test]
    fn reader_refuses_a_malformed_t_leaving_the_receiver() {
        let module: Module<BE> = Module::new(16);
        let glwe: Vec<u8> = {
            let mut inner: Vec<u8> = Vec::new();
            ciphertext(&module, 16, 3, None).inner.write_to(&mut inner).unwrap();
            inner
        };
        let header = |count: u32, width: u32| [count.to_le_bytes(), width.to_le_bytes()].concat();
        const DEGREE: &str = "GBFV ciphertext: the plaintext modulus degree must be a power of two at most the ciphertext degree";
        let cases: [(Vec<u8>, io::ErrorKind, &str); 7] = [
            (
                [header(3, 1), vec![1, 2, 3], glwe.clone()].concat(),
                io::ErrorKind::InvalidData,
                DEGREE,
            ),
            ([header(0, 1), glwe.clone()].concat(), io::ErrorKind::InvalidData, DEGREE),
            (
                [header(32, 1), vec![1; 32], glwe.clone()].concat(),
                io::ErrorKind::InvalidData,
                DEGREE,
            ),
            (
                [header(1, 0), glwe.clone()].concat(),
                io::ErrorKind::InvalidData,
                "GBFV ciphertext: the coefficient width must be positive",
            ),
            (
                [header(2, 1), vec![0, 0], glwe.clone()].concat(),
                io::ErrorKind::InvalidData,
                "GBFV ciphertext: plaintext modulus: must be non-zero",
            ),
            (
                [header(2, 1), vec![0, 1], glwe.clone()].concat(),
                io::ErrorKind::InvalidData,
                "GBFV ciphertext: plaintext modulus: must not be a unit",
            ),
            ([header(4, 2), vec![1, 0, 2]].concat(), io::ErrorKind::UnexpectedEof, ""),
        ];
        for (bytes, kind, message) in cases {
            let mut receiver = ciphertext(&module, 16, 8, Some(&[65_537]));
            let before = receiver.clone();
            let err = receiver.read_from(&mut bytes.as_slice()).unwrap_err();
            assert_eq!(err.kind(), kind, "{message}");
            if !message.is_empty() {
                assert_eq!(err.to_string(), message);
            }
            assert!(receiver == before, "{message}: a refused read changed the receiver");
        }
    }

    /// `X - 2` in the ring of degree `n`, which it needs whole: `n_t = n`.
    fn binomial(n: usize) -> Arc<GBFVPlaintextModulus> {
        let mut coeffs: Vec<i64> = vec![0; n];
        coeffs[0] = -2;
        coeffs[1] = 1;
        Arc::new(GBFVPlaintextModulus::new(&coeffs).unwrap())
    }

    /// The format holds `t` up to its degree and byte bounds: `X - 2` at degree 512 round-trips,
    /// and the writer refuses, writing nothing, `X - 2` at degree 1024 and a constant of 8193
    /// bytes.
    #[test]
    fn writer_refuses_a_t_past_the_bounds_of_the_format() {
        let module: Module<BE> = Module::new(1024);
        let mut ct = ciphertext(&module, 1024, 3, None);
        ct.set_ptxt_mod(binomial(PTXT_MOD_MAX_DEGREE));
        let bytes: Vec<u8> = bytes_of(&ct);
        let mut back = ciphertext(&module, 1024, 8, Some(&[65_537]));
        back.read_from(&mut bytes.as_slice()).unwrap();
        assert!(back == ct, "the widest t the format holds does not round-trip");

        let wide: IBig = IBig::ONE << (8 * PTXT_MOD_MAX_BYTES);
        for t in [
            binomial(2 * PTXT_MOD_MAX_DEGREE),
            Arc::new(GBFVPlaintextModulus::from_coeffs(vec![wide]).unwrap()),
        ] {
            ct.set_ptxt_mod(t);
            let mut bytes: Vec<u8> = Vec::new();
            let err = ct.write_to(&mut bytes).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(
                err.to_string(),
                "GBFV ciphertext: the plaintext modulus exceeds the degree or byte bound of the format"
            );
            assert!(bytes.is_empty(), "a refused write wrote bytes");
        }
    }

    /// The reader refuses, from the header alone, a `t` past the degree or byte bound of the
    /// format, even under a receiver of a degree that holds it, so it never rebuilds the inverse
    /// of a hostile `t`: the streams end at the header, and the receiver is unchanged.
    #[test]
    fn reader_refuses_a_t_past_the_bounds_of_the_format_from_its_header() {
        let module: Module<BE> = Module::new(2048);
        let header = |count: u32, width: u32| [count.to_le_bytes(), width.to_le_bytes()].concat();
        let max_degree: u32 = PTXT_MOD_MAX_DEGREE as u32;
        for stream in [
            header(2 * max_degree, 1),
            header(max_degree, (PTXT_MOD_MAX_BYTES / PTXT_MOD_MAX_DEGREE) as u32 + 1),
            header(1, PTXT_MOD_MAX_BYTES as u32 + 1),
            header(1, u32::MAX),
        ] {
            let mut receiver = ciphertext(&module, 2048, 8, Some(&[65_537]));
            let before = receiver.clone();
            let err = receiver.read_from(&mut stream.as_slice()).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert_eq!(
                err.to_string(),
                "GBFV ciphertext: the plaintext modulus exceeds the degree or byte bound of the format"
            );
            assert!(receiver == before, "a refused read changed the receiver");
        }
    }

    #[test]
    fn reader_keeps_t_when_the_glwe_is_refused() {
        let module: Module<BE> = Module::new(32);
        let bytes: Vec<u8> = bytes_of(&ciphertext(&module, 32, 3, Some(&[-2, 1])));
        let mut receiver = ciphertext(&module, 16, 8, Some(&[65_537]));
        let before = receiver.clone();
        assert_eq!(
            receiver.read_from(&mut bytes.as_slice()).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(receiver == before, "a stream of another degree changed the receiver");
    }

    /// Both allocators give the zero ciphertext of one layout, without `t`, holding the bytes the
    /// queries give.
    #[test]
    fn allocators_and_byte_counts_agree() {
        let module: Module<BE> = Module::new(16);
        let layout: GLWELayout = layout(16);
        let a = module.gbfv_ciphertext_alloc(layout.base2k, layout.k, layout.rank);
        let b = module.gbfv_ciphertext_alloc_from_infos(&layout);
        assert!(a == b && b.ptxt_mod().is_none(), "the allocators differ");
        assert_eq!(b.glwe_layout(), layout);
        let bytes: usize = module.gbfv_ciphertext_bytes_of(layout.n, layout.base2k, layout.k, layout.rank);
        assert_eq!(bytes, module.gbfv_ciphertext_bytes_of_from_infos(&layout));
        assert!(b.data().data().len() >= bytes);
    }

    #[test]
    fn transfer_copies_the_digits_and_t() {
        let module: Module<BE> = Module::new(16);
        for t in [Some(&[-2i64, 1][..]), None] {
            let ct = ciphertext(&module, 16, 3, t);
            let mut dst = ciphertext(&module, 16, 8, Some(&[65_537]));
            ct.transfer_into(&mut dst);
            assert!(dst == ct, "t={t:?}: the transfer differs");
        }
    }

    #[test]
    #[should_panic(expected = "transfer_into")]
    fn transfer_refuses_another_shape() {
        let module: Module<BE> = Module::new(16);
        let ct = ciphertext(&module, 16, 3, Some(&[-7]));
        let mut dst = module.gbfv_ciphertext_alloc_from_infos(&GLWELayout {
            k: 48usize.into(),
            ..layout(16)
        });
        ct.transfer_into(&mut dst);
    }
}
