//! The GBFV ciphertext: a GLWE ciphertext that records its plaintext modulus.

use std::{
    fmt, io,
    ops::{Deref, DerefMut},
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

use super::GBFVPlaintextModulusId;

/// A GBFV ciphertext: a [`GLWE`] ciphertext of a message modulo the plaintext modulus `t`,
/// which it records by its [`GBFVPlaintextModulusId`].
///
/// Encryption records `t`; a freshly allocated ciphertext records none, and decryption refuses
/// it.
///
/// # Serialization
///
/// [`WriterTo`] writes the [`GBFVPlaintextModulusId::BYTES`] bytes of the identifier of `t`,
/// then the format of the inner [`GLWE`]. It refuses, writing nothing, a ciphertext that records
/// no `t` or whose canonical flag is clear, with [`std::io::ErrorKind::InvalidInput`].
///
/// [`ReaderFrom`] reads the identifier and refuses, with [`std::io::ErrorKind::InvalidData`] and
/// before the receiver is changed, a degree `n_t` that is not a power of two at most the
/// receiver's degree; it then reads the inner [`GLWE`] as core does, which refuses a stream of
/// another shape or ring, and records the identifier once that payload is read. A reader needs
/// `t` itself only to decrypt, which takes it prepared and refuses one of another identifier.
pub struct GBFVCiphertext<D: Data, W: ZnxWord> {
    inner: GLWE<D, W>,
    ptxt_mod_id: Option<GBFVPlaintextModulusId>,
}

/// Backend-owned GBFV ciphertext: the backend's buffer type and its coefficient word.
pub type GBFVCiphertextOwned<BE> = GBFVCiphertext<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord>;

/// The plaintext modulus a GBFV object records, by its identifier.
pub trait GBFVInfos {
    /// The identifier of the plaintext modulus the object is under, if it records one.
    fn ptxt_mod_id(&self) -> Option<GBFVPlaintextModulusId>;
}

/// Sets the plaintext modulus a GBFV ciphertext records.
pub trait SetGBFVInfos: GBFVInfos {
    /// Records `id` as the identifier of the plaintext modulus of the ciphertext. The data is
    /// unchanged.
    fn set_ptxt_mod_id(&mut self, id: GBFVPlaintextModulusId);
}

impl<D: Data, W: ZnxWord> GBFVInfos for GBFVCiphertext<D, W> {
    fn ptxt_mod_id(&self) -> Option<GBFVPlaintextModulusId> {
        self.ptxt_mod_id
    }
}

impl<D: Data, W: ZnxWord> SetGBFVInfos for GBFVCiphertext<D, W> {
    fn set_ptxt_mod_id(&mut self, id: GBFVPlaintextModulusId) {
        self.ptxt_mod_id = Some(id);
    }
}

impl<D: Data, W: ZnxWord> PartialEq for GBFVCiphertext<D, W>
where
    GLWE<D, W>: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner && self.ptxt_mod_id == other.ptxt_mod_id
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
            ptxt_mod_id: self.ptxt_mod_id,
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
        dst.ptxt_mod_id = self.ptxt_mod_id;
    }
}

impl<D: HostDataRef, W: ZnxWord> WriterTo for GBFVCiphertext<D, W> {
    /// The format documented on [`GBFVCiphertext`]: the identifier of `t`, then the inner
    /// [`GLWE`].
    fn write_to<Wr: io::Write>(&self, writer: &mut Wr) -> io::Result<()> {
        let refused = |what: &str| io::Error::new(io::ErrorKind::InvalidInput, format!("GBFV ciphertext: {what}"));
        let id: GBFVPlaintextModulusId = self.ptxt_mod_id.ok_or_else(|| refused("it records no plaintext modulus"))?;
        if !self.inner.is_canonical() {
            return Err(refused("it is not canonical: normalize it before serializing"));
        }
        writer.write_all(&id.to_bytes())?;
        self.inner.write_to(writer)
    }
}

impl<D: HostDataMut, W: ZnxWord> ReaderFrom for GBFVCiphertext<D, W> {
    /// Reads the format documented on [`GBFVCiphertext`], recording the identifier of `t` once
    /// the inner [`GLWE`] is read.
    fn read_from<Rd: io::Read>(&mut self, reader: &mut Rd) -> io::Result<()> {
        let mut bytes = [0u8; GBFVPlaintextModulusId::BYTES];
        reader.read_exact(&mut bytes)?;
        let id: GBFVPlaintextModulusId = GBFVPlaintextModulusId::from_bytes(bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("GBFV ciphertext: {e}")))?;
        if id.n() > self.n().as_usize() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GBFV ciphertext: the plaintext modulus must live in the ciphertext ring",
            ));
        }
        self.inner.read_from(reader)?;
        self.ptxt_mod_id = Some(id);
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
            .field("ptxt_mod_id", &self.ptxt_mod_id)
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
            ptxt_mod_id: None,
        }
    }

    /// Allocates the zero ciphertext of the module degree, `base2k`, precision `k` and `rank`,
    /// without a plaintext modulus.
    fn gbfv_ciphertext_alloc(&self, base2k: Base2K, k: TorusPrecision, rank: Rank) -> GBFVCiphertextOwned<BE> {
        GBFVCiphertext {
            inner: self.glwe_alloc(base2k, k, rank),
            ptxt_mod_id: None,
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
    ptxt_mod_id: Option<GBFVPlaintextModulusId>,
}

impl<BE: Backend> fmt::Debug for GBFVCiphertextViewMut<'_, BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVCiphertextViewMut")
            .field("n", &self.n().as_usize())
            .field("base2k", &self.base2k().as_usize())
            .field("k", &self.k().as_usize())
            .field("rank", &self.rank().as_usize())
            .field("ptxt_mod_id", &self.ptxt_mod_id)
            .finish()
    }
}

impl<BE: Backend> GBFVInfos for GBFVCiphertextViewMut<'_, BE> {
    fn ptxt_mod_id(&self) -> Option<GBFVPlaintextModulusId> {
        self.ptxt_mod_id
    }
}

impl<BE: Backend> SetGBFVInfos for GBFVCiphertextViewMut<'_, BE> {
    fn set_ptxt_mod_id(&mut self, id: GBFVPlaintextModulusId) {
        self.ptxt_mod_id = Some(id);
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
    ptxt_mod_id: Option<GBFVPlaintextModulusId>,
}

impl<'a, BE: Backend + 'a> GBFVCiphertextViewRef<'a, BE> {
    /// `ct` read as a ciphertext of the plaintext modulus of identifier `id`.
    pub(crate) fn of(ct: &'a GLWEBackendRef<'_, BE>, id: GBFVPlaintextModulusId) -> Self {
        Self {
            inner: GLWEViewRef::from_inner(glwe_backend_ref_from_ref::<BE, Standard>(ct)),
            ptxt_mod_id: Some(id),
        }
    }
}

impl<BE: Backend> GBFVInfos for GBFVCiphertextViewRef<'_, BE> {
    fn ptxt_mod_id(&self) -> Option<GBFVPlaintextModulusId> {
        self.ptxt_mod_id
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
        (
            GBFVCiphertextViewMut {
                inner,
                ptxt_mod_id: None,
            },
            scratch,
        )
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
    use crate::layouts::GBFVPlaintextModulus;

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
            ct.set_ptxt_mod_id(GBFVPlaintextModulus::new(t).unwrap().id());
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
    fn the_identifier_of_t_precedes_the_glwe_format() {
        let module: Module<BE> = Module::new(16);
        let ct = ciphertext(&module, 16, 3, Some(&[-2, 1]));
        let bytes: Vec<u8> = bytes_of(&ct);
        let id: GBFVPlaintextModulusId = GBFVPlaintextModulus::new(&[-2, 1]).unwrap().id();
        assert_eq!(bytes[..GBFVPlaintextModulusId::BYTES], id.to_bytes());
        let mut inner: Vec<u8> = Vec::new();
        ct.inner.write_to(&mut inner).unwrap();
        assert!(
            bytes[GBFVPlaintextModulusId::BYTES..] == inner[..],
            "the GLWE format follows the identifier"
        );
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

    /// An identifier of a degree that is not a power of two or above the receiver's is refused
    /// before the GLWE is read, leaving the receiver as it was.
    #[test]
    fn reader_refuses_an_identifier_of_another_degree_leaving_the_receiver() {
        let module: Module<BE> = Module::new(32);
        let bytes: Vec<u8> = bytes_of(&ciphertext(&module, 16, 3, Some(&[-2, 1])));
        for (n, message) in [
            (
                3u32,
                "GBFV ciphertext: plaintext modulus identifier: the degree must be a power of two",
            ),
            (32, "GBFV ciphertext: the plaintext modulus must live in the ciphertext ring"),
        ] {
            let mut stream: Vec<u8> = bytes.clone();
            stream[..4].copy_from_slice(&n.to_le_bytes());
            let mut receiver = ciphertext(&module, 16, 8, Some(&[65_537]));
            let before = receiver.clone();
            let err = receiver.read_from(&mut stream.as_slice()).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "n={n}");
            assert_eq!(err.to_string(), message);
            assert!(receiver == before, "n={n}: a refused read changed the receiver");
        }
    }

    /// A stream that ends within the identifier or right after it, before the GLWE, leaves the
    /// receiver as it was.
    #[test]
    fn reader_refuses_a_truncated_stream_leaving_the_receiver() {
        let module: Module<BE> = Module::new(16);
        let bytes: Vec<u8> = bytes_of(&ciphertext(&module, 16, 3, Some(&[-2, 1])));
        for len in [0, GBFVPlaintextModulusId::BYTES - 1, GBFVPlaintextModulusId::BYTES] {
            let mut receiver = ciphertext(&module, 16, 8, Some(&[65_537]));
            let before = receiver.clone();
            let err = receiver.read_from(&mut &bytes[..len]).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof, "len={len}");
            assert!(receiver == before, "len={len}: a refused read changed the receiver");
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
        assert!(a == b && b.ptxt_mod_id().is_none(), "the allocators differ");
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
