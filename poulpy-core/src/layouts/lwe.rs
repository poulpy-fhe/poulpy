use poulpy_hal::layouts::ZnxWord;
use poulpy_hal::{AlignedBuf, alloc_aligned};
use std::fmt;

use poulpy_hal::layouts::{
    Backend, Data, HostDataMut, HostDataRef, ReaderFrom, Ring, Standard, VecZnx, VecZnxToBackendMut, VecZnxToBackendRef, WriterTo,
};

use crate::layouts::{Base2K, Degree, TorusPrecision};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};

/// Trait providing the parameter accessors for an LWE ciphertext.
///
/// An LWE ciphertext is a scalar (non-polynomial) ciphertext consisting of
/// a body `b` and a mask `(a_1, ..., a_n)`.
pub trait LWEInfos {
    /// Fresh component noise, ordered as the body followed by the masks.
    ///
    /// LWE ciphertexts carry one term per scalar coordinate (`n + 1`), and
    /// GLWE ciphertexts carry one per polynomial (`rank + 1`). Homomorphic
    /// evaluation clears it from outputs. Plain layouts, plaintexts, and newly
    /// allocated buffers have no noise estimate. Copies, preparation, compression,
    /// and backend transfers share the immutable estimate.
    fn noise(&self) -> Option<crate::ComponentNoise> {
        None
    }

    /// Returns the LWE dimension, i.e. the number of mask elements (= GLWE ring degree N).
    fn n(&self) -> Degree;
    /// Returns `log2(n)`.
    fn log_n(&self) -> usize {
        self.n().log2()
    }
    /// Returns the Torus precision the **allocation** can hold
    /// ([`Self::max_size`] `* base2k`).
    fn max_k(&self) -> TorusPrecision {
        TorusPrecision(self.max_size() as u32 * self.base2k().as_u32())
    }

    /// Returns the Torus precision used by the object.
    fn k(&self) -> TorusPrecision;

    /// Returns the limb width generic core operations should process.
    fn size(&self) -> usize {
        self.k().div_ceil(self.base2k()) as usize
    }

    /// Returns the base-2-log of the limb width used for the RNS/CRT representation.
    fn base2k(&self) -> Base2K;

    /// Returns the allocated limb **capacity** of the backing container: the
    /// physical width operations may compute at (`size() <= max_size()`).
    /// Together with `k()` this fully describes an object: `k` is the claimed
    /// precision and `max_size` the allocation. Layout/spec types without a
    /// buffer report their metadata-derived width.
    fn max_size(&self) -> usize;

    /// Returns a plain-data [`LWELayout`] snapshot of the current parameters.
    fn lwe_layout(&self) -> LWELayout {
        LWELayout {
            n: self.n(),
            k: self.k(),
            base2k: self.base2k(),
        }
    }
}

impl<T: LWEInfos + ?Sized> LWEInfos for &T {
    fn noise(&self) -> Option<crate::ComponentNoise> {
        (**self).noise()
    }

    fn n(&self) -> Degree {
        (**self).n()
    }

    fn k(&self) -> TorusPrecision {
        (**self).k()
    }

    fn base2k(&self) -> Base2K {
        (**self).base2k()
    }

    fn max_size(&self) -> usize {
        (**self).max_size()
    }
}

impl<T: LWEInfos + ?Sized> LWEInfos for &mut T {
    fn noise(&self) -> Option<crate::ComponentNoise> {
        (**self).noise()
    }

    fn n(&self) -> Degree {
        (**self).n()
    }

    fn k(&self) -> TorusPrecision {
        (**self).k()
    }

    fn base2k(&self) -> Base2K {
        (**self).base2k()
    }

    fn max_size(&self) -> usize {
        (**self).max_size()
    }
}

/// Trait for mutating LWE parameters in place.
pub trait SetBase2k {
    /// Sets the limb width `base2k`.
    fn set_base2k(&mut self, base2k: Base2K);
}

/// Trait for mutating the Torus precision `k` in place.
///
/// `k` is a metadata label (the effective torus width); it is independent of
/// the underlying buffer's allocation width `max_size`.
pub trait SetK {
    /// Sets the Torus precision `k`.
    fn set_k(&mut self, k: TorusPrecision);
}

/// Plain-data snapshot of the parameters that describe an [`LWE`] ciphertext.
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
pub struct LWELayout {
    /// Ring degree (LWE dimension).
    pub n: Degree,
    /// Torus precision.
    pub k: TorusPrecision,
    /// Base-2-log of the limb width.
    pub base2k: Base2K,
}

impl LWEInfos for LWELayout {
    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn n(&self) -> Degree {
        self.n
    }

    fn max_size(&self) -> usize {
        self.k.div_ceil(self.base2k) as usize
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }
}

/// A scalar (non-polynomial) LWE ciphertext.
///
/// Stored as two separate [`VecZnx`] buffers:
/// - `body`: degree-0 polynomial (n = 1) holding the scalar body `b`.
/// - `mask`: degree-n polynomial (n = lwe_dim) holding the mask `(a_1, ..., a_n)`.
///
/// `D: Data` is the storage backend (e.g. `AlignedBuf`, `&[u8]`, `&mut [u8]`).
#[derive(PartialEq, Eq, Clone)]
pub struct LWE<D: Data, W: ZnxWord, Rg: Ring = Standard> {
    pub(crate) noise: Option<crate::ComponentNoise>,
    pub(crate) statement: Option<crate::layouts::Statement>,
    pub(crate) body: VecZnx<D, W, Rg>,
    pub(crate) mask: VecZnx<D, W, Rg>,
    pub(crate) k: TorusPrecision,
    pub(crate) base2k: Base2K,
}

impl<D: Data, W: ZnxWord, Rg: Ring> LWE<D, W, Rg> {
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

pub type LWEBackendRef<'a, BE, Rg = Standard> = LWE<<BE as Backend>::BufRef<'a>, <BE as Backend>::ZnxWord, Rg>;
pub type LWEBackendMut<'a, BE, Rg = Standard> = LWE<<BE as Backend>::BufMut<'a>, <BE as Backend>::ZnxWord, Rg>;

impl<D: Data, W: ZnxWord, Rg: Ring> LWEInfos for LWE<D, W, Rg> {
    fn noise(&self) -> Option<crate::ComponentNoise> {
        self.noise.clone()
    }

    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn n(&self) -> Degree {
        Degree(self.mask.n() as u32)
    }

    fn max_size(&self) -> usize {
        self.mask.size().min(self.body.size())
    }

    fn k(&self) -> TorusPrecision {
        self.k
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> SetBase2k for LWE<D, W, Rg> {
    fn set_base2k(&mut self, base2k: Base2K) {
        self.base2k = base2k
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> LWE<D, W, Rg> {
    /// Returns a shared reference to the body [`VecZnx`] (n = 1).
    pub fn body(&self) -> &VecZnx<D, W, Rg> {
        &self.body
    }

    /// Returns a mutable reference to the body [`VecZnx`] (n = 1).
    pub fn body_mut(&mut self) -> &mut VecZnx<D, W, Rg> {
        self.noise = None;
        self.statement = None;
        &mut self.body
    }

    /// Returns a shared reference to the mask [`VecZnx`] (n = lwe_dim).
    pub fn mask(&self) -> &VecZnx<D, W, Rg> {
        &self.mask
    }

    /// Returns a mutable reference to the mask [`VecZnx`] (n = lwe_dim).
    pub fn mask_mut(&mut self) -> &mut VecZnx<D, W, Rg> {
        self.noise = None;
        self.statement = None;
        &mut self.mask
    }

    fn validate_shape(&self) -> std::io::Result<()> {
        if self.base2k.as_u32() == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "LWE base2k must be non-zero",
            ));
        }
        if self.body.n() != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("LWE body degree must be 1, got {}", self.body.n()),
            ));
        }
        if self.body.cols() != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("LWE body cols must be 1, got {}", self.body.cols()),
            ));
        }
        if self.mask.cols() != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("LWE mask cols must be 1, got {}", self.mask.cols()),
            ));
        }
        if self.body.size() != self.mask.size() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "LWE body and mask sizes must match, got body.size={} mask.size={}",
                    self.body.size(),
                    self.mask.size()
                ),
            ));
        }
        Ok(())
    }
}

impl<D: Data, W: ZnxWord, Rg: Ring> LWE<D, W, Rg> {
    /// Zero-cost rename when both backends share the same `OwnedBuf`.
    pub fn reinterpret<To>(self) -> LWE<To::OwnedBuf, To::ZnxWord, Rg>
    where
        To: Backend<OwnedBuf = D, ZnxWord = W>,
    {
        let body_shape = self.body.shape();
        let body_data = self.body.into_data();
        let mask_shape = self.mask.shape();
        let mask_data = self.mask.into_data();
        LWE {
            noise: self.noise.clone(),
            statement: self.statement.clone(),
            body: VecZnx::from_shape(body_data, body_shape),
            mask: VecZnx::from_shape(mask_data, mask_shape),
            base2k: self.base2k,
            k: self.k,
        }
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Debug for LWE<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> fmt::Display for LWE<D, W, Rg> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LWE: base2k={} k={}: body={} mask={}",
            self.base2k().0,
            self.k().0,
            self.body,
            self.mask
        )
    }
}

impl<W: ZnxWord, Rg: Ring> LWE<AlignedBuf, W, Rg> {
    /// Allocates a new [`LWE`] with the given parameters.
    pub(crate) fn alloc_from_infos<A>(infos: &A) -> Self
    where
        A: LWEInfos,
    {
        Self::alloc(infos.n(), infos.base2k(), infos.k())
    }

    /// Allocates a new [`LWE`] with the given parameters.
    ///
    /// * `n` -- LWE dimension (mask length).
    /// * `base2k` -- base-2-log of the limb width.
    /// * `k` -- torus precision.
    pub(crate) fn alloc(n: Degree, base2k: Base2K, k: TorusPrecision) -> Self {
        let size: usize = k.0.div_ceil(base2k.0) as usize;
        LWE {
            noise: None,
            statement: None,
            body: VecZnx::from_data(
                alloc_aligned::<u8>(VecZnx::<AlignedBuf, W, Rg>::bytes_of(1, 1, size)),
                1,
                1,
                size,
            ),
            mask: VecZnx::from_data(
                alloc_aligned::<u8>(VecZnx::<AlignedBuf, W, Rg>::bytes_of(n.as_usize(), 1, size)),
                n.as_usize(),
                1,
                size,
            ),
            base2k,
            k,
        }
    }

    /// Returns the byte count required for an [`LWE`] with the given parameters.
    pub fn bytes_of_from_infos<A>(infos: &A) -> usize
    where
        A: LWEInfos,
    {
        Self::bytes_of(infos.n(), infos.base2k(), infos.k())
    }

    /// Returns the byte count required for an [`LWE`] with the given parameters.
    ///
    /// * `n` -- LWE dimension (mask length).
    /// * `base2k` -- base-2-log of the limb width.
    /// * `k` -- torus precision.
    pub fn bytes_of(n: Degree, base2k: Base2K, k: TorusPrecision) -> usize {
        let size: usize = k.0.div_ceil(base2k.0) as usize;
        VecZnx::<AlignedBuf, W, Rg>::bytes_of(1, 1, size) + VecZnx::<AlignedBuf, W, Rg>::bytes_of(n.as_usize(), 1, size)
    }
}

pub trait LWEToBackendRef<BE: Backend, Rg: Ring = Standard> {
    fn to_backend_ref(&self) -> LWEBackendRef<'_, BE, Rg>;
}

impl<BE: Backend, D: Data, Rg: Ring> LWEToBackendRef<BE, Rg> for LWE<D, BE::ZnxWord, Rg>
where
    VecZnx<D, BE::ZnxWord, Rg>: VecZnxToBackendRef<BE, Rg>,
{
    fn to_backend_ref(&self) -> LWEBackendRef<'_, BE, Rg> {
        LWE {
            noise: self.noise.clone(),
            statement: self.statement.clone(),
            base2k: self.base2k,
            k: self.k,
            body: self.body.to_backend_ref(),
            mask: self.mask.to_backend_ref(),
        }
    }
}

pub trait LWEToBackendMut<BE: Backend, Rg: Ring = Standard>: LWEToBackendRef<BE, Rg> {
    /// Backend hook for recording or propagating component noise metadata.
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>);

    /// Sets the owner's statement, stored as `None` when empty; a statement set on the view returned by
    /// [`Self::to_backend_mut`] is lost. Types that carry none ignore it.
    fn set_statement(&mut self, statement: Option<crate::layouts::Statement>);

    /// Borrows coefficients mutably and clears the owner's component noise metadata and statement.
    fn to_backend_mut(&mut self) -> LWEBackendMut<'_, BE, Rg>;
}

impl<BE: Backend, D: Data, Rg: Ring> LWEToBackendMut<BE, Rg> for LWE<D, BE::ZnxWord, Rg>
where
    VecZnx<D, BE::ZnxWord, Rg>: VecZnxToBackendRef<BE, Rg> + VecZnxToBackendMut<BE, Rg>,
{
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.noise = crate::layouts::checked_noise(metadata, crate::layouts::LWEInfos::n(self).as_usize() + 1);
    }

    fn set_statement(&mut self, statement: Option<crate::layouts::Statement>) {
        self.statement = crate::layouts::Statement::stored(statement);
    }

    fn to_backend_mut(&mut self) -> LWEBackendMut<'_, BE, Rg> {
        self.noise = None;
        self.statement = None;
        LWE {
            noise: None,
            statement: None,
            base2k: self.base2k,
            k: self.k,
            body: self.body.to_backend_mut(),
            mask: self.mask.to_backend_mut(),
        }
    }
}

impl<BE: Backend, Rg: Ring> LWEToBackendRef<BE, Rg> for &mut LWE<BE::BufMut<'_>, BE::ZnxWord, Rg> {
    fn to_backend_ref(&self) -> LWEBackendRef<'_, BE, Rg> {
        LWE {
            noise: self.noise.clone(),
            statement: self.statement.clone(),
            base2k: self.base2k,
            k: self.k,
            body: poulpy_hal::layouts::vec_znx_backend_ref_from_mut::<BE, Rg>(&self.body),
            mask: poulpy_hal::layouts::vec_znx_backend_ref_from_mut::<BE, Rg>(&self.mask),
        }
    }
}

impl<BE: Backend, Rg: Ring> LWEToBackendMut<BE, Rg> for &mut LWE<BE::BufMut<'_>, BE::ZnxWord, Rg> {
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        self.noise = crate::layouts::checked_noise(metadata, crate::layouts::LWEInfos::n(self).as_usize() + 1);
    }

    fn set_statement(&mut self, statement: Option<crate::layouts::Statement>) {
        self.statement = crate::layouts::Statement::stored(statement);
    }

    fn to_backend_mut(&mut self) -> LWEBackendMut<'_, BE, Rg> {
        self.noise = None;
        self.statement = None;
        LWE {
            noise: None,
            statement: None,
            base2k: self.base2k,
            k: self.k,
            body: poulpy_hal::layouts::vec_znx_backend_mut_from_mut::<BE, Rg>(&mut self.body),
            mask: poulpy_hal::layouts::vec_znx_backend_mut_from_mut::<BE, Rg>(&mut self.mask),
        }
    }
}

impl<D: HostDataMut, W: ZnxWord, Rg: Ring> ReaderFrom for LWE<D, W, Rg> {
    /// Deserialises an [`LWE`] in little-endian binary format, which takes the stream's statement, `base2k` and `k`.
    /// A stream of fewer limbs than its `k` needs is [`std::io::ErrorKind::InvalidData`], refused before its limbs.
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        self.noise = None;
        self.statement = None;
        let degree = self.mask.n();
        let noise = crate::ComponentNoise::read_optional(reader, degree + 1)?;
        let statement = crate::layouts::Statement::read_optional(reader)?;
        let base2k = Base2K(reader.read_u32::<LittleEndian>()?);
        let k = TorusPrecision(reader.read_u32::<LittleEndian>()?);
        let live = crate::layouts::serialized_live_limbs(base2k, k)?;
        crate::layouts::read_vec_znx_with_shape(&mut self.body, reader, Some(1), 1, None, live)?;
        crate::layouts::read_vec_znx_with_shape(&mut self.mask, reader, Some(degree), 1, None, live)?;
        self.set_base2k(base2k);
        self.k = k;
        self.validate_shape()?;
        crate::layouts::validate_noise_components(noise.as_ref(), self.mask.n() + 1)?;
        self.noise = noise;
        self.statement = statement;
        Ok(())
    }
}

impl<D: HostDataRef, W: ZnxWord, Rg: Ring> WriterTo for LWE<D, W, Rg> {
    /// Serialises the [`LWE`] in little-endian binary format. A `k` past the limbs is
    /// [`std::io::ErrorKind::InvalidInput`], refused before any write.
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        crate::layouts::validate_writable_precision(self.base2k, self.k, self.body.size().min(self.mask.size()))?;
        crate::layouts::validate_noise_components(self.noise.as_ref(), self.mask.n() + 1)?;
        crate::ComponentNoise::write_optional(self.noise.as_ref(), writer)?;
        crate::layouts::Statement::write_optional(self.statement.as_ref(), writer)?;
        writer.write_u32::<LittleEndian>(self.base2k.into())?;
        writer.write_u32::<LittleEndian>(self.k.into())?;
        self.body.write_to(writer)?;
        self.mask.write_to(writer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_hal::layouts::Standard;

    #[test]
    fn read_from_takes_the_precision_of_the_stream() {
        let mut source = LWE::<AlignedBuf, i64, Standard>::alloc(Degree(4), Base2K(12), TorusPrecision(36));
        source.k = TorusPrecision(30);
        let mut bytes = Vec::new();
        source.write_to(&mut bytes).unwrap();
        let mut receiver = LWE::<AlignedBuf, i64, Standard>::alloc(Degree(4), Base2K(12), TorusPrecision(36));
        receiver.read_from(&mut bytes.as_slice()).unwrap();
        assert_eq!(receiver.k(), TorusPrecision(30));
        assert!(receiver == source);

        // Three limbs at radix 12 hold at most `k = 36`: the statement, eight bytes for none, then `base2k`, then `k`.
        let mut noise = Vec::new();
        crate::ComponentNoise::write_optional(None, &mut noise).unwrap();
        let k = noise.len() + 12..noise.len() + 16;
        assert_eq!(bytes[k.clone()], 30u32.to_le_bytes());
        bytes[k].copy_from_slice(&37u32.to_le_bytes());
        assert_eq!(
            receiver.read_from(&mut bytes.as_slice()).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        assert_eq!(receiver.k(), TorusPrecision(30));

        // The writer refuses that precision too, before any write.
        source.k = TorusPrecision(37);
        let mut bytes = Vec::new();
        assert_eq!(
            source.write_to(&mut bytes).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert!(bytes.is_empty());
    }
}
