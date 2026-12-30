use crate::{api::BlindRotationKeyEncryptSk, bootstrapping::BlindRotationAlgo};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use poulpy_core::{
    ComponentNoise, Distribution, GetDistribution, TransferInto,
    layouts::{
        Base2K, Degree, Dnum, GGSW, GGSWAlloc, GGSWInfos, GLWEInfos, GLWESecretPreparedToBackendRef, LWEInfos,
        LWESecretToBackendRef, ModuleCoreAlloc, Rank, TorusPrecision, key_k, key_size,
    },
    security::{Modulus, SecretDescription, ValidateSecurity},
};
use poulpy_hal::{
    AlignedBuf,
    api::ModuleN,
    layouts::{Backend, CopyFromHost, CopyToHost, Data, HostDataMut, HostDataRef, ReaderFrom, ScratchArena, WriterTo, ZnxWord},
    source::Source,
};
use std::{fmt, marker::PhantomData};

/// Plain-old-data descriptor for all dimensional parameters of a blind
/// rotation key.
///
/// This struct aggregates the dimensions needed to allocate and interpret a
/// [`BlindRotationKey`] without requiring access to the actual key data.  It
/// can be constructed manually or extracted from an existing key via
/// [`BlindRotationKeyInfos`].
///
/// # Fields
///
/// - `n_glwe`: Polynomial degree of the GLWE / GGSW ciphertext components.
/// - `n_lwe`: Number of LWE ciphertext dimensions; equals the number of GGSW
///   ciphertexts stored in the key.
/// - `base2k`: Decomposition base (bits per limb).
/// - `dnum`: Number of gadget decomposition digits, each one limb wide
///   (`k_digit = base2k`). The gadget precision is `dnum * base2k` and the
///   full precision is `key_k(dnum, base2k, k_aux)`.
/// - `k_aux`: Auxiliary guard precision (torus bits) below the gadget region.
/// - `rank`: GLWE rank (0 for plain LWE, ≥ 1 for GLWE / Module-LWE).
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
pub struct BlindRotationKeyLayout {
    pub n_glwe: Degree,
    pub n_lwe: Degree,
    pub base2k: Base2K,
    pub dnum: Dnum,
    pub k_aux: TorusPrecision,
    pub rank: Rank,
}

/// All GGSW rows share one modulus under the GLWE secret. The LWE secret is
/// their encrypted message. This check covers no input LWE ciphertext.
impl ValidateSecurity for BlindRotationKeyLayout {
    type Secrets = SecretDescription;

    fn moduli(&self, glwe: &SecretDescription) -> Vec<Modulus> {
        vec![Modulus::of("blind rotation key", *glwe, self)]
    }
}

impl BlindRotationKeyInfos for BlindRotationKeyLayout {
    fn n_glwe(&self) -> Degree {
        self.n_glwe
    }

    fn n_lwe(&self) -> Degree {
        self.n_lwe
    }
}

impl GGSWInfos for BlindRotationKeyLayout {
    fn k_aux(&self) -> TorusPrecision {
        self.k_aux
    }

    fn k_digit(&self) -> TorusPrecision {
        TorusPrecision::from(self.base2k())
    }

    fn dnum(&self) -> Dnum {
        self.dnum
    }
}

impl GLWEInfos for BlindRotationKeyLayout {
    fn rank(&self) -> Rank {
        self.rank
    }
}

impl LWEInfos for BlindRotationKeyLayout {
    fn base2k(&self) -> Base2K {
        self.base2k
    }

    fn n(&self) -> Degree {
        self.n_glwe
    }

    fn max_size(&self) -> usize {
        key_size(self.base2k, self.dnum, TorusPrecision::from(self.base2k), self.k_aux)
    }

    fn k(&self) -> TorusPrecision {
        key_k(self.dnum, TorusPrecision::from(self.base2k), self.k_aux)
    }
}

/// Accessor trait for blind-rotation key dimensions.
///
/// Provides `n_glwe` and `n_lwe` on top of the [`GGSWInfos`] accessors
/// common to all GGSW-based key types.  Implemented by
/// [`BlindRotationKeyLayout`], [`BlindRotationKey`], and
/// `BlindRotationKeyPrepared`.
pub trait BlindRotationKeyInfos
where
    Self: GGSWInfos,
{
    /// Polynomial degree of the GLWE ring used for the GGSW ciphertexts.
    fn n_glwe(&self) -> Degree;
    /// Number of LWE dimensions; equals the number of GGSW elements in the key.
    fn n_lwe(&self) -> Degree;
}

/// Standard (un-prepared) blind rotation bootstrapping key.
///
/// Stores one GGSW ciphertext per LWE coefficient encrypting the corresponding
/// secret-key bit (or block of bits for the `BinaryBlock` distribution).  The
/// key also records the distribution of the LWE secret key so the correct
/// execution path can be selected at evaluation time.
///
/// ## Key Lifecycle
///
/// 1. Allocate with [`BlindRotationAlgo::blind_rotation_key_alloc`].
/// 2. Fill with [`BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk`](crate::api::BlindRotationKeyEncryptSk::blind_rotation_key_encrypt_sk).
/// 3. Prepare for evaluation with
///    [`BlindRotationKeyPreparedFactory::blind_rotation_key_prepare`](crate::api::BlindRotationKeyPreparedFactory::blind_rotation_key_prepare).
///
/// ## Serialisation
///
/// Implements [`ReaderFrom`] and [`WriterTo`] for little-endian binary I/O.
/// The serialised format prefixes the distribution tag and the key-element
/// count before the individual GGSW payloads.
///
/// ## Invariants
///
/// - `keys.len() == n_lwe`.
/// - `dist` is set to the distribution of the LWE secret after `encrypt_sk`;
///   it is `Distribution::NONE` in a freshly allocated key.
#[derive(Clone)]
pub struct BlindRotationKey<D: Data, BRT: BlindRotationAlgo, W: ZnxWord> {
    pub(crate) keys: Vec<GGSW<D, W>>,
    pub(crate) dist: Distribution,
    pub(crate) _phantom: PhantomData<BRT>,
}

impl<D: Data, BRA: BlindRotationAlgo, W: ZnxWord> BlindRotationKey<D, BRA, W> {
    pub fn alloc<M, A>(module: &M, infos: &A) -> BlindRotationKey<D, BRA, W>
    where
        M: GGSWAlloc + ModuleCoreAlloc<OwnedBuf = D, ZnxWord = W> + ModuleN,
        A: BlindRotationKeyInfos,
    {
        BRA::blind_rotation_key_alloc(module, infos)
    }
}

impl<D: HostDataRef, BRT: BlindRotationAlgo, W: ZnxWord> fmt::Debug for BlindRotationKey<D, BRT, W> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl<D: Data, BRT: BlindRotationAlgo, W: ZnxWord> PartialEq for BlindRotationKey<D, BRT, W> {
    fn eq(&self, other: &Self) -> bool {
        if self.keys.len() != other.keys.len() {
            return false;
        }
        for (a, b) in self.keys.iter().zip(other.keys.iter()) {
            if a != b {
                return false;
            }
        }

        self.dist == other.dist && self._phantom == other._phantom
    }
}

impl<D: Data, BRT: BlindRotationAlgo, W: ZnxWord> Eq for BlindRotationKey<D, BRT, W> {}

impl<D1, D2, BRT, W> TransferInto<BlindRotationKey<D2, BRT, W>> for BlindRotationKey<D1, BRT, W>
where
    D1: Data + CopyToHost,
    D2: Data + CopyFromHost,
    BRT: BlindRotationAlgo,
    W: ZnxWord,
{
    fn transfer_into(&self, dst: &mut BlindRotationKey<D2, BRT, W>) {
        assert_eq!(self.keys.len(), dst.keys.len());
        for (src, dst) in self.keys.iter().zip(&mut dst.keys) {
            src.transfer_into(dst);
        }
        dst.dist = self.dist;
    }
}

impl<D: HostDataRef, BRT: BlindRotationAlgo, W: ZnxWord> fmt::Display for BlindRotationKey<D, BRT, W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, key) in self.keys.iter().enumerate() {
            write!(f, "key[{i}]: {key}")?;
        }
        writeln!(f, "{:?}", self.dist)
    }
}

impl<D: HostDataMut, BRT: BlindRotationAlgo, W: ZnxWord> ReaderFrom for BlindRotationKey<D, BRT, W> {
    fn read_from<R: std::io::Read>(&mut self, reader: &mut R) -> std::io::Result<()> {
        self.dist = Distribution::read_from(reader)?;
        let len: usize = reader.read_u64::<LittleEndian>()? as usize;
        if self.keys.len() != len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("self.keys.len()={} != read len={}", self.keys.len(), len),
            ));
        }
        for key in &mut self.keys {
            key.read_from(reader)?;
        }
        Ok(())
    }
}

impl<D: HostDataRef, BRT: BlindRotationAlgo, W: ZnxWord> WriterTo for BlindRotationKey<D, BRT, W> {
    fn write_to<Wr: std::io::Write>(&self, writer: &mut Wr) -> std::io::Result<()> {
        match self.dist.write_to(writer) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        writer.write_u64::<LittleEndian>(self.keys.len() as u64)?;
        for key in &self.keys {
            key.write_to(writer)?;
        }
        Ok(())
    }
}

impl<D: Data, BRT: BlindRotationAlgo, W: ZnxWord> BlindRotationKeyInfos for BlindRotationKey<D, BRT, W> {
    fn n_glwe(&self) -> Degree {
        self.n()
    }

    fn n_lwe(&self) -> Degree {
        Degree(self.keys.len() as u32)
    }
}

impl<D: Data, BRT: BlindRotationAlgo, W: ZnxWord> BlindRotationKey<D, BRT, W> {
    pub fn block_size(&self) -> usize {
        match self.dist {
            Distribution::BinaryBlock(value) => value,
            _ => 1,
        }
    }
}

impl<D: Data, BRT: BlindRotationAlgo, W: ZnxWord> LWEInfos for BlindRotationKey<D, BRT, W> {
    fn noise(&self) -> Option<ComponentNoise> {
        self.keys.first().and_then(LWEInfos::noise)
    }

    fn base2k(&self) -> Base2K {
        self.keys[0].base2k()
    }

    fn n(&self) -> Degree {
        self.keys[0].n()
    }

    fn max_size(&self) -> usize {
        self.keys[0].max_size()
    }

    fn k(&self) -> TorusPrecision {
        self.keys[0].k()
    }
}

impl<D: Data, BRT: BlindRotationAlgo, W: ZnxWord> GLWEInfos for BlindRotationKey<D, BRT, W> {
    fn rank(&self) -> Rank {
        self.keys[0].rank()
    }
}
impl<D: Data, BRT: BlindRotationAlgo, W: ZnxWord> GGSWInfos for BlindRotationKey<D, BRT, W> {
    fn k_aux(&self) -> TorusPrecision {
        self.keys[0].k_aux()
    }

    fn k_digit(&self) -> TorusPrecision {
        self.keys[0].k_digit()
    }

    fn dnum(&self) -> Dnum {
        self.keys[0].dnum()
    }
}

impl<D: Data, BRA: BlindRotationAlgo, W: ZnxWord> BlindRotationKey<D, BRA, W> {
    /// Constructs a key from coefficient-domain elements and its secret distribution.
    pub fn from_parts(keys: Vec<GGSW<D, W>>, distribution: Distribution) -> Self {
        assert!(!keys.is_empty());
        Self {
            keys,
            dist: distribution,
            _phantom: PhantomData,
        }
    }
    /// Coefficient-domain key elements.
    pub fn keys(&self) -> &[GGSW<D, W>] {
        &self.keys
    }
    /// Mutable coefficient-domain key elements for backend implementations.
    pub fn keys_mut(&mut self) -> &mut [GGSW<D, W>] {
        &mut self.keys
    }
    /// Secret distribution carried by the key.
    pub fn distribution(&self) -> Distribution {
        self.dist
    }
    /// Updates distribution metadata after encryption or decompression.
    pub fn set_distribution(&mut self, distribution: Distribution) {
        self.dist = distribution;
    }
}

impl<D: Data, BRA: BlindRotationAlgo, W: ZnxWord> BlindRotationKey<D, BRA, W> {
    #[allow(clippy::too_many_arguments)]
    pub fn encrypt_sk<M, S0, S1, BE>(
        &mut self,
        module: &M,
        sk_lwe: &S0,
        sk_glwe: &S1,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S0: LWESecretToBackendRef<BE> + LWEInfos + GetDistribution,
        S1: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        M: BlindRotationKeyEncryptSk<BRA, BE>,
        BE: Backend<OwnedBuf = D, ZnxWord = W>,
    {
        module.blind_rotation_key_encrypt_sk(self, sk_lwe, sk_glwe, source_xe, source_xa, scratch);
    }
}

impl<BRA: BlindRotationAlgo> BlindRotationKey<AlignedBuf, BRA, i64> {
    pub fn encrypt_sk_tmp_bytes<A, M, BE: Backend>(module: &M, infos: &A) -> usize
    where
        A: GGSWInfos,
        M: BlindRotationKeyEncryptSk<BRA, BE>,
    {
        module.blind_rotation_key_encrypt_sk_tmp_bytes(infos)
    }
}
