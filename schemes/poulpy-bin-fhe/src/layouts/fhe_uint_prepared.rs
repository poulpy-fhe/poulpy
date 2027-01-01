use crate::{
    api::{BDDKeyPreparedFactory, CircuitBootstrappingExecute, FheUintPrepare, FheUintPreparedEncryptSk, GLWECmux},
    bootstrapping::{BlindRotationAlgo, circuit_bootstrapping_log_gap_in},
    circuits::BitSize,
    encoding::{FromBits, ToBits, UnsignedInteger, packing_unit_host},
    layouts::{
        BDDKey, BDDKeyHelper, BDDKeyInfos, BDDKeyPrepared, BlindRotationKeyInfos, CircuitBootstrappingKeyInfos,
        CircuitBootstrappingPlan, CircuitBootstrappingPlanLayout, FheUint, get_bit_lwe_tmp_bytes,
        validation::{assert_packed_word_degree, check_extraction_key, check_monomials},
    },
};
use poulpy_core::{
    ComponentNoise, GLWEBytesOf, GLWEDecrypt, GLWEKeyswitch, GLWEPack, GLWEPlaintextBytesOf, LWEBytesOf, LWEFromGLWE,
    ScratchArenaTakeGLWE,
    api::GGSWPreparedFactory,
    layouts::{
        Base2K, Degree, Dnum, GGSWInfos, GGSWPreparedToBackendMut, GLWEInfos, GLWESecretPreparedToBackendRef, GetAutomorphismKey,
        LWEInfos, Rank, TorusPrecision,
        prepared::{GGSWPrepared, GGSWPreparedBackendMut},
    },
};
use poulpy_hal::{
    api::{ModuleLogN, VecZnxAddAssign},
    layouts::{Backend, Data, Module, ScratchArena, Standard, VecZnx},
    source::Source,
};
use std::{borrow::Borrow, marker::PhantomData};

/// A DFT-prepared FHE ciphertext encoding each bit of a [`UnsignedInteger`]
/// as a separate GGSW ciphertext.
///
/// Unlike [`FheUint`], where all bits share a single GLWE polynomial, each bit
/// of an `FheUintPrepared` is stored as a full GGSW matrix in the DFT domain,
/// making it immediately usable as a CMux selector without any additional
/// forward transform.
///
/// ## Invariants
///
/// - `bits.len() == T::BITS`.
/// - All GGSW entries share the same `n`, `base2k`, `k`, `dnum`, `k_digit`, and
///   `rank` parameters.
///
/// ## Lifecycle
///
/// 1. Allocate with [`FheUintPrepared::alloc`] or [`FheUintPrepared::alloc_from_infos`].
/// 2. Populate from plaintext with [`FheUintPrepared::encrypt_sk`], or derive
///    from a packed [`FheUint`] with [`FheUintPrepared::prepare`].
/// 3. Use as input to BDD circuit evaluation (`BDDCircuitExecute`).
///
/// ## Thread Safety
///
/// `FheUintPrepared<&[u8], T, BE>` is `Sync`; multiple evaluation threads may
/// access separate bits concurrently through [`GetGGSWBit`].
pub struct FheUintPrepared<D: Data, T: UnsignedInteger, B: Backend> {
    pub(crate) packing_unit: VecZnx<D, i64>,
    pub(crate) bits: Vec<GGSWPrepared<D, B>>,
    pub(crate) _phantom: PhantomData<T>,
}

impl<T: UnsignedInteger, BE: Backend> FheUintPreparedFactory<T, BE> for Module<BE> where Self: Sized + GGSWPreparedFactory<BE> {}

/// Read-only access to individual DFT-domain GGSW bit-ciphertexts.
///
/// Implemented by [`FheUintPrepared`] and by the internal `FheUintHelper`
/// used during two-word BDD evaluation.  Required by `BDDCircuitExecute`
/// and `GLWEBlindRotation`.
pub trait GetGGSWBit<BE: Backend>: Sync {
    /// Returns a shared reference view of the GGSW ciphertext for bit `bit`.
    ///
    /// # Panics
    ///
    /// Panics if `bit >= self.bit_size()`.
    fn get_bit(&self, bit: usize) -> &GGSWPrepared<BE::OwnedBuf, BE>;
}

impl<T: UnsignedInteger, BE: Backend<ZnxWord = i64>> GetGGSWBit<BE> for FheUintPrepared<BE::OwnedBuf, T, BE> {
    fn get_bit(&self, bit: usize) -> &GGSWPrepared<BE::OwnedBuf, BE> {
        assert!(
            bit < self.bits.len(),
            "bit index {bit} out of bounds, len={}",
            self.bits.len()
        );
        &self.bits[bit]
    }
}

/// Mutable access to individual DFT-domain GGSW bit-ciphertexts.
///
/// Used during [`FheUintPrepared::prepare`] and its multi-thread variant to
/// write bootstrapped GGSW output into the prepared ciphertext in parallel.
pub trait GetGGSWBitMut<T: UnsignedInteger, BE: Backend> {
    /// Returns a mutable view of the GGSW ciphertext for bit `bit`.
    ///
    /// # Panics
    ///
    /// Panics if `bit >= self.bit_size()`.
    fn get_bit(&mut self, bit: usize) -> GGSWPreparedBackendMut<'_, BE>;
    /// Returns mutable views of `count` consecutive GGSW ciphertexts starting
    /// at `start`.
    ///
    /// # Panics
    ///
    /// Panics if `start + count > self.bit_size()`.
    fn get_bits(&mut self, start: usize, count: usize) -> Vec<GGSWPreparedBackendMut<'_, BE>>;
}

impl<D: Data, T: UnsignedInteger, BE: Backend> GetGGSWBitMut<T, BE> for FheUintPrepared<D, T, BE>
where
    GGSWPrepared<D, BE>: GGSWPreparedToBackendMut<BE>,
{
    fn get_bit(&mut self, bit: usize) -> GGSWPreparedBackendMut<'_, BE> {
        assert!(
            bit < self.bits.len(),
            "bit index {bit} out of bounds, len={}",
            self.bits.len()
        );
        self.bits[bit].to_backend_mut()
    }
    fn get_bits(&mut self, start: usize, count: usize) -> Vec<GGSWPreparedBackendMut<'_, BE>> {
        assert!(start + count <= self.bits.len());
        self.bits[start..start + count]
            .iter_mut()
            .map(|bit| bit.to_backend_mut())
            .collect()
    }
}

impl<D: Data, T: UnsignedInteger, BE: Backend> BitSize for FheUintPrepared<D, T, BE> {
    fn bit_size(&self) -> usize {
        T::BITS as usize
    }
}

pub trait FheUintPreparedFactory<T: UnsignedInteger, BE: Backend>
where
    Self: Sized + GGSWPreparedFactory<BE>,
{
    fn fhe_uint_prepared_alloc(
        &self,
        base2k: Base2K,
        dnum: Dnum,
        k_digit: TorusPrecision,
        k_aux: TorusPrecision,
        rank: Rank,
    ) -> FheUintPrepared<BE::OwnedBuf, T, BE> {
        // The public selector value occupies only coefficient zero of at most two limbs.
        let unit = packing_unit_host(base2k);
        let limbs = unit.size();
        FheUintPrepared {
            packing_unit: VecZnx::from_data(BE::from_host_bytes(&unit.data()[..limbs * size_of::<i64>()]), 1, 1, limbs),
            bits: (0..T::BITS)
                .map(|_| self.ggsw_prepared_alloc(base2k, dnum, k_digit, k_aux, rank))
                .collect(),
            _phantom: PhantomData,
        }
    }

    fn fhe_uint_prepared_alloc_from_infos<A>(&self, infos: &A) -> FheUintPrepared<BE::OwnedBuf, T, BE>
    where
        A: GGSWInfos,
    {
        self.fhe_uint_prepared_alloc(infos.base2k(), infos.dnum(), infos.k_digit(), infos.k_aux(), infos.rank())
    }
}

impl<T: UnsignedInteger, BE: Backend> FheUintPrepared<BE::OwnedBuf, T, BE> {
    pub fn alloc_from_infos<A, M>(module: &M, infos: &A) -> Self
    where
        A: GGSWInfos,
        M: FheUintPreparedFactory<T, BE>,
    {
        module.fhe_uint_prepared_alloc_from_infos(infos)
    }

    pub fn alloc<M>(module: &M, base2k: Base2K, dnum: Dnum, k_digit: TorusPrecision, k_aux: TorusPrecision, rank: Rank) -> Self
    where
        M: FheUintPreparedFactory<T, BE>,
    {
        module.fhe_uint_prepared_alloc(base2k, dnum, k_digit, k_aux, rank)
    }
}

impl<T: UnsignedInteger + ToBits, BE: Backend<ZnxWord = i64>> FheUintPrepared<BE::OwnedBuf, T, BE> {
    #[allow(clippy::too_many_arguments)]
    pub fn encrypt_sk<M, S>(
        &mut self,
        module: &M,
        value: T,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        M: FheUintPreparedEncryptSk<T, BE>,
    {
        module.fhe_uint_prepared_encrypt_sk(self, value, sk, source_xe, source_xa, scratch);
    }
}

impl<T: UnsignedInteger + FromBits, BE: Backend<ZnxWord = i64>> FheUintPrepared<BE::OwnedBuf, T, BE> {
    /// Workspace for packing the prepared selectors and decrypting the resulting word.
    pub fn decrypt_tmp_bytes<M, H>(&self, module: &M, keys: &H) -> usize
    where
        M: GLWEBytesOf<BE> + GLWEPlaintextBytesOf<BE> + GLWECmux<BE> + GLWEPack<BE> + GLWEDecrypt<BE>,
        H: GetAutomorphismKey<BE>,
    {
        let pack = FheUint::<BE::OwnedBuf, T, i64>::from_fhe_uint_prepared_tmp_bytes(module, self, self, keys);
        let decrypt = FheUint::<BE::OwnedBuf, T, i64>::word_decrypt_tmp_bytes(module, self);
        BE::scratch_aligned(module.glwe_bytes_of_from_infos(self))
            .checked_add(pack.max(decrypt))
            .expect("prepared decryption scratch size overflow")
    }

    pub fn decrypt<M, S, H>(&self, module: &M, sk: &S, keys: &H, scratch: &mut ScratchArena<'_, BE>) -> T
    where
        M: Borrow<Module<BE>>
            + ModuleLogN
            + GLWEDecrypt<BE>
            + GLWECmux<BE>
            + GLWEPack<BE>
            + GLWEBytesOf<BE>
            + GLWEPlaintextBytesOf<BE>,
        Module<BE>: VecZnxAddAssign<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>,
    {
        assert!(
            self.n() == sk.n() && self.rank() == sk.rank(),
            "invalid prepared decryption key layout"
        );
        assert!(
            self.n().as_usize() == module.n() && module.n().is_multiple_of(T::BITS as usize),
            "invalid packed word degree"
        );
        let bytes = self.decrypt_tmp_bytes(module, keys);
        assert!(scratch.available() >= bytes, "prepared decryption: insufficient scratch");
        scratch.with_wipe(bytes, |scratch| {
            let (mut word, mut work) = scratch.borrow().take_glwe_scratch::<_, Standard>(self);
            FheUint::<BE::OwnedBuf, T, i64>::pack_prepared_into(module, &mut word, self, keys, &mut work);
            FheUint::<BE::OwnedBuf, T, i64>::decrypt_word(module, &word, sk, &mut work)
        })
    }
}

impl<D: Data, T: UnsignedInteger, B: Backend> LWEInfos for FheUintPrepared<D, T, B> {
    fn noise(&self) -> Option<ComponentNoise> {
        self.bits.first().and_then(LWEInfos::noise)
    }

    fn base2k(&self) -> Base2K {
        self.bits[0].base2k()
    }

    fn max_size(&self) -> usize {
        self.bits[0].max_size()
    }

    fn n(&self) -> Degree {
        self.bits[0].n()
    }

    fn k(&self) -> TorusPrecision {
        self.bits[0].k()
    }
}

impl<D: Data, T: UnsignedInteger, B: Backend> GLWEInfos for FheUintPrepared<D, T, B> {
    fn rank(&self) -> Rank {
        self.bits[0].rank()
    }
}

impl<D: Data, T: UnsignedInteger, B: Backend> GGSWInfos for FheUintPrepared<D, T, B> {
    fn k_aux(&self) -> TorusPrecision {
        self.bits[0].k_aux()
    }

    fn k_digit(&self) -> TorusPrecision {
        self.bits[0].k_digit()
    }

    fn dnum(&self) -> Dnum {
        self.bits[0].dnum()
    }
}

impl<BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>> BDDKeyPrepared<BE::OwnedBuf, BRA, BE> {
    pub fn prepare<M>(&mut self, module: &M, other: &BDDKey<BE::OwnedBuf, BRA, BE::ZnxWord>, scratch: &mut ScratchArena<'_, BE>)
    where
        M: BDDKeyPreparedFactory<BRA, BE>,
    {
        module.bdd_key_prepare(self, other, scratch);
    }
}

pub(crate) fn prepare_bit_tmp_bytes<BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    block_size: usize,
    extension_factor: usize,
    res_infos: &impl GGSWInfos,
    bits_infos: &impl GLWEInfos,
    bdd_infos: &impl BDDKeyInfos,
    transform: usize,
) -> usize
where
    Module<BE>: LWEFromGLWE<BE> + GLWEKeyswitch<BE> + CircuitBootstrappingExecute<BRA, BE>,
{
    let mut lwe_infos = bits_infos.lwe_layout();
    lwe_infos.n = bdd_infos.cbt_infos().brk_infos().n_lwe();
    let extraction = get_bit_lwe_tmp_bytes(
        module,
        &lwe_infos,
        bits_infos,
        bdd_infos.ks_glwe_infos().as_ref(),
        &bdd_infos.ks_lwe_infos(),
    );
    let plan = CircuitBootstrappingPlanLayout {
        output_layout: res_infos.ggsw_layout(),
        log_domain: Some(1),
        log_gap_in: Some(circuit_bootstrapping_log_gap_in(res_infos, 1, 1)),
        log_gap_out: None,
        extension_factor: 1,
        block_size,
    };
    let mut bootstrap = module.circuit_bootstrapping_execute_prepared_tmp_bytes(&plan, &bdd_infos.cbt_infos());
    if extension_factor != 1 {
        bootstrap = bootstrap.max(module.circuit_bootstrapping_execute_to_constant_tmp_bytes(
            block_size,
            extension_factor,
            res_infos,
            &bdd_infos.cbt_infos(),
        ));
    }
    let operation = extraction.max(bootstrap).max(transform);
    BE::scratch_aligned(module.lwe_bytes_of_from_infos(&lwe_infos))
        .checked_add(BE::scratch_aligned(operation))
        .expect("FheUint worker scratch size overflows usize")
}

/// Backend-level factory for bootstrapping a packed [`FheUint`] into
/// a [`FheUintPrepared`].
///
/// For each bit of the input word, extracts an LWE ciphertext from the packed
/// GLWE, applies the circuit bootstrapping pipeline (blind rotation + trace +
/// key-switch), and DFT-prepares the resulting GGSW in-place.
///
/// The custom variants prepare a contiguous range and zero the remaining bits.
/// Serial backends execute these methods serially.
impl<T: UnsignedInteger, BE: Backend<ZnxWord = i64>> FheUintPrepared<BE::OwnedBuf, T, BE> {
    /// Checks the preparation operands before clearing any selectors and returns the exclusive bit end.
    pub fn check_preparation<BRA: BlindRotationAlgo>(
        &self,
        module: &Module<BE>,
        bits: &FheUint<BE::OwnedBuf, T, i64>,
        start: usize,
        count: usize,
        plan: Option<&CircuitBootstrappingPlan<BE::OwnedBuf>>,
        key: &(impl BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos),
    ) -> usize {
        let cbt = key.get_cbt_key().0;
        let brk = cbt.blind_rotation_key();
        let end = bits.prepare_bit_end(start, count, brk.n_lwe());
        assert_packed_word_degree::<T>(module.n(), self.n(), [bits.n(), brk.n_glwe()]);
        if let Some(plan) = plan {
            plan.assert_fhe_uint_compatible(&self.ggsw_layout(), cbt);
        }
        if count != 0 {
            check_extraction_key(bits, key);
            check_monomials(brk, module.n(), 1);
        }
        end
    }

    pub fn prepare<BRA, M, K>(
        &mut self,
        module: &M,
        other: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        key: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BRA: BlindRotationAlgo,
        K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos,
        M: FheUintPrepare<BRA, BE>,
    {
        module.fhe_uint_prepare(self, other, key, scratch);
    }
    pub fn prepare_custom<BRA, M, K>(
        &mut self,
        module: &M,
        other: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        bit_start: usize,
        bit_end: usize,
        key: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BRA: BlindRotationAlgo,
        K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos,
        M: FheUintPrepare<BRA, BE>,
    {
        assert!(bit_start <= bit_end);
        module.fhe_uint_prepare_custom(self, other, bit_start, bit_end - bit_start, key, scratch);
    }

    /// Prepares all bits with one worker and a reusable binary constant plan.
    /// Uses the same scratch as [`Self::prepare`].
    ///
    /// # Panics
    /// An incompatible plan or insufficient scratch leaves the destination unchanged.
    pub fn prepare_with_plan<BRA, M, K>(
        &mut self,
        module: &M,
        other: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        plan: &CircuitBootstrappingPlan<BE::OwnedBuf>,
        key: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BRA: BlindRotationAlgo,
        K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos,
        M: FheUintPrepare<BRA, BE>,
    {
        module.fhe_uint_prepare_custom_multi_thread(1, self, other, 0, T::BITS as usize, Some(plan), key, scratch);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_custom_multi_thread<BRA, M, K>(
        &mut self,
        module: &M,
        threads: usize,
        other: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        bit_start: usize,
        bit_end: usize,
        key: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BRA: BlindRotationAlgo,
        K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos,
        M: FheUintPrepare<BRA, BE>,
    {
        assert!(bit_start <= bit_end);
        module.fhe_uint_prepare_custom_multi_thread(threads, self, other, bit_start, bit_end - bit_start, None, key, scratch);
    }
}
