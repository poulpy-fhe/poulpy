use crate::{
    api::CircuitBootstrappingExecute,
    bootstrapping::BlindRotationAlgo,
    encoding::{ToBits, UnsignedInteger},
    layouts::{BDDKeyInfos, BDDKeyPrepared, BlindRotationKeyInfos, CircuitBootstrappingKeyInfos, FheUint},
    reference::bdd::prepare_bit_tmp_bytes,
};
use poulpy_core::{
    GGSWNoise, GLWEKeyswitch, LWEFromGLWE, ScratchArenaTakeLWE,
    layouts::{
        Base2K, Degree, Dnum, GGSW, GGSWAlloc, GGSWInfos, GLWEInfos, GLWESecretPreparedToBackendRef, LWEInfos, ModuleCoreAlloc,
        Rank, TorusPrecision, prepared::GGLWEPreparedToBackendRef,
    },
};
use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    api::ModuleN,
    layouts::{
        Backend, Data, HostBackend, HostDataMut, HostDataRef, Module, ScalarZnx, ScratchArena, Stats, ZnxViewMut, ZnxWord,
    },
};
use std::marker::PhantomData;

/// A debug variant of `FheUintPrepared` that stores per-bit GGSW ciphertexts
/// in standard (non-DFT) form.
///
/// Compared to `FheUintPrepared`, this variant cannot be used as a CMux
/// selector directly, but it allows noise measurement via
/// [`FheUintPreparedDebug::noise_stats`] without a forward DFT transform.
///
/// ## Usage
///
/// Intended for testing and parameter validation.  Construct with
/// [`FheUintPreparedDebug::alloc`] and populate with
/// [`FheUintPreparedDebug::prepare`].
pub struct FheUintPreparedDebug<D: Data, T: UnsignedInteger, W: ZnxWord> {
    pub(crate) bits: Vec<GGSW<D, W>>,
    pub(crate) _phantom: PhantomData<T>,
}

impl<D: Data, T: UnsignedInteger, W: ZnxWord> FheUintPreparedDebug<D, T, W> {
    pub fn alloc_from_infos<A, M>(module: &M, infos: &A) -> Self
    where
        M: GGSWAlloc + ModuleN + ModuleCoreAlloc<OwnedBuf = D, ZnxWord = W>,
        A: GGSWInfos,
    {
        Self::alloc(
            module,
            infos.base2k(),
            infos.dnum(),
            infos.k_digit(),
            infos.k_aux(),
            infos.rank(),
        )
    }

    pub fn alloc<M>(module: &M, base2k: Base2K, dnum: Dnum, k_digit: TorusPrecision, k_aux: TorusPrecision, rank: Rank) -> Self
    where
        M: ModuleN + ModuleCoreAlloc<OwnedBuf = D, ZnxWord = W> + GGSWAlloc,
    {
        Self {
            bits: (0..T::BITS)
                .map(|_| module.ggsw_alloc(base2k, dnum, k_digit, k_aux, rank))
                .collect(),
            _phantom: PhantomData,
        }
    }
}

impl<D: HostDataRef, T: UnsignedInteger, W: ZnxWord> LWEInfos for FheUintPreparedDebug<D, T, W> {
    fn base2k(&self) -> Base2K {
        self.bits[0].base2k()
    }

    fn n(&self) -> Degree {
        self.bits[0].n()
    }

    fn max_size(&self) -> usize {
        self.bits[0].max_size()
    }

    fn k(&self) -> TorusPrecision {
        self.bits[0].k()
    }
}

impl<D: HostDataRef, T: UnsignedInteger, W: ZnxWord> GLWEInfos for FheUintPreparedDebug<D, T, W> {
    fn rank(&self) -> Rank {
        self.bits[0].rank()
    }
}

impl<D: HostDataRef, T: UnsignedInteger, W: ZnxWord> GGSWInfos for FheUintPreparedDebug<D, T, W> {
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

impl<T: UnsignedInteger + ToBits> FheUintPreparedDebug<AlignedBuf, T, i64> {
    pub fn noise_stats<S, M, BE>(
        &self,
        module: &M,
        row: usize,
        col: usize,
        want: T,
        sk: &S,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Vec<Stats>
    where
        S: GLWESecretPreparedToBackendRef<BE>,
        M: GGSWNoise<BE>,
        BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend,
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: AsMut<[u8]> + AsRef<[u8]> + Sync,
    {
        let mut stats = Vec::new();
        for (i, ggsw) in self.bits.iter().enumerate() {
            // `alloc_aligned` zero-fills, so only the constant coefficient is set.
            let mut pt_want: ScalarZnx<AlignedBuf, i64> = ScalarZnx::from_data(
                alloc_aligned::<u8>(ScalarZnx::<AlignedBuf, i64>::bytes_of(usize::from(self.n()), 1)),
                usize::from(self.n()),
                1,
            );
            pt_want.at_mut(0, 0)[0] = want.bit(i) as i64;
            let mut scratch_bit = scratch.borrow();
            stats.push(ggsw.noise_stats(module, row, col, &pt_want.to_ref(), sk, &mut scratch_bit));
        }
        stats
    }
}

/// Backend-level factory for building [`FheUintPreparedDebug`] values.
///
/// Unlike `FheUintPrepare`, this variant stores the per-bit GGSW ciphertexts
/// in standard (non-DFT) form, enabling noise inspection via
/// [`FheUintPreparedDebug::noise_stats`] without a forward DFT transform.
pub trait FheUintPrepareDebug<
    BRA: BlindRotationAlgo,
    T: UnsignedInteger,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef> + HostBackend,
>
{
    /// Scratch for [`Self::fhe_uint_prepare_debug`], including the extracted LWE.
    fn fhe_uint_prepare_debug_tmp_bytes(
        &self,
        block_size: usize,
        res_infos: &impl GGSWInfos,
        bits_infos: &impl GLWEInfos,
        key_infos: &impl BDDKeyInfos,
    ) -> usize;

    /// Bootstraps every bit of `bits` into `res` in standard form.
    ///
    /// # Panics
    /// Insufficient scratch leaves every output bit unchanged.
    fn fhe_uint_prepare_debug(
        &self,
        res: &mut FheUintPreparedDebug<BE::OwnedBuf, T, BE::ZnxWord>,
        bits: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        key: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    );
}

impl<BRA: BlindRotationAlgo, BE: Backend + HostBackend, T: UnsignedInteger> FheUintPrepareDebug<BRA, T, BE> for Module<BE>
where
    Self: ModuleN + LWEFromGLWE<BE> + GLWEKeyswitch<BE> + CircuitBootstrappingExecute<BRA, BE>,
    BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64>,
    BE::OwnedBuf: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    fn fhe_uint_prepare_debug_tmp_bytes(
        &self,
        block_size: usize,
        res_infos: &impl GGSWInfos,
        bits_infos: &impl GLWEInfos,
        key_infos: &impl BDDKeyInfos,
    ) -> usize {
        prepare_bit_tmp_bytes::<BRA, BE>(self, block_size, 1, res_infos, bits_infos, key_infos, 0)
    }

    fn fhe_uint_prepare_debug(
        &self,
        res: &mut FheUintPreparedDebug<BE::OwnedBuf, T, BE::ZnxWord>,
        bits: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        key: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        let mut lwe_infos = bits.lwe_layout();
        lwe_infos.n = key.cbt.blind_rotation_key().n_lwe();
        bits.prepare_bit_end(0, T::BITS as usize, lwe_infos.n);
        let needed = <Self as FheUintPrepareDebug<BRA, T, BE>>::fhe_uint_prepare_debug_tmp_bytes(
            self,
            key.cbt.block_size(),
            res,
            bits,
            key,
        );
        assert!(scratch.available() >= needed, "fhe_uint_prepare_debug: insufficient scratch");
        let plan = key.cbt.prepare_to_constant(self, 1, 1, res);
        let (mut tmp_lwe, mut scratch_1) = scratch.borrow().take_lwe_scratch(&lwe_infos);
        for (bit, dst) in res.bits.iter_mut().enumerate() {
            let mut scratch_bit = scratch_1.borrow();
            let ks_glwe_ref = key.ks_glwe.as_ref().map(|k| k.to_backend_ref());
            bits.get_bit_lwe(
                self,
                bit,
                &mut tmp_lwe,
                ks_glwe_ref.as_ref(),
                &key.ks_lwe.to_backend_ref(),
                &mut scratch_bit,
            );
            plan.execute(self, dst, &tmp_lwe, &key.cbt, &mut scratch_bit);
        }
    }
}

impl<T: UnsignedInteger> FheUintPreparedDebug<AlignedBuf, T, i64> {
    pub fn prepare<BRA, M, BE>(
        &mut self,
        module: &M,
        other: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        key: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BRA: BlindRotationAlgo,
        BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HostBackend,
        M: FheUintPrepareDebug<BRA, T, BE>,
    {
        module.fhe_uint_prepare_debug(self, other, key, scratch);
    }
}
