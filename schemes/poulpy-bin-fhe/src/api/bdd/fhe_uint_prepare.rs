use crate::{
    bootstrapping::BlindRotationAlgo,
    encoding::UnsignedInteger,
    layouts::{BDDKeyHelper, BDDKeyInfos, CircuitBootstrappingPlan, FheUint, FheUintPrepared},
};
use poulpy_core::layouts::*;
use poulpy_hal::layouts::*;
/// Bootstraps packed integer bits into prepared GGSW ciphertexts.
///
/// Full, partial-range and parallel execution use the selected backend contract.
pub trait FheUintPrepare<BRA: BlindRotationAlgo, BE: Backend> {
    #[allow(clippy::too_many_arguments)]
    /// Scratch for one worker, already rounded to the backend's worker alignment.
    /// Use extension factor one for `fhe_uint_prepare` and `fhe_uint_prepare_custom`.
    /// For a range with more than one worker, use [`Self::fhe_uint_prepare_custom_multi_thread_tmp_bytes`].
    fn fhe_uint_prepare_tmp_bytes<R, A, B>(
        &self,
        block_size: usize,
        extension_factor: usize,
        res_infos: &R,
        bits_infos: &A,
        bdd_infos: &B,
    ) -> usize
    where
        R: GGSWInfos,
        A: GLWEInfos,
        B: BDDKeyInfos;
    /// Total scratch for [`Self::fhe_uint_prepare_custom_multi_thread`] with or without a plan.
    /// Panics for zero threads or an overflowing byte count.
    fn fhe_uint_prepare_custom_multi_thread_tmp_bytes<R, A, B>(
        &self,
        threads: usize,
        bit_count: usize,
        block_size: usize,
        res_infos: &R,
        bits_infos: &A,
        bdd_infos: &B,
    ) -> usize
    where
        R: GGSWInfos,
        A: GLWEInfos,
        B: BDDKeyInfos;

    #[allow(clippy::too_many_arguments)]
    fn fhe_uint_prepare<K, T: UnsignedInteger>(
        &self,
        res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
        bits: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        key: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos;
    #[allow(clippy::too_many_arguments)]
    fn fhe_uint_prepare_custom<K, T: UnsignedInteger>(
        &self,
        res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
        bits: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        bit_start: usize,
        bit_count: usize,
        key: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos;
    /// Prepares `bit_count` bits starting at `bit_start` and clears every other selector.
    /// Use a constant-output plan prepared for log domain one and extension factor one
    /// to reuse its LUT across words. With `None`, a nonempty call builds one plan.
    /// The input, key and plan are read-only. An empty range needs no scratch.
    ///
    /// # Panics
    /// Invalid ranges, zero threads, insufficient scratch, an oversized extraction
    /// dimension for a nonempty range, mismatched degrees, incompatible extraction keys,
    /// incomplete monomial tables or an incompatible plan leave the output untouched.
    #[allow(clippy::too_many_arguments)]
    fn fhe_uint_prepare_custom_multi_thread<K, T: UnsignedInteger>(
        &self,
        threads: usize,
        res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
        bits: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
        bit_start: usize,
        bit_count: usize,
        plan: Option<&CircuitBootstrappingPlan<BE::OwnedBuf>>,
        key: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos;
}
