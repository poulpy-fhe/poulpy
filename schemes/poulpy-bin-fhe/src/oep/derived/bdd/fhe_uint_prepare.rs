use crate::{
    api::FheUintPrepare,
    bootstrapping::BlindRotationAlgo,
    encoding::UnsignedInteger,
    layouts::{BDDKeyHelper, BDDKeyInfos, FheUint, FheUintPrepared},
};
use poulpy_core::layouts::{GGSWInfos, GLWEInfos};
use poulpy_hal::{execution::worker_count, layouts::*};
#[allow(clippy::too_many_arguments)]
pub(crate) fn fhe_uint_prepare_derived<BRA: BlindRotationAlgo, BE: Backend, K, T: UnsignedInteger>(
    module: &Module<BE>,
    res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
    bits: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
    key: &K,
    scratch: &mut ScratchArena<'_, BE>,
) where
    K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos,
    Module<BE>: FheUintPrepare<BRA, BE>,
{
    module.fhe_uint_prepare_custom(res, bits, 0, T::BITS as usize, key, scratch);
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn fhe_uint_prepare_custom_derived<BRA: BlindRotationAlgo, BE: Backend, K, T: UnsignedInteger>(
    module: &Module<BE>,
    res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
    bits: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
    bit_start: usize,
    bit_count: usize,
    key: &K,
    scratch: &mut ScratchArena<'_, BE>,
) where
    K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos,
    Module<BE>: FheUintPrepare<BRA, BE>,
{
    module.fhe_uint_prepare_custom_multi_thread(1, res, bits, bit_start, bit_count, None, key, scratch)
}

pub(crate) fn fhe_uint_prepare_custom_multi_thread_tmp_bytes_derived<BRA: BlindRotationAlgo, BE: Backend, R, A, B>(
    module: &Module<BE>,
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
    B: BDDKeyInfos,
    Module<BE>: FheUintPrepare<BRA, BE>,
{
    let workers = worker_count::<BE::TaskExecutor>(threads, bit_count);
    if workers == 0 {
        return 0;
    }
    let bytes = module.fhe_uint_prepare_tmp_bytes(block_size, 1, res_infos, bits_infos, bdd_infos);
    workers
        .checked_mul(bytes)
        .expect("FheUint parallel scratch size overflows usize")
}
