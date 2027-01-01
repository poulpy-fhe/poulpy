use crate::{
    api::BDDCircuitExecute2WTo1W,
    circuits::GetBitCircuitInfo,
    encoding::UnsignedInteger,
    layouts::{FheUint, FheUintPrepared},
};
use poulpy_core::layouts::*;
use poulpy_hal::layouts::*;
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdd_circuit_execute_2w_to_1w_derived<BE, C, H, T>(
    module: &Module<BE>,
    out: &mut FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
    a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
    b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
    circuit: &C,
    key: &H,
    scratch: &mut ScratchArena<'_, BE>,
) where
    T: UnsignedInteger,
    C: GetBitCircuitInfo,
    H: GetAutomorphismKey<BE>,
    BE: Backend<ZnxWord = i64>,
    Module<BE>: BDDCircuitExecute2WTo1W<BE>,
{
    module.bdd_circuit_execute_2w_to_1w_multi_thread(1, out, a, b, circuit, key, scratch);
}

/// The serial wrapper uses the selected one-worker execution budget.
pub(crate) fn bdd_circuit_execute_2w_to_1w_tmp_bytes_derived<BE, C, T, R, A, B, H>(
    module: &Module<BE>,
    res_infos: &R,
    a_infos: &A,
    b_infos: &B,
    circuit: &C,
    key: &H,
) -> usize
where
    BE: Backend,
    C: GetBitCircuitInfo,
    T: UnsignedInteger,
    R: GLWEInfos,
    A: GGSWInfos,
    B: GGSWInfos,
    H: GetAutomorphismKey<BE>,
    Module<BE>: BDDCircuitExecute2WTo1W<BE>,
{
    module.bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes::<C, T, R, A, B, H>(1, res_infos, a_infos, b_infos, circuit, key)
}
