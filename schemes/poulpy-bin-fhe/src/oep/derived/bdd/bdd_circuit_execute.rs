use crate::{
    api::BDDCircuitExecute,
    circuits::{BitSize, GetBitCircuitInfo},
    layouts::{GetGGSWBit, max_selector_tmp_bytes},
};
use poulpy_core::layouts::*;
use poulpy_hal::layouts::*;
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdd_circuit_execute_circuit_tmp_bytes_derived<BE: Backend, R, G, C>(
    module: &Module<BE>,
    res_infos: &R,
    ggsw_infos: &[G],
    circuit: &C,
) -> usize
where
    R: GLWEInfos,
    G: GGSWInfos,
    C: GetBitCircuitInfo,
    Module<BE>: BDDCircuitExecute<BE>,
{
    assert!(
        !ggsw_infos.is_empty() || circuit.input_size() == 0,
        "bdd_circuit_execute: missing input layouts"
    );
    let state_size = circuit.max_state_size();
    max_selector_tmp_bytes(ggsw_infos.iter().map(GGSWInfos::ggsw_layout), |layout| {
        module.bdd_circuit_execute_tmp_bytes(state_size, res_infos, layout)
    })
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn bdd_circuit_execute_derived<BE: Backend, C, G, O>(
    module: &Module<BE>,
    out: &mut [O],
    inputs: &G,
    circuit: &C,
    scratch: &mut ScratchArena<'_, BE>,
) where
    G: GetGGSWBit<BE> + BitSize,
    C: GetBitCircuitInfo,
    O: GLWEToBackendMut<BE> + GLWEInfos + Send,
    Module<BE>: BDDCircuitExecute<BE>,
{
    module.bdd_circuit_execute_multi_thread(1, out, inputs, circuit, scratch);
}
