use crate::{
    circuits::{BitSize, GetBitCircuitInfo},
    layouts::GetGGSWBit,
};
use poulpy_core::layouts::*;
use poulpy_hal::layouts::*;
/// Backend implementation contract for [`BDDCircuitExecute`](crate::api::BDDCircuitExecute).
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait BDDCircuitExecuteImpl: Backend {
    /// Bounds one worker of [`Self::bdd_circuit_execute_multi_thread`] for any circuit
    /// with at most `state_size` live ciphertexts and the supplied selector layout.
    #[allow(clippy::too_many_arguments)]
    fn bdd_circuit_execute_tmp_bytes<R, G>(module: &Module<Self>, state_size: usize, res_infos: &R, ggsw_infos: &G) -> usize
    where
        R: GLWEInfos,
        G: GGSWInfos;
    /// `bdd_circuit_execute_circuit_tmp_bytes_derived` calls the selected
    /// [`Self::bdd_circuit_execute_tmp_bytes`] for one input layout at `circuit.max_state_size()`.
    #[allow(clippy::too_many_arguments)]
    fn bdd_circuit_execute_circuit_tmp_bytes<R, G, C>(module: &Module<Self>, res_infos: &R, ggsw_infos: &G, circuit: &C) -> usize
    where
        R: GLWEInfos,
        G: GGSWInfos,
        C: GetBitCircuitInfo,
    {
        crate::oep::derived::bdd::bdd_circuit_execute_circuit_tmp_bytes_derived::<Self, _, _, _>(
            module, res_infos, ggsw_infos, circuit,
        )
    }
    /// Default body: `bdd_circuit_execute_derived`, the selected [`Self::bdd_circuit_execute_multi_thread`] with `threads
    /// = 1`.
    #[allow(clippy::too_many_arguments)]
    fn bdd_circuit_execute<C, G, O>(
        module: &Module<Self>,
        out: &mut [O],
        inputs: &G,
        circuit: &C,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        G: GetGGSWBit<Self> + BitSize,
        C: GetBitCircuitInfo,
        O: GLWEToBackendMut<Self> + GLWEInfos + Send,
    {
        crate::oep::derived::bdd::bdd_circuit_execute_derived::<Self, _, _, _>(module, out, inputs, circuit, scratch)
    }
    /// Reproduces
    /// [`bdd_circuit_execute_multi_thread_reference`](crate::reference::bdd::bdd_circuit_execute_multi_thread_reference)
    /// bit for bit for every thread count and executor. Both scratch queries must
    /// cover one worker when maximized over the input layouts. Active outputs
    /// must agree in GLWE layout and allocated limb capacity before any write.
    #[allow(clippy::too_many_arguments)]
    fn bdd_circuit_execute_multi_thread<C, G, O>(
        module: &Module<Self>,
        threads: usize,
        out: &mut [O],
        inputs: &G,
        circuit: &C,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        G: GetGGSWBit<Self> + BitSize,
        C: GetBitCircuitInfo,
        O: GLWEToBackendMut<Self> + GLWEInfos + Send;
}
