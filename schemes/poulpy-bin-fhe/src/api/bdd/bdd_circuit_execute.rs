use crate::{
    circuits::{BitSize, GetBitCircuitInfo},
    layouts::GetGGSWBit,
};
use poulpy_core::layouts::*;
use poulpy_hal::layouts::*;
/// Backend-level BDD circuit evaluator.
///
/// Evaluates a multi-output BDD circuit on a set of encrypted input bits,
/// producing one GLWE ciphertext per output bit.  The circuit is represented as
/// a sequence of [`Node`](crate::circuits::Node) entries arranged in BDD levels; each level is evaluated
/// using [`GLWECmux`](crate::api::GLWECmux) gates.
pub trait BDDCircuitExecute<BE: Backend> {
    #[allow(clippy::too_many_arguments)]
    /// Returns the minimum scratch-space size in bytes required by a single
    /// thread of BDD circuit evaluation.
    ///
    /// `state_size` is the maximum number of live intermediate GLWE values
    /// (i.e. `max_inter_state` from [`BitCircuit`](crate::circuits::BitCircuit)). This bound covers one
    /// selector layout. For mixed inputs use [`Self::bdd_circuit_execute_circuit_tmp_bytes`].
    fn bdd_circuit_execute_tmp_bytes<R, G>(&self, state_size: usize, res_infos: &R, ggsw_infos: &G) -> usize
    where
        R: GLWEInfos,
        G: GGSWInfos;
    #[allow(clippy::too_many_arguments)]
    /// Per-worker scratch for the circuit. Include every distinct GGSW input
    /// layout in `ggsw_infos`. Repeated layouts are allowed.
    ///
    /// # Panics
    ///
    /// Panics if the circuit takes inputs and no layouts are supplied.
    fn bdd_circuit_execute_circuit_tmp_bytes<R, G, C>(&self, res_infos: &R, ggsw_infos: &[G], circuit: &C) -> usize
    where
        R: GLWEInfos,
        G: GGSWInfos,
        C: GetBitCircuitInfo;
    #[allow(clippy::too_many_arguments)]
    /// Single-threaded BDD circuit evaluation.
    ///
    /// Evaluates `circuit` on `inputs`, writing one GLWE ciphertext per output
    /// bit into `out[0..circuit.output_size()]`.  Elements beyond
    /// `output_size` are zeroed.
    ///
    /// Delegates to [`bdd_circuit_execute_multi_thread`][Self::bdd_circuit_execute_multi_thread]
    /// with `threads = 1`.
    fn bdd_circuit_execute<C, G, O>(&self, out: &mut [O], inputs: &G, circuit: &C, scratch: &mut ScratchArena<'_, BE>)
    where
        G: GetGGSWBit<BE> + BitSize,
        C: GetBitCircuitInfo,
        O: GLWEToBackendMut<BE> + GLWEInfos + Send;
    #[allow(clippy::too_many_arguments)]
    /// Multi-threaded BDD circuit evaluation.
    ///
    /// Partitions the output bits across at most `threads` workers using the
    /// selected backend's task executor. Each worker receives a dedicated slice of the
    /// scratch arena of size
    /// [`Self::bdd_circuit_execute_circuit_tmp_bytes`].
    ///
    /// # Panics
    ///
    /// Panics before writing to `out` if the arena cannot provide one scratch slice per active worker.
    fn bdd_circuit_execute_multi_thread<C, G, O>(
        &self,
        threads: usize,
        out: &mut [O],
        inputs: &G,
        circuit: &C,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        G: GetGGSWBit<BE> + BitSize,
        C: GetBitCircuitInfo,
        O: GLWEToBackendMut<BE> + GLWEInfos + Send;
}
