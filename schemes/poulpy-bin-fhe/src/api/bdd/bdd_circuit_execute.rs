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
    /// Scratch bound for one worker of the selected execution body with one
    /// selector layout and at most `state_size` live intermediate ciphertexts.
    /// Use [`Self::bdd_circuit_execute_circuit_tmp_bytes`] for a specific circuit.
    fn bdd_circuit_execute_tmp_bytes<R, G>(&self, state_size: usize, res_infos: &R, ggsw_infos: &G) -> usize
    where
        R: GLWEInfos,
        G: GGSWInfos;
    #[allow(clippy::too_many_arguments)]
    /// Per-worker scratch for the circuit with one selector layout. For mixed
    /// selectors take the maximum of this query over all input layouts.
    fn bdd_circuit_execute_circuit_tmp_bytes<R, G, C>(&self, res_infos: &R, ggsw_infos: &G, circuit: &C) -> usize
    where
        R: GLWEInfos,
        G: GGSWInfos,
        C: GetBitCircuitInfo;
    #[allow(clippy::too_many_arguments)]
    /// Single-threaded BDD circuit evaluation with the same layout requirements
    /// and refusals as [`Self::bdd_circuit_execute_multi_thread`].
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
    /// selected backend's task executor. Each worker needs the largest
    /// [`Self::bdd_circuit_execute_circuit_tmp_bytes`] over the selector layouts.
    /// All active output ciphertexts must share one GLWE layout and limb capacity.
    ///
    /// # Panics
    ///
    /// Panics before writing if the input or output slice is too short, the first
    /// `circuit.output_size()` outputs differ in layout or capacity, or the arena is too small.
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
