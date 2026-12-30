use crate::{
    circuits::GetBitCircuitInfo,
    encoding::UnsignedInteger,
    layouts::{FheUint, FheUintPrepared},
};
use poulpy_core::layouts::*;
use poulpy_hal::layouts::*;
/// Backend-level executor for two-input BDD circuits (`Z × Z → Z`).
///
/// Evaluates a BDD circuit that reads two encrypted integers and produces
/// one encrypted integer.  The two input [`FheUintPrepared`] values are
/// concatenated into a virtual bit-array, with `a` occupying bits
/// `[0, T::BITS)` and `b` occupying `[T::BITS, 2*T::BITS)`.  After BDD
/// evaluation the output bits are repacked into a single [`FheUint`].
///
/// Pass both input GGSW layouts to the scratch query, in operand order.
/// Each worker can process either layout. Both execution forms reject
/// insufficient scratch before writing to `out`.
///
/// # Panics
/// Queries and execution reject layouts at a different degree from the module
/// or a degree that is not a multiple of the word width, before writing the output.
pub trait BDDCircuitExecute2WTo1W<BE: Backend> {
    #[allow(clippy::too_many_arguments)]
    fn bdd_circuit_execute_2w_to_1w<C, H, T>(
        &self,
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
        BE: Backend<ZnxWord = i64>;
    #[allow(clippy::too_many_arguments)]
    /// Minimum scratch size in bytes for [`bdd_circuit_execute_2w_to_1w`][Self::bdd_circuit_execute_2w_to_1w]
    /// (one BDD worker).
    fn bdd_circuit_execute_2w_to_1w_tmp_bytes<C, T, R, A, B, H>(
        &self,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        circuit: &C,
        key: &H,
    ) -> usize
    where
        C: GetBitCircuitInfo,
        T: UnsignedInteger,
        R: GLWEInfos,
        A: GGSWInfos,
        B: GGSWInfos,
        H: GetAutomorphismKey<BE>;
    #[allow(clippy::too_many_arguments)]
    /// Minimum scratch size in bytes for [`bdd_circuit_execute_2w_to_1w_multi_thread`][Self::bdd_circuit_execute_2w_to_1w_multi_thread].
    fn bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes<C, T, R, A, B, H>(
        &self,
        threads: usize,
        res_infos: &R,
        a_infos: &A,
        b_infos: &B,
        circuit: &C,
        key: &H,
    ) -> usize
    where
        C: GetBitCircuitInfo,
        T: UnsignedInteger,
        R: GLWEInfos,
        A: GGSWInfos,
        B: GGSWInfos,
        H: GetAutomorphismKey<BE>;
    #[allow(clippy::too_many_arguments)]
    fn bdd_circuit_execute_2w_to_1w_multi_thread<C, H, T>(
        &self,
        threads: usize,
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
        BE: Backend<ZnxWord = i64>;
}
