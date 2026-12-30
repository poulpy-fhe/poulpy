use super::{execute_word, shared_shift::ShiftScratch, word_tmp_bytes};
use crate::{
    api::{BDDCircuitExecute, GLWECmux},
    circuits::{BitSize, GetBitCircuitInfo, ShiftKind},
    encoding::UnsignedInteger,
    layouts::{FheUint, FheUintPrepared, GetGGSWBit},
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::{api::*, layouts::*};

struct FheUintHelper<'a, T: UnsignedInteger, BE: Backend<ZnxWord = i64>> {
    data: [&'a FheUintPrepared<BE::OwnedBuf, T, BE>; 2],
}

impl<'a, T: UnsignedInteger, BE: Backend<ZnxWord = i64>> GetGGSWBit<BE> for FheUintHelper<'a, T, BE> {
    fn get_bit(&self, bit: usize) -> &GGSWPrepared<BE::OwnedBuf, BE> {
        let lo: usize = bit % T::BITS as usize;
        let hi: usize = bit / T::BITS as usize;
        self.data[hi].get_bit(lo)
    }
}

impl<'a, T: UnsignedInteger, BE: Backend<ZnxWord = i64>> BitSize for FheUintHelper<'a, T, BE> {
    fn bit_size(&self) -> usize {
        T::BITS as usize * self.data.len()
    }
}

fn shared_shift<T: UnsignedInteger>(circuit: &impl GetBitCircuitInfo) -> Option<ShiftKind> {
    let kind = circuit.shared_shift()?;
    let width = T::BITS as usize;
    assert!(
        width <= u128::BITS as usize && circuit.output_size() == width && circuit.input_size() == width + T::LOG_BITS as usize,
        "invalid shared shift circuit dimensions"
    );
    Some(kind)
}

#[allow(clippy::too_many_arguments)]
/// [`crate::api::BDDCircuitExecute2WTo1W::bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes`] as selected by
/// [`impl_bdd_circuit_execute_2w_to_1w_reference_full!`](crate::impl_bdd_circuit_execute_2w_to_1w_reference_full).
pub fn bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes_reference<BE: Backend<ZnxWord = i64>, C, T, R, A, B, H>(
    module: &Module<BE>,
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
    H: GetAutomorphismKey<BE>,
    Module<BE>: GLWEBytesOf<BE> + ModuleLogN + BDDCircuitExecute<BE> + GLWEPack<BE> + GLWECopy<BE> + GLWECmux<BE>,
{
    if shared_shift::<T>(circuit).is_some() {
        return ShiftScratch::new::<BE, T>(module, threads, res_infos, a_infos, b_infos, key).total_bytes;
    }
    word_tmp_bytes::<BE, T>(
        module,
        threads,
        res_infos,
        &[a_infos.ggsw_layout(), b_infos.ggsw_layout()],
        circuit,
        key,
    )
}
#[allow(clippy::too_many_arguments)]
/// [`crate::api::BDDCircuitExecute2WTo1W::bdd_circuit_execute_2w_to_1w_multi_thread`] as selected by
/// [`impl_bdd_circuit_execute_2w_to_1w_reference_full!`](crate::impl_bdd_circuit_execute_2w_to_1w_reference_full).
pub fn bdd_circuit_execute_2w_to_1w_multi_thread_reference<BE, C, H, T>(
    module: &Module<BE>,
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
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GLWEBytesOf<BE>
        + ModuleLogN
        + BDDCircuitExecute<BE>
        + GLWEPack<BE>
        + GLWECopy<BE>
        + GLWECmux<BE>
        + GLWEZero<BE>
        + VecZnxAddScalarAssign<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>,
{
    if let Some(kind) = shared_shift::<T>(circuit) {
        ShiftScratch::new::<BE, T>(module, threads, out, a, b, key).execute(module, out, a, b, kind, key, scratch);
        return;
    }
    let bytes = bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes_reference::<BE, C, T, _, _, _, _>(
        module, threads, out, a, b, circuit, key,
    );
    assert!(
        scratch.available() >= bytes,
        "bdd_circuit_execute_2w_to_1w: insufficient scratch"
    );
    execute_word(module, threads, out, &FheUintHelper { data: [a, b] }, circuit, key, scratch);
}

/// Reference bodies of the required [`BDDCircuitExecute2WTo1WImpl`](crate::oep::BDDCircuitExecute2WTo1WImpl) methods,
/// which [`impl_bdd_circuit_execute_2w_to_1w_reference_full!`](crate::impl_bdd_circuit_execute_2w_to_1w_reference_full)
/// forwards to.
pub trait BDDCircuitExecute2WTo1WReference<BE: Backend> {
    fn bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes_reference<C, T, R, A, B, H>(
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
    fn bdd_circuit_execute_2w_to_1w_multi_thread_reference<C, H, T>(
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
        H: GetAutomorphismKey<BE>;
}

impl<BE: Backend<ZnxWord = i64>> BDDCircuitExecute2WTo1WReference<BE> for Module<BE>
where
    Module<BE>: GLWEBytesOf<BE>
        + ModuleLogN
        + BDDCircuitExecute<BE>
        + GLWEPack<BE>
        + GLWECopy<BE>
        + GLWECmux<BE>
        + GLWEZero<BE>
        + VecZnxAddScalarAssign<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>,
{
    fn bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes_reference<C, T, R, A, B, H>(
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
        H: GetAutomorphismKey<BE>,
    {
        bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes_reference::<BE, C, T, R, A, B, H>(
            self, threads, res_infos, a_infos, b_infos, circuit, key,
        )
    }

    fn bdd_circuit_execute_2w_to_1w_multi_thread_reference<C, H, T>(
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
    {
        bdd_circuit_execute_2w_to_1w_multi_thread_reference(self, threads, out, a, b, circuit, key, scratch)
    }
}
