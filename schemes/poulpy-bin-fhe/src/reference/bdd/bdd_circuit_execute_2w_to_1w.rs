use super::bdd_parallel_tmp_bytes;
use crate::{
    api::BDDCircuitExecute,
    circuits::{BitSize, GetBitCircuitInfo},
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
    Module<BE>: Sized + GLWEBytesOf<BE> + ModuleLogN + BDDCircuitExecute<BE> + GLWEPack<BE> + GLWECopy<BE>,
{
    let glwe_slot_bytes = BE::scratch_aligned(module.glwe_bytes_of_from_infos(res_infos))
        .checked_mul(T::BITS as usize)
        .expect("BDD scratch size overflow");
    let layouts = [a_infos.ggsw_layout(), b_infos.ggsw_layout()];
    let worker_bytes = module.bdd_circuit_execute_circuit_tmp_bytes(res_infos, &layouts, circuit);
    let bdd_bytes = bdd_parallel_tmp_bytes::<BE>(threads, circuit.output_size(), worker_bytes);
    let atk = key.get_automorphism_key(-1, res_infos.k()).unwrap_or_else(|e| panic!("{e}"));
    let pack_bytes = module.glwe_pack_tmp_bytes(res_infos, res_infos, &atk);
    glwe_slot_bytes
        .checked_add(bdd_bytes.max(pack_bytes))
        .expect("BDD scratch size overflow")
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
    Module<BE>: Sized + GLWEBytesOf<BE> + ModuleLogN + BDDCircuitExecute<BE> + GLWEPack<BE> + GLWECopy<BE>,
{
    let bytes = bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes_reference::<BE, C, T, _, _, _, _>(
        module, threads, out, a, b, circuit, key,
    );
    assert!(
        scratch.available() >= bytes,
        "bdd_circuit_execute_2w_to_1w: insufficient scratch"
    );
    let (mut out_bits, mut scratch_1) = scratch.borrow().take_glwe_slice_scratch(T::BITS as usize, out);

    let helper = FheUintHelper { data: [a, b] };
    module.bdd_circuit_execute_multi_thread(threads, &mut out_bits, &helper, circuit, &mut scratch_1);

    // Repacks the bits
    out.pack(module, out_bits, key, &mut scratch_1);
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
    Module<BE>: GLWEBytesOf<BE> + ModuleLogN + BDDCircuitExecute<BE> + GLWEPack<BE> + GLWECopy<BE>,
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
