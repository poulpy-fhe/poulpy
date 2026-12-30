use crate::{
    api::CircuitBootstrappingExecute,
    bootstrapping::{BlindRotationAlgo, circuit_bootstrapping_log_gap_in},
    encoding::UnsignedInteger,
    layouts::{
        BDDKeyHelper, BDDKeyInfos, BlindRotationKeyInfos, CircuitBootstrappingKeyInfos, CircuitBootstrappingPlan,
        CircuitBootstrappingPlanLayout, FheUint, FheUintPrepared, get_bit_lwe_tmp_bytes,
    },
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::layouts::*;
#[allow(clippy::too_many_arguments)]
/// [`crate::api::FheUintPrepare::fhe_uint_prepare_tmp_bytes`] as selected by
/// [`impl_fhe_uint_prepare_reference_full!`](crate::impl_fhe_uint_prepare_reference_full).
pub fn fhe_uint_prepare_tmp_bytes_reference<BRA: BlindRotationAlgo, BE, R, A, B>(
    module: &Module<BE>,
    block_size: usize,
    extension_factor: usize,
    res_infos: &R,
    bits_infos: &A,
    bdd_infos: &B,
) -> usize
where
    R: GGSWInfos,
    A: GLWEInfos,
    B: BDDKeyInfos,
    Module<BE>: LWEFromGLWE<BE> + GLWEKeyswitch<BE> + CircuitBootstrappingExecute<BRA, BE> + GGSWPreparedFactory<BE>,
    BE: Backend<ZnxWord = i64>,
{
    let worker = prepare_bit_tmp_bytes::<BRA, BE>(
        module,
        block_size,
        extension_factor,
        res_infos,
        bits_infos,
        bdd_infos,
        module.ggsw_prepare_tmp_bytes(res_infos),
    );
    BE::scratch_aligned(module.ggsw_bytes_of_from_infos(res_infos))
        .checked_add(worker)
        .expect("FheUint worker scratch size overflows usize")
}

pub(crate) fn prepare_bit_tmp_bytes<BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    block_size: usize,
    extension_factor: usize,
    res_infos: &impl GGSWInfos,
    bits_infos: &impl GLWEInfos,
    bdd_infos: &impl BDDKeyInfos,
    transform: usize,
) -> usize
where
    Module<BE>: LWEFromGLWE<BE> + GLWEKeyswitch<BE> + CircuitBootstrappingExecute<BRA, BE>,
{
    let mut lwe_infos = bits_infos.lwe_layout();
    lwe_infos.n = bdd_infos.cbt_infos().brk_infos().n_lwe();
    let extraction = get_bit_lwe_tmp_bytes(
        module,
        &lwe_infos,
        bits_infos,
        bdd_infos.ks_glwe_infos().as_ref(),
        &bdd_infos.ks_lwe_infos(),
    );
    let plan = CircuitBootstrappingPlanLayout {
        output_layout: res_infos.ggsw_layout(),
        log_domain: Some(1),
        log_gap_in: Some(circuit_bootstrapping_log_gap_in(res_infos, 1, 1)),
        log_gap_out: None,
        extension_factor: 1,
        block_size,
    };
    let mut bootstrap = module.circuit_bootstrapping_execute_prepared_tmp_bytes(&plan, &bdd_infos.cbt_infos());
    if extension_factor != 1 {
        bootstrap = bootstrap.max(module.circuit_bootstrapping_execute_to_constant_tmp_bytes(
            block_size,
            extension_factor,
            res_infos,
            &bdd_infos.cbt_infos(),
        ));
    }
    let operation = extraction.max(bootstrap).max(transform);
    BE::scratch_aligned(module.lwe_bytes_of_from_infos(&lwe_infos))
        .checked_add(BE::scratch_aligned(operation))
        .expect("FheUint worker scratch size overflows usize")
}
#[allow(clippy::too_many_arguments)]
/// [`crate::api::FheUintPrepare::fhe_uint_prepare_custom_multi_thread`] as selected by
/// [`impl_fhe_uint_prepare_reference_full!`](crate::impl_fhe_uint_prepare_reference_full).
pub fn fhe_uint_prepare_custom_multi_thread_reference<BRA: BlindRotationAlgo, BE, K, T: UnsignedInteger>(
    module: &Module<BE>,
    threads: usize,
    res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
    bits: &FheUint<BE::OwnedBuf, T, BE::ZnxWord>,
    bit_start: usize,
    bit_count: usize,
    plan: Option<&CircuitBootstrappingPlan<BE::OwnedBuf>>,
    key: &K,
    scratch: &mut ScratchArena<'_, BE>,
) where
    K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos,
    Module<BE>: LWEFromGLWE<BE> + GLWEKeyswitch<BE> + CircuitBootstrappingExecute<BRA, BE> + GGSWPreparedFactory<BE>,
    BE: Backend<ZnxWord = i64>,
{
    let (cbt, ks_glwe, ks_lwe) = key.get_cbt_key();
    let mut lwe_infos = bits.lwe_layout();
    lwe_infos.n = cbt.brk_infos().n_lwe();

    let bit_end = bits.prepare_bit_end(bit_start, bit_count, lwe_infos.n);

    let workers = poulpy_hal::execution::worker_count::<BE::TaskExecutor>(threads, bit_count);
    let scratch_thread_size =
        fhe_uint_prepare_tmp_bytes_reference::<BRA, BE, _, _, _>(module, cbt.block_size(), 1, res, bits, key);
    let needed = workers
        .checked_mul(scratch_thread_size)
        .expect("FheUint parallel scratch size overflows usize");

    assert!(scratch.available() >= needed, "fhe_uint_prepare: insufficient scratch");

    let ggsw_infos = &res.ggsw_layout();
    if let Some(plan) = plan {
        plan.assert_fhe_uint_compatible(ggsw_infos, cbt);
    }
    let prepared = (bit_count != 0 && plan.is_none()).then(|| cbt.prepare_to_constant(module, 1, 1, ggsw_infos));
    for i in (0..bit_start).chain(bit_end..T::BITS as usize) {
        module.ggsw_prepared_zero(&mut res.bits[i]);
    }
    if bit_count == 0 {
        return;
    }
    let plan = plan.or(prepared.as_ref()).expect("nonempty preparation has a plan");

    let (worker_scratch, _) = scratch.borrow().split(workers, scratch_thread_size);
    poulpy_hal::execution::for_each_with_scratch::<BE::TaskExecutor, BE, _, _>(
        &mut res.bits[bit_start..bit_end],
        bit_start,
        worker_scratch,
        &|bit, res_bit, scratch| {
            let (mut tmp_ggsw, scratch_bit) = scratch.borrow().take_ggsw_scratch(ggsw_infos);
            let (mut tmp_lwe, mut scratch_bit) = scratch_bit.take_lwe_scratch(&lwe_infos);
            let ks_glwe_ref = ks_glwe.map(GGLWEPreparedToBackendRef::to_backend_ref);
            bits.get_bit_lwe(
                module,
                bit,
                &mut tmp_lwe,
                ks_glwe_ref.as_ref(),
                &GGLWEPreparedToBackendRef::to_backend_ref(ks_lwe),
                &mut scratch_bit,
            );
            plan.execute(module, &mut tmp_ggsw.to_backend_mut(), &tmp_lwe, cbt, &mut scratch_bit);
            module.ggsw_prepare(res_bit, &tmp_ggsw, &mut scratch_bit);
        },
    );
}

/// Reference bodies of the required [`FheUintPrepareImpl`](crate::oep::FheUintPrepareImpl) methods, which
/// [`impl_fhe_uint_prepare_reference_full!`](crate::impl_fhe_uint_prepare_reference_full) forwards to.
pub trait FheUintPrepareReference<BRA: BlindRotationAlgo, BE: Backend> {
    fn fhe_uint_prepare_tmp_bytes_reference<R, A, B>(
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

    #[allow(clippy::too_many_arguments)]
    fn fhe_uint_prepare_custom_multi_thread_reference<K, T: UnsignedInteger>(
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

impl<BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>> FheUintPrepareReference<BRA, BE> for Module<BE>
where
    Module<BE>: LWEFromGLWE<BE> + GLWEKeyswitch<BE> + CircuitBootstrappingExecute<BRA, BE> + GGSWPreparedFactory<BE>,
{
    fn fhe_uint_prepare_tmp_bytes_reference<R, A, B>(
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
        B: BDDKeyInfos,
    {
        fhe_uint_prepare_tmp_bytes_reference::<BRA, BE, R, A, B>(
            self,
            block_size,
            extension_factor,
            res_infos,
            bits_infos,
            bdd_infos,
        )
    }

    fn fhe_uint_prepare_custom_multi_thread_reference<K, T: UnsignedInteger>(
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
        K: BDDKeyHelper<BE::OwnedBuf, BRA, BE> + BDDKeyInfos,
    {
        fhe_uint_prepare_custom_multi_thread_reference::<BRA, BE, K, T>(
            self, threads, res, bits, bit_start, bit_count, plan, key, scratch,
        )
    }
}
