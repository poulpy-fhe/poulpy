use crate::{
    api::{BDDCircuitExecute, GLWECmux},
    circuits::{BitSize, GetBitCircuitInfo, Node},
    encoding::UnsignedInteger,
    layouts::{FheUint, GetGGSWBit, max_selector_tmp_bytes},
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::{api::*, layouts::*};
#[allow(clippy::too_many_arguments)]
/// [`crate::api::BDDCircuitExecute::bdd_circuit_execute_tmp_bytes`] as selected by
/// [`impl_bdd_circuit_execute_reference_full!`](crate::impl_bdd_circuit_execute_reference_full).
pub fn bdd_circuit_execute_tmp_bytes_reference<BE: Backend<ZnxWord = i64>, R, G>(
    module: &Module<BE>,
    state_size: usize,
    res_infos: &R,
    ggsw_infos: &G,
) -> usize
where
    R: GLWEInfos,
    G: GGSWInfos,
    Module<BE>: GLWEBytesOf<BE>
        + GLWECmux<BE>
        + GLWECopy<BE>
        + GLWEZero<BE>
        + VecZnxAddScalarAssign<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + Sync,
{
    let slot = BE::scratch_aligned(module.glwe_bytes_of_from_infos(res_infos));
    let operation = module
        .glwe_cmux_tmp_bytes(res_infos, res_infos, ggsw_infos)
        .max(module.glwe_copy_tmp_bytes(res_infos, res_infos));
    let bytes = slot
        .checked_mul(state_size)
        .and_then(|bytes| bytes.checked_mul(2))
        .and_then(|bytes| bytes.checked_add(operation))
        .and_then(|bytes| bytes.checked_next_multiple_of(BE::SCRATCH_ALIGN));
    bytes.expect("BDD scratch size overflow")
}
#[allow(clippy::too_many_arguments)]
/// [`crate::api::BDDCircuitExecute::bdd_circuit_execute_multi_thread`] as selected by
/// [`impl_bdd_circuit_execute_reference_full!`](crate::impl_bdd_circuit_execute_reference_full).
pub fn bdd_circuit_execute_multi_thread_reference<BE: Backend<ZnxWord = i64>, C, G, O>(
    module: &Module<BE>,
    threads: usize,
    out: &mut [O],
    inputs: &G,
    circuit: &C,
    scratch: &mut ScratchArena<'_, BE>,
) where
    G: GetGGSWBit<BE> + BitSize,
    C: GetBitCircuitInfo,
    O: GLWEToBackendMut<BE> + GLWEInfos + Send,
    Module<BE>: GLWEBytesOf<BE>
        + GLWECmux<BE>
        + GLWECopy<BE>
        + GLWEZero<BE>
        + VecZnxAddScalarAssign<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + Sync,
{
    let input_size = circuit.input_size();
    assert!(inputs.bit_size() >= input_size);
    assert!(out.len() >= circuit.output_size());
    let output_size = circuit.output_size();
    let scratch_thread_size = (output_size > 0).then(|| {
        let layout = out[0].glwe_layout();
        assert!(
            out[1..output_size]
                .iter()
                .all(|ct| ct.glwe_layout() == layout && ct.max_size() == out[0].max_size()),
            "bdd_circuit_execute: output layouts differ"
        );
        let state_size = circuit.max_state_size();
        let layouts = (0..input_size).map(|i| inputs.get_bit(i).ggsw_layout());
        max_selector_tmp_bytes(layouts, |layout| {
            bdd_circuit_execute_tmp_bytes_reference(module, state_size, &out[0], layout)
        })
    });
    if let Some(scratch_thread_size) = scratch_thread_size {
        assert!(
            scratch.available() >= bdd_parallel_tmp_bytes::<BE>(threads, output_size, scratch_thread_size),
            "bdd_circuit_execute: insufficient scratch"
        );
    }
    for out_i in out.iter_mut().skip(output_size) {
        module.glwe_zero(out_i);
    }
    let Some(scratch_thread_size) = scratch_thread_size else {
        return;
    };

    let one = module.prepare_bdd_trivial_one(&out[0]);
    let workers = poulpy_hal::execution::worker_count::<BE::TaskExecutor>(threads, output_size);
    let (worker_scratch, _) = scratch.borrow().split(workers, scratch_thread_size);
    poulpy_hal::execution::for_each_with_scratch::<BE::TaskExecutor, BE, _, _>(
        &mut out[..output_size],
        0,
        worker_scratch,
        &|bit_idx, out_i, scratch| {
            let (nodes, state_size) = circuit.get_circuit(bit_idx);
            if state_size == 0 {
                module.glwe_zero(out_i);
            } else {
                eval_level(module, out_i, inputs, nodes, state_size, &one, scratch);
            }
        },
    );
}

pub(super) fn assert_packed_word_degree<T: UnsignedInteger>(
    module_degree: usize,
    output_degree: Degree,
    inputs: impl IntoIterator<Item = Degree>,
) {
    assert!(
        output_degree.as_usize() == module_degree
            && module_degree.is_multiple_of(T::BITS as usize)
            && inputs.into_iter().all(|degree| degree == output_degree),
        "invalid packed word degree"
    );
}

pub(super) fn word_tmp_bytes<BE: Backend<ZnxWord = i64>, T: UnsignedInteger>(
    module: &Module<BE>,
    threads: usize,
    res_infos: &impl GLWEInfos,
    layouts: &[GGSWLayout],
    circuit: &impl GetBitCircuitInfo,
    key: &impl GetAutomorphismKey<BE>,
) -> usize
where
    Module<BE>: BDDCircuitExecute<BE> + GLWEPack<BE>,
{
    assert_packed_word_degree::<T>(module.n(), res_infos.n(), layouts.iter().map(|layout| layout.n));
    let retained = BE::scratch_aligned(module.glwe_bytes_of_from_infos(res_infos))
        .checked_mul(T::BITS as usize)
        .expect("BDD scratch size overflow");
    let worker_bytes = max_selector_tmp_bytes(layouts.iter().copied(), |layout| {
        module.bdd_circuit_execute_circuit_tmp_bytes(res_infos, layout, circuit)
    });
    let bdd_bytes = bdd_parallel_tmp_bytes::<BE>(threads, circuit.output_size(), worker_bytes);
    let atk = key.get_automorphism_key(-1, res_infos.k()).unwrap_or_else(|e| panic!("{e}"));
    let pack_bytes = module.glwe_pack_tmp_bytes(res_infos, res_infos, &atk);
    retained
        .checked_add(bdd_bytes.max(pack_bytes))
        .expect("BDD scratch size overflow")
}

pub(super) fn execute_word<BE: Backend<ZnxWord = i64>, T: UnsignedInteger>(
    module: &Module<BE>,
    threads: usize,
    out: &mut FheUint<BE::OwnedBuf, T, i64>,
    inputs: &(impl GetGGSWBit<BE> + BitSize),
    circuit: &impl GetBitCircuitInfo,
    key: &impl GetAutomorphismKey<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    Module<BE>: BDDCircuitExecute<BE> + GLWEPack<BE> + GLWECopy<BE>,
{
    let (mut bits, mut scratch) = scratch.borrow().take_glwe_slice_scratch(T::BITS as usize, out);
    module.bdd_circuit_execute_multi_thread(threads, &mut bits, inputs, circuit, &mut scratch);
    out.pack(module, bits, key, &mut scratch);
}

fn bdd_parallel_tmp_bytes<BE: Backend>(threads: usize, output_size: usize, worker_bytes: usize) -> usize {
    let workers = poulpy_hal::execution::worker_count::<BE::TaskExecutor>(threads, output_size);
    workers
        .checked_mul(poulpy_hal::execution::worker_scratch_bytes::<BE>(worker_bytes))
        .expect("BDD scratch size overflow")
}

pub(super) trait BddTrivialOne<BE: Backend> {
    type Prepared: Sync;

    fn prepare_bdd_trivial_one<R: GLWEInfos>(&self, infos: &R) -> Self::Prepared;

    fn set_bdd_trivial_one<R>(&self, res: &mut R, prepared: &Self::Prepared)
    where
        R: GLWEToBackendMut<BE> + GLWEInfos;
}

impl<BE: Backend<ZnxWord = i64>> BddTrivialOne<BE> for Module<BE>
where
    Self: GLWEZero<BE> + VecZnxAddScalarAssign<BE> + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>,
{
    type Prepared = ScalarZnx<BE::OwnedBuf, i64>;

    fn prepare_bdd_trivial_one<R: GLWEInfos>(&self, infos: &R) -> Self::Prepared {
        #[cfg(not(feature = "capture"))]
        {
            trivial_one_scalar::<BE, _>(infos)
        }
        #[cfg(feature = "capture")]
        {
            let mut one = trivial_one_scalar::<BE, _>(infos);
            BE::declare_encoded(
                self,
                EncodedRole::Constant,
                infos.base2k().as_usize(),
                &mut ScalarZnxAsVecZnxBackendMut::<BE>::as_vec_znx_backend_mut(&mut one),
                0,
            );
            one
        }
    }

    fn set_bdd_trivial_one<R>(&self, res: &mut R, prepared: &Self::Prepared)
    where
        R: GLWEToBackendMut<BE> + GLWEInfos,
    {
        glwe_set_trivial_one_with_scalar(self, res, prepared);
    }
}

fn eval_level<M, G, R, BE>(
    module: &M,
    res: &mut R,
    inputs: &G,
    nodes: &[Node],
    state_size: usize,
    one: &M::Prepared,
    scratch: &mut ScratchArena<'_, BE>,
) where
    M: GLWECmux<BE> + GLWECopy<BE> + GLWEZero<BE> + BddTrivialOne<BE>,
    BE: Backend<ZnxWord = i64>,
    G: GetGGSWBit<BE> + BitSize,
    R: GLWEToBackendMut<BE> + GLWEInfos,
{
    assert!(nodes.len().is_multiple_of(state_size));

    let (mut level, mut scratch_1) = scratch.borrow().take_glwe_slice_scratch(2 * state_size, res);

    level.iter_mut().for_each(|ct| module.glwe_zero(ct));
    module.set_bdd_trivial_one(&mut level[1], one);

    let (mut prev_level, mut next_level) = level.split_at_mut(state_size);

    let (all_but_last, last) = nodes.split_at(nodes.len() - state_size);

    for nodes_lvl in all_but_last.chunks_exact(state_size) {
        for (j, node) in nodes_lvl.iter().enumerate() {
            match node {
                Node::Cmux(in_idx, hi_idx, lo_idx) => {
                    module.glwe_cmux(
                        &mut next_level[j],
                        &prev_level[*hi_idx],
                        &prev_level[*lo_idx],
                        &inputs.get_bit(*in_idx).to_backend_ref(),
                        &mut scratch_1.borrow(),
                    );
                }
                Node::Copy => module.glwe_copy(&mut next_level[j], &prev_level[j], &mut scratch_1.borrow()),
                Node::None => {}
            }
        }

        (prev_level, next_level) = (next_level, prev_level);
    }

    // Last chunck of max_inter_state Nodes is always structured as
    // [CMUX, NONE, NONE, ..., NONE]
    match &last[0] {
        Node::Cmux(in_idx, hi_idx, lo_idx) => {
            module.glwe_cmux(
                res,
                &prev_level[*hi_idx],
                &prev_level[*lo_idx],
                &inputs.get_bit(*in_idx).to_backend_ref(),
                &mut scratch_1.borrow(),
            );
        }
        _ => {
            panic!("invalid last node, should be CMUX")
        }
    }
}

fn trivial_one_scalar<BE, R>(infos: &R) -> ScalarZnx<BE::OwnedBuf, i64>
where
    BE: Backend<ZnxWord = i64>,
    R: GLWEInfos,
{
    let base2k = infos.base2k().as_usize();
    let value = if base2k == 1 { -1 } else { 1i64 << (base2k - 2) };
    let mut bytes = vec![0u8; infos.n().as_usize() * size_of::<i64>()];
    bytes[..size_of::<i64>()].copy_from_slice(&value.to_ne_bytes());
    ScalarZnx::from_data(BE::from_host_bytes(&bytes), infos.n().as_usize(), 1)
}

fn glwe_set_trivial_one_with_scalar<BE, R, M>(module: &M, res: &mut R, one: &ScalarZnx<BE::OwnedBuf, i64>)
where
    BE: Backend<ZnxWord = i64>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    M: GLWEZero<BE> + VecZnxAddScalarAssign<BE>,
{
    module.glwe_zero(res);
    let limbs = 2usize.div_ceil(res.base2k().as_usize());
    assert!(limbs <= res.size());
    let scalar = <ScalarZnx<BE::OwnedBuf, i64> as ScalarZnxToBackendRef<BE>>::to_backend_ref(one);
    let mut res = res.to_backend_mut();
    for limb in 0..limbs {
        module.vec_znx_add_scalar_assign(res.data_mut(), 0, limb, &scalar, 0);
    }
}

/// Reference bodies of the required [`BDDCircuitExecuteImpl`](crate::oep::BDDCircuitExecuteImpl) methods, which
/// [`impl_bdd_circuit_execute_reference_full!`](crate::impl_bdd_circuit_execute_reference_full) forwards to.
pub trait BDDCircuitExecuteReference<BE: Backend> {
    fn bdd_circuit_execute_tmp_bytes_reference<R, G>(&self, state_size: usize, res_infos: &R, ggsw_infos: &G) -> usize
    where
        R: GLWEInfos,
        G: GGSWInfos;

    fn bdd_circuit_execute_multi_thread_reference<C, G, O>(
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

impl<BE: Backend<ZnxWord = i64>> BDDCircuitExecuteReference<BE> for Module<BE>
where
    Module<BE>: GLWEBytesOf<BE>
        + GLWECmux<BE>
        + GLWECopy<BE>
        + GLWEZero<BE>
        + VecZnxAddScalarAssign<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + Sync,
{
    fn bdd_circuit_execute_tmp_bytes_reference<R, G>(&self, state_size: usize, res_infos: &R, ggsw_infos: &G) -> usize
    where
        R: GLWEInfos,
        G: GGSWInfos,
    {
        bdd_circuit_execute_tmp_bytes_reference(self, state_size, res_infos, ggsw_infos)
    }

    fn bdd_circuit_execute_multi_thread_reference<C, G, O>(
        &self,
        threads: usize,
        out: &mut [O],
        inputs: &G,
        circuit: &C,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        G: GetGGSWBit<BE> + BitSize,
        C: GetBitCircuitInfo,
        O: GLWEToBackendMut<BE> + GLWEInfos + Send,
    {
        bdd_circuit_execute_multi_thread_reference(self, threads, out, inputs, circuit, scratch)
    }
}
