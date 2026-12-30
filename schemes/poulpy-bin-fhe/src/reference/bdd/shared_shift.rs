use std::{array, mem};

use super::bdd_circuit_execute::BddTrivialOne;
use crate::{
    api::GLWECmux,
    circuits::ShiftKind,
    encoding::UnsignedInteger,
    layouts::{
        FheUint, FheUintPrepared, GetGGSWBit, MAX_WORD_BITS, take_word_slots, validation::assert_packed_word_degree,
        word_pack_tmp_bytes,
    },
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::{
    api::ModuleLogN,
    execution::{for_each_with_scratch, worker_count, worker_scratch_bytes},
    layouts::*,
};

pub(super) struct ShiftScratch {
    pub(super) total_bytes: usize,
    workers: usize,
    worker_bytes: usize,
}

impl ShiftScratch {
    pub(super) fn new<BE, T>(
        module: &Module<BE>,
        threads: usize,
        res: &impl GLWEInfos,
        a: &impl GGSWInfos,
        b: &impl GGSWInfos,
        key: &impl GetAutomorphismKey<BE>,
    ) -> Self
    where
        BE: Backend<ZnxWord = i64>,
        T: UnsignedInteger,
        Module<BE>: GLWEBytesOf<BE> + GLWECmux<BE> + GLWECopy<BE> + GLWEPack<BE>,
    {
        let width = T::BITS as usize;
        assert_packed_word_degree::<T>(module.n(), res.n(), [a.n(), b.n()]);

        let workers = worker_count::<BE::TaskExecutor>(threads, width);
        let worker_bytes = worker_scratch_bytes::<BE>(
            module
                .glwe_cmux_tmp_bytes(res, res, a)
                .max(module.glwe_cmux_tmp_bytes(res, res, b))
                .max(module.glwe_copy_tmp_bytes(res, res)),
        );
        let pack_bytes = word_pack_tmp_bytes(module, res, key, |_| 0);
        let retained = BE::scratch_aligned(module.glwe_bytes_of_from_infos(res))
            .checked_mul(2 * width + 1)
            .expect("BDD shift scratch size overflow");
        let concurrent_bytes = workers.checked_mul(worker_bytes).expect("BDD shift scratch size overflow");
        let total_bytes = retained
            .checked_add(concurrent_bytes.max(pack_bytes))
            .expect("BDD shift scratch size overflow");
        Self {
            total_bytes,
            workers,
            worker_bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute<BE, T>(
        self,
        module: &Module<BE>,
        out: &mut FheUint<BE::OwnedBuf, T, i64>,
        a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
        b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
        kind: ShiftKind,
        key: &impl GetAutomorphismKey<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend<ZnxWord = i64>,
        T: UnsignedInteger,
        Module<BE>: GLWEBytesOf<BE> + GLWECmux<BE> + GLWECopy<BE> + GLWEZero<BE> + GLWEPack<BE> + ModuleLogN + BddTrivialOne<BE>,
    {
        assert!(
            scratch.available() >= self.total_bytes,
            "bdd_circuit_execute_2w_to_1w: insufficient scratch"
        );
        let width = T::BITS as usize;
        let (mut current, work) = take_word_slots::<_, MAX_WORD_BITS>(scratch.borrow(), width, out);
        let (mut next, work) = take_word_slots::<_, MAX_WORD_BITS>(work, width, out);
        let (mut zero, mut work) = work.take_glwe_scratch(out);
        module.glwe_zero(&mut zero);
        // The next stage can reuse the slot after the input bits have been decoded.
        module.set_bdd_trivial_one(&mut next[0], &module.prepare_bdd_trivial_one(out));
        {
            let zero = &zero.to_backend_ref();
            let one = &next[0].to_backend_ref();
            let (worker_scratch, _) = work.borrow().split(self.workers, self.worker_bytes);
            for_each_with_scratch::<BE::TaskExecutor, BE, _, _>(&mut current, 0, worker_scratch, &|i, dst, scratch| {
                module.glwe_cmux(dst, &one, &zero, &a.get_bit(i).to_backend_ref(), scratch);
            });
        }

        let sign_bit = width - 1;
        let stages = T::LOG_BITS as usize;
        // Only the original u32 shifts apply amount selectors high to low.
        let high_first = width == 32 && !matches!(kind, ShiftKind::RotateLeft | ShiftKind::RotateRight);
        for stage in 0..stages {
            let bit = if high_first { stages - 1 - stage } else { stage };
            let distance = 1 << bit;
            let selector = b.get_bit(bit).to_backend_ref();
            {
                let zero = &zero.to_backend_ref();
                let current_bits = array::from_fn::<_, { u128::BITS as usize }, _>(|i| {
                    current.get(i).map(GLWEToBackendRef::<BE>::to_backend_ref)
                });
                let bit_at = |i: usize| current_bits[i].as_ref().unwrap();
                let (worker_scratch, _) = work.borrow().split(self.workers, self.worker_bytes);
                for_each_with_scratch::<BE::TaskExecutor, BE, _, _>(&mut next, 0, worker_scratch, &|i, dst, scratch| {
                    let unshifted = bit_at(i);
                    let shifted = match kind {
                        ShiftKind::RotateLeft => bit_at(i.wrapping_sub(distance) & sign_bit),
                        ShiftKind::RotateRight => bit_at((i + distance) & sign_bit),
                        ShiftKind::LogicalLeft => i.checked_sub(distance).map_or(zero, bit_at),
                        ShiftKind::LogicalRight => current_bits.get(i + distance).and_then(Option::as_ref).unwrap_or(zero),
                        ShiftKind::ArithmeticRight if i == sign_bit => {
                            module.glwe_copy(dst, &unshifted, scratch);
                            return;
                        }
                        ShiftKind::ArithmeticRight => bit_at((i + distance).min(sign_bit)),
                    };
                    module.glwe_cmux(dst, &shifted, &unshifted, &selector, scratch);
                });
            }
            mem::swap(&mut current, &mut next);
        }
        FheUint::<BE::OwnedBuf, T, i64>::pack_bits(module, out, &mut current, key, &mut work);
    }
}
