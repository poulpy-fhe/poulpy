use super::staged_tmp_bytes;
use crate::{
    api::{FheUintPrepare, GLWECmux},
    bootstrapping::BlindRotationAlgo,
    circuits::division::{MAX_REGISTERS, Step},
    encoding::UnsignedInteger,
    layouts::{
        BDDKeyPrepared, CircuitBootstrappingKeyInfos, FheUint, FheUintDivisionPlan, FheUintDivisionPlanLayout, FheUintPrepared,
        GetGGSWBit, pack_indexed, take_word_slots, validation::check_extraction_key,
    },
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::{
    api::VecZnxAddAssign,
    layouts::{Backend, Module, ScratchArena},
};
use std::mem::swap;

macro_rules! quotient {
    ($name:ident, $method:ident, $query:ident, $signed:literal, $doc:literal) => {
        #[doc = $doc]
        /// A zero divisor returns all ones, including for zero divided by zero.
        /// Both inputs must be encrypted under the key used for the plan.
        ///
        /// # Panics
        /// Layout or key mismatches and short scratch leave the destination unchanged.
        pub trait $name<T: UnsignedInteger, BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>>
        where
            Module<BE>: GLWEBytesOf<BE> + GLWECmux<BE> + GLWENormalize<BE> + GLWEPack<BE> + FheUintPrepare<BRA, BE>,
        {
            /// Scratch for the live circuit values, packing and intermediate bootstraps.
            fn $query(
                &self,
                module: &Module<BE>,
                res: &impl GLWEInfos,
                a: &impl GGSWInfos,
                b: &impl GGSWInfos,
                plan: FheUintDivisionPlanLayout<T, $signed>,
                key: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
            ) -> usize {
                assert!(
                    plan.packed == res.glwe_layout()
                        && plan.selector == a.ggsw_layout()
                        && plan.selector == b.ggsw_layout()
                        && plan.block_size == key.parts().0.block_size(),
                    "division plan layout mismatch"
                );
                check_extraction_key(res, key);
                let mut prepare = 0;
                let mut sizes = plan.batch_sizes;
                while sizes != 0 {
                    let count = sizes.trailing_zeros() as usize + 1;
                    prepare = prepare.max(module.fhe_uint_prepare_custom_multi_thread_tmp_bytes(
                        1,
                        count,
                        plan.block_size,
                        a,
                        res,
                        key,
                    ));
                    sizes &= sizes - 1;
                }
                staged_tmp_bytes::<T, BE>(module, plan.registers + 1, res, a, b, key, |_| prepare)
            }

            /// Writes a canonical quotient without a noise estimate. Only the result and plan workspace change.
            fn $method(
                &mut self,
                module: &Module<BE>,
                a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                plan: &mut FheUintDivisionPlan<T, BE, $signed>,
                key: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
                scratch: &mut ScratchArena<'_, BE>,
            );
        }

        impl<T: UnsignedInteger, BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>> $name<T, BRA, BE>
            for FheUint<BE::OwnedBuf, T, i64>
        where
            Module<BE>: GLWEBytesOf<BE>
                + GLWECmux<BE>
                + GLWENormalize<BE>
                + GLWEPack<BE>
                + FheUintPrepare<BRA, BE>
                + GLWESub<BE>
                + GLWEZero<BE>
                + VecZnxAddAssign<BE>,
        {
            fn $method(
                &mut self,
                module: &Module<BE>,
                a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                plan: &mut FheUintDivisionPlan<T, BE, $signed>,
                key: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
                scratch: &mut ScratchArena<'_, BE>,
            ) {
                let bytes = self.$query(module, self, a, b, plan.layout(), key);
                assert!(
                    scratch.available() >= bytes,
                    concat!(stringify!($method), ": insufficient scratch")
                );
                execute(module, self, a, b, plan, key, scratch);
            }
        }
    };
}

quotient!(
    FheUintDiv,
    div,
    div_tmp_bytes,
    true,
    "Signed division truncating toward zero. MIN divided by -1 wraps to MIN."
);
quotient!(FheUintDivu, divu, divu_tmp_bytes, false, "Unsigned division rounding down.");

fn execute<T: UnsignedInteger, BRA: BlindRotationAlgo, BE: Backend<ZnxWord = i64>, const SIGNED: bool>(
    module: &Module<BE>,
    res: &mut FheUint<BE::OwnedBuf, T, i64>,
    a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
    b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
    plan: &mut FheUintDivisionPlan<T, BE, SIGNED>,
    key: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    Module<BE>: GLWECmux<BE>
        + GLWENormalize<BE>
        + GLWEPack<BE>
        + FheUintPrepare<BRA, BE>
        + GLWESub<BE>
        + GLWEZero<BE>
        + VecZnxAddAssign<BE>,
{
    plan.words[0].check_preparation(module, &plan.packed, 0, T::BITS as usize, Some(&plan.bootstrap), key);
    let (mut slots, work) = take_word_slots::<_, MAX_REGISTERS>(scratch.borrow(), plan.circuit.registers, res);
    let (mut tmp, mut work) = work.take_glwe_scratch(res);
    module.glwe_zero(&mut slots[0]);
    FheUint::<BE::OwnedBuf, T, i64>::set_unit(module, &mut slots[1], a);
    let log_gap = module.log_n() - T::LOG_BITS as usize;
    let pack = |out: &mut FheUint<BE::OwnedBuf, T, i64>, slots: &mut [_], bits: &[usize], s: &mut ScratchArena<'_, BE>| {
        let inputs = slots
            .iter_mut()
            .enumerate()
            .filter_map(|(slot, ct)| bits.iter().position(|&i| i == slot).map(|i| (T::bit_index(i) << log_gap, ct)));
        pack_indexed(module, out, inputs, log_gap, key, s);
    };
    for step in &plan.circuit.steps {
        match *step {
            Step::Mux { dst, word, bit, yes, no } => {
                let selector = match word {
                    0 => a,
                    1 => b,
                    i => &plan.words[i - 2],
                };
                module.glwe_cmux(
                    &mut tmp,
                    &slots[yes],
                    &slots[no],
                    &selector.get_bit(bit).to_backend_ref(),
                    &mut work,
                );
                swap(&mut slots[dst], &mut tmp);
            }
            Step::Sub { dst, x, y } => {
                module.glwe_sub(&mut tmp, &slots[x], &slots[y]);
                module.glwe_normalize_assign(&mut tmp, &mut work);
                swap(&mut slots[dst], &mut tmp);
            }
            Step::Prepare { word, ref bits } => {
                pack(&mut plan.packed, &mut slots, bits, &mut work);
                module.fhe_uint_prepare_custom_multi_thread(
                    1,
                    &mut plan.words[word - 2],
                    &plan.packed,
                    0,
                    bits.len(),
                    Some(&plan.bootstrap),
                    key,
                    &mut work,
                );
            }
        }
    }
    pack(res, &mut slots, &plan.circuit.output, &mut work);
}
