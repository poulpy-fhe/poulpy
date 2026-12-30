use super::staged_tmp_bytes;
use crate::{
    api::GLWECmux,
    circuits::mul::column_gaps,
    encoding::UnsignedInteger,
    layouts::{FheUint, FheUintPrepared, GetGGSWBit, MAX_WORD_BITS, pack_indexed, take_word_slots},
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::{
    api::VecZnxAddAssign,
    layouts::{Backend, Module, ScratchArena},
};
use std::mem::swap;

/// Wrapping multiplication of two prepared words under the same key.
/// The polynomial must hold two coefficients per bit. Both selectors must match
/// the result rank and radix and cover its precision. Supply all packing keys.
///
/// # Panics
/// Invalid layouts, missing keys or short scratch leave the destination unchanged.
pub trait FheUintMul<T: UnsignedInteger, BE: Backend<ZnxWord = i64>>
where
    Module<BE>: GLWEBytesOf<BE> + GLWECmux<BE> + GLWENormalize<BE> + GLWEPack<BE> + GLWETrace<BE>,
{
    /// Scratch for the column counters, output bits and packing.
    fn mul_tmp_bytes(
        &self,
        module: &Module<BE>,
        res: &impl GLWEInfos,
        a: &impl GGSWInfos,
        b: &impl GGSWInfos,
        key: &impl GetAutomorphismKey<BE>,
    ) -> usize {
        let width = T::BITS as usize;
        assert!(
            matches!(width, 8 | 16 | 32 | 64 | 128) && module.n() >= 2 * width,
            "multiplication needs two coefficients per bit"
        );
        staged_tmp_bytes::<T, BE>(module, 2 * width + 2, res, a, b, key, |atk| {
            module.glwe_trace_assign_tmp_bytes(res, atk)
        })
    }

    /// Writes the canonical low word without a noise estimate. Both inputs are unchanged.
    fn mul(
        &mut self,
        module: &Module<BE>,
        a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
        b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
        key: &impl GetAutomorphismKey<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    );
}

impl<T: UnsignedInteger, BE: Backend<ZnxWord = i64>> FheUintMul<T, BE> for FheUint<BE::OwnedBuf, T, i64>
where
    Module<BE>: GLWEBytesOf<BE>
        + GLWECmux<BE>
        + GLWENormalize<BE>
        + GLWEPack<BE>
        + GLWETrace<BE>
        + GLWERotate<BE>
        + GLWEAdd<BE>
        + GLWESub<BE>
        + GLWEZero<BE>
        + VecZnxAddAssign<BE>,
{
    fn mul(
        &mut self,
        module: &Module<BE>,
        a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
        b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
        key: &impl GetAutomorphismKey<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        let bytes = self.mul_tmp_bytes(module, self, a, b, key);
        assert!(scratch.available() >= bytes, "mul: insufficient scratch");
        let width = T::BITS as usize;
        let gaps = column_gaps(width, module.n());
        let (mut bits, work) = take_word_slots::<_, MAX_WORD_BITS>(scratch.borrow(), width, self);
        let (mut one, work) = work.take_glwe_scratch(self);
        let (mut count, work) = work.take_glwe_scratch(self);
        let (mut tmp, work) = work.take_glwe_scratch(self);
        let (mut selected, work) = work.take_glwe_scratch(self);
        let (mut carry, mut work) = take_word_slots::<_, MAX_WORD_BITS>(work, width - 2, self);
        Self::set_unit(module, &mut one, a);
        module.glwe_zero(&mut count);
        for (k, bit) in bits.iter_mut().enumerate() {
            let gap = gaps[k];
            // Coefficient j*gap encodes [count > j]. A partial product increments all thresholds at once.
            for i in 0..=k {
                module.glwe_rotate(gap as i64, &mut tmp, &count);
                module.glwe_add_assign(&mut tmp, &one);
                module.glwe_normalize_assign(&mut tmp, &mut work);
                module.glwe_cmux(&mut selected, &tmp, &count, &b.get_bit(k - i).to_backend_ref(), &mut work);
                module.glwe_cmux(&mut tmp, &selected, &count, &a.get_bit(i).to_backend_ref(), &mut work);
                swap(&mut count, &mut tmp);
            }
            // The alternating sum of the thresholds is the parity of the column.
            module.glwe_rotate(-(gap as i64), &mut tmp, &count);
            module.glwe_sub(bit, &count, &tmp);
            module.glwe_normalize_assign(bit, &mut work);
            let mut stride = 2;
            while stride < 2 * k {
                module.glwe_rotate(-((stride * gap) as i64), &mut tmp, bit);
                module.glwe_add_assign(bit, &tmp);
                module.glwe_normalize_assign(bit, &mut work);
                stride *= 2;
            }
            if k + 1 == width {
                break;
            }
            if k == 0 {
                module.glwe_zero(&mut count);
            } else if gaps[k + 1] == 2 * gap {
                module.glwe_rotate(-(gap as i64), &mut tmp, &count);
                let level = (module.n() / gaps[k + 1]).ilog2() as usize;
                module.glwe_trace_assign(&mut tmp, level..level + 1, false, true, key, &mut work);
                swap(&mut count, &mut tmp);
            } else {
                for (j, dst) in carry[..k].iter_mut().enumerate() {
                    module.glwe_rotate(-(((2 * j + 1) * gap) as i64), dst, &count);
                }
                pack_indexed(module, &mut count, carry[..k].iter_mut().enumerate(), 0, key, &mut work);
            }
        }
        Self::pack_bits(module, self, &mut bits, key, &mut work);
    }
}
