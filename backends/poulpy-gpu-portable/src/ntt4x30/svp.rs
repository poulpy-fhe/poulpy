//! Product of a DFT-domain vector by a prepared scalar polynomial: one modular
//! product per residue, one thread per residue.
//!
//! A prepared scalar polynomial is the transform of the polynomial, one block
//! of four planes of canonical residues per column: the layout of one limb of
//! a DFT-domain vector.

use cubecl::prelude::*;

use super::{
    DftColumn,
    cnv::pair_of,
    primes::{Consts, mul_mod_canonical, sel4},
};
use crate::runtime::{GpuRuntime, Label, Word, launch_words};

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn scale_kernel<W: Word>(
    res: &mut [u32],
    ppol: &[u32],
    b: &[u32],
    // log2 of the words of a limb, `4n`.
    log_block: u32,
    limbs: u32,
    cols: u32,
    res_base: u32,
    res_stride: u32,
    ppol_base: u32,
    // Words between the polynomials of two columns.
    ppol_step: u32,
    b_base: u32,
    b_stride: u32,
    b_size: u32,
    // With `pairs`, the columns of `ppol` and `b` whose pairs the product goes through.
    from: u32,
    #[comptime] c: Consts,
    #[comptime] pairs: bool,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < ((limbs * cols) << log_block) {
        let block = pos >> log_block;
        let word = pos - (block << log_block);
        // The columns of a limb follow each other.
        let mut limb = block;
        let mut at = word;
        let mut b_word = word;
        let mut ppol_word = word;
        if cols != 1u32 {
            limb = block / cols;
            let col = block - limb * cols;
            at = word + (col << log_block);
            if comptime!(pairs) {
                // A pair `i <= j` is the pair `i < j + 1` of one more column.
                let (i, next) = pair_of(col, from + 1u32);
                b_word = word + (i << log_block);
                ppol_word = word + (next - 1u32) * ppol_step;
            } else {
                b_word = at;
                ppol_word = word + col * ppol_step;
            }
        }
        let plane = word >> (log_block - 2u32);
        let mut x = 0u32;
        if limb < b_size {
            x = mul_mod_canonical::<W>(
                b[(b_base + limb * b_stride + b_word) as usize],
                ppol[(ppol_base + ppol_word) as usize],
                sel4(plane, c.q),
                sel4(plane, c.mu60),
            );
        }
        res[(res_base + limb * res_stride + at) as usize] = x;
    }
}

/// `res[j] = ppol * b[j]` for every limb of every column of `res`; limbs past `b`'s are zero.
/// `ppol` is the one-limb polynomial of the first column, those of the next ones `ppol_step` blocks apart. `res` may be
/// `b` itself.
pub(crate) fn scale<RT: GpuRuntime>(res: &DftColumn, ppol: &DftColumn, ppol_step: usize, b: &DftColumn) {
    assert!(
        b.cols == res.cols,
        "scalar product between operands of different column counts"
    );
    launch_scale::<RT>(res, ppol, ppol_step, b, false);
}

/// `res[c] = ppol[j] * b[i]` for the pairs `i <= j` of the columns of `b`, in row order; limbs past `b`'s are zero.
/// `ppol` is the one-limb polynomial of the first column, the next ones follow it.
pub(crate) fn scale_pairs<RT: GpuRuntime>(res: &DftColumn, ppol: &DftColumn, b: &DftColumn) {
    assert!(
        res.cols == b.cols * (b.cols + 1) / 2,
        "scalar product between operands of different column counts"
    );
    launch_scale::<RT>(res, ppol, 1, b, true);
}

fn launch_scale<RT: GpuRuntime>(res: &DftColumn, ppol: &DftColumn, ppol_step: usize, b: &DftColumn, pairs: bool) {
    assert!(
        ppol.n == res.n && b.n == res.n,
        "scalar product between operands of different degrees"
    );
    assert!(ppol.size == 1, "a prepared scalar polynomial has one limb");
    if res.size == 0 || res.cols == 0 {
        return;
    }
    let units = 4 * res.n * res.size * res.cols;
    launch_words!(
        RT, W, Label::SvpScale, units * 4 + 4 * res.n * res.size.min(b.size) * res.cols * 8, scale_kernel::<W>, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => u32,
            ppol.binding => u32,
            b.binding => u32,
        ];
        [
            res.n.ilog2() + 2,
            res.size as u32,
            res.cols as u32,
            res.base,
            res.stride,
            ppol.base,
            (4 * res.n * ppol_step) as u32,
            b.base,
            b.stride,
            b.size as u32,
            b.cols as u32,
        ];
        [Consts::get(), pairs]
    );
}
