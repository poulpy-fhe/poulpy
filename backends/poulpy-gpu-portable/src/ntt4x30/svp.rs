//! Product of a DFT-domain vector by a prepared scalar polynomial: one modular
//! product per residue, one thread per residue.
//!
//! A prepared scalar polynomial is the transform of the polynomial, one block
//! of four planes of canonical residues per column: the layout of one limb of
//! a DFT-domain vector.

use cubecl::prelude::*;

use super::{
    DftColumn,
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
    #[comptime] c: Consts,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < ((limbs * cols) << log_block) {
        let block = pos >> log_block;
        let word = pos - (block << log_block);
        // The columns of a limb follow each other.
        let mut limb = block;
        let mut at = word;
        let mut ppol_word = word;
        if cols != 1u32 {
            limb = block / cols;
            let col = block - limb * cols;
            at = word + (col << log_block);
            ppol_word = word + col * ppol_step;
        }
        let plane = word >> (log_block - 2u32);
        let mut x = 0u32;
        if limb < b_size {
            x = mul_mod_canonical::<W>(
                b[(b_base + limb * b_stride + at) as usize],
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
        ];
        [Consts::get()]
    );
}
