//! Coefficient-domain kernels, one thread per coefficient (one per limb for
//! the sum over the coefficients of a limb, one per coefficient and its
//! reflection for the normalization of a conjugate-invariant inverse
//! transform, and as `sample` states for the samplers). They serve both
//! `i64` limbs and `i128` big values: every buffer is addressed in 64-bit
//! words, a big value being its low word followed by its high word.

mod gadget;
mod lincomb;
mod normalize;
mod permute;
mod products;
pub(crate) mod sample;

pub(crate) use gadget::gadget_decompose;
pub(crate) use lincomb::{Term, gaps, lincomb, lincomb_decimating, sum_columns};
#[cfg(any(feature = "enable-ckks", feature = "enable-gbfv"))]
pub(crate) use normalize::center;
#[cfg(feature = "enable-bin-fhe")]
pub(crate) use normalize::normalize_grid;
pub(crate) use normalize::{
    Addend, CarryColumns, First, KERNEL_RADIX, Store, TENSOR_COLUMNS, Taken, check_normalize, normalize, normalize_columns,
    normalize_columns_as, normalize_columns_taking, normalize_residues, normalize_residues_columns, normalize_taking,
    normalize_tensor,
};
#[cfg_attr(not(feature = "enable-core"), allow(unused_imports))]
pub(crate) use normalize::{ConstTerm, normalize_products};
#[cfg(feature = "enable-core")]
pub(crate) use normalize::{Grid, normalize_residues_grid};
#[cfg(feature = "enable-ckks")]
pub(crate) use normalize::{add_word, shift_right};
#[cfg(feature = "enable-core")]
pub(crate) use permute::unroll;
pub(crate) use permute::{Map, ci_embed, ci_trace, lift_limbs, move_from_temp, permute};
#[cfg_attr(not(feature = "enable-core"), allow(unused_imports))]
pub(crate) use products::CONST_TERMS;
pub(crate) use products::{col_weighted_sum, convolution_by_const, inner_sum, scalar_product};

use crate::runtime::Binding;

/// The columns of a coefficient-domain vector as a kernel addresses them together: column `col` is `first` moved
/// `col * step` words.
pub(crate) struct Columns {
    pub(crate) first: Column,
    pub(crate) count: usize,
    pub(crate) step: u32,
}

/// What a launch addresses: one column, or several. Column `col` is `first` moved `col * step` words.
#[derive(Clone, Copy)]
pub(crate) struct Span<'a> {
    pub(crate) first: &'a Column,
    pub(crate) count: usize,
    pub(crate) step: u32,
}

impl<'a> From<&'a Column> for Span<'a> {
    fn from(first: &'a Column) -> Self {
        Self {
            first,
            count: 1,
            step: 0,
        }
    }
}

impl<'a> From<&'a Columns> for Span<'a> {
    fn from(columns: &'a Columns) -> Self {
        Self {
            first: &columns.first,
            count: columns.count,
            step: columns.step,
        }
    }
}

/// One column of a coefficient-domain vector as a kernel addresses it:
/// coefficient `i` of limb `j` starts at 64-bit word `base + j * stride + i * words`
/// of `binding`.
pub(crate) struct Column {
    pub(crate) binding: Binding,
    pub(crate) base: u32,
    pub(crate) stride: u32,
    /// 64-bit words per coefficient: 1 for `i64`, 2 for `i128`.
    pub(crate) words: u32,
    /// Visible coefficients per limb.
    pub(crate) n: usize,
    /// Visible limbs.
    pub(crate) size: usize,
}
