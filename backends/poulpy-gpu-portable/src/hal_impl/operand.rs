//! Layouts as kernel operands.

use poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30;
use poulpy_hal::layouts::{
    Backend, CnvPVecL, CnvPVecR, CrtWord, Data, DataView, MatZnx, Module, Ring, RoundingCarry, RoundingWitness, ScalarZnx,
    SvpPPol, VecZnx, VecZnxBig, VecZnxDft, VecZnxShape, VmpPMat, check_embedded_operand,
};

use crate::{
    NTT4x30Gpu,
    module::handle,
    ntt4x30::{DftColumn, Pmat},
    runtime::{Binding, GpuBuf, GpuMut, GpuRef, GpuRuntime},
    znx::{CarryColumns, Column, Columns, Map, Taken, gaps, move_from_temp, permute},
};

type Word = CrtWord<Primes30, u32>;

/// Panics unless the view of `binding` holds its first `elems` elements of `T`,
/// each at an index in the kernels' 32-bit range: the kernels launch
/// unchecked, so a layout wider than its storage must stop here.
fn assert_holds<T>(binding: &Binding, elems: usize) {
    let end = (binding.base::<T>() as usize)
        .checked_add(elems)
        .expect("operand size overflows usize");
    assert!(
        end.checked_mul(size_of::<T>())
            .is_some_and(|bytes| bytes <= binding.offset + binding.len),
        "device storage shorter than its layout"
    );
    assert!(u32::try_from(end).is_ok(), "device column ends beyond the 32-bit word range");
}

/// The product of layout dimensions, in elements.
fn elems(dims: &[usize]) -> usize {
    dims.iter()
        .try_fold(1usize, |product, &dim| product.checked_mul(dim))
        .expect("operand size overflows usize")
}

/// The start and stride of a nonempty column in 64-bit words. A single limb never uses the step
/// to the next one, which can exceed even the host address range.
pub(crate) fn column_layout(
    offset: usize,
    len: usize,
    shape: VecZnxShape,
    col: usize,
    words: usize,
) -> Result<(u32, u32), &'static str> {
    let overflow = "operand size overflows usize";
    let origin = Binding::base_at::<u64>(offset)? as usize;
    let base = shape
        .checked_scalar_offset(col, 0)
        .and_then(|index| index.checked_mul(words))
        .and_then(|start| start.checked_add(origin))
        .ok_or(overflow)?;
    let width = shape.n().checked_mul(words).ok_or(overflow)?;
    let stride = if shape.size() == 1 {
        width
    } else {
        shape
            .limb_step()
            .checked_mul(shape.cols())
            .and_then(|step| step.checked_mul(shape.n_full()))
            .and_then(|step| step.checked_mul(words))
            .ok_or(overflow)?
    };
    let end = stride
        .checked_mul(shape.size() - 1)
        .and_then(|span| span.checked_add(width))
        .and_then(|span| span.checked_add(base))
        .ok_or(overflow)?;
    if u32::try_from(end).is_err() {
        return Err("device column ends beyond the 32-bit word range");
    }
    if end - origin > len / size_of::<u64>() {
        return Err("element view of block exceeds the backing buffer");
    }
    // Neither exceeds `end`.
    Ok((base as u32, stride as u32))
}

fn column(view: &impl Bind, shape: VecZnxShape, col: usize, words: u32) -> Option<Column> {
    assert!(col < shape.cols(), "operand column out of range");
    // A zero-byte scratch view can share a live allocation. It has no word to address or bind.
    if shape.size() == 0 {
        return None;
    }
    let binding = view.bind().expect("element view of block exceeds the backing buffer");
    let (base, stride) =
        column_layout(binding.offset, binding.len, shape, col, words as usize).unwrap_or_else(|message| panic!("{message}"));
    Some(Column {
        base,
        stride,
        words,
        n: shape.n(),
        size: shape.size(),
        binding,
    })
}

/// Column `col` of a shared view, or `None` when it has no limbs.
pub(crate) fn column_ref<RT: GpuRuntime, Rg: Ring>(a: &VecZnx<GpuRef<'_, RT>, i64, Rg>, col: usize) -> Option<Column> {
    column(a.data(), a.shape(), col, 1)
}

/// Column `col` of an exclusive view, or `None` when it has no limbs.
pub(crate) fn column_mut<RT: GpuRuntime, Rg: Ring>(a: &VecZnx<GpuMut<'_, RT>, i64, Rg>, col: usize) -> Option<Column> {
    column(a.data(), a.shape(), col, 1)
}

/// Every column of a view, or `None` when it has no limbs or no columns.
fn columns(view: &impl Bind, shape: VecZnxShape, words: u32) -> Option<Columns> {
    let count = shape.cols();
    if count == 0 {
        return None;
    }
    let first = column(view, shape, 0, words)?;
    // The columns are `step` words apart, so the bounds of the last one cover those between.
    let step = (column(view, shape, count - 1, words)?.base - first.base) / (count as u32 - 1).max(1);
    Some(Columns { first, count, step })
}

/// Every column of a shared view, or `None` when it has no limbs or no columns.
#[cfg_attr(not(feature = "enable-ckks"), allow(dead_code))]
pub(crate) fn columns_ref<RT: GpuRuntime, Rg: Ring>(a: &VecZnx<GpuRef<'_, RT>, i64, Rg>) -> Option<Columns> {
    columns(a.data(), a.shape(), 1)
}

/// Every column of an exclusive view, or `None` when it has no limbs or no columns.
pub(crate) fn columns_mut<RT: GpuRuntime, Rg: Ring>(a: &VecZnx<GpuMut<'_, RT>, i64, Rg>) -> Option<Columns> {
    columns(a.data(), a.shape(), 1)
}

/// Every column of a shared big view, or `None` when it has no limbs or no columns.
pub(crate) fn big_columns_ref<RT: GpuRuntime, B: Backend<BigWord = i128>, Rg: Ring>(
    a: &VecZnxBig<GpuRef<'_, RT>, i128, B, Rg>,
) -> Option<Columns> {
    columns(a.data(), a.shape(), 2)
}

/// The columns of `carry`, quotient then remainder, each `None` when it has no limbs.
fn carry_columns<RT: GpuRuntime, Rg: Ring>(carry: &RoundingCarry<'_, NTT4x30Gpu<RT>, Rg>) -> (Option<Column>, Option<Column>) {
    let (quotient, quotient_col) = &carry.quotient;
    (
        column_mut(quotient, *quotient_col),
        carry
            .remainder
            .as_ref()
            .and_then(|(remainder, remainder_col)| column_mut(remainder, *remainder_col)),
    )
}

/// The columns a normalization writes to its witness.
pub(crate) enum TakenColumns {
    Carry(Column, Option<Column>),
    Sum(Column),
}

impl TakenColumns {
    /// The columns of `witness`, `None` for a sum without limbs, of which nothing is handed over. A quotient has
    /// a limb, which the witness checks require.
    pub(crate) fn of<RT: GpuRuntime, R: Ring>(witness: &RoundingWitness<'_, NTT4x30Gpu<RT>, R>) -> Option<Self> {
        match witness {
            RoundingWitness::Carry(carry) => {
                let (quotient, remainder) = carry_columns(carry);
                Some(Self::Carry(quotient.expect("a quotient has a limb"), remainder))
            }
            RoundingWitness::Sum(sum, sum_col) => Some(Self::Sum(big_column_mut(sum, *sum_col)?)),
        }
    }

    pub(crate) fn taken(&self) -> Taken<'_> {
        match self {
            Self::Carry(quotient, remainder) => Taken::Carry(CarryColumns {
                quotient,
                remainder: remainder.as_ref(),
            }),
            Self::Sum(sum) => Taken::Sum(sum),
        }
    }

    /// A destination without a limb, bound to the storage of the witness so that the launch has a buffer.
    pub(crate) fn no_destination(&self) -> Column {
        let (Self::Carry(like, _) | Self::Sum(like)) = self;
        Column {
            words: 1,
            ..empty_like(like)
        }
    }
}

/// Column `col` of a shared big view, or `None` when it has no limbs.
pub(crate) fn big_column_ref<RT: GpuRuntime, B: Backend<BigWord = i128>, Rg: Ring>(
    a: &VecZnxBig<GpuRef<'_, RT>, i128, B, Rg>,
    col: usize,
) -> Option<Column> {
    column(a.data(), a.shape(), col, 2)
}

/// Column `col` of an exclusive big view, or `None` when it has no limbs.
pub(crate) fn big_column_mut<RT: GpuRuntime, B: Backend<BigWord = i128>, Rg: Ring>(
    a: &VecZnxBig<GpuMut<'_, RT>, i128, B, Rg>,
    col: usize,
) -> Option<Column> {
    column(a.data(), a.shape(), col, 2)
}

/// A DFT-domain vector is dense: limb `j` of column `col` is block `j * cols + col`.
fn dft_column(bind: impl FnOnce() -> Option<Binding>, n: usize, cols: usize, size: usize, col: usize) -> Option<DftColumn> {
    assert!(col < cols, "operand column out of range");
    if size == 0 {
        return None;
    }
    let binding = bind().expect("device storage shorter than its layout");
    let block = 4 * n;
    assert_holds::<u32>(&binding, elems(&[cols, size, block]));
    Some(DftColumn {
        base: u32::try_from(binding.base::<u32>() as usize + col * block)
            .expect("device view starts beyond the 32-bit word range"),
        stride: u32::try_from(cols * block).expect("limb stride beyond the 32-bit word range"),
        n,
        size,
        binding,
    })
}

/// Column `col` of a shared DFT view, or `None` when it has no limbs.
pub(crate) fn dft_column_ref<RT: GpuRuntime, B: Backend<DftWord = Word>, Rg: Ring>(
    a: &VecZnxDft<GpuRef<'_, RT>, Word, B, Rg>,
    col: usize,
) -> Option<DftColumn> {
    dft_column(|| a.data().binding(), a.n(), a.cols(), a.size(), col)
}

/// Column `col` of an exclusive DFT view, or `None` when it has no limbs.
pub(crate) fn dft_column_mut<RT: GpuRuntime, B: Backend<DftWord = Word>, Rg: Ring>(
    a: &VecZnxDft<GpuMut<'_, RT>, Word, B, Rg>,
    col: usize,
) -> Option<DftColumn> {
    dft_column(|| a.data().binding(), a.n(), a.cols(), a.size(), col)
}

/// Storage a layout can be bound from.
pub(crate) trait Bind: Data {
    /// The launch binding of the storage, or `None` when it is empty.
    fn bind(&self) -> Option<Binding>;
}

impl<RT: GpuRuntime> Bind for GpuRef<'_, RT> {
    fn bind(&self) -> Option<Binding> {
        self.binding()
    }
}

impl<RT: GpuRuntime> Bind for GpuMut<'_, RT> {
    fn bind(&self) -> Option<Binding> {
        self.binding()
    }
}

impl<RT: GpuRuntime> Bind for GpuBuf<RT> {
    fn bind(&self) -> Option<Binding> {
        self.view().binding()
    }
}

/// Column 0 of an exclusive prepared convolution operand about to be written
/// in every block: a fresh buffer skips its zero fill.
fn prepared_column<RT: GpuRuntime>(data: &GpuMut<'_, RT>, n: usize, cols: usize, size: usize) -> Option<DftColumn> {
    dft_column(
        || data.binding_overwritten(elems(&[4, n, cols, size, size_of::<u32>()])),
        n,
        cols,
        size,
        0,
    )
}

pub(crate) fn cnv_left_overwritten<RT: GpuRuntime, B: Backend<DftWord = Word>, Rg: Ring>(
    a: &CnvPVecL<GpuMut<'_, RT>, Word, B, Rg>,
) -> Option<DftColumn> {
    prepared_column(a.data(), a.n(), a.cols(), a.size())
}

pub(crate) fn cnv_right_overwritten<RT: GpuRuntime, B: Backend<DftWord = Word>, Rg: Ring>(
    a: &CnvPVecR<GpuMut<'_, RT>, Word, B, Rg>,
) -> Option<DftColumn> {
    prepared_column(a.data(), a.n(), a.cols(), a.size())
}

/// Column `col` of a prepared left convolution operand, which has the layout of a DFT-domain vector.
pub(crate) fn cnv_left_column<D: Bind, B: Backend<DftWord = Word>, Rg: Ring>(
    a: &CnvPVecL<D, Word, B, Rg>,
    col: usize,
) -> Option<DftColumn> {
    dft_column(|| a.data().bind(), a.n(), a.cols(), a.size(), col)
}

/// Column `col` of a prepared right convolution operand, which has the layout of a DFT-domain vector.
pub(crate) fn cnv_right_column<D: Bind, B: Backend<DftWord = Word>, Rg: Ring>(
    a: &CnvPVecR<D, Word, B, Rg>,
    col: usize,
) -> Option<DftColumn> {
    dft_column(|| a.data().bind(), a.n(), a.cols(), a.size(), col)
}

/// Column `col` of a prepared scalar polynomial: one block per column.
pub(crate) fn svp_column<D: Bind, B: Backend<DftWord = Word>, Rg: Ring>(
    a: &SvpPPol<D, Word, B, Rg>,
    col: usize,
) -> Option<DftColumn> {
    dft_column(|| a.data().bind(), a.n(), a.cols(), 1, col)
}

/// A prepared matrix, or `None` when it holds no storage.
pub(crate) fn pmat<D: Bind, B: Backend<DftWord = Word>, Rg: Ring>(a: &VmpPMat<D, Word, B, Rg>) -> Option<Pmat> {
    let binding = a.data().bind()?;
    assert_holds::<u32>(&binding, elems(&[a.rows(), a.cols_in(), a.cols_out(), a.size(), 4, a.n()]));
    Some(Pmat {
        base: binding.base::<u32>(),
        n: a.n(),
        rows: a.rows(),
        cols_in: a.cols_in(),
        cols_out: a.cols_out(),
        size: a.size(),
        binding,
    })
}

/// Every polynomial of a coefficient-domain matrix as the limbs of one
/// column, in the block order of the prepared matrix.
pub(crate) fn mat_blocks<D: Bind, Rg: Ring>(a: &MatZnx<D, i64, Rg>) -> Option<Column> {
    let binding = a.data().bind()?;
    assert_holds::<u64>(&binding, elems(&[a.rows(), a.cols_in(), a.cols_out(), a.size(), a.n()]));
    Some(Column {
        base: binding.base::<u64>(),
        stride: a.n() as u32,
        words: 1,
        n: a.n(),
        size: a.rows() * a.cols_in() * a.cols_out() * a.size(),
        binding,
    })
}

/// Column `col` of a scalar polynomial vector, as a one-limb column.
pub(crate) fn scalar_column<D: Bind, Rg: Ring>(a: &ScalarZnx<D, i64, Rg>, col: usize) -> Option<Column> {
    assert!(col < a.cols(), "operand column out of range");
    if a.n() == 0 {
        return None;
    }
    let binding = a.data().bind().expect("device storage shorter than its layout");
    assert_holds::<u64>(&binding, elems(&[a.cols(), a.n()]));
    Some(Column {
        base: u32::try_from(binding.base::<u64>() as usize + col * a.n())
            .expect("device view starts beyond the 32-bit word range"),
        stride: a.n() as u32,
        words: 1,
        n: a.n(),
        size: 1,
        binding,
    })
}

/// The first `limbs` limbs of every column of a dense vector as the limbs of
/// one column: block `limb * cols + col` of the vector is limb
/// `limb * cols + col` of the result.
pub(crate) fn all_blocks(column0: &Column, cols: usize, limbs: usize) -> Column {
    // Column 0 was checked up to its own last limb: the other columns reach further.
    let start = (column0.base - column0.binding.base::<u64>()) as usize;
    assert_holds::<u64>(
        &column0.binding,
        start
            .checked_add(elems(&[limbs, cols, column0.n, column0.words as usize]))
            .expect("operand size overflows usize"),
    );
    Column {
        binding: column0.binding.clone(),
        base: column0.base,
        stride: column0.n as u32 * column0.words,
        words: column0.words,
        n: column0.n,
        size: limbs * cols,
    }
}

/// [`all_blocks`] of a DFT-domain vector given by its column 0.
pub(crate) fn all_dft_blocks(column0: &DftColumn, limbs: usize) -> DftColumn {
    let block = 4 * column0.n as u32;
    DftColumn {
        binding: column0.binding.clone(),
        base: column0.base,
        stride: block,
        n: column0.n,
        size: limbs * (column0.stride / block) as usize,
    }
}

/// A DFT operand with no limbs, bound to `like`'s storage so the launch has a buffer.
pub(crate) fn empty_dft_like(like: &DftColumn) -> DftColumn {
    like.limbs(0, 1, 0)
}

/// A window cannot be embedded. The degree is validated on the layouts, before any column is bound, which an empty
/// operand never is.
pub(super) fn check_embedding(res: VecZnxShape, a: VecZnxShape) {
    check_embedded_operand(res.n(), &a);
    gaps(res.n(), a.n(), false);
}

/// An operand with no limbs, bound to `like`'s storage so the launch has a buffer.
pub(crate) fn empty_like(like: &Column) -> Column {
    Column {
        binding: like.binding.clone(),
        base: like.base,
        stride: like.stride,
        words: like.words,
        n: like.n,
        size: 0,
    }
}

pub(crate) fn automorphism_map<R: Ring>(p: i64) -> Map {
    assert!(p & 1 == 1, "p must be odd");
    if R::CYCLOTOMIC_ORDER_FACTOR == 4 {
        Map::AutomorphismCI { p }
    } else {
        Map::Automorphism { p }
    }
}

/// `res = map(res)` through the module's device temporary, which the copy
/// back clears.
pub(crate) fn permute_assign<RT: GpuRuntime>(module: &Module<NTT4x30Gpu<RT>>, res: &Column, map: Map) {
    let words = res.n * res.size * res.words as usize;
    handle(module).with_temp(words * size_of::<u64>(), |temp| {
        let tmp = Column {
            binding: temp.view().binding().expect("temporary holds storage"),
            base: 0,
            stride: res.n as u32 * res.words,
            words: res.words,
            n: res.n,
            size: res.size,
        };
        permute::<RT>(&tmp, res, map);
        move_from_temp::<RT>(res, &tmp.binding);
    });
}

#[cfg(test)]
mod tests {
    use super::{VecZnxShape, check_embedding, column_layout};
    use std::panic::catch_unwind;

    #[test]
    fn test_check_embedding_validates_empty_layouts() {
        let res = VecZnxShape::new(64, 1, 0);
        check_embedding(res, VecZnxShape::new(16, 1, 0));
        check_embedding(res.window_coeffs(8, 48), VecZnxShape::new(16, 1, 0));
        for a in [
            VecZnxShape::new(48, 1, 0),
            VecZnxShape::new(128, 1, 0),
            res.window_coeffs(0, 32),
        ] {
            let refusal = catch_unwind(|| check_embedding(res, a)).expect_err("accepted a non-embedding layout");
            assert_eq!(
                refusal.downcast_ref::<&str>(),
                Some(&"operand degree does not embed into the result degree")
            );
        }
    }

    #[test]
    fn test_column_layout_checks_physical_bounds_without_a_device_binding() {
        let shape = VecZnxShape::new(8, 2, 4).window_coeffs(2, 4);
        let window = shape.window_limbs(0, 2, 2);
        // From byte offset 16, column 1 starts at word 12. Its second limb ends at word 48.
        assert_eq!(column_layout(16, 46 * 8, window, 1, 1), Ok((12, 32)));
        assert_eq!(
            column_layout(16, 46 * 8 - 1, window, 1, 1),
            Err("element view of block exceeds the backing buffer")
        );
        assert_eq!(column_layout(17, 46 * 8, window, 1, 1), Err("misaligned coefficient storage"));
        assert_eq!(
            column_layout(16, 14 * 8, shape.window_limbs(0, usize::MAX, 1), 1, 1),
            Ok((12, 4))
        );
        assert_eq!(
            column_layout(16, usize::MAX, window, 1, usize::MAX),
            Err("operand size overflows usize")
        );
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            column_layout(u32::MAX as usize * 8, 46 * 8, window, 1, 1),
            Err("device column ends beyond the 32-bit word range")
        );
    }
}
