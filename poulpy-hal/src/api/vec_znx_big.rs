use crate::{
    layouts::{
        Backend, Ring, RoundingWitness, ScalarZnxBackendRef, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxBigOwned,
    },
    sampling::Noise,
    source::{PrivateSeed, Source},
};

/// Conversion of a coefficient-domain vector column into a big-word vector column.
///
/// ```text
/// op         vec_znx_big_from_small(res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j]; other columns of res are unchanged
/// domain     res: a VecZnxBig or a window of one; a: a VecZnx or a window of one, of the same degree or of a power-of-two degree dividing it
/// ensures    the selected column is copied with zero extension or truncation; [[res[res_col]]]_b = [[a[a_col]]]_b for every radix width b when res.size() >= a.size()
/// embed      a is the embedding slot, as for vec_znx_big_add
/// test       test_vec_znx_big_from_small, test_vec_znx_big_window_ops, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigFromSmall<B: Backend, Rg: Ring = Standard> {
    /// Writes column `a_col` of `a` into column `res_col` of `res`.
    fn vec_znx_big_from_small(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Allocation of a big-word vector.
///
/// ```text
/// op         vec_znx_big_alloc(n, cols, size)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree; cols >= 1, size >= 1
/// ensures    returns an owned degree-n VecZnxBig of those dimensions in the backend's memory; its contents are unspecified
/// test       none
/// ```
pub trait VecZnxBigAlloc<B: Backend> {
    /// Returns an owned degree-`n` big-word vector with `cols` columns and `size` limbs.
    fn vec_znx_big_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize) -> VecZnxBigOwned<B, Rg>;
}

/// Byte size of a big-word vector.
///
/// ```text
/// op         vec_znx_big_bytes_of(n, cols, size)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree; cols >= 1, size >= 1
/// ensures    returns the byte size of such a VecZnxBig in this backend's representation, the amount take_vec_znx_big_scratch carves
/// test       none
/// ```
pub trait VecZnxBigBytesOf {
    /// Returns the byte size of a degree-`n` big-word vector with `cols` columns and `size` limbs.
    fn vec_znx_big_bytes_of(&self, n: usize, cols: usize, size: usize) -> usize;
}

/// Sum of two big-word vectors.
///
/// ```text
/// op         vec_znx_big_add(res, res_col, a, a_col, b, b_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j] + b[b_col,j]; other columns of res are unchanged
/// domain     res, a, b: VecZnxBig or windows of one; every sum stays inside the big word
/// ensures    the selected output column contains the limbwise sum with zero extension or truncation
/// embed      a and b are the embedding slots: a dense degree-n operand, n dividing N, stands for switch_ring_{n->N} of itself; a window in these slots has the width of res
/// test       test_vec_znx_big_add, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigAdd<B: Backend, Rg: Ring = Standard> {
    /// Writes `a + b` into `res`.
    fn vec_znx_big_add(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place sum of a big-word vector into another.
///
/// ```text
/// op         vec_znx_big_add_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = old(res)[res_col,j] + a[a_col,j]; limbs a.size() <= j < res.size() and other columns of res are unchanged
/// domain     res, a: VecZnxBig or windows of one
/// ensures    res[res_col] += a[a_col] limb by limb; limbs of res past a.size() keep their value
/// embed      a is the embedding slot, as for vec_znx_big_add
/// test       test_vec_znx_big_add_assign, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigAddAssign<B: Backend, Rg: Ring = Standard> {
    /// Adds `a` into `res`.
    fn vec_znx_big_add_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Adds `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_big_add_columns_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_big_add_assign(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_add_assign at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_add_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_big_columns
    /// ```
    fn vec_znx_big_add_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Adds the sum of `cols` consecutive columns of `a` into column `res_col` of `res`.
    ///
    /// ```text
    /// op         vec_znx_big_sum_columns_add_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   accumulate
    /// definition vec_znx_big_add_assign(res, res_col, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_add_assign at every c; a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_add_assign of each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_big_columns
    /// ```
    fn vec_znx_big_sum_columns_add_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Sum of a big-word vector and a coefficient-domain vector.
///
/// ```text
/// op         vec_znx_big_add_small(res, res_col, a, a_col, b, b_col)
/// class      derived
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j] + b[b_col,j]; other columns of res are unchanged
/// domain     res, a: VecZnxBig or windows of one; b: a VecZnx or a window of one
/// ensures    res[res_col] = a[a_col] + b[b_col]: limbs only b reaches hold b, limbs only a reaches hold a, limbs neither reaches are zero
/// embed      b is the embedding slot, as for vec_znx_big_add
/// fallback   vec_znx_big_from_small(res, res_col, b, b_col); vec_znx_big_add_assign(res, res_col, a, a_col)
/// override   allowed, scratch-free
/// test       test_vec_znx_big_add_small, test_vec_znx_big_add_small_derived, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigAddSmall<B: Backend, Rg: Ring = Standard> {
    /// Writes the sum of `a` and the coefficient-domain `b` into `res`.
    fn vec_znx_big_add_small(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    );

    /// Writes the sums of `cols` consecutive columns of `a` and of the small `b` into `res`.
    ///
    /// ```text
    /// op         vec_znx_big_add_small_columns(cols, res, res_col, a, a_col, b, b_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_big_add_small(res, res_col + c, a, a_col + c, b, b_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_add_small at every c; res_col + c < res.cols(), a_col + c < a.cols(), b_col + c < b.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_add_small on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_big_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_add_small_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place sum of a coefficient-domain vector into a big-word vector.
///
/// ```text
/// op         vec_znx_big_add_small_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = old(res)[res_col,j] + a[a_col,j]; limbs a.size() <= j < res.size() and other columns of res are unchanged
/// domain     res: a VecZnxBig or a window of one; a: a VecZnx or a window of one
/// ensures    res[res_col] += a[a_col] limb by limb; limbs of res past a.size() keep their value
/// embed      a is the embedding slot, as for vec_znx_big_add
/// test       test_vec_znx_big_add_small_assign, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigAddSmallAssign<B: Backend, Rg: Ring = Standard> {
    /// Adds the coefficient-domain `a` into `res`.
    fn vec_znx_big_add_small_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Adds `cols` consecutive columns of the small `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_big_add_small_columns_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_big_add_small_assign(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_add_small_assign at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_add_small_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_big_columns
    /// ```
    fn vec_znx_big_add_small_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Difference of two big-word vectors.
///
/// ```text
/// op         vec_znx_big_sub(res, res_col, a, a_col, b, b_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j] - b[b_col,j]; other columns of res are unchanged
/// domain     res, a, b: VecZnxBig or windows of one; every difference stays inside the big word
/// ensures    res[res_col] = a[a_col] - b[b_col] limb by limb; operands shorter than res are zero-extended and every limb of res is written
/// embed      a and b are the embedding slots, as for vec_znx_big_add
/// test       test_vec_znx_big_sub, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigSub<B: Backend, Rg: Ring = Standard> {
    /// Writes `a - b` into `res`.
    fn vec_znx_big_sub(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place difference of two big-word vectors, the destination as the minuend.
///
/// ```text
/// op         vec_znx_big_sub_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = old(res)[res_col,j] - a[a_col,j]; limbs a.size() <= j < res.size() and other columns of res are unchanged
/// domain     res, a: VecZnxBig or windows of one
/// ensures    res[res_col] -= a[a_col] limb by limb; limbs of res past a.size() keep their value
/// embed      a is the embedding slot, as for vec_znx_big_add
/// test       test_vec_znx_big_sub_assign, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigSubAssign<B: Backend, Rg: Ring = Standard> {
    /// Subtracts `a` from `res`.
    fn vec_znx_big_sub_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// In-place difference of two big-word vectors, the destination as the subtrahend.
///
/// ```text
/// op         vec_znx_big_sub_negate_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = a[a_col,j] - old(res)[res_col,j]; other columns of res are unchanged
/// domain     res, a: VecZnxBig or windows of one
/// ensures    res[res_col] = a[a_col] - res[res_col] limb by limb; limbs of res past a.size() are negated in place
/// embed      a is the embedding slot, as for vec_znx_big_add
/// test       test_vec_znx_big_sub_negate_assign, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigSubNegateAssign<B: Backend, Rg: Ring = Standard> {
    /// Writes `a - res` into `res`.
    fn vec_znx_big_sub_negate_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Difference of a coefficient-domain vector and a big-word vector.
///
/// ```text
/// op         vec_znx_big_sub_small_a(res, res_col, a, a_col, b, b_col)
/// class      derived
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j] - b[b_col,j]; other columns of res are unchanged
/// domain     res, b: VecZnxBig or windows of one; a: a VecZnx or a window of one, the coefficient-domain operand
/// ensures    res[res_col] = a[a_col] - b[b_col]: limbs only a reaches hold a, limbs only b reaches hold -b, limbs neither reaches are zero
/// embed      a is the embedding slot, as for vec_znx_big_add
/// fallback   vec_znx_big_from_small(res, res_col, a, a_col); vec_znx_big_sub_assign(res, res_col, b, b_col)
/// override   allowed, scratch-free
/// test       test_vec_znx_big_sub_small_a, test_vec_znx_big_sub_small_a_derived, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigSubSmallA<B: Backend, Rg: Ring = Standard> {
    /// Writes the difference of the coefficient-domain `a` and `b` into `res`.
    fn vec_znx_big_sub_small_a(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, B, Rg>,
        b_col: usize,
    );

    /// Writes the differences of `cols` consecutive columns of the small `a` and of `b` into `res`.
    ///
    /// ```text
    /// op         vec_znx_big_sub_small_a_columns(cols, res, res_col, a, a_col, b, b_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_big_sub_small_a(res, res_col + c, a, a_col + c, b, b_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_sub_small_a at every c; res_col + c < res.cols(), a_col + c < a.cols(), b_col + c < b.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_sub_small_a on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_big_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_sub_small_a_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place difference of a big-word vector and a coefficient-domain vector, the destination as the minuend.
///
/// ```text
/// op         vec_znx_big_sub_small_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = old(res)[res_col,j] - a[a_col,j]; limbs a.size() <= j < res.size() and other columns of res are unchanged
/// domain     res: a VecZnxBig or a window of one; a: a VecZnx or a window of one
/// ensures    res[res_col] -= a[a_col] limb by limb; limbs of res past a.size() keep their value
/// embed      a is the embedding slot, as for vec_znx_big_add
/// test       test_vec_znx_big_sub_small_a_assign, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigSubSmallAssign<B: Backend, Rg: Ring = Standard> {
    /// Subtracts the coefficient-domain `a` from `res`.
    fn vec_znx_big_sub_small_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Subtracts `cols` consecutive columns of the small `a` from `res`.
    ///
    /// ```text
    /// op         vec_znx_big_sub_small_columns_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_big_sub_small_assign(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_sub_small_assign at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_sub_small_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_big_columns
    /// ```
    fn vec_znx_big_sub_small_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Difference of a big-word vector and a coefficient-domain vector.
///
/// ```text
/// op         vec_znx_big_sub_small_b(res, res_col, a, a_col, b, b_col)
/// class      derived
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j] - b[b_col,j]; other columns of res are unchanged
/// domain     res, a: VecZnxBig or windows of one; b: a VecZnx or a window of one, the coefficient-domain operand
/// ensures    res[res_col] = a[a_col] - b[b_col]: limbs only a reaches hold a, limbs only b reaches hold -b, limbs neither reaches are zero
/// embed      b is the embedding slot, as for vec_znx_big_add
/// fallback   vec_znx_big_from_small(res, res_col, b, b_col); vec_znx_big_sub_negate_assign(res, res_col, a, a_col)
/// override   allowed, scratch-free
/// test       test_vec_znx_big_sub_small_b, test_vec_znx_big_sub_small_b_derived, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigSubSmallB<B: Backend, Rg: Ring = Standard> {
    /// Writes the difference of `a` and the coefficient-domain `b` into `res`.
    fn vec_znx_big_sub_small_b(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place difference of a coefficient-domain vector and a big-word vector, the destination as the subtrahend.
///
/// ```text
/// op         vec_znx_big_sub_small_negate_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = a[a_col,j] - old(res)[res_col,j]; other columns of res are unchanged
/// domain     res: a VecZnxBig or a window of one; a: a VecZnx or a window of one
/// ensures    res[res_col] = a[a_col] - res[res_col] limb by limb; limbs of res past a.size() are negated in place
/// embed      a is the embedding slot, as for vec_znx_big_add
/// test       test_vec_znx_big_sub_small_b_assign, test_vec_znx_big_embed_add_sub
/// ```
pub trait VecZnxBigSubSmallNegateAssign<B: Backend, Rg: Ring = Standard> {
    /// Writes the difference of the coefficient-domain `a` and `res` into `res`.
    fn vec_znx_big_sub_small_negate_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Replaces `cols` consecutive columns of `res` by the small `a` minus them.
    ///
    /// ```text
    /// op         vec_znx_big_sub_small_negate_columns_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_big_sub_small_negate_assign(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_sub_small_negate_assign at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_sub_small_negate_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_big_columns
    /// ```
    fn vec_znx_big_sub_small_negate_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Sum of the coefficients of a big-word vector column, one destination coefficient per limb.
///
/// ```text
/// op         vec_znx_big_inner_sum(res, res_col, res_coeff, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j,res_coeff] = wrap(sum_{0 <= i < a.n()} a[a_col,j,i]); coefficients i != res_coeff with 0 <= i < res.n() and other columns of res are unchanged
/// domain     res, a: dense VecZnxBig of any degree, the module's does not enter; res_coeff < res.n(); res.size() <= a.size()
/// ensures    only coefficient res_coeff in the selected column is written in each limb
/// test       test_vec_znx_big_inner_sum
/// ```
pub trait VecZnxBigInnerSum<B: Backend, Rg: Ring = Standard> {
    /// Writes the coefficient sum of each limb of `a` into coefficient `res_coeff` of `res`.
    fn vec_znx_big_inner_sum(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        res_coeff: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

#[allow(clippy::too_many_arguments)]
/// Weighted sum of the columns of a coefficient-domain vector into a big-word vector, coefficient by coefficient.
///
/// ```text
/// op         vec_znx_big_col_weighted_sum(res, res_col, a, weights, weights_col, cols, coeffs)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j,i] = wrap(sum_{0 <= c < cols} a[c,j,i] * weights[weights_col,0,c]) for 0 <= i < coeffs; res[res_col,j,i] = 0 for coeffs <= i < res.n(); other columns of res are unchanged
/// domain     res: a dense VecZnxBig; a: a dense VecZnx; res and a of any degree, the module's does not enter; weights: a ScalarZnx; cols <= min(a.cols(), weights.n()); weights_col < weights.cols(); coeffs <= min(a.n(), res.n()); res.size() <= a.size()
/// ensures    every coefficient in the selected output column is written; coefficients from coeffs onward are zero
/// test       test_vec_znx_big_col_weighted_sum
/// ```
pub trait VecZnxBigColWeightedSum<B: Backend, Rg: Ring = Standard> {
    /// Writes into `res` the sum of the first `cols` columns of `a` weighted by `weights`, over the first `coeffs` coefficients.
    fn vec_znx_big_col_weighted_sum<'r, 'a, 'b>(
        &self,
        res: &mut VecZnxBigBackendMut<'r, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'a, B, Rg>,
        weights: &ScalarZnxBackendRef<'b, B, Rg>,
        weights_col: usize,
        cols: usize,
        coeffs: usize,
    );
}

/// Coefficient-wise product of a coefficient-domain vector and a scalar vector, in big words.
///
/// ```text
/// op         vec_znx_big_scalar_product(res, res_col, a, a_col, b, b_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j,i] = wrap(a[a_col,j,i] * b[b_col,0,i]) for 0 <= i < a.n(); coefficients a.n() <= i < res.n() and other columns of res are unchanged
/// domain     res: a dense VecZnxBig with res.n() >= a.n() and res.size() <= a.size(); a: a dense VecZnx of any degree, the module's does not enter; b: a ScalarZnx of a's degree
/// ensures    only the first a.n() coefficients in each selected output limb are written
/// test       test_vec_znx_big_scalar_product
/// ```
pub trait VecZnxBigScalarProduct<B: Backend, Rg: Ring = Standard> {
    /// Writes the coefficient-wise product of `a` and `b` into `res`.
    fn vec_znx_big_scalar_product(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &ScalarZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// Negation of a big-word vector.
///
/// ```text
/// op         vec_znx_big_negate(res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = -a[a_col,j]; other columns of res are unchanged
/// domain     res, a: VecZnxBig or windows of one
/// ensures    res[res_col] = -a[a_col] limb by limb; limbs of res past a.size() are zero
/// test       test_vec_znx_big_negate
/// ```
pub trait VecZnxBigNegate<B: Backend, Rg: Ring = Standard> {
    /// Writes `-a` into `res`.
    fn vec_znx_big_negate(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// In-place negation of a big-word vector.
///
/// ```text
/// op         vec_znx_big_negate_assign(res, res_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = -old(res)[res_col,j]; other columns of res are unchanged
/// domain     res: a VecZnxBig or a window of one
/// ensures    every limb of res[res_col] is negated in place
/// test       test_vec_znx_big_negate_assign
/// ```
pub trait VecZnxBigNegateAssign<B: Backend, Rg: Ring = Standard> {
    /// Negates column `res_col` of `res`.
    fn vec_znx_big_negate_assign(&self, res: &mut VecZnxBigBackendMut<'_, B, Rg>, res_col: usize);
}

/// Scratch size of the normalization of a big-word vector.
///
/// ```text
/// op         vec_znx_big_normalize_tmp_bytes()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the scratch bytes required by vec_znx_big_normalize without a witness or with a sum, independent of operand limb counts
/// test       test_vec_znx_big_normalize
/// ```
pub trait VecZnxBigNormalizeTmpBytes {
    /// Returns the budget for [`VecZnxBigNormalize`] without a witness or with a sum.
    /// For a carry requested by the caller or a tap, use [`VecZnxBigNormalizeCarryTmpBytes`].
    fn vec_znx_big_normalize_tmp_bytes(&self) -> usize;
}

#[allow(clippy::too_many_arguments)]
/// Normalization of a big-word vector into a coefficient-domain vector at a target base, precision and offset,
/// which hands over what an optional witness takes of its rounding: the sum it rounds, or the carry of the
/// rounding, the quotient above its output and the remainder below its precision.
///
/// ```text
/// op         vec_znx_big_normalize(res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witness, scratch)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col] = canon([[a[a_col]]]_a_base2k * 2^res_offset, res_base2k, res_k, res.size()); other columns of res are unchanged; with a witness Sum(w, w_col), w[w_col,t] = a[a_col,t] for 0 <= t < a.size() and 0 for a.size() <= t < w.size(), other columns of w are unchanged; with a witness Carry(carry): with u = [[a[a_col]]]_a_base2k * 2^res_offset, v the same sum over the limbs of a from limb max(0, floor(res_offset / a_base2k)) on, those that weigh less than one, b = res_base2k, (q, q_col) the quotient of carry and m = q.size(): res[res_col] = canon(u, b, res_k, res.size()), which is canon(v, b, res_k, res.size()), u - v being an integer; q[q_col] = the first m limbs of canon(v * 2^(-b * m), b, b * m + res_k, m + res.size()), and zero when a has no such limb; with a remainder (r, r_col) in carry, l = ceil(res_k / a_base2k), R = rounding_remainder_size(res_k, res_offset, a.size(), a_base2k) and e = canon((v - rnd(v, res_k)) * 2^(a_base2k * (l - 1)), a_base2k, a_base2k * R, R): r[r_col,t] = e[t] for t < min(r.size(), R) and 0 for R <= t < r.size(); other columns of res, q and r are unchanged
/// domain     res: a VecZnx or a window of one; a: a VecZnxBig or a window of one, of the same degree; res_k <= res.size() * res_base2k; for every 0 <= j < a.size() and 0 <= i < a.n(): with a 64-bit big coefficient width in a, abs(a[a_col,j,i]) <= 2^62 and a_base2k and res_base2k in 1..=62; with a 128-bit one, abs(a[a_col,j,i]) <= 2^126, 1 <= a_base2k <= 127 and 1 <= res_base2k <= 64; a witness Sum(w, w_col): a dense VecZnxBig of the degree of a with w.size() >= a.size() that overlaps no other operand; a witness Carry(carry), with a_base2k in 1..=62; q, r: VecZnx or windows of one, of the degree of a, that overlap no other operand; m >= 1
/// requires   scratch >= vec_znx_big_normalize_tmp_bytes(), and with a carry vec_znx_big_normalize_carry_tmp_bytes(res.size(), m, R with a remainder and 0 without)
/// ensures    the selected output column is canonical at res_base2k and res_k and congruent modulo 1 to rnd([[a[a_col]]]_a_base2k * 2^res_offset, res_k); res is the same with and without a witness; with a carry, the limbs of canon(v * 2^(-b * m), b, b * m + res_k, m + res.size()) past the first m; with Q = 2^(b * m) * [[q[q_col]]]_b, Q is an integer congruent modulo 2^(b * m) to rnd(v, res_k) - [[res[res_col]]]_b, and equal to it when its magnitude is at most 2^(b * m - 2) and b >= 2; with a remainder of R limbs or more and a_base2k >= 2, [[r[r_col]]]_a_base2k = (v - rnd(v, res_k)) * 2^(a_base2k * (l - 1)), of magnitude at most 1/4, and a rounding that drops no bit leaves r[r_col] zero
/// fallback   for a carry: the normalization, the same one with m limbs of room above its output for the quotient, and for the remainder the normalization of v from the limb that holds res_k down, less its rounding there; for a sum: a copy of the source
/// override   allowed, with vec_znx_big_normalize_tmp_bytes and vec_znx_big_normalize_carry_tmp_bytes
/// test       test_vec_znx_big_normalize, test_vec_znx_big_window_normalize, test_vec_znx_big_normalize_carry
/// ```
///
/// The value the kernel rounds splits as `v = out + quotient + error`, with `out` the value of the output,
/// `quotient = rnd(v, res_k) - out` an integer coefficient-wise, and `error = v - rnd(v, res_k)` of magnitude at
/// most `2^-(res_k + 1)`. A limb of the source that weighs an integer once scaled by `2^res_offset` is no part of
/// `v`: the output drops it, and the quotient is what the limbs below one carry out of the output, not the integer
/// a positive offset shifts above it. The quotient is what the normalization of those limbs would write above its
/// output with `m` more limbs there, and the remainder is the error on the limbs of `v` at the radix of the
/// source, from the one that holds `res_k` down: limb `t` weighs `2^(-a_base2k * (l + t))`. Where the error is at
/// either end, `2^res_k * rnd(v, res_k)` is even: the two ends of a tie differ in the first limb of the remainder.
pub trait VecZnxBigNormalize<B: Backend, Rg: Ring = Standard> {
    /// Writes column `a_col` of `a`, scaled by `2^res_offset` and normalized at `res_base2k` and `res_k`, into `res`,
    /// and what `witness` takes of that rounding into its columns.
    ///
    /// # Panics
    ///
    /// The operation rejects invalid degrees, columns, radices and precision, and
    /// with a witness invalid witness shapes, inaccessible columns and insufficient
    /// scratch, before changing any operand.
    fn vec_znx_big_normalize(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_base2k: usize,
        a_col: usize,
        witness: Option<RoundingWitness<'_, B, Rg>>,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Normalizes `cols` consecutive columns of `a` into `res`, each with the witness of its rank in `witnesses`, which is empty for none.
    ///
    /// ```text
    /// op         vec_znx_big_normalize_columns(cols, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witnesses, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_big_normalize(res, res_base2k, res_k, res_offset, res_col + c, a, a_base2k, a_col + c, witnesses.get(c), scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_normalize at every c; res_col + c < res.cols(), a_col + c < a.cols(); witnesses is empty or of cols elements, which overlap no other operand
    /// requires   scratch >= what vec_znx_big_normalize requires at each c
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_normalize on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_big_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_normalize_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_base2k: usize,
        a_col: usize,
        witnesses: &mut [RoundingWitness<'_, B, Rg>],
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Scratch size of the normalization of a big-word vector that hands over its carry.
///
/// ```text
/// op         vec_znx_big_normalize_carry_tmp_bytes(res_size, quotient_size, remainder_size)
/// class      support
/// mutation   none
/// domain     res_size, quotient_size: the limb counts of the destination and of the quotient; remainder_size: the limbs of the remainder, rounding_remainder_size, whatever the limbs it is written on, and zero when it is left out
/// ensures    returns the scratch bytes required by vec_znx_big_normalize with a witness that takes the carry, for these limb counts
/// test       test_vec_znx_big_normalize_carry
/// ```
pub trait VecZnxBigNormalizeCarryTmpBytes {
    /// Returns the scratch byte size that [`VecZnxBigNormalize`] requires with a carry of these limb counts.
    fn vec_znx_big_normalize_carry_tmp_bytes(&self, res_size: usize, quotient_size: usize, remainder_size: usize) -> usize;
}

/// Scratch size of the in-place automorphism of a big-word vector.
///
/// ```text
/// op         vec_znx_big_automorphism_assign_tmp_bytes()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the scratch bytes required by vec_znx_big_automorphism_assign, independent of the limb count
/// test       test_vec_znx_big_automorphism_assign
/// ```
pub trait VecZnxBigAutomorphismAssignTmpBytes {
    /// Returns the scratch byte size that [`VecZnxBigAutomorphismAssign`] requires.
    fn vec_znx_big_automorphism_assign_tmp_bytes(&self) -> usize;
}

/// Automorphism `X -> X^p` of a big-word vector.
///
/// ```text
/// op         vec_znx_big_automorphism(p, res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = sigma_p(a[a_col,j]) in R_N; other columns of res are unchanged
/// domain     res, a: dense VecZnxBig of degree N; p odd
/// ensures    the selected output column is the limbwise automorphism with zero extension or truncation
/// test       test_vec_znx_big_automorphism
/// ```
pub trait VecZnxBigAutomorphism<B: Backend, Rg: Ring = Standard> {
    /// Writes the automorphism `X -> X^p` of `a` into `res`.
    fn vec_znx_big_automorphism(
        &self,
        p: i64,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// In-place automorphism `X -> X^p` of a big-word vector.
///
/// ```text
/// op         vec_znx_big_automorphism_assign(p, res, res_col, scratch)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = sigma_p(old(res)[res_col,j]) in R_N; other columns of res are unchanged
/// domain     res: a dense VecZnxBig of degree N; p odd
/// requires   scratch >= vec_znx_big_automorphism_assign_tmp_bytes()
/// ensures    the selected output column is the limbwise automorphism of its pre-call value
/// fallback   none
/// override   required
/// test       test_vec_znx_big_automorphism_assign
/// ```
pub trait VecZnxBigAutomorphismAssign<B: Backend, Rg: Ring = Standard> {
    /// Replaces column `res_col` of `res` by its automorphism `X -> X^p`.
    fn vec_znx_big_automorphism_assign(
        &self,
        p: i64,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Applies the automorphism `X -> X^p` to `cols` consecutive columns in place.
    ///
    /// ```text
    /// op         vec_znx_big_automorphism_columns_assign(cols, p, res, res_col, scratch)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_big_automorphism_assign(p, res, res_col + c, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_big_automorphism_assign at every c; res_col + c < res.cols()
    /// requires   scratch >= vec_znx_big_automorphism_assign_tmp_bytes()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_automorphism_assign on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_big_columns
    /// ```
    fn vec_znx_big_automorphism_columns_assign(
        &self,
        cols: usize,
        p: i64,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Addition to a big-word column of a noise drawn from a seed, scaled by `2^-k`.
///
/// ```text
/// op         vec_znx_big_add_noise(base2k, k, res, res_col, noise, seed)
/// class      basis
/// mutation   accumulate
/// definition for 0 <= j < live(k, base2k), res[res_col,j] = old(res)[res_col,j] + noise_limbs(noise, seed, res.n(), base2k, k)[j]; the other limbs and columns of res are untouched
/// domain     res: a VecZnxBig or a window of one, of a power-of-two degree at most the module's; res_col < res.cols(); base2k in 1..=63; 0 < k <= res.size() * base2k; noise: a Gaussian with finite sigma >= 1, a uniform law with bits >= 1 or a centered binomial with eta in 1..=32; seed: 32 bytes
/// ensures    the integers added depend on noise, seed, res.n() and the module's noise PRNG only, never on base2k, k, res_col or the content of res; the digits are not renormalized
/// test       test_vec_znx_big_add_noise, test_vec_znx_big_add_noise_refusals, test_vec_znx_big_add_noise_matches_reference, test_vec_znx_big_window_ops
/// ```
pub trait VecZnxBigAddNoise<B: Backend, Rg: Ring = Standard> {
    /// Adds the noise that `noise` and `seed` fix, scaled by `2^-k`, to `res[res_col]` as digits at radix `base2k`.
    fn vec_znx_big_add_noise(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    );

    /// Adds independent draws of `noise` to `cols` consecutive columns of `res`, their seeds drawn from `source`.
    ///
    /// ```text
    /// op         vec_znx_big_add_noise_columns(cols, base2k, k, res, res_col, noise, source)
    /// class      derived
    /// mutation   accumulate
    /// definition vec_znx_big_add_noise(base2k, k, res, res_col + c, noise, source.new_private_seed()) for c = 0, 1, ..., cols - 1, in that order
    /// domain     as for vec_znx_big_add_noise at every c; res_col + c < res.cols()
    /// ensures    source advances by the 32 bytes of cols seeds, column res_col first; cols = 0 changes nothing
    /// fallback   default body: vec_znx_big_add_noise on each column in increasing order
    /// override   allowed, drawing the same values
    /// test       test_sampling_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_big_add_noise_columns(
        &self,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        noise: Noise,
        source: &mut Source,
    );
}
