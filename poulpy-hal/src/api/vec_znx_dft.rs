use std::ops::Range;

use crate::layouts::{
    Backend, Ring, RoundingWitness, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendMut,
    VecZnxDftBackendMut, VecZnxDftBackendRef, VecZnxDftOwned,
};

/// Allocation of a DFT-domain vector.
///
/// ```text
/// op         vec_znx_dft_alloc(n, cols, size)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree; cols >= 1, size >= 1
/// ensures    returns an owned degree-n VecZnxDft with cols columns and size limbs; its contents are unspecified
/// test       none
/// ```
pub trait VecZnxDftAlloc<B: Backend> {
    /// Returns an owned degree-`n` DFT-domain vector with `cols` columns and `size` limbs.
    fn vec_znx_dft_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize) -> VecZnxDftOwned<B, Rg>;
}

/// Byte size of a DFT-domain vector.
///
/// ```text
/// op         vec_znx_dft_bytes_of(n, cols, size)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree; cols >= 1, size >= 1
/// ensures    returns the bytes required for a degree-n VecZnxDft with cols columns and size limbs
/// test       test_word_compat_dft_bytes
/// ```
pub trait VecZnxDftBytesOf {
    /// Returns the byte size of a degree-`n` DFT-domain vector with `cols` columns and `size` limbs.
    fn vec_znx_dft_bytes_of(&self, n: usize, cols: usize, size: usize) -> usize;
}

/// Forward DFT of selected limbs of a coefficient-domain vector.
///
/// ```text
/// op         vec_znx_dft_apply(step, offset, res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition idft(res)[res_col,j] = a[a_col,offset + j * step]; other columns of res are unchanged
/// domain     res: a VecZnxDft; a: a dense VecZnx of degree N; step >= 1; offset + j * step fits usize for every 0 <= j < min(res.size(), ceil(a.size() / step))
/// ensures    the selected source limbs are transformed; result limbs whose source index is at least a.size() are zero
/// test       test_vec_znx_dft_apply, test_vec_znx_idft_apply, test_vec_znx_dft_rejects_zero_step
/// ```
pub trait VecZnxDftApply<B: Backend, Rg: Ring = Standard> {
    /// Writes the forward DFT of the limbs of `a` selected by `step` and `offset` into `res`.
    fn vec_znx_dft_apply(
        &self,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Writes the forward DFT of the selected limbs of `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_apply_columns(cols, step, offset, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_dft_apply(step, offset, res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_apply at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_apply on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_apply_columns(
        &self,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Writes the forward DFT of the selected limbs of the columns of `a` from `a_col` on, taken in the order `order`, into
    /// consecutive columns of `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_apply_columns_ordered(step, offset, res, res_col, a, a_col, order)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_dft_apply(step, offset, res, res_col + c, a, a_col + order[c]) for c = 0, 1, ..., order.len() - 1
    /// domain     as for vec_znx_dft_apply at every c; res_col + c < res.cols(), a_col + order[c] < a.cols()
    /// ensures    an empty order changes nothing
    /// fallback   default body: vec_znx_dft_apply on each column in increasing order of c
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_apply_columns_ordered(
        &self,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        order: &[usize],
    );
}

/// Scratch size of the inverse DFT into a big-word vector.
///
/// ```text
/// op         vec_znx_idft_apply_tmp_bytes()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the scratch bytes required by vec_znx_idft_apply, independent of the limb count
/// test       test_vec_znx_idft_apply
/// ```
pub trait VecZnxIdftApplyTmpBytes {
    /// Returns the scratch byte size that [`VecZnxIdftApply`] requires.
    fn vec_znx_idft_apply_tmp_bytes(&self) -> usize;
}

/// Inverse DFT of a DFT-domain vector into a big-word vector.
///
/// ```text
/// op         vec_znx_idft_apply(res, res_col, a, a_col, scratch)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = idft(a)[a_col,j]; other columns of res are unchanged
/// domain     res: a dense VecZnxBig; a: a VecZnxDft of the same degree; a is read, not clobbered
/// requires   scratch >= vec_znx_idft_apply_tmp_bytes()
/// ensures    the selected column is inverse-transformed into big words; result limbs from a.size() onward are zero and a is unchanged
/// test       test_vec_znx_idft_apply
/// ```
pub trait VecZnxIdftApply<B: Backend, Rg: Ring = Standard> {
    /// Writes the inverse DFT of `a` into `res`.
    fn vec_znx_idft_apply(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Writes the inverse DFT of `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_idft_apply_columns(cols, res, res_col, a, a_col, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_idft_apply(res, res_col + c, a, a_col + c, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_idft_apply at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// requires   scratch >= vec_znx_idft_apply_tmp_bytes()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_idft_apply on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_dft_columns
    /// ```
    fn vec_znx_idft_apply_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Scratch size of the inverse DFT fused with normalization.
///
/// ```text
/// op         vec_znx_idft_normalize_tmp_bytes(res_size, a_size)
/// class      support
/// mutation   none
/// domain     res_size, a_size: the destination's and the source's limb counts
/// ensures    returns the scratch bytes required by vec_znx_idft_normalize without a witness or with a sum, for these limb counts
/// test       test_vec_znx_idft_normalize
/// ```
pub trait VecZnxIdftNormalizeTmpBytes {
    /// Returns the budget for [`VecZnxIdftNormalize`] without a witness or with a sum.
    /// For a carry, use [`VecZnxIdftNormalizeCarryTmpBytes`].
    fn vec_znx_idft_normalize_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize;
}

/// Scratch size of the inverse DFT fused with normalization that hands over its carry.
///
/// ```text
/// op         vec_znx_idft_normalize_carry_tmp_bytes(res_size, a_size, quotient_size, remainder_size)
/// class      support
/// mutation   none
/// domain     res_size, a_size: the destination's and the source's limb counts; quotient_size, remainder_size: as vec_znx_big_normalize_carry_tmp_bytes takes them
/// ensures    returns the scratch bytes required by vec_znx_idft_normalize with a witness that takes the carry, for these limb counts
/// test       test_vec_znx_idft_normalize
/// ```
pub trait VecZnxIdftNormalizeCarryTmpBytes {
    /// Returns the scratch byte size that [`VecZnxIdftNormalize`] requires with a carry of these limb counts.
    fn vec_znx_idft_normalize_carry_tmp_bytes(
        &self,
        res_size: usize,
        a_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize;
}

/// Inverse DFT of a DFT-domain vector fused with normalization into a coefficient-domain vector, clobbering the selected source column.
///
/// ```text
/// op         vec_znx_idft_normalize(res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witness, scratch)
/// class      derived
/// mutation   out-of-place
/// definition with s the column of a.size() limbs s[t] = idft(old(a))[a_col,t] + addend_limb(addend,t): res[res_col] = canon([[s]]_a_base2k * 2^res_offset, res_base2k, res_k, res.size()); with a witness Sum(w, w_col), w[w_col,t] = s[t] for 0 <= t < a.size(); with a witness Carry(carry), the columns of carry are what vec_znx_big_normalize writes there for the rounding of s; a[a_col] is unspecified afterwards; columns of res other than res_col, of a other than a_col and of a witness other than those named are unchanged
/// domain     res: a VecZnx; a: a VecZnxDft taken mutably; addend: an optional VecZnx column read at a_base2k; witness: optional, the sum on a VecZnxBig column of a.size() limbs, or the carry on the columns vec_znx_big_normalize takes; all operands have the degree N of the call; res_k <= res.size() * res_base2k; normalization input and radix bounds apply, and those of vec_znx_big_normalize with a carry
/// requires   scratch >= vec_znx_idft_normalize_tmp_bytes(res.size(), a.size()) without a witness or with a sum, and scratch >= vec_znx_idft_normalize_carry_tmp_bytes(res.size(), a.size(), m, R with a remainder and 0 without) with a carry, m and R as vec_znx_big_normalize names them
/// ensures    the inverse-transformed source and the first a.size() limbs of the optional addend are read at a_base2k, scaled by 2^res_offset, rounded once at precision res_k, and represented canonically at res_base2k modulo 1; a sum witness holds the sum that is rounded, limb for limb, as vec_znx_idft_apply then vec_znx_big_add_small_assign leave it; res is the same with and without a witness
/// fallback   inverse-transform into an a.size()-limb VecZnxBig, the column of a sum witness when there is one, add the optional selected column, then normalize with res_offset, with the carry when a witness takes it
/// override   allowed, with vec_znx_idft_normalize_tmp_bytes and vec_znx_idft_normalize_carry_tmp_bytes
/// test       test_vec_znx_idft_normalize, test_vec_znx_idft_normalize_derived
/// ```
pub trait VecZnxIdftNormalize<B: Backend, Rg: Ring = Standard> {
    /// Writes the inverse DFT of the pre-call `a` plus the optional `addend`, scaled by `2^res_offset` and normalized at `res_base2k` and `res_k`, into `res`.
    ///
    /// `witness` receives the sum before its normalization, or the carry of its rounding.
    ///
    /// # Panics
    ///
    /// With a witness, the operation rejects invalid degrees, columns, radices,
    /// precision, witness shapes, inaccessible columns and insufficient scratch
    /// before changing any operand.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, B, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, B, Rg>, usize)>,
        witness: Option<RoundingWitness<'_, B, Rg>>,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Normalizes the inverse DFT of `cols` consecutive columns of `a`, the first ones plus the columns `addend` names, into `res`, each
    /// with the witness of its rank in `witnesses`, which is empty for none.
    ///
    /// ```text
    /// op         vec_znx_idft_normalize_columns(cols, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witnesses, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_idft_normalize(res, res_base2k, res_k, res_offset, res_col + c, a, a_col + c, a_base2k, join(c), witnesses.get(c), scratch) for c = 0, 1, ..., cols - 1, where join(c) = Some((b, r.start + c)) if addend = Some((b, r)) and c < r.len(), and None otherwise
    /// domain     as for vec_znx_idft_normalize at every c; res_col + c < res.cols(), a_col + c < a.cols(); an addend names at most cols columns, all of them in b; witnesses is empty or of cols elements, which overlap no other operand
    /// requires   scratch >= what vec_znx_idft_normalize requires at each c
    /// ensures    cols = 0 changes nothing; the columns read from a are unspecified afterwards
    /// fallback   default body: vec_znx_idft_normalize on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_dft_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, B, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, B, Rg>, Range<usize>)>,
        witnesses: &mut [RoundingWitness<'_, B, Rg>],
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Normalizes the inverse DFT of the products of every pair of `cols` columns into `res`, as a tensor product holds them:
    /// the squares from `diag` and the others from `cross`, each with the witness of its rank in `witnesses`, which is empty
    /// for none.
    ///
    /// ```text
    /// op         vec_znx_idft_normalize_pairs(cols, res, res_base2k, res_k, res_offset, res_col, diag, diag_col, cross, cross_col, a_base2k, witnesses, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_idft_normalize(res, res_base2k, res_k, res_offset, res_col + c, from(c), a_base2k, None, witnesses.get(c), scratch) for every pair (i, j), 0 <= i <= j < cols, of rank c in the order (0,0), (0,1), ..., (1,1), ..., where from(c) = (diag, diag_col + i) if i = j, and (cross, cross_col + r) with r the rank of (i, j) among the pairs i < j otherwise
    /// domain     as for vec_znx_idft_normalize at every pair; res_col + c < res.cols(), diag_col + i < diag.cols(), cross_col + r < cross.cols(); diag.size() = cross.size(); witnesses is empty or of one element per pair, which overlap no other operand
    /// requires   scratch >= what vec_znx_idft_normalize requires at each pair
    /// ensures    cols = 0 changes nothing; the columns read from diag and cross are unspecified afterwards
    /// fallback   default body: the calls of the definition
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_dft_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_idft_normalize_pairs(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        diag: &mut VecZnxDftBackendMut<'_, B, Rg>,
        diag_col: usize,
        cross: &mut VecZnxDftBackendMut<'_, B, Rg>,
        cross_col: usize,
        a_base2k: usize,
        witnesses: &mut [RoundingWitness<'_, B, Rg>],
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Sum of two DFT-domain vectors.
///
/// ```text
/// op         vec_znx_dft_add(res, res_col, a, a_col, b, b_col)
/// class      basis
/// mutation   out-of-place
/// definition idft(res)[res_col,j] = idft(a)[a_col,j] + idft(b)[b_col,j]; other columns of res are unchanged
/// domain     res, a, b: VecZnxDft of the same degree
/// ensures    the selected columns are added limb by limb with zero extension and destination truncation
/// test       test_vec_znx_dft_add
/// ```
pub trait VecZnxDftAdd<B: Backend, Rg: Ring = Standard> {
    /// Writes `a + b` into `res`.
    fn vec_znx_dft_add(
        &self,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place sum of a DFT-domain vector into another.
///
/// ```text
/// op         vec_znx_dft_add_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition idft(res)[res_col,j] = idft(old(res))[res_col,j] + idft(a)[a_col,j]; result limbs from a.size() onward and other columns of res are unchanged
/// domain     res, a: VecZnxDft of the same degree
/// ensures    the selected result column gains the selected source column limb by limb
/// test       test_vec_znx_dft_add_assign
/// ```
pub trait VecZnxDftAddAssign<B: Backend, Rg: Ring = Standard> {
    /// Adds `a` into `res`.
    fn vec_znx_dft_add_assign(
        &self,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Adds `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_add_columns_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_dft_add_assign(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_add_assign at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_add_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    fn vec_znx_dft_add_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Difference of two DFT-domain vectors.
///
/// ```text
/// op         vec_znx_dft_sub(res, res_col, a, a_col, b, b_col)
/// class      basis
/// mutation   out-of-place
/// definition idft(res)[res_col,j] = idft(a)[a_col,j] - idft(b)[b_col,j]; other columns of res are unchanged
/// domain     res, a, b: VecZnxDft of the same degree
/// ensures    the selected columns are subtracted limb by limb with zero extension and destination truncation
/// test       test_vec_znx_dft_sub
/// ```
pub trait VecZnxDftSub<B: Backend, Rg: Ring = Standard> {
    /// Writes `a - b` into `res`.
    fn vec_znx_dft_sub(
        &self,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place difference of two DFT-domain vectors, the destination as the minuend.
///
/// ```text
/// op         vec_znx_dft_sub_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition idft(res)[res_col,j] = idft(old(res))[res_col,j] - idft(a)[a_col,j]; result limbs from a.size() onward and other columns of res are unchanged
/// domain     res, a: VecZnxDft of the same degree
/// ensures    the selected result column loses the selected source column limb by limb
/// test       test_vec_znx_dft_sub_assign
/// ```
pub trait VecZnxDftSubAssign<B: Backend, Rg: Ring = Standard> {
    /// Subtracts `a` from `res`.
    fn vec_znx_dft_sub_assign(
        &self,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Subtracts `cols` consecutive columns of `a` from `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_sub_columns_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_dft_sub_assign(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_sub_assign at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_sub_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    fn vec_znx_dft_sub_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Subtracts the sum of `cols` consecutive columns of `a` from column `res_col` of `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_sum_columns_sub_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   accumulate
    /// definition vec_znx_dft_sub_assign(res, res_col, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_sub_assign at every c; a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_sub_assign of each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    fn vec_znx_dft_sum_columns_sub_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Subtracts both columns of every pair of `cols` consecutive columns of `a` from a column of `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_sub_pairs_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   accumulate
    /// definition for every pair (i, j), 0 <= i < j < cols, of rank c in the order (0,1), (0,2), ..., (1,2), ...: vec_znx_dft_sub_assign(res, res_col + c, a, a_col + i), then vec_znx_dft_sub_assign(res, res_col + c, a, a_col + j)
    /// domain     as for vec_znx_dft_sub_assign at every pair; res_col + c < res.cols(), a_col + j < a.cols()
    /// ensures    cols < 2 changes nothing
    /// fallback   default body: the calls of the definition
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    fn vec_znx_dft_sub_pairs_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// In-place difference of two DFT-domain vectors, the destination as the subtrahend.
///
/// ```text
/// op         vec_znx_dft_sub_negate_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition idft(res)[res_col,j] = idft(a)[a_col,j] - idft(old(res))[res_col,j]; other columns of res are unchanged
/// domain     res, a: VecZnxDft of the same degree
/// ensures    the pre-call selected result column is subtracted from the selected source column; result limbs from a.size() onward are negated
/// test       test_vec_znx_dft_sub_negate_assign
/// ```
pub trait VecZnxDftSubNegateAssign<B: Backend, Rg: Ring = Standard> {
    /// Writes `a - res` into `res`.
    fn vec_znx_dft_sub_negate_assign(
        &self,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Replaces `cols` consecutive columns of `res` by those of `a` minus them.
    ///
    /// ```text
    /// op         vec_znx_dft_sub_negate_columns_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_dft_sub_negate_assign(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_sub_negate_assign at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_sub_negate_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    fn vec_znx_dft_sub_negate_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Copy of selected limbs of a DFT-domain vector.
///
/// ```text
/// op         vec_znx_dft_copy(step, offset, res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition idft(res)[res_col,j] = idft(a)[a_col,offset + j * step]; other columns of res are unchanged
/// domain     res, a: VecZnxDft of the same degree; step >= 1; offset + j * step fits usize for every 0 <= j < min(res.size(), ceil(a.size() / step))
/// ensures    the selected source limbs are copied; result limbs whose source index is at least a.size() are zero
/// test       test_vec_znx_dft_copy, test_vec_znx_dft_rejects_zero_step
/// ```
pub trait VecZnxDftCopy<B: Backend, Rg: Ring = Standard> {
    /// Writes the limbs of `a` selected by `step` and `offset` into `res`.
    fn vec_znx_dft_copy(
        &self,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Copies the selected limbs of `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_copy_columns(cols, step, offset, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_dft_copy(step, offset, res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_copy at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_copy on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_copy_columns(
        &self,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Zeroing of a DFT-domain vector column.
///
/// ```text
/// op         vec_znx_dft_zero(res, res_col)
/// class      basis
/// mutation   out-of-place
/// definition idft(res)[res_col,j] = 0; other columns of res are unchanged
/// domain     res: a VecZnxDft
/// ensures    every limb of the selected result column reads as zero
/// test       test_vec_znx_dft_zero
/// ```
pub trait VecZnxDftZero<B: Backend, Rg: Ring = Standard> {
    /// Zeroes every limb of column `res_col` of `res`.
    fn vec_znx_dft_zero(&self, res: &mut VecZnxDftBackendMut<'_, B, Rg>, res_col: usize);

    /// Zeroes every limb of `cols` consecutive columns of `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_zero_columns(cols, res, res_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_dft_zero(res, res_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_zero at every c; res_col + c < res.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_zero on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    fn vec_znx_dft_zero_columns(&self, cols: usize, res: &mut VecZnxDftBackendMut<'_, B, Rg>, res_col: usize);
}

/// Reusable plan for the DFT-domain automorphism `X -> X^p`.
///
/// ```text
/// op         vec_znx_dft_automorphism_plan(n, p)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree, the degree of the objects the plan is applied to; p odd
/// ensures    returns a reusable plan for the substitution X -> X^p in R_n, of a type serving only operands of ring Rg
/// test       test_vec_znx_dft_automorphism
/// ```
pub trait VecZnxDftAutomorphismPlan<B: Backend, Rg: Ring = Standard> {
    type Plan;

    /// Returns a reusable plan for the substitution `X -> X^p` in `R_n`.
    fn vec_znx_dft_automorphism_plan(&self, n: usize, p: i64) -> Self::Plan;
}

/// Scratch size of the accumulating DFT-domain automorphism.
///
/// ```text
/// op         vec_znx_dft_automorphism_add_with_plan_tmp_bytes(res_size, a_size)
/// class      support
/// mutation   none
/// domain     res_size, a_size: the destination's and the source's limb counts
/// ensures    returns the scratch bytes required by vec_znx_dft_automorphism_add_with_plan for these limb counts
/// test       test_vec_znx_dft_automorphism_add
/// ```
pub trait VecZnxDftAutomorphismAddWithPlanTmpBytes {
    /// Returns the scratch byte size that
    /// [`VecZnxDftAutomorphism::vec_znx_dft_automorphism_add_with_plan`] requires for `res_size` and `a_size` limbs.
    fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize;
}

/// Automorphism `X -> X^p` of a DFT-domain vector, applied from a prepared plan.
///
/// ```text
/// op         vec_znx_dft_automorphism_with_plan(plan, res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition idft(res)[res_col,j] = sigma_plan.p(idft(a)[a_col,j]) in R_N; other columns of res are unchanged
/// domain     res, a: VecZnxDft of degree N; plan: built by vec_znx_dft_automorphism_plan on the ring of res and a, for this degree and an odd exponent
/// ensures    the planned substitution is applied to the selected source column limb by limb; result limbs from a.size() onward are zero
/// test       test_vec_znx_dft_automorphism
/// ```
pub trait VecZnxDftAutomorphism<B: Backend, Rg: Ring = Standard>: VecZnxDftAutomorphismPlan<B, Rg> {
    /// Writes the substitution of `plan` applied to `a` into `res`.
    fn vec_znx_dft_automorphism_with_plan(
        &self,
        plan: &Self::Plan,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Writes the substitution of `plan` applied to `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_automorphism_columns_with_plan(cols, plan, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_dft_automorphism_with_plan(plan, res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_automorphism_with_plan at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_automorphism_with_plan on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_dft_columns
    /// ```
    fn vec_znx_dft_automorphism_columns_with_plan(
        &self,
        cols: usize,
        plan: &Self::Plan,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Adds the substitution of `plan` applied to `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_automorphism_add_with_plan(plan, res, res_col, a, a_col, scratch)
    /// class      derived
    /// mutation   accumulate
    /// definition idft(res)[res_col,j] = idft(old(res))[res_col,j] + sigma_plan.p(idft(a)[a_col,j]) in R_N; result limbs from a.size() onward and other columns of res are unchanged
    /// domain     res, a: VecZnxDft of degree N; plan: built by vec_znx_dft_automorphism_plan on the ring of res and a, for this degree and an odd exponent
    /// requires   scratch >= vec_znx_dft_automorphism_add_with_plan_tmp_bytes(res.size(), a.size())
    /// ensures    the selected result column gains the planned substitution of the selected source column limb by limb
    /// fallback   apply the plan into a one-column VecZnxDft with min(res.size(), a.size()) limbs, then add its column 0 into res[res_col]
    /// override   allowed, with vec_znx_dft_automorphism_add_with_plan_tmp_bytes
    /// test       test_vec_znx_dft_automorphism_add, test_vec_znx_dft_automorphism_add_with_plan_derived
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_automorphism_add_with_plan(
        &self,
        plan: &Self::Plan,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Adds the substitution of `plan` applied to `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_automorphism_columns_add_with_plan(cols, plan, res, res_col, a, a_col, scratch)
    /// class      derived
    /// mutation   accumulate
    /// definition vec_znx_dft_automorphism_add_with_plan(plan, res, res_col + c, a, a_col + c, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_dft_automorphism_add_with_plan at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// requires   scratch >= vec_znx_dft_automorphism_add_with_plan_tmp_bytes(res.size(), a.size())
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_dft_automorphism_add_with_plan on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_dft_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_dft_automorphism_columns_add_with_plan(
        &self,
        cols: usize,
        plan: &Self::Plan,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Writes the automorphism `X -> X^p` of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_dft_automorphism(p, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition idft(res)[res_col,j] = sigma_p(idft(a)[a_col,j]) in R_N; other columns of res are unchanged
    /// domain     res, a: VecZnxDft of degree N; p odd
    /// ensures    the substitution X -> X^p is applied to the selected source column limb by limb; result limbs from a.size() onward are zero
    /// fallback   build the plan for p, apply it, then drop it
    /// override   allowed, scratch-free
    /// test       test_vec_znx_dft_automorphism, test_vec_znx_dft_automorphism_derived
    /// ```
    fn vec_znx_dft_automorphism(
        &self,
        p: i64,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}
