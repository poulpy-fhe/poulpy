use crate::{
    layouts::{
        Backend, ConjugateInvariant, Ring, ScalarZnxBackendRef, ScratchArena, Standard, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxToBackendMut,
    },
    sampling::Noise,
    source::{PrivateSeed, Source},
};

/// Scratch requirement of the normalization operations.
///
/// ```text
/// op         vec_znx_normalize_tmp_bytes()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the scratch bytes vec_znx_normalize and vec_znx_normalize_assign require, independently of operand limb counts
/// test       test_vec_znx_normalize
/// ```
pub trait VecZnxNormalizeTmpBytes {
    /// Returns the scratch byte count the normalization operations require.
    fn vec_znx_normalize_tmp_bytes(&self) -> usize;
}

/// Zeroing of one column of a vector.
///
/// ```text
/// op         vec_znx_zero(res, res_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = 0; the other columns of res are untouched
/// domain     res: a VecZnx or a window of one; res_col < res.cols()
/// ensures    every limb of res[res_col] is zero; the other columns are untouched
/// test       test_vec_znx_zero_matches_wrapper, test_vec_znx_window_ops
/// ```
pub trait VecZnxZero<B: Backend, Rg: Ring = Standard> {
    /// Writes zero into every limb of `res[res_col]`.
    fn vec_znx_zero(&self, res: &mut VecZnxBackendMut<'_, B, Rg>, res_col: usize);

    /// Zeroes every limb of `cols` consecutive columns of `res`.
    ///
    /// ```text
    /// op         vec_znx_zero_columns(cols, res, res_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_zero(res, res_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_zero at every c; res_col + c < res.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_zero on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_columns
    /// ```
    fn vec_znx_zero_columns(&self, cols: usize, res: &mut VecZnxBackendMut<'_, B, Rg>, res_col: usize);
}

/// Normalization of a column at a destination radix and precision, with a power-of-two offset.
///
/// ```text
/// op         vec_znx_normalize(res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, scratch)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col] = canon([[a[a_col]]]_a_base2k * 2^res_offset, res_base2k, res_k, res.size()); the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, read at res_base2k and a_base2k; both radix widths in 1..=62; res_k <= res.size() * res_base2k; every input digit in [-2^62, 2^62]
/// requires   scratch >= vec_znx_normalize_tmp_bytes()
/// ensures    res[res_col] is canonical at radix res_base2k and precision res_k and congruent modulo 1 to rnd([[a[a_col]]]_a_base2k * 2^res_offset, res_k); every limb of the selected column is written
/// test       test_vec_znx_normalize, test_vec_znx_window_normalize_ops
/// ```
pub trait VecZnxNormalize<B: Backend, Rg: Ring = Standard> {
    #[allow(clippy::too_many_arguments)]
    /// Writes `a[a_col]`, scaled by `2^res_offset` and normalized at `res_base2k` and `res_k`, into `res[res_col]`.
    fn vec_znx_normalize(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_base2k: usize,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Normalizes `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_normalize_columns(cols, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_normalize(res, res_base2k, res_k, res_offset, res_col + c, a, a_base2k, a_col + c, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_normalize at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// requires   scratch >= vec_znx_normalize_tmp_bytes()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_normalize on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_normalize_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_base2k: usize,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Scratch size of the gadget digit layout.
///
/// ```text
/// op         vec_znx_gadget_decompose_tmp_bytes()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the scratch bytes vec_znx_gadget_decompose requires, independently of operand limb counts
/// test       test_vec_znx_gadget_decompose
/// ```
pub trait VecZnxGadgetDecomposeTmpBytes {
    /// Returns the scratch byte count the gadget digit layout requires.
    fn vec_znx_gadget_decompose_tmp_bytes(&self) -> usize;
}

/// Gadget digit layout of a column, for a gadget product with digits of `k_digit` bits.
///
/// ```text
/// op         vec_znx_gadget_decompose(res, res_col, a, a_col, base2k, k_digit, scratch)
/// class      basis
/// mutation   out-of-place
/// definition with R = ceil(k_digit / base2k), w = k_digit - (R - 1) * base2k and dnum = res.size() / R, let
///            X = 2^(dnum * k_digit) * rnd([[a[a_col]]]_base2k, dnum * k_digit), an integer. For q from dnum - 1
///            down to 0, d_q = X - 2^k_digit * floor((X + 2^(k_digit - 1)) / 2^k_digit) and X becomes
///            (X - d_q) / 2^k_digit; the X left after q = 0 is dropped, so d_0 is the most significant digit.
///            Digit d_q fills limbs q * R .. q * R + R of res[res_col], most significant first: starting from
///            D = d_q, for t from 0 to R - 2, limb q * R + R - 1 - t is c_t = D - 2^base2k * floor((D + 2^(base2k - 1))
///            / 2^base2k) and D becomes (D - c_t) / 2^base2k, then limb q * R is the D left. The other columns of
///            res are untouched
/// domain     res, a: VecZnx or windows of one, of equal degree, both read at radix base2k in 1..=62; k_digit > 0;
///            res.size() a nonzero multiple of R; every input digit in [-2^61, 2^61]
/// requires   scratch >= vec_znx_gadget_decompose_tmp_bytes()
/// ensures    every d_q is in [-2^(k_digit - 1), 2^(k_digit - 1)), limbs q * R + 1 .. q * R + R are in
///            [-2^(base2k - 1), 2^(base2k - 1)) and limb q * R is in [-2^(w - 1), 2^(w - 1)];
///            sum over q < dnum, t < R of res[res_col, q * R + R - 1 - t] * 2^(t * base2k - (q + 1) * k_digit) is
///            congruent to rnd([[a[a_col]]]_base2k, dnum * k_digit) modulo 1; every limb of the selected column is
///            written. When base2k divides k_digit, res[res_col] is canon([[a[a_col]]]_base2k, base2k, dnum * k_digit,
///            res.size()) except at a block whose top limb there is -2^(base2k - 1) over a negative lower part: that
///            top limb is +2^(base2k - 1) instead and the block above receives one less
/// test       test_vec_znx_gadget_decompose
/// ```
pub trait VecZnxGadgetDecompose<B: Backend, Rg: Ring = Standard> {
    /// Writes the digits of `a[a_col]` for `k_digit`-bit gadget rows into `res[res_col]`.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_gadget_decompose(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Decomposes `cols` consecutive columns of `a` into the gadget digits of `res`.
    ///
    /// ```text
    /// op         vec_znx_gadget_decompose_columns(cols, res, res_col, a, a_col, base2k, k_digit, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_gadget_decompose(res, res_col + c, a, a_col + c, base2k, k_digit, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_gadget_decompose at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// requires   scratch >= vec_znx_gadget_decompose_tmp_bytes()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_gadget_decompose on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_gadget_decompose_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        base2k: usize,
        k_digit: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// In-place normalization of a column at a radix and precision, with a power-of-two offset.
///
/// ```text
/// op         vec_znx_normalize_assign(base2k, k, a_offset, a, a_col, scratch)
/// class      variant
/// mutation   in-place
/// definition a[a_col] = canon([[old(a)[a_col]]]_base2k * 2^a_offset, base2k, k, a.size()); the other columns of a are untouched
/// domain     a: a VecZnx or a window of one, read at base2k; base2k in 1..=62; every input digit in [-2^62, 2^62]; k <= a.size() * base2k; a_offset <= 0; a_offset != 0 requires k == a.size() * base2k
/// requires   scratch >= vec_znx_normalize_tmp_bytes()
/// ensures    a[a_col] is canonical at radix base2k and precision k and congruent modulo 1 to rnd([[old(a)[a_col]]]_base2k * 2^a_offset, k)
/// fallback   none; required
/// override   required
/// test       test_vec_znx_normalize_assign, test_vec_znx_window_normalize_ops
/// ```
pub trait VecZnxNormalizeAssign<B: Backend, Rg: Ring = Standard> {
    /// Replaces `a[a_col]` with its value scaled by `2^a_offset` and normalized at `base2k` and `k`.
    fn vec_znx_normalize_assign(
        &self,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Normalizes `cols` consecutive columns of `a` in place.
    ///
    /// ```text
    /// op         vec_znx_normalize_columns_assign(cols, base2k, k, a_offset, a, a_col, scratch)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_normalize_assign(base2k, k, a_offset, a, a_col + c, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_normalize_assign at every c; a_col + c < a.cols()
    /// requires   scratch >= vec_znx_normalize_tmp_bytes()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_normalize_assign on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_normalize_columns_assign(
        &self,
        cols: usize,
        base2k: usize,
        k: usize,
        a_offset: i64,
        a: &mut VecZnxBackendMut<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Limbwise sum of two columns.
///
/// ```text
/// op         vec_znx_add(res, res_col, a, a_col, b, b_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j] + b[b_col,j]; the other columns of res are untouched
/// domain     res, a, b: VecZnx or windows of one, read at one shared base2k
/// ensures    res[res_col] = a[a_col] + b[b_col] limb by limb; operands shorter than res are zero-extended, every limb of res is written, and the digits are not renormalized
/// embed      a and b are the embedding slots: a dense degree-n operand, n dividing N, stands for switch_ring_{n->N} of itself; a window in these slots has the width of res
/// test       test_vec_znx_add_matches_reference, test_vec_znx_window_ops, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxAdd<B: Backend, Rg: Ring = Standard> {
    /// Writes the sum of `a[a_col]` and `b[b_col]` into `res[res_col]`.
    fn vec_znx_add(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place limbwise addition of a column.
///
/// ```text
/// op         vec_znx_add_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = old(res)[res_col,j] + a[a_col,j]; limbs from a.size() onward and the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, read at one shared base2k
/// ensures    res[res_col] gains a[a_col] limb by limb; limbs of res past a.size() are untouched; the digits are not renormalized
/// embed      a is the embedding slot, as for vec_znx_add
/// test       test_vec_znx_add_assign, test_vec_znx_add_assign_matches_wrapper, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxAddAssign<B: Backend, Rg: Ring = Standard> {
    /// Adds `a[a_col]` into `res[res_col]`.
    fn vec_znx_add_assign(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Adds `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_add_columns_assign(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_add_assign(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_add_assign at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_add_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_columns
    /// ```
    fn vec_znx_add_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Addition of a scalar polynomial into one limb of a column.
///
/// ```text
/// op         vec_znx_add_scalar_assign(res, res_col, res_limb, a, a_col)
/// class      derived
/// mutation   accumulate
/// definition res[res_col,res_limb] = old(res)[res_col,res_limb] + a[a_col]; all other limbs and columns of res are untouched
/// domain     res: a VecZnx; res_limb < res.size(); a: a ScalarZnx of degree N
/// ensures    limb res_limb of res[res_col] gains the coefficients of a[a_col]; every other limb of res is untouched; the digits are not renormalized
/// fallback   default body: add_assign on the one-limb window of res, with a read as a one-limb VecZnx
/// override   allowed, scratch-free
/// test       test_vec_znx_add_scalar_assign, test_vec_znx_add_scalar_assign_derived
/// ```
pub trait VecZnxAddScalarAssign<B: Backend, Rg: Ring = Standard> {
    /// Adds `a[a_col]` into limb `res_limb` of `res[res_col]`.
    fn vec_znx_add_scalar_assign(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        res_limb: usize,
        a: &ScalarZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Limbwise difference of two columns.
///
/// ```text
/// op         vec_znx_sub(res, res_col, a, a_col, b, b_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j] - b[b_col,j]; the other columns of res are untouched
/// domain     res, a, b: VecZnx or windows of one, read at one shared base2k
/// ensures    res[res_col] = a[a_col] - b[b_col] limb by limb; operands shorter than res are zero-extended, every limb of res is written, and the digits are not renormalized
/// embed      a and b are the embedding slots, as for vec_znx_add
/// test       test_vec_znx_sub, test_vec_znx_window_ops, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxSub<B: Backend, Rg: Ring = Standard> {
    /// Writes the difference of `a[a_col]` and `b[b_col]` into `res[res_col]`.
    fn vec_znx_sub(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place limbwise subtraction of a column.
///
/// ```text
/// op         vec_znx_sub_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = old(res)[res_col,j] - a[a_col,j]; limbs from a.size() onward and the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, read at one shared base2k
/// ensures    res[res_col] loses a[a_col] limb by limb; limbs from a.size() onward are untouched; the digits are not renormalized
/// embed      a is the embedding slot, as for vec_znx_add
/// test       test_vec_znx_sub_assign, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxSubAssign<B: Backend, Rg: Ring = Standard> {
    /// Subtracts `a[a_col]` from `res[res_col]`.
    fn vec_znx_sub_assign(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// In-place limbwise subtraction of the destination from a column.
///
/// ```text
/// op         vec_znx_sub_negate_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = a[a_col,j] - old(res)[res_col,j]; the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, read at one shared base2k
/// ensures    res[res_col] holds a[a_col] minus its pre-call value limb by limb; limbs from a.size() onward are negated in place; the digits are not renormalized
/// embed      a is the embedding slot, as for vec_znx_add
/// test       test_vec_znx_sub_negate_assign, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxSubNegateAssign<B: Backend, Rg: Ring = Standard> {
    /// Replaces `res[res_col]` with `a[a_col]` minus its pre-call value.
    fn vec_znx_sub_negate_assign(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Limbwise negation of a column.
///
/// ```text
/// op         vec_znx_negate(res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = -a[a_col,j]; the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one
/// ensures    res[res_col] = -a[a_col] limb by limb; limbs of res past a.size() are zero
/// test       test_vec_znx_negate, test_vec_znx_negate_matches_wrapper
/// ```
pub trait VecZnxNegate<B: Backend, Rg: Ring = Standard> {
    /// Writes the negation of `a[a_col]` into `res[res_col]`.
    fn vec_znx_negate(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// In-place limbwise negation of a column.
///
/// ```text
/// op         vec_znx_negate_assign(a, a_col)
/// class      variant
/// mutation   in-place
/// definition a[a_col,j] = -old(a)[a_col,j]; the other columns of a are untouched
/// domain     a: a VecZnx or a window of one
/// ensures    every limb of a[a_col] is negated in place
/// test       test_vec_znx_negate_assign, test_vec_znx_negate_assign_matches_wrapper
/// ```
pub trait VecZnxNegateAssign<B: Backend, Rg: Ring = Standard> {
    /// Negates every limb of `a[a_col]` in place.
    fn vec_znx_negate_assign(&self, a: &mut VecZnxBackendMut<'_, B, Rg>, a_col: usize);
}

/// Scratch requirement of the left-shift operations.
///
/// ```text
/// op         vec_znx_lsh_tmp_bytes(res_size)
/// class      support
/// mutation   none
/// domain     res_size: the destination's limb count
/// ensures    returns sufficient scratch bytes for vec_znx_lsh, vec_znx_lsh_add, vec_znx_lsh_sub and vec_znx_lsh_assign on a res_size-limb destination
/// test       test_vec_znx_lsh
/// ```
pub trait VecZnxLshTmpBytes {
    /// Returns the scratch byte count the left-shift operations require on a destination of `res_size` limbs.
    fn vec_znx_lsh_tmp_bytes(&self, res_size: usize) -> usize;
}

/// Left shift of a column by a power of two, normalized into the destination.
///
/// ```text
/// op         vec_znx_lsh(base2k, k, res, res_col, a, a_col, scratch)
/// class      derived
/// mutation   out-of-place
/// definition res[res_col] = canon([[a[a_col]]]_base2k * 2^k, base2k, res.size() * base2k, res.size()); the other columns of res are untouched
/// domain     res, a: VecZnx or windows of equal visible degree, read at base2k; base2k in 1..=62; every digit of a in [-2^62, 2^62]
/// requires   scratch >= vec_znx_lsh_tmp_bytes(res.size())
/// ensures    res[res_col] is canonical at radix base2k and precision res.size() * base2k and congruent modulo 1 to rnd([[a[a_col]]]_base2k * 2^k, res.size() * base2k)
/// fallback   default body: normalization with offset = +k
/// override   allowed, with vec_znx_lsh_tmp_bytes
/// test       test_vec_znx_lsh, test_vec_znx_lsh_derived
/// ```
pub trait VecZnxLsh<B: Backend, Rg: Ring = Standard> {
    /// Writes `a[a_col]` shifted up by `k` bits and normalized at `base2k` into `res[res_col]`.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_lsh(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Accumulation of a left-shifted column into a destination.
///
/// ```text
/// op         vec_znx_lsh_add(base2k, k, res, res_col, a, a_col, scratch)
/// class      derived
/// mutation   accumulate
/// definition res[res_col,j] = old(res)[res_col,j] + canon([[a[a_col]]]_base2k * 2^k, base2k, res.size() * base2k, res.size())[j]; the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, read at base2k; base2k in 1..=62; every digit of a in [-2^62, 2^62]
/// requires   scratch >= vec_znx_lsh_tmp_bytes(res.size())
/// ensures    res[res_col] gains the canonical vec_znx_lsh of a[a_col] on a res.size()-limb destination; the result is not renormalized
/// fallback   default body: shift into a res.size()-limb temporary of a's degree, then add_assign
/// override   allowed, with vec_znx_lsh_tmp_bytes
/// embed      a is the embedding slot, as for vec_znx_add_assign
/// test       test_vec_znx_lsh_add_derived, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxLshAdd<B: Backend, Rg: Ring = Standard> {
    /// Adds `a[a_col]`, shifted up by `k` bits and normalized at `base2k`, into `res[res_col]`.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_lsh_add(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Scratch requirement of the right-shift operations.
///
/// ```text
/// op         vec_znx_rsh_tmp_bytes(res_size)
/// class      support
/// mutation   none
/// domain     res_size: the destination's limb count
/// ensures    returns sufficient scratch bytes for vec_znx_rsh, vec_znx_rsh_add, vec_znx_rsh_sub and vec_znx_rsh_assign on a res_size-limb destination
/// test       test_vec_znx_rsh
/// ```
pub trait VecZnxRshTmpBytes {
    /// Returns the scratch byte count the right-shift operations require on a destination of `res_size` limbs.
    fn vec_znx_rsh_tmp_bytes(&self, res_size: usize) -> usize;
}

/// Right shift of a column by a power of two, normalized into the destination.
///
/// ```text
/// op         vec_znx_rsh(base2k, k, res, res_col, a, a_col, scratch)
/// class      derived
/// mutation   out-of-place
/// definition res[res_col] = canon([[a[a_col]]]_base2k / 2^k, base2k, res.size() * base2k, res.size()); the other columns of res are untouched
/// domain     res, a: VecZnx or windows of equal visible degree, read at base2k; base2k in 1..=62; every digit of a in [-2^62, 2^62]
/// requires   scratch >= vec_znx_rsh_tmp_bytes(res.size())
/// ensures    res[res_col] is canonical at radix base2k and precision res.size() * base2k and congruent modulo 1 to rnd([[a[a_col]]]_base2k / 2^k, res.size() * base2k)
/// fallback   default body: normalization with offset = -k
/// override   allowed, with vec_znx_rsh_tmp_bytes
/// test       test_vec_znx_rsh, test_vec_znx_rsh_derived
/// ```
pub trait VecZnxRsh<B: Backend, Rg: Ring = Standard> {
    /// Writes `a[a_col]` shifted down by `k` bits and normalized at `base2k` into `res[res_col]`.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_rsh(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Shifts `cols` consecutive columns of `a` right by `k` bits into `res`.
    ///
    /// ```text
    /// op         vec_znx_rsh_columns(cols, base2k, k, res, res_col, a, a_col, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_rsh(base2k, k, res, res_col + c, a, a_col + c, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_rsh at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// requires   scratch >= vec_znx_rsh_tmp_bytes(res.size())
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_rsh on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_rsh_columns(
        &self,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Accumulation of a right-shifted column into a destination.
///
/// ```text
/// op         vec_znx_rsh_add(base2k, k, res, res_col, a, a_col, scratch)
/// class      derived
/// mutation   accumulate
/// definition res[res_col,j] = old(res)[res_col,j] + canon([[a[a_col]]]_base2k / 2^k, base2k, res.size() * base2k, res.size())[j]; the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, read at base2k; base2k in 1..=62; every digit of a in [-2^62, 2^62]
/// requires   scratch >= vec_znx_rsh_tmp_bytes(res.size())
/// ensures    res[res_col] gains the canonical vec_znx_rsh of a[a_col] on a res.size()-limb destination; the result is not renormalized
/// fallback   default body: shift into a res.size()-limb temporary of a's degree, then add_assign
/// override   allowed, with vec_znx_rsh_tmp_bytes
/// embed      a is the embedding slot, as for vec_znx_add_assign
/// test       test_vec_znx_rsh_add_derived, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxRshAdd<B: Backend, Rg: Ring = Standard> {
    /// Adds `a[a_col]`, shifted down by `k` bits and normalized at `base2k`, into `res[res_col]`.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_rsh_add(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Subtraction of a left-shifted column from a destination.
///
/// ```text
/// op         vec_znx_lsh_sub(base2k, k, res, res_col, a, a_col, scratch)
/// class      derived
/// mutation   accumulate
/// definition res[res_col,j] = old(res)[res_col,j] - canon([[a[a_col]]]_base2k * 2^k, base2k, res.size() * base2k, res.size())[j]; the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, read at base2k; base2k in 1..=62; every digit of a in [-2^62, 2^62]
/// requires   scratch >= vec_znx_lsh_tmp_bytes(res.size())
/// ensures    res[res_col] loses the canonical vec_znx_lsh of a[a_col] on a res.size()-limb destination; the result is not renormalized
/// fallback   default body: shift into a res.size()-limb temporary of a's degree, then sub_assign
/// override   allowed, with vec_znx_lsh_tmp_bytes
/// embed      a is the embedding slot, as for vec_znx_sub_assign
/// test       test_vec_znx_lsh_sub_derived, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxLshSub<B: Backend, Rg: Ring = Standard> {
    /// Subtracts `a[a_col]`, shifted up by `k` bits and normalized at `base2k`, from `res[res_col]`.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_lsh_sub(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Subtraction of a right-shifted column from a destination.
///
/// ```text
/// op         vec_znx_rsh_sub(base2k, k, res, res_col, a, a_col, scratch)
/// class      derived
/// mutation   accumulate
/// definition res[res_col,j] = old(res)[res_col,j] - canon([[a[a_col]]]_base2k / 2^k, base2k, res.size() * base2k, res.size())[j]; the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, read at base2k; base2k in 1..=62; every digit of a in [-2^62, 2^62]
/// requires   scratch >= vec_znx_rsh_tmp_bytes(res.size())
/// ensures    res[res_col] loses the canonical vec_znx_rsh of a[a_col] on a res.size()-limb destination; the result is not renormalized
/// fallback   default body: shift into a res.size()-limb temporary of a's degree, then sub_assign
/// override   allowed, with vec_znx_rsh_tmp_bytes
/// embed      a is the embedding slot, as for vec_znx_sub_assign
/// test       test_vec_znx_rsh_sub_derived, test_vec_znx_embed_add_sub
/// ```
pub trait VecZnxRshSub<B: Backend, Rg: Ring = Standard> {
    /// Subtracts `a[a_col]`, shifted down by `k` bits and normalized at `base2k`, from `res[res_col]`.
    #[allow(clippy::too_many_arguments)]
    fn vec_znx_rsh_sub(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// In-place left shift of a column by a power of two, normalized at its own width.
///
/// ```text
/// op         vec_znx_lsh_assign(base2k, k, a, a_col, scratch)
/// class      derived
/// mutation   in-place
/// definition a[a_col] = canon([[old(a)[a_col]]]_base2k * 2^k, base2k, a.size() * base2k, a.size()); the other columns of a are untouched
/// domain     a: a VecZnx or a window of one, read at base2k; base2k in 1..=62; every input digit in [-2^62, 2^62]
/// requires   scratch >= vec_znx_lsh_tmp_bytes(a.size())
/// ensures    a[a_col] is canonical at radix base2k and precision a.size() * base2k and congruent modulo 1 to rnd([[old(a)[a_col]]]_base2k * 2^k, a.size() * base2k); the other columns are untouched
/// fallback   default body: shift into an a.size()-limb temporary, then copy back
/// override   allowed, with vec_znx_lsh_tmp_bytes
/// test       test_vec_znx_lsh_assign, test_vec_znx_lsh_assign_derived
/// ```
pub trait VecZnxLshAssign<B: Backend, Rg: Ring = Standard> {
    /// Replaces `a[a_col]` with its value shifted up by `k` bits and normalized at `base2k`.
    fn vec_znx_lsh_assign(
        &self,
        base2k: usize,
        k: usize,
        a: &mut VecZnxBackendMut<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// In-place right shift of a column by a power of two, normalized at its own width.
///
/// ```text
/// op         vec_znx_rsh_assign(base2k, k, a, a_col, scratch)
/// class      derived
/// mutation   in-place
/// definition a[a_col] = canon([[old(a)[a_col]]]_base2k / 2^k, base2k, a.size() * base2k, a.size()); the other columns of a are untouched
/// domain     a: a VecZnx or a window of one, read at base2k; base2k in 1..=62; every input digit in [-2^62, 2^62]
/// requires   scratch >= vec_znx_rsh_tmp_bytes(a.size())
/// ensures    a[a_col] is canonical at radix base2k and precision a.size() * base2k and congruent modulo 1 to rnd([[old(a)[a_col]]]_base2k / 2^k, a.size() * base2k); the other columns are untouched
/// fallback   default body: in-place normalization with offset = -k
/// override   allowed, with vec_znx_rsh_tmp_bytes
/// test       test_vec_znx_rsh_assign, test_vec_znx_rsh_assign_derived
/// ```
pub trait VecZnxRshAssign<B: Backend, Rg: Ring = Standard> {
    /// Replaces `a[a_col]` with its value shifted down by `k` bits and normalized at `base2k`.
    fn vec_znx_rsh_assign(
        &self,
        base2k: usize,
        k: usize,
        a: &mut VecZnxBackendMut<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Multiplication of a column by a power of `X` in the ring.
///
/// ```text
/// op         vec_znx_rotate(p, res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = X^p * a[a_col,j] in R_N; the other columns of res are untouched
/// domain     standard ring; res, a: dense VecZnx of degree N; windows are rejected
/// ensures    res[res_col] = X^p * a[a_col] in Z[X]/(X^N + 1), limb by limb, p taken modulo 2N; limbs of res past a.size() are zero
/// test       test_vec_znx_rotate
/// ```
pub trait VecZnxRotate<B: Backend> {
    /// Writes `X^p` times `a[a_col]` into `res[res_col]`.
    fn vec_znx_rotate(
        &self,
        p: i64,
        res: &mut VecZnxBackendMut<'_, B>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B>,
        a_col: usize,
    );
}

/// Scratch requirement of the in-place rotation.
///
/// ```text
/// op         vec_znx_rotate_assign_tmp_bytes()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the scratch bytes vec_znx_rotate_assign needs, one ring element wide and independent of the limb count
/// test       test_vec_znx_rotate_assign
/// ```
pub trait VecZnxRotateAssignTmpBytes {
    /// Returns the scratch byte count the in-place rotation requires.
    fn vec_znx_rotate_assign_tmp_bytes(&self) -> usize;
}

/// In-place multiplication of a column by a power of `X` in the ring.
///
/// ```text
/// op         vec_znx_rotate_assign(p, a, a_col, scratch)
/// class      variant
/// mutation   in-place
/// definition a[a_col,j] = X^p * old(a)[a_col,j] in R_N; the other columns of a are untouched
/// domain     standard ring; a: a dense VecZnx of degree N
/// requires   scratch >= vec_znx_rotate_assign_tmp_bytes()
/// ensures    each limb of a[a_col] is X^p times its pre-call value in R_N; the other columns are untouched
/// fallback   none; required
/// override   required
/// test       test_vec_znx_rotate_assign
/// ```
pub trait VecZnxRotateAssign<B: Backend> {
    /// Multiplies every limb of `a[a_col]` by `X^p` in place.
    fn vec_znx_rotate_assign(&self, p: i64, a: &mut VecZnxBackendMut<'_, B>, a_col: usize, scratch: &mut ScratchArena<'_, B>);
}

/// Substitution `X -> X^k` on a column.
///
/// ```text
/// op         vec_znx_automorphism(k, res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = sigma_k(a[a_col,j]) in R_N; the other columns of res are untouched
/// domain     res, a: dense VecZnx of degree N; k odd
/// ensures    each limb of res[res_col] is the image of a[a_col] under X -> X^k; limbs of res past a.size() are zero
/// test       test_vec_znx_automorphism
/// ```
pub trait VecZnxAutomorphism<B: Backend, Rg: Ring = Standard> {
    /// Writes the image of `a[a_col]` under `X -> X^k` into `res[res_col]`.
    fn vec_znx_automorphism(
        &self,
        k: i64,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Writes the automorphism `X -> X^p` of `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_automorphism_columns(cols, k, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_automorphism(k, res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_automorphism at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_automorphism on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_columns
    /// ```
    fn vec_znx_automorphism_columns(
        &self,
        cols: usize,
        k: i64,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Scratch requirement of the in-place automorphism.
///
/// ```text
/// op         vec_znx_automorphism_assign_tmp_bytes()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the scratch bytes vec_znx_automorphism_assign needs, one ring element wide and independent of the limb count
/// test       test_vec_znx_automorphism_assign
/// ```
pub trait VecZnxAutomorphismAssignTmpBytes {
    /// Returns the scratch byte count the in-place automorphism requires.
    fn vec_znx_automorphism_assign_tmp_bytes(&self) -> usize;
}

/// In-place substitution `X -> X^k` on a column.
///
/// ```text
/// op         vec_znx_automorphism_assign(k, res, res_col, scratch)
/// class      variant
/// mutation   in-place
/// definition res[res_col,j] = sigma_k(old(res)[res_col,j]) in R_N; the other columns of res are untouched
/// domain     res: a dense VecZnx of degree N; k odd
/// requires   scratch >= vec_znx_automorphism_assign_tmp_bytes()
/// ensures    each limb of res[res_col] is the image of its pre-call value under X -> X^k; the other columns are untouched
/// fallback   none; required
/// override   required
/// test       test_vec_znx_automorphism_assign
/// ```
pub trait VecZnxAutomorphismAssign<B: Backend, Rg: Ring = Standard> {
    /// Replaces `res[res_col]` with its image under `X -> X^k`.
    fn vec_znx_automorphism_assign(
        &self,
        k: i64,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );

    /// Applies the automorphism `X -> X^p` to `cols` consecutive columns in place.
    ///
    /// ```text
    /// op         vec_znx_automorphism_columns_assign(cols, k, res, res_col, scratch)
    /// class      derived
    /// mutation   in-place
    /// definition vec_znx_automorphism_assign(k, res, res_col + c, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_automorphism_assign at every c; res_col + c < res.cols()
    /// requires   scratch >= vec_znx_automorphism_assign_tmp_bytes()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_automorphism_assign on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_vec_znx_columns
    /// ```
    fn vec_znx_automorphism_columns_assign(
        &self,
        cols: usize,
        k: i64,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Multiplication of a column by `X^p - 1` in the ring.
///
/// ```text
/// op         vec_znx_mul_xp_minus_one(p, res, res_col, a, a_col)
/// class      derived
/// mutation   out-of-place
/// definition res[res_col,j] = (X^p - 1) * a[a_col,j] in R_N; the other columns of res are untouched
/// domain     standard ring; res, a: dense VecZnx of degree N
/// ensures    res[res_col] = (X^p - 1) * a[a_col] in Z[X]/(X^N + 1), limb by limb; the digits are not renormalized
/// fallback   default body: rotate into res, then subtract the unrotated operand in place
/// override   allowed, scratch-free
/// test       test_vec_znx_mul_xp_minus_one, test_vec_znx_mul_xp_minus_one_derived
/// ```
pub trait VecZnxMulXpMinusOne<B: Backend> {
    /// Writes `X^p - 1` times `a[a_col]` into `res[res_col]`.
    fn vec_znx_mul_xp_minus_one(
        &self,
        p: i64,
        res: &mut VecZnxBackendMut<'_, B>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B>,
        a_col: usize,
    );
}

/// Scratch requirement of the in-place multiplication by `X^p - 1`.
///
/// ```text
/// op         vec_znx_mul_xp_minus_one_assign_tmp_bytes(size)
/// class      support
/// mutation   none
/// domain     size: the destination's limb count
/// ensures    returns sufficient scratch bytes for vec_znx_mul_xp_minus_one_assign on a size-limb destination
/// test       test_vec_znx_mul_xp_minus_one_assign
/// ```
pub trait VecZnxMulXpMinusOneAssignTmpBytes {
    /// Returns the scratch byte count the in-place multiplication by `X^p - 1` requires on a destination of `size` limbs.
    fn vec_znx_mul_xp_minus_one_assign_tmp_bytes(&self, size: usize) -> usize;
}

/// In-place multiplication of a column by `X^p - 1` in the ring.
///
/// ```text
/// op         vec_znx_mul_xp_minus_one_assign(p, res, res_col, scratch)
/// class      derived
/// mutation   in-place
/// definition res[res_col,j] = (X^p - 1) * old(res)[res_col,j] in R_N; the other columns of res are untouched
/// domain     standard ring; res: a dense VecZnx of degree N
/// requires   scratch >= vec_znx_mul_xp_minus_one_assign_tmp_bytes(res.size())
/// ensures    each limb of res[res_col] is (X^p - 1) times its pre-call value in R_N; the other columns are untouched; the digits are not renormalized
/// fallback   default body: the product into a res.size()-limb temporary, then copy back
/// override   allowed, with vec_znx_mul_xp_minus_one_assign_tmp_bytes
/// test       test_vec_znx_mul_xp_minus_one_assign, test_vec_znx_mul_xp_minus_one_assign_derived
/// ```
pub trait VecZnxMulXpMinusOneAssign<B: Backend> {
    /// Multiplies every limb of `res[res_col]` by `X^p - 1` in place.
    fn vec_znx_mul_xp_minus_one_assign(
        &self,
        p: i64,
        res: &mut VecZnxBackendMut<'_, B>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Ring degree switch of a column, by coefficient insertion or selection.
///
/// ```text
/// op         vec_znx_switch_ring(res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition for 0 <= i < res.n(), res[res_col,j,i] = a[a_col,j,i * (a.n() / res.n())] if a.n() >= res.n(); otherwise res[res_col,j,i] = a[a_col,j,i / (res.n() / a.n())] if i mod (res.n() / a.n()) = 0, and 0 otherwise; the other columns of res are untouched
/// domain     res, a: dense VecZnx whose degrees divide one another
/// ensures    growing inserts zero coefficients between the coefficients of a[a_col]; shrinking retains only source coefficients at multiples of the degree ratio; limbs from a.size() onward are zero; the other columns are untouched
/// test       test_vec_znx_switch_ring, test_vec_znx_switch_ring_matches_wrapper
/// ```
pub trait VecZnxSwitchRing<B: Backend, Rg: Ring = Standard> {
    /// Writes `a[a_col]` at the ring degree of `res` into `res[res_col]`.
    fn vec_znx_switch_ring(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Switches `cols` consecutive columns of `a` to the degree of `res`.
    ///
    /// ```text
    /// op         vec_znx_switch_ring_columns(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_switch_ring(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_switch_ring at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_switch_ring on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_columns
    /// ```
    fn vec_znx_switch_ring_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Embedding of a conjugate-invariant column into the standard ring of twice its degree.
///
/// ```text
/// op         vec_znx_ci_embed(res, res_col, a, a_col)
/// class      variant
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j,0] + sum_{0<i<N} a[a_col,j,i] (X^i + X^-i) in Z[X]/(X^2N + 1); the other columns of res are untouched
/// domain     module of degree at least 2N; res: dense VecZnx of degree 2N; a: dense VecZnx of degree N
/// ensures    limbs from a.size() onward are zero; the digits are not renormalized
/// test       test_vec_znx_ci_embed_trace
/// ```
pub trait VecZnxCIEmbed<B: Backend> {
    /// Writes the embedded `a[a_col]` into `res[res_col]`.
    fn vec_znx_ci_embed(
        &self,
        res: &mut VecZnxBackendMut<'_, B>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, ConjugateInvariant>,
        a_col: usize,
    );

    /// Embeds `cols` consecutive conjugate-invariant columns of `a` in the standard ring of twice their degree.
    ///
    /// ```text
    /// op         vec_znx_ci_embed_columns(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_ci_embed(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_ci_embed at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_ci_embed on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_ci_embed_columns
    /// ```
    fn vec_znx_ci_embed_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, ConjugateInvariant>,
        a_col: usize,
    );
}

/// Relative trace of a standard column onto the conjugate-invariant ring of half its degree.
///
/// ```text
/// op         vec_znx_ci_trace(res, res_col, a, a_col)
/// class      variant
/// mutation   out-of-place
/// definition res[res_col,j,0] = 2 a[a_col,j,0]; res[res_col,j,i] = a[a_col,j,i] - a[a_col,j,2N-i] for 0 < i < N; the other columns of res are untouched
/// domain     module of degree at least 2N; res: dense VecZnx of degree N; a: dense VecZnx of degree 2N
/// ensures    res[res_col] is the compressed a(X) + a(X^-1); limbs from a.size() onward are zero; the digits are not renormalized
/// test       test_vec_znx_ci_embed_trace
/// ```
pub trait VecZnxCITrace<B: Backend> {
    /// Writes the trace of `a[a_col]` into `res[res_col]`.
    fn vec_znx_ci_trace(
        &self,
        res: &mut VecZnxBackendMut<'_, B, ConjugateInvariant>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B>,
        a_col: usize,
    );
}

/// Copy of one column into another.
///
/// ```text
/// op         vec_znx_copy(res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col,j] = a[a_col,j]; the other columns of res are untouched
/// domain     res, a: VecZnx or windows of one, of equal degree
/// ensures    res[res_col] holds a[a_col] limb by limb; limbs of res past a.size() are zero
/// test       test_vec_znx_copy, test_vec_znx_copy_matches_wrapper, test_vec_znx_window_ops
/// ```
pub trait VecZnxCopy<B: Backend, Rg: Ring = Standard> {
    /// Writes `a[a_col]` into `res[res_col]`.
    fn vec_znx_copy(&self, res: &mut VecZnxBackendMut<'_, B, Rg>, res_col: usize, a: &VecZnxBackendRef<'_, B, Rg>, a_col: usize);

    /// Copies `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         vec_znx_copy_columns(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_copy(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for vec_znx_copy at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_copy on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_columns
    /// ```
    fn vec_znx_copy_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Copies consecutive columns of `a`, each into column 0 of a vector of its own.
    ///
    /// ```text
    /// op         vec_znx_copy_columns_to(res, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_copy(res[c], 0, a, a_col + c) for c = 0, 1, ..., res.len() - 1
    /// domain     as for vec_znx_copy at every c; res[c].cols() >= 1, a_col + c < a.cols()
    /// ensures    an empty res changes nothing
    /// fallback   default body: vec_znx_copy on each vector in increasing order
    /// override   allowed, bit-exact
    /// test       test_vec_znx_columns
    /// ```
    fn vec_znx_copy_columns_to(&self, res: &mut [VecZnxBackendMut<'_, B, Rg>], a: &VecZnxBackendRef<'_, B, Rg>, a_col: usize);
}

/// Filling of a column with a uniform torus value drawn from a pseudorandom stream.
///
/// ```text
/// op         vec_znx_fill_uniform_source(base2k, k, res, res_col, source)
/// class      basis
/// mutation   out-of-place
/// definition for 0 <= i < res.n(), res[res_col,j,i] = 0 if j >= live(k, base2k), 2^pad(k, base2k) * floor((draw(reseed(source), j * res.n() + i, base2k) - 2^(base2k - 1)) / 2^pad(k, base2k)) if j = live(k, base2k) - 1, and draw(reseed(source), j * res.n() + i, base2k) - 2^(base2k - 1) otherwise; the other columns of res are untouched
/// domain     res: a VecZnx or a window of one; res_col < res.cols(); base2k in 1..=62 (independent of Module::max_base2k, which selects scheme/product parameters for an explicit failure budget); 0 < k <= res.size() * base2k; source: the caller's pseudorandom stream
/// ensures    res[res_col] is uniform over the torus at precision k and canonical at radix base2k; source advances by the 32 bytes of one seed, and reseed(source) by live(k, base2k) * res.n() draws in increasing limb order, then increasing coefficient order
/// test       test_vec_znx_fill_uniform, test_vec_znx_fill_uniform_refusals, test_vec_znx_window_ops
/// ```
pub trait VecZnxFillUniformSource<B: Backend, Rg: Ring = Standard> {
    /// Writes a uniform torus value of precision `k`, canonical at radix `base2k`, into `res[res_col]`, drawing from `source`.
    fn vec_znx_fill_uniform_source(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        source: &mut Source,
    );

    /// Writes independent uniform torus values of precision `k` into `cols` consecutive columns of `res`, drawing from `source`.
    ///
    /// ```text
    /// op         vec_znx_fill_uniform_source_columns(cols, base2k, k, res, res_col, source)
    /// class      derived
    /// mutation   out-of-place
    /// definition vec_znx_fill_uniform_source(base2k, k, res, res_col + c, source) for c = 0, 1, ..., cols - 1, in that order
    /// domain     as for vec_znx_fill_uniform_source at every c; res_col + c < res.cols()
    /// ensures    source advances by the 32 bytes of cols seeds, column res_col first; cols = 0 changes nothing
    /// fallback   default body: vec_znx_fill_uniform_source on each column in increasing order
    /// override   allowed, drawing the same values
    /// test       test_sampling_columns
    /// ```
    fn vec_znx_fill_uniform_source_columns(
        &self,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        source: &mut Source,
    );
}

/// Filling of every column with independent uniform torus values drawn from a pseudorandom stream.
///
/// ```text
/// op         vec_znx_fill_uniform_source_all(base2k, k, res, source)
/// class      derived
/// mutation   out-of-place
/// definition vec_znx_fill_uniform_source(base2k, k, res, c, source) for c = 0, 1, ..., res.cols() - 1, in that order
/// domain     res: a VecZnx or a window of one; base2k in 1..=62; 0 < k <= res.size() * base2k; source: the caller's pseudorandom stream
/// ensures    every column of res is uniform over the torus at precision k and canonical at radix base2k; source advances by the 32 bytes of res.cols() seeds, column 0 first
/// fallback   default body: vec_znx_fill_uniform_source_columns on every column
/// override   allowed, drawing the same values
/// test       test_vec_znx_fill_uniform_source_all_derived
/// ```
pub trait VecZnxFillUniformSourceAll<B: Backend, Rg: Ring = Standard> {
    /// Writes an independent uniform torus value of precision `k`, canonical at radix `base2k`, into every column of `res`, drawing from `source`.
    fn vec_znx_fill_uniform_source_all<R>(&self, base2k: usize, k: usize, res: &mut R, source: &mut Source)
    where
        R: VecZnxToBackendMut<B, Rg>;
}

/// Addition to a column of a noise drawn from a seed, scaled by `2^-k`.
///
/// ```text
/// op         vec_znx_add_noise(base2k, k, res, res_col, noise, seed)
/// class      basis
/// mutation   accumulate
/// definition for 0 <= j < live(k, base2k), res[res_col,j] = old(res)[res_col,j] + noise_limbs(noise, seed, res.n(), base2k, k)[j]; the other limbs and columns of res are untouched
/// domain     res: a VecZnx or a window of one, of a power-of-two degree at most the module's; res_col < res.cols(); base2k in 1..=63; 0 < k <= res.size() * base2k; noise: a Gaussian with finite sigma >= 1, a uniform law with bits >= 1 or a centered binomial with eta in 1..=32; seed: 32 bytes
/// ensures    the integers added depend on noise, seed, res.n() and the module's noise PRNG only, never on base2k, k, res_col or the content of res; the digits are not renormalized
/// test       test_vec_znx_add_noise, test_vec_znx_add_noise_refusals, test_vec_znx_add_noise_matches_reference, test_vec_znx_window_ops
/// ```
pub trait VecZnxAddNoise<B: Backend, Rg: Ring = Standard> {
    /// Adds the noise that `noise` and `seed` fix, scaled by `2^-k`, to `res[res_col]` as digits at radix `base2k`.
    fn vec_znx_add_noise(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    );
}
