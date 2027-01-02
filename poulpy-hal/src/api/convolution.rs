use crate::layouts::{
    Backend, CnvDftAccTerm, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecLOwned, CnvPVecRBackendMut, CnvPVecRBackendRef,
    CnvPVecROwned, PrepareHint, Ring, ScratchArena, Standard, VecZnxBackendRef, VecZnxBigBackendMut, VecZnxDftBackendMut,
};

/// Allocates prepared convolution operands ([`CnvPVecL`](crate::layouts::CnvPVecL), [`CnvPVecR`](crate::layouts::CnvPVecR)).
///
/// ```text
/// op         cnv_pvec_left_alloc(n, cols, size, hint) / cnv_pvec_right_alloc(n, cols, size, hint)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree; cols >= 1, size >= 1; hint: the PrepareHint the destination will be written under
/// ensures    returns an owned degree-n CnvPVecL or CnvPVecR of those dimensions in the backend's prepared representation, which is opaque; its contents are unspecified
/// test       test_word_compat_prepare_hint_sizes
/// ```
pub trait CnvPVecAlloc<BE: Backend> {
    /// Returns an owned degree-`n` [`CnvPVecL`](crate::layouts::CnvPVecL) of `cols` columns and `size` limbs under `hint`.
    fn cnv_pvec_left_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize, hint: PrepareHint) -> CnvPVecLOwned<BE, Rg>;
    /// Returns an owned degree-`n` [`CnvPVecR`](crate::layouts::CnvPVecR) of `cols` columns and `size` limbs under `hint`.
    fn cnv_pvec_right_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize, hint: PrepareHint) -> CnvPVecROwned<BE, Rg>;
}

/// Returns the byte sizes for prepared convolution operands.
///
/// ```text
/// op         cnv_pvec_left_bytes_of(n, cols, size, hint) / cnv_pvec_right_bytes_of(n, cols, size, hint)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree; cols >= 1, size >= 1
/// ensures    returns the byte size required for the given prepared operand dimensions and hint
/// test       test_word_compat_prepare_hint_sizes
/// ```
pub trait CnvPVecBytesOf {
    /// Returns the bytes a degree-`n` [`CnvPVecL`](crate::layouts::CnvPVecL) of `cols` columns and `size` limbs under `hint` occupies.
    fn cnv_pvec_left_bytes_of(&self, n: usize, cols: usize, size: usize, hint: PrepareHint) -> usize;
    /// Returns the bytes a degree-`n` [`CnvPVecR`](crate::layouts::CnvPVecR) of `cols` columns and `size` limbs under `hint` occupies.
    fn cnv_pvec_right_bytes_of(&self, n: usize, cols: usize, size: usize, hint: PrepareHint) -> usize;
}

/// Limb convolution over `R_N[Y]` of the operands' ring `Rg`, where `Y = 2^{-K}`.
pub trait CnvOps<BE: Backend, Rg: Ring = Standard> {
    /// Returns the scratch bytes [`cnv_pvec_left_prepare`](CnvOps::cnv_pvec_left_prepare) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_pvec_left_prepare_tmp_bytes(res_size, a_size)
    /// class      support
    /// mutation   none
    /// domain     res_size, a_size: the prepared operand's and the input's limb counts
    /// ensures    returns the scratch bytes cnv_pvec_left_prepare needs on those sizes
    /// test       test_convolution
    /// ```
    fn cnv_pvec_left_prepare_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize;
    /// Writes each column of `a` into `res`, truncated or zero-extended to `res.size()` limbs.
    ///
    /// ```text
    /// op         cnv_pvec_left_prepare(res, a, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition res[c,j] reads as a[c,j] for every 0 <= c < res.cols()
    /// domain     res: a CnvPVecL of degree N with res.cols() == a.cols(); a: a dense VecZnx of degree N, canonical at the precision the caller means to convolve at
    /// requires   scratch >= cnv_pvec_left_prepare_tmp_bytes(res.size(), a.size())
    /// ensures    each prepared column reads the source column truncated or zero-extended to res.size() limbs
    /// test       test_convolution, test_cnv_prepare_rejects_mismatched_shape, test_convolution_embed
    /// ```
    fn cnv_pvec_left_prepare(
        &self,
        res: &mut CnvPVecLBackendMut<'_, BE, Rg>,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Returns the scratch bytes [`cnv_pvec_right_prepare`](CnvOps::cnv_pvec_right_prepare) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_pvec_right_prepare_tmp_bytes(res_size, a_size)
    /// class      support
    /// mutation   none
    /// domain     res_size, a_size: the prepared operand's and the input's limb counts
    /// ensures    returns the scratch bytes cnv_pvec_right_prepare needs on those sizes
    /// test       test_convolution
    /// ```
    fn cnv_pvec_right_prepare_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize;
    /// Writes each column of `a` into `res`, truncated or zero-extended to `res.size()` limbs.
    ///
    /// ```text
    /// op         cnv_pvec_right_prepare(res, a, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition res[c,j] reads as a[c,j] for every 0 <= c < res.cols()
    /// domain     res: a CnvPVecR of degree N with res.cols() == a.cols(); a: a dense VecZnx of degree N or of a power-of-two degree dividing it, canonical at the precision the caller means to convolve at
    /// requires   scratch >= cnv_pvec_right_prepare_tmp_bytes(res.size(), a.size())
    /// ensures    each prepared column reads the source column truncated or zero-extended to res.size() limbs
    /// embed      a may be a dense VecZnx of degree n, n a power of two dividing N, 1 and degrees below MIN_DEGREE included; res takes degree N and reads as the image of a under the degree embedding of the api module docs
    /// test       test_convolution, test_cnv_prepare_rejects_mismatched_shape, test_convolution_embed, test_convolution_embed_right_prepare
    /// ```
    fn cnv_pvec_right_prepare(
        &self,
        res: &mut CnvPVecRBackendMut<'_, BE, Rg>,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Returns the scratch bytes [`cnv_apply_dft`](CnvOps::cnv_apply_dft) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_apply_dft_tmp_bytes(cnv_offset, res_size, a_size, b_size)
    /// class      support
    /// mutation   none
    /// domain     the sizes of the destination and of the two prepared operands
    /// ensures    returns the scratch bytes cnv_apply_dft needs on those sizes
    /// test       test_convolution
    /// ```
    fn cnv_apply_dft_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize;

    /// Returns the scratch bytes [`cnv_by_const_apply`](CnvOps::cnv_by_const_apply) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_by_const_apply_tmp_bytes(cnv_offset, res_size, a_size, b_size)
    /// class      support
    /// mutation   none
    /// domain     the sizes of the destination and of the two coefficient-domain operands
    /// ensures    returns the scratch bytes cnv_by_const_apply needs on those sizes
    /// test       test_convolution_by_const
    /// ```
    fn cnv_by_const_apply_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize;

    /// Writes the convolution of `a[a_col]` with the constant `b[b_col]` into `res[res_col]`, zero-filling the remaining limbs.
    ///
    /// ```text
    /// op         cnv_by_const_apply(cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition res[res_col,j] = sum_{0 <= u < a.size(), 0 <= v < b.size(), u + v = j + cnv_offset} a[a_col,u] * b[b_col,v]; other columns of res are unchanged
    /// domain     res: a VecZnxBig of degree N; a: a dense VecZnx of degree N; b: a dense VecZnx of degree 1; res.size(), a.size() and b.size() >= 1
    /// requires   scratch >= cnv_by_const_apply_tmp_bytes(cnv_offset, res.size(), a.size(), b.size()); every coefficient of each partial sum and result is representable in BigWord
    /// ensures    the selected column holds the limb window of the constant convolution, scaled by 2^((cnv_offset + 1) * w) at any radix width w; the remaining limbs are zero-filled
    /// test       test_convolution_by_const, test_cnv_by_const_rejects_degree_mismatch
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Writes the convolutions of `cols` consecutive columns of `a` by the constant `b[b_col]` into `res`.
    ///
    /// ```text
    /// op         cnv_by_const_apply_columns(cols, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition cnv_by_const_apply(cnv_offset, res, res_col + c, a, a_col + c, b, b_col, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for cnv_by_const_apply at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// requires   scratch >= cnv_by_const_apply_tmp_bytes(cnv_offset, res.size(), a.size(), b.size())
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: cnv_by_const_apply on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_convolution_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply_columns(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Returns the scratch bytes [`cnv_by_const_apply_add`](CnvOps::cnv_by_const_apply_add) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_by_const_apply_add_tmp_bytes(cnv_offset, res_size, a_size, b_size)
    /// class      support
    /// mutation   none
    /// domain     the sizes of the destination and of the two coefficient-domain operands
    /// ensures    returns the scratch bytes required by cnv_by_const_apply_add for the given offset and sizes
    /// test       test_convolution_by_const_add
    /// ```
    fn cnv_by_const_apply_add_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize;

    /// Adds the convolution of `a[a_col]` with the constant `b[b_col]` to `res[res_col]`, leaving the limbs outside its support unchanged.
    ///
    /// ```text
    /// op         cnv_by_const_apply_add(cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    /// class      derived
    /// mutation   accumulate
    /// definition res[res_col,j] = old(res)[res_col,j] + sum_{0 <= u < a.size(), 0 <= v < b.size(), u + v = j + cnv_offset} a[a_col,u] * b[b_col,v]; selected-column limbs for which the sum index set is empty and other columns of res are unchanged
    /// domain     as for cnv_by_const_apply
    /// requires   scratch >= cnv_by_const_apply_add_tmp_bytes(cnv_offset, res.size(), a.size(), b.size()); every coefficient of each partial sum and result is representable in BigWord
    /// ensures    the selected column gains the constant convolution; limbs outside its support retain their old value
    /// fallback   the product into a one-column res.size()-limb VecZnxBig, then vec_znx_big_add_assign
    /// override   allowed, with cnv_by_const_apply_add_tmp_bytes
    /// test       test_convolution_by_const_add, test_cnv_by_const_apply_add_derived, test_cnv_by_const_rejects_degree_mismatch
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply_add(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Adds the convolutions of `cols` consecutive columns of `a` by the constant `b[b_col]` into `res`.
    ///
    /// ```text
    /// op         cnv_by_const_apply_columns_add(cols, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    /// class      derived
    /// mutation   accumulate
    /// definition cnv_by_const_apply_add(cnv_offset, res, res_col + c, a, a_col + c, b, b_col, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for cnv_by_const_apply_add at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// requires   scratch >= cnv_by_const_apply_add_tmp_bytes(cnv_offset, res.size(), a.size(), b.size())
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: cnv_by_const_apply_add on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_convolution_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn cnv_by_const_apply_columns_add(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    );

    #[allow(clippy::too_many_arguments)]
    /// Writes the convolution of `a[a_col]` and `sigma_{b_galois}(b[b_col])` into `res[res_col]`, zero-filling the remaining limbs.
    ///
    /// ```text
    /// op         cnv_apply_dft(cnv_offset, res, res_col, a, a_col, b, b_col, b_galois, scratch)
    /// class      basis
    /// mutation   out-of-place
    /// definition idft(res)[res_col,j] = sum_{0 <= u < a.size(), 0 <= v < b.size(), u + v = j + cnv_offset} a[a_col,u] * sigma_{b_galois}(b[b_col,v]); other columns of res are unchanged
    /// domain     res: a VecZnxDft and a: a CnvPVecL, both of degree N; b: a CnvPVecR of degree N or of a power-of-two degree dividing it, at least MIN_DEGREE; res.size(), a.size() and b.size() >= 1; b_galois odd, 1 for b itself
    /// requires   scratch >= cnv_apply_dft_tmp_bytes(cnv_offset, res.size(), a.size(), b.size())
    /// ensures    the selected inverse column holds the limb window of the convolution, scaled by 2^((cnv_offset + 1) * w) at any radix width w; the remaining limbs are zero-filled
    /// embed      b may be a prepared right operand of degree n, n a power of two dividing N and not below `MIN_DEGREE`, prepared at degree n; res and a take degree N; the degree embedding of the api module docs defines the correspondence that reads it
    /// test       test_convolution, test_convolution_galois, test_convolution_embed
    /// ```
    fn cnv_apply_dft(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Writes the convolutions of `cols` consecutive columns of `a` by the columns of `b` `b_step` apart from `b_col` into `res`: one right operand for every column with `b_step = 0`.
    ///
    /// ```text
    /// op         cnv_apply_dft_columns(cols, cnv_offset, res, res_col, a, a_col, b, b_col, b_step, b_galois, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition cnv_apply_dft(cnv_offset, res, res_col + c, a, a_col + c, b, b_col + c * b_step, b_galois, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for cnv_apply_dft at every c; res_col + c < res.cols(), a_col + c < a.cols(), b_col + c * b_step < b.cols()
    /// requires   scratch >= cnv_apply_dft_tmp_bytes(cnv_offset, res.size(), a.size(), b.size())
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: cnv_apply_dft on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_convolution_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft_columns(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Returns the scratch bytes [`cnv_apply_dft_add`](CnvOps::cnv_apply_dft_add) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_apply_dft_add_tmp_bytes(cnv_offset, res_size, a_size, b_size)
    /// class      support
    /// mutation   none
    /// domain     the sizes of the destination and of the two prepared operands
    /// ensures    returns the scratch bytes required by cnv_apply_dft_add for the given offset and sizes
    /// test       test_convolution_add
    /// ```
    fn cnv_apply_dft_add_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize;

    /// Adds the convolution of `a[a_col]` and `sigma_{b_galois}(b[b_col])` to `res[res_col]`, leaving the limbs outside its support unchanged.
    ///
    /// ```text
    /// op         cnv_apply_dft_add(cnv_offset, res, res_col, a, a_col, b, b_col, b_galois, scratch)
    /// class      derived
    /// mutation   accumulate
    /// definition idft(res)[res_col,j] = idft(old(res))[res_col,j] + sum_{0 <= u < a.size(), 0 <= v < b.size(), u + v = j + cnv_offset} a[a_col,u] * sigma_{b_galois}(b[b_col,v]); selected-column limbs for which the sum index set is empty and other columns of res are unchanged
    /// domain     as for cnv_apply_dft
    /// requires   scratch >= cnv_apply_dft_add_tmp_bytes(cnv_offset, res.size(), a.size(), b.size())
    /// ensures    the selected column gains the convolution; limbs outside its support retain their old value
    /// embed      as for cnv_apply_dft
    /// fallback   the convolution into a one-column res.size()-limb VecZnxDft, then vec_znx_dft_add_assign
    /// override   allowed, with cnv_apply_dft_add_tmp_bytes
    /// test       test_convolution_add, test_cnv_apply_dft_add_derived, test_convolution_galois, test_convolution_embed
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft_add(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Adds the convolutions of `cols` consecutive columns of `a` by the columns of `b` `b_step` apart from `b_col` into `res`: one right operand for every column with `b_step = 0`.
    ///
    /// ```text
    /// op         cnv_apply_dft_columns_add(cols, cnv_offset, res, res_col, a, a_col, b, b_col, b_step, b_galois, scratch)
    /// class      derived
    /// mutation   accumulate
    /// definition cnv_apply_dft_add(cnv_offset, res, res_col + c, a, a_col + c, b, b_col + c * b_step, b_galois, scratch) for c = 0, 1, ..., cols - 1
    /// domain     as for cnv_apply_dft_add at every c; res_col + c < res.cols(), a_col + c < a.cols(), b_col + c * b_step < b.cols()
    /// requires   scratch >= cnv_apply_dft_add_tmp_bytes(cnv_offset, res.size(), a.size(), b.size())
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: cnv_apply_dft_add on each column in increasing order
    /// override   allowed, bit-exact, within the same query
    /// test       test_convolution_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn cnv_apply_dft_columns_add(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Returns the scratch bytes [`cnv_apply_dft_sum`](CnvOps::cnv_apply_dft_sum) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_apply_dft_sum_tmp_bytes(cnv_offset, res_size, a_size, b_size)
    /// class      support
    /// mutation   none
    /// domain     a_size and b_size are upper bounds over the term operands' sizes
    /// ensures    returns the scratch bytes cnv_apply_dft_sum needs on those sizes
    /// test       test_convolution_sum
    /// ```
    fn cnv_apply_dft_sum_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize;

    /// Writes the sum of the convolutions of the `terms` into `res[res_col]`, zeroing the column when `terms` is empty.
    ///
    /// ```text
    /// op         cnv_apply_dft_sum(cnv_offset, res, res_col, terms, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition idft(res)[res_col,j] = sum_{0 <= t < terms.len()} sum_{0 <= u < terms[t].a.size(), 0 <= v < terms[t].b.size(), u + v = j + cnv_offset} terms[t].a[terms[t].a_col,u] * sigma_{terms[t].b_galois}(terms[t].b[terms[t].b_col,v]); an empty terms slice yields zero; other columns of res are unchanged
    /// domain     res: a VecZnxDft of degree N; terms: prepared left operands of degree N and right operands of degree N or of a power-of-two degree dividing it, at least MIN_DEGREE, with their column indices; every terms[t].b_galois odd
    /// requires   scratch >= cnv_apply_dft_sum_tmp_bytes(cnv_offset, res.size(), max({0} union {terms[t].a.size() : 0 <= t < terms.len()}), max({0} union {terms[t].b.size() : 0 <= t < terms.len()}))
    /// ensures    the selected inverse column is the sum of the selected convolution limb windows; an empty slice zeroes the column
    /// embed      per term, as for cnv_apply_dft
    /// fallback   an empty slice zeroes the selected column; otherwise cnv_apply_dft overwrites with the first term and cnv_apply_dft_add accumulates the remaining terms
    /// override   allowed, with cnv_apply_dft_sum_tmp_bytes
    /// test       test_convolution_sum, test_cnv_apply_dft_sum_derived, test_convolution_galois, test_convolution_embed
    /// ```
    fn cnv_apply_dft_sum(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        terms: &[CnvDftAccTerm<'_, BE, Rg>],
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Writes the sums of the convolutions of the `terms` into `cols` consecutive columns of `res`, each term reading the next column of its left operand for each column.
    ///
    /// ```text
    /// op         cnv_apply_dft_sum_columns(cols, cnv_offset, res, res_col, terms, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition cnv_apply_dft_sum(cnv_offset, res, res_col + c, terms_c, scratch) for c = 0, 1, ..., cols - 1, where terms_c is terms with terms[t].a_col + c in place of every terms[t].a_col
    /// domain     as for cnv_apply_dft_sum at every c; res_col + c < res.cols(), terms[t].a_col + c < terms[t].a.cols()
    /// requires   scratch >= cnv_apply_dft_sum_tmp_bytes for the sizes of cnv_apply_dft_sum
    /// ensures    cols = 0 changes nothing; terms holds its old value on return
    /// fallback   default body: cnv_apply_dft_sum on each column in increasing order, the columns of the left operands advanced in terms
    /// override   allowed, bit-exact, within the same query
    /// test       test_convolution_columns
    /// ```
    fn cnv_apply_dft_sum_columns(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        terms: &mut [CnvDftAccTerm<'_, BE, Rg>],
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Returns the scratch bytes [`cnv_pairwise_apply_dft`](CnvOps::cnv_pairwise_apply_dft) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_pairwise_apply_dft_tmp_bytes(cnv_offset, res_size, a_size, b_size)
    /// class      support
    /// mutation   none
    /// domain     the sizes of the destination and of the two prepared operands
    /// ensures    returns the scratch bytes cnv_pairwise_apply_dft needs on those sizes
    /// test       test_convolution_pairwise
    /// ```
    fn cnv_pairwise_apply_dft_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize;

    #[allow(clippy::too_many_arguments)]
    /// Writes the convolution of column `i` of `a` and `b` into `res[res_col]` when `i == j`, and the convolution of their two column sums otherwise.
    ///
    /// ```text
    /// op         cnv_pairwise_apply_dft(cnv_offset, res, res_col, a, b, i, j, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition for every 0 <= ell < res.size(), idft(res)[res_col,ell] = sum_{0 <= u < a.size(), 0 <= v < b.size(), u + v = ell + cnv_offset} a[i,u] * b[i,v] if i == j, and idft(res)[res_col,ell] = sum_{0 <= u < a.size(), 0 <= v < b.size(), u + v = ell + cnv_offset} (a[i,u] + a[j,u]) * (b[i,v] + b[j,v]) if i != j; other columns of res are unchanged
    /// domain     res: a VecZnxDft and a: a CnvPVecL, both of degree N; b: a CnvPVecR of degree N or of a power-of-two degree dividing it, at least MIN_DEGREE; i, j column indices
    /// requires   scratch >= cnv_pairwise_apply_dft_tmp_bytes(cnv_offset, res.size(), a.size(), b.size())
    /// ensures    the selected inverse column contains one convolution when i == j and the convolution of the two column sums when i != j
    /// embed      per product, as for cnv_apply_dft
    /// fallback   cnv_apply_dft with b_galois 1 for columns (i,i), followed when i != j by cnv_apply_dft_add with b_galois 1 for (i,j), (j,i) and (j,j)
    /// override   allowed, with cnv_pairwise_apply_dft_tmp_bytes
    /// test       test_convolution_pairwise, test_cnv_pairwise_apply_dft_derived, test_convolution_embed
    /// ```
    fn cnv_pairwise_apply_dft(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        i: usize,
        j: usize,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Writes [`cnv_pairwise_apply_dft`](CnvOps::cnv_pairwise_apply_dft) of every pair of `cols` consecutive columns of `a` and `b` into `res`.
    ///
    /// ```text
    /// op         cnv_pairwise_apply_dft_pairs(cols, cnv_offset, res, res_col, a, b, col, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition cnv_pairwise_apply_dft(cnv_offset, res, res_col + c, a, b, col + i, col + j, scratch) for every pair (i, j), 0 <= i < j < cols, of rank c in the order (0,1), (0,2), ..., (1,2), ...
    /// domain     as for cnv_pairwise_apply_dft at every pair; res_col + c < res.cols(), col + j < a.cols(), col + j < b.cols()
    /// requires   scratch >= cnv_pairwise_apply_dft_tmp_bytes(cnv_offset, res.size(), a.size(), b.size())
    /// ensures    cols < 2 changes nothing
    /// fallback   default body: the calls of the definition
    /// override   allowed, bit-exact, within the same query
    /// test       test_convolution_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn cnv_pairwise_apply_dft_pairs(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    );

    /// Returns the scratch bytes [`cnv_pvec_self_prepare`](CnvOps::cnv_pvec_self_prepare) requires for those sizes.
    ///
    /// ```text
    /// op         cnv_pvec_self_prepare_tmp_bytes(res_size, a_size)
    /// class      support
    /// mutation   none
    /// domain     res_size, a_size: the prepared operands' and the input's limb counts
    /// ensures    returns the scratch bytes cnv_pvec_self_prepare needs on those sizes
    /// test       test_cnv_pvec_self_prepare_derived
    /// ```
    fn cnv_pvec_self_prepare_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize;

    /// Writes each column of `a` into both `left` and `right`, truncated or zero-extended to their limb count.
    ///
    /// ```text
    /// op         cnv_pvec_self_prepare(left, right, a, scratch)
    /// class      derived
    /// mutation   out-of-place
    /// definition left[c,j] and right[c,j] read as a[c,j] for every 0 <= c < left.cols() and 0 <= j < left.size()
    /// domain     left: a CnvPVecL of degree N; right: a CnvPVecR of degree N, with right.cols() == left.cols() and right.size() == left.size(); a: a dense VecZnx of degree N with a.cols() == left.cols(), canonical at the precision the caller means to convolve at
    /// requires   scratch >= cnv_pvec_self_prepare_tmp_bytes(left.size(), a.size())
    /// ensures    both prepared operands read the source truncated or zero-extended to their limb count
    /// fallback   OEP default body: the shape check, then the two prepares in sequence
    /// override   allowed, with cnv_pvec_self_prepare_tmp_bytes
    /// test       test_cnv_pvec_self_prepare_derived, test_cnv_prepare_rejects_mismatched_shape, test_convolution_embed
    /// ```
    fn cnv_pvec_self_prepare(
        &self,
        left: &mut CnvPVecLBackendMut<'_, BE, Rg>,
        right: &mut CnvPVecRBackendMut<'_, BE, Rg>,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    );
}
