use crate::layouts::{
    Backend, PrepareHint, Ring, ScalarZnxBackendRef, ScratchArena, Standard, SvpPPolBackendMut, SvpPPolBackendRef, SvpPPolOwned,
    VecZnxBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef,
};

/// Allocates an [`SvpPPol`](crate::layouts::SvpPPol).
///
/// ```text
/// op         svp_ppol_alloc(n, cols, hint)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree; cols >= 1; hint: the PrepareHint the destination will be written under
/// ensures    returns an owned degree-n SvpPPol with cols columns and the requested hint; its contents are unspecified
/// test       test_word_compat_prepare_hint_sizes
/// ```
pub trait SvpPPolAlloc<B: Backend> {
    /// Returns an owned degree-`n` [`SvpPPol`](crate::layouts::SvpPPol) with `cols` columns under `hint`.
    fn svp_ppol_alloc<Rg: Ring>(&self, n: usize, cols: usize, hint: PrepareHint) -> SvpPPolOwned<B, Rg>;
}

/// Returns the byte size of an [`SvpPPol`](crate::layouts::SvpPPol).
///
/// ```text
/// op         svp_ppol_bytes_of(n, cols, hint)
/// class      support
/// mutation   none
/// domain     n: a power of two, MIN_DEGREE <= n <= the module's degree; cols >= 1
/// ensures    returns the bytes required for a degree-n SvpPPol with cols columns and the requested hint
/// test       test_word_compat_prepare_hint_sizes, test_word_compat_svp_ppol_prepare_bytes
/// ```
pub trait SvpPPolBytesOf {
    /// Returns the bytes a degree-`n` [`SvpPPol`](crate::layouts::SvpPPol) with `cols` columns under `hint` occupies.
    fn svp_ppol_bytes_of(&self, n: usize, cols: usize, hint: PrepareHint) -> usize;
}

/// Preparation of a [`ScalarZnx`](crate::layouts::ScalarZnx) into an [`SvpPPol`](crate::layouts::SvpPPol).
///
/// ```text
/// op         svp_ppol_prepare(res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col] reads as the polynomial a[a_col]; other columns of res are unchanged
/// domain     res: an SvpPPol; a: a ScalarZnx of degree N
/// ensures    the selected scalar polynomial is prepared for multiplication
/// test       test_svp_apply_dft_to_dft
/// ```
pub trait SvpPPolPrepare<B: Backend, Rg: Ring = Standard> {
    /// Writes `a[a_col]` into `res[res_col]` in the prepared representation.
    fn svp_ppol_prepare(
        &self,
        res: &mut SvpPPolBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Prepares `cols` consecutive polynomials of `a` into `res`.
    ///
    /// ```text
    /// op         svp_ppol_prepare_columns(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition svp_ppol_prepare(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for svp_ppol_prepare at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: svp_ppol_prepare on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_svp_columns
    /// ```
    fn svp_ppol_prepare_columns(
        &self,
        cols: usize,
        res: &mut SvpPPolBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Copy of one prepared scalar polynomial column into another.
///
/// ```text
/// op         svp_ppol_copy(res, res_col, a, a_col)
/// class      basis
/// mutation   out-of-place
/// definition res[res_col] reads as the polynomial a[a_col]; other columns of res are unchanged
/// domain     res, a: SvpPPol of the same degree and the same PrepareHint
/// ensures    the selected prepared scalar polynomial is copied
/// test       test_svp_apply_dft_to_dft
/// ```
pub trait SvpPPolCopy<B: Backend, Rg: Ring = Standard> {
    /// Writes `a[a_col]` into `res[res_col]`.
    fn svp_ppol_copy(
        &self,
        res: &mut SvpPPolBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Copies `cols` consecutive prepared polynomials of `a` into `res`.
    ///
    /// ```text
    /// op         svp_ppol_copy_columns(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition svp_ppol_copy(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for svp_ppol_copy at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: svp_ppol_copy on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_svp_columns
    /// ```
    fn svp_ppol_copy_columns(
        &self,
        cols: usize,
        res: &mut SvpPPolBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Returns scratch bytes required by [`SvpApplyDft::svp_apply_dft`].
///
/// ```text
/// op         svp_apply_dft_tmp_bytes(b_size)
/// class      support
/// mutation   none
/// domain     b_size: the coefficient-domain operand's limb count
/// ensures    returns the scratch bytes required by svp_apply_dft for this source limb count
/// test       test_svp_apply_dft
/// ```
pub trait SvpApplyDftTmpBytes {
    /// Returns the scratch bytes `svp_apply_dft` requires for a source of `b_size` limbs.
    fn svp_apply_dft_tmp_bytes(&self, b_size: usize) -> usize;
}

/// Product of a prepared scalar polynomial by a coefficient-domain vector, into the DFT domain.
///
/// ```text
/// op         svp_apply_dft(res, res_col, a, a_col, b, b_col, scratch)
/// class      derived
/// mutation   out-of-place
/// definition idft(res)[res_col,j] = a[a_col] * b[b_col,j] in R_N; other columns of res are unchanged
/// domain     res: a VecZnxDft; a: an SvpPPol; b: a dense VecZnx; all operands have the degree N of the call
/// requires   scratch >= svp_apply_dft_tmp_bytes(b.size())
/// ensures    the selected source limbs are multiplied by the prepared scalar polynomial; result limbs from b.size() onward are zero
/// fallback   transform b[b_col] into a one-column VecZnxDft with b.size() limbs, then multiply it by a[a_col]
/// override   allowed, with svp_apply_dft_tmp_bytes
/// test       test_svp_apply_dft, test_svp_apply_dft_derived
/// ```
pub trait SvpApplyDft<B: Backend, Rg: Ring = Standard> {
    /// Writes `a[a_col] * b[b_col]` into `res[res_col]`, zeroing the limbs from `b.size()` on.
    #[allow(clippy::too_many_arguments)]
    fn svp_apply_dft(
        &self,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    );
}

/// Product of a prepared scalar polynomial by a DFT-domain vector, in the DFT domain.
///
/// ```text
/// op         svp_apply_dft_to_dft(res, res_col, a, a_col, b, b_col)
/// class      basis
/// mutation   out-of-place
/// definition idft(res)[res_col,j] = a[a_col] * idft(b)[b_col,j] in R_N; other columns of res are unchanged
/// domain     res, b: VecZnxDft; a: an SvpPPol; all operands have the degree N of the call
/// ensures    the selected source limbs are multiplied by the prepared scalar polynomial; result limbs from b.size() onward are zero
/// test       test_svp_apply_dft_to_dft
/// ```
pub trait SvpApplyDftToDft<B: Backend, Rg: Ring = Standard> {
    /// Writes `a[a_col] * b[b_col]` into `res[res_col]`, zeroing the limbs from `b.size()` on.
    fn svp_apply_dft_to_dft(
        &self,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, B, Rg>,
        b_col: usize,
    );

    /// Writes the products of `cols` consecutive columns of `b` by the prepared polynomials `a_step` columns apart from `a_col` into `res`: one polynomial for every column with `a_step = 0`.
    ///
    /// ```text
    /// op         svp_apply_dft_to_dft_columns(cols, res, res_col, a, a_col, a_step, b, b_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition svp_apply_dft_to_dft(res, res_col + c, a, a_col + c * a_step, b, b_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for svp_apply_dft_to_dft at every c; res_col + c < res.cols(), a_col + c * a_step < a.cols(), b_col + c < b.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: svp_apply_dft_to_dft on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_svp_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn svp_apply_dft_to_dft_columns(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, B, Rg>,
        a_col: usize,
        a_step: usize,
        b: &VecZnxDftBackendRef<'_, B, Rg>,
        b_col: usize,
    );

    /// Writes the products `a[j] * b[i]`, `i <= j`, of `cols` consecutive columns of `a` and of `b` into `res`.
    ///
    /// ```text
    /// op         svp_apply_dft_to_dft_pairs(cols, res, res_col, a, a_col, b, b_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition svp_apply_dft_to_dft(res, res_col + c, a, a_col + j, b, b_col + i) for every pair (i, j), 0 <= i <= j < cols, of rank c in the order (0,0), (0,1), ..., (1,1), ...
    /// domain     as for svp_apply_dft_to_dft at every pair; res_col + c < res.cols(), a_col + j < a.cols(), b_col + i < b.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: the calls of the definition
    /// override   allowed, bit-exact
    /// test       test_svp_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn svp_apply_dft_to_dft_pairs(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, B, Rg>,
        b_col: usize,
    );
}

/// In-place product of a DFT-domain vector by a prepared scalar polynomial.
///
/// ```text
/// op         svp_apply_dft_to_dft_assign(res, res_col, a, a_col)
/// class      variant
/// mutation   in-place
/// definition idft(res)[res_col,j] = a[a_col] * idft(old(res))[res_col,j] in R_N; other columns of res are unchanged
/// domain     res: a VecZnxDft; a: an SvpPPol; both operands have the degree N of the call
/// ensures    every limb of the selected result column is multiplied by the prepared scalar polynomial
/// test       test_svp_apply_dft_to_dft_assign
/// ```
pub trait SvpApplyDftToDftAssign<B: Backend, Rg: Ring = Standard> {
    /// Multiplies every limb of `res[res_col]` by `a[a_col]`.
    fn svp_apply_dft_to_dft_assign(
        &self,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Multiplies `cols` consecutive columns of `res` by the prepared polynomials `a_step` columns apart from `a_col`: one polynomial for every column with `a_step = 0`.
    ///
    /// ```text
    /// op         svp_apply_dft_to_dft_columns_assign(cols, res, res_col, a, a_col, a_step)
    /// class      derived
    /// mutation   in-place
    /// definition svp_apply_dft_to_dft_assign(res, res_col + c, a, a_col + c * a_step) for c = 0, 1, ..., cols - 1
    /// domain     as for svp_apply_dft_to_dft_assign at every c; res_col + c < res.cols(), a_col + c * a_step < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: svp_apply_dft_to_dft_assign on each column in increasing order
    /// override   allowed, bit-exact
    /// test       test_svp_columns
    /// ```
    fn svp_apply_dft_to_dft_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &SvpPPolBackendRef<'_, B, Rg>,
        a_col: usize,
        a_step: usize,
    );
}
