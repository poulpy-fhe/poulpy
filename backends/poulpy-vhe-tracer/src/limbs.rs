//! Limb-wise combinators over the symbolic content of the limbs of a vector. A limb past the size of an operand
//! reads as absent, and a limb of the output no input reaches is zero.
//!
//! The first word of a limb stands for all its coefficients, so only [`copy_window`] takes a window of coefficients.

use poulpy_hal::layouts::{ZnxView, ZnxViewMut};

use crate::state::{Handle, State, degree, is_handle};

/// A word that stands for nothing: the coefficients of a limb after the first, unless they are zero.
const NONE: i64 = -1;

/// The symbolic content of a limb: its first word.
pub(crate) fn get(limb: &[i64]) -> Handle {
    let handle: Handle = kept(limb);
    assert!(
        degree(handle) <= limb.len(),
        "a kernel reads the first coefficients of a longer column: only a copy or a blind rotation takes them"
    );
    handle
}

/// The symbolic content of a limb, of a larger degree than the limb when a copy kept its first coefficients.
fn kept(limb: &[i64]) -> Handle {
    assert!(
        has_content(limb),
        "a limb holds no symbolic content: it was written outside the traced kernels, is the carry of a rounding, or \
         starts after the first coefficient of a column"
    );
    limb[0] as Handle
}

/// Whether the first word of a limb may stand for all of it. Zero stands for no other coefficients.
fn has_content(limb: &[i64]) -> bool {
    limb[0] > 0 || limb.iter().all(|&word| word == 0)
}

/// Recognize the tagged words written by [`put`], including a scalar with no trailing coefficients.
pub(crate) fn is_symbolic(limb: &[i64]) -> bool {
    let (&first, rest) = limb.split_first().expect("a limb has at least one coefficient");
    is_handle(first) && degree(first as Handle) <= limb.len() && rest.iter().all(|&word| word == tail(first as Handle))
}

fn tail(handle: Handle) -> i64 {
    if degree(handle) == 1 { 0 } else { NONE }
}

/// Refuses a window of coefficients.
pub(crate) fn assert_whole<A: ZnxView<Scalar = i64>>(a: &A) {
    assert!(
        a.n() == a.n_full(),
        "the tracer takes a window of coefficients in a copy only"
    );
}

/// Leaves column `col` of `res` without symbolic content: [`get`] refuses its limbs.
pub(crate) fn void<R: ZnxViewMut<Scalar = i64>>(res: &mut R, col: usize) {
    assert_whole(res);
    for j in 0..res.size() {
        res.at_mut(col, j).fill(NONE);
    }
}

/// Writes the symbolic content of a limb. A constant has no coefficient after the first.
pub(crate) fn put(limb: &mut [i64], handle: Handle) {
    limb.fill(tail(handle));
    limb[0] = handle as i64;
}

fn same_degree(res: usize, a: usize) {
    assert!(res == a, "the tracer does not embed an operand of another degree");
}

/// The limbs of column `col` of `a`.
pub(crate) fn column<A: ZnxView<Scalar = i64>>(a: &A, col: usize) -> Vec<Handle> {
    assert_whole(a);
    (0..a.size()).map(|j| get(a.at(col, j))).collect()
}

/// The limbs of column `col` of `a`, which may be the first coefficients of a longer column.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) fn kept_column<A: ZnxView<Scalar = i64>>(a: &A, col: usize) -> Vec<Handle> {
    assert_whole(a);
    (0..a.size()).map(|j| kept(a.at(col, j))).collect()
}

/// Writes value `value` into column `col` of `res`, limb by limb, or zero with `None`.
pub(crate) fn write<R: ZnxViewMut<Scalar = i64>>(state: &mut State, res: &mut R, col: usize, value: Option<usize>) {
    assert_whole(res);
    for j in 0..res.size() {
        let handle: Handle = value.map_or(0, |value| state.leaf(value, j));
        put(res.at_mut(col, j), handle);
    }
}

/// `res[j] = a[j]`, zero past `a`.
pub(crate) fn copy<R, A>(res: &mut R, res_col: usize, a: &A, a_col: usize)
where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
{
    stride(res, res_col, a, a_col, 1, 0);
}

/// `res[j] = a[j]`, zero past `a`, where `res` and `a` may be windows of coefficients.
///
/// The first coefficients of a column keep its content, whose degree tells [`get`] to refuse them.
///
/// # Panics
///
/// If a window reads coefficients after the first ones of a column that has some, or is written anything but a
/// constant or a zero-padded column at its first coefficients, over zeros.
pub(crate) fn copy_window<R, A>(state: &State, res: &mut R, res_col: usize, a: &A, a_col: usize)
where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
{
    same_degree(res.n(), a.n());
    let (n, first, whole): (usize, bool, bool) = (res.n(), res.coeff_offset() == 0, res.n() == res.n_full());
    let limbs: Vec<Handle> = (0..res.size())
        .map(|j| if j < a.size() { kept(a.at(a_col, j)) } else { 0 })
        .collect();
    assert!(
        a.n() == a.n_full() || limbs.iter().all(|&x| degree(x) == 1 || degree(x) >= a.n_full()),
        "the first coefficients of a column of a smaller degree have no symbolic content"
    );
    let fits = |x: Handle| x == 0 || first && (degree(x) == 1 || state.is_padded(x, n));
    assert!(
        whole
            || limbs
                .iter()
                .enumerate()
                .all(|(j, &x)| kept(res.at(res_col, j)) == 0 && fits(x)),
        "a window of coefficients takes a constant or a zero-padded column, over zeros"
    );
    for (j, x) in limbs.into_iter().enumerate() {
        put(res.at_mut(res_col, j), x);
    }
}

/// `res[j] = a[offset + j * step]` while that limb exists, zero after.
pub(crate) fn stride<R, A>(res: &mut R, res_col: usize, a: &A, a_col: usize, step: usize, offset: usize)
where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
{
    assert!(step >= 1, "a step over limbs is at least one");
    assert_whole(res);
    assert_whole(a);
    same_degree(res.n(), a.n());
    for j in 0..res.size() {
        let limb: usize = offset + j * step;
        let handle: Handle = match j < a.size().div_ceil(step) && limb < a.size() {
            true => get(a.at(a_col, limb)),
            false => 0,
        };
        put(res.at_mut(res_col, j), handle);
    }
}

/// `res[j] = a[j] + sign * b[j]`, an absent limb zero.
#[allow(clippy::too_many_arguments)]
pub(crate) fn zip<R, A, B>(state: &mut State, res: &mut R, res_col: usize, a: &A, a_col: usize, b: &B, b_col: usize, sign: i64)
where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
    B: ZnxView<Scalar = i64>,
{
    assert_whole(res);
    assert_whole(a);
    assert_whole(b);
    assert!(a.n() == res.n() || a.is_dense() && res.n().is_multiple_of(a.n()));
    assert!(b.n() == res.n() || b.is_dense() && res.n().is_multiple_of(b.n()));
    for j in 0..res.size() {
        let x: Handle = if j < a.size() { get(a.at(a_col, j)) } else { 0 };
        let y: Handle = if j < b.size() { get(b.at(b_col, j)) } else { 0 };
        let handle: Handle = state.add(x, y, sign);
        put(res.at_mut(res_col, j), handle);
    }
}

/// Copies an operand from a permitted embedding slot.
pub(crate) fn include<R: ZnxViewMut<Scalar = i64>, A: ZnxView<Scalar = i64>>(res: &mut R, res_col: usize, a: &A, a_col: usize) {
    if res.n() == a.n() {
        return copy(res, res_col, a, a_col);
    }
    assert_whole(res);
    assert!(a.is_dense() && res.n().is_multiple_of(a.n()));
    for j in 0..res.size() {
        let handle = if j < a.size() { get(a.at(a_col, j)) } else { 0 };
        put(res.at_mut(res_col, j), handle);
    }
}

/// The inclusion of `a` in the ring of `res`. A limb of `a` that has no content of its own leaves one without: the
/// key setup of a blind rotation reads each coefficient of a secret as a column, then declares what it is.
pub(crate) fn embed<R: ZnxViewMut<Scalar = i64>, A: ZnxView<Scalar = i64>>(res: &mut R, res_col: usize, a: &A, a_col: usize) {
    assert_whole(res);
    assert!(a.is_dense() && res.n().is_multiple_of(a.n()));
    for j in 0..res.size() {
        let limb: &[i64] = if j < a.size() { a.at(a_col, j) } else { &[0] };
        match usize::try_from(limb[0]) {
            Ok(handle) if has_content(limb) && degree(handle) <= limb.len() => put(res.at_mut(res_col, j), handle),
            _ => res.at_mut(res_col, j).fill(NONE),
        }
    }
}

/// `res[j] = f(a[j])` where `a[j]` exists, zero elsewhere.
pub(crate) fn map<R, A>(
    state: &mut State,
    res: &mut R,
    res_col: usize,
    a: &A,
    a_col: usize,
    mut f: impl FnMut(&mut State, Handle) -> Handle,
) where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
{
    assert_whole(res);
    assert_whole(a);
    same_degree(res.n(), a.n());
    for j in 0..res.size() {
        let handle: Handle = if j < a.size() { f(state, get(a.at(a_col, j))) } else { 0 };
        put(res.at_mut(res_col, j), handle);
    }
}

/// `res[j] = f(res[j], a[j])` where `a[j]` exists, `rest(res[j])` elsewhere.
pub(crate) fn update<R, A>(
    state: &mut State,
    res: &mut R,
    res_col: usize,
    a: &A,
    a_col: usize,
    mut f: impl FnMut(&mut State, Handle, Handle) -> Handle,
    mut rest: impl FnMut(&mut State, Handle) -> Handle,
) where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
{
    assert_whole(res);
    assert_whole(a);
    assert!(a.n() == res.n() || a.is_dense() && res.n().is_multiple_of(a.n()));
    for j in 0..res.size() {
        let held: Handle = get(res.at(res_col, j));
        let handle: Handle = if j < a.size() {
            let rhs = get(a.at(a_col, j));
            f(state, held, rhs)
        } else {
            rest(state, held)
        };
        put(res.at_mut(res_col, j), handle);
    }
}

/// `res[j] = f(res[j])` on every limb.
pub(crate) fn apply<R>(state: &mut State, res: &mut R, res_col: usize, mut f: impl FnMut(&mut State, Handle) -> Handle)
where
    R: ZnxViewMut<Scalar = i64>,
{
    assert_whole(res);
    for j in 0..res.size() {
        let handle: Handle = f(state, get(res.at(res_col, j)));
        put(res.at_mut(res_col, j), handle);
    }
}
