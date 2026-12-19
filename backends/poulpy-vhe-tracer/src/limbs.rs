//! Limb-wise combinators over the symbolic content of the limbs of a vector. A limb past the size of an operand
//! reads as absent, and a limb of the output no input reaches is zero.

use poulpy_hal::layouts::{ZnxView, ZnxViewMut};

use crate::state::{Handle, State};

/// The symbolic content of a limb: its first word.
pub(crate) fn get(limb: &[i64]) -> Handle {
    usize::try_from(limb[0])
        .expect("a limb holds no symbolic content: it was written outside the traced kernels, or is the carry of a rounding")
}

/// Leaves column `col` of `res` without symbolic content: [`get`] refuses its limbs.
pub(crate) fn void<R: ZnxViewMut<Scalar = i64>>(res: &mut R, col: usize) {
    for j in 0..res.size() {
        res.at_mut(col, j)[0] = -1;
    }
}

/// Writes the symbolic content of a limb.
pub(crate) fn put(limb: &mut [i64], handle: Handle) {
    limb[0] = handle as i64;
}

fn same_degree(res: usize, a: usize) {
    assert_eq!(res, a, "the tracer does not embed an operand of another degree");
}

/// The limbs of column `col` of `a`.
pub(crate) fn column<A: ZnxView<Scalar = i64>>(a: &A, col: usize) -> Vec<Handle> {
    (0..a.size()).map(|j| get(a.at(col, j))).collect()
}

/// Writes value `value` into column `col` of `res`, limb by limb, or zero with `None`.
pub(crate) fn write<R: ZnxViewMut<Scalar = i64>>(state: &mut State, res: &mut R, col: usize, value: Option<usize>) {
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

/// `res[j] = a[offset + j * step]` while that limb exists, zero after.
pub(crate) fn stride<R, A>(res: &mut R, res_col: usize, a: &A, a_col: usize, step: usize, offset: usize)
where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
{
    assert!(step >= 1, "a step over limbs is at least one");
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
pub(crate) fn zip<R, A, B>(state: &mut State, res: &mut R, res_col: usize, a: &A, a_col: usize, b: &B, b_col: usize, sign: i64)
where
    R: ZnxViewMut<Scalar = i64>,
    A: ZnxView<Scalar = i64>,
    B: ZnxView<Scalar = i64>,
{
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
    assert!(a.is_dense() && res.n().is_multiple_of(a.n()));
    for j in 0..res.size() {
        let handle = if j < a.size() { get(a.at(a_col, j)) } else { 0 };
        put(res.at_mut(res_col, j), handle);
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
    for j in 0..res.size() {
        let handle: Handle = f(state, get(res.at(res_col, j)));
        put(res.at_mut(res_col, j), handle);
    }
}
