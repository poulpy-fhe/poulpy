//! Mixed-degree coefficient-domain add and sub.
//!
//! A degree-`n` operand, `n` a power-of-two divisor of the destination degree
//! `N`, stands for its ring embedding: coefficient `k` lands on coefficient
//! `k * N / n` of the destination and every other coefficient of the embedding
//! is zero. These kernels read the `n` stored coefficients
//! with a stride and never build the embedding. They are the fallback the
//! dense portable kernels take when an operand's degree differs from the
//! destination's; a call whose operands all share the destination degree
//! never reaches them. Each kernel checks every operand with
//! [`check_embedded_operand`] at entry, before any write.

use crate::layouts::{ZnxView, ZnxViewMut, check_embedded_degree, check_embedded_operand};

/// The word types the strided kernels run on: the coefficient word `i64` and
/// the NTT big word `i128`.
pub trait MixedWord: Copy {
    const ZERO: Self;
    fn wadd(self, other: Self) -> Self;
    fn wsub(self, other: Self) -> Self;
    fn wneg(self) -> Self;
}

macro_rules! impl_mixed_word {
    ($($t:ty),*) => {$(
        impl MixedWord for $t {
            const ZERO: Self = 0;
            #[inline(always)]
            fn wadd(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn wsub(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }
            #[inline(always)]
            fn wneg(self) -> Self {
                self.wrapping_neg()
            }
        }
    )*};
}
impl_mixed_word!(i64, i128);

/// The embedding gap `res_n / n` of a degree-`n` operand into degree `res_n`.
///
/// Panics through [`check_embedded_degree`] unless `n` is a power of two that
/// divides `res_n`; a larger degree is not an embedding and is rejected here,
/// once, at kernel entry.
pub fn embedding_gap_portable(res_n: usize, n: usize) -> usize {
    check_embedded_degree(res_n, n);
    res_n / n
}

/// `res[k * gap] += a[k]` for every coefficient `k` of `a`, `gap = res.len() / a.len()`.
#[inline(always)]
pub fn znx_add_strided_portable<T: MixedWord, U: Copy + Into<T>>(res: &mut [T], a: &[U]) {
    debug_assert!(
        res.len().is_multiple_of(a.len()),
        "res.len():{} not a multiple of a.len():{}",
        res.len(),
        a.len()
    );
    let gap = res.len() / a.len();
    res.iter_mut()
        .step_by(gap)
        .zip(a.iter())
        .for_each(|(r, &x)| *r = r.wadd(x.into()));
}

/// `res[k * gap] -= a[k]` for every coefficient `k` of `a`, `gap = res.len() / a.len()`.
#[inline(always)]
pub fn znx_sub_strided_portable<T: MixedWord, U: Copy + Into<T>>(res: &mut [T], a: &[U]) {
    debug_assert!(
        res.len().is_multiple_of(a.len()),
        "res.len():{} not a multiple of a.len():{}",
        res.len(),
        a.len()
    );
    let gap = res.len() / a.len();
    res.iter_mut()
        .step_by(gap)
        .zip(a.iter())
        .for_each(|(r, &x)| *r = r.wsub(x.into()));
}

/// `res[k * gap] = a[k]` for every coefficient `k` of `a`, `gap = res.len() / a.len()`;
/// every coefficient of `res` off the stride is zero.
#[inline(always)]
pub fn znx_set_strided_portable<T: MixedWord, U: Copy + Into<T>>(res: &mut [T], a: &[U]) {
    debug_assert!(
        res.len().is_multiple_of(a.len()),
        "res.len():{} not a multiple of a.len():{}",
        res.len(),
        a.len()
    );
    let gap = res.len() / a.len();
    res.fill(T::ZERO);
    res.iter_mut().step_by(gap).zip(a.iter()).for_each(|(r, &x)| *r = x.into());
}

/// `res[res_col] = a[a_col]`, `a` embedded into `res`'s degree and each
/// coefficient widened; limbs of `res` past `a.size()` are zero.
pub fn vec_znx_from_small_mixed_portable<R, A>(res: &mut R, res_col: usize, a: &A, a_col: usize)
where
    R: ZnxViewMut,
    A: ZnxView,
    R::Scalar: MixedWord,
    A::Scalar: Into<R::Scalar>,
{
    check_embedded_operand(res.n(), a);
    let a_size = a.size();
    for j in 0..res.size() {
        let r = res.at_mut(res_col, j);
        if j < a_size {
            znx_set_strided_portable(r, a.at(a_col, j));
        } else {
            r.fill(R::Scalar::ZERO);
        }
    }
}

/// `res[res_col] = a[a_col] + b[b_col]`, each operand embedded into `res`'s degree;
/// limbs past an operand's size read as zero, every limb of `res` is written.
pub fn vec_znx_add_mixed_portable<R, A, B>(res: &mut R, res_col: usize, a: &A, a_col: usize, b: &B, b_col: usize)
where
    R: ZnxViewMut,
    A: ZnxView,
    B: ZnxView,
    R::Scalar: MixedWord,
    A::Scalar: Into<R::Scalar>,
    B::Scalar: Into<R::Scalar>,
{
    check_embedded_operand(res.n(), a);
    check_embedded_operand(res.n(), b);
    let (a_size, b_size) = (a.size(), b.size());
    for j in 0..res.size() {
        let r = res.at_mut(res_col, j);
        r.fill(R::Scalar::ZERO);
        if j < a_size {
            znx_add_strided_portable(r, a.at(a_col, j));
        }
        if j < b_size {
            znx_add_strided_portable(r, b.at(b_col, j));
        }
    }
}

/// `res[res_col] = a[a_col] - b[b_col]`, as [`vec_znx_add_mixed_portable`].
pub fn vec_znx_sub_mixed_portable<R, A, B>(res: &mut R, res_col: usize, a: &A, a_col: usize, b: &B, b_col: usize)
where
    R: ZnxViewMut,
    A: ZnxView,
    B: ZnxView,
    R::Scalar: MixedWord,
    A::Scalar: Into<R::Scalar>,
    B::Scalar: Into<R::Scalar>,
{
    check_embedded_operand(res.n(), a);
    check_embedded_operand(res.n(), b);
    let (a_size, b_size) = (a.size(), b.size());
    for j in 0..res.size() {
        let r = res.at_mut(res_col, j);
        r.fill(R::Scalar::ZERO);
        if j < a_size {
            znx_add_strided_portable(r, a.at(a_col, j));
        }
        if j < b_size {
            znx_sub_strided_portable(r, b.at(b_col, j));
        }
    }
}

/// `res[res_col] += a[a_col]` over the first `min(res.size(), a.size())` limbs.
pub fn vec_znx_add_assign_mixed_portable<R, A>(res: &mut R, res_col: usize, a: &A, a_col: usize)
where
    R: ZnxViewMut,
    A: ZnxView,
    R::Scalar: MixedWord,
    A::Scalar: Into<R::Scalar>,
{
    check_embedded_operand(res.n(), a);
    for j in 0..res.size().min(a.size()) {
        znx_add_strided_portable(res.at_mut(res_col, j), a.at(a_col, j));
    }
}

/// `res[res_col] -= a[a_col]` over the first `min(res.size(), a.size())` limbs.
pub fn vec_znx_sub_assign_mixed_portable<R, A>(res: &mut R, res_col: usize, a: &A, a_col: usize)
where
    R: ZnxViewMut,
    A: ZnxView,
    R::Scalar: MixedWord,
    A::Scalar: Into<R::Scalar>,
{
    check_embedded_operand(res.n(), a);
    for j in 0..res.size().min(a.size()) {
        znx_sub_strided_portable(res.at_mut(res_col, j), a.at(a_col, j));
    }
}

/// `res[res_col] = a[a_col] - res[res_col]`: every limb of `res` is negated, the
/// first `min(res.size(), a.size())` then gain `a`.
pub fn vec_znx_sub_negate_assign_mixed_portable<R, A>(res: &mut R, res_col: usize, a: &A, a_col: usize)
where
    R: ZnxViewMut,
    A: ZnxView,
    R::Scalar: MixedWord,
    A::Scalar: Into<R::Scalar>,
{
    check_embedded_operand(res.n(), a);
    let a_size = a.size();
    for j in 0..res.size() {
        let r = res.at_mut(res_col, j);
        r.iter_mut().for_each(|x| *x = x.wneg());
        if j < a_size {
            znx_add_strided_portable(r, a.at(a_col, j));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        vec_znx_add_assign_mixed_portable, vec_znx_add_mixed_portable, vec_znx_from_small_mixed_portable,
        vec_znx_sub_assign_mixed_portable, vec_znx_sub_mixed_portable, vec_znx_sub_negate_assign_mixed_portable,
    };
    use crate::layouts::{Standard, VecZnxOwned, ZnxView, ZnxViewMut};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    type Kernel<'a> = &'a dyn Fn(&mut VecZnxOwned<i64, Standard>);

    #[test]
    fn test_mixed_window_requires_dense_embedding() {
        let column = || VecZnxOwned::<i64, Standard>::from_bytes(16, 1, 1, vec![0; 16 * size_of::<i64>()]);
        let aligned = column().window_coeffs(1, 12);
        let short = column().window_coeffs(1, 4);
        let mut dst = column().window_coeffs(2, 12);
        dst.at_mut(0, 0).fill(17);
        let kernels: [Kernel<'_>; 6] = [
            &|dst| vec_znx_add_mixed_portable(dst, 0, &aligned, 0, &short, 0),
            &|dst| vec_znx_sub_mixed_portable(dst, 0, &short, 0, &aligned, 0),
            &|dst| vec_znx_add_assign_mixed_portable(dst, 0, &short, 0),
            &|dst| vec_znx_sub_assign_mixed_portable(dst, 0, &short, 0),
            &|dst| vec_znx_sub_negate_assign_mixed_portable(dst, 0, &short, 0),
            &|dst| vec_znx_from_small_mixed_portable(dst, 0, &short, 0),
        ];
        for (i, kernel) in kernels.iter().enumerate() {
            let error = catch_unwind(AssertUnwindSafe(|| kernel(&mut dst))).unwrap_err();
            assert_eq!(
                (i, error.downcast_ref::<&str>()),
                (i, Some(&"operand degree does not embed into the result degree"))
            );
            assert_eq!((i, dst.at(0, 0)), (i, &[17; 12][..]));
        }
    }
}
