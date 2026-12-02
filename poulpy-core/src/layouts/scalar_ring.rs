//! The arithmetic of the scalars that [`Diagonals`](super::Diagonals) maps and BSGS polynomial decompositions
//! ([`BSGSPolynomial::decompose_with`](super::BSGSPolynomial::decompose_with)) hold, done by a ring value:
//! [`PlainRing`] for a number, [`ZqRing`] for the residues of a modulus of `Z/q` a backend instantiates.

use std::ops::{Mul, Sub};

use dashu_int::IBig;
use num_traits::Zero;
use poulpy_hal::api::{ZqAdd, ZqFromIBig, ZqMul, ZqSub};

/// The arithmetic of a scalar `T`, done by a ring value: [`PlainRing`] for a number, a precomputed modulus of `Z/q` in
/// a [`ZqRing`] for its residues, so a value holds the scalar itself and the ring carries what its arithmetic needs.
pub trait ScalarRing<T> {
    /// The additive identity.
    fn zero(&self) -> T;
    /// `res += a`.
    fn add_assign(&self, res: &mut T, a: &T);
    /// `res -= a`.
    fn sub_assign(&self, res: &mut T, a: &T);
    /// Returns `a b`.
    fn mul(&self, a: &T, b: &T) -> T;
}

/// The arithmetic of a number (`f64`, `i64`, an extended-precision float), which needs nothing beside its values:
/// every [`PlainScalar`], so a scalar holding heap storage takes a ring of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlainRing;

/// A number [`PlainRing`] does the arithmetic of: `Copy`, with `Zero`, `-` and `*`, blanket-implemented, the bound of
/// generic code over the real scalars of a scheme.
pub trait PlainScalar: Copy + Zero + Sub<Output = Self> + Mul<Output = Self> {}

impl<T: Copy + Zero + Sub<Output = T> + Mul<Output = T>> PlainScalar for T {}

impl<T: PlainScalar> ScalarRing<T> for PlainRing {
    fn zero(&self) -> T {
        T::zero()
    }
    fn add_assign(&self, res: &mut T, a: &T) {
        *res = *res + *a;
    }
    fn sub_assign(&self, res: &mut T, a: &T) {
        *res = *res - *a;
    }
    fn mul(&self, a: &T, b: &T) -> T {
        *a * *b
    }
}

/// The arithmetic of residues `W` in `[0, q)` by their modulus, a precomputed `M` of `Z/q` a backend instantiates.
///
/// Every residue given to the ring, terms and inputs included, lies in `[0, q)`: a caller obligation, unchecked.
#[derive(Clone, Debug)]
pub struct ZqRing<M>(pub M);

impl<W, M> ScalarRing<W> for ZqRing<M>
where
    M: ZqAdd<W> + ZqSub<W> + ZqMul<W> + ZqFromIBig<W>,
{
    fn zero(&self) -> W {
        self.0.zq_from_ibig(&IBig::ZERO)
    }
    fn add_assign(&self, res: &mut W, a: &W) {
        *res = self.0.zq_add(res, a);
    }
    fn sub_assign(&self, res: &mut W, a: &W) {
        *res = self.0.zq_sub(res, a);
    }
    fn mul(&self, a: &W, b: &W) -> W {
        self.0.zq_mul(a, b)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Arithmetic modulo an odd `q` below `2^31`, on `u64` residues.
    pub(crate) struct SmallModulus(pub(crate) u64);

    impl ZqAdd<u64> for SmallModulus {
        fn zq_add(&self, a: &u64, b: &u64) -> u64 {
            (a + b) % self.0
        }
    }

    impl ZqSub<u64> for SmallModulus {
        fn zq_sub(&self, a: &u64, b: &u64) -> u64 {
            (a + self.0 - b) % self.0
        }
    }

    impl ZqMul<u64> for SmallModulus {
        fn zq_mul(&self, a: &u64, b: &u64) -> u64 {
            (a * b) % self.0
        }
    }

    impl ZqFromIBig<u64> for SmallModulus {
        fn zq_from_ibig(&self, value: &IBig) -> u64 {
            let q = IBig::from(self.0);
            u64::try_from(((value % &q) + &q) % &q).expect("a residue fits the word")
        }
    }
}
