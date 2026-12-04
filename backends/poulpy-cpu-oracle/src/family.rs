//! What distinguishes the two oracles: the transform, its word types, the
//! arithmetic on transformed words and the sampler of the secret and noise laws.
//! Everything else is shared.

use std::{fmt::Debug, hash::Hash};

use poulpy_hal::{
    layouts::{BigWord, DftWord, ZnxViewMut},
    prng::PRNG,
    sampling::{Distribution, Noise},
    source::PrivateSeed,
};

use crate::sampling::{add_noise, secret_model};

/// Integer word of the coefficient and big layouts, with wrapping arithmetic.
pub trait Int: Copy + Default + Eq + Debug + Send + Sync + 'static + From<i64> + Into<i128> {
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn neg(self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn shl(self, shift: u32) -> Self;
}

macro_rules! impl_int {
    ($t:ty) => {
        impl Int for $t {
            fn add(self, other: Self) -> Self {
                self.wrapping_add(other)
            }
            fn sub(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }
            fn neg(self) -> Self {
                self.wrapping_neg()
            }
            fn mul(self, other: Self) -> Self {
                self.wrapping_mul(other)
            }
            fn shl(self, shift: u32) -> Self {
                self.wrapping_shl(shift)
            }
        }
    };
}

impl_int!(i64);
impl_int!(i128);

/// A transform family: FFT over `f64` or NTT over four primes.
pub trait DFTFamily: Copy + Eq + Hash + Debug + Send + Sync + 'static {
    /// Word of the transformed layouts, one per coefficient.
    type Dft: DftWord + Copy + Default + Debug + Send + Sync;
    /// Word of the big coefficient layout.
    type Big: BigWord + Int;
    /// Transform tables for one degree.
    type Table: Send + Sync;

    fn table(n: usize) -> Self::Table;

    /// `res = DFT(a)`, `n = a.len()`.
    fn forward(table: &Self::Table, res: &mut [Self::Dft], a: &[i64]);

    /// `res = IDFT(a)`, the exact integer coefficients.
    fn inverse(table: &Self::Table, res: &mut [Self::Big], a: &[Self::Dft]);

    /// Embeds `DFT_n(a)` into `DFT_N(a(X^(N/n)))` without returning to coefficients.
    /// Both degrees must be powers of two, with `N >= n`, and valid for this family.
    fn dft_embed(res: &mut [Self::Dft], a: &[Self::Dft]);

    fn dft_add(a: Self::Dft, b: Self::Dft) -> Self::Dft;

    fn dft_neg(a: Self::Dft) -> Self::Dft;

    /// `res += a * b` on transformed polynomials.
    fn mul_acc(res: &mut [Self::Dft], a: &[Self::Dft], b: &[Self::Dft]);

    /// `res *= a` on transformed polynomials.
    fn mul_assign(res: &mut [Self::Dft], a: &[Self::Dft]);

    /// `res = DFT(sigma_p(IDFT(a)))`, a permutation of the evaluations.
    fn dft_automorphism(p: i64, res: &mut [Self::Dft], a: &[Self::Dft]);

    /// The degree-`2n` spectrum, `n = a.len()`, of a conjugate-invariant
    /// element whose first `n` slots are `a`: its values on the other root of
    /// each conjugate pair.
    fn ci_expand(res: &mut [Self::Dft], a: &[Self::Dft]);

    /// `res += a * b` on conjugate-invariant spectra, slot by slot.
    fn ci_mul_acc(res: &mut [Self::Dft], a: &[Self::Dft], b: &[Self::Dft]);

    /// `res *= a` on conjugate-invariant spectra, slot by slot.
    fn ci_mul_assign(res: &mut [Self::Dft], a: &[Self::Dft]);

    /// Writes into `res` the secret that `dist` and `seed` fix under `P` at degree `res.len()`. The default draws
    /// with the model of the sampling laws.
    fn sample_secret<P: PRNG>(res: &mut [i64], dist: Distribution, seed: &PrivateSeed) {
        res.copy_from_slice(&secret_model::<P>(dist, seed, res.len()));
    }

    /// Adds to column `col` of the coefficient layout `res` the noise that `noise` and `seed` fix under `P`, as
    /// digits at radix `base2k` down to precision `k`. The default draws with the model of the sampling laws.
    fn sample_noise<P: PRNG, R: ZnxViewMut>(base2k: usize, k: usize, res: &mut R, col: usize, noise: Noise, seed: &PrivateSeed)
    where
        R::Scalar: Int,
    {
        add_noise::<P, R>(base2k, k, res, col, noise, seed);
    }

    /// [`Self::sample_noise`] on the big coefficient layout.
    fn sample_big_noise<P: PRNG, R: ZnxViewMut>(
        base2k: usize,
        k: usize,
        res: &mut R,
        col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) where
        R::Scalar: Int,
    {
        add_noise::<P, R>(base2k, k, res, col, noise, seed);
    }
}

/// `bitrev(i)` over `bits` bits.
pub(crate) fn bitrev(i: usize, bits: u32) -> usize {
    if bits == 0 {
        0
    } else {
        i.reverse_bits() >> (usize::BITS - bits)
    }
}
