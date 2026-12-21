//! The GBFV plaintext modulus `t(X)` and its inverse.

use std::fmt;

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, Gcd, RemEuclid, UnsignedAbs},
};
use poulpy_core::layouts::TorusPrecision;
use sha2::{Digest, Sha256};

use super::coeffs::balanced_width;
use crate::numerics::{centered_rem, log2, negacyclic_mul, norm_and_adjugate};

/// GBFV plaintext modulus: a non-zero, non-unit element `t(X)` of a power-of-two
/// cyclotomic ring, together with its inverse.
///
/// The caller gives `t` in any subring `Z[X]/(X^n + 1)` that contains it, as its `n`
/// coefficients. [`GBFVPlaintextModulus::new`] stores it in the smallest such subring,
/// of degree [`GBFVPlaintextModulus::n`]: `X^32 - 2` given at degree 512 is stored as
/// `X - 2` at degree 16. Every value stands for its embedding `X -> X^(N/n)` into the
/// encryption ring of degree `N`.
///
/// The inverse is stored as the irreducible fraction
/// `1/t = numerator / characteristic` in `Q[X]/(X^n + 1)`: `numerator` is a ring
/// element of the same subring and `characteristic` a positive integer, with no common
/// factor between `characteristic` and all coefficients of `numerator`. The denominator
/// is then the smallest positive integer in the ideal `(t)`: the characteristic of the
/// plaintext ring `Z[X]/(X^n + 1, t)`, and of `Z[X]/(X^N + 1, t)`.
///
/// The objects under a plaintext modulus record its [`GBFVPlaintextModulusId`], not `t`.
#[derive(Clone, PartialEq, Eq)]
pub struct GBFVPlaintextModulus {
    /// Coefficients of `t` in its smallest subring, lowest degree first.
    ptxt_mod: Vec<IBig>,
    /// The identifier of `t`.
    id: GBFVPlaintextModulusId,
    /// Coefficients of the numerator of `1/t`, in the same subring.
    numerator: Vec<IBig>,
    /// Denominator of `1/t`.
    characteristic: UBig,
    /// Absolute norm `|N(t)|` of `t` in its smallest subring.
    norm: UBig,
}

/// The most coefficients of `t` its `Debug` prints.
const DEBUG_COEFFS: usize = 16;

/// The identifier of a [`GBFVPlaintextModulus`], which GBFV ciphertexts and the objects
/// prepared for a plaintext modulus record in place of `t`: the operations refuse operands that
/// record different ones, and a ciphertext serializes it.
///
/// It holds the degree `n_t` of the smallest subring holding `t`, which the automorphisms and
/// the scaled trace check, and a digest of `t`: the first 16 bytes of the SHA-256 digest of the
/// domain tag `poulpy-gbfv/plaintext-modulus/v1`, then `n_t` and the width `w` in bytes of the
/// coefficients of `t`, each a little-endian `u64`, then its `n_t` coefficients, lowest degree
/// first, each in `w` bytes of little-endian two's complement, `w` the fewest that hold all of
/// them. Equal moduli have equal identifiers wherever and whenever they are built, whatever
/// degree `t` is given at; two different moduli share one with probability about `2^-128`. It
/// checks that operands belong together, it does not authenticate them: a stream can record any
/// identifier.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GBFVPlaintextModulusId {
    n: u32,
    digest: [u8; GBFVPlaintextModulusId::DIGEST_BYTES],
}

impl GBFVPlaintextModulusId {
    /// The size of [`Self::to_bytes`]: the little-endian `u32` degree `n_t`, then the digest.
    pub const BYTES: usize = 4 + Self::DIGEST_BYTES;

    /// The size of the digest of `t`, in bytes.
    const DIGEST_BYTES: usize = 16;

    /// The domain tag the digest starts with.
    const DOMAIN: &'static [u8] = b"poulpy-gbfv/plaintext-modulus/v1";

    /// The identifier of `t`, given by its coefficients in its smallest subring.
    pub(crate) fn of(ptxt_mod: &[IBig]) -> Self {
        // Two's complement holds `c` in `bits(|c|) + 1` bits.
        let width: usize = ptxt_mod
            .iter()
            .map(|c| (c.unsigned_abs().bit_len() + 1).div_ceil(8))
            .max()
            .unwrap_or(1);
        let mut digest = Sha256::new();
        digest.update(Self::DOMAIN);
        digest.update((ptxt_mod.len() as u64).to_le_bytes());
        digest.update((width as u64).to_le_bytes());
        let modulus: IBig = IBig::ONE << (8 * width);
        for c in ptxt_mod {
            let wrapped: IBig = if *c < IBig::ZERO { c + &modulus } else { c.clone() };
            let mut bytes: Vec<u8> = UBig::try_from(wrapped)
                .expect("a wrapped coefficient is non-negative")
                .to_le_bytes()
                .into_vec();
            bytes.resize(width, 0);
            digest.update(&bytes);
        }
        let mut truncated = [0u8; Self::DIGEST_BYTES];
        truncated.copy_from_slice(&digest.finalize()[..Self::DIGEST_BYTES]);
        Self {
            n: u32::try_from(ptxt_mod.len()).expect("the degree of a plaintext modulus fits in u32"),
            digest: truncated,
        }
    }

    /// The degree `n_t` of the smallest subring `Z[X]/(X^n_t + 1)` holding `t`.
    pub fn n(self) -> usize {
        self.n as usize
    }

    /// The bytes of the identifier: the little-endian `u32` degree `n_t`, then the digest.
    pub fn to_bytes(self) -> [u8; Self::BYTES] {
        let mut bytes = [0u8; Self::BYTES];
        bytes[..4].copy_from_slice(&self.n.to_le_bytes());
        bytes[4..].copy_from_slice(&self.digest);
        bytes
    }

    /// The identifier of the bytes `bytes`, as [`Self::to_bytes`] gives them.
    ///
    /// # Errors
    ///
    /// A degree `n_t` that is not a power of two.
    pub fn from_bytes(bytes: [u8; Self::BYTES]) -> Result<Self> {
        let n: u32 = u32::from_le_bytes(bytes[..4].try_into().expect("four bytes"));
        ensure!(
            n.is_power_of_two(),
            "plaintext modulus identifier: the degree must be a power of two"
        );
        let mut digest = [0u8; Self::DIGEST_BYTES];
        digest.copy_from_slice(&bytes[4..]);
        Ok(Self { n, digest })
    }
}

impl fmt::Debug for GBFVPlaintextModulusId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GBFVPlaintextModulusId(n={}, ", self.n)?;
        for byte in self.digest {
            write!(f, "{byte:02x}")?;
        }
        write!(f, ")")
    }
}

impl fmt::Debug for GBFVPlaintextModulus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVPlaintextModulus")
            .field("n", &self.n())
            .field("id", &self.id)
            .field("ptxt_mod", &&self.ptxt_mod[..self.n().min(DEBUG_COEFFS)])
            .field("characteristic", &self.characteristic)
            .finish_non_exhaustive()
    }
}

impl GBFVPlaintextModulus {
    /// Builds the plaintext modulus from the coefficients of `t` in `Z[X]/(X^n + 1)`,
    /// `n = ptxt_mod.len()`, lowest degree first, and computes its inverse.
    ///
    /// The inverse is computed in the smallest subring holding `t`:
    /// 1. the norm `N(t)`, the product of all automorphisms of `t`;
    /// 2. the product `adj(t)` of all automorphisms of `t` except the identity, so
    ///    that `t * adj(t) = N(t)`;
    /// 3. with `g = gcd(N(t), coefficients of adj(t))`, `characteristic = |N(t)| / g`
    ///    and `numerator = sign(N(t)) * adj(t) / g`.
    ///
    /// Errors when `n` is not a power of two, or when `t` is zero or a unit.
    pub fn new(ptxt_mod: &[i64]) -> Result<Self> {
        Self::from_coeffs(ptxt_mod.iter().map(|&c| IBig::from(c)).collect())
    }

    /// [`Self::new`] on coefficients of any size, for a `t` with a coefficient beyond 64 bits.
    ///
    /// Errors as [`Self::new`].
    pub fn from_coeffs(ptxt_mod: Vec<IBig>) -> Result<Self> {
        ensure!(
            ptxt_mod.len().is_power_of_two(),
            "plaintext modulus: degree must be a power of two"
        );
        ensure!(
            ptxt_mod.iter().any(|c| *c != IBig::ZERO),
            "plaintext modulus: must be non-zero"
        );

        // `t` lies in `Z[X^g]`, `g` the largest power of two dividing `n` and every
        // exponent of a non-zero coefficient.
        let step: usize = ptxt_mod
            .iter()
            .enumerate()
            .filter(|(_, c)| **c != IBig::ZERO)
            .fold(
                ptxt_mod.len(),
                |g, (i, _)| {
                    if i == 0 { g } else { g.min(1 << i.trailing_zeros()) }
                },
            );
        let ptxt_mod: Vec<IBig> = ptxt_mod.into_iter().step_by(step).collect();

        let (norm, adjugate): (IBig, Vec<IBig>) = norm_and_adjugate(&ptxt_mod);

        let norm_abs: UBig = (&norm).unsigned_abs();
        let gcd: UBig = adjugate.iter().fold(norm_abs.clone(), |g, c| g.gcd(c.unsigned_abs()));
        let characteristic: UBig = &norm_abs / &gcd;
        ensure!(characteristic > UBig::ONE, "plaintext modulus: must not be a unit");

        // Divides by `sign(N(t)) * gcd`, so that the characteristic is positive.
        let divisor: IBig = if norm < IBig::ZERO {
            -IBig::from(gcd)
        } else {
            IBig::from(gcd)
        };
        let numerator: Vec<IBig> = adjugate.iter().map(|c| c / &divisor).collect();

        Ok(Self {
            id: GBFVPlaintextModulusId::of(&ptxt_mod),
            ptxt_mod,
            numerator,
            characteristic,
            norm: norm_abs,
        })
    }

    /// Coefficients of `t` in its smallest subring, lowest degree first.
    pub fn ptxt_mod(&self) -> &[IBig] {
        &self.ptxt_mod
    }

    /// The identifier of `t`, which the objects under it record.
    pub fn id(&self) -> GBFVPlaintextModulusId {
        self.id
    }

    /// The square `t^2` of the plaintext modulus, with its inverse, in the smallest subring
    /// that holds it.
    ///
    /// When `t` is a prime of degree one of characteristic `p`, as a batch encoder requires,
    /// `t^2` has characteristic `p^2` and vanishes at the roots of `t` modulo `p^2`, so it
    /// encodes with the same encoder (see
    /// [`GBFVBatchEncoder::supports`](super::GBFVBatchEncoder::supports)).
    pub fn square(&self) -> Result<Self> {
        Self::from_coeffs(negacyclic_mul(&self.ptxt_mod, &self.ptxt_mod))
    }

    /// Whether the ring element `a` lies in the ideal `(t)`: `a / t = a numerator /
    /// characteristic` is a ring element, every coefficient of `a numerator` a multiple of the
    /// characteristic.
    ///
    /// `a` is given in `Z[X]/(X^n + 1)`, `n = a.len()` a power of two, the operand of smaller
    /// degree standing for its embedding, as in [`Self::flatten`].
    pub(crate) fn ideal_contains(&self, a: &[IBig]) -> bool {
        let characteristic: IBig = IBig::from(self.characteristic.clone());
        negacyclic_mul(a, &self.numerator)
            .iter()
            .all(|c| (c % &characteristic) == IBig::ZERO)
    }

    /// Whether `self` and `other` generate the same ideal: each lies in the ideal of the other,
    /// so that they differ by a unit. They then define the same plaintext ring and slots, and
    /// either can stand for the other, for instance a short generator of `(t^2)` for the square
    /// [`Self::square`].
    pub(crate) fn generates_same_ideal(&self, other: &Self) -> bool {
        self.characteristic == other.characteristic
            && self.ideal_contains(&other.ptxt_mod)
            && other.ideal_contains(&self.ptxt_mod)
    }

    /// Coefficients of the numerator of `1/t`, in the subring of `t`, lowest degree first.
    pub fn numerator(&self) -> &[IBig] {
        &self.numerator
    }

    /// Denominator of `1/t`: the characteristic of the plaintext ring.
    pub fn characteristic(&self) -> &UBig {
        &self.characteristic
    }

    /// Absolute norm `|N(t)|` of `t` from its smallest subring down to `Z`.
    pub(crate) fn norm(&self) -> &UBig {
        &self.norm
    }

    /// Degree `n` of the smallest subring `Z[X]/(X^n + 1)` holding `t`.
    pub fn n(&self) -> usize {
        self.ptxt_mod.len()
    }

    /// Base-2 logarithm of [`Self::n`].
    pub fn log_n(&self) -> usize {
        self.n().trailing_zeros() as usize
    }

    /// An encoded width that holds every coefficient [`Self::flatten`] returns and every
    /// coefficient decryption writes: `bits(|t|_1) + 2`. Those coefficients are at most
    /// `|t|_1 / 2`, as every coefficient of `r / t` lies in `[-1/2, 1/2)`, and
    /// `|t|_1 (1/2 + 2^-base2k) + 1/2` for `round(t y)` with `y` in centered digits, both
    /// below `2^bits(|t|_1)` in absolute value, which balanced digits of that width hold at
    /// any `base2k >= 2`, as do those of the multiples of `base2k` above it.
    pub fn plaintext_min_k(&self) -> TorusPrecision {
        let norm: UBig = self.ptxt_mod.iter().map(|c| c.unsigned_abs()).sum();
        TorusPrecision(balanced_width(norm.bit_len()) as u32)
    }

    /// Remaining noise budget, in bits, of a ciphertext of precision `k` under `t`, from its
    /// phase `y / 2^width`, `y` given by its integer coefficients, with
    /// the ciphertext modulus `q = 2^k`,
    ///
    /// ```text
    /// log2(2^width / max(max_i |2 z_i|, max_j |t_j| 2^(width - k))),
    /// ```
    ///
    /// with `z = t * y` in `Z[X]/(X^n + 1)` reduced into `[-2^(width-1), 2^(width-1))`. As
    /// `t` times the encoded message is an integer, `z / 2^width` is `t` times the noise; the
    /// term in `t` caps the budget of a noiseless phase at `log2(q / max_j |t_j|)`.
    ///
    /// Errors when `y` is not of a power-of-two degree at least that of `t`, or `k` is not in
    /// `1..=width`.
    pub fn noise_budget(&self, y: &[IBig], width: usize, k: usize) -> Result<f64> {
        ensure!(
            y.len().is_power_of_two() && y.len() >= self.n(),
            "noise budget: phase degree must be a power of two at least that of t"
        );
        ensure!(k > 0 && k <= width, "noise budget: precision must be in 1..=width");
        let modulus: IBig = IBig::ONE << width;
        let half: IBig = IBig::ONE << (width - 1);
        let noise: UBig = negacyclic_mul(y, &self.ptxt_mod)
            .into_iter()
            .map(|z| (IBig::from((z + &half).rem_euclid(&modulus)) - &half).unsigned_abs() << 1)
            .max()
            .unwrap_or(UBig::ZERO);
        let cap: UBig = self.ptxt_mod.iter().map(|c| c.unsigned_abs()).max().unwrap_or(UBig::ZERO) << (width - k);
        Ok(width as f64 - log2(&noise.max(cap)))
    }

    /// Unique representative `r` of `a` modulo `t`: `r = a - t * q` for a ring element
    /// `q`, such that every coefficient of `r / t` lies in `[-1/2, 1/2)`.
    ///
    /// `a` is given in `Z[X]/(X^n + 1)`, `n = a.len()`, and `r` is returned at degree
    /// `max(n, self.n())`, the operand of smaller degree standing for its embedding.
    /// The representative is `r = t * [a * numerator]_characteristic / characteristic`,
    /// with `[x]_m` the centered reduction of each coefficient into `[-m/2, m/2)`. The
    /// division is exact: with `[a * numerator]_m = a * numerator - m * q`,
    /// `t * [a * numerator]_m = m * (a - t * q)`.
    ///
    /// Errors when `n` is not a power of two.
    pub fn flatten(&self, a: &[IBig]) -> Result<Vec<IBig>> {
        ensure!(a.len().is_power_of_two(), "flatten: degree must be a power of two");
        let characteristic: IBig = IBig::from(self.characteristic.clone());
        let reduced: Vec<IBig> = negacyclic_mul(a, &self.numerator)
            .into_iter()
            .map(|c| centered_rem(c, &characteristic))
            .collect();
        Ok(negacyclic_mul(&reduced, &self.ptxt_mod)
            .into_iter()
            .map(|c| c / &characteristic)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks `t * numerator = characteristic` and that the fraction is irreducible.
    fn assert_inverse(t: &GBFVPlaintextModulus) {
        let product: Vec<IBig> = negacyclic_mul(t.numerator(), t.ptxt_mod());
        assert_eq!(product[0], IBig::from(t.characteristic().clone()));
        assert!(product[1..].iter().all(|c| *c == IBig::ZERO));
        let gcd: UBig = t
            .numerator()
            .iter()
            .fold(t.characteristic().clone(), |g, c| g.gcd(c.unsigned_abs()));
        assert_eq!(gcd, UBig::ONE);
    }

    fn ints(coeffs: &[i64]) -> Vec<IBig> {
        coeffs.iter().map(|&c| IBig::from(c)).collect()
    }

    #[test]
    fn binomial_modulus_lives_in_its_subring() {
        // `X^32 - 2` at degree 512 lives in degree 16 as `X - 2`, of norm `2^16 + 1`.
        let mut coeffs: Vec<i64> = vec![0; 512];
        coeffs[0] = -2;
        coeffs[32] = 1;
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&coeffs).unwrap();
        assert_eq!(t.n(), 16);
        assert_eq!(t.log_n(), 4);
        let mut expected: Vec<i64> = vec![0; 16];
        expected[0] = -2;
        expected[1] = 1;
        assert_eq!(t.ptxt_mod(), ints(&expected).as_slice());
        assert_eq!(*t.characteristic(), UBig::from(65537u32));
        assert_inverse(&t);
    }

    #[test]
    fn constant_modulus() {
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[7, 0, 0, 0]).unwrap();
        assert_eq!(t.ptxt_mod(), ints(&[7]).as_slice());
        assert_eq!(*t.characteristic(), UBig::from(7u32));
        assert_eq!(t.numerator(), ints(&[1]).as_slice());

        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
        assert_eq!(*t.characteristic(), UBig::from(7u32));
        assert_eq!(t.numerator(), ints(&[-1]).as_slice());
    }

    #[test]
    fn gaussian_integer() {
        // 1/(3 - 2i) = (3 + 2i)/13.
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[3, -2]).unwrap();
        assert_eq!(*t.characteristic(), UBig::from(13u32));
        assert_eq!(t.numerator(), ints(&[3, 2]).as_slice());
    }

    #[test]
    fn simplifies_fraction() {
        // N(2 + 2i) = 8 and adj = 2 - 2i, so 1/(2 + 2i) = (1 - i)/4.
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[2, 2]).unwrap();
        assert_eq!(*t.characteristic(), UBig::from(4u32));
        assert_eq!(t.numerator(), ints(&[1, -1]).as_slice());
        assert_inverse(&t);
    }

    #[test]
    fn inverse_of_dense_elements() {
        let cases: [&[i64]; 5] = [
            &[1, 1, 0, 0],
            &[2, -1, 1, 0],
            &[3, 1, -4, 1, 5, -9, 2, 6],
            &[6, 0, 4, 0, -2, 0, 8, 0],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        ];
        for coeffs in cases {
            assert_inverse(&GBFVPlaintextModulus::new(coeffs).unwrap());
        }
    }

    #[test]
    fn square_of_binomial_modulus() {
        // `(X - 2)^2 = X^2 - 4X + 4` stays at degree 16, of characteristic `p^2`.
        let t: GBFVPlaintextModulus = binomial_modulus();
        let square: GBFVPlaintextModulus = t.square().unwrap();
        assert_eq!(square.n(), 16);
        let mut expected: Vec<i64> = vec![0; 16];
        expected[0] = 4;
        expected[1] = -4;
        expected[2] = 1;
        assert_eq!(square.ptxt_mod(), ints(&expected).as_slice());
        assert_eq!(*square.characteristic(), UBig::from(65537u32).pow(2));
        assert_inverse(&square);
    }

    #[test]
    fn square_of_integer_modulus_exceeds_a_word() {
        // `p = 29 * 2^57 + 1`: `p^2` does not fit in 64 bits.
        let p: u64 = 4_179_340_454_199_820_289;
        let square: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[p as i64]).unwrap().square().unwrap();
        let p2: UBig = UBig::from(p).pow(2);
        assert_eq!(square.ptxt_mod(), &[IBig::from(p2.clone())]);
        assert_eq!(*square.characteristic(), p2);
        assert_eq!(square.numerator(), ints(&[1]).as_slice());
    }

    #[test]
    fn square_of_dense_moduli() {
        // `3 - 2i` and `-2 - X - X^2 + X^3`, primes of degree one of norms 13 and 17.
        for (coeffs, p) in [(&[3, -2][..], 13u32), (&[-2, -1, -1, 1][..], 17)] {
            let square: GBFVPlaintextModulus = GBFVPlaintextModulus::new(coeffs).unwrap().square().unwrap();
            assert_eq!(*square.characteristic(), UBig::from(p).pow(2));
            assert_inverse(&square);
        }
        // `2 + 2i` squares to `8i`, a constant times a unit: `1/(8i) = -i/8`, at degree 2.
        let square: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[2, 2]).unwrap().square().unwrap();
        assert_eq!(square.ptxt_mod(), ints(&[0, 8]).as_slice());
        assert_eq!(*square.characteristic(), UBig::from(8u8));
        assert_inverse(&square);
    }

    #[test]
    fn square_can_move_to_a_smaller_subring() {
        // `3X` lies in degree 2, its square `-9` in degree 1.
        let square: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[0, 3]).unwrap().square().unwrap();
        assert_eq!(square.ptxt_mod(), ints(&[-9]).as_slice());
        assert_eq!(*square.characteristic(), UBig::from(9u8));
    }

    /// `t^2 (1 + X + X^2)`, the square times the cyclotomic unit `(1 - X^3) / (1 - X)`, at degree
    /// `n`, `t` of degree at most `n`.
    fn square_times_unit(t: &GBFVPlaintextModulus, n: usize) -> GBFVPlaintextModulus {
        let mut unit: Vec<IBig> = vec![IBig::ZERO; n];
        unit[..3].fill(IBig::ONE);
        GBFVPlaintextModulus::from_coeffs(negacyclic_mul(&unit, t.square().unwrap().ptxt_mod())).unwrap()
    }

    #[test]
    fn generators_of_the_square() {
        // `X - 2` at degree 16, of characteristic `2^16 + 1`, and a dense prime of norm 17.
        for t in [binomial_modulus(), GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).unwrap()] {
            let square: GBFVPlaintextModulus = t.square().unwrap();
            assert!(square.generates_same_ideal(&square));
            // Unit multiples, in the subring of `t` and in larger ones.
            for n in [t.n(), 4 * t.n()] {
                let generator: GBFVPlaintextModulus = square_times_unit(&t, n);
                assert_eq!(generator.n(), n);
                assert_ne!(generator, square);
                assert_eq!(generator.characteristic(), square.characteristic());
                assert!(generator.generates_same_ideal(&square), "n={n}");
                assert!(square.generates_same_ideal(&generator), "n={n}");
            }
            // `t` and `t^3` generate other ideals.
            let cube: GBFVPlaintextModulus =
                GBFVPlaintextModulus::from_coeffs(negacyclic_mul(square.ptxt_mod(), t.ptxt_mod())).unwrap();
            assert!(!square.generates_same_ideal(&t));
            assert!(!t.generates_same_ideal(&square));
            assert!(!square.generates_same_ideal(&cube));
            assert!(!cube.generates_same_ideal(&square));
            // `2 t^2` lies in `(t^2)`, but not conversely.
            let double: GBFVPlaintextModulus =
                GBFVPlaintextModulus::from_coeffs(square.ptxt_mod().iter().map(|c| c * IBig::from(2)).collect()).unwrap();
            assert!(!square.generates_same_ideal(&double));
        }
        // `p^2` and `-p^2` generate the same ideal.
        let p2: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537 * 65_537]).unwrap();
        assert!(p2.generates_same_ideal(&GBFVPlaintextModulus::new(&[-(65_537 * 65_537)]).unwrap()));
    }

    #[test]
    fn debug_prints_at_most_16_coefficients() {
        let coeffs: Vec<i64> = (0..32).map(|i| 1000 + i).collect();
        let shown: String = format!("{:?}", GBFVPlaintextModulus::new(&coeffs).unwrap());
        assert!(shown.contains("1015") && !shown.contains("1016"), "{shown}");
    }

    #[test]
    fn rejects_zero() {
        assert!(GBFVPlaintextModulus::new(&[0; 8]).is_err());
    }

    #[test]
    fn rejects_unit() {
        assert!(GBFVPlaintextModulus::new(&[0, 1]).is_err());
        assert!(GBFVPlaintextModulus::new(&[-1]).is_err());
        // 1 - X + X^2 = (1 + X^3) / (1 + X), both of norm 2.
        assert!(GBFVPlaintextModulus::new(&[1, -1, 1, 0]).is_err());
    }

    #[test]
    fn noise_budget_matches_its_definition() {
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[7]).unwrap();
        // Noise 3 and -5 in units of 2^-20: max |2 * 7 * e| = 70.
        let y: Vec<IBig> = ints(&[3, -5, 0, 1]);
        let budget: f64 = t.noise_budget(&y, 20, 20).unwrap();
        assert!((budget - (20.0 - 70f64.log2())).abs() < 1e-12);
        // A noiseless phase is capped at log2(q / 7), with the padding bits scaled in.
        let zero: Vec<IBig> = ints(&[0, 0, 0, 0]);
        assert!((t.noise_budget(&zero, 20, 20).unwrap() - (20.0 - 7f64.log2())).abs() < 1e-12);
        assert!((t.noise_budget(&zero, 24, 20).unwrap() - (20.0 - 7f64.log2())).abs() < 1e-12);
        // `7 y` wraps modulo 2^20: 7 * 149797 = 2^20 + 3 reduces to 3, so max |2 z| = 6.
        assert!((t.noise_budget(&ints(&[149_797]), 20, 20).unwrap() - (20.0 - 7f64.log2())).abs() < 1e-12);
        // A non-constant t embeds, and multiplies before reducing: (X - 2) * (1 + X) at degree 2
        // is -3 - X, so max |2 z| = 6 above the cap 2.
        let binomial: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-2, 1]).unwrap();
        assert!((binomial.noise_budget(&ints(&[1, 1]), 10, 10).unwrap() - (10.0 - 6f64.log2())).abs() < 1e-12);
    }

    #[test]
    fn noise_budget_rejects_invalid_shapes() {
        let t: GBFVPlaintextModulus = binomial_modulus();
        assert!(t.noise_budget(&ints(&[1; 8]), 20, 20).is_err());
        assert!(t.noise_budget(&ints(&[1; 16]), 20, 21).is_err());
        assert!(t.noise_budget(&ints(&[1; 16]), 20, 0).is_err());
        assert!(t.noise_budget(&ints(&[1; 16]), 20, 20).is_ok());
    }

    #[test]
    fn from_coeffs_builds_a_t_beyond_a_word() {
        // `2^64 + 13` at degree 2, of norm `(2^64 + 13)^2 + 1`.
        let wide: IBig = (IBig::ONE << 64) + IBig::from(13);
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::from_coeffs(vec![wide.clone(), IBig::ONE]).unwrap();
        assert_eq!(t.ptxt_mod(), &[wide.clone(), IBig::ONE]);
        assert_eq!(*t.characteristic(), (&wide * &wide + IBig::ONE).unsigned_abs());
        assert_inverse(&t);
        assert!(GBFVPlaintextModulus::from_coeffs(vec![IBig::ZERO; 4]).is_err());
    }

    #[test]
    fn rejects_non_power_of_two_degree() {
        assert!(GBFVPlaintextModulus::new(&[1, 2, 3]).is_err());
        assert!(GBFVPlaintextModulus::new(&[]).is_err());
    }

    /// `X^32 - 2` at degree 512.
    fn binomial_modulus() -> GBFVPlaintextModulus {
        let mut coeffs: Vec<i64> = vec![0; 512];
        coeffs[0] = -2;
        coeffs[32] = 1;
        GBFVPlaintextModulus::new(&coeffs).unwrap()
    }

    /// Deterministic coefficients in `[-bound, bound]`.
    fn pseudo_random(len: usize, seed: u64, bound: i64) -> Vec<IBig> {
        let mut state: u64 = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                IBig::from((state >> 33) as i64 % (2 * bound + 1) - bound)
            })
            .collect()
    }

    /// The flattening on the unsimplified inverse `adj(t) / N(t)`.
    fn unsimplified_flatten(t: &GBFVPlaintextModulus, a: &[IBig]) -> Vec<IBig> {
        let (norm, adjugate): (IBig, Vec<IBig>) = norm_and_adjugate(t.ptxt_mod());
        let reduced: Vec<IBig> = negacyclic_mul(a, &adjugate)
            .into_iter()
            .map(|c| centered_rem(c, &norm))
            .collect();
        negacyclic_mul(&reduced, t.ptxt_mod())
            .into_iter()
            .map(|c| c / &norm)
            .collect()
    }

    #[test]
    fn flatten_of_integer_modulus_is_centered_reduction() {
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[7]).unwrap();
        let a: Vec<IBig> = ints(&[10, -4, 3, 7, 0, -10, 13, 4]);
        assert_eq!(t.flatten(&a).unwrap(), ints(&[3, 3, 3, 0, 0, -3, -1, -3]));

        // Ties go to the lower end of the centered reduction.
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4]).unwrap();
        assert_eq!(t.flatten(&ints(&[2, -2, 6, 5])).unwrap(), ints(&[-2, -2, -2, 1]));
    }

    #[test]
    fn flatten_matches_the_unsimplified_inverse() {
        // `2 + 2i` and `6 + 4X^2 - 2X^4 + 8X^6` have a common factor between
        // `adj(t)` and `N(t)`, so the unsimplified denominator differs from the characteristic.
        let moduli: [&[i64]; 4] = [&[2, 2], &[3, -2], &[6, 0, 4, 0, -2, 0, 8, 0], &[3, 1, -4, 1, 5, -9, 2, 6]];
        for (seed, coeffs) in moduli.into_iter().enumerate() {
            let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(coeffs).unwrap();
            let a: Vec<IBig> = pseudo_random(16, seed as u64, 1 << 20);
            assert_eq!(t.flatten(&a).unwrap(), unsimplified_flatten(&t, &a));
        }
        let t: GBFVPlaintextModulus = binomial_modulus();
        let a: Vec<IBig> = pseudo_random(512, 7, 1 << 40);
        assert_eq!(t.flatten(&a).unwrap(), unsimplified_flatten(&t, &a));
    }

    #[test]
    fn flatten_is_canonical_representative() {
        let t: GBFVPlaintextModulus = binomial_modulus();
        let characteristic: IBig = IBig::from(t.characteristic().clone());
        let a: Vec<IBig> = pseudo_random(512, 1, 1 << 40);
        let r: Vec<IBig> = t.flatten(&a).unwrap();

        // `a - r` is a multiple of `t`: `(a - r) * numerator` is divisible by the characteristic.
        let diff: Vec<IBig> = a.iter().zip(&r).map(|(x, y)| x - y).collect();
        assert!(
            negacyclic_mul(&diff, t.numerator())
                .iter()
                .all(|c| c % &characteristic == IBig::ZERO)
        );

        // `r` is its own representative, and so is any other element of `a + (t)`.
        assert_eq!(t.flatten(&r).unwrap(), r);
        let b: Vec<IBig> = pseudo_random(512, 2, 1 << 20);
        let shifted: Vec<IBig> = a.iter().zip(negacyclic_mul(&b, t.ptxt_mod())).map(|(x, y)| x + y).collect();
        assert_eq!(t.flatten(&shifted).unwrap(), r);
    }

    #[test]
    fn flatten_embeds_smaller_operand() {
        // An input of degree 4 under a modulus of degree 16 stands for its embedding.
        let t: GBFVPlaintextModulus = binomial_modulus();
        let a: Vec<IBig> = ints(&[123_456, -98_765, 4_321, 77_777]);
        let mut embedded: Vec<IBig> = vec![IBig::ZERO; 16];
        for (i, c) in a.iter().enumerate() {
            embedded[4 * i] = c.clone();
        }
        let r: Vec<IBig> = t.flatten(&a).unwrap();
        assert_eq!(r.len(), 16);
        assert_eq!(r, t.flatten(&embedded).unwrap());
    }

    #[test]
    fn flatten_rejects_non_power_of_two_degree() {
        assert!(binomial_modulus().flatten(&ints(&[1, 2, 3])).is_err());
        assert!(binomial_modulus().flatten(&[]).is_err());
    }

    /// The identifier of `X - 2` is pinned, so the digest and its encoding cannot drift, and is
    /// that of `t` in its smallest subring: `X^256 - 2` given at degree 512 is `X - 2` at degree 2.
    #[test]
    fn identifier_is_pinned_and_independent_of_the_degree_t_is_given_at() {
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-2, 1]).unwrap();
        assert_eq!(
            format!("{:?}", t.id()),
            "GBFVPlaintextModulusId(n=2, be28d8643a043409c0586cad7aeb1693)"
        );
        assert_eq!(t.id().n(), 2);
        let mut at_512: Vec<i64> = vec![0; 512];
        at_512[0] = -2;
        at_512[256] = 1;
        assert_eq!(GBFVPlaintextModulus::new(&at_512).unwrap().id(), t.id());
        assert_eq!(GBFVPlaintextModulus::new(&[-2, 1]).unwrap().id(), t.id(), "rebuilt");
    }

    /// Moduli that differ by a coefficient, a sign, the subring or a power have different
    /// identifiers.
    #[test]
    fn identifiers_of_different_moduli_differ() {
        let moduli: [&[i64]; 7] = [&[-2, 1], &[2, 1], &[-2, -1], &[-3, 1], &[-2, 0, 0, 1], &[7], &[-7]];
        let mut ids: Vec<GBFVPlaintextModulusId> = moduli.iter().map(|t| GBFVPlaintextModulus::new(t).unwrap().id()).collect();
        ids.push(GBFVPlaintextModulus::new(&[-2, 1]).unwrap().square().unwrap().id());
        let count: usize = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), count, "two moduli share an identifier");
    }

    /// The bytes of an identifier round-trip, and a degree that is not a power of two is refused.
    #[test]
    fn identifier_bytes_round_trip_and_refuse_a_degree_not_a_power_of_two() {
        let id: GBFVPlaintextModulusId = GBFVPlaintextModulus::new(&[3, -2, 0, -2]).unwrap().id();
        assert_eq!(GBFVPlaintextModulusId::from_bytes(id.to_bytes()).unwrap(), id);
        assert_eq!(id.to_bytes()[..4], 4u32.to_le_bytes());
        for n in [0u32, 3, 6] {
            let mut bytes: [u8; GBFVPlaintextModulusId::BYTES] = id.to_bytes();
            bytes[..4].copy_from_slice(&n.to_le_bytes());
            assert_eq!(
                GBFVPlaintextModulusId::from_bytes(bytes).unwrap_err().to_string(),
                "plaintext modulus identifier: the degree must be a power of two",
                "n={n}"
            );
        }
    }
}
