//! The GBFV batch encoder.

use std::fmt;

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    fast_div::ConstDivisor,
    ops::{BitTest, RemEuclid},
};
use poulpy_core::layouts::TorusPrecision;
use poulpy_hal::layouts::Module;

use super::{GBFVPlaintextModulus, GBFVResidues, validation::check_module_degree};
use crate::oep::GBFVEncodingImpl;

/// GBFV batch encoder over a prime characteristic `p`, with the negacyclic transform over
/// `Z/p^e` of the backend `BE`.
///
/// Holds one primitive `2n`-th root of unity `w` modulo `p^e`, for the maximum ring
/// degree `n` and the maximum Hensel lifting exponent `e`, that is also a root of the
/// plaintext modulus `t`, embedded in degree `n` as `t(X^(n/n_t))`. Plaintext moduli of
/// characteristic `p^k`, `k <= e`, that vanish at this root modulo `p^k`, such as the powers
/// of `t` and `p`, encode with it, so their slots line up: see [`Self::supports`]. It also holds the backend's plans for
/// every degree `n' <= n` and the root `w^(n/n')`, built once.
///
/// The slots of degree `n'` are the values at the roots `w'^(e(pos))` of `X^n' + 1`,
/// `w' = w^(n/n')`, in the order `pos = 2 i + j -> e(pos) = (-1)^j 5^i mod 2n'`
/// (`e(0) = 1` for `n' = 1`).
///
/// The root is fixed as a function of `p`, `n` and `t`:
/// - modulo `p`, `w = w_0^k` with `w_0 = g^((p - 1) / 2n)`, `g` the smallest quadratic
///   non-residue modulo `p`, so that `w_0^n = g^((p - 1) / 2) = -1`, and `k` the smallest
///   odd exponent such that `t(w^(n/n_t)) = 0`. The root `theta` of `t` modulo `p` is
///   unique, so `k` is determined modulo `2 n_t` by `(w_0^(n/n_t))^k = theta`, lies in
///   `[1, 2 n_t)` and does not depend on `n`;
/// - modulo `p^e`, `w` is the Hensel lift of that root of `X^n + 1`, computed as
///   `w^(p^(e - 1))`: the unique lift of a root of unity of order dividing `p - 1`.
///
/// The roots of smaller degrees are compatible: the root for degree `n_t <= n' <= n` is
/// `w^(n/n')`, the same root that an encoder of maximum degree `n'` holds.
pub struct GBFVBatchEncoder<BE: GBFVEncodingImpl> {
    /// Prime characteristic `p`.
    characteristic: UBig,
    /// Maximum Hensel lifting exponent `e`.
    max_hensel_exponent: usize,
    /// Base-2 logarithm of the maximum ring degree `n`.
    log_n: usize,
    /// Primitive `2n`-th root of unity modulo `p^e`, in `[0, p^e)`.
    root_of_unity: UBig,
    /// `p^e`.
    modulus: UBig,
    /// 64-bit words of a residue modulo `p^e`.
    limbs: usize,
    /// The backend's plans for every degree up to `n`.
    plans: BE::Plans,
}

impl<BE: GBFVEncodingImpl> fmt::Debug for GBFVBatchEncoder<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVBatchEncoder")
            .field("characteristic", &self.characteristic)
            .field("max_hensel_exponent", &self.max_hensel_exponent)
            .field("log_n", &self.log_n)
            .field("limbs", &self.limbs)
            .finish_non_exhaustive()
    }
}

impl<BE: GBFVEncodingImpl> GBFVBatchEncoder<BE> {
    /// Builds the batch encoder for the characteristic `p` of `ptxt_mod`, the maximum
    /// Hensel lifting exponent `max_hensel_exponent` and the maximum ring degree
    /// `n = 2^log_n`: precomputes its root of unity and the backend's plans for every
    /// degree.
    ///
    /// Errors when:
    /// - `n` exceeds the degree of `module`;
    /// - `max_hensel_exponent` is zero;
    /// - `t` does not live in the ring of degree `n`;
    /// - `p` is not `1` modulo `2n`, or not prime;
    /// - the norm of `t` is not `p`, so that `t` is not a prime of degree one.
    ///
    /// The primality test is deterministic Miller-Rabin over the first 13 prime bases:
    /// a proof below `3.3 * 10^24`, a strong probable-prime test above.
    pub fn new(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus, max_hensel_exponent: usize, log_n: usize) -> Result<Self> {
        check_module_degree(module, log_n)?;
        let (characteristic, root_of_unity): (UBig, UBig) = batch_root(ptxt_mod, max_hensel_exponent, log_n)?;
        let modulus: UBig = characteristic.pow(max_hensel_exponent);
        let ring: ConstDivisor = ConstDivisor::new(modulus.clone());
        let roots: Vec<UBig> = (0..=log_n)
            .map(|log_degree| {
                ring.reduce(root_of_unity.clone())
                    .pow(&(UBig::ONE << (log_n - log_degree)))
                    .residue()
            })
            .collect();
        let plans: BE::Plans = BE::gbfv_encoding_plans_create(module, &modulus, &roots);
        let limbs: usize = GBFVResidues::<BE::OwnedBuf>::residue_limbs(&modulus);
        Ok(Self {
            characteristic,
            max_hensel_exponent,
            log_n,
            root_of_unity,
            modulus,
            limbs,
            plans,
        })
    }

    /// Prime characteristic `p`.
    pub fn characteristic(&self) -> &UBig {
        &self.characteristic
    }

    /// Maximum Hensel lifting exponent `e`.
    pub fn max_hensel_exponent(&self) -> usize {
        self.max_hensel_exponent
    }

    /// Base-2 logarithm of the maximum ring degree.
    pub fn log_n(&self) -> usize {
        self.log_n
    }

    /// Maximum ring degree `n`.
    pub fn n(&self) -> usize {
        1 << self.log_n
    }

    /// Primitive `2n`-th root of unity modulo `p^e`, in `[0, p^e)`.
    pub fn root_of_unity(&self) -> &UBig {
        &self.root_of_unity
    }

    /// The modulus `p^e`.
    pub fn modulus(&self) -> &UBig {
        &self.modulus
    }

    /// 64-bit words of a residue modulo `p^e`.
    pub fn limbs(&self) -> usize {
        self.limbs
    }

    /// An encoded width that holds every residue modulo `p^e`: `bits(p^e) + 2`, as
    /// balanced digits do not reach `2^(E-1)`.
    pub fn plaintext_min_k(&self) -> TorusPrecision {
        TorusPrecision((self.modulus.bit_len() + 2) as u32)
    }

    /// The power `p^k` of the characteristic as a plaintext modulus, of degree one: the
    /// BFV modulus `p` (`k = 1`) or `p^2` (`k = 2`) that bootstrapping works with, which
    /// this encoder [supports](Self::supports).
    ///
    /// Errors when `k` is not in `1..=e`.
    pub fn characteristic_modulus(&self, k: usize) -> Result<GBFVPlaintextModulus> {
        characteristic_modulus(&self.characteristic, self.max_hensel_exponent, k)
    }

    /// Whether the plaintext modulus `ptxt_mod` encodes with this encoder: it lives in the
    /// ring of degree `n`, its characteristic is `p^k` with `1 <= k <= e`, and it vanishes at
    /// the root of unity modulo `p^k`, embedded as `ptxt_mod(X^(n/n_t))`.
    ///
    /// The plaintext modulus `t` the encoder was built from, its square
    /// ([`GBFVPlaintextModulus::square`]) and the powers of the characteristic up to `p^e`
    /// ([`Self::characteristic_modulus`]) are supported.
    pub fn supports(&self, ptxt_mod: &GBFVPlaintextModulus) -> bool {
        supports(
            &self.characteristic,
            self.max_hensel_exponent,
            self.log_n,
            &self.root_of_unity,
            ptxt_mod,
        )
    }

    pub(crate) fn plans(&self) -> &BE::Plans {
        &self.plans
    }
}

/// `p^k` as a plaintext modulus, for `1 <= k <= e`.
fn characteristic_modulus(p: &UBig, e: usize, k: usize) -> Result<GBFVPlaintextModulus> {
    ensure!(
        (1..=e).contains(&k),
        "batch encoder: the power of the characteristic must be in 1..={e}"
    );
    GBFVPlaintextModulus::from_coeffs(vec![IBig::from(p.pow(k))])
}

/// Whether `t` has characteristic `p^k`, `1 <= k <= e`, lives in the ring of degree
/// `n = 2^log_n` and vanishes at `root^(n/n_t)` modulo `p^k`, `root` modulo `p^e`.
fn supports(p: &UBig, e: usize, log_n: usize, root: &UBig, t: &GBFVPlaintextModulus) -> bool {
    if t.n() > 1 << log_n {
        return false;
    }
    let Some(k) = (1..=e).find(|&k| p.pow(k) == *t.characteristic()) else {
        return false;
    };
    let modulus: IBig = IBig::from(p.pow(k));
    let ring: ConstDivisor = ConstDivisor::new(p.pow(k));
    let x = ring.reduce(root.clone()).pow(&UBig::from((1usize << log_n) / t.n()));
    let zero = ring.reduce(0u8);
    let value = t
        .ptxt_mod()
        .iter()
        .rev()
        .fold(zero.clone(), |acc, c| acc * &x + ring.reduce(c.rem_euclid(&modulus)));
    value == zero
}

/// Validates the batch encoder parameters and returns the characteristic `p` and the root
/// of unity `w` modulo `p^e`, as documented on [`GBFVBatchEncoder`].
fn batch_root(ptxt_mod: &GBFVPlaintextModulus, max_hensel_exponent: usize, log_n: usize) -> Result<(UBig, UBig)> {
    ensure!(
        max_hensel_exponent > 0,
        "batch encoder: hensel lifting exponent must be positive"
    );
    ensure!(
        ptxt_mod.n() <= 1 << log_n,
        "batch encoder: plaintext modulus must live in the ring of degree n"
    );
    let characteristic: UBig = ptxt_mod.characteristic().clone();
    // `p = 1 mod 2^(log_n + 1)` when `p - 1` has more than `log_n` trailing zeros.
    ensure!(
        (&characteristic - UBig::ONE).trailing_zeros().unwrap_or(0) > log_n,
        "batch encoder: characteristic must be 1 modulo 2n"
    );
    ensure!(
        *ptxt_mod.norm() == characteristic,
        "batch encoder: norm of the plaintext modulus must equal its characteristic"
    );
    ensure!(is_prime(&characteristic), "batch encoder: characteristic must be prime");

    let root: UBig = root_of_unity(&characteristic, log_n, ptxt_mod.ptxt_mod())?;
    let ring: ConstDivisor = ConstDivisor::new(characteristic.pow(max_hensel_exponent));
    let root_of_unity: UBig = ring.reduce(root).pow(&characteristic.pow(max_hensel_exponent - 1)).residue();
    Ok((characteristic, root_of_unity))
}

/// `w_0^k mod p`, with `w_0 = g^((p - 1) / 2n)`, `n = 2^log_n`, `g` the smallest
/// quadratic non-residue modulo the prime `p`, and `k` the smallest odd exponent with
/// `t(w_0^(k n/n_t)) = 0 mod p`, `t` given by its `n_t <= n` coefficients and `2n`
/// dividing `p - 1`.
///
/// Each non-residue candidate `a` costs one exponentiation: `a^((p - 1) / 2n)` has
/// `n`-th power `-1` exactly when `a` is a non-residue. Under GRH the smallest
/// non-residue is below `2 ln(p)^2`. The exponent `k` is searched among the odd powers
/// of the primitive `2 n_t`-th root `w_0^(n/n_t)`, by Horner evaluation of `t`: at most
/// `n_t` evaluations of `n_t` steps.
fn root_of_unity(p: &UBig, log_n: usize, t: &[IBig]) -> Result<UBig> {
    let ring: ConstDivisor = ConstDivisor::new(p.clone());
    let p_minus_one: UBig = p - UBig::ONE;
    let exponent: UBig = &p_minus_one >> (log_n + 1);
    let n: usize = 1 << log_n;
    let minus_one = ring.reduce(p_minus_one);
    let generator = (2u64..)
        .take_while(|&a| UBig::from(a) < *p)
        .map(|a| ring.reduce(a).pow(&exponent))
        .find(|w| w.pow(&UBig::from(n)) == minus_one)
        .ok_or_else(|| anyhow::anyhow!("batch encoder: no quadratic non-residue found"))?;

    let modulus: IBig = IBig::from(p.clone());
    let zero = ring.reduce(0u8);
    let zeta = generator.pow(&UBig::from(n / t.len()));
    let zeta_squared = &zeta * &zeta;
    let mut candidate = zeta;
    for k in (1..2 * t.len()).step_by(2) {
        let value = t
            .iter()
            .rev()
            .fold(zero.clone(), |acc, c| acc * &candidate + ring.reduce(c.rem_euclid(&modulus)));
        if value == zero {
            return Ok(generator.pow(&UBig::from(k)).residue());
        }
        candidate *= &zeta_squared;
    }
    anyhow::bail!("batch encoder: plaintext modulus has no root of order 2n")
}

/// Deterministic Miller-Rabin over the first 13 prime bases: exact below
/// `3.317 * 10^24`, a strong probable-prime test above.
pub(crate) fn is_prime(n: &UBig) -> bool {
    const BASES: [u8; 13] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];
    if *n < UBig::from(2u8) {
        return false;
    }
    for b in BASES {
        let b: UBig = UBig::from(b);
        if *n == b {
            return true;
        }
        if n % &b == UBig::ZERO {
            return false;
        }
    }
    let n_minus_one: UBig = n - UBig::ONE;
    let s: usize = n_minus_one.trailing_zeros().unwrap_or(0);
    let d: UBig = &n_minus_one >> s;
    let ring: ConstDivisor = ConstDivisor::new(n.clone());
    let one = ring.reduce(1u8);
    let minus_one = ring.reduce(n_minus_one);
    BASES.iter().all(|&b| {
        let mut x = ring.reduce(b).pow(&d);
        if x == one || x == minus_one {
            return true;
        }
        (1..s).any(|_| {
            x = &x * &x;
            x == minus_one
        })
    })
}

#[cfg(test)]
mod tests {
    use dashu_int::IBig;

    use super::*;
    use crate::test_suite::helpers::encoding::{magma_modulus, pow_mod};

    /// Checks that `root` is a primitive `2n`-th root of unity modulo `p^e`, and a root of
    /// `t(X^(n/n_t))` modulo `p`.
    fn assert_root(p: &UBig, e: usize, log_n: usize, root: &UBig, t: &GBFVPlaintextModulus) {
        let modulus: UBig = p.pow(e);
        assert!(*root < modulus);
        assert_eq!(pow_mod(root, &(UBig::ONE << log_n), &modulus), &modulus - UBig::ONE);
        let x: UBig = pow_mod(root, &UBig::from((1usize << log_n) / t.n()), p);
        let value: IBig = t
            .ptxt_mod()
            .iter()
            .enumerate()
            .map(|(i, c)| c * IBig::from(pow_mod(&x, &UBig::from(i), p)))
            .sum();
        assert_eq!(value % IBig::from(p.clone()), IBig::ZERO);
    }

    fn root(t: &GBFVPlaintextModulus, e: usize, log_n: usize) -> UBig {
        let (p, root) = batch_root(t, e, log_n).unwrap();
        assert_root(&p, e, log_n, &root, t);
        root
    }

    #[test]
    fn magma_reference_root() {
        let p: UBig = UBig::from(65537u32);
        let w: UBig = root(&magma_modulus(), 2, 9);

        // 3 is the smallest non-residue modulo `2^16 + 1`, so `w_0 = 3^(2^16 / 1024)`, and
        // `k` is the smallest odd exponent with `w_0^(32 k) = 2`, the root of `X - 2`.
        let generator: UBig = pow_mod(&UBig::from(3u8), &UBig::from(64u8), &p);
        let k: usize = (1..)
            .step_by(2)
            .find(|&k| pow_mod(&generator, &UBig::from(32 * k), &p) == UBig::from(2u8))
            .unwrap();
        let root_mod_p: UBig = pow_mod(&generator, &UBig::from(k), &p);
        assert_eq!(&w % &p, root_mod_p);

        // Same lift as the Newton step of Magma's `FindRoot_ft`:
        // `w - p * ((w^n + 1) / p) * (n w^(n - 1))^(-1) mod p^2`.
        let n: UBig = UBig::from(512u32);
        let p2: UBig = &p * &p;
        let correction: UBig = (pow_mod(&root_mod_p, &n, &p2) + UBig::ONE) / &p;
        let derivative: UBig = (&n * pow_mod(&root_mod_p, &(&n - UBig::ONE), &p)) % &p;
        let inverse: UBig = pow_mod(&derivative, &(&p - UBig::from(2u8)), &p);
        let update: UBig = (correction * inverse) % &p;
        assert_eq!(w, (&root_mod_p + &p2 - (&p * update) % &p2) % &p2);
    }

    #[test]
    fn roots_of_dense_moduli() {
        // `3 - 2i`, of norm 13, and `-2 - X - X^2 + X^3` in `Z[X]/(X^4 + 1)`, of norm 17.
        let cases: [(&[i64], usize); 2] = [(&[3, -2], 1), (&[-2, -1, -1, 1], 3)];
        for (coeffs, max_log_n) in cases {
            let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(coeffs).unwrap();
            for log_n in t.log_n()..=max_log_n {
                root(&t, 2, log_n);
            }
        }
    }

    #[test]
    fn roots_are_compatible_across_degrees() {
        let t: GBFVPlaintextModulus = magma_modulus();
        let modulus: UBig = UBig::from(65537u32).pow(3);
        let large: UBig = root(&t, 3, 9);
        for log_n in t.log_n()..9 {
            let ratio: UBig = UBig::ONE << (9 - log_n);
            assert_eq!(pow_mod(&large, &ratio, &modulus), root(&t, 3, log_n));
        }
    }

    #[test]
    fn roots_are_compatible_across_exponents() {
        let t: GBFVPlaintextModulus = magma_modulus();
        let high: UBig = root(&t, 4, 9);
        for e in 1..4 {
            assert_eq!(&high % UBig::from(65537u32).pow(e), root(&t, e, 9));
        }
    }

    #[test]
    fn integer_modulus() {
        // BFV: `t = 29 * 2^57 + 1`, a prime that is 1 modulo `2^57`.
        root(&GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap(), 3, 16);
    }

    #[test]
    fn scalar_modulus_keeps_conventional_root() {
        // A scalar vanishes at every root modulo `p`, so `k = 1` and the root is `w_0`
        // itself, whatever the sign of the scalar and the degree it is given at.
        let of = |coeffs: &[i64]| batch_root(&GBFVPlaintextModulus::new(coeffs).unwrap(), 2, 9).unwrap();
        let positive: (UBig, UBig) = of(&[65537]);
        assert_eq!(positive, of(&[-65537]));
        assert_eq!(positive, of(&[65537, 0, 0, 0]));

        // 3 is the smallest non-residue modulo `2^16 + 1`, so `w_0 = 3^(2^16 / 1024)`.
        let p: UBig = UBig::from(65537u32);
        assert_eq!(&positive.1 % &p, pow_mod(&UBig::from(3u8), &UBig::from(64u8), &p));
    }

    #[test]
    fn slots_at_the_sparsity_of_t_lie_at_roots_of_t() {
        // Magma's GBFV encoding of `t = X^32 - 2` uses sparsity `n_t = 16`: the roots of its
        // slots are roots of `t(X^(n/n_t))` modulo `p`.
        let t: GBFVPlaintextModulus = magma_modulus();
        let (p, w) = batch_root(&t, 2, 9).unwrap();
        // Slot position `k n_t` has the exponent `5^(k n_t / 2)` modulo `2n`.
        let step: usize = (0..t.n() / 2).fold(1, |power, _| power * 5 % 1024);
        let mut e: usize = 1;
        for _ in 0..512 / t.n() {
            assert_eq!(pow_mod(&w, &UBig::from(e * 512 / t.n()), &p), UBig::from(2u8));
            e = e * step % 1024;
        }
    }

    /// Whether the encoder of `base` with exponent `e` and degree `2^log_n` supports `t`.
    fn encoder_supports(base: &GBFVPlaintextModulus, e: usize, log_n: usize, t: &GBFVPlaintextModulus) -> bool {
        let (p, w) = batch_root(base, e, log_n).unwrap();
        supports(&p, e, log_n, &w, t)
    }

    #[test]
    fn supports_the_bootstrapping_moduli() {
        let bfv: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).unwrap();
        let dense: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).unwrap();
        for (t, log_n) in [(magma_modulus(), 9), (bfv, 16), (dense, 3)] {
            let p: UBig = t.characteristic().clone();
            for e in 2..=3 {
                let square: GBFVPlaintextModulus = t.square().unwrap();
                let p1: GBFVPlaintextModulus = characteristic_modulus(&p, e, 1).unwrap();
                let p2: GBFVPlaintextModulus = characteristic_modulus(&p, e, 2).unwrap();
                assert_eq!(*p1.characteristic(), p);
                assert_eq!(*p2.characteristic(), p.pow(2));
                for modulus in [&t, &square, &p1, &p2] {
                    assert!(encoder_supports(&t, e, log_n, modulus), "t={:?}, e={e}", modulus.ptxt_mod());
                }
            }
        }
    }

    #[test]
    fn supports_refuses_incompatible_moduli() {
        let t: GBFVPlaintextModulus = magma_modulus();
        let p: UBig = UBig::from(65537u32);
        // Characteristic `p^2` above the exponent `e = 1`.
        assert!(!encoder_supports(&t, 1, 9, &t.square().unwrap()));
        assert!(characteristic_modulus(&p, 1, 2).is_err());
        assert!(characteristic_modulus(&p, 2, 0).is_err());
        // `X + 2`, of norm `p`, vanishes at another root modulo `p`.
        let mut other: Vec<i64> = vec![0; 16];
        other[0] = 2;
        other[1] = 1;
        assert!(!encoder_supports(&t, 2, 9, &GBFVPlaintextModulus::new(&other).unwrap()));
        // Another characteristic, and a degree above the ring.
        assert!(!encoder_supports(&t, 2, 9, &GBFVPlaintextModulus::new(&[17]).unwrap()));
        assert!(!encoder_supports(&t, 2, 4, &{
            let mut coeffs: Vec<i64> = vec![0; 32];
            coeffs[0] = -2;
            coeffs[1] = 1;
            GBFVPlaintextModulus::new(&coeffs).unwrap()
        }));
        // Support depends on the ideal, not on the form: `p (X - 2)`, of characteristic `p^2`,
        // vanishes modulo `p^2` where `X - 2` vanishes modulo `p`.
        let mut scaled: Vec<i64> = vec![0; 16];
        scaled[0] = -2 * 65537;
        scaled[1] = 65537;
        assert!(encoder_supports(&t, 2, 9, &GBFVPlaintextModulus::new(&scaled).unwrap()));
    }

    #[test]
    fn rejects_invalid_parameters() {
        let t: GBFVPlaintextModulus = magma_modulus();
        // `2^16 + 1` is not 1 modulo `2^18`.
        assert!(batch_root(&t, 2, 17).is_err());
        assert!(batch_root(&t, 0, 9).is_err());
        // `X - 2` lives in degree 16, above the ring degree 8.
        assert!(batch_root(&t, 2, 3).is_err());
        // `1649 = 17 * 97` is 1 modulo 16 but not prime.
        assert!(batch_root(&GBFVPlaintextModulus::new(&[1649]).unwrap(), 1, 3).is_err());
        // `3 - 2X - 2X^3` is the product of two distinct primes above 17: its
        // characteristic is 17, its norm `17^2`.
        let product: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[3, -2, 0, -2]).unwrap();
        assert_eq!(*product.characteristic(), UBig::from(17u8));
        assert!(batch_root(&product, 1, 2).is_err());
    }

    #[test]
    fn primality() {
        let primes: [UBig; 6] = [
            UBig::from(2u8),
            UBig::from(65537u32),
            UBig::from((1u64 << 61) - 1),
            UBig::from(4_179_340_454_199_820_289u64),
            UBig::from(18_446_744_073_709_551_557u64),
            (UBig::ONE << 89) - UBig::ONE,
        ];
        let composites: [UBig; 6] = [
            UBig::ZERO,
            UBig::ONE,
            UBig::from(561u32),
            UBig::from(3_215_031_751u64),
            UBig::from(18_446_744_073_709_551_615u64),
            (UBig::ONE << 64) + UBig::ONE,
        ];
        assert!(primes.iter().all(is_prime));
        assert!(composites.iter().all(|c| !is_prime(c)));
    }
}
