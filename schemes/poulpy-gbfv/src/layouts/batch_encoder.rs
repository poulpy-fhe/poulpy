//! The GBFV batch encoder.

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig, fast_div::ConstDivisor};
use poulpy_hal::{api::ZqNew, bit_reverse, layouts::MAX_RING_DEGREE};

use super::GBFVPlaintextModulus;

/// GBFV batch encoder over a prime characteristic `p`, with the negacyclic transform `T`
/// over `Z/p^e`.
///
/// Holds one primitive `2n`-th root of unity `w` modulo `p^e`, for the maximum ring
/// degree `n` and the maximum Hensel lifting exponent `e`, that is also a root of the
/// plaintext modulus `t`, embedded in degree `n` as `t(X^(n/n_t))`. Plaintext moduli of
/// characteristic `p^k`, `k <= e`, that vanish at this root, such as the powers of `t`
/// and `p`, encode with it, so their slots line up. It also holds, for every degree
/// `n' <= n`, one transform table for the root `w^(n/n')` and the slot map, built once.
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
pub struct GBFVBatchEncoder<T> {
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
    /// `plans[log_n']`: the transform of degree `2^log_n'` modulo `p^e` for the root
    /// `w^(n / 2^log_n')`.
    plans: Vec<T>,
    /// `slot_indices[log_n']`: the output index of the forward NTT of degree `2^log_n'` for
    /// every slot position.
    slot_indices: Vec<Vec<usize>>,
}

impl<T: ZqNew<UBig>> GBFVBatchEncoder<T> {
    /// Builds the batch encoder for the characteristic `p` of `ptxt_mod`, the maximum
    /// Hensel lifting exponent `max_hensel_exponent` and the maximum ring degree
    /// `n = 2^log_n`: precomputes its root of unity, and one transform and slot map per degree.
    ///
    /// Errors when:
    /// - `max_hensel_exponent` is zero;
    /// - `n` exceeds [`MAX_RING_DEGREE`];
    /// - `t` does not live in the ring of degree `n`;
    /// - `p` is not `1` modulo `2n`, or not prime;
    /// - the norm of `t` is not `p`, so that `t` is not a prime of degree one.
    ///
    /// The primality test is deterministic Miller-Rabin over the first 13 prime bases:
    /// a proof below `3.3 * 10^24`, a strong probable-prime test above.
    pub fn new(ptxt_mod: &GBFVPlaintextModulus, max_hensel_exponent: usize, log_n: usize) -> Result<Self> {
        let (characteristic, root_of_unity): (UBig, UBig) = batch_root(ptxt_mod, max_hensel_exponent, log_n)?;
        let modulus: UBig = characteristic.pow(max_hensel_exponent);
        let ring: ConstDivisor = ConstDivisor::new(modulus.clone());
        let plans: Vec<T> = (0..=log_n)
            .map(|log_degree| {
                let root: UBig = ring
                    .reduce(root_of_unity.clone())
                    .pow(&(UBig::ONE << (log_n - log_degree)))
                    .residue();
                T::new(1 << log_degree, &modulus, &root)
            })
            .collect();
        let slot_indices: Vec<Vec<usize>> = (0..=log_n).map(slot_ntt_indices).collect();
        Ok(Self {
            characteristic,
            max_hensel_exponent,
            log_n,
            root_of_unity,
            modulus,
            plans,
            slot_indices,
        })
    }

    /// Encodes `slots` modulo `p^e` into the polynomial of degree less than
    /// `n' = slots.len() * sparsity` that takes them in the slots of `(Z/p^e)[X]/(X^n' + 1)`.
    ///
    /// The slots of degree `n'` are the values at the roots `w'^(e(pos))` of `X^n' + 1`,
    /// `w' = w^(n/n')`, in the order `pos = 2 i + j -> e(pos) = (-1)^j 5^i mod 2n'`
    /// (`e(0) = 1` for `n' = 1`). Value `k` of `slots` goes to position `k * sparsity` and
    /// the other positions are zero. The plaintext modulus plays no part: the result is
    /// not reduced modulo `t`. Its `n'` coefficients are returned in `[0, p^e)`.
    ///
    /// Errors when `sparsity` is zero, or `n'` is not a power of two at most `n`.
    pub fn embed_in_slots(&self, slots: &[IBig], sparsity: usize) -> Result<Vec<UBig>> {
        ensure!(sparsity > 0, "batch encoder: sparsity must be positive");
        let n: usize = slots
            .len()
            .checked_mul(sparsity)
            .ok_or_else(|| anyhow::anyhow!("batch encoder: ring degree overflows usize"))?;
        let (plan, indices) = self.plan(n)?;
        let mut values: Vec<UBig> = vec![UBig::ZERO; n];
        for (k, slot) in slots.iter().enumerate() {
            values[indices[k * sparsity]] = reduce(slot, &self.modulus);
        }
        plan.zq_intt(&mut values);
        Ok(values)
    }

    /// Retrieves the slots modulo `p^e` of `poly` in `(Z/p^e)[X]/(X^n' + 1)`,
    /// `n' = poly.len()`: the values at positions `0, sparsity, 2 sparsity, ...` in the
    /// order of [`Self::embed_in_slots`], in `[0, p^e)`. The plaintext modulus plays no
    /// part.
    ///
    /// Errors when `n'` is not a power of two at most `n`, or `sparsity` is zero or does
    /// not divide `n'`.
    pub fn retrieve_slots(&self, poly: &[IBig], sparsity: usize) -> Result<Vec<UBig>> {
        ensure!(
            sparsity > 0 && poly.len().is_multiple_of(sparsity),
            "batch encoder: sparsity must divide the ring degree"
        );
        let (plan, indices) = self.plan(poly.len())?;
        let mut values: Vec<UBig> = poly.iter().map(|c| reduce(c, &self.modulus)).collect();
        plan.zq_ntt(&mut values);
        Ok((0..poly.len() / sparsity)
            .map(|k| std::mem::take(&mut values[indices[k * sparsity]]))
            .collect())
    }

    /// The transform and the slot map of degree `n'`.
    fn plan(&self, n: usize) -> Result<(&T, &[usize])> {
        ensure!(
            n.is_power_of_two() && n <= self.n(),
            "batch encoder: ring degree must be a power of two at most n"
        );
        let log_n: usize = n.trailing_zeros() as usize;
        Ok((&self.plans[log_n], self.slot_indices[log_n].as_slice()))
    }
}

impl<T> GBFVBatchEncoder<T> {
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
}

/// Validates the batch encoder parameters and returns the characteristic `p` and the root
/// of unity `w` modulo `p^e`, as documented on [`GBFVBatchEncoder`].
fn batch_root(ptxt_mod: &GBFVPlaintextModulus, max_hensel_exponent: usize, log_n: usize) -> Result<(UBig, UBig)> {
    ensure!(
        max_hensel_exponent > 0,
        "batch encoder: hensel lifting exponent must be positive"
    );
    ensure!(
        log_n <= MAX_RING_DEGREE.trailing_zeros() as usize,
        "batch encoder: ring degree exceeds the supported maximum"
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

/// For every slot position `pos < n = 2^log_n`, the index in the output of the forward
/// NTT of degree `n`, which holds the value at `psi^(2 brv(index) + 1)`, of the root
/// `psi^(e(pos))`, `e(pos) = (-1)^j 5^i mod 2n` for `pos = 2 i + j` (`e(0) = 1` for `n = 1`).
fn slot_ntt_indices(log_n: usize) -> Vec<usize> {
    let two_n: usize = 2 << log_n;
    let index = |e: usize| bit_reverse((e - 1) / 2, 1 << log_n);
    if log_n == 0 {
        return vec![index(1)];
    }
    let mut indices: Vec<usize> = Vec::with_capacity(1 << log_n);
    let mut power: usize = 1;
    for _ in 0..(1 << log_n) / 2 {
        indices.push(index(power));
        indices.push(index(two_n - power));
        power = power * 5 % two_n;
    }
    indices
}

/// `x mod m` in `[0, m)`.
pub(crate) fn reduce(x: &IBig, m: &UBig) -> UBig {
    let m: IBig = IBig::from(m.clone());
    UBig::try_from(((x % &m) + &m) % &m).expect("a reduced residue is non-negative")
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
fn root_of_unity(p: &UBig, log_n: usize, t: &[i64]) -> Result<UBig> {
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

    let zero = ring.reduce(0u8);
    let zeta = generator.pow(&UBig::from(n / t.len()));
    let zeta_squared = &zeta * &zeta;
    let mut candidate = zeta;
    for k in (1..2 * t.len()).step_by(2) {
        let value = t.iter().rev().fold(zero.clone(), |acc, &c| acc * &candidate + ring.reduce(c));
        if value == zero {
            return Ok(generator.pow(&UBig::from(k)).residue());
        }
        candidate *= &zeta_squared;
    }
    anyhow::bail!("batch encoder: plaintext modulus has no root of order 2n")
}

/// Deterministic Miller-Rabin over the first 13 prime bases: exact below
/// `3.317 * 10^24`, a strong probable-prime test above.
fn is_prime(n: &UBig) -> bool {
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
    use super::*;
    use crate::test_suite::{magma_modulus, pow_mod};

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
            .map(|(i, &c)| IBig::from(c) * IBig::from(pow_mod(&x, &UBig::from(i), p)))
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
        let indices: Vec<usize> = slot_ntt_indices(9);
        for k in 0..512 / t.n() {
            let e: usize = 2 * bit_reverse(indices[k * t.n()], 512) + 1;
            assert_eq!(pow_mod(&w, &UBig::from(e * 512 / t.n()), &p), UBig::from(2u8));
        }
    }

    #[test]
    fn rejects_invalid_parameters() {
        let t: GBFVPlaintextModulus = magma_modulus();
        // `2^16 + 1` is not 1 modulo `2^18`.
        assert!(batch_root(&t, 2, 17).is_err());
        assert!(batch_root(&t, 2, 1000).is_err());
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
