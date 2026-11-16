//! Precomputed polynomials for GBFV bootstrapping, computed on the host.

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig, ops::BitTest};

use crate::layouts::is_prime;

/// The lowest digit removal polynomial modulo `p^2` for inputs with noise in `[-B, B]`: an
/// integer polynomial `f` with `f(p m + e) = p m` modulo `p^2` for every integer `m` and every
/// `e` in `[-B, B]`, of degree at most `4B + 1`. Its coefficients, lowest degree first, lie in
/// `[0, p^2)`, without trailing zeros.
///
/// This is the algorithm of the appendix of eprint 2024/153, as in Magma's
/// `GetLowestDigitRemovalPolynomialOverRing`. With `b(x) = prod_{i = -B}^{B} (x - i)`, the
/// lowest digit `e` of `x = p m + e` is `sum_{i = -B}^{B} i (1 - (x - i)^(p (p - 1)))` modulo
/// `p^2` and `b(x)^2`, which vanishes on every such input modulo `p^2`, as `b(x)` is a multiple
/// of `p` there. The polynomial removes it: `h(x) = x - sum_i i (1 - (x - i)^(p (p - 1)))`,
/// computed in `(Z / p^2)[x] / (b(x)^2)`, so of degree below `2 (2B + 1)`.
///
/// `p b(x)` vanishes on the inputs modulo `p^2` too, so `h` is reduced modulo the ideal
/// `(b^2, p b)`: `h = b q + r` by the division by the monic `b`, and `f = r + b (q mod p)`. Any
/// representative of `h` modulo that ideal takes the same values on the inputs.
///
/// # Errors
///
/// When `p` is not an odd prime, `B` is zero, or `2B >= p`, so that `[-B, B]` does not hold
/// distinct residues modulo `p`.
pub fn lowest_digit_removal_polynomial(p: &UBig, b: usize) -> Result<Vec<UBig>> {
    ensure!(
        *p != UBig::from(2u8) && is_prime(p),
        "digit removal polynomial: p must be an odd prime"
    );
    ensure!(b >= 1, "digit removal polynomial: the noise bound must be positive");
    ensure!(
        UBig::from(2 * b) < *p,
        "digit removal polynomial: the noise interval [-B, B] must hold distinct residues modulo p"
    );
    let q: UBig = p * p;
    let residue = |i: i64| -> UBig {
        let magnitude: UBig = UBig::from(i.unsigned_abs()) % &q;
        if i < 0 && magnitude != UBig::ZERO {
            &q - magnitude
        } else {
            magnitude
        }
    };
    let bound: i64 = b as i64;

    // `b(x)`, monic of degree `2B + 1`, and `b(x)^2`, monic of degree `2 (2B + 1)`.
    let mut base: Vec<UBig> = vec![UBig::ONE];
    for i in -bound..=bound {
        base = poly_mul(&base, &[residue(-i), UBig::ONE], &q);
    }
    let modulus: Vec<UBig> = poly_mul(&base, &base, &q);
    let degree: usize = modulus.len() - 1;

    // `h(x) = x - sum_i i (1 - (x - i)^(p (p - 1)))` modulo `b(x)^2`.
    let exponent: UBig = p * (p - UBig::ONE);
    let mut h: Vec<UBig> = vec![UBig::ZERO; degree];
    h[1] = UBig::ONE;
    for i in -bound..=bound {
        if i == 0 {
            continue;
        }
        let power: Vec<UBig> = poly_pow_mod(&[residue(-i), UBig::ONE], &exponent, &modulus, &q);
        // `h -= i (1 - power)`, that is `h += i (power - 1)`.
        let c: UBig = residue(i);
        for (k, coeff) in h.iter_mut().enumerate() {
            let term: UBig = power.get(k).cloned().unwrap_or(UBig::ZERO);
            let term: UBig = if k == 0 { (term + &q - UBig::ONE) % &q } else { term };
            *coeff = (&*coeff + &c * term) % &q;
        }
    }

    // `f = r + b (q mod p)`, from `h = b q + r`.
    let (quotient, remainder) = poly_div_monic(&h, &base, &q);
    let quotient: Vec<UBig> = quotient.into_iter().map(|c| c % p).collect();
    let mut f: Vec<UBig> = poly_mul(&base, &quotient, &q);
    for (k, c) in remainder.into_iter().enumerate() {
        f[k] = (&f[k] + c) % &q;
    }
    while f.len() > 1 && f.last() == Some(&UBig::ZERO) {
        f.pop();
    }
    Ok(f)
}

/// `a b` with coefficients modulo `q`.
fn poly_mul(a: &[UBig], b: &[UBig], q: &UBig) -> Vec<UBig> {
    let mut res: Vec<UBig> = vec![UBig::ZERO; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        if *x == UBig::ZERO {
            continue;
        }
        for (j, y) in b.iter().enumerate() {
            res[i + j] += x * y;
        }
    }
    res.iter_mut().for_each(|c| *c %= q);
    res
}

/// `a` modulo the monic `modulus`, coefficients modulo `q`, on `modulus.len() - 1` coefficients.
fn poly_rem_monic(mut a: Vec<UBig>, modulus: &[UBig], q: &UBig) -> Vec<UBig> {
    let degree: usize = modulus.len() - 1;
    for top in (degree..a.len()).rev() {
        let c: UBig = std::mem::take(&mut a[top]) % q;
        if c == UBig::ZERO {
            continue;
        }
        let neg: UBig = q - &c;
        for (j, m) in modulus[..degree].iter().enumerate() {
            let k: usize = top - degree + j;
            a[k] = (&a[k] + &neg * m) % q;
        }
    }
    a.resize(degree, UBig::ZERO);
    a
}

/// `a^exponent` modulo the monic `modulus`, coefficients modulo `q`.
fn poly_pow_mod(a: &[UBig], exponent: &UBig, modulus: &[UBig], q: &UBig) -> Vec<UBig> {
    let base: Vec<UBig> = poly_rem_monic(a.to_vec(), modulus, q);
    let mut res: Vec<UBig> = poly_rem_monic(vec![UBig::ONE], modulus, q);
    for bit in (0..exponent.bit_len()).rev() {
        res = poly_rem_monic(poly_mul(&res, &res, q), modulus, q);
        if exponent.bit(bit) {
            res = poly_rem_monic(poly_mul(&res, &base, q), modulus, q);
        }
    }
    res
}

/// `(quotient, remainder)` of `a` by the monic `divisor`, coefficients modulo `q`: the
/// remainder on `divisor.len() - 1` coefficients.
fn poly_div_monic(a: &[UBig], divisor: &[UBig], q: &UBig) -> (Vec<UBig>, Vec<UBig>) {
    let degree: usize = divisor.len() - 1;
    let mut rem: Vec<UBig> = a.to_vec();
    let mut quotient: Vec<UBig> = vec![UBig::ZERO; a.len().saturating_sub(degree).max(1)];
    for top in (degree..rem.len()).rev() {
        let c: UBig = std::mem::take(&mut rem[top]) % q;
        if c == UBig::ZERO {
            continue;
        }
        quotient[top - degree] = c.clone();
        let neg: UBig = q - &c;
        for (j, d) in divisor[..degree].iter().enumerate() {
            let k: usize = top - degree + j;
            rem[k] = (&rem[k] + &neg * d) % q;
        }
    }
    rem.resize(degree, UBig::ZERO);
    (quotient, rem)
}

/// `a(X^galois)` in `Z[X] / (X^n + 1)`, `n = a.len()` a power of two, `galois` odd: the ring
/// automorphism, a signed permutation of the coefficients.
pub(crate) fn ring_automorphism(a: &[IBig], galois: i64) -> Vec<IBig> {
    let n: usize = a.len();
    let two_n: i64 = 2 * n as i64;
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (j, c) in a.iter().enumerate() {
        let e: usize = (j as i64 * galois).rem_euclid(two_n) as usize;
        if e < n {
            res[e] += c;
        } else {
            res[e - n] -= c;
        }
    }
    res
}

/// The inverse of the odd `galois` modulo `2n`, `n` a power of two: `galois^(n - 1)`, as the
/// units modulo `2n` form a group of order `n`.
pub(crate) fn galois_inverse(galois: i64, n: usize) -> i64 {
    let two_n: i64 = 2 * n as i64;
    let (mut base, mut exponent, mut res): (i64, usize, i64) = (galois.rem_euclid(two_n), n - 1, 1);
    while exponent > 0 {
        if exponent & 1 == 1 {
            res = res * base % two_n;
        }
        base = base * base % two_n;
        exponent >>= 1;
    }
    res
}

#[cfg(test)]
mod tests {
    use dashu_int::{IBig, ops::RemEuclid};

    use super::*;

    /// `f(x)` modulo `q`, for a signed `x`.
    fn evaluate(f: &[UBig], x: &IBig, q: &UBig) -> UBig {
        let x: UBig = x.rem_euclid(&IBig::from(q.clone()));
        f.iter().rev().fold(UBig::ZERO, |acc, c| (acc * &x + c) % q)
    }

    /// Checks `f(p m + e) = p m` modulo `p^2` for the given messages and every `e` in `[-B, B]`,
    /// the degree bound, and that `f` is odd.
    fn assert_removes_lowest_digit(p: u64, b: usize, messages: impl Iterator<Item = u64>) {
        let p_big: UBig = UBig::from(p);
        let q: UBig = &p_big * &p_big;
        let f: Vec<UBig> = lowest_digit_removal_polynomial(&p_big, b).unwrap();
        assert!(f.len() <= 4 * b + 2, "p={p}, B={b}: degree {} above 4B + 1", f.len() - 1);
        assert!(
            f.iter().all(|c| *c < q),
            "p={p}, B={b}: a coefficient is not reduced modulo p^2"
        );
        // The extraction sum is odd, as `p (p - 1)` is even and `[-B, B]` symmetric; the
        // reduction by the even `b^2` and the division by the odd `b` keep it odd.
        assert!(
            f.iter().step_by(2).all(|c| *c == UBig::ZERO),
            "p={p}, B={b}: the polynomial is not odd"
        );
        for m in messages {
            for e in -(b as i64)..=(b as i64) {
                let x: IBig = IBig::from(p) * IBig::from(m) + IBig::from(e);
                assert_eq!(
                    evaluate(&f, &x, &q),
                    (UBig::from(p) * UBig::from(m)) % &q,
                    "p={p}, B={b}, m={m}, e={e}"
                );
            }
        }
    }

    #[test]
    fn removes_lowest_digit_of_every_input_for_small_primes() {
        for (p, b) in [(3, 1), (5, 1), (5, 2), (7, 3), (17, 4), (101, 8)] {
            assert_removes_lowest_digit(p, b, 0..p);
        }
    }

    #[test]
    fn removes_lowest_digit_for_large_primes() {
        for (p, b) in [(65_537, 5), (1_000_003, 12), (4_294_967_311, 16)] {
            let messages = (0..64u64).map(move |i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) % p);
            assert_removes_lowest_digit(p, b, messages);
        }
    }

    #[test]
    fn rejects_invalid_parameters() {
        for (p, b, message) in [
            (2u64, 1usize, "digit removal polynomial: p must be an odd prime"),
            (9, 1, "digit removal polynomial: p must be an odd prime"),
            (7, 0, "digit removal polynomial: the noise bound must be positive"),
            (
                7,
                4,
                "digit removal polynomial: the noise interval [-B, B] must hold distinct residues modulo p",
            ),
        ] {
            assert_eq!(
                lowest_digit_removal_polynomial(&UBig::from(p), b).unwrap_err().to_string(),
                message
            );
        }
    }
}
