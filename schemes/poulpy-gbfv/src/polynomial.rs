//! Precomputed polynomials for GBFV bootstrapping, computed on the host: the lowest digit
//! removal polynomial of ring bootstrapping and the lookup table polynomial of field
//! bootstrapping.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    fast_div::ConstDivisor,
    ops::{BitTest, RemEuclid},
};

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

/// Symmetry of a lookup table that [`lut_polynomial`] also imposes on the negated inputs,
/// Magma's `is_structured_lut`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutSymmetry {
    /// No structure (`0`): only the inputs around the scaled messages are interpolated.
    None,
    /// An odd table (`1`): `f(-x) = -f(x)` on every interpolated input.
    Odd,
    /// An even table (`2`): `f(-x) = f(x)` on every interpolated input.
    Even,
}

/// The noise removal polynomial modulo `p` with a folded lookup table, for inputs with noise in
/// `[-B, B]`: an integer polynomial `f` with `f(scale m + e) = lut[m]` modulo `p` for every
/// message `m` in `[0, lut.len())` and every `e` in `[-B, B]`, Magma's
/// `GetLutPolynomialOverField`. Its coefficients, lowest degree first, lie in `[0, p)`, without
/// trailing zeros.
///
/// The auxiliary modulus is `lut.len()`. Magma's defaults are `scale = floor(p / lut.len())` and
/// the identity table `lut[m] = m`, which removes the noise only; the table entries are taken
/// modulo `p`.
///
/// With [`LutSymmetry::Odd`] or [`LutSymmetry::Even`], every input `x` also fixes
/// `f(-x) = -lut[m]` or `lut[m]`, so the point set is symmetric and `f` is odd or even.
///
/// `f` is the interpolation polynomial of smallest degree through the inputs modulo `p`, of
/// degree below their number, by Lagrange's formula over the master polynomial
/// `M(x) = prod_i (x - x_i)`: `f = sum_i y_i M(x) / ((x - x_i) M'(x_i))`.
///
/// # Errors
///
/// When `p` is not an odd prime, `B` is zero, the table has fewer than two entries, `scale` is
/// zero, or two inputs are congruent modulo `p` with different outputs, so that the noise
/// intervals of different messages overlap (Magma's field bootstrapping asks for
/// `2B + 1 <= scale`) or, under a symmetry, an input is its own negation with a non-zero odd
/// output or meets the negation of another message's interval.
pub fn lut_polynomial(p: &UBig, b: usize, scale: &UBig, lut: &[UBig], symmetry: LutSymmetry) -> Result<Vec<UBig>> {
    ensure!(*p != UBig::from(2u8) && is_prime(p), "lut polynomial: p must be an odd prime");
    ensure!(b >= 1, "lut polynomial: the noise bound must be positive");
    ensure!(lut.len() >= 2, "lut polynomial: the table must have at least two entries");
    ensure!(*scale != UBig::ZERO, "lut polynomial: the scale must be positive");

    let modulus: IBig = IBig::from(p.clone());
    let reduce = |x: IBig| -> UBig { x.rem_euclid(&modulus) };
    let negate = |y: &UBig| -> UBig { if *y == UBig::ZERO { UBig::ZERO } else { p - y } };

    // Interpolation points modulo `p`, each input once.
    let mut points: BTreeMap<UBig, UBig> = BTreeMap::new();
    let mut add = |x: UBig, y: UBig| -> Result<()> {
        match points.get(&x) {
            Some(existing) => ensure!(
                *existing == y,
                "lut polynomial: two inputs congruent modulo p have different outputs"
            ),
            None => {
                points.insert(x, y);
            }
        }
        Ok(())
    };
    let bound: IBig = IBig::from(b);
    for (m, entry) in lut.iter().enumerate() {
        let y: UBig = entry % p;
        let center: IBig = IBig::from(scale * UBig::from(m));
        let mut input: IBig = &center - &bound;
        while input <= &center + &bound {
            add(reduce(input.clone()), y.clone())?;
            match symmetry {
                LutSymmetry::None => {}
                LutSymmetry::Odd => add(reduce(-&input), negate(&y))?,
                LutSymmetry::Even => add(reduce(-&input), y.clone())?,
            }
            input += IBig::ONE;
        }
    }

    let (xs, ys): (Vec<UBig>, Vec<UBig>) = points.into_iter().unzip();
    let mut f: Vec<UBig> = interpolate(&xs, &ys, p);
    while f.len() > 1 && f.last() == Some(&UBig::ZERO) {
        f.pop();
    }
    Ok(f)
}

/// The polynomial of degree below `xs.len()` through the points `(xs[i], ys[i])` modulo the
/// prime `p`, the `xs` distinct and reduced, on `xs.len()` coefficients.
///
/// Lagrange's formula over `M(x) = prod_i (x - x_i)`: the weights `1 / M'(x_i)`, with
/// `M'(x_i) = prod_{j != i} (x_i - x_j)`, are inverted together by Montgomery's trick, and each
/// `M(x) / (x - x_i)` comes from `M` by synthetic division: `O(k^2)` products and one inversion.
fn interpolate(xs: &[UBig], ys: &[UBig], p: &UBig) -> Vec<UBig> {
    let k: usize = xs.len();
    let sub = |a: &UBig, b: &UBig| -> UBig { if a >= b { a - b } else { a + p - b } };

    // `M(x)`, monic of degree `k`.
    let mut master: Vec<UBig> = vec![UBig::ONE];
    for x in xs {
        master = poly_mul(&master, &[sub(&UBig::ZERO, x), UBig::ONE], p);
    }

    // `M'(x_i)`, then their inverses: prefix products, one inversion, then back.
    let derivatives: Vec<UBig> = (0..k)
        .map(|i| {
            (0..k)
                .filter(|&j| j != i)
                .fold(UBig::ONE, |acc, j| acc * sub(&xs[i], &xs[j]) % p)
        })
        .collect();
    let mut prefix: Vec<UBig> = Vec::with_capacity(k + 1);
    prefix.push(UBig::ONE);
    for d in &derivatives {
        let last: UBig = prefix[prefix.len() - 1].clone();
        prefix.push(last * d % p);
    }
    let mut inverse: UBig = pow_mod(&prefix[k], &(p - UBig::from(2u8)), p);
    let mut weights: Vec<UBig> = vec![UBig::ZERO; k];
    for i in (0..k).rev() {
        weights[i] = &inverse * &prefix[i] % p;
        inverse = inverse * &derivatives[i] % p;
    }

    // `sum_i y_i w_i M(x) / (x - x_i)`.
    let mut f: Vec<UBig> = vec![UBig::ZERO; k];
    for i in 0..k {
        let c: UBig = &ys[i] * &weights[i] % p;
        if c == UBig::ZERO {
            continue;
        }
        // Synthetic division of `M` by `x - x_i`: `q_{k-1} = 1`, `q_{j-1} = m_j + x_i q_j`.
        let mut q: UBig = UBig::ZERO;
        for j in (1..=k).rev() {
            q = (&master[j] + &xs[i] * q) % p;
            f[j - 1] = (&f[j - 1] + &c * &q) % p;
        }
    }
    f
}

/// `base^exponent` modulo `m`.
fn pow_mod(base: &UBig, exponent: &UBig, m: &UBig) -> UBig {
    ConstDivisor::new(m.clone()).reduce(base.clone()).pow(exponent).residue()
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

    /// Deterministic values in `[0, bound)`.
    fn pseudo_random(len: usize, seed: u64, bound: &UBig) -> Vec<UBig> {
        let mut state: u64 = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                UBig::from(state) * UBig::from(state.rotate_left(29)) % bound
            })
            .collect()
    }

    /// Checks `f(scale m + e) = lut[m]` modulo `p` for every message and every `e` in `[-B, B]`,
    /// and under a symmetry `f(-x) = -+lut[m]` there too; returns `f`.
    fn assert_lut(p: &UBig, b: usize, scale: &UBig, lut: &[UBig], symmetry: LutSymmetry) -> Vec<UBig> {
        let f: Vec<UBig> = lut_polynomial(p, b, scale, lut, symmetry).unwrap();
        assert!(f.iter().all(|c| c < p), "p={p}: a coefficient is not reduced modulo p");
        let points: usize = lut.len() * (2 * b + 1) * if symmetry == LutSymmetry::None { 1 } else { 2 };
        assert!(f.len() <= points, "p={p}, B={b}: degree {} not below {points}", f.len() - 1);
        for (m, entry) in lut.iter().enumerate() {
            let y: UBig = entry % p;
            for e in -(b as i64)..=(b as i64) {
                let x: IBig = IBig::from(scale * UBig::from(m)) + IBig::from(e);
                assert_eq!(evaluate(&f, &x, p), y, "p={p}, B={b}, m={m}, e={e}");
                let negated: UBig = match symmetry {
                    LutSymmetry::None => continue,
                    LutSymmetry::Odd => (p - &y) % p,
                    LutSymmetry::Even => y.clone(),
                };
                assert_eq!(evaluate(&f, &-x, p), negated, "p={p}, B={b}, m={m}, e={e}, negated");
            }
        }
        f
    }

    #[test]
    fn lut_polynomial_evaluates_random_tables() {
        // Magma's test: random tables of 2 to 5 entries, at Magma's default scale.
        let primes: [u64; 4] = [65_537, 1_000_003, 4_294_967_311, 4_179_340_454_199_820_289];
        for (seed, p) in primes.into_iter().enumerate() {
            let p: UBig = UBig::from(p);
            for (aux, b) in [(2, 1), (3, 7), (5, 32)] {
                let lut: Vec<UBig> = pseudo_random(aux, seed as u64 * 31 + aux as u64, &p);
                assert_lut(&p, b, &(&p / UBig::from(aux)), &lut, LutSymmetry::None);
            }
        }
    }

    #[test]
    fn lut_polynomial_identity_removes_noise() {
        // The default table `lut[m] = m` maps `scale m + e` to `m`.
        let p: UBig = UBig::from(65_537u32);
        let lut: Vec<UBig> = (0..4u8).map(UBig::from).collect();
        assert_lut(&p, 10, &(&p / UBig::from(4u8)), &lut, LutSymmetry::None);
        // Table entries are taken modulo `p`.
        let wrapped: Vec<UBig> = lut.iter().map(|y| y + &p).collect();
        assert_eq!(
            lut_polynomial(&p, 10, &UBig::from(1000u16), &wrapped, LutSymmetry::None).unwrap(),
            lut_polynomial(&p, 10, &UBig::from(1000u16), &lut, LutSymmetry::None).unwrap()
        );
    }

    #[test]
    fn lut_polynomial_symmetric_tables_give_odd_and_even_polynomials() {
        let p: UBig = UBig::from(1_000_003u32);
        let scale: UBig = &p / UBig::from(8u8);
        // An odd table vanishes at `0`, around which the first interval is centered.
        let mut odd: Vec<UBig> = pseudo_random(4, 5, &p);
        odd[0] = UBig::ZERO;
        let f: Vec<UBig> = assert_lut(&p, 6, &scale, &odd, LutSymmetry::Odd);
        assert!(f.iter().step_by(2).all(|c| *c == UBig::ZERO), "the polynomial is not odd");

        let even: Vec<UBig> = pseudo_random(4, 6, &p);
        let f: Vec<UBig> = assert_lut(&p, 6, &scale, &even, LutSymmetry::Even);
        assert!(
            f.iter().skip(1).step_by(2).all(|c| *c == UBig::ZERO),
            "the polynomial is not even"
        );
    }

    #[test]
    fn lut_polynomial_rejects_invalid_parameters() {
        let p: UBig = UBig::from(65_537u32);
        let lut: Vec<UBig> = vec![UBig::ONE, UBig::from(2u8)];
        let scale: UBig = UBig::from(100u8);
        let error = |p: u64, b: usize, scale: &UBig, lut: &[UBig], symmetry: LutSymmetry| -> String {
            lut_polynomial(&UBig::from(p), b, scale, lut, symmetry)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            error(2, 1, &scale, &lut, LutSymmetry::None),
            "lut polynomial: p must be an odd prime"
        );
        assert_eq!(
            error(9, 1, &scale, &lut, LutSymmetry::None),
            "lut polynomial: p must be an odd prime"
        );
        assert_eq!(
            error(65_537, 0, &scale, &lut, LutSymmetry::None),
            "lut polynomial: the noise bound must be positive"
        );
        assert_eq!(
            error(65_537, 1, &scale, &lut[..1], LutSymmetry::None),
            "lut polynomial: the table must have at least two entries"
        );
        assert_eq!(
            error(65_537, 1, &UBig::ZERO, &lut, LutSymmetry::None),
            "lut polynomial: the scale must be positive"
        );
        let conflict: &str = "lut polynomial: two inputs congruent modulo p have different outputs";
        // Intervals of different messages overlap: `2B + 1 > scale`.
        assert_eq!(error(65_537, 50, &scale, &lut, LutSymmetry::None), conflict);
        // An odd table with a non-zero output at `0`.
        assert_eq!(error(65_537, 1, &scale, &lut, LutSymmetry::Odd), conflict);
        // Equal outputs on overlapping intervals are no conflict.
        let constant: Vec<UBig> = vec![UBig::ONE, UBig::ONE];
        assert_eq!(
            lut_polynomial(&p, 50, &scale, &constant, LutSymmetry::None).unwrap(),
            vec![UBig::ONE]
        );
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
