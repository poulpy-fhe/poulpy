//! Host arithmetic of the setup: integers and polynomials with big-integer coefficients, in
//! `Z[X] / (X^n + 1)`, over `Z / q` and over a prime field, and the tail of a Gaussian noise.

use anyhow::Result;
use dashu_int::{
    IBig, UBig,
    fast_div::ConstDivisor,
    ops::{BitTest, RemEuclid},
};
use poulpy_core::layouts::{galois_at, galois_compose, galois_inverse};
use poulpy_hal::layouts::{Ring, Standard};

use crate::layouts::GBFVPlaintextModulus;

/// `x mod m` in `[0, m)`.
pub(crate) fn reduce(x: &IBig, m: &UBig) -> UBig {
    let m: IBig = IBig::from(m.clone());
    UBig::try_from(((x % &m) + &m) % &m).expect("a reduced residue is non-negative")
}

/// `x` reduced into `[-m/2, m/2)`, `m > 0`.
pub(crate) fn centered_rem(x: IBig, m: &IBig) -> IBig {
    let mut r: IBig = x % m;
    if r < IBig::ZERO {
        r += m;
    }
    if IBig::from(2u8) * &r >= *m {
        r -= m;
    }
    r
}

/// `a * b` in `Z[X]/(X^n + 1)`, `n = max(a.len(), b.len())`, both lengths powers of two:
/// the operand of smaller degree `m` stands for its embedding `X -> X^(n/m)`.
pub(crate) fn negacyclic_mul(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
    let (a, b): (&[IBig], &[IBig]) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let n: usize = a.len();
    let stride: usize = n / b.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (j, bj) in b.iter().enumerate() {
        if *bj == IBig::ZERO {
            continue;
        }
        for (i, ai) in a.iter().enumerate() {
            let prod: IBig = ai * bj;
            let e: usize = i + stride * j;
            if e < n {
                res[e] += prod;
            } else {
                res[e - n] -= prod;
            }
        }
    }
    res
}

/// `a(X^galois)` in `Z[X] / (X^n + 1)`, `n = a.len()` a power of two, `galois` odd: the ring
/// automorphism, a signed permutation of the coefficients.
pub(crate) fn ring_automorphism(a: &[IBig], galois: i64) -> Vec<IBig> {
    let n: usize = a.len();
    let order: i64 = Standard::CYCLOTOMIC_ORDER_FACTOR * n as i64;
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (j, c) in a.iter().enumerate() {
        let e: usize = (j as i64 * galois).rem_euclid(order) as usize;
        if e < n {
            res[e] += c;
        } else {
            res[e - n] -= c;
        }
    }
    res
}

/// `base^exponent` modulo `m`.
pub(crate) fn pow_mod(base: &UBig, exponent: &UBig, m: &UBig) -> UBig {
    ConstDivisor::new(m.clone()).reduce(base.clone()).pow(exponent).residue()
}

/// `x^-1` modulo the prime `p`, `x` non-zero modulo `p`.
pub(crate) fn inverse_mod_p(x: &UBig, p: &UBig) -> UBig {
    pow_mod(x, &(p - UBig::from(2u8)), p)
}

/// `a b` with coefficients modulo `q`, on `a.len() + b.len() - 1` coefficients; empty when an
/// operand is.
pub(crate) fn poly_mul(a: &[UBig], b: &[UBig], q: &UBig) -> Vec<UBig> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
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

/// `(quotient, remainder)` of `a` by the monic `divisor`, coefficients modulo `q`: the
/// remainder on `divisor.len() - 1` coefficients.
pub(crate) fn poly_div_monic(a: &[UBig], divisor: &[UBig], q: &UBig) -> (Vec<UBig>, Vec<UBig>) {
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

/// `a^exponent` modulo the monic `modulus`, coefficients modulo `q`.
pub(crate) fn poly_pow_mod(a: &[UBig], exponent: &UBig, modulus: &[UBig], q: &UBig) -> Vec<UBig> {
    let rem = |a: &[UBig]| poly_div_monic(a, modulus, q).1;
    let base: Vec<UBig> = rem(a);
    let mut res: Vec<UBig> = rem(&[UBig::ONE]);
    for bit in (0..exponent.bit_len()).rev() {
        res = rem(&poly_mul(&res, &res, q));
        if exponent.bit(bit) {
            res = rem(&poly_mul(&res, &base, q));
        }
    }
    res
}

/// `a` without its leading zero coefficients; empty for the zero polynomial.
pub(crate) fn trimmed(mut a: Vec<UBig>) -> Vec<UBig> {
    while a.last() == Some(&UBig::ZERO) {
        a.pop();
    }
    a
}

/// `a - b` over `F_p`.
pub(crate) fn poly_sub(a: &[UBig], b: &[UBig], p: &UBig) -> Vec<UBig> {
    let len: usize = a.len().max(b.len());
    trimmed(
        (0..len)
            .map(|i| {
                let x: UBig = a.get(i).cloned().unwrap_or(UBig::ZERO);
                let y: UBig = b.get(i).cloned().unwrap_or(UBig::ZERO) % p;
                (x + p - y) % p
            })
            .collect(),
    )
}

/// `(quotient, remainder)` of `a` by the non-zero `b` over `F_p`.
pub(crate) fn poly_div_rem(a: &[UBig], b: &[UBig], p: &UBig) -> (Vec<UBig>, Vec<UBig>) {
    let lead_inverse: UBig = inverse_mod_p(b.last().expect("a non-zero divisor"), p);
    let mut rem: Vec<UBig> = a.to_vec();
    let mut quotient: Vec<UBig> = vec![UBig::ZERO; a.len().saturating_sub(b.len()) + 1];
    while rem.len() >= b.len() && !rem.is_empty() {
        let shift: usize = rem.len() - b.len();
        let c: UBig = rem.last().expect("non-empty") * &lead_inverse % p;
        for (j, y) in b.iter().enumerate() {
            let term: UBig = &c * y % p;
            rem[shift + j] = (&rem[shift + j] + p - term) % p;
        }
        quotient[shift] = c;
        rem = trimmed(rem);
    }
    (trimmed(quotient), rem)
}

/// The inverse of `a` modulo the non-constant `m` over `F_p[X]` by the extended Euclidean
/// algorithm, reduced modulo `m`, or `None` when they share a factor.
pub(crate) fn poly_inverse_mod(a: &[UBig], m: &[UBig], p: &UBig) -> Option<Vec<UBig>> {
    let (_, a) = poly_div_rem(a, m, p);
    let (mut r0, mut r1): (Vec<UBig>, Vec<UBig>) = (m.to_vec(), a);
    let (mut s0, mut s1): (Vec<UBig>, Vec<UBig>) = (Vec::new(), vec![UBig::ONE]);
    while !r1.is_empty() {
        let (q, r) = poly_div_rem(&r0, &r1, p);
        let s: Vec<UBig> = poly_sub(&s0, &trimmed(poly_mul(&q, &s1, p)), p);
        (r0, r1) = (r1, r);
        (s0, s1) = (s1, s);
    }
    // The gcd `r0` must be a non-zero constant.
    if r0.len() != 1 {
        return None;
    }
    let c: UBig = inverse_mod_p(&r0[0], p);
    let (_, inverse) = poly_div_rem(&trimmed(poly_mul(&s0, &[c], p)), m, p);
    Some(inverse)
}

/// The coefficients of `f`, in `[0, q)`, as their centered representatives modulo the odd `q`.
pub(crate) fn poly_centered(f: &[UBig], q: &UBig) -> Vec<IBig> {
    let modulus: IBig = IBig::from(q.clone());
    f.iter().map(|c| centered_rem(IBig::from(c.clone()), &modulus)).collect()
}

/// `a` with its coefficients reduced into `[0, p)` and its leading zeros removed.
pub(crate) fn poly_reduced(a: &[IBig], p: &UBig) -> Vec<UBig> {
    let modulus: IBig = IBig::from(p.clone());
    trimmed(a.iter().map(|c| c.rem_euclid(&modulus)).collect())
}

/// `a` times `factor`, on `n` coefficients.
pub(crate) fn poly_scaled(a: &[UBig], factor: &UBig, n: usize) -> Vec<IBig> {
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (r, c) in res.iter_mut().zip(a) {
        *r = IBig::from(c * factor);
    }
    res
}

/// The polynomial of degree below `xs.len()` through the points `(xs[i], ys[i])` modulo the
/// prime `p`, the `xs` distinct and reduced, on `xs.len()` coefficients.
///
/// Lagrange's formula over `M(x) = prod_i (x - x_i)`: the weights `1 / M'(x_i)`, with
/// `M'(x_i) = prod_{j != i} (x_i - x_j)`, are inverted together by Montgomery's trick, and each
/// `M(x) / (x - x_i)` comes from `M` by synthetic division: `O(k^2)` products and one inversion.
pub(crate) fn poly_interpolate(xs: &[UBig], ys: &[UBig], p: &UBig) -> Vec<UBig> {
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

/// Norm `N(t)` and adjugate `adj(t)`, the product of the automorphisms of `t` other than
/// the identity, of `t` in `Z[X]/(X^n + 1)`, `n = t.len()`, so that `t * adj(t) = N(t)`.
///
/// Descends the tower of subrings: the relative norm of `t` to the subring of half the
/// degree is `t(X) t(-X) = e(Y)^2 - Y o(Y)^2`, with `Y = X^2` and `t = e(X^2) + X o(X^2)`.
/// Climbing back, `adj(t)(X) = t(-X) adj(t(X) t(-X))(X^2)`. Quadratic in `n`.
pub(crate) fn norm_and_adjugate(t: &[IBig]) -> (IBig, Vec<IBig>) {
    let mut level: Vec<IBig> = t.to_vec();
    // `t_i(-X)` at each level `i` of the descent.
    let mut conjugates: Vec<Vec<IBig>> = Vec::new();
    while level.len() > 1 {
        let half: usize = level.len() / 2;
        let even: Vec<IBig> = level.iter().step_by(2).cloned().collect();
        let odd: Vec<IBig> = level.iter().skip(1).step_by(2).cloned().collect();
        let even_sq: Vec<IBig> = negacyclic_mul(&even, &even);
        let odd_sq: Vec<IBig> = negacyclic_mul(&odd, &odd);
        let next: Vec<IBig> = (0..half)
            .map(|i| {
                // `Y * odd_sq` in `Z[Y]/(Y^half + 1)`.
                let y_odd_sq: IBig = if i == 0 { -&odd_sq[half - 1] } else { odd_sq[i - 1].clone() };
                &even_sq[i] - y_odd_sq
            })
            .collect();
        let conjugate: Vec<IBig> = level
            .into_iter()
            .enumerate()
            .map(|(i, c)| if i % 2 == 1 { -c } else { c })
            .collect();
        conjugates.push(conjugate);
        level = next;
    }
    let norm: IBig = level.pop().unwrap_or(IBig::ZERO);

    let mut adjugate: Vec<IBig> = vec![IBig::ONE];
    for conjugate in conjugates.iter().rev() {
        adjugate = negacyclic_mul(conjugate, &adjugate);
    }
    (norm, adjugate)
}

/// `log2(x)` for `x >= 1`, from its 53 leading bits.
pub(crate) fn log2(x: &UBig) -> f64 {
    let shift: usize = x.bit_len().saturating_sub(53);
    let top: u64 = u64::try_from(x >> shift).expect("53 bits fit a word");
    (top as f64).log2() + shift as f64
}

/// The constant of the diagonal `e` for the giant `g`, both Galois elements as core holds
/// them, `sigma_g^-1(flatten(c_e, sigma_e(dm)))`, `c_e` the encoded and folded diagonal at the
/// degree `n = c_e.len()`, `dm` the defining modulus, or the centered residue modulo `q` without
/// one. As `sigma(Flatten(x, dm)) = Flatten(sigma(x), sigma(dm))`, it is computed by flattening
/// modulo `dm` itself: `sigma_(g^-1 e)(Flatten(sigma_e^-1(c_e), dm))`.
pub(crate) fn giant_constant(
    c_e: &[IBig],
    e: i64,
    g: i64,
    defining_modulus: Option<&GBFVPlaintextModulus>,
    q: &UBig,
) -> Result<Vec<IBig>> {
    let order: i64 = Standard::CYCLOTOMIC_ORDER_FACTOR * c_e.len() as i64;
    let u: Vec<IBig> = ring_automorphism(c_e, galois_at(galois_inverse(e), order));
    let flat: Vec<IBig> = match defining_modulus {
        Some(dm) => dm.flatten(&u)?,
        None => {
            let modulus: IBig = IBig::from(q.clone());
            u.iter().map(|x| centered_rem(x.clone(), &modulus)).collect()
        }
    };
    Ok(ring_automorphism(
        &flat,
        galois_at(galois_compose(galois_inverse(g), e), order),
    ))
}

/// The number of standard deviations at which the largest of `n` coefficients of a centered
/// Gaussian noise sits on average: `sqrt(2) y`, `y` solving `y^2 + asinh(sqrt(pi) y / 2) =
/// log2(n) ln 2`, the Mills-ratio form of `n erfc(y) = 1` of
/// `docs/guides/base2k-failure-probability.md`.
pub(crate) fn tail_factor(n: usize) -> f64 {
    let target: f64 = (n as f64).log2() * std::f64::consts::LN_2;
    let f = |y: f64| y * y + (std::f64::consts::PI.sqrt() * y / 2.0).asinh() - target;
    let (mut lo, mut hi): (f64, f64) = (0.0, 64.0);
    for _ in 0..200 {
        let mid: f64 = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    std::f64::consts::SQRT_2 * 0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ints(coeffs: &[i64]) -> Vec<IBig> {
        coeffs.iter().map(|&c| IBig::from(c)).collect()
    }

    fn residues(coeffs: &[u8]) -> Vec<UBig> {
        coeffs.iter().map(|&c| UBig::from(c)).collect()
    }

    #[test]
    fn centered_remainder_is_congruent_and_centered() {
        let m: IBig = IBig::from(7);
        for x in -20..=20 {
            let r: IBig = centered_rem(IBig::from(x), &m);
            assert_eq!((IBig::from(x) - &r) % &m, IBig::ZERO, "x={x}");
            assert!(IBig::from(-3) <= r && r <= IBig::from(3), "x={x}: {r}");
        }
        // `[-m/2, m/2)`: a tie goes to the lower end.
        let m: IBig = IBig::from(4);
        assert_eq!(centered_rem(IBig::from(2), &m), IBig::from(-2));
        assert_eq!(centered_rem(IBig::from(-2), &m), IBig::from(-2));
        assert_eq!(centered_rem(IBig::from(5), &m), IBig::ONE);
    }

    #[test]
    fn ring_automorphism_is_the_signed_permutation() {
        // `1 + 2X + 3X^2 + 4X^3` in `Z[X]/(X^4 + 1)`: `X^6 = -X^2`, `X^9 = X`, `X^-1 = -X^3`.
        let a: Vec<IBig> = ints(&[1, 2, 3, 4]);
        assert_eq!(ring_automorphism(&a, 3), ints(&[1, 4, -3, 2]));
        assert_eq!(ring_automorphism(&a, -1), ints(&[1, -4, -3, -2]));
        assert_eq!(ring_automorphism(&a, 1), a);
        // An element acts through its class modulo the order `2n`, and core's inverse undoes it.
        let b: Vec<IBig> = ints(&[3, -1, 4, 1, -5, 9, 2, -6, 5, 3, -5, 8, 9, 7, -9, 3]);
        for g in [3, 5, -1, 9, 31] {
            let image: Vec<IBig> = ring_automorphism(&b, g);
            assert_eq!(ring_automorphism(&b, g + 32), image, "g={g}");
            assert_eq!(ring_automorphism(&image, galois_at(galois_inverse(g), 32)), b, "g={g}");
        }
    }

    #[test]
    fn monic_division_reconstructs_the_dividend() {
        let q: UBig = UBig::from(97u8);
        let a: Vec<UBig> = residues(&[5, 0, 33, 96, 1, 7]);
        let divisor: Vec<UBig> = residues(&[3, 50, 1]);
        let (quotient, remainder) = poly_div_monic(&a, &divisor, &q);
        assert_eq!(remainder.len(), 2);
        let mut back: Vec<UBig> = poly_mul(&quotient, &divisor, &q);
        back.resize(a.len(), UBig::ZERO);
        for (c, r) in back.iter_mut().zip(&remainder) {
            *c = (&*c + r) % &q;
        }
        assert_eq!(back, a);
        // A dividend of lower degree is its own remainder.
        let (quotient, remainder) = poly_div_monic(&residues(&[4]), &divisor, &q);
        assert_eq!(quotient, residues(&[0]));
        assert_eq!(remainder, residues(&[4, 0]));
    }

    #[test]
    fn modular_power_matches_repeated_products() {
        let q: UBig = UBig::from(97u8);
        let modulus: Vec<UBig> = residues(&[3, 0, 5, 1]);
        let a: Vec<UBig> = residues(&[2, 7, 1, 90, 4]);
        let mut expected: Vec<UBig> = poly_div_monic(&residues(&[1]), &modulus, &q).1;
        for exponent in 0u8..12 {
            assert_eq!(
                poly_pow_mod(&a, &UBig::from(exponent), &modulus, &q),
                expected,
                "exponent {exponent}"
            );
            expected = poly_div_monic(&poly_mul(&expected, &a, &q), &modulus, &q).1;
        }
    }

    #[test]
    fn adjugate_times_t_is_the_norm() {
        let cases: [&[i64]; 4] = [&[5], &[3, -2], &[2, -1, 1, 0], &[3, 1, -4, 1, 5, -9, 2, 6]];
        for t in cases {
            let t: Vec<IBig> = ints(t);
            let (norm, adjugate) = norm_and_adjugate(&t);
            let product: Vec<IBig> = negacyclic_mul(&t, &adjugate);
            assert_eq!(product[0], norm, "t={t:?}");
            assert!(product[1..].iter().all(|c| *c == IBig::ZERO), "t={t:?}");
        }
        assert_eq!(norm_and_adjugate(&ints(&[3, -2])).0, IBig::from(13));
    }

    #[test]
    fn log2_reads_the_leading_bits() {
        assert_eq!(log2(&UBig::ONE), 0.0);
        assert_eq!(log2(&(UBig::ONE << 200)), 200.0);
        assert!((log2(&UBig::from(3u8)) - 3f64.log2()).abs() < 1e-15);
        // Past 53 bits only the leading bits count: `2^100 + 1` reads as `2^100`.
        assert_eq!(log2(&((UBig::ONE << 100) + UBig::ONE)), 100.0);
    }

    #[test]
    fn giant_constant_flattens_the_diagonal_brought_back() {
        let q: UBig = UBig::from(17u8);
        let c: Vec<IBig> = [9, -20, 3, 40].map(IBig::from).to_vec();
        let centered: Vec<IBig> = c.iter().map(|x| centered_rem(x.clone(), &IBig::from(17))).collect();
        // The identity steps leave the centered residues.
        assert_eq!(giant_constant(&c, 1, 1, None, &q).unwrap(), centered);
        // With `g = e`, the constant is the flattened `sigma_e^-1(c)`.
        let e: i64 = 5;
        let back: Vec<IBig> = ring_automorphism(&c, galois_at(galois_inverse(e), 8));
        let want: Vec<IBig> = back.iter().map(|x| centered_rem(x.clone(), &IBig::from(17))).collect();
        assert_eq!(giant_constant(&c, e, e, None, &q).unwrap(), want);
        // A defining modulus flattens instead of reducing modulo `q`.
        let dm: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[3]).unwrap();
        assert_eq!(giant_constant(&c, e, e, Some(&dm), &q).unwrap(), dm.flatten(&back).unwrap());
    }

    #[test]
    fn reduction_is_euclidean() {
        let m: UBig = UBig::from(7u8);
        assert_eq!(reduce(&IBig::from(10), &m), UBig::from(3u8));
        assert_eq!(reduce(&IBig::from(-1), &m), UBig::from(6u8));
        assert_eq!(reduce(&IBig::from(-7), &m), UBig::ZERO);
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

    #[test]
    fn polynomial_inverse_over_a_prime_field() {
        let p: UBig = UBig::from(17u8);
        // `m = X^2 + 1` over `F_17` factors as `(X - 4)(X + 4)`: `X - 4` shares a factor, `X + 1`
        // is invertible.
        let m: Vec<UBig> = vec![UBig::ONE, UBig::ZERO, UBig::ONE];
        assert!(poly_inverse_mod(&[UBig::from(13u8), UBig::ONE], &m, &p).is_none());
        let a: Vec<UBig> = vec![UBig::ONE, UBig::ONE];
        let inverse: Vec<UBig> = poly_inverse_mod(&a, &m, &p).unwrap();
        assert_eq!(poly_div_rem(&poly_mul(&a, &inverse, &p), &m, &p).1, vec![UBig::ONE]);
        let (q, r) = poly_div_rem(&[UBig::from(5u8)], &m, &p);
        assert!(q.is_empty());
        assert_eq!(r, vec![UBig::from(5u8)]);
    }
}
