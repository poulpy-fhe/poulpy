//! Precomputed polynomials for GBFV bootstrapping, computed on the host: the lowest digit
//! removal polynomial of ring bootstrapping and the lookup table polynomial of field
//! bootstrapping.

use std::collections::BTreeMap;

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{DivEuclid, RemEuclid},
};

use crate::numerics::{is_prime, poly_div_monic, poly_interpolate, poly_mul, poly_pow_mod, trimmed};

/// The lowest digit removal polynomial modulo `p^2` for inputs with noise in `[-B, B]`: an
/// integer polynomial `f` with `f(p m + e) = p m` modulo `p^2` for every integer `m` and every
/// `e` in `[-B, B]`, of degree at most `4B + 1`. Its coefficients, lowest degree first, lie in
/// `[0, p^2)`, without trailing zeros.
///
/// This is the algorithm of the appendix of eprint 2024/153. With `b(x) = prod_{i = -B}^{B} (x - i)`, the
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
/// When `p` is not an odd prime, `B` is zero, or `2B + 1 > p`, so that `[-B, B]` does not hold
/// distinct residues modulo `p`, which is checked before any computation.
pub(crate) fn lowest_digit_removal_polynomial(p: &UBig, b: usize) -> Result<Vec<UBig>> {
    ensure!(
        *p != UBig::from(2u8) && is_prime(p),
        "digit removal polynomial: p must be an odd prime"
    );
    ensure!(b >= 1, "digit removal polynomial: the noise bound must be positive");
    ensure!(
        UBig::from(b) * 2u8 < *p,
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
    let bound: i64 = i64::try_from(b)?;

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
    Ok(trimmed(f))
}

/// Symmetry of a lookup table that `lut_polynomial` also imposes on the negated inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutSymmetry {
    /// No structure (`0`): only the inputs around the scaled messages are interpolated.
    None,
    /// An odd table (`1`): `f(-x) = -f(x)` on every interpolated input.
    Odd,
    /// An even table (`2`): `f(-x) = f(x)` on every interpolated input.
    Even,
}

/// The scale of the lookup table polynomial, the rational `num / den`: the interval of a message
/// `m` is centered at `scale m`. Field bootstrapping takes the integer `floor(p / aux)`, and
/// lifted field bootstrapping `round(p^2 / aux) / p`, the scale its inner product leaves after
/// dividing by `p`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LutScale {
    num: UBig,
    den: UBig,
}

impl LutScale {
    pub(crate) fn separates(&self, b: usize) -> bool {
        UBig::from(b) * 2u8 * &self.den < self.num
    }

    /// The integer scale `scale`.
    pub(crate) fn integer(scale: UBig) -> Self {
        Self {
            num: scale,
            den: UBig::ONE,
        }
    }

    /// The scale `num / den`.
    ///
    /// # Errors
    ///
    /// When `den` is zero.
    pub(crate) fn fraction(num: UBig, den: UBig) -> Result<Self> {
        ensure!(
            den != UBig::ZERO,
            "lut polynomial: the denominator of the scale must be positive"
        );
        Ok(Self { num, den })
    }

    /// `ceil(scale m - b)` and `floor(scale m + b)`, the integer inputs of the interval of `m`.
    fn interval(&self, m: usize, b: usize) -> (IBig, IBig) {
        let den: IBig = IBig::from(self.den.clone());
        let center: IBig = IBig::from(&self.num * UBig::from(m));
        let radius: IBig = IBig::from(b) * &den;
        let low: IBig = -(-(&center - &radius)).div_euclid(&den);
        let high: IBig = (&center + &radius).div_euclid(&den);
        (low, high)
    }
}

/// The noise removal polynomial modulo `p` with a folded lookup table, for inputs with noise in
/// `[-B, B]`: an integer polynomial `f` with `f(x) = lut[m]` modulo `p` for every message `m` in
/// `[0, lut.len())` and every integer `x` in `[scale m - B, scale m + B]`, `scale` the rational
/// [`LutScale`]. For an integer scale these are the inputs `scale m + e`, `e` in `[-B, B]`. Its
/// coefficients, lowest degree first, lie in `[0, p)`, without trailing zeros: none for a table
/// of zeros modulo `p`.
///
/// The auxiliary modulus is `lut.len()`. Field bootstrapping takes `scale = floor(p / lut.len())`,
/// and the identity table `lut[m] = m`, which removes the noise only; the table entries are taken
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
/// zero, `2B >= scale`, so that the noise intervals of different messages overlap, all before
/// any computation, or two inputs are congruent modulo `p` with different outputs: under a
/// symmetry, an input is its own negation with a non-zero odd output or meets the negation of
/// another message's interval, and for a scale above `p / lut.len()` the last interval wraps onto
/// the first.
pub(crate) fn lut_polynomial(p: &UBig, b: usize, scale: &LutScale, lut: &[UBig], symmetry: LutSymmetry) -> Result<Vec<UBig>> {
    ensure!(*p != UBig::from(2u8) && is_prime(p), "lut polynomial: p must be an odd prime");
    ensure!(b >= 1, "lut polynomial: the noise bound must be positive");
    ensure!(lut.len() >= 2, "lut polynomial: the table must have at least two entries");
    ensure!(scale.num != UBig::ZERO, "lut polynomial: the scale must be positive");
    ensure!(
        scale.separates(b),
        "lut polynomial: the noise intervals of different messages overlap, 2B >= scale"
    );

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
    for (m, entry) in lut.iter().enumerate() {
        let y: UBig = entry % p;
        let (mut input, high) = scale.interval(m, b);
        while input <= high {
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
    Ok(trimmed(poly_interpolate(&xs, &ys, p)))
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

    /// Checks `f(x) = lut[m]` modulo `p` for every message and every integer `x` in
    /// `[scale m - B, scale m + B]`, and under a symmetry `f(-x) = -+lut[m]` there too; returns
    /// `f`.
    fn assert_lut(p: &UBig, b: usize, scale: &LutScale, lut: &[UBig], symmetry: LutSymmetry) -> Vec<UBig> {
        let f: Vec<UBig> = lut_polynomial(p, b, scale, lut, symmetry).unwrap();
        assert!(f.iter().all(|c| c < p), "p={p}: a coefficient is not reduced modulo p");
        let points: usize = lut.len() * (2 * b + 1) * if symmetry == LutSymmetry::None { 1 } else { 2 };
        assert!(f.len() <= points, "p={p}, B={b}: degree {} not below {points}", f.len() - 1);
        for (m, entry) in lut.iter().enumerate() {
            let y: UBig = entry % p;
            let (low, high) = scale.interval(m, b);
            // `2B + 1` inputs for an integer scale, `2B` or `2B + 1` for a fraction.
            let count: IBig = &high - &low + IBig::ONE;
            assert!(
                count == IBig::from(2 * b + 1) || (scale.den != UBig::ONE && count == IBig::from(2 * b)),
                "p={p}, B={b}, m={m}: {count} inputs"
            );
            let mut x: IBig = low;
            while x <= high {
                assert_eq!(evaluate(&f, &x, p), y, "p={p}, B={b}, m={m}, x={x}");
                let negated: Option<UBig> = match symmetry {
                    LutSymmetry::None => None,
                    LutSymmetry::Odd => Some((p - &y) % p),
                    LutSymmetry::Even => Some(y.clone()),
                };
                if let Some(negated) = negated {
                    assert_eq!(evaluate(&f, &-&x, p), negated, "p={p}, B={b}, m={m}, x={x}, negated");
                }
                x += IBig::ONE;
            }
        }
        f
    }

    #[test]
    fn lut_polynomial_evaluates_random_tables() {
        // Random tables of 2 to 5 entries, at the scale of field bootstrapping.
        let primes: [u64; 4] = [65_537, 1_000_003, 4_294_967_311, 4_179_340_454_199_820_289];
        for (seed, p) in primes.into_iter().enumerate() {
            let p: UBig = UBig::from(p);
            for (aux, b) in [(2, 1), (3, 7), (5, 32)] {
                let lut: Vec<UBig> = pseudo_random(aux, seed as u64 * 31 + aux as u64, &p);
                assert_lut(&p, b, &LutScale::integer(&p / UBig::from(aux)), &lut, LutSymmetry::None);
            }
        }
    }

    #[test]
    fn lut_polynomial_identity_removes_noise() {
        // The default table `lut[m] = m` maps `scale m + e` to `m`.
        let p: UBig = UBig::from(65_537u32);
        let lut: Vec<UBig> = (0..4u8).map(UBig::from).collect();
        assert_lut(&p, 10, &LutScale::integer(&p / UBig::from(4u8)), &lut, LutSymmetry::None);
        // Table entries are taken modulo `p`.
        let wrapped: Vec<UBig> = lut.iter().map(|y| y + &p).collect();
        let scale: LutScale = LutScale::integer(UBig::from(1000u16));
        assert_eq!(
            lut_polynomial(&p, 10, &scale, &wrapped, LutSymmetry::None).unwrap(),
            lut_polynomial(&p, 10, &scale, &lut, LutSymmetry::None).unwrap()
        );
    }

    #[test]
    fn lut_polynomial_symmetric_tables_give_odd_and_even_polynomials() {
        let p: UBig = UBig::from(1_000_003u32);
        let scale: LutScale = LutScale::integer(&p / UBig::from(8u8));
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
    fn lut_polynomial_fraction_of_an_integer_is_the_integer_scale() {
        let p: UBig = UBig::from(1_000_003u32);
        let lut: Vec<UBig> = pseudo_random(3, 7, &p);
        let scale: UBig = &p / UBig::from(3u8);
        let fraction: LutScale = LutScale::fraction(&scale * UBig::from(7u8), UBig::from(7u8)).unwrap();
        assert_eq!(
            lut_polynomial(&p, 5, &fraction, &lut, LutSymmetry::None).unwrap(),
            lut_polynomial(&p, 5, &LutScale::integer(scale), &lut, LutSymmetry::None).unwrap()
        );
    }

    /// At the scale of lifted field bootstrapping, `round(p^2 / aux) / p`, the table is
    /// interpolated on every integer of each interval, and evaluates to `lut[m]` on the input the
    /// inner product leaves: `round(x / p) + e`, `x = round(p^2 / aux) (m + aux v) mod p^2` the
    /// scaled slot with an overflow `v` in `[-3, 3]`, which `round(x / p)` keeps within one of
    /// `scale m`, so for every `e` in `[-(B - 1), B - 1]`. Without a symmetry and with an even
    /// table (`lut[m] = lut[aux - m]`).
    #[test]
    fn lut_polynomial_at_the_lifted_scale() {
        for p in [65_537u64, 1_000_003, 4_294_967_311] {
            let p: UBig = UBig::from(p);
            let q: UBig = &p * &p;
            for (aux, b) in [(2usize, 3usize), (3, 7), (4, 2), (5, 32)] {
                let lifted: UBig = (&q + UBig::from(aux / 2)) / UBig::from(aux);
                let scale: LutScale = LutScale::fraction(lifted.clone(), p.clone()).unwrap();
                for symmetry in [LutSymmetry::None, LutSymmetry::Even] {
                    let random: Vec<UBig> = pseudo_random(aux, (aux * 13 + b) as u64, &p);
                    // At a scale near `p / aux`, the negation of the interval of `m` meets that of
                    // `aux - m`, so an even table has `lut[m] = lut[aux - m]`, as the table
                    // `[0, 1]` of the reduction modulo 2.
                    let lut: Vec<UBig> = match symmetry {
                        LutSymmetry::Even => (0..aux).map(|m| random[m.min(aux - m)].clone()).collect(),
                        _ => random,
                    };
                    let f: Vec<UBig> = assert_lut(&p, b, &scale, &lut, symmetry);
                    for (m, entry) in lut.iter().enumerate() {
                        for v in -3i64..=3 {
                            let slot: IBig = IBig::from(m) + IBig::from(aux) * IBig::from(v);
                            let x: UBig = (IBig::from(lifted.clone()) * slot).rem_euclid(&IBig::from(q.clone()));
                            let divided: IBig = IBig::from((x + (&p >> 1)) / &p);
                            for e in -(b as i64 - 1)..=(b as i64 - 1) {
                                assert_eq!(
                                    evaluate(&f, &(&divided + IBig::from(e)), &p),
                                    entry % &p,
                                    "p={p}, aux={aux}, B={b}, m={m}, v={v}, e={e}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lut_polynomial_fractional_centers_cover_the_whole_field() {
        let lut: Vec<_> = (0..8u8).map(UBig::from).collect();
        let scale = LutScale::fraction(UBig::from(36u8), UBig::from(17u8)).unwrap();
        assert_lut(&UBig::from(17u8), 1, &scale, &lut, LutSymmetry::None);

        let scale = LutScale::fraction(UBig::from(2_097_216u32), UBig::from(65_537u32)).unwrap();
        let mut next = IBig::from(-16);
        for m in 0..2048 {
            let (low, high) = scale.interval(m, 16);
            assert_eq!(low, next);
            next = high + IBig::ONE;
        }
        assert_eq!(next, IBig::from(65_537 - 16));
    }

    #[test]
    fn lut_polynomial_rejects_invalid_parameters() {
        let p: UBig = UBig::from(65_537u32);
        let lut: Vec<UBig> = vec![UBig::ONE, UBig::from(2u8)];
        let scale: LutScale = LutScale::integer(UBig::from(100u8));
        let error = |p: u64, b: usize, scale: &LutScale, lut: &[UBig], symmetry: LutSymmetry| -> String {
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
            error(65_537, 1, &LutScale::integer(UBig::ZERO), &lut, LutSymmetry::None),
            "lut polynomial: the scale must be positive"
        );
        // Intervals of different messages overlap, `2B >= scale`, whatever the outputs, and a
        // bound past `usize::MAX / 2` is refused before any walk.
        let overlap: &str = "lut polynomial: the noise intervals of different messages overlap, 2B >= scale";
        assert_eq!(error(65_537, 50, &scale, &lut, LutSymmetry::None), overlap);
        let constant: Vec<UBig> = vec![UBig::ONE, UBig::ONE];
        assert_eq!(error(65_537, 50, &scale, &constant, LutSymmetry::None), overlap);
        assert_eq!(error(65_537, usize::MAX, &scale, &lut, LutSymmetry::None), overlap);
        assert!(lut_polynomial(&p, 49, &LutScale::integer(UBig::from(99u8)), &constant, LutSymmetry::None).is_ok());
        let fraction = |num: u8, den: u8| LutScale::fraction(UBig::from(num), UBig::from(den)).unwrap();
        assert_eq!(error(65_537, 1, &fraction(4, 2), &lut, LutSymmetry::None), overlap);
        assert!(lut_polynomial(&p, 1, &fraction(5, 2), &lut, LutSymmetry::None).is_ok());
        assert_eq!(
            LutScale::fraction(UBig::ONE, UBig::ZERO).unwrap_err().to_string(),
            "lut polynomial: the denominator of the scale must be positive"
        );
        // An odd table with a non-zero output at `0`.
        assert_eq!(
            error(65_537, 1, &scale, &lut, LutSymmetry::Odd),
            "lut polynomial: two inputs congruent modulo p have different outputs"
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
            (
                7,
                usize::MAX,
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
