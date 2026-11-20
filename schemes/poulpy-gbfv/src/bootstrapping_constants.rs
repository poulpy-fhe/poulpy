//! The constants of GBFV bootstrapping, computed on the host: Magma's `beta`, `beta_square`,
//! `multiplier` and `post_mul` of `FieldBootstrappingSetup` and `RingBootstrappingSetup`.
//!
//! For a plaintext modulus `t` that is a prime of degree one of characteristic `p`, `beta = p / t`
//! is a ring element. The constants live in the smallest subring holding `t`, of degree `n_t`,
//! and stand for their embedding `X -> X^(N / n_t)`: the embedding commutes with the reduction
//! modulo `X^n_t + 1` and with the inversion modulo `t` over `F_p[X]`, so they are Magma's
//! constants. Their use:
//! - field bootstrapping folds [`field_multiplier`] into the first SlotToCoeff stage and
//!   [`beta`] into the last CoeffToSlot stage, and evaluates the lookup table polynomial at the
//!   scale [`field_scale`];
//! - ring bootstrapping folds [`beta_square`] into the last CoeffToSlot stage and multiplies
//!   the lowest digit removal polynomial by [`ring_post_multiplier`].

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig, fast_div::ConstDivisor, ops::RemEuclid};

use crate::layouts::{GBFVPlaintextModulus, is_prime, negacyclic_mul};

/// `beta = p / t`, `p` the characteristic of `t`, in the subring of `t`, of degree `t.n()`:
/// `p numerator / characteristic`, with `1 / t = numerator / characteristic`. For an integer
/// `t = p`, `beta = 1`.
///
/// # Errors
///
/// When `t` is not a prime of degree one: its characteristic is not a prime equal to its norm.
pub fn beta(t: &GBFVPlaintextModulus) -> Result<Vec<IBig>> {
    let p: &UBig = prime_characteristic(t)?;
    let characteristic: IBig = IBig::from(t.characteristic().clone());
    let p: IBig = IBig::from(p.clone());
    Ok(t.numerator().iter().map(|c| p.clone() * c / &characteristic).collect())
}

/// `beta^2` modulo `X^n_t + 1`, in the subring of `t`, as Magma reduces it modulo `f`.
///
/// # Errors
///
/// As [`beta`].
pub fn beta_square(t: &GBFVPlaintextModulus) -> Result<Vec<IBig>> {
    let beta: Vec<IBig> = beta(t)?;
    Ok(negacyclic_mul(&beta, &beta))
}

/// The scale of the lookup table polynomial of field bootstrapping: `floor(p / aux)`, which maps
/// a message modulo the auxiliary modulus `aux` to the multiple of `p / aux` it sits at.
///
/// # Errors
///
/// As [`beta`], and when `aux` is below 2 or above `p`.
pub fn field_scale(t: &GBFVPlaintextModulus, auxiliary_modulus: &UBig) -> Result<UBig> {
    let p: &UBig = prime_characteristic(t)?;
    ensure!(
        *auxiliary_modulus >= UBig::from(2u8) && auxiliary_modulus <= p,
        "bootstrapping constants: the auxiliary modulus must be in 2..=p"
    );
    Ok(p / auxiliary_modulus)
}

/// The multiplier of field bootstrapping, folded into its first SlotToCoeff stage:
/// `floor(p / aux) (beta^-1 mod t) (n / nb_slots)`, the inverse taken modulo `t` over
/// `F_p[X]` with its coefficients in `[0, p)` (`1` for an integer `t`), and `n / nb_slots` the
/// factor compensating the trace omitted before the modulus raise, `n` the degree of the ring
/// bootstrapping works in and `nb_slots` its number of slots. In the subring of `t`.
///
/// # Errors
///
/// As [`field_scale`], when `n` and `nb_slots` are not powers of two with `nb_slots <= n` or `t`
/// does not live in the ring of degree `n`, and when `beta` is not invertible modulo `t`.
pub fn field_multiplier(t: &GBFVPlaintextModulus, n: usize, nb_slots: usize, auxiliary_modulus: &UBig) -> Result<Vec<IBig>> {
    let scale: UBig = field_scale(t, auxiliary_modulus)?;
    let factor: UBig = trace_factor(t, n, nb_slots)? * scale;
    let inverse: Vec<UBig> = inverse_mod_t(t, &beta(t)?)?;
    Ok(scaled(&inverse, &factor, t.n()))
}

/// The post-multiplier of ring bootstrapping, the factor of every coefficient of its lowest
/// digit removal polynomial: `(beta^2 mod t)^-1 (n / nb_slots)`, the inverse taken modulo `t`
/// over `F_p[X]` with its coefficients in `[0, p)` (`1` for an integer `t`), `beta^2` as
/// [`beta_square`] gives it, and `n / nb_slots` as for [`field_multiplier`]. In the subring of
/// `t`.
///
/// # Errors
///
/// As [`beta`], when `n` and `nb_slots` are not powers of two with `nb_slots <= n` or `t` does
/// not live in the ring of degree `n`, and when `beta^2` is not invertible modulo `t`.
pub fn ring_post_multiplier(t: &GBFVPlaintextModulus, n: usize, nb_slots: usize) -> Result<Vec<IBig>> {
    let factor: UBig = trace_factor(t, n, nb_slots)?;
    let inverse: Vec<UBig> = inverse_mod_t(t, &beta_square(t)?)?;
    Ok(scaled(&inverse, &factor, t.n()))
}

/// The prime characteristic `p` of `t`, refusing a `t` that is not a prime of degree one.
fn prime_characteristic(t: &GBFVPlaintextModulus) -> Result<&UBig> {
    let p: &UBig = t.characteristic();
    ensure!(
        t.norm() == p && is_prime(p),
        "bootstrapping constants: the plaintext modulus must be a prime of degree one"
    );
    Ok(p)
}

/// `n / nb_slots`, refusing shapes that are not powers of two with `nb_slots <= n`, or a `t`
/// outside the ring of degree `n`.
fn trace_factor(t: &GBFVPlaintextModulus, n: usize, nb_slots: usize) -> Result<UBig> {
    ensure!(
        n.is_power_of_two() && nb_slots.is_power_of_two() && nb_slots <= n,
        "bootstrapping constants: the degree and the number of slots must be powers of two, the slots at most the degree"
    );
    ensure!(
        t.n() <= n,
        "bootstrapping constants: the plaintext modulus must live in the ring of degree n"
    );
    Ok(UBig::from(n / nb_slots))
}

/// `a` times `factor`, on `n` coefficients.
fn scaled(a: &[UBig], factor: &UBig, n: usize) -> Vec<IBig> {
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (r, c) in res.iter_mut().zip(a) {
        *r = IBig::from(c * factor);
    }
    res
}

/// The inverse of `a` modulo `t` over `F_p[X]`, `p` the characteristic of `t`, as Magma's
/// `InverseMod(Fpz!a, Fpz!t)`, its coefficients in `[0, p)`; `[1]` for an integer `t`, as Magma
/// takes it.
fn inverse_mod_t(t: &GBFVPlaintextModulus, a: &[IBig]) -> Result<Vec<UBig>> {
    if t.ptxt_mod()[1..].iter().all(|c| *c == IBig::ZERO) {
        return Ok(vec![UBig::ONE]);
    }
    let p: &UBig = t.characteristic();
    let modulus: Vec<UBig> = reduce_poly(t.ptxt_mod(), p);
    poly_inverse_mod(&reduce_poly(a, p), &modulus, p)
        .ok_or_else(|| anyhow::anyhow!("bootstrapping constants: beta is not invertible modulo t"))
}

/// `a` with its coefficients reduced into `[0, p)` and its leading zeros removed.
fn reduce_poly(a: &[IBig], p: &UBig) -> Vec<UBig> {
    let modulus: IBig = IBig::from(p.clone());
    trimmed(a.iter().map(|c| c.rem_euclid(&modulus)).collect())
}

/// `a` without its leading zero coefficients; empty for the zero polynomial.
fn trimmed(mut a: Vec<UBig>) -> Vec<UBig> {
    while a.last() == Some(&UBig::ZERO) {
        a.pop();
    }
    a
}

/// `a - b` over `F_p`.
fn poly_sub(a: &[UBig], b: &[UBig], p: &UBig) -> Vec<UBig> {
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

/// `a b` over `F_p`.
fn poly_mul(a: &[UBig], b: &[UBig], p: &UBig) -> Vec<UBig> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut res: Vec<UBig> = vec![UBig::ZERO; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            res[i + j] = (&res[i + j] + x * y) % p;
        }
    }
    trimmed(res)
}

/// `(quotient, remainder)` of `a` by the non-zero `b` over `F_p`.
fn poly_div_rem(a: &[UBig], b: &[UBig], p: &UBig) -> (Vec<UBig>, Vec<UBig>) {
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

/// `x^-1` modulo the prime `p`, `x` non-zero modulo `p`.
fn inverse_mod_p(x: &UBig, p: &UBig) -> UBig {
    ConstDivisor::new(p.clone())
        .reduce(x.clone())
        .pow(&(p - UBig::from(2u8)))
        .residue()
}

/// The inverse of `a` modulo the non-constant `m` over `F_p[X]` by the extended Euclidean
/// algorithm, reduced modulo `m`, or `None` when they share a factor.
fn poly_inverse_mod(a: &[UBig], m: &[UBig], p: &UBig) -> Option<Vec<UBig>> {
    let (_, a) = poly_div_rem(a, m, p);
    let (mut r0, mut r1): (Vec<UBig>, Vec<UBig>) = (m.to_vec(), a);
    let (mut s0, mut s1): (Vec<UBig>, Vec<UBig>) = (Vec::new(), vec![UBig::ONE]);
    while !r1.is_empty() {
        let (q, r) = poly_div_rem(&r0, &r1, p);
        let s: Vec<UBig> = poly_sub(&s0, &poly_mul(&q, &s1, p), p);
        (r0, r1) = (r1, r);
        (s0, s1) = (s1, s);
    }
    // The gcd `r0` must be a non-zero constant.
    if r0.len() != 1 {
        return None;
    }
    let c: UBig = inverse_mod_p(&r0[0], p);
    let (_, inverse) = poly_div_rem(&poly_mul(&s0, &[c], p), m, p);
    Some(inverse)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ints(coeffs: &[i64]) -> Vec<IBig> {
        coeffs.iter().map(|&c| IBig::from(c)).collect()
    }

    /// `X^32 - 2` at degree 512, stored as `X - 2` at degree 16, of characteristic `2^16 + 1`.
    fn magma_modulus() -> GBFVPlaintextModulus {
        let mut coeffs: Vec<i64> = vec![0; 512];
        coeffs[0] = -2;
        coeffs[32] = 1;
        GBFVPlaintextModulus::new(&coeffs).unwrap()
    }

    /// The prime moduli of the tests: the Magma binomial, `-2 - X - X^2 + X^3` of norm 17 and the
    /// integer `2^16 + 1`.
    fn moduli() -> [GBFVPlaintextModulus; 3] {
        [
            magma_modulus(),
            GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).unwrap(),
            GBFVPlaintextModulus::new(&[65_537]).unwrap(),
        ]
    }

    /// `a b` modulo `t` over `F_p[X]`, the plain polynomial product as Magma's `InverseMod`
    /// defines its inverse, `p` the characteristic of `t` (modulo `p` alone for an integer `t`).
    fn mul_mod_t(t: &GBFVPlaintextModulus, a: &[IBig], b: &[IBig]) -> Vec<UBig> {
        let p: &UBig = t.characteristic();
        let product: Vec<UBig> = poly_mul(&reduce_poly(a, p), &reduce_poly(b, p), p);
        let modulus: Vec<UBig> = reduce_poly(t.ptxt_mod(), p);
        if modulus.len() <= 1 {
            return product;
        }
        poly_div_rem(&product, &modulus, p).1
    }

    /// Whether `a b - c` lies in the ideal `(t)` of the ring of `t`: its representative modulo
    /// `t` is zero, the identity the plaintext ring `Z[X] / (X^n + 1, t)` sees.
    fn congruent_in_ring(t: &GBFVPlaintextModulus, a: &[IBig], b: &[IBig], c: &IBig) -> bool {
        let mut difference: Vec<IBig> = negacyclic_mul(a, b);
        difference[0] -= c;
        t.flatten(&difference).unwrap().iter().all(|x| *x == IBig::ZERO)
    }

    #[test]
    fn beta_times_t_is_p() {
        for t in moduli() {
            let p: IBig = IBig::from(t.characteristic().clone());
            let product: Vec<IBig> = negacyclic_mul(&beta(&t).unwrap(), t.ptxt_mod());
            assert_eq!(product[0], p, "t={:?}", t.ptxt_mod());
            assert!(product[1..].iter().all(|c| *c == IBig::ZERO), "t={:?}", t.ptxt_mod());
            let b: Vec<IBig> = beta(&t).unwrap();
            assert_eq!(beta_square(&t).unwrap(), negacyclic_mul(&b, &b));
        }
        // BFV: `beta = p / p = 1`.
        assert_eq!(beta(&moduli()[2]).unwrap(), ints(&[1]));
    }

    #[test]
    fn multipliers_invert_beta_modulo_t() {
        let aux: UBig = UBig::from(4u8);
        for t in moduli() {
            let context: String = format!("t={:?}", t.ptxt_mod());
            let (n, nb_slots): (usize, usize) = (512, 512 / 16);
            let factor: IBig = IBig::from(n / nb_slots);
            let scale: UBig = field_scale(&t, &aux).unwrap();
            assert_eq!(scale, t.characteristic() / &aux, "{context}: scale");

            // `beta multiplier = scale factor` and `beta^2 post_multiplier = factor` modulo `t`, as
            // polynomials over `F_p` and in the plaintext ring.
            let multiplier: Vec<IBig> = field_multiplier(&t, n, nb_slots, &aux).unwrap();
            assert_eq!(multiplier.len(), t.n(), "{context}: in the subring of t");
            let want: IBig = IBig::from(scale) * &factor;
            let beta: Vec<IBig> = beta(&t).unwrap();
            let want_mod_p: Vec<UBig> = reduce_poly(std::slice::from_ref(&want), t.characteristic());
            assert_eq!(mul_mod_t(&t, &beta, &multiplier), want_mod_p, "{context}: multiplier");
            assert!(
                congruent_in_ring(&t, &beta, &multiplier, &want),
                "{context}: multiplier in the ring"
            );
            let post: Vec<IBig> = ring_post_multiplier(&t, n, nb_slots).unwrap();
            let beta_square: Vec<IBig> = beta_square(&t).unwrap();
            let want_mod_p: Vec<UBig> = reduce_poly(std::slice::from_ref(&factor), t.characteristic());
            assert_eq!(mul_mod_t(&t, &beta_square, &post), want_mod_p, "{context}: post-multiplier");
            assert!(
                congruent_in_ring(&t, &beta_square, &post, &factor),
                "{context}: post-multiplier in the ring"
            );
        }
    }

    #[test]
    fn magma_reference_constants() {
        // `t = X - 2` at degree 16: modulo `t` over `F_p` a polynomial is its value at 2, so the
        // inverses are the constants `beta(2)^-1` and `beta(2)^-2` modulo `p`.
        let t: GBFVPlaintextModulus = magma_modulus();
        let p: UBig = t.characteristic().clone();
        let at_two = |a: &[IBig]| -> UBig {
            let modulus: IBig = IBig::from(p.clone());
            a.iter().rev().fold(UBig::ZERO, |acc, c| {
                (IBig::from(acc) * IBig::from(2) + c).rem_euclid(&modulus)
            })
        };
        let beta_at_two: UBig = at_two(&beta(&t).unwrap());
        let inverse: UBig = inverse_mod_p(&beta_at_two, &p);
        let post: Vec<IBig> = ring_post_multiplier(&t, 512, 32).unwrap();
        let mut want: Vec<IBig> = vec![IBig::ZERO; 16];
        want[0] = IBig::from(&inverse * &inverse % &p * UBig::from(16u8));
        assert_eq!(post, want);
    }

    #[test]
    fn integer_modulus_takes_unit_inverses() {
        // BFV, `t = p`: Magma takes the inverses as 1, so the multipliers are the factors alone.
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
        assert_eq!(ring_post_multiplier(&t, 64, 8).unwrap(), ints(&[8]));
        assert_eq!(
            field_multiplier(&t, 64, 8, &UBig::from(4u8)).unwrap(),
            vec![IBig::from(8 * (65_537 / 4))]
        );
    }

    #[test]
    fn rejects_invalid_parameters() {
        let error = |result: Result<Vec<IBig>>| result.unwrap_err().to_string();
        // `3 - 2X - 2X^3` has characteristic 17 and norm `17^2`: not a prime of degree one.
        let product: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[3, -2, 0, -2]).unwrap();
        let prime: &str = "bootstrapping constants: the plaintext modulus must be a prime of degree one";
        assert_eq!(error(beta(&product)), prime);
        assert_eq!(error(ring_post_multiplier(&product, 64, 8)), prime);
        // `1649 = 17 * 97` is an integer of norm 1649 but not prime.
        assert_eq!(error(beta(&GBFVPlaintextModulus::new(&[1649]).unwrap())), prime);

        let t: GBFVPlaintextModulus = magma_modulus();
        let shape: &str =
            "bootstrapping constants: the degree and the number of slots must be powers of two, the slots at most the degree";
        assert_eq!(error(ring_post_multiplier(&t, 48, 8)), shape);
        assert_eq!(error(ring_post_multiplier(&t, 64, 128)), shape);
        assert_eq!(
            error(ring_post_multiplier(&t, 8, 4)),
            "bootstrapping constants: the plaintext modulus must live in the ring of degree n"
        );
        let aux: &str = "bootstrapping constants: the auxiliary modulus must be in 2..=p";
        assert_eq!(error(field_multiplier(&t, 512, 32, &UBig::ONE)), aux);
        assert_eq!(error(field_multiplier(&t, 512, 32, &UBig::from(65_538u32))), aux);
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
