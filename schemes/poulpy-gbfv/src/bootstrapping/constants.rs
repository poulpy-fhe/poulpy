//! The constants of ring and field bootstrapping, computed on the host: `beta`, its analogue
//! `beta_sq` for a generator of `(t^2)` and the multipliers folded into the maps and the
//! polynomials.
//!
//! For a plaintext modulus `t` that is a prime of degree one of characteristic `p`, `beta = p / t`
//! is a ring element, and so is `beta_sq = p^2 / t_sq` for a generator `t_sq` of the ideal
//! `(t^2)`. The constants live in the smallest subring holding the moduli they are built from, of
//! degree `n_t` (or the larger of the degrees of `t` and `t_sq`), and stand for their embedding
//! `X -> X^(N / n_t)`: the embedding commutes with the reduction modulo `X^n_t + 1` and with the
//! inversion modulo `t` over `F_p[X]`, so they are the constants of the whole ring. Their use:
//! - field bootstrapping folds [`field_multiplier`] into the first SlotToCoeff stage and
//!   [`beta`] into the last CoeffToSlot stage, and evaluates the lookup table polynomial at the
//!   scale [`field_scale`]; lifted, its SlotToCoeff runs modulo `p^2` and takes
//!   [`field_multiplier_lifted`] instead, and the polynomial the scale [`field_lut_scale_lifted`];
//! - ring bootstrapping folds [`beta_square`] into the last CoeffToSlot stage and multiplies
//!   the lowest digit removal polynomial by [`ring_post_multiplier`].

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig};

use crate::{
    bootstrapping::polynomial::LutScale,
    layouts::GBFVPlaintextModulus,
    numerics::{centered_rem, is_prime, negacyclic_mul, poly_inverse_mod, poly_reduced, poly_scaled},
};

/// `beta = p / t`, `p` the characteristic of `t`, in the subring of `t`, of degree `t.n()`:
/// `p numerator / characteristic`, with `1 / t = numerator / characteristic`. For an integer
/// `t = p`, `beta = 1`.
///
/// # Errors
///
/// When `t` is not a prime of degree one: its characteristic is not a prime equal to its norm.
pub(crate) fn beta(t: &GBFVPlaintextModulus) -> Result<Vec<IBig>> {
    let p: &UBig = prime_characteristic(t)?;
    let characteristic: IBig = IBig::from(t.characteristic().clone());
    let p: IBig = IBig::from(p.clone());
    Ok(t.numerator().iter().map(|c| p.clone() * c / &characteristic).collect())
}

/// `beta_sq = p^2 / t_sq`, `p` the characteristic of `t` and `t_sq` a generator of the ideal
/// `(t^2)`, in the subring of `t_sq`: the numerator of `1 / t_sq = numerator / p^2`. For
/// `t_sq = t^2` it is `beta^2`.
///
/// # Errors
///
/// As [`beta`], and when the characteristic of `t_sq` is not `p^2`. That `t_sq` generates `(t^2)`
/// is the caller's to ensure, as
/// [`GBFVBootstrappingModuli`](crate::layouts::GBFVBootstrappingModuli) does.
pub(crate) fn beta_square(t: &GBFVPlaintextModulus, t_square: &GBFVPlaintextModulus) -> Result<Vec<IBig>> {
    let p: &UBig = prime_characteristic(t)?;
    ensure!(
        *t_square.characteristic() == p * p,
        "bootstrapping constants: t_square must have characteristic p^2"
    );
    Ok(t_square.numerator().to_vec())
}

/// The scale of the lookup table polynomial of field bootstrapping: `floor(p / aux)`, which maps
/// a message modulo the auxiliary modulus `aux` to the multiple of `p / aux` it sits at.
///
/// # Errors
///
/// As [`beta`], and when `aux` is below 2 or above `p`.
pub(crate) fn field_scale(t: &GBFVPlaintextModulus, auxiliary_modulus: &UBig) -> Result<UBig> {
    let p: &UBig = prime_characteristic(t)?;
    ensure!(
        *auxiliary_modulus >= UBig::from(2u8) && auxiliary_modulus <= p,
        "bootstrapping constants: the auxiliary modulus must be in 2..=p"
    );
    Ok(p / auxiliary_modulus)
}

/// The scale of lifted field bootstrapping, whose SlotToCoeff runs modulo `p^2`:
/// `round(p^2 / aux)`, halves rounded up. Rounding, rather than flooring, keeps
/// `aux round(p^2 / aux)` within `aux / 2` of `p^2`, so that an overflow `v` of a slot
/// `m + aux v` adds at most `|v| aux / 2` to the scaled slot modulo `p^2`, which the division by
/// `p` of the mod raise all but removes. For `aux = 2` it is `(p^2 + 1) / 2`, the inverse of 2.
///
/// # Errors
///
/// As [`field_scale`].
// Lifted field bootstrapping takes the lifted constants; until then only the tests read them.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn field_scale_lifted(t: &GBFVPlaintextModulus, auxiliary_modulus: &UBig) -> Result<UBig> {
    field_scale(t, auxiliary_modulus)?;
    let p: &UBig = t.characteristic();
    Ok((p * p + (auxiliary_modulus >> 1)) / auxiliary_modulus)
}

/// The scale of the lookup table polynomial of lifted field bootstrapping,
/// `round(p^2 / aux) / p` ([`field_scale_lifted`] over `p`): the mod raise from `p^2` to `p`
/// divides the scaled slots by `p`.
///
/// # Errors
///
/// As [`field_scale`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn field_lut_scale_lifted(t: &GBFVPlaintextModulus, auxiliary_modulus: &UBig) -> Result<LutScale> {
    LutScale::fraction(field_scale_lifted(t, auxiliary_modulus)?, t.characteristic().clone())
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
pub(crate) fn field_multiplier(
    t: &GBFVPlaintextModulus,
    n: usize,
    nb_slots: usize,
    auxiliary_modulus: &UBig,
) -> Result<Vec<IBig>> {
    let scale: UBig = field_scale(t, auxiliary_modulus)?;
    let factor: UBig = trace_factor(t, n, nb_slots)? * scale;
    let inverse: Vec<UBig> = inverse_mod_t(t, &beta(t)?)?;
    Ok(poly_scaled(&inverse, &factor, t.n()))
}

/// The multiplier of lifted field bootstrapping, folded into its first SlotToCoeff stage, which
/// runs modulo `p^2` on inputs under the generator `t_sq` of `(t^2)`:
/// `round(p^2 / aux) inv (n / nb_slots)`, `n / nb_slots` as for [`field_multiplier`] and `inv`
/// the inverse of `beta_sq = p^2 / t_sq` ([`beta_square`]) modulo `(t_sq)`: its inverse modulo
/// `t` over `F_p[X]`, `i`, lifted by one Hensel step, `i (2 - beta_sq i)`, as `beta_sq i - 1`
/// in `(t)` makes `beta_sq i (2 - beta_sq i) - 1 = -(beta_sq i - 1)^2` lie in `(t^2) = (t_sq)`.
/// Its coefficients are centered modulo `p^2`, which lies in `(t_sq)`. In the larger of the
/// subrings of `t` and `t_sq`.
///
/// # Errors
///
/// As [`field_scale`] and [`beta_square`], when `n` and `nb_slots` are not powers of two with
/// `nb_slots <= n` or `t` or `t_square` does not live in the ring of degree `n`, and when
/// `beta_sq` is not invertible modulo `t`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn field_multiplier_lifted(
    t: &GBFVPlaintextModulus,
    t_square: &GBFVPlaintextModulus,
    n: usize,
    nb_slots: usize,
    auxiliary_modulus: &UBig,
) -> Result<Vec<IBig>> {
    let scale: UBig = field_scale_lifted(t, auxiliary_modulus)?;
    let factor: UBig = trace_factor(t, n, nb_slots)? * scale;
    ensure!(
        t_square.n() <= n,
        "bootstrapping constants: t_square must live in the ring of degree n"
    );
    let beta_square: Vec<IBig> = beta_square(t, t_square)?;
    let degree: usize = beta_square.len().max(t.n());
    let inverse: Vec<IBig> = poly_scaled(&inverse_mod_t(t, &beta_square)?, &UBig::ONE, degree);

    // The Hensel step `inv (2 - beta_sq inv)`, then the factors, modulo `p^2`.
    let p: &UBig = t.characteristic();
    let p_square: IBig = IBig::from(p * p);
    let mut correction: Vec<IBig> = negacyclic_mul(&beta_square, &inverse).into_iter().map(|c| -c).collect();
    correction[0] += IBig::from(2u8);
    let factor: IBig = IBig::from(factor);
    Ok(negacyclic_mul(&inverse, &correction)
        .into_iter()
        .map(|c| centered_rem(c * &factor, &p_square))
        .collect())
}

/// The post-multiplier of ring bootstrapping, the factor of every coefficient of its lowest
/// digit removal polynomial: `(beta_sq mod t)^-1 (n / nb_slots)`, the inverse taken modulo `t`
/// over `F_p[X]` with its coefficients in `[0, p)` (`1` for an integer `t`), `beta_sq` as
/// [`beta_square`] gives it for the generator `t_square` of `(t^2)`, and `n / nb_slots` as for
/// [`field_multiplier`]. In the larger of the subrings of `t` and `t_square`.
///
/// # Errors
///
/// As [`beta_square`], when `n` and `nb_slots` are not powers of two with `nb_slots <= n` or `t`
/// or `t_square` does not live in the ring of degree `n`, and when `beta_sq` is not invertible
/// modulo `t`.
pub(crate) fn ring_post_multiplier(
    t: &GBFVPlaintextModulus,
    t_square: &GBFVPlaintextModulus,
    n: usize,
    nb_slots: usize,
) -> Result<Vec<IBig>> {
    let factor: UBig = trace_factor(t, n, nb_slots)?;
    ensure!(
        t_square.n() <= n,
        "bootstrapping constants: t_square must live in the ring of degree n"
    );
    let beta_square: Vec<IBig> = beta_square(t, t_square)?;
    let inverse: Vec<UBig> = inverse_mod_t(t, &beta_square)?;
    Ok(poly_scaled(&inverse, &factor, beta_square.len().max(t.n())))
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

/// The inverse of `a` modulo `t` over `F_p[X]`, `p` the characteristic of `t`, its coefficients
/// in `[0, p)`, at the larger `n` of the degrees of `a` and `t`, the one of smaller degree
/// standing for its embedding.
///
/// For an integer `t = p` the plaintext ring is `F_p[X] / (X^n + 1)`, so the inverse is taken
/// modulo `X^n + 1`: `[1]` for `a = 1`, the `beta` and `beta_sq` of `t^2`, whose multipliers are
/// then the factors alone.
fn inverse_mod_t(t: &GBFVPlaintextModulus, a: &[IBig]) -> Result<Vec<UBig>> {
    let p: &UBig = t.characteristic();
    let n: usize = a.len().max(t.n());
    let a: Vec<UBig> = poly_reduced(&embedded(a, n), p);
    let modulus: Vec<UBig> = if t.ptxt_mod()[1..].iter().all(|c| *c == IBig::ZERO) {
        if a == [UBig::ONE] {
            return Ok(vec![UBig::ONE]);
        }
        let mut cyclotomic: Vec<UBig> = vec![UBig::ZERO; n + 1];
        cyclotomic[0] = UBig::ONE;
        cyclotomic[n] = UBig::ONE;
        cyclotomic
    } else {
        poly_reduced(&embedded(t.ptxt_mod(), n), p)
    };
    poly_inverse_mod(&a, &modulus, p).ok_or_else(|| anyhow::anyhow!("bootstrapping constants: beta is not invertible modulo t"))
}

/// `a(X^(n / a.len()))`, `a` of a power-of-two degree dividing `n`: its embedding at degree `n`.
fn embedded(a: &[IBig], n: usize) -> Vec<IBig> {
    let stride: usize = n / a.len();
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (i, c) in a.iter().enumerate() {
        res[i * stride] = c.clone();
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::ops::{RemEuclid, UnsignedAbs};

    use crate::numerics::{inverse_mod_p, poly_div_rem, poly_mul};

    fn ints(coeffs: &[i64]) -> Vec<IBig> {
        coeffs.iter().map(|&c| IBig::from(c)).collect()
    }

    /// `X^32 - 2` at degree 512, stored as `X - 2` at degree 16, of characteristic `2^16 + 1`.
    fn binomial_modulus() -> GBFVPlaintextModulus {
        let mut coeffs: Vec<i64> = vec![0; 512];
        coeffs[0] = -2;
        coeffs[32] = 1;
        GBFVPlaintextModulus::new(&coeffs).unwrap()
    }

    /// The prime moduli of the tests: the binomial `X^32 - 2`, `-2 - X - X^2 + X^3` of norm 17
    /// and the integer `2^16 + 1`.
    fn moduli() -> [GBFVPlaintextModulus; 3] {
        [
            binomial_modulus(),
            GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).unwrap(),
            GBFVPlaintextModulus::new(&[65_537]).unwrap(),
        ]
    }

    /// `a b` modulo `t` over `F_p[X]`, the plain polynomial product of which `inverse_mod_t`
    /// gives the inverse, `p` the characteristic of `t` (modulo `p` alone for an integer `t`).
    fn mul_mod_t(t: &GBFVPlaintextModulus, a: &[IBig], b: &[IBig]) -> Vec<UBig> {
        let p: &UBig = t.characteristic();
        let product: Vec<UBig> = poly_mul(&poly_reduced(a, p), &poly_reduced(b, p), p);
        let modulus: Vec<UBig> = poly_reduced(t.ptxt_mod(), p);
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
            assert_eq!(beta_square(&t, &t.square().unwrap()).unwrap(), negacyclic_mul(&b, &b));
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
            let want_mod_p: Vec<UBig> = poly_reduced(std::slice::from_ref(&want), t.characteristic());
            assert_eq!(mul_mod_t(&t, &beta, &multiplier), want_mod_p, "{context}: multiplier");
            assert!(
                congruent_in_ring(&t, &beta, &multiplier, &want),
                "{context}: multiplier in the ring"
            );
            let square: GBFVPlaintextModulus = t.square().unwrap();
            let post: Vec<IBig> = ring_post_multiplier(&t, &square, n, nb_slots).unwrap();
            let beta_square: Vec<IBig> = beta_square(&t, &square).unwrap();
            let want_mod_p: Vec<UBig> = poly_reduced(std::slice::from_ref(&factor), t.characteristic());
            assert_eq!(mul_mod_t(&t, &beta_square, &post), want_mod_p, "{context}: post-multiplier");
            assert!(
                congruent_in_ring(&t, &beta_square, &post, &factor),
                "{context}: post-multiplier in the ring"
            );
        }
    }

    #[test]
    fn binomial_modulus_constants() {
        // `t = X - 2` at degree 16: modulo `t` over `F_p` a polynomial is its value at 2, so the
        // inverses are the constants `beta(2)^-1` and `beta(2)^-2` modulo `p`.
        let t: GBFVPlaintextModulus = binomial_modulus();
        let p: UBig = t.characteristic().clone();
        let at_two = |a: &[IBig]| -> UBig {
            let modulus: IBig = IBig::from(p.clone());
            a.iter().rev().fold(UBig::ZERO, |acc, c| {
                (IBig::from(acc) * IBig::from(2) + c).rem_euclid(&modulus)
            })
        };
        let beta_at_two: UBig = at_two(&beta(&t).unwrap());
        let inverse: UBig = inverse_mod_p(&beta_at_two, &p);
        let post: Vec<IBig> = ring_post_multiplier(&t, &t.square().unwrap(), 512, 32).unwrap();
        let mut want: Vec<IBig> = vec![IBig::ZERO; 16];
        want[0] = IBig::from(&inverse * &inverse % &p * UBig::from(16u8));
        assert_eq!(post, want);
    }

    #[test]
    fn integer_modulus_takes_unit_inverses() {
        // BFV, `t = p`: the inverses are 1, so the multipliers are the factors alone.
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
        assert_eq!(ring_post_multiplier(&t, &t.square().unwrap(), 64, 8).unwrap(), ints(&[8]));
        assert_eq!(
            field_multiplier(&t, 64, 8, &UBig::from(4u8)).unwrap(),
            vec![IBig::from(8 * (65_537 / 4))]
        );
    }

    /// `t^2 (1 + X + X^2)`, the square times the cyclotomic unit `(1 - X^3) / (1 - X)`, at degree
    /// `n`: a generator of `(t^2)` other than `t^2`.
    fn square_times_unit(t: &GBFVPlaintextModulus, n: usize) -> GBFVPlaintextModulus {
        let mut unit: Vec<IBig> = vec![IBig::ZERO; n];
        unit[..3].fill(IBig::ONE);
        GBFVPlaintextModulus::from_coeffs(negacyclic_mul(&unit, t.square().unwrap().ptxt_mod())).unwrap()
    }

    #[test]
    fn constants_of_other_generators_of_the_square() {
        let n: usize = 512;
        for t in moduli() {
            // In the subring of `t` (degree 4 at least, which the unit needs) and in a larger one.
            for degree in [t.n().max(4), 4 * t.n().max(4)] {
                let t_square: GBFVPlaintextModulus = square_times_unit(&t, degree);
                assert!(t_square.generates_same_ideal(&t.square().unwrap()));
                let context: String = format!("t={:?}, degree={degree}", t.ptxt_mod());
                let p: IBig = IBig::from(t.characteristic().clone());

                // `beta_sq t_sq = p^2`, in the subring of `t_sq`.
                let beta_square: Vec<IBig> = beta_square(&t, &t_square).unwrap();
                assert_eq!(beta_square.len(), t_square.n(), "{context}: in the subring of t_sq");
                let product: Vec<IBig> = negacyclic_mul(&beta_square, t_square.ptxt_mod());
                assert_eq!(product[0], &p * &p, "{context}: beta_sq t_sq");
                assert!(product[1..].iter().all(|c| *c == IBig::ZERO), "{context}: beta_sq t_sq");

                // `beta_sq post_multiplier = n / nb_slots` in the plaintext ring of `t`, at the
                // larger of the degrees.
                let nb_slots: usize = 32;
                let factor: IBig = IBig::from(n / nb_slots);
                let post: Vec<IBig> = ring_post_multiplier(&t, &t_square, n, nb_slots).unwrap();
                assert_eq!(
                    post.len(),
                    t_square.n().max(t.n()),
                    "{context}: degree of the post-multiplier"
                );
                assert!(
                    congruent_in_ring(&t, &beta_square, &post, &factor),
                    "{context}: post-multiplier in the ring"
                );
            }
        }
    }

    #[test]
    fn lifted_scales() {
        for t in moduli() {
            let context: String = format!("t={:?}", t.ptxt_mod());
            // `aux = 2`: the inverse of 2 modulo `p^2`, `(p^2 + 1) / 2`.
            let p: &UBig = t.characteristic();
            let q: UBig = p * p;
            let two: UBig = field_scale_lifted(&t, &UBig::from(2u8)).unwrap();
            assert_eq!(two, (&q + UBig::ONE) / UBig::from(2u8), "{context}");
            assert_eq!(&two * UBig::from(2u8) % &q, UBig::ONE, "{context}: the inverse of 2");
            for aux in [2u32, 3, 4, 5, 16, 1000].map(UBig::from).into_iter().filter(|aux| aux <= p) {
                let scale: UBig = field_scale_lifted(&t, &aux).unwrap();
                // `|aux scale - p^2| <= aux / 2`.
                let gap: IBig = IBig::from(&aux * &scale) - IBig::from(q.clone());
                assert!(
                    gap.unsigned_abs() <= &aux >> 1,
                    "{context}, aux={aux}: round(p^2 / aux) is {scale}"
                );
                assert_eq!(
                    field_lut_scale_lifted(&t, &aux).unwrap(),
                    LutScale::fraction(scale, p.clone()).unwrap(),
                    "{context}, aux={aux}"
                );
            }
        }
        // Refused as the plain scale.
        let t: GBFVPlaintextModulus = binomial_modulus();
        let p: UBig = t.characteristic().clone();
        let aux: &str = "bootstrapping constants: the auxiliary modulus must be in 2..=p";
        assert_eq!(field_scale_lifted(&t, &UBig::ONE).unwrap_err().to_string(), aux);
        assert_eq!(field_scale_lifted(&t, &(&p + UBig::ONE)).unwrap_err().to_string(), aux);
        assert!(field_scale_lifted(&t, &p).is_ok());
    }

    /// The lifted multiplier `mul` satisfies `beta_sq mul = round(p^2 / aux) (n / nb_slots)`
    /// modulo `(t_sq)`, for `t_sq = t^2` and for unit multiples in the subring of `t` and a
    /// larger one; its coefficients are centered modulo `p^2`. The inverse modulo `t` alone, before
    /// the Hensel step, does not satisfy it for the binomial `t`.
    #[test]
    fn lifted_multiplier_inverts_beta_square_modulo_t_square() {
        let (n, nb_slots): (usize, usize) = (512, 32);
        let factor: UBig = UBig::from(n / nb_slots);
        for t in moduli() {
            let p: &UBig = t.characteristic();
            let q: IBig = IBig::from(p * p);
            let mut generators: Vec<GBFVPlaintextModulus> = vec![t.square().unwrap()];
            for degree in [t.n().max(4), 4 * t.n().max(4)] {
                generators.push(square_times_unit(&t, degree));
            }
            for aux in [2u8, 3, 4] {
                let aux: UBig = UBig::from(aux);
                let want: IBig = IBig::from(field_scale_lifted(&t, &aux).unwrap() * &factor);
                for t_square in &generators {
                    let context: String = format!("t={:?}, t_sq of degree {}, aux={aux}", t.ptxt_mod(), t_square.n());
                    let multiplier: Vec<IBig> = field_multiplier_lifted(&t, t_square, n, nb_slots, &aux).unwrap();
                    assert_eq!(multiplier.len(), t.n().max(t_square.n()), "{context}: degree");
                    assert!(
                        multiplier
                            .iter()
                            .all(|c| IBig::from(2u8) * c >= -&q && IBig::from(2u8) * c < q),
                        "{context}: centered modulo p^2"
                    );
                    let beta_square: Vec<IBig> = beta_square(&t, t_square).unwrap();
                    let mut difference: Vec<IBig> = negacyclic_mul(&beta_square, &multiplier);
                    difference[0] -= &want;
                    assert!(t_square.ideal_contains(&difference), "{context}: modulo t_sq");
                }
            }
        }
        // Without the Hensel step: `beta^2 (beta^-2 mod t) - 1` is a multiple of `t`, not of `t^2`.
        let t: GBFVPlaintextModulus = binomial_modulus();
        let square: GBFVPlaintextModulus = t.square().unwrap();
        let beta_square: Vec<IBig> = beta_square(&t, &square).unwrap();
        let inverse: Vec<IBig> = poly_scaled(&inverse_mod_t(&t, &beta_square).unwrap(), &UBig::ONE, t.n());
        let mut difference: Vec<IBig> = negacyclic_mul(&beta_square, &inverse);
        difference[0] -= IBig::ONE;
        assert!(t.ideal_contains(&difference));
        assert!(!square.ideal_contains(&difference), "the Hensel step is needed");
    }

    #[test]
    fn lifted_multiplier_of_an_integer_modulus() {
        // BFV, `t = p` and `t_sq = p^2`: `beta_sq = 1`, so the multiplier is the factors alone,
        // reduced modulo `p^2`.
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
        let q: IBig = IBig::from(65_537u64 * 65_537);
        let scale: UBig = field_scale_lifted(&t, &UBig::from(4u8)).unwrap();
        assert_eq!(
            field_multiplier_lifted(&t, &t.square().unwrap(), 64, 8, &UBig::from(4u8)).unwrap(),
            vec![centered_rem(IBig::from(scale * UBig::from(8u8)), &q)]
        );
    }

    #[test]
    fn rejects_invalid_parameters() {
        let error = |result: Result<Vec<IBig>>| result.unwrap_err().to_string();
        // `3 - 2X - 2X^3` has characteristic 17 and norm `17^2`: not a prime of degree one.
        let product: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[3, -2, 0, -2]).unwrap();
        let prime: &str = "bootstrapping constants: the plaintext modulus must be a prime of degree one";
        assert_eq!(error(beta(&product)), prime);
        assert_eq!(
            error(ring_post_multiplier(&product, &product.square().unwrap(), 64, 8)),
            prime
        );
        assert_eq!(error(beta_square(&product, &product.square().unwrap())), prime);
        // `1649 = 17 * 97` is an integer of norm 1649 but not prime.
        assert_eq!(error(beta(&GBFVPlaintextModulus::new(&[1649]).unwrap())), prime);

        let t: GBFVPlaintextModulus = binomial_modulus();
        let shape: &str =
            "bootstrapping constants: the degree and the number of slots must be powers of two, the slots at most the degree";
        let square: GBFVPlaintextModulus = t.square().unwrap();
        assert_eq!(error(ring_post_multiplier(&t, &square, 48, 8)), shape);
        assert_eq!(error(ring_post_multiplier(&t, &square, 64, 128)), shape);
        assert_eq!(
            error(ring_post_multiplier(&t, &square, 8, 4)),
            "bootstrapping constants: the plaintext modulus must live in the ring of degree n"
        );
        // A generator of `(t^2)` in the ring of degree 64, above `n = 32`.
        assert_eq!(
            error(ring_post_multiplier(&t, &square_times_unit(&t, 64), 32, 4)),
            "bootstrapping constants: t_square must live in the ring of degree n"
        );
        // `t` itself has characteristic `p`, not `p^2`.
        assert_eq!(
            error(beta_square(&t, &t)),
            "bootstrapping constants: t_square must have characteristic p^2"
        );
        let aux: &str = "bootstrapping constants: the auxiliary modulus must be in 2..=p";
        assert_eq!(error(field_multiplier(&t, 512, 32, &UBig::ONE)), aux);
        assert_eq!(error(field_multiplier(&t, 512, 32, &UBig::from(65_538u32))), aux);

        // The lifted multiplier refuses as the plain one and as the post-multiplier.
        let lifted = |t_square: &GBFVPlaintextModulus, n: usize, nb_slots: usize, aux: u32| {
            error(field_multiplier_lifted(&t, t_square, n, nb_slots, &UBig::from(aux)))
        };
        assert_eq!(lifted(&square, 512, 32, 1), aux);
        assert_eq!(lifted(&square, 48, 8, 4), shape);
        assert_eq!(
            lifted(&square_times_unit(&t, 64), 32, 4, 4),
            "bootstrapping constants: t_square must live in the ring of degree n"
        );
        assert_eq!(
            lifted(&t, 512, 32, 4),
            "bootstrapping constants: t_square must have characteristic p^2"
        );
        assert_eq!(
            error(field_multiplier_lifted(
                &product,
                &product.square().unwrap(),
                64,
                8,
                &UBig::from(4u8)
            )),
            prime
        );
    }
}
