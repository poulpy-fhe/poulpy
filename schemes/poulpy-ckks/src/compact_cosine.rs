//! The base polynomial of [`EvalModType::CompactCos`](crate::layouts::EvalModType::CompactCos): a fixed even fit of
//! degree 32 over the wraps `|I| ≤ 16` of a 13-bit message ratio, followed by three angle doublings.
//!
//! With `z = x² − c₀`, `t = z²` and `q = t²`, four monic quartics `F_j = q + a_j·t + b_j·z + c_j` share the three
//! powers and the base is `(F₀·F₁ + k₀)·(F₂·F₃ + k₁) + r`: six ciphertext products at depth five, where the folded
//! baby-step giant-step evaluation of the Han–Ki fit of degree 30 takes nine. The transform feeding EvalMod scales its
//! input by [`GAIN`] on top of `1/16`, which makes the base monic. The doublings return `sin(2π·x)/(2π)`, as those of the
//! other cosines.

use anyhow::Result;
use poulpy_core::layouts::{Factor, FactorStep, FactorUpdate, FactoredPolynomial};

use crate::numerics::CKKSFloat;

/// Gain of the transform feeding EvalMod on top of `1/16`.
pub(crate) const GAIN: f64 = 0.940893757297062;
/// Scale of the constants.
pub(crate) const COEFF_LOG_DELTA: usize = 44;
/// Integer bits of the constants, the sign included.
pub(crate) const COEFF_LOG_BUDGET: usize = 8;
/// Ciphertext products of the program.
pub(crate) const PRODUCTS: usize = 6;

/// `−c₀`, then `(a_j, b_j, c_j)` of `F₀` and `F₁`, `k₀`, those of `F₂` and `F₃`, `k₁` and `r`.
const TABLE: [f64; 16] = [
    -0.7420413414758605,
    2.8394393168438348,
    -24.189614060669076,
    32.02257582265036,
    1.168548930102482,
    2.1798771954930074,
    2.169964771049068,
    -75.49852072641939,
    4.2987992927409815,
    -1.482380947619276,
    -0.22889367301349536,
    1.503413936373349,
    2.0306692978326173,
    0.5172138739180612,
    0.0015362252145217018,
    -0.31483289023955113,
];

/// The constants at their scale, so that the host polynomial is the one the plaintexts encode.
pub(crate) fn constants() -> [f64; 16] {
    let unit = (1u64 << COEFF_LOG_DELTA) as f64;
    TABLE.map(|c| (c * unit).round() / unit)
}

/// Builds the program on its one input `x`, reading [`constants`] as its one table.
pub(crate) fn program() -> Result<FactoredPolynomial> {
    use Factor::{Product, Square, WeightedSum};
    use FactorUpdate::{Add, AddPlaintext};
    // Values 1, 2 and 3 are z, t and q; the quartic at `i` reads a, b and c at i, i + 1 and i + 2.
    let quartic = |i: usize| {
        FactorStep::new(
            WeightedSum {
                table: 0,
                values: vec![1, 2],
                coefficients: vec![i + 1, i],
                constant: Some(i + 2),
            },
            [Add(3)],
        )
    };
    FactoredPolynomial::new(
        1,
        vec![TABLE.len()],
        vec![
            FactorStep::new(Square(0), [AddPlaintext((0, 0))]),
            FactorStep::new(Square(1), []),
            FactorStep::new(Square(2), []),
            quartic(1),
            quartic(4),
            FactorStep::new(Product(4, 5), [AddPlaintext((0, 7))]),
            quartic(8),
            quartic(11),
            FactorStep::new(Product(7, 8), [AddPlaintext((0, 14))]),
            FactorStep::new(Product(6, 9), [AddPlaintext((0, 15))]),
        ],
    )
}

/// [`cost`] of [`program`] in closed form, for the queries of a plan. A quartic spends the more of `a_j·t` and `q = t²`,
/// and two products follow it.
pub(crate) fn program_cost(log_delta: usize, coeff_log_delta: usize) -> (usize, usize) {
    (4 * log_delta + log_delta.max(coeff_log_delta), 5)
}

/// The program of one input on a scalar, its constants read from `table`.
pub(crate) fn evaluate<F: CKKSFloat>(program: &FactoredPolynomial, table: &[F], x: F) -> F {
    let mut values = vec![x];
    for step in program.steps() {
        let mut value = match &step.factor {
            Factor::Value(a) | Factor::PrepareRight(a) => values[*a],
            Factor::Zero(_) => F::zero(),
            Factor::Square(a) => values[*a] * values[*a],
            Factor::Product(a, b) | Factor::PreparedProduct(a, b) => values[*a] * values[*b],
            Factor::WeightedSum {
                values: terms,
                coefficients,
                constant,
                ..
            } => {
                let sum = terms
                    .iter()
                    .zip(coefficients)
                    .fold(F::zero(), |sum, (&v, &c)| sum + values[v] * table[c]);
                constant.map_or(sum, |c| sum + table[c])
            }
        };
        for update in &step.updates {
            value = match *update {
                FactorUpdate::Add(a) => value + values[a],
                FactorUpdate::Sub(a) => value - values[a],
                FactorUpdate::AddPlaintext((_, c)) => value + table[c],
                FactorUpdate::MulAddPlaintext(a, (_, c)) => value + values[a] * table[c],
                FactorUpdate::MulPow2(bits) => value * (F::one() + F::one()).ckks_powi(bits as i32),
            };
        }
        values.push(value);
    }
    *values.last().expect("the program has a step")
}

/// Bits the output of a program of one input spends and its depth, each ciphertext product rescaled by `log_delta` and
/// each product by a constant by `coeff_log_delta`.
pub(crate) fn cost(program: &FactoredPolynomial, log_delta: usize, coeff_log_delta: usize) -> (usize, usize) {
    let mut values = vec![(0usize, 0usize)];
    let join = |a: (usize, usize), b: (usize, usize)| (a.0.max(b.0), a.1.max(b.1));
    for step in program.steps() {
        let mut value = match &step.factor {
            Factor::Value(a) | Factor::Zero(a) | Factor::PrepareRight(a) => values[*a],
            Factor::Square(a) => (values[*a].0 + log_delta, values[*a].1 + 1),
            Factor::Product(a, b) | Factor::PreparedProduct(a, b) => {
                let (spent, depth) = join(values[*a], values[*b]);
                (spent + log_delta, depth + 1)
            }
            Factor::WeightedSum { values: terms, .. } => {
                let (spent, depth) = terms.iter().map(|&v| values[v]).fold((0, 0), join);
                (spent + coeff_log_delta, depth + 1)
            }
        };
        for update in &step.updates {
            value = match *update {
                FactorUpdate::Add(a) | FactorUpdate::Sub(a) => join(value, values[a]),
                FactorUpdate::MulAddPlaintext(a, _) => join(value, (values[a].0 + coeff_log_delta, values[a].1 + 1)),
                FactorUpdate::AddPlaintext(_) | FactorUpdate::MulPow2(_) => value,
            };
        }
        values.push(value);
    }
    *values.last().expect("the program has a step")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CoeffsMeta, SlotLayout, layouts::EvalModPlan, shaping::ShapingUnit};

    /// The base and its three doublings return the sine of the message on every wrap, within `2^-23` up to magnitude 1
    /// and in proportion up to 4, where the message itself is over ten times further from its sine.
    #[test]
    fn evaluates_the_sine_on_every_wrap() -> Result<()> {
        let (program, table) = (program()?, constants());
        let ratio = 8192.0;
        let s = std::f64::consts::TAU.recip().powf(0.125);
        let unit = (1u64 << COEFF_LOG_DELTA) as f64;
        let mut worst = 0.0f64;
        for wrap in -16..=16 {
            for i in -256..=256 {
                let m = f64::from(i) / 64.0;
                let x = GAIN * (f64::from(wrap) + m / ratio) / 16.0 - GAIN / 64.0;
                let mut y = evaluate(&program, &table, x);
                for j in 0..3 {
                    y = 2.0 * y * y - (s.powi(2 << j) * unit).round() / unit;
                }
                let sine = (std::f64::consts::TAU * m / ratio).sin() / std::f64::consts::TAU;
                worst = worst.max((y - sine).abs() * ratio / m.abs().max(1.0));
            }
        }
        assert!(worst < 2f64.powi(-23), "worst error {worst:e}");
        Ok(())
    }

    #[test]
    fn six_products_at_depth_five() -> Result<()> {
        let program = program()?;
        let products = program
            .steps()
            .iter()
            .filter(|s| matches!(s.factor, Factor::Square(_) | Factor::Product(..)))
            .count();
        assert_eq!(products, PRODUCTS);
        // The products by constants are the longer path below the scale of the constants.
        for (log_delta, spent) in [(10, 84), (COEFF_LOG_DELTA, 220), (58, 290)] {
            assert_eq!(cost(&program, log_delta, COEFF_LOG_DELTA), (spent, 5));
            assert_eq!(program_cost(log_delta, COEFF_LOG_DELTA), (spent, 5));
        }
        Ok(())
    }

    /// A plan takes the parameters of the fit and any evaluation scale, and is refused with any other parameter.
    #[test]
    fn a_plan_takes_the_parameters_of_the_fit() {
        let preset = crate::presets::bootstrapping::n16_d35_k685_p19_s2c_ffr_ci_subring().unwrap();
        let fit = *preset.plan().eval_mod();
        EvalModPlan {
            f_mod_log_delta: 50,
            ..fit
        }
        .validate()
        .unwrap();
        let replicated = SlotLayout::Replicated(ShapingUnit::U16_40.layout(3).unwrap());
        let coeffs = |log_delta, log_budget| CoeffsMeta::from_delta_budget(log_delta, log_budget);
        let (scale, budget) = (COEFF_LOG_DELTA, COEFF_LOG_BUDGET);
        for (case, plan) in [
            (
                "interval",
                EvalModPlan {
                    f_mod_interval: 8,
                    ..fit
                },
            ),
            ("degree", EvalModPlan { f_mod_degree: 30, ..fit }),
            (
                "range extension",
                EvalModPlan {
                    f_mod_log_interval_reduction: 2,
                    ..fit
                },
            ),
            (
                "message ratio",
                EvalModPlan {
                    log_msg_ratio: 12,
                    ..fit
                },
            ),
            (
                "inverse",
                EvalModPlan {
                    f_mod_inv_degree: Some(3),
                    ..fit
                },
            ),
            (
                "scaling",
                EvalModPlan {
                    scaling: Some(1.0),
                    ..fit
                },
            ),
            (
                "coefficient scale",
                EvalModPlan {
                    coeffs_meta: coeffs(scale - 1, budget),
                    ..fit
                },
            ),
            (
                "coefficient budget",
                EvalModPlan {
                    coeffs_meta: coeffs(scale, budget - 1),
                    ..fit
                },
            ),
            ("slot layout", fit.with_slot_layout(replicated)),
        ] {
            let err = plan.validate().unwrap_err().to_string();
            assert!(err.starts_with("CompactCos takes K = 16"), "{case}: {err}");
        }
    }

    #[test]
    fn constants_fit_their_budget() {
        let bound = (1u64 << (COEFF_LOG_BUDGET - 1)) as f64;
        assert!(constants().iter().all(|c| c.abs() < bound));
    }
}
