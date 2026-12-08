//! The average-case noise model of the products, the modulus switch and polynomial evaluation,
//! and the check of a measured noise budget against it.
//!
//! A ciphertext of rank `r` under the secret `s` has the phase lift `u = c_0 + sum_j c_j s_j`, its
//! columns `c_j` read as real numbers, and holds `u = m / t + e + I`, `e` its noise and `I` an
//! integer polynomial. The model writes `e` as a sum `sum_k P_k M_k` of known polynomials `P_k`
//! times monomials `M_k` in independent random polynomials of uncorrelated centered coefficients:
//! the errors drawn once (fresh noise, the rounding and relinearization of each product) and the
//! columns of each ciphertext, a column `c_j`, `j >= 1`, carrying its `s_j`. Terms of one
//! monomial add as polynomials, terms of distinct monomials as variances, so a coefficient of
//! `t e`, which the noise budget measures, has the variance `sum_k |t P_k|_2^2 Var(M_k)`.
//! Products are taken in `Z[X] / (X^n + 1)`, whose product weight is core's
//! `Standard::product_moments(n).weight`, `w = n`.
//!
//! The variances follow core's noise model (`poulpy_core::reference::noise`), whose functions
//! are private to core: a ring product of independent factors of uncorrelated coefficients has
//! coefficients of variance `w Var(x) Var(y)`, independent contributions add, a value rounded
//! at `k` bits from a wider one carries a uniform error of variance `2^-2k / 12` per column,
//! folded by `1 + r w E[s^2]` against the secret, and the key error of a relinearization is
//! core's `var_noise_relinearize_d2`. Beyond core, a monomial repeating a factor `m` times weighs
//! its `m!` orderings, `|x^m|_2^2 = m! (|x|_2^2)^m`: a power's noise carries the lifts of the
//! powers below it and the secret through them, and a product by one of those powers meets them
//! again. Treating these as independent, as products of variances, puts the noise of the digit
//! removal polynomials 2 to 3 bits low. A power `s^j` of the secret weighs its mean norm
//! `j! (w E[s^2])^j`, or, for a model given the secret the test drew
//! ([`NoiseModel::with_secret`]), the very polynomial `s^j`: the norms of `s^4` and `s^5` of one
//! ternary secret of weight 128 at `n = 512` stray from their means by 0.25 and 0.39 bit of
//! standard deviation, which polynomial evaluation would feel. The products and the modulus
//! switch carry `s` alone, of norm `h` for a secret of fixed weight, and keep the mean.
//! A product reads each operand canonical, as core's operand preparations normalize one whose
//! canonical flag is clear. A product also carries the carry core's one-pass tensor drops
//! ([`NoiseModel::dropped_carry`]).
//!
//! The measured noise budget is `-log2(2 |t e|_inf)`, a maximum over the `n` coefficients. The
//! model puts that maximum at [`tail_factor`] standard deviations, the level the union bound of
//! `docs/guides/base2k-failure-probability.md` gives at `lambda = 0`: one coefficient of the `n`
//! exceeds it on average. A test then asserts the measured budget within [`NOISE_SLACK_BITS`] of
//! the model's: twice that level, which `n erfc(sqrt(2) x)` puts near `2^-22` for a Gaussian
//! noise at `n = 512`.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    sync::atomic::{AtomicUsize, Ordering},
};

use poulpy_core::{
    SecretDistribution, cnv_offset_to_limb_offset,
    layouts::{GGLWEInfos, GLWEInfos, LWEInfos, TorusPrecision},
    normalize_input_limb_bound_with_offset, prod_dft_size,
};
use poulpy_hal::layouts::{Ring, Standard};

use dashu_int::IBig;

use crate::{
    layouts::{GBFVPlaintextModulus, GBFVPlaintextModulusPrepared},
    test_suite::helpers::Host,
};

/// Bits of noise budget a measurement may fall below its model: the one bit of
/// `docs/review/core.md` **Noise against the model**.
pub(crate) const NOISE_SLACK_BITS: f64 = 1.0;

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

/// `a b` in `R[X] / (X^n + 1)`, `n` the common length, skipping the zero coefficients of `a`.
fn negacyclic(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n: usize = a.len();
    let mut res: Vec<f64> = vec![0.0; n];
    for (i, &x) in a.iter().enumerate().filter(|(_, x)| **x != 0.0) {
        for (j, &y) in b.iter().enumerate() {
            if i + j < n {
                res[i + j] += x * y;
            } else {
                res[i + j - n] -= x * y;
            }
        }
    }
    res
}

/// `|a|_2^2`.
fn norm_2_squared(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum()
}

/// The source of the next independent factor of the model: a fresh error or the columns of a new
/// ciphertext.
fn next_source() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// An independent random polynomial of uncorrelated centered coefficients the noise is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Factor {
    /// An error drawn once: the noise of a fresh encryption, or the rounding and relinearization
    /// error of a product.
    Error(usize),
    /// The column `j` of the ciphertext of the source, read canonical: `c_0`, or for `j >= 1`
    /// the `c_j` that meets the secret `s_j` in the phase, uniform on `[-1/2, 1/2)`.
    Column(usize, usize),
}

/// A term `P M` of a noise: a known polynomial `P` times the monomial `M` of its factors, each
/// with its multiplicity.
#[derive(Clone, Debug)]
struct Term {
    poly: Vec<f64>,
    factors: BTreeMap<Factor, u32>,
}

/// The noise of a ciphertext as the model tracks it: `e = sum_k P_k M_k`, the variances of the
/// errors of its monomials, and the source `id` of its columns, which a product reads as they
/// are if `canonical`, else normalized, new columns.
#[derive(Clone, Debug)]
pub(crate) struct ModelNoise {
    terms: Vec<Term>,
    errors: BTreeMap<Factor, f64>,
    canonical: bool,
    id: usize,
}

impl ModelNoise {
    /// `m` times this value, unnormalized: its noise times `m`.
    pub(crate) fn times(&self, m: u32) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|term| Term {
                    poly: term.poly.iter().map(|x| x * f64::from(m)).collect(),
                    factors: term.factors.clone(),
                })
                .collect(),
            errors: self.errors.clone(),
            canonical: false,
            id: self.id,
        }
    }
}

/// The terms of `terms` with equal monomials added: one polynomial per monomial.
fn merged(terms: impl IntoIterator<Item = Term>) -> Vec<Term> {
    let mut by_monomial: BTreeMap<BTreeMap<Factor, u32>, Vec<f64>> = BTreeMap::new();
    for term in terms {
        match by_monomial.get_mut(&term.factors) {
            Some(poly) => poly.iter_mut().zip(&term.poly).for_each(|(x, y)| *x += y),
            None => {
                by_monomial.insert(term.factors, term.poly);
            }
        }
    }
    by_monomial
        .into_iter()
        .map(|(factors, poly)| Term { poly, factors })
        .collect()
}

/// The average-case noise model of the ciphertexts of one layout under one plaintext modulus
/// `t` and one secret.
pub(crate) struct NoiseModel {
    n: usize,
    rank: usize,
    /// The product weight of the ring, core's `Standard::product_moments(n).weight`.
    weight: f64,
    /// `E[s_i^2]` of a coefficient of the secret.
    var_xs: f64,
    /// `t` at the degree `n`.
    t: Vec<f64>,
    /// `max_j |t_j|`, which caps the budget of a noiseless phase.
    t_max: f64,
    /// The secrets `s_i` the test drew, with their powers `s_i^j` computed so far, or `None` to
    /// weigh a power by its mean norm.
    secret: Option<RefCell<Vec<Vec<Vec<IBig>>>>>,
}

impl NoiseModel {
    /// The model of the ciphertexts of the degree and rank of `infos` under the prepared plaintext
    /// modulus `ptxt_mod` and a secret of the distribution `secret`.
    pub(crate) fn new<BE: poulpy_hal::layouts::Backend, A: GLWEInfos>(
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        infos: &A,
        secret: SecretDistribution,
    ) -> Self {
        let n: usize = infos.n().as_usize();
        let t: &GBFVPlaintextModulus = ptxt_mod.ptxt_mod().expect("a prepared plaintext modulus records t");
        let coeffs: Vec<f64> = t.ptxt_mod().iter().map(|c| c.to_f64().value()).collect();
        assert!(coeffs.len() <= n, "t lives in the ring of the ciphertexts");
        let mut embedded: Vec<f64> = vec![0.0; n];
        let gap: usize = n / coeffs.len();
        for (i, c) in coeffs.iter().enumerate() {
            embedded[i * gap] = *c;
        }
        Self {
            n,
            rank: infos.rank().as_usize(),
            weight: Standard::product_moments(n).weight,
            var_xs: secret
                .coefficient_second_moment(n)
                .expect("the test secrets have a known law"),
            t_max: coeffs.iter().fold(0.0, |m, c| f64::max(m, c.abs())),
            t: embedded,
            secret: None,
        }
    }

    /// This model for the secrets `secret`, `secret[i]` the coefficients of `s_i` as the test drew
    /// them: a monomial meets the very powers `prod_i s_i^j_i`, not their mean norm.
    pub(crate) fn with_secret(self, secret: &[Vec<i64>]) -> Self {
        assert_eq!(secret.len(), self.rank, "one polynomial per secret");
        let one: Vec<IBig> = (0..self.n).map(|i| IBig::from(u8::from(i == 0))).collect();
        Self {
            secret: Some(RefCell::new(
                secret
                    .iter()
                    .map(|s| vec![one.clone(), s.iter().map(|&x| IBig::from(x)).collect()])
                    .collect(),
            )),
            ..self
        }
    }

    /// `s_i^j` of the drawn secret `s_i`, computed once.
    fn secret_power(&self, secret: &RefCell<Vec<Vec<Vec<IBig>>>>, i: usize, j: usize) -> Vec<f64> {
        let mut powers = secret.borrow_mut();
        while powers[i].len() <= j {
            let next: Vec<IBig> = Host::negacyclic_product(powers[i].last().expect("s^0 is present"), &powers[i][1]);
            powers[i].push(next);
        }
        powers[i][j].iter().map(|x| x.to_f64().value()).collect()
    }

    /// `1 + r w E[s^2]`, what a column error weighs in the phase against `1` and the secret.
    fn fold(&self) -> f64 {
        1.0 + self.rank as f64 * self.weight * self.var_xs
    }

    /// The unit polynomial, `1`.
    fn one(&self) -> Vec<f64> {
        let mut one: Vec<f64> = vec![0.0; self.n];
        one[0] = 1.0;
        one
    }

    /// The mean `|s^j|_2^2` of a secret polynomial: `j! (w E[s^2])^j`, the `j!` orderings of `j`
    /// distinct coefficients giving one product.
    fn secret_power_norm(&self, j: u32) -> f64 {
        (1..=j).map(f64::from).product::<f64>() * (self.weight * self.var_xs).powi(j as i32)
    }

    /// The variance of a coefficient of the random part `W` of the monomial `W prod_i s_i^j_i` of
    /// `term` under the error variances `errors`, and the powers `j_i`, the multiplicities of the
    /// columns meeting each `s_i`: `W` is a product of independent polynomials of uncorrelated
    /// coefficients, a factor of multiplicity `m` and second moment `v`, `1/12` for a column,
    /// weighing `m! (w v)^m`, over `w`.
    fn monomial_variance(&self, term: &Term, errors: &BTreeMap<Factor, f64>) -> (f64, Vec<u32>) {
        let mut powers: Vec<u32> = vec![0; self.rank + 1];
        let mut variance: f64 = 1.0 / self.weight;
        for (factor, &m) in &term.factors {
            let moment: f64 = match factor {
                Factor::Column(_, j) => {
                    powers[*j] += m;
                    1.0 / 12.0
                }
                Factor::Error(_) => errors[factor],
            };
            variance *= (1..=m).map(f64::from).product::<f64>() * (self.weight * moment).powi(m as i32);
        }
        (variance, powers)
    }

    /// The variance of a coefficient of `t e`, `e` the noise `noise`, or of `e` without `scale`: of
    /// each term `P W prod_i s_i^j_i`, `|t P prod_i s_i^j_i|_2^2 Var(W)` for the drawn secret, or
    /// `|t P|_2^2 prod_i |s^j_i|_2^2 Var(W)` with the mean norms.
    fn variance(&self, noise: &ModelNoise, scale: bool) -> f64 {
        noise
            .terms
            .iter()
            .map(|term| {
                let (variance, powers): (f64, Vec<u32>) = self.monomial_variance(term, &noise.errors);
                let mut poly: Vec<f64> = match scale {
                    true => negacyclic(&self.t, &term.poly),
                    false => term.poly.clone(),
                };
                match &self.secret {
                    Some(secret) => {
                        for (i, &j) in powers[1..].iter().enumerate().filter(|(_, j)| **j > 0) {
                            poly = negacyclic(&self.secret_power(secret, i, j as usize), &poly);
                        }
                        norm_2_squared(&poly) * variance
                    }
                    None => {
                        norm_2_squared(&poly) * variance * powers[1..].iter().map(|&j| self.secret_power_norm(j)).product::<f64>()
                    }
                }
            })
            .sum()
    }

    /// A canonical value of the single new error of variance `variance` times `poly` for noise.
    fn error(&self, poly: Vec<f64>, variance: f64) -> ModelNoise {
        let error: Factor = Factor::Error(next_source());
        ModelNoise {
            terms: vec![Term {
                poly,
                factors: BTreeMap::from([(error, 1)]),
            }],
            errors: BTreeMap::from([(error, variance)]),
            canonical: true,
            id: next_source(),
        }
    }

    /// The noise of `ct`, freshly encrypted: the phase variance of its recorded estimate, core's
    /// `ComponentNoise::phase_noise`, and the rounding of its message `round_k(m tau)` at its
    /// precision `k`, `2^-2k / 12`.
    pub(crate) fn fresh<A: GLWEInfos>(&self, ct: &A) -> ModelNoise {
        let noise = ct.noise().expect("a fresh ciphertext records its noise estimate");
        let variance: f64 =
            noise.phase_noise(self.n).variance_at(TorusPrecision(0)) + (-2.0 * ct.k().as_usize() as f64).exp2() / 12.0;
        self.error(self.one(), variance)
    }

    /// The variance a product of operands `operands_k` bits wide, the first scaled by `t` at
    /// `t_k` bits more, adds through `tsk` beside the rounding of its result: the relinearization
    /// of its `d2` as core's `var_noise_relinearize_d2` models it, and [`Self::dropped_carry`].
    ///
    /// The relinearization is the key error of `d` digits of `B = k_digit` bits, each meeting a key
    /// row through a ring product, `rank_in n d 2^2B / 12 (Var(e_body) + E[s^2] Var(e_mask))`
    /// weighed by `w / n`, and the residue below the key's cover, `2^-2dB / 12` against `s^2`
    /// (`2 w E[s^2]^2`), both lifted by `2^lo`, `lo = t_k mod base2k`, as the one-pass product
    /// relinearizes `d2`, `operands_k + t_k` bits, one limb past the tensor when `lo > 0`. Far
    /// below the other terms for the keys of the tests.
    pub(crate) fn product_errors<K: GGLWEInfos>(&self, tsk: &K, t_k: usize, operands_k: usize) -> f64 {
        let noise = tsk.noise().expect("the test tensor keys record their noise estimate");
        let base2k: usize = tsk.base2k().as_usize();
        let lo: usize = t_k % base2k;
        let d2_k: usize = ((operands_k + t_k).div_ceil(base2k) + usize::from(lo != 0)) * base2k;
        let digit: usize = tsk.k_digit().as_usize();
        let digits: usize = d2_k.div_ceil(digit).min(tsk.dnum().as_usize());
        let n: f64 = self.n as f64;
        let body: f64 = noise.body().variance_at(TorusPrecision(0));
        let masks: f64 = noise.masks().iter().map(|m| m.variance_at(TorusPrecision(0))).sum();
        let key: f64 = tsk.rank_in().as_usize() as f64 * n * digits as f64 * ((2 * digit) as f64).exp2() / 12.0
            * (body + self.var_xs * masks);
        let cover: usize = digits * digit;
        let residue: f64 = if cover >= d2_k {
            0.0
        } else {
            (-2.0 * cover as f64).exp2() / 12.0
        };
        let relinearization: f64 = ((2 * lo) as f64).exp2()
            * (self.weight / n * key + self.weight * (2.0 * self.weight * self.var_xs * self.var_xs) * residue);
        relinearization + self.dropped_carry(base2k, t_k, operands_k)
    }

    /// The variance of the carry core's one-pass product loses, for operands `operands_k` bits
    /// wide, the first scaled by `t` at `t_k` bits more, `t_k` whole limbs of `B = base2k` bits.
    ///
    /// The convolution of the `a = ceil((operands_k + t_k) / B)` limbs of the scaled operand and
    /// the `b = ceil(operands_k / B)` of the other, at the offset `t_k`, skips `hi = t_k / B - 1`
    /// limbs and keeps a window of `D` limbs, core's `normalize_input_limb_bound_with_offset` of
    /// the tensor, no guard limb past it. The tensor rounds the window, not the whole product: the
    /// limb `hi + D` and those below it are dropped, their carry lost. That limb sums, in each
    /// column, the `P` ring products `x_u y_v`, `u + v = hi + D`, of digits uniform over `B` bits,
    /// `w 2^4B / 144` each, at the weight `2^-(D + 1) B`; the limbs below it add a fraction of
    /// that, left out. The three columns of the rank-1 tensor meet `1`, the secret twice and its square,
    /// `1 + 2 h + 2 h^2`, `h = w E[s^2]`. So `P w 2^(2B - 2DB) / 144 (1 + 2 h + 2 h^2)`, zero when
    /// the window holds the whole product.
    ///
    /// It is core's error, not the scheme's: the tensor contract rounds at the tensor's precision,
    /// which a guard limb in the window would keep, and this term goes once core's window carries
    /// one. Against the measured noise of the products at `base2k = 17` and `13`, operands of 168
    /// to 170 bits and `t = X^32 - 2`, `2 + 2 X^256` and `-7`, it brings the model within 0.02 bit
    /// in all 18 cases.
    fn dropped_carry(&self, base2k: usize, t_k: usize, operands_k: usize) -> f64 {
        assert_eq!(t_k % base2k, 0, "a prepared plaintext modulus rounds t_k to whole limbs");
        let (hi, lo) = cnv_offset_to_limb_offset(t_k, base2k);
        let a: usize = (operands_k + t_k).div_ceil(base2k);
        let b: usize = operands_k.div_ceil(base2k);
        let full: usize = prod_dft_size(a, b, hi);
        let window: usize = normalize_input_limb_bound_with_offset(full, a, base2k, base2k, lo);
        if window >= full {
            return 0.0;
        }
        let dropped: usize = hi + window;
        let pairs: usize = (0..a).filter(|u| dropped >= *u && dropped - u < b).count();
        let h: f64 = self.weight * self.var_xs;
        pairs as f64 * self.weight * ((2 * base2k) as f64 - (2 * window * base2k) as f64).exp2() / 144.0
            * (1.0 + 2.0 * h + 2.0 * h * h)
    }

    /// The column factors of the lift of the ciphertext of source `id`, `sum_j c_j s_j`.
    fn lift(&self, id: usize) -> Vec<Factor> {
        (0..=self.rank).map(|j| Factor::Column(id, j)).collect()
    }

    /// The terms of `u e`, `u` the lift of the column factors `lift` and `e` the terms `terms`.
    fn times_lift(lift: &[Factor], terms: &[Term]) -> Vec<Term> {
        lift.iter()
            .flat_map(|factor| {
                terms.iter().map(|term| {
                    let mut factors: BTreeMap<Factor, u32> = term.factors.clone();
                    *factors.entry(*factor).or_insert(0) += 1;
                    Term {
                        poly: term.poly.clone(),
                        factors,
                    }
                })
            })
            .collect()
    }

    /// The source of the columns a product reads of `a`: its own if canonical, else those of its
    /// normalization, new.
    fn read(a: &ModelNoise) -> usize {
        match a.canonical {
            true => a.id,
            false => next_source(),
        }
    }

    /// The noise of the product of `a` and `b`, the square of `a` for `b = None`, rounded at
    /// `res_k` bits, `errors` the variance of [`Self::product_errors`].
    ///
    /// With `u` the phase lift of a factor, the product is `t u_a u_b` modulo 1, `t` times the
    /// tensor of the lifts, which leaves the noise `t z + d`, `z = u_a e_b + u_b e_a - e_a e_b` and
    /// `d` the rounding and the errors of the product, a new error. Each lift is `sum_j c_j s_j`
    /// (`s_0 = 1`) over the canonical columns the product reads: a square reads one lift twice.
    /// `e_a e_b`, far below the rest, is a new error.
    pub(crate) fn product(&self, a: &ModelNoise, b: Option<&ModelNoise>, res_k: usize, errors: f64) -> ModelNoise {
        let lift_a: Vec<Factor> = self.lift(Self::read(a));
        let mut moments: BTreeMap<Factor, f64> = a.errors.clone();
        let (z, cross): (Vec<Term>, f64) = match b {
            Some(b) => {
                moments.extend(b.errors.iter().map(|(f, v)| (*f, *v)));
                let mut z: Vec<Term> = Self::times_lift(&lift_a, &b.terms);
                z.extend(Self::times_lift(&self.lift(Self::read(b)), &a.terms));
                (z, self.weight * self.variance(a, false) * self.variance(b, false))
            }
            None => {
                let mut z: Vec<Term> = Self::times_lift(&lift_a, &a.terms);
                z.extend(Self::times_lift(&lift_a, &a.terms));
                (z, 2.0 * self.weight * self.variance(a, false).powi(2))
            }
        };
        let cross: ModelNoise = self.error(self.t.clone(), cross);
        let rounding: ModelNoise = self.error(self.one(), self.fold() * (-2.0 * res_k as f64).exp2() / 12.0 + errors);
        moments.extend(cross.errors.iter().chain(&rounding.errors).map(|(f, v)| (*f, *v)));
        let scaled = z.into_iter().map(|term| Term {
            poly: negacyclic(&self.t, &term.poly),
            factors: term.factors,
        });
        ModelNoise {
            terms: merged(scaled.chain(cross.terms).chain(rounding.terms)),
            errors: moments,
            canonical: true,
            id: next_source(),
        }
    }

    /// The noise of the sum `sum_i r_i a_i` of products by integer polynomials `r_i`, at the
    /// degree `n`, written canonical: exact, so `sum_i r_i e_i`. Its columns are new unless it is
    /// one value times `1`, its copy.
    pub(crate) fn weighted_sum(&self, parts: &[(&ModelNoise, &[f64])]) -> ModelNoise {
        if let [(a, r)] = parts
            && r[0] == 1.0
            && r[1..].iter().all(|&x| x == 0.0)
        {
            return (*a).clone();
        }
        ModelNoise {
            terms: merged(parts.iter().flat_map(|(a, r)| {
                a.terms.iter().map(move |term| Term {
                    poly: negacyclic(r, &term.poly),
                    factors: term.factors.clone(),
                })
            })),
            errors: parts
                .iter()
                .flat_map(|(a, _)| a.errors.iter().map(|(f, v)| (*f, *v)))
                .collect(),
            canonical: true,
            id: next_source(),
        }
    }

    /// The noise of the unnormalized sum of the values of `parts`.
    pub(crate) fn sum(&self, parts: &[&ModelNoise]) -> ModelNoise {
        ModelNoise {
            terms: merged(parts.iter().flat_map(|a| a.terms.iter().cloned())),
            errors: parts.iter().flat_map(|a| a.errors.iter().map(|(f, v)| (*f, *v))).collect(),
            canonical: false,
            id: next_source(),
        }
    }

    /// The noise of `a`, of precision `k_in`, switched to `k_out` bits: unchanged at or above
    /// `k_in`, plus the rounding of every column at `k_out` below it, a new error.
    pub(crate) fn switch(&self, a: &ModelNoise, k_in: usize, k_out: usize) -> ModelNoise {
        if k_out >= k_in {
            return a.clone();
        }
        let rounding: ModelNoise = self.error(self.one(), self.fold() * (-2.0 * k_out as f64).exp2() / 12.0);
        ModelNoise {
            canonical: true,
            ..self.sum(&[a, &rounding])
        }
    }

    /// The noise budget the model gives a ciphertext of noise `noise` at the precision `k`:
    /// `-log2(2 x sigma)`, `sigma` the deviation of a coefficient of `t e` and `x` the
    /// [`tail_factor`] of the `n` coefficients, or the budget `k - log2(max_j |t_j|)` of a
    /// noiseless phase if lower, as [`GBFVPlaintextModulus::noise_budget`] caps it.
    pub(crate) fn budget(&self, noise: &ModelNoise, k: usize) -> f64 {
        let sigma: f64 = self.variance(noise, true).sqrt();
        (-(2.0 * tail_factor(self.n) * sigma).log2()).min(k as f64 - self.t_max.log2())
    }
}

/// The distribution of the secret `ct` is encrypted under, from its recorded noise estimate.
pub(crate) fn fresh_secret<A: LWEInfos>(ct: &A) -> SecretDistribution {
    ct.noise()
        .expect("a fresh ciphertext records its noise estimate")
        .secret_distribution()
}

/// Asserts the measured noise budget `budget` of a ciphertext at the precision `k` at least the
/// [`NoiseModel::budget`] of its modeled noise `noise` less [`NOISE_SLACK_BITS`], and returns the
/// margin, the measured budget less the model's.
pub(crate) fn assert_within_model(model: &NoiseModel, noise: &ModelNoise, k: usize, budget: f64, context: &str) -> f64 {
    let want: f64 = model.budget(noise, k);
    assert!(
        budget >= want - NOISE_SLACK_BITS,
        "{context}: a noise budget of {budget} bits, more than {NOISE_SLACK_BITS} below the {want} of the model"
    );
    budget - want
}
