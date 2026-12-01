//! LUT evaluation via trigonometric Hermite interpolation
//! (<https://eprint.iacr.org/2024/1623>).
//!
//! The interpolation of a `p`-to-`p` LUT `f` is `R(x) = Re(T(x))` for
//! `T(x) = Σ α_k·E(x)^k` in `E(x) = exp(2πi·x)`.

use anyhow::{Result, anyhow, ensure};
use num_traits::{FloatConst, FromPrimitive};
use poulpy_core::layouts::GetAutomorphismKey;
use poulpy_core::layouts::GetTensorKey;
use poulpy_core::layouts::{GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, Rank, SetBSGSMeta, SetK};
use poulpy_core::{GLWECopy, GLWENormalize};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    CKKSCtBounds, SetCKKSInfos, SlotsKind,
    api::{
        Basis, CKKSAddOps, CKKSConjugateOps, CKKSCopyOps, CKKSEvalModOps, CKKSMulOps, CKKSNegOps, CKKSPolynomialEvaluationOps,
        CKKSPow2Ops, CKKSSubOps,
    },
    layouts::{
        CKKSCiphertextViewMut, CKKSPlaintextOwned, EncodedLut, ScratchArenaTakeCKKSCiphertext, eval_mod::EvalMod,
        functional_bootstrapping::DoubleAngleChain,
    },
    numerics::CKKSFloat,
    polynomial::{BSGSPolynomial, ComplexPolynomial, Polynomial},
    power_basis::{PowerBasis, populate_in},
};

/// Builds the LUT power series `Σ (α_k/2)·E^k`; `T + conj(T)` recovers the
/// interpolation of `f`.
pub(crate) fn trig_hermite_lut<F>(f: &[F]) -> Result<ComplexPolynomial<F>>
where
    F: CKKSFloat + FloatConst + FromPrimitive,
{
    ensure!(!f.is_empty(), "trig_hermite_lut: table must not be empty");
    let p = f.len();
    let two = F::one() + F::one();
    let half = F::one() / two;
    let pf = F::from_usize(p).ok_or_else(|| anyhow!("cannot represent LUT length {p}"))?;
    let two_pi = two * F::PI();

    let mut re = vec![F::zero(); p];
    let mut im = vec![F::zero(); p];

    let sum: F = f.iter().fold(F::zero(), |acc, &v| acc + v);
    re[0] = half * sum / pf;

    let roots: Vec<(F, F)> = (0..p)
        .map(|index| {
            let angle = two_pi * F::from_usize(index).ok_or_else(|| anyhow!("cannot represent LUT sample index {index}"))? / pf;
            Ok(angle.ckks_sin_cos())
        })
        .collect::<Result<_>>()?;

    for k in 1..p {
        let scale =
            two * F::from_usize(p - k).ok_or_else(|| anyhow!("cannot represent LUT coefficient index {}", p - k))? / (pf * pf);
        let (mut sr, mut si) = (F::zero(), F::zero());
        for (l, &fl) in f.iter().enumerate() {
            let index = (k * l) % p;
            let (sin, cos) = roots[index];
            sr = sr + fl * cos;
            si = si - fl * sin;
        }
        re[k] = half * scale * sr;
        im[k] = half * scale * si;
    }

    Ok(ComplexPolynomial {
        basis: Basis::Monomial,
        re,
        im,
        a: -F::one(),
        b: F::one(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ckks_eval_lut<BE, F, K, C, R, H>(
    module: &Module<BE>,
    res: &mut R,
    ct: &C,
    eval_exp: &EvalMod<F, CKKSPlaintextOwned<BE>>,
    lut: &BSGSPolynomial<CKKSPlaintextOwned<BE>>,
    conj_key: &K,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSEvalModOps<BE> + CKKSPolynomialEvaluationOps<BE> + CKKSConjugateOps<BE> + CKKSAddOps<BE> + GLWECopy<BE>,
    K: GetAutomorphismKey<BE>,
    C: GLWEToBackendRef<BE> + CKKSCtBounds,
    R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    H: GetTensorKey<BE>,
{
    // Work at the destination's effective width. `res` may reuse a wider
    // allocation after being relabelled with a smaller `k`; using `max_k()`
    // here would make the runtime scratch requirement exceed the public
    // functional-bootstrap scratch query, which is intentionally based on
    // the effective width.
    let layout = GLWELayout {
        n: res.n(),
        base2k: res.base2k(),
        k: res.k(),
        rank: res.rank(),
    };
    scratch.scope(|scratch| {
        let (mut e_x, mut scratch) = scratch.take_ckks_ciphertext_scratch(&layout, res.meta());
        // A batch reads `ct` once per LUT: EvalMod works on a copy.
        scratch.scope(|scratch| {
            let (mut input, mut scratch) = scratch.take_ckks_ciphertext_scratch(&eval_exp.plan.input_layout(ct), ct.meta());
            input.set_k(ct.k());
            module.glwe_copy(&mut input, ct, &mut scratch);
            input.set_meta(ct.meta());
            module.ckks_eval_mod(&mut e_x, &mut input, eval_exp, tsk, &mut scratch)
        })?;
        module.ckks_eval_poly(res, &e_x, lut, tsk, &mut scratch)
    })?;
    scratch.scope(|scratch| {
        let (mut conj, mut scratch) = scratch.take_ckks_ciphertext_scratch(&layout, res.meta());
        module.ckks_conjugate_into(&mut conj, &*res, conj_key, &mut scratch)?;
        module.ckks_add_assign(res, &conj, &mut scratch)
    })?;
    // `T + conj(T) = 2·Re(T)` interpolates the (real) table.
    res.set_slots(SlotsKind::Real);

    Ok(())
}

/// Whether a batch of `luts` shares one power basis, [`ckks_lut_power_basis`]: two general LUTs or more.
pub(crate) fn lut_batch_shares_basis<P>(luts: &[EncodedLut<P>]) -> bool {
    luts.len() > 1 && luts.iter().all(|lut| lut.general_series().is_some())
}

/// The ciphertexts [`ckks_lut_power_basis`] carves for `luts`: the exponential and every power the union of their
/// schedules adds to it.
pub(crate) fn lut_power_basis_count<P>(luts: &[EncodedLut<P>]) -> usize {
    let Some(head) = luts.iter().find_map(EncodedLut::general_series) else {
        return 0;
    };
    let schedules = luts
        .iter()
        .filter_map(EncodedLut::general_series)
        .map(|s| (s.degree(), s.log_split(), s.parity()));
    1 + crate::power_basis::populated_powers_union(schedules, head.basis())
}

/// Builds the shared `E(x) = exp(2πi·x)` power basis for a batch of general
/// LUTs: one EvalMod, then the union of every LUT's baby-step schedule, the
/// exponential and every power carved from `scratch`, of which it returns what
/// is left.
///
/// LUTs with the same length share a message modulus, but their coefficient
/// parity (and, for some split strategies, their BSGS split) can still differ,
/// so the populated schedule must not depend on which LUT happens to be first.
pub(crate) fn ckks_lut_power_basis<'a, BE, F, C, H>(
    module: &Module<BE>,
    ct: &mut C,
    layout: &GLWELayout,
    eval_exp: &EvalMod<F, CKKSPlaintextOwned<BE>>,
    luts: &[EncodedLut<CKKSPlaintextOwned<BE>>],
    tsk: &H,
    scratch: ScratchArena<'a, BE>,
) -> Result<(PowerBasis<CKKSCiphertextViewMut<'a, BE>>, ScratchArena<'a, BE>)>
where
    BE: Backend + 'a,
    Module<BE>: CKKSEvalModOps<BE>
        + CKKSPolynomialEvaluationOps<BE>
        + CKKSAddOps<BE>
        + CKKSCopyOps<BE>
        + CKKSMulOps<BE>
        + CKKSPow2Ops<BE>
        + CKKSSubOps<BE>
        + GLWENormalize<BE>,
    C: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds,
    H: GetTensorKey<BE>,
{
    let series = luts
        .iter()
        .map(|lut| {
            lut.general_series()
                .ok_or_else(|| anyhow!("ckks_lut_power_basis: shared evaluation supports general LUTs only"))
        })
        .collect::<Result<Vec<_>>>()?;
    let head = series
        .first()
        .ok_or_else(|| anyhow!("ckks_lut_power_basis: at least one LUT is required"))?;

    for lut in &series {
        ensure!(
            lut.basis() == head.basis(),
            "ckks_lut_power_basis: all LUTs must use the same polynomial basis"
        );
    }
    let (mut x1, mut scratch) = scratch.take_ckks_ciphertext_scratch(
        &GLWELayout {
            rank: Rank(1),
            ..*layout
        },
        Default::default(),
    );
    module.ckks_eval_mod(&mut x1, ct, eval_exp, tsk, &mut scratch)?;
    let mut power_basis = PowerBasis::new(head.basis(), x1);
    for lut in &series {
        scratch = populate_in(
            &mut power_basis,
            lut.degree(),
            lut.log_split(),
            lut.parity(),
            module,
            tsk,
            false,
            scratch,
        )?;
    }
    Ok((power_basis, scratch))
}

/// Evaluates one general LUT against a [`ckks_lut_power_basis`] result.
pub(crate) fn ckks_eval_lut_from_basis<BE, A, K, R, H>(
    module: &Module<BE>,
    res: &mut R,
    lut: &EncodedLut<CKKSPlaintextOwned<BE>>,
    power_basis: &PowerBasis<A>,
    conj_key: &K,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSPolynomialEvaluationOps<BE> + CKKSConjugateOps<BE> + CKKSAddOps<BE>,
    A: GLWEToBackendRef<BE> + CKKSCtBounds + poulpy_core::layouts::BSGSMeta,
    K: GetAutomorphismKey<BE>,
    R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    H: GetTensorKey<BE>,
{
    let series = lut
        .general_series()
        .ok_or_else(|| anyhow!("ckks_eval_lut_from_basis: shared evaluation supports general LUTs only"))?;
    module.ckks_eval_poly_from_power_basis::<_, _, A, _, _>(res, power_basis, series, tsk, scratch)?;
    let layout = GLWELayout {
        n: res.n(),
        base2k: res.base2k(),
        k: res.k(),
        rank: res.rank(),
    };
    scratch.scope(|scratch| {
        let (mut conj, mut scratch) = scratch.take_ckks_ciphertext_scratch(&layout, res.meta());
        module.ckks_conjugate_into(&mut conj, &*res, conj_key, &mut scratch)?;
        module.ckks_add_assign(res, &conj, &mut scratch)
    })?;
    // `T + conj(T) = 2·Re(T)` interpolates the (real) table.
    res.set_slots(SlotsKind::Real);
    Ok(())
}

/// Cosine approximation of the binary table `[f0, f1]` with its output map
/// folded in, so that the map consumes no budget.
///
/// With `a = (f0 + f1)/2`, `b = (f0 - f1)/2` and `r = log_interval_reduction`,
/// the table is `a + b*c_r`, where `c_0` approximates `cos(2*pi*x)` on the
/// reduced interval and `c_i = 2*c_{i-1}^2 - 1`. Without reduction the
/// polynomial is `a + b*c_0` itself. Otherwise the scale is pushed back through
/// the chain: `d_i = s_i*c_i` satisfies `d_i = d_{i-1}^2 - s_i` when
/// `s_{i-1} = sqrt(2*s_i)`, and `s_{r-1} = sqrt(|f0 - f1|)` gives
/// `a + b*c_r = f1 + sign(b)*d_{r-1}^2`. The polynomial approximates `d_0`.
pub(crate) struct BinaryCos<F> {
    pub(crate) poly: Polynomial<F>,
    /// `[s_1, ..., s_{r-1}, f1]`, empty without reduction.
    pub(crate) consts: Vec<F>,
    /// Whether the last square is subtracted, when `f0 < f1`.
    pub(crate) negate: bool,
}

pub(crate) fn cos_hermite_binary<F>(
    f0: F,
    f1: F,
    degree: usize,
    k_interval: usize,
    log_interval_reduction: usize,
) -> Result<BinaryCos<F>>
where
    F: CKKSFloat + FloatConst + FromPrimitive + std::fmt::Debug,
{
    let two = F::one() + F::one();
    let two_pi = two * F::PI();
    ensure!(
        log_interval_reduction < usize::BITS as usize,
        "log_interval_reduction must be < {}",
        usize::BITS
    );
    let k_eff = F::from_usize(k_interval).ok_or_else(|| anyhow!("cannot represent interval bound {k_interval}"))?
        / F::from_usize(1usize << log_interval_reduction)
            .ok_or_else(|| anyhow!("cannot represent interval reduction 2^{log_interval_reduction}"))?;
    let (scale, offset, consts) = if log_interval_reduction == 0 {
        ((f0 - f1) / two, (f0 + f1) / two, Vec::new())
    } else {
        let mut consts = vec![F::zero(); log_interval_reduction];
        consts[log_interval_reduction - 1] = f1;
        let mut sigma = (f0 - f1).abs().ckks_sqrt();
        for c in consts[..log_interval_reduction - 1].iter_mut().rev() {
            *c = sigma;
            sigma = (two * sigma).ckks_sqrt();
        }
        (sigma, F::zero(), consts)
    };
    let poly = Polynomial::chebyshev_interpolate_with_cos(
        degree,
        -k_eff,
        k_eff,
        |x| offset + scale * (two_pi * x).ckks_cos(),
        F::ckks_cos,
    )?;
    Ok(BinaryCos {
        poly,
        consts,
        negate: log_interval_reduction > 0 && f0 < f1,
    })
}

/// Evaluates a [`BinaryCos`] encoding: the polynomial, then the double-angle
/// chain if any.
pub(crate) fn ckks_eval_lut_binary<BE, C, R, H>(
    module: &Module<BE>,
    res: &mut R,
    ct: &C,
    cos_bsgs: &BSGSPolynomial<CKKSPlaintextOwned<BE>>,
    chain: Option<&DoubleAngleChain<CKKSPlaintextOwned<BE>>>,
    tsk: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: CKKSPolynomialEvaluationOps<BE> + CKKSMulOps<BE> + CKKSAddOps<BE> + CKKSSubOps<BE> + CKKSNegOps<BE>,
    C: GLWEToBackendRef<BE> + CKKSCtBounds,
    R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos + SetBSGSMeta,
    H: GetTensorKey<BE>,
{
    module.ckks_eval_poly(res, ct, cos_bsgs, tsk, scratch)?;
    let Some(chain) = chain else {
        return Ok(());
    };
    let (mut squared, mut scratch) = scratch.borrow().take_ckks_ciphertext_like_scratch(&*res);
    for step in chain.steps() {
        module.ckks_square_into(&mut squared, &*res, tsk, &mut scratch)?;
        module.ckks_sub_into(res, &squared, step, &mut scratch)?;
    }

    module.ckks_square_into(&mut squared, &*res, tsk, &mut scratch)?;
    if chain.negate() {
        module.ckks_sub_into(res, &squared, chain.last(), &mut scratch)?;
        module.ckks_neg_assign(res)?;
    } else {
        module.ckks_add_into(res, &squared, chain.last(), &mut scratch)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{cos_hermite_binary, trig_hermite_lut};

    #[test]
    fn cached_lut_preserves_coefficients() {
        fn check<F: crate::numerics::CKKSFloat + num_traits::FloatConst + std::fmt::Debug>() {
            for p in [1, 3, 4, 7, 16] {
                let table: Vec<F> = (0..p).map(|i| F::from_f64(i as f64 - 1.25).unwrap()).collect();
                let poly = trig_hermite_lut(&table).unwrap();
                let two = F::one() + F::one();
                let half = F::one() / two;
                let pf = F::from_usize(p).unwrap();
                let two_pi = two * F::PI();
                assert_eq!(poly.re[0], half * table.iter().copied().fold(F::zero(), |a, b| a + b) / pf);
                for k in 1..p {
                    let scale = two * F::from_usize(p - k).unwrap() / (pf * pf);
                    let (mut re, mut im) = (F::zero(), F::zero());
                    for (l, &value) in table.iter().enumerate() {
                        let angle = two_pi * F::from_usize((k * l) % p).unwrap() / pf;
                        re = re + value * angle.ckks_cos();
                        im = im - value * angle.ckks_sin();
                    }
                    assert_eq!(poly.re[k], half * scale * re);
                    assert_eq!(poly.im[k], half * scale * im);
                }
            }
        }
        check::<f32>();
        check::<f64>();
        check::<crate::Quad>();
    }

    #[test]
    fn trig_lut_rejects_empty_table() {
        assert!(trig_hermite_lut::<f64>(&[]).is_err());
    }

    #[test]
    fn trig_lut_interpolates_values_with_zero_derivatives() {
        for p in [1, 2, 3, 4, 5, 6, 7, 8, 9] {
            let table: Vec<_> = (0..p).map(|m| ((m * m + 3 * m + 2) % 7) as f64 - 3.0).collect();
            let poly = trig_hermite_lut(&table).unwrap();
            for (m, &expected) in table.iter().enumerate() {
                let angle = std::f64::consts::TAU * m as f64 / p as f64;
                let mut value = 0.0;
                let mut derivative = 0.0;
                for (k, (&re, &im)) in poly.re.iter().zip(&poly.im).enumerate() {
                    let (sin, cos) = (k as f64 * angle).sin_cos();
                    value += 2.0 * (re * cos - im * sin);
                    derivative -= 2.0 * k as f64 * (re * sin + im * cos);
                }
                assert!((value - expected).abs() < 1e-12, "p={p}, m={m}: {value} != {expected}");
                assert!(derivative.abs() < 1e-12, "p={p}, m={m}: derivative={derivative}");
            }
        }
    }

    #[test]
    fn binary_lut_folds_output_map_into_chain() {
        let k_interval = 2;
        for (f0, f1) in [(0.0, 1.0), (1.0, 0.0), (3.0, 1.0), (-2.5, 7.0), (0.25, 0.25)] {
            for r in [0, 1, 3] {
                let lut = cos_hermite_binary::<f64>(f0, f1, 31, k_interval, r).unwrap();
                assert_eq!(lut.consts.len(), r);
                let (u, w) = lut.poly.change_of_basis();
                for j in -(k_interval as i64)..(k_interval as i64) {
                    for (m, expected) in [(0.0, f0), (0.5, f1)] {
                        let x = (j as f64 + m) / (1u64 << r) as f64;
                        let mut d = lut.poly.evaluate(u * x + w);
                        if r > 0 {
                            for &sigma in &lut.consts[..r - 1] {
                                d = d * d - sigma;
                            }
                            d = if lut.negate {
                                lut.consts[r - 1] - d * d
                            } else {
                                lut.consts[r - 1] + d * d
                            };
                        }
                        assert!((d - expected).abs() < 1e-6, "f=({f0}, {f1}), r={r}, x={x}: {d} != {expected}");
                    }
                }
            }
        }
    }

    #[test]
    fn binary_lut_rejects_oversized_interval_reduction() {
        let error = cos_hermite_binary::<f64>(0.0, 1.0, 3, 1, usize::BITS as usize)
            .err()
            .expect("oversized reduction must fail");
        assert!(error.to_string().contains("log_interval_reduction"));
    }
}
