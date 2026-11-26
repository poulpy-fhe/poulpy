//! A polynomial with integer coefficients, precomputed for its homomorphic evaluation.

use std::sync::Arc;

use dashu_int::IBig;
use poulpy_core::layouts::{
    Base2K, Basis, Degree, GLWE, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendRef, LWEInfos,
    ModuleCoreAlloc, Parity, Rank, SplitStrategy, TorusPrecision,
};
use poulpy_hal::{api::CnvPVecAlloc, layouts::Backend};

use super::{GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextPrepared, GBFVPlaintextScaled};
use crate::layouts::GBFVPlaintextModulusPreparedInfos;

/// One baby step of a [`GBFVPolynomialPrepared`]: the coefficients of the powers `x^0` to
/// `x^(len - 1)` of one block of the polynomial, precomputed for the plaintext modulus `t`.
///
/// The coefficient of each non-zero power `x^i`, `i >= 1`, is the constant reduced modulo `t`
/// and prepared as the multiplier of a ciphertext ([`GBFVPlaintextPrepared`]); a non-zero
/// constant term is scaled onto the torus as the addend of a ciphertext
/// ([`GBFVPlaintextScaled`]). It is the coefficient operand of the core BSGS engine, which
/// reads its degree through its infos, `n = len`; the products and sums read the precomputed
/// coefficients, never the backend view.
pub struct GBFVPolynomialBabyStep<BE: Backend> {
    pub(crate) constant: Option<GBFVPlaintextScaled<BE>>,
    pub(crate) terms: Vec<Option<GBFVPlaintextPrepared<BE>>>,
    /// The backend view the engine's operand bound asks for: one zero coefficient.
    pub(crate) view: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
}

impl<BE: Backend> GBFVPolynomialBabyStep<BE> {
    /// The number of coefficients of the block, `x^0` to `x^(len - 1)`.
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Whether the block has no coefficient.
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// The scaled constant term, if non-zero.
    pub fn constant(&self) -> Option<&GBFVPlaintextScaled<BE>> {
        self.constant.as_ref()
    }

    /// The prepared coefficient of `x^i`, `i >= 1`, if non-zero.
    pub fn term(&self, i: usize) -> Option<&GBFVPlaintextPrepared<BE>> {
        self.terms.get(i).and_then(Option::as_ref)
    }
}

impl<BE: Backend> LWEInfos for GBFVPolynomialBabyStep<BE> {
    /// The number of coefficients of the block, which the engine reads as its degree plus one.
    fn n(&self) -> Degree {
        Degree(self.terms.len() as u32)
    }

    fn base2k(&self) -> Base2K {
        self.view.base2k()
    }

    fn max_size(&self) -> usize {
        self.view.max_size()
    }

    fn k(&self) -> TorusPrecision {
        self.view.k()
    }
}

impl<BE: Backend> GLWEInfos for GBFVPolynomialBabyStep<BE> {
    fn rank(&self) -> Rank {
        Rank(0)
    }
}

impl<BE: Backend> GLWEToBackendRef<BE> for GBFVPolynomialBabyStep<BE> {
    fn to_backend_ref(&self) -> GLWE<BE::BufRef<'_>, BE::ZnxWord> {
        GLWEToBackendRef::<BE>::to_backend_ref(&self.view)
    }
}

/// A polynomial `f(x) = sum_i c_i x^i` with integer coefficients, precomputed for its
/// homomorphic evaluation under the plaintext modulus `t`, which it records.
///
/// The coefficients are split into blocks of `2^log_split` powers, the baby steps of a BSGS
/// evaluation, and each non-zero coefficient is precomputed once, on the backend, by
/// [`gbfv_polynomial_prepare_host`](crate::api::GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host):
/// reduced modulo `t` and prepared as a multiplier, or scaled onto the torus for a constant
/// term. So an evaluation multiplies by the small flattened representative of each
/// coefficient, and reduces nothing online.
pub struct GBFVPolynomialPrepared<BE: Backend> {
    pub(crate) ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    pub(crate) degree: usize,
    pub(crate) log_split: usize,
    pub(crate) parity: Parity,
    pub(crate) baby_steps: Vec<GBFVPolynomialBabyStep<BE>>,
    pub(crate) level_drop: TorusPrecision,
}

/// The degree of the polynomial of coefficients `coeffs`: the highest power with a non-zero
/// coefficient, `0` for a constant or empty one.
pub(crate) fn polynomial_degree(coeffs: &[IBig]) -> usize {
    coeffs.iter().rposition(|c| *c != IBig::ZERO).unwrap_or(0)
}

/// The `log2` of the number of powers per baby step of a polynomial of `degree` and `parity`:
/// the depth-optimal split of the CKKS evaluation.
pub(crate) fn polynomial_log_split(degree: usize, parity: Parity) -> usize {
    if degree == 0 {
        1
    } else {
        SplitStrategy::MinDepth.log_split(degree, parity, Basis::Monomial)
    }
}

impl<BE: Backend> GBFVPolynomialPrepared<BE> {
    /// The prepared polynomial of the coefficients `coeffs` and parity `parity` for the plaintext
    /// modulus layout of `infos`, holding none yet: its blocks of `2^log_split` powers, with a
    /// scaled constant term and a prepared multiplier allocated for each non-zero coefficient.
    pub(crate) fn alloc_from_infos<M, A>(module: &M, coeffs: &[IBig], parity: Parity, infos: &A) -> Self
    where
        M: CnvPVecAlloc<BE> + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let degree: usize = polynomial_degree(coeffs);
        let log_split: usize = polynomial_log_split(degree, parity);
        let base: usize = 1 << log_split;
        let non_zero = |index: usize| coeffs.get(index).is_some_and(|c| *c != IBig::ZERO);
        let baby_steps: Vec<GBFVPolynomialBabyStep<BE>> = (0..=degree)
            .step_by(base)
            .map(|start| {
                let len: usize = base.min(degree + 1 - start);
                GBFVPolynomialBabyStep {
                    constant: non_zero(start).then(|| GBFVPlaintextScaled::alloc_from_infos(module, infos)),
                    terms: std::iter::once(None)
                        .chain(
                            (start + 1..start + len)
                                .map(|i| non_zero(i).then(|| GBFVPlaintextPrepared::alloc_from_infos(module, infos))),
                        )
                        .collect(),
                    view: module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                        n: Degree(1),
                        base2k: infos.base2k(),
                        k: TorusPrecision(infos.base2k().as_u32()),
                    }),
                }
            })
            .collect();
        Self {
            ptxt_mod: None,
            degree,
            log_split,
            parity,
            baby_steps,
            level_drop: TorusPrecision(0),
        }
    }

    /// The degree of the polynomial.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// The number of powers per baby step, `2^log_split`.
    pub fn base(&self) -> usize {
        1 << self.log_split
    }

    /// The parity of the polynomial: the powers its coefficients may be non-zero at.
    pub fn parity(&self) -> Parity {
        self.parity
    }

    /// The baby steps, lowest powers first.
    pub fn baby_steps(&self) -> &[GBFVPolynomialBabyStep<BE>] {
        &self.baby_steps
    }

    /// The precision the evaluation drops per ciphertext product, `0` by default.
    pub fn level_drop(&self) -> TorusPrecision {
        self.level_drop
    }

    /// Sets the precision the evaluation drops per ciphertext product: each power of `x` and
    /// each product of the giant steps is written at the lower of the precisions of its factors
    /// less `drop`, and each baby step is switched down to the precision of its deepest power
    /// before the giant steps, so the evaluation works on fewer limbs as its noise grows. A drop
    /// below the noise growth of a product, about 12 to 16 bits for the bootstrapping
    /// polynomials, keeps the noise budget; `0`, the default, evaluates every product at the
    /// precision of the input.
    pub fn set_level_drop(&mut self, drop: TorusPrecision) {
        self.level_drop = drop;
    }
}

impl<BE: Backend> GBFVInfos for GBFVPolynomialPrepared<BE> {
    /// The plaintext modulus the coefficients are precomputed for, once prepared.
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }
}
