//! A polynomial with integer coefficients, precomputed for its homomorphic evaluation.

use std::fmt;

use dashu_int::IBig;
use poulpy_core::layouts::{
    BSGSPolynomial, BSGSProgram, Basis, GLWEPlaintextAlloc, ModuleCoreAlloc, Parity, ScalarRing, SplitStrategy, TorusPrecision,
};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::Backend,
};

use super::{GBFVInfos, GBFVPlaintextModulusId, GBFVPlaintextScaled, GBFVPlaintextScaledBytesOf, GBFVRightOperandPrepared};
use crate::layouts::GBFVPlaintextModulusPreparedInfos;

/// One coefficient of a [`GBFVPolynomialPrepared`], precomputed for the plaintext modulus `t`: a
/// plaintext of the tables of core's factored evaluation.
pub enum GBFVPolynomialCoefficient<BE: Backend> {
    /// A zero coefficient: nothing is added or multiplied.
    Zero,
    /// The non-zero constant term of a baby step, scaled onto the torus as the addend of a
    /// ciphertext.
    Constant(GBFVPlaintextScaled<BE>),
    /// A non-zero coefficient of a power `x^i`, `i >= 1`, of a baby step: the constant reduced
    /// modulo `t` and prepared as the multiplier of a ciphertext.
    Term(GBFVRightOperandPrepared<BE>),
}

/// A polynomial `f(x) = sum_i c_i x^i` with integer coefficients, precomputed for its
/// homomorphic evaluation under the plaintext modulus `t`, which it records.
///
/// The coefficients are split into the baby steps of a BSGS evaluation by core's depth-optimal
/// monomial decomposition ([`BSGSPolynomial`]), blocks of [`Self::base`] powers and, for the
/// leading one, of fewer, and each non-zero coefficient is precomputed once, on the backend, by
/// [`gbfv_polynomial_prepare_host`](crate::api::GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host):
/// reduced modulo `t` and prepared as a multiplier, or scaled onto the torus for a constant
/// term. So an evaluation multiplies by the small flattened representative of each
/// coefficient, and reduces nothing online.
pub struct GBFVPolynomialPrepared<BE: Backend> {
    pub(crate) ptxt_mod_id: Option<GBFVPlaintextModulusId>,
    pub(crate) bsgs: BSGSPolynomial<GBFVPolynomialCoefficient<BE>>,
    pub(crate) level_drop: TorusPrecision,
}

/// The arithmetic of integer coefficients, for core's decomposition, which only slices a
/// monomial polynomial.
struct IntegerRing;

impl ScalarRing<IBig> for IntegerRing {
    fn zero(&self) -> IBig {
        IBig::ZERO
    }

    fn add_assign(&self, res: &mut IBig, a: &IBig) {
        *res += a;
    }

    fn sub_assign(&self, res: &mut IBig, a: &IBig) {
        *res -= a;
    }

    fn mul(&self, a: &IBig, b: &IBig) -> IBig {
        a * b
    }
}

/// The BSGS decomposition of the integer polynomial of coefficients `coeffs` and parity `parity`,
/// each coefficient mapped by `coefficient`, which is told whether it is the constant term of its
/// baby step. Core decomposes no constant, so one is given a zero coefficient of `x`.
fn decompose<C>(coeffs: &[IBig], parity: Parity, mut coefficient: impl FnMut(&IBig, bool) -> C) -> BSGSPolynomial<C> {
    let constant: [IBig; 2];
    let coeffs: &[IBig] = match coeffs.iter().rposition(|c| *c != IBig::ZERO) {
        Some(degree) if degree >= 1 => &coeffs[..=degree],
        _ => {
            constant = [coeffs.first().cloned().unwrap_or(IBig::ZERO), IBig::ZERO];
            &constant
        }
    };
    BSGSPolynomial::decompose_with(
        Basis::Monomial,
        coeffs,
        parity,
        SplitStrategy::MinDepth,
        &IntegerRing,
        |block| Ok(block.iter().enumerate().map(|(i, c)| coefficient(c, i == 0)).collect()),
    )
    .expect("gbfv polynomial: a polynomial of degree at least 1 decomposes")
}

impl<BE: Backend> GBFVPolynomialPrepared<BE> {
    /// The prepared polynomial of the coefficients `coeffs` and parity `parity` for the plaintext
    /// modulus layout of `infos`, holding none yet: its blocks, with a scaled constant term and a
    /// prepared multiplier allocated for each non-zero coefficient.
    pub(crate) fn alloc_from_infos<M, A>(module: &M, coeffs: &[IBig], parity: Parity, infos: &A) -> Self
    where
        M: CnvPVecAlloc<BE> + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        Self {
            ptxt_mod_id: None,
            bsgs: decompose(coeffs, parity, |c, constant| match (*c == IBig::ZERO, constant) {
                (true, _) => GBFVPolynomialCoefficient::Zero,
                (false, true) => GBFVPolynomialCoefficient::Constant(GBFVPlaintextScaled::alloc_from_infos(module, infos)),
                (false, false) => GBFVPolynomialCoefficient::Term(GBFVRightOperandPrepared::alloc_from_infos(module, infos)),
            }),
            level_drop: TorusPrecision(0),
        }
    }

    /// The bytes of [`Self::alloc_from_infos`]: a scaled constant term per block holding a
    /// non-zero one and a multiplier per other non-zero coefficient.
    ///
    /// # Panics
    ///
    /// When the count overflows `usize`.
    pub(crate) fn bytes_of_from_infos<M, A>(module: &M, coeffs: &[IBig], parity: Parity, infos: &A) -> usize
    where
        M: CnvPVecBytesOf + GBFVPlaintextScaledBytesOf<BE>,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let scaled: usize = module.gbfv_plaintext_scaled_bytes_of_from_infos(infos);
        let multiplier: usize = GBFVRightOperandPrepared::<BE>::bytes_of_from_infos(module, infos);
        decompose(coeffs, parity, |c, constant| match (*c == IBig::ZERO, constant) {
            (true, _) => 0,
            (false, true) => scaled,
            (false, false) => multiplier,
        })
        .baby_steps()
        .iter()
        .flatten()
        .try_fold(0usize, |sum, &bytes| sum.checked_add(bytes))
        .expect("gbfv polynomial: byte size overflows usize")
    }

    /// The degree of the polynomial, `1` for a constant, which holds a zero coefficient of `x`.
    pub fn degree(&self) -> usize {
        self.bsgs.degree()
    }

    /// The number of powers per baby step, a power of two; the leading baby steps may hold fewer.
    pub fn base(&self) -> usize {
        self.bsgs.base()
    }

    /// The BSGS program evaluating the baby steps.
    pub(crate) fn program(&self) -> &BSGSProgram {
        self.bsgs
            .program(false)
            .expect("a decomposed polynomial has an unfolded program")
    }

    /// The parity of the polynomial: the powers its coefficients may be non-zero at.
    pub fn parity(&self) -> Parity {
        self.bsgs.parity()
    }

    /// The coefficients of each baby step, lowest powers first: the baby steps are contiguous,
    /// and core's factored evaluation reads each as the table of its weighted sum.
    pub fn baby_steps(&self) -> &[Vec<GBFVPolynomialCoefficient<BE>>] {
        self.bsgs.baby_steps()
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
    fn ptxt_mod_id(&self) -> Option<GBFVPlaintextModulusId> {
        self.ptxt_mod_id
    }
}

/// The degree, split, parity, precision drop and whether it is prepared; the prepared
/// coefficients are opaque.
impl<BE: Backend> fmt::Debug for GBFVPolynomialPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVPolynomialPrepared")
            .field("degree", &self.degree())
            .field("base", &self.base())
            .field("parity", &self.parity())
            .field("level_drop", &self.level_drop.as_usize())
            .field("baby_steps", &self.baby_steps().len())
            .field("prepared", &self.ptxt_mod_id.is_some())
            .finish()
    }
}
