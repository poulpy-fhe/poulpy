mod factored;
pub(crate) use factored::program_has_products;
pub use factored::{
    CKKSFactoredPolynomialEncode, EncodedFactoredPolynomial, Factor, FactorStep, FactorUpdate, FactoredPolynomial,
};

use std::fmt::Debug;

use anyhow::Result;
use num_traits::{Float, FloatConst, FromPrimitive};
use poulpy_core::layouts::Base2K;
use poulpy_hal::layouts::{HostBytesBackend, Module, Ring};

use crate::{
    CoeffsMeta,
    layouts::{
        CKKSPlaintextOwned, CKKSScalar,
        eval_mod::{encode_bsgs_with, encode_complex_bsgs_with},
        masked::{encode_host_complex_constants, encode_host_constants},
    },
};

pub use poulpy_core::layouts::{
    BSGSPolynomial, Basis, DEFAULT_SPLIT_STRATEGY, Parity, Polynomial, PolynomialInputTransform, SplitStrategy, change_of_basis,
    evaluate_coeffs, split_degree,
};

/// CKKS encoding of a [`Polynomial`] into a [`BSGSPolynomial`] of constants, each constant `c` of a baby step on its
/// own host plaintext `c·π_S` of the slot layout of `coeff_meta`, at the degree of the period of `π_S`: 1 on the full
/// layout, `2R` on a replicated one (`R` on the conjugate-invariant ring), which every backend reads.
///
/// Each encoder returns, in this order: on both layouts,
/// [`CKKSCompositionError::InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for a zero
/// `coeff_meta.k`, before allocating anything, then
/// [`LimbReallocationShrinksBelowMetadata`](crate::CKKSCompositionError::LimbReallocationShrinksBelowMetadata) for a
/// scale above `coeff_meta.k`, unless the full layout takes its limbs from the constants
/// ([`CoeffsMeta::fewest_limbs`]); on a replicated layout only, `InvalidOperand`, under its own name, for a period above
/// the degree of `module`, for a unit whose shaping profile the ring refuses, and for a `coeff_meta` of 126 bits of
/// scale and budget or more, which leaves no shaping pass within `i128`; and on both layouts an error for a constant
/// not representable at the coefficient scale.
pub trait CKKSPolynomialEncode {
    /// Decomposes and encodes using [`DEFAULT_SPLIT_STRATEGY`].
    fn encode_bsgs<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>>;

    /// Decomposes and encodes using an explicit [`SplitStrategy`].
    fn encode_bsgs_with<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
        strategy: SplitStrategy,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>>;

    /// Folds an even/odd polynomial through `x²` (monomial) or `T₂`
    /// (Chebyshev), then encodes the lower-degree polynomial.
    fn encode_bsgs_folded_with<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
        strategy: SplitStrategy,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>>;
}

impl<F> CKKSPolynomialEncode for Polynomial<F>
where
    F: Float + FloatConst + FromPrimitive + Debug + CKKSScalar,
{
    fn encode_bsgs<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
        encode_host_bsgs("encode_bsgs", self, module, base2k, coeff_meta, DEFAULT_SPLIT_STRATEGY, false)
    }

    fn encode_bsgs_with<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
        strategy: SplitStrategy,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
        encode_host_bsgs("encode_bsgs_with", self, module, base2k, coeff_meta, strategy, false)
    }

    fn encode_bsgs_folded_with<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
        strategy: SplitStrategy,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
        encode_host_bsgs("encode_bsgs_folded_with", self, module, base2k, coeff_meta, strategy, true)
    }
}

/// The encoders of [`CKKSPolynomialEncode`], refusing under `op`.
fn encode_host_bsgs<F, Rg: Ring>(
    op: &'static str,
    polynomial: &Polynomial<F>,
    module: &Module<HostBytesBackend>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    strategy: SplitStrategy,
    folded: bool,
) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>>
where
    F: FloatConst + CKKSScalar,
{
    coeff_meta.ensure_width(op)?;
    encode_bsgs_with(polynomial, strategy, folded, &mut |values: &[F]| {
        encode_host_constants(op, module, base2k, coeff_meta, values)
    })
}

/// A plaintext polynomial with complex coefficients `re[k] + i·im[k]`.
///
/// `re[k]`/`im[k]` are the real/imaginary parts of the degree-`k` term
/// (monomial basis) or of `Tₖ(x)` (Chebyshev basis).
pub struct ComplexPolynomial<F> {
    pub basis: Basis,
    pub re: Vec<F>,
    pub im: Vec<F>,
    /// Lower/upper bounds of the approximation interval `[a, b]`, expressed in the
    /// [`change_of_basis`] variable (Chebyshev maps `[a, b]→[-1, 1]`; Monomial is
    /// identity). Defaults to `[-1, 1]`; set via [`ComplexPolynomial::with_interval`].
    pub a: F,
    pub b: F,
}

impl<F> ComplexPolynomial<F>
where
    F: Float + FloatConst + FromPrimitive + Debug + CKKSScalar,
{
    /// Constructs a complex polynomial, padding `re`/`im` to equal length. The
    /// interval defaults to `[-1, 1]`; set it with [`Self::with_interval`].
    pub fn new(basis: Basis, mut re: Vec<F>, mut im: Vec<F>) -> Self {
        let len = re.len().max(im.len());
        re.resize(len, F::zero());
        im.resize(len, F::zero());
        let one = F::one();
        Self {
            basis,
            re,
            im,
            a: -one,
            b: one,
        }
    }

    /// Sets the approximation interval `[a, b]` (see the [`a`](Self::a)/[`b`](Self::b)
    /// fields).
    pub fn with_interval(mut self, a: F, b: F) -> Self {
        self.a = a;
        self.b = b;
        self
    }

    /// The approximation interval `[a, b]`.
    pub fn interval(&self) -> (F, F) {
        (self.a, self.b)
    }

    /// Affine change of basis `(u, w)` mapping `x ∈ [a, b]` to the coefficient
    /// variable (`y = u·x + w`); see [`change_of_basis`].
    pub fn change_of_basis(&self) -> (F, F) {
        change_of_basis(self.basis, self.a, self.b)
    }

    /// Decomposes both parts on one schedule using [`DEFAULT_SPLIT_STRATEGY`] and encodes each coefficient
    /// `re + i·im` on its own plaintext; see [`Self::encode_bsgs_with`].
    pub fn encode_bsgs<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
        encode_host_complex_bsgs("encode_bsgs", self, module, base2k, coeff_meta, DEFAULT_SPLIT_STRATEGY, false)
    }

    /// Decomposes both parts with their shared parity and `strategy`, on one baby-step schedule, and encodes each
    /// coefficient `re + i·im` as one constant plaintext `(re + i·im)·π_S` of the slot layout of `coeff_meta`, at the
    /// degree of a real constant, raised to 2, the smallest degree holding `i`, on the full layout for a nonzero `im`.
    ///
    /// # Errors
    ///
    /// Those of [`CKKSPolynomialEncode`], and
    /// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for a nonzero imaginary part on the
    /// conjugate-invariant ring, which holds none.
    pub fn encode_bsgs_with<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
        strategy: SplitStrategy,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
        encode_host_complex_bsgs("encode_bsgs_with", self, module, base2k, coeff_meta, strategy, false)
    }

    /// Encodes both parts through the same even/odd quadratic fold; see [`Self::encode_bsgs_with`].
    pub fn encode_bsgs_folded_with<Rg: Ring>(
        &self,
        module: &Module<HostBytesBackend>,
        base2k: Base2K,
        coeff_meta: CoeffsMeta,
        strategy: SplitStrategy,
    ) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>> {
        encode_host_complex_bsgs("encode_bsgs_folded_with", self, module, base2k, coeff_meta, strategy, true)
    }
}

/// The encoders of [`ComplexPolynomial`], refusing under `op`.
fn encode_host_complex_bsgs<F, Rg: Ring>(
    op: &'static str,
    polynomial: &ComplexPolynomial<F>,
    module: &Module<HostBytesBackend>,
    base2k: Base2K,
    coeff_meta: CoeffsMeta,
    strategy: SplitStrategy,
    folded: bool,
) -> Result<BSGSPolynomial<CKKSPlaintextOwned<HostBytesBackend, Rg>>>
where
    F: Float + FloatConst + FromPrimitive + Debug + CKKSScalar,
{
    coeff_meta.ensure_width(op)?;
    encode_complex_bsgs_with(polynomial, strategy, folded, &mut |re: &[F], im: &[F]| {
        encode_host_complex_constants(op, module, base2k, coeff_meta, re, im)
    })
}

impl<F> ComplexPolynomial<F>
where
    F: Float + FloatConst + FromPrimitive + Debug,
{
    /// Combined parity: index `k` is present if `re[k] != 0 || im[k] != 0`.
    fn combined_parity(&self) -> Parity {
        let present = |k: usize| self.re[k] != F::zero() || self.im[k] != F::zero();
        if (0..self.re.len()).all(|k| k.is_multiple_of(2) || !present(k)) {
            Parity::Even
        } else if (0..self.re.len()).all(|k| !k.is_multiple_of(2) || !present(k)) {
            Parity::Odd
        } else {
            Parity::Full
        }
    }

    /// Splits into `(re, im)` [`Polynomial`]s stamped with the shared
    /// [combined parity](Self::combined_parity) and this polynomial's interval,
    /// so the two halves keep an identical baby-step schedule.
    pub(crate) fn split_with_shared_parity(&self) -> (Polynomial<F>, Polynomial<F>) {
        let parity = self.combined_parity();
        (
            Polynomial::new_with_parity(self.basis, self.re.clone(), parity).with_interval(self.a, self.b),
            Polynomial::new_with_parity(self.basis, self.im.clone(), parity).with_interval(self.a, self.b),
        )
    }
}

impl<F> ComplexPolynomial<F>
where
    F: Float,
{
    /// Evaluates both components at real `x`, returning `(re, im)`.
    ///
    /// Mirrors the bare per-component evaluation the homomorphic circuit
    /// performs (no interval remapping); see [`Polynomial::evaluate`].
    pub fn evaluate(&self, x: F) -> (F, F) {
        (
            evaluate_coeffs(self.basis, &self.re, x),
            evaluate_coeffs(self.basis, &self.im, x),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CKKSCompositionError, CKKSError};
    use poulpy_hal::layouts::ConjugateInvariant;

    #[test]
    fn complex_encoder_refuses_an_imaginary_part_on_the_conjugate_invariant_ring() {
        let module = Module::<HostBytesBackend>::new(64);
        let coeff_meta = CoeffsMeta::from_delta_budget(8, 24);
        let real = ComplexPolynomial::new(Basis::Monomial, vec![0.5f64, 0.25], vec![0.0, 0.0]);
        assert!(
            real.encode_bsgs::<ConjugateInvariant>(&module, Base2K(16), coeff_meta)
                .is_ok()
        );
        let complex = ComplexPolynomial::new(Basis::Monomial, vec![0.5f64, 0.25], vec![0.0, 0.125]);
        let err = complex
            .encode_bsgs::<ConjugateInvariant>(&module, Base2K(16), coeff_meta)
            .err()
            .expect("a nonzero imaginary part on the conjugate-invariant ring");
        let want = CKKSCompositionError::InvalidOperand {
            op: "encode_bsgs",
            reason: "the conjugate-invariant ring holds no imaginary part".into(),
        };
        assert_eq!(CKKSError::from(err).composition(), Some(&want));
    }
}
