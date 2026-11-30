//! A slot-matrix linear transformation, precomputed for its evaluation by automorphisms.

use std::fmt;

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::{Degree, LinearTransformation};
use poulpy_hal::layouts::{Ring, Standard};

use super::GBFVPlaintextModulus;

/// A linear transformation `v -> M v` on the slots of a ring of degree `dim`, precomputed for its
/// evaluation by automorphisms in a ring of degree `n`, and at the ciphertexts of any degree `N`
/// it divides through the embedding `X -> X^(N / n)`: its constants are embedded, and its
/// rotations are the automorphisms of the same name at degree `N`, which restrict to its own on
/// the subring of degree `n`.
///
/// The slots are in the natural order of the batch encoder: slot `k` sits at the exponent
/// `(-1)^(k mod 2) 5^(k div 2)`, its coordinate `(k mod 2, k div 2)`. An entry `M[r][c]` lies
/// on the generalized diagonal of the automorphism `X -> X^e` that moves slot `c` to slot `r`,
/// `e = (-1)^i 5^j` with `i = c_1 - r_1` modulo 2 and `j = c_2 - r_2` modulo `dim / 2`, so
/// `M v = sum_e diag_e * sigma_e(v)`, slot by slot.
///
/// The automorphisms, `j` modulo `dim / 2`, are scheduled by Magma's baby-step giant-step
/// split, core's
/// [`LinearTransformationStrategy::Hypercube`](poulpy_core::layouts::LinearTransformationStrategy::Hypercube),
/// and named by their Galois elements as core holds them
/// ([`galois_from_parts`](poulpy_core::layouts::galois_from_parts)). See [`Self::transform`].
///
/// The constant of the diagonal `e`, for baby `b` and giant `g`, is Magma's
/// `sigma_g^-1(Flatten(c_e, sigma_e(dm)))`, computed as
/// `sigma_(g^-1 e)(Flatten(sigma_e^-1(c_e), dm))`: `c_e` the diagonal encoded at degree `n` and
/// multiplied by the folding constant, `dm` the defining modulus, or the centered residue
/// modulo `p^e` without one. Its coefficients are the integer polynomial a giant step
/// multiplies by, so the evaluation computes `sum_e c_e sigma_(g b)(v)`, `g b = e` up to the
/// powers `5^(dim / 2)`, which fix the periodic slots.
pub struct GBFVLinearTransformation {
    pub(crate) n: usize,
    pub(crate) dim: usize,
    pub(crate) modulus: UBig,
    pub(crate) defining_modulus: Option<GBFVPlaintextModulus>,
    pub(crate) transform: LinearTransformation<Vec<IBig>>,
}

impl GBFVLinearTransformation {
    /// The degree of the ring the constants live in.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The number of slots the matrix acts on.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The modulus `p^e` of the matrix.
    pub fn modulus(&self) -> &UBig {
        &self.modulus
    }

    /// The defining modulus the constants are flattened modulo, if any.
    pub fn defining_modulus(&self) -> Option<&GBFVPlaintextModulus> {
        self.defining_modulus.as_ref()
    }

    /// The diagonals in core's BSGS form: the baby steps, and per giant step its constants, each
    /// with its baby step, by the Galois elements of the schedule (see the type).
    pub fn transform(&self) -> &LinearTransformation<Vec<IBig>> {
        &self.transform
    }

    /// The Galois elements of the automorphisms its evaluation at ciphertexts of degree `n`
    /// applies, other than the identity, increasing: its baby and giant steps reduced at the
    /// order `2 n` of that ring ([`galois_at`](poulpy_core::layouts::galois_at)), as core looks
    /// their keys up, so `(-1)^c (5^j mod 2 n)` and `-1` for `X -> X^-1`. These are the
    /// automorphism keys it needs.
    pub fn galois_elements(&self, n: Degree) -> Vec<i64> {
        Self::transform_galois_elements(&self.transform, n)
    }

    /// [`Self::galois_elements`] of the schedule `transform`, which the prepared map shares.
    pub(crate) fn transform_galois_elements<T>(transform: &LinearTransformation<T>, n: Degree) -> Vec<i64> {
        transform.galois_elements(Standard::CYCLOTOMIC_ORDER_FACTOR * n.as_usize() as i64)
    }
}

/// The degrees, moduli and schedule sizes; the constants are not printed.
impl fmt::Debug for GBFVLinearTransformation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVLinearTransformation")
            .field("n", &self.n)
            .field("dim", &self.dim)
            .field("modulus", &self.modulus)
            .field(
                "defining_modulus_n",
                &self.defining_modulus.as_ref().map(GBFVPlaintextModulus::n),
            )
            .field("baby_steps", &self.transform.baby_galois.len())
            .field("giant_steps", &self.transform.giant_steps.len())
            .field(
                "diagonals",
                &self.transform.giant_steps.iter().map(|gs| gs.diagonals.len()).sum::<usize>(),
            )
            .finish()
    }
}
