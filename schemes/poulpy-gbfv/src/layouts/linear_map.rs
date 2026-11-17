//! A slot-matrix linear map, precomputed for its evaluation by automorphisms.

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::LinearTransformation;
use poulpy_hal::layouts::galois_elements_from_rotations;

use super::GBFVPlaintextModulus;

/// A linear map `v -> M v` on the slots of a ring of degree `dim`, precomputed for its
/// evaluation by automorphisms in a ring of degree `n`.
///
/// The slots are in the natural order of the batch encoder: slot `k` sits at the exponent
/// `(-1)^(k mod 2) 5^(k div 2)`, its coordinate `(k mod 2, k div 2)`. An entry `M[r][c]` lies
/// on the generalized diagonal of the automorphism `X -> X^e` that moves slot `c` to slot `r`,
/// `e = (-1)^i 5^j` with `i = c_1 - r_1` modulo 2 and `j = c_2 - r_2` modulo `dim / 2`, so
/// `M v = sum_e diag_e * sigma_e(v)`, slot by slot.
///
/// The automorphisms are scheduled by Magma's baby-step giant-step split: the group of the
/// `(-1)^i 5^j`, `j` modulo `dim / 2`, is a hypercube of the powers `5^(2^k)` and `X -> X^-1`,
/// whose dimensions the diagonals need are split into baby and giant parts, so about as many
/// automorphisms of each are needed; a matrix whose diagonals the needed dimensions do not cover
/// takes the split of the whole group. The automorphisms are core's rotations: `r` is
/// `X -> X^(sign(r) 5^|r|)`, and `X -> X^-1` is `-n / 2`. See [`Self::transform`].
///
/// The constant of the diagonal `e`, for baby `b` and giant `g`, is Magma's
/// `sigma_g^-1(Flatten(c_e, sigma_e(dm)))`, computed as
/// `sigma_(g^-1 e)(Flatten(sigma_e^-1(c_e), dm))`: `c_e` the diagonal encoded at degree `n` and
/// multiplied by the folding constant, `dm` the defining modulus, or the centered residue
/// modulo `p^e` without one. Its coefficients are the integer polynomial a giant step
/// multiplies by, so the evaluation computes `sum_e c_e sigma_(g b)(v)`, `g b = e` up to the
/// powers `5^(dim / 2)`, which fix the periodic slots.
pub struct GBFVLinearMap {
    pub(crate) n: usize,
    pub(crate) dim: usize,
    pub(crate) modulus: UBig,
    pub(crate) defining_modulus: Option<GBFVPlaintextModulus>,
    pub(crate) transform: LinearTransformation<Vec<IBig>>,
}

impl GBFVLinearMap {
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

    /// The diagonals in core's BSGS form: the baby rotations, and per giant rotation its
    /// constants, each with its baby rotation; rotation `r` is the automorphism
    /// `X -> X^(sign(r) 5^|r|)` of degree [`Self::n`], `-n / 2` that of `X -> X^-1`.
    pub fn transform(&self) -> &LinearTransformation<Vec<IBig>> {
        &self.transform
    }

    /// The Galois elements of the automorphisms its evaluation applies, other than the identity,
    /// increasing: `sign(r) (5^|r| mod 2n)` for its non-zero baby and giant rotations `r`, as core
    /// looks their keys up, so `-1` for `X -> X^-1`. These are the automorphism keys it needs.
    pub fn galois_elements(&self) -> Vec<i64> {
        rotation_galois_elements(
            self.transform
                .giant_steps
                .iter()
                .flat_map(|gs| gs.diagonals.iter().map(|d| d.baby).chain([gs.rot])),
            self.n,
        )
    }
}

/// The Galois elements, as core looks their keys up at degree `n`, of the non-zero `rotations`,
/// increasing and distinct.
pub(crate) fn rotation_galois_elements(rotations: impl IntoIterator<Item = i64>, n: usize) -> Vec<i64> {
    galois_elements_from_rotations(rotations, 2 * n as i64)
}
