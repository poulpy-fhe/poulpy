//! A slot-matrix linear map, precomputed for its evaluation by automorphisms.

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::LinearTransformation;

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
/// The automorphisms by powers of 5 are cyclic, and core's BSGS schedule covers them: rotation
/// `r` is the automorphism `X -> X^(5^r)`. The diagonals with `i = 0` form the
/// [`Self::plus`] transform; those with `i = 1`, as `sigma_(-5^j) = sigma_(-1) sigma_(5^j)` and
/// automorphisms commute, contribute `sigma_(-1)(sum_j sigma_(-1)(diag) * sigma_(5^j)(v))`: the
/// [`Self::minus`] transform, whose result takes one more automorphism `X -> X^-1`. Both share
/// one schedule, so they read the same baby rotations.
///
/// Each constant, for baby rotation `b` and giant rotation `g` of a diagonal `e = +-5^(b + g)`,
/// is Magma's `sigma_g^-1(Flatten(c_e, sigma_e(dm)))`, computed as
/// `sigma_(5^b)(Flatten(sigma_e^-1(c_e), dm))`: `c_e` the diagonal encoded at degree `n` and
/// multiplied by the folding constant, `dm` the defining modulus, or the centered residue
/// modulo `p^e` without one. Its coefficients are the integer polynomial a giant step
/// multiplies by.
pub struct GBFVLinearMap {
    pub(crate) n: usize,
    pub(crate) dim: usize,
    pub(crate) modulus: UBig,
    pub(crate) defining_modulus: Option<GBFVPlaintextModulus>,
    pub(crate) plus: Option<LinearTransformation<Vec<IBig>>>,
    pub(crate) minus: Option<LinearTransformation<Vec<IBig>>>,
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

    /// The diagonals of the automorphisms `X -> X^(5^j)`, if any.
    pub fn plus(&self) -> Option<&LinearTransformation<Vec<IBig>>> {
        self.plus.as_ref()
    }

    /// The diagonals of the automorphisms `X -> X^(-5^j)`, conjugated by `X -> X^-1`, if any:
    /// its result takes the automorphism `X -> X^-1`.
    pub fn minus(&self) -> Option<&LinearTransformation<Vec<IBig>>> {
        self.minus.as_ref()
    }

    /// The Galois elements of the automorphisms its evaluation at ciphertexts of degree
    /// `ring_n` applies, other than the identity, in `[1, 2 ring_n)`, increasing: the baby and
    /// giant rotations `5^r` modulo `2 ring_n` of both transforms and `2 ring_n - 1` when
    /// [`Self::minus`] is present. These are the automorphism keys it needs.
    pub fn galois_elements(&self, ring_n: usize) -> Vec<i64> {
        let mut res: Vec<i64> = [&self.plus, &self.minus]
            .into_iter()
            .flatten()
            .flat_map(|lt| {
                lt.giant_steps
                    .iter()
                    .flat_map(|gs| gs.diagonals.iter().map(|d| d.baby).chain([gs.rot]))
                    .collect::<Vec<i64>>()
            })
            .filter(|&r| r != 0)
            .map(|r| five_pow(r, ring_n))
            .collect();
        if self.minus.is_some() {
            res.push(2 * ring_n as i64 - 1);
        }
        res.sort_unstable();
        res.dedup();
        res
    }
}

/// `5^r` modulo `2n`.
pub(crate) fn five_pow(r: i64, n: usize) -> i64 {
    let two_n: i64 = 2 * n as i64;
    (0..r).fold(1i64, |acc, _| acc * 5 % two_n)
}
