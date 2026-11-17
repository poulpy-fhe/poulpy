//! A slot-matrix linear map, prepared for its homomorphic evaluation.

use std::collections::BTreeSet;

use dashu_int::UBig;
use poulpy_core::{
    LinearTransformationPrepared,
    layouts::{Base2K, LinearTransformationPlan, TorusPrecision},
};
use poulpy_hal::layouts::Backend;

use super::linear_map::five_pow;

/// A [`GBFVLinearMap`](super::GBFVLinearMap) prepared on the backend for its evaluation at
/// ciphertexts of one `base2k`, by
/// [`gbfv_linear_map_prepare_host`](crate::api::GBFVLinearMapOps::gbfv_linear_map_prepare_host).
///
/// Every constant, an integer polynomial `c` of the degree of the map, is stored on the torus
/// as `c 2^-k_c` in canonical digits, all at one width `k_c` ([`Self::width`]) that holds the
/// widest of them, and prepared as a right operand of core's BSGS evaluation, in the two
/// transforms of the map: [`Self::plus`], the diagonals of `X -> X^(5^j)`, and [`Self::minus`],
/// those of `X -> X^(-5^j)` conjugated by `X -> X^-1`. A product at the offset `k_c` multiplies a
/// ciphertext by `c` exactly, so the evaluation computes the integer linear combination of
/// automorphic images that the map stands for, with no scaling.
pub struct GBFVLinearMapPrepared<BE: Backend> {
    pub(crate) n: usize,
    pub(crate) dim: usize,
    pub(crate) modulus: UBig,
    pub(crate) base2k: Base2K,
    pub(crate) width: TorusPrecision,
    pub(crate) plus: Option<LinearTransformationPrepared<BE>>,
    pub(crate) minus: Option<LinearTransformationPrepared<BE>>,
}

impl<BE: Backend> GBFVLinearMapPrepared<BE> {
    /// The degree of the ring the constants live in; it divides the ciphertext degree.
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

    /// The `base2k` of the constants, the ciphertexts' one.
    pub fn base2k(&self) -> Base2K {
        self.base2k
    }

    /// The width `k_c` every constant is stored at, `c 2^-k_c`: the offset of its products.
    pub fn width(&self) -> TorusPrecision {
        self.width
    }

    /// The prepared diagonals of the automorphisms `X -> X^(5^j)`, if any.
    pub fn plus(&self) -> Option<&LinearTransformationPrepared<BE>> {
        self.plus.as_ref()
    }

    /// The prepared diagonals of the automorphisms `X -> X^(-5^j)`, conjugated by `X -> X^-1`,
    /// if any: its result takes the automorphism `X -> X^-1`.
    pub fn minus(&self) -> Option<&LinearTransformationPrepared<BE>> {
        self.minus.as_ref()
    }

    /// The baby rotations of both transforms, increasing: the baby-step cache of an evaluation
    /// holds them all, so the transforms share it.
    pub fn baby_steps(&self) -> Vec<i64> {
        [&self.plus, &self.minus]
            .into_iter()
            .flatten()
            .flat_map(|lt| lt.giant_steps.iter().flat_map(|gs| gs.diagonals.iter().map(|d| d.baby)))
            .chain([0])
            .collect::<BTreeSet<i64>>()
            .into_iter()
            .collect()
    }

    /// The giant rotations of both transforms, increasing.
    pub(crate) fn giant_steps(&self) -> Vec<i64> {
        [&self.plus, &self.minus]
            .into_iter()
            .flatten()
            .flat_map(|lt| lt.giant_steps.iter().map(|gs| gs.rot))
            .collect::<BTreeSet<i64>>()
            .into_iter()
            .collect()
    }

    /// The schedule of the shared baby-step cache: the baby rotations of both transforms, one
    /// key each.
    pub(crate) fn baby_plan(&self) -> LinearTransformationPlan {
        LinearTransformationPlan {
            baby_steps: self.baby_steps(),
            ..Default::default()
        }
    }

    /// The Galois elements of the automorphisms an evaluation at ciphertexts of degree
    /// `ring_n` applies, other than the identity, in `[1, 2 ring_n)`, increasing: the baby and
    /// giant rotations `5^r` modulo `2 ring_n` and, when [`Self::minus`] is present,
    /// `2 ring_n - 1`. These are the automorphism keys it needs.
    pub fn galois_elements(&self, ring_n: usize) -> Vec<i64> {
        let mut res: Vec<i64> = self
            .baby_steps()
            .into_iter()
            .chain(self.giant_steps())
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
