//! A slot-matrix linear map, prepared for its homomorphic evaluation.

use dashu_int::UBig;
use poulpy_core::{
    LinearTransformationPrepared,
    layouts::{Base2K, LinearTransformationPlan, TorusPrecision},
};
use poulpy_hal::layouts::Backend;

/// A [`GBFVLinearMap`](super::GBFVLinearMap) prepared on the backend for its evaluation at
/// ciphertexts of one `base2k`, of a degree its own divides, by
/// [`gbfv_linear_map_prepare_host`](crate::api::GBFVLinearMapOps::gbfv_linear_map_prepare_host).
///
/// Every constant, an integer polynomial `c` of the degree of the map, is stored on the torus
/// as `c 2^-k_c` in canonical digits, all at one width `k_c` ([`Self::width`]) that holds the
/// widest of them, and prepared as a right operand of core's BSGS evaluation, in the schedule of
/// the map ([`Self::transform`]). A product at the offset `k_c` multiplies a ciphertext by `c`
/// exactly, so the evaluation computes the integer linear combination of automorphic images
/// that the map stands for, with no scaling.
pub struct GBFVLinearMapPrepared<BE: Backend> {
    pub(crate) n: usize,
    pub(crate) dim: usize,
    pub(crate) modulus: UBig,
    pub(crate) base2k: Base2K,
    pub(crate) width: TorusPrecision,
    pub(crate) transform: LinearTransformationPrepared<BE>,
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

    /// The prepared diagonals, in the BSGS schedule of the map: rotation `r` is the automorphism
    /// `X -> X^(sign(r) 5^|r|)`, as [`hypercube_rotation`](poulpy_core::layouts::hypercube_rotation)
    /// numbers them.
    pub fn transform(&self) -> &LinearTransformationPrepared<BE> {
        &self.transform
    }

    /// The baby rotations, the identity `0` first, then increasing: those the baby-step cache
    /// holds.
    pub fn baby_steps(&self) -> Vec<i64> {
        self.plan().baby_steps
    }

    /// The giant rotations, increasing.
    pub(crate) fn giant_steps(&self) -> Vec<i64> {
        self.plan().giant_steps
    }

    /// The schedule of the evaluation: the baby rotations, one key each, and the giant ones.
    pub(crate) fn plan(&self) -> LinearTransformationPlan {
        let mut plan: LinearTransformationPlan = self.transform.index();
        plan.baby_steps.retain(|&b| b != 0);
        plan.baby_steps.insert(0, 0);
        plan
    }

    /// The Galois elements of the automorphisms its evaluation at ciphertexts of degree `ring_n`
    /// applies: those of [`GBFVLinearMap::galois_elements`](super::GBFVLinearMap::galois_elements).
    pub fn galois_elements(&self, ring_n: usize) -> Vec<i64> {
        self.transform.galois_elements(2 * ring_n as i64)
    }
}
