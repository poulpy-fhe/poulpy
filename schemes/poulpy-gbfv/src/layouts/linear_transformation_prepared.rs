//! A slot-matrix linear transformation, prepared for its homomorphic evaluation.

use std::fmt;

use dashu_int::ops::{BitTest, UnsignedAbs};
use poulpy_core::{
    LinearTransformationPrepared,
    layouts::{
        Base2K, Degree, GLWEPlaintextLayout, LinearTransformationPlan, TorusPrecision, galois_is_identity, galois_of_rotation,
    },
};
use poulpy_hal::{api::CnvPVecAlloc, layouts::Backend};

use crate::layouts::GBFVLinearTransformation;

/// A [`GBFVLinearTransformation`](super::GBFVLinearTransformation) prepared on the backend for its evaluation at
/// ciphertexts of one `base2k`, of a degree its own divides, by
/// [`gbfv_linear_transformation_prepare_host`](crate::api::GBFVLinearTransformationPreparedFactory::gbfv_linear_transformation_prepare_host).
///
/// Every constant, an integer polynomial `c` of the degree of the map, is stored on the torus
/// as `c 2^-k_c` in canonical digits, all at one width `k_c` ([`Self::width`]) that holds the
/// widest of them, and prepared as a right operand of core's BSGS evaluation, in the schedule of
/// the map ([`Self::transform`]). A product at the offset `k_c` multiplies a ciphertext by `c`
/// exactly, so the evaluation computes the integer linear combination of automorphic images
/// that the map stands for, with no scaling.
pub struct GBFVLinearTransformationPrepared<BE: Backend> {
    pub(crate) n: usize,
    pub(crate) dim: usize,
    pub(crate) base2k: Base2K,
    pub(crate) width: TorusPrecision,
    pub(crate) transform: LinearTransformationPrepared<BE>,
    plan: LinearTransformationPlan,
}

/// The width every constant of `map` is stored at for `base2k`: the smallest multiple of
/// `base2k` above the bit length of the widest constant plus its sign, so `|c| < 2^(k_c - 1)`
/// fits the balanced digits.
pub(crate) fn constant_width(map: &GBFVLinearTransformation, base2k: Base2K) -> TorusPrecision {
    let bits: usize = map
        .transform()
        .giant_steps
        .iter()
        .flat_map(|gs| gs.diagonals.iter())
        .flat_map(|d| d.plaintext.iter().map(|c| c.unsigned_abs().bit_len()))
        .max()
        .unwrap_or(0);
    TorusPrecision((bits + 1).next_multiple_of(base2k.as_usize()) as u32)
}

/// The layout of the constants of `map` at `base2k`.
pub(crate) fn constant_layout(map: &GBFVLinearTransformation, base2k: Base2K) -> GLWEPlaintextLayout {
    GLWEPlaintextLayout {
        n: map.n().into(),
        base2k,
        k: constant_width(map, base2k),
    }
}

impl<BE: Backend> GBFVLinearTransformationPrepared<BE> {
    /// The prepared map of `map` for the ciphertexts of `base2k`, on the schedule of `map` and at
    /// the width of its widest constant; its constants are unspecified until prepared.
    pub(crate) fn alloc_from_infos<M>(module: &M, map: &GBFVLinearTransformation, base2k: Base2K) -> Self
    where
        M: CnvPVecAlloc<BE>,
    {
        assert!(base2k.as_usize() > 0, "gbfv linear transformation: base2k must be positive");
        let layout: GLWEPlaintextLayout = constant_layout(map, base2k);
        let index: LinearTransformationPlan = map.transform().index();
        let transform = LinearTransformationPrepared::<BE>::alloc_prepared_from_index(module, &index, &layout);
        // The baby-step cache holds the identity first.
        let mut plan: LinearTransformationPlan = index;
        plan.baby_galois.retain(|&b| !galois_is_identity(b));
        plan.baby_galois.insert(0, galois_of_rotation(0));
        Self {
            n: map.n(),
            dim: map.dim(),
            base2k,
            width: layout.k,
            transform,
            plan,
        }
    }

    /// The degree of the ring the constants live in; it divides the ciphertext degree.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The number of slots the matrix acts on.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The `base2k` of the constants, the ciphertexts' one.
    pub fn base2k(&self) -> Base2K {
        self.base2k
    }

    /// The width `k_c` every constant is stored at, `c 2^-k_c`: the offset of its products.
    pub fn width(&self) -> TorusPrecision {
        self.width
    }

    /// The prepared diagonals, in the schedule of
    /// [`GBFVLinearTransformation::transform`](super::GBFVLinearTransformation::transform).
    pub fn transform(&self) -> &LinearTransformationPrepared<BE> {
        &self.transform
    }

    /// The Galois elements of the baby steps, the identity first, then in core's order: those
    /// the baby-step cache holds.
    pub fn baby_galois(&self) -> &[i64] {
        &self.plan.baby_galois
    }

    /// The schedule of the evaluation, built once at allocation: the baby steps, one key each,
    /// and the giant ones.
    pub(crate) fn plan(&self) -> &LinearTransformationPlan {
        &self.plan
    }

    /// The Galois elements of the automorphisms its evaluation at ciphertexts of degree `n`
    /// applies: those of [`GBFVLinearTransformation::galois_elements`](super::GBFVLinearTransformation::galois_elements).
    pub fn galois_elements(&self, n: Degree) -> Vec<i64> {
        GBFVLinearTransformation::transform_galois_elements(&self.transform, n)
    }
}

/// The degrees, digit width, width of the constants and schedule sizes; the prepared constants
/// are opaque.
impl<BE: Backend> fmt::Debug for GBFVLinearTransformationPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVLinearTransformationPrepared")
            .field("n", &self.n)
            .field("dim", &self.dim)
            .field("base2k", &self.base2k.as_usize())
            .field("width", &self.width.as_usize())
            .field("baby_steps", &self.plan.baby_galois.len())
            .field("giant_steps", &self.plan.giant_galois.len())
            .finish()
    }
}
