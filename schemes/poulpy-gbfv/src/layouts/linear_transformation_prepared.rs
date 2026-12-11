//! A slot-matrix linear transformation, prepared for its homomorphic evaluation.

use std::fmt;

use dashu_int::{
    UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    LinearTransformationPrepared,
    layouts::{
        Base2K, Degree, GLWEPlaintextLayout, LinearTransformationPlan, TorusPrecision, galois_is_identity, galois_of_rotation,
    },
};
use poulpy_hal::{api::CnvPVecAlloc, layouts::Backend};

use crate::layouts::{GBFVLinearTransformation, coeffs::balanced_width};

/// A [`GBFVLinearTransformation`](super::GBFVLinearTransformation) prepared on the backend for its evaluation at
/// ciphertexts of one `base2k`, of a degree its own divides, by
/// [`gbfv_linear_transformation_prepare_host`](crate::api::GBFVLinearTransformationPreparedFactory::gbfv_linear_transformation_prepare_host).
///
/// Every constant, an integer polynomial `c` of the degree of the map, is stored on the torus
/// as `c 2^-k_c` in canonical digits, all at one width `k_c` ([`Self::width`]) that holds the
/// widest of them, and prepared as a right operand of core's BSGS evaluation, in the schedule of
/// the map ([`Self::transform`]). A product at the offset `k_c` multiplies a ciphertext by `c`
/// exactly, so the evaluation computes the integer linear combination of automorphic images
/// that the map stands for, with no scaling. It records the modulus `p^e` of the slots of the
/// map ([`Self::modulus`]): only a map of that modulus prepares into it.
pub struct GBFVLinearTransformationPrepared<BE: Backend> {
    pub(crate) n: usize,
    pub(crate) dim: usize,
    pub(crate) modulus: UBig,
    pub(crate) base2k: Base2K,
    pub(crate) width: TorusPrecision,
    pub(crate) transform: LinearTransformationPrepared<BE>,
    plan: LinearTransformationPlan,
}

/// The width every constant of `map` is stored at for `base2k`: the smallest multiple of
/// `base2k` holding the widest constant in balanced digits, two bits above its bit length.
pub(crate) fn constant_width(map: &GBFVLinearTransformation, base2k: Base2K) -> TorusPrecision {
    let bits: usize = map
        .transform()
        .giant_steps
        .iter()
        .flat_map(|gs| gs.diagonals.iter())
        .flat_map(|d| d.plaintext.iter().map(|c| c.unsigned_abs().bit_len()))
        .max()
        .unwrap_or(0);
    TorusPrecision(balanced_width(bits).next_multiple_of(base2k.as_usize()) as u32)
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
            modulus: map.modulus().clone(),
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

    /// The modulus `p^e` of the slots of the map, that of the encoder that built it.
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

/// The degrees, slot modulus, digit width, width of the constants and schedule sizes; the prepared constants
/// are opaque.
impl<BE: Backend> fmt::Debug for GBFVLinearTransformationPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVLinearTransformationPrepared")
            .field("n", &self.n)
            .field("dim", &self.dim)
            .field("modulus", &self.modulus)
            .field("base2k", &self.base2k.as_usize())
            .field("width", &self.width.as_usize())
            .field("baby_steps", &self.plan.baby_galois.len())
            .field("giant_steps", &self.plan.giant_galois.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use dashu_int::{IBig, UBig};
    use poulpy_core::{
        LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep,
        layouts::{BsgsRotations, GLWEPlaintextAlloc, GLWEToBackendMut, GLWEToBackendRef},
    };
    use poulpy_hal::layouts::{HostBytesBackend, Module};

    use super::*;
    use crate::layouts::coeffs::{download_coeffs_host, upload_coeffs_host};

    type BE = HostBytesBackend;

    /// A map of one identity diagonal of constant `c`, at degree 2.
    fn map_of(c: &[IBig]) -> GBFVLinearTransformation {
        GBFVLinearTransformation {
            n: c.len(),
            dim: 2,
            modulus: UBig::from(17u8),
            defining_modulus: None,
            transform: LinearTransformation {
                baby_galois: vec![galois_of_rotation(0)],
                giant_steps: vec![LinearTransformationGiantStep {
                    galois: galois_of_rotation(0),
                    diagonals: vec![LinearTransformationDiagonal {
                        baby_galois: galois_of_rotation(0),
                        plaintext: c.to_vec(),
                    }],
                }],
                rotations: BsgsRotations::PerRotation,
            },
        }
    }

    /// `+-(2^33 - 1)` at `base2k = 17`: `bits + 1` is two whole digits, whose balanced form tops
    /// out below the constant. The width of the constants holds them at every digit width.
    #[test]
    fn constant_width_holds_the_constants_in_balanced_digits() {
        let module: Module<BE> = Module::new(8);
        let value: i64 = (1 << 33) - 1;
        let constants: Vec<IBig> = vec![IBig::from(value), IBig::from(-value)];
        let map: GBFVLinearTransformation = map_of(&constants);
        for base2k in [17usize, 11, 2] {
            let mut pt = module.glwe_plaintext_alloc_from_infos(&constant_layout(&map, base2k.into()));
            upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), &constants);
            let (coeffs, _) = download_coeffs_host::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(&pt));
            assert_eq!(coeffs[..2], constants[..], "base2k={base2k}: a constant wraps");
        }
    }
}
