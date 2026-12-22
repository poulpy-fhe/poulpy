//! The plan of GBFV bootstrapping: every choice of how it runs.

use std::fmt;

use dashu_int::UBig;
use poulpy_core::layouts::TorusPrecision;

use crate::{
    bootstrapping::polynomial::LutSymmetry,
    layouts::{GBFVBootstrappingModulus, GBFVPlaintextModulus},
};

/// End-to-end parameterization of GBFV bootstrapping: every choice of how it runs is a setting of
/// this plan, which the steps of [`GBFVBootstrappingOps`](crate::api::GBFVBootstrappingOps)
/// follow.
///
/// [`GBFVBootstrappingContext::compile`](crate::layouts::GBFVBootstrappingContext::compile)
/// validates a plan and compiles it into the context that holds everything a bootstrapping needs
/// but its keys. [`GBFVBootstrappingPreset::plan`](crate::presets::GBFVBootstrappingPreset::plan)
/// gives the plan of a parameter set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GBFVBootstrappingPlan {
    /// The GBFV plaintext modulus `t` of the bootstrapped ciphertexts.
    pub t: GBFVPlaintextModulus,
    /// The generator `t_sq` of the ideal `(t^2)`, in the subring of degree `dim`; `None` for
    /// `t^2`. Ring and lifted field bootstrapping run under it: any generator `u t^2`, `u` a unit,
    /// defines the same plaintext ring and slots, while the noise of the operations under it grows
    /// with its size, so a short one, found offline, is best.
    pub t_square: Option<GBFVPlaintextModulus>,
    /// The variant and its own settings.
    pub variant: GBFVBootstrappingVariant,
    /// The degree of the subring bootstrapping works in, half its conductor: a power of two at
    /// least the degree of `t` and at most the module's. It has [`Self::nb_slots`] slots.
    pub dim: usize,
    /// The SlotToCoeff group sizes, in evaluation order (see `group_factors`).
    pub stc_decomposition: Vec<usize>,
    /// The CoeffToSlot group sizes, in evaluation order.
    pub cts_decomposition: Vec<usize>,
    /// The bound `B` of the noise the digit extraction removes, `[-B, B]`.
    pub noise_bound: usize,
    /// The Hamming weight of the sparse secret of the encapsulation keys, at which
    /// [`generate_keys`](crate::layouts::GBFVBootstrappingContext::generate_keys) samples it.
    pub sparse_hamming_weight: usize,
    /// The precision of the sparse ciphertext of the mod raise, of modulus `2^sparse_k`: it must
    /// exceed `log2(M)`, `M` the modulus the mod raise rounds to, with the margin of the error of
    /// the sparse ciphertext, and the `dense_to_sparse` key covers it.
    pub sparse_k: TorusPrecision,
    /// The precision schedule; `None` to run every step at the precision of the ciphertexts the
    /// context is prepared for, with no drop.
    pub levels: Option<GBFVBootstrappingLevels>,
}

/// The variant of GBFV bootstrapping, with the parameters only it takes.
#[derive(Clone, PartialEq, Eq)]
pub enum GBFVBootstrappingVariant {
    /// Ring bootstrapping, eprint 2025/1104: digit extraction modulo `p^2` with the lowest digit
    /// removal polynomial, evaluated under the generator `t_sq` of `(t^2)` of the plan
    /// ([`GBFVBootstrappingPlan::t_square`]).
    Ring {
        /// Whether every SlotToCoeff stage runs at the start. Otherwise
        /// the leading stages that keep the information in place (their factors together at
        /// most `log2(nb_slots)`) run at the end, after the digit extraction.
        stc_first: bool,
    },
    /// Field bootstrapping: digit extraction modulo `p` with a lookup table folded into the
    /// noise removal polynomial, evaluated under `t`. The slots of the message lie in
    /// `[0, lut.len())`, `lut.len()` the auxiliary modulus, and the bootstrapping maps `m` to
    /// `lut[m]`; the identity table removes the noise only.
    ///
    /// With `lifting`, the input is under the generator `t_sq` of `(t^2)` of the plan
    /// ([`GBFVBootstrappingPlan::t_square`]) and SlotToCoeff runs modulo `p^2`, as the lifted
    /// field bootstrapping of
    /// [`GBFVBootstrappingOps`](crate::api::GBFVBootstrappingOps#lifted-field-bootstrapping)
    /// describes.
    Field {
        /// The lookup table, its length the auxiliary modulus.
        lut: Vec<UBig>,
        /// The symmetry of the table.
        symmetry: LutSymmetry,
        /// Whether SlotToCoeff runs modulo `p^2`, on inputs under `t_sq`.
        lifting: bool,
    },
}

/// At most 16 entries of the lookup table, and its length.
impl fmt::Debug for GBFVBootstrappingVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ring { stc_first } => f.debug_struct("Ring").field("stc_first", stc_first).finish(),
            Self::Field { lut, symmetry, lifting } => f
                .debug_struct("Field")
                .field("lut_len", &lut.len())
                .field("lut", &&lut[..lut.len().min(16)])
                .field("symmetry", symmetry)
                .field("lifting", lifting)
                .finish(),
        }
    }
}

/// A precision schedule for bootstrapping, the torus counterpart of the modulus switches of a
/// leveled scheme: the precision each step writes its result at, below the precision `k` of the
/// ciphertexts the context is prepared for, which the mod raise and the scaled trace keep.
///
/// A ciphertext keeps its noise budget at any precision above its noise plus the rounding of a
/// switch, about `2^-k` times the norm of the secret, and every operation on fewer limbs costs
/// less, a key switch included: it reads fewer limbs and gadget digits of the same keys. Each
/// precision is therefore best set a few bits above the noise of the step's result, which grows
/// from the mod raise on.
/// [`calibrate_levels`](crate::layouts::GBFVBootstrappingContext::calibrate_levels) measures a
/// schedule during the precomputation, from the context prepared without one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GBFVBootstrappingLevels {
    /// The precision the input is switched down to first, at which the SlotToCoeff stages
    /// before the mod raise run: the switch to `2^sparse_k`, moved before them. The mod
    /// raise reads only `sparse_k` bits of its input.
    pub leading_k: TorusPrecision,
    /// The precision of the output of each CoeffToSlot stage, in evaluation order.
    pub cts_k: Vec<TorusPrecision>,
    /// The precision the polynomial is evaluated at, which it is prepared for.
    pub poly_k: TorusPrecision,
    /// The precision the polynomial evaluation drops per ciphertext product
    /// ([`GBFVPolynomialPrepared::set_level_drop`](crate::layouts::GBFVPolynomialPrepared::set_level_drop)).
    pub poly_level_drop: TorusPrecision,
    /// The precision of the output of each deferred SlotToCoeff stage of ring bootstrapping, in
    /// evaluation order; the last one writes the destination at its own precision.
    pub deferred_k: Vec<TorusPrecision>,
}

/// The modulus of the ciphertext at each stage of a bootstrapping, which the context reads its
/// constants, maps and switches from.
#[derive(Clone, Copy)]
pub(crate) struct GBFVBootstrappingStageModuli {
    /// Of the input.
    pub(crate) input: GBFVBootstrappingModulus,
    /// Of the SlotToCoeff stages, which the mod raise raises from.
    pub(crate) slot_to_coeff: GBFVBootstrappingModulus,
    /// Of the result of the mod raise, the scaled trace and the CoeffToSlot stages.
    pub(crate) raised: GBFVBootstrappingModulus,
    /// Of the polynomial.
    pub(crate) polynomial: GBFVBootstrappingModulus,
}

impl GBFVBootstrappingPlan {
    /// The number of slots, `dim / t.n()`.
    pub fn nb_slots(&self) -> usize {
        self.dim / self.t.n()
    }

    /// The number of leading SlotToCoeff stages, in evaluation order, that run at the end,
    /// after the digit extraction: zero but for ring bootstrapping without `stc_first`, whose
    /// leading stages of together at most `log2(nb_slots)` factors keep the information in place.
    pub fn stc_deferred(&self) -> usize {
        let log_nb_slots: usize = self.nb_slots().trailing_zeros() as usize;
        match self.variant {
            GBFVBootstrappingVariant::Ring { stc_first: false } => self
                .stc_decomposition
                .iter()
                .scan(0usize, |sum, &size| {
                    *sum += size;
                    Some(*sum)
                })
                .take_while(|&sum| sum <= log_nb_slots)
                .count(),
            _ => 0,
        }
    }

    /// The precision schedule for ciphertexts of the precision `k`: every step at `k` without one.
    pub(crate) fn levels_at(&self, k: TorusPrecision) -> GBFVBootstrappingLevels {
        self.levels.clone().unwrap_or_else(|| GBFVBootstrappingLevels {
            leading_k: k,
            cts_k: vec![k; self.cts_decomposition.len()],
            poly_k: k,
            poly_level_drop: TorusPrecision(0),
            deferred_k: vec![k; self.stc_deferred()],
        })
    }

    /// The modulus of each stage.
    pub(crate) fn stage_moduli(&self) -> GBFVBootstrappingStageModuli {
        use GBFVBootstrappingModulus::{P, PSquare, T, TSquare};
        let (input, slot_to_coeff, raised, polynomial) = match self.variant {
            GBFVBootstrappingVariant::Ring { .. } => (T, P, PSquare, TSquare),
            GBFVBootstrappingVariant::Field { lifting: false, .. } => (T, P, P, T),
            GBFVBootstrappingVariant::Field { lifting: true, .. } => (TSquare, PSquare, P, T),
        };
        GBFVBootstrappingStageModuli {
            input,
            slot_to_coeff,
            raised,
            polynomial,
        }
    }
}

#[cfg(test)]
mod tests {
    use dashu_int::UBig;

    use super::GBFVBootstrappingVariant;
    use crate::bootstrapping::LutSymmetry;

    /// The `Debug` of a lookup table prints its length and at most 16 of its entries.
    #[test]
    fn debug_is_bounded() {
        let variant = GBFVBootstrappingVariant::Field {
            lut: (0..100u32).map(UBig::from).collect(),
            symmetry: LutSymmetry::None,
            lifting: false,
        };
        let printed: String = format!("{variant:?}");
        assert!(
            printed.contains("lut_len: 100") && printed.contains("15]") && !printed.contains("16,"),
            "{printed}"
        );
    }
}
