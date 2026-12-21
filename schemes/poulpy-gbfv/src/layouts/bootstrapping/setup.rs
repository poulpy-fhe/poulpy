//! The setup of GBFV bootstrapping: the material ring and field bootstrapping precompute,
//! without the keys.

use std::{collections::BTreeSet, fmt, sync::Arc};

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    GLWEPlaintextBytesOf,
    layouts::{Degree, GLWEInfos, GLWELayout, GLWEPlaintextLayout, GLWEToBackendMut, Parity, TorusPrecision},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Module, ScratchArena},
};

use crate::{
    api::{
        GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVLinearTransformationPreparedFactory, GBFVMulOps,
        GBFVPlaintextModulusPreparedFactory, GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory,
        GBFVRightOperandPreparedFactory, GBFVScaledTraceOps,
    },
    bootstrapping::{
        constants::{
            beta, beta_square, field_lut_scale_lifted, field_multiplier, field_multiplier_lifted, field_scale,
            ring_post_multiplier,
        },
        eval_map::{GBFVEvalMapRoots, defining_moduli, group_factors, precompute_stages},
        polynomial::{LutScale, LutSymmetry, lowest_digit_removal_polynomial, lut_polynomial},
    },
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBootstrappingModuli, GBFVBootstrappingModulus, GBFVLinearTransformation, GBFVLinearTransformationPrepared,
        GBFVModRaisePrepared, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextModulusPreparedLayout, GBFVPlaintextOwned, GBFVPolynomialPrepared, GBFVRightOperandPrepared,
        ScratchArenaTakeGBFVPlaintext, coeffs::upload_coeffs_host, layout_at, validation::check_scratch,
    },
    numerics::poly_centered,
    oep::GBFVEncodingImpl,
};

/// The variant of GBFV bootstrapping, with the parameters only it takes.
#[derive(Clone, PartialEq, Eq)]
pub enum GBFVBootstrappingVariant {
    /// Ring bootstrapping, eprint 2025/1104: digit extraction modulo `p^2` with the lowest digit
    /// removal polynomial, evaluated under the generator `t_sq` of `(t^2)` of the moduli
    /// ([`GBFVBootstrappingModuli::t_square`]).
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
    /// With `lifting`, SlotToCoeff runs modulo `p^2` instead of `p`: the input is a ciphertext
    /// under the generator `t_sq` of `(t^2)` of the moduli
    /// ([`GBFVBootstrappingModuli::t_square`]), whose slots, modulo `p^2`, may hold
    /// `m + aux v` for an overflow `v`, and the output is still `lut[m]` under `t`. The slots are
    /// scaled by `round(p^2 / aux)`, so the overflow adds only about `|v| aux / (2 p)` to the
    /// input of the polynomial once the mod raise divides by `p`, but the caller accounts for it
    /// in the noise bound `B`. At this scale, near `p / aux`, an even table must satisfy
    /// `lut[m] = lut[aux - m]`, as the table `[0, 1]` of a reduction modulo 2 does.
    Field {
        /// The lookup table, its length the auxiliary modulus.
        lut: Vec<UBig>,
        /// The symmetry of the table.
        symmetry: LutSymmetry,
        /// Whether SlotToCoeff runs modulo `p^2`, on inputs under `t_sq`.
        lifting: bool,
    },
}

impl GBFVBootstrappingVariant {
    /// Whether this is field bootstrapping with `lifting`.
    pub fn is_lifted(&self) -> bool {
        matches!(self, Self::Field { lifting: true, .. })
    }

    /// The modulus the input of the bootstrapping records: `t_sq` for lifted field
    /// bootstrapping, `t` otherwise.
    pub fn input_modulus(&self) -> GBFVBootstrappingModulus {
        if self.is_lifted() {
            GBFVBootstrappingModulus::TSquare
        } else {
            GBFVBootstrappingModulus::T
        }
    }

    /// The modulus the SlotToCoeff stages before the mod raise run under: `p^2` for lifted field
    /// bootstrapping, `p` otherwise.
    pub fn slot_to_coeff_modulus(&self) -> GBFVBootstrappingModulus {
        if self.is_lifted() {
            GBFVBootstrappingModulus::PSquare
        } else {
            GBFVBootstrappingModulus::P
        }
    }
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

/// The parameters of [`GBFVBootstrappingSetup`] other than the secret and `t`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GBFVBootstrappingParams {
    /// The degree of the subring bootstrapping works in, half its conductor: a power of two
    /// at least the degree of `t` and at most the encoder's. It has `dim / t.n()` slots.
    pub dim: usize,
    /// The SlotToCoeff group sizes, in evaluation order (see
    /// `group_factors`).
    pub stc_decomposition: Vec<usize>,
    /// The CoeffToSlot group sizes, in evaluation order.
    pub cts_decomposition: Vec<usize>,
    /// The bound `B` of the noise the digit extraction removes, `[-B, B]`.
    pub noise_bound: usize,
    /// The Hamming weight of the sparse secret of the encapsulation keys:
    /// [`generate_keys`](GBFVBootstrappingSetup::generate_keys) samples it at this weight.
    pub sparse_hamming_weight: usize,
    /// The variant and its own parameters.
    pub variant: GBFVBootstrappingVariant,
}

/// A precision schedule for bootstrapping, the torus counterpart of the modulus switches of a
/// leveled scheme: the precision each step writes its result at, below the precision `k` of the
/// ciphertexts the setup is prepared for, which the mod raise and the scaled trace keep.
///
/// A ciphertext keeps its noise budget at any precision above its noise plus the rounding of a
/// switch, about `2^-k` times the norm of the secret, and every operation on fewer limbs costs
/// less, a key switch included: it reads fewer limbs and gadget digits of the same keys. Each
/// precision is therefore best set a few bits above the noise of the step's result, which grows
/// from the mod raise on. [`GBFVBootstrappingSetup::prepare`] takes a schedule:
/// [`GBFVBootstrappingSetup::full_levels`], every step at the precision `k` with no drop, or one
/// [`GBFVBootstrappingSetup::calibrate_levels`] measures during the precomputation from the setup
/// prepared on the full schedule, or any schedule of the caller's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GBFVBootstrappingLevels {
    /// The precision of the sparse ciphertext of the mod raise, of modulus `2^sparse_k`: it
    /// must exceed `log2(M)`, `M` the modulus the mod raise rounds to, with
    /// the margin of the error of the sparse ciphertext, and the `dense_to_sparse` key covers it.
    pub sparse_k: TorusPrecision,
    /// The precision the input is switched down to first, at which the SlotToCoeff stages
    /// before the mod raise run: the switch to `2^sparse_k`, moved before them. The mod
    /// raise reads only `sparse_k` bits of its input.
    pub leading_k: TorusPrecision,
    /// The precision of the output of each CoeffToSlot stage, in evaluation order.
    pub cts_k: Vec<TorusPrecision>,
    /// The precision the polynomial is evaluated at, which it is prepared for.
    pub poly_k: TorusPrecision,
    /// The precision the polynomial evaluation drops per ciphertext product
    /// ([`GBFVPolynomialPrepared::set_level_drop`]).
    pub poly_level_drop: TorusPrecision,
    /// The precision of the output of each deferred SlotToCoeff stage of ring bootstrapping, in
    /// evaluation order; the last one writes the destination at its own precision.
    pub deferred_k: Vec<TorusPrecision>,
}

/// The polynomial of the digit extraction, on the host: `el f(x)`, `f` of integer coefficients,
/// evaluated under one of the bootstrapping moduli.
#[derive(Clone, PartialEq, Eq)]
pub struct GBFVBootstrappingPolynomial {
    coeffs: Vec<IBig>,
    el: Option<Vec<IBig>>,
    parity: Parity,
    modulus: GBFVBootstrappingModulus,
}

/// The degrees and at most 16 coefficients of `f` and of `el`.
impl fmt::Debug for GBFVBootstrappingPolynomial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVBootstrappingPolynomial")
            .field("coeffs_len", &self.coeffs.len())
            .field("coeffs", &&self.coeffs[..self.coeffs.len().min(16)])
            .field("el_len", &self.el.as_ref().map(Vec::len))
            .field("el", &self.el.as_ref().map(|el| &el[..el.len().min(16)]))
            .field("parity", &self.parity)
            .field("modulus", &self.modulus)
            .finish()
    }
}

impl GBFVBootstrappingPolynomial {
    /// The coefficients of `f`, lowest degree first, centered modulo the characteristic of the
    /// modulus: they stand for the same plaintexts under it.
    pub fn coeffs(&self) -> &[IBig] {
        &self.coeffs
    }

    /// The ring element `el` multiplying `f`, in the subring of `t`, or `None` for `1`.
    pub fn el(&self) -> Option<&[IBig]> {
        self.el.as_deref()
    }

    /// The parity of `f`, which the evaluation follows, computing only the powers of a baby step
    /// of that parity: odd for ring bootstrapping, whose digit removal polynomial is odd, and that
    /// of the table's `LutSymmetry` for field bootstrapping
    /// (full without one).
    pub fn parity(&self) -> Parity {
        self.parity
    }

    /// The modulus `f` is evaluated under: `t_sq` for ring bootstrapping, `t` for field
    /// bootstrapping.
    pub fn modulus(&self) -> GBFVBootstrappingModulus {
        self.modulus
    }

    /// The width of the plaintexts the preparation takes: the coefficients of `f` and of `el`
    /// fit in `pt_k - 2` bits.
    pub fn pt_k(&self) -> TorusPrecision {
        let bits: usize = self
            .coeffs
            .iter()
            .chain(self.el.iter().flatten())
            .map(|c| c.unsigned_abs().bit_len())
            .max()
            .unwrap_or(0);
        TorusPrecision((bits + 2) as u32)
    }
}

/// The precomputed material of ring and field bootstrapping, on the host, without the keys.
///
/// With `t` of degree `n_t`, the generator `t_sq` of `(t^2)` of the moduli
/// ([`GBFVBootstrappingModuli::t_square`]) and the `nb_slots = dim / n_t` slots of the subring
/// of degree `dim`, it holds:
/// - the SlotToCoeff and CoeffToSlot stages, in evaluation order: the factors of
///   `GBFVEvalMapRoots::gbfv_factors` grouped by the decompositions, each precomputed by
///   [`gbfv_linear_transformation_encode_host`](crate::api::GBFVLinearTransformationHostOps::gbfv_linear_transformation_encode_host)
///   at degree `dim` and flattened modulo its defining modulus (`defining_moduli`):
///   from `t` and `p`, and for the stages that run under `p^2`, the CoeffToSlot stages of ring
///   bootstrapping and the SlotToCoeff stages of lifted field bootstrapping, from `t_sq` and
///   `p^2`;
/// - the constants of `bootstrapping::constants` folded into
///   the stages: field bootstrapping folds `field_multiplier` (`field_multiplier_lifted` when
///   lifted) into the first SlotToCoeff stage
///   and `beta` into the last CoeffToSlot stage, ring bootstrapping `beta_sq = p^2 / t_sq`
///   (`beta_square`) into the
///   last CoeffToSlot stage. Without a stage to fold into (one slot, no factors), a constant is
///   left to the bootstrapping as [`Self::stc_multiplier`] or [`Self::cts_multiplier`];
/// - the polynomial of the digit extraction: for ring bootstrapping the lowest digit removal
///   polynomial of `lowest_digit_removal_polynomial` times `ring_post_multiplier`, evaluated
///   under `t_sq`; for field bootstrapping the lookup table polynomial of `lut_polynomial` at
///   the scale `field_scale` (`field_lut_scale_lifted` when lifted), evaluated under `t`;
/// - for ring bootstrapping without `stc_first`, the number of leading SlotToCoeff stages that
///   run at the end, [`Self::stc_deferred`].
///
/// [`Self::prepare`] uploads it for the ciphertexts of one layout into a
/// [`GBFVBootstrappingSetupPrepared`], and [`Self::galois_elements`] lists the automorphism
/// keys the bootstrapping needs.
pub struct GBFVBootstrappingSetup<BE: GBFVEncodingImpl> {
    moduli: Arc<GBFVBootstrappingModuli<BE>>,
    params: GBFVBootstrappingParams,
    nb_slots: usize,
    stc_maps: Vec<GBFVLinearTransformation>,
    cts_maps: Vec<GBFVLinearTransformation>,
    stc_deferred: usize,
    stc_multiplier: Option<Vec<IBig>>,
    cts_multiplier: Option<Vec<IBig>>,
    polynomial: GBFVBootstrappingPolynomial,
}

impl<BE: GBFVEncodingImpl> fmt::Debug for GBFVBootstrappingSetup<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVBootstrappingSetup")
            .field("moduli", &self.moduli)
            .field("params", &self.params)
            .field("nb_slots", &self.nb_slots)
            .field("stc_stages", &self.stc_maps.len())
            .field("cts_stages", &self.cts_maps.len())
            .field("stc_deferred", &self.stc_deferred)
            .finish_non_exhaustive()
    }
}

impl<BE: GBFVEncodingImpl<ZnxWord = i64>> GBFVBootstrappingSetup<BE> {
    /// Standard-arena bytes of [`Self::new`]: the precomputation of a stage at degree
    /// `params.dim`.
    pub fn new_tmp_bytes(module: &Module<BE>, moduli: &GBFVBootstrappingModuli<BE>, params: &GBFVBootstrappingParams) -> usize
    where
        Module<BE>: GBFVLinearTransformationHostOps<BE>,
    {
        module.gbfv_linear_transformation_encode_host_tmp_bytes(params.dim, moduli.encoder())
    }

    /// Precomputes the bootstrapping material of the moduli `moduli`, built from `t`, for the
    /// parameters `params` (see the type).
    ///
    /// # Errors
    ///
    /// When `params.dim` is not a power of two between the degree of `t` and the encoder's
    /// degree; when `t` is not a prime of degree one; when a decomposition has a zero size or
    /// sizes that do not add up to the number of factors, `log2(nb_slots) +
    /// log2(min(nb_slots, dim / nb_slots))` for `nb_slots >= 2` and none for one slot; when the
    /// noise intervals overlap, `2B + 1 > p` for ring bootstrapping or `2B + 1 > floor(p /
    /// lut.len())` for field bootstrapping (`round(p^2 / lut.len()) / p` when lifted), refused
    /// before any computation; when the lookup table has fewer than two or more than `p` entries,
    /// or, under a symmetry, its interpolation points conflict; for ring and lifted field
    /// bootstrapping, when the generator `t_sq` of `(t^2)` lives in a ring of degree above `dim`;
    /// and when `scratch` is below [`Self::new_tmp_bytes`].
    pub fn new(
        module: &Module<BE>,
        moduli: Arc<GBFVBootstrappingModuli<BE>>,
        params: GBFVBootstrappingParams,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<Self>
    where
        Module<BE>: GBFVLinearTransformationHostOps<BE>,
    {
        const OP: &str = "gbfv bootstrapping setup";
        let encoder = moduli.encoder();
        let t: &GBFVPlaintextModulus = moduli.t();
        let dim: usize = params.dim;
        ensure!(
            dim.is_power_of_two() && t.n() <= dim && dim <= encoder.n(),
            "{OP}: the dimension must be a power of two between the degree of t and the encoder's degree"
        );
        let nb_slots: usize = dim / t.n();
        let p: &UBig = encoder.characteristic();

        // The constants folded into the stages, first SlotToCoeff and last CoeffToSlot, and the
        // polynomial of the digit extraction.
        let (stc_folding, cts_folding, polynomial) = match &params.variant {
            GBFVBootstrappingVariant::Ring { .. } => {
                let p_square: UBig = p * p;
                let f: Vec<UBig> = lowest_digit_removal_polynomial(p, params.noise_bound)?;
                let coeffs: Vec<IBig> = poly_centered(&f, &p_square);
                // The digit removal polynomial is odd, so the evaluation computes only the odd
                // powers of a baby step and the factors they are made of.
                ensure!(
                    coeffs.iter().step_by(2).all(|c| *c == IBig::ZERO),
                    "{OP}: the digit removal polynomial is not odd"
                );
                let t_square: &GBFVPlaintextModulus = moduli.t_square();
                ensure!(
                    t_square.n() <= dim,
                    "{OP}: the generator of (t^2) must live in the subring of degree dim"
                );
                let polynomial = GBFVBootstrappingPolynomial {
                    coeffs,
                    el: Some(ring_post_multiplier(t, t_square, dim, nb_slots)?),
                    parity: Parity::Odd,
                    modulus: GBFVBootstrappingModulus::TSquare,
                };
                (None, Some(beta_square(t, t_square)?), polynomial)
            }
            GBFVBootstrappingVariant::Field { lut, symmetry, lifting } => {
                let auxiliary_modulus: UBig = UBig::from(lut.len());
                let t_square: &GBFVPlaintextModulus = moduli.t_square();
                if *lifting {
                    ensure!(
                        t_square.n() <= dim,
                        "{OP}: the generator of (t^2) must live in the subring of degree dim"
                    );
                }
                let scale: LutScale = if *lifting {
                    field_lut_scale_lifted(t, &auxiliary_modulus)?
                } else {
                    LutScale::integer(field_scale(t, &auxiliary_modulus)?)
                };
                let f: Vec<UBig> = lut_polynomial(p, params.noise_bound, &scale, lut, *symmetry)?;
                // The table's symmetry, which the interpolation imposes, is the polynomial's
                // parity: the evaluation computes only the powers of that parity.
                let polynomial = GBFVBootstrappingPolynomial {
                    coeffs: poly_centered(&f, p),
                    el: None,
                    parity: match symmetry {
                        LutSymmetry::None => Parity::Full,
                        LutSymmetry::Odd => Parity::Odd,
                        LutSymmetry::Even => Parity::Even,
                    },
                    modulus: GBFVBootstrappingModulus::T,
                };
                let multiplier: Vec<IBig> = if *lifting {
                    field_multiplier_lifted(t, t_square, dim, nb_slots, &auxiliary_modulus)?
                } else {
                    field_multiplier(t, dim, nb_slots, &auxiliary_modulus)?
                };
                (Some(multiplier), Some(beta(t)?), polynomial)
            }
        };

        // The stages and their defining moduli; the CoeffToSlot stages of ring bootstrapping and
        // the SlotToCoeff stages of lifted field bootstrapping run under `p^2`, so theirs start
        // from `t_sq` and end at `p^2`.
        let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::from_encoder(encoder);
        let stc_groups: Vec<GBFVSparseMatrix> =
            group_factors(&roots.gbfv_factors(dim, nb_slots, true)?, &params.stc_decomposition)?;
        let cts_groups: Vec<GBFVSparseMatrix> =
            group_factors(&roots.gbfv_factors(dim, nb_slots, false)?, &params.cts_decomposition)?;
        let stc_moduli = defining_moduli(
            moduli.get(params.variant.input_modulus()),
            moduli.get(params.variant.slot_to_coeff_modulus()),
            dim,
            nb_slots,
            &params.stc_decomposition,
            true,
        )?;
        let (cts_base, cts_all_slots) = match params.variant {
            GBFVBootstrappingVariant::Ring { .. } => (moduli.t_square(), moduli.p_square()),
            GBFVBootstrappingVariant::Field { .. } => (moduli.t(), moduli.p()),
        };
        let cts_moduli = defining_moduli(cts_base, cts_all_slots, dim, nb_slots, &params.cts_decomposition, false)?;
        check_scratch(OP, Self::new_tmp_bytes(module, &moduli, &params), scratch.available())?;

        let stc_maps: Vec<GBFVLinearTransformation> = precompute_stages(
            module,
            &moduli,
            &stc_groups,
            &stc_moduli,
            dim,
            stc_folding.as_deref(),
            None,
            scratch,
        )?;
        let cts_maps: Vec<GBFVLinearTransformation> = precompute_stages(
            module,
            &moduli,
            &cts_groups,
            &cts_moduli,
            dim,
            None,
            cts_folding.as_deref(),
            scratch,
        )?;

        // Without `stc_first`, the leading SlotToCoeff stages whose factors together keep the
        // information in place run at the end.
        let log_nb_slots: usize = nb_slots.trailing_zeros() as usize;
        let stc_deferred: usize = match params.variant {
            GBFVBootstrappingVariant::Ring { stc_first: false } => params
                .stc_decomposition
                .iter()
                .scan(0usize, |sum, &size| {
                    *sum += size;
                    Some(*sum)
                })
                .take_while(|&sum| sum <= log_nb_slots)
                .count(),
            _ => 0,
        };

        Ok(Self {
            stc_multiplier: stc_folding.filter(|_| stc_maps.is_empty()),
            cts_multiplier: cts_folding.filter(|_| cts_maps.is_empty()),
            moduli,
            params,
            nb_slots,
            stc_maps,
            cts_maps,
            stc_deferred,
            polynomial,
        })
    }
}

impl<BE: GBFVEncodingImpl> GBFVBootstrappingSetup<BE> {
    /// The plaintext moduli and their batch encoder.
    pub fn moduli(&self) -> &Arc<GBFVBootstrappingModuli<BE>> {
        &self.moduli
    }

    /// The parameters.
    pub fn params(&self) -> &GBFVBootstrappingParams {
        &self.params
    }

    /// The number of slots, `dim / t.n()`.
    pub fn nb_slots(&self) -> usize {
        self.nb_slots
    }

    /// The SlotToCoeff stages, in evaluation order.
    pub fn stc_maps(&self) -> &[GBFVLinearTransformation] {
        &self.stc_maps
    }

    /// The CoeffToSlot stages, in evaluation order.
    pub fn cts_maps(&self) -> &[GBFVLinearTransformation] {
        &self.cts_maps
    }

    /// The number of leading SlotToCoeff stages, in evaluation order, that run at the end,
    /// after the digit extraction: zero but for ring bootstrapping without `stc_first`.
    pub fn stc_deferred(&self) -> usize {
        self.stc_deferred
    }

    /// The constant multiplying the output of SlotToCoeff, when there is no stage to fold it
    /// into: the `field_multiplier` of field bootstrapping with one slot.
    pub fn stc_multiplier(&self) -> Option<&[IBig]> {
        self.stc_multiplier.as_deref()
    }

    /// The constant multiplying the output of CoeffToSlot, when there is no stage to fold it
    /// into: `beta` or `beta_square` with one slot.
    pub fn cts_multiplier(&self) -> Option<&[IBig]> {
        self.cts_multiplier.as_deref()
    }

    /// The polynomial of the digit extraction.
    pub fn polynomial(&self) -> &GBFVBootstrappingPolynomial {
        &self.polynomial
    }

    /// The schedule of every step at the precision `k`, with no drop, the sparse ciphertext of
    /// the mod raise at the precision `sparse_k`: the setup [`Self::calibrate_levels`]
    /// calibrates from, and the bootstrapping at full precision.
    pub fn full_levels(&self, k: TorusPrecision, sparse_k: TorusPrecision) -> GBFVBootstrappingLevels {
        GBFVBootstrappingLevels {
            sparse_k,
            leading_k: k,
            cts_k: vec![k; self.cts_maps.len()],
            poly_k: k,
            poly_level_drop: TorusPrecision(0),
            deferred_k: vec![k; self.stc_deferred],
        }
    }

    /// The Galois elements of the automorphism keys the bootstrapping of a degree-`n` ciphertext
    /// needs, increasing and without the identity: those of every stage and those of the scaled
    /// trace onto the subring of degree `nb_slots`.
    ///
    /// # Panics
    ///
    /// When `n` is not a power of two between `dim` and the module degree.
    pub fn galois_elements(&self, module: &Module<BE>, n: Degree) -> Vec<i64>
    where
        Module<BE>: GBFVScaledTraceOps<BE>,
    {
        let mut elements: BTreeSet<i64> = self
            .stc_maps
            .iter()
            .chain(&self.cts_maps)
            .flat_map(|map| map.galois_elements(n))
            .collect();
        elements.extend(module.gbfv_scaled_trace_galois_elements(n, Degree(self.nb_slots as u32)));
        elements.into_iter().collect()
    }

    /// The layout the plaintext modulus of the polynomial is prepared at for the ciphertexts of
    /// the layout of `ct_infos`: for the plaintexts of [`GBFVBootstrappingPolynomial::pt_k`]
    /// bits in whole digits of `base2k`, the width `el` is encoded at.
    fn polynomial_ptxt_mod_layout<A: GLWEInfos>(&self, ct_infos: &A) -> GBFVPlaintextModulusPreparedLayout {
        let base2k: usize = ct_infos.base2k().as_usize().max(1);
        let pt_k: TorusPrecision = TorusPrecision(self.polynomial.pt_k().as_usize().next_multiple_of(base2k) as u32);
        self.moduli.get(self.polynomial.modulus).prepared_layout(ct_infos, pt_k)
    }

    /// The constants left unfolded, each with the modulus of the ciphertexts it multiplies:
    /// the SlotToCoeff multiplier under `p`, or `p^2` for lifted field bootstrapping, the
    /// CoeffToSlot one under `p^2` for ring bootstrapping, whose CoeffToSlot runs under `p^2`,
    /// and under `p` for field bootstrapping.
    fn unfolded(&self) -> [(Option<&[IBig]>, GBFVBootstrappingModulus); 2] {
        let cts: GBFVBootstrappingModulus = match self.params.variant {
            GBFVBootstrappingVariant::Ring { .. } => GBFVBootstrappingModulus::PSquare,
            GBFVBootstrappingVariant::Field { .. } => GBFVBootstrappingModulus::P,
        };
        [
            (self.stc_multiplier.as_deref(), self.params.variant.slot_to_coeff_modulus()),
            (self.cts_multiplier.as_deref(), cts),
        ]
    }

    /// The layouts a constant is prepared at as a multiplier of the ciphertexts of the layout of
    /// `ct_infos` under `which`: the plaintext modulus, prepared for plaintexts of the width of
    /// the constant in whole digits, and the plaintext holding the constant, at its degree.
    fn multiplier_layouts<A: GLWEInfos>(
        &self,
        which: GBFVBootstrappingModulus,
        constant: &[IBig],
        ct_infos: &A,
    ) -> (GBFVPlaintextModulusPreparedLayout, GLWEPlaintextLayout) {
        let base2k: usize = ct_infos.base2k().as_usize().max(1);
        let bits: usize = constant.iter().map(|c| c.unsigned_abs().bit_len()).max().unwrap_or(0) + 2;
        let pt_k: TorusPrecision = TorusPrecision(bits.next_multiple_of(base2k) as u32);
        (
            self.moduli.get(which).prepared_layout(ct_infos, pt_k),
            GLWEPlaintextLayout {
                n: Degree(constant.len() as u32),
                base2k: ct_infos.base2k(),
                k: TorusPrecision(bits as u32),
            },
        )
    }
}

impl<BE> GBFVBootstrappingSetup<BE>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationOps<BE>
        + GBFVLinearTransformationPreparedFactory<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVRightOperandPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>
        + GBFVScaledTraceOps<BE>
        + ModuleN,
{
    /// Scratch of [`Self::prepare`] for the ciphertexts of the layout of `ct_infos` and the
    /// schedule `levels`: the largest of the preparations of the stages, of the plaintext modulus
    /// of the polynomial at the precision `levels.poly_k`, of the polynomial, and of the plaintext
    /// modulus and the multiplier of each unfolded constant, each sized from the layouts they are
    /// prepared at, the plaintext of `el` or of a constant carved beside the preparation reading
    /// it.
    pub fn prepare_tmp_bytes<A: GLWEInfos>(&self, module: &Module<BE>, ct_infos: &A, levels: &GBFVBootstrappingLevels) -> usize {
        let layout: GBFVPlaintextModulusPreparedLayout = self.polynomial_ptxt_mod_layout(&layout_at(ct_infos, levels.poly_k));
        self.prepare_query(module, ct_infos, &layout)
            .max(self.multipliers_query(module, ct_infos))
    }

    /// The layout of the plaintext holding `el`, at its degree, carved beside the preparation of
    /// the polynomial.
    fn el_layout<A: GLWEInfos>(&self, ct_infos: &A) -> Option<GLWEPlaintextLayout> {
        self.polynomial.el.as_ref().map(|el| GLWEPlaintextLayout {
            n: Degree(el.len() as u32),
            base2k: ct_infos.base2k(),
            k: self.polynomial.pt_k(),
        })
    }

    /// The largest preparation of an unfolded constant: its plaintext modulus, then the
    /// constant as a multiplier through it, beside the plaintext holding the constant.
    fn multipliers_query<A: GLWEInfos>(&self, module: &Module<BE>, ct_infos: &A) -> usize {
        self.unfolded()
            .into_iter()
            .filter_map(|(constant, which)| constant.map(|c| (c, which)))
            .map(|(constant, which)| {
                let (ptxt_mod_layout, pt_layout) = self.multiplier_layouts(which, constant, ct_infos);
                let pt: usize = BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&pt_layout));
                module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&ptxt_mod_layout).max(
                    module
                        .gbfv_right_operand_prepare_tmp_bytes(&pt_layout, &ptxt_mod_layout)
                        .checked_add(pt)
                        .expect("gbfv bootstrapping setup preparation: scratch size overflows usize"),
                )
            })
            .max()
            .unwrap_or(0)
    }

    fn prepare_query<A: GLWEInfos>(
        &self,
        module: &Module<BE>,
        ct_infos: &A,
        layout: &GBFVPlaintextModulusPreparedLayout,
    ) -> usize {
        let el: usize = self
            .el_layout(ct_infos)
            .map_or(0, |el| BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&el)));
        self.stc_maps
            .iter()
            .chain(&self.cts_maps)
            .map(|map| module.gbfv_linear_transformation_prepare_host_tmp_bytes(map, ct_infos.base2k()))
            .fold(module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(layout), usize::max)
            .max(
                module
                    .gbfv_polynomial_prepare_host_tmp_bytes(&self.polynomial.coeffs, layout)
                    .checked_add(el)
                    .expect("gbfv bootstrapping setup preparation: scratch size overflows usize"),
            )
    }

    /// Prepares the setup for the ciphertexts of the layout of `ct_infos`, at its degree `N` and
    /// `base2k`, on the precision schedule `levels` (see [`GBFVBootstrappingLevels`]): the stages
    /// with
    /// [`gbfv_linear_transformation_prepare_host`](crate::api::GBFVLinearTransformationPreparedFactory::gbfv_linear_transformation_prepare_host),
    /// the modulus of the polynomial (`t_sq` or `t`) for that layout at the precision
    /// `levels.poly_k` and plaintexts of the width [`GBFVBootstrappingPolynomial::pt_k`] rounded up
    /// to whole digits, the polynomial with
    /// [`gbfv_polynomial_prepare_host`](crate::api::GBFVPolynomialPreparedFactory::gbfv_polynomial_prepare_host)
    /// and the drop `levels.poly_level_drop`, `el` at its degree, each unfolded constant as the
    /// multiplier of the ciphertexts under its modulus (see
    /// [`GBFVBootstrappingSetupPrepared::cts_multiplier`]), the mod raise
    /// (to `p^2` for ring bootstrapping, `p` for field bootstrapping) and the Galois elements of
    /// [`Self::galois_elements`].
    ///
    /// # Errors
    ///
    /// When `levels` has another number of CoeffToSlot or deferred SlotToCoeff stages than the
    /// setup or a precision of zero or above the precision `k` of `ct_infos`, `N` is not a power
    /// of two between `dim` and the module degree, `base2k` is zero, or `scratch` is below
    /// [`Self::prepare_tmp_bytes`].
    pub fn prepare<A: GLWEInfos>(
        &self,
        module: &Module<BE>,
        ct_infos: &A,
        levels: &GBFVBootstrappingLevels,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVBootstrappingSetupPrepared<BE>> {
        const OP: &str = "gbfv bootstrapping setup preparation";
        ensure!(
            levels.cts_k.len() == self.cts_maps.len() && levels.deferred_k.len() == self.stc_deferred,
            "{OP}: the schedule has another number of stages than the setup"
        );
        let k: TorusPrecision = ct_infos.k();
        ensure!(
            [levels.sparse_k, levels.leading_k, levels.poly_k]
                .iter()
                .chain(&levels.cts_k)
                .chain(&levels.deferred_k)
                .all(|&level| level.as_u32() > 0 && level <= k),
            "{OP}: every precision of the schedule must be positive and at most the ciphertexts'"
        );
        let (n, dim): (usize, usize) = (ct_infos.n().as_usize(), self.params.dim);
        ensure!(
            n.is_power_of_two() && dim <= n && n <= module.n(),
            "{OP}: the ciphertext degree must be a power of two between the dimension and the module degree"
        );
        ensure!(ct_infos.base2k().as_usize() > 0, "{OP}: the base2k must be positive");
        let layout: GBFVPlaintextModulusPreparedLayout = self.polynomial_ptxt_mod_layout(&layout_at(ct_infos, levels.poly_k));
        let mut ptxt_mod: GBFVPlaintextModulusPrepared<BE> = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&layout);
        check_scratch(
            OP,
            self.prepare_query(module, ct_infos, &layout)
                .max(self.multipliers_query(module, ct_infos)),
            scratch.available(),
        )?;

        module.gbfv_plaintext_modulus_prepare_host(&mut ptxt_mod, self.moduli.get(self.polynomial.modulus), scratch)?;
        let mut polynomial: GBFVPolynomialPrepared<BE> =
            module.gbfv_polynomial_prepared_alloc_from_infos(&self.polynomial.coeffs, self.polynomial.parity, &ptxt_mod);
        match (self.polynomial.el.as_deref(), self.el_layout(ct_infos)) {
            (Some(el), Some(layout)) => {
                let (mut pt, mut rest) = scratch
                    .borrow()
                    .take_gbfv_plaintext_scratch(layout.n, layout.base2k, layout.k);
                upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), el);
                module.gbfv_polynomial_prepare_host(&mut polynomial, &self.polynomial.coeffs, Some(&pt), &ptxt_mod, &mut rest)?;
            }
            _ => module.gbfv_polynomial_prepare_host(
                &mut polynomial,
                &self.polynomial.coeffs,
                None::<&GBFVPlaintextOwned<BE>>,
                &ptxt_mod,
                scratch,
            )?,
        }
        polynomial.set_level_drop(levels.poly_level_drop);
        let mut prepare_stages = |maps: &[GBFVLinearTransformation]| -> Result<Vec<GBFVLinearTransformationPrepared<BE>>> {
            maps.iter()
                .map(|map| {
                    let mut prepared: GBFVLinearTransformationPrepared<BE> =
                        module.gbfv_linear_transformation_prepared_alloc_from_infos(map, ct_infos.base2k());
                    module.gbfv_linear_transformation_prepare_host(&mut prepared, map, scratch)?;
                    Ok(prepared)
                })
                .collect()
        };
        let stc_maps: Vec<GBFVLinearTransformationPrepared<BE>> = prepare_stages(&self.stc_maps)?;
        let cts_maps: Vec<GBFVLinearTransformationPrepared<BE>> = prepare_stages(&self.cts_maps)?;
        let [stc_multiplier, cts_multiplier]: [Result<Option<GBFVRightOperandPrepared<BE>>>; 2] =
            self.unfolded().map(|(constant, which)| {
                constant
                    .map(|constant| {
                        let (ptxt_mod_layout, pt_layout) = self.multiplier_layouts(which, constant, ct_infos);
                        let mut ptxt_mod: GBFVPlaintextModulusPrepared<BE> =
                            module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod_layout);
                        module.gbfv_plaintext_modulus_prepare_host(&mut ptxt_mod, self.moduli.get(which), scratch)?;
                        let mut prepared: GBFVRightOperandPrepared<BE> =
                            module.gbfv_right_operand_prepared_alloc_from_infos(&ptxt_mod_layout);
                        let (mut pt, mut rest) =
                            scratch
                                .borrow()
                                .take_gbfv_plaintext_scratch(pt_layout.n, pt_layout.base2k, pt_layout.k);
                        upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), constant);
                        module.gbfv_right_operand_prepare(&mut prepared, &pt, &ptxt_mod, &mut rest)?;
                        Ok(prepared)
                    })
                    .transpose()
            });
        let (stc_multiplier, cts_multiplier) = (stc_multiplier?, cts_multiplier?);
        let mod_raise_modulus: &GBFVPlaintextModulus = match self.params.variant {
            GBFVBootstrappingVariant::Ring { .. } => self.moduli.p_square(),
            GBFVBootstrappingVariant::Field { .. } => self.moduli.p(),
        };

        Ok(GBFVBootstrappingSetupPrepared {
            moduli: self.moduli.clone(),
            params: self.params.clone(),
            nb_slots: self.nb_slots,
            mod_raise: GBFVModRaisePrepared::new_host(module, mod_raise_modulus, ct_infos.base2k(), ct_infos.k())?,
            stc_maps,
            cts_maps,
            stc_deferred: self.stc_deferred,
            stc_multiplier,
            cts_multiplier,
            polynomial,
            polynomial_ptxt_mod: ptxt_mod,
            galois_elements: self.galois_elements(module, ct_infos.n()),
            layout: ct_infos.glwe_layout(),
            levels: levels.clone(),
        })
    }
}

/// A [`GBFVBootstrappingSetup`] prepared for the ciphertexts of one layout: the stages, the
/// polynomial and its plaintext modulus on the backend, and the mod raise,
/// with the moduli, shared with the setup, and the Galois elements of the automorphism keys
/// the bootstrapping needs at that degree.
pub struct GBFVBootstrappingSetupPrepared<BE: GBFVEncodingImpl> {
    moduli: Arc<GBFVBootstrappingModuli<BE>>,
    params: GBFVBootstrappingParams,
    nb_slots: usize,
    mod_raise: GBFVModRaisePrepared<BE>,
    stc_maps: Vec<GBFVLinearTransformationPrepared<BE>>,
    cts_maps: Vec<GBFVLinearTransformationPrepared<BE>>,
    stc_deferred: usize,
    stc_multiplier: Option<GBFVRightOperandPrepared<BE>>,
    cts_multiplier: Option<GBFVRightOperandPrepared<BE>>,
    polynomial: GBFVPolynomialPrepared<BE>,
    polynomial_ptxt_mod: GBFVPlaintextModulusPrepared<BE>,
    galois_elements: Vec<i64>,
    layout: GLWELayout,
    levels: GBFVBootstrappingLevels,
}

impl<BE: GBFVEncodingImpl> fmt::Debug for GBFVBootstrappingSetupPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVBootstrappingSetupPrepared")
            .field("moduli", &self.moduli)
            .field("params", &self.params)
            .field("nb_slots", &self.nb_slots)
            .field("mod_raise", &self.mod_raise)
            .field("stc_stages", &self.stc_maps.len())
            .field("cts_stages", &self.cts_maps.len())
            .field("stc_deferred", &self.stc_deferred)
            .field("galois_elements", &self.galois_elements)
            .field("layout", &self.layout)
            .field("levels", &self.levels)
            .finish_non_exhaustive()
    }
}

impl<BE: GBFVEncodingImpl> GBFVBootstrappingSetupPrepared<BE> {
    /// The plaintext moduli and their batch encoder.
    pub fn moduli(&self) -> &Arc<GBFVBootstrappingModuli<BE>> {
        &self.moduli
    }

    /// The parameters.
    pub fn params(&self) -> &GBFVBootstrappingParams {
        &self.params
    }

    /// The layout of the ciphertexts the setup is prepared for, at whose precision the mod
    /// raise and the scaled trace run.
    pub fn layout(&self) -> &GLWELayout {
        &self.layout
    }

    /// The precision schedule of the bootstrapping, the one [`GBFVBootstrappingSetup::prepare`]
    /// took.
    pub fn levels(&self) -> &GBFVBootstrappingLevels {
        &self.levels
    }

    /// The number of slots, `dim / t.n()`.
    pub fn nb_slots(&self) -> usize {
        self.nb_slots
    }

    /// The mod raise, to `p^2` for ring bootstrapping, `p` for field
    /// bootstrapping.
    pub fn mod_raise(&self) -> &GBFVModRaisePrepared<BE> {
        &self.mod_raise
    }

    /// The prepared SlotToCoeff stages, in evaluation order.
    pub fn stc_maps(&self) -> &[GBFVLinearTransformationPrepared<BE>] {
        &self.stc_maps
    }

    /// The prepared CoeffToSlot stages, in evaluation order.
    pub fn cts_maps(&self) -> &[GBFVLinearTransformationPrepared<BE>] {
        &self.cts_maps
    }

    /// See [`GBFVBootstrappingSetup::stc_deferred`].
    pub fn stc_deferred(&self) -> usize {
        self.stc_deferred
    }

    /// [`GBFVBootstrappingSetup::stc_multiplier`] prepared as the multiplier of the ciphertexts
    /// under `p`, multiplied in after SlotToCoeff when there is no stage to fold it into.
    pub fn stc_multiplier(&self) -> Option<&GBFVRightOperandPrepared<BE>> {
        self.stc_multiplier.as_ref()
    }

    /// [`GBFVBootstrappingSetup::cts_multiplier`] prepared as the multiplier of the ciphertexts
    /// under `p^2` (ring bootstrapping) or `p` (field bootstrapping), multiplied in after
    /// CoeffToSlot when there is no stage to fold it into.
    pub fn cts_multiplier(&self) -> Option<&GBFVRightOperandPrepared<BE>> {
        self.cts_multiplier.as_ref()
    }

    /// The prepared polynomial of the digit extraction.
    pub fn polynomial(&self) -> &GBFVPolynomialPrepared<BE> {
        &self.polynomial
    }

    /// The plaintext modulus the polynomial is evaluated under, `t_sq` or `t`, prepared for the
    /// layout of the setup, at the polynomial's precision of its schedule.
    pub fn polynomial_ptxt_mod(&self) -> &GBFVPlaintextModulusPrepared<BE> {
        &self.polynomial_ptxt_mod
    }

    /// The Galois elements of the automorphism keys the bootstrapping needs, increasing and
    /// without the identity (see [`GBFVBootstrappingSetup::galois_elements`]).
    pub fn galois_elements(&self) -> &[i64] {
        &self.galois_elements
    }
}

#[cfg(test)]
mod tests {
    use dashu_int::{IBig, UBig};
    use poulpy_core::layouts::Parity;

    use super::{GBFVBootstrappingPolynomial, GBFVBootstrappingVariant};
    use crate::{bootstrapping::LutSymmetry, layouts::GBFVBootstrappingModulus};

    /// The `Debug` of a lookup table and of a polynomial prints their lengths and at most 16 of
    /// their entries.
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
        let polynomial = GBFVBootstrappingPolynomial {
            coeffs: (0..40).map(IBig::from).collect(),
            el: Some(vec![IBig::from(7); 20]),
            parity: Parity::Full,
            modulus: GBFVBootstrappingModulus::T,
        };
        let printed: String = format!("{polynomial:?}");
        assert!(
            printed.contains("coeffs_len: 40") && printed.contains("el_len: Some(20)") && !printed.contains("16,"),
            "{printed}"
        );
    }
}
