//! Parameter sets of GBFV bootstrapping ([`GBFVBootstrappingPreset`]).
//!
//! Every set validates its key layouts against core's security table
//! ([`GBFVBootstrappingPreset::keys_layout`]) and carries the precision schedules the library
//! calibrated for it, which its plans hold ([`GBFVBootstrappingPreset::plan`]): those of
//! [`calibrate_levels`](crate::layouts::GBFVBootstrappingContext::calibrate_levels) with its
//! defaults, two secrets at a tolerance of 1 bit, from the fixed source of the calibration tests,
//! with the lowest noise budget its secrets left without a schedule ([`GBFVBootstrappingPreset::worst_case_budget`]). The
//! leading precision of each schedule is the floor of the calibration, the whole limbs covering the
//! bits the mod raise reads.

use anyhow::{Context, Result, ensure};
use dashu_int::UBig;
use poulpy_core::{
    Distribution,
    layouts::{
        Dnum, GGLWELayout, GLWEAutomorphismKeyLayout, GLWELayout, GLWESwitchingKeyLayout, GLWETensorKeyLayout, Rank,
        TorusPrecision,
    },
    security::{SecretDescription, ValidateSecurity},
    sparse_rounding_failure_bits,
};

use poulpy_hal::layouts::{Module, Standard};

use crate::{
    bootstrapping::constants::field_lut_scale_lifted,
    layouts::{
        GBFVBootstrappingContextPrepared, GBFVBootstrappingKeysLayout, GBFVBootstrappingLevels, GBFVBootstrappingPlan,
        GBFVBootstrappingSecrets, GBFVBootstrappingVariant, GBFVPlaintextModulus, GBFVPlaintextModulusPreparedInfos,
    },
    oep::GBFVEncodingImpl,
};

/// The digit width of the ciphertexts and keys of [`GBFVBootstrappingPreset::N14_BASE2K_17`].
const BOOT_BASE2K: usize = 17;

/// The gadget digit width of the keys under the dense secret.
const BOOT_KEY_DIGIT: usize = 4 * BOOT_BASE2K;

/// A precision schedule in limbs of the set's `base2k` and a drop in bits, and the worst-case
/// budget its calibration measured without a schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PresetSchedule {
    leading: usize,
    cts: &'static [usize],
    poly: usize,
    drop: u32,
    deferred: &'static [usize],
    worst_case: f64,
}

/// A parameter set of GBFV bootstrapping: the ring, the plan of each variant ([`Self::plan`]), on
/// its calibrated precision schedule, the secrets, the layout of the ciphertexts and the gadgets of
/// the keys, each key with a guard of one of its digits or of the width `*_aux`.
///
/// The `N = 2^14` sets differ by their digit width: [`Self::N14_BASE2K_17`] serves every backend,
/// [`Self::N14_BASE2K_47`] a backend whose
/// [`Module::max_base2k_bounded`] at that degree reaches 47 bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GBFVBootstrappingPreset {
    name: &'static str,
    log_n: usize,
    /// `t = X^t_exponent - t_constant` in the ring of degree `2^log_n`.
    t_exponent: usize,
    t_constant: i64,
    dim: usize,
    stc_decomposition: &'static [usize],
    cts_decomposition: &'static [usize],
    noise_bound: usize,
    lifted_noise_bound: usize,
    dense_hamming_weight: usize,
    sparse_hamming_weight: usize,
    base2k: usize,
    k: usize,
    key_digit: usize,
    key_aux: usize,
    dnum: usize,
    tensor_digit: usize,
    tensor_aux: usize,
    sparse_k: usize,
    sparse_digit: usize,
    sparse_aux: usize,
    ring: PresetSchedule,
    field: PresetSchedule,
    field_lifted: PresetSchedule,
    secure: bool,
}

impl GBFVBootstrappingPreset {
    /// The whole ring of degree `2^14` under `t = X^2048 - 4`, on 17-bit digits, which every
    /// backend takes at this degree at a failure probability of `2^-128`. The sparse ciphertext
    /// of the mod raise is 50 bits wide, as the mod up to `p^2 ~ 2^32`
    /// multiplies its error, about `2^-42`, and its key takes digits narrower than its guard, so
    /// that their key-switch noise stays below that of digits as wide as it.
    pub const N14_BASE2K_17: Self = Self {
        name: "n14_base2k_17",
        log_n: 14,
        t_exponent: 1 << 11,
        t_constant: 4,
        dim: 1 << 14,
        stc_decomposition: &[5, 5, 4],
        cts_decomposition: &[4, 5, 5],
        noise_bound: 15,
        lifted_noise_bound: 16,
        dense_hamming_weight: 1024,
        sparse_hamming_weight: 32,
        base2k: BOOT_BASE2K,
        k: 19 * BOOT_BASE2K,
        key_digit: BOOT_KEY_DIGIT,
        key_aux: BOOT_KEY_DIGIT,
        dnum: 5,
        tensor_digit: BOOT_KEY_DIGIT,
        tensor_aux: BOOT_KEY_DIGIT,
        sparse_k: 50,
        sparse_digit: 10,
        sparse_aux: 12,
        ring: PresetSchedule {
            leading: 3,
            cts: &[17, 16, 16],
            poly: 16,
            drop: 14,
            deferred: &[9, 9],
            worst_case: 130.0,
        },
        field: PresetSchedule {
            leading: 3,
            cts: &[18, 17, 17],
            poly: 17,
            drop: 12,
            deferred: &[],
            worst_case: 169.8,
        },
        field_lifted: PresetSchedule {
            leading: 4,
            cts: &[18, 17, 17],
            poly: 17,
            drop: 12,
            deferred: &[],
            worst_case: 167.2,
        },
        secure: true,
    };

    /// [`Self::N14_BASE2K_17`] on 47-bit digits, which a backend takes at this degree when its
    /// [`Module::max_base2k_bounded`] reaches them: ciphertexts of
    /// 7 limbs instead of 19, keys of 7 digits of one limb and a tensor key of digits of one limb,
    /// the sparse ciphertext and its key unchanged, the widest the bound of the sparse secret
    /// allows. A bootstrapping leaves about the noise budget of [`Self::N14_BASE2K_17`], which
    /// tracks the precision `k`.
    pub const N14_BASE2K_47: Self = Self {
        name: "n14_base2k_47",
        base2k: 47,
        k: 329,
        key_digit: 47,
        key_aux: 47,
        dnum: 7,
        tensor_digit: 47,
        tensor_aux: 47,
        ring: PresetSchedule {
            leading: 2,
            cts: &[7, 6, 6],
            poly: 6,
            drop: 14,
            deferred: &[4, 3],
            worst_case: 128.9,
        },
        field: PresetSchedule {
            leading: 2,
            cts: &[7, 7, 6],
            poly: 6,
            drop: 12,
            deferred: &[],
            worst_case: 170.9,
        },
        field_lifted: PresetSchedule {
            leading: 2,
            cts: &[7, 7, 6],
            poly: 6,
            drop: 12,
            deferred: &[],
            worst_case: 170.1,
        },
        ..Self::N14_BASE2K_17
    };

    /// The insecure set of the test suite with 4 slots: `N = 2^9`, `t = X^32 - 2`, the subring of
    /// degree 64 in the stages `[1, 1, 2]` and `[2, 1, 1]`, ciphertexts of 19 limbs of 17 bits,
    /// every key in digits of one limb with 26 auxiliary bits, the dense-to-sparse key covering
    /// the 85 bits of the sparse ciphertext (four limbs past `p^2`), a dense secret of weight
    /// 128. Not secure: it exercises the pipeline.
    #[cfg_attr(not(any(test, feature = "test-utils")), allow(dead_code))]
    pub(crate) const INSECURE_N9_FOUR_SLOTS: Self = Self {
        name: "insecure_n9_four_slots",
        log_n: 9,
        t_exponent: 32,
        t_constant: 2,
        dim: 64,
        stc_decomposition: &[1, 1, 2],
        cts_decomposition: &[2, 1, 1],
        noise_bound: 15,
        lifted_noise_bound: 15,
        dense_hamming_weight: 128,
        sparse_hamming_weight: 32,
        base2k: BOOT_BASE2K,
        k: 19 * BOOT_BASE2K,
        key_digit: BOOT_BASE2K,
        key_aux: BOOT_BASE2K + 9,
        dnum: 19,
        tensor_digit: BOOT_BASE2K,
        tensor_aux: BOOT_BASE2K + 9,
        sparse_k: 5 * BOOT_BASE2K,
        sparse_digit: BOOT_BASE2K,
        sparse_aux: BOOT_BASE2K + 9,
        ring: PresetSchedule {
            leading: 5,
            cts: &[17, 17, 17],
            poly: 17,
            drop: 8,
            deferred: &[13, 13],
            worst_case: 204.8,
        },
        field: PresetSchedule {
            leading: 5,
            cts: &[18, 18, 18],
            poly: 18,
            drop: 6,
            deferred: &[],
            worst_case: 228.8,
        },
        field_lifted: PresetSchedule {
            leading: 5,
            cts: &[18, 18, 18],
            poly: 18,
            drop: 6,
            deferred: &[],
            worst_case: 228.9,
        },
        secure: false,
    };

    /// [`Self::INSECURE_N9_FOUR_SLOTS`] with one slot, in the subring of degree 16: no stage.
    #[cfg_attr(not(any(test, feature = "test-utils")), allow(dead_code))]
    pub(crate) const INSECURE_N9_ONE_SLOT: Self = Self {
        name: "insecure_n9_one_slot",
        dim: 16,
        stc_decomposition: &[],
        cts_decomposition: &[],
        ring: PresetSchedule {
            leading: 5,
            cts: &[],
            poly: 18,
            drop: 8,
            deferred: &[],
            worst_case: 221.5,
        },
        field: PresetSchedule {
            leading: 5,
            cts: &[],
            poly: 19,
            drop: 6,
            deferred: &[],
            worst_case: 236.6,
        },
        field_lifted: PresetSchedule {
            leading: 5,
            cts: &[],
            poly: 18,
            drop: 6,
            deferred: &[],
            worst_case: 236.4,
        },
        ..Self::INSECURE_N9_FOUR_SLOTS
    };

    /// The name of the set, in benchmark ids.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// The `log2` of the ring degree.
    pub fn log_n(&self) -> usize {
        self.log_n
    }

    /// The Hamming weight of the dense secret.
    pub fn dense_hamming_weight(&self) -> usize {
        self.dense_hamming_weight
    }

    /// The digit width of the ciphertexts and keys.
    pub fn base2k(&self) -> usize {
        self.base2k
    }

    /// The plaintext modulus `t = X^e - c` of the set, in the ring of degree `2^log_n`.
    pub fn ptxt_mod(&self) -> GBFVPlaintextModulus {
        let mut coeffs: Vec<i64> = vec![0; 1 << self.log_n];
        coeffs[0] = -self.t_constant;
        coeffs[self.t_exponent] = 1;
        GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
    }

    /// The plan of `variant` on this set, under `t^2`, on the precision schedule calibrated for it
    /// (see the [module](crate::presets::bootstrapping)): one for ring bootstrapping with its
    /// deferred SlotToCoeff stages, one for field bootstrapping and one for lifted field
    /// bootstrapping. Lifted tables keep the ordinary radius when the larger
    /// intervals would overlap. Ring bootstrapping with `stc_first` has no schedule.
    pub fn plan(&self, variant: GBFVBootstrappingVariant) -> GBFVBootstrappingPlan {
        let limbs = |l: &usize| TorusPrecision((l * self.base2k) as u32);
        let schedule: &PresetSchedule = self.schedule(&variant);
        let scheduled: bool = !matches!(variant, GBFVBootstrappingVariant::Ring { stc_first: true });
        let t = self.ptxt_mod();
        let noise_bound = match &variant {
            GBFVBootstrappingVariant::Field { lifting: true, lut, .. }
                if field_lut_scale_lifted(&t, &UBig::from(lut.len()))
                    .is_ok_and(|scale| scale.separates(self.lifted_noise_bound)) =>
            {
                self.lifted_noise_bound
            }
            _ => self.noise_bound,
        };
        GBFVBootstrappingPlan {
            t,
            t_square: None,
            dim: self.dim,
            stc_decomposition: self.stc_decomposition.to_vec(),
            cts_decomposition: self.cts_decomposition.to_vec(),
            noise_bound,
            sparse_hamming_weight: self.sparse_hamming_weight,
            sparse_k: TorusPrecision(self.sparse_k as u32),
            levels: scheduled.then(|| GBFVBootstrappingLevels {
                leading_k: limbs(&schedule.leading),
                cts_k: schedule.cts.iter().map(limbs).collect(),
                poly_k: limbs(&schedule.poly),
                poly_level_drop: TorusPrecision(schedule.drop),
                deferred_k: schedule.deferred.iter().map(limbs).collect(),
            }),
            variant,
        }
    }

    /// The layout of the ciphertexts.
    pub fn layout(&self) -> GLWELayout {
        GLWELayout {
            n: (1usize << self.log_n).into(),
            base2k: self.base2k.into(),
            k: self.k.into(),
            rank: Rank(1),
        }
    }

    /// The secrets the keys are encrypted under: the dense secret of the ciphertexts and the
    /// ephemeral sparse one.
    pub fn secrets(&self) -> GBFVBootstrappingSecrets {
        let n: usize = 1 << self.log_n;
        GBFVBootstrappingSecrets {
            dense: SecretDescription::new(n, Distribution::TernaryFixed(self.dense_hamming_weight)),
            sparse: SecretDescription::new(n, Distribution::TernaryFixed(self.sparse_hamming_weight)),
        }
    }

    /// The layouts of the keys of `context`, prepared for [`Self::layout`]: the
    /// automorphism keys of its Galois elements and the sparse-to-dense key of `dnum`
    /// digits of `key_digit` bits and a guard digit under the dense secret, the tensor key of as
    /// many digits as the products need, and the dense-to-sparse key of the digits of
    /// `sparse_digit` bits covering `sparse_k` and a guard of `sparse_aux` bits.
    ///
    /// # Errors
    ///
    /// When the ciphertexts or a key fall below 128 bits of security against core's table.
    pub fn keys_layout<BE: GBFVEncodingImpl>(
        &self,
        context: &GBFVBootstrappingContextPrepared<BE>,
    ) -> Result<GBFVBootstrappingKeysLayout> {
        self.keys_layout_for(context.galois_elements(), context.polynomial_ptxt_mod().t_k())
    }

    /// [`Self::keys_layout`] for the Galois elements `galois` and a plaintext modulus of the
    /// polynomial `t_k` bits wide; an insecure set skips the validation.
    fn keys_layout_for(&self, galois: &[i64], t_k: TorusPrecision) -> Result<GBFVBootstrappingKeysLayout> {
        let layout: GLWELayout = self.layout();
        let digits = |k: usize, digit: usize| GGLWELayout::dnum_for_input(TorusPrecision(k as u32), TorusPrecision(digit as u32));
        let switching_key = |dnum: Dnum, digit: usize, aux: usize| GLWESwitchingKeyLayout {
            n: layout.n,
            base2k: layout.base2k,
            dnum,
            k_aux: TorusPrecision(aux as u32),
            k_digit: TorusPrecision(digit as u32),
            k_offset: TorusPrecision(0),
            rank_in: layout.rank,
            rank_out: layout.rank,
        };
        let tensor_k: usize = self.k + t_k.as_usize();
        let keys_layout = GBFVBootstrappingKeysLayout {
            automorphism_keys: galois
                .iter()
                .map(|&g| {
                    (
                        g,
                        GLWEAutomorphismKeyLayout {
                            n: layout.n,
                            base2k: layout.base2k,
                            dnum: Dnum(self.dnum as u32),
                            k_aux: TorusPrecision(self.key_aux as u32),
                            rank: layout.rank,
                            k_digit: TorusPrecision(self.key_digit as u32),
                        },
                    )
                })
                .collect(),
            tensor_key: GLWETensorKeyLayout {
                n: layout.n,
                base2k: layout.base2k,
                dnum: digits(tensor_k, self.tensor_digit),
                k_aux: TorusPrecision(self.tensor_aux as u32),
                rank: layout.rank,
                k_digit: TorusPrecision(self.tensor_digit as u32),
            },
            dense_to_sparse: switching_key(digits(self.sparse_k, self.sparse_digit), self.sparse_digit, self.sparse_aux),
            sparse_to_dense: switching_key(Dnum(self.dnum as u32), self.key_digit, self.key_aux),
        };
        if self.secure {
            let secrets: GBFVBootstrappingSecrets = self.secrets();
            layout
                .validate_security_128(secrets.dense)
                .context("ciphertexts below 128 bits of security")?;
            keys_layout
                .validate_security_128(secrets)
                .context("keys below 128 bits of security")?;
        }
        Ok(keys_layout)
    }

    /// Checks the preset radix on the actual maps and digit extraction of one bootstrap.
    /// Requires exact CRT accumulations. The sparse rounding polynomial reserves a
    /// bit of slack and assumes independent uniform mask remainders and at most
    /// 1/64 unit of other error at the raise, including any lifted message overflow.
    ///
    /// # Errors
    ///
    /// A different preset or layout, insufficient rounding radius or a radix beyond
    /// the backend's accumulation bound. This check is independent of key validation.
    pub fn validate_arithmetic<BE: GBFVEncodingImpl>(
        &self,
        context: &GBFVBootstrappingContextPrepared<BE>,
        failure_bits: usize,
    ) -> Result<()> {
        let plan = context.plan();
        let mut expected = self.plan(plan.variant.clone());
        if plan.levels.is_none() {
            expected.levels = None;
        }
        ensure!(
            context.layout() == &self.layout() && *plan == expected,
            "GBFV arithmetic: context differs from preset"
        );
        // An integer center misses at B+1. A fractional center can miss just beyond B.
        let lifted = matches!(plan.variant, GBFVBootstrappingVariant::Field { lifting: true, .. });
        let radius = plan.noise_bound + usize::from(!lifted);
        let carry = sparse_rounding_failure_bits(self.log_n, plan.sparse_hamming_weight, radius);
        ensure!(
            carry > failure_bits,
            "GBFV arithmetic: sparse rounding exceeds the failure budget"
        );

        let n = 1 << self.log_n;
        let limbs = self.k.div_ceil(self.base2k);
        let switches = self.dnum * self.key_digit.div_ceil(self.base2k);
        let mut products = switches.max(self.sparse_k.div_ceil(self.sparse_digit));
        for map in context.stc_maps().iter().chain(context.cts_maps()) {
            let diagonal = map.width().as_usize().div_ceil(self.base2k);
            let (count, _) = map.plan().accumulation_counts(diagonal, switches);
            products = products.max(count);
        }
        let poly = context.polynomial();
        let coeff = context.polynomial_ptxt_mod().pt_k().as_usize().div_ceil(self.base2k);
        let terms = poly.baby_steps().iter().map(Vec::len).max().unwrap_or_default();
        products = products.max(terms * coeff);
        let t = context.polynomial_ptxt_mod().t_k().as_usize();
        let tensor = limbs + t.div_ceil(self.base2k);
        let tensor_switch = (self.k + t).div_ceil(self.tensor_digit) * self.tensor_digit.div_ceil(self.base2k);
        products = products.max(tensor_switch).max(2 * tensor);
        let max = Module::<BE>::max_base2k_bounded::<Standard>(n, products)
            .context("GBFV arithmetic: no exact accumulation bound for this backend")?;
        self.validate_radix(max)
    }

    fn validate_radix(&self, max: usize) -> Result<()> {
        ensure!(
            self.base2k <= max,
            "GBFV arithmetic: {} exceeds backend radix {max}",
            self.name
        );
        Ok(())
    }

    /// The worst-case noise budget, in bits, the calibration of the schedule of `variant` measured
    /// without one: the lower of its two secrets.
    pub fn worst_case_budget(&self, variant: &GBFVBootstrappingVariant) -> f64 {
        self.schedule(variant).worst_case
    }

    /// The calibrated schedule of `variant`.
    fn schedule(&self, variant: &GBFVBootstrappingVariant) -> &PresetSchedule {
        match variant {
            GBFVBootstrappingVariant::Ring { .. } => &self.ring,
            GBFVBootstrappingVariant::Field { lifting: false, .. } => &self.field,
            GBFVBootstrappingVariant::Field { lifting: true, .. } => &self.field_lifted,
        }
    }
}

#[cfg(test)]
mod tests {
    use poulpy_core::CoreError;

    use super::*;
    use crate::bootstrapping::LutSymmetry;

    #[test]
    fn arithmetic_rejects_a_radix_above_the_backend_limit() {
        let preset = GBFVBootstrappingPreset::N14_BASE2K_47;
        preset.validate_radix(47).unwrap();
        let err = preset.validate_radix(46).unwrap_err();
        assert_eq!(err.to_string(), "GBFV arithmetic: n14_base2k_47 exceeds backend radix 46");
    }

    #[test]
    fn lifted_radius_tracks_fractional_spacing() {
        for preset in [GBFVBootstrappingPreset::N14_BASE2K_17, GBFVBootstrappingPreset::N14_BASE2K_47] {
            for (len, radius) in [(2048, 16), (2049, 15)] {
                let plan = preset.plan(GBFVBootstrappingVariant::Field {
                    lut: vec![UBig::ZERO; len],
                    symmetry: LutSymmetry::None,
                    lifting: true,
                });
                assert_eq!(plan.noise_bound, radius);
                let scale = field_lut_scale_lifted(&plan.t, &UBig::from(len)).unwrap();
                assert!(scale.separates(radius));
                assert!(!scale.separates(radius + 1));
            }
        }
    }

    /// Each set keeps 128 bits of security at its key shapes, and its schedules stay within the
    /// precision of its ciphertexts, above the bits the mod raise reads.
    #[test]
    fn presets_are_secure_and_scheduled_within_their_precision() {
        for preset in [
            GBFVBootstrappingPreset::N14_BASE2K_17,
            GBFVBootstrappingPreset::N14_BASE2K_47,
            GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
            GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT,
        ] {
            // The widest plaintext modulus of the polynomial the tensor key covers.
            let keys = preset.keys_layout_for(&[5, -1], TorusPrecision(17)).unwrap();
            assert_eq!(keys.automorphism_keys.len(), 2, "{}", preset.name);
            assert!(
                keys.dense_to_sparse.dnum.as_usize() * preset.sparse_digit >= preset.sparse_k,
                "{}: the dense-to-sparse digits cover the sparse precision",
                preset.name
            );
            assert!(preset.ptxt_mod().n() <= preset.dim, "{}: t lives in the subring", preset.name);
            let variants = [
                GBFVBootstrappingVariant::Ring { stc_first: false },
                GBFVBootstrappingVariant::Field {
                    lut: Vec::new(),
                    symmetry: LutSymmetry::None,
                    lifting: false,
                },
                GBFVBootstrappingVariant::Field {
                    lut: Vec::new(),
                    symmetry: LutSymmetry::None,
                    lifting: true,
                },
            ];
            for variant in &variants {
                let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
                let plan = preset.plan(variant.clone());
                assert_eq!(plan.sparse_k.as_usize(), preset.sparse_k);
                let levels = plan.levels.expect("a calibrated schedule");
                let stages: usize = preset.cts_decomposition.len();
                let deferred: usize = if ring { preset.ring.deferred.len() } else { 0 };
                assert_eq!((levels.cts_k.len(), levels.deferred_k.len()), (stages, deferred));
                assert!(
                    [levels.leading_k, levels.poly_k]
                        .iter()
                        .chain(&levels.cts_k)
                        .chain(&levels.deferred_k)
                        .all(|level| (preset.sparse_k..=preset.k).contains(&level.as_usize())),
                    "{}: a precision of the schedule leaves [sparse_k, k]",
                    preset.name
                );
                assert!(preset.worst_case_budget(variant) > 100.0);
            }
        }
    }

    /// A set whose ciphertexts or keys exceed the bound of their secret is refused with core's
    /// error intact beneath the context naming what fell below 128 bits, the ciphertexts first.
    #[test]
    fn keys_layout_refuses_shapes_above_the_security_bound() {
        let base: GBFVBootstrappingPreset = GBFVBootstrappingPreset::N14_BASE2K_17;
        let cases = [
            (
                GBFVBootstrappingPreset { k: 1000, ..base },
                "ciphertexts below 128 bits of security",
            ),
            (
                GBFVBootstrappingPreset {
                    key_digit: 100,
                    key_aux: 100,
                    ..base
                },
                "keys below 128 bits of security",
            ),
        ];
        for (preset, message) in cases {
            let err = preset.keys_layout_for(&[5, -1], TorusPrecision(17)).unwrap_err();
            assert_eq!(err.to_string(), message);
            assert!(
                matches!(err.downcast_ref::<CoreError>(), Some(CoreError::SecurityBoundExceeded { .. })),
                "{message}: core's error reaches the caller intact"
            );
        }
    }
}
