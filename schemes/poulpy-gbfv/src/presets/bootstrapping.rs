//! Parameter sets of GBFV bootstrapping at `N = 2^14`, Magma's (`Crypto/Params.m`,
//! `Bootstrapping/Ring_bootstrapping_test.m`): the whole ring of degree `2^14`, the plaintext
//! modulus `t = X^2048 - 4`, SlotToCoeff and CoeffToSlot in the stages `[5, 5, 4]` and
//! `[4, 5, 5]`, the noise bound `K = 15` of the digit extraction and secrets of Hamming weight
//! 1024 and 32.
//!
//! Every set keeps 128 bits of security against core's table ([`RlweParams`](poulpy_core::security::RlweParams)):
//! [`GBFVBootstrappingPreset::keys_layout`] checks the ciphertexts and every key under the dense
//! secret, within 423 bits, and the dense-to-sparse key under the sparse one, within 62
//! (rlwe-params v0.3.0).
//!
//! # Precision schedules
//!
//! [`GBFVBootstrappingPreset::levels`] is the schedule the library calibrated
//! ([`GBFVBootstrappingSetup::calibrate_levels`], five seeds, 1 bit per point, 2026-11-24), and
//! [`GBFVBootstrappingPreset::worst_case_budget`] the lowest noise budget of its seeds without a
//! schedule. In limbs of the set's `base2k`, the drop in bits:
//!
//! | Set | Bootstrapping | Leading | CoeffToSlot | Polynomial (drop) | Deferred | Worst case |
//! |---|---|---|---|---|---|---|
//! | `N14_MAGMA`, 17 bits out of 19 limbs | ring | 3 | 17, 16, 16 | 16 (16) | 9, 8 | 127.5 |
//! | | field | 3 | 18, 17, 17 | 17 (12) | | 168.9 |
//! | `N14_NTT`, 47 bits out of 7 limbs | ring | 2 | 7, 6, 6 | 6 (16) | 4, 4 | 128.5 |
//! | | field | 2 | 7, 7, 7 | 6 (12) | | 171.8 |
//!
//! The leading precision is the floor of the calibration: the 50 bits the inner product reads,
//! or the whole limbs covering them.
//!
//! The test suite also reads two insecure sets at `N = 2^9`, `t = X^32 - 2` and ciphertexts of 19
//! limbs of 17 bits, whose keys take digits of one limb: 4 slots in the subring of degree 64
//! (stages `[1, 1, 2]` and `[2, 1, 1]`) and one slot in the subring of degree 16, calibrated the
//! same way:
//!
//! | Set | Bootstrapping | Leading | CoeffToSlot | Polynomial (drop) | Deferred | Worst case |
//! |---|---|---|---|---|---|---|
//! | 4 slots | ring | 5 | 17, 17, 17 | 17 (12) | 13, 13 | 201.1 |
//! | | field | 13 | 18, 18, 18 | 18 (8) | | 229.4 |
//! | one slot | ring | 5 | | 18 (12) | | 222.0 |
//! | | field | 5 | | 19 (8) | | 235.1 |
//!
//! Their leading precision is the floor, the 85 bits the inner product reads, but for field
//! bootstrapping with 4 slots, whose leading precision moves the budget by about the tolerance.

use anyhow::{Result, anyhow};
use poulpy_core::{
    Distribution,
    layouts::{
        Dnum, GGLWELayout, GLWEAutomorphismKeyLayout, GLWELayout, GLWESwitchingKeyLayout, GLWETensorKeyLayout, Rank,
        TorusPrecision,
    },
    security::{SecretDescription, ValidateSecurity},
};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVScaledTraceOps,
    layouts::{
        GBFVBootstrappingKeysLayout, GBFVBootstrappingLevels, GBFVBootstrappingParams, GBFVBootstrappingSecrets,
        GBFVBootstrappingSetup, GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVPlaintextModulus,
        GBFVPlaintextModulusPreparedInfos,
    },
    oep::{GBFVEncodingImpl, GBFVGridImpl},
};

/// The digit width of the ciphertexts and keys of [`GBFVBootstrappingPreset::N14_MAGMA`].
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

/// A parameter set of GBFV bootstrapping: the ring, `t` and the secrets, the subring and stages
/// of the setup, the digit width, the precision of the ciphertexts and the gadgets of the keys,
/// each key with a guard of one of its digits or of the width `*_aux`, and its calibrated
/// precision schedules ([`Self::levels`]).
///
/// [`Self::N14_MAGMA`] serves every backend; [`Self::N14_NTT`], of digits too wide for the FFT64
/// backends, only the NTT backends.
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
    secure: bool,
}

impl GBFVBootstrappingPreset {
    /// Magma's parameters: 17-bit digits, which the FFT64 backends take at this degree (at most
    /// 19 at a failure probability of `2^-128`), ciphertexts of 19 limbs (323 bits) in place of
    /// Magma's `q = 2^420`, keys of 5 digits of 68 bits (Magma's `dnum = 5`) and a guard digit,
    /// 408 bits within the 423 of the dense secret's 128-bit bound, the tensor key covering the
    /// `k + t_k <= 340` bits of the products, a sparse ciphertext of 50 bits (Magma's
    /// `sparse_q = 2^60`: the rounding to the grid of `p^2` multiplies its error, about `2^-42`,
    /// by `p^2 ~ 2^32`) and its key of 5 digits of 10 bits and a 12-bit guard, the 62 bits of the
    /// sparse secret's bound: digits narrower than the guard keep its key-switch noise below that
    /// of digits as wide as it.
    pub const N14_MAGMA: Self = Self {
        name: "magma",
        log_n: 14,
        t_exponent: 1 << 11,
        t_constant: 4,
        dim: 1 << 14,
        stc_decomposition: &[5, 5, 4],
        cts_decomposition: &[4, 5, 5],
        noise_bound: 15,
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
            drop: 16,
            deferred: &[9, 8],
            worst_case: 127.5,
        },
        field: PresetSchedule {
            leading: 3,
            cts: &[18, 17, 17],
            poly: 17,
            drop: 12,
            deferred: &[],
            worst_case: 168.9,
        },
        secure: true,
    };

    /// The parameters of the NTT backends: 47-bit digits (four 30-bit primes take up to 54 at
    /// this degree and a failure probability of `2^-128`), ciphertexts of 329 bits in 7 limbs
    /// instead of 19, keys of 7 digits of 47 bits and a tensor key of digits of 47 bits; the
    /// sparse ciphertext and its key as [`Self::N14_MAGMA`]'s, the widest its 62-bit bound
    /// allows. A bootstrapping leaves about the noise budget of [`Self::N14_MAGMA`], which
    /// tracks the precision `k` (the worst cases of the schedules: 1 bit more for ring, 3 for
    /// field).
    pub const N14_NTT: Self = Self {
        name: "ntt",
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
            drop: 16,
            deferred: &[4, 4],
            worst_case: 128.5,
        },
        field: PresetSchedule {
            leading: 2,
            cts: &[7, 7, 7],
            poly: 6,
            drop: 12,
            deferred: &[],
            worst_case: 171.8,
        },
        ..Self::N14_MAGMA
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
            drop: 12,
            deferred: &[13, 13],
            worst_case: 201.1,
        },
        field: PresetSchedule {
            leading: 13,
            cts: &[18, 18, 18],
            poly: 18,
            drop: 8,
            deferred: &[],
            worst_case: 229.4,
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
            drop: 12,
            deferred: &[],
            worst_case: 222.0,
        },
        field: PresetSchedule {
            leading: 5,
            cts: &[],
            poly: 19,
            drop: 8,
            deferred: &[],
            worst_case: 235.1,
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

    /// The noise bound `K` of the digit extraction.
    pub fn noise_bound(&self) -> usize {
        self.noise_bound
    }

    /// The Hamming weight of the dense secret.
    pub fn dense_hamming_weight(&self) -> usize {
        self.dense_hamming_weight
    }

    /// The Hamming weight of the ephemeral sparse secret.
    pub fn sparse_hamming_weight(&self) -> usize {
        self.sparse_hamming_weight
    }

    /// The digit width of the ciphertexts and keys.
    pub fn base2k(&self) -> usize {
        self.base2k
    }

    /// The precision of the sparse ciphertext of the inner product.
    pub fn sparse_k(&self) -> TorusPrecision {
        TorusPrecision(self.sparse_k as u32)
    }

    /// The plaintext modulus of the set, Magma's `t = X^2048 - 4` for the `N = 2^14` sets, in the
    /// ring of degree `2^log_n`.
    pub fn ptxt_mod(&self) -> GBFVPlaintextModulus {
        let mut coeffs: Vec<i64> = vec![0; 1 << self.log_n];
        coeffs[0] = -self.t_constant;
        coeffs[self.t_exponent] = 1;
        GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
    }

    /// The parameters of the setup for `variant`: the set's subring and stages, every slot of the
    /// ring and SlotToCoeff in the stages `[5, 5, 4]` and CoeffToSlot in `[4, 5, 5]` for the
    /// `N = 2^14` sets.
    pub fn params(&self, variant: GBFVBootstrappingVariant) -> GBFVBootstrappingParams {
        GBFVBootstrappingParams {
            dim: self.dim,
            stc_decomposition: self.stc_decomposition.to_vec(),
            cts_decomposition: self.cts_decomposition.to_vec(),
            noise_bound: self.noise_bound,
            sparse_hamming_weight: self.sparse_hamming_weight,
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

    /// The layouts of the keys of `setup`, prepared as `prepared` for [`Self::layout`]: the
    /// automorphism keys of the setup's Galois elements and the sparse-to-dense key of `dnum`
    /// digits of `key_digit` bits and a guard digit under the dense secret, the tensor key of as
    /// many digits as the products need, and the dense-to-sparse key of the digits of
    /// `sparse_digit` bits covering `sparse_k` and a guard of `sparse_aux` bits.
    ///
    /// # Errors
    ///
    /// When the ciphertexts or a key fall below 128 bits of security against core's table.
    pub fn keys_layout<BE>(
        &self,
        module: &Module<BE>,
        setup: &GBFVBootstrappingSetup<BE>,
        prepared: &GBFVBootstrappingSetupPrepared<BE>,
    ) -> Result<GBFVBootstrappingKeysLayout>
    where
        BE: GBFVEncodingImpl + GBFVGridImpl,
        Module<BE>: GBFVScaledTraceOps<BE>,
    {
        let galois: Vec<i64> = setup.galois_elements(module, self.layout().n);
        self.keys_layout_for(&galois, prepared.polynomial_ptxt_mod().t_k())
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
                .map_err(|e| anyhow!("ciphertexts below 128 bits of security: {e}"))?;
            keys_layout
                .validate_security_128(secrets)
                .map_err(|e| anyhow!("keys below 128 bits of security: {e}"))?;
        }
        Ok(keys_layout)
    }

    /// The calibrated precision schedule of ring (`ring`) or field bootstrapping on this set
    /// (see the table of the [module](crate::presets::bootstrapping)).
    pub fn levels(&self, ring: bool) -> GBFVBootstrappingLevels {
        let schedule: &PresetSchedule = if ring { &self.ring } else { &self.field };
        let limbs = |l: &usize| TorusPrecision((l * self.base2k) as u32);
        GBFVBootstrappingLevels {
            sparse_k: self.sparse_k(),
            leading_k: limbs(&schedule.leading),
            cts_k: schedule.cts.iter().map(limbs).collect(),
            poly_k: limbs(&schedule.poly),
            poly_level_drop: TorusPrecision(schedule.drop),
            deferred_k: schedule.deferred.iter().map(limbs).collect(),
        }
    }

    /// The worst-case noise budget, in bits, the calibration of [`Self::levels`] measured without
    /// a schedule: the lowest of its five seeds.
    pub fn worst_case_budget(&self, ring: bool) -> f64 {
        if ring { self.ring.worst_case } else { self.field.worst_case }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each set keeps 128 bits of security at its key shapes, and its schedules stay within the
    /// precision of its ciphertexts, above the bits the inner product reads.
    #[test]
    fn presets_are_secure_and_scheduled_within_their_precision() {
        for preset in [
            GBFVBootstrappingPreset::N14_MAGMA,
            GBFVBootstrappingPreset::N14_NTT,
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
            for ring in [true, false] {
                let levels = preset.levels(ring);
                assert_eq!(levels.sparse_k.as_usize(), preset.sparse_k);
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
                assert!(preset.worst_case_budget(ring) > 100.0);
            }
        }
    }
}
