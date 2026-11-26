//! Parameter sets of GBFV bootstrapping at `N = 2^14`, Magma's (`Crypto/Params.m`,
//! `Bootstrapping/Ring_bootstrapping_test.m`): the whole ring of degree `2^14`, the plaintext
//! modulus `t = X^2048 - 4`, SlotToCoeff and CoeffToSlot in the stages `[5, 5, 4]` and
//! `[4, 5, 5]`, the noise bound `K = 15` of the digit extraction and secrets of Hamming weight
//! 1024 and 32.
//!
//! Every set keeps 128 bits of security against core's table ([`RlweParams`]):
//! [`GBFVBootstrappingPreset::keys_layout`] checks the ciphertexts and every key under the dense
//! secret, within 424 bits, and the dense-to-sparse key under the sparse one, within 77.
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
//! The leading precision is the floor of the calibration: the 51 bits the inner product reads,
//! or the whole limbs covering them.

use anyhow::{Result, anyhow};
use poulpy_core::{
    Distribution,
    layouts::{Dnum, GLWEAutomorphismKeyLayout, GLWELayout, GLWESwitchingKeyLayout, GLWETensorKeyLayout, Rank, TorusPrecision},
    security::{RlweParams, SecretSpec, ValidateSecurity},
};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{
        GBFVBootstrappingKeysLayout, GBFVBootstrappingLevels, GBFVBootstrappingParams, GBFVBootstrappingSecrets,
        GBFVBootstrappingSetup, GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVPlaintextModulus,
        GBFVPlaintextModulusPreparedInfos,
    },
    oep::{GBFVEncodingImpl, GBFVGridImpl, GBFVLinearTransformationImpl, GBFVScaledTraceImpl},
};

/// The digit width of the ciphertexts and keys of [`GBFVBootstrappingPreset::N14_MAGMA`].
pub(crate) const BOOT_BASE2K: usize = 17;

/// The precision of the ciphertexts of [`GBFVBootstrappingPreset::N14_MAGMA`], in place of
/// Magma's ciphertext modulus `q = 2^420`: 19 digits, so that every key under the dense secret,
/// its gadget of 5 digits of 68 bits (Magma's `dnum = 5`) and its guard of one such digit, is
/// `6 * 68 = 408` bits wide, within the 128-bit bound of the dense secret (424 bits in core's
/// `RlweParams` table), as is the tensor key, which covers the `k + t_k <= 340` bits of the
/// products.
pub(crate) const BOOT_K: usize = 19 * BOOT_BASE2K;

/// The gadget digit width and number of digits of the keys under the dense secret.
const BOOT_KEY_DIGIT: usize = 4 * BOOT_BASE2K;

const BOOT_DNUM: usize = 5;

/// The precision of the sparse ciphertext of the inner product, Magma's `sparse_q = 2^60`: the
/// rounding to the grid of `p^2` multiplies its error, about `2^-42`, by `p^2 ~ 2^32`. Its key,
/// 3 digits of 17 bits and a guard digit, is `68` bits wide under the sparse secret, within its
/// 128-bit bound (77 bits in core's `RlweParams` table).
pub(crate) const BOOT_SPARSE_K: usize = 3 * BOOT_BASE2K;

/// A parameter set of GBFV bootstrapping: the ring and the secrets, the digit width, the
/// precision of the ciphertexts and the gadgets of the keys, each key with a guard of one of
/// its digits, and its calibrated precision schedule ([`Self::levels`]).
///
/// [`Self::N14_MAGMA`] serves every backend; [`Self::N14_NTT`], of digits too wide for the FFT64
/// backends, only the NTT backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GBFVBootstrappingPreset {
    /// The name of the set, in benchmark ids.
    pub name: &'static str,
    /// The `log2` of the ring degree.
    pub log_n: usize,
    /// The noise bound `K` of the digit extraction.
    pub noise_bound: usize,
    /// The Hamming weight of the dense secret.
    pub dense_hamming_weight: usize,
    /// The Hamming weight of the ephemeral sparse secret.
    pub sparse_hamming_weight: usize,
    /// The digit width of the ciphertexts and keys.
    pub base2k: usize,
    /// The precision of the ciphertexts.
    pub k: usize,
    /// The digit width of the automorphism and sparse-to-dense keys.
    pub key_digit: usize,
    /// The number of digits of the automorphism and sparse-to-dense keys.
    pub dnum: usize,
    /// The digit width of the tensor key, whose digits cover `k + t_k`.
    pub tensor_digit: usize,
    /// The precision of the sparse ciphertext of the inner product.
    pub sparse_k: usize,
    /// The digit width of the dense-to-sparse key, whose digits cover `sparse_k`.
    pub sparse_digit: usize,
}

impl GBFVBootstrappingPreset {
    /// Magma's parameters: 17-bit digits, which the FFT64 backends take at this degree (at most
    /// 19 at a failure probability of `2^-128`), ciphertexts of 323 bits, keys of 5 digits of 68
    /// bits, a sparse ciphertext of 51 bits and its key of digits of 17 bits.
    pub const N14_MAGMA: Self = Self {
        name: "magma",
        log_n: 14,
        noise_bound: 15,
        dense_hamming_weight: 1024,
        sparse_hamming_weight: 32,
        base2k: BOOT_BASE2K,
        k: BOOT_K,
        key_digit: BOOT_KEY_DIGIT,
        dnum: BOOT_DNUM,
        tensor_digit: BOOT_KEY_DIGIT,
        sparse_k: BOOT_SPARSE_K,
        sparse_digit: BOOT_BASE2K,
    };

    /// The parameters of the NTT backends: 47-bit digits (four 30-bit primes take up to 54 at
    /// this degree and a failure probability of `2^-128`), ciphertexts of 329 bits in 7 limbs
    /// instead of 19, keys of 7 digits of 47 bits and a tensor key of digits of 47 bits; the
    /// sparse ciphertext and its key as [`Self::N14_MAGMA`]'s, the widest its 77-bit bound
    /// allows. A bootstrapping leaves about the noise budget of [`Self::N14_MAGMA`], which
    /// tracks the precision `k` (the worst cases of the schedules: 1 bit more for ring, 3 for
    /// field).
    pub const N14_NTT: Self = Self {
        name: "ntt",
        base2k: 47,
        k: 329,
        key_digit: 47,
        dnum: 7,
        tensor_digit: 47,
        ..Self::N14_MAGMA
    };

    /// Magma's plaintext modulus `t = X^(2^11) - 2^(2^1)`, in the whole ring.
    pub fn ptxt_mod(&self) -> GBFVPlaintextModulus {
        let mut coeffs: Vec<i64> = vec![0; 1 << self.log_n];
        coeffs[0] = -4;
        coeffs[1 << 11] = 1;
        GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
    }

    /// The parameters of the setup for `variant`: every slot of the ring, SlotToCoeff in the
    /// stages `[5, 5, 4]` and CoeffToSlot in `[4, 5, 5]`.
    pub fn params(&self, variant: GBFVBootstrappingVariant) -> GBFVBootstrappingParams {
        GBFVBootstrappingParams {
            dim: 1 << self.log_n,
            stc_decomposition: vec![5, 5, 4],
            cts_decomposition: vec![4, 5, 5],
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
            dense: SecretSpec::new(n, Distribution::TernaryFixed(self.dense_hamming_weight)),
            sparse: SecretSpec::new(n, Distribution::TernaryFixed(self.sparse_hamming_weight)),
        }
    }

    /// The layouts of the keys of `setup`, prepared as `prepared` for [`Self::layout`]: the
    /// automorphism keys of the setup's Galois elements and the sparse-to-dense key of `dnum`
    /// digits of `key_digit` bits and a guard digit under the dense secret, the tensor key of as
    /// many digits as the products need, and the dense-to-sparse key of the digits covering
    /// `sparse_k` and a guard digit.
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
        BE: GBFVEncodingImpl + GBFVGridImpl + GBFVLinearTransformationImpl + GBFVScaledTraceImpl,
    {
        let galois: Vec<i64> = setup.galois_elements(module, self.layout().n);
        self.keys_layout_for(&galois, prepared.polynomial_ptxt_mod().t_k())
    }

    /// [`Self::keys_layout`] for the Galois elements `galois` and a plaintext modulus of the
    /// polynomial `t_k` bits wide.
    fn keys_layout_for(&self, galois: &[i64], t_k: TorusPrecision) -> Result<GBFVBootstrappingKeysLayout> {
        let layout: GLWELayout = self.layout();
        let dense_key = |dnum: usize| GLWESwitchingKeyLayout {
            n: layout.n,
            base2k: layout.base2k,
            dnum: Dnum(dnum as u32),
            k_aux: TorusPrecision(self.key_digit as u32),
            k_digit: TorusPrecision(self.key_digit as u32),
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
                            k_aux: TorusPrecision(self.key_digit as u32),
                            rank: layout.rank,
                            k_digit: TorusPrecision(self.key_digit as u32),
                        },
                    )
                })
                .collect(),
            tensor_key: GLWETensorKeyLayout {
                n: layout.n,
                base2k: layout.base2k,
                dnum: Dnum(tensor_k.div_ceil(self.tensor_digit) as u32),
                k_aux: TorusPrecision(self.tensor_digit as u32),
                rank: layout.rank,
                k_digit: TorusPrecision(self.tensor_digit as u32),
            },
            dense_to_sparse: GLWESwitchingKeyLayout {
                dnum: Dnum(self.sparse_k.div_ceil(self.sparse_digit) as u32),
                k_aux: TorusPrecision(self.sparse_digit as u32),
                k_digit: TorusPrecision(self.sparse_digit as u32),
                ..dense_key(1)
            },
            sparse_to_dense: dense_key(self.dnum),
        };
        let secrets: GBFVBootstrappingSecrets = self.secrets();
        layout
            .validate_security_128(&secrets.dense, &RlweParams)
            .map_err(|e| anyhow!("ciphertexts below 128 bits of security: {e}"))?;
        keys_layout
            .validate_security_128(&secrets, &RlweParams)
            .map_err(|e| anyhow!("keys below 128 bits of security: {e}"))?;
        Ok(keys_layout)
    }

    /// The calibrated precision schedule of ring (`ring`) or field bootstrapping on this set
    /// (see the table of the [module](crate::presets::bootstrapping)).
    ///
    /// # Panics
    ///
    /// For a set with the digits and precisions of neither [`Self::N14_MAGMA`] nor
    /// [`Self::N14_NTT`]: there is no schedule to return.
    pub fn levels(&self, ring: bool) -> GBFVBootstrappingLevels {
        self.schedule(ring).0
    }

    /// The worst-case noise budget, in bits, the calibration of [`Self::levels`] measured without
    /// a schedule: the lowest of its five seeds.
    ///
    /// # Panics
    ///
    /// As [`Self::levels`].
    pub fn worst_case_budget(&self, ring: bool) -> f64 {
        self.schedule(ring).1
    }

    /// The schedule of [`Self::levels`], in limbs of `base2k` and a drop in bits, and its worst
    /// case.
    fn schedule(&self, ring: bool) -> (GBFVBootstrappingLevels, f64) {
        let is = |preset: &Self| {
            Self {
                name: preset.name,
                ..*self
            } == *preset
        };
        let limbs = |l: &usize| TorusPrecision((l * self.base2k) as u32);
        let levels = |leading: usize, cts: &[usize], poly: usize, drop: u32, deferred: &[usize]| GBFVBootstrappingLevels {
            sparse_k: self.sparse_k.into(),
            leading_k: limbs(&leading),
            cts_k: cts.iter().map(limbs).collect(),
            poly_k: limbs(&poly),
            poly_level_drop: TorusPrecision(drop),
            deferred_k: deferred.iter().map(limbs).collect(),
        };
        match (is(&Self::N14_NTT), is(&Self::N14_MAGMA), ring) {
            (true, _, true) => (levels(2, &[7, 6, 6], 6, 16, &[4, 4]), 128.5),
            (true, _, false) => (levels(2, &[7, 7, 7], 6, 12, &[]), 171.8),
            (_, true, true) => (levels(3, &[17, 16, 16], 16, 16, &[9, 8]), 127.5),
            (_, true, false) => (levels(3, &[18, 17, 17], 17, 12, &[]), 168.9),
            _ => panic!("{}: no schedule for these digits and precisions", self.name),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each set keeps 128 bits of security at its key shapes, and its schedules stay within the
    /// precision of its ciphertexts, above the bits the inner product reads.
    #[test]
    fn presets_are_secure_and_scheduled_within_their_precision() {
        for preset in [GBFVBootstrappingPreset::N14_MAGMA, GBFVBootstrappingPreset::N14_NTT] {
            // The widest plaintext modulus of the polynomial the tensor key covers.
            let keys = preset.keys_layout_for(&[5, -1], TorusPrecision(17)).unwrap();
            assert_eq!(keys.automorphism_keys.len(), 2, "{}", preset.name);
            assert_eq!(
                keys.dense_to_sparse.dnum.as_usize() * preset.sparse_digit,
                preset.sparse_k,
                "{}: the dense-to-sparse digits cover the sparse precision",
                preset.name
            );
            for ring in [true, false] {
                let levels = preset.levels(ring);
                assert_eq!(levels.sparse_k.as_usize(), preset.sparse_k);
                assert_eq!((levels.cts_k.len(), levels.deferred_k.len()), (3, if ring { 2 } else { 0 }));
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
