//! Calibration of the precision schedule of bootstrapping, by measurement.
//!
//! GBFV has no scale arithmetic to derive the precision of each step from, so the schedule
//! ([`GBFVBootstrappingLevels`]) is measured: [`GBFVBootstrappingSetup::calibrate_levels`]
//! bootstraps ciphertexts under throwaway secrets and keys of the application's distribution and
//! lowers each precision while every one still bootstraps correctly within a tolerance on the
//! worst-case noise budget: the lowest over the seeds, which bounds what every ciphertext keeps,
//! not each ciphertext's own budget. It is a step of the precomputation, run only when a schedule
//! is wanted:
//!
//! ```text
//! let prepared = setup.prepare(module, &layout, scratch)?;           // every step at k
//! let levels = setup.calibrate_levels(module, &prepared, &keys_layout, &calibration, &mut source, scratch)?;
//! let prepared = setup.prepare_with_levels(module, &layout, &levels, scratch)?;
//! ```
//!
//! The schedule depends on the parameters, the keys layout and the secret's distribution, not on
//! the secret: the calibration never sees the application's secret, and its result can be stored
//! and passed to [`GBFVBootstrappingSetup::prepare_with_levels`] again.

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig};
use poulpy_core::{
    Distribution, GLWEAutomorphismKeyEncryptSk, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWEBytesOf, GLWESecretPreparedFactory, GLWESecretSampling,
        GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    layouts::{
        Degree, GLWELayout, GLWESecretAlloc, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, ModuleCoreAlloc, TorusPrecision,
    },
};
use poulpy_hal::{
    api::{ModuleN, VecZnxSwitchRing},
    layouts::{Module, ScratchArena},
    source::Source,
};

use crate::{
    api::{
        GBFVBootstrappingOps, GBFVDecryptOps, GBFVEncodingHostOps, GBFVEncryptOps, GBFVLinearMapOps, GBFVMulOps,
        GBFVNoiseHostOps, GBFVPlaintextModulusPreparedFactory, GBFVPlaintextPreparedFactory, GBFVPolynomialOps,
        GBFVScaledTraceOps,
    },
    layouts::{
        GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels, GBFVBootstrappingSetup,
        GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextAlloc,
        GBFVPlaintextModulusPrepared, GBFVPlaintextOwned, ScratchArenaTakeGBFVCiphertext, validation::check_scratch,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl, GBFVPolynomialImpl},
};

/// The parameters of [`GBFVBootstrappingSetup::calibrate_levels`].
#[derive(Clone, Copy, Debug)]
pub struct GBFVBootstrappingCalibration {
    /// The number of seeds, each drawing its own dense secret, keys and encryption.
    pub seeds: usize,
    /// The noise budget the schedule may lose, in bits: the lowest budget of the seeds after
    /// bootstrapping on the schedule stays at most this much below their lowest without one. It
    /// bounds the worst-case budget, not each ciphertext's: the rounding a schedule adds is about
    /// the same for every ciphertext, so one whose noise is lower than usual loses more of its
    /// own budget, a few bits, while staying above the worst case.
    pub tolerance_bits: f64,
    /// The distribution of the application's dense secret, which the throwaway secrets are drawn
    /// from: the noise, and so the schedule, depends on it. Pass the distribution the
    /// application's secret records (`SecretSpec::of(&sk).dist`).
    pub dense: Distribution,
    /// The sparse precision of the inner product the bootstrapping runs with.
    pub sparse_k: TorusPrecision,
}

impl GBFVBootstrappingCalibration {
    /// Five seeds and a tolerance of 1 bit, for a dense secret of the distribution `dense` and the
    /// sparse precision `sparse_k`.
    pub fn new(dense: Distribution, sparse_k: TorusPrecision) -> Self {
        Self {
            seeds: 5,
            tolerance_bits: 1.0,
            dense,
            sparse_k,
        }
    }
}

/// One seed of a calibration: its secret, keys and encryption.
struct CalibrationSeed<BE: GBFVEncryptionImpl> {
    sk: poulpy_core::layouts::GLWESecretPrepared<BE::OwnedBuf, BE>,
    keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>,
    ct: GBFVCiphertextOwned<BE>,
}

impl<BE> GBFVBootstrappingSetup<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl,
    Module<BE>: GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVPlaintextPreparedFactory<BE>
        + GBFVPlaintextAlloc<BE>
        + GBFVScaledTraceOps<BE>
        + GBFVBootstrappingOps<BE>
        + GBFVEncryptOps<BE>
        + GBFVDecryptOps<BE>
        + GBFVNoiseHostOps<BE>
        + GBFVEncodingHostOps<BE>
        + GBFVCiphertextAlloc<BE>
        + ModuleN
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWESecretSampling<BE>
        + GLWESecretPreparedFactory<BE>
        + GLWEAutomorphismKeyEncryptSk<BE>
        + GLWETensorKeyEncryptSk<BE>
        + GLWESwitchingKeyEncryptSk<BE>
        + GLWEAutomorphismKeyPreparedFactory<BE>
        + GLWETensorKeyPreparedFactory<BE>
        + GLWESwitchingKeyPreparedFactory<BE>
        + VecZnxSwitchRing<BE>,
{
    /// Scratch of [`Self::calibrate_levels`] for the setup `prepared` without a schedule
    /// ([`Self::prepare`]) and keys of the layouts `keys_layout`: the largest of the generation and
    /// preparation of the keys, of the preparation of the setup and of the plaintext modulus, of
    /// the encoding and encryption of the slots, and of the bootstrapped ciphertext, carved,
    /// beside its bootstrapping, decryption, slot retrieval and noise measurement.
    /// A schedule only lowers precisions, so the setup without one bounds every candidate.
    pub fn calibrate_levels_tmp_bytes(
        &self,
        module: &Module<BE>,
        prepared: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
        calibration: &GBFVBootstrappingCalibration,
    ) -> usize {
        let layout: GLWELayout = *prepared.layout();
        let encoder = self.moduli().encoder();
        let pt: GBFVPlaintextOwned<BE> =
            module.gbfv_plaintext_alloc(Degree(self.params().dim as u32), layout.base2k, encoder.plaintext_min_k());
        let t_prepared: GBFVPlaintextModulusPrepared<BE> =
            module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&self.moduli().t().prepared_layout(&layout, pt.encoded_k()));
        let bootstrap: usize = match self.params().variant {
            GBFVBootstrappingVariant::Ring { .. } => {
                module.gbfv_ring_bootstrap_tmp_bytes(&layout, &layout, prepared, calibration.sparse_k, keys_layout)
            }
            GBFVBootstrappingVariant::Field { .. } => {
                module.gbfv_field_bootstrap_tmp_bytes(&layout, &layout, prepared, calibration.sparse_k, keys_layout)
            }
        };
        [
            keys_layout.generate_tmp_bytes(module),
            keys_layout.prepare_tmp_bytes(module),
            self.prepare_tmp_bytes(module, &layout),
            module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&t_prepared),
            module.gbfv_encoding_host_tmp_bytes(self.params().dim, encoder),
            module.gbfv_encrypt_sk_tmp_bytes(&layout, &pt, &t_prepared),
            // The bootstrapped ciphertext, carved, beside its bootstrapping, decryption, slot
            // retrieval and noise measurement.
            BE::scratch_aligned(module.glwe_bytes_of_from_infos(&layout))
                + bootstrap
                    .max(module.gbfv_decrypt_tmp_bytes(&layout, &t_prepared))
                    .max(module.gbfv_encoding_host_tmp_bytes(self.params().dim, encoder))
                    .max(module.gbfv_noise_budget_host_tmp_bytes(&layout)),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    /// Calibrates a precision schedule for the setup `prepared` without a schedule
    /// ([`Self::prepare`]) and keys of the layouts `keys_layout`, by measurement: for each of
    /// `calibration.seeds` seeds drawn from `source`, a throwaway dense secret of the distribution
    /// `calibration.dense`, its bootstrapping keys and an encryption of random
    /// slots. Starting from every step at the precision of the layout with no drop, each
    /// precision is lowered by whole limbs to the lowest at which every seed still bootstraps to
    /// the expected slots and the lowest noise budget of the seeds stays at most
    /// `calibration.tolerance_bits` below their lowest without a schedule. The knobs share that
    /// tolerance, so they go in the order of the time they save: the leading precision, no lower
    /// than the sparse precision `calibration.sparse_k` the inner product reads, the polynomial's
    /// precision and its drop (by 4 bits, up to 16), the CoeffToSlot stages and the deferred
    /// SlotToCoeff stages. Each lowest is found by a binary search, the budget falling with the
    /// precision. The result is deterministic for a given `source`.
    ///
    /// The calibration bootstraps about six times per seed and knob, with key generation per
    /// seed: it is far heavier than [`Self::prepare`], and its result can be stored and passed
    /// to [`Self::prepare_with_levels`] again.
    ///
    /// # Errors
    ///
    /// When `calibration` has no seed, a negative tolerance or a dense distribution it cannot draw
    /// at the ciphertext degree (`ZERO`, `NONE`, `ENCAPSULATED`, a weight above the degree, a
    /// probability outside `[0, 1]`, a block not dividing the degree), `prepared` has a schedule, the
    /// bootstrapping without a schedule does not decrypt to the expected slots, a step of the
    /// calibration refuses its operands, or `scratch` is below [`Self::calibrate_levels_tmp_bytes`].
    pub fn calibrate_levels(
        &self,
        module: &Module<BE>,
        prepared: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
        calibration: &GBFVBootstrappingCalibration,
        source: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVBootstrappingLevels> {
        const OP: &str = "gbfv bootstrapping calibration";
        ensure!(calibration.seeds > 0, "{OP}: the calibration needs a seed");
        ensure!(calibration.tolerance_bits >= 0.0, "{OP}: the tolerance must not be negative");
        let n: usize = prepared.layout().n.as_usize();
        ensure!(
            match calibration.dense {
                Distribution::TernaryFixed(h) | Distribution::BinaryFixed(h) => h <= n,
                Distribution::TernaryProb(prob) | Distribution::BinaryProb(prob) => (0.0..=1.0).contains(&prob),
                Distribution::BinaryBlock(block) => block > 0 && n.is_multiple_of(block),
                Distribution::ENCAPSULATED(_) | Distribution::ZERO | Distribution::NONE => false,
            },
            "{OP}: the calibration cannot draw a dense secret of {:?} at degree {n}",
            calibration.dense
        );
        let layout: GLWELayout = *prepared.layout();
        let k: TorusPrecision = layout.k;
        let full: GBFVBootstrappingLevels = self.full_levels(k);
        ensure!(
            prepared.levels() == &full,
            "{OP}: the setup must be prepared without a schedule"
        );
        check_scratch(
            OP,
            self.calibrate_levels_tmp_bytes(module, prepared, keys_layout, calibration),
            scratch.available(),
        )?;

        let encoder = self.moduli().encoder();
        let p: UBig = encoder.characteristic().clone();
        let (dim, nb): (usize, usize) = (self.params().dim, self.nb_slots());
        // The plaintext of the slots and `t` prepared for it.
        let mut pt: GBFVPlaintextOwned<BE> =
            module.gbfv_plaintext_alloc(Degree(dim as u32), layout.base2k, encoder.plaintext_min_k());
        let mut t_prepared: GBFVPlaintextModulusPrepared<BE> =
            module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&self.moduli().t().prepared_layout(&layout, pt.encoded_k()));
        module.gbfv_plaintext_modulus_prepare_host(&mut t_prepared, self.moduli().t(), scratch)?;

        // Random slots, in `[0, p)` for ring bootstrapping and in `[0, aux)` for field
        // bootstrapping, and the slots their bootstrapping decrypts to.
        let lut: Option<&[UBig]> = match &self.params().variant {
            GBFVBootstrappingVariant::Ring { .. } => None,
            GBFVBootstrappingVariant::Field { lut, .. } => Some(lut),
        };
        let range: UBig = lut.map_or(p.clone(), |lut| UBig::from(lut.len()));
        let slots: Vec<UBig> = (0..nb).map(|_| UBig::from(source.next_u128()) % &range).collect();
        let expected: Vec<UBig> = slots
            .iter()
            .map(|m| match lut {
                None => m % &p,
                Some(lut) => &lut[usize::try_from(m).expect("a slot below the auxiliary modulus")] % &p,
            })
            .collect();
        let embedded: Vec<IBig> = slots.iter().cloned().map(IBig::from).collect();
        module.gbfv_embed_in_slots_host(encoder, &mut pt, &embedded, dim / nb, scratch)?;

        // Each seed: a throwaway secret, its keys and an encryption.
        let mut seeds: Vec<CalibrationSeed<BE>> = Vec::with_capacity(calibration.seeds);
        for _ in 0..calibration.seeds {
            let mut seed: Source = Source::new(source.new_seed());
            let mut raw = module.glwe_secret_alloc_from_infos(&layout);
            match calibration.dense {
                Distribution::TernaryFixed(h) => module.glwe_secret_fill_ternary_hw(&mut raw, h, &mut seed),
                Distribution::TernaryProb(prob) => module.glwe_secret_fill_ternary_prob(&mut raw, prob, &mut seed),
                Distribution::BinaryFixed(h) => module.glwe_secret_fill_binary_hw(&mut raw, h, &mut seed),
                Distribution::BinaryProb(prob) => module.glwe_secret_fill_binary_prob(&mut raw, prob, &mut seed),
                Distribution::BinaryBlock(block) => module.glwe_secret_fill_binary_block(&mut raw, block, &mut seed),
                Distribution::ENCAPSULATED(_) | Distribution::ZERO | Distribution::NONE => {
                    unreachable!("checked at entry")
                }
            }
            let mut sk = module.glwe_secret_prepared_alloc_from_infos(&layout);
            module.glwe_secret_prepare(&mut sk, &raw);
            let (mut xs, mut xe, mut xa) = (
                Source::new(seed.new_seed()),
                Source::new(seed.new_seed()),
                Source::new(seed.new_seed()),
            );
            let keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> = self
                .generate_keys(module, &raw, keys_layout, &mut xs, &mut xe, &mut xa, scratch)?
                .prepare(module, scratch)?;
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.gbfv_encrypt_sk(&mut ct, &pt, &t_prepared, &sk, &mut xe, &mut xa, scratch)?;
            seeds.push(CalibrationSeed { sk, keys, ct });
        }

        // The lowest budget of the seeds on the setup `setup`, into destinations of the
        // precision `out_k`, or `None` when a seed does not decrypt to the expected slots.
        let lowest_budget = |setup: &GBFVBootstrappingSetupPrepared<BE>,
                             out_k: TorusPrecision,
                             scratch: &mut ScratchArena<'_, BE>|
         -> Result<Option<f64>> {
            let out_layout: GLWELayout = GLWELayout { k: out_k, ..layout };
            // `t` prepared for the destinations' precision, at which they decrypt.
            let mut t_out: GBFVPlaintextModulusPrepared<BE> = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(
                &self.moduli().t().prepared_layout(&out_layout, pt.encoded_k()),
            );
            module.gbfv_plaintext_modulus_prepare_host(&mut t_out, self.moduli().t(), scratch)?;
            let mut lowest: f64 = f64::INFINITY;
            for seed in &seeds {
                let (mut out, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&out_layout);
                match self.params().variant {
                    GBFVBootstrappingVariant::Ring { .. } => module.gbfv_ring_bootstrap(
                        setup,
                        &mut out,
                        &seed.ct,
                        calibration.sparse_k,
                        &seed.keys,
                        keys_layout,
                        &mut rest,
                    )?,
                    GBFVBootstrappingVariant::Field { .. } => module.gbfv_field_bootstrap(
                        setup,
                        &mut out,
                        &seed.ct,
                        calibration.sparse_k,
                        &seed.keys,
                        keys_layout,
                        &mut rest,
                    )?,
                }
                let pt_k: TorusPrecision =
                    TorusPrecision((self.moduli().t().plaintext_min_k().as_u32()).next_multiple_of(layout.base2k.as_u32()));
                let mut decrypted: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(layout.n, layout.base2k, pt_k);
                module.gbfv_decrypt(&mut decrypted, &out, &t_out, &seed.sk, &mut rest)?;
                // The result lives in the subring of degree `dim`, whose slots it holds.
                let mut subring: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(Degree(dim as u32), layout.base2k, pt_k);
                {
                    let mut res = GLWEToBackendMut::<BE>::to_backend_mut(&mut subring);
                    let a = GLWEToBackendRef::<BE>::to_backend_ref(&decrypted);
                    module.vec_znx_switch_ring(res.data_mut(), 0, a.data(), 0);
                }
                let mut got: Vec<UBig> = vec![UBig::ZERO; nb];
                module.gbfv_retrieve_slots_host(encoder, &mut got, &subring, dim / nb, &mut rest)?;
                if got.iter().zip(&expected).any(|(got, want)| got % &p != *want) {
                    return Ok(None);
                }
                lowest = lowest.min(module.gbfv_noise_budget_host(&out, &seed.sk, &mut rest)?);
            }
            Ok(Some(lowest))
        };
        let baseline: f64 = lowest_budget(prepared, k, scratch)?.ok_or_else(|| {
            anyhow::anyhow!("{OP}: the bootstrapping without a schedule does not decrypt to the expected slots")
        })?;
        let fits = |levels: &GBFVBootstrappingLevels, scratch: &mut ScratchArena<'_, BE>| -> Result<bool> {
            let candidate: GBFVBootstrappingSetupPrepared<BE> = self.prepare_with_levels(module, &layout, levels, scratch)?;
            let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
            Ok(lowest_budget(&candidate, out_k, scratch)?.is_some_and(|budget| budget >= baseline - calibration.tolerance_bits))
        };

        // Binary search of the lowest value of one knob, by `step`, between its current value
        // and `bound` (the highest drop when `ascending`): the last candidate that fits.
        let lowest = |levels: &mut GBFVBootstrappingLevels,
                      knob: &dyn Fn(&mut GBFVBootstrappingLevels) -> &mut TorusPrecision,
                      step: u32,
                      bound: u32,
                      ascending: bool,
                      scratch: &mut ScratchArena<'_, BE>|
         -> Result<()> {
            let current: u32 = knob(levels).as_u32();
            let candidates: Vec<u32> = if ascending {
                (0..).map(|i| current + i * step).take_while(|&v| v <= bound).collect()
            } else {
                (0..)
                    .map_while(|i: u32| current.checked_sub(i * step))
                    .take_while(|&v| v >= bound)
                    .collect()
            };
            let (mut good, mut bad): (usize, usize) = (0, candidates.len());
            while bad - good > 1 {
                let mid: usize = (good + bad) / 2;
                let mut candidate: GBFVBootstrappingLevels = levels.clone();
                *knob(&mut candidate) = TorusPrecision(candidates[mid]);
                if fits(&candidate, scratch)? {
                    good = mid;
                } else {
                    bad = mid;
                }
            }
            *knob(levels) = TorusPrecision(candidates[good]);
            Ok(())
        };

        let limb: u32 = layout.base2k.as_u32();
        let sparse_floor: u32 = calibration.sparse_k.as_u32().div_ceil(limb).max(1) * limb;
        let mut levels: GBFVBootstrappingLevels = full;
        lowest(
            &mut levels,
            &|l| &mut l.leading_k,
            limb,
            sparse_floor.min(k.as_u32()),
            false,
            scratch,
        )?;
        lowest(&mut levels, &|l| &mut l.poly_k, limb, limb, false, scratch)?;
        lowest(&mut levels, &|l| &mut l.poly_level_drop, 4, 16, true, scratch)?;
        for i in 0..levels.cts_k.len() {
            lowest(&mut levels, &move |l| &mut l.cts_k[i], limb, limb, false, scratch)?;
        }
        for i in 0..levels.deferred_k.len() {
            lowest(&mut levels, &move |l| &mut l.deferred_k[i], limb, limb, false, scratch)?;
        }
        Ok(levels)
    }
}
