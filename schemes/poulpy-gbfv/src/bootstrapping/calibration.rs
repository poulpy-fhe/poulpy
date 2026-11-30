//! Calibration of the precision schedule of bootstrapping, by measurement.
//!
//! GBFV has no scale arithmetic to derive the precision of each step from, so the schedule
//! ([`GBFVBootstrappingLevels`]) is measured: [`GBFVBootstrappingSetup::calibrate_levels`]
//! bootstraps ciphertexts under throwaway secrets and keys of the application's distribution and
//! lowers each precision, one point at a time, while every one still bootstraps correctly and
//! most keep their noise budget within a tolerance. It is a step of the precomputation, run only
//! when a schedule is wanted:
//!
//! ```text
//! let full = setup.full_levels(layout.k, calibration.sparse_k);       // every step at k
//! let prepared = setup.prepare(module, &layout, &full, scratch)?;
//! let levels = setup.calibrate_levels(module, &prepared, &keys_layout, &calibration, &mut source, scratch)?.levels;
//! let prepared = setup.prepare(module, &layout, &levels, scratch)?;
//! ```
//!
//! The schedule depends on the parameters, the keys layout and the secret's distribution, not on
//! the secret: the calibration never sees the application's secret, and its result can be stored
//! and passed to [`GBFVBootstrappingSetup::prepare`] again.

use std::sync::Arc;

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig};
use poulpy_core::{
    Distribution, GLWEAutomorphismKeyEncryptSk, GLWESwitchingKeyEncryptSk, GLWETensorKeyEncryptSk,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWEBytesOf, GLWEPlaintextBytesOf, GLWESecretPreparedFactory, GLWESecretSampling,
        GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    layouts::{
        Degree, GLWELayout, GLWEPlaintextLayout, GLWESecretAlloc, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos,
        ModuleCoreAlloc, TorusPrecision,
    },
};
use poulpy_hal::{
    api::{ModuleN, VecZnxSwitchRing},
    execution::{for_each_with_scratch, worker_count, worker_scratch_bytes},
    layouts::{Module, ScratchArena},
    source::Source,
};

use crate::{
    api::{
        GBFVBootstrappingOps, GBFVDecryptOps, GBFVEncodingHostOps, GBFVEncryptOps, GBFVLinearTransformationOps,
        GBFVLinearTransformationPreparedFactory, GBFVMulOps, GBFVNoiseHostOps, GBFVPlaintextModulusPreparedFactory,
        GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory, GBFVRightOperandPreparedFactory, GBFVScaledTraceOps,
    },
    layouts::{
        GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels, GBFVBootstrappingSetup,
        GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextAlloc,
        GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedLayout, GBFVPlaintextOwned, ScratchArenaTakeGBFVCiphertext,
        ScratchArenaTakeGBFVPlaintext, validation::check_scratch,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
};

/// The parameters of [`GBFVBootstrappingSetup::calibrate_levels`].
#[derive(Clone, Copy, Debug)]
pub struct GBFVBootstrappingCalibration {
    /// The number of seeds, each drawing its own dense secret, keys and encryption.
    pub seeds: usize,
    /// The number of threads the seeds of a round run on, through the backend's task executor:
    /// the arena holds one share per worker, `worker_count(threads, seeds)` of them on a parallel
    /// executor and one on a serial executor.
    pub threads: usize,
    /// The noise budget each point of the schedule may lose on its own, in bits: with every other
    /// point at full precision, a majority of the seeds keep their budget within this much of
    /// their own without a schedule. The points' losses add up in the schedule, and a ciphertext
    /// whose noise is lower than usual loses more of its own budget.
    pub tolerance_bits: f64,
    /// The noise budget the combined schedule may lose, in bits: with every point at its
    /// calibrated precision, every seed must still decrypt correctly and a majority keep its
    /// budget within this much of its own without a schedule, or the calibration fails. The
    /// points' losses add up, and the budget of a single bootstrapping varies by a bit or two.
    pub combined_tolerance_bits: f64,
    /// The distribution of the application's dense secret, which the throwaway secrets are drawn
    /// from: the noise, and so the schedule, depends on it. Pass the distribution the
    /// application's secret records (`SecretSpec::of(&sk).dist`).
    pub dense: Distribution,
    /// The sparse precision of the inner product the bootstrapping runs with.
    pub sparse_k: TorusPrecision,
}

impl GBFVBootstrappingCalibration {
    /// Five seeds on one thread, a tolerance of 1 bit per point and of 5 bits for the combined
    /// schedule, for a dense secret of the distribution `dense` and the sparse precision `sparse_k`.
    pub fn new(dense: Distribution, sparse_k: TorusPrecision) -> Self {
        Self {
            seeds: 5,
            threads: 1,
            tolerance_bits: 1.0,
            combined_tolerance_bits: 5.0,
            dense,
            sparse_k,
        }
    }
}

/// The result of [`GBFVBootstrappingSetup::calibrate_levels`]: the schedule and the worst-case
/// noise budget the calibration measured without it.
#[derive(Clone, Debug, PartialEq)]
pub struct GBFVCalibratedLevels {
    /// The calibrated precision schedule.
    pub levels: GBFVBootstrappingLevels,
    /// The lowest noise budget, in bits, of the calibration's bootstrappings without a schedule:
    /// a reference for the worst case a ciphertext bootstrapped on the schedule should stay near.
    pub worst_case_budget: f64,
}

/// One seed of a calibration: its secret, keys and encryption.
struct CalibrationSeed<BE: GBFVEncryptionImpl> {
    sk: poulpy_core::layouts::GLWESecretPrepared<BE::OwnedBuf, BE>,
    keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>,
    ct: GBFVCiphertextOwned<BE>,
}

impl<BE> GBFVBootstrappingSetup<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVLinearTransformationOps<BE>
        + GBFVLinearTransformationPreparedFactory<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVPlaintextModulusPreparedFactory<BE>
        + GBFVRightOperandPreparedFactory<BE>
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
    /// Scratch of [`Self::calibrate_levels`] for the setup `prepared` on the full schedule
    /// ([`Self::full_levels`]) and keys of the layouts `keys_layout`: the largest of the generation and
    /// preparation of the keys, of the preparation of the setup and of the plaintext modulus, of
    /// the encoding and encryption of the slots, and of the seeds of a round, one share each for
    /// `worker_count(calibration.threads, calibration.seeds)` workers of the backend's executor
    /// (one on a serial executor): the bootstrapped ciphertext, carved, beside its bootstrapping,
    /// decryption, slot retrieval and noise measurement.
    ///
    /// # Panics
    ///
    /// When `calibration.threads` is zero, or the size overflows `usize`.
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
        let (pt, t_layout) = self.calibration_layouts(&layout);
        [
            self.generate_keys_tmp_bytes(module, keys_layout),
            keys_layout.prepare_tmp_bytes(module),
            self.prepare_tmp_bytes(module, &layout, prepared.levels()),
            module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&t_layout),
            module.gbfv_encoding_host_tmp_bytes(self.params().dim, encoder),
            module.gbfv_encrypt_sk_tmp_bytes(&layout, &pt, &t_layout),
            // The seeds of a round, each on its own share.
            worker_count::<BE::TaskExecutor>(calibration.threads, calibration.seeds)
                .checked_mul(self.calibration_seed_tmp_bytes(module, prepared, keys_layout))
                .expect("gbfv bootstrapping calibration: scratch size overflows usize"),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    /// The layouts of the plaintext of the calibration's slots, at the subring's degree, and of
    /// `t` prepared for it and the ciphertexts of `layout`.
    fn calibration_layouts(&self, layout: &GLWELayout) -> (GLWEPlaintextLayout, GBFVPlaintextModulusPreparedLayout) {
        let pt: GLWEPlaintextLayout = GLWEPlaintextLayout {
            n: Degree(self.params().dim as u32),
            base2k: layout.base2k,
            k: self.moduli().encoder().plaintext_min_k(),
        };
        let t_layout: GBFVPlaintextModulusPreparedLayout = self.moduli().t().prepared_layout(layout, pt.encoded_k());
        (pt, t_layout)
    }

    /// The plaintext of the calibration's slots and `t` allocated for it and the ciphertexts of
    /// `layout`, unprepared, at their [`Self::calibration_layouts`].
    fn calibration_plaintext(
        &self,
        module: &Module<BE>,
        layout: &GLWELayout,
    ) -> (GBFVPlaintextOwned<BE>, GBFVPlaintextModulusPrepared<BE>) {
        let (pt, t_layout) = self.calibration_layouts(layout);
        (
            module.gbfv_plaintext_alloc(pt.n, pt.base2k, pt.k),
            module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&t_layout),
        )
    }

    /// The arena share of one seed's run, aligned for a worker: the bootstrapped ciphertext, its
    /// decryption and the decryption's subring projection, carved, beside the bootstrapping,
    /// decryption, slot retrieval and noise measurement.
    fn calibration_seed_tmp_bytes(
        &self,
        module: &Module<BE>,
        prepared: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize {
        let layout: GLWELayout = *prepared.layout();
        let encoder = self.moduli().encoder();
        let (_, t_layout) = self.calibration_layouts(&layout);
        let bootstrap: usize = module.gbfv_bootstrap_tmp_bytes(&layout, &layout, prepared, keys_layout);
        let pt_k: TorusPrecision =
            TorusPrecision((self.moduli().t().plaintext_min_k().as_u32()).next_multiple_of(layout.base2k.as_u32()));
        let plaintext = |n: Degree| {
            BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&GLWEPlaintextLayout {
                n,
                base2k: layout.base2k,
                k: pt_k,
            }))
        };
        let nested: usize = bootstrap
            .max(module.gbfv_decrypt_tmp_bytes(&layout, &t_layout))
            .max(module.gbfv_encoding_host_tmp_bytes(self.params().dim, encoder))
            .max(module.gbfv_noise_budget_host_tmp_bytes(&layout));
        worker_scratch_bytes::<BE>(
            [
                BE::scratch_aligned(module.glwe_bytes_of_from_infos(&layout)),
                plaintext(layout.n),
                plaintext(Degree(self.params().dim as u32)),
            ]
            .into_iter()
            .try_fold(nested, usize::checked_add)
            .expect("gbfv bootstrapping calibration: scratch size overflows usize"),
        )
    }

    /// Calibrates a precision schedule for the setup `prepared` on the full schedule of
    /// `calibration.sparse_k` ([`Self::full_levels`]) and keys of the layouts `keys_layout`, by measurement: for each of
    /// `calibration.seeds` seeds drawn from `source`, a throwaway dense secret of the distribution
    /// `calibration.dense`, its bootstrapping keys and an encryption of random slots. Each point of
    /// the schedule is calibrated on its own, every other point at the precision of the layout with
    /// no drop, but for the drop, which counts from the polynomial's precision and is calibrated at
    /// the one found: its precision is lowered by whole limbs to the lowest at which every seed
    /// still bootstraps to the expected slots and a majority of the seeds keep their noise budget
    /// within `calibration.tolerance_bits` of their own without a schedule. The
    /// points are the leading precision, no lower than the sparse precision `calibration.sparse_k`
    /// the inner product reads, the polynomial's precision and its drop (by 4 bits, up to 16), the
    /// CoeffToSlot stages and the deferred SlotToCoeff stages; each lowest is found by a binary
    /// search, the budget falling with the precision. The schedule takes every point at its
    /// lowest, and the result also holds the lowest budget of the seeds without a schedule, the
    /// worst case to compare with. As the points were calibrated one at a time, the combined
    /// schedule is checked once more on the seeds, within `calibration.combined_tolerance_bits`.
    /// It is deterministic for a given `source`.
    ///
    /// The calibration bootstraps about six times per seed and knob, with key generation per
    /// seed: it is far heavier than [`Self::prepare`], and its result can be stored and passed
    /// to [`Self::prepare`] again. The seeds of a candidate run in rounds through the
    /// backend's task executor on `calibration.threads` threads, each on its own share of the
    /// arena (one at a time on a serial executor), and a candidate stops after the round in which
    /// a majority within the tolerance becomes unreachable.
    ///
    /// # Errors
    ///
    /// When `calibration` has no seed or no thread, a negative tolerance or a dense distribution it cannot draw
    /// at the ciphertext degree (`ZERO`, `NONE`, `ENCAPSULATED`, a weight above the degree, a
    /// probability outside `[0, 1]`, a block not dividing the degree), `prepared` was not prepared
    /// from this setup or not on the full schedule of `calibration.sparse_k`, the
    /// bootstrapping without a schedule does not decrypt to the expected slots, the combined
    /// schedule loses more than `calibration.combined_tolerance_bits` on most seeds, a step of the
    /// calibration refuses its operands, or `scratch` is below [`Self::calibrate_levels_tmp_bytes`].
    pub fn calibrate_levels(
        &self,
        module: &Module<BE>,
        prepared: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
        calibration: &GBFVBootstrappingCalibration,
        source: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVCalibratedLevels> {
        const OP: &str = "gbfv bootstrapping calibration";
        ensure!(calibration.seeds > 0, "{OP}: the calibration needs a seed");
        ensure!(calibration.threads > 0, "{OP}: the calibration needs a thread");
        ensure!(
            calibration.tolerance_bits >= 0.0 && calibration.combined_tolerance_bits >= 0.0,
            "{OP}: the tolerances must not be negative"
        );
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
        ensure!(
            Arc::ptr_eq(prepared.moduli(), self.moduli()) && prepared.params() == self.params(),
            "{OP}: the setup was prepared from another setup"
        );
        let full: GBFVBootstrappingLevels = self.full_levels(k, calibration.sparse_k);
        ensure!(
            prepared.levels() == &full,
            "{OP}: the setup must be prepared on the full schedule of the calibration's sparse precision"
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
        let (mut pt, mut t_prepared) = self.calibration_plaintext(module, &layout);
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
        module.gbfv_encode_slots_host(&mut pt, &embedded, dim / nb, encoder, scratch)?;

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

        // One seed bootstrapped on the setup `setup` into a destination of `out_layout`, decrypted
        // with `t_out`: its budget, or `None` when it does not decrypt to the expected slots.
        let run_seed = |setup: &GBFVBootstrappingSetupPrepared<BE>,
                        out_layout: &GLWELayout,
                        t_out: &GBFVPlaintextModulusPrepared<BE>,
                        seed: &CalibrationSeed<BE>,
                        scratch: &mut ScratchArena<'_, BE>|
         -> Result<Option<f64>> {
            let pt_k: TorusPrecision =
                TorusPrecision((self.moduli().t().plaintext_min_k().as_u32()).next_multiple_of(layout.base2k.as_u32()));
            let (mut out, rest) = scratch.borrow().take_gbfv_ciphertext_scratch(out_layout);
            let (mut decrypted, rest) = rest.take_gbfv_plaintext_scratch(layout.n, layout.base2k, pt_k);
            let (mut subring, mut rest) = rest.take_gbfv_plaintext_scratch(Degree(dim as u32), layout.base2k, pt_k);
            module.gbfv_bootstrap(&mut out, &seed.ct, setup, &seed.keys, &mut rest)?;
            module.gbfv_decrypt(&mut decrypted, &out, t_out, &seed.sk, &mut rest)?;
            // The result lives in the subring of degree `dim`, whose slots it holds.
            {
                let mut res = GLWEToBackendMut::<BE>::to_backend_mut(&mut subring);
                let a = GLWEToBackendRef::<BE>::to_backend_ref(&decrypted);
                module.vec_znx_switch_ring(res.data_mut(), 0, a.data(), 0);
            }
            let mut got: Vec<UBig> = vec![UBig::ZERO; nb];
            module.gbfv_decode_slots_host(&mut got, &subring, dim / nb, encoder, &mut rest)?;
            if got.iter().zip(&expected).any(|(got, want)| got % &p != *want) {
                return Ok(None);
            }
            Ok(Some(module.gbfv_noise_budget_host(&out, &seed.sk, &mut rest)?))
        };
        // The seeds bootstrapped on `setup` into destinations of the precision `out_k`, in rounds of
        // the executor's workers, each on its own share of the arena: their budgets, or `None` when
        // a seed does not decrypt to the expected slots. Against `reference` (each seed's budget
        // without a schedule and the tolerance), the rounds stop once a majority within the
        // tolerance can no longer be reached, the remaining seeds left out.
        let majority: usize = calibration.seeds / 2 + 1;
        let workers: usize = worker_count::<BE::TaskExecutor>(calibration.threads, calibration.seeds);
        let per_seed_bytes: usize = self.calibration_seed_tmp_bytes(module, prepared, keys_layout);
        let run = |setup: &GBFVBootstrappingSetupPrepared<BE>,
                   out_k: TorusPrecision,
                   reference: Option<(&[f64], f64)>,
                   scratch: &mut ScratchArena<'_, BE>|
         -> Result<Option<Vec<f64>>> {
            let out_layout: GLWELayout = GLWELayout { k: out_k, ..layout };
            // `t` prepared for the destinations' precision, at which they decrypt.
            let mut t_out: GBFVPlaintextModulusPrepared<BE> = module.gbfv_plaintext_modulus_prepared_alloc_from_infos(
                &self.moduli().t().prepared_layout(&out_layout, pt.encoded_k()),
            );
            module.gbfv_plaintext_modulus_prepare_host(&mut t_out, self.moduli().t(), scratch)?;
            let mut budgets: Vec<f64> = Vec::with_capacity(seeds.len());
            for round in seeds.chunks(workers) {
                let mut results: Vec<Option<Result<Option<f64>>>> = (0..round.len()).map(|_| None).collect();
                let (arenas, _) = scratch.borrow().split(round.len(), per_seed_bytes);
                for_each_with_scratch::<BE::TaskExecutor, BE, _, _>(&mut results, 0, arenas, &|index, result, scratch| {
                    *result = Some(run_seed(setup, &out_layout, &t_out, &round[index], scratch));
                });
                for result in results {
                    match result.expect("every seed of the round runs")? {
                        None => return Ok(None),
                        Some(budget) => budgets.push(budget),
                    }
                }
                if let Some((plain, tolerance)) = reference {
                    let failed: usize = budgets
                        .iter()
                        .zip(plain)
                        .filter(|&(budget, plain)| *budget < plain - tolerance)
                        .count();
                    if failed > calibration.seeds - majority {
                        break;
                    }
                }
            }
            Ok(Some(budgets))
        };
        let baseline: Vec<f64> = run(prepared, k, None, scratch)?.ok_or_else(|| {
            anyhow::anyhow!("{OP}: the bootstrapping without a schedule does not decrypt to the expected slots")
        })?;
        let worst_case_budget: f64 = baseline.iter().copied().fold(f64::INFINITY, f64::min);
        // A schedule fits within `tolerance` when every seed run decrypts to the expected slots and
        // a majority of all seeds keep their budget within `tolerance` of their own without a
        // schedule.
        let fits = |levels: &GBFVBootstrappingLevels, tolerance: f64, scratch: &mut ScratchArena<'_, BE>| -> Result<bool> {
            let candidate: GBFVBootstrappingSetupPrepared<BE> = self.prepare(module, &layout, levels, scratch)?;
            let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
            Ok(
                run(&candidate, out_k, Some((&baseline, tolerance)), scratch)?.is_some_and(|budgets| {
                    budgets
                        .iter()
                        .zip(&baseline)
                        .filter(|&(budget, plain)| *budget >= plain - tolerance)
                        .count()
                        >= majority
                }),
            )
        };

        // Binary search of the lowest value of one knob, by `step`, from its full value down to
        // `bound` (up to the highest drop when `ascending`), every other point at full precision:
        // the last candidate that fits goes into `levels`.
        let lowest = |levels: &mut GBFVBootstrappingLevels,
                      base: &GBFVBootstrappingLevels,
                      knob: &dyn Fn(&mut GBFVBootstrappingLevels) -> &mut TorusPrecision,
                      step: u32,
                      bound: u32,
                      ascending: bool,
                      scratch: &mut ScratchArena<'_, BE>|
         -> Result<()> {
            let mut base: GBFVBootstrappingLevels = base.clone();
            let current: u32 = knob(&mut base).as_u32();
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
                let mut candidate: GBFVBootstrappingLevels = base.clone();
                *knob(&mut candidate) = TorusPrecision(candidates[mid]);
                if fits(&candidate, calibration.tolerance_bits, scratch)? {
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
        let mut levels: GBFVBootstrappingLevels = full.clone();
        lowest(
            &mut levels,
            &full,
            &|l| &mut l.leading_k,
            limb,
            sparse_floor.min(k.as_u32()),
            false,
            scratch,
        )?;
        lowest(&mut levels, &full, &|l| &mut l.poly_k, limb, limb, false, scratch)?;
        // The drop counts from the polynomial's precision, so it is searched at the one found.
        let poly_base: GBFVBootstrappingLevels = GBFVBootstrappingLevels {
            poly_k: levels.poly_k,
            ..full.clone()
        };
        lowest(&mut levels, &poly_base, &|l| &mut l.poly_level_drop, 4, 16, true, scratch)?;
        for i in 0..levels.cts_k.len() {
            lowest(&mut levels, &full, &move |l| &mut l.cts_k[i], limb, limb, false, scratch)?;
        }
        for i in 0..levels.deferred_k.len() {
            lowest(&mut levels, &full, &move |l| &mut l.deferred_k[i], limb, limb, false, scratch)?;
        }
        // The points were calibrated one at a time: the schedule must also hold with all of them.
        ensure!(
            fits(&levels, calibration.combined_tolerance_bits, scratch)?,
            "{OP}: the combined schedule loses more than the combined tolerance on most seeds"
        );
        Ok(GBFVCalibratedLevels {
            levels,
            worst_case_budget,
        })
    }
}
