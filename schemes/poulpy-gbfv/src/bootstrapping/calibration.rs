//! Calibration of the precision schedule of bootstrapping, by measurement.
//!
//! GBFV has no scale arithmetic to derive the precision of each step from, so the schedule
//! ([`GBFVBootstrappingLevels`]) is measured: [`GBFVBootstrappingSetup::calibrate_levels`]
//! bootstraps one ciphertext per throwaway secret of the application's distribution on the full
//! schedule, measures its noise at each point of the schedule, and sets each precision at the
//! lowest whole limbs whose rounding error stays a margin below that noise. It is a step of the
//! precomputation, run only when a schedule is wanted:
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
    ComponentNoise, Distribution, GLWEAutomorphismKeyEncryptSk, GLWESwitchDegree, GLWESwitchingKeyEncryptSk,
    GLWETensorKeyEncryptSk,
    api::{
        GLWEAutomorphismKeyPreparedFactory, GLWEBytesOf, GLWEPlaintextBytesOf, GLWESecretPreparedFactory, GLWESecretSampling,
        GLWESwitchingKeyPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    layouts::{
        Degree, GLWELayout, GLWEPlaintextLayout, GLWESecretAlloc, GLWESecretPrepared, IntPolyInfos, ModuleCoreAlloc,
        TorusPrecision,
    },
};
use poulpy_hal::{
    api::ModuleN,
    execution::{for_each_with_scratch, worker_count, worker_scratch_bytes},
    layouts::{Module, Ring, ScratchArena, Standard},
    source::Source,
};

use crate::{
    api::{
        GBFVBootstrappingOps, GBFVDecryptOps, GBFVEncodingHostOps, GBFVEncryptOps, GBFVLinearTransformationOps,
        GBFVLinearTransformationPreparedFactory, GBFVModSwitchOps, GBFVMulOps, GBFVNoiseHostOps,
        GBFVPlaintextModulusPreparedFactory, GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory,
        GBFVRightOperandPreparedFactory, GBFVScaledTraceOps,
    },
    layouts::{
        GBFVBootstrappingKeysLayout, GBFVBootstrappingKeysPrepared, GBFVBootstrappingLevels, GBFVBootstrappingModulus,
        GBFVBootstrappingSetup, GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextAlloc,
        GBFVCiphertextOwned, GBFVCiphertextToBackendRef, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextModulusPreparedLayout, GBFVPlaintextOwned, ScratchArenaTakeGBFVCiphertext, ScratchArenaTakeGBFVPlaintext,
        layout_at, validation::check_scratch,
    },
    numerics::tail_factor,
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    reference::bootstrapping::{
        GBFVBootstrapObserver, GBFVBootstrapPoint, gbfv_bootstrap_observed, gbfv_bootstrap_observed_tmp_bytes,
    },
};

/// The parameters of [`GBFVBootstrappingSetup::calibrate_levels`].
#[derive(Clone, Copy, Debug)]
pub struct GBFVBootstrappingCalibration {
    /// The number of throwaway secrets, each with its keys and one bootstrapping: each point of
    /// the schedule follows the lowest noise they measure there.
    pub seeds: usize,
    /// The number of threads the secrets' bootstrappings run on, through the backend's task
    /// executor: the arena holds one share per worker, `worker_count(threads, seeds)` of them on
    /// a parallel executor and one on a serial executor.
    pub threads: usize,
    /// The noise budget the schedule may lose against the full schedule, in bits, positive: it
    /// sets the margin each point keeps below the noise it rounds
    /// ([`GBFVBootstrappingSetup::calibrate_levels`]).
    pub tolerance_bits: f64,
    /// The distribution of the application's dense secret, which the throwaway secrets are drawn
    /// from: the noise, and so the schedule, depends on it. Pass the distribution the
    /// application's secret records (`SecretDescription::from(&sk).dist`).
    pub dense: Distribution,
    /// The sparse precision of the mod raise the bootstrapping runs with.
    pub sparse_k: TorusPrecision,
}

impl GBFVBootstrappingCalibration {
    /// Two secrets on one thread and a tolerance of 1 bit, for a dense secret of the
    /// distribution `dense` and the sparse precision `sparse_k`.
    pub fn new(dense: Distribution, sparse_k: TorusPrecision) -> Self {
        Self {
            seeds: 2,
            threads: 1,
            tolerance_bits: 1.0,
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

/// One secret of a calibration: its keys and its encryption, switched down to the probe precision
/// ([`probe_k`]).
struct CalibrationSecret<BE: GBFVEncryptionImpl> {
    sk: GLWESecretPrepared<BE::OwnedBuf, BE>,
    keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>,
    ct: GBFVCiphertextOwned<BE>,
}

/// What one secret's bootstrapping measured: at each point, the level `B + log2 |t|_2` of the
/// noise, `B` the budget under the plaintext modulus `t` the ciphertext records there, which is
/// `-1 - log2(tail_factor(n) sigma)` for a noise of standard deviation `sigma` in the phase.
#[derive(Default)]
struct Measured {
    /// At the input of the mod raise.
    mod_raise_input: f64,
    /// At the output of each CoeffToSlot stage.
    cts: Vec<f64>,
    /// At the input of the polynomial.
    poly: f64,
    /// The budget a square of the polynomial's input loses against it, in bits.
    square_growth: f64,
    /// At the output of each deferred SlotToCoeff stage.
    deferred: Vec<f64>,
    /// The budget of the bootstrapped ciphertext.
    budget: f64,
}

/// The observer of one secret's bootstrapping, which measures its noise at each point and squares
/// the polynomial's input.
struct Probe<'a, BE: GBFVEncryptionImpl> {
    module: &'a Module<BE>,
    sk: &'a GLWESecretPrepared<BE::OwnedBuf, BE>,
    keys: &'a GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE>,
    poly_ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
    /// The four moduli of the setup, which the ciphertexts record by their identifiers.
    moduli: [&'a GBFVPlaintextModulus; 4],
    measured: Measured,
}

impl<BE> GBFVBootstrapObserver<BE> for Probe<'_, BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64>,
    Module<BE>: GBFVNoiseHostOps<BE> + GBFVMulOps<BE>,
{
    fn observe<C: GBFVCiphertextToBackendRef<BE>>(
        &mut self,
        point: GBFVBootstrapPoint,
        ct: &C,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let t: &GBFVPlaintextModulus = ct
            .ptxt_mod_id()
            .and_then(|id| self.moduli.into_iter().find(|t| t.id() == id))
            .expect("every step records one of the bootstrapping moduli");
        let budget: f64 = self.module.gbfv_noise_budget_host(ct, t, self.sk, scratch)?;
        let level: f64 = budget + log2_norm(t);
        let measured: &mut Measured = &mut self.measured;
        match point {
            GBFVBootstrapPoint::ModRaiseInput => measured.mod_raise_input = level,
            GBFVBootstrapPoint::CoeffToSlot(_) => measured.cts.push(level),
            GBFVBootstrapPoint::PolynomialInput => {
                measured.poly = level;
                let (mut square, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(ct);
                self.module
                    .gbfv_square(&mut square, ct, self.poly_ptxt_mod, self.keys, &mut rest)?;
                measured.square_growth = budget - self.module.gbfv_noise_budget_host(&square, t, self.sk, &mut rest)?;
            }
            GBFVBootstrapPoint::Deferred(_) => measured.deferred.push(level),
        }
        Ok(())
    }
}

/// `log2 |t|_2`, the Euclidean norm of the coefficients of `t`.
fn log2_norm(t: &GBFVPlaintextModulus) -> f64 {
    let squares: f64 = t
        .ptxt_mod()
        .iter()
        .map(|c| {
            let c: f64 = c.to_f64().value();
            c * c
        })
        .sum();
    0.5 * squares.log2()
}

/// The lowest leading precision of a schedule for the ciphertexts of `layout`: the whole limbs
/// covering the sparse precision `sparse_k` the mod raise reads, at most the precision of
/// `layout`.
fn leading_floor(layout: &GLWELayout, sparse_k: TorusPrecision) -> TorusPrecision {
    let limb: u32 = layout.base2k.as_u32();
    TorusPrecision((sparse_k.as_u32().div_ceil(limb).max(1) * limb).min(layout.k.as_u32()))
}

/// The precision the calibration switches its encryptions down to, for the sparse precision
/// `sparse_k`: the whole limbs halfway between the lowest leading precision
/// ([`leading_floor`]) and the precision of `layout`, rounded down. Its rounding error, through
/// the stages before the mod raise, lies far above their key-switch noise, which follows the
/// keys' precision, and far below an error the budget under `p` can no longer measure, which
/// that of the floor reaches in field bootstrapping.
fn probe_k(layout: &GLWELayout, sparse_k: TorusPrecision) -> TorusPrecision {
    let (limb, floor): (u32, u32) = (layout.base2k.as_u32(), leading_floor(layout, sparse_k).as_u32());
    TorusPrecision(floor + (layout.k.as_u32() - floor) / 2 / limb * limb)
}

impl<BE> GBFVBootstrappingSetup<BE>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVLinearTransformationOps<BE>
        + GBFVLinearTransformationPreparedFactory<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVModSwitchOps<BE>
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
        + GLWEBytesOf<BE>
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
        + GLWESwitchDegree<BE>,
{
    /// Scratch of [`Self::calibrate_levels`] for the setup `prepared` on the full schedule
    /// ([`Self::full_levels`]) and keys of the layouts `keys_layout`: the largest of the generation and
    /// preparation of the keys, of the preparation of the plaintext modulus, of the encoding,
    /// encryption and switch down of the slots, and of the secrets' bootstrappings, one share each
    /// for `worker_count(calibration.threads, calibration.seeds)` workers of the backend's
    /// executor (one on a serial executor): the bootstrapped ciphertext, carved, beside its
    /// bootstrapping with the measurements of each point, a square of the polynomial's input
    /// among them, its decryption, slot retrieval and noise measurement.
    ///
    /// # Panics
    ///
    /// When `calibration.threads` is zero, or the size overflows `usize`.
    pub fn calibrate_levels_tmp_bytes(
        &self,
        module: &Module<BE>,
        prepared: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
        calibration: &GBFVBootstrappingCalibration,
    ) -> usize {
        let layout: GLWELayout = *prepared.layout();
        let encoder = self.moduli().encoder();
        let (pt, t_layout, input_layout) = self.calibration_layouts(&layout);
        let probe: GLWELayout = layout_at(&layout, probe_k(&layout, calibration.sparse_k));
        [
            self.generate_keys_tmp_bytes(module, keys_layout),
            keys_layout.prepare_tmp_bytes(module),
            module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&t_layout),
            module.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&input_layout),
            module.gbfv_encoding_host_tmp_bytes(self.params().dim, encoder),
            module.gbfv_encrypt_sk_tmp_bytes(&layout, &pt, &input_layout),
            module.gbfv_mod_switch_tmp_bytes(&probe, &layout),
            // The secrets, each on its own share.
            worker_count::<BE::TaskExecutor>(calibration.threads, calibration.seeds)
                .checked_mul(self.calibration_secret_tmp_bytes(module, prepared, keys_layout, &probe))
                .expect("gbfv bootstrapping calibration: scratch size overflows usize"),
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    /// The layouts of the plaintext of the calibration's slots, at the subring's degree, of `t`
    /// prepared for it and the ciphertexts of `layout`, and of the input modulus (`t`, or `t_sq`
    /// for lifted field bootstrapping) prepared for them.
    fn calibration_layouts(
        &self,
        layout: &GLWELayout,
    ) -> (
        GLWEPlaintextLayout,
        GBFVPlaintextModulusPreparedLayout,
        GBFVPlaintextModulusPreparedLayout,
    ) {
        let pt: GLWEPlaintextLayout = GLWEPlaintextLayout {
            n: Degree(self.params().dim as u32),
            base2k: layout.base2k,
            k: self.moduli().encoder().plaintext_min_k(),
        };
        let t_layout: GBFVPlaintextModulusPreparedLayout = self.moduli().t().prepared_layout(layout, pt.encoded_k());
        let input_layout: GBFVPlaintextModulusPreparedLayout = self
            .moduli()
            .get(self.params().variant.input_modulus())
            .prepared_layout(layout, pt.encoded_k());
        (pt, t_layout, input_layout)
    }

    /// The plaintext of the calibration's slots, `t` and the input modulus allocated for it and
    /// the ciphertexts of `layout`, unprepared, at their [`Self::calibration_layouts`].
    fn calibration_plaintext(
        &self,
        module: &Module<BE>,
        layout: &GLWELayout,
    ) -> (
        GBFVPlaintextOwned<BE>,
        GBFVPlaintextModulusPrepared<BE>,
        GBFVPlaintextModulusPrepared<BE>,
    ) {
        let (pt, t_layout, input_layout) = self.calibration_layouts(layout);
        (
            module.gbfv_plaintext_alloc(pt.n, pt.base2k, pt.k),
            module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&t_layout),
            module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&input_layout),
        )
    }

    /// The arena the observer of a secret's bootstrapping takes at a point: a noise measurement,
    /// and at the polynomial's input a square of it, carved, beside the product and its
    /// measurement.
    fn calibration_observer_tmp_bytes(
        &self,
        module: &Module<BE>,
        prepared: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
    ) -> usize {
        let layout: GLWELayout = *prepared.layout();
        let square: usize = module
            .gbfv_square_tmp_bytes(&layout, &layout, prepared.polynomial_ptxt_mod(), &keys_layout.tensor_key)
            .max(module.gbfv_noise_budget_host_tmp_bytes(&layout));
        BE::scratch_aligned(module.glwe_bytes_of_from_infos(&layout))
            .checked_add(square)
            .expect("gbfv bootstrapping calibration: scratch size overflows usize")
    }

    /// The arena share of one secret's run, aligned for a worker, for an input of the layout
    /// `input`: the bootstrapped ciphertext, its decryption and the decryption's subring
    /// projection, carved, beside the bootstrapping and its observer, the decryption, slot
    /// retrieval and noise measurement.
    fn calibration_secret_tmp_bytes(
        &self,
        module: &Module<BE>,
        prepared: &GBFVBootstrappingSetupPrepared<BE>,
        keys_layout: &GBFVBootstrappingKeysLayout,
        input: &GLWELayout,
    ) -> usize {
        let layout: GLWELayout = *prepared.layout();
        let encoder = self.moduli().encoder();
        let (_, t_layout, _) = self.calibration_layouts(&layout);
        let bootstrap: usize = gbfv_bootstrap_observed_tmp_bytes(
            module,
            &layout,
            input,
            prepared,
            keys_layout,
            self.calibration_observer_tmp_bytes(module, prepared, keys_layout),
        );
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
    /// `calibration.sparse_k` ([`Self::full_levels`]) and keys of the layouts `keys_layout`, by
    /// measurement. For each of `calibration.seeds` secrets drawn from `source`, a throwaway dense
    /// secret of the distribution `calibration.dense`, its bootstrapping keys and an encryption of
    /// random slots, switched down to a probe precision (below), is bootstrapped once on the
    /// full schedule; its noise budget is measured at each point of the schedule, and the
    /// bootstrapping must decrypt to the expected slots. The result holds the schedule and the
    /// lowest budget the bootstrappings leave, the worst case to compare with. It is
    /// deterministic for a given `source`.
    ///
    /// A step written at the precision `k` adds to the phase a rounding error of variance
    /// `2^-2k / 12` per column, folded by `1 + r w E[s^2]` against the dense secret of rank `r`,
    /// `w` the product weight of the ring (its degree `n`), as the noise model of the GBFV tests
    /// folds it. The noise budget measures `t` times the noise at the largest of its `n`
    /// coefficients, which the calibration puts at `tail_factor(n)` standard deviations, the
    /// level at which one coefficient of `n` exceeds it on average
    /// (`docs/guides/base2k-failure-probability.md`), so a measured budget and the rounding error
    /// of a precision compare in the same units. Each precision takes the lowest whole limbs, no
    /// lower than one limb nor higher than the ciphertexts' precision, at which its rounding error
    /// stays `m` bits below the lowest noise the secrets measured there:
    ///
    /// - each CoeffToSlot stage and each deferred SlotToCoeff stage, below the noise of its output;
    /// - the polynomial, below the noise of its input, at most the precision of that input;
    /// - the leading precision, no lower than the whole limbs covering the sparse precision the
    ///   mod raise reads, below the rounding of the mod raise to `M`,
    ///   `p^2` for ring bootstrapping and `p` for field bootstrapping, of variance
    ///   `(1 + h) / (12 M^2)` per coefficient against the sparse secret of weight `h`. Each
    ///   secret's ciphertext is switched down, before its bootstrapping, to a probe precision, the
    ///   whole limbs halfway between that floor and the ciphertexts' precision, so that its noise
    ///   at the mod raise's input is the rounding error of the probe through the SlotToCoeff
    ///   stages or the multiplier before the mod raise, measured, far above the stages'
    ///   key-switch noise and below an error the budget under `p` saturates at, which the floor
    ///   reaches in field bootstrapping. That error scales as `2^-k` with the leading precision
    ///   `k`, and the rounding of each of those `s` stages, at the leading precision too, counts as
    ///   much, `1 + s` times the input's;
    /// - the drop of the polynomial ([`GBFVPolynomialPrepared::level_drop`]), `g - 1` bits,
    ///   rounded down, for `g` the lowest of the bits a square of the polynomial's input loses
    ///   on its budget: a product grows the noise by about `g` bits and lowers the precision by
    ///   `g - 1`, so the rounding error of each product stays at least one bit further below its
    ///   noise than that of its factors, from the `m` bits of the polynomial's precision on, and
    ///   all of them weigh less than a third of one point.
    ///
    /// A rounding error `m` bits below the noise it adds to raises its variance by at most
    /// `4^-m`, and the noise at a point reaches the output no more amplified than the noise of
    /// the output: over the `P` points of the schedule (the leading precision, each CoeffToSlot
    /// stage, the polynomial's precision, its drop and each deferred SlotToCoeff stage), the
    /// variance of the output's noise grows by at most `1 + P 4^-m`, and its budget falls by at
    /// most half the `log2` of that. The calibration takes the margin
    /// `m = log2(P / (4^tol - 1)) / 2` at which that bound is the tolerance
    /// `tol = calibration.tolerance_bits`: at 1 bit, 0.71 bit for the eight points of ring
    /// bootstrapping with three CoeffToSlot and two deferred SlotToCoeff stages, 0.5 bit for the
    /// six of field bootstrapping with three CoeffToSlot stages, 0 for the three of a setup
    /// without stages. The leading precision rounds what the polynomial removes, the error of
    /// the mod raise, rather than the output's noise, and counts as a point all the same.
    ///
    /// For each secret, the calibration generates the keys, bootstraps once and squares the
    /// polynomial's input once: far heavier than [`Self::prepare`], and its result can be stored
    /// and passed to [`Self::prepare`] again. The secrets run through the backend's task executor on
    /// `calibration.threads` threads, each on its own share of the arena (one at a time on a
    /// serial executor). The bootstrappings run the steps of the reference bootstrapping, each
    /// through the selected implementation of its operation, to measure between them.
    ///
    /// # Errors
    ///
    /// When `calibration` has no seed or no thread, a tolerance that is not positive or a dense
    /// distribution it cannot draw at the ciphertext degree (`ZERO`, `NONE`, `ENCAPSULATED`, a
    /// weight above the degree, a probability outside `[0, 1]`, a block not dividing the degree),
    /// `prepared` was not prepared from this setup or not on the full schedule of
    /// `calibration.sparse_k`, a bootstrapping does not decrypt to the expected slots, a step of
    /// the calibration refuses its operands, or `scratch` is below
    /// [`Self::calibrate_levels_tmp_bytes`].
    ///
    /// [`GBFVPolynomialPrepared::level_drop`]: crate::layouts::GBFVPolynomialPrepared::level_drop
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
        ensure!(calibration.tolerance_bits > 0.0, "{OP}: the tolerance must be positive");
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
        // The plaintext of the slots, `t` prepared for it to decrypt the result, and the input
        // modulus (`t_sq` for lifted field bootstrapping) to encrypt the probe.
        let (mut pt, mut t_prepared, mut input_prepared) = self.calibration_plaintext(module, &layout);
        module.gbfv_plaintext_modulus_prepare_host(&mut t_prepared, self.moduli().t(), scratch)?;
        module.gbfv_plaintext_modulus_prepare_host(
            &mut input_prepared,
            self.moduli().get(self.params().variant.input_modulus()),
            scratch,
        )?;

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

        // Each secret: a throwaway secret, its keys and an encryption, switched down to the probe
        // precision.
        let probe: TorusPrecision = probe_k(&layout, calibration.sparse_k);
        let mut secrets: Vec<CalibrationSecret<BE>> = Vec::with_capacity(calibration.seeds);
        for _ in 0..calibration.seeds {
            let mut seed: Source = module.source(*source.new_private_seed().as_bytes());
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
                module.source(*seed.new_private_seed().as_bytes()),
                module.source(*seed.new_private_seed().as_bytes()),
                module.source(*seed.new_private_seed().as_bytes()),
            );
            let keys: GBFVBootstrappingKeysPrepared<BE::OwnedBuf, BE> = self
                .generate_keys(module, &raw, keys_layout, &mut xs, &mut xe, &mut xa, scratch)?
                .prepare(module, scratch)?;
            let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            module.gbfv_encrypt_sk(&mut ct, &pt, &input_prepared, &sk, &mut xe, &mut xa, scratch)?;
            module.gbfv_mod_switch_assign(&mut ct, probe, scratch)?;
            secrets.push(CalibrationSecret { sk, keys, ct });
        }

        // Each secret bootstrapped on the full schedule into a destination of `layout`, measured at
        // each point, decrypted and measured: its measurements, or an error when it does not
        // decrypt to the expected slots.
        let probe_layout: GLWELayout = layout_at(&layout, probe);
        let observer_bytes: usize = self.calibration_observer_tmp_bytes(module, prepared, keys_layout);
        let run = |secret: &CalibrationSecret<BE>, scratch: &mut ScratchArena<'_, BE>| -> Result<Measured> {
            let pt_k: TorusPrecision =
                TorusPrecision((self.moduli().t().plaintext_min_k().as_u32()).next_multiple_of(layout.base2k.as_u32()));
            let (mut out, rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&layout);
            let (mut decrypted, rest) = rest.take_gbfv_plaintext_scratch(layout.n, layout.base2k, pt_k);
            let (mut subring, mut rest) = rest.take_gbfv_plaintext_scratch(Degree(dim as u32), layout.base2k, pt_k);
            let mut observer: Probe<'_, BE> = Probe {
                module,
                sk: &secret.sk,
                keys: &secret.keys,
                poly_ptxt_mod: prepared.polynomial_ptxt_mod(),
                moduli: GBFVBootstrappingModulus::ALL.map(|which| prepared.moduli().get(which)),
                measured: Measured::default(),
            };
            gbfv_bootstrap_observed(
                module,
                &mut out,
                &secret.ct,
                prepared,
                &secret.keys,
                &mut observer,
                observer_bytes,
                &mut rest,
            )?;
            module.gbfv_decrypt(&mut decrypted, &out, &t_prepared, &secret.sk, &mut rest)?;
            // The result lives in the subring of degree `dim`, whose slots it holds.
            module.glwe_switch_degree(&mut subring, &decrypted);
            let mut got: Vec<UBig> = vec![UBig::ZERO; nb];
            module.gbfv_decode_slots_host(&mut got, &subring, dim / nb, encoder, &mut rest)?;
            ensure!(
                got.iter().zip(&expected).all(|(got, want)| got % &p == *want),
                "{OP}: the bootstrapping without a schedule does not decrypt to the expected slots"
            );
            observer.measured.budget = module.gbfv_noise_budget_host(&out, prepared.moduli().t(), &secret.sk, &mut rest)?;
            Ok(observer.measured)
        };
        // The secrets on the executor's workers, each on its own share of the arena.
        let mut results: Vec<Option<Result<Measured>>> = (0..secrets.len()).map(|_| None).collect();
        let workers: usize = worker_count::<BE::TaskExecutor>(calibration.threads, calibration.seeds);
        let (arenas, _) = scratch.borrow().split(
            workers,
            self.calibration_secret_tmp_bytes(module, prepared, keys_layout, &probe_layout),
        );
        for_each_with_scratch::<BE::TaskExecutor, BE, _, _>(&mut results, 0, arenas, &|index, result, scratch| {
            *result = Some(run(&secrets[index], scratch));
        });
        let measured: Vec<Measured> = results
            .into_iter()
            .map(|result| result.expect("every secret runs"))
            .collect::<Result<_>>()?;

        // The margin of each point, from the tolerance and the number of points.
        let points: f64 = (3 + full.cts_k.len() + full.deferred_k.len()) as f64;
        let margin: f64 = 0.5 * (points / (4f64.powf(calibration.tolerance_bits) - 1.0)).log2();
        // `log2(tail sqrt(fold / 12))`, `fold` against a secret of the distribution `dist`: a rounding
        // error at `k` bits has its largest coefficient at `2^(this - k)` in the phase.
        let tail: f64 = tail_factor(n);
        let weight: f64 = Standard::product_moments(n).weight;
        let rank: usize = layout.rank.as_usize();
        let rounding = |dist: Distribution| -> f64 {
            let second: f64 = ComponentNoise::from_secret(dist, rank)
                .secret_distribution()
                .coefficient_second_moment(n)
                .expect("a distribution the calibration draws");
            (tail * ((1.0 + rank as f64 * weight * second) / 12.0).sqrt()).log2()
        };
        let dense: f64 = rounding(calibration.dense);
        // The lowest whole limbs at least `bits`, between `lowest` and the ciphertexts' precision.
        let limb: f64 = f64::from(layout.base2k.as_u32());
        let whole_limbs = |bits: f64, lowest: TorusPrecision| -> TorusPrecision {
            let (lowest, highest): (f64, f64) = (f64::from(lowest.min(k).as_u32()), f64::from(k.as_u32()));
            TorusPrecision(((bits / limb).ceil() * limb).clamp(lowest, highest) as u32)
        };
        // The precision whose rounding error stays the margin below the lowest noise the secrets
        // measured at a point, of the level `level` in each.
        let below = |level: &dyn Fn(&Measured) -> f64| -> TorusPrecision {
            let lowest_noise: f64 = measured.iter().map(level).fold(f64::NEG_INFINITY, f64::max);
            whole_limbs(1.0 + lowest_noise + margin + dense, TorusPrecision(layout.base2k.as_u32()))
        };

        let cts_k: Vec<TorusPrecision> = (0..full.cts_k.len()).map(|i| below(&|m: &Measured| m.cts[i])).collect();
        let deferred_k: Vec<TorusPrecision> = (0..full.deferred_k.len())
            .map(|i| below(&|m: &Measured| m.deferred[i]))
            .collect();
        let poly_k: TorusPrecision = below(&|m: &Measured| m.poly).min(cts_k.last().copied().unwrap_or(k));
        // The leading precision: the level of the mod raise's rounding error against the sparse
        // secret, and the largest error the probe left at the mod raise's input, scaled to the
        // leading precision, of the input's rounding and that of each stage before the mod
        // raise.
        let mod_raise: f64 = log2_norm(prepared.mod_raise().modulus())
            - 1.0
            - rounding(Distribution::TernaryFixed(self.params().sparse_hamming_weight));
        let stages: f64 = (self.stc_maps().len() - self.stc_deferred()) as f64;
        let probe_noise: f64 = measured.iter().map(|m| m.mod_raise_input).fold(f64::INFINITY, f64::min);
        let leading_k: TorusPrecision = whole_limbs(
            f64::from(probe.as_u32()) + mod_raise + margin + 0.5 * (1.0 + stages).log2() - probe_noise,
            leading_floor(&layout, calibration.sparse_k),
        );
        let growth: f64 = measured.iter().map(|m| m.square_growth).fold(f64::INFINITY, f64::min);
        let poly_level_drop: TorusPrecision = TorusPrecision((growth - 1.0).floor().max(0.0) as u32);
        Ok(GBFVCalibratedLevels {
            levels: GBFVBootstrappingLevels {
                sparse_k: calibration.sparse_k,
                leading_k,
                cts_k,
                poly_k,
                poly_level_drop,
                deferred_k,
            },
            worst_case_budget: measured.iter().map(|m| m.budget).fold(f64::INFINITY, f64::min),
        })
    }
}
