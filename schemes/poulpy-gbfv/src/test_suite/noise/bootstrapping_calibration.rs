//! The calibration of the precision schedule of bootstrapping and its refusals.

use dashu_int::UBig;
use poulpy_core::{Distribution, layouts::TorusPrecision};
use poulpy_hal::{layouts::Module, source::Source};

use crate::{
    api::{
        GBFVBootstrappingOps, GBFVLinearTransformationHostOps, GBFVLinearTransformationOps, GBFVMulOps,
        GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory,
    },
    bootstrapping::{GBFVBootstrappingCalibration, GBFVCalibratedLevels, polynomial::LutSymmetry},
    layouts::{GBFVBootstrappingLevels, GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextOwned},
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl, GBFVPolynomialEvaluationImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        bootstrapping::{
            TestBootstrapping, bootstrapped_slots, bootstrapping_input, fresh_passes, magma_field_variant, seeded_keys,
            small_bootstrapping, small_levels, small_worst_case,
        },
        bootstrapping_n14::n14_bootstrapping,
        encryption::{GBFVEncryptionTestModule, noise_budget},
        with_scratch,
    },
};

/// The calibration of a precision schedule refuses, before any draw, a calibration without seeds,
/// a negative tolerance (per point or combined), a dense distribution it cannot draw (none, zero, a weight above the
/// degree, a probability outside `[0, 1]`), a setup prepared with a schedule and an arena below
/// its query.
pub fn test_gbfv_bootstrapping_calibration_rejects_invalid_parameters<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    const OP: &str = "gbfv bootstrapping calibration";
    let boot: TestBootstrapping<BE> =
        small_bootstrapping(module, 16, &[], &[], GBFVBootstrappingVariant::Ring { stc_first: false });
    let valid = GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h), boot.sparse_k.into());
    let bytes: usize = boot
        .setup
        .calibrate_levels_tmp_bytes(module, &boot.prepared, &boot.keys_layout, &valid);
    let refused = |prepared: &GBFVBootstrappingSetupPrepared<BE>,
                   calibration: &GBFVBootstrappingCalibration,
                   bytes: usize,
                   message: &str| {
        let mut source = Source::new([0x5E; 32]);
        let first: [u8; 32] = Source::new([0x5E; 32]).new_seed();
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            boot.setup
                .calibrate_levels(module, prepared, &boot.keys_layout, calibration, &mut source, scratch)
        })
        .unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert_eq!(source.new_seed(), first, "{message}: drew from the source");
    };
    let n: usize = boot.layout.n.as_usize();
    refused(
        &boot.prepared,
        &GBFVBootstrappingCalibration { seeds: 0, ..valid },
        bytes,
        "the calibration needs a seed",
    );
    refused(
        &boot.prepared,
        &GBFVBootstrappingCalibration {
            tolerance_bits: -1.0,
            ..valid
        },
        bytes,
        "the tolerances must not be negative",
    );
    refused(
        &boot.prepared,
        &GBFVBootstrappingCalibration {
            combined_tolerance_bits: -1.0,
            ..valid
        },
        bytes,
        "the tolerances must not be negative",
    );
    for dense in [
        Distribution::NONE,
        Distribution::ZERO,
        Distribution::TernaryFixed(n + 1),
        Distribution::TernaryProb(1.5),
    ] {
        refused(
            &boot.prepared,
            &GBFVBootstrappingCalibration { dense, ..valid },
            bytes,
            &format!("the calibration cannot draw a dense secret of {dense:?} at degree {n}"),
        );
    }
    let scheduled: GBFVBootstrappingSetupPrepared<BE> = with_scratch::<BE, _>(
        boot.setup
            .prepare_with_levels_tmp_bytes(module, &boot.layout, &small_levels(true, true, boot.sparse_k)),
        |scratch| {
            boot.setup
                .prepare_with_levels(module, &boot.layout, &small_levels(true, true, boot.sparse_k), scratch)
        },
    )
    .unwrap();
    refused(&scheduled, &valid, bytes, "the setup must be prepared without a schedule");
    refused(&boot.prepared, &valid, bytes - 1, "scratch below its query");
}

/// The fresh secrets of `seeds`, none of the calibration's, each with its own keys and encryption
/// of `vector`, bootstrapped without a schedule and on `levels`: each must decrypt to the expected
/// slots both ways and keep its budget ([`fresh_passes`] against `worst_case`). Returns the seeds
/// that do not keep it, after reporting every one.
fn fresh_failures<BE>(
    module: &Module<BE>,
    boot: &mut TestBootstrapping<BE>,
    levels: &GBFVBootstrappingLevels,
    worst_case: f64,
    vector: &[UBig],
    seeds: std::ops::Range<u8>,
) -> Vec<String>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let mut scheduled: GBFVBootstrappingSetupPrepared<BE> = with_scratch::<BE, _>(
        boot.setup.prepare_with_levels_tmp_bytes(module, &boot.layout, levels),
        |scratch| boot.setup.prepare_with_levels(module, &boot.layout, levels, scratch),
    )
    .unwrap();
    let variant: GBFVBootstrappingVariant = boot.setup.params().variant.clone();
    let expected: Vec<UBig> = bootstrapped_slots(&variant, vector, boot.moduli.encoder().characteristic());
    let nb: usize = boot.setup.nb_slots();
    let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
    let mut failures: Vec<String> = Vec::new();
    for seed in seeds {
        let (sk, keys) = seeded_keys(module, &boot.setup, &boot.keys_layout, &boot.layout, boot.dense_h, seed);
        let (mut sk, mut keys) = (Some(sk), Some(keys));
        std::mem::swap(&mut boot.sk, &mut sk);
        std::mem::swap(&mut boot.keys, &mut keys);
        let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, vector, seed);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
        assert_eq!(boot.slots(module, &out, nb), expected, "seed {seed:#x}: without a schedule");
        let plain: f64 = noise_budget(module, &out, boot.sk()).unwrap();
        std::mem::swap(&mut boot.prepared, &mut scheduled);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k);
        assert_eq!(boot.slots(module, &out, nb), expected, "seed {seed:#x}: on the schedule");
        let leveled: f64 = noise_budget(module, &out, boot.sk()).unwrap();
        std::mem::swap(&mut boot.prepared, &mut scheduled);
        std::mem::swap(&mut boot.sk, &mut sk);
        std::mem::swap(&mut boot.keys, &mut keys);
        let passes: bool = fresh_passes(leveled, plain, worst_case);
        eprintln!(
            "  seed {seed:#x}: {plain:.1} bits without a schedule, {leveled:.1} on it{}",
            if passes { "" } else { " FAILS" }
        );
        if !passes {
            failures.push(format!("{seed:#x}: {plain:.1} -> {leveled:.1} bits"));
        }
    }
    failures
}

/// The precision schedule of `boot`, calibrated by the library over five seeds from a fixed source
/// ([`GBFVBootstrappingSetup::calibrate_levels`], [`GBFVBootstrappingCalibration::new`]).
///
/// [`GBFVBootstrappingSetup::calibrate_levels`]: crate::layouts::GBFVBootstrappingSetup::calibrate_levels
fn calibrate<BE>(module: &Module<BE>, boot: &TestBootstrapping<BE>) -> GBFVCalibratedLevels
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let calibration = GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h), boot.sparse_k.into());
    with_scratch::<BE, _>(
        boot.setup
            .calibrate_levels_tmp_bytes(module, &boot.prepared, &boot.keys_layout, &calibration),
        |scratch| {
            boot.setup.calibrate_levels(
                module,
                &boot.prepared,
                &boot.keys_layout,
                &calibration,
                &mut Source::new([0xCA; 32]),
                scratch,
            )
        },
    )
    .unwrap()
}

/// `levels` in limbs of `base2k` bits, the drop in bits, for the calibration's report.
fn levels_in_limbs(levels: &GBFVBootstrappingLevels, base2k: usize) -> String {
    let limbs = |k: &TorusPrecision| (k.as_usize() / base2k).to_string();
    format!(
        "leading {}, cts [{}], poly {} (drop {}), deferred [{}]",
        limbs(&levels.leading_k),
        levels.cts_k.iter().map(limbs).collect::<Vec<_>>().join(", "),
        limbs(&levels.poly_k),
        levels.poly_level_drop.as_u32(),
        levels.deferred_k.iter().map(limbs).collect::<Vec<_>>().join(", ")
    )
}

/// How far below the pinned worst case ([`n14_worst_case`], [`small_worst_case`]) a calibration's
/// may fall, in bits: the worst case is the lowest budget of five seeds, which moves with the
/// draws of the backend's sampler (by up to 1.2 bits between two backends' samplers at the small
/// parameters). A worst case above the pinned one always passes: the pin is a floor.
const WORST_CASE_FLOOR_BITS: f64 = 2.0;

/// The failures of the calibration checks ([`check_calibration`]), labelled.
#[derive(Default)]
struct CalibrationFailures {
    /// Worst cases fallen below the floor of their pinned preset.
    below: Vec<String>,
    /// Schedules losing more than the tolerance on fresh secrets.
    lost: Vec<String>,
}

impl CalibrationFailures {
    fn extend(&mut self, other: Self) {
        self.below.extend(other.below);
        self.lost.extend(other.lost);
    }

    /// Panics if any check failed.
    fn assert_none(self) {
        let Self { below, lost } = self;
        assert!(
            below.is_empty(),
            "the worst case fell below the floor of the preset for {below:?}: the noise grew, re-calibrate and re-pin the presets"
        );
        assert!(
            lost.is_empty(),
            "a preset loses more than the tolerance on fresh seeds: {lost:?}"
        );
    }
}

/// The checks of a calibration against its pinned preset `pinned` (the schedule and its worst
/// case): the calibration's worst case stays above the floor ([`WORST_CASE_FLOOR_BITS`]), and the
/// pinned schedule, then the calibrated one when it differs, keep their budget on the fresh
/// secrets of `seeds` ([`fresh_failures`]). A calibrated schedule other than the pinned one is
/// reported, not refused: it follows the draws of the backend's sampler. Returns the failures,
/// labelled `label`.
fn check_calibration<BE>(
    module: &Module<BE>,
    boot: &mut TestBootstrapping<BE>,
    calibrated: &GBFVCalibratedLevels,
    pinned: &GBFVCalibratedLevels,
    vector: &[UBig],
    seeds: std::ops::Range<u8>,
    label: &str,
) -> CalibrationFailures
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let mut failures = CalibrationFailures::default();
    let (worst_case, pinned_worst): (f64, f64) = (calibrated.worst_case_budget, pinned.worst_case_budget);
    if worst_case < pinned_worst - WORST_CASE_FLOOR_BITS {
        failures
            .below
            .push(format!("{label}: {worst_case:.1} bits, pinned {pinned_worst:.1}"));
    }
    let lost: Vec<String> = fresh_failures(module, boot, &pinned.levels, pinned_worst, vector, seeds.clone());
    failures
        .lost
        .extend(lost.into_iter().map(|f| format!("{label}, the preset: {f}")));
    if calibrated.levels != pinned.levels {
        eprintln!(
            "  the preset differs: {}",
            levels_in_limbs(&pinned.levels, boot.layout.base2k.as_usize())
        );
        let lost: Vec<String> = fresh_failures(module, boot, &calibrated.levels, worst_case, vector, seeds);
        failures
            .lost
            .extend(lost.into_iter().map(|f| format!("{label}, calibrated: {f}")));
    }
    failures
}

/// Calibrates the precision schedules of ring and field bootstrapping at the parameters of the
/// `N = 2^14` tests ([`test_gbfv_bootstrap_ring`], [`test_gbfv_bootstrap_field`]) with the
/// library's calibration ([`GBFVBootstrappingSetup::calibrate_levels`], five seeds from a fixed
/// source, 1 bit per point),
/// reports the schedules and checks them against the pinned presets of the `N = 2^14` tests as
/// floors (`check_calibration`): the worst case may not fall more than
/// `WORST_CASE_FLOOR_BITS` below the pinned one, a change that grows the noise past that fails
/// here until the presets are re-calibrated and re-pinned, and the pinned schedule, and the
/// calibrated one when it differs, keep on ten fresh secrets, none of the calibration's, a noise
/// budget within 5 bits of their own without a schedule or of the worst case.
///
/// [`test_gbfv_bootstrap_ring`]: super::bootstrapping::test_gbfv_bootstrap_ring
/// [`test_gbfv_bootstrap_field`]: super::bootstrapping::test_gbfv_bootstrap_field
/// [`GBFVBootstrappingSetup::calibrate_levels`]: crate::layouts::GBFVBootstrappingSetup::calibrate_levels
pub fn test_gbfv_bootstrapping_calibration_n14<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    test_gbfv_bootstrapping_calibration_n14_with(module, &GBFVBootstrappingPreset::N14_MAGMA);
}

/// [`test_gbfv_bootstrapping_calibration_n14`] on the parameter set `params`, against its presets
/// ([`GBFVBootstrappingPreset::levels`]). [`GBFVBootstrappingPreset::N14_NTT`] takes an NTT backend.
pub fn test_gbfv_bootstrapping_calibration_n14_with<BE>(module: &Module<BE>, params: &GBFVBootstrappingPreset)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let mut failures = CalibrationFailures::default();
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
    ] {
        let mut boot: TestBootstrapping<BE> = n14_bootstrapping(module, variant.clone(), 0x40, params);
        let calibrated: GBFVCalibratedLevels = calibrate(module, &boot);
        eprintln!(
            "calibrated {} {variant:?}: {}, worst case {:.1} bits",
            params.name,
            levels_in_limbs(&calibrated.levels, params.base2k),
            calibrated.worst_case_budget
        );
        let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
        let p: UBig = boot.moduli.encoder().characteristic().clone();
        let vector: Vec<UBig> = bootstrapping_input(&variant, boot.setup.nb_slots(), &p, 0xB0);
        let (levels, worst_case_budget): (GBFVBootstrappingLevels, f64) = (params.levels(ring), params.worst_case_budget(ring));
        let pinned = GBFVCalibratedLevels {
            levels,
            worst_case_budget,
        };
        failures.extend(check_calibration(
            module,
            &mut boot,
            &calibrated,
            &pinned,
            &vector,
            0x90..0x9A,
            &format!("{variant:?}"),
        ));
    }
    failures.assert_none();
}

/// Calibrates the precision schedules of ring and field bootstrapping at the small test
/// parameters (`N = 512`, `t = X^32 - 2`), with 4 slots in the subring of degree 64 and with one
/// slot, as [`test_gbfv_bootstrapping_calibration_n14`] does, reports them and checks them against
/// the pinned presets of the small-parameter tests as floors, on twenty fresh secrets.
pub fn test_gbfv_bootstrapping_calibration_small<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialEvaluationImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>
        + GBFVLinearTransformationHostOps<BE>
        + GBFVLinearTransformationOps<BE>
        + GBFVPolynomialEvaluationOps<BE>
        + GBFVPolynomialPreparedFactory<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>,
{
    let mut failures = CalibrationFailures::default();
    for (dim, stc, cts) in [(64usize, vec![1usize, 1, 2], vec![2usize, 1, 1]), (16, vec![], vec![])] {
        for variant in [
            GBFVBootstrappingVariant::Ring { stc_first: false },
            magma_field_variant(LutSymmetry::None, &[3, 0, 1, 2]),
        ] {
            let mut boot: TestBootstrapping<BE> = small_bootstrapping(module, dim, &stc, &cts, variant.clone());
            let calibrated: GBFVCalibratedLevels = calibrate(module, &boot);
            eprintln!(
                "calibrated {variant:?}, dim {dim}: {}, worst case {:.1} bits",
                levels_in_limbs(&calibrated.levels, boot.layout.base2k.as_usize()),
                calibrated.worst_case_budget
            );
            let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
            let one_slot: bool = dim == 16;
            let p: UBig = boot.moduli.encoder().characteristic().clone();
            let vector: Vec<UBig> = bootstrapping_input(&variant, boot.setup.nb_slots(), &p, 0xC1);
            let pinned = GBFVCalibratedLevels {
                levels: small_levels(ring, one_slot, boot.sparse_k),
                worst_case_budget: small_worst_case(ring, one_slot),
            };
            failures.extend(check_calibration(
                module,
                &mut boot,
                &calibrated,
                &pinned,
                &vector,
                0x90..0xA4,
                &format!("{variant:?}, dim {dim}"),
            ));
        }
    }
    failures.assert_none();
}
