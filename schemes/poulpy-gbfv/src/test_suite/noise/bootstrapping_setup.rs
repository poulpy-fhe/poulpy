//! The bootstrapping setup: its stages, constants and polynomial against their definition, the
//! calibration of its precision schedule, and their refusals.

use std::{collections::BTreeSet, sync::Arc};

use dashu_int::{IBig, UBig};
use poulpy_core::{
    Distribution,
    layouts::{Degree, GLWELayout, Parity, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::{layouts::Module, source::Source};

use crate::{
    api::{GBFVLinearTransformationHostOps, GBFVScaledTraceOps},
    bootstrapping::{
        GBFVBootstrappingCalibration, GBFVCalibratedLevels,
        constants::{beta, beta_square, field_multiplier, ring_post_multiplier},
        eval_map::{GBFVEvalMapRoots, defining_moduli, group_factors},
        polynomial::{LutSymmetry, lowest_digit_removal_polynomial, lut_polynomial},
    },
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBootstrappingLevels, GBFVBootstrappingModuli, GBFVBootstrappingModulus, GBFVBootstrappingParams,
        GBFVBootstrappingSetup, GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVCiphertextOwned, GBFVInfos,
        GBFVLinearTransformation, GBFVPlaintextModulus,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncodingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, TestLayouts,
        bootstrapping::{BootstrappingTestOps, FIELD_LUT, GBFVBootstrappingTestModule, TestBootstrapping, WORST_CASE_FLOOR_BITS},
        encryption::noise_budget,
        linear_transformation::LinearTransformationTestOps,
    },
};

/// Asserts that two precomputed linear transformations are the same: degree, size, modulus, defining
/// modulus and every constant of their schedule.
fn assert_same_map(got: &GBFVLinearTransformation, want: &GBFVLinearTransformation, context: &str) {
    assert_eq!(
        (got.n(), got.dim(), got.modulus()),
        (want.n(), want.dim(), want.modulus()),
        "{context}"
    );
    assert_eq!(got.defining_modulus(), want.defining_modulus(), "{context}: defining modulus");
    let (a, b) = (got.transform(), want.transform());
    assert_eq!(a.baby_galois, b.baby_galois, "{context}: baby steps");
    assert_eq!(a.giant_steps.len(), b.giant_steps.len(), "{context}: giant steps");
    for (ga, gb) in a.giant_steps.iter().zip(&b.giant_steps) {
        assert_eq!(ga.galois, gb.galois, "{context}: giant step");
        assert_eq!(ga.diagonals.len(), gb.diagonals.len(), "{context}: diagonals");
        for (da, db) in ga.diagonals.iter().zip(&gb.diagonals) {
            assert_eq!(da.baby_galois, db.baby_galois, "{context}: baby step");
            assert_eq!(da.plaintext, db.plaintext, "{context}: constant");
        }
    }
}

/// The stages a setup must hold: the factors grouped by `decomposition`, flattened modulo the
/// defining moduli from `base` and `all_slots`, `first` folded into the first stage and `last`
/// into the last, each precomputed on its own.
#[allow(clippy::too_many_arguments)]
fn expected_stages<BE>(
    module: &Module<BE>,
    moduli: &GBFVBootstrappingModuli<BE>,
    dim: usize,
    nb_slots: usize,
    stc: bool,
    decomposition: &[usize],
    (base, all_slots): (&Arc<GBFVPlaintextModulus>, &Arc<GBFVPlaintextModulus>),
    (first, last): (Option<&[IBig]>, Option<&[IBig]>),
) -> Vec<GBFVLinearTransformation>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearTransformationHostOps<BE>,
{
    let roots: GBFVEvalMapRoots = GBFVEvalMapRoots::from_encoder(moduli.encoder());
    let groups: Vec<GBFVSparseMatrix> = group_factors(&roots.gbfv_factors(dim, nb_slots, stc).unwrap(), decomposition).unwrap();
    let defining = defining_moduli(base, all_slots, dim, nb_slots, decomposition, stc).unwrap();
    let stages: usize = groups.len();
    groups
        .iter()
        .zip(&defining)
        .enumerate()
        .map(|(index, (matrix, modulus))| {
            let folding: Option<&[IBig]> = if index == 0 && first.is_some() {
                first
            } else if index + 1 == stages {
                last
            } else {
                None
            };
            module
                .precompute_linear_transformation_at(moduli.encoder(), matrix, dim, folding, Some(modulus))
                .unwrap()
        })
        .collect()
}

/// The bootstrapping setup of the binomial modulus `X^32 - 2` in the subring of degree 64, four
/// slots and four factors per direction, for both variants: the stages are the grouped factors,
/// flattened modulo their defining moduli (from `t^2` and `p^2` for the CoeffToSlot stages of
/// ring bootstrapping), with `beta^2` folded into the last CoeffToSlot stage (ring), or the field
/// multiplier into the first SlotToCoeff stage and `beta` into the last CoeffToSlot stage
/// (field), and nothing left unfolded; without `stc_first`, the leading SlotToCoeff stages of at
/// most `log2(nb_slots)` factors are deferred; the polynomial is the centered digit removal
/// polynomial times the post-multiplier under `t^2` (ring) or the centered lookup table
/// polynomial under `t` (field). The preparation for degree-512 ciphertexts holds every stage,
/// the polynomial under its modulus, the grid of `p^2` (ring) or `p` (field), and the Galois
/// elements of the stages and of the scaled trace onto the subring of degree 4.
pub fn test_gbfv_bootstrapping_setup<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = module.bootstrapping_moduli(&GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS);
    let t: &Arc<GBFVPlaintextModulus> = moduli.t();
    let p: UBig = moduli.encoder().characteristic().clone();
    let (dim, nb_slots, noise_bound): (usize, usize, usize) = (64, 4, 2);
    let identity: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    // An odd table vanishes where a message interval meets its own negation, at 0 and p / 2.
    let odd: Vec<UBig> = vec![UBig::ZERO, UBig::from(5u8), UBig::ZERO, &p - UBig::from(5u8)];
    let variants: [(&str, GBFVBootstrappingVariant); 4] = [
        ("ring", GBFVBootstrappingVariant::Ring { stc_first: true }),
        ("ring, not stc_first", GBFVBootstrappingVariant::Ring { stc_first: false }),
        (
            "field",
            GBFVBootstrappingVariant::Field {
                lut: identity,
                symmetry: LutSymmetry::None,
            },
        ),
        (
            "field, odd table",
            GBFVBootstrappingVariant::Field {
                lut: odd,
                symmetry: LutSymmetry::Odd,
            },
        ),
    ];
    let layout: GLWELayout = TestLayouts::ct(module.n(), 1);
    for (label, variant) in variants {
        for (stc_decomposition, cts_decomposition) in [(vec![1usize, 1, 2], vec![2usize, 1, 1]), (vec![4], vec![1, 1, 1, 1])] {
            let context: String = format!("{label}, stages {stc_decomposition:?} / {cts_decomposition:?}");
            let params = GBFVBootstrappingParams {
                dim,
                stc_decomposition: stc_decomposition.clone(),
                cts_decomposition: cts_decomposition.clone(),
                noise_bound,
                sparse_hamming_weight: 32,
                variant: variant.clone(),
            };
            let setup: GBFVBootstrappingSetup<BE> = module.bootstrapping_setup(&moduli, params.clone()).unwrap();
            assert!(Arc::ptr_eq(setup.moduli(), &moduli), "{context}: the moduli are shared");
            assert_eq!(setup.params(), &params, "{context}");
            assert_eq!(setup.nb_slots(), nb_slots, "{context}");
            assert!(
                setup.stc_multiplier().is_none() && setup.cts_multiplier().is_none(),
                "{context}: every constant is folded"
            );

            let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
            let (stc_first, cts_last, cts_moduli) = match &variant {
                GBFVBootstrappingVariant::Ring { .. } => (None, beta_square(t).unwrap(), (moduli.t_square(), moduli.p_square())),
                GBFVBootstrappingVariant::Field { lut, .. } => (
                    Some(field_multiplier(t, dim, nb_slots, &UBig::from(lut.len())).unwrap()),
                    beta(t).unwrap(),
                    (moduli.t(), moduli.p()),
                ),
            };
            let stc: Vec<GBFVLinearTransformation> = expected_stages(
                module,
                &moduli,
                dim,
                nb_slots,
                true,
                &stc_decomposition,
                (t, moduli.p()),
                (stc_first.as_deref(), None),
            );
            let cts: Vec<GBFVLinearTransformation> = expected_stages(
                module,
                &moduli,
                dim,
                nb_slots,
                false,
                &cts_decomposition,
                cts_moduli,
                (None, Some(&cts_last)),
            );
            assert_eq!(setup.stc_maps().len(), stc.len(), "{context}: SlotToCoeff stages");
            assert_eq!(setup.cts_maps().len(), cts.len(), "{context}: CoeffToSlot stages");
            for (index, (got, want)) in setup.stc_maps().iter().zip(&stc).enumerate() {
                assert_same_map(got, want, &format!("{context}: SlotToCoeff stage {index}"));
            }
            for (index, (got, want)) in setup.cts_maps().iter().zip(&cts).enumerate() {
                assert_same_map(got, want, &format!("{context}: CoeffToSlot stage {index}"));
            }

            let deferred: usize = match (&variant, stc_decomposition.as_slice()) {
                (GBFVBootstrappingVariant::Ring { stc_first: false }, [1, 1, 2]) => 2,
                _ => 0,
            };
            assert_eq!(setup.stc_deferred(), deferred, "{context}: deferred stages");

            let polynomial = setup.polynomial();
            match &variant {
                GBFVBootstrappingVariant::Ring { .. } => {
                    let f: Vec<UBig> = lowest_digit_removal_polynomial(&p, noise_bound).unwrap();
                    assert_eq!(polynomial.coeffs(), Host::centered(&f, &(&p * &p)).as_slice(), "{context}");
                    assert_eq!(
                        polynomial.el(),
                        Some(ring_post_multiplier(t, dim, nb_slots).unwrap().as_slice()),
                        "{context}"
                    );
                    assert_eq!(polynomial.parity(), Parity::Odd, "{context}");
                    assert_eq!(polynomial.modulus(), GBFVBootstrappingModulus::TSquare, "{context}");
                }
                GBFVBootstrappingVariant::Field { lut, symmetry } => {
                    let scale: UBig = &p / UBig::from(lut.len());
                    let f: Vec<UBig> = lut_polynomial(&p, noise_bound, &scale, lut, *symmetry).unwrap();
                    assert_eq!(polynomial.coeffs(), Host::centered(&f, &p).as_slice(), "{context}");
                    assert_eq!(polynomial.el(), None, "{context}");
                    // The parity of the table's symmetry, full without one.
                    let parity: Parity = match symmetry {
                        LutSymmetry::Odd => Parity::Odd,
                        LutSymmetry::Even => Parity::Even,
                        LutSymmetry::None => Parity::Full,
                    };
                    assert_eq!(polynomial.parity(), parity, "{context}");
                    assert_eq!(polynomial.modulus(), GBFVBootstrappingModulus::T, "{context}");
                }
            }

            let prepared: GBFVBootstrappingSetupPrepared<BE> = module
                .prepare_bootstrapping_setup(&setup, &layout, &setup.full_levels(layout.k, layout.k))
                .unwrap();
            assert!(Arc::ptr_eq(prepared.moduli(), &moduli), "{context}: the moduli are shared");
            assert_eq!(prepared.nb_slots(), nb_slots, "{context}");
            assert_eq!(prepared.stc_maps().len(), stc.len(), "{context}");
            assert_eq!(prepared.cts_maps().len(), cts.len(), "{context}");
            assert_eq!(prepared.stc_deferred(), deferred, "{context}");
            let grid_modulus = if ring { moduli.p_square() } else { moduli.p() };
            assert!(Arc::ptr_eq(prepared.grid().modulus(), grid_modulus), "{context}: grid");
            let evaluated = moduli.get(polynomial.modulus());
            assert!(
                prepared.polynomial_ptxt_mod().ptxt_mod().is_some_and(|m| m == evaluated),
                "{context}: the polynomial's modulus"
            );
            assert!(prepared.polynomial_ptxt_mod().serves(&layout), "{context}");
            assert_eq!(prepared.polynomial().degree(), polynomial.coeffs().len() - 1, "{context}");

            let mut galois: BTreeSet<i64> = stc
                .iter()
                .chain(&cts)
                .flat_map(|map| map.galois_elements(module.n().into()))
                .collect();
            galois.extend(module.gbfv_scaled_trace_galois_elements(layout.n, Degree(nb_slots as u32)));
            let galois: Vec<i64> = galois.into_iter().collect();
            assert_eq!(setup.galois_elements(module, layout.n), galois, "{context}: Galois elements");
            assert_eq!(prepared.galois_elements(), galois.as_slice(), "{context}: Galois elements");
        }
    }
}

/// With one slot, `t` of the degree of the subring, there are no factors, so the constants are
/// left to the bootstrapping: `beta^2` after CoeffToSlot for ring bootstrapping, the field
/// multiplier after SlotToCoeff and `beta` after CoeffToSlot for field bootstrapping. The
/// preparation holds no stage, each constant prepared at its degree, and only the keys of the
/// scaled trace onto the integers. It runs for the binomial modulus `X^32 - 2` in the subring of degree 16 and
/// for `X^128 - 2`, `X - 2` in the subring of degree 4, below the backend's minimum degree.
pub fn test_gbfv_bootstrapping_setup_one_slot<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let mut below_floor: Vec<i64> = vec![0; module.n()];
    below_floor[0] = -2;
    below_floor[module.n() / 4] = 1;
    let below_floor: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&below_floor).unwrap();
    assert!(below_floor.n() < BE::MIN_DEGREE);
    // `X - 2` of degree 4 has the characteristic 17, whose roots of unity serve degrees up to 8.
    for moduli in [
        module.bootstrapping_moduli(&GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS),
        Arc::new(GBFVBootstrappingModuli::new(module, &below_floor, 2, 3).unwrap()),
    ] {
        setup_one_slot(module, &moduli);
    }
}

/// The checks of [`test_gbfv_bootstrapping_setup_one_slot`] for the moduli `moduli`.
fn setup_one_slot<BE>(module: &Module<BE>, moduli: &Arc<GBFVBootstrappingModuli<BE>>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let t: &Arc<GBFVPlaintextModulus> = moduli.t();
    let dim: usize = t.n();
    let lut: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    let layout: GLWELayout = TestLayouts::ct(module.n(), 1);
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        GBFVBootstrappingVariant::Field {
            lut: lut.clone(),
            symmetry: LutSymmetry::None,
        },
    ] {
        let params = GBFVBootstrappingParams {
            dim,
            stc_decomposition: Vec::new(),
            cts_decomposition: Vec::new(),
            noise_bound: 1,
            sparse_hamming_weight: 32,
            variant: variant.clone(),
        };
        let setup: GBFVBootstrappingSetup<BE> = module.bootstrapping_setup(moduli, params).unwrap();
        assert_eq!(setup.nb_slots(), 1);
        assert!(setup.stc_maps().is_empty() && setup.cts_maps().is_empty());
        assert_eq!(setup.stc_deferred(), 0);
        match &variant {
            GBFVBootstrappingVariant::Ring { .. } => {
                assert_eq!(setup.stc_multiplier(), None);
                assert_eq!(setup.cts_multiplier(), Some(beta_square(t).unwrap().as_slice()));
            }
            GBFVBootstrappingVariant::Field { .. } => {
                let multiplier: Vec<IBig> = field_multiplier(t, dim, 1, &UBig::from(lut.len())).unwrap();
                assert_eq!(setup.stc_multiplier(), Some(multiplier.as_slice()));
                assert_eq!(setup.cts_multiplier(), Some(beta(t).unwrap().as_slice()));
            }
        }
        let prepared: GBFVBootstrappingSetupPrepared<BE> = module
            .prepare_bootstrapping_setup(&setup, &layout, &setup.full_levels(layout.k, layout.k))
            .unwrap();
        assert!(prepared.stc_maps().is_empty() && prepared.cts_maps().is_empty());
        // Each unfolded constant is prepared as the multiplier under its modulus: the
        // SlotToCoeff one under `p`, the CoeffToSlot one under `p^2` (ring) or `p` (field).
        let cts_modulus = match &variant {
            GBFVBootstrappingVariant::Ring { .. } => moduli.p_square(),
            GBFVBootstrappingVariant::Field { .. } => moduli.p(),
        };
        for (got, constant, modulus) in [
            (prepared.stc_multiplier(), setup.stc_multiplier(), moduli.p()),
            (prepared.cts_multiplier(), setup.cts_multiplier(), cts_modulus),
        ] {
            assert_eq!(
                got.is_some(),
                constant.is_some(),
                "a prepared multiplier per unfolded constant"
            );
            if let Some(got) = got {
                assert!(got.ptxt_mod().is_some_and(|m| m == modulus), "prepared under its modulus");
                assert_eq!(
                    constant.map(<[IBig]>::len),
                    Some(dim),
                    "the constant lives in the subring of t"
                );
            }
        }
        let trace: BTreeSet<i64> = module
            .gbfv_scaled_trace_galois_elements(layout.n, Degree(1))
            .into_iter()
            .collect();
        assert_eq!(prepared.galois_elements(), trace.into_iter().collect::<Vec<i64>>().as_slice());
    }
}

/// The setup refuses a dimension that is not a power of two between the degree of `t` and the
/// encoder's degree, decompositions of a zero size or that do not add up to the number of
/// factors, noise intervals that overlap, a lookup table of fewer than two entries, and an
/// arena below its query; the preparation refuses a ciphertext degree below the dimension or
/// above the module degree, and an arena below its query.
pub fn test_gbfv_bootstrapping_setup_rejects_invalid_parameters<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    const OP: &str = "gbfv bootstrapping setup";
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = module.bootstrapping_moduli(&GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS);
    let params = GBFVBootstrappingParams {
        dim: 64,
        stc_decomposition: vec![2, 2],
        cts_decomposition: vec![2, 2],
        noise_bound: 2,
        sparse_hamming_weight: 32,
        variant: GBFVBootstrappingVariant::Ring { stc_first: true },
    };
    // Every refusal precedes the scratch check: on a zero-byte arena.
    let error = |params: GBFVBootstrappingParams| {
        let Err(err) = with_scratch::<BE, _>(0, |scratch| {
            GBFVBootstrappingSetup::new(module, moduli.clone(), params, scratch)
        }) else {
            panic!("the setup accepted invalid parameters");
        };
        err.to_string()
    };
    let dimension: String =
        format!("{OP}: the dimension must be a power of two between the degree of t and the encoder's degree");
    for dim in [48, 8, 1024] {
        assert_eq!(
            error(GBFVBootstrappingParams { dim, ..params.clone() }),
            dimension,
            "dim={dim}"
        );
    }
    let sizes: &str = "eval map: the group sizes must be positive and add up to the number of factors";
    for decomposition in [vec![1, 2], vec![0, 4], vec![]] {
        assert_eq!(
            error(GBFVBootstrappingParams {
                stc_decomposition: decomposition.clone(),
                ..params.clone()
            }),
            sizes,
            "SlotToCoeff {decomposition:?}"
        );
        assert_eq!(
            error(GBFVBootstrappingParams {
                cts_decomposition: decomposition.clone(),
                ..params.clone()
            }),
            sizes,
            "CoeffToSlot {decomposition:?}"
        );
    }
    assert_eq!(
        error(GBFVBootstrappingParams {
            noise_bound: 32_769,
            ..params.clone()
        }),
        "digit removal polynomial: the noise interval [-B, B] must hold distinct residues modulo p"
    );
    let field = |lut: Vec<UBig>, noise_bound: usize| GBFVBootstrappingParams {
        noise_bound,
        variant: GBFVBootstrappingVariant::Field {
            lut,
            symmetry: LutSymmetry::None,
        },
        ..params.clone()
    };
    let four: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    assert_eq!(
        error(field(four.clone(), 8_192)),
        "lut polynomial: the noise intervals of different messages overlap, 2B + 1 > scale"
    );
    assert_eq!(
        error(field(vec![UBig::ZERO], 2)),
        "bootstrapping constants: the auxiliary modulus must be in 2..=p"
    );
    let bytes: usize = GBFVBootstrappingSetup::new_tmp_bytes(module, &moduli, &params);
    let Err(err) = with_scratch::<BE, _>(bytes - 1, |scratch| {
        GBFVBootstrappingSetup::new(module, moduli.clone(), params.clone(), scratch)
    }) else {
        panic!("the setup accepted a short arena");
    };
    assert_eq!(err.to_string(), format!("{OP}: scratch below its query"));

    const PREP: &str = "gbfv bootstrapping setup preparation";
    let setup: GBFVBootstrappingSetup<BE> = module.bootstrapping_setup(&moduli, params).unwrap();
    let prepare_error = |layout: &GLWELayout, bytes: usize| {
        let levels: GBFVBootstrappingLevels = setup.full_levels(layout.k, layout.k);
        let Err(err) = with_scratch::<BE, _>(bytes, |scratch| setup.prepare(module, layout, &levels, scratch)) else {
            panic!("the preparation accepted invalid operands");
        };
        err.to_string()
    };
    let degree: String =
        format!("{PREP}: the ciphertext degree must be a power of two between the dimension and the module degree");
    for n in [32, 2 * module.n()] {
        let layout: GLWELayout = TestLayouts::ct(n, 1);
        assert_eq!(prepare_error(&layout, 0), degree, "n={n}");
    }
    let layout: GLWELayout = TestLayouts::ct(module.n(), 1);
    let bytes: usize = setup.prepare_tmp_bytes(module, &layout, &setup.full_levels(layout.k, layout.k));
    assert_eq!(prepare_error(&layout, bytes - 1), format!("{PREP}: scratch below its query"));
}

/// The calibration of a precision schedule refuses, before any draw and on a zero-byte arena as
/// these precede the scratch check, a calibration without seeds or threads, a negative tolerance
/// (per point or combined), a dense distribution it cannot draw (none, zero, a weight above the
/// degree, a probability outside `[0, 1]`), a setup prepared from another setup or on another
/// schedule than the full one of the calibration's sparse precision, and an arena below its query.
pub fn test_gbfv_bootstrapping_calibration_rejects_invalid_parameters<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    const OP: &str = "gbfv bootstrapping calibration";
    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT;
    let boot: TestBootstrapping<BE> =
        TestBootstrapping::without_keys(module, preset, GBFVBootstrappingVariant::Ring { stc_first: false });
    let valid = GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h), preset.sparse_k());
    let bytes: usize = boot
        .setup
        .calibrate_levels_tmp_bytes(module, &boot.prepared, &boot.keys_layout, &valid);
    let refused = |prepared: &GBFVBootstrappingSetupPrepared<BE>,
                   calibration: &GBFVBootstrappingCalibration,
                   bytes: usize,
                   message: &str| {
        let mut source = Source::new([0x5E; 32]);
        let first = Source::new([0x5E; 32]).new_public_seed();
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            boot.setup
                .calibrate_levels(module, prepared, &boot.keys_layout, calibration, &mut source, scratch)
        })
        .unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert_eq!(source.new_public_seed(), first, "{message}: drew from the source");
    };
    let n: usize = boot.layout.n.as_usize();
    refused(
        &boot.prepared,
        &GBFVBootstrappingCalibration { seeds: 0, ..valid },
        0,
        "the calibration needs a seed",
    );
    refused(
        &boot.prepared,
        &GBFVBootstrappingCalibration { threads: 0, ..valid },
        0,
        "the calibration needs a thread",
    );
    for calibration in [
        GBFVBootstrappingCalibration {
            tolerance_bits: -1.0,
            ..valid
        },
        GBFVBootstrappingCalibration {
            combined_tolerance_bits: -1.0,
            ..valid
        },
    ] {
        refused(&boot.prepared, &calibration, 0, "the tolerances must not be negative");
    }
    for dense in [
        Distribution::NONE,
        Distribution::ZERO,
        Distribution::TernaryFixed(n + 1),
        Distribution::TernaryProb(1.5),
    ] {
        refused(
            &boot.prepared,
            &GBFVBootstrappingCalibration { dense, ..valid },
            0,
            &format!("the calibration cannot draw a dense secret of {dense:?} at degree {n}"),
        );
    }
    let other: TestBootstrapping<BE> =
        TestBootstrapping::without_keys(module, preset, Host::field_variant(LutSymmetry::None, &FIELD_LUT));
    refused(&other.prepared, &valid, 0, "the setup was prepared from another setup");
    let scheduled: GBFVBootstrappingSetupPrepared<BE> = module
        .prepare_bootstrapping_setup(&boot.setup, &boot.layout, &preset.levels(&boot.setup.params().variant))
        .unwrap();
    refused(
        &scheduled,
        &valid,
        0,
        "the setup must be prepared on the full schedule of the calibration's sparse precision",
    );
    refused(&boot.prepared, &valid, bytes - 1, "scratch below its query");
}

/// The calibration of ring bootstrapping with one slot (no stages, so the leading precision, the
/// polynomial's and its drop), over one seed: it succeeds, every precision of its schedule lies
/// between the sparse precision and the ciphertexts' and the bootstrapping on it decrypts to the
/// expected slots.
pub fn test_gbfv_bootstrapping_calibration_one_seed<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT;
    let mut boot: TestBootstrapping<BE> =
        TestBootstrapping::new(module, preset, GBFVBootstrappingVariant::Ring { stc_first: false }, 0x3E);
    let calibration = GBFVBootstrappingCalibration {
        seeds: 1,
        ..GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h), preset.sparse_k())
    };
    let levels: GBFVBootstrappingLevels = calibrate(module, &boot, &calibration, 0x3F).levels;
    let (sparse_k, k): (TorusPrecision, TorusPrecision) = (preset.sparse_k(), boot.layout.k);
    assert!(
        [levels.leading_k, levels.poly_k]
            .iter()
            .chain(&levels.cts_k)
            .chain(&levels.deferred_k)
            .all(|level| (sparse_k..=k).contains(level)),
        "a precision of the schedule leaves [sparse_k, k]: {levels:?}"
    );
    boot.schedule(module, &levels);
    let vector: Vec<UBig> = boot.input(0x40);
    let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0x41);
    let out: GBFVCiphertextOwned<BE> =
        boot.bootstrap_at(module, &ct, levels.deferred_k.last().copied().unwrap_or(levels.poly_k), 0xB5);
    assert_eq!(boot.slots(module, &out), boot.expected(&vector), "the schedule decrypts");
}

/// The fresh secrets of `seeds`, none of the calibration's, each with its own keys and encryption
/// of `vector`, bootstrapped without a schedule and on `levels`: each must decrypt to the expected
/// slots both ways and keep its budget ([`Host::fresh_passes`] against `worst_case`). Returns the
/// seeds that do not keep it, after reporting every one.
fn fresh_failures<BE>(
    module: &Module<BE>,
    boot: &mut TestBootstrapping<BE>,
    levels: &GBFVBootstrappingLevels,
    worst_case: f64,
    vector: &[UBig],
    seeds: std::ops::Range<u8>,
) -> Vec<String>
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let full: GBFVBootstrappingLevels = boot.prepared.levels().clone();
    let expected: Vec<UBig> = boot.expected(vector);
    let out_k: TorusPrecision = levels.deferred_k.last().copied().unwrap_or(levels.poly_k);
    let mut failures: Vec<String> = Vec::new();
    for seed in seeds {
        let set = boot.key_set(module, seed);
        boot.receive(module, &set);
        let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, vector, seed);
        boot.schedule(module, &full);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap(module, &ct);
        assert_eq!(boot.slots(module, &out), expected, "seed {seed:#x}: without a schedule");
        let plain: f64 = noise_budget(module, &out, boot.sk());
        boot.schedule(module, levels);
        let out: GBFVCiphertextOwned<BE> = boot.bootstrap_at(module, &ct, out_k, 0xB5);
        assert_eq!(boot.slots(module, &out), expected, "seed {seed:#x}: on the schedule");
        let leveled: f64 = noise_budget(module, &out, boot.sk());
        let passes: bool = Host::fresh_passes(leveled, plain, worst_case);
        eprintln!(
            "  seed {seed:#x}: {plain:.1} bits without a schedule, {leveled:.1} on it{}",
            if passes { "" } else { " FAILS" }
        );
        if !passes {
            failures.push(format!("{seed:#x}: {plain:.1} -> {leveled:.1} bits"));
        }
    }
    boot.schedule(module, &full);
    failures
}

/// The precision schedule of `boot`, calibrated by the library with `calibration` from the
/// source of `seed` ([`GBFVBootstrappingSetup::calibrate_levels`]).
///
/// [`GBFVBootstrappingSetup::calibrate_levels`]: crate::layouts::GBFVBootstrappingSetup::calibrate_levels
fn calibrate<BE>(
    module: &Module<BE>,
    boot: &TestBootstrapping<BE>,
    calibration: &GBFVBootstrappingCalibration,
    seed: u8,
) -> GBFVCalibratedLevels
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    with_scratch::<BE, _>(
        boot.setup
            .calibrate_levels_tmp_bytes(module, &boot.prepared, &boot.keys_layout, calibration),
        |scratch| {
            boot.setup.calibrate_levels(
                module,
                &boot.prepared,
                &boot.keys_layout,
                calibration,
                &mut Source::new([seed; 32]),
                scratch,
            )
        },
    )
    .unwrap()
}

/// The calibration of five seeds, on as many threads, of [`GBFVBootstrappingCalibration::new`]
/// for `boot`.
fn calibrate_five<BE>(module: &Module<BE>, boot: &TestBootstrapping<BE>) -> GBFVCalibratedLevels
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let new = GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h), boot.sparse_k.into());
    let calibration = GBFVBootstrappingCalibration {
        threads: new.seeds,
        ..new
    };
    calibrate(module, boot, &calibration, 0xCA)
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
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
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

/// The calibration of the precision schedules of `presets` for ring and field bootstrapping, with
/// the library's calibration (five seeds from a fixed source, 1 bit per point), reported and checked
/// against their pins as floors ([`check_calibration`]) on the fresh secrets of `seeds`.
fn calibrate_presets<BE>(module: &Module<BE>, presets: &[&GBFVBootstrappingPreset], seeds: std::ops::Range<u8>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let mut failures = CalibrationFailures::default();
    for &preset in presets {
        for variant in [
            GBFVBootstrappingVariant::Ring { stc_first: false },
            Host::field_variant(LutSymmetry::None, &FIELD_LUT),
        ] {
            let mut boot: TestBootstrapping<BE> = TestBootstrapping::new(module, preset, variant.clone(), 0x40);
            let calibrated: GBFVCalibratedLevels = calibrate_five(module, &boot);
            eprintln!(
                "calibrated {} {variant:?}: {}, worst case {:.1} bits",
                preset.name(),
                levels_in_limbs(&calibrated.levels, preset.base2k()),
                calibrated.worst_case_budget
            );
            let vector: Vec<UBig> = boot.input(0xB0);
            let pinned = GBFVCalibratedLevels {
                levels: preset.levels(&variant),
                worst_case_budget: preset.worst_case_budget(&variant),
            };
            failures.extend(check_calibration(
                module,
                &mut boot,
                &calibrated,
                &pinned,
                &vector,
                seeds.clone(),
                &format!("{} {variant:?}", preset.name()),
            ));
        }
    }
    failures.assert_none();
}

/// Calibrates the precision schedules of ring and field bootstrapping at the parameters of the
/// `N = 2^14` tests ([`test_gbfv_bootstrap_ring`], [`test_gbfv_bootstrap_field`]) with the
/// library's calibration ([`GBFVBootstrappingSetup::calibrate_levels`], five seeds from a fixed
/// source, 1 bit per point), reports the schedules and checks them against the pinned presets of
/// the `N = 2^14` tests as floors (`check_calibration`): the worst case may not fall more than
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
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    test_gbfv_bootstrapping_calibration_n14_with(module, &GBFVBootstrappingPreset::N14_BASE2K_17);
}

/// [`test_gbfv_bootstrapping_calibration_n14`] on the parameter set `params`, against its presets
/// ([`GBFVBootstrappingPreset::levels`]). The 47-bit digits of
/// [`GBFVBootstrappingPreset::N14_BASE2K_47`] take a backend serving them at degree `2^14`.
pub fn test_gbfv_bootstrapping_calibration_n14_with<BE>(module: &Module<BE>, params: &GBFVBootstrappingPreset)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibrate_presets(module, &[params], 0x90..0x9A);
}

/// Calibrates the precision schedules of ring and field bootstrapping at the insecure test
/// parameters (`N = 512`, `t = X^32 - 2`), with 4 slots in the subring of degree 64 and with one
/// slot, as [`test_gbfv_bootstrapping_calibration_n14`] does, reports them and checks them against
/// the pinned presets of the small-parameter tests as floors, on twenty fresh secrets.
pub fn test_gbfv_bootstrapping_calibration_small<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibrate_presets(
        module,
        &[
            &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
            &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT,
        ],
        0x90..0xA4,
    );
}
