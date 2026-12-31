//! The bootstrapping context: its stages, constants and polynomial against their definition, the
//! calibration of its precision schedule, and their refusals.

use std::collections::BTreeSet;

use dashu_int::{IBig, UBig};
use poulpy_core::{
    Distribution,
    layouts::{Degree, GLWELayout, Parity, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::{GBFVLinearTransformationHostOps, GBFVScaledTraceOps},
    bootstrapping::{
        GBFVBootstrappingCalibration, GBFVCalibratedLevels,
        constants::{beta, beta_square, field_lut_scale_lifted, field_multiplier, field_multiplier_lifted, ring_post_multiplier},
        eval_map::{GBFVEvalMapRoots, defining_moduli, group_factors},
        polynomial::{LutScale, LutSymmetry, lowest_digit_removal_polynomial, lut_polynomial},
    },
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBootstrappingContext, GBFVBootstrappingContextPrepared, GBFVBootstrappingLevels, GBFVBootstrappingModuli,
        GBFVBootstrappingModulus, GBFVBootstrappingPlan, GBFVBootstrappingVariant, GBFVCiphertextOwned, GBFVInfos,
        GBFVLinearTransformation, GBFVPlaintextModulus,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncodingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, TestLayouts,
        bootstrapping::{BootstrappingTestOps, FIELD_LUT, GBFVBootstrappingTestModule, TestBootstrapping, square_times_unit},
        linear_transformation::LinearTransformationTestOps,
    },
};

/// Asserts that two precomputed linear transformations are the same: degree, size, modulus, defining
/// modulus and every constant of their schedule.
fn assert_same_map(got: &GBFVLinearTransformation, want: &GBFVLinearTransformation, case: &str) {
    assert_eq!(
        (got.n(), got.dim(), got.modulus()),
        (want.n(), want.dim(), want.modulus()),
        "{case}"
    );
    assert_eq!(got.defining_modulus(), want.defining_modulus(), "{case}: defining modulus");
    let (a, b) = (got.transform(), want.transform());
    assert_eq!(a.baby_galois, b.baby_galois, "{case}: baby steps");
    assert_eq!(a.giant_steps.len(), b.giant_steps.len(), "{case}: giant steps");
    for (ga, gb) in a.giant_steps.iter().zip(&b.giant_steps) {
        assert_eq!(ga.galois, gb.galois, "{case}: giant step");
        assert_eq!(ga.diagonals.len(), gb.diagonals.len(), "{case}: diagonals");
        for (da, db) in ga.diagonals.iter().zip(&gb.diagonals) {
            assert_eq!(da.baby_galois, db.baby_galois, "{case}: baby step");
            assert_eq!(da.plaintext, db.plaintext, "{case}: constant");
        }
    }
}

/// The stages a context must hold: the factors grouped by `decomposition`, flattened modulo the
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
    (base, all_slots): (&GBFVPlaintextModulus, &GBFVPlaintextModulus),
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

/// The bootstrapping context of the binomial modulus `X^32 - 2` in the subring of degree 64, four
/// slots and four factors per direction, for both variants: the stages are the grouped factors,
/// flattened modulo their defining moduli (from `t^2` and `p^2` for the CoeffToSlot stages of
/// ring bootstrapping), with `beta^2` folded into the last CoeffToSlot stage (ring), or the field
/// multiplier into the first SlotToCoeff stage and `beta` into the last CoeffToSlot stage
/// (field), and nothing left unfolded; without `stc_first`, the leading SlotToCoeff stages of at
/// most `log2(nb_slots)` factors are deferred; the polynomial is the centered digit removal
/// polynomial times the post-multiplier under `t^2` (ring) or the centered lookup table
/// polynomial under `t` (field). Lifted field bootstrapping flattens its SlotToCoeff stages
/// modulo the defining moduli of `t^2` and `p^2`, folds in the lifted field multiplier and
/// evaluates the table at the fractional scale `round(p^2 / aux) / p`, its mod raise still to `p`.
/// The preparation for degree-512 ciphertexts holds every stage,
/// the polynomial under its modulus, the mod raise to `p^2` (ring) or `p` (field), and the Galois
/// elements of the stages and of the scaled trace onto the subring of degree 4.
pub fn test_gbfv_bootstrapping_context<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let t: &GBFVPlaintextModulus = &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS.ptxt_mod();
    let p: UBig = t.characteristic().clone();
    let (dim, nb_slots, noise_bound): (usize, usize, usize) = (64, 4, 2);
    let identity: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    // An odd table vanishes where a message interval meets its own negation, at 0 and p / 2.
    let odd: Vec<UBig> = vec![UBig::ZERO, UBig::from(5u8), UBig::ZERO, &p - UBig::from(5u8)];
    let variants: [(&str, GBFVBootstrappingVariant); 6] = [
        ("ring", GBFVBootstrappingVariant::Ring { stc_first: true }),
        ("ring, not stc_first", GBFVBootstrappingVariant::Ring { stc_first: false }),
        (
            "field",
            GBFVBootstrappingVariant::Field {
                lut: identity,
                symmetry: LutSymmetry::None,
                lifting: false,
            },
        ),
        (
            "field, odd table",
            GBFVBootstrappingVariant::Field {
                lut: odd.clone(),
                symmetry: LutSymmetry::Odd,
                lifting: false,
            },
        ),
        (
            "field, lifted",
            GBFVBootstrappingVariant::Field {
                lut: (0..4u8).map(UBig::from).collect(),
                symmetry: LutSymmetry::None,
                lifting: true,
            },
        ),
        (
            "field, lifted, odd table",
            GBFVBootstrappingVariant::Field {
                lut: odd,
                symmetry: LutSymmetry::Odd,
                lifting: true,
            },
        ),
    ];
    let layout: GLWELayout = TestLayouts::ct(module.n(), 1);
    for (label, variant) in variants {
        for (stc_decomposition, cts_decomposition) in [(vec![1usize, 1, 2], vec![2usize, 1, 1]), (vec![4], vec![1, 1, 1, 1])] {
            let case: String = format!("{label}, stages {stc_decomposition:?} / {cts_decomposition:?}");
            let plan = GBFVBootstrappingPlan {
                stc_decomposition: stc_decomposition.clone(),
                cts_decomposition: cts_decomposition.clone(),
                noise_bound,
                levels: None,
                ..GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS.plan(variant.clone())
            };
            let context: GBFVBootstrappingContext<BE> = module.bootstrapping_context(&plan).unwrap();
            let moduli: &GBFVBootstrappingModuli<BE> = context.moduli();
            assert_eq!(context.plan(), &plan, "{case}");
            assert_eq!((plan.dim, plan.nb_slots()), (dim, nb_slots), "{case}");
            assert_eq!((moduli.t(), moduli.t_square()), (t, &t.square().unwrap()), "{case}");
            assert!(
                context.stc_multiplier.is_none() && context.cts_multiplier.is_none(),
                "{case}: every constant is folded"
            );

            let ring: bool = matches!(variant, GBFVBootstrappingVariant::Ring { .. });
            let lifted: bool = matches!(variant, GBFVBootstrappingVariant::Field { lifting: true, .. });
            let stc_moduli = if lifted {
                (moduli.t_square(), moduli.p_square())
            } else {
                (t, moduli.p())
            };
            assert_eq!(context.input_ptxt_mod(), stc_moduli.0, "{case}: the input modulus");
            let (stc_first, cts_last, cts_moduli) = match &variant {
                GBFVBootstrappingVariant::Ring { .. } => (
                    None,
                    beta_square(t, moduli.t_square()).unwrap(),
                    (moduli.t_square(), moduli.p_square()),
                ),
                GBFVBootstrappingVariant::Field { lut, .. } => (
                    Some(if lifted {
                        field_multiplier_lifted(t, moduli.t_square(), dim, nb_slots, &UBig::from(lut.len())).unwrap()
                    } else {
                        field_multiplier(t, dim, nb_slots, &UBig::from(lut.len())).unwrap()
                    }),
                    beta(t).unwrap(),
                    (moduli.t(), moduli.p()),
                ),
            };
            let stc: Vec<GBFVLinearTransformation> = expected_stages(
                module,
                moduli,
                dim,
                nb_slots,
                true,
                &stc_decomposition,
                stc_moduli,
                (stc_first.as_deref(), None),
            );
            let cts: Vec<GBFVLinearTransformation> = expected_stages(
                module,
                moduli,
                dim,
                nb_slots,
                false,
                &cts_decomposition,
                cts_moduli,
                (None, Some(&cts_last)),
            );
            assert_eq!(context.stc_maps.len(), stc.len(), "{case}: SlotToCoeff stages");
            assert_eq!(context.cts_maps.len(), cts.len(), "{case}: CoeffToSlot stages");
            for (index, (got, want)) in context.stc_maps.iter().zip(&stc).enumerate() {
                assert_same_map(got, want, &format!("{case}: SlotToCoeff stage {index}"));
            }
            for (index, (got, want)) in context.cts_maps.iter().zip(&cts).enumerate() {
                assert_same_map(got, want, &format!("{case}: CoeffToSlot stage {index}"));
            }

            let deferred: usize = match (&variant, stc_decomposition.as_slice()) {
                (GBFVBootstrappingVariant::Ring { stc_first: false }, [1, 1, 2]) => 2,
                _ => 0,
            };
            assert_eq!(plan.stc_deferred(), deferred, "{case}: deferred stages");

            let polynomial = &context.polynomial;
            match &variant {
                GBFVBootstrappingVariant::Ring { .. } => {
                    let f: Vec<UBig> = lowest_digit_removal_polynomial(&p, noise_bound).unwrap();
                    assert_eq!(
                        polynomial.coeffs.as_slice(),
                        Host::centered(&f, &(&p * &p)).as_slice(),
                        "{case}"
                    );
                    assert_eq!(
                        polynomial.el.as_deref(),
                        Some(ring_post_multiplier(t, moduli.t_square(), dim, nb_slots).unwrap().as_slice()),
                        "{case}"
                    );
                    assert_eq!(polynomial.parity, Parity::Odd, "{case}");
                    assert_eq!(polynomial.modulus, GBFVBootstrappingModulus::TSquare, "{case}");
                }
                GBFVBootstrappingVariant::Field { lut, symmetry, .. } => {
                    let scale: LutScale = if lifted {
                        field_lut_scale_lifted(t, &UBig::from(lut.len())).unwrap()
                    } else {
                        LutScale::integer(&p / UBig::from(lut.len()))
                    };
                    let f: Vec<UBig> = lut_polynomial(&p, noise_bound, &scale, lut, *symmetry).unwrap();
                    assert_eq!(polynomial.coeffs.as_slice(), Host::centered(&f, &p).as_slice(), "{case}");
                    assert_eq!(polynomial.el.as_deref(), None, "{case}");
                    // The parity of the table's symmetry, full without one.
                    let parity: Parity = match symmetry {
                        LutSymmetry::Odd => Parity::Odd,
                        LutSymmetry::Even => Parity::Even,
                        LutSymmetry::None => Parity::Full,
                    };
                    assert_eq!(polynomial.parity, parity, "{case}");
                    assert_eq!(polynomial.modulus, GBFVBootstrappingModulus::T, "{case}");
                }
            }

            let prepared: GBFVBootstrappingContextPrepared<BE> = module.prepare_bootstrapping_context(&context, &layout).unwrap();
            assert_eq!(prepared.plan(), &plan, "{case}");
            assert_eq!(prepared.stc_maps().len(), stc.len(), "{case}");
            assert_eq!(prepared.cts_maps().len(), cts.len(), "{case}");
            let k: TorusPrecision = layout.k;
            let full = GBFVBootstrappingLevels {
                leading_k: k,
                cts_k: vec![k; cts.len()],
                poly_k: k,
                poly_level_drop: TorusPrecision(0),
                deferred_k: vec![k; deferred],
            };
            assert_eq!(prepared.levels(), &full, "{case}: every step at the ciphertexts' precision");
            let mod_raise_modulus = if ring { moduli.p_square() } else { moduli.p() };
            assert!(prepared.mod_raise().modulus() == mod_raise_modulus, "{case}: mod raise");
            let evaluated = moduli.get(polynomial.modulus);
            assert!(
                prepared.polynomial_ptxt_mod().ptxt_mod().is_some_and(|m| m == evaluated),
                "{case}: the polynomial's modulus"
            );
            assert!(prepared.polynomial_ptxt_mod().serves(&layout), "{case}");
            assert_eq!(prepared.polynomial().degree(), polynomial.coeffs.len() - 1, "{case}");

            let mut galois: BTreeSet<i64> = stc
                .iter()
                .chain(&cts)
                .flat_map(|map| map.galois_elements(module.n().into()))
                .collect();
            galois.extend(module.gbfv_scaled_trace_galois_elements(layout.n, Degree(nb_slots as u32)));
            let galois: Vec<i64> = galois.into_iter().collect();
            assert_eq!(context.galois_elements(module, layout.n), galois, "{case}: Galois elements");
            assert_eq!(prepared.galois_elements(), galois.as_slice(), "{case}: Galois elements");
        }
    }
}

/// With one slot, `t` of the degree of the subring, there are no factors, so the constants are
/// left to the bootstrapping: `beta^2` after CoeffToSlot for ring bootstrapping, the field
/// multiplier after SlotToCoeff and `beta` after CoeffToSlot for field bootstrapping. The
/// preparation holds no stage, each constant prepared at its degree, and only the keys of the
/// scaled trace onto the integers. It runs for the binomial modulus `X^32 - 2` in the subring of degree 16 and
/// for `X^128 - 2`, `X - 2` in the subring of degree 4, below the backend's minimum degree.
pub fn test_gbfv_bootstrapping_context_one_slot<BE>(module: &Module<BE>)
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
    for t in [GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS.ptxt_mod(), below_floor] {
        context_one_slot(module, &t);
    }
}

/// The checks of [`test_gbfv_bootstrapping_context_one_slot`] for the plaintext modulus `t`.
fn context_one_slot<BE>(module: &Module<BE>, t: &GBFVPlaintextModulus)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let dim: usize = t.n();
    let lut: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    let layout: GLWELayout = TestLayouts::ct(module.n(), 1);
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        GBFVBootstrappingVariant::Field {
            lut: lut.clone(),
            symmetry: LutSymmetry::None,
            lifting: false,
        },
        GBFVBootstrappingVariant::Field {
            lut: lut.clone(),
            symmetry: LutSymmetry::None,
            lifting: true,
        },
    ] {
        let plan = GBFVBootstrappingPlan {
            t: t.clone(),
            dim,
            noise_bound: 1,
            levels: None,
            ..GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT.plan(variant.clone())
        };
        let context: GBFVBootstrappingContext<BE> = module.bootstrapping_context(&plan).unwrap();
        let moduli: &GBFVBootstrappingModuli<BE> = context.moduli();
        assert_eq!(plan.nb_slots(), 1);
        assert!(context.stc_maps.is_empty() && context.cts_maps.is_empty());
        assert_eq!(plan.stc_deferred(), 0);
        match &variant {
            GBFVBootstrappingVariant::Ring { .. } => {
                assert_eq!(context.stc_multiplier.as_deref(), None);
                assert_eq!(
                    context.cts_multiplier.as_deref(),
                    Some(beta_square(t, moduli.t_square()).unwrap().as_slice())
                );
            }
            GBFVBootstrappingVariant::Field { lifting, .. } => {
                let aux: UBig = UBig::from(lut.len());
                let multiplier: Vec<IBig> = if *lifting {
                    field_multiplier_lifted(t, moduli.t_square(), dim, 1, &aux).unwrap()
                } else {
                    field_multiplier(t, dim, 1, &aux).unwrap()
                };
                assert_eq!(context.stc_multiplier.as_deref(), Some(multiplier.as_slice()));
                assert_eq!(context.cts_multiplier.as_deref(), Some(beta(t).unwrap().as_slice()));
            }
        }
        let prepared: GBFVBootstrappingContextPrepared<BE> = module.prepare_bootstrapping_context(&context, &layout).unwrap();
        assert!(prepared.stc_maps().is_empty() && prepared.cts_maps().is_empty());
        // Each unfolded constant is prepared as the multiplier under its modulus: the
        // SlotToCoeff one under `p` (`p^2` lifted), the CoeffToSlot one under `p^2` (ring) or `p`
        // (field).
        let cts_modulus = match &variant {
            GBFVBootstrappingVariant::Ring { .. } => moduli.p_square(),
            GBFVBootstrappingVariant::Field { .. } => moduli.p(),
        };
        let stc_modulus = match &variant {
            GBFVBootstrappingVariant::Field { lifting: true, .. } => moduli.p_square(),
            _ => moduli.p(),
        };
        for (got, constant, modulus) in [
            (prepared.stc_multiplier(), context.stc_multiplier.as_deref(), stc_modulus),
            (prepared.cts_multiplier(), context.cts_multiplier.as_deref(), cts_modulus),
        ] {
            assert_eq!(
                got.is_some(),
                constant.is_some(),
                "a prepared multiplier per unfolded constant"
            );
            if let Some(got) = got {
                assert!(got.ptxt_mod_id() == Some(modulus.id()), "prepared under its modulus");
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

/// The context refuses a plan with a dimension that is not a power of two between the degree of `t`
/// and the module degree, decompositions of a zero size or that do not add up to the number of
/// factors, noise intervals that overlap, a lookup table of fewer than two entries, a generator of
/// `(t^2)` beyond the subring, and an arena below its query; the preparation refuses a ciphertext
/// degree below the dimension or above the module degree, a sparse precision of zero or above the
/// ciphertexts', and an arena below its query.
pub fn test_gbfv_bootstrapping_context_rejects_invalid_parameters<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    const OP: &str = "gbfv bootstrapping context";
    let plan = GBFVBootstrappingPlan {
        stc_decomposition: vec![2, 2],
        cts_decomposition: vec![2, 2],
        noise_bound: 2,
        levels: None,
        ..GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS.plan(GBFVBootstrappingVariant::Ring { stc_first: true })
    };
    // Every refusal precedes the scratch check: on a zero-byte arena.
    let error = |plan: GBFVBootstrappingPlan| {
        let Err(err) = with_scratch::<BE, _>(0, |scratch| GBFVBootstrappingContext::compile(module, &plan, scratch)) else {
            panic!("the context accepted an invalid plan");
        };
        err.to_string()
    };
    // A refusal of the moduli is one of the query too.
    let refused_moduli = |plan: GBFVBootstrappingPlan, message: &str| {
        let query = GBFVBootstrappingContext::compile_tmp_bytes(module, &plan).expect_err("refused");
        assert_eq!(query.to_string(), message);
        assert_eq!(error(plan), message);
    };
    for dim in [48, 8, 1024] {
        refused_moduli(
            GBFVBootstrappingPlan { dim, ..plan.clone() },
            "bootstrapping moduli: the dimension must be a power of two between the degree of t and the module degree",
        );
    }
    let sizes: &str = "eval map: the group sizes must be positive and add up to the number of factors";
    for decomposition in [vec![1, 2], vec![0, 4], vec![]] {
        assert_eq!(
            error(GBFVBootstrappingPlan {
                stc_decomposition: decomposition.clone(),
                ..plan.clone()
            }),
            sizes,
            "SlotToCoeff {decomposition:?}"
        );
        assert_eq!(
            error(GBFVBootstrappingPlan {
                cts_decomposition: decomposition.clone(),
                ..plan.clone()
            }),
            sizes,
            "CoeffToSlot {decomposition:?}"
        );
    }
    assert_eq!(
        error(GBFVBootstrappingPlan {
            noise_bound: 32_769,
            ..plan.clone()
        }),
        "digit removal polynomial: the noise interval [-B, B] must hold distinct residues modulo p"
    );
    let field = |lut: Vec<UBig>, noise_bound: usize| GBFVBootstrappingPlan {
        noise_bound,
        variant: GBFVBootstrappingVariant::Field {
            lut,
            symmetry: LutSymmetry::None,
            lifting: false,
        },
        ..plan.clone()
    };
    let four: Vec<UBig> = (0..4u8).map(UBig::from).collect();
    assert_eq!(
        error(field(four.clone(), 8_192)),
        "lut polynomial: the noise intervals of different messages overlap, 2B >= scale"
    );
    // Lifted, the scale is `round(p^2 / 4) / p`, a little above `floor(p / 4) = 16_384`: so
    // radius 8192 still separates the messages.
    let lifted = |noise_bound: usize| GBFVBootstrappingPlan {
        noise_bound,
        variant: GBFVBootstrappingVariant::Field {
            lut: four.clone(),
            symmetry: LutSymmetry::None,
            lifting: true,
        },
        ..plan.clone()
    };
    assert_eq!(
        error(lifted(8_193)),
        "lut polynomial: the noise intervals of different messages overlap, 2B >= scale"
    );
    let wide = GBFVBootstrappingPlan {
        t_square: Some(square_times_unit(&plan.t, 128)),
        ..plan.clone()
    };
    refused_moduli(wide, "bootstrapping moduli: t_square must live in the subring of degree dim");
    assert_eq!(
        error(field(vec![UBig::ZERO], 2)),
        "bootstrapping constants: the auxiliary modulus must be in 2..=p"
    );
    let bytes: usize = GBFVBootstrappingContext::compile_tmp_bytes(module, &plan).unwrap();
    let Err(err) = with_scratch::<BE, _>(bytes - 1, |scratch| GBFVBootstrappingContext::compile(module, &plan, scratch)) else {
        panic!("the context accepted a short arena");
    };
    assert_eq!(err.to_string(), format!("{OP}: scratch below its query"));

    const PREP: &str = "gbfv bootstrapping context preparation";
    let prepare_error = |context: &GBFVBootstrappingContext<BE>, layout: &GLWELayout, bytes: usize| {
        let Err(err) = with_scratch::<BE, _>(bytes, |scratch| context.prepare(module, layout, scratch)) else {
            panic!("the preparation accepted invalid operands");
        };
        err.to_string()
    };
    let context: GBFVBootstrappingContext<BE> = module.bootstrapping_context(&plan).unwrap();
    let degree: String =
        format!("{PREP}: the ciphertext degree must be a power of two between the dimension and the module degree");
    for n in [32, 2 * module.n()] {
        let layout: GLWELayout = TestLayouts::ct(n, 1);
        assert_eq!(prepare_error(&context, &layout, 0), degree, "n={n}");
    }
    let layout: GLWELayout = TestLayouts::ct(module.n(), 1);
    let bytes: usize = context.prepare_tmp_bytes(module, &layout);
    assert_eq!(
        prepare_error(&context, &layout, bytes - 1),
        format!("{PREP}: scratch below its query")
    );
    for sparse_k in [0, layout.k.as_u32() + 1] {
        let plan = GBFVBootstrappingPlan {
            sparse_k: TorusPrecision(sparse_k),
            ..plan.clone()
        };
        assert_eq!(
            prepare_error(&module.bootstrapping_context(&plan).unwrap(), &layout, 0),
            format!("{PREP}: every precision of the plan must be positive and at most the ciphertexts'"),
            "sparse_k={sparse_k}"
        );
    }
}

/// The calibration of a precision schedule refuses, before any draw and on a zero-byte arena as
/// these precede the scratch check, a calibration without seeds or threads, a tolerance that is
/// not positive (zero, negative, NaN), a dense distribution it cannot draw (none, zero, a weight
/// above the degree, a probability outside `[0, 1]`), a context prepared from another plan or on a
/// schedule, and an arena below its query.
pub fn test_gbfv_bootstrapping_calibration_rejects_invalid_parameters<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    const OP: &str = "gbfv bootstrapping calibration";
    let preset: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT;
    let ring = GBFVBootstrappingVariant::Ring { stc_first: false };
    let boot: TestBootstrapping<BE> = TestBootstrapping::without_keys(module, preset, ring.clone());
    let valid = GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h));
    let bytes: usize = boot
        .context
        .calibrate_levels_tmp_bytes(module, &boot.prepared, &boot.keys_layout, &valid);
    let refused = |prepared: &GBFVBootstrappingContextPrepared<BE>,
                   calibration: &GBFVBootstrappingCalibration,
                   bytes: usize,
                   message: &str| {
        let mut source = module.source([0x5E; 32]);
        let first = module.source([0x5E; 32]).new_public_seed();
        let err = with_scratch::<BE, _>(bytes, |scratch| {
            boot.context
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
    for tolerance_bits in [0.0, -1.0, f64::NAN] {
        refused(
            &boot.prepared,
            &GBFVBootstrappingCalibration { tolerance_bits, ..valid },
            0,
            "the tolerance must be positive",
        );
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
    refused(&other.prepared, &valid, 0, "the context was prepared from another plan");
    let scheduled: GBFVBootstrappingContextPrepared<BE> = module
        .prepare_bootstrapping_context(&module.bootstrapping_context(&preset.plan(ring)).unwrap(), &boot.layout)
        .unwrap();
    refused(&scheduled, &valid, 0, "the context must be prepared without a schedule");
    refused(&boot.prepared, &valid, bytes - 1, "scratch below its query");
}

/// The calibration of ring bootstrapping with one slot (no stages, so the leading precision, the
/// polynomial's and its drop), over one secret: it succeeds, every precision of its schedule is a
/// whole number of limbs between one limb and the ciphertexts' precision, the leading one no lower
/// than the sparse precision, and the bootstrapping on it decrypts to the expected slots.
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
        ..GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h))
    };
    let levels: GBFVBootstrappingLevels = calibrate(module, &boot, &calibration, 0x3F).levels;
    let (base2k, k): (u32, TorusPrecision) = (boot.layout.base2k.as_u32(), boot.layout.k);
    assert!(
        [levels.leading_k, levels.poly_k]
            .iter()
            .chain(&levels.cts_k)
            .chain(&levels.deferred_k)
            .all(|level| level.as_u32().is_multiple_of(base2k) && (TorusPrecision(base2k)..=k).contains(level))
            && levels.leading_k >= boot.context.plan().sparse_k,
        "a precision of the schedule is not whole limbs in [one limb, k], or the leading one is below sparse_k: {levels:?}"
    );
    boot.schedule(module, Some(levels.clone()));
    let vector: Vec<UBig> = boot.input(0x40);
    let ct: GBFVCiphertextOwned<BE> = boot.encrypt(module, &vector, 0x41);
    let out: GBFVCiphertextOwned<BE> =
        boot.bootstrap_at(module, &ct, levels.deferred_k.last().copied().unwrap_or(levels.poly_k), 0xB5);
    assert_eq!(boot.slots(module, &out), boot.expected(&vector), "the schedule decrypts");
}

/// The precision schedule of `boot`, calibrated by the library with `calibration` from the
/// source of `seed` ([`GBFVBootstrappingContext::calibrate_levels`]).
///
/// [`GBFVBootstrappingContext::calibrate_levels`]: crate::layouts::GBFVBootstrappingContext::calibrate_levels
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
        boot.context
            .calibrate_levels_tmp_bytes(module, &boot.prepared, &boot.keys_layout, calibration),
        |scratch| {
            boot.context.calibrate_levels(
                module,
                &boot.prepared,
                &boot.keys_layout,
                calibration,
                &mut module.source([seed; 32]),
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

/// How far the worst case of a calibration may lie from its pin, in bits: the pin keeps one
/// decimal.
const WORST_CASE_PIN_BITS: f64 = 0.1;

/// The calibration of `variant` on the parameter set `preset`, from a fixed source with the
/// library's defaults ([`GBFVBootstrappingCalibration::new`], two secrets, here on two threads, at
/// 1 bit): it bootstraps twice and must give the pinned schedule of the preset
/// ([`GBFVBootstrappingPreset::plan`]) exactly, and its pinned worst case
/// ([`GBFVBootstrappingPreset::worst_case_budget`]) within [`WORST_CASE_PIN_BITS`]. A change that
/// moves the noise fails here until the presets are re-calibrated and re-pinned.
fn calibration_against_pin<BE>(module: &Module<BE>, preset: &GBFVBootstrappingPreset, variant: GBFVBootstrappingVariant)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let boot: TestBootstrapping<BE> = TestBootstrapping::without_keys(module, preset, variant.clone());
    let new = GBFVBootstrappingCalibration::new(Distribution::TernaryFixed(boot.dense_h));
    let calibration = GBFVBootstrappingCalibration {
        threads: new.seeds,
        ..new
    };
    let start = std::time::Instant::now();
    let calibrated: GBFVCalibratedLevels = calibrate(module, &boot, &calibration, 0xCA);
    let (levels, worst_case): (GBFVBootstrappingLevels, f64) = (boot.levels(preset), preset.worst_case_budget(&variant));
    let base2k: usize = preset.base2k();
    eprintln!(
        "calibrated {} {variant:?} in {:?}: {}, worst case {:.2} bits; pinned {}, worst case {worst_case:.1} bits",
        preset.name(),
        start.elapsed(),
        levels_in_limbs(&calibrated.levels, base2k),
        calibrated.worst_case_budget,
        levels_in_limbs(&levels, base2k),
    );
    assert_eq!(
        calibrated.levels,
        levels,
        "{} {variant:?}: the calibrated schedule is not the pinned one, re-pin the preset: {}",
        preset.name(),
        levels_in_limbs(&calibrated.levels, base2k)
    );
    assert!(
        (calibrated.worst_case_budget - worst_case).abs() <= WORST_CASE_PIN_BITS,
        "{} {variant:?}: a worst case of {:.2} bits against the pinned {worst_case:.1}, re-pin the preset",
        preset.name(),
        calibrated.worst_case_budget
    );
}

/// The calibration of ring bootstrapping on the parameter set of the `N = 2^14` tests
/// ([`test_gbfv_bootstrap_ring`]), against its pinned schedule and worst case
/// ([`test_gbfv_bootstrapping_calibration_n14_ring_with`]).
///
/// [`test_gbfv_bootstrap_ring`]: super::bootstrapping::test_gbfv_bootstrap_ring
pub fn test_gbfv_bootstrapping_calibration_n14_ring<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    test_gbfv_bootstrapping_calibration_n14_ring_with(module, &GBFVBootstrappingPreset::N14_BASE2K_17);
}

/// The calibration of field bootstrapping on the parameter set of the `N = 2^14` tests
/// ([`test_gbfv_bootstrap_field`]), against its pinned schedule and worst case
/// ([`test_gbfv_bootstrapping_calibration_n14_field_with`]).
///
/// [`test_gbfv_bootstrap_field`]: super::bootstrapping::test_gbfv_bootstrap_field
pub fn test_gbfv_bootstrapping_calibration_n14_field<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    test_gbfv_bootstrapping_calibration_n14_field_with(module, &GBFVBootstrappingPreset::N14_BASE2K_17);
}

/// The calibration of ring bootstrapping on the parameter set `params`, from a fixed source with
/// the library's defaults, two bootstrappings: the pinned schedule of the set exactly, and its
/// pinned worst case within a tenth of a bit. The 47-bit digits of
/// [`GBFVBootstrappingPreset::N14_BASE2K_47`] take a backend serving them at degree `2^14`.
pub fn test_gbfv_bootstrapping_calibration_n14_ring_with<BE>(module: &Module<BE>, params: &GBFVBootstrappingPreset)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(module, params, GBFVBootstrappingVariant::Ring { stc_first: false });
}

/// [`test_gbfv_bootstrapping_calibration_n14_ring_with`] for field bootstrapping.
pub fn test_gbfv_bootstrapping_calibration_n14_field_with<BE>(module: &Module<BE>, params: &GBFVBootstrappingPreset)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(module, params, Host::field_variant(LutSymmetry::None, &FIELD_LUT));
}

/// The calibration of lifted field bootstrapping on the parameter set of the `N = 2^14` tests
/// ([`test_gbfv_bootstrap_field_lifted_n14`]), against its pinned schedule and worst case
/// ([`test_gbfv_bootstrapping_calibration_n14_field_lifted_with`]).
///
/// [`test_gbfv_bootstrap_field_lifted_n14`]: super::bootstrapping::test_gbfv_bootstrap_field_lifted_n14
pub fn test_gbfv_bootstrapping_calibration_n14_field_lifted<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    test_gbfv_bootstrapping_calibration_n14_field_lifted_with(module, &GBFVBootstrappingPreset::N14_BASE2K_17);
}

/// [`test_gbfv_bootstrapping_calibration_n14_ring_with`] for lifted field bootstrapping.
pub fn test_gbfv_bootstrapping_calibration_n14_field_lifted_with<BE>(module: &Module<BE>, params: &GBFVBootstrappingPreset)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(module, params, Host::lifted_field_variant(LutSymmetry::None, &FIELD_LUT));
}

/// The calibration of ring bootstrapping at the insecure test parameters (`N = 512`,
/// `t = X^32 - 2`) with 4 slots in the subring of degree 64, against the pinned schedule and worst
/// case of the small-parameter tests, as [`test_gbfv_bootstrapping_calibration_n14_ring_with`].
pub fn test_gbfv_bootstrapping_calibration_four_slots_ring<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(
        module,
        &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
        GBFVBootstrappingVariant::Ring { stc_first: false },
    );
}

/// [`test_gbfv_bootstrapping_calibration_four_slots_ring`] for field bootstrapping.
pub fn test_gbfv_bootstrapping_calibration_four_slots_field<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(
        module,
        &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
        Host::field_variant(LutSymmetry::None, &FIELD_LUT),
    );
}

/// [`test_gbfv_bootstrapping_calibration_four_slots_ring`] for lifted field bootstrapping.
pub fn test_gbfv_bootstrapping_calibration_four_slots_field_lifted<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(
        module,
        &GBFVBootstrappingPreset::INSECURE_N9_FOUR_SLOTS,
        Host::lifted_field_variant(LutSymmetry::None, &FIELD_LUT),
    );
}

/// [`test_gbfv_bootstrapping_calibration_four_slots_ring`] with one slot, in the subring of
/// degree 16: no stage.
pub fn test_gbfv_bootstrapping_calibration_one_slot_ring<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(
        module,
        &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT,
        GBFVBootstrappingVariant::Ring { stc_first: false },
    );
}

/// [`test_gbfv_bootstrapping_calibration_one_slot_ring`] for field bootstrapping.
pub fn test_gbfv_bootstrapping_calibration_one_slot_field<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(
        module,
        &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT,
        Host::field_variant(LutSymmetry::None, &FIELD_LUT),
    );
}

/// [`test_gbfv_bootstrapping_calibration_one_slot_ring`] for lifted field bootstrapping.
pub fn test_gbfv_bootstrapping_calibration_one_slot_field_lifted<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    calibration_against_pin(
        module,
        &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT,
        Host::lifted_field_variant(LutSymmetry::None, &FIELD_LUT),
    );
}
