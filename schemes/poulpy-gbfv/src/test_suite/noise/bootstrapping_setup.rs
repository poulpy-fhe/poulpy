//! The bootstrapping setup: its stages, constants and polynomial against their definition, and its refusals.

use std::{collections::BTreeSet, sync::Arc};

use dashu_int::{IBig, UBig};
use poulpy_core::{
    layouts::{Degree, GLWELayout, Parity},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::{GBFVLinearTransformationHostOps, GBFVScaledTraceOps},
    bootstrapping::{
        constants::{beta, beta_square, field_multiplier, ring_post_multiplier},
        eval_map::{GBFVEvalMapRoots, defining_moduli, group_factors},
        polynomial::{LutSymmetry, lowest_digit_removal_polynomial, lut_polynomial},
    },
    encoding::GBFVSparseMatrix,
    layouts::{
        GBFVBootstrappingLevels, GBFVBootstrappingModuli, GBFVBootstrappingModulus, GBFVBootstrappingParams,
        GBFVBootstrappingSetup, GBFVBootstrappingSetupPrepared, GBFVBootstrappingVariant, GBFVInfos, GBFVLinearTransformation,
        GBFVPlaintextModulus,
    },
    oep::{GBFVEncodingImpl, GBFVGridImpl},
    test_suite::helpers::{
        Host, TestLayouts,
        bootstrapping::{GBFVBootstrappingTestModule, bootstrapping_setup, prepare_setup, setup_moduli},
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

/// The bootstrapping setup of the Magma modulus `X^32 - 2` in the subring of degree 64, four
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
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = setup_moduli(module);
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
            let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, params.clone()).unwrap();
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

            let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup(module, &setup, &layout).unwrap();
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
/// scaled trace onto the integers. It runs for the Magma modulus in the subring of degree 16 and
/// for `X^128 - 2`, `X - 2` in the subring of degree 4, below the backend's minimum degree.
pub fn test_gbfv_bootstrapping_setup_one_slot<BE>(module: &Module<BE>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let mut below_floor: Vec<i64> = vec![0; module.n()];
    below_floor[0] = -2;
    below_floor[module.n() / 4] = 1;
    let below_floor: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&below_floor).unwrap();
    assert!(below_floor.n() < BE::MIN_DEGREE);
    // `X - 2` of degree 4 has the characteristic 17, whose roots of unity serve degrees up to 8.
    for moduli in [
        setup_moduli(module),
        Arc::new(GBFVBootstrappingModuli::new(module, &below_floor, 2, 3).unwrap()),
    ] {
        setup_one_slot(module, &moduli);
    }
}

/// The checks of [`test_gbfv_bootstrapping_setup_one_slot`] for the moduli `moduli`.
fn setup_one_slot<BE>(module: &Module<BE>, moduli: &Arc<GBFVBootstrappingModuli<BE>>)
where
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl,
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
        let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, moduli, params).unwrap();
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
        let prepared: GBFVBootstrappingSetupPrepared<BE> = prepare_setup(module, &setup, &layout).unwrap();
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
    BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVGridImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    const OP: &str = "gbfv bootstrapping setup";
    let moduli: Arc<GBFVBootstrappingModuli<BE>> = setup_moduli(module);
    let params = GBFVBootstrappingParams {
        dim: 64,
        stc_decomposition: vec![2, 2],
        cts_decomposition: vec![2, 2],
        noise_bound: 2,
        sparse_hamming_weight: 32,
        variant: GBFVBootstrappingVariant::Ring { stc_first: true },
    };
    let error = |params: GBFVBootstrappingParams| {
        let Err(err) = bootstrapping_setup(module, &moduli, params) else {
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
    let setup: GBFVBootstrappingSetup<BE> = bootstrapping_setup(module, &moduli, params).unwrap();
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
