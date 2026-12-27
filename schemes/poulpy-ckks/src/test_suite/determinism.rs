//! Frozen fixtures for CKKS encoding and setup.
//!
//! Every backend must produce the same bytes for the same inputs, on every
//! platform. These tests hash the float coefficients of the slot transforms,
//! the quantized plaintexts, the decoded slots and the setup constants, and
//! compare the hashes with `determinism.txt`, whose keys do not depend on the
//! backend. A backend that encodes differently from the others, or a platform
//! whose math differs, fails here.
//!
//! Running the tests with `POULPY_UPDATE_FIXTURES=1` records the hashes they
//! compute in place of checking them. Regenerate only after an intended change
//! to the encoding or the setup math, on one backend, then run every backend
//! without the variable to check that they agree, and review the diff.

use crate::Scale;
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::{Read, Seek, Write},
};

use poulpy_core::layouts::{Base2K, LWEInfos, TorusPrecision};
use poulpy_hal::{
    api::ModuleNew,
    layouts::{Backend, ConjugateInvariant, Module, Ring, Standard, ZnxView},
};

use crate::{
    CKKSModuleInfos, CoeffsMeta, GLWEPlaintextMeta, SetCKKSInfos, SlotLayout, SlotsKind,
    api::{CKKSEncodingHostOps, CKKSEncodingOps},
    approximation::{Parity, minimax, sign_composite_coeffs},
    layouts::{
        CKKSEncodingBuffer, CKKSPlaintextAlloc, CKKSPlaintextOwned, DFTOutputFormat, DFTPlan, DFTType,
        eval_mod::{EvalMod, EvalModPlan, EvalModPoly, EvalModType, ckks_eval_mod_compile},
        slot_coeff_count,
    },
    polynomial::SplitStrategy,
    reference::ckks_dft_matrices_gen,
    shaping::ShapingUnit,
    test_suite::{eval_mod::compact_cosine_plan, helpers::TestScalar, parity::helpers::with_scratch, presets::paper_eval_mod},
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/test_suite/determinism.txt");

fn hash(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Checks the hash of `bytes` against the fixture `key`, or records it when
/// `POULPY_UPDATE_FIXTURES` is set.
pub fn check_fixture(key: &str, bytes: impl IntoIterator<Item = u8>) {
    let got = hash(bytes);
    if std::env::var_os("POULPY_UPDATE_FIXTURES").is_some() {
        record_fixture(key, got);
        return;
    }
    let expected = include_str!("determinism.txt").lines().find_map(|line| {
        let (name, value) = line.split_once(' ')?;
        (name == key).then(|| u64::from_str_radix(value, 16).expect("fixture hashes are hexadecimal"))
    });
    match expected {
        Some(expected) => assert_eq!(
            format!("{got:016x}"),
            format!("{expected:016x}"),
            "fixture {key} differs, the encoding or the setup math is not reproduced"
        ),
        None => panic!("missing fixture {key} ({got:016x}), record it with POULPY_UPDATE_FIXTURES=1"),
    }
}

/// Inserts or replaces one fixture, holding a file lock so that concurrent
/// tests and backends merge their entries.
fn record_fixture(key: &str, value: u64) {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(FIXTURES)
        .expect("fixture file is writable");
    file.lock().expect("fixture file lock");
    let mut text = String::new();
    file.read_to_string(&mut text).expect("fixture file is UTF-8");
    let mut entries: BTreeMap<String, String> = text
        .lines()
        .filter_map(|line| line.split_once(' ').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    entries.insert(key.to_string(), format!("{value:016x}"));
    let text: String = entries.iter().map(|(k, v)| format!("{k} {v}\n")).collect();
    file.set_len(0).expect("fixture file truncation");
    file.rewind().expect("fixture file rewind");
    file.write_all(text.as_bytes()).expect("fixture file write");
    file.unlock().expect("fixture file unlock");
}

fn scalar_bytes<F: TestScalar>(values: &[F]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| {
            let mut bytes = bytemuck::bytes_of(value).to_vec();
            if cfg!(target_endian = "big") {
                bytes.reverse();
            }
            bytes
        })
        .collect()
}

fn check_scalars<F: TestScalar>(key: &str, values: &[F]) {
    check_fixture(key, scalar_bytes(values));
}

fn check_plaintext<BE: Backend<ZnxWord = i64>, Rg: Ring>(key: &str, pt: &CKKSPlaintextOwned<BE, Rg>) {
    let host = pt.to_host_owned::<BE>();
    let mut bytes = Vec::new();
    for limb in 0..host.size() {
        for value in host.data().at(0, limb) {
            bytes.extend(value.to_le_bytes());
        }
    }
    check_fixture(key, bytes);
}

/// Dyadic test values with 20 significant bits, exact in every precision.
fn dyadic<F: TestScalar>(len: usize, seed: u64) -> Vec<F> {
    (0..len)
        .map(|i| {
            let bits = (i as u64 ^ seed).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23) >> 44;
            F::from_i64(bits as i64 - (1 << 19)).unwrap() / F::from_i64(1 << 19).unwrap()
        })
        .collect()
}

fn precision<F>() -> usize {
    8 * size_of::<F>()
}

/// Encoding fixtures of `module`, keyed by ring and precision only: the slot
/// transforms, then encoding, decoding and dequantization at three scales,
/// for each slot count, on a plaintext at the degree of its slots from the
/// backend's minimum degree.
pub fn encoding_fixtures<BE, F, Rg: Ring>(module: &Module<BE>)
where
    BE: Backend<ZnxWord = i64>,
    F: TestScalar,
    Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F, Rg>,
{
    let ring = if Rg::CYCLOTOMIC_ORDER_FACTOR == Standard::CYCLOTOMIC_ORDER_FACTOR {
        "standard"
    } else {
        "ci"
    };
    let bits = precision::<F>();
    let max_slots = module.ckks_max_slots::<Rg>();
    let mut log_slots_set = vec![0, 1, 3, 6];
    log_slots_set.push(max_slots.ilog2() as usize);
    for log_slots in log_slots_set {
        let slots = 1usize << log_slots;
        let key = format!("encoding-{ring}-f{bits}-n{}-slots{slots}", module.n());
        let re = dyadic::<F>(slots, 1);
        let im = dyadic::<F>(slots, 2);
        // The invariant ring leaves workspace past its coefficients.
        let coeffs = slot_coeff_count::<Rg>(2 * slots);

        let mut values = CKKSEncodingBuffer::<BE::OwnedBuf, F>::from_host::<BE>(&[re.as_slice(), im.as_slice()].concat());
        module.ckks_encoding_buffer_slots_to_coeffs_assign(&mut values).unwrap();
        check_scalars(&format!("{key}-coeffs"), &values.to_host::<BE>()[..coeffs]);
        module.ckks_encoding_buffer_coeffs_to_slots_assign(&mut values).unwrap();
        check_scalars(&format!("{key}-slots"), &values.to_host::<BE>());

        if coeffs < BE::MIN_DEGREE {
            continue;
        }
        for log_delta in [20, 40, 100] {
            let mut pt = module.ckks_plaintext_alloc_from_slots(slots, Base2K(19), TorusPrecision(log_delta as u32 + 20));
            pt.set_meta(GLWEPlaintextMeta {
                scale: Scale::Log(log_delta),
                slots: SlotsKind::Complex,
                log_sparsity: 0,
                slot_layout: SlotLayout::Full,
            });
            let reim_bytes = module.ckks_encoding_host_tmp_bytes(slots);
            with_scratch::<BE, _>(reim_bytes, |s| module.ckks_encode_slots_host_into(&mut pt, &re, &im, s)).unwrap();
            check_plaintext::<BE, Rg>(&format!("{key}-delta{log_delta}-plaintext"), &pt);

            let mut got_re = vec![F::zero(); slots];
            let mut got_im = vec![F::zero(); slots];
            with_scratch::<BE, _>(reim_bytes, |s| {
                module.ckks_decode_slots_host_into(&pt, &mut got_re, &mut got_im, s)
            })
            .unwrap();
            check_scalars(&format!("{key}-delta{log_delta}-decoded"), &[got_re, got_im].concat());

            let mut coefficients = vec![F::zero(); coeffs];
            with_scratch::<BE, _>(reim_bytes, |s| module.ckks_decode_coeffs_host_into(&pt, &mut coefficients, s)).unwrap();
            check_scalars(&format!("{key}-delta{log_delta}-dequantized"), &coefficients);
        }
    }
}

/// Setup fixtures at precision `F`: the platform-independent math, the DFT
/// matrices, the sign and minimax approximations, and the EvalMod polynomials
/// with their encoded plaintexts, on the full layout and on a replicated one, unpacked and packed.
pub fn setup_fixtures<BE, F, Rg: Ring>(module: &Module<BE>)
where
    BE: Backend<ZnxWord = i64>,
    F: TestScalar,
    Module<BE>: CKKSEncodingOps<BE, F, Rg>,
{
    let bits = precision::<F>();

    let mut math = Vec::new();
    for i in 1..=31 {
        let x = F::from_i32(i).unwrap() / F::from_i32(17).unwrap();
        let (cos, sin) = F::ckks_root_of_unity(i as u64, 11);
        math.extend([
            x.ckks_sin(),
            x.ckks_cos(),
            x.ckks_sqrt(),
            x.ckks_exp2(),
            x.ckks_log2(),
            x.ckks_powf(F::one() / F::from_i32(7).unwrap()),
            x.ckks_powi(-5),
            cos,
            sin,
        ]);
    }
    check_scalars(&format!("setup-f{bits}-math"), &math);

    for kind in [DFTType::Encode, DFTType::Decode] {
        let plan = DFTPlan::new(
            kind,
            vec![(3, 4), (3, 4)],
            DFTOutputFormat::SplitRealAndImag,
            CoeffsMeta::from_delta_budget(100, 10),
        )
        .unwrap()
        .with_scaling(0.37)
        .unwrap();
        check_scalars(&format!("setup-f{bits}-dft-{kind:?}"), &dft_factor_scalars::<F>(&plan));
    }
    // The maps of a replicated layout of 16 values of period 4, dense and in two DFT and two placement factors.
    let layout = ShapingUnit::U8_40.layout(4).unwrap();
    for (maps, schedule, placement_factors) in [("dense", vec![(4, 1)], 0), ("factored", vec![(2, 1), (2, 1)], 2)] {
        for kind in [DFTType::Encode, DFTType::Decode] {
            let meta = CoeffsMeta::from_delta_budget(100, 10);
            let plan = DFTPlan::new(kind, schedule.clone(), DFTOutputFormat::SplitRealAndImag, meta)
                .unwrap()
                .with_slot_layout(SlotLayout::Replicated(layout))
                .with_placement_factors(placement_factors);
            let scalars = dft_factor_scalars::<F>(&plan);
            check_scalars(&format!("setup-f{bits}-dft-replicated-{maps}-{kind:?}"), &scalars);
        }
    }

    let sign = sign_composite_coeffs(F::from_f64(0.1).unwrap(), 15.0, &[15], 8).unwrap();
    check_scalars(&format!("setup-f{bits}-sign"), &sign.concat());
    let fit = minimax(
        |x: F| (x * F::from_i32(3).unwrap()).ckks_sin(),
        -F::one(),
        F::one(),
        21,
        Parity::Odd,
    )
    .unwrap();
    check_scalars(&format!("setup-f{bits}-minimax"), &fit.poly.coeffs);

    let compile_bytes = module.ckks_encoding_host_tmp_bytes(module.ckks_max_slots::<Rg>());
    for kind in [
        EvalModType::SinCheby,
        EvalModType::CosCheby,
        EvalModType::CosHK,
        EvalModType::CosHKEven,
        EvalModType::CompactCos,
        EvalModType::ExpCmplx,
    ] {
        let fitted = EvalModPlan {
            eval_mod_type: kind,
            log_msg_ratio: 6,
            f_mod_degree: 30,
            f_mod_interval: 4,
            f_mod_log_interval_reduction: if kind == EvalModType::SinCheby { 0 } else { 2 },
            f_mod_inv_degree: None,
            scaling: Some(0.37),
            split_strategy: SplitStrategy::MinDepth,
            coeffs_meta: CoeffsMeta::from_delta_budget(100, 10),
            f_mod_log_delta: 110,
            packed: false,
        };
        let plan = match kind {
            EvalModType::CompactCos => compact_cosine_plan(fitted.f_mod_log_delta),
            _ => fitted,
        };
        let compiled = with_scratch::<BE, _>(compile_bytes, |s| {
            ckks_eval_mod_compile::<BE, F, Rg>(Base2K(20), plan, module, s)
        })
        .unwrap();
        let scalars = match &compiled.f_mod_poly {
            EvalModPoly::Real(p) => p.coeffs.clone(),
            EvalModPoly::Complex(p) => p.re.iter().chain(&p.im).copied().collect(),
        };
        check_scalars(&format!("setup-f{bits}-evalmod-{kind:?}-polynomial"), &scalars);
        check_fixture(
            &format!("setup-f{bits}-evalmod-{kind:?}-plaintexts"),
            constant_bytes::<BE, _, Rg>(&compiled),
        );
    }
    // The masked constants of the replicated presets' EvalMod on that layout, unpacked and packed as the presets fit it.
    let plan = paper_eval_mod(&layout, module.n().ilog2() as usize).with_slot_layout(SlotLayout::Replicated(layout));
    for (case, packed) in [("replicated", false), ("replicated-packed", true)] {
        let compiled = with_scratch::<BE, _>(compile_bytes, |s| {
            ckks_eval_mod_compile::<BE, F, Rg>(Base2K(20), plan.with_packed(packed), module, s)
        })
        .unwrap();
        check_fixture(
            &format!("setup-f{bits}-evalmod-{case}-plaintexts"),
            constant_bytes::<BE, _, Rg>(&compiled),
        );
    }
}

/// The diagonals of every factor of `plan` at degree `2^7`, real then imaginary part, in Galois element order.
fn dft_factor_scalars<F: TestScalar>(plan: &DFTPlan) -> Vec<F> {
    let mut scalars = Vec::new();
    for factor in ckks_dft_matrices_gen::<F>(plan, 7) {
        for galois in factor.galois() {
            for part in [&factor.re, &factor.im] {
                if let Some(values) = part.get(galois) {
                    scalars.extend_from_slice(values);
                }
            }
        }
    }
    scalars
}

/// The limbs of the constants of `compiled`, limb by limb across the plaintexts of each term, every coefficient of each.
fn constant_bytes<BE: Backend<ZnxWord = i64>, F, Rg: Ring>(compiled: &EvalMod<F, CKKSPlaintextOwned<BE, Rg>>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for constants in compiled.constants() {
        let hosts: Vec<_> = constants.iter().map(|pt| pt.to_host_owned::<BE>()).collect();
        for limb in 0..hosts[0].size() {
            for host in &hosts {
                host.data().at(0, limb).iter().for_each(|c| bytes.extend(c.to_le_bytes()));
            }
        }
    }
    bytes
}

/// Suite entry point on the standard ring: encoding fixtures at degree
/// 4096 and setup fixtures, registered by
/// [`ckks_determinism_test_suite!`](crate::ckks_determinism_test_suite).
pub fn test_encoding_determinism<BE, F>()
where
    BE: Backend<ZnxWord = i64>,
    F: TestScalar,
    Module<BE>: ModuleNew<BE> + CKKSEncodingOps<BE, F, Standard>,
{
    let module = Module::<BE>::new(4096);
    encoding_fixtures::<BE, F, Standard>(&module);
    setup_fixtures::<BE, F, Standard>(&module);
}

/// Suite entry point on the conjugate-invariant ring: encoding fixtures at
/// degree 2048, registered by
/// [`conjugate_invariant_determinism_test_suite!`](crate::conjugate_invariant_determinism_test_suite).
pub fn test_conjugate_invariant_encoding_determinism<BE, F>()
where
    BE: Backend<ZnxWord = i64>,
    F: TestScalar,
    Module<BE>: ModuleNew<BE> + CKKSEncodingOps<BE, F, ConjugateInvariant>,
{
    encoding_fixtures::<BE, F, ConjugateInvariant>(&Module::<BE>::new(2048));
}

/// Registers the standard-ring determinism fixtures of one backend type, in
/// `f64` and in [`Quad`](crate::Quad): `encoding_determinism_f64` and
/// `encoding_determinism_quad` run
/// [`test_encoding_determinism`](crate::test_suite::determinism::test_encoding_determinism).
///
/// A backend type with an `f32` encoding transform adds `, f32` after `backend = <type>`, which also
/// registers `encoding_determinism_f32`.
///
/// Every backend type implementing CKKS registers it. A backend type with the
/// conjugate-invariant ring also registers
/// [`conjugate_invariant_determinism_test_suite!`](crate::conjugate_invariant_determinism_test_suite).
#[macro_export]
macro_rules! ckks_determinism_test_suite {
    (mod $modname:ident, backend = $backend:ty $(,)?) => {
        mod $modname {
            #[test]
            fn encoding_determinism_f64() {
                $crate::test_suite::determinism::test_encoding_determinism::<$backend, f64>();
            }

            #[test]
            fn encoding_determinism_quad() {
                $crate::test_suite::determinism::test_encoding_determinism::<$backend, $crate::Quad>();
            }
        }
    };
    (mod $modname:ident, backend = $backend:ty, f32 $(,)?) => {
        mod $modname {
            #[test]
            fn encoding_determinism_f64() {
                $crate::test_suite::determinism::test_encoding_determinism::<$backend, f64>();
            }

            #[test]
            fn encoding_determinism_f32() {
                $crate::test_suite::determinism::test_encoding_determinism::<$backend, f32>();
            }

            #[test]
            fn encoding_determinism_quad() {
                $crate::test_suite::determinism::test_encoding_determinism::<$backend, $crate::Quad>();
            }
        }
    };
}

/// Registers the conjugate-invariant determinism fixtures of one backend type,
/// in `f64` and in [`Quad`](crate::Quad): `encoding_determinism_f64` and
/// `encoding_determinism_quad` run
/// [`test_conjugate_invariant_encoding_determinism`](crate::test_suite::determinism::test_conjugate_invariant_encoding_determinism).
#[macro_export]
macro_rules! conjugate_invariant_determinism_test_suite {
    (mod $modname:ident, backend = $backend:ty $(,)?) => {
        mod $modname {
            #[test]
            fn encoding_determinism_f64() {
                $crate::test_suite::determinism::test_conjugate_invariant_encoding_determinism::<$backend, f64>();
            }

            #[test]
            fn encoding_determinism_quad() {
                $crate::test_suite::determinism::test_conjugate_invariant_encoding_determinism::<$backend, $crate::Quad>();
            }
        }
    };
}
