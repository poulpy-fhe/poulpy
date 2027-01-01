//! CKKS and GBFV bootstrap measurements and the timing modes shared by the release suites.

#[cfg(any(feature = "cuda", feature = "hip", feature = "metal", feature = "vulkan"))]
use poulpy_gpu_portable::{GpuRuntime, Replay};
use std::{cell::RefCell, time::Instant};

use anyhow::{Context, Result};
use poulpy_bench::schemes::{
    gbfv_bootstrapping::{BootstrapPoint, GBFV_BOOTSTRAP_FAILURE_BITS, GBFVBenchBackend, GBFVBenchModule, GBFVRunBuilder},
    params::GbfvBootstrappingBenchParams,
    suites::GBFVBootstrappingPreset,
};
use poulpy_ckks::{
    CKKSCtBounds, ReplicatedLayout, SetCKKSInfos,
    api::{CKKSDFTMatrixPreparedFactory, CKKSDFTOps, CKKSEncodingOps},
    layouts::{CKKSCiphertextOwned, CKKSPlaintextOwned, EvalModRing},
    presets::bootstrapping::{BootstrappingPreset, all, n14_d20_k109_p22_s2c, n15_d20_k389_p21_s2c},
    shaping::ShapingUnit,
    test_suite::{
        helpers::{PrecisionStats, TestContextBackend, TestContextModule, TestContextSharedModule},
        presets::{BOOTSTRAP_FAILURE_BITS, BootstrappingPresetRun, PresetRunModule, preset_for_backend, preset_label},
    },
};
use poulpy_core::{
    GLWECIKeyEncryptSk,
    api::{GLWECIKeyPreparedFactory, GLWETensorKeyPreparedFactory},
    layouts::{
        GGLWEInfos, GLWEDiagonalProd, GLWETensorKeyPrepared, GLWEToBackendMut, GLWEToBackendRef, LWEInfos,
        prepared::GLWETensorKeyPreparedToBackendRef,
    },
    security::{RlweParams, ValidateSecurity},
};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, ConjugateInvariant, DftWord, HostDataMut, HostDataRef, HostStaged, MaxBase2k, Module, ScratchOwned},
};
use serde_json::{Value, json};

/// What `run` was asked to measure.
pub struct RunArgs {
    pub preset: String,
    pub gbfv: bool,
    pub pow2: bool,
    pub replay: bool,
    pub warmup: usize,
    pub iters: usize,
    #[cfg_attr(
        not(any(feature = "cuda", feature = "hip", feature = "metal", feature = "vulkan")),
        allow(dead_code, reason = "read by the GPU entries")
    )]
    pub device: Option<usize>,
}

/// What `run` was asked to measure for a libm or blas case.
pub struct CaseArgs {
    pub case: String,
    pub warmup: usize,
    pub iters: usize,
    #[cfg_attr(
        not(any(feature = "cuda", feature = "hip", feature = "metal", feature = "vulkan")),
        allow(dead_code, reason = "read by the GPU entries")
    )]
    pub device: Option<usize>,
}

/// Wall-clock nanoseconds of every warm-up and every timed call.
pub struct Timings {
    pub warmup_ns: Vec<u64>,
    pub samples_ns: Vec<u64>,
    /// Facts a timing mode reports beside its times, such as the replay graph.
    pub extra: Option<Value>,
}

/// Times the bootstraps of a run. `queue` issues one bootstrap and `sync`
/// returns once the backend has completed it: a timed iteration covers both.
/// `None` when the mode is not available on the backend.
pub type Measure = fn(&RunArgs, &mut dyn FnMut(), &dyn Fn(), &mut dyn FnMut() -> Result<()>) -> Result<Option<Timings>>;

fn timed(queue: &mut dyn FnMut(), sync: &dyn Fn()) -> u64 {
    let start = Instant::now();
    queue();
    sync();
    start.elapsed().as_nanos() as u64
}

pub fn direct_samples(queue: &mut dyn FnMut(), sync: &dyn Fn(), warmup: usize, iters: usize) -> Timings {
    Timings {
        warmup_ns: (0..warmup).map(|_| timed(queue, sync)).collect(),
        samples_ns: (0..iters).map(|_| timed(queue, sync)).collect(),
        extra: None,
    }
}

pub fn direct(
    args: &RunArgs,
    queue: &mut dyn FnMut(),
    sync: &dyn Fn(),
    verify: &mut dyn FnMut() -> Result<()>,
) -> Result<Option<Timings>> {
    sync();
    verify()?;
    Ok(Some(direct_samples(queue, sync, args.warmup, args.iters)))
}

/// The bootstrap is recorded once as a graph and every iteration replays the
/// graph, as an application that repeats a bootstrap on the same buffers runs
/// it. `None` when the runtime records no graph: the direct measurement of the
/// backend then stands. Fails if the graph is dropped during the iterations,
/// since `Replay` then calls the bootstrap directly.
#[cfg(any(feature = "cuda", feature = "hip", feature = "metal", feature = "vulkan"))]
pub fn replay<RT: GpuRuntime>(
    args: &RunArgs,
    queue: &mut dyn FnMut(),
    sync: &dyn Fn(),
    verify: &mut dyn FnMut() -> Result<()>,
) -> Result<Option<Timings>> {
    sync();
    verify()?;
    let mut graph = Replay::<RT>::record(queue);
    sync();
    if !graph.is_graph() {
        return Ok(None);
    }
    let mut times = replay_samples(args, &mut graph, Replay::replay, Replay::is_graph, sync, verify)?;
    times.extra = Some(json!({
        "launches": graph.launches(),
        "retained_bytes": graph.retained_bytes(),
    }));
    Ok(Some(times))
}

#[cfg(any(test, feature = "cuda", feature = "hip", feature = "metal", feature = "vulkan"))]
fn replay_samples<G>(
    args: &RunArgs,
    graph: &mut G,
    replay: fn(&mut G),
    is_graph: fn(&G) -> bool,
    sync: &dyn Fn(),
    verify: &mut dyn FnMut() -> Result<()>,
) -> Result<Timings> {
    replay(graph);
    sync();
    anyhow::ensure!(is_graph(graph), "the graph was dropped during verification");
    verify()?;
    let mut times = (0..args.warmup + args.iters)
        .map(|i| {
            let ns = timed(&mut || replay(graph), sync);
            anyhow::ensure!(is_graph(graph), "the graph was dropped at replay {i}");
            Ok(ns)
        })
        .collect::<Result<Vec<_>>>()?;
    let samples_ns = times.split_off(args.warmup);
    Ok(Timings {
        warmup_ns: times,
        samples_ns,
        extra: None,
    })
}

type ShapedBuilder = fn(ReplicatedLayout) -> Result<BootstrappingPreset>;

pub(super) fn shaped_cases() -> impl Iterator<Item = (String, &'static str, u8, ShapedBuilder)> {
    const PRESETS: [(&str, ShapedBuilder); 2] = [
        ("n14_d20_k109_p22_s2c", n14_d20_k109_p22_s2c),
        ("n15_d20_k389_p21_s2c", n15_d20_k389_p21_s2c),
    ];
    PRESETS
        .into_iter()
        .flat_map(|(name, build)| [4, 6, 8].map(move |log_k| (format!("{name}_b{}", 1usize << log_k), name, log_k, build)))
}

pub(super) fn gbfv_cases() -> [(String, GbfvBootstrappingBenchParams); 2] {
    let set = GBFVBootstrappingPreset::N14_BASE2K_47;
    ["ring", "field"].map(|variant| {
        let params = GbfvBootstrappingBenchParams {
            set,
            ring: variant == "ring",
            scheduled: true,
            step: None,
        };
        (format!("{}_{variant}_scheduled", set.name()), params)
    })
}

/// Selects the backend radix for the requested preset and batch.
fn preset_for<BE: MaxBase2k>(name: &str, pow2: bool) -> Result<(BootstrappingPreset, Value)> {
    anyhow::ensure!(
        BE::DftWord::crt_modulus().is_some(),
        "release bootstrapping requires an exact CRT bound"
    );
    if let Some((_, _, log_k, build)) = shaped_cases().find(|(case, preset, k, _)| case == name || (*preset == name && *k == 6)) {
        anyhow::ensure!(!pow2, "--pow2 only applies to full CKKS presets");
        let unit = ShapingUnit::U32_45;
        let preset = build(unit.layout(log_k)?)?;
        let shaping = json!({
            "unit": "U32_45",
            "values": 1usize << log_k,
            "period": 1usize << unit.log_r,
            "maps": "dense",
        });
        let nominal = preset.base2k();
        let preset = preset_for_backend::<BE>(&preset)?;
        let info = preset_json(&preset, nominal, false, Some(shaping));
        return Ok((preset, info));
    }
    let preset = all()?
        .into_iter()
        .find(|preset| preset.name() == Some(name))
        .with_context(|| format!("no bootstrapping preset named {name}"))?;
    let preset = if pow2 { preset.with_power_of_two_keys()? } else { preset };
    let nominal_base2k = preset.base2k();
    let preset = preset_for_backend::<BE>(&preset)?;
    let info = preset_json(&preset, nominal_base2k, pow2, None);
    Ok((preset, info))
}

fn precision_json(stats: &PrecisionStats) -> Value {
    json!({
        "avg_bits": stats.avg_log2_prec,
        "min_bits": stats.min_log2_prec,
        "max_bits": stats.max_log2_prec,
        "max_abs_err": stats.worst_err,
        "worst_idx": stats.worst_idx,
    })
}

fn preset_json(preset: &BootstrappingPreset, nominal_base2k: usize, pow2: bool, shaping: Option<Value>) -> Value {
    let plan = preset.plan();
    json!({
        "name": preset.name(),
        "label": preset_label(preset),
        "pow2_keys": pow2,
        "pipeline": format!("{:?}", plan.pipeline()),
        "eval_mod_ring": match plan.eval_mod_ring() {
            EvalModRing::Standard => "Standard",
            _ => "ConjugateInvariant",
        },
        "log_n": preset.log_n(),
        "n": preset.n(),
        "base2k": preset.base2k(),
        "nominal_base2k": nominal_base2k,
        "failure_bits": BOOTSTRAP_FAILURE_BITS,
        "shaping": shaping,
        "log_delta": preset.log_delta(),
        "input_k": preset.input_k(),
        "output_k": preset.output_k(),
        "bootstrap_k": preset.bootstrap_k(),
        "log_modulus": preset.log_modulus(),
        "advertised_bits": preset.log2_precision(),
        "key_dsize": preset.key_dsize(),
        "key_k_digit": preset.key_k_digit(),
        "dense_to_sparse_dsize": preset.dense_to_sparse_dsize(),
        "dense_secret_hamming_weight": preset.dense_secret_hamming_weight(),
        "sparse_secret_hamming_weight": preset.sparse_secret_hamming_weight(),
        // The level the preset validates at under its own dense secret, `null` for one that does not.
        "security": preset.validate_security_128(preset.dense_secret()).is_ok().then(|| json!({
            "bits": 128,
            "table": format!("rlwe-params {}", RlweParams::VERSION),
            "max_dense_modulus": preset.max_dense_modulus(),
            "max_sparse_modulus": preset.max_sparse_modulus(),
        })),
    })
}

/// Sets the preset up with `BE` evaluating and `BC` as the client, times its
/// bootstraps with `measure`, and measures the precision of the last output.
/// Setup covers context compilation, key generation and preparation, encryption
/// and the bootstrap that checks the output width and precision. The timed region
/// is the bootstrap alone, synchronized.
pub fn run<BE, BC>(args: &RunArgs, measure: Measure) -> Result<Value>
where
    BE: Backend<ZnxWord = i64> + HostStaged + MaxBase2k + 'static,
    BC: TestContextBackend,
    Module<BE>: PresetRunModule<BE>
        + CKKSDFTOps<BE>
        + CKKSDFTMatrixPreparedFactory<BE>
        + GLWECIKeyPreparedFactory<BE>
        + CKKSEncodingOps<BE, f64, ConjugateInvariant>
        + GLWETensorKeyPreparedFactory<BE, ConjugateInvariant>,
    Module<BC>: TestContextModule<BC>
        + CKKSEncodingOps<BC, f64>
        + GLWECIKeyEncryptSk<BC>
        + TestContextSharedModule<BC, ConjugateInvariant>,
    for<'a> <BC as Backend>::BufRef<'a>: HostDataRef,
    for<'a> <BC as Backend>::BufMut<'a>: HostDataMut,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    CKKSCiphertextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BE>: GLWEToBackendRef<BE> + LWEInfos + CKKSCtBounds + GLWEDiagonalProd<BE>,
    CKKSCiphertextOwned<BC>: GLWEToBackendMut<BC> + GLWEToBackendRef<BC> + CKKSCtBounds + SetCKKSInfos,
    CKKSPlaintextOwned<BC>: GLWEToBackendRef<BC> + LWEInfos,
    GLWETensorKeyPrepared<BE::OwnedBuf, BE>: GLWETensorKeyPreparedToBackendRef<BE> + GGLWEInfos,
{
    let (preset, preset_info) = preset_for::<BE>(&args.preset, args.pow2)?;

    args.measure(
        measure,
        json!({"preset": preset_info}),
        || BootstrappingPresetRun::<BE, BC>::setup(preset),
        BootstrappingPresetRun::bootstrap_queued,
        BootstrappingPresetRun::synchronize,
        |run| {
            let (re, im) = run.precision();
            let advertised = run.preset().log2_precision().map(|bits| bits as f64);
            let meets = advertised.map(|bits| re.min_log2_prec >= bits && im.min_log2_prec >= bits);
            let precision = json!({
                "re": precision_json(&re),
                "im": precision_json(&im),
                "advertised_bits": advertised,
                "meets_advertised": meets,
            });
            (meets.unwrap_or(true), precision)
        },
    )
}

pub(super) fn gbfv<BE, B>(args: &RunArgs, measure: Measure) -> Result<Value>
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    anyhow::ensure!(
        BE::DftWord::crt_modulus().is_some(),
        "release bootstrapping requires an exact CRT bound"
    );
    let (_, params) = gbfv_cases()
        .into_iter()
        .find(|case| case.0 == args.preset)
        .with_context(|| format!("unknown GBFV case {}", args.preset))?;
    let set = params.set;
    let info = json!({
        "case": args.preset,
        "preset": set.name(),
        "variant": if params.ring { "ring" } else { "field" },
        "scheduled": params.scheduled,
        "log_n": set.log_n(),
        "base2k": set.base2k(),
        "failure_bits": GBFV_BOOTSTRAP_FAILURE_BITS,
        "k": usize::from(set.layout().k),
    });
    args.measure(
        measure,
        json!({"gbfv": info}),
        || {
            let mut point = BootstrapPoint::<BE>::new::<B>(&params);
            point.bootstrap_queued();
            point
        },
        BootstrapPoint::bootstrap_queued,
        BootstrapPoint::synchronize,
        |point| (true, json!({"noise_budget_bits": point.check(), "meets_target": true})),
    )
}

impl RunArgs {
    fn measure<T>(
        &self,
        measure: Measure,
        mut result: Value,
        setup: impl FnOnce() -> T,
        queue: fn(&mut T),
        sync: fn(&T),
        mut check: impl FnMut(&mut T) -> (bool, Value),
    ) -> Result<Value> {
        let start = Instant::now();
        let run = RefCell::new(setup());
        let timings = measure(
            self,
            &mut || queue(&mut run.borrow_mut()),
            &|| sync(&run.borrow()),
            &mut || {
                let (valid, precision) = check(&mut run.borrow_mut());
                anyhow::ensure!(valid, "bootstrap below advertised precision: {precision}");
                result["setup_ns"] = json!(start.elapsed().as_nanos() as u64);
                Ok(())
            },
        )?;
        if let Some(timings) = timings {
            result["warmup_ns"] = json!(timings.warmup_ns);
            result["samples_ns"] = json!(timings.samples_ns);
            result["replay"] = json!(timings.extra);
            result["precision"] = check(&mut run.into_inner()).1;
        } else {
            result["unavailable"] = json!("the runtime records no graph of the bootstrap");
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_cpu_portable::NTT4x30Portable;

    #[test]
    fn shaped_presets_use_the_backend_bound_for_their_layout() {
        for (case, name, log_k, _) in shaped_cases() {
            let (preset, info) = preset_for::<NTT4x30Portable>(&case, false).unwrap();
            assert_eq!(preset.name(), Some(name));
            assert!(preset.base2k() <= preset.max_backend_base2k::<NTT4x30Portable>(128));
            assert_eq!(info["failure_bits"], 128);
            assert_eq!(info["shaping"]["values"], 1usize << log_k);
            assert!(preset_label(&preset).contains(&format!("[dense,k={},", 1usize << log_k)));
            let err = preset_for::<NTT4x30Portable>(&case, true).err().unwrap();
            assert_eq!(err.to_string(), "--pow2 only applies to full CKKS presets");
        }
    }

    fn args() -> RunArgs {
        RunArgs {
            preset: String::new(),
            gbfv: false,
            pow2: false,
            replay: false,
            warmup: 1,
            iters: 2,
            device: None,
        }
    }

    #[test]
    fn refuses_a_dropped_graph_before_warmup() {
        let mut recorded = true;
        let err = replay_samples(
            &args(),
            &mut recorded,
            |active| *active = false,
            |active| *active,
            &|| {},
            &mut || panic!("verified a fallback call"),
        )
        .err()
        .unwrap();
        assert_eq!(err.to_string(), "the graph was dropped during verification");
    }

    #[test]
    fn refuses_an_invalid_replay_before_warmup() {
        let args = RunArgs { replay: true, ..args() };
        let mut checks = Vec::new();
        let err = args
            .measure(
                |args, mut queue, sync, verify| {
                    sync();
                    verify()?;
                    replay_samples(args, &mut queue, |run| run(), |_| true, sync, verify).map(Some)
                },
                json!({}),
                || 0,
                |n| {
                    assert_eq!(*n, 0, "started warmup after an invalid replay");
                    *n += 1;
                },
                |_| {},
                |n| {
                    checks.push(*n);
                    (*n == 0, json!(*n))
                },
            )
            .unwrap_err();
        assert_eq!(checks, [0, 1]);
        assert_eq!(err.to_string(), "bootstrap below advertised precision: 1");
    }

    #[test]
    fn verifies_before_timing_and_after_the_last_sample() {
        let args = args();
        let mut checks = Vec::new();
        let result = args
            .measure(
                direct,
                json!({}),
                || 0,
                |n| *n += 1,
                |_| {},
                |n| {
                    checks.push(*n);
                    (true, json!(*n))
                },
            )
            .unwrap();
        assert_eq!(checks, [0, 3]);
        assert_eq!(result["precision"], 3);
        assert_eq!(result["warmup_ns"].as_array().unwrap().len(), 1);
        assert_eq!(result["samples_ns"].as_array().unwrap().len(), 2);

        let err = args
            .measure(
                direct,
                json!({}),
                || (),
                |_| panic!("timed an invalid result"),
                |_| {},
                |_| (false, json!(0)),
            )
            .unwrap_err();
        assert_eq!(err.to_string(), "bootstrap below advertised precision: 0");
    }
}
