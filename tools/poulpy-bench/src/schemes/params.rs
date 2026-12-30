use std::fmt::Display;

use poulpy_ckks::SlotsKind;
use poulpy_gbfv::test_suite::GBFVBootstrappingStep;
use serde::{Deserialize, Serialize};

use crate::schemes::suites::GBFVBootstrappingPreset;

pub(super) struct ShipBenchParams {
    pub n: usize,
    pub base2k: usize,
    pub theta: usize,
}

impl Display for ShipBenchParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "(n={},base2k={},theta={})", self.n, self.base2k, self.theta)
    }
}

/// One point of the CKKS benchmark sweep.
///
/// The number of limbs (`k = limbs * base2k`) and the gadget split (`dsize`,
/// `dnum`) are scaled down with `n`, so the benchmark shape stays representative
/// across sizes (smaller rings support smaller moduli / fewer limbs). The key
/// shapes (`dnum`, `k_aux`) are split off `k + dsize * base2k` by
/// [`crate::core::params::key_dnum_k_aux`].
#[derive(Clone, Copy)]
pub struct CkksBenchParams {
    pub n: usize,
    pub base2k: usize,
    pub k: usize,
    pub log_delta: usize,
    pub dsize: usize,
    pub slots: SlotsKind,
}

impl Display for CkksBenchParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "(n={},base2k={},k={},log_delta={},dsize={})",
            self.n, self.base2k, self.k, self.log_delta, self.dsize
        )
    }
}

/// Parameters shared by the `poulpy-bin-fhe` blind-rotation and
/// circuit-bootstrapping benchmarks — enough to build the `Module`, the GLWE
/// layout, and the LWE layout. Everything specific to one benchmark (its
/// per-key gadget-decomposition shape, message encoding, ...) lives in that
/// benchmark's own params struct — see [`BlindRotateBenchParams`] and
/// [`CircuitBootstrappingBenchParam`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinFheBenchParams {
    pub n_glwe: u32,
    pub n_lwe: u32,
    pub base2k: u32,
    pub k_aux: u32,
    pub rank: u32, // Same rank for GLWE and GGLWE keys, for now. Could be split if needed.
}

impl Display for BinFheBenchParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "(n_glwe={},n_lwe={},base2k={},k_aux={},rank={})",
            self.n_glwe, self.n_lwe, self.base2k, self.k_aux, self.rank
        )
    }
}

/// Parameters for the blind-rotation benchmark: the shared GLWE/LWE shape
/// from [`BinFheBenchParams`], plus the constants specific to this benchmark
/// (LWE secret block size, look-up-table extension factor, and the log2 of
/// the plaintext message modulus).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlindRotateBenchParams {
    pub bin_fhe_params: BinFheBenchParams,
    pub block_size: usize,
    pub extension_factor: usize,
    pub log_message_modulus: usize,
}

impl Display for BlindRotateBenchParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{},block_size={},extension_factor={},log_message_modulus={}",
            self.bin_fhe_params, self.block_size, self.extension_factor, self.log_message_modulus
        )
    }
}

/// Parameters for the circuit-bootstrapping benchmark: the shared GLWE/LWE
/// shape from [`BinFheBenchParams`], the gadget-decomposition shape
/// (`dnum`/`dsize`) for each key involved (which can differ per key — the
/// blind-rotation key `brk` has no `dsize` of its own, its layout only
/// carries a `dnum`), and the `log_domain`/`extension_factor` passed to
/// `execute_to_constant`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitBootstrappingBenchParam {
    pub bin_fhe_params: BinFheBenchParams,
    pub brk_dnum: u32,
    pub atk_dnum: u32,
    pub atk_dsize: u32,
    pub tsk_dnum: u32,
    pub tsk_dsize: u32,
    pub ggsw_dnum: u32,
    pub ggsw_dsize: u32,
    pub log_domain: usize,
    pub extension_factor: usize,
}

impl Display for CircuitBootstrappingBenchParam {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{},brk_dnum={},atk_dnum={},atk_dsize={},tsk_dnum={},tsk_dsize={},ggsw_dnum={},ggsw_dsize={},log_domain={},extension_factor={}",
            self.bin_fhe_params,
            self.brk_dnum,
            self.atk_dnum,
            self.atk_dsize,
            self.tsk_dnum,
            self.tsk_dsize,
            self.ggsw_dnum,
            self.ggsw_dsize,
            self.log_domain,
            self.extension_factor
        )
    }
}

pub fn default_bench_params_ckks() -> Vec<CkksBenchParams> {
    vec![
        CkksBenchParams {
            n: 1 << 12,
            base2k: 52,
            k: 52,
            log_delta: 20,
            dsize: 1,
            slots: SlotsKind::Complex,
        },
        CkksBenchParams {
            n: 1 << 13,
            base2k: 52,
            k: 52 * 3,
            log_delta: 40,
            dsize: 1,
            slots: SlotsKind::Complex,
        },
        CkksBenchParams {
            n: 1 << 14,
            base2k: 52,
            k: 52 * 6,
            log_delta: 40,
            dsize: 1,
            slots: SlotsKind::Complex,
        },
        CkksBenchParams {
            n: 1 << 15,
            base2k: 52,
            k: 52 * 12,
            log_delta: 40,
            dsize: 3,
            slots: SlotsKind::Complex,
        },
        CkksBenchParams {
            n: 1 << 16,
            base2k: 52,
            k: 52 * 24,
            log_delta: 40,
            dsize: 6,
            slots: SlotsKind::Complex,
        },
    ]
}

/// Blind-rotation benchmark points. Unlike the other `default_bench_params_*`
/// sweeps, bin-fhe params aren't indexed by a single `log_n` (the GLWE ring,
/// LWE dimension, and per-key gadget shapes vary independently) — currently
/// a single representative parameter set, but more will be added as
/// additional bin-fhe parameter regimes become relevant to benchmark.
pub fn default_bench_params_blind_rotate() -> Vec<BlindRotateBenchParams> {
    vec![BlindRotateBenchParams {
        bin_fhe_params: BinFheBenchParams {
            n_glwe: 1 << 12,
            n_lwe: 630,
            base2k: 18,
            k_aux: 54,
            rank: 1,
        },
        block_size: 7,
        extension_factor: 1,
        log_message_modulus: 2,
    }]
}

/// Circuit-bootstrapping benchmark points (see
/// [`default_bench_params_blind_rotate`] for why this isn't a `log_n` sweep).
pub fn default_bench_params_circuit_bootstrapping() -> Vec<CircuitBootstrappingBenchParam> {
    vec![CircuitBootstrappingBenchParam {
        bin_fhe_params: BinFheBenchParams {
            n_glwe: 1 << 12,
            n_lwe: 630,
            base2k: 18,
            k_aux: 90,
            rank: 1,
        },
        brk_dnum: 4,
        atk_dnum: 4,
        atk_dsize: 1,
        // Covers the output GGSW, its guard included: 3 * 18 + 90 bits.
        tsk_dnum: 8,
        tsk_dsize: 1,
        ggsw_dnum: 3,
        ggsw_dsize: 1,
        log_domain: 1,
        extension_factor: 1,
    }]
}

/// One point of the GBFV bootstrapping benchmarks, at the parameters of the `N = 2^14` tests of
/// `poulpy-gbfv`: a parameter set, ring or field bootstrapping, without a schedule or on the
/// schedule preset of the set, and the bootstrapping itself or one of its steps.
#[derive(Clone, Copy, Debug)]
pub struct GbfvBootstrappingBenchParams {
    /// The parameter set: digit width, precision and key gadgets.
    pub set: GBFVBootstrappingPreset,
    pub ring: bool,
    pub scheduled: bool,
    pub step: Option<GBFVBootstrappingStep>,
}

impl Display for GbfvBootstrappingBenchParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let variant: &str = if self.ring { "ring" } else { "field" };
        let schedule: &str = if self.scheduled { "on" } else { "off" };
        write!(f, "(variant={variant},schedule={schedule}")?;
        if let Some(step) = self.step {
            write!(f, ",step={step}")?;
        }
        write!(f, ",params={})", self.set.name())
    }
}

/// Ring and field bootstrapping on each parameter set ([`GBFVBootstrappingPreset::N14_BASE2K_17`] and
/// [`GBFVBootstrappingPreset::N14_BASE2K_47`]), each without and with the schedule, and each step of each. A target
/// runs the points of one set, which its marker names (`GBFVBenchSet`).
pub fn default_bench_params_gbfv_bootstrapping() -> Vec<GbfvBootstrappingBenchParams> {
    // Public as every sweep: the GBFV bootstrapping targets filter it by parameter set.
    let mut sweep: Vec<GbfvBootstrappingBenchParams> = Vec::new();
    for set in [GBFVBootstrappingPreset::N14_BASE2K_17, GBFVBootstrappingPreset::N14_BASE2K_47] {
        for ring in [true, false] {
            for scheduled in [false, true] {
                sweep.push(GbfvBootstrappingBenchParams {
                    set,
                    ring,
                    scheduled,
                    step: None,
                });
                sweep.extend(
                    GBFVBootstrappingStep::n14(ring)
                        .into_iter()
                        .map(|step| GbfvBootstrappingBenchParams {
                            set,
                            ring,
                            scheduled,
                            step: Some(step),
                        }),
                );
            }
        }
    }
    sweep
}
