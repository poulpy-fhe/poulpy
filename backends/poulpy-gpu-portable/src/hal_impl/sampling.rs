//! The device samplers of the HAL sampling operations, under ChaCha8.
//!
//! The samplers follow the sampling laws of `poulpy_hal::api`, so a seed gives
//! the values of every backend.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use poulpy_cpu_portable::ChaCha8;
use poulpy_cpu_portable::kernels::noise::{gaussian_cumulative_table_portable, gaussian_rejection_constants_portable};
use poulpy_hal::{
    layouts::{Module, Ring, ScalarZnxBackendMut, VecZnxBackendMut, VecZnxBigBackendMut},
    oep::HalSamplingImpl,
    sampling::{Distribution, Noise},
    source::{PrivateSeed, Source},
};

use super::operand::{big_column_range, column_range, scalar_column_range};
#[cfg(feature = "enable-bin-fhe")]
use crate::znx::sample::{StoredSeeds, add_binomials};
use crate::{
    NTT4x30Gpu,
    module::handle,
    runtime::{GpuBuf, GpuRuntime, access},
    znx::{
        Column, Columns, Term, lincomb,
        sample::{
            KeyWords, Placement, SEEDS, add_binomial, add_rejection, add_table, add_uniform, fill_block, fill_fixed_weight,
            fill_mask, fill_probability, fixed_weight_bytes,
        },
    },
};

/// The device form of a Gaussian, built once per module and sigma.
enum GaussianPlan<RT: GpuRuntime> {
    /// The cumulative table of a bound up to 64, four `u32` words per
    /// threshold, most significant first.
    Table { table: GpuBuf<RT>, entries: usize },
    /// The constants of the rejection sampler on `limbs` limbs each.
    Rejection { consts: GpuBuf<RT>, limbs: usize, v_max: u32 },
}

struct GaussianPlans<RT: GpuRuntime>(Mutex<HashMap<u64, Arc<GaussianPlan<RT>>>>);

fn gaussian_plan<RT: GpuRuntime>(module: &Module<NTT4x30Gpu<RT>>, sigma: f64) -> Arc<GaussianPlan<RT>> {
    let build = || {
        let (_, _, bound) = Noise::gaussian_parts(sigma);
        if u64::try_from(&bound).is_ok_and(|bound| bound <= 64) {
            let thresholds = gaussian_cumulative_table_portable(sigma);
            let words: Vec<u32> = thresholds
                .iter()
                .flat_map(|&t| [(t >> 96) as u32, (t >> 64) as u32, (t >> 32) as u32, t as u32])
                .collect();
            return GaussianPlan::Table {
                table: GpuBuf::from_host(bytemuck::cast_slice(&words)),
                entries: thresholds.len(),
            };
        }
        let constants = gaussian_rejection_constants_portable(sigma);
        let (t, bound) = (&constants.t, &constants.bound);
        // Every product the sampler forms, the series test's `den * j` with
        // `j < 2^32` included, and the shifted sample, fit `limbs` limbs.
        let largest = constants.largest(32).max(t << 32).max(bound << 64);
        let limbs = {
            // Bits of `largest`, from its little-endian bytes.
            let bytes = largest.to_le_bytes();
            let top = bytes
                .iter()
                .rposition(|&byte| byte != 0)
                .map_or(0, |at| 8 * at + 8 - bytes[at].leading_zeros() as usize);
            top.div_ceil(32) + 1
        };
        let v_max = u32::try_from(bound / t).expect("the Gaussian bound is a few times t");
        let words: Vec<u32> = [
            t,
            bound,
            &constants.variance_num,
            &constants.variance_den,
            &constants.acceptance_den,
        ]
        .into_iter()
        .flat_map(|value| {
            let mut bytes = value.to_le_bytes().to_vec();
            bytes.resize(4 * limbs, 0);
            bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
                .collect::<Vec<_>>()
        })
        .collect();
        GaussianPlan::Rejection {
            consts: GpuBuf::from_host(bytemuck::cast_slice(&words)),
            limbs,
            v_max,
        }
    };
    // Building a plan uploads. The access is taken before the cache is
    // locked, as everywhere else: a thread that records holds the device.
    let _access = access::shared();
    handle(module)
        .plan_cache()
        .with_or_create::<GaussianPlans<RT>, _, _>(
            || Ok(GaussianPlans(Mutex::new(HashMap::new()))),
            |plans: &GaussianPlans<RT>| {
                let mut plans = plans.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                plans.entry(sigma.to_bits()).or_insert_with(|| Arc::new(build())).clone()
            },
        )
        .expect("the Gaussian plan cache is created infallibly")
}

/// The placement of a noise draw at radix `base2k` and precision `k`, for arguments [`Noise::check_add`] accepts.
fn noise_placement(base2k: usize, k: usize) -> Placement {
    Placement {
        size: k.div_ceil(base2k),
        base2k,
        shift: (base2k - k % base2k) % base2k,
    }
}

/// The first limb a sample of magnitude at most `bound` reaches: a sample within half a digit lands on the last
/// limb alone.
fn first_limb(place: &Placement, bound: usize) -> usize {
    if (bound as u128) << place.shift < 1u128 << (place.base2k - 1) {
        place.size - 1
    } else if place.base2k == 1 {
        0
    } else {
        place.size - place.size.min(2 + (bound.ilog2() as usize + 1) / place.base2k)
    }
}

/// The first limb a centered binomial of parameter `eta` reaches, and whether it goes entirely into the last.
fn binomial_limbs(place: &Placement, eta: usize) -> (usize, bool) {
    let k = place.size * place.base2k - place.shift;
    let raw = Noise::CenteredBinomial { eta }.binomial_in_last_limb(place.base2k, k);
    (if raw { place.size - 1 } else { first_limb(place, eta) }, raw)
}

/// Adds [`Noise::ENCRYPTION`] at radix `base2k` and precision `k` to every column of `res`, column `c` under seed `c`.
#[cfg(feature = "enable-bin-fhe")]
pub(crate) fn add_encryption_noise<RT: GpuRuntime>(res: &Columns, base2k: usize, k: usize, seeds: &StoredSeeds) {
    let Noise::CenteredBinomial { eta } = Noise::ENCRYPTION else {
        unreachable!("encryption noise is a centered binomial")
    };
    let place = noise_placement(base2k, k);
    assert!(place.size <= res.first.size, "noise precision exceeds destination allocation");
    let (first, raw) = binomial_limbs(&place, eta);
    add_binomials::<RT>(res, &place, first, raw, eta, seeds);
}

/// Adds a draw of `noise` per column to `res`, `i64` or `i128` columns, at most [`SEEDS`] of them.
fn add_noise<RT: GpuRuntime>(module: &Module<NTT4x30Gpu<RT>>, res: &Columns, place: &Placement, noise: Noise, keys: &KeyWords) {
    match noise {
        Noise::Uniform { bits } => add_uniform::<RT>(res, place, bits, keys),
        Noise::CenteredBinomial { eta } => {
            let (first, raw) = binomial_limbs(place, eta);
            add_binomial::<RT>(res, place, first, raw, eta, keys);
        }
        Noise::Gaussian { sigma } => match &*gaussian_plan(module, sigma) {
            GaussianPlan::Table { table, entries } => {
                let binding = table.view().binding().expect("the table holds storage");
                add_table::<RT>(res, place, first_limb(place, *entries), &binding, *entries, keys);
            }
            GaussianPlan::Rejection { consts, limbs, v_max } => {
                let binding = consts.view().binding().expect("the constants hold storage");
                add_rejection::<RT>(res, place, &binding, *limbs, *v_max, keys);
            }
        },
    }
}

/// Overwrites every one-limb column of `res`, at most [`SEEDS`] of them, with a draw of `dist`.
fn fill_distribution<RT: GpuRuntime>(module: &Module<NTT4x30Gpu<RT>>, res: &Columns, dist: Distribution, keys: &KeyWords) {
    // `floor(prob * 2^64)`, the product being exact: one is the only probability it does not fit.
    let threshold = |prob: f64| (prob < 1.0).then(|| (prob * 2f64.powi(64)) as u64);
    match dist {
        Distribution::TernaryProb(prob) => fill_probability::<RT>(res, threshold(prob), true, keys),
        Distribution::BinaryProb(prob) => fill_probability::<RT>(res, threshold(prob), false, keys),
        Distribution::BinaryBlock(block) => fill_block::<RT>(res, block, keys),
        Distribution::TernaryFixed(hw) | Distribution::BinaryFixed(hw) => {
            handle(module).with_temp(res.count * fixed_weight_bytes(res.first.n), |temp| {
                let bits = temp.view().binding().expect("temporary holds storage");
                fill_fixed_weight::<RT>(res, &bits, hw, matches!(dist, Distribution::TernaryFixed(_)), keys);
            })
        }
        _ => lincomb::<RT>(res, 1, Term::zero(&res.first), Term::zero(&res.first)),
    }
}

/// Calls `draw` on `cols` columns from `col` on, [`SEEDS`] at a time, each group with the next seeds of `source`.
fn for_each_group(cols: usize, col: usize, source: &mut Source, mut draw: impl FnMut(usize, usize, &KeyWords)) {
    for first in (0..cols).step_by(SEEDS) {
        let count = SEEDS.min(cols - first);
        draw(col + first, count, &KeyWords::draw(source, count));
    }
}

/// The body of `scalar_znx_fill_distribution`, every column from its own seed.
pub(super) fn fill_distribution_columns<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cols: usize,
    res: &mut ScalarZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_col: usize,
    dist: Distribution,
    source: &mut Source,
) {
    for_each_group(cols, res_col, source, |col, count, keys| {
        if let Some(columns) = scalar_column_range(res, col, count) {
            fill_distribution(module, &columns, dist, keys);
        }
    });
}

/// The body of `vec_znx_add_noise`, every column from its own seed.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_noise_columns<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_col: usize,
    noise: Noise,
    source: &mut Source,
) {
    let place = noise_placement(base2k, k);
    for_each_group(cols, res_col, source, |col, count, keys| {
        if let Some(columns) = column_range(res, col, count) {
            add_noise(module, &columns, &place, noise, keys);
        }
    });
}

/// The body of `vec_znx_big_add_noise`, every column from its own seed.
#[allow(clippy::too_many_arguments)]
pub(super) fn big_add_noise_columns<RT: GpuRuntime, R: Ring>(
    module: &Module<NTT4x30Gpu<RT>>,
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBigBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_col: usize,
    noise: Noise,
    source: &mut Source,
) {
    let place = noise_placement(base2k, k);
    for_each_group(cols, res_col, source, |col, count, keys| {
        if let Some(columns) = big_column_range(res, col, count) {
            add_noise(module, &columns, &place, noise, keys);
        }
    });
}

/// The body of `vec_znx_fill_uniform_source`, every column from its own seed.
pub(super) fn fill_uniform_columns<RT: GpuRuntime, R: Ring>(
    cols: usize,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'_, NTT4x30Gpu<RT>, R>,
    res_col: usize,
    source: &mut Source,
) {
    let live = k.div_ceil(base2k);
    for_each_group(cols, res_col, source, |col, count, keys| {
        let Some(columns) = column_range(res, col, count) else {
            return;
        };
        fill_mask::<RT>(&columns, live, base2k, (base2k - k % base2k) % base2k, keys);
        if live < columns.first.size {
            let tail = Columns {
                first: Column {
                    base: columns.first.base + live as u32 * columns.first.stride,
                    size: columns.first.size - live,
                    ..columns.first
                },
                ..columns
            };
            lincomb::<RT>(&tail, tail.first.size, Term::zero(&tail.first), Term::zero(&tail.first));
        }
    });
}

/// The device samplers. They follow the sampling laws, so a draw depends only
/// on the seed, the degree, the law and the placement, and its values are
/// those of every backend. Only ChaCha8 has device kernels today. Until a
/// native Poseidon2 sampler is available, module construction excludes it
/// and the dispatch guards prevent a silent switch to ChaCha8.
unsafe impl<RT: GpuRuntime, R: Ring> HalSamplingImpl<ChaCha8, R> for NTT4x30Gpu<RT> {
    fn scalar_znx_fill_distribution(
        module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, R>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    ) {
        dist.check_fill(1, res, res_col);
        if let Some(column) = scalar_column_range(res, res_col, 1) {
            fill_distribution(module, &column, dist, &KeyWords::one(seed));
        }
    }

    fn vec_znx_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, R>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        noise.check_add(module.n(), 1, base2k, k, res, res_col);
        let place = noise_placement(base2k, k);
        if let Some(res) = column_range(res, res_col, 1) {
            add_noise(module, &res, &place, noise, &KeyWords::one(seed));
        }
    }

    fn vec_znx_big_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, R>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        noise.check_add(module.n(), 1, base2k, k, res, res_col);
        let place = noise_placement(base2k, k);
        if let Some(res) = big_column_range(res, res_col, 1) {
            add_noise(module, &res, &place, noise, &KeyWords::one(seed));
        }
    }
}

impl<RT: GpuRuntime> poulpy_hal::oep::HalSamplingPrngs for NTT4x30Gpu<RT> {
    fn prepare_prng_id(id: poulpy_hal::prng::PRNGId) {
        match id {
            poulpy_hal::prng::PRNGId::ChaCha8 => <Self as HalSamplingImpl<ChaCha8>>::prepare_module_prng(),
            id => poulpy_hal::prng::refuse_prng(id),
        }
    }
}
