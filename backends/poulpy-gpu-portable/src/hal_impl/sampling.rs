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
    source::PrivateSeed,
};

use super::operand::{big_column_mut, column_mut, scalar_column};
#[cfg(feature = "enable-bin-fhe")]
use crate::znx::{
    Columns,
    sample::{StoredSeeds, add_binomials},
};
use crate::{
    NTT4x30Gpu,
    module::handle,
    runtime::{GpuBuf, GpuRuntime, access},
    znx::{
        Column, Term, lincomb,
        sample::{
            Placement, add_binomial, add_rejection, add_table, add_uniform, fill_block, fill_fixed_weight, fill_probability,
            fixed_weight_bytes,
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

/// Adds a draw of `noise` to `res`, an `i64` or `i128` column.
fn add_noise<RT: GpuRuntime>(module: &Module<NTT4x30Gpu<RT>>, res: &Column, place: &Placement, noise: Noise, seed: &PrivateSeed) {
    match noise {
        Noise::Uniform { bits } => add_uniform::<RT>(res, place, bits, seed.as_bytes()),
        Noise::CenteredBinomial { eta } => {
            let (first, raw) = binomial_limbs(place, eta);
            add_binomial::<RT>(res, place, first, raw, eta, seed.as_bytes());
        }
        Noise::Gaussian { sigma } => match &*gaussian_plan(module, sigma) {
            GaussianPlan::Table { table, entries } => {
                let binding = table.view().binding().expect("the table holds storage");
                add_table::<RT>(res, place, first_limb(place, *entries), &binding, *entries, seed.as_bytes());
            }
            GaussianPlan::Rejection { consts, limbs, v_max } => {
                let binding = consts.view().binding().expect("the constants hold storage");
                add_rejection::<RT>(res, place, &binding, *limbs, *v_max, seed.as_bytes());
            }
        },
    }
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
        dist.check_fill(res, res_col);
        // `floor(prob * 2^64)`, the product being exact: one is the only probability it does not fit.
        let threshold = |prob: f64| (prob < 1.0).then(|| (prob * 2f64.powi(64)) as u64);
        if let Some(column) = scalar_column(res, res_col) {
            match dist {
                Distribution::TernaryProb(prob) => fill_probability::<RT>(&column, threshold(prob), true, seed.as_bytes()),
                Distribution::BinaryProb(prob) => fill_probability::<RT>(&column, threshold(prob), false, seed.as_bytes()),
                Distribution::BinaryBlock(block) => fill_block::<RT>(&column, block, seed.as_bytes()),
                Distribution::TernaryFixed(hw) | Distribution::BinaryFixed(hw) => {
                    handle(module).with_temp(fixed_weight_bytes(column.n), |temp| {
                        let bits = temp.view().binding().expect("temporary holds storage");
                        fill_fixed_weight::<RT>(
                            &column,
                            &bits,
                            hw,
                            matches!(dist, Distribution::TernaryFixed(_)),
                            seed.as_bytes(),
                        );
                    })
                }
                _ => lincomb::<RT>(&column, 1, Term::zero(&column), Term::zero(&column)),
            }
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
        noise.check_add(module.n(), base2k, k, res, res_col);
        let place = noise_placement(base2k, k);
        if let Some(res) = column_mut(res, res_col) {
            add_noise(module, &res, &place, noise, seed);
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
        noise.check_add(module.n(), base2k, k, res, res_col);
        let place = noise_placement(base2k, k);
        if let Some(res) = big_column_mut(res, res_col) {
            add_noise(module, &res, &place, noise, seed);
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
