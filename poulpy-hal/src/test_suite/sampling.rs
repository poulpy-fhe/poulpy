//! Checks of the sampling operations.
//!
//! On one backend: the supports, weights and moments of the secret laws, the supports, moments and placement of the
//! noise laws, the columns and limbs left untouched, the dependence of a draw on its seed alone, and every refusal of
//! each operation and of the uniform fill, with its message. Against a comparison backend: every law digit for digit,
//! over several degrees, powers of two and others, radixes and precisions, with one secret law and two noise laws
//! recomputed from the stream of the module's PRNG.

use std::panic::{AssertUnwindSafe, catch_unwind};

use dashu_int::{IBig, UBig, ops::BitTest};

use crate::{
    AlignedBuf, alloc_aligned,
    api::{
        ScalarZnxFillDistribution, VecZnxAddNoise, VecZnxBigAddNoise, VecZnxBigAlloc, VecZnxBigFromSmall, VecZnxBigNormalize,
        VecZnxBigNormalizeTmpBytes, VecZnxBigSubSmallAssign, VecZnxFillUniformSource,
    },
    layouts::{
        Module, Ring, ScalarZnx, VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxOwned, ZnxView, ZnxViewMut,
    },
    prng::{ChaCha8, PRNG, PRNGId, Poseidon2, STREAM_CHUNK},
    sampling::{Distribution, Noise},
    source::{PrivateSeed, Source},
    test_suite::{
        PoisonedArena, TestBackend, TestParams, download_scalar_znx, download_vec_znx, poisoned_arena, scalar_znx_backend_mut,
        upload_scalar_znx, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref, window::download_big,
    },
};

const BASE2K: usize = 17;
const SIZE: usize = 5;
const COLS: usize = 2;
const SENTINEL: i64 = 7;

/// Noises whose draws the per-backend checks compare across seeds and destinations.
const SEED_CHECKED_NOISES: [Noise; 4] = [
    Noise::ENCRYPTION,
    Noise::Gaussian { sigma: 3.2 },
    Noise::Uniform { bits: 24 },
    Noise::Gaussian { sigma: 16.75 },
];

/// Radix and precision pairs: a small sample within one limb, many limbs, a small radix where a sample spans several
/// limbs, a radix that splits 64-bit words unevenly, a wide radix, two precisions that are multiples of the radix, and
/// the widest radix, unpadded and padded.
const PLACEMENTS: [(usize, usize); 9] = [
    (17, 31),
    (17, 173),
    (3, 20),
    (12, 49),
    (52, 209),
    (17, 34),
    (52, 208),
    (63, 189),
    (63, 253),
];

/// A host `ScalarZnx` of `cols` columns at degree `n`, filled by `value` column after column.
fn host_scalar<Rg: Ring>(n: usize, cols: usize, mut value: impl FnMut() -> i64) -> ScalarZnx<AlignedBuf, i64, Rg> {
    let mut host = ScalarZnx::from_data(
        alloc_aligned::<u8>(ScalarZnx::<AlignedBuf, i64, Rg>::bytes_of(n, cols)),
        n,
        cols,
    );
    for col in 0..cols {
        host.at_mut(col, 0).iter_mut().for_each(|x| *x = value());
    }
    host
}

/// A host `VecZnx` of two columns of `size` limbs at degree `n`, every digit drawn from `source` in
/// `[-2^(base2k-1), 2^(base2k-1))`.
fn random_digits<Rg: Ring>(n: usize, size: usize, base2k: usize, source: &mut Source) -> VecZnxOwned<i64, Rg> {
    let mut host = VecZnxOwned::alloc(n, COLS, size);
    host.raw_mut()
        .iter_mut()
        .for_each(|x| *x = source.next_i64() >> (64 - base2k));
    host
}

/// Uploads `start`, fills its column `col` with the secret that `dist` and `seed` fix, and downloads it.
fn fill<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    start: &ScalarZnx<AlignedBuf, i64, Rg>,
    col: usize,
    dist: Distribution,
    seed: &PrivateSeed,
) -> ScalarZnx<AlignedBuf, i64, Rg>
where
    Module<BE>: ScalarZnxFillDistribution<BE, Rg>,
{
    let mut res = upload_scalar_znx::<BE, Rg>(start);
    module.scalar_znx_fill_distribution(&mut scalar_znx_backend_mut::<BE, Rg>(&mut res), col, dist, seed);
    download_scalar_znx::<BE, Rg>(&res)
}

/// Uploads `start`, adds to its column 1 the noise that `noise` and `seed` fix at radix `base2k` and precision `k`,
/// and downloads it.
fn add_noise<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    start: &VecZnxOwned<i64, Rg>,
    base2k: usize,
    k: usize,
    noise: Noise,
    seed: &PrivateSeed,
) -> VecZnxOwned<i64, Rg>
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    let mut res = upload_vec_znx::<BE, Rg>(start);
    module.vec_znx_add_noise(base2k, k, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), 1, noise, seed);
    download_vec_znx::<BE, Rg>(&res)
}

/// Moves `start` into a big-word layout, adds to its column 1 the noise that `noise` and `seed` fix at radix `base2k`
/// and precision `k`, normalizes every column back at radix `base2k` over all its limbs, and downloads it.
fn big_add_noise<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    start: &VecZnxOwned<i64, Rg>,
    base2k: usize,
    k: usize,
    noise: Noise,
    seed: &PrivateSeed,
) -> VecZnxOwned<i64, Rg>
where
    Module<BE>: VecZnxBigAddNoise<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let (n, size) = (start.n(), start.size());
    let small = upload_vec_znx::<BE, Rg>(start);
    let mut big: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, COLS, size);
    for col in 0..COLS {
        module.vec_znx_big_from_small(&mut big.to_backend_mut(), col, &vec_znx_backend_ref::<BE, Rg>(&small), col);
    }
    module.vec_znx_big_add_noise(base2k, k, &mut big.to_backend_mut(), 1, noise, seed);
    let mut res = module.vec_znx_alloc(n, COLS, size);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.vec_znx_big_normalize_tmp_bytes());
    for col in 0..COLS {
        module.vec_znx_big_normalize(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            base2k,
            size * base2k,
            0,
            col,
            &big.to_backend_ref(),
            base2k,
            col,
            None,
            &mut scratch.arena(),
        );
    }
    download_vec_znx::<BE, Rg>(&res)
}

/// The integer whose limbs at radix `base2k` and precision `k` column `col` of `a` holds at coefficient
/// `i`.
fn rebuild<Rg: Ring>(a: &VecZnxOwned<i64, Rg>, col: usize, i: usize, base2k: usize, k: usize) -> IBig {
    let live = k.div_ceil(base2k);
    let pad = live * base2k - k;
    let raw = (0..live).fold(IBig::ZERO, |raw, limb| (raw << base2k) + a.at(col, limb)[i]);
    assert!(raw.is_multiple_of(&(IBig::ONE << pad)), "nonzero precision padding");
    raw >> pad
}

/// The message of the panic `run` raises, failing with `what` when `run` returns.
fn refusal(what: &str, run: impl FnOnce()) -> String {
    let payload = catch_unwind(AssertUnwindSafe(run)).expect_err(what);
    payload
        .downcast_ref::<&str>()
        .map(|message| message.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

/// The first index at which `a` and `b` differ.
fn first_difference(a: &[i64], b: &[i64]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y)
}

pub fn test_scalar_znx_fill_distribution<BE: TestBackend<Rg>, Rg: Ring>(_params: &TestParams, module: &Module<BE>)
where
    Module<BE>: ScalarZnxFillDistribution<BE, Rg>,
{
    let n: usize = module.n();
    let ternary = |x: &i64| (-1..=1).contains(x);
    let binary = |x: &i64| (0..=1).contains(x);
    let hw: usize = n / 4;
    let block_size: usize = 8;
    assert!(n.is_multiple_of(block_size));
    let start = host_scalar::<Rg>(n, COLS, || SENTINEL);

    for dist in [
        Distribution::TernaryFixed(hw),
        Distribution::TernaryProb(0.5),
        Distribution::BinaryFixed(hw),
        Distribution::BinaryProb(0.5),
        Distribution::BinaryBlock(block_size),
        Distribution::ZERO,
    ] {
        let mut source: Source = Source::new([1u8; 32]);
        let drawn = fill(module, &start, 1, dist, &source.new_private_seed());
        let col = drawn.at(1, 0);
        assert!(
            drawn.at(0, 0).iter().all(|&x| x == SENTINEL),
            "{dist:?}: column 0 was written"
        );
        let non_zero: usize = col.iter().filter(|&&x| x != 0).count();
        match dist {
            Distribution::TernaryFixed(h) => {
                assert!(col.iter().all(ternary), "{dist:?}: value outside {{-1, 0, 1}}");
                assert_eq!(non_zero, h, "{dist:?}: hamming weight");
            }
            Distribution::TernaryProb(_) => {
                assert!(col.iter().all(ternary), "{dist:?}: value outside {{-1, 0, 1}}");
                assert!((n / 4..=3 * n / 4).contains(&non_zero), "{dist:?}: weight far from n / 2");
            }
            Distribution::BinaryFixed(h) => {
                assert!(col.iter().all(binary), "{dist:?}: value outside {{0, 1}}");
                assert_eq!(non_zero, h, "{dist:?}: hamming weight");
            }
            Distribution::BinaryProb(_) => {
                assert!(col.iter().all(binary), "{dist:?}: value outside {{0, 1}}");
                assert!((n / 4..=3 * n / 4).contains(&non_zero), "{dist:?}: weight far from n / 2");
            }
            Distribution::BinaryBlock(b) => {
                assert!(col.iter().all(binary), "{dist:?}: value outside {{0, 1}}");
                assert!(
                    col.chunks(b).all(|block| block.iter().sum::<i64>() <= 1),
                    "{dist:?}: a block holds more than one 1"
                );
                assert!(non_zero > 0, "{dist:?}: all zero");
            }
            Distribution::ZERO => assert_eq!(non_zero, 0, "{dist:?}: not zero"),
            Distribution::NONE | Distribution::ENCAPSULATED(_) => unreachable!(),
        }

        if !matches!(dist, Distribution::ZERO) {
            // The same seed gives the same column, the next seed of the source another one.
            let again = fill(module, &start, 1, dist, &Source::new([1u8; 32]).new_private_seed());
            assert!(again.at(1, 0) == col, "{dist:?}: not a function of the seed");
            let next = fill(module, &start, 1, dist, &source.new_private_seed());
            assert!(next.at(1, 0) != col, "{dist:?}: another seed gave the same column");
        }
    }

    for dist in [Distribution::TernaryProb(0.25), Distribution::BinaryBlock(8)] {
        let seed = Source::new([28u8; 32]).new_private_seed();
        let alone = fill(module, &host_scalar::<Rg>(n, 1, || SENTINEL), 0, dist, &seed);
        let third = fill(module, &host_scalar::<Rg>(n, 3, || SENTINEL), 2, dist, &seed);
        assert!(
            alone.at(0, 0) == third.at(2, 0),
            "{dist:?}: the draw depends on the destination"
        );
    }

    // Supports, then moments over at least 2^14 coefficients: the mean and the second moment within `7 sd / sqrt(count)`,
    // `sd` the standard deviation of one coefficient, or of its square for the second moment. A fixed weight makes the
    // second moment exact.
    let mut source: Source = Source::new([81u8; 32]);
    for (dist, mean, second) in [
        (Distribution::TernaryProb(0.25), 0.0f64, 0.25f64),
        (Distribution::BinaryProb(0.25), 0.25, 0.25),
        (Distribution::TernaryFixed(n / 4), 0.0, 0.25),
        (Distribution::BinaryBlock(3), 0.25, 0.25),
        (Distribution::BinaryBlock(8), 1.0 / 9.0, 1.0 / 9.0),
    ] {
        // A ScalarZnx takes any degree: a block of 3 needs a whole number of blocks.
        let degree = match dist {
            Distribution::BinaryBlock(b) => n / b * b,
            _ => n,
        };
        let start = host_scalar::<Rg>(degree, 1, || 0);
        let draws = (1usize << 14).div_ceil(degree);
        let (mut sum, mut squares, mut empty, mut blocks) = (0i64, 0i64, 0usize, 0usize);
        for _ in 0..draws {
            let drawn = fill(module, &start, 0, dist, &source.new_private_seed());
            let col = drawn.at(0, 0);
            let support: fn(&i64) -> bool = match dist {
                Distribution::TernaryProb(_) | Distribution::TernaryFixed(_) => ternary,
                _ => binary,
            };
            assert_eq!(
                col.iter().position(|x| !support(x)),
                None,
                "{dist:?}: coefficient outside the support"
            );
            if let Distribution::BinaryBlock(b) = dist {
                assert_eq!(
                    col.chunks_exact(b).position(|block| block.iter().sum::<i64>() > 1),
                    None,
                    "{dist:?}: block with more than one 1"
                );
                empty += col.chunks_exact(b).filter(|block| block.iter().all(|&x| x == 0)).count();
                blocks += degree / b;
            }
            sum += col.iter().sum::<i64>();
            squares += col.iter().map(|x| x * x).sum::<i64>();
        }
        let count = (draws * degree) as f64;
        let mean_sd = (second - mean * mean).sqrt();
        assert!(
            (sum as f64 / count - mean).abs() < 7.0 * mean_sd / count.sqrt(),
            "{dist:?}: mean"
        );
        if matches!(dist, Distribution::TernaryFixed(_)) {
            assert!(squares as f64 == second * count, "{dist:?}: second moment");
        } else {
            let second_sd = (second * (1.0 - second)).sqrt();
            assert!(
                (squares as f64 / count - second).abs() < 7.0 * second_sd / count.sqrt(),
                "{dist:?}: second moment"
            );
        }
        if let Distribution::BinaryBlock(b) = dist {
            let p = 1.0 / (b + 1) as f64;
            assert!(
                (empty as f64 / blocks as f64 - p).abs() < 7.0 * (p * (1.0 - p) / blocks as f64).sqrt(),
                "{dist:?}: empty blocks"
            );
        }
    }
}

pub fn test_scalar_znx_fill_distribution_refusals<BE: TestBackend<Rg>, Rg: Ring>(_params: &TestParams, module: &Module<BE>)
where
    Module<BE>: ScalarZnxFillDistribution<BE, Rg>,
{
    let n: usize = module.n();
    let mut source: Source = Source::new([29u8; 32]);
    let start = host_scalar::<Rg>(n, COLS, || source.next_i64());
    let unsampleable = "scalar_znx_fill_distribution: not a sampleable distribution".to_string();
    let probability = "scalar_znx_fill_distribution: probability outside [0, 1]".to_string();
    let weight = "scalar_znx_fill_distribution: Hamming weight above the degree".to_string();
    let block = "scalar_znx_fill_distribution: block size does not divide the degree".to_string();
    let column = "scalar_znx_fill_distribution: column out of range".to_string();
    for (dist, col, message) in [
        (Distribution::NONE, 1, unsampleable.clone()),
        (Distribution::ENCAPSULATED("refused"), 1, unsampleable),
        (Distribution::TernaryProb(-0.5), 1, probability.clone()),
        (Distribution::TernaryProb(1.5), 1, probability.clone()),
        (Distribution::TernaryProb(f64::NAN), 1, probability.clone()),
        (Distribution::BinaryProb(-0.5), 1, probability.clone()),
        (Distribution::BinaryProb(1.5), 1, probability.clone()),
        (Distribution::BinaryProb(f64::NAN), 1, probability),
        (Distribution::TernaryFixed(n + 1), 1, weight.clone()),
        (Distribution::BinaryFixed(n + 1), 1, weight),
        (Distribution::BinaryBlock(3), 1, block.clone()),
        (Distribution::BinaryBlock(0), 1, block),
        (Distribution::TernaryProb(0.5), COLS, column.clone()),
        // The column is checked before the law.
        (Distribution::NONE, COLS, column),
    ] {
        let seed = source.new_private_seed();
        let mut res = upload_scalar_znx::<BE, Rg>(&start);
        let refused = refusal(&format!("{dist:?} in column {col}: accepted"), || {
            module.scalar_znx_fill_distribution(&mut scalar_znx_backend_mut::<BE, Rg>(&mut res), col, dist, &seed)
        });
        assert_eq!(refused, message, "{dist:?} in column {col}");
        let after = download_scalar_znx::<BE, Rg>(&res);
        for c in 0..COLS {
            assert_eq!(
                first_difference(after.at(c, 0), start.at(c, 0)),
                None,
                "{dist:?} in column {col}: column {c} was written before the refusal"
            );
        }
    }
}

/// A refused noise addition: a destination of degree `degree` seen through its first `coeffs` coefficients, the
/// arguments of the call, and the message of the refusal.
#[derive(Debug)]
struct NoiseRefusal {
    degree: usize,
    coeffs: usize,
    base2k: usize,
    k: usize,
    col: usize,
    noise: Noise,
    message: &'static str,
}

/// Every refusal of a noise addition at module degree `n` into `COLS` columns of `SIZE` limbs, the first two pinning
/// the order of the checks.
fn noise_refusals(n: usize) -> Vec<NoiseRefusal> {
    let case = |degree, coeffs, base2k, k, col, noise, message| NoiseRefusal {
        degree,
        coeffs,
        base2k,
        k,
        col,
        noise,
        message,
    };
    let (k, small_sigma) = (2 * BASE2K, Noise::Gaussian { sigma: 0.5 });
    let degree = "noise degree outside module";
    let gaussian = "invalid noise: Gaussian sigma must be finite and at least 1";
    let binomial = "invalid noise: binomial eta must be in 1..=32";
    let radix = "noise radix must be in 1..=63";
    vec![
        case(2 * n, 2 * n, 0, 0, COLS, small_sigma, degree),
        case(n, n, 0, 0, COLS, small_sigma, gaussian),
        case(2 * n, 2 * n, BASE2K, k, 1, Noise::ENCRYPTION, degree),
        case(n, 3, BASE2K, k, 1, Noise::ENCRYPTION, degree),
        case(n, n, BASE2K, k, 1, small_sigma, gaussian),
        case(n, n, BASE2K, k, 1, Noise::Gaussian { sigma: f64::NAN }, gaussian),
        case(
            n,
            n,
            BASE2K,
            k,
            1,
            Noise::Uniform { bits: 0 },
            "invalid noise: uniform width must be positive",
        ),
        case(n, n, BASE2K, k, 1, Noise::CenteredBinomial { eta: 0 }, binomial),
        case(n, n, BASE2K, k, 1, Noise::CenteredBinomial { eta: 33 }, binomial),
        case(n, n, 0, k, 1, Noise::ENCRYPTION, radix),
        case(n, n, 64, k, 1, Noise::ENCRYPTION, radix),
        case(n, n, BASE2K, 0, 1, Noise::ENCRYPTION, "noise precision must be positive"),
        case(
            n,
            n,
            BASE2K,
            SIZE * BASE2K + 1,
            1,
            Noise::ENCRYPTION,
            "noise precision exceeds destination allocation",
        ),
        case(
            n,
            n,
            BASE2K,
            k,
            COLS,
            Noise::ENCRYPTION,
            "noise column exceeds destination allocation",
        ),
    ]
}

pub fn test_vec_znx_add_noise_refusals<BE: TestBackend<Rg>, Rg: Ring>(_params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    let mut source: Source = Source::new([31u8; 32]);
    for case in noise_refusals(module.n()) {
        let start = random_digits::<Rg>(case.degree, SIZE, BASE2K, &mut source);
        let mut res = upload_vec_znx::<BE, Rg>(&start);
        let seed = source.new_private_seed();
        let refused = refusal(&format!("{case:?}: accepted"), || {
            module.vec_znx_add_noise(
                case.base2k,
                case.k,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut res).window_coeffs(0, case.coeffs),
                case.col,
                case.noise,
                &seed,
            )
        });
        assert_eq!(refused, case.message, "{case:?}");
        assert!(
            download_vec_znx::<BE, Rg>(&res) == start,
            "{case:?}: res was written before the refusal"
        );
    }
}

pub fn test_vec_znx_big_add_noise_refusals<BE: TestBackend<Rg>, Rg: Ring>(_params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxBigAddNoise<BE, Rg>,
    BE::BigWord: PartialEq,
{
    let mut source: Source = Source::new([37u8; 32]);
    for case in noise_refusals(module.n()) {
        let mut res = VecZnxBigOwned::<BE, Rg>::alloc(case.degree, COLS, SIZE);
        let before = download_big::<BE, Rg>(&res);
        let seed = source.new_private_seed();
        let refused = refusal(&format!("{case:?}: accepted"), || {
            module.vec_znx_big_add_noise(
                case.base2k,
                case.k,
                &mut res.to_backend_mut().window_coeffs(0, case.coeffs),
                case.col,
                case.noise,
                &seed,
            )
        });
        assert_eq!(refused, case.message, "{case:?}");
        assert!(
            download_big::<BE, Rg>(&res).raw() == before.raw(),
            "{case:?}: res was written before the refusal"
        );
    }
}

pub fn test_vec_znx_fill_uniform_refusals<BE: TestBackend<Rg>, Rg: Ring>(_params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxFillUniformSource<BE, Rg>,
{
    let k = 2 * BASE2K;
    let radix = "uniform fill radix must be in 1..=62";
    let zero = "uniform fill precision must be positive";
    let wide = "uniform fill precision exceeds destination allocation";
    let column = "uniform fill column exceeds destination allocation";
    let mut source: Source = Source::new([41u8; 32]);
    // (base2k, k, col, message), the first three pinning the order of the checks.
    for (base2k, k, col, message) in [
        (0, 0, COLS, radix),
        (BASE2K, 0, COLS, zero),
        (BASE2K, SIZE * BASE2K + 1, COLS, wide),
        (0, k, 1, radix),
        (63, k, 1, radix),
        (BASE2K, 0, 1, zero),
        (BASE2K, SIZE * BASE2K + 1, 1, wide),
        (BASE2K, k, COLS, column),
    ] {
        let case = format!("base2k={base2k} k={k} col={col}");
        let start = random_digits::<Rg>(module.n(), SIZE, BASE2K, &mut source);
        let mut res = upload_vec_znx::<BE, Rg>(&start);
        let seed = source.new_public_seed();
        let mut caller = Source::new(*seed.as_bytes());
        let refused = refusal(&format!("{case}: accepted"), || {
            module.vec_znx_fill_uniform_source(base2k, k, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), col, &mut caller)
        });
        assert_eq!(refused, message, "{case}");
        assert!(
            download_vec_znx::<BE, Rg>(&res) == start,
            "{case}: res was written before the refusal"
        );
        assert_eq!(
            caller.new_public_seed(),
            Source::new(*seed.as_bytes()).new_public_seed(),
            "{case}: source was read before the refusal"
        );
    }
}

/// Four standard errors of a sample standard deviation over `n` draws. Wide enough that a correct sampler never
/// trips it, narrow enough that a wrong scale does.
fn std_tolerance(n: usize, expected: f64) -> f64 {
    4.0 * expected / (2.0 * n as f64).sqrt()
}

/// Asserts the shape of `a` after two additions of `Noise::ENCRYPTION` into `col_i`.
fn assert_two_additions<Rg: Ring>(a: &VecZnxOwned<i64, Rg>, col_i: usize, k: usize) {
    let zero: Vec<i64> = vec![0; a.n()];
    let k_f64: f64 = (1u64 << k as u64) as f64;
    for col_j in 0..COLS {
        if col_j != col_i {
            for limb_i in 0..SIZE {
                assert_eq!(a.at(col_j, limb_i), zero);
            }
            continue;
        }
        let std: f64 = a.stats(BASE2K, col_i).std() * k_f64;
        let want: f64 = (2.0 * Noise::ENCRYPTION.variance()).sqrt();
        assert!((std - want).abs() < std_tolerance(a.n(), want), "std={std} ~!= {want}");
        let mean = a.stats(BASE2K, col_i).mean() * k_f64;
        assert!(mean.abs() < 6.0 * want / (a.n() as f64).sqrt(), "mean={mean}");
        let limb = k.div_ceil(BASE2K) - 1;
        let shift = (limb + 1) * BASE2K - k;
        let low_mask = (1i64 << shift) - 1;
        assert!(a.at(col_i, limb).iter().all(|value| value & low_mask == 0));
    }
}

/// Adds `noise` under `seed` at radix 17 and precision `k` to column `col` of a `cols`-column, `size`-limb destination
/// whose live limbs hold `start` in that column, and returns those limbs minus `start`.
#[allow(clippy::too_many_arguments)]
fn added_digits<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    size: usize,
    col: usize,
    start: i64,
    k: usize,
    noise: Noise,
    seed: &PrivateSeed,
) -> Vec<i64>
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    let live = k.div_ceil(BASE2K);
    let mut host = VecZnxOwned::<i64, Rg>::alloc(module.n(), cols, size);
    for limb in 0..live {
        host.at_mut(col, limb).fill(start);
    }
    let mut res = upload_vec_znx::<BE, Rg>(&host);
    module.vec_znx_add_noise(BASE2K, k, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), col, noise, seed);
    let res = download_vec_znx::<BE, Rg>(&res);
    (0..live)
        .flat_map(|limb| res.at(col, limb).iter().map(|&digit| digit - start))
        .collect()
}

/// Same as [`added_digits`] on a big-word destination: the noise is added to `start`, `start` is subtracted, and the
/// column is normalized at radix 17 over its limbs before its live limbs are returned.
#[allow(clippy::too_many_arguments)]
fn big_added_digits<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    cols: usize,
    size: usize,
    col: usize,
    start: i64,
    k: usize,
    noise: Noise,
    seed: &PrivateSeed,
) -> Vec<i64>
where
    Module<BE>: VecZnxBigAddNoise<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxBigSubSmallAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let live = k.div_ceil(BASE2K);
    let mut host = VecZnxOwned::<i64, Rg>::alloc(module.n(), cols, size);
    for limb in 0..live {
        host.at_mut(col, limb).fill(start);
    }
    let mut small = upload_vec_znx::<BE, Rg>(&host);
    let mut big: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(module.n(), cols, size);
    module.vec_znx_big_from_small(&mut big.to_backend_mut(), col, &vec_znx_backend_ref::<BE, Rg>(&small), col);
    module.vec_znx_big_add_noise(BASE2K, k, &mut big.to_backend_mut(), col, noise, seed);
    module.vec_znx_big_sub_small_assign(&mut big.to_backend_mut(), col, &vec_znx_backend_ref::<BE, Rg>(&small), col);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.vec_znx_big_normalize_tmp_bytes());
    module.vec_znx_big_normalize(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut small),
        BASE2K,
        size * BASE2K,
        0,
        col,
        &big.to_backend_ref(),
        BASE2K,
        col,
        None,
        &mut scratch.arena(),
    );
    let res = download_vec_znx::<BE, Rg>(&small);
    (0..live).flat_map(|limb| res.at(col, limb).to_vec()).collect()
}

/// Full-width noise at radix 17 and two precisions: supports, the excluded upper endpoint of a uniform law, signs,
/// the mass function of the binomials and of the Gaussians of small support, the spread of samples past 128 bits,
/// the placement of each draw and the column and limb left untouched.
fn full_width_noise<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>)
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    let n = module.n();
    let wide_bound = UBig::ONE << 128;
    let mut source: Source = Source::new([64u8; 32]);
    for k in [173usize, 170] {
        let live = k.div_ceil(BASE2K);
        let pad = live * BASE2K - k;
        let mut start = VecZnxOwned::<i64, Rg>::alloc(n, COLS, live + 1);
        for limb in 0..=live {
            start.at_mut(0, limb).fill(91);
        }
        start.at_mut(1, live).fill(37);
        for noise in [
            Noise::Uniform { bits: 1 },
            Noise::Uniform { bits: BASE2K - pad },
            Noise::Uniform { bits: BASE2K - pad + 1 },
            Noise::Uniform { bits: 135 },
            Noise::Gaussian { sigma: 2f64.powi(132) },
            Noise::Gaussian { sigma: 1.0 },
            Noise::Gaussian { sigma: 1.5 },
            Noise::Gaussian { sigma: 16.75 },
            Noise::CenteredBinomial { eta: 1 },
            Noise::CenteredBinomial { eta: 21 },
            Noise::CenteredBinomial { eta: 32 },
        ] {
            let bound = match noise {
                Noise::Uniform { bits } => UBig::ONE << (bits - 1),
                Noise::Gaussian { sigma } => Noise::gaussian_parts(sigma).2,
                Noise::CenteredBinomial { eta } => UBig::from(eta),
            };
            // The weights of the samples `-bound..=bound`, up to one factor.
            let weights: Option<Vec<f64>> = match noise {
                Noise::Gaussian { sigma } if bound <= UBig::from(100u8) => {
                    let b = i64::try_from(&bound).unwrap();
                    Some(
                        (-b..=b)
                            .map(|z| (-(z as f64).powi(2) / (2.0 * sigma * sigma)).exp())
                            .collect(),
                    )
                }
                // `z` has as many ways as there are choices of `eta + z` ones among `2 eta` bits.
                Noise::CenteredBinomial { eta } => Some(
                    (0..=2 * eta)
                        .scan(1.0, |ways, j| {
                            let weight = *ways;
                            *ways *= (2 * eta - j) as f64 / (j + 1) as f64;
                            Some(weight)
                        })
                        .collect(),
                ),
                _ => None,
            };
            let rounds = if weights.is_some() {
                (1usize << 14).div_ceil(n)
            } else {
                256usize.div_ceil(n)
            };
            let mut histogram = vec![0usize; weights.as_ref().map_or(0, Vec::len)];
            let center = (histogram.len() / 2) as i64;
            let (mut negative, mut positive, mut wide) = (0usize, 0usize, 0usize);
            let mut low_bits = [0usize; 8];
            for _ in 0..rounds {
                let got = add_noise(module, &start, BASE2K, k, noise, &source.new_private_seed());
                for i in 0..n {
                    if matches!(noise, Noise::CenteredBinomial { .. }) {
                        assert!(
                            (0..live - 1).all(|j| got.at(1, j)[i] == 0),
                            "binomial draw carried before addition"
                        );
                    } else {
                        for limb in 0..live {
                            assert!(
                                (-(1 << (BASE2K - 1))..1 << (BASE2K - 1)).contains(&got.at(1, limb)[i]),
                                "{noise:?}: unbalanced digit"
                            );
                        }
                    }
                    let sample = rebuild(&got, 1, i, BASE2K, k);
                    if matches!(noise, Noise::Uniform { .. }) {
                        assert!(sample < IBig::from(bound.clone()), "{noise:?}: the upper endpoint was drawn");
                    }
                    negative += usize::from(sample < IBig::ZERO);
                    positive += usize::from(sample > IBig::ZERO);
                    if !histogram.is_empty() {
                        histogram[(i64::try_from(&sample).unwrap() + center) as usize] += 1;
                    }
                    let (_, magnitude) = sample.into_parts();
                    assert!(magnitude <= bound, "{noise:?}: sample outside the support");
                    wide += usize::from(magnitude > wide_bound);
                    low_bits[usize::try_from(&magnitude & UBig::from(7u8)).unwrap()] += 1;
                }
                for limb in 0..=live {
                    assert!(got.at(0, limb) == start.at(0, limb), "{noise:?}: column 0 was written");
                }
                assert!(
                    got.at(1, live) == start.at(1, live),
                    "{noise:?}: a limb past the precision was written"
                );
            }
            let count = (rounds * n) as f64;
            if let Some(weights) = weights {
                let total: f64 = weights.iter().sum();
                for (actual, weight) in histogram.into_iter().zip(weights) {
                    let p = weight / total;
                    assert!(
                        (actual as f64 - count * p).abs() < 7.0 * (count * p * (1.0 - p)).sqrt() + 8.0,
                        "{noise:?}: mass function"
                    );
                }
                assert!(
                    (negative as f64 - positive as f64).abs() < 7.0 * count.sqrt(),
                    "{noise:?}: signs"
                );
            } else {
                assert!(
                    (negative as f64 - count / 2.0).abs() < 7.0 * (count / 4.0).sqrt(),
                    "{noise:?}: signs"
                );
            }
            if bound > wide_bound {
                assert!(wide as f64 > count * 0.85, "{noise:?}: too few samples past 128 bits");
                assert!(
                    low_bits.iter().all(|&x| x as f64 > count / 32.0),
                    "{noise:?}: low bits not spread"
                );
            }
        }
    }
}

pub fn test_vec_znx_add_noise<BE: TestBackend<Rg>, Rg: Ring>(_params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    let mut source: Source = Source::new([0u8; 32]);

    for k in [2 * BASE2K - 3, 2 * BASE2K + 1] {
        for col_i in 0..COLS {
            let mut a = upload_vec_znx::<BE, Rg>(&VecZnxOwned::<i64, Rg>::alloc(module.n(), COLS, SIZE));
            for _ in 0..2 {
                module.vec_znx_add_noise(
                    BASE2K,
                    k,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut a),
                    col_i,
                    Noise::ENCRYPTION,
                    &source.new_private_seed(),
                );
            }
            assert_two_additions(&download_vec_znx::<BE, Rg>(&a), col_i, k);
        }
    }

    for k in [2 * BASE2K - 3, 2 * BASE2K + 1] {
        let live = k.div_ceil(BASE2K);
        for noise in SEED_CHECKED_NOISES {
            let seed = source.new_private_seed();
            let alone = added_digits(module, 1, live, 0, 0, k, noise, &seed);
            assert!(
                alone == added_digits(module, 3, live + 2, 2, 11, k, noise, &seed),
                "{noise:?}, k = {k}: the draw depends on the destination"
            );
            assert!(
                alone != added_digits(module, 1, live, 0, 0, k, noise, &source.new_private_seed()),
                "{noise:?}, k = {k}: another seed gave the same draw"
            );
        }
    }

    full_width_noise(module);
}

pub fn test_vec_znx_big_add_noise<BE: TestBackend<Rg>, Rg: Ring>(_params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxBigAddNoise<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxBigSubSmallAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let mut source: Source = Source::new([2u8; 32]);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.vec_znx_big_normalize_tmp_bytes());

    for k in [2 * BASE2K - 3, 2 * BASE2K + 1] {
        for col_i in 0..COLS {
            let mut a: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(module.n(), COLS, SIZE);
            for _ in 0..2 {
                module.vec_znx_big_add_noise(
                    BASE2K,
                    k,
                    &mut a.to_backend_mut(),
                    col_i,
                    Noise::ENCRYPTION,
                    &source.new_private_seed(),
                );
            }

            // The digits are only readable once normalized back into a `VecZnx`.
            let mut res = module.vec_znx_alloc(module.n(), COLS, SIZE);
            for col_j in 0..COLS {
                module.vec_znx_big_normalize(
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                    BASE2K,
                    SIZE * BASE2K,
                    0,
                    col_j,
                    &a.to_backend_ref(),
                    BASE2K,
                    col_j,
                    None,
                    &mut scratch.arena(),
                );
            }
            assert_two_additions(&download_vec_znx::<BE, Rg>(&res), col_i, k);
        }
    }

    for k in [2 * BASE2K - 3, 2 * BASE2K + 1] {
        let live = k.div_ceil(BASE2K);
        for noise in SEED_CHECKED_NOISES {
            let seed = source.new_private_seed();
            let alone = big_added_digits(module, 1, live, 0, 0, k, noise, &seed);
            assert!(
                alone == big_added_digits(module, 3, live + 2, 2, 11, k, noise, &seed),
                "{noise:?}, k = {k}: the draw depends on the destination"
            );
            assert!(
                alone != big_added_digits(module, 1, live, 0, 0, k, noise, &source.new_private_seed()),
                "{noise:?}, k = {k}: another seed gave the same draw"
            );
        }
    }
}

/// The degree `n`, four chunks, one chunk, one batch of 64 coefficients and a partial batch, each capped at `n`.
fn compared_degrees(n: usize) -> Vec<usize> {
    let mut degrees = vec![n, 1024.min(n), 256.min(n), 64.min(n), 8.min(n)];
    degrees.dedup();
    degrees
}

/// Every secret law at degree `n`: the weights 0, 1, `n / 2` and `n`, the probabilities 0, 1/2 and 1, the blocks of
/// `blocks` coefficients that divide `n`, and zero.
fn compared_secrets(n: usize, blocks: &[usize]) -> Vec<Distribution> {
    let mut secrets = Vec::new();
    for h in [0, 1, n / 2, n] {
        secrets.extend([Distribution::TernaryFixed(h), Distribution::BinaryFixed(h)]);
    }
    for p in [0.0, 0.5, 1.0] {
        secrets.extend([Distribution::TernaryProb(p), Distribution::BinaryProb(p)]);
    }
    let mut blocks = blocks.to_vec();
    blocks.sort_unstable();
    blocks.dedup();
    secrets.extend(
        blocks
            .into_iter()
            .filter(|&b| b != 0 && n.is_multiple_of(b))
            .map(Distribution::BinaryBlock),
    );
    secrets.push(Distribution::ZERO);
    secrets
}

/// Gaussians drawn by table (`sigma` 1, 3.2, 10 and 10.75, the largest table) and by rejection (`sigma` 11, `2^20`,
/// `2^70` and `2^132`, the last one past 128 bits), uniform laws of 1, 17, 64, 65 and 130 bits, which read one, two
/// and three 64-bit words a coefficient, and binomials of `eta` 1, 21, whose coefficients straddle the 64-bit words,
/// and 32, the largest.
fn compared_noises() -> [Noise; 16] {
    [
        Noise::Gaussian { sigma: 1.0 },
        Noise::Gaussian { sigma: 3.2 },
        Noise::Gaussian { sigma: 10.0 },
        Noise::Gaussian { sigma: 10.75 },
        Noise::Gaussian { sigma: 11.0 },
        Noise::Gaussian { sigma: 2f64.powi(20) },
        Noise::Gaussian { sigma: 2f64.powi(70) },
        Noise::Gaussian { sigma: 2f64.powi(132) },
        Noise::Uniform { bits: 1 },
        Noise::Uniform { bits: 17 },
        Noise::Uniform { bits: 64 },
        Noise::Uniform { bits: 65 },
        Noise::Uniform { bits: 130 },
        Noise::CenteredBinomial { eta: 1 },
        Noise::CenteredBinomial { eta: 21 },
        Noise::CenteredBinomial { eta: 32 },
    ]
}

/// Whether every sample of `noise` lies strictly inside the signed `k`-bit window, so that its digits rebuild it.
fn fits(noise: Noise, k: usize) -> bool {
    match noise {
        Noise::Gaussian { sigma } => Noise::gaussian_parts(sigma).2.bit_len() < k,
        Noise::Uniform { bits } => bits < k,
        Noise::CenteredBinomial { eta } => eta.ilog2() as usize + 1 < k,
    }
}

/// Asserts that `got` holds the digits of `want` in every column and limb, and that the column 0 and the limbs of
/// column 1 from `live` on hold `start`. Returns whether a live limb of column 1 of `want` differs from `start`.
fn assert_matches<Rg: Ring>(
    want: &VecZnxOwned<i64, Rg>,
    got: &VecZnxOwned<i64, Rg>,
    start: &VecZnxOwned<i64, Rg>,
    live: usize,
    what: &str,
) -> bool {
    for limb in 0..start.size() {
        assert_eq!(
            first_difference(want.at(0, limb), start.at(0, limb)),
            None,
            "{what}: column 0, limb {limb} was written"
        );
    }
    for limb in live..start.size() {
        assert_eq!(
            first_difference(want.at(1, limb), start.at(1, limb)),
            None,
            "{what}: limb {limb} past the precision was written"
        );
    }
    for col in 0..COLS {
        for limb in 0..want.size() {
            assert_eq!(
                first_difference(want.at(col, limb), got.at(col, limb)),
                None,
                "{what}: column {col}, limb {limb} differs from the comparison backend"
            );
        }
    }
    (0..live).any(|limb| want.at(1, limb) != start.at(1, limb))
}

/// Fills column 1 of a two-column `ScalarZnx` of degree `n` with `dist` under one seed on both backends, and asserts
/// that column 0 is untouched on each side and that column 1 agrees.
fn compare_secret<BR: TestBackend<Rg>, BT: TestBackend<Rg>, Rg: Ring>(
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    n: usize,
    dist: Distribution,
    source: &mut Source,
) where
    Module<BR>: ScalarZnxFillDistribution<BR, Rg>,
    Module<BT>: ScalarZnxFillDistribution<BT, Rg>,
{
    // The starts differ, so equal columns after the call show that both sides wrote.
    let start_ref = host_scalar::<Rg>(n, COLS, || source.next_i64());
    let start_test = host_scalar::<Rg>(n, COLS, || source.next_i64());
    let seed = source.new_private_seed();
    let want = fill(module_ref, &start_ref, 1, dist, &seed);
    let got = fill(module_test, &start_test, 1, dist, &seed);
    for (side, drawn, start) in [("reference", &want, &start_ref), ("tested", &got, &start_test)] {
        assert_eq!(
            first_difference(drawn.at(0, 0), start.at(0, 0)),
            None,
            "secret law at degree {n}: column 0 was written on the {side} backend"
        );
    }
    assert_eq!(
        first_difference(want.at(1, 0), got.at(1, 0)),
        None,
        "secret law at degree {n}: column 1 differs from the comparison backend"
    );
}

/// Asserts that `BinaryProb(1/2)` at degree `n` under `seed` sets coefficient `i` exactly when `w64(S, i mod 256)` of
/// the stream `S` of `P` for its chunk is below `2^63`.
fn assert_binary_prob_law<P: PRNG, BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, seed: &PrivateSeed)
where
    Module<BE>: ScalarZnxFillDistribution<BE, Rg>,
{
    let drawn = fill(
        module,
        &host_scalar::<Rg>(n, COLS, || SENTINEL),
        1,
        Distribution::BinaryProb(0.5),
        seed,
    );
    let mut want = Vec::with_capacity(n);
    for c in 0..n.div_ceil(STREAM_CHUNK) {
        let mut stream = P::stream(seed, c as u64);
        want.extend((0..STREAM_CHUNK.min(n - STREAM_CHUNK * c)).map(|_| i64::from(stream.next_u64() < 1 << 63)));
    }
    assert_eq!(
        first_difference(drawn.at(1, 0), &want),
        None,
        "BinaryProb(0.5) at degree {n} breaks its law"
    );
}

pub fn test_scalar_znx_fill_distribution_matches_reference<BR: TestBackend<Rg>, BT: TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: ScalarZnxFillDistribution<BR, Rg>,
    Module<BT>: ScalarZnxFillDistribution<BT, Rg>,
{
    let mut source: Source = Source::new([53u8; 32]);
    for n in compared_degrees(params.n) {
        for dist in compared_secrets(n, &[1, 8, n / 2, n]) {
            compare_secret(module_ref, module_test, n, dist, &mut source);
        }
    }

    // Degrees that are not powers of two: 567 holds two full chunks and a partial one, with a block of 7 across the
    // chunk boundary at 256, and 21 is one partial chunk.
    for n in [567, 21] {
        for dist in compared_secrets(n, &[7, 1]) {
            compare_secret(module_ref, module_test, n, dist, &mut source);
        }
    }

    match module_ref.prng() {
        PRNGId::ChaCha8 => assert_binary_prob_law::<ChaCha8, BR, Rg>(module_ref, params.n, &source.new_private_seed()),
        PRNGId::Poseidon2 => assert_binary_prob_law::<Poseidon2, BR, Rg>(module_ref, params.n, &source.new_private_seed()),
    }
}

/// Asserts that `Uniform { bits: 64 }` at degree `n` under `seed` adds to coefficient `i` the signed
/// `w64(S, i mod 256)` of the stream `S` of `P` for its chunk.
fn assert_uniform_64_law<P: PRNG, BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, seed: &PrivateSeed)
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    let (base2k, k): (usize, usize) = (17, 173);
    let zero = VecZnxOwned::<i64, Rg>::alloc(n, COLS, k.div_ceil(base2k));
    let drawn = add_noise(module, &zero, base2k, k, Noise::Uniform { bits: 64 }, seed);
    let mut want = Vec::with_capacity(n);
    for c in 0..n.div_ceil(STREAM_CHUNK) {
        let mut stream = P::stream(seed, c as u64);
        want.extend((0..STREAM_CHUNK.min(n - STREAM_CHUNK * c)).map(|_| IBig::from(stream.next_u64() as i64)));
    }
    assert!(
        (0..n).all(|i| rebuild(&drawn, 1, i, base2k, k) == want[i]),
        "Uniform {{ bits: 64 }} at degree {n} breaks its law"
    );
}

/// Asserts that `CenteredBinomial { eta: 21 }` at degree `n` under `seed` adds to the coefficient at position `r` of
/// its chunk the ones among the bits `42r..42r + 21` of the stream `S` of `P` for its chunk, minus the ones among the
/// bits `42r + 21..42r + 42`, bit `t` being bit `t mod 64` of the 64-bit word `floor(t / 64)`.
fn assert_binomial_21_law<P: PRNG, BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, seed: &PrivateSeed)
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    const ETA: usize = 21;

    let mut want = Vec::with_capacity(n);
    for c in 0..n.div_ceil(STREAM_CHUNK) {
        let len = STREAM_CHUNK.min(n - STREAM_CHUNK * c);
        let mut stream = P::stream(seed, c as u64);
        let bits: Vec<bool> = (0..(2 * ETA * len).div_ceil(64))
            .flat_map(|_| {
                let word = stream.next_u64();
                (0..64).map(move |t| (word >> t) & 1 == 1)
            })
            .collect();
        want.extend(bits.chunks_exact(2 * ETA).take(len).map(|coefficient| {
            let ones = |half: &[bool]| half.iter().filter(|&&bit| bit).count() as i64;
            IBig::from(ones(&coefficient[..ETA]) - ones(&coefficient[ETA..]))
        }));
    }
    for (base2k, k) in [(12usize, 1usize), (12, 2), (12, 49), (17, 173), (63, 68), (63, 253)] {
        let live = k.div_ceil(base2k);
        let zero = VecZnxOwned::<i64, Rg>::alloc(n, COLS, live + 1);
        let drawn = add_noise(module, &zero, base2k, k, Noise::CenteredBinomial { eta: ETA }, seed);
        assert!(
            (0..n).all(|i| rebuild(&drawn, 1, i, base2k, k) == want[i]),
            "CenteredBinomial {{ eta: 21 }} at degree {n}, radix {base2k} and precision {k} breaks its law"
        );
        if base2k != 63 {
            assert!((0..live - 1).all(|j| drawn.at(1, j).iter().all(|&d| d == 0)));
        }
        assert_eq!(drawn.at(1, live), zero.at(1, live));
    }
}

pub fn test_vec_znx_add_noise_matches_reference<BR: TestBackend<Rg>, BT: TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxAddNoise<BR, Rg>,
    Module<BT>: VecZnxAddNoise<BT, Rg>,
{
    let mut source: Source = Source::new([54u8; 32]);
    for noise in compared_noises() {
        let mut written = false;
        for n in compared_degrees(params.n) {
            for (base2k, k) in PLACEMENTS.into_iter().filter(|&(_, k)| fits(noise, k)) {
                let live = k.div_ceil(base2k);
                let start = random_digits::<Rg>(n, live + 1, base2k, &mut source);
                let seed = source.new_private_seed();
                let want = add_noise(module_ref, &start, base2k, k, noise, &seed);
                let got = add_noise(module_test, &start, base2k, k, noise, &seed);
                let what = format!("{noise:?} at degree {n}, radix {base2k}, precision {k}");
                written |= assert_matches(&want, &got, &start, live, &what);
            }
        }
        assert!(written, "{noise:?}: the reference left every draw unchanged");
    }

    match module_ref.prng() {
        PRNGId::ChaCha8 => {
            assert_uniform_64_law::<ChaCha8, BR, Rg>(module_ref, params.n, &source.new_private_seed());
            assert_binomial_21_law::<ChaCha8, BR, Rg>(module_ref, params.n, &source.new_private_seed());
        }
        PRNGId::Poseidon2 => {
            assert_uniform_64_law::<Poseidon2, BR, Rg>(module_ref, params.n, &source.new_private_seed());
            assert_binomial_21_law::<Poseidon2, BR, Rg>(module_ref, params.n, &source.new_private_seed());
        }
    }
}

pub fn test_vec_znx_big_add_noise_matches_reference<BR: TestBackend<Rg>, BT: TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: VecZnxBigAddNoise<BR, Rg>
        + VecZnxBigAlloc<BR>
        + VecZnxBigFromSmall<BR, Rg>
        + VecZnxBigNormalize<BR, Rg>
        + VecZnxBigNormalizeTmpBytes,
    Module<BT>: VecZnxBigAddNoise<BT, Rg>
        + VecZnxBigAlloc<BT>
        + VecZnxBigFromSmall<BT, Rg>
        + VecZnxBigNormalize<BT, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let floor = BR::MIN_DEGREE.max(BT::MIN_DEGREE);
    // Normalization reads a 64-bit big word back at radix 62 at most.
    let max_base2k = if BR::size_of_big_word() == 16 && BT::size_of_big_word() == 16 {
        63
    } else {
        62
    };
    let mut source: Source = Source::new([55u8; 32]);
    for noise in compared_noises() {
        let mut written = false;
        for n in compared_degrees(params.n).into_iter().filter(|&n| n >= floor) {
            for (base2k, k) in PLACEMENTS
                .into_iter()
                .filter(|&(base2k, k)| base2k <= max_base2k && fits(noise, k))
            {
                let live = k.div_ceil(base2k);
                let start = random_digits::<Rg>(n, live + 1, base2k, &mut source);
                let seed = source.new_private_seed();
                let want = big_add_noise(module_ref, &start, base2k, k, noise, &seed);
                let got = big_add_noise(module_test, &start, base2k, k, noise, &seed);
                let what = format!("{noise:?} at degree {n}, radix {base2k}, precision {k}");
                written |= assert_matches(&want, &got, &start, live, &what);
            }
        }
        assert!(written, "{noise:?}: the reference left every draw unchanged");
    }
}
