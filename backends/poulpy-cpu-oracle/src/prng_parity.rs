//! Parity of a backend's sampling with the official implementation of its PRNG.
//!
//! A backend calls these checks on its own modules. Each draw is rebuilt from the official crate of the PRNG, as
//! the laws of the `poulpy_hal::api` documentation define it, and compared with what the backend wrote. The PRNG
//! itself is neither implemented nor tested here.

use dashu_int::IBig;
use poulpy_hal::{
    AlignedBuf,
    api::{ModuleNew, ScalarZnxFillDistribution, VecZnxAddNoise},
    layouts::{Module, Ring, ScalarZnx, VecZnxOwned, ZnxView, ZnxViewMut},
    oep::HalSamplingImpl,
    prng::{PRNG, PRNGId, STREAM_CHUNK},
    sampling::{Distribution, Noise},
    source::{PrivateSeed, Source},
    test_suite::{
        TestBackend, download_scalar_znx, download_vec_znx, scalar_znx_backend_mut, upload_scalar_znx, upload_vec_znx,
        vec_znx_backend_mut,
    },
};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

const COLS: usize = 2;
const SENTINEL: i64 = 7;
/// Radix and precision of the noise checks: eleven limbs and a padded last one.
const BASE2K: usize = 17;
const K: usize = 173;
/// A degree below one stream chunk and one of several chunks.
const DEGREES: [usize; 2] = [64, 1024];

/// Stream `c` of `seed` under the official ChaCha8: the seed is the key, `c` the stream number, and the block
/// counter starts at zero.
fn chacha8_stream(seed: &PrivateSeed, c: usize) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::from_seed(*seed.as_bytes());
    rng.set_stream(c as u64);
    rng
}

/// For each coefficient of degree `n`, `draw` applied to the ChaCha8 stream of its chunk under `seed`.
fn from_streams<T>(n: usize, seed: &PrivateSeed, mut draw: impl FnMut(&mut ChaCha8Rng, usize) -> Vec<T>) -> Vec<T> {
    (0..n.div_ceil(STREAM_CHUNK))
        .flat_map(|c| draw(&mut chacha8_stream(seed, c), STREAM_CHUNK.min(n - STREAM_CHUNK * c)))
        .collect()
}

/// Column 1 of a `ScalarZnx` of `SENTINEL` at degree `n`, filled by `module` with `dist` under `seed`.
fn fill<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, dist: Distribution, seed: &PrivateSeed) -> Vec<i64>
where
    Module<BE>: ScalarZnxFillDistribution<BE, Rg>,
{
    let mut host = ScalarZnx::<AlignedBuf, i64, Rg>::from_data(
        poulpy_hal::alloc_aligned::<u8>(ScalarZnx::<AlignedBuf, i64, Rg>::bytes_of(n, COLS)),
        n,
        COLS,
    );
    (0..COLS).for_each(|col| host.at_mut(col, 0).fill(SENTINEL));
    let mut res = upload_scalar_znx::<BE, Rg>(&host);
    module.scalar_znx_fill_distribution(&mut scalar_znx_backend_mut::<BE, Rg>(&mut res), 1, dist, seed);
    download_scalar_znx::<BE, Rg>(&res).at(1, 0).to_vec()
}

/// The integers `module` adds with `noise` under `seed` to column 1 of a zero `VecZnx` at degree `n`, rebuilt from
/// their canonical digits at `BASE2K` and `K`.
fn add_noise<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, noise: Noise, seed: &PrivateSeed) -> Vec<IBig>
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    let live = K.div_ceil(BASE2K);
    let zero = VecZnxOwned::<i64, Rg>::from_data(
        poulpy_hal::alloc_aligned::<u8>(VecZnxOwned::<i64, Rg>::bytes_of(n, COLS, live)),
        n,
        COLS,
        live,
    );
    let mut res = upload_vec_znx::<BE, Rg>(&zero);
    module.vec_znx_add_noise(BASE2K, K, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), 1, noise, seed);
    let drawn = download_vec_znx::<BE, Rg>(&res);
    let pad = live * BASE2K - K;
    (0..n)
        .map(|i| {
            let raw = (0..live).fold(IBig::ZERO, |raw, limb| (raw << BASE2K) + drawn.at(1, limb)[i]);
            assert!(raw.is_multiple_of(&(IBig::ONE << pad)), "nonzero precision padding");
            raw >> pad
        })
        .collect()
}

/// `BinaryProb(1/2)` sets coefficient `i` exactly when `w64(S, i mod 256)` of the stream `S` of its chunk is below
/// `2^63`.
fn assert_binary_prob<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, seed: &PrivateSeed)
where
    Module<BE>: ScalarZnxFillDistribution<BE, Rg>,
{
    let want: Vec<i64> = from_streams(n, seed, |stream, len| {
        (0..len).map(|_| i64::from(stream.next_u64() < 1 << 63)).collect()
    });
    assert_eq!(
        fill(module, n, Distribution::BinaryProb(0.5), seed),
        want,
        "BinaryProb(0.5) at degree {n} differs from ChaCha8"
    );
}

/// `Uniform { bits: 64 }` adds to coefficient `i` the signed `w64(S, i mod 256)` of the stream `S` of its chunk.
fn assert_uniform_64<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, seed: &PrivateSeed)
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    let want: Vec<IBig> = from_streams(n, seed, |stream, len| {
        (0..len).map(|_| IBig::from(stream.next_u64() as i64)).collect()
    });
    assert_eq!(
        add_noise(module, n, Noise::Uniform { bits: 64 }, seed),
        want,
        "Uniform {{ bits: 64 }} at degree {n} differs from ChaCha8"
    );
}

/// `CenteredBinomial { eta: 21 }` adds to the coefficient at position `r` of its chunk the ones among the bits
/// `42r..42r + 21` of the stream `S` of its chunk, minus the ones among the bits `42r + 21..42r + 42`, bit `t` being
/// bit `t mod 64` of the 64-bit word `floor(t / 64)`.
fn assert_binomial_21<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, seed: &PrivateSeed)
where
    Module<BE>: VecZnxAddNoise<BE, Rg>,
{
    const ETA: usize = 21;
    let want: Vec<IBig> = from_streams(n, seed, |stream, len| {
        let bits: Vec<bool> = (0..(2 * ETA * len).div_ceil(64))
            .flat_map(|_| {
                let word = stream.next_u64();
                (0..64).map(move |t| (word >> t) & 1 == 1)
            })
            .collect();
        bits.chunks_exact(2 * ETA)
            .take(len)
            .map(|coefficient| {
                let ones = |half: &[bool]| half.iter().filter(|&&bit| bit).count() as i64;
                IBig::from(ones(&coefficient[..ETA]) - ones(&coefficient[ETA..]))
            })
            .collect()
    });
    assert_eq!(
        add_noise(module, n, Noise::CenteredBinomial { eta: ETA }, seed),
        want,
        "CenteredBinomial {{ eta: 21 }} at degree {n} differs from ChaCha8"
    );
}

/// Asserts that `module`, a module under ChaCha8 of degree at least 1024, draws what the official ChaCha8 gives
/// for `BinaryProb(1/2)`, `Uniform { bits: 64 }` and `CenteredBinomial { eta: 21 }`, at a degree below one stream
/// chunk and at one of several chunks.
///
/// # Panics
///
/// If the module is not under ChaCha8, is of a smaller degree, or draws anything else.
pub fn assert_chacha8_parity<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>)
where
    Module<BE>: ScalarZnxFillDistribution<BE, Rg> + VecZnxAddNoise<BE, Rg>,
{
    assert_eq!(module.prng(), PRNGId::ChaCha8, "the module is not under ChaCha8");
    assert!(module.n() >= DEGREES[1], "the module's degree is below {}", DEGREES[1]);
    let mut source = Source::new([61u8; 32]);
    for n in DEGREES {
        assert_binary_prob::<BE, Rg>(module, n, &source.new_private_seed());
        assert_uniform_64::<BE, Rg>(module, n, &source.new_private_seed());
        assert_binomial_21::<BE, Rg>(module, n, &source.new_private_seed());
    }
}

/// An ID only. No stream should be requested during module construction.
#[doc(hidden)]
pub struct Unsupported;
impl PRNG for Unsupported {
    const ID: PRNGId = PRNGId::Poseidon2;
    fn stream(_: &PrivateSeed, _: u64) -> Self {
        unreachable!()
    }
    fn next_u32(&mut self) -> u32 {
        unreachable!()
    }
    fn next_u64(&mut self) -> u64 {
        unreachable!()
    }
}

/// CPU backends with generic sampling must reject unsupported ordinary draws at construction.
pub fn assert_unsupported_prng<BE: HalSamplingImpl<Unsupported>>()
where
    Module<BE>: ModuleNew<BE>,
{
    let Err(panic) = std::panic::catch_unwind(|| Module::<BE>::with_prng::<Unsupported>(1024)) else {
        panic!("constructed a module with an unsupported PRNG")
    };
    assert_eq!(
        panic.downcast_ref::<&str>().copied(),
        Some("the backend does not support this module PRNG")
    );
}
