//! Parity of a backend's sampling with the oracle's instance of its PRNG.
//!
//! A backend calls these checks on its own modules, usually through
//! [`oracle_prng_test_suite!`](crate::oracle_prng_test_suite). Each draw is rebuilt from the oracle's instance of
//! the module's PRNG, the official `rand_chacha` for ChaCha8 and Plonky3 with `enable-poseidon2`, as the laws of the
//! `poulpy_hal::api` documentation define it, and compared with what the backend wrote.

use dashu_int::IBig;
use poulpy_hal::{
    AlignedBuf,
    api::{
        ModuleNew, ScalarZnxFillDistribution, ScratchOwnedAlloc, VecZnxAddNoise, VecZnxBigAddNoise, VecZnxBigAlloc,
        VecZnxBigFromSmall, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes,
    },
    layouts::{
        Module, Ring, ScalarZnx, ScratchOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxOwned, ZnxView, ZnxViewMut,
    },
    oep::{HalSamplingImpl, HalVecZnxBigImpl},
    prng::{PRNG, PRNGId, STREAM_CHUNK},
    sampling::{Distribution, Noise},
    source::{PrivateSeed, Source},
    test_suite::{
        TestBackend, download_scalar_znx, download_vec_znx, scalar_znx_backend_mut, upload_scalar_znx, upload_vec_znx,
        vec_znx_backend_mut, vec_znx_backend_ref,
    },
};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

#[cfg(feature = "enable-poseidon2")]
use crate::Poseidon2;
#[cfg(not(feature = "enable-poseidon2"))]
use poulpy_hal::prng::refuse_prng;

const COLS: usize = 2;
const SENTINEL: i64 = 7;
/// Radix and precision of the noise checks: eleven limbs and a padded last one.
const BASE2K: usize = 17;
const K: usize = 173;
/// A degree below one stream chunk and one of several chunks.
const DEGREES: [usize; 2] = [64, 1024];

/// A stream of the oracle's instance of a PRNG.
enum Stream {
    /// The official ChaCha8: the seed is the key, the stream number its stream, and the block counter starts at
    /// zero.
    ChaCha8(Box<ChaCha8Rng>),
    #[cfg(feature = "enable-poseidon2")]
    Poseidon2(Poseidon2),
}

impl Stream {
    /// Stream `c` of `seed` under `prng`.
    fn open(prng: PRNGId, seed: &PrivateSeed, c: usize) -> Self {
        match prng {
            PRNGId::ChaCha8 => {
                let mut rng = ChaCha8Rng::from_seed(*seed.as_bytes());
                rng.set_stream(c as u64);
                Self::ChaCha8(Box::new(rng))
            }
            #[cfg(not(feature = "enable-poseidon2"))]
            id @ PRNGId::Poseidon2 => refuse_prng(id),
            #[cfg(feature = "enable-poseidon2")]
            PRNGId::Poseidon2 => Self::Poseidon2(Poseidon2::stream(seed, c as u64)),
        }
    }

    fn next_u64(&mut self) -> u64 {
        match self {
            Self::ChaCha8(rng) => rng.next_u64(),
            #[cfg(feature = "enable-poseidon2")]
            Self::Poseidon2(stream) => stream.next_u64(),
        }
    }
}

/// For each coefficient of degree `n`, `draw` applied to the stream of its chunk under `prng` and `seed`.
fn from_streams<T>(prng: PRNGId, n: usize, seed: &PrivateSeed, mut draw: impl FnMut(&mut Stream, usize) -> Vec<T>) -> Vec<T> {
    (0..n.div_ceil(STREAM_CHUNK))
        .flat_map(|c| draw(&mut Stream::open(prng, seed, c), STREAM_CHUNK.min(n - STREAM_CHUNK * c)))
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

/// The integers `module` adds with `noise` under `seed` to column 1 of zero narrow and wide vectors at degree `n`.
fn add_noise<BE, Rg: Ring>(module: &Module<BE>, n: usize, noise: Noise, seed: &PrivateSeed) -> Vec<IBig>
where
    BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl,
{
    let live = K.div_ceil(BASE2K);
    let zero = VecZnxOwned::<i64, Rg>::from_data(
        poulpy_hal::alloc_aligned::<u8>(VecZnxOwned::<i64, Rg>::bytes_of(n, COLS, live)),
        n,
        COLS,
        live,
    );
    let mut res = upload_vec_znx::<BE, Rg>(&zero);
    let mut wide = module.vec_znx_big_alloc::<Rg>(n, COLS, live);
    module.vec_znx_big_from_small(&mut wide.to_backend_mut(), 1, &vec_znx_backend_ref::<BE, Rg>(&res), 1);
    module.vec_znx_add_noise(BASE2K, K, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), 1, noise, seed);
    module.vec_znx_big_add_noise(BASE2K, K, &mut wide.to_backend_mut(), 1, noise, seed);
    // Read the wide draw back into column 0 at full limb precision, retaining any nonzero padding.
    let mut scratch = ScratchOwned::<BE>::alloc(module.vec_znx_big_normalize_tmp_bytes());
    module.vec_znx_big_normalize(
        &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
        BASE2K,
        live * BASE2K,
        0,
        0,
        &wide.to_backend_ref(),
        BASE2K,
        1,
        None,
        &mut scratch.arena(),
    );
    let drawn = download_vec_znx::<BE, Rg>(&res);
    let pad = live * BASE2K - K;
    (0..n)
        .map(|i| {
            let rebuild = |col| (0..live).fold(IBig::ZERO, |raw, limb| (raw << BASE2K) + drawn.at(col, limb)[i]);
            let raw = rebuild(1);
            assert_eq!(rebuild(0), raw, "wide and narrow {noise:?} differ at coefficient {i}");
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
    let prng: PRNGId = module.prng();
    let want: Vec<i64> = from_streams(prng, n, seed, |stream, len| {
        (0..len).map(|_| i64::from(stream.next_u64() < 1 << 63)).collect()
    });
    assert_eq!(
        fill(module, n, Distribution::BinaryProb(0.5), seed),
        want,
        "BinaryProb(0.5) at degree {n} differs from {prng:?}"
    );
}

/// `Uniform { bits: 64 }` adds to coefficient `i` the signed `w64(S, i mod 256)` of the stream `S` of its chunk.
fn assert_uniform_64<BE, Rg: Ring>(module: &Module<BE>, n: usize, seed: &PrivateSeed)
where
    BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl,
{
    let prng: PRNGId = module.prng();
    let want: Vec<IBig> = from_streams(prng, n, seed, |stream, len| {
        (0..len).map(|_| IBig::from(stream.next_u64() as i64)).collect()
    });
    assert_eq!(
        add_noise::<BE, Rg>(module, n, Noise::Uniform { bits: 64 }, seed),
        want,
        "Uniform {{ bits: 64 }} at degree {n} differs from {prng:?}"
    );
}

/// `CenteredBinomial { eta: 21 }` adds to the coefficient at position `r` of its chunk the ones among the bits
/// `42r..42r + 21` of the stream `S` of its chunk, minus the ones among the bits `42r + 21..42r + 42`, bit `t` being
/// bit `t mod 64` of the 64-bit word `floor(t / 64)`.
fn assert_binomial_21<BE, Rg: Ring>(module: &Module<BE>, n: usize, seed: &PrivateSeed)
where
    BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl,
{
    const ETA: usize = 21;
    let prng: PRNGId = module.prng();
    let want: Vec<IBig> = from_streams(prng, n, seed, |stream, len| {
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
        add_noise::<BE, Rg>(module, n, Noise::CenteredBinomial { eta: ETA }, seed),
        want,
        "CenteredBinomial {{ eta: 21 }} at degree {n} differs from {prng:?}"
    );
}

/// Asserts that `module`, of degree at least 1024, draws what the oracle's instance of its PRNG gives for
/// `BinaryProb(1/2)`, `Uniform { bits: 64 }` and `CenteredBinomial { eta: 21 }`, at a degree below one stream
/// chunk and at one of several chunks. Both narrow and wide noise draws must agree with the stream.
///
/// # Panics
///
/// If the module is of a smaller degree, or draws anything else.
pub fn assert_prng_parity<BE, Rg: Ring>(module: &Module<BE>)
where
    BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl,
    Module<BE>: ScalarZnxFillDistribution<BE, Rg>,
{
    assert!(module.n() >= DEGREES[1], "the module's degree is below {}", DEGREES[1]);
    let mut source = Source::new([61u8; 32]);
    for n in DEGREES {
        assert_binary_prob::<BE, Rg>(module, n, &source.new_private_seed());
        assert_uniform_64::<BE, Rg>(module, n, &source.new_private_seed());
        assert_binomial_21::<BE, Rg>(module, n, &source.new_private_seed());
    }
}

/// Asserts that a backend with generic sampling refuses at construction a module under `P`, a PRNG it does not
/// sample under, with the refusal of `poulpy_hal::prng::refuse_prng`.
///
/// # Panics
///
/// If the module is built, or refused with another message.
pub fn assert_refused_prng<BE: HalSamplingImpl<P>, P: PRNG>()
where
    Module<BE>: ModuleNew<BE>,
{
    let Err(panic) = std::panic::catch_unwind(|| Module::<BE>::with_prng::<P>(1024)) else {
        panic!(
            "constructed a module under {:?}, which the backend does not sample under",
            P::ID
        )
    };
    assert_eq!(
        panic.downcast_ref::<String>().map(String::as_str),
        Some(format!("the backend does not sample under {:?}", P::ID).as_str())
    );
}

/// Registers, for each backend type, a test of the sampling of its default module, and of a module under each PRNG
/// listed after `samples`, on both rings, against the oracle's instance of its PRNG, and of its refusal of each PRNG
/// listed after `refuses`. A leading `#[cfg(...)] samples P;` adds `P` to every case when enabled.
///
/// ```ignore
/// poulpy_cpu_oracle::oracle_prng_test_suite! {
///     #[cfg(feature = "enable-poseidon2")] samples poulpy_cpu_portable::Poseidon2;
///     test_prng_parity_fft64: crate::FFT64Avx;
/// }
/// ```
#[macro_export]
macro_rules! oracle_prng_test_suite {
    (#[cfg($cfg:meta)] samples $sample:ty; $($(#[$attr:meta])* $name:ident: $be:ty;)+) => {
        #[cfg($cfg)]
        $crate::oracle_prng_test_suite! { $($(#[$attr])* $name: $be, samples $sample;)+ }
        #[cfg(not($cfg))]
        $crate::oracle_prng_test_suite! { $($(#[$attr])* $name: $be;)+ }
    };
    ($($(#[$attr:meta])* $name:ident: $be:ty $(, samples $($sampled:ty),+)? $(, refuses $($refused:ty),+)?;)+) => {$(
        $(#[$attr])*
        #[test]
        fn $name() {
            use ::poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};
            $($($crate::prng_parity::assert_refused_prng::<$be, $refused>();)+)?
            let module = Module::<$be>::new(1024);
            $crate::prng_parity::assert_prng_parity::<$be, Standard>(&module);
            $crate::prng_parity::assert_prng_parity::<$be, ConjugateInvariant>(&module);
            $($(
                let module = Module::<$be>::with_prng::<$sampled>(1024);
                assert_eq!(module.prng(), <$sampled as ::poulpy_hal::prng::PRNG>::ID);
                $crate::prng_parity::assert_prng_parity::<$be, Standard>(&module);
                $crate::prng_parity::assert_prng_parity::<$be, ConjugateInvariant>(&module);
            )+)?
        }
    )+};
}
