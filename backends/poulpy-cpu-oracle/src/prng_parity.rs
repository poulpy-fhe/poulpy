//! Parity of a backend's sampling with the oracle's instance of its PRNG.
//!
//! A backend calls these checks on its own modules, usually through
//! [`oracle_prng_test_suite!`](crate::oracle_prng_test_suite). Each draw is rebuilt from the oracle's instance of
//! the PRNG for that draw, the official `rand_chacha` for ChaCha8 and Plonky3 with `enable-poseidon2`, as the laws of the
//! `poulpy_hal::api` documentation define it, and compared with what the backend wrote.

use dashu_int::IBig;
use poulpy_hal::{
    AlignedBuf,
    api::{
        ModuleNew, ScalarZnxFillDistribution, ScratchOwnedAlloc, VecZnxAddNoise, VecZnxBigAddNoise, VecZnxBigAlloc,
        VecZnxBigFromSmall, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxFillUniformSource,
    },
    layouts::{
        Module, Ring, ScalarZnx, ScratchOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxOwned, ZnxView, ZnxViewMut,
    },
    oep::{HalSamplingImpl, HalVecZnxBigImpl},
    prng::{PRNG, PRNGId, STREAM_CHUNK},
    sampling::{Distribution, Noise},
    source::PrivateSeed,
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

    fn next_u32(&mut self) -> u32 {
        match self {
            Self::ChaCha8(rng) => rng.next_u32(),
            #[cfg(feature = "enable-poseidon2")]
            Self::Poseidon2(stream) => stream.next_u32(),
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

/// The seed a draw takes from the source that `module` opens under `seed`.
fn drawn_seed<BE: poulpy_hal::layouts::Backend>(module: &Module<BE>, seed: &PrivateSeed) -> PrivateSeed {
    module.source(*seed.as_bytes()).new_private_seed()
}

/// Column 1 of a `ScalarZnx` of `SENTINEL` at degree `n`, filled by `module` with `dist` from the source of `seed`.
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
    module.scalar_znx_fill_distribution(
        1,
        &mut scalar_znx_backend_mut::<BE, Rg>(&mut res),
        1,
        dist,
        &mut module.source(*seed.as_bytes()),
    );
    download_scalar_znx::<BE, Rg>(&res).at(1, 0).to_vec()
}

/// The integers `module` adds with `noise` from the source of `seed` to column 1 of zero narrow and wide vectors at degree `n`.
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
    module.vec_znx_big_from_small(1, &mut wide.to_backend_mut(), 1, &vec_znx_backend_ref::<BE, Rg>(&res), 1);
    module.vec_znx_add_noise(
        1,
        BASE2K,
        K,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
        1,
        noise,
        &mut module.source(*seed.as_bytes()),
    );
    module.vec_znx_big_add_noise(
        1,
        BASE2K,
        K,
        &mut wide.to_backend_mut(),
        1,
        noise,
        &mut module.source(*seed.as_bytes()),
    );
    // Read the wide draw back into column 0 at full limb precision, retaining any nonzero padding.
    let mut scratch = ScratchOwned::<BE>::alloc(module.vec_znx_big_normalize_tmp_bytes());
    module.vec_znx_big_normalize(
        1,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
        BASE2K,
        live * BASE2K,
        0,
        0,
        &wide.to_backend_ref(),
        BASE2K,
        1,
        &mut [],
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
    let prng = module.sampling_prngs().secret;
    let want: Vec<i64> = from_streams(prng, n, &drawn_seed(module, seed), |stream, len| {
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
    let prng = module.sampling_prngs().noise;
    let want: Vec<IBig> = from_streams(prng, n, &drawn_seed(module, seed), |stream, len| {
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
    let prng = module.sampling_prngs().noise;
    let want: Vec<IBig> = from_streams(prng, n, &drawn_seed(module, seed), |stream, len| {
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

/// Asserts that the [`Source`](poulpy_hal::source::Source) of `module` draws stream zero of its seed under the
/// oracle's instance of the module's PRNG, a word of 64 bits being two of 32, the lower first.
fn assert_source<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>) {
    let seed = [61u8; 32];
    for mut source in [module.source(seed), module.source_under(module.prng(), seed)] {
        let mut stream = Stream::open(module.prng(), &PrivateSeed::from(seed), 0);
        for i in 0..64 {
            let (got, want) = if i % 2 == 0 {
                (u64::from(source.next_u32()), u64::from(stream.next_u32()))
            } else {
                (source.next_u64(), stream.next_u64())
            };
            assert_eq!(got, want, "word {i} of the source differs from {:?}", module.prng());
        }
    }
}

/// A uniform column consumes one seed from the caller. A public mask fixes both streams to ChaCha8.
fn assert_mask<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize) {
    let seed = [33; 32];
    let mut res = module.vec_znx_alloc::<Rg>(n, 1, 1);
    for (mut source, parent, child) in [
        (module.source(seed), module.prng(), module.sampling_prngs().uniform),
        (module.public_mask_source(seed.into()), PRNGId::ChaCha8, PRNGId::ChaCha8),
    ] {
        let mut parent = Stream::open(parent, &PrivateSeed::from(seed), 0);
        let mut bytes = [0; 32];
        for word in bytes.chunks_exact_mut(4) {
            word.copy_from_slice(&parent.next_u32().to_le_bytes());
        }
        let mut stream = Stream::open(child, &PrivateSeed::from(bytes), 0);
        module.vec_znx_fill_uniform_source(1, 16, 16, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), 0, &mut source);
        for &digit in download_vec_znx::<BE, Rg>(&res).at(0, 0) {
            assert_eq!(digit, (stream.next_u64() & 0xffff) as i64 - 32768);
        }
        assert_eq!(source.next_u64(), parent.next_u64());
    }
}

/// Checks the source, uniform mask, binary secret and both narrow and wide noise draws against the oracle's
/// instance of the PRNG selected for each, at degrees below and above a stream chunk.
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
    assert_source::<BE, Rg>(module);
    let mut source = module.source([61u8; 32]);
    for n in DEGREES {
        assert_mask::<BE, Rg>(module, n);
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
/// listed after `samples` alone and mixed with the default, on both rings, against the oracle's instances.
/// Each PRNG listed after `refuses` must be rejected. A leading `#[cfg(...)] samples P;` adds `P` to every case when enabled.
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
            $($({
                use ::poulpy_hal::prng::{PRNG, SamplingPrngs};
                let (default, other) = (module.prng(), <$sampled as PRNG>::ID);
                let module = Module::<$be>::with_prng::<$sampled>(1024);
                assert_eq!(module.prng(), other);
                assert_eq!(module.sampling_prngs(), SamplingPrngs::all(other));
                $crate::prng_parity::assert_prng_parity::<$be, Standard>(&module);
                $crate::prng_parity::assert_prng_parity::<$be, ConjugateInvariant>(&module);
                // Across the two configurations every role has a distinct pair of PRNGs.
                for (source, uniform) in [(default, other), (other, default)] {
                    let draws = SamplingPrngs { uniform, noise: default, secret: other };
                    let module = Module::<$be>::with_prngs(1024, source, draws);
                    assert_eq!((module.prng(), module.sampling_prngs()), (source, draws));
                    $crate::prng_parity::assert_prng_parity::<$be, Standard>(&module);
                    $crate::prng_parity::assert_prng_parity::<$be, ConjugateInvariant>(&module);
                }
            })+)?
        }
    )+};
}
