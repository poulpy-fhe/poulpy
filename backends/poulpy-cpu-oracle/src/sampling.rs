//! The HAL sampling operations, drawn with a private model of the sampling laws on big integers.

use std::{cell::RefCell, rc::Rc};

use dashu_int::{IBig, UBig, ops::BitTest};
use poulpy_hal::{
    layouts::{Module, ScalarZnxBackendMut, VecZnxBackendMut, VecZnxBigBackendMut, ZnxViewMut},
    oep::HalSamplingImpl,
    prng::{PRNG, PRNGId, STREAM_CHUNK},
    sampling::{Distribution, Noise},
    source::PrivateSeed,
};

use crate::{
    backend::Oracle,
    family::{DFTFamily, Int},
    ring::OracleRing,
};

/// The 64-bit words `w64(S, 0), .., w64(S, count - 1)` of the stream `S` of chunk `c`, each from two 32-bit words,
/// low word first.
fn chunk_words<P: PRNG>(seed: &PrivateSeed, c: usize, count: usize) -> Vec<u64> {
    let mut source = P::stream(seed, c as u64);
    (0..count)
        .map(|_| {
            let low = source.next_u32() as u64;
            low | (source.next_u32() as u64) << 32
        })
        .collect()
}

/// A uniform integer below `limit >= 1`, from the next 32-bit words of `source`.
fn below<P: PRNG>(limit: &UBig, source: &mut P) -> UBig {
    if limit == &UBig::ONE {
        return UBig::ZERO;
    }
    let bits = (limit - UBig::ONE).bit_len();
    let mask = (UBig::ONE << bits) - UBig::ONE;
    loop {
        let mut value = UBig::ZERO;
        for word in 0..bits.div_ceil(32) {
            value += UBig::from(source.next_u32()) << (32 * word);
        }
        let value = value & &mask;
        if &value < limit {
            return value;
        }
    }
}

/// A coin of probability `exp(-a / d)`, for `0 <= a <= d`.
fn exp_unit<P: PRNG>(a: &UBig, d: &UBig, source: &mut P) -> bool {
    let mut j = 1u64;
    while &below(&(d * j), source) < a {
        j += 1;
    }
    !j.is_multiple_of(2)
}

/// `Some(floor(p * 2^64))` for `p < 1`. `None` for `p = 1`, where every coefficient passes.
fn threshold(p: f64) -> Option<u64> {
    (p < 1.0).then_some((p * 18446744073709551616.0) as u64)
}

/// The coefficients the law of `dist` gives a column of degree `n` under `seed`, the seed a backend receives, for a
/// `dist` that [`Distribution::check_fill`] accepts at degree `n`.
fn secret_model<P: PRNG>(dist: Distribution, seed: &PrivateSeed, n: usize) -> Vec<i64> {
    let mut s = vec![0i64; n];
    match dist {
        Distribution::TernaryProb(p) => {
            let tau = threshold(p);
            for (c, chunk) in s.chunks_mut(STREAM_CHUNK).enumerate() {
                let q = chunk_words::<P>(seed, c, 65 * chunk.len().div_ceil(64));
                for (r, x) in chunk.iter_mut().enumerate() {
                    let (b, e) = (r / 64, r % 64);
                    if tau.is_none_or(|tau| q[65 * b + e] < tau) {
                        *x = if (q[65 * b + 64] >> e) & 1 == 1 { -1 } else { 1 };
                    }
                }
            }
        }
        Distribution::BinaryProb(p) => {
            let tau = threshold(p);
            for (c, chunk) in s.chunks_mut(STREAM_CHUNK).enumerate() {
                let q = chunk_words::<P>(seed, c, chunk.len());
                for (r, x) in chunk.iter_mut().enumerate() {
                    *x = tau.is_none_or(|tau| q[r] < tau) as i64;
                }
            }
        }
        Distribution::TernaryFixed(h) | Distribution::BinaryFixed(h) => {
            let ternary = matches!(dist, Distribution::TernaryFixed(_));
            let mut source = P::stream(seed, 0);
            for j in n - h..n {
                let mut pos = usize::try_from(&below(&UBig::from(j + 1), &mut source)).unwrap();
                if s[pos] != 0 {
                    pos = j;
                }
                // The binary law reads no sign word.
                s[pos] = if ternary && source.next_u32() & 1 == 1 { -1 } else { 1 };
            }
        }
        Distribution::BinaryBlock(beta) => {
            for c in 0..n.div_ceil(STREAM_CHUNK) {
                let mut source = P::stream(seed, c as u64);
                // The blocks whose first coefficient lies in chunk `c`.
                for a in (c * STREAM_CHUNK).div_ceil(beta)..n.min((c + 1) * STREAM_CHUNK).div_ceil(beta) {
                    let idx = usize::try_from(&below(&UBig::from(beta + 1), &mut source)).unwrap();
                    if idx < beta {
                        s[a * beta + idx] = 1;
                    }
                }
            }
        }
        Distribution::ZERO => {}
        Distribution::NONE | Distribution::ENCAPSULATED(_) => unreachable!(),
    }
    s
}

/// An enclosure `(lo, hi)` of `2^precision * exp(-a / b)`, from the Taylor series of `exp(a / b)`, whose terms are
/// all positive, followed by a reciprocal.
fn exp_neg_enclosure(a: &UBig, b: &UBig, precision: usize) -> (UBig, UBig) {
    let unit = UBig::ONE << precision;
    let (mut lo, mut hi) = (unit.clone(), unit.clone());
    let (mut term_lo, mut term_hi) = (unit.clone(), unit);
    let mut k = 1u64;
    loop {
        let divisor = b * k;
        term_lo = &term_lo * a / &divisor;
        term_hi = (&term_hi * a + &divisor - UBig::ONE) / &divisor;
        lo += &term_lo;
        hi += &term_hi;
        // Once k > 2a/b every term is at most half the one before, so the tail is at most the present term.
        if divisor > a * 2u8 && term_hi <= UBig::ONE {
            hi += &term_hi;
            break;
        }
        k += 1;
    }
    let square = UBig::ONE << (2 * precision);
    (&square / &hi, (&square + &lo - UBig::ONE) / &lo)
}

/// The cumulative table `T` of the table law for `sigma`, derived from its definition: `T[j] = floor(2^128 P(|Z| <= j))`
/// for `j < B = floor(6 sigma)`, where `Z` is the discrete Gaussian of `sigma` conditioned on `|Z| <= B`. Each value is
/// certified: its lower and upper enclosures have the same floor.
///
/// # Panics
///
/// Panics unless `sigma` is finite, at least 1 and `B <= 64`.
pub fn gaussian_thresholds(sigma: f64) -> Vec<u128> {
    Noise::Gaussian { sigma }.validate();
    let (num, den, bound) = Noise::gaussian_parts(sigma);
    assert!(bound <= UBig::from(64u8), "the table serves bounds up to 64");
    let bound = usize::try_from(&bound).unwrap();
    let b = &num * &num * 2u8;
    let den2 = &den * &den;
    let mut precision = 256;
    loop {
        // Weight 0 is 1. Weight i > 0 is 2 exp(-i^2 / (2 sigma^2)), for z = i and z = -i.
        let weights: Vec<(UBig, UBig)> = (0..=bound)
            .map(|i| {
                let (lo, hi) = exp_neg_enclosure(&(&den2 * (i * i)), &b, precision);
                if i == 0 { (lo, hi) } else { (lo * 2u8, hi * 2u8) }
            })
            .collect();
        let total_lo: UBig = weights.iter().map(|(lo, _)| lo).sum();
        let total_hi: UBig = weights.iter().map(|(_, hi)| hi).sum();
        let mut cum_lo = UBig::ZERO;
        let mut cum_hi = UBig::ZERO;
        let mut table = Vec::with_capacity(bound);
        for (lo, hi) in &weights[..bound] {
            cum_lo += lo;
            cum_hi += hi;
            let floor = (&cum_lo << 128) / &total_hi;
            if floor != (&cum_hi << 128) / &total_lo {
                break;
            }
            table.push(u128::try_from(&floor).unwrap());
        }
        if table.len() == bound {
            return table;
        }
        precision *= 2;
    }
}

// The oracle draws every noise column with the model, so the table of the last sigma is kept per thread.
fn cached_thresholds(sigma: f64) -> Rc<[u128]> {
    thread_local!(static LAST: RefCell<Option<(u64, Rc<[u128]>)>> = const { RefCell::new(None) });
    LAST.with_borrow_mut(|last| match last {
        Some((bits, table)) if *bits == sigma.to_bits() => table.clone(),
        _ => {
            let table: Rc<[u128]> = gaussian_thresholds(sigma).into();
            *last = Some((sigma.to_bits(), table.clone()));
            table
        }
    })
}

fn uniform<P: PRNG>(bits: usize, seed: &PrivateSeed, n: usize) -> Vec<IBig> {
    let m = bits.div_ceil(64);
    let mask = (UBig::ONE << bits) - UBig::ONE;
    let mut z = vec![IBig::ZERO; n];
    for (c, chunk) in z.chunks_mut(STREAM_CHUNK).enumerate() {
        let q = chunk_words::<P>(seed, c, chunk.len() * m);
        for (r, x) in chunk.iter_mut().enumerate() {
            let v = (0..m).fold(UBig::ZERO, |v, t| v + (UBig::from(q[r * m + t]) << (64 * t))) & &mask;
            *x = if v.bit(bits - 1) {
                IBig::from(v) - (IBig::ONE << bits)
            } else {
                IBig::from(v)
            };
        }
    }
    z
}

fn centered_binomial<P: PRNG>(eta: usize, seed: &PrivateSeed, n: usize) -> Vec<IBig> {
    let mut z = vec![IBig::ZERO; n];
    for (c, chunk) in z.chunks_mut(STREAM_CHUNK).enumerate() {
        let q = chunk_words::<P>(seed, c, (2 * eta * chunk.len()).div_ceil(64));
        let ones = |from: usize| (from..from + eta).filter(|t| (q[t / 64] >> (t % 64)) & 1 == 1).count() as i64;
        for (r, x) in chunk.iter_mut().enumerate() {
            *x = IBig::from(ones(2 * eta * r) - ones(2 * eta * r + eta));
        }
    }
    z
}

fn table_gaussian<P: PRNG>(sigma: f64, seed: &PrivateSeed, n: usize) -> Vec<IBig> {
    let thresholds = cached_thresholds(sigma);
    let mut z = vec![IBig::ZERO; n];
    for (c, chunk) in z.chunks_mut(STREAM_CHUNK).enumerate() {
        let q = chunk_words::<P>(seed, c, 129 * chunk.len().div_ceil(64));
        for (r, x) in chunk.iter_mut().enumerate() {
            let (b, e) = (r / 64, r % 64);
            let u = (q[129 * b + e] as u128) << 64 | q[129 * b + 64 + e] as u128;
            let magnitude = thresholds.iter().filter(|&&threshold| u >= threshold).count() as i64;
            *x = IBig::from(if (q[129 * b + 128] >> e) & 1 == 1 {
                -magnitude
            } else {
                magnitude
            });
        }
    }
    z
}

/// One sample of a Gaussian of bound above 64, with `sigma = num / den`, read on from where `source` stands.
fn large_gaussian<P: PRNG>(num: &UBig, den: &UBig, bound: &UBig, source: &mut P) -> IBig {
    let t = num / den + UBig::ONE;
    let num2 = num * num;
    let den2 = den * den;
    let d = &num2 * &den2 * &t * &t * 2u8;
    let one = UBig::ONE;
    loop {
        let u = loop {
            let u = below(&t, source);
            if exp_unit(&u, &t, source) {
                break u;
            }
        };
        let mut v = 0u64;
        while exp_unit(&one, &one, source) {
            v += 1;
        }
        let negative = source.next_u32() & 1 == 1;
        let y = u + &t * v;
        if &y > bound || (negative && y == UBig::ZERO) {
            continue;
        }
        let difference = IBig::from(&y * &t * &den2) - IBig::from(num2.clone());
        let x = (&difference * &difference).into_parts().1;
        let mut units = &x / &d;
        let mut accepted = true;
        while accepted && units != UBig::ZERO {
            accepted = exp_unit(&one, &one, source);
            units -= 1u8;
        }
        if accepted && exp_unit(&(&x % &d), &d, source) {
            return if negative { -IBig::from(y) } else { IBig::from(y) };
        }
    }
}

/// The integers the law of `noise` gives the `n` coefficients of a column under `seed`, the seed a backend
/// receives.
///
/// # Panics
///
/// Panics on an invalid `noise`.
fn noise_model<P: PRNG>(noise: Noise, seed: &PrivateSeed, n: usize) -> Vec<IBig> {
    noise.validate();
    match noise {
        Noise::Uniform { bits } => uniform::<P>(bits, seed, n),
        Noise::CenteredBinomial { eta } => centered_binomial::<P>(eta, seed, n),
        Noise::Gaussian { sigma } => {
            let (num, den, bound) = Noise::gaussian_parts(sigma);
            if bound <= UBig::from(64u8) {
                table_gaussian::<P>(sigma, seed, n)
            } else {
                let mut z = vec![IBig::ZERO; n];
                for (c, chunk) in z.chunks_mut(STREAM_CHUNK).enumerate() {
                    let mut source = P::stream(seed, c as u64);
                    for x in chunk {
                        *x = large_gaussian(&num, &den, &bound, &mut source);
                    }
                }
                z
            }
        }
    }
}

// The oracle draws with the model of the sampling laws, on big integers, and places each integer
// according to the limb rule of the law. Its arguments have passed `Noise::check_add`.
fn add_noise<P: PRNG, R: ZnxViewMut>(base2k: usize, k: usize, res: &mut R, col: usize, noise: Noise, seed: &PrivateSeed)
where
    R::Scalar: Int,
{
    let active = k.div_ceil(base2k);
    let padding = (base2k - k % base2k) % base2k;
    let radix = IBig::ONE << base2k;
    let half = &radix >> 1;
    for (coefficient, sample) in noise_model::<P>(noise, seed, res.n()).into_iter().enumerate() {
        let mut value = sample << padding;
        if noise.binomial_in_last_limb(base2k, k) {
            let dst = &mut res.at_mut(col, active - 1)[coefficient];
            *dst = dst.add(R::Scalar::from(i64::try_from(value).unwrap()));
            continue;
        }
        for limb in (0..active).rev() {
            let carry = (&value + &half) >> base2k;
            let digit = i64::try_from(&value - &carry * &radix).unwrap();
            let dst = &mut res.at_mut(col, limb)[coefficient];
            *dst = dst.add(R::Scalar::from(digit));
            value = carry;
        }
    }
}

impl<F: DFTFamily> poulpy_hal::oep::HalSamplingPrngs for Oracle<F> {
    fn prepare_prng_id(id: PRNGId) {
        match id {
            PRNGId::ChaCha8 => <Self as HalSamplingImpl<crate::ChaCha8>>::prepare_module_prng(),
            #[cfg(not(feature = "enable-poseidon2"))]
            id @ PRNGId::Poseidon2 => poulpy_hal::prng::refuse_prng(id),
            #[cfg(feature = "enable-poseidon2")]
            PRNGId::Poseidon2 => <Self as HalSamplingImpl<crate::Poseidon2>>::prepare_module_prng(),
        }
    }
}

// Safety: the oracle draws by the sampling laws and writes only the selected column and the limbs below the
// precision, after the checks every sampler makes.
unsafe impl<F: DFTFamily, P: PRNG, Rg: OracleRing> HalSamplingImpl<P, Rg> for Oracle<F> {
    const MODULE_SUPPORTED: bool = match P::ID {
        PRNGId::ChaCha8 => true,
        PRNGId::Poseidon2 => cfg!(feature = "enable-poseidon2"),
    };

    #[cfg(feature = "enable-poseidon2")]
    fn prepare_prng() {
        if P::ID == PRNGId::Poseidon2 {
            crate::poseidon2::permutation();
        }
    }

    fn scalar_znx_fill_distribution(
        _module: &Module<Self>,
        res: &mut ScalarZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    ) {
        dist.check_fill(1, res, res_col);
        let n = res.n();
        res.at_mut(res_col, 0).copy_from_slice(&secret_model::<P>(dist, seed, n));
    }

    fn vec_znx_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        noise.check_add(module.n(), 1, base2k, k, res, res_col);
        add_noise::<P, _>(base2k, k, res, res_col, noise, seed);
    }

    fn vec_znx_big_add_noise(
        module: &Module<Self>,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, Self, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        noise.check_add(module.n(), 1, base2k, k, res, res_col);
        add_noise::<P, _>(base2k, k, res, res_col, noise, seed);
    }
}
