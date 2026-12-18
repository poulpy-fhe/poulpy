//! Integer noise samplers shared by every host backend.
//!
//! A centered binomial counts the ones of two bit fields. Small Gaussians use a
//! full cumulative-table scan. Large Gaussians use the
//! exact rational rejection sampler of Canonne, Kamath and Steinke (2020),
//! Algorithm 3, in `u128` arithmetic whenever it fits. Only that rejection
//! path has sample-dependent running time. Every path draws by the noise laws of [`poulpy_hal::api`].
use std::{cell::RefCell, ops::Range, rc::Rc};

use dashu_int::{IBig, Sign, UBig, ops::BitTest};
use poulpy_hal::{
    layouts::ZnxViewMut,
    prng::{PRNG, STREAM_CHUNK},
    sampling::Noise,
    source::PrivateSeed,
};

fn ceil_div(a: UBig, b: &UBig) -> UBig {
    (a + b - 1u8) / b
}

/// Certified fixed-point enclosure of exp(-a/b), scaled by 2^precision.
/// Alternating Taylor bounds are propagated through range reduction and
/// squaring, rounding outward at every integer operation.
fn exp_interval(a: &UBig, b: &UBig, precision: usize) -> (UBig, UBig) {
    let unit = UBig::ONE << precision;
    if a == &UBig::ZERO {
        return (unit.clone(), unit);
    }
    // exp(-precision) < 2^-precision, since e > 2.
    if a > &(b * precision) {
        return (UBig::ZERO, UBig::ONE);
    }
    let mut denominator = b.clone();
    let mut squares = 0;
    while a > &denominator {
        denominator <<= 1;
        squares += 1;
    }
    let mut term_lo = unit.clone();
    let mut term_hi = unit.clone();
    let mut lo = IBig::from(unit.clone());
    let mut hi = lo.clone();
    for j in 1usize.. {
        let divisor = &denominator * j;
        term_lo = &term_lo * a / &divisor;
        term_hi = ceil_div(&term_hi * a, &divisor);
        if j & 1 == 1 {
            lo -= &term_hi;
            hi -= &term_lo;
        } else {
            lo += &term_lo;
            hi += &term_hi;
        }
        if term_hi <= UBig::ONE {
            // The next Taylor remainder is bounded by the present term.
            if j & 1 == 1 {
                hi += &term_hi;
            } else {
                lo -= &term_hi;
            }
            break;
        }
    }
    let mut lo = UBig::try_from(lo).unwrap_or(UBig::ZERO);
    let mut hi = UBig::try_from(hi).unwrap();
    for _ in 0..squares {
        lo = (&lo * &lo) >> precision;
        hi = ceil_div(&hi * &hi, &unit);
    }
    (lo, hi)
}

fn cumulative_table(sigma: f64) -> Vec<u128> {
    let (num, den, bound) = Noise::gaussian_parts(sigma);
    let bound = usize::try_from(&bound).unwrap();
    let num2 = &num * &num * 2u8;
    let den2 = &den * &den;
    let mut precision = 256;
    loop {
        let unit = UBig::ONE << precision;
        let mut weights = vec![(unit.clone(), unit)];
        for i in 1..=bound {
            let (lo, hi) = exp_interval(&(&den2 * i * i), &num2, precision);
            weights.push((lo << 1, hi << 1));
        }
        let total_lo: UBig = weights.iter().map(|(lo, _)| lo).sum();
        let total_hi: UBig = weights.iter().map(|(_, hi)| hi).sum();
        let mut cum_lo = UBig::ZERO;
        let mut cum_hi = UBig::ZERO;
        let mut table = Vec::with_capacity(bound);
        for (lo, hi) in &weights[..bound] {
            cum_lo += lo;
            cum_hi += hi;
            let scaled_lo = &cum_lo << 128;
            let scaled_hi = &cum_hi << 128;
            let floor = &scaled_lo / &total_hi;
            let value = u128::try_from(&floor).unwrap_or(u128::MAX);
            // The true cumulative probability is below one, so a saturated
            // floor is certified even when the decoupled upper bound exceeds one.
            if value != u128::MAX && scaled_hi > (&floor + 1u8) * &total_lo {
                break;
            }
            table.push(value);
        }
        if table.len() == bound {
            return table;
        }
        precision *= 2;
    }
}

/// `floor(2^128 P(|z| <= i))` for `i < floor(6 sigma)`, the cumulative table of
/// the discrete Gaussian of `sigma` truncated at six sigma, certified as
/// [`add_noise_portable`] samples it. A device backend scanning the same
/// table draws the same law.
///
/// # Panics
///
/// Panics unless `sigma` is finite, at least 1 and `floor(6 sigma) <= 64`.
pub fn gaussian_cumulative_table_portable(sigma: f64) -> Vec<u128> {
    Noise::Gaussian { sigma }.validate();
    let (_, _, bound) = Noise::gaussian_parts(sigma);
    assert!(bound <= UBig::from(64u8), "the cumulative table serves bounds up to 64");
    cumulative_table(sigma)
}

// ponytail: one table per thread, for the last sigma; key a map by sigma if callers alternate.
fn gaussian_table(sigma: f64) -> Rc<[u128]> {
    thread_local!(static LAST: RefCell<Option<(u64, Rc<[u128]>)>> = const { RefCell::new(None) });
    LAST.with_borrow_mut(|last| match last {
        Some((bits, table)) if *bits == sigma.to_bits() => table.clone(),
        _ => {
            let table: Rc<[u128]> = cumulative_table(sigma).into();
            *last = Some((sigma.to_bits(), table.clone()));
            table
        }
    })
}

/// Unsigned arithmetic of the rejection sampler. Both widths draw identical entropy.
trait Exact: Clone + PartialOrd + From<u64> {
    fn from_exact(value: &UBig) -> Option<Self>;
    fn add(&self, other: &Self) -> Self;
    fn sub(&self, other: &Self) -> Self;
    fn mul(&self, other: &Self) -> Self;
    fn div(&self, other: &Self) -> Self;
    fn rem(&self, other: &Self) -> Self;
    /// `self * factor`, or `None` when it does not fit.
    fn checked_mul_u64(&self, factor: u64) -> Option<Self>;
    fn to_ubig(&self) -> UBig;
    /// A uniform integer below `self > 0`: 32-bit words, least significant first, cut to the bit length of
    /// `self - 1`, drawn again until below `self`.
    fn below<P: PRNG>(&self, source: &mut P) -> Self;
}

impl Exact for u128 {
    fn from_exact(value: &UBig) -> Option<Self> {
        u128::try_from(value).ok()
    }
    fn add(&self, other: &Self) -> Self {
        self + other
    }
    fn sub(&self, other: &Self) -> Self {
        self - other
    }
    fn mul(&self, other: &Self) -> Self {
        self * other
    }
    fn div(&self, other: &Self) -> Self {
        self / other
    }
    fn rem(&self, other: &Self) -> Self {
        self % other
    }
    fn checked_mul_u64(&self, factor: u64) -> Option<Self> {
        self.checked_mul(factor as u128)
    }
    fn to_ubig(&self) -> UBig {
        UBig::from(*self)
    }
    fn below<P: PRNG>(&self, source: &mut P) -> Self {
        if *self == 1 {
            return 0;
        }
        let bits = u128::BITS - (self - 1).leading_zeros();
        let mask = u128::MAX >> (u128::BITS - bits);
        loop {
            let mut value = 0u128;
            for word in 0..bits.div_ceil(32) {
                value |= (source.next_u32() as u128) << (32 * word);
            }
            value &= mask;
            if value < *self {
                return value;
            }
        }
    }
}

impl Exact for UBig {
    fn from_exact(value: &UBig) -> Option<Self> {
        Some(value.clone())
    }
    fn add(&self, other: &Self) -> Self {
        self + other
    }
    fn sub(&self, other: &Self) -> Self {
        self - other
    }
    fn mul(&self, other: &Self) -> Self {
        self * other
    }
    fn div(&self, other: &Self) -> Self {
        self / other
    }
    fn rem(&self, other: &Self) -> Self {
        self % other
    }
    fn checked_mul_u64(&self, factor: u64) -> Option<Self> {
        Some(self * factor)
    }
    fn to_ubig(&self) -> UBig {
        self.clone()
    }
    fn below<P: PRNG>(&self, source: &mut P) -> Self {
        if let Ok(limit) = u128::try_from(self) {
            return UBig::from(limit.below(source));
        }
        let bits = (self - 1u8).bit_len();
        let mask = (UBig::ONE << bits) - 1u8;
        // Whole 32-bit words in stream order are the little-endian bytes of the integer.
        let mut bytes = vec![0u8; 4 * bits.div_ceil(32)];
        loop {
            for word in bytes.chunks_exact_mut(4) {
                word.copy_from_slice(&source.next_u32().to_le_bytes());
            }
            let value = UBig::from_le_bytes(&bytes) & &mask;
            if &value < self {
                return value;
            }
        }
    }
}

/// Exact Bernoulli(exp(-num/den)) for a ratio in [0, 1].
fn bernoulli_exp_unit<T: Exact, P: PRNG>(num: &T, den: &T, source: &mut P) -> bool {
    let mut j = 1u64;
    loop {
        let continues = match den.checked_mul_u64(j) {
            Some(limit) => limit.below(source) < *num,
            None => series_continues_wide(num, den, j, source),
        };
        if !continues {
            return j & 1 == 1;
        }
        j += 1;
    }
}

/// The series test of [`bernoulli_exp_unit`] when `den * j` overflows `T`.
/// Both widths draw identical entropy, so this matches the `UBig` sampler.
#[cold]
#[inline(never)]
fn series_continues_wide<T: Exact, P: PRNG>(num: &T, den: &T, j: u64, source: &mut P) -> bool {
    (den.to_ubig() * j).below(source) < num.to_ubig()
}

fn bernoulli_exp<T: Exact, P: PRNG>(num: &T, den: &T, source: &mut P) -> bool {
    let one = T::from(1);
    let zero = T::from(0);
    let mut whole = num.div(den);
    while whole != zero {
        if !bernoulli_exp_unit(&one, &one, source) {
            return false;
        }
        whole = whole.sub(&one);
    }
    bernoulli_exp_unit(&num.rem(den), den, source)
}

/// The integers of the exact rejection sampler of a Gaussian of bound above
/// 64 (Canonne, Kamath and Steinke (2020), Algorithm 3), as
/// [`add_noise_portable`] draws it: `sigma = num / den`, the support bound
/// `floor(6 sigma)`, `t = floor(sigma) + 1`, the variance `num^2 / den^2` and
/// the denominator `2 num^2 den^2 t^2` of the acceptance test.
pub struct RejectionConstants {
    pub t: UBig,
    pub bound: UBig,
    pub variance_num: UBig,
    pub variance_den: UBig,
    pub acceptance_den: UBig,
}

impl RejectionConstants {
    /// The largest integer the sampler forms while the indices of its
    /// Bernoulli series stay below `2^series_bits`.
    pub fn largest(&self, series_bits: usize) -> UBig {
        let difference = &self.bound * &self.t * &self.variance_den + &self.variance_num;
        (&difference * &difference).max(&self.acceptance_den << series_bits)
    }
}

/// The [`RejectionConstants`] of the Gaussian of `sigma`.
pub fn gaussian_rejection_constants_portable(sigma: f64) -> RejectionConstants {
    let (num, den, bound) = Noise::gaussian_parts(sigma);
    let t = &num / &den + 1u8;
    let variance_num = &num * &num;
    let variance_den = &den * &den;
    let acceptance_den = &variance_num * &variance_den * &t * &t * 2u8;
    RejectionConstants {
        t,
        bound,
        variance_num,
        variance_den,
        acceptance_den,
    }
}

struct RejectionGaussian<T> {
    variance_num: T,
    variance_den: T,
    t: T,
    bound: T,
    acceptance_den: T,
}

impl<T: Exact> RejectionGaussian<T> {
    /// `None` when an intermediate product may not fit `T`.
    fn new(sigma: f64) -> Option<Self> {
        let constants = gaussian_rejection_constants_portable(sigma);
        // Every product stays below `largest` while Bernoulli series indices
        // are at most 2^8. Larger indices, reached with probability below
        // 1/256!, take the exact `UBig` fallback of `bernoulli_exp_unit`.
        T::from_exact(&constants.largest(8))?;
        Some(Self {
            variance_num: T::from_exact(&constants.variance_num)?,
            variance_den: T::from_exact(&constants.variance_den)?,
            t: T::from_exact(&constants.t)?,
            bound: T::from_exact(&constants.bound)?,
            acceptance_den: T::from_exact(&constants.acceptance_den)?,
        })
    }

    /// Returns `(negative, magnitude)`.
    fn sample<P: PRNG>(&self, source: &mut P) -> (bool, T) {
        let one = T::from(1);
        let zero = T::from(0);
        loop {
            let u = loop {
                let u = self.t.below(source);
                if bernoulli_exp_unit(&u, &self.t, source) {
                    break u;
                }
            };
            let mut v = 0u64;
            while bernoulli_exp_unit(&one, &one, source) {
                v += 1;
            }
            let y = u.add(&self.t.mul(&T::from(v)));
            let negative = source.next_u32() & 1 != 0;
            if (negative && y == zero) || y > self.bound {
                continue;
            }
            let lhs = y.mul(&self.t).mul(&self.variance_den);
            let difference = if lhs >= self.variance_num {
                lhs.sub(&self.variance_num)
            } else {
                self.variance_num.sub(&lhs)
            };
            if bernoulli_exp(&difference.mul(&difference), &self.acceptance_den, source) {
                return (negative, y);
            }
        }
    }
}

/// Scans every threshold, independently of the sampled value.
#[inline(always)]
fn scan_table(table: &[u128], u: u128, sign: u64) -> i64 {
    let mut magnitude = 0i64;
    for threshold in table {
        magnitude += (u >= *threshold) as i64;
    }
    let mask = -(sign as i64);
    (magnitude ^ mask) - mask
}

// Batch entropy and keep the high and low words separate so the compiler can
// vectorize the full 128-bit comparison. No table lookup depends on a draw.
const TABLE_BATCH: usize = 64;

#[inline(always)]
fn table_entropy<P: PRNG>(source: &mut P, high: &mut [i64; TABLE_BATCH], low: &mut [i64; TABLE_BATCH]) -> u64 {
    for word in high.iter_mut() {
        *word = source.next_u64() as i64 ^ i64::MIN;
    }
    for word in low.iter_mut() {
        *word = source.next_u64() as i64 ^ i64::MIN;
    }
    source.next_u64()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64", test))]
#[inline(always)]
fn scan_table_batch(table: &[u128], high: &[i64; TABLE_BATCH], low: &[i64; TABLE_BATCH]) -> [i64; TABLE_BATCH] {
    let mut magnitude = [0i64; TABLE_BATCH];
    for &threshold in table {
        // Every CDT threshold is at least 1/(2B+1) >= 1/129. Its high
        // word is nonzero, so subtracting one cannot underflow.
        let threshold_high = (((threshold >> 64) as u64 - 1) as i64) ^ i64::MIN;
        let threshold_low = (threshold as i64) ^ i64::MIN;
        for i in 0..TABLE_BATCH {
            // u >= T iff u.high > T.high - 1 + (u.low < T.low).
            // Biasing both unsigned words preserves order in signed SIMD
            // lanes. The adjusted high threshold cannot overflow i64.
            let borrow = -((low[i] < threshold_low) as i64);
            magnitude[i] += (high[i] > threshold_high.wrapping_sub(borrow)) as i64;
        }
    }
    magnitude
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64", test))]
#[inline(always)]
fn add_table_vectorizable<P: PRNG, W: NoiseWord>(res: &mut [W], shift: usize, table: &[u128], seed: &PrivateSeed) {
    for (c, chunk) in res.chunks_mut(STREAM_CHUNK).enumerate() {
        let mut source = P::stream(seed, c as u64);
        for batch in chunk.chunks_mut(TABLE_BATCH) {
            let mut high = [0i64; TABLE_BATCH];
            let mut low = [0i64; TABLE_BATCH];
            let signs = table_entropy(&mut source, &mut high, &mut low);
            let magnitude = scan_table_batch(table, &high, &low);
            for (i, dst) in batch.iter_mut().enumerate() {
                let sign = -(((signs >> i) & 1) as i64);
                dst.add_noise_digit(((magnitude[i] ^ sign) - sign) << shift);
            }
        }
    }
}

// This is ordinary Rust, specialized for the ISA after runtime detection. The
// portable path below consumes precisely the same entropy and uses the same
// table, so CPU feature selection cannot change a backend's seeded output.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn add_table_avx2<P: PRNG, W: NoiseWord>(res: &mut [W], shift: usize, table: &[u128], seed: &PrivateSeed) {
    add_table_vectorizable::<P, W>(res, shift, table, seed);
}

#[cfg(any(not(target_arch = "aarch64"), test))]
fn add_table_scalar<P: PRNG, W: NoiseWord>(res: &mut [W], shift: usize, table: &[u128], seed: &PrivateSeed) {
    for (c, chunk) in res.chunks_mut(STREAM_CHUNK).enumerate() {
        let mut source = P::stream(seed, c as u64);
        for batch in chunk.chunks_mut(TABLE_BATCH) {
            let mut high = [0i64; TABLE_BATCH];
            let mut low = [0i64; TABLE_BATCH];
            let signs = table_entropy(&mut source, &mut high, &mut low);
            for (i, dst) in batch.iter_mut().enumerate() {
                let u = ((high[i] ^ i64::MIN) as u64 as u128) << 64 | (low[i] ^ i64::MIN) as u64 as u128;
                let magnitude = table.iter().fold(0i64, |count, threshold| count + (u >= *threshold) as i64);
                let sign = -(((signs >> i) & 1) as i64);
                dst.add_noise_digit(((magnitude ^ sign) - sign) << shift);
            }
        }
    }
}

fn add_table<P: PRNG, W: NoiseWord>(res: &mut [W], shift: usize, table: &[u128], seed: &PrivateSeed) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // Safety: the complete function is guarded by runtime ISA detection.
        unsafe { add_table_avx2::<P, W>(res, shift, table, seed) };
        return;
    }
    // NEON is baseline on aarch64; ordinary Rust vectorizes without dispatch.
    #[cfg(target_arch = "aarch64")]
    {
        add_table_vectorizable::<P, W>(res, shift, table, seed);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        add_table_scalar::<P, W>(res, shift, table, seed);
    }
}

/// The generic destination interface only converts the final bounded digit.
#[doc(hidden)]
pub trait NoiseWord: Copy {
    fn add_noise_digit(&mut self, digit: i64);
}
impl NoiseWord for i64 {
    #[inline(always)]
    fn add_noise_digit(&mut self, digit: i64) {
        *self = self.wrapping_add(digit);
    }
}
impl NoiseWord for i128 {
    #[inline(always)]
    fn add_noise_digit(&mut self, digit: i64) {
        *self = self.wrapping_add(digit as i128);
    }
}

const STAGE: usize = 64;

/// Adds one coefficient's digits on `limbs` at a time, in coefficient order,
/// staging `STAGE` coefficients so that writes run limb by limb. `digits`
/// receives the coefficient's position in its chunk and the chunk's stream.
fn add_by_limb<P: PRNG, R: ZnxViewMut>(
    res: &mut R,
    col: usize,
    limbs: Range<usize>,
    seed: &PrivateSeed,
    mut digits: impl FnMut(usize, &mut P, &mut [i64]),
) where
    R::Scalar: NoiseWord,
{
    let count = limbs.len();
    let mut column = vec![0i64; count];
    let mut staged = vec![0i64; count * STAGE];
    let n = res.n();
    for (c, first) in (0..n).step_by(STREAM_CHUNK).enumerate() {
        let mut source = P::stream(seed, c as u64);
        let end = n.min(first + STREAM_CHUNK);
        for start in (first..end).step_by(STAGE) {
            let len = STAGE.min(end - start);
            for i in 0..len {
                digits(start - first + i, &mut source, &mut column);
                for (offset, &digit) in column.iter().enumerate() {
                    staged[offset * STAGE + i] = digit;
                }
            }
            for (offset, limb) in limbs.clone().enumerate() {
                let staged = &staged[offset * STAGE..][..len];
                for (dst, &digit) in res.at_mut(col, limb)[start..start + len].iter_mut().zip(staged) {
                    dst.add_noise_digit(digit);
                }
            }
        }
    }
}

/// Padding and balanced carries can add two radix digits to a bound of
/// `bound_bits`. Radix two needs full sign propagation because +1 is not a digit.
fn small_limbs(base2k: usize, size: usize, bound_bits: usize) -> usize {
    if base2k == 1 {
        size
    } else {
        size.min(2 + bound_bits / base2k)
    }
}

// Samples below 2^63 and their padding fit i128 even at radix 2^63.
// Fixed word carries keep this path independent of the sampled value.
fn small_digits(sample: i64, base2k: usize, shift: usize, digits: &mut [i64]) {
    let mut value = (sample as i128) << shift;
    let half = 1i128 << (base2k - 1);
    for digit in digits.iter_mut().rev() {
        let carry = (value + half) >> base2k;
        *digit = (value - (carry << base2k)) as i64;
        value = carry;
    }
}

fn integer_digits(sample: IBig, base2k: usize, shift: usize, digits: &mut [i64]) {
    let mut value = sample << shift;
    let half = IBig::ONE << (base2k - 1);
    for digit in digits.iter_mut().rev() {
        let carry = (&value + &half) >> base2k;
        *digit = i64::try_from(&value - (&carry << base2k)).unwrap();
        value = carry;
    }
}

/// Each coefficient reads `ceil(bits / 64)` words, whatever the radix. Signed extension and balanced carries use
/// word arithmetic only, including above 128 bits.
fn add_uniform<P: PRNG, R: ZnxViewMut>(
    res: &mut R,
    col: usize,
    base2k: usize,
    size: usize,
    shift: usize,
    bits: usize,
    seed: &PrivateSeed,
) where
    R::Scalar: NoiseWord,
{
    if bits <= base2k - shift {
        let mask = (1u64 << bits) - 1;
        let sign_bit = 1u64 << (bits - 1);
        for (c, chunk) in res.at_mut(col, size - 1).chunks_mut(STREAM_CHUNK).enumerate() {
            let mut source = P::stream(seed, c as u64);
            for dst in chunk {
                let word = source.next_u64() & mask;
                let signed = (word ^ sign_bit).wrapping_sub(sign_bit) as i64;
                dst.add_noise_digit(signed << shift);
            }
        }
        return;
    }
    let mask = (1u64 << base2k) - 1;
    let half = 1u64 << (base2k - 1);
    let words = bits.div_ceil(64);
    add_by_limb::<P, R>(res, col, 0..size, seed, |_, source, digits| {
        // The sample's bits, least significant first, are read word by word as the digits need them, then the words
        // left unread, so that a coefficient reads its `words` whatever the radix and the precision.
        let mut queue = BitQueue::default();
        let mut offset = 0;
        let mut padding = shift;
        let mut sign = 0u64;
        let mut carry = 0u64;
        for digit in digits.iter_mut().rev() {
            let width = (bits - offset).min(base2k - padding);
            let word = queue.take(source, width) & ((1u64 << width) - 1);
            offset += width;
            if width != 0 {
                sign = word >> (width - 1);
            }
            let extension = 0u64.wrapping_sub(sign) << (width + padding);
            let raw = ((word << padding) | extension) & mask;
            let balanced = raw + carry + half;
            *digit = (balanced & mask) as i64 - half as i64;
            carry = balanced >> base2k;
            padding = 0;
        }
        // The queue has read `ceil(offset / 64)` words.
        for _ in offset.div_ceil(64)..words {
            source.next_u64();
        }
    });
}

/// The bits read from a stream and not yet taken, least significant first.
#[derive(Default)]
struct BitQueue {
    pending: u128,
    available: usize,
}

impl BitQueue {
    /// Takes the next `width <= 64` bits of `source`, the low `width` bits of the result, reading a word only when
    /// fewer are pending.
    #[inline(always)]
    fn take<P: PRNG>(&mut self, source: &mut P, width: usize) -> u64 {
        if self.available < width {
            self.pending |= (source.next_u64() as u128) << self.available;
            self.available += 64;
        }
        let bits = self.pending as u64;
        self.pending >>= width;
        self.available -= width;
        bits
    }

    /// Takes the next `2 eta` bits as a centered binomial sample. A chunk of `len` coefficients reads
    /// `ceil(2 eta len / 64)` words.
    #[inline(always)]
    fn binomial<P: PRNG>(&mut self, source: &mut P, eta: usize) -> i64 {
        let bits = self.take(source, 2 * eta);
        let mask = (1u64 << eta) - 1;
        (bits & mask).count_ones() as i64 - ((bits >> eta) & mask).count_ones() as i64
    }
}

fn add_binomial<P: PRNG, R: ZnxViewMut>(res: &mut R, col: usize, base2k: usize, k: usize, eta: usize, seed: &PrivateSeed)
where
    R::Scalar: NoiseWord,
{
    let size = k.div_ceil(base2k);
    let shift = (base2k - k % base2k) % base2k;
    if (Noise::CenteredBinomial { eta }).binomial_in_last_limb(base2k, k) {
        for (c, chunk) in res.at_mut(col, size - 1).chunks_mut(STREAM_CHUNK).enumerate() {
            let mut source = P::stream(seed, c as u64);
            let mut queue = BitQueue::default();
            for dst in chunk {
                dst.add_noise_digit(queue.binomial(&mut source, eta) << shift);
            }
        }
        return;
    }
    // Only wide radices can exceed the raw bound. With eta <= 32 the balanced
    // draw then needs at most two digits, even at maximum padding.
    for (c, first) in (0..res.n()).step_by(STREAM_CHUNK).enumerate() {
        let mut source = P::stream(seed, c as u64);
        let mut queue = BitQueue::default();
        for i in first..res.n().min(first + STREAM_CHUNK) {
            let mut digits = [0; 2];
            small_digits(queue.binomial(&mut source, eta), base2k, shift, &mut digits);
            res.at_mut(col, size - 1)[i].add_noise_digit(digits[1]);
            if size > 1 {
                res.at_mut(col, size - 2)[i].add_noise_digit(digits[0]);
            }
        }
    }
}

/// Adds one full-width integer sample per coefficient at precision `k`, drawn under `seed` by the noise laws of
/// [`poulpy_hal::api`].
///
/// The caller has passed the arguments through [`Noise::check_add`].
pub fn add_noise_portable<P: PRNG, R: ZnxViewMut>(
    base2k: usize,
    k: usize,
    res: &mut R,
    col: usize,
    noise: Noise,
    seed: &PrivateSeed,
) where
    R::Scalar: NoiseWord,
{
    let size = k.div_ceil(base2k);
    let shift = (base2k - k % base2k) % base2k;
    match noise {
        Noise::Uniform { bits } => add_uniform::<P, R>(res, col, base2k, size, shift, bits, seed),
        Noise::CenteredBinomial { eta } => add_binomial::<P, R>(res, col, base2k, k, eta, seed),
        Noise::Gaussian { sigma } => {
            let (_, _, bound) = Noise::gaussian_parts(sigma);
            let limbs = size - small_limbs(base2k, size, bound.bit_len())..size;
            if bound <= UBig::from(64u8) {
                let table = gaussian_table(sigma);
                if (table.len() as u128) << shift < 1u128 << (base2k - 1) {
                    add_table::<P, _>(res.at_mut(col, size - 1), shift, &table, seed);
                } else {
                    // The same batches as `add_table`, spread over the limbs a sample needs.
                    let mut high = [0i64; TABLE_BATCH];
                    let mut low = [0i64; TABLE_BATCH];
                    let mut signs = 0u64;
                    add_by_limb::<P, R>(res, col, limbs, seed, |r, source, digits| {
                        let e = r % TABLE_BATCH;
                        if e == 0 {
                            signs = table_entropy(source, &mut high, &mut low);
                        }
                        let u = ((high[e] ^ i64::MIN) as u64 as u128) << 64 | (low[e] ^ i64::MIN) as u64 as u128;
                        small_digits(scan_table(&table, u, (signs >> e) & 1), base2k, shift, digits);
                    });
                }
            } else if let Some(gaussian) = RejectionGaussian::<u128>::new(sigma) {
                add_by_limb::<P, R>(res, col, limbs, seed, |_, source, digits| {
                    let (negative, magnitude) = gaussian.sample(source);
                    let magnitude = magnitude as i64;
                    small_digits(if negative { -magnitude } else { magnitude }, base2k, shift, digits);
                });
            } else {
                let gaussian = RejectionGaussian::<UBig>::new(sigma).unwrap();
                add_by_limb::<P, R>(res, col, 0..size, seed, |_, source, digits| {
                    let (negative, magnitude) = gaussian.sample(source);
                    let sign = if negative { Sign::Negative } else { Sign::Positive };
                    integer_digits(IBig::from_parts(sign, magnitude), base2k, shift, digits);
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FFT64Portable;
    use crate::NTT4x30Portable;
    use poulpy_cpu_oracle::gaussian_thresholds;
    use poulpy_hal::api::*;
    use poulpy_hal::layouts::*;
    use poulpy_hal::prng::ChaCha8;
    use poulpy_hal::source::Source;

    fn assert_pmf(sigma: f64, bound: i64, mut sample: impl FnMut() -> i64) {
        let draws = 200_000usize;
        let mut counts = vec![0usize; (2 * bound + 1) as usize];
        for _ in 0..draws {
            let z = sample();
            assert!(z.abs() <= bound);
            counts[(z + bound) as usize] += 1;
        }
        let weights: Vec<_> = (-bound..=bound)
            .map(|z| (-(z as f64).powi(2) / (2.0 * sigma * sigma)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        for (i, (count, weight)) in counts.iter().zip(weights).enumerate() {
            let p = weight / total;
            let expected = draws as f64 * p;
            let tolerance = 7.0 * (draws as f64 * p * (1.0 - p)).sqrt() + 8.0;
            assert!(
                (*count as f64 - expected).abs() < tolerance,
                "sigma={sigma}, z={}, count={count}, expected={expected}, tolerance={tolerance}",
                i as i64 - bound
            );
        }
    }

    fn signed<T: Into<IBig>>((negative, magnitude): (bool, T)) -> IBig {
        let magnitude = magnitude.into();
        if negative { -magnitude } else { magnitude }
    }

    #[test]
    fn cumulative_tables_match_independent_derivation() {
        for sigma in [1.0, 1.5, 3.2, 5.2, 10.0, 10.75] {
            assert_eq!(cumulative_table(sigma), gaussian_thresholds(sigma), "sigma = {sigma}");
        }
        assert_eq!(cumulative_table(1.0).len(), 6);
        assert_eq!(cumulative_table(10.75).len(), 64);
    }

    #[test]
    fn table_probability_mass_function() {
        let mut source = ChaCha8::stream(&PrivateSeed::from([31; 32]), 0);
        for (sigma, bound) in [(3.2, 19), (1.0, 6)] {
            let table = cumulative_table(sigma);
            assert_pmf(sigma, bound, || {
                let u = u128::from(source.next_u64()) << 64 | u128::from(source.next_u64());
                scan_table(&table, u, source.next_u64() & 1)
            });
        }
    }

    #[test]
    fn rejection_probability_mass_functions() {
        for (sigma, bound) in [(4.0, 24), (3.2, 19)] {
            let gaussian = RejectionGaussian::<UBig>::new(sigma).unwrap();
            let mut source = ChaCha8::stream(&PrivateSeed::from([43; 32]), 0);
            assert_pmf(sigma, bound, || i64::try_from(signed(gaussian.sample(&mut source))).unwrap());
        }
        assert!(RejectionGaussian::<u128>::new(3.2).is_none());
        assert!(RejectionGaussian::<u128>::new(2f64.powi(29)).is_some());
        assert!(RejectionGaussian::<u128>::new(2f64.powi(31)).is_none());
        let gaussian = RejectionGaussian::<u128>::new(4.0).unwrap();
        let mut source = ChaCha8::stream(&PrivateSeed::from([43; 32]), 0);
        assert_pmf(4.0, 24, || i64::try_from(signed(gaussian.sample(&mut source))).unwrap());
    }

    #[test]
    fn batched_scan_matches_all_threshold_boundaries() {
        for table in [cumulative_table(3.2), vec![u128::MAX], cumulative_table(10.75)] {
            let mut points = vec![0u128, u128::MAX];
            for &threshold in &table {
                points.push(threshold - 1);
                points.push(threshold);
                if threshold < u128::MAX {
                    points.push(threshold + 1);
                }
            }
            for points in points.chunks(TABLE_BATCH) {
                let mut high = [0i64; TABLE_BATCH];
                let mut low = [0i64; TABLE_BATCH];
                for (i, &u) in points.iter().enumerate() {
                    high[i] = ((u >> 64) as i64) ^ i64::MIN;
                    low[i] = (u as i64) ^ i64::MIN;
                }
                let samples = scan_table_batch(&table, &high, &low);
                for (i, u) in points.iter().enumerate() {
                    assert_eq!(samples[i], table.iter().filter(|threshold| u >= *threshold).count() as i64);
                }
            }
        }
    }

    #[test]
    fn scalar_and_vector_tables_have_identical_seeded_output() {
        let table = cumulative_table(3.2);
        for len in [1, 7, 64, 193, 600] {
            let mut scalar = vec![7i64; len];
            let mut vector = scalar.clone();
            add_table_scalar::<ChaCha8, _>(&mut scalar, 3, &table, &PrivateSeed::from([51; 32]));
            add_table::<ChaCha8, _>(&mut vector, 3, &table, &PrivateSeed::from([51; 32]));
            assert_eq!(scalar, vector);
        }
    }

    #[test]
    fn bernoulli_series_overflow_replays_bignum() {
        // `den * 2` overflows `u128`, and the first series test passes with
        // probability `num / den`.
        for (num, den) in [(u128::MAX, u128::MAX), (1 << 127, (1 << 127) + 1), (3 << 125, u128::MAX - 1)] {
            let mut source = ChaCha8::stream(&PrivateSeed::from([83; 32]), 0);
            let mut replay = ChaCha8::stream(&PrivateSeed::from([83; 32]), 0);
            for _ in 0..10_000 {
                assert_eq!(
                    bernoulli_exp_unit(&num, &den, &mut source),
                    bernoulli_exp_unit(&UBig::from(num), &UBig::from(den), &mut replay)
                );
            }
            assert_eq!(source.next_u64(), replay.next_u64());
        }
    }

    #[test]
    fn narrow_radix_noise_carries_and_wide_backend_match() {
        let fft = Module::<FFT64Portable>::new(64);
        let ntt = Module::<NTT4x30Portable>::new(64);
        for (base2k, k) in [(3usize, 20usize), (17, 43)] {
            for noise in [
                Noise::ENCRYPTION,
                Noise::Uniform { bits: 17 },
                Noise::Gaussian { sigma: 3.2 },
                Noise::Gaussian { sigma: 15.25 },
            ] {
                let size = k.div_ceil(base2k);
                let mut small = fft.vec_znx_alloc(64, 1, size);
                let mut wide = ntt.vec_znx_big_alloc::<Standard>(64, 1, size);
                fft.vec_znx_add_noise(
                    base2k,
                    k,
                    &mut poulpy_hal::test_suite::vec_znx_backend_mut::<FFT64Portable, Standard>(&mut small),
                    0,
                    noise,
                    &Source::new([17; 32]).new_private_seed(),
                );
                ntt.vec_znx_big_add_noise(
                    base2k,
                    k,
                    &mut wide.to_backend_mut(),
                    0,
                    noise,
                    &Source::new([17; 32]).new_private_seed(),
                );
                for limb in 0..size {
                    for index in 0..64 {
                        assert_eq!(small.at(0, limb)[index] as i128, wide.at(0, limb)[index]);
                    }
                }
            }
        }
    }
}
