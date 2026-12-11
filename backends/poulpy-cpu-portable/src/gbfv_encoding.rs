//! CPU implementation of the GBFV encoding extension point.
//!
//! The working format is the fixed residue format, so the hooks run the host transform of
//! [`ZqPlan`] on the residues' 64-bit words, in a workspace of [`GBFVEncodingPlans::tmp_words`]
//! words carved from the arena: a modulus below `2^256`, four words, is served. A backend
//! instantiates the encoder with [`impl_gbfv_encoding!`](crate::impl_gbfv_encoding).

use dashu_int::{IBig, UBig, ops::RemEuclid};
use poulpy_gbfv::layouts::GBFVResidues;
use poulpy_hal::{
    api::{ZqINTT, ZqNTT, ZqNew},
    bit_reverse,
    layouts::{HostDataMut, HostDataRef, VecZnx, ZnxView, ZnxViewMut},
};

use crate::kernels::zq::ZqPlan;

/// Writes `values`, one per coefficient, into column 0 of `res` in balanced digits modulo
/// `2^(base2k * size)`, from the least significant limb, taking each limb slice once; `values` is
/// consumed as the workspace.
fn write_column<D: HostDataMut>(res: &mut VecZnx<D, i64>, base2k: usize, values: &mut [IBig]) {
    let base: IBig = IBig::ONE << base2k;
    let half: IBig = IBig::ONE << (base2k - 1);
    for limb in (0..res.size()).rev() {
        let digits: &mut [i64] = res.at_mut(0, limb);
        for (digit, value) in digits.iter_mut().zip(values.iter_mut()) {
            let low: IBig = IBig::from((&*value + &half).rem_euclid(&base)) - &half;
            *value = (&*value - &low) >> base2k;
            *digit = i64::try_from(low).expect("a balanced digit fits a word");
        }
    }
}

/// Reads column 0 of `a`, one signed integer per coefficient, taking each limb slice once.
/// The digits need not be canonical.
fn read_column<D: HostDataRef>(a: &VecZnx<D, i64>, base2k: usize) -> Vec<IBig> {
    let mut values: Vec<IBig> = vec![IBig::ZERO; a.n()];
    for limb in 0..a.size() {
        for (value, &digit) in values.iter_mut().zip(a.at(0, limb)) {
            *value = (&*value << base2k) + IBig::from(digit);
        }
    }
    values
}

/// For every slot position `pos < n = 2^log_n`, the index in the output of [`ZqNTT`], which
/// holds the value at `psi^(2 brv(index) + 1)`, of the root `psi^(e(pos))`,
/// `e(pos) = (-1)^j 5^i mod 2n` for `pos = 2 i + j` (`e(0) = 1` for `n = 1`).
fn slot_ntt_indices(log_n: usize) -> Vec<usize> {
    let two_n: usize = 2 << log_n;
    let index = |e: usize| bit_reverse((e - 1) / 2, 1 << log_n);
    if log_n == 0 {
        return vec![index(1)];
    }
    let mut indices: Vec<usize> = Vec::with_capacity(1 << log_n);
    let mut power: usize = 1;
    for _ in 0..(1 << log_n) / 2 {
        indices.push(index(power));
        indices.push(index(two_n - power));
        power = power * 5 % two_n;
    }
    indices
}

/// The widest modulus [`GBFVEncodingPlans`] serves, in 64-bit words: `q < 2^256`, the width
/// every in-tree backend serves (section Residues of `docs/gbfv-contracts.md` in `poulpy-gbfv`).
/// The transform runs on any word count; each one served is a compiled instance of it.
const MAX_RESIDUE_WORDS: usize = 4;

/// The transform of every degree up to an encoder's, by `log2(degree)`, on residues of `L`
/// little-endian 64-bit words.
struct WordPlans<const L: usize> {
    transforms: Vec<ZqPlan<[u64; L]>>,
}

impl<const L: usize> WordPlans<L> {
    fn new(q: &UBig, roots: &[UBig]) -> Self {
        let q: [u64; L] = Self::words(q);
        Self {
            transforms: roots
                .iter()
                .enumerate()
                .map(|(log_degree, root)| ZqPlan::new(1 << log_degree, &q, &Self::words(root)))
                .collect(),
        }
    }

    /// `value`, below `2^(64 L)`, on `L` words.
    fn words(value: &UBig) -> [u64; L] {
        let mut words: [u64; L] = [0; L];
        words[..value.as_words().len()].copy_from_slice(value.as_words());
        words
    }

    /// The coefficients of the polynomial of degree `2^log_n` taking the residue `a[pos]` at
    /// the transform index `slot_indices[pos]`, a permutation of the `2^log_n` entries of `work`.
    fn intt(&self, log_n: usize, slot_indices: &[usize], a: &[u8], work: &mut [[u64; L]]) -> Vec<IBig> {
        for (pos, &index) in slot_indices.iter().enumerate() {
            work[index] = Self::words(&GBFVResidues::<&[u8]>::read_residue(a, pos, L));
        }
        self.transforms[log_n].zq_intt(work);
        work.iter().map(|words| IBig::from(UBig::from_words(words))).collect()
    }

    /// Writes to `res[pos]` the value at the transform index `slot_indices[pos]` of the
    /// polynomial of degree `2^log_n` with the coefficients `values`, each below the modulus,
    /// one per entry of `work`.
    fn ntt(&self, log_n: usize, slot_indices: &[usize], res: &mut [u8], values: &[IBig], modulus: &IBig, work: &mut [[u64; L]]) {
        for (words, value) in work.iter_mut().zip(values) {
            *words = Self::words(&value.rem_euclid(modulus));
        }
        self.transforms[log_n].zq_ntt(work);
        for (pos, &index) in slot_indices.iter().enumerate() {
            GBFVResidues::<&[u8]>::write_residue(res, pos, L, &UBig::from_words(&work[index]));
        }
    }
}

/// [`WordPlans`] at the word count of a modulus.
enum Transforms {
    W1(WordPlans<1>),
    W2(WordPlans<2>),
    W3(WordPlans<3>),
    W4(WordPlans<4>),
}

/// Runs `$body` on the [`WordPlans`] of `$transforms`, bound to `$plans`.
macro_rules! with_word_plans {
    ($transforms:expr, $plans:ident => $body:expr) => {
        match $transforms {
            Transforms::W1($plans) => $body,
            Transforms::W2($plans) => $body,
            Transforms::W3($plans) => $body,
            Transforms::W4($plans) => $body,
        }
    };
}

/// The transform and the slot map of every degree up to an encoder's, by `log2(degree)`.
pub struct GBFVEncodingPlans {
    transforms: Transforms,
    slot_indices: Vec<Vec<usize>>,
    limbs: usize,
    modulus: IBig,
}

impl GBFVEncodingPlans {
    /// Builds the plans for the modulus `q` and `roots[d]`, the root of degree `2^d`.
    ///
    /// # Panics
    ///
    /// On a modulus of `2^256` or more, and as [`ZqPlan`] does.
    pub fn new(q: &UBig, roots: &[UBig]) -> Self {
        let limbs: usize = GBFVResidues::<&[u8]>::residue_limbs(q);
        let transforms: Transforms = match limbs {
            1 => Transforms::W1(WordPlans::new(q, roots)),
            2 => Transforms::W2(WordPlans::new(q, roots)),
            3 => Transforms::W3(WordPlans::new(q, roots)),
            4 => Transforms::W4(WordPlans::new(q, roots)),
            limbs => panic!("a modulus of {limbs} words, the encoding serves 1 to {MAX_RESIDUE_WORDS}"),
        };
        Self {
            transforms,
            slot_indices: (0..roots.len()).map(slot_ntt_indices).collect(),
            limbs,
            modulus: IBig::from(q.clone()),
        }
    }

    /// Words of the workspace [`Self::encode_slots`] and [`Self::decode_slots`] take at degree
    /// `n`: one residue per coefficient.
    pub fn tmp_words(&self, n: usize) -> usize {
        n.checked_mul(self.limbs)
            .expect("gbfv encoding: workspace size overflows usize")
    }

    /// Writes to `res` the coefficients of the polynomial taking the slot values `a`, in the
    /// workspace `tmp` of at least [`Self::tmp_words`] words. Each residue of `a` lies in
    /// `[0, q)`, a caller obligation.
    ///
    /// # Panics
    ///
    /// When the degree of `res` is not one of the plans', `a` holds fewer residues than that
    /// degree or `tmp` fewer than [`Self::tmp_words`] words.
    pub fn encode_slots<D: HostDataMut>(&self, res: &mut VecZnx<D, i64>, base2k: usize, a: &[u8], tmp: &mut [u64]) {
        let n: usize = res.n();
        let tmp: &mut [u64] = self.workspace(n, a.len(), tmp);
        let log_n: usize = n.trailing_zeros() as usize;
        let slot_indices: &[usize] = &self.slot_indices[log_n];
        let mut values: Vec<IBig> =
            with_word_plans!(&self.transforms, plans => plans.intt(log_n, slot_indices, a, bytemuck::cast_slice_mut(tmp)));
        write_column(res, base2k, &mut values);
    }

    /// Writes to `res` the slot values of the polynomial `a`, in the workspace `tmp` of at least
    /// [`Self::tmp_words`] words.
    ///
    /// # Panics
    ///
    /// When the degree of `a` is not one of the plans', `res` holds fewer residues than that
    /// degree or `tmp` fewer than [`Self::tmp_words`] words.
    pub fn decode_slots<D: HostDataRef>(&self, res: &mut [u8], a: &VecZnx<D, i64>, base2k: usize, tmp: &mut [u64]) {
        let n: usize = a.n();
        let tmp: &mut [u64] = self.workspace(n, res.len(), tmp);
        let log_n: usize = n.trailing_zeros() as usize;
        let slot_indices: &[usize] = &self.slot_indices[log_n];
        let column: Vec<IBig> = read_column(a, base2k);
        with_word_plans!(&self.transforms, plans => plans.ntt(log_n, slot_indices, res, &column, &self.modulus, bytemuck::cast_slice_mut(tmp)));
    }

    /// The entry checks of a transform at degree `n` over `residues` bytes of slot values: the
    /// first [`Self::tmp_words`] words of `tmp`.
    fn workspace<'a>(&self, n: usize, residues: usize, tmp: &'a mut [u64]) -> &'a mut [u64] {
        assert!(
            n.is_power_of_two() && (n.trailing_zeros() as usize) < self.slot_indices.len(),
            "gbfv encoding: degree outside the plans"
        );
        let words: usize = self.tmp_words(n);
        assert!(
            residues / size_of::<u64>() >= words,
            "gbfv encoding: fewer residues than the degree"
        );
        assert!(tmp.len() >= words, "gbfv encoding: workspace shorter than its query");
        &mut tmp[..words]
    }
}

/// Instantiates the GBFV encoder for a backend, on the transform of
/// [`GBFVEncodingPlans`](crate::gbfv_encoding::GBFVEncodingPlans).
#[macro_export]
macro_rules! impl_gbfv_encoding {
    ($be:ty) => {
        unsafe impl ::poulpy_gbfv::oep::GBFVEncodingImpl for $be {
            type Plans = $crate::gbfv_encoding::GBFVEncodingPlans;

            fn gbfv_encoding_plans_create(
                _module: &::poulpy_hal::layouts::Module<$be>,
                q: &$crate::__private::dashu_int::UBig,
                roots: &[$crate::__private::dashu_int::UBig],
            ) -> Self::Plans {
                $crate::gbfv_encoding::GBFVEncodingPlans::new(q, roots)
            }

            fn gbfv_encoding_with_plan_tmp_bytes(
                _module: &::poulpy_hal::layouts::Module<$be>,
                n: usize,
                plans: &Self::Plans,
            ) -> usize {
                plans
                    .tmp_words(n)
                    .checked_mul(::std::mem::size_of::<u64>())
                    .expect("gbfv encoding: workspace size overflows usize")
            }

            fn gbfv_encode_slots_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::Plans,
                res: &mut ::poulpy_core::layouts::GLWEBackendMut<'_, $be>,
                a: &::poulpy_gbfv::layouts::GBFVResiduesBackendRef<'_, $be>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(res).as_usize();
                let n: usize = ::poulpy_core::layouts::LWEInfos::n(res).as_usize();
                let (tmp, _) = $crate::hal_defaults::take_host_typed::<$be, u64>(scratch.borrow(), plans.tmp_words(n));
                plans.encode_slots(res.data_mut(), base2k, a.data(), tmp);
            }

            fn gbfv_decode_slots_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::Plans,
                res: &mut ::poulpy_gbfv::layouts::GBFVResiduesBackendMut<'_, $be>,
                a: &::poulpy_core::layouts::GLWEBackendRef<'_, $be>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(a).as_usize();
                let n: usize = ::poulpy_core::layouts::LWEInfos::n(a).as_usize();
                let (tmp, _) = $crate::hal_defaults::take_host_typed::<$be, u64>(scratch.borrow(), plans.tmp_words(n));
                plans.decode_slots(res.data_mut(), a.data(), base2k, tmp);
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use dashu_int::{fast_div::ConstDivisor, ops::BitTest};
    use poulpy_hal::{AlignedBuf, alloc_aligned};

    use super::*;

    fn host_poly(n: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
        host_columns(n, 1, size)
    }

    fn host_columns(n: usize, cols: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
        VecZnx::from_data(
            alloc_aligned::<u8>(VecZnx::<AlignedBuf, i64>::bytes_of(n, cols, size)),
            n,
            cols,
            size,
        )
    }

    /// Writes the single value `value` into a one-coefficient polynomial and reads it back.
    fn round_trip(value: IBig, base2k: usize, size: usize) -> IBig {
        let mut poly = host_poly(1, size);
        write_column(&mut poly, base2k, &mut [value]);
        read_column(&poly, base2k).remove(0)
    }

    const VALUES: [i128; 9] = [
        0,
        1,
        -1,
        (1 << 16) - 1,
        1 << 16,
        -(1 << 16),
        12_345_678_901_234_567_890_123,
        -98_765_432_109_876_543_210_987,
        (1 << 100) - 1,
    ];

    /// Each width holds every value of `VALUES`.
    const SHAPES: [(usize, usize); 3] = [(17, 8), (50, 3), (13, 10)];

    #[test]
    #[should_panic(expected = "gbfv encoding: fewer residues than the degree")]
    fn short_residues_are_refused() {
        let plans = GBFVEncodingPlans::new(&UBig::from(17u8), &[UBig::from(16u8), UBig::from(4u8)]);
        plans.encode_slots(&mut host_poly(2, 1), 4, &[0; 8], &mut [0; 2]);
    }

    #[test]
    fn digits_match_the_hal_codec() {
        for (base2k, size) in SHAPES {
            let mut expected = host_poly(VALUES.len(), size);
            expected.encode_vec_i128(base2k, 0, base2k * size, &VALUES);
            let mut got = host_poly(VALUES.len(), size);
            let mut values: Vec<IBig> = VALUES.iter().map(|&value| IBig::from(value)).collect();
            write_column(&mut got, base2k, &mut values);
            for limb in 0..size {
                assert_eq!(got.at(0, limb), expected.at(0, limb), "base2k={base2k}, limb={limb}");
            }
        }
    }

    #[test]
    fn values_match_the_hal_codec() {
        for (base2k, size) in SHAPES {
            let mut poly = host_poly(VALUES.len(), size);
            poly.encode_vec_i128(base2k, 0, base2k * size, &VALUES);
            let mut expected = vec![0i128; VALUES.len()];
            poly.decode_vec_i128(base2k, 0, base2k * size, &mut expected);
            let got: Vec<IBig> = read_column(&poly, base2k);
            for (got, value) in got.iter().zip(&expected) {
                assert_eq!(*got, IBig::from(*value), "base2k={base2k}");
            }
        }
    }

    #[test]
    fn values_wider_than_i128_round_trip() {
        let wide: IBig = (IBig::ONE << 186) - IBig::ONE;
        for value in [wide.clone(), -wide] {
            assert_eq!(round_trip(value.clone(), 50, 4), value);
        }
    }

    #[test]
    fn the_digit_window_bounds_exact_values() {
        for (base2k, size) in [(2, 12), (17, 3)] {
            let width: usize = base2k * size;
            let round_trip = |value: IBig| round_trip(value, base2k, size);
            // The largest and smallest values of `size` balanced digits: every digit at
            // its bound.
            let repunit: IBig = ((IBig::ONE << width) - IBig::ONE) / ((IBig::ONE << base2k) - IBig::ONE);
            let max: IBig = ((IBig::ONE << (base2k - 1)) - IBig::ONE) * &repunit;
            let min: IBig = -(IBig::ONE << (base2k - 1)) * &repunit;
            assert_eq!(round_trip(max.clone()), max);
            assert_eq!(round_trip(min.clone()), min);
            assert_eq!(round_trip(&max + IBig::ONE), min);
            assert_eq!(round_trip(IBig::ONE << width), IBig::ZERO);
            // The bound the documentation and `plaintext_min_k` rely on.
            let quarter: IBig = IBig::ONE << (width - 2);
            assert_eq!(round_trip(quarter.clone()), quarter);
            assert_eq!(round_trip(-&quarter), -&quarter);
        }
    }

    #[test]
    fn residues_need_two_bits_above_the_modulus() {
        // The worst modulus of 186 bits: its largest residue sits at the top of the bit
        // length, past the window of 187 bits of balanced digits.
        let top: IBig = (IBig::ONE << 186) - IBig::from(2);
        let round_trip = |base2k: usize, size: usize| round_trip(top.clone(), base2k, size);
        assert_ne!(round_trip(17, 11), top, "187 bits");
        assert_eq!(round_trip(47, 4), top, "188 bits");
        assert_eq!(round_trip(2, 94), top, "188 bits");
    }

    #[test]
    fn reading_accepts_non_canonical_digits() {
        let (base2k, size): (usize, usize) = (17, 2);
        let mut poly = host_poly(1, size);
        poly.at_mut(0, 0)[0] = 3;
        poly.at_mut(0, 1)[0] = 1 << 40;
        let expected: IBig = (IBig::from(3) << base2k) + (IBig::ONE << 40);
        assert_eq!(read_column(&poly, base2k), vec![expected]);
    }

    #[test]
    fn a_write_overwrites_every_limb_of_its_column_only() {
        let (base2k, size): (usize, usize) = (17, 3);
        let mut poly = host_columns(2, 2, size);
        for col in 0..2 {
            for limb in 0..size {
                poly.at_mut(col, limb).fill(0x5A5A);
            }
        }
        write_column(&mut poly, base2k, &mut [IBig::ONE, -IBig::ONE]);
        assert_eq!(read_column(&poly, base2k), vec![IBig::ONE, -IBig::ONE]);
        assert!((0..size).all(|limb| poly.at(1, limb) == [0x5A5A, 0x5A5A]));
    }

    /// `p = 17 = 1 mod 16` serves the degrees 1 to 8.
    const P: u32 = 17;
    const LOG_N_MAX: usize = 3;

    /// Exponents `e` of the moduli `17^e` of the slot-map tests with their word counts, one
    /// per transform instance, each two- and four-word instance at both ends of its width:
    /// 17, 66, 127, 164, 193 and 254 bits.
    const WORD_COUNTS: [(usize, usize); 6] = [(4, 1), (16, 2), (31, 2), (40, 3), (47, 4), (62, 4)];

    /// `q = 17^e` and the root `roots[d]` of degree `2^d` for `d <= LOG_N_MAX`, with
    /// `roots[d]^(2^d) = -1 mod q`: powers of `x = 3^(17^(e - 1))`, of order 16 as `3`
    /// generates `(Z/17)^*`.
    fn modulus_and_roots(e: usize, words: usize) -> (UBig, Vec<UBig>) {
        let q: UBig = UBig::from(P).pow(e);
        assert_eq!(q.bit_len().div_ceil(64), words, "17^{e} is not on {words} words");
        let ring: ConstDivisor = ConstDivisor::new(q.clone());
        let x = ring.reduce(UBig::from(3u8)).pow(&UBig::from(P).pow(e - 1));
        let roots: Vec<UBig> = (0..=LOG_N_MAX).map(|d| x.pow(&UBig::from(8usize >> d)).residue()).collect();
        assert_eq!(roots[0], &q - UBig::ONE);
        (q, roots)
    }

    /// The slot map of the encoding, from its definition: slot `pos = 2 i + j` of the polynomial
    /// `coeffs` of degree `n` is its value at `psi^((-1)^j 5^i mod 2n)` modulo `q`.
    fn slots(coeffs: &[IBig], psi: &UBig, q: &UBig) -> Vec<UBig> {
        let n: usize = coeffs.len();
        let q_signed: IBig = IBig::from(q.clone());
        (0..n)
            .map(|pos| {
                let power: usize = (0..pos / 2).fold(1, |power, _| power * 5 % (2 * n));
                let exponent: usize = if pos.is_multiple_of(2) { power } else { 2 * n - power };
                let point: UBig = (0..exponent).fold(UBig::ONE, |acc, _| acc * psi % q);
                coeffs.iter().rev().fold(UBig::ZERO, |acc, c| {
                    let c: UBig = c.rem_euclid(&q_signed);
                    (acc * &point + c) % q
                })
            })
            .collect()
    }

    /// The integer of coefficient `index` of column 0 of `a`: `sum_l a[l] 2^(base2k (size - 1 - l))`.
    fn coefficient(a: &VecZnx<AlignedBuf, i64>, base2k: usize, index: usize) -> IBig {
        let size: usize = a.size();
        (0..size).fold(IBig::ZERO, |sum, limb| {
            sum + (IBig::from(a.at(0, limb)[index]) << (base2k * (size - 1 - limb)))
        })
    }

    /// Residue `pos` of `bytes`, `words` little-endian 64-bit words.
    fn residue(bytes: &[u8], words: usize, pos: usize) -> UBig {
        UBig::from_le_bytes(&bytes[pos * words * 8..(pos + 1) * words * 8])
    }

    /// The radices of the slot-map tests, each with as many limbs as `bits + 2` asks.
    const SLOT_BASE2K: [usize; 2] = [17, 50];

    #[test]
    fn encode_slots_is_the_inverse_slot_map_at_every_word_count() {
        for (e, words) in WORD_COUNTS {
            let (q, roots) = modulus_and_roots(e, words);
            let plans = GBFVEncodingPlans::new(&q, &roots);
            for (log_n, psi) in roots.iter().enumerate() {
                let n: usize = 1 << log_n;
                let values: Vec<UBig> = (0..n)
                    .map(|pos| match pos % 4 {
                        0 => &q - UBig::ONE,
                        1 => UBig::ZERO,
                        2 => &q / UBig::from(3u8) + UBig::from(pos),
                        _ => (&q - UBig::ONE) >> pos,
                    })
                    .collect();
                let mut residues: Vec<u8> = vec![0; n * words * 8];
                for (pos, value) in values.iter().enumerate() {
                    let le = value.to_le_bytes();
                    residues[pos * words * 8..pos * words * 8 + le.len()].copy_from_slice(&le);
                }
                for base2k in SLOT_BASE2K {
                    let mut poly = host_poly(n, (q.bit_len() + 2).div_ceil(base2k));
                    for limb in 0..poly.size() {
                        poly.at_mut(0, limb).fill(0x5A5A);
                    }
                    plans.encode_slots(&mut poly, base2k, &residues, &mut vec![0; plans.tmp_words(n)]);
                    let coeffs: Vec<IBig> = (0..n).map(|index| coefficient(&poly, base2k, index)).collect();
                    assert_eq!(slots(&coeffs, psi, &q), values, "17^{e}, n={n}, base2k={base2k}");
                }
            }
        }
    }

    #[test]
    fn decode_slots_is_the_slot_map_at_every_word_count() {
        for (e, words) in WORD_COUNTS {
            let (q, roots) = modulus_and_roots(e, words);
            let plans = GBFVEncodingPlans::new(&q, &roots);
            for (log_n, psi) in roots.iter().enumerate() {
                let n: usize = 1 << log_n;
                for base2k in SLOT_BASE2K {
                    // Balanced digits of every limb, so that the coefficients exceed `q` in both signs.
                    let mut poly = host_poly(n, (q.bit_len() + 2).div_ceil(base2k));
                    let mut state: u64 = ((e * 64 + log_n) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    for limb in 0..poly.size() {
                        for digit in poly.at_mut(0, limb) {
                            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                            *digit = (state as i64) >> (64 - base2k);
                        }
                    }
                    let coeffs: Vec<IBig> = (0..n).map(|index| coefficient(&poly, base2k, index)).collect();
                    let mut residues: Vec<u8> = vec![0xA5; n * words * 8];
                    plans.decode_slots(&mut residues, &poly, base2k, &mut vec![0; plans.tmp_words(n)]);
                    let got: Vec<UBig> = (0..n).map(|pos| residue(&residues, words, pos)).collect();
                    assert_eq!(got, slots(&coeffs, psi, &q), "17^{e}, n={n}, base2k={base2k}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "a modulus of 5 words, the encoding serves 1 to 4")]
    fn moduli_above_four_words_are_refused() {
        GBFVEncodingPlans::new(&UBig::from(P).pow(63), &[]);
    }
}
