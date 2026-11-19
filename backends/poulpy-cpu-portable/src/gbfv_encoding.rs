//! CPU implementation of the GBFV encoding extension point.
//!
//! The working format is the fixed residue format, so the hooks run the host transform of
//! [`ZqPlan`] on `UBig` values and carve nothing from the arena. A backend instantiates the
//! encoder with [`impl_gbfv_encoding!`](crate::impl_gbfv_encoding).

use dashu_int::{IBig, UBig};
use poulpy_gbfv::layouts::{read_residue, reduce, residue_limbs, write_residue};
use poulpy_hal::{
    api::{ZqINTT, ZqNTT, ZqNew},
    bit_reverse,
    layouts::{HostDataMut, HostDataRef, VecZnx, ZnxView, ZnxViewMut},
};

use crate::kernels::zq::ZqPlan;

/// Writes `value` as coefficient `index` of column `col` of `res`, in balanced digits, on every
/// limb.
pub(crate) fn write_coeff<D: HostDataMut>(res: &mut VecZnx<D, i64>, col: usize, base2k: usize, index: usize, value: IBig) {
    let size: usize = res.size();
    // Balanced digits are unique modulo `2^(base2k * size)`, the encoded width.
    let mut rest: UBig = reduce(&value, &(UBig::ONE << (base2k * size)));
    let mask: UBig = UBig::from((1u64 << base2k) - 1);
    let half: u64 = 1 << (base2k - 1);
    let mut carry: u64 = 0;
    for limb in (0..size).rev() {
        let low: u64 = u64::try_from(&rest & &mask).expect("a digit fits a word");
        rest >>= base2k;
        let sum: u64 = low + carry;
        carry = u64::from(sum >= half);
        res.at_mut(col, limb)[index] = (i128::from(sum) - (i128::from(carry) << base2k)) as i64;
    }
}

/// Reads coefficient `index` of column `col` of `a` as a signed integer. The digits need not
/// be canonical.
pub(crate) fn read_coeff<D: HostDataRef>(a: &VecZnx<D, i64>, col: usize, base2k: usize, index: usize) -> IBig {
    (0..a.size()).fold(IBig::ZERO, |value, limb| {
        (value << base2k) + IBig::from(a.at(col, limb)[index])
    })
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

/// The transform and the slot map of every degree up to an encoder's, by `log2(degree)`.
pub struct GBFVEncodingPlans {
    transforms: Vec<ZqPlan<UBig>>,
    slot_indices: Vec<Vec<usize>>,
    limbs: usize,
    modulus: UBig,
}

impl GBFVEncodingPlans {
    /// Builds the plans for the modulus `q` and `roots[d]`, the root of degree `2^d`.
    pub fn new(q: &UBig, roots: &[UBig]) -> Self {
        Self {
            transforms: roots
                .iter()
                .enumerate()
                .map(|(log_degree, root)| ZqPlan::new(1 << log_degree, q, root))
                .collect(),
            slot_indices: (0..roots.len()).map(slot_ntt_indices).collect(),
            limbs: residue_limbs(q),
            modulus: q.clone(),
        }
    }

    /// Writes to `res` the coefficients of the polynomial taking the slot values `a`.
    pub fn encode_slots<D: HostDataMut>(&self, res: &mut VecZnx<D, i64>, base2k: usize, a: &[u8]) {
        let n: usize = res.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = vec![UBig::ZERO; n];
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            work[index] = read_residue(a, pos, self.limbs);
        }
        self.transforms[log_n].zq_intt(&mut work);
        for (index, value) in work.into_iter().enumerate() {
            write_coeff(res, 0, base2k, index, IBig::from(value));
        }
    }

    /// Writes to `res` the slot values of the polynomial `a`.
    pub fn decode_slots<D: HostDataRef>(&self, res: &mut [u8], a: &VecZnx<D, i64>, base2k: usize) {
        let n: usize = a.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = (0..n)
            .map(|index| reduce(&read_coeff(a, 0, base2k, index), &self.modulus))
            .collect();
        self.transforms[log_n].zq_ntt(&mut work);
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            write_residue(res, pos, self.limbs, &work[index]);
        }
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
                q: &::dashu_int::UBig,
                roots: &[::dashu_int::UBig],
            ) -> Self::Plans {
                $crate::gbfv_encoding::GBFVEncodingPlans::new(q, roots)
            }

            fn gbfv_encoding_with_plan_tmp_bytes(
                _module: &::poulpy_hal::layouts::Module<$be>,
                _n: usize,
                _plans: &Self::Plans,
            ) -> usize {
                0
            }

            fn gbfv_encode_slots_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::Plans,
                res: &mut ::poulpy_core::layouts::GLWEBackendMut<'_, $be>,
                a: &::poulpy_gbfv::layouts::GBFVResiduesBackendRef<'_, $be>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(res).as_usize();
                plans.encode_slots(res.data_mut(), base2k, a.data);
            }

            fn gbfv_decode_slots_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::Plans,
                res: &mut ::poulpy_gbfv::layouts::GBFVResiduesBackendMut<'_, $be>,
                a: &::poulpy_core::layouts::GLWEBackendRef<'_, $be>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(a).as_usize();
                plans.decode_slots(&mut *res.data, a.data(), base2k);
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use poulpy_hal::{AlignedBuf, alloc_aligned};

    use super::*;

    fn host_poly(n: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
        VecZnx::from_data(
            alloc_aligned::<u8>(VecZnx::<AlignedBuf, i64>::bytes_of(n, 1, size)),
            n,
            1,
            size,
        )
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
    fn digits_match_the_hal_codec() {
        for (base2k, size) in SHAPES {
            let mut expected = host_poly(VALUES.len(), size);
            expected.encode_vec_i128(base2k, 0, base2k * size, &VALUES);
            let mut got = host_poly(VALUES.len(), size);
            for (index, &value) in VALUES.iter().enumerate() {
                write_coeff(&mut got, 0, base2k, index, IBig::from(value));
            }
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
            for (index, value) in expected.iter().enumerate() {
                assert_eq!(read_coeff(&poly, 0, base2k, index), IBig::from(*value), "base2k={base2k}");
            }
        }
    }

    #[test]
    fn values_wider_than_i128_round_trip() {
        let wide: IBig = (IBig::ONE << 186) - IBig::ONE;
        for value in [wide.clone(), -wide] {
            let mut poly = host_poly(1, 4);
            write_coeff(&mut poly, 0, 50, 0, value.clone());
            assert_eq!(read_coeff(&poly, 0, 50, 0), value);
        }
    }

    #[test]
    fn the_digit_window_bounds_exact_values() {
        for (base2k, size) in [(2, 12), (17, 3)] {
            let width: usize = base2k * size;
            let round_trip = |value: IBig| {
                let mut poly = host_poly(1, size);
                write_coeff(&mut poly, 0, base2k, 0, value);
                read_coeff(&poly, 0, base2k, 0)
            };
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
        let round_trip = |base2k: usize, size: usize| {
            let mut poly = host_poly(1, size);
            write_coeff(&mut poly, 0, base2k, 0, top.clone());
            read_coeff(&poly, 0, base2k, 0)
        };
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
        assert_eq!(read_coeff(&poly, 0, base2k, 0), expected);
    }

    #[test]
    fn a_write_overwrites_every_limb_of_its_coefficient_only() {
        let (base2k, size): (usize, usize) = (17, 3);
        let mut poly = host_poly(2, size);
        for limb in 0..size {
            poly.at_mut(0, limb).fill(0x5A5A);
        }
        write_coeff(&mut poly, 0, base2k, 0, IBig::ONE);
        assert_eq!(read_coeff(&poly, 0, base2k, 0), IBig::ONE);
        assert!((0..size).all(|limb| poly.at(0, limb)[1] == 0x5A5A));
    }
}
