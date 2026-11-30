//! The GBFV encoding extension point over [`ZqOracle`], and the reference GBFV encryption,
//! which runs on the oracle's independent core operations.
//!
//! The hooks read and write the fixed residue format through the oracle's own codec,
//! [`ResidueCodec`], and work on heap temporaries, reporting a query of 0.

use std::ops::Range;

use dashu_int::{
    IBig, UBig,
    ops::{BitTest, DivEuclid, RemEuclid},
};
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, LWEInfos};
use poulpy_gbfv::{
    layouts::{GBFVResiduesBackendMut, GBFVResiduesBackendRef},
    oep::GBFVEncodingImpl,
};
use poulpy_hal::{
    api::{ZqINTT, ZqNTT, ZqNew},
    layouts::{HostDataMut, HostDataRef, Module, ScratchArena, VecZnx, ZnxView, ZnxViewMut},
};

use crate::{FFT64Oracle, NTT4x30Oracle, ZqOracle};

/// The fixed residue format of the encoding hooks, from its definition: residue `index` is
/// `limbs` little-endian 64-bit words from byte `index * limbs * 8`, with
/// `limbs = ceil(bits(q) / 64)` for the modulus `q`.
struct ResidueCodec {
    limbs: usize,
}

impl ResidueCodec {
    fn of(q: &UBig) -> Self {
        Self {
            limbs: q.bit_len().div_ceil(64),
        }
    }

    fn residue(&self, index: usize) -> Range<usize> {
        let width: usize = self.limbs * 8;
        index * width..(index + 1) * width
    }

    fn read(&self, bytes: &[u8], index: usize) -> UBig {
        UBig::from_le_bytes(&bytes[self.residue(index)])
    }

    fn write(&self, bytes: &mut [u8], index: usize, value: &UBig) {
        let residue: &mut [u8] = &mut bytes[self.residue(index)];
        let le: Box<[u8]> = value.to_le_bytes();
        residue[..le.len()].copy_from_slice(&le);
        residue[le.len()..].fill(0);
    }
}

/// Writes `value` modulo `2^(base2k * size)` as coefficient `index` of column `col` of `res`, in
/// balanced digits, dividing out one digit per limb from the least significant.
fn write_coeff<D: HostDataMut>(res: &mut VecZnx<D, i64>, col: usize, base2k: usize, index: usize, value: &IBig) {
    let half: IBig = IBig::ONE << (base2k - 1);
    let base: IBig = IBig::ONE << base2k;
    let mut rest: IBig = value.clone();
    for limb in (0..res.size()).rev() {
        let digit: IBig = IBig::from((&rest + &half).rem_euclid(&base)) - &half;
        rest = (rest - &digit) / &base;
        res.at_mut(col, limb)[index] = i64::try_from(digit).expect("a digit fits a word");
    }
}

/// The integer `sum_l a[l] 2^(base2k (size - 1 - l))` at coefficient `index` of column `col`.
fn read_coeff<D: HostDataRef>(a: &VecZnx<D, i64>, col: usize, base2k: usize, index: usize) -> IBig {
    let size: usize = a.size();
    (0..size).fold(IBig::ZERO, |sum, limb| {
        sum + (IBig::from(a.at(col, limb)[index]) << (base2k * (size - 1 - limb)))
    })
}

/// The exponent `e(pos) = (-1)^j 5^i mod 2n` of slot position `pos = 2 i + j`.
fn slot_exponent(n: usize, pos: usize) -> usize {
    let power: usize = (0..pos / 2).fold(1, |power, _| power * 5 % (2 * n));
    if pos.is_multiple_of(2) { power } else { 2 * n - power }
}

/// For every slot position, the output index `r` of the transform of [`ZqNTT`], which holds
/// the value at `psi^(2 rev_n(r) + 1)`, found by scanning for the exponent of that slot.
fn slot_indices(log_n: usize) -> Vec<usize> {
    let n: usize = 1 << log_n;
    let rev = |r: usize| (0..log_n).fold(0, |acc, bit| (acc << 1) | ((r >> bit) & 1));
    (0..n)
        .map(|pos| {
            let e: usize = slot_exponent(n, pos);
            (0..n)
                .find(|&r| 2 * rev(r) + 1 == e)
                .expect("an odd exponent below 2n is an output")
        })
        .collect()
}

/// The transform and the slot map of every degree up to an encoder's, by `log2(degree)`.
pub struct GBFVEncodingPlans {
    transforms: Vec<ZqOracle>,
    slot_indices: Vec<Vec<usize>>,
    codec: ResidueCodec,
    modulus: IBig,
}

impl GBFVEncodingPlans {
    fn new(q: &UBig, roots: &[UBig]) -> Self {
        Self {
            transforms: roots
                .iter()
                .enumerate()
                .map(|(log_degree, root)| ZqOracle::new(1 << log_degree, q, root))
                .collect(),
            slot_indices: (0..roots.len()).map(slot_indices).collect(),
            codec: ResidueCodec::of(q),
            modulus: IBig::from(q.clone()),
        }
    }

    fn encode_slots<D: HostDataMut>(&self, res: &mut VecZnx<D, i64>, base2k: usize, a: &[u8]) {
        let n: usize = res.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = vec![UBig::ZERO; n];
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            work[index] = self.codec.read(a, pos);
        }
        self.transforms[log_n].zq_intt(&mut work);
        for (index, value) in work.into_iter().enumerate() {
            write_coeff(res, 0, base2k, index, &IBig::from(value));
        }
    }

    fn decode_slots<D: HostDataRef>(&self, res: &mut [u8], a: &VecZnx<D, i64>, base2k: usize) {
        let n: usize = a.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = (0..n)
            .map(|index| read_coeff(a, 0, base2k, index).rem_euclid(&self.modulus))
            .collect();
        self.transforms[log_n].zq_ntt(&mut work);
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            self.codec.write(res, pos, &work[index]);
        }
    }
}

macro_rules! impl_oracle_gbfv_encoding {
    ($be:ty) => {
        unsafe impl GBFVEncodingImpl for $be {
            type Plans = GBFVEncodingPlans;

            fn gbfv_encoding_plans_create(_module: &Module<$be>, q: &UBig, roots: &[UBig]) -> Self::Plans {
                GBFVEncodingPlans::new(q, roots)
            }

            fn gbfv_encoding_with_plan_tmp_bytes(_module: &Module<$be>, _n: usize, _plans: &Self::Plans) -> usize {
                0
            }

            fn gbfv_encode_slots_with_plan(
                _module: &Module<$be>,
                plans: &Self::Plans,
                res: &mut GLWEBackendMut<'_, $be>,
                a: &GBFVResiduesBackendRef<'_, $be>,
                _scratch: &mut ScratchArena<'_, $be>,
            ) {
                let base2k: usize = res.base2k().as_usize();
                plans.encode_slots(res.data_mut(), base2k, a.data());
            }

            fn gbfv_decode_slots_with_plan(
                _module: &Module<$be>,
                plans: &Self::Plans,
                res: &mut GBFVResiduesBackendMut<'_, $be>,
                a: &GLWEBackendRef<'_, $be>,
                _scratch: &mut ScratchArena<'_, $be>,
            ) {
                let base2k: usize = a.base2k().as_usize();
                plans.decode_slots(res.data_mut(), a.data(), base2k);
            }
        }
    };
}

/// `rnd(num / den)` for `den > 0`, the nearest integer with ties to the even one: the floor
/// quotient, plus one when twice the remainder passes the divisor, or meets it and the quotient
/// is odd.
fn round_div(num: &IBig, den: &IBig) -> IBig {
    let (quotient, remainder) = (num.div_euclid(den), IBig::from(num.rem_euclid(den)));
    let twice: IBig = remainder << 1;
    let odd: bool = (&quotient).rem_euclid(&IBig::from(2)) == UBig::ONE;
    if twice > *den || (twice == *den && odd) {
        quotient + IBig::ONE
    } else {
        quotient
    }
}

/// The plan of a grid `(1 / M) Z`: the modulus `M`.
pub struct GBFVGridPlan {
    modulus: IBig,
}

impl GBFVGridPlan {
    /// Rounds every coefficient of `a` to the grid into `res` at the precision `res_k`, as the
    /// contract of `gbfv_round_to_grid_with_plan` defines: for `X` reduced into `[0, 2^W)`, the
    /// multiple `y` of `1 / M` nearest to `X / 2^W`, ties to the even `y`, moved into
    /// `[-M/2, M/2)` by whole multiples of `M`, then `y / M` at `res_k` bits, below the unused
    /// low bits of `res`.
    fn round_to_grid<D: HostDataMut, E: HostDataRef>(
        &self,
        res: &mut VecZnx<D, i64>,
        res_base2k: usize,
        res_k: usize,
        a: &VecZnx<E, i64>,
        a_base2k: usize,
    ) {
        let m: &IBig = &self.modulus;
        let in_scale: IBig = IBig::ONE << (a_base2k * a.size());
        let out_scale: IBig = IBig::ONE << res_k;
        let low: IBig = IBig::ONE << (res_base2k * res.size() - res_k);
        for col in 0..a.cols() {
            for index in 0..a.n() {
                let x: IBig = IBig::from(read_coeff(a, col, a_base2k, index).rem_euclid(&in_scale));
                let mut y: IBig = round_div(&(m * x), &in_scale);
                y -= m * (&y).div_euclid(m);
                if IBig::from(2) * &y >= *m {
                    y -= m;
                }
                let value: IBig = round_div(&(y * &out_scale), m) * &low;
                write_coeff(res, col, res_base2k, index, &value);
            }
        }
    }
}

/// The grid rounding hook of an oracle type, on [`GBFVGridPlan`].
macro_rules! impl_oracle_gbfv_grid {
    ($be:ty) => {
        unsafe impl ::poulpy_gbfv::oep::GBFVGridImpl for $be {
            type GridPlan = GBFVGridPlan;

            fn gbfv_grid_plan_create(_module: &Module<$be>, m: &UBig) -> Self::GridPlan {
                GBFVGridPlan {
                    modulus: IBig::from(m.clone()),
                }
            }

            fn gbfv_round_to_grid_with_plan_tmp_bytes(_module: &Module<$be>, _n: usize, _plan: &Self::GridPlan) -> usize {
                0
            }

            fn gbfv_round_to_grid_with_plan(
                _module: &Module<$be>,
                plan: &Self::GridPlan,
                res: &mut GLWEBackendMut<'_, $be>,
                a: &GLWEBackendRef<'_, $be>,
                _scratch: &mut ScratchArena<'_, $be>,
            ) {
                let res_base2k: usize = res.base2k().as_usize();
                let res_k: usize = res.k().as_usize();
                let a_base2k: usize = a.base2k().as_usize();
                plan.round_to_grid(res.data_mut(), res_base2k, res_k, a.data(), a_base2k);
            }
        }
    };
}

/// The GBFV families of an oracle type: the encoding and grid rounding hooks and the
/// reference and derived families.
macro_rules! impl_oracle_gbfv {
    ($be:ty) => {
        impl_oracle_gbfv_encoding!($be);
        impl_oracle_gbfv_grid!($be);
        ::poulpy_gbfv::impl_gbfv_reference_full!($be);
    };
}

impl_oracle_gbfv!(FFT64Oracle);
impl_oracle_gbfv!(NTT4x30Oracle);
// The reference of the encryption parity suite, which copies the tested backend's draws.
impl_oracle_gbfv!(crate::test_suite::ControlledSamplingFFT64Oracle);

#[cfg(test)]
mod tests {
    use poulpy_hal::{
        AlignedBuf, alloc_aligned,
        layouts::{VecZnx, ZnxView, ZnxViewMut},
    };

    use super::*;

    /// The coefficient of `res`, one limb of `base2k` bits, after the rounding of `x` at 3 bits to
    /// the grid of `m` at `res_k` bits.
    fn rounded(m: u8, x: i64, base2k: usize, res_k: usize) -> i64 {
        let mut a: VecZnx<AlignedBuf, i64> = VecZnx::from_data(alloc_aligned::<u8>(8), 1, 1, 1);
        a.at_mut(0, 0)[0] = x;
        let mut res: VecZnx<AlignedBuf, i64> = VecZnx::from_data(alloc_aligned::<u8>(8), 1, 1, 1);
        GBFVGridPlan { modulus: IBig::from(m) }.round_to_grid(&mut res, base2k, res_k, &a, 3);
        res.at(0, 0)[0]
    }

    #[test]
    fn grid_rounding_ties_to_even() {
        // 1/2 at 3 bits, M = 5: 5/2 rounds to 2, the grid point 2/5, round(16 * 2/5) = 6 at
        // 4 bits, above one unused bit; half up would give 3 = -2 modulo 5, and -12.
        assert_eq!(rounded(5, 4, 5, 4), 12);
        // -1/2 and 1/2 are one point of the torus, read in [0, 1).
        assert_eq!(rounded(5, -4, 5, 4), 12);
        // M = 8: y = 1 and y = -3, then y 4 / 8 at 2 bits, 1/2 and -3/2, round to 0 and -2.
        assert_eq!(rounded(8, 1, 3, 2), 0);
        assert_eq!(rounded(8, -3, 3, 2), -4);
    }
}
