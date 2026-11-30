//! CPU implementation of the GBFV grid rounding hook.
//!
//! The rounding reads each column as signed integers, one limb slice at a time, rounds them with
//! `IBig` arithmetic and writes them back in balanced digits, carving nothing from the arena. A backend
//! instantiates it with [`impl_gbfv_grid!`](crate::impl_gbfv_grid).

use dashu_int::{
    IBig, UBig,
    ops::{BitTest, DivEuclid, RemEuclid},
};
use poulpy_hal::layouts::{HostDataMut, HostDataRef, VecZnx};

use crate::gbfv_encoding::{read_column, write_column};

/// The plan of a grid `(1 / M) Z`: the modulus `M`.
pub struct GBFVGridPlan {
    modulus: IBig,
}

impl GBFVGridPlan {
    /// The plan of the modulus `m`.
    pub fn new(m: &UBig) -> Self {
        Self {
            modulus: IBig::from(m.clone()),
        }
    }

    /// Writes to `res`, at the precision `res_k`, every coefficient of `a` rounded to the grid:
    /// `y = rnd(M X / 2^W)` for `X` reduced into `[0, 2^W)`, centred modulo `M`, then
    /// `rnd(y 2^res_k / M)`, rounding ties to even, as the contract of
    /// `gbfv_round_to_grid_with_plan` defines.
    ///
    /// # Panics
    ///
    /// When `res` and `a` differ in degree or column count, or `res_k` exceeds the width of
    /// `res`.
    pub fn round_to_grid<D: HostDataMut, E: HostDataRef>(
        &self,
        res: &mut VecZnx<D, i64>,
        res_base2k: usize,
        res_k: usize,
        a: &VecZnx<E, i64>,
        a_base2k: usize,
    ) {
        assert!(
            res.n() == a.n() && res.cols() == a.cols(),
            "gbfv grid: operand and result degrees or column counts differ"
        );
        assert!(
            res_k <= res_base2k * res.size(),
            "gbfv grid: precision exceeds the result's width"
        );
        let m: &IBig = &self.modulus;
        let in_scale: IBig = IBig::ONE << (a_base2k * a.size());
        let low_bits: usize = res_base2k * res.size() - res_k;
        for col in 0..a.cols() {
            let mut values: Vec<IBig> = read_column(a, col, a_base2k);
            for value in values.iter_mut() {
                let x: IBig = IBig::from((&*value).rem_euclid(&in_scale));
                let residue: IBig = IBig::from(Self::round_half_even(&(m * x), &in_scale).rem_euclid(m));
                let y: IBig = if (&residue << 1) >= *m { residue - m } else { residue };
                *value = Self::round_half_even(&(y << res_k), m) << low_bits;
            }
            write_column(res, col, res_base2k, &mut values);
        }
    }

    /// `num / den` rounded to the nearest integer, ties to the even one, for `den > 0`.
    fn round_half_even(num: &IBig, den: &IBig) -> IBig {
        let quotient: IBig = num.div_euclid(den);
        let twice_remainder: IBig = (num - &quotient * den) << 1;
        if twice_remainder > *den || (twice_remainder == *den && quotient.bit(0)) {
            quotient + IBig::ONE
        } else {
            quotient
        }
    }
}

/// Instantiates the GBFV grid rounding for a backend, on the kernel of
/// [`GBFVGridPlan`](crate::gbfv_grid::GBFVGridPlan).
#[macro_export]
macro_rules! impl_gbfv_grid {
    ($be:ty) => {
        unsafe impl ::poulpy_gbfv::oep::GBFVGridImpl for $be {
            type GridPlan = $crate::gbfv_grid::GBFVGridPlan;

            fn gbfv_grid_plan_create(
                _module: &::poulpy_hal::layouts::Module<$be>,
                m: &$crate::__private::dashu_int::UBig,
            ) -> Self::GridPlan {
                $crate::gbfv_grid::GBFVGridPlan::new(m)
            }

            fn gbfv_round_to_grid_with_plan_tmp_bytes(
                _module: &::poulpy_hal::layouts::Module<$be>,
                _n: usize,
                _plan: &Self::GridPlan,
            ) -> usize {
                0
            }

            fn gbfv_round_to_grid_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plan: &Self::GridPlan,
                res: &mut ::poulpy_core::layouts::GLWEBackendMut<'_, $be>,
                a: &::poulpy_core::layouts::GLWEBackendRef<'_, $be>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let res_base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(res).as_usize();
                let res_k: usize = ::poulpy_core::layouts::LWEInfos::k(res).as_usize();
                let a_base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(a).as_usize();
                plan.round_to_grid(res.data_mut(), res_base2k, res_k, a.data(), a_base2k);
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use poulpy_hal::{
        AlignedBuf, alloc_aligned,
        layouts::{ZnxView, ZnxViewMut},
    };

    use super::*;

    fn host(n: usize, cols: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
        VecZnx::from_data(
            alloc_aligned::<u8>(VecZnx::<AlignedBuf, i64>::bytes_of(n, cols, size)),
            n,
            cols,
            size,
        )
    }

    #[test]
    fn rounds_to_the_nearest_multiple_of_one_over_m() {
        // x = 3/8 at 3 bits, M = 5: round(15/8) = 2, so the grid point is 2/5, which at 10 bits
        // is round(2048/5) = 410 = 0b0110011010, balanced digits of 5 bits: 13, -6.
        let mut a = host(1, 1, 1);
        a.at_mut(0, 0)[0] = 3;
        let mut res = host(1, 1, 2);
        GBFVGridPlan::new(&UBig::from(5u8)).round_to_grid(&mut res, 5, 10, &a, 3);
        assert_eq!(read_column(&res, 0, 5), vec![IBig::from(410)]);
        assert_eq!((res.at(0, 0)[0], res.at(0, 1)[0]), (13, -6));
    }

    #[test]
    #[should_panic(expected = "gbfv grid: operand and result degrees or column counts differ")]
    fn other_shapes_are_refused() {
        GBFVGridPlan::new(&UBig::from(5u8)).round_to_grid(&mut host(2, 1, 2), 5, 10, &host(1, 1, 1), 3);
    }

    #[test]
    fn ties_round_to_even() {
        // x = 1/2 at 3 bits, M = 5: M x = 5/2 rounds to 2, so the grid point is 2/5, at 10 bits
        // round(2048/5) = 410; rounding half up would give 3 = -2 modulo 5 and -410.
        let mut a = host(1, 1, 1);
        a.at_mut(0, 0)[0] = 4;
        let mut res = host(1, 1, 2);
        GBFVGridPlan::new(&UBig::from(5u8)).round_to_grid(&mut res, 5, 10, &a, 3);
        assert_eq!(read_column(&res, 0, 5), vec![IBig::from(410)]);
        // x = 1/8, M = 8: y = 1, and y 2^2 / M = 1/2 rounds to 0 at 2 bits, half up to 1.
        a.at_mut(0, 0)[0] = 1;
        let mut res = host(1, 1, 1);
        GBFVGridPlan::new(&UBig::from(8u8)).round_to_grid(&mut res, 3, 2, &a, 3);
        assert_eq!(read_column(&res, 0, 3), vec![IBig::ZERO]);
        // y = -3: -3/2 rounds to -2, half up to -1; the low bit of res stays clear.
        a.at_mut(0, 0)[0] = -3;
        GBFVGridPlan::new(&UBig::from(8u8)).round_to_grid(&mut res, 3, 2, &a, 3);
        assert_eq!(read_column(&res, 0, 3), vec![IBig::from(-4)]);
    }

    #[test]
    fn the_input_is_read_modulo_its_width() {
        // -4 and 4 are the same point 1/2 of the torus at 3 bits, also with a carry past the top.
        let plan = GBFVGridPlan::new(&UBig::from(5u8));
        let mut a = host(1, 1, 1);
        let mut rounded = Vec::new();
        for x in [4, -4, 12] {
            a.at_mut(0, 0)[0] = x;
            let mut res = host(1, 1, 2);
            plan.round_to_grid(&mut res, 5, 10, &a, 3);
            rounded.push(read_column(&res, 0, 5));
        }
        assert!(rounded.iter().all(|r| *r == rounded[0]), "{rounded:?}");
    }
}
