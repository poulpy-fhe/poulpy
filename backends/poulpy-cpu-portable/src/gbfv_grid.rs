//! CPU implementation of the GBFV grid rounding hook.
//!
//! The rounding reads each column as signed integers, one limb slice at a time, rounds them with
//! `IBig` arithmetic and writes them back in balanced digits, carving nothing from the arena. A backend
//! instantiates it with [`impl_gbfv_grid!`](crate::impl_gbfv_grid).

use dashu_int::{
    IBig, UBig,
    ops::{DivEuclid, RemEuclid},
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
    /// `y = round(M X / 2^W)` centred modulo `M`, then `round(y 2^res_k / M)`, as the contract of
    /// `gbfv_round_to_grid_with_plan` defines.
    pub fn round_to_grid<D: HostDataMut, E: HostDataRef>(
        &self,
        res: &mut VecZnx<D, i64>,
        res_base2k: usize,
        res_k: usize,
        a: &VecZnx<E, i64>,
        a_base2k: usize,
    ) {
        let m: &IBig = &self.modulus;
        let in_width: usize = a_base2k * a.size();
        let in_scale: IBig = IBig::ONE << in_width;
        let in_half: IBig = IBig::ONE << (in_width - 1);
        let two_m: IBig = m << 1;
        let low_bits: usize = res_base2k * res.size() - res_k;
        for col in 0..a.cols() {
            let mut values: Vec<IBig> = read_column(a, col, a_base2k);
            for value in values.iter_mut() {
                let rounded: IBig = (m * &*value + &in_half).div_euclid(&in_scale);
                let residue: IBig = IBig::from(rounded.rem_euclid(m));
                let y: IBig = if (&residue << 1) >= *m { residue - m } else { residue };
                *value = ((y << (res_k + 1)) + m).div_euclid(&two_m) << low_bits;
            }
            write_column(res, col, res_base2k, &mut values);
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
}
