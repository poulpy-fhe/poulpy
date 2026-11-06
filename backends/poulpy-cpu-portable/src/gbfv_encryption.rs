//! CPU implementation of the GBFV encryption extension point.
//!
//! The hooks work on `IBig` coefficients: they read the digits of their input, compute the
//! product with the numerator of `1/t` or with `t` in `Z[X]/(X^N + 1)`, round, and write
//! digits back; decryption flattens through
//! [`GBFVPlaintextModulus::flatten`]. A backend instantiates them with
//! [`impl_gbfv_encryption!`](crate::impl_gbfv_encryption).

use dashu_int::{IBig, ops::DivEuclid};
use poulpy_gbfv::layouts::GBFVPlaintextModulus;
use poulpy_hal::layouts::{HostDataMut, HostDataRef, VecZnx};

use crate::gbfv_encoding::{read_coeff, write_coeff};

/// `a * b` in `Z[X]/(X^n + 1)`, each operand of a degree dividing `n` standing for its
/// embedding `X -> X^(n / degree)`.
fn negacyclic_mul(a: &[IBig], b: &[IBig], n: usize) -> Vec<IBig> {
    let (step_a, step_b): (usize, usize) = (n / a.len(), n / b.len());
    let mut res: Vec<IBig> = vec![IBig::ZERO; n];
    for (i, x) in a.iter().enumerate() {
        if *x == IBig::ZERO {
            continue;
        }
        for (j, y) in b.iter().enumerate() {
            let e: usize = i * step_a + j * step_b;
            if e < n {
                res[e] += x * y;
            } else {
                res[e - n] -= x * y;
            }
        }
    }
    res
}

/// The plaintext modulus `t`, the numerator `v` and the characteristic `c` of `1/t = v / c`.
pub struct GBFVPtxtModPlans {
    ptxt_mod: GBFVPlaintextModulus,
    t: Vec<IBig>,
    numerator: Vec<IBig>,
    characteristic: IBig,
}

impl GBFVPtxtModPlans {
    pub fn new(ptxt_mod: &GBFVPlaintextModulus) -> Self {
        Self {
            ptxt_mod: ptxt_mod.clone(),
            t: ptxt_mod.ptxt_mod().iter().map(|&c| IBig::from(c)).collect(),
            numerator: ptxt_mod.numerator().to_vec(),
            characteristic: IBig::from(ptxt_mod.characteristic().clone()),
        }
    }

    /// Writes into `res`, of precision `k`, the torus values `round(2^k a v / c) / 2^k`.
    pub fn scale_by_inverse<D: HostDataMut, E: HostDataRef>(
        &self,
        res: &mut VecZnx<D, i64>,
        base2k: usize,
        k: usize,
        a: &VecZnx<E, i64>,
        a_base2k: usize,
    ) {
        let n: usize = res.n();
        let pad: usize = base2k * res.size() - k;
        let m: Vec<IBig> = (0..a.n()).map(|index| read_coeff(a, a_base2k, index)).collect();
        let w: Vec<IBig> = negacyclic_mul(&m, &self.numerator, n);
        let twice_c: IBig = &self.characteristic << 1;
        for (index, w) in w.into_iter().enumerate() {
            // `floor((2^(k + 1) w + c) / 2c) = round(2^k w / c)`, placed above the padding bits.
            let y: IBig = ((w << (k + 1)) + &self.characteristic).div_euclid(&twice_c);
            write_coeff(res, base2k, index, y << pad);
        }
    }

    /// Writes into `res` the representative modulo `t` of `round(t y / 2^B)`, `y` the
    /// coefficients of `a` and `B` its width.
    pub fn scale_and_flatten<D: HostDataMut, E: HostDataRef>(
        &self,
        res: &mut VecZnx<D, i64>,
        base2k: usize,
        a: &VecZnx<E, i64>,
        a_base2k: usize,
    ) {
        let n: usize = a.n();
        let width: usize = a_base2k * a.size();
        let y: Vec<IBig> = (0..n).map(|index| read_coeff(a, a_base2k, index)).collect();
        let half: IBig = IBig::ONE << (width - 1);
        let scale: IBig = IBig::ONE << width;
        let x: Vec<IBig> = negacyclic_mul(&y, &self.t, n)
            .into_iter()
            .map(|u| (u + &half).div_euclid(&scale))
            .collect();
        let flat: Vec<IBig> = self.ptxt_mod.flatten(&x).expect("a ciphertext degree is a power of two");
        for (index, value) in flat.into_iter().enumerate() {
            write_coeff(res, base2k, index, value);
        }
    }
}

/// Instantiates the GBFV encryption hooks for a backend, on
/// [`GBFVPtxtModPlans`](crate::gbfv_encryption::GBFVPtxtModPlans).
#[macro_export]
macro_rules! impl_gbfv_encryption {
    ($be:ty) => {
        unsafe impl ::poulpy_gbfv::oep::GBFVEncryptionImpl for $be {
            type PtxtModPlans = $crate::gbfv_encryption::GBFVPtxtModPlans;

            fn gbfv_ptxt_mod_plans_create(
                _module: &::poulpy_hal::layouts::Module<$be>,
                ptxt_mod: &::poulpy_gbfv::layouts::GBFVPlaintextModulus,
            ) -> Self::PtxtModPlans {
                $crate::gbfv_encryption::GBFVPtxtModPlans::new(ptxt_mod)
            }

            fn gbfv_ptxt_mod_with_plan_tmp_bytes(
                _module: &::poulpy_hal::layouts::Module<$be>,
                _n: usize,
                _plans: &Self::PtxtModPlans,
            ) -> usize {
                0
            }

            fn gbfv_scale_by_ptxt_mod_inverse_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::PtxtModPlans,
                res: &mut ::poulpy_core::layouts::GLWEBackendMut<'_, $be>,
                a: &::poulpy_core::layouts::GLWEBackendRef<'_, $be>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(res).as_usize();
                let k: usize = ::poulpy_core::layouts::LWEInfos::k(res).as_usize();
                let a_base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(a).as_usize();
                plans.scale_by_inverse(res.data_mut(), base2k, k, a.data(), a_base2k);
            }

            fn gbfv_scale_by_ptxt_mod_and_flatten_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::PtxtModPlans,
                res: &mut ::poulpy_core::layouts::GLWEBackendMut<'_, $be>,
                a: &::poulpy_core::layouts::GLWEBackendRef<'_, $be>,
                _scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                let base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(res).as_usize();
                let a_base2k: usize = ::poulpy_core::layouts::LWEInfos::base2k(a).as_usize();
                plans.scale_and_flatten(res.data_mut(), base2k, a.data(), a_base2k);
            }
        }
    };
}
