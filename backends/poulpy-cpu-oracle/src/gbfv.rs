//! The GBFV encoding extension point over [`ZqOracle`], and the reference GBFV encryption,
//! which runs on the oracle's independent core operations.
//!
//! The working format is a limb-plane workspace carved from the scratch arena: limb `l` of
//! residue `i` sits at byte `(l * n + i) * 8`. It differs from the fixed residue format on
//! purpose, so the hooks exercise a nonzero query and the arena path.

use dashu_int::{
    IBig, UBig,
    ops::{DivEuclid, RemEuclid},
};
use poulpy_core::layouts::{GLWEBackendMut, GLWEBackendRef, LWEInfos};
use poulpy_gbfv::{
    layouts::{
        GBFVResidues, GBFVResiduesBackendMut, GBFVResiduesBackendRef, GBFVResiduesToBackendMut, ScratchArenaTakeGBFVResidues,
        read_residue, reduce, residue_limbs, write_residue,
    },
    oep::GBFVEncodingImpl,
};
use poulpy_hal::{
    api::{ZqINTT, ZqNTT, ZqNew},
    layouts::{HostDataMut, HostDataRef, Module, ScratchArena, VecZnx, ZnxView, ZnxViewMut},
};

use crate::{FFT64Oracle, NTT4x30Oracle, ZqOracle};

/// Bytes of one 64-bit word of a residue.
const WORD_BYTES: usize = 8;

/// Writes `value` modulo `2^(base2k * size)` as coefficient `index` of column `col` of `res`, in
/// balanced digits, dividing out one digit per limb from the least significant.
fn write_coeff<D: HostDataMut>(res: &mut VecZnx<D, i64>, col: usize, base2k: usize, index: usize, value: &IBig) {
    let half: IBig = IBig::ONE << (base2k - 1);
    let base: UBig = UBig::ONE << base2k;
    let mut rest: IBig = value.clone();
    for limb in (0..res.size()).rev() {
        let digit: IBig = IBig::from(reduce(&(&rest + &half), &base)) - &half;
        rest = (rest - &digit) / IBig::from(base.clone());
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
    limbs: usize,
    modulus: UBig,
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
            limbs: residue_limbs(q),
            modulus: q.clone(),
        }
    }

    /// Word `limb` of residue `index` in `planes`, for `n` residues.
    fn plane_word(n: usize, limb: usize, index: usize) -> std::ops::Range<usize> {
        let start: usize = (limb * n + index) * WORD_BYTES;
        start..start + WORD_BYTES
    }

    fn write_plane(&self, planes: &mut [u8], n: usize, index: usize, value: &UBig) {
        let mut word: Vec<u8> = vec![0; self.limbs * WORD_BYTES];
        write_residue(&mut word, 0, self.limbs, value);
        for (limb, bytes) in word.chunks_exact(WORD_BYTES).enumerate() {
            planes[Self::plane_word(n, limb, index)].copy_from_slice(bytes);
        }
    }

    fn read_plane(&self, planes: &[u8], n: usize, index: usize) -> UBig {
        let word: Vec<u8> = (0..self.limbs)
            .flat_map(|limb| planes[Self::plane_word(n, limb, index)].iter().copied())
            .collect();
        read_residue(&word, 0, self.limbs)
    }

    fn encode_slots<D: HostDataMut>(&self, res: &mut VecZnx<D, i64>, base2k: usize, a: &[u8], planes: &mut [u8]) {
        let n: usize = res.n();
        let log_n: usize = n.trailing_zeros() as usize;
        for pos in 0..n {
            self.write_plane(planes, n, pos, &read_residue(a, pos, self.limbs));
        }
        let mut work: Vec<UBig> = vec![UBig::ZERO; n];
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            work[index] = self.read_plane(planes, n, pos);
        }
        self.transforms[log_n].zq_intt(&mut work);
        for (index, value) in work.into_iter().enumerate() {
            write_coeff(res, 0, base2k, index, &IBig::from(value));
        }
    }

    fn decode_slots<D: HostDataRef>(&self, res: &mut [u8], a: &VecZnx<D, i64>, base2k: usize, planes: &mut [u8]) {
        let n: usize = a.n();
        let log_n: usize = n.trailing_zeros() as usize;
        let mut work: Vec<UBig> = (0..n)
            .map(|index| reduce(&read_coeff(a, 0, base2k, index), &self.modulus))
            .collect();
        self.transforms[log_n].zq_ntt(&mut work);
        for (pos, &index) in self.slot_indices[log_n].iter().enumerate() {
            self.write_plane(planes, n, pos, &work[index]);
        }
        for pos in 0..n {
            write_residue(res, pos, self.limbs, &self.read_plane(planes, n, pos));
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

            fn gbfv_encoding_with_plan_tmp_bytes(_module: &Module<$be>, n: usize, plans: &Self::Plans) -> usize {
                GBFVResidues::<&[u8]>::bytes_of(n, plans.limbs)
            }

            fn gbfv_encode_slots_with_plan(
                _module: &Module<$be>,
                plans: &Self::Plans,
                res: &mut GLWEBackendMut<'_, $be>,
                a: &GBFVResiduesBackendRef<'_, $be>,
                scratch: &mut ScratchArena<'_, $be>,
            ) {
                let base2k: usize = res.base2k().as_usize();
                let n: usize = res.n().as_usize();
                let (mut planes, _) = scratch.borrow().take_gbfv_residues_scratch(n, plans.limbs);
                let planes = GBFVResiduesToBackendMut::<$be>::to_backend_mut(&mut planes);
                plans.encode_slots(res.data_mut(), base2k, a.data, planes.data);
            }

            fn gbfv_decode_slots_with_plan(
                _module: &Module<$be>,
                plans: &Self::Plans,
                res: &mut GBFVResiduesBackendMut<'_, $be>,
                a: &GLWEBackendRef<'_, $be>,
                scratch: &mut ScratchArena<'_, $be>,
            ) {
                let base2k: usize = a.base2k().as_usize();
                let n: usize = a.n().as_usize();
                let (mut planes, _) = scratch.borrow().take_gbfv_residues_scratch(n, plans.limbs);
                let planes = GBFVResiduesToBackendMut::<$be>::to_backend_mut(&mut planes);
                plans.decode_slots(&mut *res.data, a.data(), base2k, planes.data);
            }
        }
    };
}

/// `round(num / den)` for `den > 0`, `round(z) = floor(z + 1/2)`: the floor quotient, plus one
/// when twice the remainder reaches the divisor.
fn round_div(num: &IBig, den: &IBig) -> IBig {
    let (quotient, remainder) = (num.div_euclid(den), IBig::from(num.rem_euclid(den)));
    if (remainder << 1) >= *den {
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
    /// contract of `gbfv_round_to_grid_with_plan` defines: the multiple `y` of `1 / M` nearest
    /// to `X / 2^W`, moved into `[-M/2, M/2)` by whole multiples of `M`, then `y / M` at `res_k`
    /// bits, below the unused low bits of `res`.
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
                let mut y: IBig = round_div(&(m * read_coeff(a, col, a_base2k, index)), &in_scale);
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
/// encryption, addition, multiplication and automorphism references.
macro_rules! impl_oracle_gbfv {
    ($be:ty) => {
        impl_oracle_gbfv_encoding!($be);
        impl_oracle_gbfv_grid!($be);
        ::poulpy_gbfv::impl_gbfv_encryption_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_add_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_mul_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_automorphism_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_linear_map_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_polynomial_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_ptxt_mod_switch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_keyswitch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_mod_switch_reference_full!($be);
        ::poulpy_gbfv::impl_gbfv_inner_product_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_bootstrapping_derived_full!($be);
        ::poulpy_gbfv::impl_gbfv_scaled_trace_reference_full!($be);
    };
}

impl_oracle_gbfv!(FFT64Oracle);
impl_oracle_gbfv!(NTT4x30Oracle);
// The reference of the encryption parity suite, which copies the tested backend's draws.
impl_oracle_gbfv!(crate::test_suite::ControlledSamplingFFT64Oracle);
