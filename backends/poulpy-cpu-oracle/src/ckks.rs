//! The CKKS scheme layer: the canonical encoding circuit of
//! [`poulpy_ckks::reference::encoding`] over the oracle FFT, the PaCo and SHIP
//! coefficient encodings of `poulpy-ckks`, and the generic CKKS compositions.

use poulpy_ckks::{
    CKKSError, CKKSResult,
    api::CKKSEncodingScalar,
    reference::encoding::{CKKSSlotEmbedding, EncodingPermutation},
};
use poulpy_hal::{api::ReimNew, layouts::Ring};

use crate::{FFT64Oracle, NTT4x30Oracle, ckks_fft::EncodingFft};

/// Encoding plans at precision `S`: the slot permutation and the transform
/// for every power-of-two slot count up to the module capacity, by `log2(slots)`.
pub struct EncodingPlans<S> {
    plans: Vec<(EncodingPermutation, EncodingFft<S>)>,
}

impl<S: CKKSEncodingScalar> EncodingPlans<S> {
    fn new(max_slots: usize) -> CKKSResult<Self> {
        let plans = (0..=max_slots.ilog2())
            .map(|log_slots| Ok((EncodingPermutation::new(1 << log_slots)?, EncodingFft::new(1 << log_slots))))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self { plans })
    }

    fn for_slots(&self, slots: usize) -> CKKSResult<(&EncodingPermutation, &EncodingFft<S>)> {
        if !slots.is_power_of_two() || slots.ilog2() as usize >= self.plans.len() {
            return Err(CKKSError::Internal(anyhow::anyhow!(
                "slot count {slots} is not a power of two within the module capacity"
            )));
        }
        let (map, fft) = &self.plans[slots.ilog2() as usize];
        Ok((map, fft))
    }
}

/// The encoding extension point, entirely from the CKKS reference.
macro_rules! impl_oracle_ckks_encoding {
    ($be:ty) => {
        unsafe impl<S: CKKSEncodingScalar, Rg: Ring + CKKSSlotEmbedding> ::poulpy_ckks::oep::CKKSEncodingImpl<S, Rg> for $be {
            type Plans = EncodingPlans<S>;

            fn ckks_encoding_plan_cache(module: &::poulpy_hal::layouts::Module<$be>) -> &::poulpy_hal::layouts::ModulePlanCache {
                crate::backend::plan_cache(module)
            }

            fn ckks_encoding_plans_create(module: &::poulpy_hal::layouts::Module<$be>) -> CKKSResult<Self::Plans> {
                EncodingPlans::new(::poulpy_ckks::api::CKKSModuleInfos::ckks_max_slots::<Rg>(module))
            }

            fn ckks_quantize_coeffs_into<P>(
                _module: &::poulpy_hal::layouts::Module<$be>,
                pt: &mut P,
                coeffs: &::poulpy_ckks::layouts::CKKSEncodingBufferBackendRef<'_, $be, S>,
            ) -> CKKSResult<()>
            where
                P: ::poulpy_ckks::CKKSPlaintextToBackendMut<$be, Rg>
                    + ::poulpy_core::layouts::IntPolyInfos
                    + ::poulpy_ckks::SetCKKSInfos,
            {
                Ok(::poulpy_ckks::reference::encoding::ckks_quantize_coeffs_into_reference::<$be, S, P, Rg>(pt, coeffs)?)
            }

            fn ckks_dequantize_coeffs_into<P>(
                _module: &::poulpy_hal::layouts::Module<$be>,
                pt: &P,
                coeffs: &mut ::poulpy_ckks::layouts::CKKSEncodingBufferBackendMut<'_, $be, S>,
            ) -> CKKSResult<()>
            where
                P: ::poulpy_ckks::CKKSPlaintextToBackendRef<$be, Rg> + ::poulpy_core::layouts::IntPolyInfos,
            {
                Ok(::poulpy_ckks::reference::encoding::ckks_dequantize_coeffs_into_reference::<$be, S, P, Rg>(pt, coeffs)?)
            }

            fn ckks_encoding_buffer_slots_to_coeffs_assign_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::Plans,
                values: &mut ::poulpy_ckks::layouts::CKKSEncodingBufferBackendMut<'_, $be, S>,
            ) -> CKKSResult<()> {
                let (map, fft) = plans.for_slots(::poulpy_ckks::layouts::CKKSEncodingBufferInfos::len(values) / 2)?;
                let ring = <Rg as CKKSSlotEmbedding>::slots_to_coeffs_assign;
                Ok(ring(map, fft, values.as_mut_slice())?)
            }

            fn ckks_encoding_buffer_coeffs_to_slots_assign_with_plan(
                _module: &::poulpy_hal::layouts::Module<$be>,
                plans: &Self::Plans,
                values: &mut ::poulpy_ckks::layouts::CKKSEncodingBufferBackendMut<'_, $be, S>,
            ) -> CKKSResult<()> {
                let (map, fft) = plans.for_slots(::poulpy_ckks::layouts::CKKSEncodingBufferInfos::len(values) / 2)?;
                let ring = <Rg as CKKSSlotEmbedding>::coeffs_to_slots_assign;
                Ok(ring(map, fft, values.as_mut_slice())?)
            }
        }
    };
}

/// The PaCo and SHIP coefficient encodings of `poulpy-ckks`, on an owned copy
/// of the ciphertext.
macro_rules! impl_oracle_ckks_coeff_encodings {
    ($be:ty) => {
        unsafe impl ::poulpy_ckks::oep::CKKSPaCoCoeffEncodingImpl for $be {
            fn ckks_paco_coeff_encodings_tmp_bytes<S, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                _context: &::poulpy_ckks::layouts::PaCoContext<$be, S>,
                _input: &A,
            ) -> CKKSResult<usize>
            where
                S: ::poulpy_ckks::api::CKKSPaCoScalar,
                $be: ::poulpy_ckks::oep::CKKSEncodingImpl<S>,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                Ok(::poulpy_core::GLWENormalize::<$be>::glwe_normalize_tmp_bytes(module))
            }

            fn ckks_paco_coeff_encodings<S, Src>(
                module: &::poulpy_hal::layouts::Module<$be>,
                ciphertext: &Src,
                context: &::poulpy_ckks::layouts::PaCoContext<$be, S>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) -> CKKSResult<[::poulpy_ckks::layouts::CKKSPlaintextOwned<$be>; 4]>
            where
                S: ::poulpy_ckks::api::CKKSPaCoScalar,
                $be: ::poulpy_ckks::oep::CKKSEncodingImpl<S>,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<$be> + ::poulpy_ckks::CKKSCtBounds,
            {
                use ::poulpy_ckks::layouts::CKKSCiphertextAlloc;
                use ::poulpy_core::{GLWECopy, GLWENormalize};
                let plan = context.plan();
                ::poulpy_ckks::oep::validate_paco_input("ckks_paco_coeff_encodings", module, plan, ciphertext)?;
                let mut owned = module.ckks_ciphertext_alloc_from_infos(ciphertext);
                if ciphertext.is_canonical() {
                    module.glwe_copy(&mut owned, ciphertext, scratch);
                } else {
                    module.glwe_normalize(&mut owned, ciphertext, scratch);
                }
                owned.set_meta_checked(ciphertext.meta())?;
                Ok(::poulpy_ckks::encoding::ckks_paco_coeff_encodings_host::<$be, _, S>(
                    module,
                    context.base2k(),
                    &owned,
                    plan,
                )?)
            }
        }

        unsafe impl ::poulpy_ckks::oep::CKKSShipCoeffEncodingImpl for $be {
            fn ckks_ship_coeff_encodings_tmp_bytes<S>(
                _module: &::poulpy_hal::layouts::Module<$be>,
                _base2k: ::poulpy_core::layouts::Base2K,
                _complex: bool,
                _plan: &::poulpy_ckks::layouts::ShipPlan,
            ) -> CKKSResult<usize>
            where
                S: ::poulpy_ckks::api::CKKSShipScalar,
                $be: ::poulpy_ckks::oep::CKKSEncodingImpl<S>,
            {
                Ok(0)
            }

            fn ckks_ship_coeff_encodings<S, Src>(
                module: &::poulpy_hal::layouts::Module<$be>,
                base2k: ::poulpy_core::layouts::Base2K,
                complex: bool,
                ciphertext: &Src,
                plan: &::poulpy_ckks::layouts::ShipPlan,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) -> CKKSResult<
                ::poulpy_ckks::layouts::ShipCoeffEncodings<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    <$be as ::poulpy_hal::layouts::Backend>::ZnxWord,
                >,
            >
            where
                S: ::poulpy_ckks::api::CKKSShipScalar,
                $be: ::poulpy_ckks::oep::CKKSEncodingImpl<S>,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<$be> + ::poulpy_ckks::CKKSCtBounds,
            {
                use ::poulpy_ckks::layouts::CKKSCiphertextAlloc;
                use ::poulpy_core::GLWECopy;
                if plan.n() > module.n() {
                    return Err(CKKSError::Internal(anyhow::anyhow!(
                        "SHIP plan degree {} exceeds the module degree {}",
                        plan.n(),
                        module.n()
                    )));
                }
                let mut owned = module.ckks_ciphertext_alloc_from_infos(ciphertext);
                module.glwe_copy(&mut owned, ciphertext, scratch);
                owned.set_meta_checked(ciphertext.meta())?;
                Ok(::poulpy_ckks::encoding::ckks_ship_coeff_encodings_host::<$be, _, S>(
                    module, base2k, complex, &owned, plan,
                )?)
            }
        }
    };
}

/// The CKKS compositions shared by both rings, EvalMod included.
macro_rules! impl_oracle_ckks {
    ($be:ty) => {
        impl_oracle_ckks_encoding!($be);
        unsafe impl<Rg: ::poulpy_hal::layouts::Ring> ::poulpy_ckks::oep::CKKSShapedRoundingImpl<Rg> for $be {
            fn ckks_shaped_round_correction(
                _module: &::poulpy_hal::layouts::Module<Self>,
                carry: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
                h: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
                low: &::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>,
                profile: &::poulpy_ckks::shaping::ShapingProfile<Rg>,
                lambda: usize,
            ) {
                crate::ckks_round::shaped_round_correction::<Self, Rg>(carry, h, low, profile, lambda, |_, _| {});
            }
        }
        unsafe impl<Rg: ::poulpy_hal::layouts::Ring> ::poulpy_ckks::oep::CKKSShapedRoundingObserveImpl<Rg> for $be {
            fn ckks_shaped_round_observe(
                _module: &::poulpy_hal::layouts::Module<Self>,
                carry: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
                h: &mut ::poulpy_hal::layouts::VecZnxBackendMut<'_, Self, Rg>,
                low: &::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>,
                profile: &::poulpy_ckks::shaping::ShapingProfile<Rg>,
                lambda: usize,
                observe: impl FnOnce(
                    ::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>,
                    ::poulpy_hal::layouts::VecZnxBackendRef<'_, Self, Rg>,
                ),
            ) {
                crate::ckks_round::shaped_round_correction::<Self, Rg>(carry, h, low, profile, lambda, observe);
            }
        }
        ::poulpy_ckks::impl_ckks_round_reference_full!($be);
        ::poulpy_ckks::impl_ckks_reference_full!($be);
    };
}

/// The CKKS compositions of both rings, with the standard-only and cross-ring families (the ring maps, the fold) and
/// bootstrapping.
macro_rules! impl_oracle_ckks_standard {
    ($be:ty) => {
        impl_oracle_ckks!($be);
        impl_oracle_ckks_coeff_encodings!($be);
        ::poulpy_ckks::impl_ckks_encapsulated_mod_up_reference_full!($be);
        ::poulpy_ckks::impl_ckks_mod_up_first_factor_reference_full!($be);
        ::poulpy_ckks::impl_ckks_conjugate_reference_full!($be);
        ::poulpy_ckks::impl_ckks_imag_reference_full!($be);
        ::poulpy_ckks::impl_ckks_bootstrapping_reference_full!($be);
        ::poulpy_ckks::impl_ckks_fold_layout_reference_full!($be);
        ::poulpy_ckks::impl_ckks_fold_reference_full!($be);
        ::poulpy_ckks::impl_ckks_dft_reference_full!($be);
        ::poulpy_ckks::impl_ckks_dft_matrix_reference_full!($be);
        ::poulpy_ckks::impl_ckks_ci_ring_map_reference_full!($be);
        ::poulpy_ckks::impl_ckks_paco_reference_full!($be);
        ::poulpy_ckks::impl_ckks_ship_reference_full!($be);
    };
}

impl_oracle_ckks_standard!(FFT64Oracle);
impl_oracle_ckks_standard!(NTT4x30Oracle);
