//! Reference implementation of the PaCo coefficient encoding
//! ([`CKKSPaCoCoeffEncodingImpl`](poulpy_ckks::oep::CKKSPaCoCoeffEncodingImpl)).
//!
//! The scheme-defining ciphertext → four-plaintexts transformation lives in
//! `poulpy-ckks` ([`ckks_paco_coeff_encodings_host`]) and dispatches all value-level
//! work through the backend's CKKS encoding operations
//! ([`CKKSEncodingImpl`]); precomputed
//! encoding material is the module's own memoized state. This module only
//! reads generic inputs (e.g. scratch-carved views) through their
//! host-addressable backend views. Invoke
//! [`impl_ckks_paco_coeff_encoding`](crate::impl_ckks_paco_coeff_encoding)
//! after installing the backend's CKKS encoding implementation; a backend
//! with a fused native kernel implements the OEP directly instead.

use anyhow::{Result, ensure};
use poulpy_ckks::{
    CKKSCtBounds,
    api::{CKKSEncodingOps, CKKSPaCoScalar},
    encoding::ckks_paco_coeff_encodings_host,
    layouts::{CKKSPlaintextOwned, PaCoPlan},
    oep::{CKKSEncodingImpl, validate_paco_encoding, validate_paco_input},
};
use poulpy_core::{
    GLWEBytesOf, GLWENormalize, ScratchArenaTakeGLWE,
    layouts::{Base2K, GLWEInfos, GLWEToBackendRef},
};
use poulpy_hal::layouts::{Backend, HostDataRef, Module, ScratchArena};

/// Scratch of [`paco_coeff_encodings_staged`] for an input of the layout `ct`: its rounded copy beside the
/// normalization.
pub fn paco_coeff_encodings_staged_tmp_bytes<BE, A>(module: &Module<BE>, ct: &A) -> usize
where
    BE: Backend,
    Module<BE>: GLWEBytesOf<BE> + GLWENormalize<BE>,
    A: GLWEInfos,
{
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(&ct.glwe_layout()))
        .checked_add(module.glwe_normalize_tmp_bytes())
        .expect("PaCo coefficient encoding scratch overflow")
}

/// Runs the scheme-defining [`ckks_paco_coeff_encodings_host`] with the prepared
/// encoding material on the small modulus-q ciphertext `ct`, owned or a view
/// such as a scratch carve. A non-canonical input is rounded to its precision
/// in scratch, including when only the last live limb has discarded bits.
/// A canonical input is read in place.
///
/// Returns an error for a plan without an evaluation schedule, incompatible degree/rank/radix metadata, a scale
/// above the ciphertext's width, an arena below
/// [`paco_coeff_encodings_staged_tmp_bytes`], non-representable
/// coefficients, or a failed encoding.
pub fn paco_coeff_encodings_staged<BE, F, Src>(
    module: &Module<BE>,
    base2k: Base2K,
    ct: &Src,
    plan: &PaCoPlan,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<[CKKSPlaintextOwned<BE>; 4]>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F>,
    for<'x> BE::BufRef<'x>: HostDataRef,
    Module<BE>: CKKSEncodingOps<BE, F> + GLWEBytesOf<BE> + GLWENormalize<BE>,
    F: CKKSPaCoScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    validate_paco_input("ckks_paco_coeff_encodings", module, plan, ct)?;
    ensure!(
        scratch.available() >= paco_coeff_encodings_staged_tmp_bytes(module, ct),
        "PaCo coefficient encoding: scratch below its query"
    );
    let ct_ref = ct.to_backend_ref();
    if ct_ref.is_canonical() {
        return ckks_paco_coeff_encodings_host::<BE, _, F>(module, base2k, &ct_ref, plan);
    }
    validate_paco_encoding(module, plan, base2k)?;
    let (mut rounded, mut scratch) = scratch.borrow().take_glwe_scratch(&ct.glwe_layout());
    module.glwe_normalize(&mut rounded, ct, &mut scratch);
    ckks_paco_coeff_encodings_host::<BE, _, F>(module, base2k, &rounded.to_backend_ref(), plan)
}

/// Opts a CPU backend into the reference PaCo coefficient encoding: the
/// staged scheme routine [`paco_coeff_encodings_staged`] over the backend's
/// CKKS encoding operations. Requires the backend's
/// CKKS encoding implementation.
#[macro_export]
macro_rules! impl_ckks_paco_coeff_encoding {
    ($be:ty) => {
        unsafe impl ::poulpy_ckks::oep::CKKSPaCoCoeffEncodingImpl for $be {
            fn ckks_paco_coeff_encodings_tmp_bytes<F, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                _context: &::poulpy_ckks::layouts::PaCoContext<$be, F>,
                input: &A,
            ) -> ::poulpy_ckks::CKKSResult<usize>
            where
                F: ::poulpy_ckks::api::CKKSPaCoScalar,
                $be: ::poulpy_ckks::oep::CKKSEncodingImpl<F>,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                Ok($crate::ckks_paco::paco_coeff_encodings_staged_tmp_bytes(module, input))
            }

            fn ckks_paco_coeff_encodings<F, Src>(
                module: &::poulpy_hal::layouts::Module<$be>,
                ciphertext: &Src,
                context: &::poulpy_ckks::layouts::PaCoContext<$be, F>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) -> ::poulpy_ckks::CKKSResult<[::poulpy_ckks::layouts::CKKSPlaintextOwned<$be>; 4]>
            where
                F: ::poulpy_ckks::api::CKKSPaCoScalar,
                $be: ::poulpy_ckks::oep::CKKSEncodingImpl<F>,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<$be> + ::poulpy_ckks::CKKSCtBounds,
            {
                $crate::ckks_paco::paco_coeff_encodings_staged::<$be, F, Src>(
                    module,
                    context.base2k(),
                    ciphertext,
                    context.plan(),
                    scratch,
                )
                .map_err(::poulpy_ckks::CKKSError::from)
            }
        }
    };
}
