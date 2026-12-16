use crate::{
    CKKSCtBounds,
    api::{CKKSEncodingOps, CKKSPaCoScalar},
    encoding::ckks_paco_coeff_encodings_host,
    layouts::{CKKSPlaintextOwned, PaCoPlan},
    oep::CKKSEncodingImpl,
};
use crate::{CKKSResult as Result, ckks_ensure, ckks_ensure_operand};
use poulpy_core::{
    GLWEBytesOf, GLWENormalize, ScratchArenaTakeGLWE,
    layouts::{Base2K, GLWEInfos, GLWEToBackendRef, LWEInfos},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, HostDataRef, Module, ScratchArena},
};

/// Scratch of [`paco_coeff_encodings_staged_host`] for an input of the layout `ct`: its rounded copy beside the
/// normalization.
pub fn paco_coeff_encodings_staged_tmp_bytes<BE, A>(module: &Module<BE>, ct: &A) -> usize
where
    BE: Backend,
    Module<BE>: GLWEBytesOf<BE> + GLWENormalize<BE>,
    A: GLWEInfos,
{
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(&ct.glwe_layout()))
        .checked_add(module.glwe_normalize_tmp_bytes())
        .expect("coefficient encoding scratch size overflow")
}

/// Runs the scheme-defining [`ckks_paco_coeff_encodings_host`] with the prepared
/// encoding material on the small modulus-q ciphertext `ct`, owned or a view
/// such as a scratch carve, as copied into its own layout: limbs past its
/// width of a non-canonical `ct` are rounded in, into a copy carved from
/// `scratch`, and any other `ct` is read in place.
///
/// Returns an error for incompatible degree/rank/radix metadata, a scale
/// above the ciphertext's width, an arena below
/// [`paco_coeff_encodings_staged_tmp_bytes`] for a copy, non-representable
/// coefficients, or a failed encoding.
pub fn paco_coeff_encodings_staged_host<BE, F, Src>(
    module: &Module<BE>,
    base2k: Base2K,
    ct: &Src,
    plan: &PaCoPlan,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<[CKKSPlaintextOwned<BE>; 4]>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F>,
    for<'x> BE::BufRef<'x>: HostDataRef,
    Module<BE>: ModuleN + CKKSEncodingOps<BE, F> + GLWEBytesOf<BE> + GLWENormalize<BE>,
    F: CKKSPaCoScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    with_paco_coefficients(module, ct, plan, scratch, |ct| {
        Ok(ckks_paco_coeff_encodings_host::<BE, _, F>(module, base2k, ct, plan)?)
    })
}

/// Calls the encoder on the active coefficients, rounding any excess limbs into its temporary first.
pub fn with_paco_coefficients<BE, Src, T>(
    module: &Module<BE>,
    ct: &Src,
    plan: &PaCoPlan,
    scratch: &mut ScratchArena<'_, BE>,
    encode: impl FnOnce(&poulpy_core::layouts::GLWEBackendRef<'_, BE>) -> Result<T>,
) -> Result<T>
where
    BE: Backend,
    Module<BE>: ModuleN + GLWEBytesOf<BE> + GLWENormalize<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    ckks_ensure_operand!(
        "ckks_paco_coeff_encodings",
        plan.n() <= module.n(),
        "PaCo plan degree {} exceeds the module degree {}",
        plan.n(),
        module.n()
    );
    ckks_ensure_operand!(
        "ckks_paco_coeff_encodings",
        ct.n().as_usize() == plan.n(),
        "PaCo ciphertext degree {} does not match plan degree {}",
        ct.n(),
        plan.n()
    );
    ckks_ensure_operand!(
        "ckks_paco_coeff_encodings",
        ct.log_delta() <= ct.k().as_usize(),
        "PaCo ciphertext scale {} exceeds its width {}",
        ct.log_delta(),
        ct.k()
    );
    ckks_ensure_operand!(
        "ckks_paco_coeff_encodings",
        ct.rank().as_usize() == 1 && ct.k().as_usize() == plan.log_q() as usize && (1..=63).contains(&ct.base2k().as_usize()),
        "invalid exhausted ciphertext layout"
    );
    let layout = ct.glwe_layout();
    ckks_ensure!(
        scratch.available() >= paco_coeff_encodings_staged_tmp_bytes(module, ct),
        "PaCo coefficient encoding: scratch below its query"
    );
    let ct_ref = ct.to_backend_ref();
    if ct_ref.is_canonical() || ct_ref.max_size() <= layout.max_size() {
        return encode(&ct_ref);
    }
    let (mut rounded, mut scratch) = scratch.borrow().take_glwe_scratch(&layout);
    module.glwe_normalize(&mut rounded, ct, &mut scratch);
    encode(&rounded.to_backend_ref())
}

poulpy_core::reference_family! {
    /// Opts a host backend into the reference PaCo coefficient encoding: the
    /// staged scheme routine [`paco_coeff_encodings_staged_host`](crate::encoding::paco_coeff_encodings_staged_host) over the backend's
    /// CKKS encoding operations. Requires the backend's
    /// CKKS encoding implementation.
    impl_ckks_paco_coeff_encoding_reference_full [+ poulpy_core::oep::GLWENormalizeImpl]
    ($be:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSPaCoCoeffEncodingImpl for $be
        where
            $be: ::poulpy_hal::layouts::Backend<ZnxWord = i64>,
            for<'a> <$be as ::poulpy_hal::layouts::Backend>::BufRef<'a>: ::poulpy_hal::layouts::HostDataRef,
        {
            fn ckks_paco_coeff_encodings_tmp_bytes<F, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                _context: &$crate::layouts::PaCoContext<$be, F>,
                input: &A,
            ) -> $crate::CKKSResult<usize>
            where
                F: $crate::api::CKKSPaCoScalar,
                $be: $crate::oep::CKKSEncodingImpl<F>,
                A: ::poulpy_core::layouts::GLWEInfos,
            {
                Ok($crate::encoding::paco_coeff_encodings_staged_tmp_bytes(module, input))
            }

            fn ckks_paco_coeff_encodings<F, Src>(
                module: &::poulpy_hal::layouts::Module<$be>,
                ciphertext: &Src,
                context: &$crate::layouts::PaCoContext<$be, F>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) -> $crate::CKKSResult<[$crate::layouts::CKKSPlaintextOwned<$be>; 4]>
            where
                F: $crate::api::CKKSPaCoScalar,
                $be: $crate::oep::CKKSEncodingImpl<F>,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<$be> + $crate::CKKSCtBounds,
            {
                $crate::encoding::paco_coeff_encodings_staged_host::<$be, F, Src>(
                    module,
                    context.base2k(),
                    ciphertext,
                    context.plan(),
                    scratch,
                )
            }
        }
    };
}
