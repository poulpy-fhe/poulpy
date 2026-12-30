use crate::{
    CKKSCtBounds,
    api::{CKKSEncodingOps, CKKSShipScalar},
    encoding::ckks_ship_coeff_encodings_host,
    layouts::{ShipCoeffEncodings, ShipPlan},
    oep::CKKSEncodingImpl,
};
use crate::{CKKSResult as Result, ckks_ensure};
use poulpy_core::{
    GLWEBytesOf, GLWENormalize, ScratchArenaTakeGLWE,
    layouts::{Base2K, GLWELayout, GLWEToBackendRef, LWEInfos, Rank},
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, HostDataRef, Module, ScratchArena},
};

/// The one-limb rank-1 layout of a SHIP bottom ciphertext of `plan` at `base2k`.
fn bottom_layout(base2k: Base2K, plan: &ShipPlan) -> GLWELayout {
    GLWELayout {
        n: plan.n().into(),
        base2k,
        k: base2k.as_usize().into(),
        rank: Rank(1),
    }
}

/// Scratch of [`ship_coeff_encodings_staged_host`]: the rounded copy of a bottom ciphertext beside the normalization.
pub fn ship_coeff_encodings_staged_tmp_bytes<BE>(module: &Module<BE>, base2k: Base2K, plan: &ShipPlan) -> usize
where
    BE: Backend,
    Module<BE>: GLWEBytesOf<BE> + GLWENormalize<BE>,
{
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(&bottom_layout(base2k, plan)))
        .checked_add(module.glwe_normalize_tmp_bytes())
        .expect("coefficient encoding scratch size overflow")
}

/// Runs the scheme-defining [`ckks_ship_coeff_encodings_host`] on the one-limb
/// bottom ciphertext `ct`, owned or a view such as a scratch carve, as copied
/// into its own layout: limbs past its width of a non-canonical `ct` are
/// rounded in, into a copy carved from `scratch`, and any other `ct` is read
/// in place.
///
/// Returns an untyped error for a plan degree above the module's, a scale above the width of `ct`, a layout other
/// than the bottom ciphertext's, then an arena below [`ship_coeff_encodings_staged_tmp_bytes`], whether `ct` needs
/// the copy or not.
pub fn ship_coeff_encodings_staged_host<BE, F, Src>(
    module: &Module<BE>,
    base2k: Base2K,
    complex: bool,
    ct: &Src,
    plan: &ShipPlan,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<ShipCoeffEncodings<BE::OwnedBuf, BE::ZnxWord>>
where
    BE: Backend<ZnxWord = i64> + CKKSEncodingImpl<F>,
    for<'x> BE::BufRef<'x>: HostDataRef,
    Module<BE>: ModuleN + CKKSEncodingOps<BE, F> + GLWEBytesOf<BE> + GLWENormalize<BE>,
    F: CKKSShipScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    with_ship_coefficients(module, base2k, ct, plan, scratch, |ct| {
        Ok(ckks_ship_coeff_encodings_host::<BE, _, F>(module, base2k, complex, ct, plan)?)
    })
}

/// Validates the bottom ciphertext and folds any excess lazy limbs into a scratch copy.
pub fn with_ship_coefficients<BE, Src, T>(
    module: &Module<BE>,
    base2k: Base2K,
    ct: &Src,
    plan: &ShipPlan,
    scratch: &mut ScratchArena<'_, BE>,
    encode: impl FnOnce(&poulpy_core::layouts::GLWEBackendRef<'_, BE>) -> Result<T>,
) -> Result<T>
where
    BE: Backend,
    Module<BE>: ModuleN + GLWEBytesOf<BE> + GLWENormalize<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    ckks_ensure!(
        plan.n() <= module.n(),
        "SHIP plan degree {} exceeds the module degree {}",
        plan.n(),
        module.n()
    );
    ckks_ensure!(
        ct.log_delta() <= ct.k().as_usize(),
        "SHIP ciphertext scale {} exceeds its width {}",
        ct.log_delta(),
        ct.k()
    );
    let layout = ct.glwe_layout();
    // The copy is carved only at the layout the query counts, which the encoding requires anyway.
    ckks_ensure!(
        layout == bottom_layout(base2k, plan),
        "SHIP ciphertext layout {layout:?} is not the one-limb rank-1 layout at base2k {base2k}"
    );
    ckks_ensure!(
        scratch.available() >= ship_coeff_encodings_staged_tmp_bytes(module, base2k, plan),
        "SHIP coefficient encoding: scratch below its query"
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
    /// Opts a host backend into the reference SHIP coefficient encoding. Requires
    /// the backend's CKKS encoding implementation.
    impl_ckks_ship_coeff_encoding_reference_full [+ poulpy_core::oep::GLWENormalizeImpl]
    ($be:ty $(, [$($bounds:tt)*])?) => {
        unsafe impl $(<$($bounds)*>)? $crate::oep::CKKSShipCoeffEncodingImpl for $be
        where
            $be: ::poulpy_hal::layouts::Backend<ZnxWord = i64>,
            for<'a> <$be as ::poulpy_hal::layouts::Backend>::BufRef<'a>: ::poulpy_hal::layouts::HostDataRef,
        {
            fn ckks_ship_coeff_encodings_tmp_bytes<F>(
                module: &::poulpy_hal::layouts::Module<$be>,
                base2k: ::poulpy_core::layouts::Base2K,
                _complex: bool,
                plan: &$crate::layouts::ShipPlan,
            ) -> $crate::CKKSResult<usize>
            where
                F: $crate::api::CKKSShipScalar,
                $be: $crate::oep::CKKSEncodingImpl<F>,
            {
                Ok($crate::encoding::ship_coeff_encodings_staged_tmp_bytes(
                    module, base2k, plan,
                ))
            }

            fn ckks_ship_coeff_encodings<F, Src>(
                module: &::poulpy_hal::layouts::Module<$be>,
                base2k: ::poulpy_core::layouts::Base2K,
                complex: bool,
                ciphertext: &Src,
                plan: &$crate::layouts::ShipPlan,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) -> $crate::CKKSResult<
                $crate::layouts::ShipCoeffEncodings<
                    <$be as ::poulpy_hal::layouts::Backend>::OwnedBuf,
                    <$be as ::poulpy_hal::layouts::Backend>::ZnxWord,
                >,
            >
            where
                F: $crate::api::CKKSShipScalar,
                $be: $crate::oep::CKKSEncodingImpl<F>,
                Src: ::poulpy_core::layouts::GLWEToBackendRef<$be> + $crate::CKKSCtBounds,
            {
                $crate::encoding::ship_coeff_encodings_staged_host::<$be, F, Src>(module, base2k, complex, ciphertext, plan, scratch)
            }
        }
    };
}
