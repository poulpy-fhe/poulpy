//! Portable registrations for the staged PaCo coefficient encoder.

use anyhow::Result;
use poulpy_ckks::{
    CKKSCtBounds,
    api::{CKKSEncodingOps, CKKSPaCoScalar},
    layouts::{CKKSPlaintextOwned, PaCoPlan},
    oep::CKKSEncodingImpl,
};
use poulpy_core::{
    GLWEBytesOf, GLWENormalize,
    layouts::{Base2K, GLWEToBackendRef},
};
use poulpy_hal::layouts::{Backend, HostDataRef, Module, ScratchArena};

pub use poulpy_ckks::encoding::{paco_coeff_encodings_staged_host, paco_coeff_encodings_staged_tmp_bytes};

pub use poulpy_ckks::impl_ckks_paco_coeff_encoding_reference_full as impl_ckks_paco_coeff_encoding;

/// Runs the shared PaCo host encoder with the original portable result type.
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
    Ok(paco_coeff_encodings_staged_host::<BE, F, Src>(
        module, base2k, ct, plan, scratch,
    )?)
}
