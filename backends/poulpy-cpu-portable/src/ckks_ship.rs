//! Portable registrations for the staged SHIP coefficient encoder.

use anyhow::Result;
use poulpy_ckks::{
    CKKSCtBounds,
    api::{CKKSEncodingOps, CKKSShipScalar},
    layouts::{ShipCoeffEncodings, ShipPlan},
    oep::CKKSEncodingImpl,
};
use poulpy_core::{
    GLWEBytesOf, GLWENormalize,
    layouts::{Base2K, GLWEToBackendRef},
};
use poulpy_hal::api::ModuleN;
use poulpy_hal::layouts::{Backend, HostDataRef, Module, ScratchArena};

pub use poulpy_ckks::encoding::{ship_coeff_encodings_staged_host, ship_coeff_encodings_staged_tmp_bytes};

pub use poulpy_ckks::impl_ckks_ship_coeff_encoding_reference_full as impl_ckks_ship_coeff_encoding;

/// Runs the shared SHIP host encoder with the original portable result type.
pub fn ship_coeff_encodings_staged<BE, F, Src>(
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
    Ok(ship_coeff_encodings_staged_host::<BE, F, Src>(
        module, base2k, complex, ct, plan, scratch,
    )?)
}
