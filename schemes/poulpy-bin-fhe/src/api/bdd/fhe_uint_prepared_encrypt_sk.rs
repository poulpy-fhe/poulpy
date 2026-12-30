use crate::{
    encoding::{ToBits, UnsignedInteger},
    layouts::FheUintPrepared,
};
use poulpy_core::layouts::*;
use poulpy_hal::{layouts::*, source::Source};
/// Backend-level factory for directly encrypting a plaintext value into a
/// [`FheUintPrepared`] without first creating an [`FheUint`](crate::layouts::FheUint).
///
/// Useful in testing and debugging scenarios where the packed-GLWE intermediate
/// form is not needed.  Each bit is encrypted independently as a constant GGSW
/// and then immediately DFT-prepared in place.
pub trait FheUintPreparedEncryptSk<T: UnsignedInteger + ToBits, BE: Backend<ZnxWord = i64>> {
    /// Workspace for encrypting and preparing one bit at a time, including
    /// the reference implementation's reusable scalar and temporary GGSW.
    fn fhe_uint_prepared_encrypt_sk_tmp_bytes<A: GGSWInfos>(&self, infos: &A) -> usize;
    /// Encrypts bits from least to most significant. With `capture`, each
    /// plaintext digit is declared before its mask and error draws. The
    /// operation wipes the full queried workspace on return.
    ///
    /// # Panics
    ///
    /// Refuses incompatible degrees or ranks, a missing secret distribution,
    /// invalid mask parameters or insufficient scratch before any draw or write.
    #[allow(clippy::too_many_arguments)]
    fn fhe_uint_prepared_encrypt_sk<S>(
        &self,
        res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
        value: T,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}
