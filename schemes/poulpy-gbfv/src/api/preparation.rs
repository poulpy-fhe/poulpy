//! Allocation, sizing and preparation of the GBFV plaintext modulus.

use anyhow::Result;
use poulpy_core::{
    api::GLWEPlaintextBytesOf,
    layouts::{GLWEPlaintextAlloc, ModuleCoreAlloc},
};
use poulpy_hal::layouts::Backend;

use crate::layouts::{GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos};

/// Allocates, sizes and prepares [`GBFVPlaintextModulusPrepared`] on a module.
///
/// The preparation is setup: it computes the inverse of `t` on the torus with big integers on
/// the host and uploads it and `t`, one transfer each, into a context allocated once.
pub trait GBFVPlaintextModulusPreparedFactory<BE: Backend<ZnxWord = i64>>
where
    Self: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64> + GLWEPlaintextAlloc + GLWEPlaintextBytesOf<BE>,
{
    /// The zero context of the layout of `infos`, without a plaintext modulus: encryption and
    /// decryption refuse it until [`Self::gbfv_plaintext_modulus_prepare_host`] fills it.
    fn gbfv_plaintext_modulus_prepared_alloc_from_infos<A>(&self, infos: &A) -> GBFVPlaintextModulusPrepared<BE>
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPlaintextModulusPrepared::alloc_from_infos(self, infos)
    }

    fn gbfv_plaintext_modulus_prepared_bytes_of_from_infos<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        self.glwe_plaintext_bytes_of_from_infos(&infos.tau_layout())
            .checked_add(self.glwe_plaintext_bytes_of_from_infos(&infos.t_layout()))
            .expect("gbfv plaintext modulus: byte size overflows usize")
    }

    /// Prepares `ptxt_mod` into `res`, overwriting the plaintext modulus, the inverse of `t`
    /// and `t` it holds.
    ///
    /// # Errors
    ///
    /// Before changing `res`, when `t` does not live in the ring of the layout of `res`, or is
    /// wider than its [`t_k`](GBFVPlaintextModulusPreparedInfos::t_k).
    fn gbfv_plaintext_modulus_prepare_host(
        &self,
        res: &mut GBFVPlaintextModulusPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
    ) -> Result<()> {
        res.prepare_host(ptxt_mod)
    }
}
