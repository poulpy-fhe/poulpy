//! Allocation, sizing and preparation of the GBFV plaintext modulus, and allocation of the
//! prepared and scaled plaintexts and the prepared ciphertext.

use anyhow::Result;
use poulpy_core::{
    GLWENormalize,
    api::{GLWEBytesOf, GLWEPlaintextBytesOf},
    glwe_left_operand_prepare_tmp_bytes, glwe_right_operand_prepare_tmp_bytes,
    layouts::{GLWEInfos, GLWEPlaintextAlloc, LWEInfos, ModuleCoreAlloc},
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, PrepareHint, ScratchArena},
};

use crate::layouts::{
    GBFVCiphertextPrepared, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVPlaintextModulusPreparedInfos,
    GBFVPlaintextPrepared, GBFVPlaintextScaled, plaintext_scaled_layout,
};

/// Allocates, sizes and prepares [`GBFVPlaintextModulusPrepared`] on a module.
///
/// The preparation is setup: it computes the inverse of `t` on the torus with big integers on
/// the host, uploads it and `t`, one transfer each, into the arena, and prepares both into a
/// context allocated once.
pub trait GBFVPlaintextModulusPreparedFactory<BE: Backend<ZnxWord = i64>>
where
    Self: Sized
        + CnvPVecAlloc<BE>
        + CnvPVecBytesOf
        + CnvOps<BE>
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>
        + GLWEPlaintextBytesOf<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEPlaintextAlloc,
{
    /// The context of the layout of `infos`, without a plaintext modulus: encryption and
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
        let n: usize = infos.n().as_usize();
        [
            self.cnv_pvec_left_bytes_of(n, 1, infos.tau_layout().size(), PrepareHint::Reuse),
            self.cnv_pvec_right_bytes_of(n, 1, infos.t_layout().size(), PrepareHint::Reuse),
            self.glwe_plaintext_bytes_of_from_infos(&infos.t_layout()),
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .expect("gbfv plaintext modulus: byte size overflows usize")
    }

    /// Scratch of [`Self::gbfv_plaintext_modulus_prepare_host`] into a context of the layout
    /// of `infos`: one staged plaintext and its preparation at a time.
    fn gbfv_plaintext_modulus_prepare_host_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let (tau, t) = (infos.tau_layout(), infos.t_layout());
        let staged = |bytes: usize, prepare: usize| {
            BE::scratch_aligned(bytes)
                .checked_add(prepare)
                .expect("gbfv plaintext modulus preparation: scratch size overflows usize")
        };
        staged(
            self.glwe_plaintext_bytes_of_from_infos(&tau),
            glwe_left_operand_prepare_tmp_bytes(self, tau.size(), &tau),
        )
        .max(staged(
            self.glwe_plaintext_bytes_of_from_infos(&t),
            glwe_right_operand_prepare_tmp_bytes(self, t.size(), &t),
        ))
    }

    /// Prepares `ptxt_mod` into `res`, overwriting the plaintext modulus, the inverse of `t`
    /// and `t` it holds.
    ///
    /// # Errors
    ///
    /// Before changing `res`, when `t` does not live in the ring of the layout of `res`, is
    /// wider than its [`t_k`](GBFVPlaintextModulusPreparedInfos::t_k), or `scratch` is below
    /// [`Self::gbfv_plaintext_modulus_prepare_host_tmp_bytes`].
    fn gbfv_plaintext_modulus_prepare_host(
        &self,
        res: &mut GBFVPlaintextModulusPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let tmp_bytes: usize = self.gbfv_plaintext_modulus_prepare_host_tmp_bytes(&*res);
        res.prepare_host(self, ptxt_mod, tmp_bytes, scratch)
    }
}

/// Allocates and sizes [`GBFVPlaintextPrepared`] on a module; the backend fills it with
/// [`GBFVMulOps::gbfv_plaintext_prepare`](crate::api::GBFVMulOps::gbfv_plaintext_prepare).
pub trait GBFVPlaintextPreparedFactory<BE: Backend>
where
    Self: Sized + CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    /// The prepared plaintext of the layout of `infos`, a plaintext modulus prepared or its
    /// layout, holding none yet: the multiplication refuses it until it is prepared.
    fn gbfv_plaintext_prepared_alloc_from_infos<A>(&self, infos: &A) -> GBFVPlaintextPrepared<BE>
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPlaintextPrepared::alloc_from_infos(self, infos)
    }

    fn gbfv_plaintext_prepared_bytes_of_from_infos<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        self.cnv_pvec_right_bytes_of(infos.n().as_usize(), 1, infos.t_layout().size(), PrepareHint::Reuse)
    }
}

/// Allocates and sizes [`GBFVPlaintextScaled`] on a module; the backend fills it with
/// [`GBFVAddOps::gbfv_plaintext_scale`](crate::api::GBFVAddOps::gbfv_plaintext_scale).
pub trait GBFVPlaintextScaledFactory<BE: Backend>
where
    Self: Sized + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc + GLWEPlaintextBytesOf<BE>,
{
    /// The scaled plaintext of the ciphertext layout of `infos`, a plaintext modulus prepared
    /// or its layout, holding none yet: the addition refuses it until it is scaled.
    fn gbfv_plaintext_scaled_alloc_from_infos<A>(&self, infos: &A) -> GBFVPlaintextScaled<BE>
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVPlaintextScaled::alloc_from_infos(self, infos)
    }

    fn gbfv_plaintext_scaled_bytes_of_from_infos<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        self.glwe_plaintext_bytes_of_from_infos(&plaintext_scaled_layout(infos))
    }
}

/// Allocates and sizes [`GBFVCiphertextPrepared`] on a module; the backend fills it with
/// [`GBFVMulOps::gbfv_ciphertext_prepare`](crate::api::GBFVMulOps::gbfv_ciphertext_prepare).
pub trait GBFVCiphertextPreparedFactory<BE: Backend>
where
    Self: Sized + CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    /// The prepared ciphertext of the layout of `ct_infos`, for the plaintext modulus prepared
    /// as `ptxt_mod_infos` (or its layout), holding none yet: the multiplication refuses it
    /// until it is prepared.
    fn gbfv_ciphertext_prepared_alloc_from_infos<C, P>(&self, ct_infos: &C, ptxt_mod_infos: &P) -> GBFVCiphertextPrepared<BE>
    where
        C: GLWEInfos,
        P: GBFVPlaintextModulusPreparedInfos,
    {
        GBFVCiphertextPrepared::alloc_from_infos(self, ct_infos, ptxt_mod_infos)
    }

    fn gbfv_ciphertext_prepared_bytes_of_from_infos<C, P>(&self, ct_infos: &C, ptxt_mod_infos: &P) -> usize
    where
        C: GLWEInfos,
        P: GBFVPlaintextModulusPreparedInfos,
    {
        let size: usize = (ct_infos.k().as_usize() + ptxt_mod_infos.t_k().as_usize()).div_ceil(ct_infos.base2k().as_usize());
        self.cnv_pvec_left_bytes_of(
            ct_infos.n().as_usize(),
            ct_infos.rank().as_usize() + 1,
            size,
            PrepareHint::Reuse,
        )
    }
}
