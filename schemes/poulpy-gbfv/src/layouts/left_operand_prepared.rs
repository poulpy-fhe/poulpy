//! The GBFV ciphertext prepared as the left operand of ciphertext multiplications.

use std::sync::Arc;

use poulpy_core::layouts::{Base2K, Degree, GLWEInfos, GLWELayout, LWEInfos, Rank, TorusPrecision};
use poulpy_hal::{
    api::CnvPVecAlloc,
    layouts::{Backend, CnvPVecLBackendRef, CnvPVecLOwned, CnvPVecLToBackendRef, PrepareHint},
};

use super::{GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPreparedInfos};

/// A GBFV ciphertext `b` prepared once as the left operand of ciphertext multiplications.
///
/// It holds `t b 2^-t_k`, the ciphertext times the plaintext modulus `t` that every product
/// with it needs, scaled down by the width `t_k` of `t` so it does not wrap, at the precision
/// `k + t_k`, prepared as a left convolution operand under [`PrepareHint::Reuse`]. A
/// multiplication by it transforms only its other operand and takes one product, with no
/// product by `t`. It records `t`, and its infos report the ciphertext it was prepared from.
///
/// Allocated by
/// [`gbfv_left_operand_prepared_alloc_from_infos`](crate::api::GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepared_alloc_from_infos)
/// without a ciphertext, and filled on the backend by
/// [`gbfv_left_operand_prepare`](crate::api::GBFVLeftOperandPreparedFactory::gbfv_left_operand_prepare).
pub struct GBFVLeftOperandPrepared<BE: Backend> {
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    prep: CnvPVecLOwned<BE>,
    layout: GLWELayout,
    t_k: TorusPrecision,
}

impl<BE: Backend> GBFVLeftOperandPrepared<BE> {
    /// The left operand of a ciphertext of the layout of `ct_infos`, for a plaintext modulus `t`
    /// of the width of `ptxt_mod_infos`, holding none yet.
    pub(crate) fn alloc_from_infos<M, C, P>(module: &M, ct_infos: &C, ptxt_mod_infos: &P) -> Self
    where
        M: CnvPVecAlloc<BE> + ?Sized,
        C: GLWEInfos,
        P: GBFVPlaintextModulusPreparedInfos,
    {
        let layout: GLWELayout = ct_infos.glwe_layout();
        let t_k: TorusPrecision = ptxt_mod_infos.t_k();
        Self {
            ptxt_mod: None,
            prep: module.cnv_pvec_left_alloc(
                layout.n.as_usize(),
                layout.rank.as_usize() + 1,
                scaled_size(&layout, t_k),
                PrepareHint::Reuse,
            ),
            layout,
            t_k,
        }
    }

    /// Records `t` once the prepared operand holds a ciphertext scaled by it.
    pub(crate) fn set_ptxt_mod(&mut self, ptxt_mod: Arc<GBFVPlaintextModulus>) {
        self.ptxt_mod = Some(ptxt_mod);
    }

    /// The prepared operand, for the preparation to write.
    pub(crate) fn cnv_mut(&mut self) -> &mut CnvPVecLOwned<BE> {
        &mut self.prep
    }

    /// The prepared convolution operand, `rank + 1` columns on the limbs of
    /// [`Self::scaled_k`].
    pub fn cnv(&self) -> &CnvPVecLOwned<BE> {
        &self.prep
    }

    /// The width `t_k` of `t` the ciphertext is scaled by.
    pub fn t_k(&self) -> TorusPrecision {
        self.t_k
    }

    /// The precision `k + t_k` of the scaled ciphertext.
    pub fn scaled_k(&self) -> TorusPrecision {
        TorusPrecision(
            self.layout
                .k
                .as_u32()
                .checked_add(self.t_k.as_u32())
                .expect("gbfv left operand: precision overflows u32"),
        )
    }

    /// The limbs of the prepared operand: `ceil((k + t_k) / base2k)`.
    pub fn scaled_size(&self) -> usize {
        scaled_size(&self.layout, self.t_k)
    }

    /// The layout of the scaled ciphertext it holds, at the precision [`Self::scaled_k`]: the
    /// [`scaled_by_t_layout`](GBFVPlaintextModulusPreparedInfos::scaled_by_t_layout) of its
    /// ciphertext.
    pub(crate) fn scaled_layout(&self) -> GLWELayout {
        GLWELayout {
            k: self.scaled_k(),
            ..self.layout
        }
    }
}

/// The limbs of a ciphertext of the layout of `infos` scaled by a `t` of width `t_k`.
pub(crate) fn scaled_size<A: GLWEInfos>(infos: &A, t_k: TorusPrecision) -> usize {
    infos
        .k()
        .as_usize()
        .checked_add(t_k.as_usize())
        .expect("gbfv left operand: precision overflows usize")
        .div_ceil(infos.base2k().as_usize())
}

impl<BE: Backend> GBFVInfos for GBFVLeftOperandPrepared<BE> {
    /// The plaintext modulus the ciphertext encrypts under, once prepared.
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }
}

// The infos report the ciphertext the operand is prepared from.
impl<BE: Backend> LWEInfos for GBFVLeftOperandPrepared<BE> {
    fn n(&self) -> Degree {
        self.layout.n
    }

    fn base2k(&self) -> Base2K {
        self.layout.base2k
    }

    fn max_size(&self) -> usize {
        self.layout.size()
    }

    fn k(&self) -> TorusPrecision {
        self.layout.k
    }
}

impl<BE: Backend> GLWEInfos for GBFVLeftOperandPrepared<BE> {
    fn rank(&self) -> Rank {
        self.layout.rank
    }
}

// The core products read the prepared ciphertext where it is, through its convolution operand.
impl<BE: Backend> CnvPVecLToBackendRef<BE> for GBFVLeftOperandPrepared<BE> {
    fn to_backend_ref(&self) -> CnvPVecLBackendRef<'_, BE> {
        self.prep.to_backend_ref()
    }
}
