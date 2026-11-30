//! The GBFV plaintext prepared as the right operand of a ciphertext multiplication.

use std::{fmt, sync::Arc};

use poulpy_core::layouts::{Base2K, Degree, GLWEInfos, GLWEPlaintextLayout, LWEInfos, Rank, TorusPrecision};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, CnvPVecRBackendRef, CnvPVecROwned, CnvPVecRToBackendRef, PrepareHint},
};

use super::{GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPreparedInfos};

/// A GBFV plaintext reduced modulo the plaintext modulus `t` and prepared as the right operand
/// of the products of the ciphertexts under `t`.
///
/// It holds the representative `round(t y)` of the plaintext `pt`, `y = round_k(pt tau)` its
/// message `pt / t` on the torus: the integer polynomial congruent to `pt` modulo `t` with
/// coefficients at most `|t|_1 (1/2 + 2^-base2k) + 1/2` in absolute value, which decryption
/// would return for a noiseless encryption of `pt`. It is stored, at the ciphertext degree
/// and `base2k` and on the width [`t_k`](GBFVPlaintextModulusPreparedInfos::t_k) of `t`, as a
/// prepared right convolution operand under [`PrepareHint::Reuse`], so no multiplication
/// transforms it again, and it records `t`.
///
/// Allocated by
/// [`gbfv_right_operand_prepared_alloc_from_infos`](crate::api::GBFVRightOperandPreparedFactory::gbfv_right_operand_prepared_alloc_from_infos)
/// without a plaintext, and filled on the backend by
/// [`gbfv_right_operand_prepare`](crate::api::GBFVRightOperandPreparedFactory::gbfv_right_operand_prepare).
pub struct GBFVRightOperandPrepared<BE: Backend> {
    ptxt_mod: Option<Arc<GBFVPlaintextModulus>>,
    prep: CnvPVecROwned<BE>,
    layout: GLWEPlaintextLayout,
}

impl<BE: Backend> GBFVRightOperandPrepared<BE> {
    /// The right operand of the layout of `infos`, holding none yet: the reduced
    /// plaintext at the ciphertext degree and `base2k`, on the width of `t`.
    pub(crate) fn alloc_from_infos<M, A>(module: &M, infos: &A) -> Self
    where
        M: CnvPVecAlloc<BE> + ?Sized,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        let layout: GLWEPlaintextLayout = infos.t_layout();
        Self {
            ptxt_mod: None,
            prep: module.cnv_pvec_right_alloc(layout.n.as_usize(), 1, layout.size(), PrepareHint::Reuse),
            layout,
        }
    }

    /// The bytes of [`Self::alloc_from_infos`].
    pub(crate) fn bytes_of_from_infos<M, A>(module: &M, infos: &A) -> usize
    where
        M: CnvPVecBytesOf + ?Sized,
        A: GBFVPlaintextModulusPreparedInfos,
    {
        module.cnv_pvec_right_bytes_of(infos.n().as_usize(), 1, infos.t_layout().size(), PrepareHint::Reuse)
    }

    /// Records `t` once the prepared operand holds a plaintext reduced modulo it.
    pub(crate) fn set_ptxt_mod(&mut self, ptxt_mod: Arc<GBFVPlaintextModulus>) {
        self.ptxt_mod = Some(ptxt_mod);
    }

    /// The prepared operand, for the preparation to write.
    pub(crate) fn cnv_mut(&mut self) -> &mut CnvPVecROwned<BE> {
        &mut self.prep
    }

    /// The prepared convolution operand, one column on the limbs of the width of `t`.
    pub fn cnv(&self) -> &CnvPVecROwned<BE> {
        &self.prep
    }
}

impl<BE: Backend> GBFVInfos for GBFVRightOperandPrepared<BE> {
    /// The plaintext modulus the plaintext is reduced modulo, once prepared.
    fn ptxt_mod(&self) -> Option<&Arc<GBFVPlaintextModulus>> {
        self.ptxt_mod.as_ref()
    }
}

impl<BE: Backend> LWEInfos for GBFVRightOperandPrepared<BE> {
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

impl<BE: Backend> GLWEInfos for GBFVRightOperandPrepared<BE> {
    fn rank(&self) -> Rank {
        Rank(0)
    }
}

// The core products read the prepared plaintext where it is, through its convolution operand.
impl<BE: Backend> CnvPVecRToBackendRef<BE> for GBFVRightOperandPrepared<BE> {
    fn to_backend_ref(&self) -> CnvPVecRBackendRef<'_, BE> {
        self.prep.to_backend_ref()
    }
}

/// The layout and whether it is prepared; the prepared operand is opaque.
impl<BE: Backend> fmt::Debug for GBFVRightOperandPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVRightOperandPrepared")
            .field("layout", &self.layout)
            .field("prepared", &self.ptxt_mod.is_some())
            .finish()
    }
}
