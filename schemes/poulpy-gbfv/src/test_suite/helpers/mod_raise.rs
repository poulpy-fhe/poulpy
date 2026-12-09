//! The mod raise on exactly its query, and the sparse precision the tests run it at.

use anyhow::Result;
use dashu_int::ops::BitTest;
use poulpy_core::{
    layouts::{GGLWEPreparedToBackendRef, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVModRaiseOps,
    layouts::{GBFVCiphertextOwned, GBFVModRaisePrepared, GBFVPlaintextModulus},
    oep::GBFVModRaiseImpl,
    test_suite::helpers::{
        TestLayouts,
        encryption::{CT_BASE2K, CiphertextState, PreparedSwitchingKey},
    },
};

/// The mod raise of the tests.
pub(crate) trait ModRaiseTestOps<BE: Backend> {
    /// Runs the mod raise of `a` into `dst` with `mod_raise` at the sparse precision
    /// `sparse_k`, in an arena of `bytes`, or of exactly its query.
    #[allow(clippy::too_many_arguments)]
    fn mod_raise(
        &self,
        mod_raise: &GBFVModRaisePrepared<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        sparse_k: usize,
        dense_to_sparse: &PreparedSwitchingKey<BE>,
        sparse_to_dense: &PreparedSwitchingKey<BE>,
        bytes: Option<usize>,
    ) -> Result<()>
    where
        BE: GBFVModRaiseImpl;
}

impl<BE: Backend> ModRaiseTestOps<BE> for Module<BE> {
    fn mod_raise(
        &self,
        mod_raise: &GBFVModRaisePrepared<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        sparse_k: usize,
        dense_to_sparse: &PreparedSwitchingKey<BE>,
        sparse_to_dense: &PreparedSwitchingKey<BE>,
        bytes: Option<usize>,
    ) -> Result<()>
    where
        BE: GBFVModRaiseImpl,
    {
        let sparse_k: TorusPrecision = TorusPrecision(sparse_k as u32);
        let bytes: usize = bytes
            .unwrap_or_else(|| self.gbfv_mod_raise_tmp_bytes(sparse_k, &*dst, a, mod_raise, dense_to_sparse, sparse_to_dense));
        CiphertextState::unchanged::<BE, _>(&[a], || {
            with_scratch::<BE, _>(bytes, |scratch| {
                self.gbfv_mod_raise(
                    sparse_k,
                    dst,
                    a,
                    mod_raise,
                    &dense_to_sparse.to_backend_ref(),
                    &sparse_to_dense.to_backend_ref(),
                    scratch,
                )
            })
        })
    }
}

impl TestLayouts {
    /// The sparse precision of the mod raise for the BFV modulus `p`: four limbs past `p^2`, as
    /// the rounding multiplies the error of the sparse ciphertext by `M <= p^2`.
    pub(crate) fn mod_raise_sparse_k(p: &GBFVPlaintextModulus) -> usize {
        (p.square().unwrap().characteristic().bit_len() / CT_BASE2K + 4) * CT_BASE2K
    }
}
