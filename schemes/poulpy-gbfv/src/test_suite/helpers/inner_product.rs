//! The inner product on exactly its query, and the sparse precision the tests run it at.

use anyhow::Result;
use dashu_int::ops::BitTest;
use poulpy_core::{
    layouts::{GGLWEPreparedToBackendRef, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVInnerProductOps,
    layouts::{GBFVCiphertextOwned, GBFVGrid, GBFVPlaintextModulus},
    oep::GBFVInnerProductImpl,
    test_suite::helpers::{encryption::CT_BASE2K, keys::PreparedSwitchingKey},
};

/// Runs the inner product of `a` into `dst` on `grid` at the sparse precision `sparse_k`, in an
/// arena of `bytes`, or of exactly its query.
#[allow(clippy::too_many_arguments)]
pub(crate) fn inner_product<BE: GBFVInnerProductImpl>(
    module: &Module<BE>,
    grid: &GBFVGrid<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    sparse_k: usize,
    dense_to_sparse: &PreparedSwitchingKey<BE>,
    sparse_to_dense: &PreparedSwitchingKey<BE>,
    bytes: Option<usize>,
) -> Result<()> {
    let sparse_k: TorusPrecision = TorusPrecision(sparse_k as u32);
    let bytes: usize =
        bytes.unwrap_or_else(|| module.gbfv_inner_product_tmp_bytes(sparse_k, &*dst, a, grid, dense_to_sparse, sparse_to_dense));
    with_scratch::<BE, _>(bytes, |scratch| {
        module.gbfv_inner_product(
            sparse_k,
            dst,
            a,
            grid,
            &dense_to_sparse.to_backend_ref(),
            &sparse_to_dense.to_backend_ref(),
            scratch,
        )
    })
}

/// The sparse precision of the inner product for the BFV modulus `p`: four limbs past `p^2`, as
/// the rounding multiplies the error of the sparse ciphertext by `M <= p^2`.
pub(crate) fn inner_product_sparse_k(p: &GBFVPlaintextModulus) -> usize {
    (p.square().unwrap().characteristic().bit_len() / CT_BASE2K + 4) * CT_BASE2K
}
