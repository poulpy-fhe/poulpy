//! Public inner product of GBFV bootstrapping.

use anyhow::Result;
use poulpy_core::layouts::{
    GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, TorusPrecision, prepared::GGLWEPreparedBackendRef,
};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{GBFVGrid, GBFVInfos, SetGBFVInfos},
    oep::GBFVInnerProductImpl,
};

/// The inner product of GBFV bootstrapping, Magma's `InnerProduct`: a ciphertext of `m` under the
/// BFV modulus `p` becomes a nearly noiseless one of `p m + e'` under `M = p^2` (ring
/// bootstrapping) or of `m + e'` under `M = p` (field bootstrapping), `M` the modulus of `grid`,
/// with `e'` the small rounding error of a sparse secret.
///
/// It runs Magma's steps with the sparse-secret encapsulation keys `dense_to_sparse` and
/// `sparse_to_dense` that CKKS generates
/// ([`EncapsulationKeysLayout::generate_keys`](poulpy_ckks::layouts::EncapsulationKeysLayout::generate_keys)):
/// 1. the switch of `a` with `dense_to_sparse` into a sparse ciphertext of precision `sparse_k`,
///    Magma's modulus switch to `sparse_q = 2^sparse_k` and key switch, the core key switch
///    after the normalization of `a` at `sparse_k`;
/// 2. its rounding to the grid of `M` into `dst`, Magma's modulus switch to `M` and
///    `ScaleAndRound`, which records `M` ([`GBFVGridOps`](crate::api::GBFVGridOps));
/// 3. the switch of `dst` back to the dense secret with `sparse_to_dense`.
///
/// The rounding multiplies the error of the sparse ciphertext by `M`, so `sparse_k` must exceed
/// `log2(M)` with the margin of that error, and `dst` must be wide enough for the switch back.
/// The result records `M` and has no noise estimate.
///
/// # Errors
///
/// Before writing, when the ciphertext records no plaintext modulus or one that is not an
/// integer `p` with `M = p` or `M = p^2`, the destination and the ciphertext differ in degree,
/// `base2k` or rank or exceed the module degree, `sparse_k` is zero, a key does not cover its
/// input (`dense_to_sparse` the ciphertext at the smaller of its precision and `sparse_k`,
/// `sparse_to_dense` the destination) or has another degree, `base2k` or rank than the
/// ciphertext, or `scratch` is below [`Self::gbfv_inner_product_tmp_bytes`].
pub trait GBFVInnerProductOps<BE: GBFVInnerProductImpl> {
    /// Scratch of [`Self::gbfv_inner_product`] for a destination of the layout of `res_infos`, a
    /// ciphertext of the layout of `a_infos`, the sparse precision `sparse_k` and keys of the
    /// layouts of `dense_to_sparse_infos` and `sparse_to_dense_infos`.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_inner_product_tmp_bytes<R, A, K1, K2>(
        &self,
        res_infos: &R,
        a_infos: &A,
        grid: &GBFVGrid<BE>,
        sparse_k: TorusPrecision,
        dense_to_sparse_infos: &K1,
        sparse_to_dense_infos: &K2,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K1: GGLWEInfos,
        K2: GGLWEInfos;

    /// Writes the inner product of `a` into `dst`.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_inner_product<D, A>(
        &self,
        grid: &GBFVGrid<BE>,
        dst: &mut D,
        a: &A,
        sparse_k: TorusPrecision,
        dense_to_sparse: &GGLWEPreparedBackendRef<'_, BE>,
        sparse_to_dense: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos;
}
