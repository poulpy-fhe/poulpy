use anyhow::Result;
use poulpy_core::layouts::{
    GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, TorusPrecision, prepared::GGLWEPreparedBackendRef,
};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    layouts::{GBFVGrid, GBFVInfos, SetGBFVInfos},
    oep::{
        GBFVGridImpl, GBFVKeyswitchImpl,
        derived::inner_product::{gbfv_inner_product_derived, gbfv_inner_product_tmp_bytes_derived},
    },
};

/// Backend contract of [`GBFVInnerProductOps`](crate::api::GBFVInnerProductOps).
///
/// Both methods are derived defaults composing the key switch and the grid rounding through the
/// selected backend; [`impl_gbfv_inner_product_derived_full!`](crate::impl_gbfv_inner_product_derived_full)
/// selects them.
///
/// # Safety
/// An override reproduces the default bodies bit for bit, reports in
/// [`Self::gbfv_inner_product_tmp_bytes`] a bound that covers its body, and refuses as the
/// defaults do. The memory, layout, synchrony and aliasing rules of
/// `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GBFVInnerProductImpl: GBFVKeyswitchImpl + GBFVGridImpl {
    /// Default body: `gbfv_inner_product_tmp_bytes_derived`, the sparse ciphertext beside the
    /// larger of its key switch and the rounding, or the switch back to the dense secret.
    fn gbfv_inner_product_tmp_bytes<R, A, K1, K2>(
        module: &Module<Self>,
        res_infos: &R,
        a_infos: &A,
        grid: &GBFVGrid<Self>,
        sparse_k: TorusPrecision,
        dense_to_sparse_infos: &K1,
        sparse_to_dense_infos: &K2,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K1: GGLWEInfos,
        K2: GGLWEInfos,
    {
        gbfv_inner_product_tmp_bytes_derived(
            module,
            res_infos,
            a_infos,
            grid,
            sparse_k,
            dense_to_sparse_infos,
            sparse_to_dense_infos,
        )
    }

    /// Default body: `gbfv_inner_product_derived`, the checks of every step, then
    /// [`GBFVKeyswitchImpl::gbfv_keyswitch_into`] with `dense_to_sparse` into a sparse
    /// ciphertext of precision `sparse_k` carved from the arena,
    /// [`GBFVGridImpl::gbfv_round_to_grid`] of it into `dst`, and
    /// [`GBFVKeyswitchImpl::gbfv_keyswitch_assign`] of `dst` with `sparse_to_dense`.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_inner_product<D, A>(
        module: &Module<Self>,
        grid: &GBFVGrid<Self>,
        dst: &mut D,
        a: &A,
        sparse_k: TorusPrecision,
        dense_to_sparse: &GGLWEPreparedBackendRef<'_, Self>,
        sparse_to_dense: &GGLWEPreparedBackendRef<'_, Self>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<Self> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos + GBFVInfos,
    {
        gbfv_inner_product_derived(module, grid, dst, a, sparse_k, dense_to_sparse, sparse_to_dense, scratch)
    }
}

/// Selects the derived inner product of `GBFVInnerProductImpl` for `$be`.
#[macro_export]
macro_rules! impl_gbfv_inner_product_derived_full {
    ($be:ty) => {
        unsafe impl $crate::oep::GBFVInnerProductImpl for $be {}
    };
}
pub use crate::impl_gbfv_inner_product_derived_full;
