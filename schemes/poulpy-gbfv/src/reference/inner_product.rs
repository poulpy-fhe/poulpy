//! Reference inner product of GBFV bootstrapping, composed of the core key switch and the GBFV
//! grid rounding: the sparse-secret encapsulation around the rounding to the grid of `p` or
//! `p^2`, Magma's `InnerProduct`.
//!
//! A key switch rewrites the mask of a ciphertext from one secret to another and leaves its
//! phase, so the message `m / t`, in place: both switches are the core key switch, on the
//! encapsulation keys CKKS generates.

use anyhow::Result;
use poulpy_core::{
    GLWEKeyswitch, GLWEShift,
    api::GLWEBytesOf,
    layouts::{
        GGLWEInfos, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, TorusPrecision,
        prepared::GGLWEPreparedBackendRef,
    },
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Module, ScratchArena},
};

use crate::{
    api::GBFVGridOps,
    layouts::{
        GBFVGrid, GBFVInfos, ScratchArenaTakeGBFVCiphertext, SetGBFVInfos,
        validation::{check_inner_product_operands, check_keyswitch_key, check_scratch},
    },
    oep::GBFVGridImpl,
};

/// The layout of the sparse ciphertext: that of `a` at the precision `sparse_k`.
fn sparse_layout<A: GLWEInfos>(a: &A, sparse_k: TorusPrecision) -> GLWELayout {
    GLWELayout {
        n: a.n(),
        base2k: a.base2k(),
        k: sparse_k,
        rank: a.rank(),
    }
}

/// Reference bodies of [`GBFVInnerProductImpl`](crate::oep::GBFVInnerProductImpl), which
/// [`impl_gbfv_inner_product_reference_full!`](crate::impl_gbfv_inner_product_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVInnerProductReference<BE: GBFVGridImpl> {
    /// Scratch of [`Self::gbfv_inner_product_reference`]: the sparse ciphertext beside the
    /// larger of its key switch, into it or in place, the shift that normalizes the input into
    /// it and the rounding, or the switch of the destination back to the dense secret.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_inner_product_tmp_bytes_reference<R, A, K1, K2>(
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
        K2: GGLWEInfos,
        Self: GLWEKeyswitch<BE> + GLWEShift<BE> + GLWEBytesOf<BE> + GBFVGridOps<BE>,
    {
        let sparse: GLWELayout = sparse_layout(a_infos, sparse_k);
        let carve: usize = BE::scratch_aligned(self.glwe_bytes_of_from_infos(&sparse));
        let encapsulated: usize = self
            .glwe_keyswitch_tmp_bytes(&sparse, a_infos, dense_to_sparse_infos)
            .max(self.glwe_keyswitch_tmp_bytes(&sparse, &sparse, dense_to_sparse_infos))
            .max(self.glwe_shift_tmp_bytes(sparse.max_size()))
            .max(self.gbfv_round_to_grid_tmp_bytes(res_infos.n().as_usize(), grid));
        (carve + encapsulated).max(self.glwe_keyswitch_tmp_bytes(res_infos, res_infos, sparse_to_dense_infos))
    }

    /// Writes the inner product of `a` into `dst`: the core `glwe_keyswitch` of `a` with
    /// `dense_to_sparse` into a sparse ciphertext of precision `sparse_k` carved from the arena
    /// (when it is narrower than `a`, `a` is first normalized into it by `glwe_lsh` with a zero
    /// shift and switched in place, so the key covers the narrower width), its rounding to the
    /// grid into `dst` with [`GBFVGridOps::gbfv_round_to_grid`], and the core
    /// `glwe_keyswitch_assign` of `dst` with `sparse_to_dense`. `dst` records the modulus of
    /// the grid and no noise estimate. Every step is checked first, so that none refuses after
    /// the first write: it refuses, before writing, the operands
    /// [`GBFVInnerProductOps::gbfv_inner_product`](crate::api::GBFVInnerProductOps::gbfv_inner_product)
    /// documents.
    #[allow(clippy::too_many_arguments)]
    fn gbfv_inner_product_reference<D, A>(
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
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        Self: ModuleN + GLWEKeyswitch<BE> + GLWEShift<BE> + GLWEBytesOf<BE> + GBFVGridOps<BE>,
    {
        const OP: &str = "gbfv_inner_product";
        let recorded = check_inner_product_operands(OP, self.n(), &*dst, a, grid.modulus(), sparse_k)?.clone();
        let sparse: GLWELayout = sparse_layout(a, sparse_k);
        check_keyswitch_key(OP, &sparse, dense_to_sparse, a.k().min(sparse_k))?;
        check_keyswitch_key(OP, &*dst, sparse_to_dense, dst.k())?;
        check_scratch(
            OP,
            self.gbfv_inner_product_tmp_bytes_reference(&*dst, a, grid, sparse_k, dense_to_sparse, sparse_to_dense),
            scratch.available(),
        )?;
        {
            let (mut encapsulated, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&sparse);
            if sparse.k < a.k() {
                self.glwe_lsh(&mut encapsulated, a, 0, &mut rest);
                self.glwe_keyswitch_assign(&mut encapsulated, dense_to_sparse, &mut rest);
            } else {
                self.glwe_keyswitch(&mut encapsulated, a, dense_to_sparse, &mut rest);
            }
            encapsulated.set_ptxt_mod(recorded);
            self.gbfv_round_to_grid(grid, dst, &encapsulated, &mut rest)?;
        }
        self.glwe_keyswitch_assign(dst, sparse_to_dense, scratch);
        dst.set_noise(None);
        Ok(())
    }
}

impl<BE: GBFVGridImpl> GBFVInnerProductReference<BE> for Module<BE> {}
