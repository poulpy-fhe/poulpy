//! The inner product of bootstrapping, composed of the GBFV key switch and grid rounding: the
//! sparse-secret encapsulation around the rounding to the grid of `p` or `p^2`, Magma's
//! `InnerProduct`.

use anyhow::Result;
use poulpy_core::{
    api::GLWEBytesOf,
    layouts::{
        GGLWEInfos, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, TorusPrecision,
        prepared::GGLWEPreparedBackendRef,
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use crate::{
    layouts::{
        GBFVGrid, GBFVInfos, ScratchArenaTakeGBFVCiphertext, SetGBFVInfos,
        validation::{check_inner_product_operands, check_keyswitch_key, check_scratch},
    },
    oep::GBFVInnerProductImpl,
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

pub(crate) fn gbfv_inner_product_tmp_bytes_derived<BE, R, A, K1, K2>(
    module: &Module<BE>,
    res_infos: &R,
    a_infos: &A,
    grid: &GBFVGrid<BE>,
    sparse_k: TorusPrecision,
    dense_to_sparse_infos: &K1,
    sparse_to_dense_infos: &K2,
) -> usize
where
    BE: GBFVInnerProductImpl,
    R: GLWEInfos,
    A: GLWEInfos,
    K1: GGLWEInfos,
    K2: GGLWEInfos,
{
    let sparse: GLWELayout = sparse_layout(a_infos, sparse_k);
    let carve: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&sparse));
    let encapsulated: usize = BE::gbfv_keyswitch_tmp_bytes(module, &sparse, a_infos, dense_to_sparse_infos)
        .max(BE::gbfv_round_to_grid_tmp_bytes(module, res_infos.n().as_usize(), grid));
    (carve + encapsulated).max(BE::gbfv_keyswitch_tmp_bytes(
        module,
        res_infos,
        res_infos,
        sparse_to_dense_infos,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gbfv_inner_product_derived<BE, D, A>(
    module: &Module<BE>,
    grid: &GBFVGrid<BE>,
    dst: &mut D,
    a: &A,
    sparse_k: TorusPrecision,
    dense_to_sparse: &GGLWEPreparedBackendRef<'_, BE>,
    sparse_to_dense: &GGLWEPreparedBackendRef<'_, BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GBFVInnerProductImpl + Backend,
    D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
{
    const OP: &str = "gbfv_inner_product";
    // Every step is checked here, so that no step refuses after the first write.
    check_inner_product_operands(OP, module.n(), &*dst, a, grid.modulus(), sparse_k)?;
    let sparse: GLWELayout = sparse_layout(a, sparse_k);
    check_keyswitch_key(OP, &sparse, dense_to_sparse, a.k().min(sparse_k))?;
    check_keyswitch_key(OP, &*dst, sparse_to_dense, dst.k())?;
    check_scratch(
        OP,
        BE::gbfv_inner_product_tmp_bytes(module, &*dst, a, grid, sparse_k, dense_to_sparse, sparse_to_dense),
        scratch.available(),
    )?;
    {
        let (mut encapsulated, mut rest) = scratch.borrow().take_gbfv_ciphertext_scratch(&sparse);
        BE::gbfv_keyswitch_into(module, &mut encapsulated, a, dense_to_sparse, &mut rest)?;
        BE::gbfv_round_to_grid(module, grid, dst, &encapsulated, &mut rest)?;
    }
    BE::gbfv_keyswitch_assign(module, dst, sparse_to_dense, scratch)
}
