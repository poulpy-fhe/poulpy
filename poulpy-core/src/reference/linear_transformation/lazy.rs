//! Lazy DFT-domain giant rotations.
//!
//! Implements the ROT piece of docs/guides/linear_transformation.md. The PROD
//! result rides through giant rotations in `VecZnxDft`: mask columns are still
//! normalized through scratch BIG/SMALL before key-switching because gadget
//! decomposition requires limb-aligned input, but the body add, automorphism,
//! and cross-giant accumulation remain in DFT. The sub-limb `cnv_offset_lo`
//! shift is folded into the single final normalize at Phase C, which the giant-step loop runs.

use poulpy_hal::{
    api::{
        ModuleN, VecZnxBigAutomorphismAssignTmpBytes, VecZnxDftAddAssign, VecZnxDftBytesOf, VecZnxDftCopy,
        VecZnxIdftApplyTmpBytes,
    },
    layouts::{Backend, Ring, VecZnxDftBackendMut, VecZnxDftBackendRef},
};

use crate::{
    layouts::{GGLWEInfos, GLWEInfos},
    reference::keyswitching::GLWEKeyswitchInternal,
};

pub(super) fn glwe_lazy_giant_automorphism_tmp_bytes<BE, M, R, K, Rg: Ring>(module: &M, a_infos: &R, key_infos: &K) -> usize
where
    BE: Backend,
    M: ModuleN + GLWEKeyswitchInternal<BE, Rg> + VecZnxBigAutomorphismAssignTmpBytes + VecZnxDftBytesOf + VecZnxIdftApplyTmpBytes,
    R: GLWEInfos,
    K: GGLWEInfos,
{
    let cols = a_infos.rank().as_usize() + 1;
    let key_size = key_infos.size();
    let lvl_0 = module.vec_znx_dft_bytes_of(a_infos.n().as_usize(), cols, key_size);
    let lvl_1 = module
        .glwe_keyswitch_internal_tmp_bytes(key_infos, a_infos, key_infos)
        .max(module.vec_znx_idft_apply_tmp_bytes())
        .max(module.vec_znx_big_automorphism_assign_tmp_bytes());

    lvl_0 + lvl_1
}

/// Adds every column of `a` (DFT) into `res` (DFT).
pub(super) fn glwe_dft_add_dft_assign<BE, M, Rg: Ring>(
    module: &M,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
) where
    BE: Backend,
    M: VecZnxDftAddAssign<BE, Rg>,
{
    let cols = res.cols();
    assert_eq!(a.cols(), cols);
    for col in 0..cols {
        module.vec_znx_dft_add_assign(res, col, a, col);
    }
}

/// Copies every column of `a` (DFT) into `res` (DFT), zeroing limbs outside
/// the source active size.
pub(super) fn glwe_dft_copy_dft<BE, M, Rg: Ring>(
    module: &M,
    res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
) where
    BE: Backend,
    M: VecZnxDftCopy<BE, Rg>,
{
    let cols = res.cols();
    assert_eq!(a.cols(), cols);
    for col in 0..cols {
        module.vec_znx_dft_copy(1, 0, res, col, a, col);
    }
}
