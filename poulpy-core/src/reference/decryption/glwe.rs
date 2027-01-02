use poulpy_hal::{
    api::{
        ModuleN, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft, SvpApplyDftToDftAssign, VecZnxBigAddAssign,
        VecZnxBigBytesOf, VecZnxBigFromSmall, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxDftApply, VecZnxDftBytesOf,
        VecZnxIdftApply, VecZnxIdftApplyTmpBytes,
    },
    layouts::{Backend, Ring, ScratchArena, VecZnxBackendRef, VecZnxBigToBackendRef, VecZnxDftToBackendRef},
};

pub use crate::api::GLWEDecrypt;
use crate::layouts::operand_degree;
use crate::{
    ScratchArenaTakeGLWE,
    api::{GLWEBytesOf, GLWENormalize},
    layouts::{
        Base2K, GLWEBackendMut, GLWEBackendRef, GLWEInfos, GLWEMaskToBackendRef, GLWEToBackendMut, GLWEToBackendRef, LWEInfos,
        SetBase2k,
        prepared::{GLWESecretPreparedBackendRef, GLWESecretPreparedToBackendRef},
    },
};

pub fn glwe_decrypt_tmp_bytes_reference<M, BE: Backend, A, Rg: Ring>(module: &M, infos: &A) -> usize
where
    M: ModuleN
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxBigNormalizeTmpBytes
        + VecZnxIdftApplyTmpBytes
        + GLWENormalize<BE, Rg>
        + GLWEBytesOf<BE>,
    A: GLWEInfos,
{
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(infos))
        + glwe_decrypt_body_tmp_bytes::<M, _>(module, infos, infos.rank().into()).max(module.glwe_normalize_tmp_bytes())
}

/// `rank` counts the mask columns, which outnumber the rank of `infos` for a tensor.
pub(crate) fn glwe_decrypt_body_tmp_bytes<M, A>(module: &M, infos: &A, rank: usize) -> usize
where
    M: ModuleN + VecZnxDftBytesOf + VecZnxBigBytesOf + VecZnxBigNormalizeTmpBytes + VecZnxIdftApplyTmpBytes,
    A: GLWEInfos,
{
    let size: usize = infos.size();
    let n: usize = operand_degree(module.n(), &[infos.n()]);

    let lvl_0: usize = module.vec_znx_big_bytes_of(n, 1, size);
    let lvl_1: usize = (module.vec_znx_dft_bytes_of(n, rank, size)
        + module.vec_znx_big_bytes_of(n, rank, size)
        + module.vec_znx_idft_apply_tmp_bytes())
    .max(module.vec_znx_big_normalize_tmp_bytes());

    lvl_0 + lvl_1
}

pub fn glwe_decrypt_reference<M, BE: Backend, R, P, S, Rg: Ring>(
    module: &M,
    res: &R,
    pt: &mut P,
    sk: &S,
    scratch: &mut ScratchArena<'_, BE>,
) where
    M: ModuleN
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxDftApply<BE, Rg>
        + SvpApplyDftToDftAssign<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + GLWENormalize<BE, Rg>
        + GLWEBytesOf<BE>,
    R: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    P: GLWEToBackendMut<BE, Rg> + GLWEInfos + SetBase2k,
    S: GLWESecretPreparedToBackendRef<BE, Rg> + GLWEInfos,
{
    operand_degree(module.n(), &[res.n(), pt.n(), sk.n()]);
    assert!(
        res.to_backend_ref().rank() == sk.to_backend_ref().rank(),
        "the ciphertext rank differs from the secret's rank"
    );
    assert!(
        scratch.available() >= glwe_decrypt_tmp_bytes_reference::<M, BE, _, Rg>(module, res),
        "scratch.available() < GLWEDecrypt::glwe_decrypt_tmp_bytes"
    );
    let tmp_bytes: usize = glwe_decrypt_tmp_bytes_reference::<M, BE, _, Rg>(module, res);
    {
        let (mut res_tmp, mut scratch) = scratch.borrow().take_glwe_scratch(res);
        let res = if res.is_canonical() {
            res.to_backend_ref()
        } else {
            module.glwe_normalize(&mut res_tmp, res, &mut scratch.borrow());
            res_tmp.to_backend_ref()
        };
        let mut pt_backend = pt.to_backend_mut();
        let sk_backend = sk.to_backend_ref();

        glwe_decrypt_backend_inner(module, &res, &mut pt_backend, &sk_backend, &mut scratch);
    }
    scratch.wipe(tmp_bytes);
}

pub(crate) fn glwe_decrypt_backend_inner<'arena, 'scratch, M, BE: Backend, Rg: Ring>(
    module: &M,
    res: &GLWEBackendRef<'_, BE, Rg>,
    pt: &mut GLWEBackendMut<'_, BE, Rg>,
    sk: &GLWESecretPreparedBackendRef<'_, BE, Rg>,
    scratch: &'scratch mut ScratchArena<'arena, BE>,
) where
    M: ModuleN
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxDftApply<BE, Rg>
        + SvpApplyDftToDftAssign<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    assert!(res.rank() == sk.rank(), "the ciphertext rank differs from the secret's rank");
    operand_degree(module.n(), &[res.n(), pt.n(), sk.n()]);
    assert!(
        scratch.available() >= glwe_decrypt_body_tmp_bytes::<M, _>(module, res, res.rank().into()),
        "scratch.available() < GLWEDecrypt::glwe_decrypt_tmp_bytes"
    );

    phase_backend_inner(
        module,
        &res.data,
        Some(0),
        1,
        res.rank().into(),
        res.base2k(),
        res.size(),
        pt,
        sk,
        scratch,
    );
}

/// Normalizes into `pt` the column `body` of `data`, if any, plus the products of
/// its `rank` columns from `mask` with the secret's.
#[allow(clippy::too_many_arguments)]
fn phase_backend_inner<'arena, 'scratch, M, BE: Backend, Rg: Ring>(
    module: &M,
    data: &VecZnxBackendRef<'_, BE, Rg>,
    body: Option<usize>,
    mask: usize,
    rank: usize,
    base2k: Base2K,
    size: usize,
    pt: &mut GLWEBackendMut<'_, BE, Rg>,
    sk: &GLWESecretPreparedBackendRef<'_, BE, Rg>,
    scratch: &'scratch mut ScratchArena<'arena, BE>,
) where
    M: ModuleN
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxDftApply<BE, Rg>
        + SvpApplyDftToDftAssign<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
{
    let n: usize = data.n();
    let (mut c0_big, mut scratch_1) = scratch.borrow().take_vec_znx_big_scratch(n, 1, size);
    if let Some(body) = body {
        module.vec_znx_big_from_small(1, &mut c0_big, 0, data, body);
    }

    {
        let (mut products, mut scratch_2) = scratch_1.borrow().take_vec_znx_dft_scratch(n, rank, size);
        module.vec_znx_dft_apply(rank, 1, 0, &mut products, 0, data, mask);
        module.svp_apply_dft_to_dft_assign(rank, &mut products, 0, &sk.data, 0, 1);
        let products = products.to_backend_ref();
        // Without a body, the first product starts the sum.
        let first = usize::from(body.is_none()).min(rank);
        module.vec_znx_idft_apply(first, &mut c0_big, 0, &products, 0, &mut scratch_2.borrow());
        let (mut products_big, mut scratch_3) = scratch_2.take_vec_znx_big_scratch(n, rank - first, size);
        module.vec_znx_idft_apply(rank - first, &mut products_big, 0, &products, first, &mut scratch_3);
        let products_big = products_big.to_backend_ref();
        for col in 0..rank - first {
            module.vec_znx_big_add_assign(1, &mut c0_big, 0, &products_big, col);
        }
    }

    let c0_big_ref = c0_big.to_backend_ref();
    let pt_base2k = pt.base2k();
    let pt_k = pt.k().as_usize();
    let _ = scratch_1.apply_mut(|scratch| {
        module.vec_znx_big_normalize(
            1,
            &mut pt.data,
            pt_base2k.into(),
            pt_k,
            0,
            0,
            &c0_big_ref,
            base2k.into(),
            0,
            &mut [],
            scratch,
        )
    });
}

pub fn glwe_mask_inner_product_tmp_bytes_reference<M, A>(module: &M, infos: &A) -> usize
where
    M: ModuleN + VecZnxDftBytesOf + VecZnxBigBytesOf + VecZnxBigNormalizeTmpBytes + VecZnxIdftApplyTmpBytes,
    A: GLWEInfos,
{
    glwe_decrypt_body_tmp_bytes::<M, _>(module, infos, infos.rank().into())
}

/// Writes into `res` the inner product of the canonical `mask` with `sk`.
pub fn glwe_mask_inner_product_reference<M, BE: Backend, R, A, S, Rg: Ring>(
    module: &M,
    res: &mut R,
    mask: &A,
    sk: &S,
    scratch: &mut ScratchArena<'_, BE>,
) where
    M: ModuleN
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxDftApply<BE, Rg>
        + SvpApplyDftToDftAssign<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos + SetBase2k,
    A: GLWEMaskToBackendRef<BE, Rg> + GLWEInfos,
    S: GLWESecretPreparedToBackendRef<BE, Rg> + GLWEInfos,
{
    operand_degree(module.n(), &[res.n(), mask.n(), sk.n()]);
    assert!(mask.rank().as_usize() > 0, "GLWE mask rank must be positive");
    assert!(mask.rank() == sk.rank(), "GLWE mask and secret key ranks must match");
    let tmp_bytes: usize = glwe_mask_inner_product_tmp_bytes_reference::<M, _>(module, mask);
    assert!(
        scratch.available() >= tmp_bytes,
        "scratch.available() < GLWEMaskInnerProduct::glwe_mask_inner_product_tmp_bytes"
    );
    {
        let mask = mask.to_mask_backend_ref();
        assert!(mask.is_canonical(), "GLWE mask must be canonical");
        let (mut res, sk) = (res.to_backend_mut(), sk.to_backend_ref());
        phase_backend_inner(
            module,
            &mask.data,
            None,
            mask.col(0),
            mask.rank().as_usize(),
            mask.base2k(),
            mask.size(),
            &mut res,
            &sk,
            scratch,
        );
    }
    scratch.wipe(tmp_bytes);
}
