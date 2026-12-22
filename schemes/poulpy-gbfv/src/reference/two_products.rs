//! The two chained core products of the mod up and the plaintext modulus raise: the ciphertext by
//! a first constant into a ciphertext carved from the arena, then that by a second constant into
//! the destination.

use poulpy_core::{
    GLWEMulPlain, ScratchArenaTakeGLWE,
    api::GLWEBytesOf,
    layouts::{GLWEInfos, GLWELayout, GLWEPlaintext, GLWEToBackendMut, GLWEToBackendRef},
};
use poulpy_hal::layouts::{Backend, ScratchArena};

/// Scratch of [`two_products`] for a destination of the layout of `res_infos`, a ciphertext of
/// the layout of `a_infos` and the carved ciphertext of layout `mid`: the carved ciphertext beside
/// the larger of the two core products. `context` prefixes the panic on an overflow of `usize`.
pub(crate) fn two_products_tmp_bytes<BE, M, R, A>(
    module: &M,
    context: &str,
    res_infos: &R,
    a_infos: &A,
    mid: &GLWELayout,
    first: &GLWEPlaintext<BE::OwnedBuf, i64>,
    second: &GLWEPlaintext<BE::OwnedBuf, i64>,
) -> usize
where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPlain<BE> + GLWEBytesOf<BE> + ?Sized,
    R: GLWEInfos,
    A: GLWEInfos,
{
    let products: usize = module
        .glwe_mul_plain_tmp_bytes(mid, a_infos, first)
        .max(module.glwe_mul_plain_tmp_bytes(res_infos, mid, second));
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(mid))
        .checked_add(products)
        .unwrap_or_else(|| panic!("{context}: scratch size overflows usize"))
}

/// The core `glwe_mul_plain` of `a` by `first` at the offset 0 into a ciphertext of layout `mid`
/// carved from `scratch`, then the core `glwe_mul_plain` of it by `second` at `offset` into `res`.
/// The caller has checked `scratch` against [`two_products_tmp_bytes`].
#[expect(clippy::too_many_arguments, reason = "the operands of both products")]
pub(crate) fn two_products<BE, M, D, A>(
    module: &M,
    res: &mut D,
    a: &A,
    mid: &GLWELayout,
    first: &GLWEPlaintext<BE::OwnedBuf, i64>,
    second: &GLWEPlaintext<BE::OwnedBuf, i64>,
    offset: usize,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<ZnxWord = i64>,
    M: GLWEMulPlain<BE> + ?Sized,
    D: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
{
    let (mut carved, mut rest) = scratch.borrow().take_glwe_scratch(mid);
    module.glwe_mul_plain(0, &mut carved, a, first, &mut rest.borrow());
    module.glwe_mul_plain(offset, res, &carved, second, &mut rest);
}
