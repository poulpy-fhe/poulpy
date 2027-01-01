use crate::{
    api::GLWECmux,
    encoding::UnsignedInteger,
    layouts::{validation::check_staged_word, word_pack_tmp_bytes},
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::layouts::{Backend, Module};

mod div;
mod mul;
pub use div::*;
pub use mul::*;

fn staged_tmp_bytes<T: UnsignedInteger, BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    count: usize,
    res: &impl GLWEInfos,
    a: &impl GGSWInfos,
    b: &impl GGSWInfos,
    key: &impl GetAutomorphismKey<BE>,
    nested: impl Fn(&GLWEAutomorphismKeyPreparedBackendRef<'_, BE>) -> usize,
) -> usize
where
    Module<BE>: GLWEBytesOf<BE> + GLWECmux<BE> + GLWENormalize<BE> + GLWEPack<BE>,
{
    check_staged_word::<T>(module.n(), res, a);
    check_staged_word::<T>(module.n(), res, b);
    let work = module
        .glwe_cmux_tmp_bytes(res, res, a)
        .max(module.glwe_cmux_tmp_bytes(res, res, b))
        .max(module.glwe_normalize_tmp_bytes())
        .max(word_pack_tmp_bytes(module, res, key, nested));
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(res))
        .checked_mul(count)
        .and_then(|bytes| bytes.checked_add(work))
        .expect("staged word scratch size overflow")
}
