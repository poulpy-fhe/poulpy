use crate::{api::GLWECmux, encoding::UnsignedInteger, layouts::validation::check_staged_word};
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
    nested: impl FnOnce(&GLWEAutomorphismKeyPreparedBackendRef<'_, BE>) -> usize,
) -> usize
where
    Module<BE>: GLWEBytesOf<BE> + GLWECmux<BE> + GLWENormalize<BE> + GLWEPack<BE>,
{
    check_staged_word::<T>(module.n(), res, a);
    check_staged_word::<T>(module.n(), res, b);
    for p in module.glwe_pack_galois_elements(res.n()) {
        key.get_automorphism_key(p, res.k()).unwrap_or_else(|e| panic!("{e}"));
    }
    let atk = key.get_automorphism_key(-1, res.k()).unwrap_or_else(|e| panic!("{e}"));
    let work = module
        .glwe_cmux_tmp_bytes(res, res, a)
        .max(module.glwe_cmux_tmp_bytes(res, res, b))
        .max(module.glwe_pack_tmp_bytes(res, res, &atk))
        .max(module.glwe_normalize_tmp_bytes())
        .max(nested(&atk));
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(res))
        .checked_mul(count)
        .and_then(|bytes| bytes.checked_add(work))
        .expect("staged word scratch size overflow")
}
