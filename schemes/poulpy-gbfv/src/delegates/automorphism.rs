use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GetAutomorphismKey};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVAutomorphismOps,
    layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef},
    oep::GBFVAutomorphismImpl,
};

impl<BE: GBFVAutomorphismImpl> GBFVAutomorphismOps<BE> for Module<BE> {
    fn gbfv_automorphism_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        BE::gbfv_automorphism_tmp_bytes(self, res_infos, a_infos, key_infos)
    }

    fn gbfv_automorphism<D, A, H>(
        &self,
        galois: i64,
        res: &mut D,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetAutomorphismKey<BE>,
    {
        BE::gbfv_automorphism(self, galois, res, a, keys, scratch)
    }

    fn gbfv_automorphism_assign<D, H>(&self, galois: i64, res: &mut D, keys: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        H: GetAutomorphismKey<BE>,
    {
        BE::gbfv_automorphism_assign(self, galois, res, keys, scratch)
    }
}
