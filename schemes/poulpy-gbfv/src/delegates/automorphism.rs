use anyhow::Result;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVAutomorphismOps,
    layouts::{GBFVInfos, SetGBFVInfos},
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

    fn gbfv_automorphism_into<D, A, H>(
        &self,
        galois: i64,
        dst: &mut D,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<BE>,
    {
        BE::gbfv_automorphism_into(self, galois, dst, a, keys, scratch)
    }

    fn gbfv_automorphism_assign<D, H>(&self, galois: i64, dst: &mut D, keys: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        H: GetAutomorphismKey<BE>,
    {
        BE::gbfv_automorphism_assign(self, galois, dst, keys, scratch)
    }
}
