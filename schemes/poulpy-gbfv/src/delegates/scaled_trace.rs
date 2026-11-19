use anyhow::Result;
use poulpy_core::layouts::{Degree, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVScaledTraceOps,
    layouts::{GBFVInfos, SetGBFVInfos},
    oep::GBFVScaledTraceImpl,
};

impl<BE: GBFVScaledTraceImpl> GBFVScaledTraceOps<BE> for Module<BE> {
    fn gbfv_scaled_trace_galois_elements(&self, n: Degree, subring_n: Degree) -> Vec<i64> {
        BE::gbfv_scaled_trace_galois_elements(self, n, subring_n)
    }

    fn gbfv_scaled_trace_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        BE::gbfv_scaled_trace_tmp_bytes(self, res_infos, a_infos, key_infos)
    }

    fn gbfv_scaled_trace<D, A, H>(
        &self,
        subring_n: Degree,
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
        BE::gbfv_scaled_trace(self, subring_n, dst, a, keys, scratch)
    }

    fn gbfv_scaled_trace_assign<D, H>(
        &self,
        subring_n: Degree,
        dst: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        H: GetAutomorphismKey<BE>,
    {
        BE::gbfv_scaled_trace_assign(self, subring_n, dst, keys, scratch)
    }
}
