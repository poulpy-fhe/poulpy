use anyhow::Result;
use poulpy_core::layouts::{Degree, GGLWEInfos, GLWEInfos, GetAutomorphismKey};
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::GBFVScaledTraceOps,
    layouts::{GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef},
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
        BE::gbfv_scaled_trace(self, subring_n, res, a, keys, scratch)
    }

    fn gbfv_scaled_trace_assign<D, H>(
        &self,
        subring_n: Degree,
        res: &mut D,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        D: GBFVCiphertextToBackendMut<BE>,
        H: GetAutomorphismKey<BE>,
    {
        BE::gbfv_scaled_trace_assign(self, subring_n, res, keys, scratch)
    }
}
