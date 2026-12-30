use crate::{api::GLWEBlindRetrieval, layouts::GetGGSWBit};
use poulpy_core::layouts::*;
use poulpy_hal::layouts::*;
impl<BE: Backend> GLWEBlindRetrieval<BE> for Module<BE>
where
    BE: crate::oep::GLWEBlindRetrievalImpl,
{
    #[allow(clippy::too_many_arguments)]
    fn glwe_blind_retrieval_tmp_bytes<R, K>(&self, res_infos: &R, k_infos: &K) -> usize
    where
        R: GLWEInfos,
        K: GGSWInfos,
    {
        BE::glwe_blind_retrieval_tmp_bytes::<R, K>(self, res_infos, k_infos)
    }
    #[allow(clippy::too_many_arguments)]
    fn glwe_blind_retrieval_stateful_assign<R, K>(
        &self,
        bit_rsh: usize,
        bit_mask: usize,
        res: &mut Vec<R>,
        bits: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos,
        K: GetGGSWBit<BE>,
    {
        BE::glwe_blind_retrieval_stateful_assign::<R, K>(self, bit_rsh, bit_mask, res, bits, scratch)
    }
    #[allow(clippy::too_many_arguments)]
    fn glwe_blind_retrieval_stateful_rev_assign<R, K>(
        &self,
        bit_rsh: usize,
        bit_mask: usize,
        res: &mut Vec<R>,
        bits: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + GLWEInfos,
        K: GetGGSWBit<BE>,
    {
        BE::glwe_blind_retrieval_stateful_rev_assign::<R, K>(self, bit_rsh, bit_mask, res, bits, scratch)
    }
}
