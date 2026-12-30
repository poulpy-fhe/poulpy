use crate::{api::GLWEBlindRotation, layouts::GetGGSWBit};
use poulpy_core::layouts::*;
use poulpy_hal::layouts::*;
impl<BE: Backend> GLWEBlindRotation<BE> for Module<BE>
where
    BE: crate::oep::GLWEBlindRotationImpl,
{
    #[allow(clippy::too_many_arguments)]
    fn glwe_blind_rotation_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, k_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGSWInfos,
    {
        BE::glwe_blind_rotation_tmp_bytes::<R, A, K>(self, res_infos, a_infos, k_infos)
    }
    #[allow(clippy::too_many_arguments)]
    fn glwe_blind_rotation_assign<R, K>(
        &self,
        sign: bool,
        bit_rsh: usize,
        bit_mask: usize,
        bit_lsh: usize,
        res: &mut R,
        value: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        K: GetGGSWBit<BE>,
        BE: Backend<ZnxWord = i64>,
    {
        BE::glwe_blind_rotation_assign::<R, K>(self, sign, bit_rsh, bit_mask, bit_lsh, res, value, scratch)
    }
    #[allow(clippy::too_many_arguments)]
    fn glwe_blind_rotation<R, A, K>(
        &self,
        sign: bool,
        bit_rsh: usize,
        bit_mask: usize,
        bit_lsh: usize,
        res: &mut R,
        a: &A,
        fhe_uint: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendRef<BE>,
        K: GetGGSWBit<BE>,
        BE: Backend<ZnxWord = i64>,
    {
        BE::glwe_blind_rotation::<R, A, K>(self, sign, bit_rsh, bit_mask, bit_lsh, res, a, fhe_uint, scratch)
    }
}
