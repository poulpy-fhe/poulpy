use anyhow::Result;
use poulpy_hal::layouts::{Module, ScratchArena};

use crate::{
    api::{GBFVEncodingHostOps, GBFVEncodingOps},
    layouts::{
        GBFVBatchEncoder, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, GBFVResiduesToBackendMut,
        GBFVResiduesToBackendRef,
    },
    oep::GBFVEncodingImpl,
};

impl<BE: GBFVEncodingImpl> GBFVEncodingOps<BE> for Module<BE> {
    fn gbfv_encoding_tmp_bytes(&self, n: usize, encoder: &GBFVBatchEncoder<BE>) -> usize {
        BE::gbfv_encoding_tmp_bytes(self, n, encoder)
    }

    fn gbfv_encode_slots<R, A>(
        &self,
        encoder: &GBFVBatchEncoder<BE>,
        res: &mut R,
        a: &A,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVPlaintextToBackendMut<BE>,
        A: GBFVResiduesToBackendRef<BE>,
    {
        BE::gbfv_encode_slots(self, encoder, res, a, scratch)
    }

    fn gbfv_decode_slots<R, A>(
        &self,
        encoder: &GBFVBatchEncoder<BE>,
        res: &mut R,
        a: &A,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVResiduesToBackendMut<BE>,
        A: GBFVPlaintextToBackendRef<BE>,
    {
        BE::gbfv_decode_slots(self, encoder, res, a, scratch)
    }
}

impl<BE: GBFVEncodingImpl> GBFVEncodingHostOps<BE> for Module<BE> {}

impl<BE: GBFVEncodingImpl<ZnxWord = i64>> crate::api::GBFVLinearTransformationHostOps<BE> for Module<BE> where
    Module<BE>: crate::layouts::GBFVPlaintextAlloc<BE>
{
}
