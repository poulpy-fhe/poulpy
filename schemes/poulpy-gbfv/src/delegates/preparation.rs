use poulpy_core::{
    GLWENormalize,
    api::{GLWEBytesOf, GLWEPlaintextBytesOf},
    layouts::{GLWEPlaintextAlloc, ModuleCoreAlloc},
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, Module},
};

use crate::api::{
    GBFVCiphertextPreparedFactory, GBFVPlaintextModulusPreparedFactory, GBFVPlaintextPreparedFactory, GBFVPlaintextScaledFactory,
};

impl<BE: Backend<ZnxWord = i64>> GBFVPlaintextModulusPreparedFactory<BE> for Module<BE> where
    Module<BE>: CnvPVecAlloc<BE>
        + CnvPVecBytesOf
        + CnvOps<BE>
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>
        + GLWEPlaintextBytesOf<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEPlaintextAlloc
{
}

impl<BE: Backend> GBFVPlaintextPreparedFactory<BE> for Module<BE> where Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf {}

impl<BE: Backend> GBFVPlaintextScaledFactory<BE> for Module<BE> where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord> + GLWEPlaintextAlloc + GLWEPlaintextBytesOf<BE>
{
}

impl<BE: Backend> GBFVCiphertextPreparedFactory<BE> for Module<BE> where Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf {}
