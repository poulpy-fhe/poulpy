use poulpy_core::{
    GLWENormalize,
    api::{GLWEBytesOf, GLWEPlaintextBytesOf},
};
use poulpy_hal::{
    api::{CnvOps, CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, Module},
};

use crate::api::{GBFVPlaintextModulusPreparedFactory, GBFVPlaintextPreparedFactory};

impl<BE: Backend<ZnxWord = i64>> GBFVPlaintextModulusPreparedFactory<BE> for Module<BE> where
    Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf + CnvOps<BE> + GLWENormalize<BE> + GLWEBytesOf<BE> + GLWEPlaintextBytesOf<BE>
{
}

impl<BE: Backend> GBFVPlaintextPreparedFactory<BE> for Module<BE> where Module<BE>: CnvPVecAlloc<BE> + CnvPVecBytesOf {}
