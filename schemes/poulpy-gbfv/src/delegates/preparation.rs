use poulpy_core::{
    api::GLWEPlaintextBytesOf,
    layouts::{GLWEPlaintextAlloc, ModuleCoreAlloc},
};
use poulpy_hal::layouts::{Backend, Module};

use crate::api::GBFVPlaintextModulusPreparedFactory;

impl<BE: Backend<ZnxWord = i64>> GBFVPlaintextModulusPreparedFactory<BE> for Module<BE> where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64> + GLWEPlaintextAlloc + GLWEPlaintextBytesOf<BE>
{
}
