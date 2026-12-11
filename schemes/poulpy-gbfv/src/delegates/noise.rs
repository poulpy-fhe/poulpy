use poulpy_core::{GLWEDecrypt, api::GLWEPlaintextBytesOf};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module},
};

use crate::api::GBFVNoiseHostOps;

impl<BE: Backend<ZnxWord = i64>> GBFVNoiseHostOps<BE> for Module<BE> where
    Module<BE>: ModuleN + GLWEDecrypt<BE> + GLWEPlaintextBytesOf<BE>
{
}
