//! The mod raise of a test bootstrapping, on exactly its query.

use anyhow::Result;
use poulpy_core::test_suite::with_scratch;
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVBootstrappingOps,
    layouts::GBFVCiphertextOwned,
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        bootstrapping::{GBFVBootstrappingTestModule, TestBootstrapping},
        encryption::CiphertextState,
    },
};

impl<BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl> TestBootstrapping<BE>
where
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    /// Runs the mod raise of `a` into `dst` on the prepared context and its keys, in an arena of
    /// `bytes`, or of exactly its query; `a` must be left unchanged.
    pub(crate) fn mod_raise(
        &self,
        module: &Module<BE>,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        bytes: Option<usize>,
    ) -> Result<()> {
        let bytes: usize = bytes.unwrap_or_else(|| module.gbfv_mod_raise_tmp_bytes(&*dst, a, &self.prepared, &self.keys_layout));
        CiphertextState::unchanged::<BE, _>(&[a], || {
            with_scratch::<BE, _>(bytes, |scratch| {
                module.gbfv_mod_raise(dst, a, &self.prepared, self.keys(), scratch)
            })
        })
    }
}
