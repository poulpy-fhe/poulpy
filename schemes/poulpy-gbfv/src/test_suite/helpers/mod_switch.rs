//! Modulus switches on exactly their query, and the live digits two results are compared through.

use anyhow::Result;
use poulpy_core::{
    layouts::{GLWEInfos, GLWELayout, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVModSwitchOps, layouts::GBFVCiphertextOwned, oep::GBFVModSwitchImpl, test_suite::helpers::encryption::CiphertextState,
};

/// Modulus switches of the tests.
pub(crate) trait ModSwitchTestOps<BE: Backend> {
    /// Switches `a` to the precision of `dst`, in an arena of `bytes`, or of exactly its query.
    fn mod_switch(&self, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, bytes: Option<usize>) -> Result<()>
    where
        BE: GBFVModSwitchImpl;

    /// Rounds `dst` to the precision `k` in place, in an arena of `bytes`, or of exactly its query.
    fn mod_switch_assign(&self, dst: &mut GBFVCiphertextOwned<BE>, k: usize, bytes: Option<usize>) -> Result<()>
    where
        BE: GBFVModSwitchImpl;
}

impl<BE: Backend> ModSwitchTestOps<BE> for Module<BE> {
    fn mod_switch(&self, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, bytes: Option<usize>) -> Result<()>
    where
        BE: GBFVModSwitchImpl,
    {
        let bytes: usize = bytes.unwrap_or_else(|| self.gbfv_mod_switch_tmp_bytes(&*dst, a));
        CiphertextState::unchanged::<BE, _>(&[a], || {
            with_scratch::<BE, _>(bytes, |scratch| self.gbfv_mod_switch(dst, a, scratch))
        })
    }

    fn mod_switch_assign(&self, dst: &mut GBFVCiphertextOwned<BE>, k: usize, bytes: Option<usize>) -> Result<()>
    where
        BE: GBFVModSwitchImpl,
    {
        let bytes: usize = bytes.unwrap_or_else(|| {
            self.gbfv_mod_switch_tmp_bytes(
                &GLWELayout {
                    k: k.into(),
                    ..dst.glwe_layout()
                },
                &*dst,
            )
        });
        with_scratch::<BE, _>(bytes, |scratch| self.gbfv_mod_switch_assign(dst, k.into(), scratch))
    }
}

impl CiphertextState {
    /// The state of `ct` ([`CiphertextState::of`]) on its live limbs, the `ceil(k / base2k)` limbs of
    /// each column, as a ciphertext narrowed in place keeps the limbs above them.
    pub(crate) fn live<BE: Backend<ZnxWord = i64>>(ct: &GBFVCiphertextOwned<BE>) -> CiphertextState {
        let mut state: CiphertextState = CiphertextState::of::<BE>(ct);
        let live: usize = ct.size();
        let rows: usize = state.digits.len() / (ct.rank().as_usize() + 1);
        state.digits = std::mem::take(&mut state.digits)
            .into_iter()
            .enumerate()
            .filter(|(index, _)| index % rows < live)
            .map(|(_, row)| row)
            .collect();
        state
    }
}
