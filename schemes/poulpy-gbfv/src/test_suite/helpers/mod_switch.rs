//! Modulus switches on exactly their query, and the live digits two results are compared through.

use anyhow::Result;
use poulpy_core::{
    layouts::{GLWEInfos, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVModSwitchOps,
    layouts::GBFVCiphertextOwned,
    oep::GBFVModSwitchImpl,
    test_suite::helpers::encryption::{CiphertextState, ciphertext_state},
};

/// Switches `a` to the precision of `dst`, in an arena of `bytes`, or of exactly its query.
pub(crate) fn mod_switch<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    bytes: Option<usize>,
) -> Result<()>
where
    BE: GBFVModSwitchImpl,
{
    let bytes: usize = bytes.unwrap_or_else(|| module.gbfv_mod_switch_tmp_bytes(&*dst, a));
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mod_switch(dst, a, scratch))
}

/// The state of `ct` ([`ciphertext_state`]) on its live limbs, the `ceil(k / base2k)` limbs of
/// each column, as a ciphertext narrowed in place keeps the limbs above them.
pub(crate) fn live_state<BE: Backend<ZnxWord = i64>>(ct: &GBFVCiphertextOwned<BE>) -> CiphertextState {
    let mut state: CiphertextState = ciphertext_state::<BE>(ct);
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

/// Rounds `dst` to the precision `k` in place, in an arena of `bytes`, or of exactly its query.
pub(crate) fn mod_switch_assign<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    k: usize,
    bytes: Option<usize>,
) -> Result<()>
where
    BE: GBFVModSwitchImpl,
{
    let bytes: usize = bytes.unwrap_or_else(|| module.gbfv_mod_switch_tmp_bytes(&*dst, &*dst));
    with_scratch::<BE, _>(bytes, |scratch| module.gbfv_mod_switch_assign(dst, k.into(), scratch))
}
