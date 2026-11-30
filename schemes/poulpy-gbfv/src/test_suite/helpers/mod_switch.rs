//! Modulus switches on exactly their query, and the live digits two results are compared through.

use anyhow::Result;
use poulpy_core::{
    ComponentNoise,
    layouts::{GLWEInfos, LWEInfos},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVModSwitchOps,
    layouts::{GBFVCiphertextOwned, GBFVPlaintextModulus},
    oep::GBFVModSwitchImpl,
    test_suite::helpers::encryption::ciphertext_state,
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
pub(crate) fn live_state<BE: Backend<ZnxWord = i64>>(
    ct: &GBFVCiphertextOwned<BE>,
) -> (Vec<Vec<i64>>, Option<ComponentNoise>, bool, Option<GBFVPlaintextModulus>) {
    let (digits, noise, canonical, t) = ciphertext_state::<BE>(ct);
    let live: usize = ct.size();
    let rows: usize = digits.len() / (ct.rank().as_usize() + 1);
    let digits: Vec<Vec<i64>> = digits
        .into_iter()
        .enumerate()
        .filter(|(index, _)| index % rows < live)
        .map(|(_, row)| row)
        .collect();
    (digits, noise, canonical, t)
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
