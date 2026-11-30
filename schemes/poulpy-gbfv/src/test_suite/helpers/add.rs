//! Additions and plaintext scaling, each on exactly its query.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::layouts::LWEInfos;
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVAddOps,
    layouts::{
        GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned, GBFVPlaintextScaled,
        GBFVPlaintextScaledAlloc,
    },
    oep::GBFVAddImpl,
    test_suite::helpers::{
        encryption::{ciphertext_state, dirty},
        with_scratch,
    },
};

/// Computes `dst = a + b`, in an arena of exactly its query.
pub(crate) fn add_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    b: &GBFVCiphertextOwned<BE>,
) -> Result<()>
where
    BE: GBFVAddImpl<ZnxWord = i64>,
{
    with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(dst.size()), |scratch| {
        module.gbfv_add(dst, a, b, scratch)
    })
}

/// `a + b`, coefficient-wise.
pub(crate) fn sum(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Asserts that `run` on `dst`, dirtied first unless `keep` is set, is refused with `message`
/// and leaves the data and metadata of `dst` unchanged.
pub(crate) fn assert_add_refused<BE>(
    dst: &mut GBFVCiphertextOwned<BE>,
    keep: bool,
    message: &str,
    run: impl FnOnce(&mut GBFVCiphertextOwned<BE>) -> Result<()>,
) where
    BE: Backend<ZnxWord = i64>,
{
    if !keep {
        dirty::<BE>(dst, 0x3C);
    }
    let before = ciphertext_state::<BE>(dst);
    assert_eq!(run(dst).unwrap_err().to_string(), message);
    assert!(ciphertext_state::<BE>(dst) == before, "{message}: a refused call wrote dst");
}

/// `pt` scaled through `ptxt_mod`, in an arena of exactly its query.
pub(crate) fn scale_plaintext<BE>(
    module: &Module<BE>,
    pt: &GBFVPlaintextOwned<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> GBFVPlaintextScaled<BE>
where
    BE: GBFVAddImpl,
    Module<BE>: GBFVPlaintextScaledAlloc<BE> + GBFVAddOps<BE>,
{
    let mut res: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(ptxt_mod);
    with_scratch::<BE, _>(module.gbfv_plaintext_scale_tmp_bytes(pt, ptxt_mod), |scratch| {
        module.gbfv_plaintext_scale(&mut res, pt, ptxt_mod, scratch)
    })
    .unwrap();
    assert_eq!(res.ptxt_mod(), ptxt_mod.ptxt_mod(), "the scaled plaintext records t");
    res
}

/// Computes `dst = a + pt`, in an arena of exactly its query.
pub(crate) fn add_pt_into<BE>(
    module: &Module<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    a: &GBFVCiphertextOwned<BE>,
    pt: &GBFVPlaintextScaled<BE>,
) -> Result<()>
where
    BE: GBFVAddImpl,
{
    with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(dst.size()), |scratch| {
        module.gbfv_add_pt(dst, a, pt, scratch)
    })
}
