//! Scratch sizing for the SHIP bootstrap.

use crate::CKKSResult as Result;
use anyhow::Context;
use poulpy_core::{
    GLWEBytesOf, GLWEKeyswitch,
    layouts::{GLWELayout, LWEInfos, Rank},
};

use crate::{CKKSLayout, GLWEPlaintextMeta, Scale, SlotLayout};
use poulpy_hal::layouts::Module;

use super::bootstrap::{ship_bottom_layout, ship_root_layout, validate_runtime};
use crate::SlotsKind;
use crate::{
    CKKSCtBounds,
    api::{
        CKKSAddOps, CKKSConjugateOps, CKKSDotProductOps, CKKSImagOps, CKKSMulOps, CKKSRightOperandPreparedFactory,
        CKKSShipScalar, CKKSSubOps,
    },
    layouts::{CKKSCiphertextOwned, ShipKeysPrepared},
    oep::CKKSEncodingImpl,
};

/// Caller-arena bound of one SHIP bootstrap call; validates the runtime
/// ciphertext and key layouts along the way. The bound covers the complex
/// variant whenever the key bundle carries its masks: the bottom ciphertext
/// carved for the encapsulation, then the temporaries of the roots' final
/// combination, each with the stages it spans.
pub(super) fn ckks_ship_bootstrap_tmp_bytes<BE, F, Src>(
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &Src,
    keys: &ShipKeysPrepared<BE::OwnedBuf, BE>,
) -> Result<usize>
where
    BE: super::ShipBackend + CKKSEncodingImpl<F>,
    F: CKKSShipScalar,
    Src: CKKSCtBounds,
{
    let params = keys.parameters();
    let plan = params.plan();
    let base2k = params.base2k();
    validate_runtime("ckks_ship_bootstrap_tmp_bytes", module, output, input, keys, params.complex())?;

    let kk = plan.raised_k(base2k);
    let bottom = ship_bottom_layout(plan, base2k);
    let raised = CKKSLayout {
        glwe_layout: GLWELayout { k: kk.into(), ..bottom },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(plan.log_delta_work()),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
    };

    let encapsulation = module
        .glwe_keyswitch_tmp_bytes(&bottom, input, keys.dense_to_sparse())
        .max(BE::ckks_ship_coeff_encodings_tmp_bytes::<F>(
            module,
            base2k.into(),
            params.complex(),
            plan,
        )?)
        .checked_add(BE::scratch_aligned(module.glwe_bytes_of_from_infos(&bottom)))
        .context("SHIP encapsulation scratch size overflows usize")?;

    // A leaf prepares each `pi` encoding, at the working scale on one limb more, then sums its products by the masks.
    let pi = CKKSLayout {
        glwe_layout: GLWELayout {
            k: (plan.log_delta_work() + base2k).into(),
            rank: Rank(0),
            ..bottom
        },
        meta: raised.meta,
    };
    let mut tree = module
        .ckks_add_tmp_bytes(raised.size())
        .max(module.ckks_right_operand_prepare_tmp_bytes(&pi));
    if let Some(mask) = keys.index_keys().first().and_then(|ik| ik.masks().first()) {
        // The leaf accumulator is allocated with default metadata, which the dot product then overwrites.
        let leaf = CKKSLayout {
            glwe_layout: ship_root_layout(plan, base2k.into(), kk.into()),
            meta: GLWEPlaintextMeta::default(),
        };
        tree = tree.max(module.ckks_dot_product_prepared_pt_tmp_bytes(&leaf, mask, &pi));
    }
    for ik in keys.index_keys() {
        for group in ik.mux_keys() {
            if let Some(mux) = group.first() {
                tree = tree.max(BE::ckks_ship_mux_rotate_tmp_bytes(module, &raised, &mux.key, group.len()));
            }
        }
    }
    tree = tree.max(module.ckks_mul_tmp_bytes(&raised, &raised, &raised, keys.tensor_key()));

    // The complex combination holds `i v2`, `w+`, `w-` and the conjugate, the real one the conjugate alone.
    let temporaries = if params.complex() { 4 } else { 1 };
    let combination = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&raised))
        .checked_mul(temporaries)
        .and_then(|bytes| {
            bytes.checked_add(
                module
                    .ckks_conjugate_tmp_bytes(&raised, keys.conjugation_key())
                    .max(module.ckks_add_tmp_bytes(raised.size()))
                    .max(module.ckks_sub_tmp_bytes(raised.size()))
                    .max(module.ckks_mul_i_tmp_bytes(raised.size())),
            )
        })
        .context("SHIP combination scratch size overflows usize")?;
    Ok(encapsulation.max(tree).max(combination))
}
