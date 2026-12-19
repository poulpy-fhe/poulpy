//! Hoisted base-B mux blind rotation (SHIP §5.1, Algorithm 5).

use crate::{CKKSResult as Result, ckks_ensure_operand};
use poulpy_core::{
    gglwe_gadget_dft_apply, gglwe_gadget_dft_apply_tmp_bytes, gglwe_gadget_input_size, gglwe_product_accumulation_output_size,
    layouts::{
        Base2K, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, TorusPrecision, digits_aligned,
        prepared::GGLWEPreparedToBackendRef,
    },
    oep::GGLWEProductDigitsStridedImpl,
};
use poulpy_hal::{
    api::{
        ModuleN, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft, VecZnxBigBytesOf, VecZnxBigNormalize,
        VecZnxBigNormalizeTmpBytes, VecZnxDftApply, VecZnxDftBytesOf, VecZnxDftZero, VecZnxGadgetDecompose,
        VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply, VecZnxIdftApplyTmpBytes,
    },
    layouts::{
        Backend, Module, ScratchArena, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDftToBackendMut, VecZnxDftToBackendRef,
    },
};

use crate::layouts::{CKKSCiphertextOwned, ship::keyset::HMuxRotKeyPrepared};

/// Scratch bytes for [`ship_mux_rotate`].
pub(crate) fn ship_mux_rotate_tmp_bytes<BE, C, K>(module: &Module<BE>, ct: &C, key: &K, term_count: usize) -> usize
where
    BE: GGLWEProductDigitsStridedImpl,
    C: LWEInfos,
    K: GGLWEInfos,
    Module<BE>: ModuleN
        + VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxBigNormalizeTmpBytes
        + VecZnxIdftApplyTmpBytes
        + VecZnxGadgetDecomposeTmpBytes,
{
    let a_size = ct.size();
    let output_size = gglwe_product_accumulation_output_size(ct, ct, key, term_count, 0);
    let (base2k, k_digit, dnum) = (key.base2k(), key.k_digit(), key.dnum());
    let operand_size = gglwe_gadget_input_size(base2k, k_digit, dnum, ct.k(), a_size);
    let layout = gglwe_gadget_dft_apply_tmp_bytes::<BE, _>(module, base2k, k_digit, dnum, ct.k(), a_size);
    let mux = BE::gglwe_product_fused_tmp_bytes(module, output_size, output_size, operand_size, key);
    let n = ct.n().as_usize();
    let finalize = module.vec_znx_big_bytes_of(n, 2, output_size)
        + module
            .vec_znx_big_normalize_tmp_bytes()
            .max(module.vec_znx_idft_apply_tmp_bytes());
    // The operand is laid out before the accumulator is taken.
    module.vec_znx_dft_bytes_of(n, 2, operand_size)
        + layout.max(module.vec_znx_dft_bytes_of(n, 2, output_size) + mux.max(finalize))
}

/// `InvalidOperand` for `op` unless `keys`, one mux digit position, rotate ciphertexts `k` bits wide of radix `base2k`
/// through one gadget operand: a nonempty group of that radix, each covering `k`, with digits on a limb boundary or of
/// one width and count, of one size and with no row offset.
pub(crate) fn ensure_mux_group<BE: Backend>(
    op: &'static str,
    k: TorusPrecision,
    base2k: Base2K,
    keys: &[HMuxRotKeyPrepared<BE::OwnedBuf, BE>],
) -> Result<()> {
    ckks_ensure_operand!(op, !keys.is_empty(), "empty key group");
    let first = &keys[0].key;
    ckks_ensure_operand!(op, first.base2k() == base2k, "ciphertext/key base2k mismatch");
    ckks_ensure_operand!(
        op,
        keys.iter().all(|key| k <= key.key.gglwe_layout().max_input_k()),
        "the input is wider than a key's max_input_k"
    );
    // One operand serves every key of the group: whole-limb digits read the
    // input limbs whatever their width, other widths must share one digit grid.
    ckks_ensure_operand!(
        op,
        keys.iter().all(|key| digits_aligned(key.key.base2k(), key.key.k_digit()))
            || keys
                .iter()
                .all(|key| (key.key.k_digit(), key.key.dnum()) == (first.k_digit(), first.dnum())),
        "key digits off a limb boundary differ in width or count within the group"
    );
    ckks_ensure_operand!(
        op,
        keys.iter().all(|key| key.key.size() == first.size()),
        "inconsistent key sizes in group"
    );
    ckks_ensure_operand!(
        op,
        keys.iter().all(|key| key.key.k_offset().0 == 0),
        "keys with a row offset are not supported"
    );
    Ok(())
}

/// Hoisted B-to-1 mux-rotate: `ct <- sum_d beta_d * Rot_{rot_d}(ct)` over the
/// keys of one digit position. The rank-2 input `(0, a_mask, a_body)` is
/// DFT'd once and shared by every key; each key adds its product, twisted by
/// its output automorphism under its plan in `plans`, through the selected
/// `gglwe_product_fused`, and a single IDFT + normalize closes the position.
pub(crate) fn ship_mux_rotate<BE>(
    module: &Module<BE>,
    ct: &mut CKKSCiphertextOwned<BE>,
    keys: &[HMuxRotKeyPrepared<BE::OwnedBuf, BE>],
    plans: &super::ShipMuxPlans<BE>,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: GGLWEProductDigitsStridedImpl,
    Module<BE>: ModuleN
        + VecZnxDftApply<BE>
        + VecZnxDftZero<BE>
        + VecZnxIdftApply<BE>
        + VecZnxBigNormalize<BE>
        + VecZnxGadgetDecompose<BE>,
{
    ensure_mux_group("ckks_ship_bootstrap_into", ct.k(), ct.base2k(), keys)?;
    let twists = keys
        .iter()
        .map(|key| match key.gal_el {
            1 => Ok(None),
            p => plans
                .get(&p)
                .map(Some)
                .ok_or_else(|| anyhow::anyhow!("ckks_ship_bootstrap_into: missing automorphism plan for Galois element {p}")),
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let a_size = ct.size();
    let output_size = gglwe_product_accumulation_output_size(ct, ct, &keys[0].key, keys.len(), 0);
    let base2k = ct.base2k().as_usize();
    let (k_digit, dnum) = (keys[0].key.k_digit(), keys[0].key.dnum());
    let key_base2k = keys[0].key.base2k();
    let operand_size = gglwe_gadget_input_size(key_base2k, k_digit, dnum, ct.k(), a_size);
    let n = ct.n().as_usize();

    let scratch = scratch.borrow();
    let (mut a_dft, mut scratch_1) = scratch.take_vec_znx_dft_scratch(n, 2, operand_size);
    {
        let a_ref = GLWEToBackendRef::<BE>::to_backend_ref(ct);
        let mut a_dft_mut = a_dft.to_backend_mut();
        // The rank-2 input is (0, a_mask, a_body): the mask column then the body.
        for (res_col, a_col) in [(0, 1), (1, 0)] {
            gglwe_gadget_dft_apply(
                module,
                &mut a_dft_mut,
                res_col,
                a_ref.data(),
                a_col,
                key_base2k,
                k_digit,
                dnum,
                ct.k(),
                &mut scratch_1.borrow(),
            );
        }
    }
    let a_dft_ref = a_dft.to_backend_ref();

    let (mut sum_dft, mut scratch_2) = scratch_1.take_vec_znx_dft_scratch(n, 2, output_size);
    {
        let mut sum_dft_mut = sum_dft.to_backend_mut();
        for col in 0..2 {
            module.vec_znx_dft_zero(&mut sum_dft_mut, col);
        }
        for (key, twist) in keys.iter().zip(twists) {
            BE::gglwe_product_fused(
                module,
                &mut sum_dft_mut,
                output_size,
                &a_dft_ref,
                &key.key.to_backend_ref(),
                keys.len(),
                &[],
                twist,
                true,
                &mut scratch_2.borrow(),
            );
        }
    }

    let (mut res_big, mut scratch_3) = scratch_2.take_vec_znx_big_scratch(n, 2, output_size);
    {
        let mut res_big_mut = res_big.to_backend_mut();
        let sum_dft_ref = sum_dft.to_backend_ref();
        for col in 0..2 {
            module.vec_znx_idft_apply(&mut res_big_mut, col, &sum_dft_ref, col, &mut scratch_3.borrow());
        }
    }
    let k = ct.k().as_usize();
    GLWEToBackendMut::<BE>::set_canonical(ct, true);
    {
        let res_big_ref = res_big.to_backend_ref();
        let mut ct_mut = GLWEToBackendMut::<BE>::to_backend_mut(ct);
        for col in 0..2 {
            module.vec_znx_big_normalize(
                ct_mut.data_mut(),
                base2k,
                k,
                0,
                col,
                &res_big_ref,
                base2k,
                col,
                None,
                &mut scratch_3.borrow(),
            );
        }
    }
    Ok(())
}
