//! Modulus raise with the first `CoeffsToSlots` factor applied on the way.
//!
//! A raised ciphertext is small until its first key switch: integers of a few
//! limbs at the bottom of the Torus. A plaintext product followed by a division
//! keeps it there, at the same precision, so the first factor of the transform
//! consumes no modulus when it runs before any switch
//! ([`DFTPlan::with_first_factor_on_raise`](crate::layouts::DFTPlan::with_first_factor_on_raise)).
//! Each diagonal's term is rotated with no key, which leaves it under the
//! rotated raise secret. Terms under the same secret are summed before
//! switching to the dense secret with a shared key, a
//! switching key whose rows sit `k_offset` bits lower
//! ([`poulpy_core::layouts::GGLWEInfos::k_offset`]): the switch reads the term's
//! digits as balanced integers and lowers them to the bottom of the raised
//! width, which is the raise. [`poulpy_core::GLWEKeyswitch::glwe_keyswitch_dft_sum`]
//! sums the first batch in the transform domain and
//! [`poulpy_core::GLWEKeyswitch::glwe_keyswitch_dft_sum_add`] adds any further batches
//! before the single rounding. Under sparse-secret encapsulation the raise secret is the
//! sparse one, and these switches replace the sparse-to-dense one.

use std::mem::swap;

use arrayvec::ArrayVec;
use poulpy_core::{
    GLWEAdd, GLWEBytesOf, GLWECopy, GLWEKeyswitch, GLWEMulPreparedPlainSum, GLWENormalize, GLWEShift, GLWESwitchDegree,
    ScratchArenaTakeGLWE, gglwe_product_accumulation_output_size, glwe_left_operand_prepare, glwe_left_operand_prepare_tmp_bytes,
    layouts::{
        GGLWEInfos, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, IntPolyInfos, LWEInfos, Rank, galois_at,
        galois_is_identity, prepared::GGLWEPreparedToBackendRef,
    },
    oep::MAX_KEYSWITCH_BATCH,
};
use poulpy_hal::{
    api::{
        CnvOps, CnvPVecBytesOf, ScratchArenaTakeCnvPVecL, ScratchArenaTakeVecZnx, ScratchArenaTakeVecZnxDft, VecZnxAddAssign,
        VecZnxAutomorphism, VecZnxCopy, VecZnxDftAddAssign, VecZnxDftBytesOf, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
        VecZnxNormalize, VecZnxNormalizeTmpBytes,
    },
    layouts::{Backend, CyclotomicOrder, Module, PrepareHint, ScratchArena, Standard, VecZnxDftToBackendMut, VecZnxToBackendRef},
};

use crate::{
    CKKSCtBounds, CKKSResult as Result, GLWEPlaintextMeta, Scale, SetCKKSInfos, ckks_ensure_operand,
    layouts::{
        BootstrappingLinearKeys, CKKSRightOperandPrepared, ModRaiseFirstFactor, ModRaisePlan,
        validation::{FirstFactorRaise, check_first_factor_raise, ensure_encapsulation, first_factor_key, small_limbs},
    },
    presets::first_factor::first_factor_work,
};

fn layout<A: GLWEInfos>(infos: &A, size: usize) -> GLWELayout {
    GLWELayout {
        n: infos.n(),
        base2k: infos.base2k(),
        k: ((size * infos.base2k().as_usize()) as u32).into(),
        rank: Rank(1),
    }
}

/// The layout of `infos` at the degree of the subring of gap `2^log_gap`.
fn subring_layout<A: GLWEInfos>(infos: &A, log_gap: usize) -> GLWELayout {
    GLWELayout {
        n: (infos.n().as_usize() >> log_gap).into(),
        base2k: infos.base2k(),
        k: infos.k(),
        rank: infos.rank(),
    }
}

/// `res = phi_p(a)` column by column, with no key: `res` is under `phi_p` of
/// the secret of `a`.
fn glwe_automorphism_keyless<BE, R, A>(module: &Module<BE>, res: &mut R, p: i64, a: &A)
where
    BE: Backend,
    Module<BE>: VecZnxAutomorphism<BE>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
{
    assert_eq!((res.size(), res.rank()), (a.size(), a.rank()));
    let a_ref = a.to_backend_ref();
    for col in 0..a.rank().as_usize() + 1 {
        module.vec_znx_automorphism(p, res.to_backend_mut().data_mut(), col, a_ref.data(), col);
    }
    res.set_canonical(a_ref.is_canonical());
}

/// Limbs a diagonal's plaintext holds at radix `base2k`, its encoded width.
fn diagonal_limbs<P: IntPolyInfos>(diagonal: &P, base2k: usize) -> usize {
    diagonal.encoded_k().as_usize().div_ceil(base2k)
}

/// Reference bodies of the required [`CKKSModUpFirstFactorImpl`](crate::oep::CKKSModUpFirstFactorImpl) methods, which
/// [`impl_ckks_mod_up_first_factor_reference_full!`](crate::impl_ckks_mod_up_first_factor_reference_full) forwards to.
pub trait CKKSModUpFirstFactorReference<BE: Backend> {
    fn ckks_mod_up_first_factor_tmp_bytes_reference<Dst, Src, D2S, K>(
        &self,
        raise: &ModRaisePlan,
        dst_infos: &Dst,
        src_infos: &Src,
        factor: &ModRaiseFirstFactor<CKKSRightOperandPrepared<BE>>,
        d2s_infos: Option<&D2S>,
        key_infos: &K,
    ) -> usize
    where
        Module<BE>: GLWECopy<BE>
            + GLWEKeyswitch<BE>
            + GLWEMulPreparedPlainSum<BE>
            + GLWEShift<BE>
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + CnvOps<BE>
            + VecZnxDftBytesOf
            + CnvPVecBytesOf
            + VecZnxNormalizeTmpBytes
            + VecZnxIdftNormalizeTmpBytes,
        Dst: CKKSCtBounds,
        Src: CKKSCtBounds,
        D2S: GGLWEInfos,
        K: GGLWEInfos;

    #[expect(
        clippy::too_many_arguments,
        reason = "the raise takes its scale, the first factor and the gap beside its operands"
    )]
    fn ckks_mod_up_first_factor_reference<Dst, Src, K>(
        &self,
        scale_up: usize,
        raise: &ModRaisePlan,
        dst: &mut Dst,
        src: &mut Src,
        factor: &ModRaiseFirstFactor<CKKSRightOperandPrepared<BE>>,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Module<BE>: GLWEAdd<BE>
            + GLWECopy<BE>
            + GLWEShift<BE>
            + GLWEKeyswitch<BE>
            + GLWESwitchDegree<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxCopy<BE>
            + VecZnxAddAssign<BE>
            + VecZnxDftAddAssign<BE>
            + VecZnxNormalize<BE>
            + VecZnxIdftNormalize<BE>
            + CnvOps<BE>
            + GLWENormalize<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CyclotomicOrder,
        K: BootstrappingLinearKeys<BE>,
        Dst: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos;
}

impl<BE: Backend> CKKSModUpFirstFactorReference<BE> for Module<BE> {
    fn ckks_mod_up_first_factor_tmp_bytes_reference<Dst, Src, D2S, K>(
        &self,
        raise: &ModRaisePlan,
        dst_infos: &Dst,
        src_infos: &Src,
        factor: &ModRaiseFirstFactor<CKKSRightOperandPrepared<BE>>,
        d2s_infos: Option<&D2S>,
        key_infos: &K,
    ) -> usize
    where
        Module<BE>: GLWECopy<BE>
            + GLWEKeyswitch<BE>
            + GLWEMulPreparedPlainSum<BE>
            + GLWEShift<BE>
            + GLWENormalize<BE>
            + GLWEBytesOf<BE>
            + CnvOps<BE>
            + VecZnxDftBytesOf
            + CnvPVecBytesOf
            + VecZnxNormalizeTmpBytes
            + VecZnxIdftNormalizeTmpBytes,
        Dst: CKKSCtBounds,
        Src: CKKSCtBounds,
        D2S: GGLWEInfos,
        K: GGLWEInfos,
    {
        ckks_mod_up_first_factor_tmp_bytes_reference(self, raise, dst_infos, src_infos, factor, d2s_infos, key_infos)
    }

    fn ckks_mod_up_first_factor_reference<Dst, Src, K>(
        &self,
        scale_up: usize,
        raise: &ModRaisePlan,
        dst: &mut Dst,
        src: &mut Src,
        factor: &ModRaiseFirstFactor<CKKSRightOperandPrepared<BE>>,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Module<BE>: GLWEAdd<BE>
            + GLWECopy<BE>
            + GLWEShift<BE>
            + GLWEKeyswitch<BE>
            + GLWESwitchDegree<BE>
            + VecZnxAutomorphism<BE>
            + VecZnxCopy<BE>
            + VecZnxAddAssign<BE>
            + VecZnxDftAddAssign<BE>
            + VecZnxNormalize<BE>
            + VecZnxIdftNormalize<BE>
            + CnvOps<BE>
            + GLWENormalize<BE>
            + GLWEMulPreparedPlainSum<BE>
            + CyclotomicOrder,
        K: BootstrappingLinearKeys<BE>,
        Dst: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
        Src: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    {
        ckks_mod_up_first_factor_reference(self, scale_up, raise, dst, src, factor, keys, scratch)
    }
}

/// Scratch of [`ckks_mod_up_first_factor_reference`]. `d2s_infos` is the
/// dense-to-sparse key under encapsulation, `key_infos` the layout of the
/// first-factor keys.
pub fn ckks_mod_up_first_factor_tmp_bytes_reference<BE, Dst, Src, D2S, K>(
    module: &Module<BE>,
    raise: &ModRaisePlan,
    dst_infos: &Dst,
    src_infos: &Src,
    factor: &ModRaiseFirstFactor<CKKSRightOperandPrepared<BE>>,
    d2s_infos: Option<&D2S>,
    key_infos: &K,
) -> usize
where
    BE: Backend,
    Module<BE>: GLWECopy<BE>
        + GLWEKeyswitch<BE>
        + GLWEMulPreparedPlainSum<BE>
        + GLWEShift<BE>
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>
        + CnvOps<BE>
        + VecZnxDftBytesOf
        + CnvPVecBytesOf
        + VecZnxNormalizeTmpBytes
        + VecZnxIdftNormalizeTmpBytes,
    Dst: CKKSCtBounds,
    Src: CKKSCtBounds,
    D2S: GGLWEInfos,
    K: GGLWEInfos,
{
    let Some(diagonal) = factor.switching().first_diagonal_plaintext() else {
        return 0;
    };
    let base2k = dst_infos.base2k().as_usize();
    let k_large = dst_infos.k().as_usize();
    let d2s = d2s_infos
        .map_or(0, |key| module.glwe_keyswitch_tmp_bytes(src_infos, src_infos, key))
        .max(if raise.log_gap == 0 {
            0
        } else {
            BE::scratch_aligned(module.glwe_bytes_of_from_infos(&subring_layout(src_infos, raise.log_gap)))
        });
    // A key that does not fit the raise makes it fail before it takes more.
    let Ok(small) = small_limbs("ckks_mod_raise", base2k, k_large, key_infos) else {
        return d2s;
    };
    let small_layout = layout(dst_infos, small);
    let n: usize = dst_infos.n().into();
    let groups = factor.groups().count();
    let acc_size = gglwe_product_accumulation_output_size(
        &layout(dst_infos, k_large.div_ceil(base2k)),
        &small_layout,
        key_infos,
        groups,
        0,
    );
    let batch = module.glwe_keyswitch_dft_sum_batch_size(key_infos).min(groups);
    let diagonal_size = diagonal_limbs(diagonal, base2k);
    let product = module.glwe_mul_prepared_plain_sum_tmp_bytes(&small_layout, small, diagonal_size);
    let ops = glwe_left_operand_prepare_tmp_bytes(module, small, &small_layout)
        .max(product)
        .max(module.glwe_copy_tmp_bytes(&small_layout, src_infos))
        .max(module.glwe_normalize_tmp_bytes())
        .max(module.glwe_keyswitch_dft_sum_tmp_bytes(acc_size, &small_layout, key_infos))
        .max(module.glwe_shift_tmp_bytes(small))
        .max(module.vec_znx_normalize_tmp_bytes())
        .max(module.vec_znx_idft_normalize_tmp_bytes(dst_infos.size(), acc_size));
    // The first slot holds the raise until it is prepared. The product and its rotation live beside the batch.
    let small_bytes = BE::scratch_aligned(BE::vec_znx_bytes_of(n, 2, small));
    let bytes = small_bytes
        .checked_mul(batch + 2)
        .and_then(|terms| {
            [
                BE::scratch_aligned(module.cnv_pvec_left_bytes_of(n, 2, small, PrepareHint::Reuse)),
                BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, small)),
                BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, acc_size)),
                BE::scratch_aligned(module.vec_znx_dft_bytes_of(n, 2, acc_size)),
                ops,
            ]
            .into_iter()
            .try_fold(terms, usize::checked_add)
        })
        .expect("ckks_mod_up_first_factor: scratch size overflows usize");
    d2s.max(bytes)
}

/// Raises `src` to the precision of `dst` and applies `factor`, the first
/// factor of the transform, on the way: `dst` is what the ordinary raise
/// followed by that factor gives, at the precision of the raise itself.
///
/// `factor` holds one giant step per diagonal, the diagonal rotated back by
/// its own index and no baby step. `keys` gives the dense-to-sparse key under
/// encapsulation and one first-factor key per rotation group, all of one layout.
/// A plaintext gap or a replicated trace projection selects the coefficients in the subring.
#[expect(
    clippy::too_many_arguments,
    reason = "the raise takes its scale, the first factor and the gap beside its operands"
)]
pub fn ckks_mod_up_first_factor_reference<BE, Dst, Src, K>(
    module: &Module<BE>,
    scale_up: usize,
    raise: &ModRaisePlan,
    dst: &mut Dst,
    src: &mut Src,
    factor: &ModRaiseFirstFactor<CKKSRightOperandPrepared<BE>>,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Module<BE>: GLWEAdd<BE>
        + GLWECopy<BE>
        + GLWEShift<BE>
        + GLWEKeyswitch<BE>
        + GLWESwitchDegree<BE>
        + VecZnxAutomorphism<BE>
        + VecZnxCopy<BE>
        + VecZnxAddAssign<BE>
        + VecZnxDftAddAssign<BE>
        + VecZnxNormalize<BE>
        + VecZnxIdftNormalize<BE>
        + CnvOps<BE>
        + GLWENormalize<BE>
        + GLWEMulPreparedPlainSum<BE>
        + CyclotomicOrder,
    K: BootstrappingLinearKeys<BE>,
    Dst: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
    Src: GLWEToBackendMut<BE> + GLWEToBackendRef<BE> + CKKSCtBounds + SetCKKSInfos,
{
    const OP: &str = "ckks_mod_raise";
    crate::ensure_operand_degrees(OP, module, [dst.n(), src.n()])?;
    let base2k: usize = dst.base2k().as_usize();
    let k_large: usize = dst.k().as_usize();
    ckks_ensure_operand!(
        OP,
        dst.rank().as_usize() == 1 && src.rank().as_usize() == 1,
        "the first factor is applied on a raise of rank-1 ciphertexts only"
    );
    ckks_ensure_operand!(
        OP,
        (raise.log_gap == 0 && raise.log_group_size == 0) || keys.encapsulation_keys().is_some(),
        "a gap needs the sparse secret of the subring"
    );
    ensure_encapsulation(OP, keys, raise)?;
    // The dense-to-sparse switch leaves `src.k()` as it is: every check runs
    // before any work.
    let k_small: usize = src.k().as_usize();
    ckks_ensure_operand!(
        OP,
        k_large >= k_small + scale_up,
        "the raise must widen: dst.k ({k_large}) < src.k ({k_small}) + scale_up ({scale_up})"
    );
    // Every key has one layout: one small width for all terms.
    let FirstFactorRaise {
        key_layout,
        small,
        growth,
    } = check_first_factor_raise(OP, dst, k_small + scale_up, raise.log_group_size, factor, keys)?;

    // The raise runs under the sparse secret when the keys encapsulate it.
    if let Some((dense_to_sparse, _)) = keys.encapsulation_keys() {
        module.glwe_keyswitch_assign(src, &dense_to_sparse.to_backend_ref(), scratch);
    }
    // A secret of `Z[X^g]` decrypts the multiples of `g` on their own: dropping the rest keeps the overflow in the subring.
    if raise.log_gap > 0 {
        let scratch = scratch.borrow();
        let (mut subring, _) = scratch.take_glwe_scratch(&subring_layout(&*src, raise.log_gap));
        module.glwe_switch_degree(&mut subring, &*src);
        module.glwe_switch_degree(src, &subring);
    }
    let k_offset = key_layout.k_offset.as_usize();
    let (_, guard) = first_factor_work(base2k, k_large);
    let small_layout = layout(dst, small);
    // The cyclotomic order of the bootstrap's degree, which the module may exceed.
    let order = crate::operand_cyclotomic_order::<_, Standard>(OP, module, dst.n().as_usize())?;
    let meta = GLWEPlaintextMeta {
        scale: Scale::Log(src.log_delta() + scale_up),
        slots: src.slots(),
        log_sparsity: src.log_sparsity(),
        slot_layout: src.slot_layout(),
    };
    let groups = factor.groups().count();
    let acc_size =
        gglwe_product_accumulation_output_size(&layout(dst, k_large.div_ceil(base2k)), &small_layout, &key_layout, groups, 0);
    let batch = module.glwe_keyswitch_dft_sum_batch_size(&key_layout).min(groups);
    let n = dst.n().as_usize();

    {
        let scratch = scratch.borrow();
        let (mut raised, scratch) = scratch.take_glwe_scratch(&small_layout);
        let (mut product, scratch) = scratch.take_glwe_scratch(&small_layout);
        let (mut rotated, scratch) = scratch.take_glwe_scratch(&small_layout);
        let (mut bodies, scratch) = scratch.take_vec_znx_scratch(n, 1, small);
        let (mut lowered, scratch) = scratch.take_vec_znx_scratch(n, 1, acc_size);
        let (mut acc, scratch) = scratch.take_vec_znx_dft_scratch(n, 2, acc_size);
        let (mut raised_prepared, mut scratch) = scratch.take_cnv_pvec_left_scratch(n, 2, small, PrepareHint::Reuse);

        // The raise: the ciphertext as integers, its last bit `guard` bits (and the
        // lift) above the bottom of the small width, which the keys lower to the
        // bottom of the working width.
        module.glwe_copy(&mut raised, &*src, &mut scratch.borrow());
        module.glwe_rsh_assign(
            small * base2k - k_small - scale_up - guard,
            &mut raised,
            &mut scratch.borrow(),
        );
        // The diagonals of a pass multiply the same prepared ciphertext.
        glwe_left_operand_prepare(module, &mut raised_prepared, &raised, small * base2k, &mut scratch.borrow());

        // A backend switching one group at a time needs only the space freed by the preparation.
        let mut switched = ArrayVec::<_, MAX_KEYSWITCH_BATCH>::new();
        switched.push(raised);
        for _ in 1..batch {
            let (term, rest) = scratch.take_glwe_scratch(&small_layout);
            switched.push(term);
            scratch = rest;
        }
        let mut switch_keys = ArrayVec::<_, MAX_KEYSWITCH_BATCH>::new();
        let prefix = factor.prefix().map(|pass| (None, pass.giant_steps.as_slice()));
        let switches = factor.groups().enumerate().map(|(i, group)| (Some(i), group));
        for (index, group) in prefix.into_iter().chain(switches) {
            let grouped = &mut switched[switch_keys.len()];
            for (i, giant) in group.iter().enumerate() {
                // Product and division by the diagonal's scale, at the same width.
                let diagonal = &giant.diagonals[0].plaintext;
                module.glwe_mul_prepared_plain_sum(
                    growth,
                    &mut product,
                    &[&raised_prepared],
                    small,
                    &[diagonal],
                    diagonal_limbs(diagonal, base2k),
                    &[1],
                    base2k.into(),
                    &mut scratch.borrow(),
                );

                // The rotation needs no key before the switch.
                let term = if galois_is_identity(giant.galois) {
                    &mut product
                } else {
                    glwe_automorphism_keyless(module, &mut rotated, galois_at(giant.galois, order), &product);
                    &mut rotated
                };

                if i == 0 {
                    // The next product or rotation overwrites its output, so the two slots can trade places.
                    swap(grouped, term);
                } else {
                    module.glwe_add_assign(grouped, term);
                }
            }
            if group.len() > 1 {
                module.glwe_normalize_assign(grouped, &mut scratch.borrow());
            }

            let Some(index) = index else {
                // All rotations of the prefix fix the secret. Stay at the small width,
                // preserving the lifted wrap, and reuse the preparation buffer.
                glwe_left_operand_prepare(module, &mut raised_prepared, grouped, small * base2k, &mut scratch.borrow());
                continue;
            };

            // The masked parts of the switches are summed in the transform domain below;
            // the bodies are summed limb by limb, their integer part kept.
            switch_keys.push(first_factor_key(OP, keys, group[0].galois)?.to_backend_ref());
            if index == 0 {
                module.vec_znx_copy(&mut bodies, 0, grouped.to_backend_ref().data(), 0);
            } else {
                module.vec_znx_add_assign(&mut bodies, 0, grouped.to_backend_ref().data(), 0);
            }
            if switch_keys.len() == batch || index + 1 == groups {
                {
                    let inputs = ArrayVec::<_, MAX_KEYSWITCH_BATCH>::from_iter(switched[..switch_keys.len()].iter());
                    let keys = ArrayVec::<_, MAX_KEYSWITCH_BATCH>::from_iter(switch_keys.iter());
                    if index < batch {
                        module.glwe_keyswitch_dft_sum(&mut acc.to_backend_mut(), &inputs, &keys, &mut scratch.borrow());
                    } else {
                        module.glwe_keyswitch_dft_sum_add(&mut acc.to_backend_mut(), &inputs, &keys, &mut scratch.borrow());
                    }
                }
                switch_keys.clear();
            }
        }

        // One inverse transform for the whole factor, the bodies lowered as the keys
        // lower the masks, rounded once to the raised precision.
        module.vec_znx_normalize(
            &mut lowered,
            base2k,
            acc_size * base2k,
            -(k_offset as i64),
            0,
            &bodies.to_backend_ref(),
            base2k,
            0,
            &mut scratch.borrow(),
        );
        dst.set_canonical(true);
        let mut dst_ref = dst.to_backend_mut();
        let lowered_ref = lowered.to_backend_ref();
        for col in 0..2 {
            let addend = (col == 0).then_some((&lowered_ref, 0));
            module.vec_znx_idft_normalize(
                dst_ref.data_mut(),
                base2k,
                k_large,
                0,
                col,
                &mut acc.to_backend_mut(),
                col,
                base2k,
                addend,
                None,
                &mut scratch.borrow(),
            );
        }
    }

    dst.set_meta(meta);
    Ok(())
}
