//! Slot reductions.

use anyhow::{Result, ensure};
use poulpy_core::{
    GLWEBytesOf,
    layouts::{BSGSMeta, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, IntPolyInfos},
};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena, Standard, galois_element};

use poulpy_ckks::{
    CKKSCtBounds, CKKSModuleInfos, SetCKKSInfos,
    api::{CKKSAddOps, CKKSCopyOps, CKKSRotateOps},
    layouts::ScratchArenaTakeCKKSCiphertext,
};

use crate::comparison::{CKKSComparisonOps, SignComposite};

/// Full-slot sum and extrema.
///
/// Each reduction folds the slots by rotations of `1, 2, 4, ...` on a scratch accumulator with the layout of `input`,
/// looking up the keys of [`Self::ckks_sum_slots_galois_elements`], then copies the result to `res`.
pub trait CKKSReductionOps<BE: Backend, Rg: Ring = Standard> {
    /// Galois elements of the rotation keys [`Self::ckks_sum_slots`], [`Self::ckks_fmax_slots`],
    /// [`Self::ckks_fmin_slots`] and [`CKKSSoftmaxOps::ckks_softmax`](crate::softmax::CKKSSoftmaxOps::ckks_softmax)
    /// look up for an input with the layout of `input`, in lookup order.
    fn ckks_sum_slots_galois_elements<C>(&self, input: &C) -> Vec<i64>
    where
        C: CKKSCtBounds;

    /// Scratch bytes for [`Self::ckks_sum_slots`].
    fn ckks_sum_slots_tmp_bytes<R, I, A>(&self, res: &R, input: &I, keys: &A) -> usize
    where
        R: CKKSCtBounds,
        I: CKKSCtBounds,
        A: GGLWEInfos;

    /// Sums all dense slots and broadcasts the result.
    ///
    /// # Metadata
    ///
    /// The rotations and sums run at the layout of `input`, then `ckks_copy` writes the result to `res`.
    ///
    /// # Errors
    ///
    /// An error for a sparse input, and the errors of the rotations (a missing key included), the sums and the final
    /// `ckks_copy`. The fold runs in scratch, so `res` is untouched on `Err`.
    fn ckks_sum_slots<R, I, H>(&self, res: &mut R, input: &I, keys: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        I: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetAutomorphismKey<BE, Rg>;

    /// Scratch bytes for [`Self::ckks_fmax_slots`].
    fn ckks_fmax_slots_tmp_bytes<R, I, F, P, T, K>(
        &self,
        res: &R,
        input: &I,
        composite: &SignComposite<F, P>,
        tsk: &T,
        keys: &K,
    ) -> usize
    where
        R: CKKSCtBounds,
        I: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
        K: GGLWEInfos;

    /// Reduces `fmax` over all dense slots and broadcasts the result.
    ///
    /// `keys` answers the rotations, and on the standard ring the conjugation, Galois element `-1`, of the comparisons.
    ///
    /// # Metadata
    ///
    /// The rotations and comparisons run at the layout of `input`, then `ckks_copy` writes the result to `res`.
    ///
    /// # Errors
    ///
    /// An error for a sparse input, and the errors of the rotations, of
    /// [`CKKSComparisonOps::ckks_fmax`] and of the final `ckks_copy`. The fold runs in scratch, so `res` is untouched on
    /// `Err`.
    fn ckks_fmax_slots<R, I, F, P, H, K>(
        &self,
        res: &mut R,
        input: &I,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        I: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;

    /// Scratch bytes for [`Self::ckks_fmin_slots`].
    fn ckks_fmin_slots_tmp_bytes<R, I, F, P, T, K>(
        &self,
        res: &R,
        input: &I,
        composite: &SignComposite<F, P>,
        tsk: &T,
        keys: &K,
    ) -> usize
    where
        R: CKKSCtBounds,
        I: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
        K: GGLWEInfos;

    /// Reduces `fmin` over all dense slots and broadcasts the result.
    ///
    /// # Metadata
    ///
    /// As [`Self::ckks_fmax_slots`].
    ///
    /// # Errors
    ///
    /// As [`Self::ckks_fmax_slots`], with [`CKKSComparisonOps::ckks_fmin`]. `res` is untouched on `Err`.
    fn ckks_fmin_slots<R, I, F, P, H, K>(
        &self,
        res: &mut R,
        input: &I,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        I: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>;
}

impl<BE: Backend, Rg: Ring> CKKSReductionOps<BE, Rg> for Module<BE>
where
    Module<BE>: CKKSAddOps<BE, Rg> + CKKSComparisonOps<BE, Rg> + CKKSCopyOps<BE, Rg> + CKKSRotateOps<BE, Rg> + GLWEBytesOf<BE>,
{
    fn ckks_sum_slots_galois_elements<C>(&self, input: &C) -> Vec<i64>
    where
        C: CKKSCtBounds,
    {
        // The rotations of `input` act at the cyclotomic order of its own degree on its ring.
        let order = Rg::CYCLOTOMIC_ORDER_FACTOR * input.n().as_usize() as i64;
        slot_shifts::<BE, Rg>(self, input)
            .map(|shift| galois_element(shift, order))
            .collect()
    }

    fn ckks_sum_slots_tmp_bytes<R, I, A>(&self, res: &R, input: &I, keys: &A) -> usize
    where
        R: CKKSCtBounds,
        I: CKKSCtBounds,
        A: GGLWEInfos,
    {
        // The accumulator and the rotation, each with the layout of `input`.
        2 * BE::scratch_aligned(self.glwe_bytes_of_from_infos(input))
            + self
                .ckks_copy_tmp_bytes(input, input)
                .max(self.ckks_rotate_tmp_bytes(input, keys))
                .max(self.ckks_add_tmp_bytes(input.size()))
                .max(self.ckks_copy_tmp_bytes(res, input))
    }

    fn ckks_sum_slots<R, I, H>(&self, res: &mut R, input: &I, keys: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        I: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetAutomorphismKey<BE, Rg>,
    {
        ensure_dense("ckks_sum_slots", input)?;
        scratch.scope(|scratch_local| {
            let (mut acc, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(input);
            let (mut rotated, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(input);
            self.ckks_copy(&mut acc, input, &mut scratch_local)?;
            for shift in slot_shifts::<BE, Rg>(self, input) {
                self.ckks_rotate_into(shift, &mut rotated, &acc, keys, &mut scratch_local)?;
                self.ckks_add_assign(&mut acc, &rotated, &mut scratch_local)?;
            }
            self.ckks_copy(res, &acc, &mut scratch_local)?;
            Ok(())
        })
    }

    fn ckks_fmax_slots_tmp_bytes<R, I, F, P, T, K>(
        &self,
        res: &R,
        input: &I,
        composite: &SignComposite<F, P>,
        tsk: &T,
        keys: &K,
    ) -> usize
    where
        R: CKKSCtBounds,
        I: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
        K: GGLWEInfos,
    {
        extrema_slots_tmp_bytes(self, res, input, composite, tsk, keys)
    }

    fn ckks_fmax_slots<R, I, F, P, H, K>(
        &self,
        res: &mut R,
        input: &I,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        I: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        extrema_slots(self, true, res, input, composite, tsk, keys, scratch)
    }

    fn ckks_fmin_slots_tmp_bytes<R, I, F, P, T, K>(
        &self,
        res: &R,
        input: &I,
        composite: &SignComposite<F, P>,
        tsk: &T,
        keys: &K,
    ) -> usize
    where
        R: CKKSCtBounds,
        I: CKKSCtBounds,
        P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
        T: GGLWEInfos,
        K: GGLWEInfos,
    {
        extrema_slots_tmp_bytes(self, res, input, composite, tsk, keys)
    }

    fn ckks_fmin_slots<R, I, F, P, H, K>(
        &self,
        res: &mut R,
        input: &I,
        composite: &SignComposite<F, P>,
        tsk: &H,
        keys: &K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        I: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
        H: GetTensorKey<BE, Rg>,
        K: GetAutomorphismKey<BE, Rg>,
    {
        extrema_slots(self, false, res, input, composite, tsk, keys, scratch)
    }
}

fn ensure_dense(op: &'static str, input: &impl CKKSCtBounds) -> Result<()> {
    ensure!(input.log_sparsity() == 0, "{op}: sparse packing is not supported");
    Ok(())
}

/// Rotations `1, 2, 4, ...` below the slot count of `input`.
fn slot_shifts<BE: Backend, Rg: Ring>(module: &Module<BE>, input: &impl CKKSCtBounds) -> impl Iterator<Item = i64> {
    let log_slots = module.ckks_slots_of_degree::<Rg>(input.n().as_usize()).ilog2();
    (0..log_slots).map(|i| 1i64 << i)
}

/// Query of [`extrema_slots`]: the accumulator, the rotation and the comparison, each with the layout of `input`.
fn extrema_slots_tmp_bytes<BE, Rg, R, I, F, P, T, K>(
    module: &Module<BE>,
    res: &R,
    input: &I,
    composite: &SignComposite<F, P>,
    tsk: &T,
    keys: &K,
) -> usize
where
    BE: Backend,
    Rg: Ring,
    Module<BE>: CKKSComparisonOps<BE, Rg> + CKKSCopyOps<BE, Rg> + CKKSRotateOps<BE, Rg> + GLWEBytesOf<BE>,
    R: CKKSCtBounds,
    I: CKKSCtBounds,
    P: CKKSCtBounds + BSGSMeta + IntPolyInfos,
    T: GGLWEInfos,
    K: GGLWEInfos,
{
    3 * BE::scratch_aligned(module.glwe_bytes_of_from_infos(input))
        + module
            .ckks_copy_tmp_bytes(input, input)
            .max(module.ckks_rotate_tmp_bytes(input, keys))
            .max(module.ckks_comparison_tmp_bytes(input, input, input, composite, tsk, keys))
            .max(module.ckks_copy_tmp_bytes(res, input))
}

#[allow(clippy::too_many_arguments)]
fn extrema_slots<BE, Rg, R, I, F, P, H, K>(
    module: &Module<BE>,
    max: bool,
    res: &mut R,
    input: &I,
    composite: &SignComposite<F, P>,
    tsk: &H,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    Rg: Ring,
    Module<BE>: CKKSComparisonOps<BE, Rg> + CKKSCopyOps<BE, Rg> + CKKSRotateOps<BE, Rg>,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    I: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    P: GLWEToBackendRef<BE, Rg> + CKKSCtBounds + IntPolyInfos + BSGSMeta,
    H: GetTensorKey<BE, Rg>,
    K: GetAutomorphismKey<BE, Rg>,
{
    ensure_dense(if max { "ckks_fmax_slots" } else { "ckks_fmin_slots" }, input)?;
    scratch.scope(|scratch_local| {
        let (mut acc, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(input);
        let (mut rotated, scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(input);
        let (mut next, mut scratch_local) = scratch_local.take_ckks_ciphertext_like_scratch(input);
        module.ckks_copy(&mut acc, input, &mut scratch_local)?;
        for shift in slot_shifts::<BE, Rg>(module, input) {
            module.ckks_rotate_into(shift, &mut rotated, &acc, keys, &mut scratch_local)?;
            if max {
                module.ckks_fmax(&mut next, &acc, &rotated, composite, tsk, keys, &mut scratch_local)?;
            } else {
                module.ckks_fmin(&mut next, &acc, &rotated, composite, tsk, keys, &mut scratch_local)?;
            }
            module.ckks_copy(&mut acc, &next, &mut scratch_local)?;
        }
        module.ckks_copy(res, &acc, &mut scratch_local)?;
        Ok(())
    })
}
