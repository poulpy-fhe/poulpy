//! The inner sum and the replicate: poulpy-core's summed trace over a window of levels, forward or reversed, on a copy
//! of the input, then the inner sum's optional division by `ckks_div_pow2_assign`, on a replicated layout on a copy
//! the shaping depth wider, rounded once into the result with shaping.
use std::ops::Range;

use poulpy_core::{
    GLWEBytesOf, GLWETrace,
    layouts::{
        Degree, GGLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, LWEInfos, TorusPrecision,
        prepared::GLWEAutomorphismKeyPreparedBackendRef,
    },
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, Ring, ScratchArena, Standard},
};

use crate::{
    CKKSCompositionError, CKKSCtBounds, CKKSResult as Result, SetCKKSInfos, SlotLayout, SlotsKind,
    api::{CKKSCopyOps, CKKSModuleInfos, CKKSPow2Ops, CKKSRoundOps},
    ckks_ensure,
    error::checked_log_budget_sub,
    layouts::validation::ensure_admissible_rotation,
    shaping::{ckks_wide_copy, ckks_wide_copy_tmp_bytes, ensure_shaped_round, product_depth},
};

/// Reference bodies of [`CKKSInnerSumImpl`](crate::oep::CKKSInnerSumImpl), forwarded by
/// `impl_ckks_inner_sum_reference_full!`.
pub trait CKKSInnerSumReference<BE: Backend, Rg: Ring = Standard>: ModuleN {
    /// poulpy-core's `glwe_trace_galois_elements` at degree `n` over the levels of the inner sum.
    ///
    /// # Panics
    ///
    /// When the window exceeds the slots of degree `n`.
    fn ckks_inner_sum_galois_elements_reference(&self, n: Degree, log_batch: usize, log_count: usize) -> Vec<i64>
    where
        Self: CKKSModuleInfos + GLWETrace<BE, Rg>,
    {
        let sum = Sum::inner(log_batch, log_count, false);
        assert!(
            sum.fits::<_, Rg>(self, n),
            "ckks_inner_sum_galois_elements: the window exceeds the slot count"
        );
        sum.galois_elements(self, n)
    }

    /// poulpy-core's `glwe_trace_galois_elements` at degree `n` over the levels of the replicate, reversed.
    ///
    /// # Panics
    ///
    /// When the window exceeds the slots of degree `n`.
    fn ckks_replicate_galois_elements_reference(&self, n: Degree, log_batch: usize, log_count: usize) -> Vec<i64>
    where
        Self: CKKSModuleInfos + GLWETrace<BE, Rg>,
    {
        let sum = Sum::replicate(log_batch, log_count);
        assert!(
            sum.fits::<_, Rg>(self, n),
            "ckks_replicate_galois_elements: the window exceeds the slot count"
        );
        sum.galois_elements(self, n)
    }

    /// The larger of the selected `ckks_copy_tmp_bytes` from `a` to `res` and poulpy-core's
    /// `glwe_trace_assign_tmp_bytes` of `res` under `key`, or on a replicated layout those of the copy the shaping
    /// depth wider beside it, and of the selected `ckks_round_tmp_bytes` from it into `res`.
    fn ckks_inner_sum_tmp_bytes_reference<R, A, K>(&self, res: &R, a: &A, key: &K) -> usize
    where
        Self: CKKSCopyOps<BE, Rg> + CKKSRoundOps<BE, Rg> + GLWEBytesOf<BE> + GLWETrace<BE, Rg>,
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        K: GGLWEInfos,
    {
        sum_tmp_bytes(self, res, a, key)
    }

    /// Refuses, before any write and in this order, a rotation that is not a multiple of a replicated layout's period, a
    /// window exceeding the slots of `res`, a mean of `Integer` slots, a missing key of a rotation at the width
    /// `min(a.k(), res.k())`, plus the shaping depth on a replicated layout (`MissingAutomorphismKey` or
    /// `AutomorphismKeyTooNarrow`), the budget of the copy into `res` and of the mean's division
    /// (`InsufficientHomomorphicCapacity`), then an arena below [`Self::ckks_inner_sum_tmp_bytes_reference`] at the
    /// widest key layout. Then the selected `ckks_copy` of `a` into `res`, poulpy-core's summed `glwe_trace_assign` over
    /// the levels of the window, and, for a mean, the selected `ckks_div_pow2_assign`, on a replicated layout on a copy
    /// the shaping depth under the scale, rounded into `res` by the selected `ckks_round`. Refusals carry
    /// `op: "ckks_inner_sum"`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the sum's operands, batch, count and normalization, keys and scratch"
    )]
    fn ckks_inner_sum_reference<R, A, H>(
        &self,
        log_batch: usize,
        log_count: usize,
        normalize: bool,
        res: &mut R,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: CKKSModuleInfos
            + CKKSCopyOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + CKKSRoundOps<BE, Rg>
            + GLWEBytesOf<BE>
            + GLWETrace<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetAutomorphismKey<BE, Rg>,
    {
        sum_into(self, res, a, Sum::inner(log_batch, log_count, normalize), keys, scratch)
    }

    /// [`Self::ckks_inner_sum_reference`] in place, the keys looked up at `res.k()` and no copy.
    fn ckks_inner_sum_assign_reference<R, H>(
        &self,
        log_batch: usize,
        log_count: usize,
        normalize: bool,
        res: &mut R,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: CKKSModuleInfos
            + CKKSCopyOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + CKKSRoundOps<BE, Rg>
            + GLWEBytesOf<BE>
            + GLWETrace<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetAutomorphismKey<BE, Rg>,
    {
        sum_assign(self, res, Sum::inner(log_batch, log_count, normalize), keys, scratch)
    }

    /// [`Self::ckks_inner_sum_reference`] over the reversed levels and without division, refusals carrying
    /// `op: "ckks_replicate"`.
    fn ckks_replicate_reference<R, A, H>(
        &self,
        log_batch: usize,
        log_count: usize,
        res: &mut R,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: CKKSModuleInfos
            + CKKSCopyOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + CKKSRoundOps<BE, Rg>
            + GLWEBytesOf<BE>
            + GLWETrace<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetAutomorphismKey<BE, Rg>,
    {
        sum_into(self, res, a, Sum::replicate(log_batch, log_count), keys, scratch)
    }

    /// [`Self::ckks_replicate_reference`] in place, the keys looked up at `res.k()` and no copy.
    fn ckks_replicate_assign_reference<R, H>(
        &self,
        log_batch: usize,
        log_count: usize,
        res: &mut R,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: CKKSModuleInfos
            + CKKSCopyOps<BE, Rg>
            + CKKSPow2Ops<BE, Rg>
            + CKKSRoundOps<BE, Rg>
            + GLWEBytesOf<BE>
            + GLWETrace<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetAutomorphismKey<BE, Rg>,
    {
        sum_assign(self, res, Sum::replicate(log_batch, log_count), keys, scratch)
    }
}

impl<BE: Backend, Rg: Ring> CKKSInnerSumReference<BE, Rg> for Module<BE> {}

fn sum_tmp_bytes<BE: Backend, M, R, A, K, Rg: Ring>(module: &M, res: &R, a: &A, key: &K) -> usize
where
    M: CKKSCopyOps<BE, Rg> + CKKSRoundOps<BE, Rg> + GLWEBytesOf<BE> + GLWETrace<BE, Rg> + ?Sized,
    R: CKKSCtBounds,
    A: CKKSCtBounds,
    K: GGLWEInfos,
{
    let Some(lambda) = product_depth(a.slot_layout(), a.log_delta()) else {
        return module
            .ckks_copy_tmp_bytes(res, a)
            .max(module.glwe_trace_assign_tmp_bytes(res, key));
    };
    let offset = a.k().as_usize().saturating_sub(res.k().as_usize());
    ckks_wide_copy_tmp_bytes(module, a, lambda, a.log_budget().saturating_sub(offset), |wide| {
        module
            .glwe_trace_assign_tmp_bytes(wide, key)
            .max(module.ckks_round_tmp_bytes(res, wide))
    })
}

/// An inner sum (`reverse` clear) or a replicate of `2^log_count` batches of `2^log_batch` slots.
#[derive(Clone, Copy)]
struct Sum {
    op: &'static str,
    log_batch: usize,
    log_count: usize,
    reverse: bool,
    normalize: bool,
}

impl Sum {
    fn inner(log_batch: usize, log_count: usize, normalize: bool) -> Self {
        Self {
            op: "ckks_inner_sum",
            log_batch,
            log_count,
            reverse: false,
            normalize,
        }
    }

    fn replicate(log_batch: usize, log_count: usize) -> Self {
        Self {
            op: "ckks_replicate",
            log_batch,
            log_count,
            reverse: true,
            normalize: false,
        }
    }

    /// Whether the `2^log_count` batches of `2^log_batch` slots fit in the slots of a degree-`n` ciphertext.
    fn fits<M: CKKSModuleInfos + ?Sized, Rg: Ring>(self, module: &M, n: Degree) -> bool {
        self.log_batch
            .checked_add(self.log_count)
            .is_some_and(|log| log <= module.ckks_slots_of_degree::<Rg>(n.as_usize()).ilog2() as usize)
    }

    /// The Galois elements of the sum's keys on a degree-`n` ciphertext, in the order the trace looks them up.
    fn galois_elements<BE: Backend, M: GLWETrace<BE, Rg> + ?Sized, Rg: Ring>(self, module: &M, n: Degree) -> Vec<i64> {
        module.glwe_trace_galois_elements(n, self.levels(), self.reverse)
    }

    /// The shaping depth of the sum of `a`, `None` on the full layout or for no level, a copy, exact on any layout.
    fn depth(self, a: &impl CKKSCtBounds) -> Option<usize> {
        product_depth(a.slot_layout(), a.log_delta()).filter(|_| self.log_count > 0)
    }

    /// The trace levels of the sum, once [`Self::fits`] holds.
    fn levels(self) -> Range<usize> {
        self.log_batch + 1..self.log_batch + 1 + self.log_count
    }

    /// The slot rotation of each level, in the order of [`Self::galois_elements`].
    fn rotations(self) -> impl Iterator<Item = i64> {
        (0..self.log_count).map(move |t| {
            if self.reverse {
                -(1i64 << (self.log_batch + self.log_count - 1 - t))
            } else {
                1i64 << (self.log_batch + t)
            }
        })
    }

    /// The checks before any write of a sum of `a` into `res` at width `k`, in the documented order: the rotations
    /// against a replicated layout's period, the degrees of `a` and `res`, the window, the division of `a`'s slots, on
    /// a replicated layout the rank of `res` and the shaping on the ring, the key of every rotation at `k` plus the
    /// sum's shaping depth, then the budget of the copy from `a.k` to `k` and of the division. Returns the budget of
    /// the copy and the largest scratch `bytes` gives for those keys' layouts, if any key is looked up.
    fn validate<BE: Backend, M, R, A, H, Rg: Ring>(
        self,
        module: &M,
        res: &R,
        a: &A,
        k: TorusPrecision,
        keys: &H,
        bytes: impl Fn(&GLWEAutomorphismKeyPreparedBackendRef<'_, BE, Rg>) -> usize,
    ) -> Result<(usize, Option<usize>)>
    where
        M: CKKSModuleInfos + GLWETrace<BE, Rg> + ModuleN + ?Sized,
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        H: GetAutomorphismKey<BE, Rg>,
    {
        let op = self.op;
        let n = res.n();
        // Every rotation is a multiple of the smallest, `2^log_batch`, which the period divides once `log_r <= log_batch`.
        if self.log_count > 0
            && let SlotLayout::Replicated(layout) = a.slot_layout()
            && self.log_batch < layout.log_r()
        {
            ensure_admissible_rotation(op, a.slot_layout(), 1i64 << self.log_batch)?;
        }
        crate::ensure_operand_degrees(op, module, [n, a.n()])?;
        if !self.fits::<_, Rg>(module, n) {
            return Err(CKKSCompositionError::InvalidOperand {
                op,
                reason: format!(
                    "2^{} batches of 2^{} slots exceed the {} slots",
                    self.log_count,
                    self.log_batch,
                    module.ckks_slots_of_degree::<Rg>(n.as_usize())
                ),
            }
            .into());
        }
        let divides = self.normalize && self.log_count > 0;
        if divides && a.slots() == SlotsKind::Integer {
            return Err(CKKSCompositionError::InvalidOperand {
                op,
                reason: format!(
                    "dividing Integer slots by 2^{} need not give integers; relabel them Real first",
                    self.log_count
                ),
            }
            .into());
        }
        if self.depth(a).is_some() {
            ensure_shaped_round::<Rg, _, _>(op, res, a)?;
        }
        let mut most = None;
        let switched = TorusPrecision((k.as_usize() + self.depth(a).unwrap_or(0)) as u32);
        for (rotation, element) in self.rotations().zip(self.galois_elements(module, n)) {
            let key = keys
                .get_automorphism_key(element, switched)
                .map_err(|source| CKKSCompositionError::automorphism_key_lookup(op, rotation, switched.into(), source))?;
            most = most.max(Some(bytes(&key)));
        }
        let log_budget = checked_log_budget_sub(op, a.log_budget(), a.k().as_usize() - k.as_usize())?;
        if divides {
            checked_log_budget_sub(op, log_budget, self.log_count)?;
        }
        Ok((log_budget, most))
    }
}

fn sum_into<BE: Backend, M, R, A, H, Rg: Ring>(
    module: &M,
    res: &mut R,
    a: &A,
    sum: Sum,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    M: CKKSModuleInfos
        + CKKSCopyOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSRoundOps<BE, Rg>
        + GLWEBytesOf<BE>
        + GLWETrace<BE, Rg>
        + ModuleN
        + ?Sized,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
    H: GetAutomorphismKey<BE, Rg>,
{
    // The copy narrows the sum to `res`'s width, at which every rotation then switches.
    let k = a.k().min(res.k());
    let lambda = sum.depth(a);
    let (log_budget, bytes) = sum.validate(module, &*res, a, k, keys, |key| sum_tmp_bytes(module, &*res, a, key))?;
    ensure_sum_scratch(sum, scratch, bytes)?;
    let Some(lambda) = lambda else {
        module.ckks_copy(res, a, scratch)?;
        return trace(module, res, sum, keys, scratch);
    };
    let (mut wide, mut scratch) = ckks_wide_copy(module, a, lambda, log_budget, scratch)?;
    trace(module, &mut wide, sum, keys, &mut scratch)?;
    res.set_k(k);
    module.ckks_round(res, &wide, &mut scratch)
}

fn sum_assign<BE: Backend, M, R, H, Rg: Ring>(
    module: &M,
    res: &mut R,
    sum: Sum,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    M: CKKSModuleInfos
        + CKKSCopyOps<BE, Rg>
        + CKKSPow2Ops<BE, Rg>
        + CKKSRoundOps<BE, Rg>
        + GLWEBytesOf<BE>
        + GLWETrace<BE, Rg>
        + ModuleN
        + ?Sized,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    H: GetAutomorphismKey<BE, Rg>,
{
    let lambda = sum.depth(&*res);
    let (log_budget, bytes) = sum.validate(module, &*res, &*res, res.k(), keys, |key| {
        sum_tmp_bytes(module, &*res, &*res, key)
    })?;
    ensure_sum_scratch(sum, scratch, bytes)?;
    let Some(lambda) = lambda else {
        return trace(module, res, sum, keys, scratch);
    };
    let (mut wide, mut scratch) = ckks_wide_copy(module, &*res, lambda, log_budget, scratch)?;
    trace(module, &mut wide, sum, keys, &mut scratch)?;
    module.ckks_round(res, &wide, &mut scratch)
}

/// The arena check of a validated sum, which a sum that looks up no key skips: it has no key layout to size its query
/// with, and its constituents check their own.
fn ensure_sum_scratch<BE: Backend>(sum: Sum, scratch: &ScratchArena<'_, BE>, bytes: Option<usize>) -> Result<()> {
    if let Some(bytes) = bytes {
        ckks_ensure!(
            scratch.available() >= bytes,
            "{}: scratch below CKKSInnerSumOps::ckks_inner_sum_tmp_bytes",
            sum.op
        );
    }
    Ok(())
}

/// The summed trace of a validated sum on `res`, then the inner sum's division.
fn trace<BE: Backend, M, R, H, Rg: Ring>(
    module: &M,
    res: &mut R,
    sum: Sum,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    M: CKKSModuleInfos + CKKSCopyOps<BE, Rg> + CKKSPow2Ops<BE, Rg> + GLWETrace<BE, Rg> + ?Sized,
    R: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
    H: GetAutomorphismKey<BE, Rg>,
{
    module.glwe_trace_assign(res, sum.levels(), sum.reverse, false, keys, scratch);
    if sum.normalize {
        module.ckks_div_pow2_assign(sum.log_count, res)?;
    }
    Ok(())
}
