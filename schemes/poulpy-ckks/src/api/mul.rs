use crate::CKKSResult as Result;
use poulpy_core::layouts::GLWEToBackendMut;
use poulpy_core::layouts::IntPolyInfos;
use poulpy_core::layouts::{GGLWEInfos, GLWEInfos, GLWEToBackendRef, GetTensorKey};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Backend, CnvPVecRToBackendMut, CnvPVecRToBackendRef, PrepareHint, Ring, ScratchArena, Standard},
};

use crate::{
    CKKSCtBounds, CKKSInfos, SetCKKSInfos,
    layouts::{CKKSLeftOperandPrepared, CKKSRightOperandPrepared},
};

/// Ciphertext–ciphertext and ciphertext–plaintext multiplication.
///
/// Multiplication is the **primary consumer** of homomorphic capacity.  Every
/// multiplication reduces `log_budget` by an amount proportional to the
/// precision of the operands, plus an additional reduction if the destination
/// buffer cannot hold the full natural result.
///
/// # Metadata
///
/// ## Ciphertext–ciphertext multiplication (`ckks_mul_*`, `ckks_square_*`)
///
/// Let:
/// ```text
/// natural_budget = min(a.log_budget, b.log_budget) − max(a.log_delta, b.log_delta)
/// log_delta_out  = min(a.log_delta, b.log_delta)
/// natural_eff_k  = natural_budget + log_delta_out
/// offset         = max(0, natural_eff_k − dst.k())
///
/// log_budget_out = natural_budget − offset
/// ```
///
/// **Capacity consumed by the multiplication itself**: `max(a.log_delta, b.log_delta)` bits.
/// **Additional reduction from small `dst`**: `offset` bits.
///
/// The result is produced at the destination's **requested `dst.k()`** (value-preserving
/// rounding when narrower than the natural width), not the buffer's allocation — the
/// same contract as the plaintext product below.
///
/// For the common case of equal-precision operands (`a.log_delta == b.log_delta == Δ`):
///
/// ```text
/// natural_eff_k  = a.log_budget   (= b.log_budget when budgets are also equal)
/// log_delta_out  = Δ
/// offset         = max(0, a.log_budget − dst.k())
/// log_budget_out = a.log_budget − Δ − offset
/// ```
///
/// Errors with `MultiplicationPrecisionUnderflow` if `natural_budget < 0`
/// (i.e. `min(log_budget) < max(log_delta)`).
///
/// ## Ciphertext–plaintext multiplication (`ckks_mul_pt_*`)
///
/// ```text
/// natural_budget = a.log_budget − pt.log_delta
/// log_delta_out  = a.log_delta
/// natural_eff_k  = natural_budget + a.log_delta
///                = a.k() − pt.log_delta
/// offset         = max(0, natural_eff_k − dst.k())
///
/// log_budget_out = natural_budget − offset
/// ```
///
/// **Capacity consumed**: `pt.log_delta` bits (precision of the plaintext
/// multiplier), plus `offset`.
///
/// The result is produced at the destination's **requested `dst.k()`** (with
/// value-preserving rounding of the low bits when it is narrower than the natural
/// width), not at the buffer's limb-aligned allocation. Allocate `dst` at the
/// exact `k` you want the product at — this is how a leveled consumer (e.g. the PaCo
/// blind rotation) evaluates the whole downstream circuit at a lower, cheaper width.
///
/// **Plaintext operand**: `pt` is multiplied in as a full-width **integer
/// polynomial** (bottom-up encoding) — every stored limb participates
/// (the convolution masks it at its declared `pt.encoded_k()` — plaintext
/// operands are integer polynomials, not Torus elements, and are bounded by
/// `IntPolyInfos` to state that width).
/// Allocate `pt` at exactly the precision you want folded in;
/// a reduced `pt.k()` / `log_budget` does not narrow it.
///
/// A constant is a plaintext of its natural degree: a real constant of degree
/// 1, a complex one `[re, im]` of degree 2 (`i = X^(N/2)`), or `c·π_S` of
/// degree `2R` on a replicated layout. A degree-1 plaintext multiplies as an
/// integer, without the transform.
///
/// # Metadata of a plaintext product
///
/// ```text
/// slots        = a.slots.join(pt.slots)         (an Integer ciphertext times a constant labelled Real is Real)
/// log_sparsity = min(a.log_sparsity, log2(a.n / pt.n))
/// slot_layout  = a's, a plaintext of degree 1 on the full layout taking any, every other route a's and pt's shared one
/// ```
///
/// # Slot layouts
///
/// Ciphertext operands, and a plaintext operand, must share one slot
/// layout, which the product carries; a plaintext of degree 1 on the full
/// layout is a scalar and multiplies any layout. A
/// [`SlotLayout::Replicated`](crate::SlotLayout::Replicated) product is
/// computed `λ = ShapingProfile::shaping_depth(log_delta)` bits under the
/// scale and rounded to the result width with
/// [`CKKSRoundOps::ckks_round`](crate::api::CKKSRoundOps::ckks_round),
/// so its rounding error is shaped; `log_delta` is the product's scale for
/// ciphertext operands and the plaintext's for plaintext operands.
///
/// A ciphertext product looks its tensor key up, and refuses with
/// [`MissingRelinearizationKey`](crate::CKKSCompositionError::MissingRelinearizationKey) or [`RelinearizationKeyTooNarrow`](crate::CKKSCompositionError::RelinearizationKeyTooNarrow)
/// before any write, at the width its relinearization decomposes: the
/// operands' `max(a.k, b.k)` when it takes the one-pass product (rank 1, one
/// radix across the operands, the destination and the key, and a convolution
/// offset of at least the radix), and otherwise the width of its tensor
/// intermediate, `max(a.k, b.k, res.k)`, which a replicated product computes
/// `λ` bits under the result, `max(a.k, b.k, res.k + λ)`.
///
/// # Rescaling after multiplication
///
/// After a ciphertext–ciphertext multiplication the result has a lower
/// `log_budget` but the same `log_delta`; the destination buffer keeps its
/// allocated width (allocate the destination at exactly the `k` you want the
/// product at). To trade further budget for precision under `log_delta` — the
/// closest analogue of an RNS "rescale" — use
/// [`CKKSPow2Ops::ckks_div_pow2_assign`](crate::api::CKKSPow2Ops::ckks_div_pow2_assign).
pub trait CKKSMulOps<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes for [`Self::ckks_mul_into`] / [`Self::ckks_mul_assign`] /
    /// [`Self::ckks_mul_prepared_assign`] with result `res` and operands `a`, `b`.
    ///
    /// The operands must be passed: the internal tensor intermediate is carved
    /// at `max(a.k(), b.k())`; `res` supplies its physical result shape and
    /// capacity, but its pre-call precision does not widen the intermediate.
    /// A replicated product carves it up to `MAX_PASS_BITS` wider, with the wide
    /// result rounded into `res`, which the query covers.
    /// For `_assign` pass `dst` as both `res` and `a`; for
    /// `_prepared_assign` pass the [`CKKSRightOperandPrepared`], whose infos report
    /// the operand it was prepared from.
    fn ckks_mul_tmp_bytes<R, A, B, T>(&self, res: &R, a: &A, b: &B, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        B: CKKSCtBounds,
        T: GGLWEInfos;

    /// Scratch bytes for [`Self::ckks_square_into`] / [`Self::ckks_square_assign`]
    /// with result `res` and operand `a` (pass `dst` twice for `_assign`).
    fn ckks_square_tmp_bytes<R, A, T>(&self, res: &R, a: &A, tsk: &T) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        T: GGLWEInfos;

    /// Scratch bytes for [`Self::ckks_mul_pt_into`] / [`Self::ckks_mul_pt_assign`] with result `res`, ciphertext `a`
    /// (pass `dst` twice for `_assign`) and `b` the plaintext of the call, or a layout of its degree and `k`: the
    /// product's scratch follows the degree of `b`, so a smaller degree under-reports.
    fn ckks_mul_pt_tmp_bytes<R, A, P>(&self, res: &R, a: &A, b: &P) -> usize
    where
        R: CKKSCtBounds,
        A: CKKSCtBounds,
        P: CKKSInfos;

    /// Computes `dst = a * b` using tensor-product keyswitching via `tsk`.
    ///
    /// See the trait-level documentation for the exact metadata rule including
    /// the capacity offset.
    fn ckks_mul_into<Dst, A, B, H>(&self, dst: &mut Dst, a: &A, b: &B, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        B: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetTensorKey<BE, Rg>;

    /// Computes `dst *= a` in-place using tensor-product keyswitching via `tsk`.
    fn ckks_mul_assign<Dst, A, H>(&self, dst: &mut Dst, a: &A, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetTensorKey<BE, Rg>;

    /// Computes `dst *= prepared` in-place against a caller-prepared right operand,
    /// relinearizing via `tsk`.
    ///
    /// Equivalent to [`Self::ckks_mul_assign`] with `a` pre-prepared by
    /// [`CKKSRightOperandPreparedFactory::ckks_right_operand_prepare_alloc`]; same metadata rule and scratch bound
    /// ([`Self::ckks_mul_tmp_bytes`]).
    fn ckks_mul_prepared_assign<Dst, P, H>(
        &self,
        dst: &mut Dst,
        prepared: &CKKSRightOperandPrepared<BE, Rg, P>,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        P: CnvPVecRToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>;

    /// Computes `dst = a * a` (squaring) using tensor-product keyswitching.
    ///
    /// Equivalent to `ckks_mul_into(dst, a, a, tsk)` with the same metadata rule.
    fn ckks_square_into<Dst, A, H>(&self, dst: &mut Dst, a: &A, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        H: GetTensorKey<BE, Rg>;

    /// Computes `dst = dst * dst` (squaring in-place) using tensor-product keyswitching.
    fn ckks_square_assign<Dst, H>(&self, dst: &mut Dst, tsk: &H, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        H: GetTensorKey<BE, Rg>;

    /// Computes `dst = a * pt` where `pt` is a plaintext of a degree dividing the ciphertext's, a constant included.
    ///
    /// See the trait-level documentation for the exact metadata rule including
    /// the capacity offset.
    ///
    /// # Errors
    ///
    /// In this order, before any write to `dst`: `InvalidOperand` when `a` and `pt` do not share one slot layout, a
    /// degree-1 `pt` on the full layout taking any; `PlaintextBase2KMismatch` for a `pt` of another radix than `a`; `PlaintextDegreeMismatch` for a `pt` whose
    /// degree is not `a`'s or a power-of-two divisor of it; `MultiplicationPrecisionUnderflow` when `a.log_budget` is
    /// below `pt.log_delta`; `InsufficientHomomorphicCapacity` when `dst.k()` is below `a.log_delta`; then `Internal`
    /// for a `scratch` below [`Self::ckks_mul_pt_tmp_bytes`]. `dst` is untouched on refusal.
    fn ckks_mul_pt_into<Dst, A, P>(&self, dst: &mut Dst, a: &A, pt: &P, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds,
        P: GLWEToBackendRef<BE, Rg> + IntPolyInfos + CKKSCtBounds;

    /// Computes `dst *= pt` in-place.
    ///
    /// # Errors
    ///
    /// Those of [`Self::ckks_mul_pt_into`] with `dst` as `a`, in its order. `dst` is untouched on refusal.
    fn ckks_mul_pt_assign<Dst, P>(&self, dst: &mut Dst, pt: &P, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        Dst: GLWEToBackendMut<BE, Rg> + GLWEToBackendRef<BE, Rg> + CKKSCtBounds + SetCKKSInfos,
        P: GLWEToBackendRef<BE, Rg> + IntPolyInfos + CKKSCtBounds;
}

/// Allocates and prepares [`CKKSLeftOperandPrepared`] operands.
pub trait CKKSLeftOperandPreparedFactory<BE: Backend, Rg: Ring = Standard>
where
    Self: CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    /// A left operand for a ciphertext of `infos`, on its `ceil(k / base2k)` limbs and `rank + 1` columns, in the
    /// representation `hint` selects, as
    /// [`CKKSRightOperandPreparedFactory::ckks_right_operand_prepare_alloc`] describes it, which
    /// [`Self::ckks_left_operand_prepare`] fills. Its contents are unspecified until then, and its infos report `infos`
    /// and no metadata. Below the backend's minimum degree it is held at that degree, at which preparation embeds a
    /// plaintext right operand only, refusing any other source below it.
    fn ckks_left_operand_prepared_alloc_from_infos<A>(&self, infos: &A, hint: PrepareHint) -> CKKSLeftOperandPrepared<BE, Rg>
    where
        A: GLWEInfos,
    {
        let (n, size) = (infos.n().as_usize().max(BE::MIN_DEGREE), infos.size());
        CKKSLeftOperandPrepared {
            prep: self.cnv_pvec_left_alloc(n, infos.rank().as_usize() + 1, size, hint),
            size,
            layout: infos.glwe_layout(),
            meta: None,
        }
    }

    /// Bytes of a left operand [`Self::ckks_left_operand_prepared_alloc_from_infos`] allocates for `infos` under `hint`.
    fn ckks_left_operand_prepared_bytes_of_from_infos<A>(&self, infos: &A, hint: PrepareHint) -> usize
    where
        A: GLWEInfos,
    {
        self.cnv_pvec_left_bytes_of(
            infos.n().as_usize().max(BE::MIN_DEGREE),
            infos.rank().as_usize() + 1,
            infos.size(),
            hint,
        )
    }

    /// Scratch bytes of [`Self::ckks_left_operand_prepare`] and [`Self::ckks_left_operand_prepare_alloc`] for an
    /// operand shaped like `a`: a GLWE shaped like `a`, to normalize it into when its canonical flag is clear, and the
    /// larger of the normalization's and the forward transform's scratch.
    fn ckks_left_operand_prepare_tmp_bytes<A>(&self, a: &A) -> usize
    where
        A: CKKSCtBounds;

    /// Prepares `a` into `res`, a left operand allocated for `a`'s layout, with no allocation:
    /// [`Self::ckks_left_operand_prepare_alloc`] of `a` under `res`'s hint, bit for bit. `res` then reports `a`'s layout
    /// and metadata; preparing again into it refills it. Takes [`Self::ckks_left_operand_prepare_tmp_bytes`] of scratch.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` for an `a` below the backend's minimum degree, or of another degree, radix, `k` or rank than
    /// `res` was allocated for, before any write to `res`.
    fn ckks_left_operand_prepare<A>(
        &self,
        res: &mut CKKSLeftOperandPrepared<BE, Rg>,
        a: &A,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds;

    /// Prepares `a` as a left operand of
    /// [`CKKSDotProductOps::ckks_dot_product_prepared`](crate::api::CKKSDotProductOps::ckks_dot_product_prepared),
    /// as [`CKKSRightOperandPreparedFactory::ckks_right_operand_prepare_alloc`] prepares a right one.
    fn ckks_left_operand_prepare_alloc<A>(
        &self,
        a: &A,
        hint: PrepareHint,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<CKKSLeftOperandPrepared<BE, Rg>>
    where
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds;
}

/// Allocates and prepares [`CKKSRightOperandPrepared`] operands.
pub trait CKKSRightOperandPreparedFactory<BE: Backend, Rg: Ring = Standard>
where
    Self: CnvPVecAlloc<BE> + CnvPVecBytesOf,
{
    /// As [`CKKSLeftOperandPreparedFactory::ckks_left_operand_prepared_alloc_from_infos`], a right operand, which
    /// [`Self::ckks_right_operand_prepare`] fills.
    fn ckks_right_operand_prepared_alloc_from_infos<A>(&self, infos: &A, hint: PrepareHint) -> CKKSRightOperandPrepared<BE, Rg>
    where
        A: GLWEInfos,
    {
        let (n, size) = (infos.n().as_usize().max(BE::MIN_DEGREE), infos.size());
        CKKSRightOperandPrepared {
            prep: self.cnv_pvec_right_alloc(n, infos.rank().as_usize() + 1, size, hint),
            size,
            layout: infos.glwe_layout(),
            meta: None,
            _backend: std::marker::PhantomData,
        }
    }

    /// Bytes of a right operand [`Self::ckks_right_operand_prepared_alloc_from_infos`] allocates for `infos` under
    /// `hint`.
    fn ckks_right_operand_prepared_bytes_of_from_infos<A>(&self, infos: &A, hint: PrepareHint) -> usize
    where
        A: GLWEInfos,
    {
        self.cnv_pvec_right_bytes_of(
            infos.n().as_usize().max(BE::MIN_DEGREE),
            infos.rank().as_usize() + 1,
            infos.size(),
            hint,
        )
    }

    /// As [`CKKSLeftOperandPreparedFactory::ckks_left_operand_prepare_tmp_bytes`], for
    /// [`Self::ckks_right_operand_prepare`] and [`Self::ckks_right_operand_prepare_alloc`].
    fn ckks_right_operand_prepare_tmp_bytes<A>(&self, a: &A) -> usize
    where
        A: CKKSCtBounds;

    /// As [`CKKSLeftOperandPreparedFactory::ckks_left_operand_prepare`], into a right operand:
    /// [`Self::ckks_right_operand_prepare_alloc`] of `a`, bit for bit. Takes
    /// [`Self::ckks_right_operand_prepare_tmp_bytes`] of scratch.
    ///
    /// # Errors
    ///
    /// As [`CKKSLeftOperandPreparedFactory::ckks_left_operand_prepare`], except for a plaintext below the backend's
    /// minimum degree, which preparation embeds at it.
    fn ckks_right_operand_prepare<P, A>(
        &self,
        res: &mut CKKSRightOperandPrepared<BE, Rg, P>,
        a: &A,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: CnvPVecRToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds;

    /// Prepares `a` as a reusable right operand for [`CKKSMulOps::ckks_mul_prepared_assign`]
    /// and [`CKKSDotProductOps::ckks_dot_product_prepared`](crate::api::CKKSDotProductOps::ckks_dot_product_prepared).
    ///
    /// Hoists the forward transform of `a` so the same operand can multiply many
    /// destinations without re-preparing it (e.g. one `X^{gsp}` across a BSGS
    /// giant-step level): `a`, normalized first if its canonical flag is clear,
    /// on its `ceil(k / base2k)` limbs. `hint` tells the backend how the operand
    /// will be used, [`PrepareHint::OneShot`] for one product and
    /// [`PrepareHint::Reuse`] for many; it may pick another representation for
    /// each, but the products give the same bits under either. The returned
    /// [`CKKSRightOperandPrepared`] is backend-resident (heap-owned), so it draws no
    /// scratch once produced, and its infos report `a`'s layout and metadata
    /// (no noise estimate: only fresh ciphertexts carry one). Producing it takes
    /// [`Self::ckks_right_operand_prepare_tmp_bytes`] of scratch, which [`CKKSMulOps::ckks_mul_tmp_bytes`] covers. It
    /// is [`Self::ckks_right_operand_prepare`] of `a` into [`Self::ckks_right_operand_prepared_alloc_from_infos`] of
    /// `a` under `hint`.
    fn ckks_right_operand_prepare_alloc<A>(
        &self,
        a: &A,
        hint: PrepareHint,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<CKKSRightOperandPrepared<BE, Rg>>
    where
        A: GLWEToBackendRef<BE, Rg> + CKKSCtBounds;
}
