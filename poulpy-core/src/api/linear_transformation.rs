//! Safe, user-facing traits for the GLWE linear transformation (BSGS).
//!
//! Dispatch follows the same `api -> oep -> delegates <- reference` pattern as the
//! other operation families: this module defines the abstract trait, the backend
//! extension point lives in [`crate::oep::GLWELinearTransformationImpl`], the blanket
//! wiring is in the (private) `delegates` module, and the reference algorithms
//! are in [`crate::reference::linear_transformation`].

#![allow(clippy::too_many_arguments)]

use crate::layouts::BabyStepOperand;
use poulpy_hal::layouts::{Backend, Ring, ScratchArena, Standard};

use crate::layouts::{
    GGLWEInfos, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, LinearTransformation,
    LinearTransformationPlan,
    prepared::{LinearTransformationBabySteps, PreparedDiagonal},
};

/// GLWE-level setup and evaluation of a resident (prepared) linear
/// transformation (`LinearTransformation<PreparedDiagonal<…>>`).
///
/// The API is split into three phases (allocate / populate / evaluate); see
/// [`LinearTransformation::alloc_prepared`] and
/// [`LinearTransformationBabySteps::alloc`] for the allocation half.
pub trait GLWELinearTransformationOps<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes required by [`Self::glwe_linear_transformation_eval_into`] for a transform
    /// with the schedule `plan` ([`LinearTransformation::index`]), which gives the giant-step
    /// tree of [`BsgsRotations::PowersOfTwo`](crate::layouts::BsgsRotations::PowersOfTwo); every
    /// plan with a key per step gives the same bytes. `pt` is the layout of the diagonals, whose
    /// rank selects the product: plaintexts at rank 0, ciphertexts at the rank of `a`, then relinearized
    /// with a tensor key no wider than `tsk`, which plaintext diagonals never read. `key` is the widest
    /// key the transform switches with.
    fn glwe_linear_transformation_eval_tmp_bytes<R, A, B, K, T>(
        &self,
        res: &R,
        a: &A,
        pt: &B,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    /// Scratch bytes required by [`Self::glwe_linear_transformation_eval_into`] when
    /// the RHS is *streamed* (an unprepared plaintext-diagonal `P`): the streamed
    /// inner product additionally holds one resident `CnvPVecR` diagonal slot. `plan`
    /// as in [`Self::glwe_linear_transformation_eval_tmp_bytes`], `pt` the narrowest diagonal.
    fn glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
        &self,
        res: &R,
        a: &A,
        pt: &B,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    /// Scratch bytes required by [`Self::glwe_linear_transformation_eval_sum_into`]:
    /// [`Self::glwe_linear_transformation_eval_tmp_bytes`] plus one giant-step product buffer,
    /// `plan` the schedule of the first term.
    fn glwe_linear_transformation_eval_sum_tmp_bytes<R, A, B, K, T>(
        &self,
        res: &R,
        a: &A,
        pt: &B,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    /// Scratch bytes required by [`Self::glwe_linear_transformation_eval_sum_into`] when the transforms are
    /// *streamed* (unprepared plaintext diagonals): [`Self::glwe_linear_transformation_eval_sum_tmp_bytes`] plus the
    /// resident `CnvPVecR` slot of [`Self::glwe_linear_transformation_eval_unprepared_rhs_tmp_bytes`].
    fn glwe_linear_transformation_eval_sum_unprepared_rhs_tmp_bytes<R, A, B, K, T>(
        &self,
        res: &R,
        a: &A,
        pt: &B,
        plan: &LinearTransformationPlan,
        tsk: &T,
        key: &K,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    /// Scratch bytes required by [`Self::glwe_linear_transformation_baby_steps_prepare`] for a
    /// cache of the baby steps of `plan`, which gives the doubling of
    /// [`BsgsRotations::PowersOfTwo`](crate::layouts::BsgsRotations::PowersOfTwo); every plan with
    /// a key per step gives the same bytes.
    fn glwe_linear_transformation_baby_steps_prepare_tmp_bytes<A, K>(
        &self,
        a: &A,
        plan: &LinearTransformationPlan,
        key: &K,
    ) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Scratch bytes required by [`Self::glwe_linear_transformation_rhs_prepare`] and
    /// [`Self::glwe_linear_transformation_rhs_prepare_diagonal`], `pt_infos` the narrowest diagonal.
    fn glwe_linear_transformation_rhs_prepare_tmp_bytes<P>(&self, pt_infos: &P) -> usize
    where
        P: GLWEInfos;

    /// Encodes every diagonal of `lt` into the matching pre-allocated `CnvPVecR`
    /// slot of `prepared`.
    ///
    /// `prepared` must have been sized via
    /// [`LinearTransformation::alloc_prepared`] for the same BSGS schedule as
    /// `lt`. Performs zero `CnvPVecR` allocations. The proxy must also carry the
    /// diagonals' degree, which may be below the ring degree, a plaintext diagonal below `MIN_DEGREE` being embedded
    /// at it; `lt.first_diagonal_plaintext()` is the proxy every caller should pass.
    fn glwe_linear_transformation_rhs_prepare<P>(
        &self,
        prepared: &mut LinearTransformation<PreparedDiagonal<BE::OwnedBuf, BE, Rg>>,
        lt: &LinearTransformation<P>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        P: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    /// Encodes the diagonal `pt` of the giant step `giant` and the baby step `baby` into its pre-allocated `CnvPVecR`
    /// slot of `prepared`, as [`Self::glwe_linear_transformation_rhs_prepare`] encodes each diagonal of a
    /// transformation, under [`Self::glwe_linear_transformation_rhs_prepare_tmp_bytes`]: a caller staging one
    /// diagonal at a time prepares each in turn.
    ///
    /// # Panics
    ///
    /// Before any write to `prepared`, if it has no slot for the two steps, or `pt` is not of its `base2k`, `k`, degree
    /// and rank.
    fn glwe_linear_transformation_rhs_prepare_diagonal<P>(
        &self,
        prepared: &mut LinearTransformation<PreparedDiagonal<BE::OwnedBuf, BE, Rg>>,
        giant: i64,
        baby: i64,
        pt: &P,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        P: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    /// Fills a pre-allocated baby-step cache with the rotated, prepared versions
    /// of `a`.
    ///
    /// `cache` must have been allocated by [`LinearTransformationBabySteps::alloc`] or carved by
    /// [`ScratchArenaTakeGLWELinearTransformationBabySteps::take_glwe_linear_transformation_baby_steps_scratch`](crate::ScratchArenaTakeGLWELinearTransformationBabySteps::take_glwe_linear_transformation_baby_steps_scratch).
    /// Performs zero `CnvPVecL` allocations.
    fn glwe_linear_transformation_baby_steps_prepare<A, H, L: BabyStepOperand<BE, Rg>>(
        &self,
        cache: &mut LinearTransformationBabySteps<BE, Rg, L>,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetAutomorphismKey<BE, Rg>;

    /// Computes `res = M(a)` from the prepared left cache `lhs` (the input mapped by
    /// the baby Galois elements) and the matrix `rhs`, generic over the diagonal representation
    /// `P` (see [`GLWEDiagonalProd`](crate::layouts::GLWEDiagonalProd)), the rank of the diagonals selecting the product:
    /// plaintexts at rank 0, multiplied into each giant step's product, or ciphertexts of the rank of `a`,
    /// prepared by [`Self::glwe_linear_transformation_rhs_prepare`] or streamed, whose products of each giant step are
    /// summed in DFT and relinearized once with the tensor key of `keys` at the larger of the `k` of `lhs`
    /// ([`LinearTransformationBabySteps::k`]) and of the diagonals, the products resolved at the `k` of `res` where
    /// that is larger, at most that key's `max_input_k`, through the one-pass relinearization where it
    /// applies (rank 1, `cnv_offset` at least `base2k`, the tensor key at `res`'s `base2k`), else as a tensor.
    /// Where the one-pass product applies, one identity giant step is
    /// [`GLWEPreparedTensoring::glwe_mul_prepared_relinearize_sum`](crate::GLWEPreparedTensoring::glwe_mul_prepared_relinearize_sum)
    /// of its pairs, bit for bit.
    ///
    /// - `P = PreparedDiagonal` (resident): the diagonals are already in the
    ///   convolution domain, so each giant step is one fused accumulation.
    /// - a plaintext diagonal (streamed): each diagonal is prepared on the fly
    ///   into scratch instead of from a materialized
    ///   `LinearTransformation<PreparedDiagonal>`: lower peak memory, higher
    ///   compute, for implementations constrained by memory bandwidth.
    ///
    /// Both paths share this single evaluator and give the same result. `lhs` may
    /// carry exactly `rhs.baby_galois` or a superset (e.g. the union of baby
    /// steps needed by several transforms).
    ///
    /// # Panics
    ///
    /// Before writing `res`, if `rhs` has no diagonal or a giant step
    /// without one, if a giant step's first diagonal is not as wide as the
    /// transform's first diagonal, if a diagonal's degree raised to `MIN_DEGREE`
    /// differs from the first diagonal's, or if `lhs` lacks a baby step that `rhs`
    /// reads. The width and scale of the other plaintext diagonals are not checked: every diagonal of a
    /// transform shares them, as the encoder produces them. Ciphertext diagonals are each checked against the degree, `base2k` and
    /// rank of `res` and the first one's width, and `lhs` against the rank of `res`, and `keys` must hold the tensor
    /// key, also before writing `res`.
    fn glwe_linear_transformation_eval_into<R, P, H, L: BabyStepOperand<BE, Rg>>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        lhs: &LinearTransformationBabySteps<BE, Rg, L>,
        rhs: &LinearTransformation<P>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        P: crate::layouts::GLWEDiagonalProd<BE, Rg>,
        H: GetAutomorphismKey<BE, Rg> + GetTensorKey<BE, Rg>;

    /// Computes `res = Σ_t M_t(a_t)`, where `babies[t]` is the baby cache of
    /// `a_t` and `lts[t]` the resident transform `M_t`, all sharing one giant
    /// schedule.
    ///
    /// Each giant step's products are summed over the terms in the DFT domain
    /// and rotated once, so the sum costs the giant key switches of one
    /// transform, and `cnv_offset` applies to every term. One term is
    /// [`Self::glwe_linear_transformation_eval_into`], bit for bit. A giant
    /// step's products over every term accumulate in one unnormalized buffer:
    /// pick `base2k` for that many products (`Module::max_base2k`).
    ///
    /// # Panics
    ///
    /// Before writing `res`, if `babies` is empty or `lts` is not as
    /// long, if a transform has no diagonal or a giant step without one, or if
    /// a cache lacks a baby step that its transform reads. Also before
    /// writing `res`, unless every term shares the first one's giant schedule,
    /// source layout, and first diagonal's layout, width and scale, every
    /// giant step's first diagonal has that width, and every diagonal's degree raised to `MIN_DEGREE` equals its term's
    /// first diagonal's. The width and scale of the other plaintext diagonals are not checked:
    /// every diagonal of a transform shares them, as the encoder produces them. Ciphertext diagonals and caches are checked as by
    /// [`Self::glwe_linear_transformation_eval_into`], every cache at the first one's width.
    fn glwe_linear_transformation_eval_sum_into<R, P, H, L: BabyStepOperand<BE, Rg>>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        babies: &[&LinearTransformationBabySteps<BE, Rg, L>],
        lts: &[&LinearTransformation<P>],
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        P: crate::layouts::GLWEDiagonalProd<BE, Rg>,
        H: GetAutomorphismKey<BE, Rg> + GetTensorKey<BE, Rg>;
}
