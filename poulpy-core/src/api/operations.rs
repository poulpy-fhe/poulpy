use crate::layouts::IntPolyInfos;
use std::{collections::HashMap, ops::Range};

use poulpy_hal::layouts::{
    Backend, CnvPVecLBackendRef, CnvPVecLOwned, CnvPVecLToBackendRef, CnvPVecRToBackendRef, Ring, ScratchArena, Standard,
    VecZnxDftBackendMut,
};

use crate::layouts::{
    Degree, GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef, GGSWAtViewMut, GGSWAtViewRef, GGSWInfos, GGSWToBackendMut,
    GGSWToBackendRef, GLWEBackendRef, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey,
    TorusPrecision,
};

/// Trace over the levels `levels`, summed or normalized: the sum of the Galois conjugates of the visited levels.
///
/// Level `0` is the conjugation, on the standard ring only, and level `i >= 1` the rotation by `2^(i-1)` slots; a
/// full trace is `0..log2(n)` on the standard ring and `1..log2(n) + 1` on the conjugate-invariant ring, and
/// `levels.start..` of it the trace onto a subring. Each visited level adds its conjugate, `x <- x + phi(x)`: with
/// `normalize`, after dividing `x` by two with the shift operation's rounding, so the result is the average of the
/// conjugates, the normalized trace; without, the result is their sum. `reverse` visits the levels from the last down
/// to the first, each by its inverse Galois element, which replicates a value the forward sum would gather. The input
/// is read at any canonical state, and a nonempty trace leaves `res` canonical at `res.k()`. An empty window copies
/// the input using [`GLWECopy`] semantics; its assign form preserves the destination. Neither needs keys.
///
/// # Panics
///
/// Before writing `res`, if `levels` ends past the ring's trace, starts after its end, or holds level 0 on the
/// conjugate-invariant ring.
pub trait GLWETrace<BE: Backend, Rg: Ring = Standard> {
    /// The Galois elements a trace of a degree-`n` operand over `levels` in the direction `reverse` looks up.
    ///
    /// # Panics
    ///
    /// On the levels the trace refuses and on a degree above the module's.
    fn glwe_trace_galois_elements(&self, n: Degree, levels: Range<usize>, reverse: bool) -> Vec<i64>;

    fn glwe_trace_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Scratch required by the selected in-place trace implementation.
    fn glwe_trace_assign_tmp_bytes<A, K>(&self, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos;

    #[expect(
        clippy::too_many_arguments,
        reason = "the trace's operands, levels, direction and normalization, keys and scratch"
    )]
    fn glwe_trace<R, A, H>(
        &self,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetAutomorphismKey<BE, Rg>;

    fn glwe_trace_assign<R, H>(
        &self,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        H: GetAutomorphismKey<BE, Rg>;
}

/// Packs the selected coefficients through a merge tree and normalized trace.
///
/// The input map must be nonempty, `log_gap_out <= log2(N)`, and every index
/// must be below `N` and divisible by `2^log_gap_out`. All inputs must have the
/// same degree, radix, precision and rank. Valid calls consume and
/// mutate the input ciphertexts; their final values are not preserved.
///
/// # Panics
///
/// On invalid maps, mixed input layouts or gaps, before changing inputs or destination.
pub trait GLWEPack<BE: Backend> {
    /// The elements of [`Self::glwe_pack_galois_elements`] in the same order, without a collection.
    fn glwe_pack_galois_elements_iter(&self, n: Degree) -> impl Iterator<Item = i64>;

    /// Galois elements of the automorphism keys packing degree-`n` inputs needs.
    fn glwe_pack_galois_elements(&self, n: Degree) -> Vec<i64>;

    /// Scratch for packing inputs of layout `a` into a destination of layout `res`.
    /// The derived implementation sizes the merge tree at `a` and the final
    /// trace from `a` to `res`, including the trace's intermediate storage.
    fn glwe_pack_tmp_bytes<R, A, K>(&self, res: &R, a: &A, key: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    fn glwe_pack<R, A, H>(
        &self,
        res: &mut R,
        a: HashMap<usize, &mut A>,
        log_gap_out: usize,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendMut<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>;

    /// Packs the same coefficients as [`Self::glwe_pack`] using its scratch query.
    /// The slice must be in strictly increasing coefficient order. Packing consumes
    /// the input ciphertexts and may reorder entries and change their indices.
    ///
    /// # Panics
    /// Invalid positions, mixed layouts or short scratch leave all operands unchanged.
    fn glwe_pack_slice<R, A, H>(
        &self,
        res: &mut R,
        a: &mut [(usize, &mut A)],
        log_gap_out: usize,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendMut<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>;
}

/// Multiplication of a GLWE ciphertext by a **plaintext** operand.
///
/// The plain operand, `b` in [`Self::glwe_mul_plain`], `a` in
/// [`Self::glwe_mul_plain_assign`], is an **integer polynomial**, not a Torus
/// element: LSB-anchored, every encoded limb carries data. The convolution
/// therefore consumes it at its declared
/// [`encoded_k()`](crate::layouts::IntPolyInfos::encoded_k); the operand is
/// bounded by [`crate::layouts::IntPolyInfos`], so a type that cannot state
/// its encoded width cannot be passed here. Its `k` labels claimed precision
/// for budget arithmetic only, and `max_k()` is the allocation, never consumed
/// by compute. The ciphertext operand, a Torus element, is consumed at the
/// `k` it declares, canonical at it (see the normalized form on
/// [`crate::layouts::GLWE`]): the convolution reads every bit of its live
/// limbs, so an operand whose canonical flag is clear is normalized first.
///
/// A plaintext of degree 1 is a constant, multiplied in the coefficient domain
/// by `cnv_by_const_apply` rather than through the transform, with the bits of
/// the product by that constant embedded at the ciphertext's degree.
pub trait GLWEMulPlain<BE: Backend, Rg: Ring = Standard> {
    /// The right operand may have a degree that is a power-of-two divisor of the
    /// module's, which stands for its ring embedding; the budget is that of the
    /// degree of `b`.
    fn glwe_mul_plain_tmp_bytes<R, A, B>(&self, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos;

    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_plain<R, A, B>(&self, cnv_offset: usize, res: &mut R, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        B: GLWEToBackendRef<BE, Rg> + IntPolyInfos + GLWEInfos;

    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_plain_assign<R, A>(&self, cnv_offset: usize, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + IntPolyInfos + GLWEInfos;

    /// Scratch bytes of [`Self::glwe_mul_plain_sum`] into `res`, whatever the number of terms, for left operands
    /// of at most the limbs of `a` and plaintexts encoding at most the limbs of `b`, of degree at most that of `b`: a
    /// `b` of degree 1 bounds a sum of constants only. It counts the preparation or normalization of ciphertext left
    /// operands, which prepared ones skip.
    fn glwe_mul_plain_sum_tmp_bytes<R, A, B>(&self, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: IntPolyInfos + GLWEInfos;

    /// `res = Σ_i a[i] · b[i]`, each product at `offsets[i]`, the `cnv_offset` of [`Self::glwe_mul_plain`], summed
    /// exactly and normalized once into `res`, canonical at `res.k()`.
    ///
    /// `a[i]` is a ciphertext or a left operand prepared by [`crate::glwe_left_operand_prepare`] and reused, of the
    /// degree and columns of `res`, read at the limbs its preparation fixed; `b[i]` is a plaintext of power-of-two degree dividing that of `res`. All share the
    /// radix of `res`. Each ciphertext is read at its `k`, normalized first when its flag is clear, and each plaintext
    /// at its [`encoded_k`](IntPolyInfos::encoded_k), so a term is the [`Self::glwe_mul_plain`] product of its
    /// operands. Ciphertexts may differ in `k`, plaintexts in degree and `k`. Plaintexts of degree 1 are constants,
    /// multiplied and summed in the coefficient domain; the others are prepared at their degree, or embedded at the
    /// backend's minimum degree below it, and their products summed in the transform domain, added to the constants' sum
    /// before the one normalization.
    ///
    /// Every term's products accumulate unnormalized in one column before that normalization: pick `base2k` for
    /// `a.len()` times the products of one term (`Module::max_base2k`), up to the smaller limb count of its two operands
    /// per output limb.
    ///
    /// # Panics
    ///
    /// Before writing `res`, as [`assert_glwe_mul_plain_sum`](crate::layouts::assert_glwe_mul_plain_sum) refuses, or
    /// if `scratch` holds less than the query.
    fn glwe_mul_plain_sum<R, A, B>(&self, res: &mut R, a: &[&A], b: &[&B], offsets: &[usize], scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWELeftOperandRef<BE, Rg>,
        B: GLWEToBackendRef<BE, Rg> + IntPolyInfos + GLWEInfos;
}

/// A left operand of [`GLWEMulPlain::glwe_mul_plain_sum`].
#[expect(clippy::large_enum_variant, reason = "a view enum built per call, never stored in bulk")]
pub enum GLWELeftOperand<'a, BE: Backend + 'a, Rg: Ring = Standard> {
    Ciphertext(GLWEBackendRef<'a, BE, Rg>),
    Prepared(CnvPVecLBackendRef<'a, BE, Rg>),
}

/// Views a ciphertext or a prepared left operand as a [`GLWELeftOperand`].
pub trait GLWELeftOperandRef<BE: Backend, Rg: Ring = Standard> {
    fn to_left_operand<'a>(&'a self) -> GLWELeftOperand<'a, BE, Rg>
    where
        BE: 'a;
}

impl<BE: Backend, Rg: Ring, T: GLWEToBackendRef<BE, Rg> + GLWEInfos> GLWELeftOperandRef<BE, Rg> for T {
    fn to_left_operand<'a>(&'a self) -> GLWELeftOperand<'a, BE, Rg>
    where
        BE: 'a,
    {
        GLWELeftOperand::Ciphertext(self.to_backend_ref())
    }
}

impl<BE: Backend, Rg: Ring> GLWELeftOperandRef<BE, Rg> for CnvPVecLOwned<BE, Rg> {
    fn to_left_operand<'a>(&'a self) -> GLWELeftOperand<'a, BE, Rg>
    where
        BE: 'a,
    {
        GLWELeftOperand::Prepared(self.to_backend_ref())
    }
}

/// Sum of products of prepared GLWE ciphertexts by prepared plaintexts, each plaintext read through a Galois element:
/// `res = Σ_t a[t] ⊛ σ_{galois[t]}(b[t])`.
///
/// `a[t]` is a ciphertext prepared as a left operand by [`crate::glwe_left_operand_prepare`]: of the degree of `res`, its
/// `rank + 1` columns on `a_size` limbs. `b[t]` is a plaintext prepared as a right operand by
/// [`crate::glwe_right_operand_prepare`]: one column on `b_size` limbs, of the degree of `res` or of a power-of-two divisor of it
/// not below the backend's minimum degree, which stands for its ring embedding. Both are at radix `base2k`. `b[t]` is
/// read through `X -> X^{galois[t]}`, `1` reading it as prepared. The call transforms no operand, so one set of prepared
/// ciphertexts serves every output that shares it. The products are added in the transform domain in slice order, one
/// convolution sum per column, and normalized once into `res`, canonical at `res.k()`. One term through `1`, prepared
/// from a ciphertext of width `k` on `ceil(k / base2k)` limbs and from a plaintext on its limbs, is
/// [`GLWEMulPlain::glwe_mul_plain`] of the two, bit for bit.
pub trait GLWEMulPreparedPlainSum<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes of [`Self::glwe_mul_prepared_plain_sum`] for operands of `a_size` and `b_size` limbs, whatever the
    /// number of terms.
    fn glwe_mul_prepared_plain_sum_tmp_bytes<R>(&self, res: &R, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos;

    /// # Panics
    ///
    /// Before writing `res`, if `a` is empty or `b` or `galois` is not as long, if a Galois element is even, if
    /// a prepared ciphertext is not of the degree of `res` with `rank + 1` columns of `a_size` limbs, if a prepared
    /// plaintext is not one column of `b_size` limbs of a degree that embeds into that of `res`, or if `scratch` holds
    /// less than the query.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_plain_sum<R, AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>;

    /// Scratch bytes of [`Self::glwe_mul_prepared_plain_sum_add`] for `res` and operands of `a_size` and `b_size` limbs,
    /// whatever the number of terms.
    fn glwe_mul_prepared_plain_sum_add_tmp_bytes<R>(&self, res: &R, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos;

    /// `res += Σ_t a[t] ⊛ σ_{galois[t]}(b[t])`: the sum of [`Self::glwe_mul_prepared_plain_sum`] at `cnv_offset`, the
    /// value `res` holds added before the one normalization that rounds the result into `res`, canonical at its `k`.
    /// `res`, which may be flag-clear, is at radix `base2k`: its value enters the normalization exactly, shifted to the
    /// frame of the products.
    ///
    /// # Panics
    ///
    /// As [`Self::glwe_mul_prepared_plain_sum`], and unless `res` is at radix `base2k`.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_plain_sum_add<R, AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>;

    /// Scratch bytes of [`Self::glwe_mul_prepared_plain_sum_dft`] for an accumulator of `res_size` limbs and operands of
    /// `a_size` and `b_size` limbs, whatever the number of terms.
    fn glwe_mul_prepared_plain_sum_dft_tmp_bytes(&self, res_size: usize, a_size: usize, b_size: usize) -> usize;

    /// The sum of [`Self::glwe_mul_prepared_plain_sum`] in the DFT domain: column `c` of `res`, an accumulator of the
    /// degree of the operands with one column per ciphertext column, receives `Σ_t a[t]_c ⊛ σ_{galois[t]}(b[t])` from
    /// limb `cnv_offset_hi` of the product on, the products added in the transform domain in slice order, and limbs of
    /// `res` past the product zero, `(cnv_offset_hi, cnv_offset_lo) = cnv_offset_to_limb_offset(cnv_offset, base2k)`
    /// ([`crate::gadget::cnv_offset_to_limb_offset`]). Sums added by [`Self::glwe_mul_prepared_plain_sum_dft_add`] are
    /// finished by one `vec_znx_idft_normalize` per column, at offset `cnv_offset_lo` from radix `base2k`, into a
    /// ciphertext then canonical at its `k`: with `res` on at least `a_size + b_size - cnv_offset_hi` limbs, that is
    /// [`Self::glwe_mul_prepared_plain_sum`] of the terms of every call, bit for bit.
    ///
    /// # Panics
    ///
    /// As [`Self::glwe_mul_prepared_plain_sum`], `res` standing for the ciphertext.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_plain_sum_dft<AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>;

    /// Scratch bytes of [`Self::glwe_mul_prepared_plain_sum_dft_add`]: a one-column sum of `res_size` limbs and the
    /// scratch of [`Self::glwe_mul_prepared_plain_sum_dft`].
    fn glwe_mul_prepared_plain_sum_dft_add_tmp_bytes(&self, res_size: usize, a_size: usize, b_size: usize) -> usize;

    /// `res += Σ_t a[t] ⊛ σ_{galois[t]}(b[t])`, the sum of [`Self::glwe_mul_prepared_plain_sum_dft`] added to `res`.
    ///
    /// # Panics
    ///
    /// As [`Self::glwe_mul_prepared_plain_sum_dft`].
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_plain_sum_dft_add<AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>;
}

/// Tensor products of GLWE ciphertexts.
///
/// Both ciphertext operands are read canonical at their `k` (see the
/// normalized form on [`crate::layouts::GLWE`]): the convolution reads every
/// bit of their live limbs, so an operand whose canonical flag is clear is
/// normalized first.
///
/// Each column of the tensor, the cross columns included, is rounded once from
/// its convolution window
/// ([`normalize_input_limb_bound_guarded`](crate::normalize_input_limb_bound_guarded)),
/// at `res.k()` with ties to even: it lies within half a unit of `2^-res.k()`
/// plus the carry `δ` of the limbs below the window. That is the correct
/// rounding of the whole product except within `|δ|` of a midpoint, and exactly
/// it where the window holds the whole product.
pub trait GLWETensoring<BE: Backend, Rg: Ring = Standard> {
    /// Scratch required for a tensor product with a reusable prepared right operand.
    /// `a_size` and `b_size` are the operands' effective limb counts.
    fn glwe_tensor_apply_prepared_right_tmp_bytes<R, A>(&self, res: &R, a: &A, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Tensor product with a right operand prepared by [`crate::glwe_right_operand_prepare`].
    /// Preserves both inputs and returns a canonical tensor at `res.k()`.
    /// `b_size` is the effective limb count used to prepare `b`.
    fn glwe_tensor_apply_prepared_right<R, A, BP>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        b: &BP,
        b_size: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        BP: CnvPVecRToBackendRef<BE, Rg>;

    fn glwe_tensor_apply_tmp_bytes<R, A, B>(&self, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos;

    fn glwe_tensor_square_apply_tmp_bytes<R, A>(&self, res: &R, a: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    fn glwe_tensor_apply<R, A, B>(&self, cnv_offset: usize, res: &mut R, a: &A, b: &B, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        B: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    fn glwe_tensor_square_apply<R, A>(&self, cnv_offset: usize, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    fn glwe_tensor_relinearize<R, A, H>(&self, res: &mut R, a: &A, tsk: &H, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>;

    fn glwe_tensor_relinearize_tmp_bytes<R, A, B>(&self, res: &R, a: &A, tsk: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GGLWEInfos;

    /// Scratch bytes of [`Self::glwe_mul_relinearize`], [`Self::glwe_square_relinearize`],
    /// [`Self::glwe_mul_prepared_relinearize`] and their `_assign` forms, for a result at the `k` of `res` and any
    /// operands of up to `a_size` and `b_size` limbs and `tensor_k` bits, those narrower than `res`, which may take the
    /// tensor route, included.
    fn glwe_mul_relinearize_tmp_bytes<R, B>(
        &self,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos;

    /// `res = relinearize(a * b)` in one pass, for rank 1, one `base2k` across `res`,
    /// the operands and the tensor key, and `cnv_offset >= base2k`.
    ///
    /// The result is written at width `res_k`: the caller sets the width of `res` afterwards.
    ///
    /// The columns of the product that are not key-switched stay in the transform domain until the
    /// single final normalization, where [`Self::glwe_tensor_apply`] followed by
    /// [`Self::glwe_tensor_relinearize`] transforms and normalizes them first.
    /// The two paths agree up to rounding, not bit for bit.
    ///
    /// The key of `tsk` at the larger operand `k` serves the product, which is resolved at that `k`, or at `res_k`
    /// where that is larger, at most that key's `max_input_k`.
    ///
    /// The key switch runs on `d2 = a1 * b1` `cnv_offset mod base2k` bits under the result. When that offset is
    /// not zero and `d2` spans digits past the gadget of `tsk` or `res_k` is wider than both operands, the one-pass
    /// path is kept only if its modeled variance exceeds the two-step path's by at most `2^-4` of it, with the
    /// secret's second moment and the key error read from the noise metadata of `tsk` and the operands' errors
    /// floored at their rounding.
    /// Otherwise the columns are normalized into a tensor at the product's `k` and relinearized with
    /// [`Self::glwe_tensor_relinearize`]: the result is then that of the two-step path through a tensor at that `k`
    /// bit for bit if and only if `cnv_offset >= min(a.k(), b.k())`, and agrees with it up to rounding otherwise. A
    /// key without noise metadata, or with a secret of unknown law, takes the tensor path there.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_relinearize<R, A, B, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        B: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>;

    /// [`Self::glwe_mul_relinearize`] with `res`, read at its current width, as the left operand.
    fn glwe_mul_relinearize_assign<R, A, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>;

    /// [`Self::glwe_mul_relinearize`] of `a` by itself.
    fn glwe_square_relinearize<R, A, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>;

    /// [`Self::glwe_square_relinearize`] of `res`, read at its current width.
    fn glwe_square_relinearize_assign<R, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>;

    /// [`Self::glwe_mul_relinearize`] with a right operand prepared by [`crate::glwe_right_operand_prepare`]:
    /// `b_size` limbs of a ciphertext of width `b_k`.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_relinearize<R, A, BP, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        b: &BP,
        b_size: usize,
        b_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        BP: poulpy_hal::layouts::CnvPVecRToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>;

    /// [`Self::glwe_mul_prepared_relinearize`] with `res`, read at its current width, as the left operand.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_relinearize_assign<R, AP, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &AP,
        a_size: usize,
        a_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: poulpy_hal::layouts::CnvPVecRToBackendRef<BE, Rg>,
        H: GetTensorKey<BE, Rg>;
}

/// Sums of products of rank-1 GLWE ciphertexts, relinearized once. The operands are read canonical at their
/// `k`, as for [`GLWETensoring`]: one whose canonical flag is clear is normalized into scratch first.
pub trait GLWEMulRelinearizeSum<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes of [`Self::glwe_mul_relinearize_sum`], whatever the number of pairs.
    fn glwe_mul_relinearize_sum_tmp_bytes<R, B>(
        &self,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos;

    /// `res = relinearize(Σ_i a[i] * b[i])`, in one pass, under the conditions of
    /// [`GLWETensoring::glwe_mul_relinearize`] but its offset: rank 1 and one `base2k` across `res`, the operands and
    /// the tensor key. Every pair shares the first one's layouts; the tensor key is looked up at the larger operand
    /// `k` and the product resolved as in [`GLWETensoring::glwe_mul_relinearize`]. At `cnv_offset < base2k` the pairs
    /// are still summed in the transform domain, and the sum takes the tensor path.
    ///
    /// The result is written at width `res_k`, canonical: the caller sets the width of `res` afterwards.
    ///
    /// Each pair's three product columns are added to the first pair's in the transform domain. Only the
    /// key-switched column of the sum is brought back to digits; the other two stay in the transform domain until
    /// the single final normalization, unless the sum takes the tensor path of [`GLWETensoring::glwe_mul_relinearize`],
    /// under the same model. One pair is [`GLWETensoring::glwe_mul_relinearize`], bit for bit.
    /// Relinearizing a sum of [`GLWETensoring::glwe_tensor_apply`] products rounds every term instead: the two agree
    /// up to rounding, not bit for bit.
    ///
    /// Every pair's products accumulate in the transform domain before one inverse transform: pick `base2k` for
    /// `a.len()` times the products of one pair (`Module::max_base2k`), up to `2 * min(a_size, b_size)` per
    /// output limb in the cross column `a0 * b1 + a1 * b0`. The guard limbs the sum keeps below the tensor are
    /// sized for the pairs [`crate::cnv_product_terms`] counts, whatever `a.len()`: a longer sum exceeds their
    /// failure target.
    ///
    /// # Panics
    ///
    /// Before writing `res`, if `a` is empty or `b` is not as long, if a pair does not share the first one's
    /// layouts, if `res` or an operand is not of rank 1 or of `res`'s `base2k`, if `cnv_offset < base2k` for a single
    /// pair, if `tsk` has no key at the larger operand `k` or one of another `base2k`, or if `scratch` holds less than
    /// the call needs.
    #[expect(
        clippy::too_many_arguments,
        reason = "the two operand slices of a sum beside the product's operands"
    )]
    fn glwe_mul_relinearize_sum<R, A, B, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &[&A],
        b: &[&B],
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        B: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetTensorKey<BE, Rg>;
}

/// Products of GLWE ciphertexts over operands prepared once by [`crate::glwe_left_operand_prepare`] and
/// [`crate::glwe_right_operand_prepare`]: the call transforms no operand.
///
/// An operand prepared from a ciphertext of width `k`, under either [`PrepareHint`](poulpy_hal::layouts::PrepareHint),
/// holds it as the unprepared products read it: canonical at `k` (normalized first if its canonical flag is clear),
/// each of its `rank + 1` columns on `ceil(k / base2k)` limbs. Operands prepared so give the unprepared products of
/// the ciphertexts they were prepared from, bit for bit.
pub trait GLWEPreparedTensoring<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes of [`Self::glwe_mul_prepared_relinearize_sum`], whatever the number of pairs and the form of the
    /// right operands, for operands of `a_size` and `b_size` limbs. One pair of prepared operands needs no more than
    /// [`GLWETensoring::glwe_mul_relinearize_tmp_bytes`] and a right operand of `b_size` limbs.
    fn glwe_mul_prepared_relinearize_sum_tmp_bytes<R, B>(
        &self,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos;

    /// The dot product `Σ_i a_i * b_i` of [`GLWEMulRelinearizeSum::glwe_mul_relinearize_sum`], over operands prepared
    /// from rank-1 ciphertexts, read where they are: left operands of width `a_k` on `a_size = ceil(a_k / base2k)`
    /// limbs and right operands of width `b_k` on `b_size = ceil(b_k / base2k)` limbs. They give the bits of the
    /// unprepared sum under its conditions.
    ///
    /// # Panics
    ///
    /// Before writing `res`, if `a` is empty or `b` is not as long, if `a_size` or `b_size` is not the limb count of
    /// its width, if an operand is not of the degree of `res`, of two columns and of its side's limbs, or under the
    /// conditions of [`GLWEMulRelinearizeSum::glwe_mul_relinearize_sum`].
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_relinearize_sum<'a, R, AP, BP, H>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: impl IntoIterator<Item = &'a AP, IntoIter: ExactSizeIterator + Clone>,
        a_size: usize,
        a_k: crate::layouts::TorusPrecision,
        b: impl IntoIterator<Item = &'a BP, IntoIter: ExactSizeIterator + Clone>,
        b_size: usize,
        b_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<BE, Rg> + 'a,
        BP: CnvPVecRToBackendRef<BE, Rg> + 'a,
        H: GetTensorKey<BE, Rg>;

    /// Scratch bytes of [`Self::glwe_tensor_apply_prepared`] for the same sizes and radix.
    fn glwe_tensor_apply_prepared_tmp_bytes<R>(
        &self,
        res: &R,
        a_size: usize,
        b_size: usize,
        base2k: crate::layouts::Base2K,
    ) -> usize
    where
        R: GLWEInfos;

    /// [`GLWETensoring::glwe_tensor_apply`] of a prepared left operand of `a_size` limbs and a prepared right operand
    /// of `b_size` limbs, at radix `base2k`, each with one column per column of a ciphertext of the rank of `res`:
    /// the canonical tensor at `res.k()` that the unprepared product gives.
    ///
    /// # Panics
    ///
    /// Before writing `res`, if an operand is not of the degree of `res`, of `rank + 1` columns and of its
    /// given size, or if `scratch` holds less than the call needs.
    #[allow(clippy::too_many_arguments)]
    fn glwe_tensor_apply_prepared<R, AP, BP>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &AP,
        a_size: usize,
        b: &BP,
        b_size: usize,
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<BE, Rg>,
        BP: CnvPVecRToBackendRef<BE, Rg>;
}

pub trait GLWEAdd<BE: Backend, Rg: Ring = Standard> {
    fn glwe_add_into<R, A, B>(&self, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
        B: GLWEToBackendRef<BE, Rg>;

    fn glwe_add_assign<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;
}

pub trait GLWENegate<BE: Backend, Rg: Ring = Standard> {
    fn glwe_negate<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;

    fn glwe_negate_assign<R>(&self, res: &mut R)
    where
        R: GLWEToBackendMut<BE, Rg>;
}

pub trait GLWESub<BE: Backend, Rg: Ring = Standard> {
    fn glwe_sub<R, A, B>(&self, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>,
        B: GLWEToBackendRef<BE, Rg>;

    fn glwe_sub_assign<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;

    /// Replaces `res` with `a - res`. For a rank-zero `a`, the old mask is negated.
    fn glwe_sub_negate_assign<R, A>(&self, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;
}

pub trait GLWEZero<BE: Backend, Rg: Ring = Standard> {
    fn glwe_zero<R>(&self, res: &mut R)
    where
        R: GLWEToBackendMut<BE, Rg>;
}

pub trait GLWERotate<BE: Backend> {
    fn glwe_rotate_tmp_bytes(&self) -> usize;

    fn glwe_rotate<R, A>(&self, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE>,
        A: GLWEToBackendRef<BE>;

    fn glwe_rotate_assign<R>(&self, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE>;
}

pub trait GGSWRotate<BE: Backend> {
    fn ggsw_rotate_tmp_bytes(&self) -> usize;

    fn ggsw_rotate<R, A>(&self, k: i64, res: &mut R, a: &A)
    where
        R: GGSWToBackendMut<BE> + GGSWAtViewMut<BE> + GGSWInfos,
        A: GGSWToBackendRef<BE> + GGSWAtViewRef<BE> + GGSWInfos;

    fn ggsw_rotate_assign<R>(&self, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGSWToBackendMut<BE> + GGSWInfos;
}

/// Maximum number of terms in [`GLWEMulMonomialSum`]. The derived implementation keeps the rotation views on the stack.
pub const MAX_MONOMIAL_SUM_TERMS: usize = 8;

/// Multiplication of a GLWE ciphertext by a sum of one to [`MAX_MONOMIAL_SUM_TERMS`] monomials on the standard ring.
pub trait GLWEMulMonomialSum<BE: Backend> {
    /// Scratch bytes of [`Self::glwe_mul_monomial_sum`] into `res` for a ciphertext of the layout of `a`, at most
    /// `terms` terms and coefficients encoding at most the limbs of `b`.
    ///
    /// # Panics
    ///
    /// If `terms` is outside `1..=MAX_MONOMIAL_SUM_TERMS`.
    fn glwe_mul_monomial_sum_tmp_bytes<R, A, B>(&self, res: &R, a: &A, b: &B, terms: usize) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: IntPolyInfos + GLWEInfos;

    /// `res = a · Σ_t b[t] X^exponents[t]`, each product at `cnv_offset`, that of [`GLWEMulPlain::glwe_mul_plain`],
    /// summed exactly and normalized once into `res`, canonical at `res.k()`.
    ///
    /// `b[t]` is a plaintext of degree 1, read at its [`encoded_k`](IntPolyInfos::encoded_k), and an exponent is taken
    /// modulo `2n`. `a`, of the degree, rank and radix of `res`, is read at its `k`, normalized once first when its flag
    /// is clear. The bits of [`GLWEMulPlain::glwe_mul_plain_sum`] over the rotations of `a` bound `base2k`.
    ///
    /// # Panics
    ///
    /// Before writing `res`, as [`assert_glwe_mul_monomial_sum`](crate::layouts::assert_glwe_mul_monomial_sum)
    /// refuses, or if `scratch` holds less than the query.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_monomial_sum<R, A, B>(
        &self,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        exponents: &[usize],
        b: &[&B],
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos,
        B: GLWEToBackendRef<BE> + IntPolyInfos + GLWEInfos;
}

/// Multiplies stored polynomial limbs by `X^k - 1` in the negacyclic ring.
///
/// This is raw limb arithmetic: it preserves destination layout metadata and performs
/// neither radix conversion nor normalization, even when source and destination
/// radices differ. Their degrees and ranks must match. Component noise metadata is cleared.
pub trait GLWEMulXpMinusOne<BE: Backend> {
    /// Scratch for the in-place variant on a destination of `res_size` limbs.
    fn glwe_mul_xp_minus_one_assign_tmp_bytes(&self, res_size: usize) -> usize;

    fn glwe_mul_xp_minus_one<R, A>(&self, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<BE>,
        A: GLWEToBackendRef<BE>;

    fn glwe_mul_xp_minus_one_assign<R>(&self, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE>;
}

/// Copies of a GLWE into another layout: its torus value ([`Self::glwe_copy`]) or its rounded integer at a given
/// precision ([`Self::glwe_extract_int`]).
pub trait GLWECopy<BE: Backend, Rg: Ring = Standard> {
    /// Scratch for the given source and destination layouts (zero for the
    /// equal-radix, non-narrowing path).
    fn glwe_copy_tmp_bytes<R: GLWEInfos, A: GLWEInfos>(&self, res: &R, a: &A) -> usize;

    /// Copies a canonical GLWE's torus value into the destination layout.
    ///
    /// The destination keeps its layout metadata and copies the source's component
    /// noise metadata. Narrowing rounds to its logical `k`,
    /// including partial limbs; differing radices are converted. With equal radices
    /// and no precision loss, this is a limb copy with zero-extension. A rank-zero
    /// source may be copied into a higher-rank destination, whose mask is zeroed.
    /// Equal-layout copies also preserve unnormalized digits verbatim; normalizing
    /// such an intermediate remains the caller's responsibility.
    /// Exact copies preserve noise metadata; narrowing the torus precision clears it.
    fn glwe_copy<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;

    fn glwe_extract_int_tmp_bytes(&self) -> usize;

    /// Writes into each column of the integer polynomial `res` the integer `round(a 2^a_k)` modulo
    /// `2^res.encoded_k()`, canonical at the [`encoded_k`](IntPolyInfos::encoded_k) and radix of `res`, `a` the
    /// value of that column of `a` at its `k`, read on its live limbs: `a_k` the `encoded_k` of an integer polynomial
    /// `a` copies its integer across radices and widths. A source of higher rank gives its first `res.rank() + 1`
    /// columns, a ciphertext's body into a plaintext.
    ///
    /// # Panics
    ///
    /// Before any write, for operands of different degrees or of a degree above the module's, or an arena below
    /// [`Self::glwe_extract_int_tmp_bytes`].
    fn glwe_extract_int<R, A>(&self, res: &mut R, a: &A, a_k: TorusPrecision, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg> + IntPolyInfos,
        A: GLWEToBackendRef<BE, Rg>;
}

/// Copies the first `res.dnum()` rows of a GGLWE into a GGLWE of the same gadget
/// and as many or fewer digits.
///
/// Every row is copied as [`GLWECopy`] copies a GLWE, at the destination's radix
/// and precision `k_offset + res.dnum() * k_digit + k_aux`: a destination of
/// fewer digits rounds its rows there, ties to even, and has no noise estimate.
/// A key never covers its own layout but covers such a copy, which the `_assign`
/// key switches and automorphisms switch in place. The metadata of a wrapping
/// key is the caller's: an automorphism key's Galois element is not copied.
pub trait GGLWECopy<BE: Backend, Rg: Ring = Standard> {
    /// Scratch for the given destination and source layouts (zero for the
    /// equal-radix, non-narrowing path).
    fn gglwe_copy_tmp_bytes<R: GGLWEInfos, A: GGLWEInfos>(&self, res: &R, a: &A) -> usize;

    fn gglwe_copy<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGLWEToBackendMut<BE, Rg> + GGLWEInfos,
        A: GGLWEToBackendRef<BE, Rg> + GGLWEInfos;
}

/// Copies the first `res.dnum()` rows of a GGSW into a GGSW of the same gadget
/// and as many or fewer digits, as [`GGLWECopy`] copies a GGLWE.
pub trait GGSWCopy<BE: Backend, Rg: Ring = Standard> {
    /// Scratch for the given destination and source layouts (zero for the
    /// equal-radix, non-narrowing path).
    fn ggsw_copy_tmp_bytes<R: GGSWInfos, A: GGSWInfos>(&self, res: &R, a: &A) -> usize;

    fn ggsw_copy<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos,
        A: GGSWToBackendRef<BE, Rg> + GGSWInfos;
}

pub trait GLWEShift<BE: Backend, Rg: Ring = Standard> {
    /// Scratch bytes for the GLWE shift family, on a destination of
    /// `res_size` limbs.
    fn glwe_shift_tmp_bytes(&self, res_size: usize) -> usize;

    fn glwe_rsh_assign<R>(&self, k: usize, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>;

    fn glwe_lsh_assign<R>(&self, res: &mut R, k: usize, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>;

    fn glwe_lsh<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;

    fn glwe_lsh_add<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;

    fn glwe_lsh_sub<R, A>(&self, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;
}

pub trait GLWENormalize<BE: Backend, Rg: Ring = Standard> {
    fn glwe_normalize_tmp_bytes(&self) -> usize;

    fn glwe_normalize<R, A>(&self, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>,
        A: GLWEToBackendRef<BE, Rg>;

    fn glwe_normalize_assign<R>(&self, res: &mut R, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEToBackendMut<BE, Rg>;
}
