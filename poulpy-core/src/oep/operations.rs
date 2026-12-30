use crate::layouts::IntPolyInfos;
use std::{collections::HashMap, ops::Range};

use poulpy_hal::layouts::{
    Backend, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecLToBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef,
    CnvPVecRToBackendRef, Module, Ring, ScratchArena, Standard, VecZnxBackendRef, VecZnxDftBackendMut,
};

use crate::GLWELeftOperandRef;
use crate::layouts::{
    Degree, GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef, GGSWAtViewMut, GGSWAtViewRef, GGSWInfos, GGSWToBackendMut,
    GGSWToBackendRef, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, TorusPrecision,
};

/// Backend-provided GLWE-by-plaintext multiplication operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEMulPlainImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::glwe_mul_plain`] and [`Self::glwe_mul_plain_assign`]; may report less than the
    /// reference, never less than the body takes.
    fn glwe_mul_plain_tmp_bytes<R, A, B>(module: &Module<Self>, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos;

    /// Reproduces
    /// [`glwe_mul_plain_reference`](crate::reference::operations::GLWEMulPlainReference::glwe_mul_plain_reference)
    /// bit for bit, within [`Self::glwe_mul_plain_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_plain<R, A, B>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        b: &B,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        B: GLWEToBackendRef<Self, Rg> + IntPolyInfos + GLWEInfos;

    /// Reproduces
    /// [`glwe_mul_plain_assign_reference`](crate::reference::operations::GLWEMulPlainReference::glwe_mul_plain_assign_reference)
    /// bit for bit, within [`Self::glwe_mul_plain_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_mul_plain_assign<R, A>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + IntPolyInfos + GLWEInfos;

    /// Scratch bound of [`Self::glwe_mul_plain_sum`]; may report less than the reference, never less than the body
    /// takes.
    fn glwe_mul_plain_sum_tmp_bytes<R, A, B>(module: &Module<Self>, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: IntPolyInfos + GLWEInfos;

    /// Reproduces
    /// [`glwe_mul_plain_sum_reference`](crate::reference::operations::GLWEMulPlainReference::glwe_mul_plain_sum_reference)
    /// bit for bit, for left operands prepared under either hint too, within [`Self::glwe_mul_plain_sum_tmp_bytes`];
    /// free in kernels and scratch use.
    fn glwe_mul_plain_sum<R, A, B>(
        module: &Module<Self>,
        res: &mut R,
        a: &[&A],
        b: &[&B],
        offsets: &[usize],
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWELeftOperandRef<Self, Rg>,
        B: GLWEToBackendRef<Self, Rg> + IntPolyInfos + GLWEInfos;
}

/// Backend-provided sums of products of prepared GLWE ciphertexts by prepared plaintexts read through Galois elements.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEMulPreparedPlainSumImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::glwe_mul_prepared_plain_sum`], whatever the number of terms; may report less than the
    /// reference, never less than the body takes.
    fn glwe_mul_prepared_plain_sum_tmp_bytes<R>(module: &Module<Self>, res: &R, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos;

    /// Reproduces
    /// [`glwe_mul_prepared_plain_sum_reference`](crate::reference::operations::GLWEMulPreparedPlainSumReference::glwe_mul_prepared_plain_sum_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_prepared_plain_sum_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_plain_sum<R, AP, BP>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<Self, Rg>,
        BP: CnvPVecRToBackendRef<Self, Rg>;

    /// Scratch bound of [`Self::glwe_mul_prepared_plain_sum_add`], whatever the number of terms; may report less than
    /// the reference, never less than the body takes.
    fn glwe_mul_prepared_plain_sum_add_tmp_bytes<R>(module: &Module<Self>, res: &R, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos;

    /// Reproduces
    /// [`glwe_mul_prepared_plain_sum_add_reference`](crate::reference::operations::GLWEMulPreparedPlainSumReference::glwe_mul_prepared_plain_sum_add_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_prepared_plain_sum_add_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_plain_sum_add<R, AP, BP>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<Self, Rg>,
        BP: CnvPVecRToBackendRef<Self, Rg>;

    /// Scratch bound of [`Self::glwe_mul_prepared_plain_sum_dft`], whatever the number of terms; may report less than
    /// the reference, never less than the body takes.
    fn glwe_mul_prepared_plain_sum_dft_tmp_bytes(module: &Module<Self>, res_size: usize, a_size: usize, b_size: usize) -> usize;

    /// Reproduces
    /// [`glwe_mul_prepared_plain_sum_dft_reference`](crate::reference::operations::GLWEMulPreparedPlainSumReference::glwe_mul_prepared_plain_sum_dft_reference)
    /// bit for bit through `idft` under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_prepared_plain_sum_dft_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_plain_sum_dft<AP, BP>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        AP: CnvPVecLToBackendRef<Self, Rg>,
        BP: CnvPVecRToBackendRef<Self, Rg>;

    /// Scratch bound of [`Self::glwe_mul_prepared_plain_sum_dft_add`], whatever the number of terms; may report less
    /// than the reference, never less than the body takes.
    fn glwe_mul_prepared_plain_sum_dft_add_tmp_bytes(
        module: &Module<Self>,
        res_size: usize,
        a_size: usize,
        b_size: usize,
    ) -> usize;

    /// Reproduces
    /// [`glwe_mul_prepared_plain_sum_dft_add_reference`](crate::reference::operations::GLWEMulPreparedPlainSumReference::glwe_mul_prepared_plain_sum_dft_add_reference)
    /// bit for bit through `idft` under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_prepared_plain_sum_dft_add_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_plain_sum_dft_add<AP, BP>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &[&AP],
        a_size: usize,
        b: &[&BP],
        b_size: usize,
        galois: &[i64],
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        AP: CnvPVecLToBackendRef<Self, Rg>,
        BP: CnvPVecRToBackendRef<Self, Rg>;
}

/// Backend-provided GLWE tensoring and relinearization operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
/// The square hooks ([`Self::glwe_square_operand_prepare`], [`Self::glwe_square_columns`]) are bit for bit
/// taken together: an override of `glwe_square_operand_prepare` that leaves `right` unwritten also
/// overrides `glwe_square_columns`.
pub unsafe trait GLWETensoringImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::glwe_tensor_apply_prepared_right`]; may report less than the reference, never less
    /// than the body takes.
    fn glwe_tensor_apply_prepared_right_tmp_bytes<R, A>(
        module: &Module<Self>,
        res: &R,
        a: &A,
        a_size: usize,
        b_size: usize,
    ) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`glwe_tensor_apply_prepared_right_reference`](crate::reference::operations::GLWETensoringReference::glwe_tensor_apply_prepared_right_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_tensor_apply_prepared_right_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_tensor_apply_prepared_right<R, A, BP>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        b: &BP,
        b_size: usize,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        BP: CnvPVecRToBackendRef<Self, Rg>;

    /// Scratch bound of [`Self::glwe_tensor_apply`]; may report less than the reference, never less than the body
    /// takes.
    fn glwe_tensor_apply_tmp_bytes<R, A, B>(module: &Module<Self>, res: &R, a: &A, b: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos;

    /// Scratch bound of [`Self::glwe_tensor_square_apply`]; may report less than the reference, never less than the
    /// body takes.
    fn glwe_tensor_square_apply_tmp_bytes<R, A>(module: &Module<Self>, res: &R, a: &A) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos;

    /// Reproduces
    /// [`glwe_tensor_apply_reference`](crate::reference::operations::GLWETensoringReference::glwe_tensor_apply_reference)
    /// bit for bit, within [`Self::glwe_tensor_apply_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_tensor_apply<R, A, B>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        b: &B,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        B: GLWEToBackendRef<Self, Rg> + GLWEInfos;

    /// Reproduces
    /// [`glwe_tensor_square_apply_reference`](crate::reference::operations::GLWETensoringReference::glwe_tensor_square_apply_reference)
    /// bit for bit, within [`Self::glwe_tensor_square_apply_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_tensor_square_apply<R, A>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos;

    /// Reproduces
    /// [`glwe_tensor_relinearize_reference`](crate::reference::operations::GLWETensoringReference::glwe_tensor_relinearize_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_tensor_relinearize_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_tensor_relinearize<R, A, H>(module: &Module<Self>, res: &mut R, a: &A, tsk: &H, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        H: GetTensorKey<Self, Rg>;

    /// Scratch bound of [`Self::glwe_tensor_relinearize`]; may report less than the reference, never less than the
    /// body takes.
    fn glwe_tensor_relinearize_tmp_bytes<R, A, B>(module: &Module<Self>, res: &R, a: &A, tsk: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GGLWEInfos;

    /// Scratch bound of [`Self::glwe_mul_relinearize`], [`Self::glwe_mul_relinearize_assign`],
    /// [`Self::glwe_square_relinearize`], [`Self::glwe_square_relinearize_assign`],
    /// [`Self::glwe_mul_prepared_relinearize`] and [`Self::glwe_mul_prepared_relinearize_assign`]; may report less
    /// than the reference, never less than the body takes.
    fn glwe_mul_relinearize_tmp_bytes<R, B>(
        module: &Module<Self>,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos;

    /// Reproduces
    /// [`glwe_mul_relinearize_reference`](crate::reference::operations::GLWETensoringReference::glwe_mul_relinearize_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_relinearize_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_relinearize<R, A, B, H>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        b: &B,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        B: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        H: GetTensorKey<Self, Rg>;

    /// Reproduces
    /// [`glwe_mul_relinearize_assign_reference`](crate::reference::operations::GLWETensoringReference::glwe_mul_relinearize_assign_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_relinearize_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_mul_relinearize_assign<R, A, H>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        H: GetTensorKey<Self, Rg>;

    /// Reproduces
    /// [`glwe_square_relinearize_reference`](crate::reference::operations::GLWETensoringReference::glwe_square_relinearize_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_relinearize_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_square_relinearize<R, A, H>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        H: GetTensorKey<Self, Rg>;

    /// Reproduces
    /// [`glwe_square_relinearize_assign_reference`](crate::reference::operations::GLWETensoringReference::glwe_square_relinearize_assign_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_relinearize_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_square_relinearize_assign<R, H>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        H: GetTensorKey<Self, Rg>;

    /// Reproduces
    /// [`glwe_mul_prepared_relinearize_reference`](crate::reference::operations::GLWETensoringReference::glwe_mul_prepared_relinearize_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_relinearize_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_relinearize<R, A, BP, H>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &A,
        b: &BP,
        b_size: usize,
        b_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        BP: CnvPVecRToBackendRef<Self, Rg>,
        H: GetTensorKey<Self, Rg>;

    /// Reproduces
    /// [`glwe_mul_prepared_relinearize_assign_reference`](crate::reference::operations::GLWETensoringReference::glwe_mul_prepared_relinearize_assign_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_relinearize_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_relinearize_assign<R, AP, H>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &AP,
        a_size: usize,
        a_k: crate::layouts::TorusPrecision,
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        AP: CnvPVecRToBackendRef<Self, Rg>,
        H: GetTensorKey<Self, Rg>;

    /// Reproduces
    /// [`glwe_mul_columns_reference`](crate::reference::operations::GLWETensoringReference::glwe_mul_columns_reference)
    /// bit for bit; free in kernels.
    ///
    /// The caller hands it the prepared rank-one operands, the two column buffers and the scratch left once those are
    /// allocated, within [`Self::glwe_mul_relinearize_tmp_bytes`]; a kernel needing more than the reference
    /// convolutions adds it there. It records no metadata.
    fn glwe_mul_columns(
        module: &Module<Self>,
        cnv_offset_hi: usize,
        diag: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        cross: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        a: &CnvPVecLBackendRef<'_, Self, Rg>,
        b: &CnvPVecRBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// The columns of a sum of prepared products at once: `diag` and `cross` receive what
    /// [`Self::glwe_mul_columns`] gives for `first` with those of every pair of `rest` added in the transform domain,
    /// bit for bit. The pairs of `rest` have the degree and sizes of `first`. Returns `false`, writing nothing and
    /// reading nothing from `rest`, when the backend has no such form, and the caller then forms the pairs one by one;
    /// the default has none. Returning `true`, it has read `rest` to its end. Within the scratch of
    /// [`Self::glwe_mul_relinearize_sum`].
    #[allow(clippy::type_complexity)]
    fn glwe_mul_columns_sum<'p>(
        module: &Module<Self>,
        cnv_offset_hi: usize,
        diag: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        cross: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        first: (CnvPVecLBackendRef<'p, Self, Rg>, CnvPVecRBackendRef<'p, Self, Rg>),
        rest: &mut dyn Iterator<Item = (CnvPVecLBackendRef<'p, Self, Rg>, CnvPVecRBackendRef<'p, Self, Rg>)>,
        scratch: &mut ScratchArena<'_, Self>,
    ) -> bool {
        let _ = (module, cnv_offset_hi, diag, cross, first, rest, scratch);
        false
    }

    /// Scratch bound of [`Self::glwe_mul_relinearize_sum`], whatever the number of pairs; may report less than the
    /// reference, never less than the body takes.
    fn glwe_mul_relinearize_sum_tmp_bytes<R, B>(
        module: &Module<Self>,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos;

    /// Reproduces
    /// [`glwe_mul_relinearize_sum_reference`](crate::reference::operations::GLWETensoringReference::glwe_mul_relinearize_sum_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_relinearize_sum_tmp_bytes`]; free in kernels and scratch use.
    #[expect(
        clippy::too_many_arguments,
        reason = "the two operand slices of a sum beside the product's operands"
    )]
    fn glwe_mul_relinearize_sum<R, A, B, H>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        res_k: crate::layouts::TorusPrecision,
        a: &[&A],
        b: &[&B],
        tsk: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        B: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        H: GetTensorKey<Self, Rg>;

    /// Scratch bound of [`Self::glwe_mul_prepared_relinearize_sum`], whatever the number of pairs; one pair needs no
    /// more than [`Self::glwe_mul_relinearize_tmp_bytes`]; may report less than the reference, never less than the
    /// body takes.
    fn glwe_mul_prepared_relinearize_sum_tmp_bytes<R, B>(
        module: &Module<Self>,
        res: &R,
        a_size: usize,
        b_size: usize,
        tensor_k: crate::layouts::TorusPrecision,
        tsk: &B,
    ) -> usize
    where
        R: GLWEInfos,
        B: GGLWEInfos;

    /// Reproduces
    /// [`glwe_mul_prepared_relinearize_sum_reference`](crate::reference::operations::GLWETensoringReference::glwe_mul_prepared_relinearize_sum_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_mul_prepared_relinearize_sum_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_prepared_relinearize_sum<'a, R, AP, BP, H>(
        module: &Module<Self>,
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
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<Self, Rg> + 'a,
        BP: CnvPVecRToBackendRef<Self, Rg> + 'a,
        H: GetTensorKey<Self, Rg>;

    /// Scratch bound of [`Self::glwe_tensor_apply_prepared_sum_dft`] for the tensor of the layout `res`; may report less
    /// than the reference, never less than the body takes.
    fn glwe_tensor_apply_prepared_sum_dft_tmp_bytes<R>(module: &Module<Self>, res: &R, a_size: usize, b_size: usize) -> usize
    where
        R: GLWEInfos;

    /// Internal hook of the linear transformations of ciphertext diagonals, their baby-step kernel as
    /// [`GLWELinearTransformationImpl::glwe_accumulate_giant_steps`](crate::oep::GLWELinearTransformationImpl::glwe_accumulate_giant_steps)
    /// is that of plaintext diagonals: reproduces
    /// [`glwe_tensor_apply_prepared_sum_dft_reference`](crate::reference::operations::GLWETensoringReference::glwe_tensor_apply_prepared_sum_dft_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_tensor_apply_prepared_sum_dft_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_tensor_apply_prepared_sum_dft<'a, AP>(
        module: &Module<Self>,
        cnv_offset_hi: usize,
        diag: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        cross: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        pairs: impl IntoIterator<Item = (&'a AP, crate::layouts::DiagonalOperand<'a, Self, Rg>)>,
        b_size: usize,
        b_k: crate::layouts::TorusPrecision,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        Self: 'a,
        AP: CnvPVecLToBackendRef<Self, Rg> + 'a;

    /// Scratch bound of [`Self::glwe_tensor_apply_prepared`]; may report less than the reference, never less than the
    /// body takes.
    fn glwe_tensor_apply_prepared_tmp_bytes<R>(
        module: &Module<Self>,
        res: &R,
        a_size: usize,
        b_size: usize,
        base2k: crate::layouts::Base2K,
    ) -> usize
    where
        R: GLWEInfos;

    /// Reproduces
    /// [`glwe_tensor_apply_prepared_reference`](crate::reference::operations::GLWETensoringReference::glwe_tensor_apply_prepared_reference)
    /// bit for bit under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint), within
    /// [`Self::glwe_tensor_apply_prepared_tmp_bytes`]; free in kernels and scratch use.
    #[allow(clippy::too_many_arguments)]
    fn glwe_tensor_apply_prepared<R, AP, BP>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &AP,
        a_size: usize,
        b: &BP,
        b_size: usize,
        base2k: crate::layouts::Base2K,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        AP: CnvPVecLToBackendRef<Self, Rg>,
        BP: CnvPVecRToBackendRef<Self, Rg>;

    /// Prepares the operand of a one-pass square for [`Self::glwe_square_columns`].
    ///
    /// The reference, [`GLWETensoringReference::glwe_square_operand_prepare_reference`](crate::reference::operations::GLWETensoringReference::glwe_square_operand_prepare_reference),
    /// prepares both forms with `cnv_pvec_self_prepare`. A backend whose [`Self::glwe_square_columns`]
    /// reads the left form alone may leave `right` unwritten, and only that one: the default
    /// `glwe_square_columns` reads both forms.
    /// Scratch is `cnv_pvec_self_prepare_tmp_bytes`, which the one-pass relinearization queries reserve.
    fn glwe_square_operand_prepare(
        module: &Module<Self>,
        left: &mut CnvPVecLBackendMut<'_, Self, Rg>,
        right: &mut CnvPVecRBackendMut<'_, Self, Rg>,
        a: &VecZnxBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    );

    /// [`Self::glwe_mul_columns`] of a square, on the two forms [`Self::glwe_square_operand_prepare`]
    /// prepared from one operand. Default body: `glwe_square_columns_derived`, [`Self::glwe_mul_columns`].
    /// Overrides must reproduce it bit for bit within the scratch of [`Self::glwe_mul_columns`].
    fn glwe_square_columns(
        module: &Module<Self>,
        cnv_offset_hi: usize,
        diag: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        cross: &mut VecZnxDftBackendMut<'_, Self, Rg>,
        left: &CnvPVecLBackendRef<'_, Self, Rg>,
        right: &CnvPVecRBackendRef<'_, Self, Rg>,
        scratch: &mut ScratchArena<'_, Self>,
    ) {
        crate::oep::derived::operations::glwe_square_columns_derived::<Self, Rg>(
            module,
            cnv_offset_hi,
            diag,
            cross,
            left,
            right,
            scratch,
        )
    }
}

/// Backend-provided GLWE addition operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEAddImpl<Rg: Ring = Standard>: Backend {
    /// Reproduces
    /// [`glwe_add_into_reference`](crate::reference::operations::GLWEAddReference::glwe_add_into_reference) bit for
    /// bit; free in kernels.
    fn glwe_add_into<R, A, B>(module: &Module<Self>, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
        B: GLWEToBackendRef<Self, Rg>;

    /// Reproduces
    /// [`glwe_add_assign_reference`](crate::reference::operations::GLWEAddReference::glwe_add_assign_reference) bit
    /// for bit; free in kernels.
    fn glwe_add_assign<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>;
}

/// Backend-provided GLWE negation operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWENegateImpl<Rg: Ring = Standard>: Backend {
    /// Reproduces [`glwe_negate_reference`](crate::reference::operations::GLWENegateReference::glwe_negate_reference)
    /// bit for bit; free in kernels.
    fn glwe_negate<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>;

    /// Reproduces
    /// [`glwe_negate_assign_reference`](crate::reference::operations::GLWENegateReference::glwe_negate_assign_reference)
    /// bit for bit; free in kernels.
    fn glwe_negate_assign<R>(module: &Module<Self>, res: &mut R)
    where
        R: GLWEToBackendMut<Self, Rg>;
}

/// Backend-provided GLWE subtraction operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWESubImpl<Rg: Ring = Standard>: GLWEAddImpl<Rg> + GLWENegateImpl<Rg> {
    /// Reproduces [`glwe_sub_reference`](crate::reference::operations::GLWESubReference::glwe_sub_reference) bit for
    /// bit; free in kernels.
    fn glwe_sub<R, A, B>(module: &Module<Self>, res: &mut R, a: &A, b: &B)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
        B: GLWEToBackendRef<Self, Rg>;

    /// Reproduces
    /// [`glwe_sub_assign_reference`](crate::reference::operations::GLWESubReference::glwe_sub_assign_reference) bit
    /// for bit; free in kernels.
    fn glwe_sub_assign<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>;

    /// Default body: `glwe_sub_negate_assign_derived`,
    /// [`GLWENegateImpl::glwe_negate_assign`](crate::oep::GLWENegateImpl::glwe_negate_assign) of `res`, then
    /// [`GLWEAddImpl::glwe_add_assign`](crate::oep::GLWEAddImpl::glwe_add_assign) of `a`.
    fn glwe_sub_negate_assign<R, A>(module: &Module<Self>, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>,
    {
        crate::oep::derived::operations::glwe_sub_negate_assign_derived::<Self, _, _, Rg>(module, res, a)
    }
}

/// Backend-provided GLWE zeroing operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEZeroImpl<Rg: Ring = Standard>: Backend {
    /// Reproduces [`glwe_zero_reference`](crate::reference::operations::GLWEZeroReference::glwe_zero_reference) bit
    /// for bit; free in kernels.
    fn glwe_zero<R>(module: &Module<Self>, res: &mut R)
    where
        R: GLWEToBackendMut<Self, Rg>;
}

/// Backend-provided GLWE copy operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWECopyImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::glwe_copy`]; may report less than the reference, never less than the body takes.
    fn glwe_copy_tmp_bytes<R: GLWEInfos, A: GLWEInfos>(module: &Module<Self>, res: &R, a: &A) -> usize;

    /// Reproduces [`glwe_copy_reference`](crate::reference::operations::GLWECopyReference::glwe_copy_reference) bit
    /// for bit, within [`Self::glwe_copy_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_copy<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>;

    /// Scratch bound of [`Self::glwe_extract_int`]; may report less than the reference, never less than the body takes.
    fn glwe_extract_int_tmp_bytes(module: &Module<Self>) -> usize;

    /// Reproduces
    /// [`glwe_extract_int_reference`](crate::reference::operations::GLWECopyReference::glwe_extract_int_reference) bit
    /// for bit, within [`Self::glwe_extract_int_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_extract_int<R, A>(
        module: &Module<Self>,
        res: &mut R,
        a: &A,
        a_k: TorusPrecision,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + IntPolyInfos,
        A: GLWEToBackendRef<Self, Rg>;
}

/// Backend-provided GGLWE copy operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GGLWECopyImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::gglwe_copy`]; may report less than the reference, never less than the body takes.
    fn gglwe_copy_tmp_bytes<R: GGLWEInfos, A: GGLWEInfos>(module: &Module<Self>, res: &R, a: &A) -> usize;

    /// Reproduces [`gglwe_copy_reference`](crate::reference::operations::GGLWECopyReference::gglwe_copy_reference)
    /// bit for bit, within [`Self::gglwe_copy_tmp_bytes`]; free in kernels and scratch use.
    fn gglwe_copy<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GGLWEToBackendMut<Self, Rg> + GGLWEInfos,
        A: GGLWEToBackendRef<Self, Rg> + GGLWEInfos;
}

/// Backend-provided GGSW copy operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GGSWCopyImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::ggsw_copy`]; may report less than the reference, never less than the body takes.
    fn ggsw_copy_tmp_bytes<R: GGSWInfos, A: GGSWInfos>(module: &Module<Self>, res: &R, a: &A) -> usize;

    /// Reproduces [`ggsw_copy_reference`](crate::reference::operations::GGSWCopyReference::ggsw_copy_reference) bit
    /// for bit, within [`Self::ggsw_copy_tmp_bytes`]; free in kernels and scratch use.
    fn ggsw_copy<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GGSWToBackendMut<Self, Rg> + GGSWInfos,
        A: GGSWToBackendRef<Self, Rg> + GGSWInfos;
}

/// Backend-provided GLWE rotation operations, on the standard ring only.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWERotateImpl: Backend {
    /// Scratch bound of [`Self::glwe_rotate_assign`]; may report less than the reference, never less than the body
    /// takes.
    fn glwe_rotate_tmp_bytes(module: &Module<Self>) -> usize;

    /// Reproduces [`glwe_rotate_reference`](crate::reference::operations::GLWERotateReference::glwe_rotate_reference)
    /// bit for bit; free in kernels.
    fn glwe_rotate<R, A>(module: &Module<Self>, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self>,
        A: GLWEToBackendRef<Self>;

    /// Reproduces
    /// [`glwe_rotate_assign_reference`](crate::reference::operations::GLWERotateReference::glwe_rotate_assign_reference)
    /// bit for bit, within [`Self::glwe_rotate_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_rotate_assign<R>(module: &Module<Self>, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self>;
}

/// Multiplication by a sum of monomials on the standard ring.
///
/// # Safety
/// Overrides must match the derived result bit for bit, run [`crate::layouts::assert_glwe_mul_monomial_sum`]
/// before writing, and stay within their scratch query. The query accepts the same term counts as the operation.
/// The memory, layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEMulMonomialSumImpl: GLWERotateImpl + GLWEMulPlainImpl + GLWENormalizeImpl {
    /// Default body: `glwe_mul_monomial_sum_tmp_bytes_derived`, the normalized ciphertext and one rotation per term
    /// beside the larger of [`GLWENormalizeImpl::glwe_normalize_tmp_bytes`](crate::oep::GLWENormalizeImpl::glwe_normalize_tmp_bytes)
    /// and [`GLWEMulPlainImpl::glwe_mul_plain_sum_tmp_bytes`].
    fn glwe_mul_monomial_sum_tmp_bytes<R, A, B>(module: &Module<Self>, res: &R, a: &A, b: &B, terms: usize) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: IntPolyInfos + GLWEInfos,
    {
        crate::oep::derived::operations::glwe_mul_monomial_sum_tmp_bytes_derived::<Self, _, _, _>(module, res, a, b, terms)
    }

    /// Default body: `glwe_mul_monomial_sum_derived`, [`GLWERotateImpl::glwe_rotate`] by each non-zero exponent, then
    /// [`GLWEMulPlainImpl::glwe_mul_plain_sum`] of the rotations by the coefficients.
    #[allow(clippy::too_many_arguments)]
    fn glwe_mul_monomial_sum<R, A, B>(
        module: &Module<Self>,
        cnv_offset: usize,
        res: &mut R,
        a: &A,
        exponents: &[usize],
        b: &[&B],
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self> + GLWEInfos,
        A: GLWEToBackendRef<Self> + GLWEInfos,
        B: GLWEToBackendRef<Self> + IntPolyInfos + GLWEInfos,
    {
        crate::oep::derived::operations::glwe_mul_monomial_sum_derived::<Self, _, _, _>(
            module, cnv_offset, res, a, exponents, b, scratch,
        )
    }
}

/// Backend-provided GGSW rotation operations, on the standard ring only.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GGSWRotateImpl: GLWERotateImpl {
    /// Default body: `ggsw_rotate_tmp_bytes_derived`,
    /// [`GLWERotateImpl::glwe_rotate_tmp_bytes`](crate::oep::GLWERotateImpl::glwe_rotate_tmp_bytes).
    fn ggsw_rotate_tmp_bytes(module: &Module<Self>) -> usize {
        crate::oep::derived::operations::ggsw_rotate_tmp_bytes_derived::<Self>(module)
    }

    /// Default body: `ggsw_rotate_derived`, [`GLWERotateImpl::glwe_rotate`](crate::oep::GLWERotateImpl::glwe_rotate)
    /// on each entry.
    fn ggsw_rotate<R, A>(module: &Module<Self>, k: i64, res: &mut R, a: &A)
    where
        R: GGSWToBackendMut<Self> + GGSWAtViewMut<Self> + GGSWInfos,
        A: GGSWToBackendRef<Self> + GGSWAtViewRef<Self> + GGSWInfos,
    {
        crate::oep::derived::operations::ggsw_rotate_derived::<Self, _, _>(module, k, res, a)
    }

    /// Default body: `ggsw_rotate_assign_derived`,
    /// [`GLWERotateImpl::glwe_rotate_assign`](crate::oep::GLWERotateImpl::glwe_rotate_assign) on each entry of `res`,
    /// within [`Self::ggsw_rotate_tmp_bytes`].
    fn ggsw_rotate_assign<R>(module: &Module<Self>, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GGSWToBackendMut<Self> + GGSWInfos,
    {
        crate::oep::derived::operations::ggsw_rotate_assign_derived::<Self, _>(module, k, res, scratch)
    }
}

/// Backend-provided multiplication by `X^p - 1` operations, on the standard ring only.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEMulXpMinusOneImpl: Backend {
    /// Scratch bound of [`Self::glwe_mul_xp_minus_one_assign`]; may report less than the reference, never less than
    /// the body takes.
    fn glwe_mul_xp_minus_one_assign_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize;

    /// Reproduces
    /// [`glwe_mul_xp_minus_one_reference`](crate::reference::operations::GLWEMulXpMinusOneReference::glwe_mul_xp_minus_one_reference)
    /// bit for bit; free in kernels.
    fn glwe_mul_xp_minus_one<R, A>(module: &Module<Self>, k: i64, res: &mut R, a: &A)
    where
        R: GLWEToBackendMut<Self>,
        A: GLWEToBackendRef<Self>;

    /// Reproduces
    /// [`glwe_mul_xp_minus_one_assign_reference`](crate::reference::operations::GLWEMulXpMinusOneReference::glwe_mul_xp_minus_one_assign_reference)
    /// bit for bit, within [`Self::glwe_mul_xp_minus_one_assign_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_mul_xp_minus_one_assign<R>(module: &Module<Self>, k: i64, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self>;
}

/// Backend-provided GLWE shift operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEShiftImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::glwe_rsh_assign`], [`Self::glwe_lsh_assign`], [`Self::glwe_lsh`], [`Self::glwe_lsh_add`] and
    /// [`Self::glwe_lsh_sub`]; may report less than the reference, never less than the body takes.
    fn glwe_shift_tmp_bytes(module: &Module<Self>, res_size: usize) -> usize;

    /// Reproduces [`glwe_rsh_assign_reference`](crate::reference::operations::GLWEShiftReference::glwe_rsh_assign_reference) bit
    /// for bit, within [`Self::glwe_shift_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_rsh_assign<R>(module: &Module<Self>, k: usize, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>;

    /// Reproduces
    /// [`glwe_lsh_assign_reference`](crate::reference::operations::GLWEShiftReference::glwe_lsh_assign_reference) bit
    /// for bit, within [`Self::glwe_shift_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_lsh_assign<R>(module: &Module<Self>, res: &mut R, k: usize, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>;

    /// Reproduces [`glwe_lsh_reference`](crate::reference::operations::GLWEShiftReference::glwe_lsh_reference) bit
    /// for bit, within [`Self::glwe_shift_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_lsh<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>;

    /// Reproduces
    /// [`glwe_lsh_add_reference`](crate::reference::operations::GLWEShiftReference::glwe_lsh_add_reference) bit for
    /// bit, within [`Self::glwe_shift_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_lsh_add<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>;

    /// Reproduces
    /// [`glwe_lsh_sub_reference`](crate::reference::operations::GLWEShiftReference::glwe_lsh_sub_reference) bit for
    /// bit, within [`Self::glwe_shift_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_lsh_sub<R, A>(module: &Module<Self>, res: &mut R, a: &A, k: usize, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>;
}

/// Backend-provided GLWE normalization operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWENormalizeImpl<Rg: Ring = Standard>: Backend {
    /// Scratch bound of [`Self::glwe_normalize`] and [`Self::glwe_normalize_assign`]; may report less than the
    /// reference, never less than the body takes.
    fn glwe_normalize_tmp_bytes(module: &Module<Self>) -> usize;

    /// Reproduces
    /// [`glwe_normalize_reference`](crate::reference::operations::GLWENormalizeReference::glwe_normalize_reference)
    /// bit for bit, within [`Self::glwe_normalize_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_normalize<R, A>(module: &Module<Self>, res: &mut R, a: &A, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>,
        A: GLWEToBackendRef<Self, Rg>;

    /// Reproduces
    /// [`glwe_normalize_assign_reference`](crate::reference::operations::GLWENormalizeReference::glwe_normalize_assign_reference)
    /// bit for bit, within [`Self::glwe_normalize_tmp_bytes`]; free in kernels and scratch use.
    fn glwe_normalize_assign<R>(module: &Module<Self>, res: &mut R, scratch: &mut ScratchArena<'_, Self>)
    where
        R: GLWEToBackendMut<Self, Rg>;
}

/// Backend-provided GLWE trace operations.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWETraceImpl<Rg: Ring = Standard>:
    crate::oep::AutomorphismImpl<Rg> + GLWEShiftImpl<Rg> + GLWECopyImpl<Rg> + GLWENormalizeImpl<Rg>
{
    /// Default body: `glwe_trace_galois_elements_derived`, the Galois elements of the visited levels of a degree-`n`
    /// operand, in visiting order.
    fn glwe_trace_galois_elements(module: &Module<Self>, n: Degree, levels: Range<usize>, reverse: bool) -> Vec<i64> {
        crate::oep::derived::operations::glwe_trace_galois_elements_derived::<_, Rg>(module, n, levels, reverse)
    }

    /// Default body: `glwe_trace_tmp_bytes_derived`, a temporary at the key's radix plus the larger of the copies
    /// into and out of it ([`GLWECopyImpl::glwe_copy_tmp_bytes`](crate::oep::GLWECopyImpl::glwe_copy_tmp_bytes)) and
    /// [`Self::glwe_trace_assign_tmp_bytes`] on the temporary.
    fn glwe_trace_tmp_bytes<R, A, K>(module: &Module<Self>, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        crate::oep::derived::operations::glwe_trace_tmp_bytes_derived::<Self, _, _, _, _, Rg>(
            module, res_infos, a_infos, key_infos,
        )
    }

    /// Default body: `glwe_trace_assign_tmp_bytes_derived`, the larger of
    /// [`GLWEShiftImpl::glwe_shift_tmp_bytes`](crate::oep::GLWEShiftImpl::glwe_shift_tmp_bytes) and
    /// [`AutomorphismImpl::glwe_automorphism_tmp_bytes`](crate::oep::AutomorphismImpl::glwe_automorphism_tmp_bytes)
    /// and, on a radix mismatch, a converted copy with
    /// [`GLWENormalizeImpl::glwe_normalize_tmp_bytes`](crate::oep::GLWENormalizeImpl::glwe_normalize_tmp_bytes).
    fn glwe_trace_assign_tmp_bytes<A, K>(module: &Module<Self>, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        crate::oep::derived::operations::glwe_trace_assign_tmp_bytes_derived::<Self, _, _, _, Rg>(module, a_infos, key_infos)
    }

    /// Default body: `glwe_trace_derived`, [`GLWECopyImpl::glwe_copy`](crate::oep::GLWECopyImpl::glwe_copy) of `a`
    /// into a temporary at the key's radix, [`Self::glwe_trace_assign`] on it, then
    /// [`GLWECopyImpl::glwe_copy`](crate::oep::GLWECopyImpl::glwe_copy) into `res`; an empty window is
    /// [`GLWECopyImpl::glwe_copy`](crate::oep::GLWECopyImpl::glwe_copy) alone, within [`Self::glwe_trace_tmp_bytes`],
    /// under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint) of its prepared operands.
    #[expect(
        clippy::too_many_arguments,
        reason = "the trace's operands, levels, direction and normalization, keys and scratch"
    )]
    fn glwe_trace<R, A, H>(
        module: &Module<Self>,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        A: GLWEToBackendRef<Self, Rg> + GLWEInfos,
        H: GetAutomorphismKey<Self, Rg>,
    {
        crate::oep::derived::operations::glwe_trace_derived::<Self, _, _, _, _, Rg>(
            module, res, levels, reverse, normalize, a, keys, scratch,
        )
    }

    /// Default body: `glwe_trace_assign_derived`, each visited level adds the Galois conjugate of the running sum
    /// through
    /// [`AutomorphismImpl::glwe_automorphism_add_assign`](crate::oep::AutomorphismImpl::glwe_automorphism_add_assign),
    /// after [`GLWEShiftImpl::glwe_rsh_assign`](crate::oep::GLWEShiftImpl::glwe_rsh_assign) by one bit when normalizing; only when
    /// `res`'s radix differs from the keys' does the work run on a copy at the keys' radix, converted by
    /// [`GLWENormalizeImpl::glwe_normalize`](crate::oep::GLWENormalizeImpl::glwe_normalize), within
    /// [`Self::glwe_trace_assign_tmp_bytes`], under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint) of its
    /// prepared operands.
    fn glwe_trace_assign<R, H>(
        module: &Module<Self>,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg> + GLWEInfos,
        H: GetAutomorphismKey<Self, Rg>,
    {
        crate::oep::derived::operations::glwe_trace_assign_derived::<Self, _, _, _, Rg>(
            module, res, levels, reverse, normalize, keys, scratch,
        )
    }
}

/// Backend-provided GLWE packing operations, on the standard ring only.
///
/// # Safety
/// Implementations reproduce the bodies their methods document bit for bit, report for each
/// `_tmp_bytes` query a bound that covers the body, and refuse as the reference does. The memory,
/// layout, synchrony and aliasing rules of `poulpy-hal/docs/backend_safety_contract.md` apply.
pub unsafe trait GLWEPackImpl:
    GLWETraceImpl + crate::oep::AutomorphismImpl + GLWERotateImpl + GLWESubImpl + GLWEAddImpl + GLWEShiftImpl + GLWENormalizeImpl
{
    /// Visits the packing rotations in merge order without collecting them.
    fn glwe_pack_galois_elements_iter(module: &Module<Self>, n: Degree) -> impl Iterator<Item = i64> {
        crate::oep::derived::operations::glwe_pack_galois_elements_iter_derived(module.n(), n)
    }

    /// Default body: `glwe_pack_galois_elements_derived`,
    /// [`GLWETraceImpl::glwe_trace_galois_elements`](crate::oep::GLWETraceImpl::glwe_trace_galois_elements) over
    /// every level of degree `n`.
    fn glwe_pack_galois_elements(module: &Module<Self>, n: Degree) -> Vec<i64> {
        crate::oep::derived::operations::glwe_pack_galois_elements_derived::<Self, _>(module, n)
    }

    /// Default body: `glwe_pack_tmp_bytes_derived`, an input-sized temporary plus the larger of
    /// [`GLWERotateImpl::glwe_rotate_tmp_bytes`](crate::oep::GLWERotateImpl::glwe_rotate_tmp_bytes),
    /// [`GLWEShiftImpl::glwe_shift_tmp_bytes`](crate::oep::GLWEShiftImpl::glwe_shift_tmp_bytes),
    /// [`GLWENormalizeImpl::glwe_normalize_tmp_bytes`](crate::oep::GLWENormalizeImpl::glwe_normalize_tmp_bytes) and
    /// [`AutomorphismImpl::glwe_automorphism_tmp_bytes`](crate::oep::AutomorphismImpl::glwe_automorphism_tmp_bytes),
    /// or [`GLWETraceImpl::glwe_trace_tmp_bytes`](crate::oep::GLWETraceImpl::glwe_trace_tmp_bytes), which carries the
    /// trace's radix-conversion term, if larger.
    fn glwe_pack_tmp_bytes<R, A, K>(module: &Module<Self>, res: &R, a: &A, key: &K) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        crate::oep::derived::operations::glwe_pack_tmp_bytes_derived::<Self, _, _, _, _>(module, res, a, key)
    }

    /// Default body: `glwe_pack_derived`, a binary merge tree whose steps use
    /// [`GLWERotateImpl::glwe_rotate_assign`](crate::oep::GLWERotateImpl::glwe_rotate_assign),
    /// [`GLWERotateImpl::glwe_rotate`](crate::oep::GLWERotateImpl::glwe_rotate),
    /// [`GLWESubImpl::glwe_sub`](crate::oep::GLWESubImpl::glwe_sub),
    /// [`GLWESubImpl::glwe_sub_assign`](crate::oep::GLWESubImpl::glwe_sub_assign),
    /// [`GLWEAddImpl::glwe_add_assign`](crate::oep::GLWEAddImpl::glwe_add_assign),
    /// [`GLWEShiftImpl::glwe_rsh_assign`](crate::oep::GLWEShiftImpl::glwe_rsh_assign),
    /// [`GLWENormalizeImpl::glwe_normalize_assign`](crate::oep::GLWENormalizeImpl::glwe_normalize_assign),
    /// [`AutomorphismImpl::glwe_automorphism_assign`](crate::oep::AutomorphismImpl::glwe_automorphism_assign),
    /// [`AutomorphismImpl::glwe_automorphism_add_assign`](crate::oep::AutomorphismImpl::glwe_automorphism_add_assign)
    /// and
    /// [`AutomorphismImpl::glwe_automorphism_sub_negate`](crate::oep::AutomorphismImpl::glwe_automorphism_sub_negate),
    /// closed by [`GLWETraceImpl::glwe_trace`](crate::oep::GLWETraceImpl::glwe_trace), within
    /// [`Self::glwe_pack_tmp_bytes`], under any [`PrepareHint`](poulpy_hal::layouts::PrepareHint) of its prepared
    /// operands.
    fn glwe_pack<R, A, H>(
        module: &Module<Self>,
        res: &mut R,
        a: HashMap<usize, &mut A>,
        log_gap_out: usize,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self> + GLWEInfos,
        A: GLWEToBackendMut<Self> + GLWEInfos,
        H: GetAutomorphismKey<Self>,
    {
        crate::oep::derived::operations::glwe_pack_derived::<Self, _, _, _, _>(
            module,
            res,
            crate::oep::derived::operations::PackInputs::Map(a),
            log_gap_out,
            keys,
            scratch,
        )
    }

    /// The same merge tree as [`Self::glwe_pack`], consuming a sorted slice of indexed inputs.
    fn glwe_pack_slice<R, A, H>(
        module: &Module<Self>,
        res: &mut R,
        a: &mut [(usize, &mut A)],
        log_gap_out: usize,
        keys: &H,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self> + GLWEInfos,
        A: GLWEToBackendMut<Self> + GLWEInfos,
        H: GetAutomorphismKey<Self>,
    {
        crate::oep::derived::operations::glwe_pack_derived::<Self, _, _, _, _>(
            module,
            res,
            crate::oep::derived::operations::PackInputs::Slice(a),
            log_gap_out,
            keys,
            scratch,
        )
    }
}

crate::reference_family! {
    /// Selects the reference implementation of `GLWETensoringImpl` for `$be`.
    ///
    /// With `square: prepare, columns` after the backend, or after the backend and ring, `glwe_square_operand_prepare`
    /// and `glwe_square_columns` call those two functions, with the arguments of the hooks, and every other hook stays
    /// the reference.
    crate::impl_glwe_tensoring_reference_full<Rg>
    [
        + crate::oep::GGLWEProductDigitsStridedImpl<Rg> + poulpy_hal::oep::HalCnvImpl<Rg>
        + crate::oep::ReferenceProducts<Rg>
    ]
    ($be:ty, $ring:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::GLWETensoringImpl<$ring> for $be {
            $crate::oep::impl_glwe_tensoring_reference_full!(@common $be, $ring);

            fn glwe_square_operand_prepare(
                module: &::poulpy_hal::layouts::Module<$be>,
                left: &mut ::poulpy_hal::layouts::CnvPVecLBackendMut<'_, $be, $ring>,
                right: &mut ::poulpy_hal::layouts::CnvPVecRBackendMut<'_, $be, $ring>,
                a: &::poulpy_hal::layouts::VecZnxBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_square_operand_prepare_reference(
                    module, left, right, a, scratch,
                )
            }
        }
    };
    ($be:ty, square: $prepare:expr, $columns:expr) => {
        $crate::oep::impl_glwe_tensoring_reference_full!($be, ::poulpy_hal::layouts::Standard, square: $prepare, $columns);
        $crate::oep::impl_glwe_tensoring_reference_full!($be, ::poulpy_hal::layouts::ConjugateInvariant, square: $prepare, $columns);
    };
    ($be:ty, $ring:ty, square: $prepare:expr, $columns:expr) => {
        unsafe impl $crate::oep::GLWETensoringImpl<$ring> for $be {
            $crate::oep::impl_glwe_tensoring_reference_full!(@common $be, $ring);

            fn glwe_square_operand_prepare(
                module: &::poulpy_hal::layouts::Module<$be>,
                left: &mut ::poulpy_hal::layouts::CnvPVecLBackendMut<'_, $be, $ring>,
                right: &mut ::poulpy_hal::layouts::CnvPVecRBackendMut<'_, $be, $ring>,
                a: &::poulpy_hal::layouts::VecZnxBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                ($prepare)(module, left, right, a, scratch)
            }

            fn glwe_square_columns(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                diag: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                cross: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                left: &::poulpy_hal::layouts::CnvPVecLBackendRef<'_, $be, $ring>,
                right: &::poulpy_hal::layouts::CnvPVecRBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                ($columns)(module, cnv_offset_hi, diag, cross, left, right, scratch)
            }
        }
    };
    (@common $be:ty, $ring:ty) => {
            fn glwe_tensor_apply_prepared_right_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>, res: &R, a: &A, a_size: usize, b_size: usize,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_right_tmp_bytes_reference(
                    module, res, a, a_size, b_size,
                )
            }

            fn glwe_tensor_apply_prepared_right<R, A, BP>(
                module: &::poulpy_hal::layouts::Module<$be>, cnv_offset: usize, res: &mut R, a: &A, b: &BP, b_size: usize,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_right_reference(
                    module, cnv_offset, res, a, b, b_size, scratch,
                )
            }

            fn glwe_tensor_apply_tmp_bytes<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                b: &B,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_tmp_bytes_reference(
                    module, res, a, b,
                )
            }

            fn glwe_tensor_square_apply_tmp_bytes<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_square_apply_tmp_bytes_reference(
                    module, res, a,
                )
            }

            fn glwe_tensor_apply<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &A,
                b: &B,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                B: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_reference(
                    module, cnv_offset, res, a, b, scratch,
                )
            }

            fn glwe_tensor_square_apply<R, A>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &A,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_square_apply_reference(
                    module, cnv_offset, res, a, scratch,
                )
            }

            fn glwe_tensor_relinearize<R, A, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &mut R,
                a: &A,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_relinearize_reference(
                    module, res, a, tsk, scratch,
                )
            }

            fn glwe_tensor_relinearize_tmp_bytes<R, A, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a: &A,
                tsk: &B,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_relinearize_tmp_bytes_reference(
                    module, res, a, tsk,
                )
            }

            fn glwe_mul_relinearize_tmp_bytes<R, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
                tensor_k: $crate::layouts::TorusPrecision,
                tsk: &B,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_tmp_bytes_reference(
                    module, res, a_size, b_size, tensor_k, tsk,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_mul_relinearize<R, A, B, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &A,
                b: &B,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                B: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_reference(
                    module, cnv_offset, res, res_k, a, b, tsk, scratch,
                )
            }

            fn glwe_mul_relinearize_assign<R, A, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &A,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_assign_reference(
                    module, cnv_offset, res, res_k, a, tsk, scratch,
                )
            }

            fn glwe_square_relinearize<R, A, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &A,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_square_relinearize_reference(
                    module, cnv_offset, res, res_k, a, tsk, scratch,
                )
            }

            fn glwe_square_relinearize_assign<R, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_square_relinearize_assign_reference(
                    module, cnv_offset, res, res_k, tsk, scratch,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_mul_prepared_relinearize<R, A, BP, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &A,
                b: &BP,
                b_size: usize,
                b_k: $crate::layouts::TorusPrecision,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_prepared_relinearize_reference(
                    module, cnv_offset, res, res_k, a, b, b_size, b_k, tsk, scratch,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_mul_prepared_relinearize_assign<R, AP, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &AP,
                a_size: usize,
                a_k: $crate::layouts::TorusPrecision,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                AP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_prepared_relinearize_assign_reference(
                    module, cnv_offset, res, res_k, a, a_size, a_k, tsk, scratch,
                )
            }

            fn glwe_mul_columns(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                diag: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                cross: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                a: &::poulpy_hal::layouts::CnvPVecLBackendRef<'_, $be, $ring>,
                b: &::poulpy_hal::layouts::CnvPVecRBackendRef<'_, $be, $ring>,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_columns_reference(
                    module, cnv_offset_hi, diag, cross, a, b, scratch,
                )
            }

            fn glwe_mul_relinearize_sum_tmp_bytes<R, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
                tensor_k: $crate::layouts::TorusPrecision,
                tsk: &B,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_sum_tmp_bytes_reference(
                    module, res, a_size, b_size, tensor_k, tsk,
                )
            }

            fn glwe_mul_relinearize_sum<R, A, B, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: &[&A],
                b: &[&B],
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                A: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                B: $crate::layouts::GLWEToBackendRef<$be, $ring> + $crate::layouts::GLWEInfos,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_relinearize_sum_reference(
                    module, cnv_offset, res, res_k, a, b, tsk, scratch,
                )
            }

            fn glwe_mul_prepared_relinearize_sum_tmp_bytes<R, B>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
                tensor_k: $crate::layouts::TorusPrecision,
                tsk: &B,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
                B: $crate::layouts::GGLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_prepared_relinearize_sum_tmp_bytes_reference(
                    module, res, a_size, b_size, tensor_k, tsk,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_mul_prepared_relinearize_sum<'a, R, AP, BP, H>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                res_k: $crate::layouts::TorusPrecision,
                a: impl IntoIterator<Item = &'a AP, IntoIter: ExactSizeIterator + Clone>,
                a_size: usize,
                a_k: $crate::layouts::TorusPrecision,
                b: impl IntoIterator<Item = &'a BP, IntoIter: ExactSizeIterator + Clone>,
                b_size: usize,
                b_k: $crate::layouts::TorusPrecision,
                tsk: &H,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring> + 'a,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring> + 'a,
                H: $crate::layouts::GetTensorKey<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_mul_prepared_relinearize_sum_reference(
                    module, cnv_offset, res, res_k, a, a_size, a_k, b, b_size, b_k, tsk, scratch,
                )
            }

            fn glwe_tensor_apply_prepared_sum_dft_tmp_bytes<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_sum_dft_tmp_bytes_reference(
                    module, res, a_size, b_size,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_tensor_apply_prepared_sum_dft<'a, AP>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset_hi: usize,
                diag: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                cross: &mut ::poulpy_hal::layouts::VecZnxDftBackendMut<'_, $be, $ring>,
                pairs: impl IntoIterator<Item = (&'a AP, $crate::layouts::DiagonalOperand<'a, $be, $ring>)>,
                b_size: usize,
                b_k: $crate::layouts::TorusPrecision,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                $be: 'a,
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring> + 'a,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_sum_dft_reference(
                    module, cnv_offset_hi, diag, cross, pairs, b_size, b_k, scratch,
                )
            }

            fn glwe_tensor_apply_prepared_tmp_bytes<R>(
                module: &::poulpy_hal::layouts::Module<$be>,
                res: &R,
                a_size: usize,
                b_size: usize,
                base2k: $crate::layouts::Base2K,
            ) -> usize
            where
                R: $crate::layouts::GLWEInfos,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_tmp_bytes_reference(
                    module, res, a_size, b_size, base2k,
                )
            }

            #[allow(clippy::too_many_arguments)]
            fn glwe_tensor_apply_prepared<R, AP, BP>(
                module: &::poulpy_hal::layouts::Module<$be>,
                cnv_offset: usize,
                res: &mut R,
                a: &AP,
                a_size: usize,
                b: &BP,
                b_size: usize,
                base2k: $crate::layouts::Base2K,
                scratch: &mut ::poulpy_hal::layouts::ScratchArena<'_, $be>,
            ) where
                R: $crate::layouts::GLWEToBackendMut<$be, $ring> + $crate::layouts::GLWEInfos,
                AP: ::poulpy_hal::layouts::CnvPVecLToBackendRef<$be, $ring>,
                BP: ::poulpy_hal::layouts::CnvPVecRToBackendRef<$be, $ring>,
            {
                <::poulpy_hal::layouts::Module<$be> as $crate::reference::operations::GLWETensoringReference<$be, $ring>>::glwe_tensor_apply_prepared_reference(
                    module, cnv_offset, res, a, a_size, b, b_size, base2k, scratch,
                )
            }
    };
}

crate::reference_family! {
    /// Selects the core-derived trace defaults.
    crate::impl_glwe_trace_derived_full<Rg>
    [+ crate::oep::GLWEShiftImpl<Rg> + crate::oep::AutomorphismImpl<Rg> + crate::oep::GLWENormalizeImpl<Rg>]
    ($be:ty, $ring:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::GLWETraceImpl<$ring> for $be {}
    };
}

crate::reference_family! {
    /// Selects the core-derived packing defaults.
    impl_glwe_pack_derived_full
    [+ crate::oep::GLWETraceImpl + crate::oep::GLWERotateImpl + crate::oep::GLWESubImpl]
    ($be:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::GLWEPackImpl for $be {}
    };
}

crate::reference_family! {
    /// Selects the sum of products of rotated ciphertexts by constants.
    impl_glwe_mul_monomial_sum_derived_full
    [+ crate::oep::GLWERotateImpl + crate::oep::GLWEMulPlainImpl + crate::oep::GLWENormalizeImpl]
    ($be:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::GLWEMulMonomialSumImpl for $be {}
    };
}

crate::reference_family! {
    /// Selects row-wise rotation through the backend's GLWE rotation methods.
    impl_ggsw_rotate_derived_full [+ crate::oep::GLWERotateImpl]
    ($be:ty $(, [$($generics:tt)+])?) => {
        unsafe impl $(<$($generics)+>)? $crate::oep::GGSWRotateImpl for $be {}
    };
}

/// Forwards every elementary arithmetic family except tensoring.
///
/// Use the per-family macros instead when overriding one of these operations.
///
/// `($be)` implements both rings and `($be, $ring)` one ring, as `docs/guides/layering-contract.md` describes.
#[macro_export]
macro_rules! impl_operations_reference_full {
    ($be:ty) => {
        $crate::impl_operations_reference_full!($be, ::poulpy_hal::layouts::Standard);
        $crate::impl_operations_reference_full!($be, ::poulpy_hal::layouts::ConjugateInvariant);
    };
    ($be:ty, $ring:ty) => {
        $crate::impl_glwe_mul_plain_reference_full!($be, $ring);
        $crate::impl_glwe_mul_prepared_plain_sum_reference_full!($be, $ring);
        $crate::impl_glwe_add_reference_full!($be, $ring);
        $crate::impl_glwe_sub_reference_full!($be, $ring);
        $crate::impl_glwe_negate_reference_full!($be, $ring);
        $crate::impl_glwe_zero_reference_full!($be, $ring);
        $crate::impl_glwe_copy_reference_full!($be, $ring);
        $crate::impl_gglwe_copy_reference_full!($be, $ring);
        $crate::impl_ggsw_copy_reference_full!($be, $ring);
        $crate::impl_glwe_shift_reference_full!($be, $ring);
        $crate::impl_glwe_normalize_reference_full!($be, $ring);
    };
}
