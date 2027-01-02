use std::ops::Range;

use crate::{
    api::{
        VecZnxDftAdd, VecZnxDftAddAssign, VecZnxDftAlloc, VecZnxDftApply, VecZnxDftAutomorphism,
        VecZnxDftAutomorphismAddWithPlanTmpBytes, VecZnxDftAutomorphismPlan, VecZnxDftBytesOf, VecZnxDftCopy, VecZnxDftSub,
        VecZnxDftSubAssign, VecZnxDftSubNegateAssign, VecZnxDftZero, VecZnxIdftApply, VecZnxIdftApplyTmpBytes,
        VecZnxIdftNormalize, VecZnxIdftNormalizeCarryTmpBytes, VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{
        Backend, Module, Ring, RoundingWitness, ScratchArena, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendMut,
        VecZnxDftBackendMut, VecZnxDftBackendRef, VecZnxDftOwned,
    },
    oep::HalVecZnxDftImpl,
};

macro_rules! impl_vec_znx_dft_delegate {
    (free $trait:ty, $($body:item)+) => {
        impl<B> $trait for Module<B>
        where
            B: Backend<ZnxWord = i64> + HalVecZnxDftImpl,
        {
            $($body)+
        }
    };
    ($trait:ty, $($body:item)+) => {
        impl<B, Rg: Ring> $trait for Module<B>
        where
            B: Backend<ZnxWord = i64> + HalVecZnxDftImpl<Rg>,
        {
            $($body)+
        }
    };
}

impl<B: Backend> VecZnxDftBytesOf for Module<B> {
    fn vec_znx_dft_bytes_of(&self, n: usize, cols: usize, size: usize) -> usize {
        B::vec_znx_dft_bytes_of(n, cols, size)
    }
}

impl<B: Backend> VecZnxDftAlloc<B> for Module<B> {
    fn vec_znx_dft_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize) -> VecZnxDftOwned<B, Rg> {
        VecZnxDftOwned::<B, Rg>::alloc(n, cols, size)
    }
}

impl_vec_znx_dft_delegate!(
    free VecZnxIdftApplyTmpBytes,
    fn vec_znx_idft_apply_tmp_bytes(&self) -> usize {
        B::vec_znx_idft_apply_tmp_bytes(self)
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxIdftApply<B, Rg>,
    fn vec_znx_idft_apply(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    ) {
        B::vec_znx_idft_apply(self, cols, res, res_col, a, a_col, scratch)
    }
);

impl_vec_znx_dft_delegate!(
    free VecZnxIdftNormalizeTmpBytes,
    fn vec_znx_idft_normalize_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize {
        B::vec_znx_idft_normalize_tmp_bytes(self, res_size, a_size)
    }
);

impl_vec_znx_dft_delegate!(
    free VecZnxIdftNormalizeCarryTmpBytes,
    fn vec_znx_idft_normalize_carry_tmp_bytes(
        &self,
        res_size: usize,
        a_size: usize,
        quotient_size: usize,
        remainder_size: usize,
    ) -> usize {
        B::vec_znx_idft_normalize_carry_tmp_bytes(self, res_size, a_size, quotient_size, remainder_size)
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxIdftNormalize<B, Rg>,
    fn vec_znx_idft_normalize(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &mut VecZnxDftBackendMut<'_, B, Rg>,
        a_col: usize,
        a_base2k: usize,
        addend: Option<(&VecZnxBackendRef<'_, B, Rg>, Range<usize>)>,
        witnesses: &mut [RoundingWitness<'_, B, Rg>],
        scratch: &mut ScratchArena<'_, B>,
    ) {
        B::vec_znx_idft_normalize(
            self, cols, res, res_base2k, res_k, res_offset, res_col, a, a_col, a_base2k, addend, witnesses, scratch,
        )
    }

    fn vec_znx_idft_normalize_pairs(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        diag: &mut VecZnxDftBackendMut<'_, B, Rg>,
        diag_col: usize,
        cross: &mut VecZnxDftBackendMut<'_, B, Rg>,
        cross_col: usize,
        a_base2k: usize,
        witnesses: &mut [RoundingWitness<'_, B, Rg>],
        scratch: &mut ScratchArena<'_, B>,
    ) {
        B::vec_znx_idft_normalize_pairs(
            self, cols, res, res_base2k, res_k, res_offset, res_col, diag, diag_col, cross, cross_col, a_base2k, witnesses, scratch,
        )
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxDftApply<B, Rg>,
    fn vec_znx_dft_apply(
        &self,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_apply(self, cols, step, offset, res, res_col, a, a_col)
    }

    fn vec_znx_dft_apply_columns_ordered(
        &self,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        order: &[usize],
    ) {
        B::vec_znx_dft_apply_columns_ordered(self, step, offset, res, res_col, a, a_col, order)
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxDftAdd<B, Rg>,
    fn vec_znx_dft_add(
        &self,
        cols: usize, res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_dft_add(self, cols, res, res_col, a, a_col, b, b_col);
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxDftAddAssign<B, Rg>,
    fn vec_znx_dft_add_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_add_assign(self, cols, res, res_col, a, a_col)
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxDftSub<B, Rg>,
    fn vec_znx_dft_sub(
        &self,
        cols: usize, res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxDftBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_dft_sub(self, cols, res, res_col, a, a_col, b, b_col);
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxDftSubAssign<B, Rg>,
    fn vec_znx_dft_sub_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_sub_assign(self, cols, res, res_col, a, a_col)
    }

    fn vec_znx_dft_sum_columns_sub_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_sum_columns_sub_assign(self, cols, res, res_col, a, a_col)
    }

    fn vec_znx_dft_sub_pairs_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_sub_pairs_assign(self, cols, res, res_col, a, a_col)
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxDftSubNegateAssign<B, Rg>,
    fn vec_znx_dft_sub_negate_assign(
        &self,
        cols: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_sub_negate_assign(self, cols, res, res_col, a, a_col)
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxDftCopy<B, Rg>,
    fn vec_znx_dft_copy(
        &self,
        cols: usize,
        step: usize,
        offset: usize,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_copy(self, cols, step, offset, res, res_col, a, a_col)
    }
);

impl_vec_znx_dft_delegate!(
    VecZnxDftZero<B, Rg>,
    fn vec_znx_dft_zero(&self, cols: usize, res: &mut VecZnxDftBackendMut<'_, B, Rg>, res_col: usize) {
        B::vec_znx_dft_zero(self, cols, res, res_col)
    }
);

impl<B, Rg: Ring> VecZnxDftAutomorphismPlan<B, Rg> for Module<B>
where
    B: Backend + HalVecZnxDftImpl<Rg>,
{
    type Plan = B::AutomorphismPlan;

    fn vec_znx_dft_automorphism_plan(&self, n: usize, p: i64) -> Self::Plan {
        B::vec_znx_dft_automorphism_plan(self, n, p)
    }
}

impl<B, Rg: Ring> VecZnxDftAutomorphism<B, Rg> for Module<B>
where
    B: Backend<ZnxWord = i64> + HalVecZnxDftImpl<Rg>,
{
    fn vec_znx_dft_automorphism_with_plan(
        &self,
        cols: usize,
        plan: &Self::Plan,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_automorphism_with_plan(self, cols, plan, res, res_col, a, a_col)
    }
    fn vec_znx_dft_automorphism(
        &self,
        cols: usize,
        p: i64,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_dft_automorphism(self, cols, p, res, res_col, a, a_col);
    }

    fn vec_znx_dft_automorphism_add_with_plan(
        &self,
        cols: usize,
        plan: &Self::Plan,
        res: &mut VecZnxDftBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxDftBackendRef<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    ) {
        B::vec_znx_dft_automorphism_add_with_plan(self, cols, plan, res, res_col, a, a_col, scratch)
    }
}

impl_vec_znx_dft_delegate!(
    free VecZnxDftAutomorphismAddWithPlanTmpBytes,
    fn vec_znx_dft_automorphism_add_with_plan_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize {
        B::vec_znx_dft_automorphism_add_with_plan_tmp_bytes(self, res_size, a_size)
    }
);
