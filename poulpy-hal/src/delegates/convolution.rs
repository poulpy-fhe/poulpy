use crate::{
    api::{CnvOps, CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{
        Backend, CnvDftAccTerm, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecLOwned, CnvPVecRBackendMut, CnvPVecRBackendRef,
        CnvPVecROwned, Module, PrepareHint, Ring, ScratchArena, VecZnxBackendRef, VecZnxBigBackendMut, VecZnxDftBackendMut,
    },
    oep::{HalCnvImpl, HalVecZnxDftImpl},
};

macro_rules! impl_cnv_delegate {
    ($trait:ty, $($body:item),+ $(,)?) => {
        impl<BE: Backend<ZnxWord = i64>, Rg: Ring> $trait for Module<BE>
        where
            BE: HalCnvImpl<Rg> + HalVecZnxDftImpl<Rg>,
        {
            $($body)+
        }
    };
}

impl<BE: Backend> CnvPVecAlloc<BE> for Module<BE> {
    fn cnv_pvec_left_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize, hint: PrepareHint) -> CnvPVecLOwned<BE, Rg> {
        CnvPVecLOwned::<BE, Rg>::alloc(n, cols, size, hint)
    }

    fn cnv_pvec_right_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize, hint: PrepareHint) -> CnvPVecROwned<BE, Rg> {
        CnvPVecROwned::<BE, Rg>::alloc(n, cols, size, hint)
    }
}

impl<BE: Backend> CnvPVecBytesOf for Module<BE> {
    fn cnv_pvec_left_bytes_of(&self, n: usize, cols: usize, size: usize, hint: PrepareHint) -> usize {
        BE::cnv_pvec_left_bytes_of(n, cols, size, hint)
    }

    fn cnv_pvec_right_bytes_of(&self, n: usize, cols: usize, size: usize, hint: PrepareHint) -> usize {
        BE::cnv_pvec_right_bytes_of(n, cols, size, hint)
    }
}

impl_cnv_delegate!(
    CnvOps<BE, Rg>,
    fn cnv_pvec_left_prepare_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize {
        BE::cnv_pvec_left_prepare_tmp_bytes(self, res_size, a_size)
    },
    fn cnv_pvec_left_prepare(
        &self,
        res: &mut CnvPVecLBackendMut<'_, BE, Rg>,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_pvec_left_prepare(self, res, a, scratch);
    },
    fn cnv_pvec_right_prepare_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize {
        BE::cnv_pvec_right_prepare_tmp_bytes(self, res_size, a_size)
    },
    fn cnv_pvec_right_prepare(
        &self,
        res: &mut CnvPVecRBackendMut<'_, BE, Rg>,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_pvec_right_prepare(self, res, a, scratch);
    },
    fn cnv_apply_dft_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        BE::cnv_apply_dft_tmp_bytes(self, cnv_offset, res_size, a_size, b_size)
    },
    fn cnv_by_const_apply_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        BE::cnv_by_const_apply_tmp_bytes(self, cnv_offset, res_size, a_size, b_size)
    },
    fn cnv_by_const_apply(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_by_const_apply(self, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    },
    fn cnv_by_const_apply_columns(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_by_const_apply_columns(self, cols, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    },
    fn cnv_by_const_apply_add_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        BE::cnv_by_const_apply_add_tmp_bytes(self, cnv_offset, res_size, a_size, b_size)
    },
    fn cnv_by_const_apply_add(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_by_const_apply_add(self, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    },
    fn cnv_by_const_apply_columns_add(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxBigBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_by_const_apply_columns_add(self, cols, cnv_offset, res, res_col, a, a_col, b, b_col, scratch)
    },
    fn cnv_apply_dft(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_apply_dft(self, cnv_offset, res, res_col, a, a_col, b, b_col, b_galois, scratch)
    },
    fn cnv_apply_dft_columns(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_apply_dft_columns(self, cols, cnv_offset, res, res_col, a, a_col, b, b_col, b_step, b_galois, scratch)
    },
    fn cnv_apply_dft_add_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        BE::cnv_apply_dft_add_tmp_bytes(self, cnv_offset, res_size, a_size, b_size)
    },
    fn cnv_apply_dft_add(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        b_col: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_apply_dft_add(self, cnv_offset, res, res_col, a, a_col, b, b_col, b_galois, scratch)
    },
    fn cnv_apply_dft_columns_add(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        b_col: usize,
        b_step: usize,
        b_galois: i64,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_apply_dft_columns_add(self, cols, cnv_offset, res, res_col, a, a_col, b, b_col, b_step, b_galois, scratch)
    },
    fn cnv_apply_dft_sum_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        BE::cnv_apply_dft_sum_tmp_bytes(self, cnv_offset, res_size, a_size, b_size)
    },
    fn cnv_apply_dft_sum(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        terms: &[CnvDftAccTerm<'_, BE, Rg>],
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_apply_dft_sum(self, cnv_offset, res, res_col, terms, scratch)
    },
    fn cnv_apply_dft_sum_columns(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        terms: &mut [CnvDftAccTerm<'_, BE, Rg>],
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_apply_dft_sum_columns(self, cols, cnv_offset, res, res_col, terms, scratch)
    },
    fn cnv_pairwise_apply_dft_tmp_bytes(&self, cnv_offset: usize, res_size: usize, a_size: usize, b_size: usize) -> usize {
        BE::cnv_pairwise_apply_dft_tmp_bytes(self, cnv_offset, res_size, a_size, b_size)
    },
    fn cnv_pairwise_apply_dft(
        &self,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        i: usize,
        j: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_pairwise_apply_dft(self, cnv_offset, res, res_col, a, b, i, j, scratch)
    },
    fn cnv_pairwise_apply_dft_pairs(
        &self,
        cols: usize,
        cnv_offset: usize,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &CnvPVecLBackendRef<'_, BE, Rg>,
        b: &CnvPVecRBackendRef<'_, BE, Rg>,
        col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_pairwise_apply_dft_pairs(self, cols, cnv_offset, res, res_col, a, b, col, scratch)
    },
    fn cnv_pvec_self_prepare_tmp_bytes(&self, res_size: usize, a_size: usize) -> usize {
        BE::cnv_pvec_self_prepare_tmp_bytes(self, res_size, a_size)
    },
    fn cnv_pvec_self_prepare(
        &self,
        left: &mut CnvPVecLBackendMut<'_, BE, Rg>,
        right: &mut CnvPVecRBackendMut<'_, BE, Rg>,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) {
        BE::cnv_pvec_self_prepare(self, left, right, a, scratch)
    }
);
