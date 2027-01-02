use crate::{
    api::{
        VecZnxBigAdd, VecZnxBigAddAssign, VecZnxBigAddNoise, VecZnxBigAddSmall, VecZnxBigAddSmallAssign, VecZnxBigAlloc,
        VecZnxBigAutomorphism, VecZnxBigAutomorphismAssign, VecZnxBigAutomorphismAssignTmpBytes, VecZnxBigBytesOf,
        VecZnxBigColWeightedSum, VecZnxBigFromSmall, VecZnxBigInnerSum, VecZnxBigNegate, VecZnxBigNegateAssign,
        VecZnxBigNormalize, VecZnxBigNormalizeCarryTmpBytes, VecZnxBigNormalizeTmpBytes, VecZnxBigScalarProduct, VecZnxBigSub,
        VecZnxBigSubAssign, VecZnxBigSubNegateAssign, VecZnxBigSubSmallA, VecZnxBigSubSmallAssign, VecZnxBigSubSmallB,
        VecZnxBigSubSmallNegateAssign,
    },
    layouts::{
        Backend, Module, Ring, RoundingWitness, ScalarZnxBackendRef, ScratchArena, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxBigOwned,
    },
    oep::HalVecZnxBigImpl,
    sampling::Noise,
    source::{PrivateSeed, Source},
};

macro_rules! impl_vec_znx_big_delegate {
    (free $trait:ty, $($body:item)+) => {
        impl<B> $trait for Module<B>
        where
            B: Backend<ZnxWord = i64> + HalVecZnxBigImpl,
        {
            $($body)+
        }
    };
    ($trait:ty, $($body:item)+) => {
        impl<B, Rg: Ring> $trait for Module<B>
        where
            B: Backend<ZnxWord = i64> + HalVecZnxBigImpl<Rg>,
        {
            $($body)+
        }
    };
}

impl_vec_znx_big_delegate!(
    VecZnxBigFromSmall<B, Rg>,
    fn vec_znx_big_from_small(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_from_small(res, res_col, a, a_col);
    }
);

impl<B: Backend> VecZnxBigAlloc<B> for Module<B> {
    fn vec_znx_big_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize) -> VecZnxBigOwned<B, Rg> {
        VecZnxBigOwned::<B, Rg>::alloc(n, cols, size)
    }
}

impl<B: Backend> VecZnxBigBytesOf for Module<B> {
    fn vec_znx_big_bytes_of(&self, n: usize, cols: usize, size: usize) -> usize {
        B::vec_znx_big_bytes_of(n, cols, size)
    }
}

impl_vec_znx_big_delegate!(
    VecZnxBigAdd<B, Rg>,
    fn vec_znx_big_add(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_add(self, res, res_col, a, a_col, b, b_col);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigAddAssign<B, Rg>,
    fn vec_znx_big_add_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_add_assign(self, res, res_col, a, a_col);
    }

    fn vec_znx_big_add_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_add_columns_assign(self, cols, res, res_col, a, a_col)
    }

    fn vec_znx_big_sum_columns_add_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sum_columns_add_assign(self, cols, res, res_col, a, a_col)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigAddSmall<B, Rg>,
    fn vec_znx_big_add_small(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_add_small(self, res, res_col, a, a_col, b, b_col);
    }

    fn vec_znx_big_add_small_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_add_small_columns(self, cols, res, res_col, a, a_col, b, b_col)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigAddSmallAssign<B, Rg>,
    fn vec_znx_big_add_small_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_add_small_assign(self, res, res_col, a, a_col);
    }

    fn vec_znx_big_add_small_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_add_small_columns_assign(self, cols, res, res_col, a, a_col)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigSub<B, Rg>,
    fn vec_znx_big_sub(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_sub(self, res, res_col, a, a_col, b, b_col);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigSubAssign<B, Rg>,
    fn vec_znx_big_sub_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_assign(self, res, res_col, a, a_col);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigSubNegateAssign<B, Rg>,
    fn vec_znx_big_sub_negate_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_negate_assign(self, res, res_col, a, a_col);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigSubSmallA<B, Rg>,
    fn vec_znx_big_sub_small_a(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_sub_small_a(self, res, res_col, a, a_col, b, b_col);
    }

    fn vec_znx_big_sub_small_a_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBigBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_sub_small_a_columns(self, cols, res, res_col, a, a_col, b, b_col)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigSubSmallAssign<B, Rg>,
    fn vec_znx_big_sub_small_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_small_assign(self, res, res_col, a, a_col);
    }

    fn vec_znx_big_sub_small_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_small_columns_assign(self, cols, res, res_col, a, a_col)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigSubSmallB<B, Rg>,
    fn vec_znx_big_sub_small_b(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_sub_small_b(self, res, res_col, a, a_col, b, b_col);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigSubSmallNegateAssign<B, Rg>,
    fn vec_znx_big_sub_small_negate_assign(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_small_negate_assign(self, res, res_col, a, a_col);
    }

    fn vec_znx_big_sub_small_negate_columns_assign(
        &self,
        cols: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_sub_small_negate_columns_assign(self, cols, res, res_col, a, a_col)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigInnerSum<B, Rg>,
    fn vec_znx_big_inner_sum(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        res_coeff: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_inner_sum(self, res, res_col, res_coeff, a, a_col);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigColWeightedSum<B, Rg>,
    fn vec_znx_big_col_weighted_sum(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        weights: &ScalarZnxBackendRef<'_, B, Rg>,
        weights_col: usize,
        cols: usize,
        coeffs: usize,
    ) {
        B::vec_znx_big_col_weighted_sum(self, res, res_col, a, weights, weights_col, cols, coeffs);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigScalarProduct<B, Rg>,
    fn vec_znx_big_scalar_product(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, B, Rg>,
        a_col: usize,
        b: &ScalarZnxBackendRef<'_, B, Rg>,
        b_col: usize,
    ) {
        B::vec_znx_big_scalar_product(self, res, res_col, a, a_col, b, b_col);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigNegate<B, Rg>,
    fn vec_znx_big_negate(
        &self,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_negate(self, res, res_col, a, a_col);
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigNegateAssign<B, Rg>,
    fn vec_znx_big_negate_assign(&self, a: &mut VecZnxBigBackendMut<'_, B, Rg>, a_col: usize) {
        B::vec_znx_big_negate_assign(self, a, a_col);
    }
);

impl_vec_znx_big_delegate!(
    free VecZnxBigNormalizeTmpBytes,
    fn vec_znx_big_normalize_tmp_bytes(&self) -> usize {
        B::vec_znx_big_normalize_tmp_bytes(self)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigNormalize<B, Rg>,
    fn vec_znx_big_normalize(
        &self,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_base2k: usize,
        a_col: usize,
        witness: Option<RoundingWitness<'_, B, Rg>>,
        scratch: &mut ScratchArena<'_, B>,
    ) {
        B::vec_znx_big_normalize(
            self, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witness, scratch,
        );
    }

    fn vec_znx_big_normalize_columns(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, B, Rg>,
        res_base2k: usize,
        res_k: usize,
        res_offset: i64,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_base2k: usize,
        a_col: usize,
        witnesses: &mut [RoundingWitness<'_, B, Rg>],
        scratch: &mut ScratchArena<'_, B>,
    ) {
        B::vec_znx_big_normalize_columns(self, cols, res, res_base2k, res_k, res_offset, res_col, a, a_base2k, a_col, witnesses, scratch)
    }
);

impl_vec_znx_big_delegate!(
    free VecZnxBigNormalizeCarryTmpBytes,
    fn vec_znx_big_normalize_carry_tmp_bytes(&self, res_size: usize, quotient_size: usize, remainder_size: usize) -> usize {
        B::vec_znx_big_normalize_carry_tmp_bytes(self, res_size, quotient_size, remainder_size)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigAutomorphism<B, Rg>,
    fn vec_znx_big_automorphism(
        &self,
        k: i64,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &VecZnxBigBackendRef<'_, B, Rg>,
        a_col: usize,
    ) {
        B::vec_znx_big_automorphism(self, k, res, res_col, a, a_col);
    }
);

impl_vec_znx_big_delegate!(
    free VecZnxBigAutomorphismAssignTmpBytes,
    fn vec_znx_big_automorphism_assign_tmp_bytes(&self) -> usize {
        B::vec_znx_big_automorphism_assign_tmp_bytes(self)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigAutomorphismAssign<B, Rg>,
    fn vec_znx_big_automorphism_assign(
        &self,
        k: i64,
        a: &mut VecZnxBigBackendMut<'_, B, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    ) {
        B::vec_znx_big_automorphism_assign(self, k, a, a_col, scratch)
    }

    fn vec_znx_big_automorphism_columns_assign(
        &self,
        cols: usize,
        p: i64,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        scratch: &mut ScratchArena<'_, B>,
    ) {
        B::vec_znx_big_automorphism_columns_assign(self, cols, p, res, res_col, scratch)
    }
);

impl_vec_znx_big_delegate!(
    VecZnxBigAddNoise<B, Rg>,
    fn vec_znx_big_add_noise(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        B::vec_znx_big_add_noise(self, base2k, k, res, res_col, noise, seed);
    }

    fn vec_znx_big_add_noise_columns(
        &self,
        cols: usize,
        base2k: usize,
        k: usize,
        res: &mut VecZnxBigBackendMut<'_, B, Rg>,
        res_col: usize,
        noise: Noise,
        source: &mut Source,
    ) {
        B::vec_znx_big_add_noise_columns(self, cols, base2k, k, res, res_col, noise, source);
    }
);
