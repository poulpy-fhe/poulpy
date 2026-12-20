#![allow(clippy::too_many_arguments)]

use poulpy_hal::layouts::{Backend, Ring, ScratchArena, Standard, VecZnxDftBackendMut};

use crate::layouts::{
    GGLWEInfos, GGLWEToBackendMut, GGLWEToBackendRef, GGSWInfos, GGSWToBackendMut, GGSWToBackendRef, GLWEInfos, GLWEToBackendMut,
    GLWEToBackendRef, LWEInfos, LWEToBackendMut, LWEToBackendRef,
    prepared::{GGLWEPreparedBackendRef, GGLWEToGGSWKeyPreparedBackendRef},
};

pub trait GLWEKeyswitch<BE: Backend, Rg: Ring = Standard> {
    fn glwe_keyswitch_tmp_bytes<R, A, B>(&self, res_infos: &R, a_infos: &A, key_infos: &B) -> usize
    where
        R: GLWEInfos,
        A: GLWEInfos,
        B: GGLWEInfos;

    fn glwe_keyswitch<R, A>(
        &self,
        res: &mut R,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    fn glwe_keyswitch_assign<R>(
        &self,
        res: &mut R,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos;

    /// Scratch of [`Self::glwe_keyswitch_dft`] for an accumulator of `res_size` limbs.
    fn glwe_keyswitch_dft_tmp_bytes<A, K>(&self, res_size: usize, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos;

    /// The gadget product of a key switch of `a = (b, a_1, ..., a_rank)`, in the DFT
    /// domain over the limbs of `res`: `res = Σ_i decomp(a_i) · key_i`, the mask
    /// columns `a_i` decomposed and multiplied by the rows of the key, which is the
    /// whole switch but for the body `b`. Several products summed with
    /// [`Self::glwe_keyswitch_dft_add`] are finished by one `vec_znx_idft_normalize`
    /// per column, with the sum of their bodies, each lowered by `key.k_offset()`, as
    /// the addend of column 0. `a` is at the key radix.
    fn glwe_keyswitch_dft<A>(
        &self,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    /// Scratch of [`Self::glwe_keyswitch_dft_add`] for an accumulator of `res_size`
    /// limbs.
    fn glwe_keyswitch_dft_add_tmp_bytes<A, K>(&self, res_size: usize, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos;

    /// `res += Σ_i decomp(a_i) · key_i`, the product of [`Self::glwe_keyswitch_dft`]
    /// added to `res`.
    fn glwe_keyswitch_dft_add<A>(
        &self,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    /// Number of switches the selected backend can combine in one batch for these keys.
    /// Always between one and [`MAX_KEYSWITCH_BATCH`](crate::oep::MAX_KEYSWITCH_BATCH).
    /// Producers may use this to bound temporary storage. The sum accepts any positive length.
    fn glwe_keyswitch_dft_sum_batch_size<K: GGLWEInfos>(&self, key_infos: &K) -> usize;

    /// Scratch for [`Self::glwe_keyswitch_dft_sum`] and [`Self::glwe_keyswitch_dft_sum_add`]
    /// at `res_size` accumulator limbs.
    /// Each list shares a logical layout. If inputs have different backing capacities,
    /// take the maximum query over their `a_infos`. The bound is independent of list length.
    ///
    /// # Panics
    ///
    /// Panics on incompatible degrees or if the scratch size overflows.
    fn glwe_keyswitch_dft_sum_tmp_bytes<A, K>(&self, res_size: usize, a_infos: &A, key_infos: &K) -> usize
    where
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Sums the transform-domain products of `a[i]` against `keys[i]` into `res`.
    /// Overwrites `res` with [`Self::glwe_keyswitch_dft`] of the first pair and adds the
    /// remaining products as [`Self::glwe_keyswitch_dft_add`] does, bit for bit. Inputs may
    /// be unnormalized. Add the bodies and normalize once after the last batch.
    ///
    /// Size `res` with [`gglwe_product_accumulation_output_size`](crate::gglwe_product_accumulation_output_size)
    /// for the total number of switches before normalization, across all batches. The caller
    /// must choose a radix with enough headroom for the accumulated polynomial products
    /// (up to `rank_in * dnum * dsize` per switch per output limb). See
    /// [`Module::max_base2k`](poulpy_hal::layouts::Module::max_base2k) for the model and its assumptions.
    ///
    /// # Panics
    ///
    /// Panics before writing `res` or scratch if the lists are empty or differ in length,
    /// inputs or keys differ in layout within their list, a pair fails the degree, rank,
    /// radix or key coverage checks of [`Self::glwe_keyswitch_dft`], or scratch is short.
    fn glwe_keyswitch_dft_sum<A>(
        &self,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &[&A],
        keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    /// Adds each product to `res`, bit for bit as repeated [`Self::glwe_keyswitch_dft_add`].
    /// Use [`Self::glwe_keyswitch_dft_sum_tmp_bytes`] for scratch. The bounds and preconditions
    /// of [`Self::glwe_keyswitch_dft_sum`] apply, counting the products already in `res` too.
    ///
    /// # Panics
    ///
    /// Refuses the same inputs as [`Self::glwe_keyswitch_dft_sum`] before any write.
    fn glwe_keyswitch_dft_sum_add<A>(
        &self,
        res: &mut VecZnxDftBackendMut<'_, BE, Rg>,
        a: &[&A],
        keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos;
}

pub trait GGLWEKeyswitch<BE: Backend, Rg: Ring = Standard> {
    fn gglwe_keyswitch_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: GGLWEInfos,
        A: GGLWEInfos,
        K: GGLWEInfos;

    fn gglwe_keyswitch<R, A>(
        &self,
        res: &mut R,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg> + GGLWEInfos,
        A: GGLWEToBackendRef<BE, Rg> + GGLWEInfos;

    fn gglwe_keyswitch_assign<R>(
        &self,
        res: &mut R,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGLWEToBackendMut<BE, Rg> + GGLWEInfos;
}

pub trait GGSWKeyswitch<BE: Backend, Rg: Ring = Standard> {
    fn ggsw_keyswitch_tmp_bytes<R, A, K, T>(&self, res_infos: &R, a_infos: &A, key_infos: &K, tsk_infos: &T) -> usize
    where
        R: GGSWInfos,
        A: GGSWInfos,
        K: GGLWEInfos,
        T: GGLWEInfos;

    fn ggsw_keyswitch<R, A>(
        &self,
        res: &mut R,
        a: &A,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        tsk: &GGLWEToGGSWKeyPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos,
        A: GGSWToBackendRef<BE, Rg> + GGSWInfos;

    fn ggsw_keyswitch_assign<R>(
        &self,
        res: &mut R,
        key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
        tsk: &GGLWEToGGSWKeyPreparedBackendRef<'_, BE, Rg>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GGSWToBackendMut<BE, Rg> + GGSWInfos;
}

pub trait LWEKeyswitch<BE: Backend> {
    fn lwe_keyswitch_tmp_bytes<R, A, K>(&self, res_infos: &R, a_infos: &A, key_infos: &K) -> usize
    where
        R: LWEInfos,
        A: LWEInfos,
        K: GGLWEInfos;

    fn lwe_keyswitch<R, A>(&self, res: &mut R, a: &A, ksk: &GGLWEPreparedBackendRef<'_, BE>, scratch: &mut ScratchArena<'_, BE>)
    where
        R: LWEToBackendMut<BE> + LWEInfos,
        A: LWEToBackendRef<BE> + LWEInfos;
}
