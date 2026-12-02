//! Preparation of stored GLWE, GGLWE, GGSW, public-key and GGLWE-to-GGSW-key layouts.

use poulpy_hal::{
    api::{ScratchArenaTakeMatZnx, VecZnxCopy, VecZnxDftApply, VmpPMatPrepare, VmpPMatPrepareTmpBytes},
    layouts::{
        Backend, Module, Ring, ScratchArena, Standard, mat_znx_at_backend_mut_from_mut, mat_znx_at_backend_ref_from_ref,
        mat_znx_backend_ref_from_mut,
    },
};

use crate::{
    GetDistribution, GetDistributionMut, ScratchArenaTakeGLWE,
    api::{GLWEBytesOf, GLWENormalize},
    layouts::{
        GGLWEInfos, GGLWEPreparedToBackendMut, GGLWEToBackendRef, GGLWEToGGSWKeyPreparedToBackendMut, GGSWInfos,
        GGSWPreparedToBackendMut, GGSWToBackendRef, GLWEInfos, GLWEPreparedToBackendMut, GLWEPublicKeyPreparedToBackendMut,
        GLWEPublicKeyToBackendRef, GLWEToBackendRef, GetDegree, LWEInfos, operand_degree, pair_index, pairs,
    },
};

/// Reference bodies of the required [`PreparationImpl`](crate::oep::PreparationImpl) methods, which
/// [`impl_preparation_reference_full!`](crate::impl_preparation_reference_full) forwards to.
pub trait PreparationReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos;

    fn glwe_prepare_reference<R, O>(&self, res: &mut R, other: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEPreparedToBackendMut<BE, Rg>,
        O: GLWEToBackendRef<BE, Rg> + GLWEInfos;

    fn gglwe_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn gglwe_prepare_reference<R, O>(&self, res: &mut R, other: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGLWEPreparedToBackendMut<BE, Rg>,
        O: GGLWEToBackendRef<BE, Rg>;

    fn ggsw_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos;

    fn ggsw_prepare_reference<R, O>(&self, res: &mut R, other: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGSWPreparedToBackendMut<BE, Rg>,
        O: GGSWToBackendRef<BE, Rg>;

    fn glwe_public_key_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos;

    fn glwe_public_key_prepare_reference<R, O>(&self, res: &mut R, other: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEPublicKeyPreparedToBackendMut<BE, Rg> + GetDistributionMut,
        O: GLWEPublicKeyToBackendRef<BE, Rg> + GetDistribution;

    fn gglwe_to_ggsw_key_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos;

    fn gglwe_to_ggsw_key_prepare_reference<R, O>(&self, res: &mut R, tsk: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGLWEToGGSWKeyPreparedToBackendMut<BE, Rg>,
        O: GGLWEToBackendRef<BE, Rg>;
}

impl<BE: Backend, Rg: Ring> PreparationReference<BE, Rg> for Module<BE>
where
    Module<BE>:
        GLWENormalize<BE, Rg> + VecZnxCopy<BE, Rg> + VecZnxDftApply<BE, Rg> + VmpPMatPrepare<BE, Rg> + VmpPMatPrepareTmpBytes,
{
    fn glwe_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos,
    {
        BE::scratch_aligned(self.glwe_bytes_of_from_infos(infos)) + self.glwe_normalize_tmp_bytes()
    }

    fn glwe_prepare_reference<R, O>(&self, res: &mut R, other: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEPreparedToBackendMut<BE, Rg>,
        O: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    {
        {
            let res = res.to_backend_mut();
            assert_eq!(res.rank(), other.rank(), "glwe_prepare: rank mismatch");
            operand_degree(self.ring_degree().as_usize(), &[res.n(), other.n()]);
            assert_eq!(res.size(), other.size());
            assert_eq!(res.k(), other.k());
            assert_eq!(res.base2k(), other.base2k());
        }
        let tmp_bytes: usize = self.glwe_prepare_tmp_bytes_reference(other);
        assert!(
            scratch.available() >= tmp_bytes,
            "scratch.available(): {} < GLWEPreparedFactory::glwe_prepare_tmp_bytes: {}",
            scratch.available(),
            tmp_bytes
        );
        let noise = other.to_backend_ref().noise();
        {
            let (mut other_tmp, mut scratch) = scratch.borrow().take_glwe_scratch(other);
            let other = if other.is_canonical() {
                other.to_backend_ref()
            } else {
                self.glwe_normalize(&mut other_tmp, other, &mut scratch.borrow());
                other_tmp.to_backend_ref()
            };
            let mut res = res.to_backend_mut();

            for i in 0..(res.rank() + 1).into() {
                self.vec_znx_dft_apply(1, 0, &mut res.data, i, &other.data, i);
            }
        }
        res.set_noise(noise);
    }

    fn gglwe_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        let lvl_0: usize = self.vmp_pmat_prepare_tmp_bytes(
            infos.dnum().into(),
            infos.rank_in().into(),
            (infos.rank() + 1).into(),
            infos.size(),
        );
        lvl_0
    }

    fn gglwe_prepare_reference<R, O>(&self, res: &mut R, other: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGLWEPreparedToBackendMut<BE, Rg>,
        O: GGLWEToBackendRef<BE, Rg>,
    {
        let noise = other.to_backend_ref().noise();
        {
            let mut res = res.to_backend_mut();
            let other = other.to_backend_ref();

            operand_degree(self.ring_degree().as_usize(), &[res.n(), other.n()]);
            assert_eq!(res.base2k, other.base2k);
            assert_eq!(res.size(), other.size());
            assert_eq!(res.k_digit, other.k_digit);
            assert_eq!(res.k_offset, other.k_offset, "gglwe_prepare: row offsets differ");
            assert!(
                scratch.available() >= self.gglwe_prepare_tmp_bytes_reference(&res),
                "scratch.available(): {} < GGLWEPreparedFactory::gglwe_prepare_tmp_bytes: {}",
                scratch.available(),
                self.gglwe_prepare_tmp_bytes_reference(&res)
            );
            self.vmp_pmat_prepare(&mut res.data, &other.data, scratch);
        }
        res.set_noise(noise);
    }

    fn ggsw_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGSWInfos,
    {
        operand_degree(self.ring_degree().as_usize(), &[infos.n()]);
        let lvl_0: usize = self.vmp_pmat_prepare_tmp_bytes(
            infos.dnum().into(),
            (infos.rank() + 1).into(),
            (infos.rank() + 1).into(),
            infos.size(),
        );
        lvl_0
    }

    fn ggsw_prepare_reference<R, O>(&self, res: &mut R, other: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGSWPreparedToBackendMut<BE, Rg>,
        O: GGSWToBackendRef<BE, Rg>,
    {
        let noise = other.to_backend_ref().noise();
        {
            let mut res = res.to_backend_mut();
            let other = other.to_backend_ref();
            operand_degree(self.ring_degree().as_usize(), &[res.n(), other.n()]);
            assert_eq!(res.base2k, other.base2k);
            assert_eq!(res.k_digit, other.k_digit);
            assert!(
                scratch.available() >= self.ggsw_prepare_tmp_bytes_reference(&res),
                "scratch.available(): {} < GGSWPreparedFactory::ggsw_prepare_tmp_bytes: {}",
                scratch.available(),
                self.ggsw_prepare_tmp_bytes_reference(&res)
            );
            self.vmp_pmat_prepare(&mut res.data, &other.data, scratch);
        }
        res.set_noise(noise);
    }

    fn glwe_public_key_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos,
    {
        let rank: usize = infos.rank().into();
        self.vmp_pmat_prepare_tmp_bytes(1, rank, rank + 1, infos.size())
    }

    fn glwe_public_key_prepare_reference<R, O>(&self, res: &mut R, other: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GLWEPublicKeyPreparedToBackendMut<BE, Rg> + GetDistributionMut,
        O: GLWEPublicKeyToBackendRef<BE, Rg> + GetDistribution,
    {
        {
            let mut res = res.to_backend_mut();
            let other = other.to_backend_ref();
            assert!(
                res.data.cols_in() == other.data.cols_in(),
                "glwe_public_key_prepare: public key and prepared public key have different entry counts"
            );
            operand_degree(self.ring_degree().as_usize(), &[res.n(), other.n()]);
            assert_eq!(res.base2k(), other.base2k());
            assert_eq!(res.k(), other.k());
            assert_eq!(res.size(), other.size());

            self.vmp_pmat_prepare(&mut res.data, &other.data, scratch);
        }
        res.set_noise(other.to_backend_ref().noise());
        *res.dist_mut() = *other.dist();
    }

    fn gglwe_to_ggsw_key_prepare_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GGLWEInfos,
    {
        let n: usize = operand_degree(self.ring_degree().as_usize(), &[infos.n()]);
        let rank: usize = infos.rank_out().into();
        let dnum: usize = infos.dnum().into();
        let prepare: usize = self.vmp_pmat_prepare_tmp_bytes(dnum, rank, rank + 1, infos.size());
        if rank == 1 {
            return prepare;
        }
        BE::scratch_aligned(BE::mat_znx_bytes_of(n, dnum, rank, rank + 1, infos.size())) + prepare
    }

    fn gglwe_to_ggsw_key_prepare_reference<R, O>(&self, res: &mut R, tsk: &O, scratch: &mut ScratchArena<'_, BE>)
    where
        R: GGLWEToGGSWKeyPreparedToBackendMut<BE, Rg>,
        O: GGLWEToBackendRef<BE, Rg>,
    {
        let tsk = tsk.to_backend_ref();
        let noise = tsk.noise();
        {
            let mut res = res.to_backend_mut();
            let rank: usize = tsk.rank_out().into();
            let dnum: usize = tsk.dnum().into();
            assert!(
                tsk.rank_in().as_usize() == pairs(rank),
                "gglwe_to_ggsw_key_prepare: tsk is not a tensor key"
            );
            assert!(
                res.keys.len() == rank,
                "gglwe_to_ggsw_key_prepare: key count differs from the tensor key rank"
            );
            let n: usize = operand_degree(self.ring_degree().as_usize(), &[res.n(), tsk.n()]);
            assert!(
                res.base2k() == tsk.base2k(),
                "gglwe_to_ggsw_key_prepare: base2k differs from the tensor key's"
            );
            assert!(
                res.size() == tsk.size(),
                "gglwe_to_ggsw_key_prepare: limb count differs from the tensor key's"
            );
            assert!(
                res.dnum() == tsk.dnum(),
                "gglwe_to_ggsw_key_prepare: dnum differs from the tensor key's"
            );
            assert!(
                res.k_digit() == tsk.k_digit(),
                "gglwe_to_ggsw_key_prepare: k_digit differs from the tensor key's"
            );
            assert!(
                res.k_offset() == tsk.k_offset(),
                "gglwe_to_ggsw_key_prepare: row offsets differ"
            );
            let needed: usize = self.gglwe_to_ggsw_key_prepare_tmp_bytes_reference(&tsk);
            assert!(
                scratch.available() >= needed,
                "scratch.available(): {} < GGLWEToGGSWKeyPreparedFactory::gglwe_to_ggsw_key_prepare_tmp_bytes: {}",
                scratch.available(),
                needed
            );

            // At rank 1 the tensor key is key 0 itself.
            if rank == 1 {
                self.vmp_pmat_prepare(&mut res.keys[0].data, &tsk.data, scratch);
            } else {
                let (key, mut scratch_1) = scratch
                    .borrow()
                    .take_mat_znx_scratch::<Rg>(n, dnum, rank, rank + 1, tsk.size());
                let mut key = key.into_inner();
                for (i, res_i) in res.keys.iter_mut().enumerate() {
                    for row in 0..dnum {
                        for j in 0..rank {
                            let src = mat_znx_at_backend_ref_from_ref::<BE, Rg>(&tsk.data, row, pair_index(rank, i, j));
                            let mut dst = mat_znx_at_backend_mut_from_mut::<BE, Rg>(&mut key, row, j);
                            for col in 0..rank + 1 {
                                self.vec_znx_copy(&mut dst, col, &src, col);
                            }
                        }
                    }
                    self.vmp_pmat_prepare(
                        &mut res_i.data,
                        &mat_znx_backend_ref_from_mut::<BE, Rg>(&key),
                        &mut scratch_1.borrow(),
                    );
                }
            }
        }
        res.set_noise(noise);
    }
}
