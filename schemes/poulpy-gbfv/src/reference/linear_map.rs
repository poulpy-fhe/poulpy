//! The evaluation of GBFV linear maps, composed of core operations.
//!
//! A map is one core BSGS transform of integer constants, in Magma's schedule, whose rotations
//! include the automorphisms `X -> X^(-5^j)` and `X -> X^-1`. Each constant `c` is stored as
//! `c 2^-k_c` at the width `k_c` of the map, and every product is taken at the offset `k_c`,
//! which multiplies the ciphertext by `c` exactly, as a GBFV plaintext multiplication does.

use anyhow::{Result, ensure};
use dashu_int::{
    IBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    GLWELinearTransformationOps, LinearTransformationPrepared, ScratchArenaTakeGLWELinearTransformationBabySteps,
    api::GLWELinearTransformationBabyStepsBytesOf,
    layouts::{
        Base2K, GGLWEInfos, GGLWELayout, GLWEInfos, GLWEPlaintextLayout, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey,
        GetTensorKey, LWEInfos, LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep,
        TorusPrecision,
    },
};
use poulpy_hal::{
    api::CnvPVecAlloc,
    layouts::{Backend, Module, ScratchArena, galois_element},
};

use crate::layouts::{
    GBFVInfos, GBFVLinearMap, GBFVLinearMapPrepared, GBFVPlaintextAlloc, GBFVPlaintextOwned, SetGBFVInfos,
    coeffs::upload_coeffs,
    validation::{check_automorphism_key, check_linear_map_operands, check_scratch},
};

/// The width every constant of `map` is stored at for `base2k`: the smallest multiple of
/// `base2k` above the bit length of the widest constant plus its sign, so `|c| < 2^(k_c - 1)`
/// fits the balanced digits.
fn constant_width(map: &GBFVLinearMap, base2k: Base2K) -> TorusPrecision {
    let bits: usize = map
        .transform()
        .giant_steps
        .iter()
        .flat_map(|gs| gs.diagonals.iter())
        .flat_map(|d| d.plaintext.iter().map(|c| c.unsigned_abs().bit_len()))
        .max()
        .unwrap_or(0);
    TorusPrecision((bits + 1).next_multiple_of(base2k.as_usize()) as u32)
}

/// The layout of the constants of `map` at `base2k`.
fn constant_layout(map: &GBFVLinearMap, base2k: Base2K) -> GLWEPlaintextLayout {
    GLWEPlaintextLayout {
        n: map.n().into(),
        base2k,
        k: constant_width(map, base2k),
    }
}

/// Reference bodies of [`GBFVLinearMapImpl`](crate::oep::GBFVLinearMapImpl), which
/// [`impl_gbfv_linear_map_reference_full!`](crate::impl_gbfv_linear_map_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVLinearMapReference<BE: Backend<ZnxWord = i64>> {
    /// Scratch of [`Self::gbfv_linear_map_prepare_host_reference`]: core's preparation of one
    /// constant.
    fn gbfv_linear_map_prepare_host_tmp_bytes_reference(&self, map: &GBFVLinearMap, base2k: Base2K) -> usize
    where
        Module<BE>: GLWELinearTransformationOps<BE>;

    /// Uploads every constant of `map` at the width of the widest constant and prepares the
    /// transform with core's `glwe_linear_transformation_rhs_prepare`, on its schedule.
    fn gbfv_linear_map_prepare_host_reference(
        &self,
        map: &GBFVLinearMap,
        base2k: Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVLinearMapPrepared<BE>>
    where
        Module<BE>: GLWELinearTransformationOps<BE> + GBFVPlaintextAlloc<BE> + CnvPVecAlloc<BE>,
        GBFVPlaintextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>;

    /// Scratch of [`Self::gbfv_linear_map_apply_into_reference`]: the baby-step cache beside the
    /// larger of its preparation and core's evaluation.
    fn gbfv_linear_map_apply_tmp_bytes_reference<R, A, K>(
        &self,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearMapPrepared<BE>,
        key_infos: &K,
    ) -> usize
    where
        Module<BE>: GLWELinearTransformationOps<BE> + GLWELinearTransformationBabyStepsBytesOf<BE>,
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos;

    /// Writes the map of `a` into `dst`: core's preparation of the baby rotations into a cache
    /// from the arena, then core's evaluation of the transform into `dst` at the offset of the
    /// width of the constants. `dst` records the plaintext modulus of `a` and no noise estimate.
    /// Refuses, before writing, the operands
    /// [`GBFVLinearMapOps::gbfv_linear_map_apply_into`](crate::api::GBFVLinearMapOps::gbfv_linear_map_apply_into)
    /// documents.
    fn gbfv_linear_map_apply_into_reference<D, A, H>(
        &self,
        dst: &mut D,
        a: &A,
        map: &GBFVLinearMapPrepared<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Module<BE>: GLWELinearTransformationOps<BE> + GLWELinearTransformationBabyStepsBytesOf<BE>,
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<BE> + GetTensorKey<BE>;
}

impl<BE: Backend<ZnxWord = i64>> GBFVLinearMapReference<BE> for Module<BE> {
    fn gbfv_linear_map_prepare_host_tmp_bytes_reference(&self, map: &GBFVLinearMap, base2k: Base2K) -> usize
    where
        Module<BE>: GLWELinearTransformationOps<BE>,
    {
        let module: &Module<BE> = self;
        if base2k.as_usize() == 0 {
            return 0;
        }
        module.glwe_linear_transformation_rhs_prepare_tmp_bytes(&constant_layout(map, base2k))
    }

    fn gbfv_linear_map_prepare_host_reference(
        &self,
        map: &GBFVLinearMap,
        base2k: Base2K,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<GBFVLinearMapPrepared<BE>>
    where
        Module<BE>: GLWELinearTransformationOps<BE> + GBFVPlaintextAlloc<BE> + CnvPVecAlloc<BE>,
        GBFVPlaintextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
    {
        let module: &Module<BE> = self;
        const OP: &str = "gbfv_linear_map_prepare_host";
        ensure!(base2k.as_usize() > 0, "{OP}: base2k must be positive");
        check_scratch(
            OP,
            self.gbfv_linear_map_prepare_host_tmp_bytes_reference(map, base2k),
            scratch.available(),
        )?;
        let width: TorusPrecision = constant_width(map, base2k);
        let lt: &LinearTransformation<Vec<IBig>> = map.transform();
        let transform: LinearTransformationPrepared<BE> = {
            let staged: LinearTransformation<GBFVPlaintextOwned<BE>> = LinearTransformation {
                baby_steps: lt.baby_steps.clone(),
                giant_steps: lt
                    .giant_steps
                    .iter()
                    .map(|gs| LinearTransformationGiantStep {
                        rot: gs.rot,
                        diagonals: gs
                            .diagonals
                            .iter()
                            .map(|d| {
                                let mut pt: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(map.n().into(), base2k, width);
                                upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), &d.plaintext);
                                LinearTransformationDiagonal {
                                    baby: d.baby,
                                    plaintext: pt,
                                }
                            })
                            .collect(),
                    })
                    .collect(),
                rotations: lt.rotations,
            };
            let first: &GBFVPlaintextOwned<BE> = staged
                .first_diagonal_plaintext()
                .expect("a precomputed transform holds a diagonal");
            let mut prepared: LinearTransformationPrepared<BE> =
                LinearTransformationPrepared::<BE>::alloc_prepared_from_index(module, &staged.index(), first);
            module.glwe_linear_transformation_rhs_prepare(&mut prepared, &staged, scratch);
            prepared
        };
        Ok(GBFVLinearMapPrepared {
            n: map.n(),
            dim: map.dim(),
            modulus: map.modulus().clone(),
            base2k,
            width,
            transform,
        })
    }

    fn gbfv_linear_map_apply_tmp_bytes_reference<R, A, K>(
        &self,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearMapPrepared<BE>,
        key_infos: &K,
    ) -> usize
    where
        Module<BE>: GLWELinearTransformationOps<BE> + GLWELinearTransformationBabyStepsBytesOf<BE>,
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        let module: &Module<BE> = self;
        let plan = map.plan();
        let constants = GLWEPlaintextLayout {
            n: map.n().into(),
            base2k: map.base2k(),
            k: map.width(),
        };
        let cache: usize = module.glwe_linear_transformation_baby_steps_bytes_of(&plan, a_infos);
        let work: usize = module
            .glwe_linear_transformation_baby_steps_prepare_tmp_bytes(a_infos, &plan, key_infos)
            .max(module.glwe_linear_transformation_eval_tmp_bytes(res_infos, a_infos, &constants, &plan, key_infos, key_infos));
        BE::scratch_aligned(cache)
            .checked_add(work)
            .expect("gbfv linear map: scratch size overflows usize")
    }

    fn gbfv_linear_map_apply_into_reference<D, A, H>(
        &self,
        dst: &mut D,
        a: &A,
        map: &GBFVLinearMapPrepared<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Module<BE>: GLWELinearTransformationOps<BE> + GLWELinearTransformationBabyStepsBytesOf<BE>,
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        H: GetAutomorphismKey<BE> + GetTensorKey<BE>,
    {
        let module: &Module<BE> = self;
        const OP: &str = "gbfv_linear_map_apply_into";
        let recorded = check_linear_map_operands(OP, module.n(), &*dst, a, map)?.clone();
        // The keys core looks up: the baby rotations covering `a`, the giant ones covering `dst`.
        let mut key_layout: Option<GGLWELayout> = None;
        for (rotations, k) in [(map.baby_steps(), a.k()), (map.giant_steps(), dst.k())] {
            for r in rotations.into_iter().filter(|&r| r != 0) {
                let galois: i64 = galois_element(r, 2 * map.n() as i64);
                let layout: GGLWELayout = check_automorphism_key(OP, &*dst, keys, galois, k)?.gglwe_layout();
                key_layout = key_layout.max_by_key_size(layout);
            }
        }
        // Without an automorphism, no key is read: a nominal key covering `dst` sizes the query.
        let key_layout: GGLWELayout = key_layout.unwrap_or_else(|| nominal_key_layout(&*dst));
        let bytes: usize = self.gbfv_linear_map_apply_tmp_bytes_reference(&*dst, a, map, &key_layout);
        check_scratch(OP, bytes, scratch.available())?;

        let plan = map.plan();
        let (mut babies, mut rest) = scratch
            .borrow()
            .take_glwe_linear_transformation_baby_steps_scratch(module, &plan, a);
        module.glwe_linear_transformation_baby_steps_prepare(&mut babies, a, keys, &mut rest.borrow());
        module.glwe_linear_transformation_eval_into(map.width().as_usize(), dst, &babies, map.transform(), keys, &mut rest);
        dst.set_noise(None);
        dst.set_ptxt_mod(recorded);
        Ok(())
    }
}

/// A key layout covering `res_infos` at one digit per limb, of its rank: it sizes the query of
/// a map without automorphisms, which reads no key.
fn nominal_key_layout<R: GLWEInfos>(res_infos: &R) -> GGLWELayout {
    let k_digit: TorusPrecision = TorusPrecision(res_infos.base2k().as_usize() as u32);
    GGLWELayout {
        n: res_infos.n(),
        base2k: res_infos.base2k(),
        dnum: GGLWELayout::dnum_for_input(res_infos.k(), k_digit),
        k_aux: TorusPrecision(0),
        rank_in: res_infos.rank(),
        rank_out: res_infos.rank(),
        k_digit,
        k_offset: TorusPrecision(0),
        stride: 1,
    }
}

/// The wider of two optional key layouts, by the bytes their queries grow with.
trait MaxByKeySize {
    fn max_by_key_size(self, other: GGLWELayout) -> Self;
}

impl MaxByKeySize for Option<GGLWELayout> {
    fn max_by_key_size(self, other: GGLWELayout) -> Self {
        Some(match self {
            Some(layout) if (layout.dnum.as_usize(), layout.max_input_k()) >= (other.dnum.as_usize(), other.max_input_k()) => {
                layout
            }
            _ => other,
        })
    }
}
