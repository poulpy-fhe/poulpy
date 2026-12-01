//! The evaluation of GBFV linear transformations, composed of core operations.
//!
//! A map is one core BSGS transform of integer constants, in Magma's schedule, whose steps
//! include the automorphisms `X -> X^(-5^j)` and `X -> X^-1`. Each constant `c` is stored as
//! `c 2^-k_c` at the width `k_c` of the map, and every product is taken at the offset `k_c`,
//! which multiplies the ciphertext by `c` exactly, as a GBFV plaintext multiplication does.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{
    GLWELinearTransformationOps, ScratchArenaTakeGLWELinearTransformationBabySteps,
    api::{GLWELinearTransformationBabyStepsBytesOf, GLWEPlaintextBytesOf},
    layouts::{
        Base2K, GGLWEInfos, GGLWELayout, GLWEInfos, GLWEPlaintextLayout, GLWEToBackendMut, GetAutomorphismKey, GetTensorKey,
        LWEInfos, LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep, LinearTransformationPlan,
        galois_is_identity, galois_of_rotation,
    },
};
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Module, Ring, ScratchArena, Standard},
};

use crate::layouts::{
    GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVLinearTransformation, GBFVLinearTransformationPrepared,
    GBFVPlaintextViewMut, ScratchArenaTakeGBFVPlaintext,
    coeffs::upload_coeffs,
    linear_transformation_prepared::constant_layout,
    validation::{
        check_automorphism_key, check_linear_transformation_operands, check_linear_transformation_prepare_operands, check_scratch,
    },
};

/// Reference bodies of [`GBFVLinearTransformationImpl`](crate::oep::GBFVLinearTransformationImpl), which
/// [`impl_gbfv_linear_transformation_reference_full!`](crate::impl_gbfv_linear_transformation_reference_full)
/// forwards to; an override reproduces them bit for bit.
pub trait GBFVLinearTransformationReference<BE: Backend<ZnxWord = i64>>: ModuleN + Sized {
    /// Scratch of [`Self::gbfv_linear_transformation_prepare_host_reference`]: the staging
    /// plaintext of a constant beside core's preparation of it.
    fn gbfv_linear_transformation_prepare_host_tmp_bytes_reference(&self, map: &GBFVLinearTransformation, base2k: Base2K) -> usize
    where
        Self: GLWELinearTransformationOps<BE> + GLWEPlaintextBytesOf<BE>,
    {
        if base2k.as_usize() == 0 {
            return 0;
        }
        let constant: GLWEPlaintextLayout = constant_layout(map, base2k);
        BE::scratch_aligned(self.glwe_plaintext_bytes_of_from_infos(&constant))
            .checked_add(self.glwe_linear_transformation_rhs_prepare_tmp_bytes(&constant))
            .expect("gbfv linear transformation: scratch size overflows usize")
    }

    /// Uploads every constant of `map` at the width of `res`, one at a time into one staging
    /// plaintext from the arena, and prepares it into its slot of the transform of `res`,
    /// allocated on the schedule of `map`, with core's `glwe_linear_transformation_rhs_prepare`
    /// of a transformation of that one diagonal. Refuses, before writing, a `res` allocated for
    /// another map.
    fn gbfv_linear_transformation_prepare_host_reference(
        &self,
        res: &mut GBFVLinearTransformationPrepared<BE>,
        map: &GBFVLinearTransformation,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: GLWELinearTransformationOps<BE> + GLWEPlaintextBytesOf<BE>,
    {
        const OP: &str = "gbfv_linear_transformation_prepare_host";
        let base2k: Base2K = res.base2k();
        check_linear_transformation_prepare_operands(OP, &*res, map)?;
        check_scratch(
            OP,
            self.gbfv_linear_transformation_prepare_host_tmp_bytes_reference(map, base2k),
            scratch.available(),
        )?;
        let lt: &LinearTransformation<Vec<IBig>> = map.transform();
        let (staged, mut rest) = scratch
            .borrow()
            .take_gbfv_plaintext_scratch(map.n().into(), base2k, res.width());
        let mut one: LinearTransformation<GBFVPlaintextViewMut<'_, BE>> = LinearTransformation {
            baby_galois: Vec::with_capacity(2),
            giant_steps: vec![LinearTransformationGiantStep {
                galois: galois_of_rotation(0),
                diagonals: vec![LinearTransformationDiagonal {
                    baby_galois: galois_of_rotation(0),
                    plaintext: staged,
                }],
            }],
            rotations: lt.rotations,
        };
        for gs in &lt.giant_steps {
            for d in &gs.diagonals {
                one.baby_galois.clear();
                one.baby_galois.push(galois_of_rotation(0));
                if !galois_is_identity(d.baby_galois) {
                    one.baby_galois.push(d.baby_galois);
                }
                let step: &mut LinearTransformationGiantStep<GBFVPlaintextViewMut<'_, BE>> = &mut one.giant_steps[0];
                step.galois = gs.galois;
                step.diagonals[0].baby_galois = d.baby_galois;
                upload_coeffs::<BE>(
                    &mut GLWEToBackendMut::<BE>::to_backend_mut(&mut step.diagonals[0].plaintext),
                    &d.plaintext,
                );
                self.glwe_linear_transformation_rhs_prepare(&mut res.transform, &one, &mut rest.borrow());
            }
        }
        Ok(())
    }

    /// Scratch of [`Self::gbfv_linear_transformation_eval_reference`] with automorphism keys of the
    /// layout of `key_infos`: the baby-step cache beside the larger of its preparation and core's
    /// evaluation. The evaluation checks its arena against the largest of this query over the
    /// layouts of the keys it reads.
    fn gbfv_linear_transformation_eval_tmp_bytes_reference<R, A, K>(
        &self,
        res_infos: &R,
        a_infos: &A,
        map: &GBFVLinearTransformationPrepared<BE>,
        key_infos: &K,
    ) -> usize
    where
        Self: GLWELinearTransformationOps<BE> + GLWELinearTransformationBabyStepsBytesOf<BE>,
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        let plan: &LinearTransformationPlan = map.plan();
        let constants = GLWEPlaintextLayout {
            n: map.n().into(),
            base2k: map.base2k(),
            k: map.width(),
        };
        let cache: usize = self.glwe_linear_transformation_baby_steps_bytes_of(plan, a_infos);
        let work: usize = self
            .glwe_linear_transformation_baby_steps_prepare_tmp_bytes(a_infos, plan, key_infos)
            .max(self.glwe_linear_transformation_eval_tmp_bytes(res_infos, a_infos, &constants, plan, key_infos, key_infos));
        BE::scratch_aligned(cache)
            .checked_add(work)
            .expect("gbfv linear transformation: scratch size overflows usize")
    }

    /// Writes the map of `a` into `res`: core's preparation of the baby steps into a cache
    /// from the arena, then core's evaluation of the transform into `res` at the offset of the
    /// width of the constants. `res` records the plaintext modulus of `a` and no noise estimate.
    /// Refuses, before writing, the operands
    /// [`GBFVLinearTransformationOps::gbfv_linear_transformation_eval`](crate::api::GBFVLinearTransformationOps::gbfv_linear_transformation_eval)
    /// documents.
    fn gbfv_linear_transformation_eval_reference<D, A, H>(
        &self,
        res: &mut D,
        a: &A,
        map: &GBFVLinearTransformationPrepared<BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: GLWELinearTransformationOps<BE> + GLWELinearTransformationBabyStepsBytesOf<BE>,
        D: GBFVCiphertextToBackendMut<BE>,
        A: GBFVCiphertextToBackendRef<BE>,
        H: GetAutomorphismKey<BE> + GetTensorKey<BE>,
    {
        const OP: &str = "gbfv_linear_transformation_eval";
        let recorded = check_linear_transformation_operands(OP, self.n(), &*res, a, map)?.clone();
        // The keys core looks up, the baby steps covering `a` and the giant ones covering `res`: the
        // arena covers the query at the layout of each, as the query is not monotone in the layout.
        let plan: &LinearTransformationPlan = map.plan();
        let order: i64 = Standard::CYCLOTOMIC_ORDER_FACTOR * a.n().as_usize() as i64;
        let babies: Vec<i64> = plan.rotations.galois_elements(plan.baby_galois.iter().copied(), [], order);
        let giants: Vec<i64> = plan.rotations.galois_elements([], plan.giant_galois.iter().copied(), order);
        let mut bytes: Option<usize> = None;
        let mut sized: Option<GGLWELayout> = None;
        for (steps, k) in [(babies, a.k()), (giants, res.k())] {
            for galois in steps {
                let layout: GGLWELayout = check_automorphism_key(OP, &*res, keys, galois, k)?.gglwe_layout();
                if sized != Some(layout) {
                    let query: usize = self.gbfv_linear_transformation_eval_tmp_bytes_reference(&*res, a, map, &layout);
                    bytes = Some(bytes.map_or(query, |bytes| bytes.max(query)));
                    sized = Some(layout);
                }
            }
        }
        // Without an automorphism, no key is read.
        let bytes: usize = bytes.unwrap_or_else(|| {
            self.gbfv_linear_transformation_eval_tmp_bytes_reference(&*res, a, map, &GGLWELayout::covering(&*res))
        });
        check_scratch(OP, bytes, scratch.available())?;

        let (mut babies, mut rest) = scratch
            .borrow()
            .take_glwe_linear_transformation_baby_steps_scratch(self, plan, a);
        self.glwe_linear_transformation_baby_steps_prepare(&mut babies, a, keys, &mut rest.borrow());
        self.glwe_linear_transformation_eval_into(map.width().as_usize(), res, &babies, map.transform(), keys, &mut rest);
        res.set_noise(None);
        res.set_ptxt_mod(recorded);
        Ok(())
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVLinearTransformationReference<BE> for Module<BE> {}
