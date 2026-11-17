//! The evaluation of GBFV linear maps, composed of core operations.
//!
//! A map is two core BSGS transforms of integer constants: [`GBFVLinearMapPrepared::plus`],
//! evaluated as is, and [`GBFVLinearMapPrepared::minus`], whose result takes the automorphism
//! `X -> X^-1` before the two are added. Both read the same baby rotations, so one cache of
//! them, prepared once from the ciphertext, serves both. Each constant `c` is stored as
//! `c 2^-k_c` at the width `k_c` of the map, and every product is taken at the offset `k_c`,
//! which multiplies the ciphertext by `c` exactly, as a GBFV plaintext multiplication does.

use anyhow::{Result, ensure};
use dashu_int::{
    IBig,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    GLWEAdd, GLWEAutomorphism, GLWELinearTransformationOps, GLWENormalize, LinearTransformationPrepared, ScratchArenaTakeGLWE,
    ScratchArenaTakeGLWELinearTransformationBabySteps,
    api::{GLWEBytesOf, GLWELinearTransformationBabyStepsBytesOf},
    layouts::{
        Base2K, GGLWEInfos, GGLWELayout, GLWEInfos, GLWEPlaintextLayout, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey,
        GetTensorKey, LWEInfos, LinearTransformation, LinearTransformationDiagonal, LinearTransformationGiantStep,
        TorusPrecision,
    },
};
use poulpy_hal::{
    api::{CnvPVecAlloc, ModuleN},
    layouts::{Backend, Module, ScratchArena},
};

use crate::layouts::{
    GBFVInfos, GBFVLinearMap, GBFVLinearMapPrepared, GBFVPlaintextAlloc, GBFVPlaintextOwned, SetGBFVInfos,
    coeffs::upload_coeffs,
    linear_map::five_pow,
    validation::{check_automorphism_key, check_automorphism_operands, check_scratch},
};

/// The width every constant of `map` is stored at for `base2k`: the smallest multiple of
/// `base2k` above the bit length of the widest constant plus its sign, so `|c| < 2^(k_c - 1)`
/// fits the balanced digits.
fn constant_width(map: &GBFVLinearMap, base2k: Base2K) -> TorusPrecision {
    let bits: usize = [map.plus(), map.minus()]
        .into_iter()
        .flatten()
        .flat_map(|lt| lt.giant_steps.iter().flat_map(|gs| gs.diagonals.iter()))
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

/// Scratch of [`gbfv_linear_map_prepare_host_reference`]: core's preparation of one constant.
pub(crate) fn gbfv_linear_map_prepare_host_tmp_bytes_reference<BE>(
    module: &Module<BE>,
    map: &GBFVLinearMap,
    base2k: Base2K,
) -> usize
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GLWELinearTransformationOps<BE>,
{
    if base2k.as_usize() == 0 {
        return 0;
    }
    module.glwe_linear_transformation_rhs_prepare_tmp_bytes(&constant_layout(map, base2k))
}

/// Uploads every constant of `map` at the width of [`constant_width`] and prepares both
/// transforms with core's `glwe_linear_transformation_rhs_prepare`, on the schedule of each.
pub(crate) fn gbfv_linear_map_prepare_host_reference<BE>(
    module: &Module<BE>,
    map: &GBFVLinearMap,
    base2k: Base2K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<GBFVLinearMapPrepared<BE>>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GLWELinearTransformationOps<BE> + GBFVPlaintextAlloc<BE> + CnvPVecAlloc<BE>,
    GBFVPlaintextOwned<BE>: GLWEToBackendMut<BE> + GLWEToBackendRef<BE>,
{
    const OP: &str = "gbfv_linear_map_prepare_host";
    ensure!(base2k.as_usize() > 0, "{OP}: base2k must be positive");
    check_scratch(
        OP,
        gbfv_linear_map_prepare_host_tmp_bytes_reference(module, map, base2k),
        scratch.available(),
    )?;
    let width: TorusPrecision = constant_width(map, base2k);
    let mut prepare = |lt: &LinearTransformation<Vec<IBig>>| -> LinearTransformationPrepared<BE> {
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
    let plus: Option<LinearTransformationPrepared<BE>> = map.plus().map(&mut prepare);
    let minus: Option<LinearTransformationPrepared<BE>> = map.minus().map(&mut prepare);
    Ok(GBFVLinearMapPrepared {
        n: map.n(),
        dim: map.dim(),
        modulus: map.modulus().clone(),
        base2k,
        width,
        plus,
        minus,
    })
}

/// Scratch of [`gbfv_linear_map_apply_into_reference`]: the baby-step cache and the result of
/// [`GBFVLinearMapPrepared::minus`] beside the larger of the cache's preparation, core's
/// evaluation, the automorphism `X -> X^-1` and the final normalization.
pub(crate) fn gbfv_linear_map_apply_tmp_bytes_reference<BE, R, A, K>(
    module: &Module<BE>,
    res_infos: &R,
    a_infos: &A,
    map: &GBFVLinearMapPrepared<BE>,
    key_infos: &K,
) -> usize
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GLWELinearTransformationOps<BE>
        + GLWELinearTransformationBabyStepsBytesOf<BE>
        + GLWEAutomorphism<BE>
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>,
    R: GLWEInfos,
    A: GLWEInfos,
    K: GGLWEInfos,
{
    let plan = map.baby_plan();
    let constants = GLWEPlaintextLayout {
        n: map.n().into(),
        base2k: map.base2k(),
        k: map.width(),
    };
    let cache: usize = module.glwe_linear_transformation_baby_steps_bytes_of(&plan, a_infos);
    let minus: usize = module.glwe_bytes_of_from_infos(res_infos);
    let work: usize = module
        .glwe_linear_transformation_baby_steps_prepare_tmp_bytes(a_infos, &plan, key_infos)
        .max(module.glwe_linear_transformation_eval_tmp_bytes(res_infos, a_infos, &constants, &plan, key_infos, key_infos))
        .max(module.glwe_automorphism_tmp_bytes(res_infos, res_infos, key_infos))
        .max(module.glwe_normalize_tmp_bytes());
    BE::scratch_aligned(cache)
        .checked_add(BE::scratch_aligned(minus))
        .and_then(|bytes| bytes.checked_add(work))
        .expect("gbfv linear map: scratch size overflows usize")
}

/// Writes the map of `a` into `dst`: core's preparation of the baby rotations of both
/// transforms into one cache from the arena, core's evaluation of [`GBFVLinearMapPrepared::plus`]
/// into `dst` at the offset of the width of the constants, and of
/// [`GBFVLinearMapPrepared::minus`] into an arena ciphertext of the layout of `dst`, which the core
/// `glwe_automorphism_assign` by `X -> X^-1` maps before the core `glwe_add_assign` adds it
/// to `dst`, then normalized. With only one transform, it is evaluated into `dst` directly.
/// `dst` records the plaintext modulus of `a` and no noise estimate. Refuses, before writing,
/// the operands [`GBFVLinearMapOps::gbfv_linear_map_apply_into`](crate::api::GBFVLinearMapOps::gbfv_linear_map_apply_into)
/// documents.
pub(crate) fn gbfv_linear_map_apply_into_reference<BE, D, A, H>(
    module: &Module<BE>,
    dst: &mut D,
    a: &A,
    map: &GBFVLinearMapPrepared<BE>,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: ModuleN
        + GLWELinearTransformationOps<BE>
        + GLWELinearTransformationBabyStepsBytesOf<BE>
        + GLWEAutomorphism<BE>
        + GLWEAdd<BE>
        + GLWENormalize<BE>
        + GLWEBytesOf<BE>,
    D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
    H: GetAutomorphismKey<BE> + GetTensorKey<BE>,
{
    const OP: &str = "gbfv_linear_map_apply_into";
    let recorded = check_automorphism_operands(OP, module.n(), &*dst, a, 1)?.clone();
    ensure!(map.base2k() == a.base2k(), "{OP}: linear map and ciphertext base2k differ");
    let ring_n: usize = a.n().as_usize();
    ensure!(
        ring_n.is_multiple_of(map.n()),
        "{OP}: the degree of the linear map does not divide the ciphertext degree"
    );
    for galois in map.galois_elements(ring_n) {
        check_automorphism_operands(OP, module.n(), &*dst, a, galois)?;
    }
    // The keys core looks up: the baby rotations covering `a`, the giant ones covering `dst`.
    let mut key_layout: Option<GGLWELayout> = None;
    for (rotations, k) in [(map.baby_steps(), a.k()), (map.giant_steps(), dst.k())] {
        for r in rotations.into_iter().filter(|&r| r != 0) {
            let layout: GGLWELayout = check_automorphism_key(OP, &*dst, keys, five_pow(r, ring_n), k)?.gglwe_layout();
            key_layout = key_layout.max_by_key_size(layout);
        }
    }
    let conjugation_key = match map.minus() {
        Some(_) => {
            let key = check_automorphism_key(OP, &*dst, keys, 2 * ring_n as i64 - 1, dst.k())?;
            key_layout = key_layout.max_by_key_size(key.gglwe_layout());
            Some(key)
        }
        None => None,
    };
    // Without an automorphism, no key is read: a nominal key covering `dst` sizes the query.
    let key_layout: GGLWELayout = key_layout.unwrap_or_else(|| nominal_key_layout(&*dst));
    let bytes: usize = gbfv_linear_map_apply_tmp_bytes_reference(module, &*dst, a, map, &key_layout);
    check_scratch(OP, bytes, scratch.available())?;

    let width: usize = map.width().as_usize();
    let plan = map.baby_plan();
    let (mut babies, mut rest) = scratch
        .borrow()
        .take_glwe_linear_transformation_baby_steps_scratch(module, &plan, a);
    module.glwe_linear_transformation_baby_steps_prepare(&mut babies, a, keys, &mut rest.borrow());
    match (map.plus(), map.minus()) {
        (Some(plus), None) => module.glwe_linear_transformation_eval_into(width, dst, &babies, plus, keys, &mut rest),
        (None, Some(minus)) => {
            module.glwe_linear_transformation_eval_into(width, dst, &babies, minus, keys, &mut rest.borrow());
            let key = conjugation_key.expect("the conjugation key of a minus transform is checked");
            module.glwe_automorphism_assign(dst, &key, &mut rest);
        }
        (Some(plus), Some(minus)) => {
            let (mut conjugated, mut rest) = rest.take_glwe_scratch(&dst.glwe_layout());
            module.glwe_linear_transformation_eval_into(width, &mut conjugated, &babies, minus, keys, &mut rest.borrow());
            let key = conjugation_key.expect("the conjugation key of a minus transform is checked");
            module.glwe_automorphism_assign(&mut conjugated, &key, &mut rest.borrow());
            module.glwe_linear_transformation_eval_into(width, dst, &babies, plus, keys, &mut rest.borrow());
            module.glwe_add_assign(dst, &conjugated);
            module.glwe_normalize_assign(dst, &mut rest);
        }
        (None, None) => unreachable!("a precomputed linear map holds a transform"),
    }
    dst.set_noise(None);
    dst.set_ptxt_mod(recorded);
    Ok(())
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
