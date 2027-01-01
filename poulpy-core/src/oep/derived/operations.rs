//! Core-derived arithmetic built from backend-selected core operations.

use crate::MAX_MONOMIAL_SUM_TERMS;
use crate::layouts::operand_degree;
use crate::layouts::{
    GGSWAtViewMut, GGSWAtViewRef, GGSWInfos, GGSWToBackendMut, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, GLWEViewRef,
    IntPolyInfos, LWEInfos,
};
use crate::{ScratchArenaTakeGLWE, api::GLWEBytesOf};
use arrayvec::ArrayVec;
use poulpy_hal::layouts::{CnvPVecLBackendRef, CnvPVecRBackendRef, Module, Ring, ScratchArena, Standard, VecZnxDftBackendMut};

pub(crate) fn ggsw_rotate_tmp_bytes_derived<BE: crate::oep::GLWERotateImpl>(module: &Module<BE>) -> usize {
    BE::glwe_rotate_tmp_bytes(module)
}

pub(crate) fn ggsw_rotate_derived<BE: crate::oep::GLWERotateImpl, R, A>(module: &Module<BE>, k: i64, res: &mut R, a: &A)
where
    R: crate::layouts::GGSWToBackendMut<BE> + GGSWAtViewMut<BE> + GGSWInfos,
    A: crate::layouts::GGSWToBackendRef<BE> + GGSWAtViewRef<BE> + GGSWInfos,
{
    assert!(res.dnum() <= a.dnum());
    assert_eq!(res.k_digit(), a.k_digit());
    assert_eq!(res.rank(), a.rank());
    let rows: usize = res.dnum().into();
    let cols: usize = (res.rank() + 1).into();

    for row in 0..rows {
        for col in 0..cols {
            let mut res_at = res.at_view_mut(row, col);
            let a_at = a.at_view(row, col);
            BE::glwe_rotate(module, k, &mut res_at, &a_at);
        }
    }
}

pub(crate) fn ggsw_rotate_assign_derived<BE: crate::oep::GLWERotateImpl, R>(
    module: &Module<BE>,
    k: i64,
    res: &mut R,
    scratch: &mut ScratchArena<'_, BE>,
) where
    R: GGSWToBackendMut<BE> + GGSWInfos,
{
    let mut res = res.to_backend_mut();
    assert!(
        scratch.available() >= BE::glwe_rotate_tmp_bytes(module),
        "scratch.available(): {} < GGSWRotate::ggsw_rotate_tmp_bytes: {}",
        scratch.available(),
        BE::glwe_rotate_tmp_bytes(module)
    );

    let rows: usize = res.dnum().into();
    let cols: usize = (res.rank() + 1).into();

    for row in 0..rows {
        for col in 0..cols {
            let mut scratch_iter = scratch.borrow();
            let mut res_at = res.at_view_mut(row, col);
            BE::glwe_rotate_assign(module, k, &mut res_at, &mut scratch_iter);
        }
    }
}

/// Default query of [`GLWEMulMonomialSumImpl::glwe_mul_monomial_sum`](crate::oep::GLWEMulMonomialSumImpl::glwe_mul_monomial_sum), which
/// an override that falls back to it can report.
#[doc(hidden)]
pub fn glwe_mul_monomial_sum_tmp_bytes_derived<BE, R, A, B>(module: &Module<BE>, res: &R, a: &A, b: &B, terms: usize) -> usize
where
    BE: crate::oep::GLWERotateImpl + crate::oep::GLWEMulPlainImpl + crate::oep::GLWENormalizeImpl,
    R: GLWEInfos,
    A: GLWEInfos,
    B: IntPolyInfos + GLWEInfos,
{
    assert!(
        (1..=MAX_MONOMIAL_SUM_TERMS).contains(&terms),
        "glwe_mul_monomial_sum: expected 1 to {MAX_MONOMIAL_SUM_TERMS} terms"
    );
    let copy = BE::scratch_aligned(module.glwe_bytes_of_from_infos(a));
    let sum = BE::glwe_mul_plain_sum_tmp_bytes(module, res, a, b).max(BE::glwe_normalize_tmp_bytes(module));
    (terms + 1)
        .checked_mul(copy)
        .and_then(|copies| copies.checked_add(sum))
        .expect("glwe_mul_monomial_sum: scratch size overflows usize")
}

/// Default body of [`GLWEMulMonomialSumImpl::glwe_mul_monomial_sum`](crate::oep::GLWEMulMonomialSumImpl::glwe_mul_monomial_sum), which
/// an override can fall back to.
#[doc(hidden)]
pub fn glwe_mul_monomial_sum_derived<BE, R, A, B>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut R,
    a: &A,
    exponents: &[usize],
    b: &[&B],
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: crate::oep::GLWERotateImpl + crate::oep::GLWEMulPlainImpl + crate::oep::GLWENormalizeImpl,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
    B: GLWEToBackendRef<BE> + IntPolyInfos + GLWEInfos,
{
    crate::layouts::assert_glwe_mul_monomial_sum(module, res, a, exponents, b);
    let widest = b.iter().max_by_key(|b| b.encoded_k()).expect("one term at least");
    assert!(
        scratch.available() >= glwe_mul_monomial_sum_tmp_bytes_derived::<BE, _, _, _>(module, res, a, *widest, b.len()),
        "glwe_mul_monomial_sum: scratch below its query"
    );
    let (mut normalized, mut rest) = scratch.borrow().take_glwe_scratch(a);
    let a = if a.is_canonical() {
        a.to_backend_ref()
    } else {
        BE::glwe_normalize(module, &mut normalized, a, &mut rest.borrow());
        normalized.to_backend_ref()
    };
    let two_n = 2 * a.n().as_usize();
    let mut rotations = ArrayVec::<_, MAX_MONOMIAL_SUM_TERMS>::new();
    for &exponent in exponents {
        let power = exponent % two_n;
        if power == 0 {
            rotations.push(None);
        } else {
            let (mut rotated, next) = rest.take_glwe_scratch(&a);
            BE::glwe_rotate(module, power as i64, &mut rotated, &&a);
            rotations.push(Some(rotated));
            rest = next;
        }
    }
    let operands: ArrayVec<GLWEViewRef<'_, BE>, MAX_MONOMIAL_SUM_TERMS> = rotations
        .iter()
        .map(|rotation| {
            GLWEViewRef::from_inner(match rotation {
                Some(rotated) => rotated.to_backend_ref(),
                None => crate::layouts::glwe_backend_ref_from_ref::<BE, Standard>(&a),
            })
        })
        .collect();
    let refs: ArrayVec<_, MAX_MONOMIAL_SUM_TERMS> = operands.iter().collect();
    let offsets = [cnv_offset; MAX_MONOMIAL_SUM_TERMS];
    BE::glwe_mul_plain_sum(module, res, &refs, b, &offsets[..b.len()], &mut rest);
}

/// `res = a - res`, with a rank-zero operand affecting the body only.
/// The old ciphertext's mask is negated as part of negating the whole GLWE.
pub(crate) fn glwe_sub_negate_assign_derived<BE, R, A, Rg: Ring>(module: &Module<BE>, res: &mut R, a: &A)
where
    BE: crate::oep::GLWESubImpl<Rg>,
    R: GLWEToBackendMut<BE, Rg>,
    A: GLWEToBackendRef<BE, Rg>,
{
    {
        let res = res.to_backend_ref();
        let a = a.to_backend_ref();
        operand_degree(module.n(), &[res.n(), a.n()]);
        assert_eq!(res.base2k(), a.base2k());
        assert!(res.rank() == a.rank() || a.rank() == 0);
    }
    BE::glwe_negate_assign(module, res);
    BE::glwe_add_assign(module, res, a);
}

pub(crate) fn glwe_square_columns_derived<BE: crate::oep::GLWETensoringImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    cnv_offset_hi: usize,
    diag: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    cross: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    left: &CnvPVecLBackendRef<'_, BE, Rg>,
    right: &CnvPVecRBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) {
    BE::glwe_mul_columns(module, cnv_offset_hi, diag, cross, left, right, scratch)
}

mod trace {
    //! GLWE trace over a window of levels, summed or normalized.
    //!
    //! Level `0` applies the conjugation, on the standard ring only, and level `i >= 1` the rotation by `2^(i-1)`
    //! slots, up to the level of the rotation by half the slots: a full trace ends at `log2(n)` on the standard ring and
    //! at `log2(n) + 1` on the conjugate-invariant ring. Each visited level adds its Galois conjugate to the ciphertext,
    //! `x <- x + phi(x)`, the automorphism reading `x` through a normalized copy and leaving the sum canonical.
    //! Normalized, `x` is first right-shifted by one bit with the core right-shift's rounding, so the message action is
    //! the average of the visited conjugates; summed, it is their sum. `reverse` visits the levels from the last down
    //! to the first, each by its inverse Galois element: the replicate.
    //!
    //! An empty window copies the input at the destination's layout out of place and leaves it unchanged in place;
    //! neither path needs an automorphism key. Automorphism keys are indexed by the Galois elements
    //! [`GLWETrace::glwe_trace_galois_elements`](crate::api::GLWETrace::glwe_trace_galois_elements) returns.
    use std::ops::Range;

    use crate::layouts::{operand_degree, operand_galois_element};

    use crate::api::GLWEBytesOf;
    use poulpy_hal::{
        api::ModuleLogN,
        layouts::{Backend, CyclotomicOrder, GaloisElement, Ring, ScratchArena, Standard},
    };

    use crate::{
        GLWEAutomorphism, GLWECopy, GLWENormalize, GLWEShift, GLWETrace, ScratchArenaTakeGLWE,
        layouts::{Degree, GGLWEInfos, GLWEInfos, GLWELayout, GLWEToBackendMut, GLWEToBackendRef, GetAutomorphismKey, LWEInfos},
    };

    /// The full trace of a degree-`n` operand: the conjugation first, on the standard ring only since the
    /// conjugate-invariant ring is fixed by it, then one level per doubling rotation up to half the slots.
    fn ring_levels<Rg: Ring>(n: usize) -> Range<usize> {
        let first = usize::from(Rg::CYCLOTOMIC_ORDER_FACTOR != Standard::CYCLOTOMIC_ORDER_FACTOR);
        first..(Rg::CYCLOTOMIC_ORDER_FACTOR as usize * n).ilog2() as usize - 1
    }

    /// # Panics
    ///
    /// Before any write, unless `levels` lies within the trace of a degree-`n` operand.
    fn assert_levels<Rg: Ring>(n: usize, levels: &Range<usize>) {
        let trace = ring_levels::<Rg>(n);
        assert!(
            levels.start <= levels.end && levels.end <= trace.end,
            "trace: levels outside the ring's trace"
        );
        assert!(
            levels.is_empty() || levels.start >= trace.start,
            "trace: the conjugate-invariant ring has no conjugation level"
        );
    }

    /// The Galois elements a trace of a degree-`n` operand visits over `levels`, in order.
    pub(super) fn trace_rotations<Rg: Ring>(
        n: usize,
        levels: Range<usize>,
        reverse: bool,
    ) -> impl Iterator<Item = i64> + use<Rg> {
        let slots = Rg::CYCLOTOMIC_ORDER_FACTOR * n as i64 / 4;
        (0..levels.len()).map(move |t| {
            let level = if reverse { levels.end - 1 - t } else { levels.start + t };
            if level == 0 {
                return -1;
            }
            let rotation = 1i64 << (level - 1);
            operand_galois_element::<Rg>(n, if reverse { slots - rotation } else { rotation })
        })
    }

    fn trace_assign_internal<M, H, R, BE: Backend, Rg: Ring>(
        module: &M,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        M: GLWEBytesOf<BE>
            + ModuleLogN
            + GaloisElement
            + GLWEAutomorphism<BE, Rg>
            + GLWEShift<BE, Rg>
            + GLWECopy<BE, Rg>
            + CyclotomicOrder
            + GLWENormalize<BE, Rg>
            + GLWETrace<BE, Rg>,
        H: GetAutomorphismKey<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    {
        operand_degree(module.n(), &[res.n()]);
        let n = res.n().as_usize();
        assert_levels::<Rg>(n, &levels);
        // Keys may differ per rotation, so the radix and the scratch bound are read
        // off the first one the source resolves, as on any path sized from a single
        // key layout.
        let Some(first) = trace_rotations::<Rg>(n, levels.clone(), reverse).next() else {
            return;
        };
        let ksk_infos = keys
            .get_automorphism_key(first, res.k())
            .unwrap_or_else(|e| panic!("trace rotation {first}: {e}"));
        operand_degree(module.n(), &[ksk_infos.n()]);
        assert_eq!(ksk_infos.rank_in(), res.rank());
        assert_eq!(ksk_infos.rank_out(), res.rank());
        assert!(
            scratch.available() >= glwe_trace_assign_tmp_bytes_derived::<BE, _, _, _, Rg>(module, res, &ksk_infos),
            "scratch.available(): {} < GLWETrace::glwe_trace_assign_tmp_bytes: {}",
            scratch.available(),
            glwe_trace_assign_tmp_bytes_derived::<BE, _, _, _, Rg>(module, res, &ksk_infos)
        );

        if res.base2k() != ksk_infos.base2k() {
            let res_conv_layout = GLWELayout {
                n: res.n(),
                base2k: ksk_infos.base2k(),
                k: res.k(),
                rank: res.rank(),
            };
            let scratch_local = scratch.borrow();
            let (mut res_conv, scratch_1) = scratch_local.take_glwe_scratch(&res_conv_layout);
            let mut scratch_1 = scratch_1;

            scratch_1 = scratch_1.apply_mut(|scratch| {
                module.glwe_normalize(&mut res_conv, res, scratch);
            });

            scratch_1 = scratch_1.apply_mut(|scratch| {
                module.glwe_trace_assign(&mut res_conv, levels, reverse, normalize, keys, scratch);
            });

            scratch_1.apply_mut(|scratch| {
                module.glwe_normalize(res, &res_conv, scratch);
            });
            return;
        }

        for p in trace_rotations::<Rg>(n, levels, reverse) {
            if normalize {
                module.glwe_rsh_assign(1, res, scratch);
            }
            let key = keys
                .get_automorphism_key(p, res.k())
                .unwrap_or_else(|e| panic!("trace rotation {p}: {e}"));
            module.glwe_automorphism_add_assign(res, &key, scratch);
        }
    }

    pub(crate) fn glwe_trace_assign_tmp_bytes_derived<BE, M, A, K, Rg: Ring>(module: &M, a_infos: &A, key_infos: &K) -> usize
    where
        BE: Backend,
        M: GLWEBytesOf<BE>
            + GLWETrace<BE, Rg>
            + ModuleLogN
            + GaloisElement
            + GLWEAutomorphism<BE, Rg>
            + GLWEShift<BE, Rg>
            + GLWECopy<BE, Rg>
            + CyclotomicOrder
            + GLWENormalize<BE, Rg>,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        operand_degree(module.n(), &[a_infos.n(), key_infos.n()]);

        if a_infos.base2k() != key_infos.base2k() {
            let a_conv_infos: GLWELayout = GLWELayout {
                n: a_infos.n(),
                base2k: key_infos.base2k(),
                k: a_infos.k(),
                rank: a_infos.rank(),
            };
            let lvl_0: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&a_conv_infos));
            let lvl_1: usize = module
                .glwe_normalize_tmp_bytes()
                .max(module.glwe_trace_assign_tmp_bytes(&a_conv_infos, key_infos));
            return lvl_0 + lvl_1;
        }

        module
            .glwe_shift_tmp_bytes(a_infos.size())
            .max(module.glwe_automorphism_tmp_bytes(a_infos, a_infos, key_infos))
    }

    pub(crate) fn glwe_trace_galois_elements_derived<M, Rg: Ring>(
        module: &M,
        n: Degree,
        levels: Range<usize>,
        reverse: bool,
    ) -> Vec<i64>
    where
        M: GaloisElement,
    {
        let n = operand_degree(module.n(), &[n]);
        assert_levels::<Rg>(n, &levels);
        trace_rotations::<Rg>(n, levels, reverse).collect()
    }

    pub(crate) fn glwe_trace_tmp_bytes_derived<BE, M, R, A, K, Rg: Ring>(
        module: &M,
        res_infos: &R,
        a_infos: &A,
        key_infos: &K,
    ) -> usize
    where
        BE: Backend,
        M: GLWEBytesOf<BE>
            + GLWETrace<BE, Rg>
            + ModuleLogN
            + GaloisElement
            + GLWEAutomorphism<BE, Rg>
            + GLWEShift<BE, Rg>
            + GLWECopy<BE, Rg>
            + CyclotomicOrder
            + GLWENormalize<BE, Rg>,
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        operand_degree(module.n(), &[res_infos.n(), a_infos.n(), key_infos.n()]);

        let tmp_infos: GLWELayout = GLWELayout {
            n: res_infos.n(),
            base2k: key_infos.base2k(),
            k: a_infos.k().max(res_infos.k()),
            rank: res_infos.rank(),
        };
        let lvl_0: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&tmp_infos));
        let lvl_1 = module.glwe_copy_tmp_bytes(&tmp_infos, a_infos);
        let lvl_2: usize = module.glwe_trace_assign_tmp_bytes(&tmp_infos, key_infos);
        let lvl_3 = module.glwe_copy_tmp_bytes(res_infos, &tmp_infos);

        // An empty trace copies directly without consulting a key; a backend's
        // direct-copy scratch requirement may differ from the two-stage path.
        (lvl_0 + lvl_1.max(lvl_2).max(lvl_3)).max(module.glwe_copy_tmp_bytes(res_infos, a_infos))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the trace's operands, levels, direction and normalization, keys and scratch"
    )]
    pub(crate) fn glwe_trace_derived<BE, M, R, A, H, Rg: Ring>(
        module: &M,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        a: &A,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        M: GLWEBytesOf<BE>
            + GLWETrace<BE, Rg>
            + ModuleLogN
            + GaloisElement
            + GLWEAutomorphism<BE, Rg>
            + GLWEShift<BE, Rg>
            + GLWECopy<BE, Rg>
            + CyclotomicOrder
            + GLWENormalize<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        A: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        H: GetAutomorphismKey<BE, Rg>,
    {
        operand_degree(module.n(), &[res.n(), a.n()]);
        let n = res.n().as_usize();
        assert_levels::<Rg>(n, &levels);
        let Some(first) = trace_rotations::<Rg>(n, levels.clone(), reverse).next() else {
            module.glwe_copy(res, a, scratch);
            res.set_noise(None);
            return;
        };
        let atk_layout = keys
            .get_automorphism_key(first, a.k().max(res.k()))
            .unwrap_or_else(|e| panic!("trace rotation {first}: {e}"));
        assert!(
            scratch.available() >= glwe_trace_tmp_bytes_derived::<BE, _, _, _, _, Rg>(module, res, a, &atk_layout),
            "scratch.available(): {} < GLWETrace::glwe_trace_tmp_bytes: {}",
            scratch.available(),
            glwe_trace_tmp_bytes_derived::<BE, _, _, _, _, Rg>(module, res, a, &atk_layout)
        );

        let scratch_local = scratch.borrow();
        let (mut tmp, scratch_1) = scratch_local.take_glwe_scratch(&GLWELayout {
            n: res.n(),
            base2k: atk_layout.base2k(),
            k: a.k().max(res.k()),
            rank: res.rank(),
        });
        let mut scratch_1 = scratch_1;

        module.glwe_copy(&mut tmp, a, &mut scratch_1);

        {
            scratch_1 = scratch_1.apply_mut(|scratch| {
                module.glwe_trace_assign(&mut tmp, levels, reverse, normalize, keys, scratch);
            });
        }

        module.glwe_copy(res, &tmp, &mut scratch_1);
    }

    pub(crate) fn glwe_trace_assign_derived<BE, M, R, H, Rg: Ring>(
        module: &M,
        res: &mut R,
        levels: Range<usize>,
        reverse: bool,
        normalize: bool,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        M: GLWEBytesOf<BE>
            + GLWETrace<BE, Rg>
            + ModuleLogN
            + GaloisElement
            + GLWEAutomorphism<BE, Rg>
            + GLWEShift<BE, Rg>
            + GLWECopy<BE, Rg>
            + CyclotomicOrder
            + GLWENormalize<BE, Rg>,
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        H: GetAutomorphismKey<BE, Rg>,
    {
        trace_assign_internal::<M, H, _, BE, Rg>(module, res, levels, reverse, normalize, keys, scratch);
        res.set_noise(None);
    }
}

pub(crate) use trace::{
    glwe_trace_assign_derived, glwe_trace_assign_tmp_bytes_derived, glwe_trace_derived, glwe_trace_galois_elements_derived,
    glwe_trace_tmp_bytes_derived,
};

mod packing {
    //! GLWE coefficient packing through a binary merge tree and normalized trace.
    //!
    //! Input indices identify positions in the degree-`N` output ring. The map must
    //! be nonempty, `log_gap_out <= log2(N)`, and every index must be below `N` and
    //! divisible by `2^log_gap_out`. All inputs must share the same degree, radix,
    //! precision and rank. These conditions are checked before input or destination
    //! mutation. The input ciphertexts are consumed by valid calls.
    use crate::layouts::operand_degree;

    use crate::api::GLWEBytesOf;
    use std::collections::HashMap;

    use poulpy_hal::{
        api::ModuleLogN,
        layouts::{Backend, GaloisElement, ScratchArena, Standard},
    };

    use crate::{
        GLWEAdd, GLWEAutomorphism, GLWENormalize, GLWERotate, GLWEShift, GLWESub, GLWETrace, ScratchArenaTakeGLWE,
        layouts::{Degree, GGLWEInfos, GLWEInfos, GLWEToBackendMut, GetAutomorphismKey, LWEInfos},
    };

    #[allow(clippy::too_many_arguments)]
    fn pack_internal<M, A, H, BE: Backend>(
        module: &M,
        a: Option<&mut A>,
        b: Option<&mut A>,
        i: usize,
        p: i64,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        M: GLWEBytesOf<BE>
            + GLWEAutomorphism<BE>
            + GLWERotate<BE>
            + GLWESub<BE>
            + GLWEShift<BE>
            + GLWEAdd<BE>
            + GLWENormalize<BE>
            + ?Sized,
        A: GLWEToBackendMut<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>,
    {
        // Goal is to evaluate: a = a + b*X^t + phi(a - b*X^t))
        // We also use the identity: AUTO(a * X^t, g) = -X^t * AUTO(a, g)
        // where t = 2^(log_n - i - 1) and g = 5^{2^(i - 1)}
        if let Some(a) = a {
            let t: i64 = 1 << (a.n().log2() - i - 1);

            if let Some(b) = b {
                let a_layout = a.glwe_layout();
                let (mut tmp_b, mut scratch_1) = scratch.borrow().take_glwe_scratch(&a_layout);
                module.glwe_rotate_assign(-t, a, &mut scratch_1);
                module.glwe_sub(&mut tmp_b, a, b);
                module.glwe_rsh_assign(1, &mut tmp_b, &mut scratch_1);
                module.glwe_add_assign(a, b);
                module.glwe_rsh_assign(1, a, &mut scratch_1);
                let key = keys
                    .get_automorphism_key(p, tmp_b.k())
                    .unwrap_or_else(|e| panic!("pack rotation {p}: {e}"));
                module.glwe_automorphism_assign(&mut tmp_b, &key, &mut scratch_1);
                module.glwe_sub_assign(a, &tmp_b);
                module.glwe_normalize_assign(a, &mut scratch_1);
                module.glwe_rotate_assign(t, a, &mut scratch_1);
            } else {
                module.glwe_rsh_assign(1, a, scratch);
                let key = keys
                    .get_automorphism_key(p, a.k())
                    .unwrap_or_else(|e| panic!("pack rotation {p}: {e}"));
                module.glwe_automorphism_add_assign(a, &key, scratch)
            }
        } else if let Some(b) = b {
            let t: i64 = 1 << (b.n().log2() - i - 1);

            let b_layout = b.glwe_layout();
            let (mut tmp_b, mut scratch_1) = scratch.borrow().take_glwe_scratch(&b_layout);
            module.glwe_rotate(t, &mut tmp_b, b);
            module.glwe_rsh_assign(1, &mut tmp_b, &mut scratch_1);
            let key = keys
                .get_automorphism_key(p, tmp_b.k())
                .unwrap_or_else(|e| panic!("pack rotation {p}: {e}"));
            module.glwe_automorphism_sub_negate(b, &tmp_b, &key, &mut scratch_1)
        }
    }

    pub(crate) fn glwe_pack_galois_elements_derived<BE, M>(module: &M, n: Degree) -> Vec<i64>
    where
        BE: Backend,
        M: GLWETrace<BE>,
    {
        module.glwe_trace_galois_elements(n, 0..n.log2(), false)
    }

    pub(crate) fn glwe_pack_tmp_bytes_derived<BE, M, R, A, K>(module: &M, res: &R, a: &A, key: &K) -> usize
    where
        BE: Backend,
        M: GLWEBytesOf<BE>
            + GLWEAutomorphism<BE>
            + ModuleLogN
            + GLWERotate<BE>
            + GLWEShift<BE>
            + GLWENormalize<BE>
            + GLWETrace<BE>,
        R: GLWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
    {
        operand_degree(module.n(), &[res.n(), a.n(), key.n()]);

        // Every merge-tree operation runs on the inputs, not on the destination:
        // the accumulator stays at the input layout until the closing trace.
        let lvl_0: usize = BE::scratch_aligned(module.glwe_bytes_of_from_infos(a));
        let lvl_1: usize = module
            .glwe_rotate_tmp_bytes()
            .max(module.glwe_shift_tmp_bytes(a.size()))
            .max(module.glwe_normalize_tmp_bytes())
            .max(module.glwe_automorphism_tmp_bytes(a, a, key));

        (lvl_0 + lvl_1).max(module.glwe_trace_tmp_bytes(res, a, key))
    }

    pub(crate) fn glwe_pack_galois_elements_iter_derived(module_n: usize, n: Degree) -> impl Iterator<Item = i64> {
        let degree = operand_degree(module_n, &[n]);
        super::trace::trace_rotations::<Standard>(degree, 0..n.log2(), false)
    }

    pub(crate) enum PackInputs<'a, 'b, A> {
        Map(HashMap<usize, &'b mut A>),
        Slice(&'a mut [(usize, &'b mut A)]),
    }

    pub(crate) fn glwe_pack_derived<BE, M, R, A, H>(
        module: &M,
        res: &mut R,
        mut a: PackInputs<'_, '_, A>,
        log_gap_out: usize,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend,
        M: GLWEBytesOf<BE>
            + GLWEAutomorphism<BE>
            + GaloisElement
            + ModuleLogN
            + GLWERotate<BE>
            + GLWESub<BE>
            + GLWEShift<BE>
            + GLWEAdd<BE>
            + GLWENormalize<BE>
            + GLWETrace<BE>,
        R: GLWEToBackendMut<BE> + GLWEInfos,
        A: GLWEToBackendMut<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>,
    {
        assert!(log_gap_out <= res.log_n(), "packing log_gap_out exceeds log_n");
        let gap = 1usize << log_gap_out;
        let mut layout = None;
        let mut check = |index: usize, input: &A| {
            assert!(
                index < res.n().as_usize() && index.is_multiple_of(gap),
                "packing indices must be below N and divisible by 2^log_gap_out"
            );
            let first = layout.get_or_insert_with(|| input.glwe_layout());
            assert_eq!(input.glwe_layout(), *first, "packing input {index} has a different layout");
        };
        match &a {
            PackInputs::Map(map) => {
                for (&index, input) in map {
                    check(index, input);
                }
            }
            PackInputs::Slice(entries) => {
                assert!(
                    entries.windows(2).all(|pair| pair[0].0 < pair[1].0),
                    "packing indices must be strictly increasing"
                );
                for (index, input) in entries.iter() {
                    check(*index, input);
                }
            }
        }
        let a_layout = layout.expect("packing requires at least one input");
        let log_n = res.log_n();
        let levels = log_n - log_gap_out;
        let degree = res.n();
        let rotations = || glwe_pack_galois_elements_iter_derived(module.n(), degree);
        for (i, p) in rotations().enumerate() {
            let k = if i < levels { a_layout.k() } else { a_layout.k().max(res.k()) };
            let key = keys
                .get_automorphism_key(p, k)
                .unwrap_or_else(|e| panic!("packing rotation {p}: {e}"));
            assert!(
                key.rank_in() == a_layout.rank() && key.rank_out() == a_layout.rank(),
                "packing key rank differs from the input rank"
            );
            let needed = glwe_pack_tmp_bytes_derived::<BE, _, _, _, _>(module, res, &a_layout, &key);
            assert!(
                scratch.available() >= needed,
                "scratch.available(): {} < GLWEPack::glwe_pack_tmp_bytes: {needed}",
                scratch.available()
            );
        }

        for (i, p) in rotations().take(levels).enumerate() {
            let t = 1 << (log_n - 1 - i);
            let mut merge = |lo: Option<&mut A>, hi: Option<&mut A>| {
                pack_internal(module, lo, hi, i, p, keys, scratch);
            };
            match &mut a {
                PackInputs::Map(map) => {
                    for j in (0..t).step_by(gap) {
                        let mut lo = map.remove(&j);
                        let mut hi = map.remove(&(j + t));
                        if lo.is_some() || hi.is_some() {
                            merge(lo.as_deref_mut(), hi.as_deref_mut());
                            map.insert(j, lo.or(hi).unwrap());
                        }
                    }
                }
                PackInputs::Slice(entries) => {
                    // Group the two children of each live parent, low child first.
                    entries.sort_unstable_by_key(|(index, _)| (index % t, *index));
                    let mut read = 0;
                    let mut live = 0;
                    while read < entries.len() {
                        let (first, rest) = entries[read..].split_first_mut().unwrap();
                        let j = first.0 % t;
                        let paired = rest.first().is_some_and(|next| next.0 == j + t);
                        if first.0 < t {
                            merge(Some(first.1), paired.then(|| &mut *rest[0].1));
                        } else {
                            merge(None, Some(first.1));
                        }
                        first.0 = j;
                        entries.swap(live, read);
                        read += 1 + usize::from(paired);
                        live += 1;
                    }
                    *entries = &mut std::mem::take(entries)[..live];
                }
            }
        }
        let root = match a {
            PackInputs::Map(mut map) => map.remove(&0).unwrap(),
            PackInputs::Slice(entries) => &mut *entries[0].1,
        };
        module.glwe_trace(res, log_n - log_gap_out..log_n, false, true, root, keys, scratch);
    }
}

pub(crate) use packing::{
    PackInputs, glwe_pack_derived, glwe_pack_galois_elements_derived, glwe_pack_galois_elements_iter_derived,
    glwe_pack_tmp_bytes_derived,
};
