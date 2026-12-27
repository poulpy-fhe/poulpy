//! The one-pass square's columns on the NTT4x30 AVX2 types: [`prepare`] writes the operand's left form alone, and
//! [`columns`] reads it, each square summing every pair of limbs once.
use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_core::reference::operations::GLWETensoringReference;
use poulpy_cpu_portable::kernels::ntt4x30::{
    fused::{CENTERED_TERMS, check_convolve},
    primes::Primes30,
};
use poulpy_hal::{
    api::CnvOps,
    layouts::{
        Backend, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, CrtWord, HostDataMut,
        HostDataRef, Module, Ring, ScratchArena, VecZnxBackendRef, VecZnxDftBackendMut, ZnxView, ZnxViewMut,
    },
};

use super::convolution::check_prepare;

/// `glwe_square_operand_prepare`: the left form, which [`columns`] reads alone, after the checks of both; both forms
/// past [`CENTERED_TERMS`] limbs, where [`columns`] runs the reference.
pub(crate) fn prepare<BE: Backend, Rg: Ring>(
    module: &Module<BE>,
    left: &mut CnvPVecLBackendMut<'_, BE, Rg>,
    right: &mut CnvPVecRBackendMut<'_, BE, Rg>,
    a: &VecZnxBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    Module<BE>: CnvOps<BE, Rg>,
{
    if left.size() <= CENTERED_TERMS {
        check_prepare(module, Some(left), Some(right), a);
        module.cnv_pvec_left_prepare(left, a, scratch)
    } else {
        module.cnv_pvec_self_prepare(left, right, a, scratch)
    }
}

/// `glwe_square_columns`: the reference columns bit for bit, from the left form through
/// [`dot::square`](super::dot::square), after the checks of its convolutions; the reference itself past
/// [`CENTERED_TERMS`] limbs.
pub(crate) fn columns<BE, Rg: Ring>(
    module: &Module<BE>,
    cnv_offset_hi: usize,
    diag: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    cross: &mut VecZnxDftBackendMut<'_, BE, Rg>,
    left: &CnvPVecLBackendRef<'_, BE, Rg>,
    right: &CnvPVecRBackendRef<'_, BE, Rg>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    BE: Backend<DftWord = CrtWord<Primes30, u32>>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWETensoringReference<BE, Rg>,
{
    let al = left.size();
    if al > CENTERED_TERMS {
        return module.glwe_mul_columns_reference(cnv_offset_hi, diag, cross, left, right, scratch);
    }
    // `prepare` left `right` unwritten: it is checked and not read.
    for col in 0..2 {
        check_convolve(module, diag, col, left, col, col, right, col, col, 1);
    }
    check_convolve(module, cross, 0, left, 0, 1, right, 0, 1, 1);
    let n = diag.n();
    let xs: &[u32] = cast_slice(left.raw());
    let x = |col: usize| &xs[4 * n * al * col..4 * n * al * (col + 1)];
    let (dcols, dsize, ccols, csize) = (diag.cols(), diag.size(), cross.cols(), cross.size());
    super::dot::square::<BE::TaskExecutor>(
        n,
        cnv_offset_hi,
        x(0),
        x(1),
        al,
        cast_slice_mut(diag.raw_mut()),
        dcols,
        dsize,
        cast_slice_mut(cross.raw_mut()),
        ccols,
        csize,
    );
}

#[cfg(test)]
mod tests {
    use bytemuck::{cast_slice, cast_slice_mut};
    use poulpy_core::reference::operations::GLWETensoringReference;
    use poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30;
    use poulpy_hal::{
        api::{CnvOps, CnvPVecAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAlloc, VecZnxDftAlloc},
        execution::SerialTaskExecutor,
        layouts::{
            Backend, CnvPVecLToBackendMut, CnvPVecLToBackendRef, CnvPVecRToBackendMut, CnvPVecRToBackendRef, ConjugateInvariant,
            CrtWord, HostDataMut, HostDataRef, Module, PrepareHint, Ring, ScratchOwned, Standard, VecZnxDftToBackendMut, ZnxView,
            ZnxViewMut, vec_znx_backend_ref,
        },
    };
    use std::panic::{AssertUnwindSafe, catch_unwind};

    /// [`super::prepare`] and [`super::columns`] against the reference prepare and columns, bit for bit, at every
    /// offset from the first limb to past the product and at every result size up to two limbs past it, on operands
    /// whose limbs take any value; the right form [`super::prepare`] leaves unwritten is poisoned. Up to four limbs,
    /// `diag` and `cross` also take unequal sizes. At an even number of limbs the operand and the results hold a column
    /// more than a square reads or writes.
    fn parity<BE, Rg: Ring>(module: &Module<BE>, n: usize, sizes: &[usize], every_shape: bool)
    where
        BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64>,
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
        BE::OwnedBuf: HostDataMut,
        Module<BE>: GLWETensoringReference<BE, Rg> + CnvOps<BE, Rg> + CnvPVecAlloc<BE> + VecZnxAlloc<BE> + VecZnxDftAlloc<BE>,
        ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    {
        let mut source = module.source([7; 32]);
        for &al in sizes {
            let extra = usize::from(al.is_multiple_of(2));
            let cols = 2 + extra;
            let mut a = module.vec_znx_alloc::<Rg>(n, cols, al);
            for col in 0..cols {
                for limb in 0..al {
                    for (i, x) in a.at_mut(col, limb).iter_mut().enumerate() {
                        // Extremes on the first coefficients, then any value.
                        *x = match i {
                            0 => i64::MAX,
                            1 => i64::MIN,
                            2 => (1 << 51) - 1,
                            _ => source.next_i64(),
                        };
                    }
                }
            }
            let mut left_r = module.cnv_pvec_left_alloc::<Rg>(n, cols, al, PrepareHint::Reuse);
            let mut right_r = module.cnv_pvec_right_alloc::<Rg>(n, cols, al, PrepareHint::Reuse);
            let mut left_t = module.cnv_pvec_left_alloc::<Rg>(n, cols, al, PrepareHint::Reuse);
            let mut right_t = module.cnv_pvec_right_alloc::<Rg>(n, cols, al, PrepareHint::Reuse);
            cast_slice_mut::<_, u32>(right_t.raw_mut()).fill(0xA5A5_A5A5);
            let bytes = module.cnv_pvec_self_prepare_tmp_bytes(2 * al + 2, al);
            let mut scratch = ScratchOwned::<BE>::alloc(bytes);
            module.cnv_pvec_self_prepare(
                &mut left_r.to_backend_mut(),
                &mut right_r.to_backend_mut(),
                &vec_znx_backend_ref::<BE, Rg>(&a),
                &mut scratch.borrow(),
            );
            super::prepare(
                module,
                &mut left_t.to_backend_mut(),
                &mut right_t.to_backend_mut(),
                &vec_znx_backend_ref::<BE, Rg>(&a),
                &mut scratch.borrow(),
            );
            let offsets: Vec<usize> = if every_shape {
                (0..=2 * al + 1).collect()
            } else {
                vec![0, al - 1, al, 2 * al - 2, 2 * al - 1]
            };
            for offset in offsets {
                // The limbs of `diag` and of `cross`.
                let sizes: Vec<(usize, usize)> = if !every_shape {
                    vec![(1, 1), (al, al), (2 * al - 1, 2 * al - 1)]
                } else if al <= 4 {
                    (1..=2 * al + 2).flat_map(|d| (1..=2 * al + 2).map(move |c| (d, c))).collect()
                } else {
                    (1..=2 * al + 2).map(|o| (o, o)).collect()
                };
                for (d, c) in sizes {
                    let mut diag_r = module.vec_znx_dft_alloc::<Rg>(n, 2 + extra, d);
                    let mut cross_r = module.vec_znx_dft_alloc::<Rg>(n, 1 + extra, c);
                    let mut diag_t = module.vec_znx_dft_alloc::<Rg>(n, 2 + extra, d);
                    let mut cross_t = module.vec_znx_dft_alloc::<Rg>(n, 1 + extra, c);
                    for res in [&mut diag_r, &mut cross_r, &mut diag_t, &mut cross_t] {
                        cast_slice_mut::<_, u32>(res.raw_mut()).fill(POISON);
                    }
                    let bytes = module
                        .cnv_apply_dft_tmp_bytes(offset, d, al, al)
                        .max(module.cnv_pairwise_apply_dft_tmp_bytes(offset, c, al, al));
                    let mut scratch = ScratchOwned::<BE>::alloc(bytes);
                    module.glwe_mul_columns_reference(
                        offset,
                        &mut diag_r.to_backend_mut(),
                        &mut cross_r.to_backend_mut(),
                        &left_r.to_backend_ref(),
                        &right_r.to_backend_ref(),
                        &mut scratch.borrow(),
                    );
                    super::columns(
                        module,
                        offset,
                        &mut diag_t.to_backend_mut(),
                        &mut cross_t.to_backend_mut(),
                        &left_t.to_backend_ref(),
                        &right_t.to_backend_ref(),
                        &mut scratch.borrow(),
                    );
                    assert!(
                        cast_slice::<_, u32>(diag_r.raw()) == cast_slice::<_, u32>(diag_t.raw())
                            && cast_slice::<_, u32>(cross_r.raw()) == cast_slice::<_, u32>(cross_t.raw()),
                        "square columns: n={n} al={al} offset={offset} diag={d} cross={c}"
                    );
                }
            }
        }
    }

    /// Every word of a result starts from it.
    const POISON: u32 = 0x5A5A_5A5A;
    const DEGREE: &str = "degree is not served by the module";
    const SIZES: [usize; 10] = [0, 1, 2, 3, 4, 15, 16, 31, 32, 33];

    #[test]
    fn square_columns_parity() {
        let module = Module::<crate::NTT4x30Avx>::new(64);
        parity::<_, Standard>(&module, 64, &SIZES, true);
        parity::<_, ConjugateInvariant>(&module, 64, &SIZES, true);
    }

    /// The message `run` panics with, `None` when it returns.
    fn refusal(run: impl FnOnce()) -> Option<String> {
        let payload = catch_unwind(AssertUnwindSafe(run)).err()?;
        let message = payload.downcast_ref::<&str>().map(|s| s.to_string());
        message.or_else(|| payload.downcast_ref::<String>().cloned())
    }

    /// [`super::prepare`] and [`super::columns`] refuse each shape the reference refuses, with its message and before
    /// any write.
    #[test]
    fn square_refusals() {
        type BE = crate::NTT4x30Avx;
        // The operands come from a module of twice the degree, so that some exceed the degree `module` serves.
        let (module, wide) = (Module::<BE>::new(64), Module::<BE>::new(128));
        let mut scratch = ScratchOwned::<BE>::alloc(CnvOps::<BE, Standard>::cnv_pvec_self_prepare_tmp_bytes(&wide, 3, 3));

        // `(degree, columns, limbs)` of the operand, the left form and the right form.
        let (ok, half) = ((64, 2, 3), (32, 2, 3));
        for (a, left, right, want) in [
            ((128, 2, 3), (128, 2, 3), (128, 2, 3), DEGREE),
            (half, ok, ok, "prepare: a.n():32 != res.n():64"),
            ((64, 1, 3), ok, ok, "a.cols():1 != res.cols():2"),
            (ok, ok, half, "prepare: right.n():32 != left.n():64"),
            (ok, ok, (64, 3, 3), "right.cols():3 != left.cols():2"),
            (ok, ok, (64, 2, 2), "right.size():2 != left.size():3"),
        ] {
            let a = wide.vec_znx_alloc::<Standard>(a.0, a.1, a.2);
            for reference in [true, false] {
                let mut left = wide.cnv_pvec_left_alloc::<Standard>(left.0, left.1, left.2, PrepareHint::Reuse);
                let mut right = wide.cnv_pvec_right_alloc::<Standard>(right.0, right.1, right.2, PrepareHint::Reuse);
                cast_slice_mut::<_, u32>(left.raw_mut()).fill(POISON);
                cast_slice_mut::<_, u32>(right.raw_mut()).fill(POISON);
                let message = refusal(|| {
                    let (left, right) = (&mut left.to_backend_mut(), &mut right.to_backend_mut());
                    let a = vec_znx_backend_ref::<BE, Standard>(&a);
                    if reference {
                        module.cnv_pvec_self_prepare(left, right, &a, &mut scratch.borrow());
                    } else {
                        super::prepare(&module, left, right, &a, &mut scratch.borrow());
                    }
                });
                assert!(message.as_deref().is_some_and(|m| m.contains(want)), "{want}: {message:?}");
                let untouched = |raw: &[u32]| raw.iter().all(|&w| w == POISON);
                assert!(
                    untouched(cast_slice(left.raw())) && untouched(cast_slice(right.raw())),
                    "{want}: written"
                );
            }
        }

        // `(degree, columns)` of the two forms and of the two results.
        let (ok, one) = ((64, 2), (64, 1));
        for (left, right, diag, cross, want) in [
            ((128, 2), (128, 2), (128, 2), (128, 1), DEGREE),
            (
                (32, 2),
                ok,
                ok,
                one,
                "convolution: left operand degree differs from the destination's",
            ),
            (
                ok,
                ok,
                ok,
                (32, 1),
                "convolution: left operand degree differs from the destination's",
            ),
            (
                ok,
                (128, 2),
                ok,
                one,
                "convolution: right operand degree does not embed into the destination's",
            ),
            (one, ok, ok, one, "convolution: left operand column out of range"),
            (ok, one, ok, one, "convolution: right operand column out of range"),
            (ok, ok, one, one, "convolution: result column out of range"),
            (ok, ok, ok, (64, 0), "convolution: result column out of range"),
        ] {
            let left = wide.cnv_pvec_left_alloc::<Standard>(left.0, left.1, 3, PrepareHint::Reuse);
            let right = wide.cnv_pvec_right_alloc::<Standard>(right.0, right.1, 3, PrepareHint::Reuse);
            for reference in [true, false] {
                let mut diag = wide.vec_znx_dft_alloc::<Standard>(diag.0, diag.1, 3);
                let mut cross = wide.vec_znx_dft_alloc::<Standard>(cross.0, cross.1, 3);
                cast_slice_mut::<_, u32>(diag.raw_mut()).fill(POISON);
                cast_slice_mut::<_, u32>(cross.raw_mut()).fill(POISON);
                let message = refusal(|| {
                    let (diag, cross) = (&mut diag.to_backend_mut(), &mut cross.to_backend_mut());
                    let (left, right) = (&left.to_backend_ref(), &right.to_backend_ref());
                    if reference {
                        module.glwe_mul_columns_reference(0, diag, cross, left, right, &mut scratch.borrow());
                    } else {
                        super::columns(&module, 0, diag, cross, left, right, &mut scratch.borrow());
                    }
                });
                assert!(message.as_deref().is_some_and(|m| m.contains(want)), "{want}: {message:?}");
                // The reference writes the first convolutions before a later one refuses.
                let untouched = |raw: &[u32]| raw.iter().all(|&w| w == POISON);
                assert!(
                    reference || untouched(cast_slice(diag.raw())) && untouched(cast_slice(cross.raw())),
                    "{want}: written"
                );
            }
        }

        // The kernel refuses slices short of its shape: three limbs in slices of two.
        let (mut diag, mut cross) = ([POISON; 4 * 64 * 2], [POISON; 4 * 64]);
        let message = refusal(|| {
            let x = &[0; 4 * 64 * 2];
            super::super::dot::square::<SerialTaskExecutor>(64, 0, x, x, 3, &mut diag, 2, 1, &mut cross, 1, 1)
        });
        assert_eq!(
            message.as_deref(),
            Some("square: the operands do not hold the kernel's shape")
        );
        assert!(diag.iter().chain(&cross).all(|&w| w == POISON));
    }

    #[test]
    fn square_columns_parity_full_degree() {
        let module = Module::<crate::NTT4x30Avx>::new(1 << 16);
        parity::<_, Standard>(&module, 1 << 16, &[3, 32], false);
        parity::<_, ConjugateInvariant>(&module, 1 << 16, &[3, 32], false);
    }

    #[cfg(feature = "enable-rayon")]
    #[test]
    fn square_columns_parity_rayon() {
        let module = Module::<crate::NTT4x30AvxRayon>::new(1 << 12);
        parity::<_, Standard>(&module, 1 << 12, &SIZES[1..], false);
        parity::<_, ConjugateInvariant>(&module, 1 << 12, &SIZES[1..], false);
        let module = Module::<crate::NTT4x30AvxRayon>::new(1 << 16);
        parity::<_, Standard>(&module, 1 << 16, &[3, 32], false);
        parity::<_, ConjugateInvariant>(&module, 1 << 16, &[3, 32], false);
    }
}
