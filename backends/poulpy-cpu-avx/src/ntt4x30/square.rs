//! The one-pass square's columns on the NTT4x30 AVX2 types: [`prepare`] writes the operand's left form alone, and
//! [`columns`] reads it, each square summing every pair of limbs once.
use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_core::reference::operations::GLWETensoringReference;
use poulpy_cpu_portable::kernels::ntt4x30::{fused::CENTERED_TERMS, primes::Primes30};
use poulpy_hal::{
    api::CnvOps,
    layouts::{
        Backend, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecRBackendMut, CnvPVecRBackendRef, CrtWord, HostDataMut,
        HostDataRef, Module, Ring, ScratchArena, VecZnxBackendRef, VecZnxDftBackendMut, ZnxView, ZnxViewMut, check_degree,
    },
};

/// `glwe_square_operand_prepare`: the left form, which [`columns`] reads alone; both forms past [`CENTERED_TERMS`]
/// limbs, where [`columns`] runs the reference.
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
        module.cnv_pvec_left_prepare(left, a, scratch)
    } else {
        module.cnv_pvec_self_prepare(left, right, a, scratch)
    }
}

/// `glwe_square_columns`: the reference columns bit for bit, from the left form through
/// [`dot::square`](super::dot::square); the reference itself past [`CENTERED_TERMS`] limbs.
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
    let n = diag.n();
    check_degree::<BE>(module.n(), n);
    // `prepare` left the right form unwritten: every shape of the one-pass square runs here.
    assert!(
        left.n() == n && cross.n() == n && left.cols() == 2 && diag.size() == cross.size(),
        "glwe_square_columns: the operand and the columns must share their degree, the operand hold two columns and \
         both columns the same limbs"
    );
    let xs: &[u32] = cast_slice(left.raw());
    let (x0, x1) = xs.split_at(4 * n * al);
    let (o, dcols, ccols) = (diag.size(), diag.cols(), cross.cols());
    super::dot::square::<BE::TaskExecutor>(
        n,
        o,
        cnv_offset_hi,
        x0,
        x1,
        al,
        cast_slice_mut(diag.raw_mut()),
        dcols,
        cast_slice_mut(cross.raw_mut()),
        ccols,
    );
}

#[cfg(test)]
mod tests {
    use bytemuck::{cast_slice, cast_slice_mut};
    use poulpy_core::reference::operations::GLWETensoringReference;
    use poulpy_cpu_portable::kernels::ntt4x30::primes::Primes30;
    use poulpy_hal::{
        api::{CnvOps, CnvPVecAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAlloc, VecZnxDftAlloc},
        layouts::{
            Backend, CnvPVecLToBackendMut, CnvPVecLToBackendRef, CnvPVecRToBackendMut, CnvPVecRToBackendRef, ConjugateInvariant,
            CrtWord, HostDataMut, HostDataRef, Module, PrepareHint, Ring, ScratchOwned, Standard, VecZnxDftToBackendMut, ZnxView,
            ZnxViewMut, vec_znx_backend_ref,
        },
    };

    /// [`super::prepare`] and [`super::columns`] against the reference prepare and columns, bit for bit, at every
    /// offset from the first limb to past the product and at every result size up to two limbs past it, on operands
    /// whose limbs take any value; the right form [`super::prepare`] leaves unwritten is poisoned.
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
            let mut a = module.vec_znx_alloc::<Rg>(n, 2, al);
            for col in 0..2 {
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
            let mut left_r = module.cnv_pvec_left_alloc::<Rg>(n, 2, al, PrepareHint::Reuse);
            let mut right_r = module.cnv_pvec_right_alloc::<Rg>(n, 2, al, PrepareHint::Reuse);
            let mut left_t = module.cnv_pvec_left_alloc::<Rg>(n, 2, al, PrepareHint::Reuse);
            let mut right_t = module.cnv_pvec_right_alloc::<Rg>(n, 2, al, PrepareHint::Reuse);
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
                let os: Vec<usize> = if every_shape {
                    (1..=2 * al + 2).collect()
                } else {
                    vec![1, al, 2 * al - 1]
                };
                for o in os {
                    let mut diag_r = module.vec_znx_dft_alloc::<Rg>(n, 2, o);
                    let mut cross_r = module.vec_znx_dft_alloc::<Rg>(n, 1, o);
                    let mut diag_t = module.vec_znx_dft_alloc::<Rg>(n, 2, o);
                    let mut cross_t = module.vec_znx_dft_alloc::<Rg>(n, 1, o);
                    cast_slice_mut::<_, u32>(diag_t.raw_mut()).fill(0x5A5A_5A5A);
                    cast_slice_mut::<_, u32>(cross_t.raw_mut()).fill(0x5A5A_5A5A);
                    let bytes = module
                        .cnv_apply_dft_tmp_bytes(offset, o, al, al)
                        .max(module.cnv_pairwise_apply_dft_tmp_bytes(offset, o, al, al));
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
                        "square columns: n={n} al={al} offset={offset} o={o}"
                    );
                }
            }
        }
    }

    const SIZES: [usize; 9] = [1, 2, 3, 4, 15, 16, 31, 32, 33];

    #[test]
    fn square_columns_parity() {
        let module = Module::<crate::NTT4x30Avx>::new(64);
        parity::<_, Standard>(&module, 64, &SIZES, true);
        parity::<_, ConjugateInvariant>(&module, 64, &SIZES, true);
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
        parity::<_, Standard>(&module, 1 << 12, &SIZES, false);
        parity::<_, ConjugateInvariant>(&module, 1 << 12, &SIZES, false);
        let module = Module::<crate::NTT4x30AvxRayon>::new(1 << 16);
        parity::<_, Standard>(&module, 1 << 16, &[3, 32], false);
        parity::<_, ConjugateInvariant>(&module, 1 << 16, &[3, 32], false);
    }
}
