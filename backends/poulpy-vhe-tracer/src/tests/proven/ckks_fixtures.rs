//! Shared CKKS computations run on the tracer and on numeric and capturing backends.

use super::tracer::{Holder, Tracer, declare_vec_znx};
use poulpy_ckks::layouts::{CKKSCiphertext, CKKSCiphertextAlloc};
use poulpy_core::layouts::{GLWELayout, LWEInfos};
use poulpy_hal::{
    AlignedBuf,
    api::{CnvPVecAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc, VecZnxDftAlloc},
    layouts::{
        Backend, CnvPVecLToBackendMut, CnvPVecLToBackendRef, CnvPVecRToBackendMut, CnvPVecRToBackendRef, Module, PrepareHint,
        Ring, ScratchOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDftToBackendMut, VecZnxDftToBackendRef,
        vec_znx_backend_mut, vec_znx_backend_ref, vec_znx_backend_ref_from_mut,
    },
    oep::{HalCnvImpl, HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl},
};
use poulpy_vhe::CircuitOperandRole;

pub(super) type Cipher<R> = CKKSCiphertext<AlignedBuf, i64, R>;

/// Products with different raw degrees, limb counts and signed sub-limb offsets in one circuit.
pub(super) fn product_layouts<
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalCnvImpl<R> + HalVecZnxBigImpl<R> + HalVecZnxDftImpl<R>,
    R: Ring,
>(
    m: &Module<B>,
    a: &Cipher<R>,
    b: &Cipher<R>,
) -> Vec<Cipher<R>> {
    [(a, 3, 3), (b, 4, -3), (a, 3, 11), (b, 4, -11)]
        .into_iter()
        .map(|(src, size, shift)| {
            let n = src.data().n();
            let limbs = src.data().size();
            let mut x = m.cnv_pvec_left_alloc::<R>(n, src.data().cols(), limbs, PrepareHint::Reuse);
            let mut y = m.cnv_pvec_right_alloc::<R>(n, src.data().cols(), limbs, PrepareHint::Reuse);
            let bytes = B::cnv_pvec_left_prepare_tmp_bytes(m, limbs, limbs)
                .max(B::cnv_pvec_right_prepare_tmp_bytes(m, limbs, limbs))
                .max(B::cnv_apply_dft_tmp_bytes(m, 0, size, limbs, limbs))
                .max(B::vec_znx_idft_apply_tmp_bytes(m))
                .max(B::vec_znx_big_normalize_tmp_bytes(m));
            let mut scratch = ScratchOwned::<B>::alloc(bytes);
            let scratch = &mut scratch.borrow();
            let data = vec_znx_backend_ref::<B, R>(src.data());
            B::cnv_pvec_left_prepare(m, &mut x.to_backend_mut(), &data, scratch);
            B::cnv_pvec_right_prepare(m, &mut y.to_backend_mut(), &data, scratch);
            let mut dft = m.vec_znx_dft_alloc::<R>(n, 1, size);
            let mut acc = m.vec_znx_big_alloc::<R>(n, 1, size);
            let mut out = src.clone();
            let mut dst = vec_znx_backend_mut::<B, R>(out.data_mut());
            let (left, right) = (x.to_backend_ref(), y.to_backend_ref());
            for col in 0..data.cols() {
                B::cnv_apply_dft(m, 0, &mut dft.to_backend_mut(), 0, &left, col, &right, col, 1, scratch);
                B::vec_znx_idft_apply(m, &mut acc.to_backend_mut(), 0, &dft.to_backend_ref(), 0, scratch);
                B::vec_znx_big_normalize(m, &mut dst, 8, 15, shift, col, &acc.to_backend_ref(), 8, 0, None, scratch);
            }
            drop(dst);
            out
        })
        .collect()
}

pub(super) fn included<B, R>(module: &Module<B>, a: &Cipher<R>, diagonal: &Cipher<R>) -> Vec<Cipher<R>>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<R>,
    R: Ring,
{
    let mut image = diagonal.clone();
    let mut out = a.clone();
    let diagonal = vec_znx_backend_ref::<B, R>(diagonal.data());
    let mut image = vec_znx_backend_mut::<B, R>(image.data_mut());
    let mut dst = vec_znx_backend_mut::<B, R>(out.data_mut());
    let exponents = [-3, 1 + 2 * diagonal.n() as i64];
    for (col, &exponent) in exponents[..dst.cols()].iter().enumerate() {
        B::vec_znx_automorphism(module, exponent, &mut image, col, &diagonal, col);
        B::vec_znx_add_assign(module, &mut dst, col, &vec_znx_backend_ref_from_mut::<B, R>(&image), col);
    }
    drop(dst);
    vec![out]
}

pub(super) fn lazy_digits<B, R>(module: &Module<B>, a: &Cipher<R>, b: &Cipher<R>) -> Vec<Cipher<R>>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64> + HalVecZnxImpl<R>,
    R: Ring,
{
    let mut lazy = module.ckks_ciphertext_alloc_from_infos(a);
    let mut digits = module.ckks_ciphertext_alloc_from_infos(a);
    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(B::vec_znx_gadget_decompose_tmp_bytes(module));
    let scratch = &mut scratch.borrow();
    let (a, b) = (vec_znx_backend_ref::<B, R>(a.data()), vec_znx_backend_ref::<B, R>(b.data()));
    let (mut sum, mut out) = (
        vec_znx_backend_mut::<B, R>(lazy.data_mut()),
        vec_znx_backend_mut::<B, R>(digits.data_mut()),
    );
    for col in 0..a.cols() {
        B::vec_znx_add(module, &mut sum, col, &a, col, &b, col);
        B::vec_znx_gadget_decompose(
            module,
            &mut out,
            col,
            &vec_znx_backend_ref_from_mut::<B, R>(&sum),
            col,
            8,
            7,
            scratch,
        );
    }
    drop((sum, out));
    vec![digits, lazy]
}

pub(super) fn shaped<B, R>(module: &Module<B>, a: &Cipher<R>, b: &Cipher<R>) -> Vec<Cipher<R>>
where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>,
    R: Ring,
    Module<B>: poulpy_ckks::api::CKKSRoundOps<B, R>,
{
    use poulpy_ckks::{Scale, SetGLWEPlaintextInfos, SlotLayout, api::CKKSRoundOps, shaping::ShapingUnit};
    let replicated = SlotLayout::Replicated(ShapingUnit::U4_10.layout(2).unwrap());
    let radix = a.base2k();
    let (scale, bits, layouts) = match radix.as_usize() {
        8 => (14, 9, [replicated; 2]),
        width => (a.k().as_usize() - 1, width, [SlotLayout::Full, replicated]),
    };
    [a, b]
        .into_iter()
        .zip(layouts)
        .map(|(ct, layout)| {
            let mut src = ct.clone();
            src.set_slot_layout(layout);
            src.set_scale(Scale::Log(scale));
            let mut out = module.ckks_ciphertext_alloc::<R>(radix, bits.into());
            let mut scratch = ScratchOwned::<B>::alloc(module.ckks_round_tmp_bytes(&out, &src));
            module.ckks_round(&mut out, &src, &mut scratch.borrow()).unwrap();
            out
        })
        .collect()
}

pub(super) fn traced_inputs<R: Ring>(tracer: &Module<Tracer>, degrees: [usize; 2], radix: usize, bits: usize) -> [Cipher<R>; 2] {
    degrees.map(|n| traced_input(tracer, n, radix, bits))
}

pub(super) fn traced_input<R: Ring>(tracer: &Module<Tracer>, n: usize, radix: usize, bits: usize) -> Cipher<R> {
    let layout = GLWELayout {
        n: n.into(),
        base2k: radix.into(),
        k: bits.into(),
        rank: 1usize.into(),
    };
    let mut input = tracer.ckks_ciphertext_alloc_from_glwe_infos(&layout);
    let mut data = vec_znx_backend_mut::<Tracer, R>(input.data_mut());
    let cols = data.cols();
    declare_vec_znx(tracer, CircuitOperandRole::Input, Holder::Public, radix, &mut data, 0..cols);
    input
}
