//! Views of [`Capturing<B>`] as views of `B`, and back: the same storage and shape, under the other backend, which
//! the layout-compatibility markers of [`Capturing<B>`] state. A view is rebuilt on any window of its vector.
//!
//! A kernel of [`Capturing<B>`] that runs the kernel of `B` reads its operands through the first kind. The capture
//! suite hands the vectors it computes on `B` to [`Capturing<B>`] through the second, [`capturing_big_ref`],
//! [`capturing_big_mut`] and [`capturing_dft_mut`]: the orphan rule keeps this crate from stating the layout markers
//! of `B` towards [`Capturing<B>`].

use super::Capturing;
use poulpy_hal::layouts::{
    Backend, CnvDftAccTerm, CnvPVecL, CnvPVecLBackendMut, CnvPVecLBackendRef, CnvPVecR, CnvPVecRBackendMut, CnvPVecRBackendRef,
    DataView, DataViewMut, Ring, RoundingCarry, RoundingWitness, SvpPPol, SvpPPolBackendMut, SvpPPolBackendRef, VecZnxBig,
    VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxDft, VecZnxDftBackendMut, VecZnxDftBackendRef, VmpPMat, VmpPMatBackendMut,
    VmpPMatBackendRef,
};

/// The wide vector `a` of [`Capturing<B>`], as `B` reads it.
pub(super) fn big_ref<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a VecZnxBigBackendRef<'_, Capturing<B>, Rg>,
) -> VecZnxBigBackendRef<'a, B, Rg> {
    VecZnxBig::from_shape(B::view_ref(a.data()), a.shape())
}

/// The wide vector `a` of [`Capturing<B>`], as `B` writes it.
pub(super) fn big_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut VecZnxBigBackendMut<'_, Capturing<B>, Rg>,
) -> VecZnxBigBackendMut<'a, B, Rg> {
    let shape = a.shape();
    VecZnxBig::from_shape(B::view_mut_ref(a.data_mut()), shape)
}

/// The carry `carry` of [`Capturing<B>`], as `B` writes it: its columns are those of `B` already.
fn carry<B: Backend + 'static, Rg: Ring>(carry: RoundingCarry<'_, Capturing<B>, Rg>) -> RoundingCarry<'_, B, Rg> {
    RoundingCarry {
        quotient: carry.quotient,
        remainder: carry.remainder,
    }
}

/// The witness `witness` of [`Capturing<B>`], as `B` writes it.
pub(super) fn witness<B: Backend + 'static, Rg: Ring>(
    witness: RoundingWitness<'_, Capturing<B>, Rg>,
) -> RoundingWitness<'_, B, Rg> {
    match witness {
        RoundingWitness::Sum(sum, col) => {
            let shape = sum.shape();
            RoundingWitness::Sum(VecZnxBig::from_shape(sum.data, shape), col)
        }
        RoundingWitness::Carry(taken) => RoundingWitness::Carry(carry(taken)),
    }
}

/// The vector in the transform domain `a` of [`Capturing<B>`], as `B` reads it.
pub(super) fn dft_ref<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a VecZnxDftBackendRef<'_, Capturing<B>, Rg>,
) -> VecZnxDftBackendRef<'a, B, Rg> {
    VecZnxDft::from_shape(B::view_ref(a.data()), a.shape())
}

/// The vector in the transform domain `a` of [`Capturing<B>`], as `B` writes it.
pub(super) fn dft_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut VecZnxDftBackendMut<'_, Capturing<B>, Rg>,
) -> VecZnxDftBackendMut<'a, B, Rg> {
    let shape = a.shape();
    VecZnxDft::from_shape(B::view_mut_ref(a.data_mut()), shape)
}

/// The prepared scalar polynomials `a` of [`Capturing<B>`], as `B` reads it.
pub(super) fn svp_ref<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a SvpPPolBackendRef<'_, Capturing<B>, Rg>,
) -> SvpPPolBackendRef<'a, B, Rg> {
    SvpPPol::from_data(B::view_ref(a.data()), a.n(), a.cols(), a.hint())
}

/// The prepared scalar polynomials `a` of [`Capturing<B>`], as `B` writes it.
pub(super) fn svp_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut SvpPPolBackendMut<'_, Capturing<B>, Rg>,
) -> SvpPPolBackendMut<'a, B, Rg> {
    let (n, cols, hint) = (a.n(), a.cols(), a.hint());
    SvpPPol::from_data(B::view_mut_ref(a.data_mut()), n, cols, hint)
}

/// The prepared matrix `a` of [`Capturing<B>`], as `B` reads it.
pub(super) fn vmp_ref<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a VmpPMatBackendRef<'_, Capturing<B>, Rg>,
) -> VmpPMatBackendRef<'a, B, Rg> {
    VmpPMat::from_data(
        B::view_ref(a.data()),
        a.n(),
        a.rows(),
        a.cols_in(),
        a.cols_out(),
        a.size(),
        a.hint(),
    )
}

/// The prepared matrix `a` of [`Capturing<B>`], as `B` writes it.
pub(super) fn vmp_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut VmpPMatBackendMut<'_, Capturing<B>, Rg>,
) -> VmpPMatBackendMut<'a, B, Rg> {
    let (n, rows, cols_in, cols_out, size, hint) = (a.n(), a.rows(), a.cols_in(), a.cols_out(), a.size(), a.hint());
    VmpPMat::from_data(B::view_mut_ref(a.data_mut()), n, rows, cols_in, cols_out, size, hint)
}

/// The prepared left operand of a convolution `a` of [`Capturing<B>`], as `B` reads it.
pub(super) fn cnv_left_ref<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a CnvPVecLBackendRef<'_, Capturing<B>, Rg>,
) -> CnvPVecLBackendRef<'a, B, Rg> {
    CnvPVecL::from_data(B::view_ref(a.data()), a.n(), a.cols(), a.size(), a.hint())
}

/// The prepared left operand of a convolution `a` of [`Capturing<B>`], as `B` writes it.
pub(super) fn cnv_left_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut CnvPVecLBackendMut<'_, Capturing<B>, Rg>,
) -> CnvPVecLBackendMut<'a, B, Rg> {
    let (n, cols, size, hint) = (a.n(), a.cols(), a.size(), a.hint());
    CnvPVecL::from_data(B::view_mut_ref(a.data_mut()), n, cols, size, hint)
}

/// The prepared right operand of a convolution `a` of [`Capturing<B>`], as `B` reads it.
pub(super) fn cnv_right_ref<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a CnvPVecRBackendRef<'_, Capturing<B>, Rg>,
) -> CnvPVecRBackendRef<'a, B, Rg> {
    CnvPVecR::from_data(B::view_ref(a.data()), a.n(), a.cols(), a.size(), a.hint())
}

/// The prepared right operand of a convolution `a` of [`Capturing<B>`], as `B` writes it.
pub(super) fn cnv_right_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut CnvPVecRBackendMut<'_, Capturing<B>, Rg>,
) -> CnvPVecRBackendMut<'a, B, Rg> {
    let (n, cols, size, hint) = (a.n(), a.cols(), a.size(), a.hint());
    CnvPVecR::from_data(B::view_mut_ref(a.data_mut()), n, cols, size, hint)
}

/// Retags a fused convolution's operand views without copying their buffers.
pub(super) fn cnv_terms<'a, 'b, B: Backend + 'static, Rg: Ring>(
    terms: &'a [CnvDftAccTerm<'b, Capturing<B>, Rg>],
) -> &'a [CnvDftAccTerm<'b, B, Rg>] {
    // SAFETY: the term and both nested views have C representation. Capturing
    // uses exactly B's borrowed buffer and word types, differing only in the
    // phantom tags. Keep the slice borrow and each buffer lifetime unchanged.
    unsafe { std::slice::from_raw_parts(terms.as_ptr().cast(), terms.len()) }
}

/// The wide vector `a` of `B`, as [`Capturing<B>`] reads it.
pub(crate) fn capturing_big_ref<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a VecZnxBigBackendRef<'_, B, Rg>,
) -> VecZnxBigBackendRef<'a, Capturing<B>, Rg> {
    VecZnxBig::from_shape(B::view_ref(a.data()), a.shape())
}

/// The wide vector `a` of `B`, as [`Capturing<B>`] writes it.
pub(crate) fn capturing_big_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut VecZnxBigBackendMut<'_, B, Rg>,
) -> VecZnxBigBackendMut<'a, Capturing<B>, Rg> {
    let shape = a.shape();
    VecZnxBig::from_shape(B::view_mut_ref(a.data_mut()), shape)
}

/// The vector in the transform domain `a` of `B`, as [`Capturing<B>`] writes it.
pub(crate) fn capturing_dft_mut<'a, B: Backend + 'static, Rg: Ring>(
    a: &'a mut VecZnxDftBackendMut<'_, B, Rg>,
) -> VecZnxDftBackendMut<'a, Capturing<B>, Rg> {
    let shape = a.shape();
    VecZnxDft::from_shape(B::view_mut_ref(a.data_mut()), shape)
}

#[cfg(test)]
mod tests {
    use poulpy_hal::layouts::{HostBytesBackend as H, PrepareHint, Standard};

    use super::*;

    #[test]
    fn test_retag_operands_both_ways() {
        let mut data = H::from_host_bytes(&[7; 256]);
        let ptr = H::view(&data).as_ptr();
        let big = VecZnxBigBackendRef::<H, Standard>::from_data(H::view(&data), 8, 2, 1);
        let captured = capturing_big_ref(&big);
        let wide = big_ref(&captured);
        assert_eq!(wide.shape(), big.shape());
        assert_eq!(wide.data().as_ptr(), ptr);
        let mut big = VecZnxBigBackendMut::<H, Standard>::from_data(H::view_mut(&mut data), 8, 2, 1);
        let shape = big.shape();
        let mut captured = capturing_big_mut(&mut big);
        let wide = big_mut(&mut captured);
        assert_eq!(wide.shape(), shape);
        assert_eq!(wide.data().as_ptr(), ptr);
        let mut dft = VecZnxDftBackendMut::<H, Standard>::from_data(H::view_mut(&mut data), 8, 2, 1);
        let shape = dft.shape();
        let mut captured = capturing_dft_mut(&mut dft);
        let transform = dft_mut(&mut captured);
        assert_eq!(transform.shape(), shape);
        assert_eq!(transform.data().as_ptr(), ptr);
        let scalar = SvpPPolBackendRef::<Capturing<H>, Standard>::from_data(H::view(&data), 8, 2, PrepareHint::OneShot);
        let scalar = svp_ref(&scalar);
        assert_eq!((scalar.n(), scalar.cols(), scalar.hint()), (8, 2, PrepareHint::OneShot));
        assert_eq!(scalar.data().as_ptr(), ptr);
        let matrix = VmpPMatBackendRef::<Capturing<H>, Standard>::from_data(H::view(&data), 8, 1, 2, 2, 1, PrepareHint::Reuse);
        let matrix = vmp_ref(&matrix);
        assert_eq!(
            (
                matrix.n(),
                matrix.rows(),
                matrix.cols_in(),
                matrix.cols_out(),
                matrix.size(),
                matrix.hint()
            ),
            (8, 1, 2, 2, 1, PrepareHint::Reuse)
        );
        assert_eq!(matrix.data().as_ptr(), ptr);
    }

    #[test]
    fn test_retag_convolution_terms_preserves_operands_and_hints() {
        let (a, b) = (H::from_host_bytes(&[7; 128]), H::from_host_bytes(&[9; 128]));
        let term = |i| CnvDftAccTerm::<Capturing<H>, Standard> {
            a: CnvPVecL::from_data(H::view(&a), 8, 2, 1, PrepareHint::OneShot),
            a_col: i,
            b: CnvPVecR::from_data(H::view(&b), 8, 2, 1, PrepareHint::Reuse),
            b_col: 1 - i,
            b_galois: 1 + 2 * i as i64,
        };
        let terms = [term(0), term(1)];
        let base = cnv_terms(&terms);
        for (i, t) in base.iter().enumerate() {
            assert_eq!((t.a_col, t.b_col, t.b_galois), (i, 1 - i, 1 + 2 * i as i64));
            assert_eq!(t.a.hint(), PrepareHint::OneShot);
            assert_eq!(t.b.hint(), PrepareHint::Reuse);
            assert_eq!(t.a.data()[0], 7);
            assert_eq!(t.b.data()[0], 9);
        }
        assert!(cnv_terms::<H, Standard>(&[]).is_empty());
    }
}
