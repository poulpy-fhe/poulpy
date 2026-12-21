//! Test-only views for passing a base backend's wide or transformed vectors to
//! `Capturing<B>`. Rust's orphan rule precludes the reverse layout markers.

use crate::capture::Capturing;
use poulpy_hal::layouts::{
    Backend, DataView, DataViewMut, Ring, VecZnxBig, VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxDft, VecZnxDftBackendMut,
};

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
