//! The tracer uses both rings of the supplied core operations and declares their containers.

use poulpy_core::layouts::{GGLWEToBackendMut, GGLWEToBackendRef, GLWEToBackendMut, GLWEToBackendRef, LWEInfos};
use poulpy_hal::layouts::{Module, Ring};
use poulpy_vhe::layouts::CircuitOperandRole;

use crate::{Holder, Output, Tracer, Tracing};

poulpy_core::impl_core_reference_full!(Tracer);
poulpy_core::impl_conversion_reference_full!(Tracer);
poulpy_core::impl_lwe_keyswitch_reference_full!(Tracer);
poulpy_core::impl_lwe_key_encryption_reference_full!(Tracer);
poulpy_core::impl_lwe_key_preparation_derived_full!(Tracer);
poulpy_core::impl_lwe_key_decompression_derived_full!(Tracer);
poulpy_core::impl_glwe_pack_derived_full!(Tracer);
poulpy_core::impl_glwe_rotate_reference_full!(Tracer);
poulpy_core::impl_ggsw_rotate_derived_full!(Tracer);
poulpy_core::impl_glwe_mul_xp_minus_one_reference_full!(Tracer);
poulpy_core::impl_glwe_ci_conversion_reference_full!(Tracer);

/// Declares the containers of `poulpy-core` as operands of a traced run. Each knows its radix width and its columns.
pub trait CoreTracing {
    /// Declares the body and the masks of `a`, in this order, one operand of the run, as
    /// [`Tracing::declare_vec_znx`] does. A plaintext has its body only.
    fn declare_glwe<Rg: Ring, A: GLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A);

    /// Declares the rows of `a` one operand of the run, as [`Tracing::declare_mat_znx`] does. It takes the switching,
    /// automorphism and tensor keys as well.
    fn declare_gglwe<Rg: Ring, A: GGLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A);
}

impl CoreTracing for Module<Tracer> {
    fn declare_glwe<Rg: Ring, A: GLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A) {
        let mut a = a.to_backend_mut();
        let (base2k, cols) = (a.base2k().as_usize(), a.data().cols());
        self.declare_vec_znx(role, holder, base2k, a.data_mut(), 0..cols);
    }

    fn declare_gglwe<Rg: Ring, A: GGLWEToBackendMut<Tracer, Rg>>(&self, role: CircuitOperandRole, holder: Holder, a: &mut A) {
        let mut a = a.to_backend_mut();
        let base2k = a.base2k().as_usize();
        self.declare_mat_znx(role, holder, base2k, a.data_mut());
    }
}

impl Output {
    /// The body and the masks of `a` as an output operand of a traced run, as [`Self::vec_znx`] reads them.
    pub fn glwe<Rg: Ring, A: GLWEToBackendRef<Tracer, Rg>>(a: &A) -> Self {
        let a = a.to_backend_ref();
        Self::vec_znx(a.data(), a.base2k().as_usize(), 0..a.data().cols())
    }

    /// The rows of `a` as an output operand of a traced run, as [`Self::mat_znx`] reads them.
    pub fn gglwe<Rg: Ring, A: GGLWEToBackendRef<Tracer, Rg>>(a: &A) -> Self {
        let a = a.to_backend_ref();
        Self::mat_znx(a.data(), a.base2k().as_usize())
    }
}
