//! The tracer uses both rings of the supplied core operations.

use crate::Tracer;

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
