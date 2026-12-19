//! Portable registrations for the staged PaCo coefficient encoder.

pub use poulpy_ckks::encoding::{paco_coeff_encodings_staged_host, paco_coeff_encodings_staged_tmp_bytes};

pub use poulpy_ckks::impl_ckks_paco_coeff_encoding_reference_full as impl_ckks_paco_coeff_encoding;
