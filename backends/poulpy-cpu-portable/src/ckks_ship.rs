//! Portable registrations for the staged SHIP coefficient encoder.

pub use poulpy_ckks::encoding::{ship_coeff_encodings_staged_host, ship_coeff_encodings_staged_tmp_bytes};

pub use poulpy_ckks::impl_ckks_ship_coeff_encoding_reference_full as impl_ckks_ship_coeff_encoding;
