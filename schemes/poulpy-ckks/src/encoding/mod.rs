//! Backend-independent CKKS encoding algorithms.

pub(crate) mod checked;
pub(crate) mod linear_transformation;
pub(crate) mod paco;
pub(crate) mod ship;
pub use linear_transformation::{
    ckks_linear_transformation_encode_from_diagonals, ckks_linear_transformation_encode_into,
    ckks_linear_transformation_encode_tmp_bytes,
};
pub use paco::coeff_enc::ckks_paco_coeff_encodings_host;
pub use paco::staged::{paco_coeff_encodings_staged_host, paco_coeff_encodings_staged_tmp_bytes};
pub use ship::coeff_enc::ckks_ship_coeff_encodings_host;
pub use ship::staged::{ship_coeff_encodings_staged_host, ship_coeff_encodings_staged_tmp_bytes};

pub(crate) use linear_transformation::encode_diagonals_with_role;

#[doc(hidden)]
pub use paco::{coeff_enc::paco_beta_plaintext, staged::with_paco_coefficients};

#[doc(hidden)]
pub use ship::staged::with_ship_coefficients;
