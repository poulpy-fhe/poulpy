//! Host encodings of plaintext operands: sparse slot matrices and the linear maps precomputed
//! from them.

mod linear_map;
mod sparse_matrix;

pub(crate) use linear_map::linear_map_from_matrix;
pub use sparse_matrix::GBFVSparseMatrix;
