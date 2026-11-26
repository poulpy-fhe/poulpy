//! Host encodings of plaintext operands: sparse slot matrices and the linear transformations precomputed
//! from them.

mod linear_transformation;
mod sparse_matrix;

pub(crate) use linear_transformation::linear_transformation_from_matrix;
pub use sparse_matrix::GBFVSparseMatrix;
