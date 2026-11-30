//! Linear transformation precomputation on exactly its query.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::test_suite::with_scratch;
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVLinearTransformationHostOps,
    encoding::GBFVSparseMatrix,
    layouts::{GBFVBatchEncoder, GBFVLinearTransformation, GBFVPlaintextModulus},
    oep::GBFVEncodingImpl,
};

/// Linear transformation precomputation of the tests.
pub(crate) trait LinearTransformationTestOps<BE: Backend> {
    /// `map` precomputed at degree `n`, in an arena of exactly its query.
    fn precompute_linear_transformation_at(
        &self,
        encoder: &GBFVBatchEncoder<BE>,
        matrix: &GBFVSparseMatrix,
        n: usize,
        folding: Option<&[IBig]>,
        defining_modulus: Option<&GBFVPlaintextModulus>,
    ) -> Result<GBFVLinearTransformation>
    where
        BE: GBFVEncodingImpl<ZnxWord = i64>,
        Module<BE>: GBFVLinearTransformationHostOps<BE>;
}

impl<BE: Backend> LinearTransformationTestOps<BE> for Module<BE> {
    fn precompute_linear_transformation_at(
        &self,
        encoder: &GBFVBatchEncoder<BE>,
        matrix: &GBFVSparseMatrix,
        n: usize,
        folding: Option<&[IBig]>,
        defining_modulus: Option<&GBFVPlaintextModulus>,
    ) -> Result<GBFVLinearTransformation>
    where
        BE: GBFVEncodingImpl<ZnxWord = i64>,
        Module<BE>: GBFVLinearTransformationHostOps<BE>,
    {
        with_scratch::<BE, _>(self.gbfv_linear_transformation_encode_host_tmp_bytes(n, encoder), |scratch| {
            self.gbfv_linear_transformation_encode_host(matrix, n, folding, defining_modulus, encoder, scratch)
        })
    }
}
