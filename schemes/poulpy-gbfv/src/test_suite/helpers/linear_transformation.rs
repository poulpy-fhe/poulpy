//! Linear transformation precomputation on exactly its query.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::test_suite::with_scratch;
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVLinearTransformationHostOps,
    encoding::GBFVSparseMatrix,
    layouts::{GBFVBatchEncoder, GBFVLinearTransformation, GBFVPlaintextModulus},
    oep::GBFVEncodingImpl,
};

/// `map` precomputed at degree `n`, in an arena of exactly its query.
pub(crate) fn precompute_linear_transformation_at<BE>(
    module: &Module<BE>,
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
    with_scratch::<BE, _>(
        module.gbfv_linear_transformation_encode_host_tmp_bytes(n, encoder),
        |scratch| module.gbfv_linear_transformation_encode_host(matrix, n, folding, defining_modulus, encoder, scratch),
    )
}
