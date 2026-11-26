//! Linear map precomputation on exactly its query.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVLinearMapHostOps,
    bootstrapping::eval_map::GBFVSparseMatrix,
    layouts::{GBFVBatchEncoder, GBFVLinearMap, GBFVPlaintextModulus},
    oep::GBFVEncodingImpl,
    test_suite::helpers::with_scratch,
};

/// `map` precomputed at degree `n`, in an arena of exactly its query.
pub(crate) fn precompute_linear_map_at<BE>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    matrix: &GBFVSparseMatrix,
    n: usize,
    folding: Option<&[IBig]>,
    defining_modulus: Option<&GBFVPlaintextModulus>,
) -> Result<GBFVLinearMap>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
    Module<BE>: GBFVLinearMapHostOps<BE>,
{
    with_scratch::<BE, _>(module.gbfv_linear_map_precompute_host_tmp_bytes(n, encoder), |scratch| {
        module.gbfv_linear_map_precompute_host(encoder, matrix, n, folding, defining_modulus, scratch)
    })
}
