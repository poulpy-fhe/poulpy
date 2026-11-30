//! CKKS encoding of the plaintext tables of a factored program.
use anyhow::Result;
use poulpy_core::layouts::{Base2K, GetDegree};
use poulpy_hal::layouts::{Backend, Module, Ring, ScratchArena};

use crate::{
    CKKSModuleInfos, CKKSResult, CoeffsMeta,
    api::{CKKSEncodingOps, CKKSEncodingScalar},
    ckks_ensure_operand,
    layouts::{CKKSPlaintextAlloc, CKKSPlaintextOwned, masked::encode_masked_constants},
};

pub use poulpy_core::layouts::{EncodedFactoredPolynomial, Factor, FactorStep, FactorUpdate, FactoredPolynomial};

const OP: &str = "CKKSFactoredPolynomialEncode::encode";

/// Encoding of the plaintext tables of a [`FactoredPolynomial`] as CKKS constants.
pub trait CKKSFactoredPolynomialEncode {
    /// Encodes each value as a constant plaintext of the slot layout of `meta` on the destination backend, one table
    /// per slice of `values`.
    ///
    /// Scratch: [`CKKSEncodingBuffer::bytes_of`](crate::layouts::CKKSEncodingBuffer::bytes_of) of the degree of a
    /// constant, which that of the module bounds.
    ///
    /// # Errors
    ///
    /// `InvalidOperand` for a zero radix or width, table lengths other than the program's or a nonfinite value, then
    /// the errors of the constant encoder.
    fn encode<BE: Backend, F: CKKSEncodingScalar, Rg: Ring>(
        &self,
        module: &Module<BE>,
        base2k: Base2K,
        meta: CoeffsMeta,
        values: &[&[F]],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<EncodedFactoredPolynomial<'_, CKKSPlaintextOwned<BE, Rg>>>
    where
        Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F, Rg> + GetDegree + CKKSModuleInfos;
}

impl CKKSFactoredPolynomialEncode for FactoredPolynomial {
    fn encode<BE: Backend, F: CKKSEncodingScalar, Rg: Ring>(
        &self,
        module: &Module<BE>,
        base2k: Base2K,
        meta: CoeffsMeta,
        values: &[&[F]],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<EncodedFactoredPolynomial<'_, CKKSPlaintextOwned<BE, Rg>>>
    where
        Module<BE>: CKKSPlaintextAlloc<BE> + CKKSEncodingOps<BE, F, Rg> + GetDegree + CKKSModuleInfos,
    {
        check_values(self, base2k, meta, values)?;
        let tables = values
            .iter()
            .map(|v| encode_masked_constants(module, base2k, meta, v, scratch))
            .collect::<Result<_>>()?;
        self.owned(tables)
    }
}

/// The refusals of [`CKKSFactoredPolynomialEncode::encode`], before any encoding.
fn check_values<F: CKKSEncodingScalar>(
    program: &FactoredPolynomial,
    base2k: Base2K,
    meta: CoeffsMeta,
    values: &[&[F]],
) -> CKKSResult<()> {
    meta.ensure_width(OP)?;
    ckks_ensure_operand!(OP, base2k.as_usize() > 0, "the radix, base2k, is 0");
    ckks_ensure_operand!(
        OP,
        program.table_sizes().iter().copied().eq(values.iter().map(|v| v.len())),
        "coefficient table lengths differ"
    );
    ckks_ensure_operand!(
        OP,
        values.iter().all(|v| v.iter().all(|c| c.is_finite())),
        "nonfinite coefficient"
    );
    Ok(())
}

/// Whether `program` takes a ciphertext product, the only steps that read a tensor key.
pub(crate) fn program_has_products(program: &FactoredPolynomial) -> bool {
    program.steps().iter().any(|step| {
        matches!(
            step.factor,
            Factor::Square(_) | Factor::Product(..) | Factor::PrepareRight(_) | Factor::PreparedProduct(..)
        )
    })
}
