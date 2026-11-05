//! Refusal checks of the GBFV encoding operations.

use anyhow::{Result, ensure};
use poulpy_core::layouts::IntPolyInfos;
use poulpy_hal::layouts::Module;

use super::{GBFVBatchEncoder, GBFVResiduesInfos};
use crate::oep::GBFVEncodingImpl;

/// Refuses a degree `n` the encoder has no plan for.
pub(crate) fn check_encoder_degree<BE: GBFVEncodingImpl>(encoder: &GBFVBatchEncoder<BE>, n: usize) -> Result<()> {
    ensure!(
        n.is_power_of_two() && n <= encoder.n(),
        "batch encoder: ring degree must be a power of two at most n"
    );
    Ok(())
}

/// Refuses an encoder of maximum degree `2^log_n` above the degree of `module`.
pub(crate) fn check_module_degree<BE: GBFVEncodingImpl>(module: &Module<BE>, log_n: usize) -> Result<()> {
    ensure!(
        log_n <= module.log_n(),
        "batch encoder: ring degree exceeds the module degree"
    );
    Ok(())
}

/// Refuses operands of a transform: a degree the encoder or the module does not serve,
/// a plaintext of another degree than the residues, residues of another width.
pub(crate) fn check_operands<BE, A>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    plaintext_n: usize,
    residues: &A,
) -> Result<()>
where
    BE: GBFVEncodingImpl,
    A: GBFVResiduesInfos,
{
    check_encoder_degree(encoder, residues.n())?;
    ensure!(
        residues.n() <= module.n(),
        "batch encoder: ring degree exceeds the module degree"
    );
    ensure!(
        plaintext_n == residues.n(),
        "batch encoder: plaintext and residues must have the same degree"
    );
    ensure!(
        residues.limbs() == encoder.limbs(),
        "batch encoder: residues must have the width of the encoder"
    );
    Ok(())
}

/// Refuses a plaintext too narrow to hold every residue exactly.
pub(crate) fn check_plaintext_width<BE, P>(encoder: &GBFVBatchEncoder<BE>, res: &P) -> Result<()>
where
    BE: GBFVEncodingImpl,
    P: IntPolyInfos,
{
    ensure!(
        res.encoded_k().as_usize() >= encoder.plaintext_min_k().as_usize(),
        "batch encoder: plaintext is narrower than the minimum width of the encoder"
    );
    Ok(())
}

/// Refuses an arena below the `required` bytes of a query.
pub(crate) fn check_scratch(required: usize, available: usize) -> Result<()> {
    ensure!(
        available >= required,
        "batch encoder: needs {required} scratch bytes, but only {available} are available"
    );
    Ok(())
}

/// The degree that holds `slots` values at `sparsity`. Refuses a zero sparsity.
pub(crate) fn embedded_degree(slots: usize, sparsity: usize) -> Result<usize> {
    ensure!(sparsity > 0, "batch encoder: sparsity must be positive");
    slots
        .checked_mul(sparsity)
        .ok_or_else(|| anyhow::anyhow!("batch encoder: ring degree overflows usize"))
}

/// Refuses a destination that does not hold one value per slot of degree `n`, at a nonzero
/// `sparsity`.
pub(crate) fn check_slot_count(len: usize, n: usize, sparsity: usize) -> Result<()> {
    ensure!(len == n / sparsity, "batch encoder: destination must hold one value per slot");
    Ok(())
}

/// Refuses a sparsity that does not divide the degree `n`.
pub(crate) fn check_sparsity_divides(n: usize, sparsity: usize) -> Result<()> {
    ensure!(
        sparsity > 0 && n.is_multiple_of(sparsity),
        "batch encoder: sparsity must divide the ring degree"
    );
    Ok(())
}
