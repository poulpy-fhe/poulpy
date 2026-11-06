//! Refusal checks of the GBFV encoding, encryption and decryption operations.

use std::sync::Arc;

use anyhow::{Result, ensure};
use poulpy_core::layouts::{GLWEInfos, IntPolyInfos};
use poulpy_hal::layouts::{Backend, Module};

use super::{GBFVBatchEncoder, GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared, GBFVResiduesInfos};
use crate::oep::{GBFVEncodingImpl, GBFVEncryptionImpl};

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

/// Refuses a ciphertext and a secret of different degrees or ranks, or of a degree above
/// the module degree `module_n`, with the operation `op` in the message.
fn check_ciphertext_and_secret<C, S>(op: &'static str, module_n: usize, ct: &C, sk: &S) -> Result<()>
where
    C: GLWEInfos,
    S: GLWEInfos,
{
    ensure!(
        ct.n() == sk.n() && ct.n().as_usize() <= module_n,
        "{op}: ciphertext and secret degrees differ or exceed the module degree"
    );
    ensure!(ct.rank() == sk.rank(), "{op}: ciphertext and secret ranks differ");
    Ok(())
}

/// Refuses encryption operands: a ciphertext and a secret that do not match, a plaintext
/// modulus of a degree `t_n` above the ciphertext's, or a plaintext degree `pt_n` that does
/// not divide it.
pub(crate) fn check_encryption_operands<BE, C, S>(module: &Module<BE>, ct: &C, sk: &S, pt_n: usize, t_n: usize) -> Result<()>
where
    BE: Backend,
    C: GLWEInfos,
    S: GLWEInfos,
{
    check_ciphertext_and_secret("gbfv encryption", module.n(), ct, sk)?;
    let ct_n: usize = ct.n().as_usize();
    ensure!(
        t_n <= ct_n,
        "gbfv encryption: plaintext modulus must live in the ciphertext ring"
    );
    ensure!(
        pt_n.is_power_of_two() && ct_n.is_multiple_of(pt_n),
        "gbfv encryption: plaintext degree must divide the ciphertext degree"
    );
    Ok(())
}

/// Refuses decryption operands: a ciphertext and a secret that do not match, a ciphertext
/// without a plaintext modulus or of another one than `ptxt_mod`, a plaintext of another
/// degree than the ciphertext or too narrow for the flattened coefficients.
pub(crate) fn check_decryption_operands<BE, P, C, S>(
    module: &Module<BE>,
    pt: &P,
    ct: &C,
    sk: &S,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> Result<()>
where
    BE: GBFVEncryptionImpl,
    P: GLWEInfos + IntPolyInfos,
    C: GLWEInfos + GBFVInfos,
    S: GLWEInfos,
{
    check_ciphertext_and_secret("gbfv decryption", module.n(), ct, sk)?;
    let recorded = ct
        .ptxt_mod()
        .ok_or_else(|| anyhow::anyhow!("gbfv decryption: ciphertext records no plaintext modulus"))?;
    ensure!(
        **recorded == **ptxt_mod.ptxt_mod(),
        "gbfv decryption: plaintext modulus differs from the ciphertext's"
    );
    ensure!(pt.n() == ct.n(), "gbfv decryption: plaintext and ciphertext degrees differ");
    ensure!(
        pt.encoded_k() >= recorded.plaintext_min_k(),
        "gbfv decryption: plaintext is narrower than the minimum width of the plaintext modulus"
    );
    Ok(())
}

/// Refuses an arena below the `required` bytes of an encryption or decryption query.
pub(crate) fn check_encryption_scratch(required: usize, available: usize) -> Result<()> {
    ensure!(available >= required, "gbfv encryption: scratch below its query");
    Ok(())
}

/// Refuses noise-budget operands: a ciphertext and a secret that do not match, or a
/// ciphertext without a plaintext modulus, which it returns otherwise.
pub(crate) fn check_noise_budget_operands<'a, C, S>(module_n: usize, ct: &'a C, sk: &S) -> Result<&'a Arc<GBFVPlaintextModulus>>
where
    C: GLWEInfos + GBFVInfos,
    S: GLWEInfos,
{
    check_ciphertext_and_secret("gbfv noise budget", module_n, ct, sk)?;
    ct.ptxt_mod()
        .ok_or_else(|| anyhow::anyhow!("gbfv noise budget: ciphertext records no plaintext modulus"))
}
