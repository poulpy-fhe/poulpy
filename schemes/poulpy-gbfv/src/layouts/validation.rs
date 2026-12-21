//! Refusal checks of the GBFV encoding, encryption, decryption, addition, multiplication,
//! automorphism, modulus switch, mod up, mod raise, plaintext modulus raise and scaled trace
//! operations.

use std::ops::Range;

use anyhow::{Error, Result, anyhow, bail, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, PowerOfTwo, UnsignedAbs},
};
use poulpy_core::{
    Distribution, GetDistribution,
    layouts::{
        Degree, GGLWEInfos, GLWEInfos, GLWEPlaintextLayout, GLWESecretPreparedToBackendRef, GetAutomorphismKey, GetTensorKey,
        IntPolyInfos, LWEInfos, Parity, TorusPrecision,
        prepared::{GLWEAutomorphismKeyPreparedBackendRef, GLWETensorKeyPreparedBackendRef},
    },
};
use poulpy_hal::layouts::{Backend, Module, Ring, Standard};

use super::{
    GBFVBatchEncoder, GBFVInfos, GBFVLeftOperandPreparedInfos, GBFVLinearTransformation, GBFVLinearTransformationPrepared,
    GBFVModRaisePrepared, GBFVPlaintextModulus, GBFVPlaintextModulusId, GBFVPlaintextModulusPrepared,
    GBFVPlaintextModulusPreparedInfos, GBFVPlaintextScaled, GBFVPolynomialCoefficient, GBFVPolynomialPrepared,
    GBFVRaisePtxtModPrepared, GBFVResiduesInfos, GBFVRightOperandPrepared, linear_transformation_prepared::constant_width,
};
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

/// The degree that holds `slots` values at `sparsity`. Refuses a zero sparsity.
pub(crate) fn embedded_degree(slots: usize, sparsity: usize) -> Result<usize> {
    ensure!(sparsity > 0, "batch encoder: sparsity must be positive");
    slots
        .checked_mul(sparsity)
        .ok_or_else(|| anyhow!("batch encoder: ring degree overflows usize"))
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
/// the module degree `module_n` or below the backend's minimum degree, with the operation `op` in
/// the message.
fn check_ciphertext_and_secret<BE, C, S>(op: &'static str, module_n: usize, ct: &C, sk: &S) -> Result<()>
where
    BE: Backend,
    C: GLWEInfos,
    S: GLWEInfos,
{
    ensure!(
        ct.n() == sk.n() && ct.n().as_usize() <= module_n,
        "{op}: ciphertext and secret degrees differ or exceed the module degree"
    );
    ensure!(
        ct.n().as_usize() >= BE::MIN_DEGREE,
        "{op}: the ciphertext degree is below the backend's minimum degree"
    );
    ensure!(ct.rank() == sk.rank(), "{op}: ciphertext and secret ranks differ");
    Ok(())
}

/// Refuses encryption operands: a ciphertext and a secret that do not match, a secret that is
/// not set, a plaintext modulus not prepared or prepared for another ciphertext layout, which
/// it returns otherwise, a plaintext wider than it serves, of another `base2k` than the
/// ciphertext, or of a degree that does not divide the ciphertext degree.
pub(crate) fn check_encryption_operands<'a, BE, C, S, P>(
    module_n: usize,
    ct: &C,
    sk: &S,
    pt: &P,
    ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
) -> Result<&'a GBFVPlaintextModulus>
where
    BE: Backend,
    C: GLWEInfos,
    S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    P: GLWEInfos + IntPolyInfos,
{
    check_ciphertext_and_secret::<BE, _, _>("gbfv encryption", module_n, ct, sk)?;
    ensure!(
        *sk.to_backend_ref().dist() != Distribution::NONE,
        "gbfv encryption: the secret is not set"
    );
    check_plaintext_operand("gbfv encryption", ct, pt, ptxt_mod)
}

/// Refuses a plaintext `pt` added on the torus to a ciphertext of the layout of `ct` through
/// `ptxt_mod`, with the operation `op` in the message: a plaintext modulus not prepared or
/// prepared for another ciphertext layout, a plaintext wider than it is prepared for, or of
/// another `base2k` than the ciphertext, or of a degree that does not divide the ciphertext
/// degree. Returns the prepared plaintext modulus otherwise.
pub(crate) fn check_plaintext_operand<'a, BE, C, P>(
    op: &'static str,
    ct: &C,
    pt: &P,
    ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
) -> Result<&'a GBFVPlaintextModulus>
where
    BE: Backend,
    C: GLWEInfos,
    P: GLWEInfos + IntPolyInfos,
{
    let prepared = ptxt_mod
        .ptxt_mod()
        .ok_or_else(|| anyhow!("{op}: plaintext modulus not prepared"))?;
    ensure!(
        ptxt_mod.serves(ct),
        "{op}: plaintext modulus prepared for another ciphertext layout"
    );
    ensure!(
        pt.encoded_k() <= ptxt_mod.pt_k(),
        "{op}: plaintext wider than the plaintext modulus is prepared for"
    );
    ensure!(pt.base2k() == ct.base2k(), "{op}: plaintext and ciphertext base2k differ");
    let (ct_n, pt_n): (usize, usize) = (ct.n().as_usize(), pt.n().as_usize());
    ensure!(
        pt_n.is_power_of_two() && ct_n.is_multiple_of(pt_n),
        "{op}: plaintext degree must divide the ciphertext degree"
    );
    Ok(prepared)
}

/// Refuses decryption operands: a ciphertext and a secret that do not match, a plaintext
/// modulus not prepared or prepared for another ciphertext layout, a ciphertext that records no plaintext
/// modulus or another one, or a plaintext of another degree than the ciphertext or too narrow
/// for the decrypted coefficients.
pub(crate) fn check_decryption_operands<BE, P, C, S>(
    module_n: usize,
    pt: &P,
    ct: &C,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    sk: &S,
) -> Result<()>
where
    BE: Backend,
    P: GLWEInfos + IntPolyInfos,
    C: GLWEInfos + GBFVInfos,
    S: GLWEInfos,
{
    check_ciphertext_and_secret::<BE, _, _>("gbfv decryption", module_n, ct, sk)?;
    let prepared = ptxt_mod
        .ptxt_mod()
        .ok_or_else(|| anyhow!("gbfv decryption: plaintext modulus not prepared"))?;
    ensure!(
        ptxt_mod.serves(ct),
        "gbfv decryption: plaintext modulus prepared for another ciphertext layout"
    );
    let recorded = ct
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("gbfv decryption: ciphertext records no plaintext modulus"))?;
    ensure!(
        recorded == prepared.id(),
        "gbfv decryption: ciphertext records another plaintext modulus"
    );
    ensure!(pt.n() == ct.n(), "gbfv decryption: plaintext and ciphertext degrees differ");
    ensure!(
        pt.encoded_k() >= prepared.plaintext_min_k(),
        "gbfv decryption: plaintext is narrower than the minimum width of the plaintext modulus"
    );
    Ok(())
}

/// Refuses an arena below the `required` bytes of the query of the operation `op`.
pub(crate) fn check_scratch(op: &'static str, required: usize, available: usize) -> Result<()> {
    ensure!(available >= required, "{op}: scratch below its query");
    Ok(())
}

/// Refuses noise-budget operands: a ciphertext and a secret that do not match, or a
/// ciphertext without a plaintext modulus or recording another than `ptxt_mod`.
pub(crate) fn check_noise_budget_operands<BE, C, S>(
    module_n: usize,
    ct: &C,
    ptxt_mod: &GBFVPlaintextModulus,
    sk: &S,
) -> Result<()>
where
    BE: Backend,
    C: GLWEInfos + GBFVInfos,
    S: GLWEInfos,
{
    check_ciphertext_and_secret::<BE, _, _>("gbfv noise budget", module_n, ct, sk)?;
    let recorded = ct
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("gbfv noise budget: ciphertext records no plaintext modulus"))?;
    ensure!(
        recorded == ptxt_mod.id(),
        "gbfv noise budget: ciphertext records another plaintext modulus"
    );
    Ok(())
}

/// Refuses the operands of an addition into `res`: an operand without a plaintext modulus,
/// operands under different ones, or a destination and operands of different degrees,
/// digit widths or ranks, or of a degree above the module degree `module_n`. Returns the
/// plaintext modulus of the operands otherwise.
pub(crate) fn check_add_operands<D, A, B>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    b: &B,
) -> Result<GBFVPlaintextModulusId>
where
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
    B: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "first", module_n, res, a)?;
    check_add_shape(op, "second", module_n, res, b)?;
    let (Some(t_a), Some(t_b)) = (a.ptxt_mod_id(), b.ptxt_mod_id()) else {
        bail!("{op}: an operand records no plaintext modulus");
    };
    ensure!(t_a == t_b, "{op}: operands record different plaintext moduli");
    Ok(t_a)
}

/// Refuses an addition operand `x`, named `name`, of another degree, digit width or rank than
/// the destination `res`, or a destination of a degree above `module_n`.
fn check_add_shape<D: GLWEInfos, X: GLWEInfos>(op: &'static str, name: &str, module_n: usize, res: &D, x: &X) -> Result<()> {
    ensure!(
        x.n() == res.n() && res.n().as_usize() <= module_n,
        "{op}: {name} operand and destination degrees differ or exceed the module degree"
    );
    ensure!(
        x.base2k() == res.base2k(),
        "{op}: {name} operand and destination base2k differ"
    );
    ensure!(x.rank() == res.rank(), "{op}: {name} operand and destination ranks differ");
    Ok(())
}

/// Refuses a destination `res` below the backend's minimum degree, which the operations going
/// through a transform (products, key switches, automorphisms) cannot serve; coefficient-domain
/// operations serve every degree from 1.
fn check_transform_degree<BE: Backend, D: GLWEInfos>(op: &'static str, res: &D) -> Result<()> {
    ensure!(
        res.n().as_usize() >= BE::MIN_DEGREE,
        "{op}: the destination degree is below the backend's minimum degree"
    );
    Ok(())
}

/// Refuses the operands of an addition of the scaled plaintext `pt` to the ciphertext `a`
/// into `res`: a ciphertext and destination that do not match or a ciphertext without a
/// plaintext modulus, as [`check_add_operands`] does, a plaintext not scaled or scaled for
/// another ciphertext layout than the destination's, or by the inverse of another plaintext
/// modulus than the ciphertext records. Returns the plaintext modulus otherwise.
pub(crate) fn check_add_pt_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    pt: &GBFVPlaintextScaled<BE>,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    let recorded = a
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))?;
    let scaled = pt.ptxt_mod_id().ok_or_else(|| anyhow!("{op}: plaintext not scaled"))?;
    ensure!(
        pt.lwe_layout() == res.lwe_layout(),
        "{op}: plaintext scaled for another ciphertext layout than the destination's"
    );
    ensure!(
        recorded == scaled,
        "{op}: the ciphertext records another plaintext modulus than the plaintext is scaled by"
    );
    Ok(recorded)
}

/// Refuses the operands of the preparation of the plaintext `pt` into `res`, named `name`,
/// through `ptxt_mod`: a plaintext refused by [`check_plaintext_operand`] for the ciphertext
/// layout `ptxt_mod` is prepared for, or a destination of another degree, `base2k` or width
/// than `layout`. Returns the plaintext modulus otherwise.
pub(crate) fn check_plaintext_prepare_operands<'a, BE, R, P>(
    op: &'static str,
    name: &str,
    res: &R,
    layout: GLWEPlaintextLayout,
    pt: &P,
    ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
) -> Result<&'a GBFVPlaintextModulus>
where
    BE: Backend,
    R: LWEInfos,
    P: GLWEInfos + IntPolyInfos,
{
    let prepared = check_plaintext_operand(op, &ptxt_mod.scaled_layout(), pt, ptxt_mod)?;
    ensure!(
        res.lwe_layout() == layout.lwe_layout(),
        "{op}: {name} plaintext allocated for another layout than the plaintext modulus serves"
    );
    Ok(prepared)
}

/// Refuses the operands of the preparation of the scaled plaintext `pt` into `res` through
/// `ptxt_mod`: a plaintext modulus not prepared, a plaintext not scaled, scaled for another
/// ciphertext layout than the plaintext modulus serves or by another plaintext modulus, or a
/// destination of another degree, `base2k` or width than the multipliers it serves. Returns the
/// plaintext modulus otherwise.
pub(crate) fn check_right_operand_prepare_scaled_operands<'a, BE, P>(
    op: &'static str,
    res: &GBFVRightOperandPrepared<BE>,
    pt: &P,
    ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
) -> Result<&'a GBFVPlaintextModulus>
where
    BE: Backend,
    P: GLWEInfos + GBFVInfos,
{
    let prepared = ptxt_mod
        .ptxt_mod()
        .ok_or_else(|| anyhow!("{op}: plaintext modulus not prepared"))?;
    let scaled = pt.ptxt_mod_id().ok_or_else(|| anyhow!("{op}: plaintext not scaled"))?;
    let y = ptxt_mod.scaled_layout();
    ensure!(
        pt.lwe_layout() == y.lwe_layout(),
        "{op}: plaintext scaled for another ciphertext layout than the plaintext modulus serves"
    );
    ensure!(
        scaled == prepared.id(),
        "{op}: the plaintext is scaled by another plaintext modulus than the one prepared"
    );
    let x = ptxt_mod.t_layout();
    ensure!(
        res.lwe_layout() == x.lwe_layout(),
        "{op}: prepared plaintext allocated for another layout than the plaintext modulus serves"
    );
    Ok(prepared)
}

/// Refuses the operands of a multiplication of the ciphertext `a` by the prepared plaintext
/// `pt` into `res`: a ciphertext and destination that do not match, as [`check_add_operands`]
/// refuses them, a ciphertext without a plaintext modulus, a plaintext not prepared, of
/// another degree or `base2k` than the ciphertext, or reduced modulo another plaintext
/// modulus than the ciphertext records. Returns the plaintext modulus otherwise.
pub(crate) fn check_mul_pt_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    pt: &GBFVRightOperandPrepared<BE>,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    let recorded = a
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))?;
    let reduced = pt.ptxt_mod_id().ok_or_else(|| anyhow!("{op}: plaintext not prepared"))?;
    ensure!(pt.n() == a.n(), "{op}: plaintext and ciphertext degrees differ");
    ensure!(pt.base2k() == a.base2k(), "{op}: plaintext and ciphertext base2k differ");
    ensure!(
        recorded == reduced,
        "{op}: the ciphertext records another plaintext modulus than the plaintext is reduced modulo"
    );
    Ok(recorded)
}

/// Refuses the operands of a multiplication of the ciphertexts `a` and `b` into `res` through
/// `ptxt_mod`: operands and destination that do not match, as [`check_add_operands`] refuses
/// them, a rank other than 1, a plaintext modulus not prepared, prepared for another degree or
/// `base2k` than the ciphertexts or another than they record. Returns the plaintext modulus
/// otherwise.
pub(crate) fn check_mul_operands<BE, D, A, B>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    b: &B,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
    B: GLWEInfos + GBFVInfos,
{
    let recorded = check_add_operands(op, module_n, res, a, b)?;
    check_transform_degree::<BE, _>(op, res)?;
    ensure!(res.rank().as_usize() == 1, "{op}: only rank 1 is supported");
    let prepared = ptxt_mod
        .ptxt_mod()
        .ok_or_else(|| anyhow!("{op}: plaintext modulus not prepared"))?;
    ensure!(
        ptxt_mod.n() == res.n() && ptxt_mod.base2k() == res.base2k(),
        "{op}: plaintext modulus prepared for another degree or base2k than the ciphertexts"
    );
    ensure!(
        recorded == prepared.id(),
        "{op}: the ciphertexts record another plaintext modulus than the prepared one"
    );
    Ok(recorded)
}

/// Refuses a tensor key that does not cover a product of width `tensor_k`, or of another
/// `base2k` or rank than the ciphertext `res`. Returns the key otherwise.
pub(crate) fn check_tensor_key<'k, BE, D, H>(
    op: &'static str,
    res: &D,
    tsk: &'k H,
    tensor_k: TorusPrecision,
) -> Result<GLWETensorKeyPreparedBackendRef<'k, BE>>
where
    BE: Backend,
    D: GLWEInfos,
    H: GetTensorKey<BE>,
{
    let key = tsk
        .get_tensor_key(tensor_k)
        .map_err(|e| Error::new(e).context(format!("{op}: the tensor key does not cover the product")))?;
    ensure!(key.base2k() == res.base2k(), "{op}: tensor key and ciphertext base2k differ");
    ensure!(key.rank_out() == res.rank(), "{op}: tensor key and ciphertext ranks differ");
    Ok(key)
}

/// Refuses the operands of the preparation of the ciphertext `a` into `res` through
/// `ptxt_mod`: a ciphertext without a plaintext modulus, of a degree above `module_n`, of a
/// rank other than 1, a plaintext modulus not prepared, prepared for another degree or
/// `base2k` or another than the ciphertext records, or a destination allocated for another
/// ciphertext layout or width of `t`. Returns the plaintext modulus otherwise.
pub(crate) fn check_left_operand_prepare_operands<BE, R, A>(
    op: &'static str,
    module_n: usize,
    res: &R,
    a: &A,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    R: GBFVLeftOperandPreparedInfos,
    A: GLWEInfos + GBFVInfos,
{
    let recorded = check_mul_operands(op, module_n, a, a, a, ptxt_mod)?;
    ensure!(
        res.glwe_layout() == a.glwe_layout() && res.t_k() == ptxt_mod.t_k(),
        "{op}: prepared ciphertext allocated for another layout"
    );
    Ok(recorded)
}

/// Refuses the operands of a multiplication of the ciphertext `a` by the prepared ciphertext
/// `b` into `res`: a ciphertext and destination that do not match, as [`check_add_operands`]
/// refuses them, a rank other than 1, a ciphertext without a plaintext modulus, a prepared
/// ciphertext not prepared, of another degree, `base2k` or rank, or under another plaintext
/// modulus. Returns the plaintext modulus otherwise.
pub(crate) fn check_mul_prepared_operands<BE, D, A, B>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    b: &B,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
    B: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    ensure!(res.rank().as_usize() == 1, "{op}: only rank 1 is supported");
    let recorded = a
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))?;
    let prepared = b
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: prepared ciphertext not prepared"))?;
    ensure!(
        b.n() == a.n() && b.base2k() == a.base2k() && b.rank() == a.rank(),
        "{op}: prepared ciphertext and ciphertext degrees, base2k or ranks differ"
    );
    ensure!(
        recorded == prepared,
        "{op}: the ciphertexts record different plaintext moduli"
    );
    Ok(recorded)
}

/// Refuses the operands of the automorphism `X -> X^galois` of the ciphertext `a` into `res`:
/// a ciphertext and destination that do not match, as [`check_add_operands`] refuses them, a
/// ciphertext without a plaintext modulus, an even Galois element, or one the plaintext
/// modulus `t` the ciphertext records does not allow: `galois` must be 1 modulo `m = 2 n_t`,
/// `n_t` the degree of the smallest subring holding `t` and `m` the index of its cyclotomic
/// field, `2` for an integer `t`. The automorphism fixes that subring, so `t`, exactly then.
/// Returns the plaintext modulus otherwise.
pub(crate) fn check_automorphism_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    galois: i64,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    let recorded = a
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))?;
    check_galois_fixes(op, recorded, galois)?;
    Ok(recorded)
}

/// Refuses an even Galois element, or one whose automorphism does not fix the plaintext modulus
/// `t`: `galois` must be 1 modulo `2 n_t`, as [`check_automorphism_operands`] documents.
fn check_galois_fixes(op: &'static str, t: GBFVPlaintextModulusId, galois: i64) -> Result<()> {
    ensure!(galois.rem_euclid(2) == 1, "{op}: the Galois element must be odd");
    let index: i64 = Standard::CYCLOTOMIC_ORDER_FACTOR * t.n() as i64;
    ensure!(
        galois.rem_euclid(index) == 1,
        "{op}: X -> X^{galois} does not fix the plaintext modulus: the Galois element must be 1 modulo {index}"
    );
    Ok(())
}

/// Refuses the operands of the linear transformation `map` of the ciphertext `a` into `res`: a ciphertext
/// and destination that do not match, as [`check_add_operands`] refuses them, a ciphertext
/// without a plaintext modulus, a map of another `base2k` than the ciphertext or of a degree that
/// does not divide its degree, and an
/// automorphism of the map that does not fix the plaintext modulus, as
/// [`check_automorphism_operands`] refuses it. Returns the plaintext modulus otherwise.
pub(crate) fn check_linear_transformation_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    map: &GBFVLinearTransformationPrepared<BE>,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    let recorded = a
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))?;
    ensure!(
        map.base2k() == a.base2k(),
        "{op}: linear transformation and ciphertext base2k differ"
    );
    let (ct_n, map_n): (usize, usize) = (a.n().as_usize(), map.n());
    ensure!(
        ct_n.is_multiple_of(map_n),
        "{op}: linear transformation degree must divide the ciphertext degree"
    );
    // `galois_elements` is sorted, so the least step not fixing `t` is reported.
    for galois in GBFVLinearTransformation::transform_galois_elements(map.transform(), a.n()) {
        check_galois_fixes(op, recorded, galois)?;
    }
    Ok(recorded)
}

/// Refuses a prepared map `res` that was not allocated for `map` at its `base2k`: another
/// degree, slot modulus, number of slots, schedule or width of constants.
pub(crate) fn check_linear_transformation_prepare_operands<BE: Backend>(
    op: &'static str,
    res: &GBFVLinearTransformationPrepared<BE>,
    map: &GBFVLinearTransformation,
) -> Result<()> {
    ensure!(
        res.n() == map.n()
            && res.dim() == map.dim()
            && res.modulus() == map.modulus()
            && res.width() == constant_width(map, res.base2k())
            && res.transform().index() == map.transform().index(),
        "{op}: the prepared linear transformation was allocated for another map"
    );
    Ok(())
}

/// Refuses the operands of the mod up of the ciphertext `a` by `mod_raise` into `res`: a
/// ciphertext and destination that do not match, as [`check_add_operands`] refuses them, a
/// destination below the backend's minimum degree, which the mod raise's products cannot serve, a
/// ciphertext without a plaintext modulus or of another `base2k` than the mod raise's, or a
/// destination of a higher precision than the mod raise's.
pub(crate) fn check_mod_up_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    mod_raise: &GBFVModRaisePrepared<BE>,
) -> Result<()>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    ensure!(a.ptxt_mod_id().is_some(), "{op}: the ciphertext records no plaintext modulus");
    check_mod_raise_fits(op, res, a, mod_raise)
}

/// Refuses a ciphertext `a` of another `base2k` than `mod_raise` and a destination `res` more
/// precise than the mod raise rounds to.
fn check_mod_raise_fits<BE, D, A>(op: &'static str, res: &D, a: &A, mod_raise: &GBFVModRaisePrepared<BE>) -> Result<()>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos,
{
    ensure!(
        a.base2k() == mod_raise.base2k(),
        "{op}: the ciphertext's base2k is not the mod raise's"
    );
    ensure!(
        res.k() <= mod_raise.k(),
        "{op}: the destination's precision exceeds the mod raise's"
    );
    Ok(())
}

/// Refuses the operands of the mod raise of the ciphertext `a` into `res` by `mod_raise`: a
/// ciphertext and destination that do not match, as [`check_add_operands`] refuses them, a
/// ciphertext without a plaintext modulus or with one that is not an integer `c` with `c^2 = M`,
/// `c = M` or `c = M^2`, `M` the mod raise's modulus, and a ciphertext and destination the mod raise
/// does not round, as [`check_mod_up_operands`] refuses them. Returns the plaintext modulus of the
/// ciphertext otherwise.
pub(crate) fn check_mod_raise_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    mod_raise: &GBFVModRaisePrepared<BE>,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    let recorded = a
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))?;
    ensure!(
        mod_raise.raises_from(recorded),
        "{op}: the ciphertext's plaintext modulus must be the integer sqrt(M), M or M^2, M the mod raise's modulus"
    );
    check_mod_raise_fits(op, res, a, mod_raise)?;
    Ok(recorded)
}

/// Refuses the operands of the raise of the plaintext modulus of the ciphertext `a` into `res`
/// by `raise`: a ciphertext and destination that do not match, as [`check_add_operands`] refuses
/// them, a destination below the backend's minimum degree or the degree of `t` and `t_sq`, a
/// ciphertext that does not record `t` or is of another `base2k` than the raise's, and a
/// destination more precise than the raise writes.
pub(crate) fn check_raise_ptxt_mod_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    raise: &GBFVRaisePtxtModPrepared<BE>,
) -> Result<()>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    ensure!(
        raise.multiplier().n() <= res.n(),
        "{op}: the destination degree is below the degree of t and t_sq"
    );
    ensure!(
        a.ptxt_mod_id() == Some(raise.t()),
        "{op}: the ciphertext's plaintext modulus is not the raise's t"
    );
    ensure!(
        a.base2k() == raise.base2k(),
        "{op}: the ciphertext's base2k is not the raise's"
    );
    ensure!(res.k() <= raise.k(), "{op}: the destination's precision exceeds the raise's");
    Ok(())
}

/// The core trace levels of the scaled trace of a degree-`n` ciphertext onto the subring of
/// degree `subring_n`: `log2(subring_n)..log2(n)`. Refuses a `subring_n` that is not a power of
/// two at most `n`.
pub(crate) fn scaled_trace_levels(n: usize, subring_n: usize) -> Result<Range<usize>> {
    ensure!(
        subring_n.is_power_of_two() && subring_n <= n,
        "the subring degree must be a power of two at most the ciphertext degree"
    );
    Ok(subring_n.trailing_zeros() as usize..n.trailing_zeros() as usize)
}

/// Refuses the operands of the scaled trace of the ciphertext `a` into `res` onto the subring of
/// degree `subring_n`: a ciphertext and destination that do not match, as [`check_add_operands`]
/// refuses them, a ciphertext without a plaintext modulus, a subring degree that is not a power
/// of two at most the degree, and a subring that does not hold the plaintext modulus `t`, which
/// the automorphisms would then not fix. Returns the plaintext modulus and the core trace levels
/// otherwise.
pub(crate) fn check_scaled_trace_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    subring_n: Degree,
) -> Result<(GBFVPlaintextModulusId, Range<usize>)>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    let recorded = a
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))?;
    let levels = scaled_trace_levels(res.n().as_usize(), subring_n.as_usize()).map_err(|e| anyhow!("{op}: {e}"))?;
    ensure!(
        recorded.n() <= subring_n.as_usize(),
        "{op}: the subring must hold the plaintext modulus"
    );
    Ok((recorded, levels))
}

/// Refuses the operands of a modulus switch of the ciphertext `a` into `res`: a ciphertext and
/// destination that do not match, as [`check_add_operands`] refuses them, or a ciphertext without
/// a plaintext modulus. Returns the plaintext modulus otherwise.
pub(crate) fn check_mod_switch_operands<D, A>(op: &'static str, module_n: usize, res: &D, a: &A) -> Result<GBFVPlaintextModulusId>
where
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    a.ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))
}

/// Refuses a switching key that does not cover an input of width `k`, or of another degree,
/// `base2k` or rank than the ciphertext `res`.
pub(crate) fn check_keyswitch_key<D, K>(op: &'static str, res: &D, key: &K, k: TorusPrecision) -> Result<()>
where
    D: GLWEInfos,
    K: GGLWEInfos,
{
    ensure!(key.n() == res.n(), "{op}: switching key and ciphertext degrees differ");
    ensure!(
        key.base2k() == res.base2k(),
        "{op}: switching key and ciphertext base2k differ"
    );
    ensure!(
        key.rank_in() == res.rank() && key.rank_out() == res.rank(),
        "{op}: switching key and ciphertext ranks differ"
    );
    ensure!(
        k <= key.gglwe_layout().max_input_k(),
        "{op}: the switching key does not cover the input"
    );
    Ok(())
}

/// Refuses an automorphism key store without a key for `galois` covering an input of width
/// `k`, or whose key has another degree, `base2k` or rank than the ciphertext `res`. Returns the
/// key otherwise.
pub(crate) fn check_automorphism_key<'k, BE, D, H>(
    op: &'static str,
    res: &D,
    keys: &'k H,
    galois: i64,
    k: TorusPrecision,
) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'k, BE>>
where
    BE: Backend,
    D: GLWEInfos,
    H: GetAutomorphismKey<BE>,
{
    let key = keys
        .get_automorphism_key(galois, k)
        .map_err(|e| Error::new(e).context(format!("{op}: no automorphism key for X -> X^{galois} covering the input")))?;
    ensure!(key.n() == res.n(), "{op}: automorphism key and ciphertext degrees differ");
    ensure!(
        key.base2k() == res.base2k(),
        "{op}: automorphism key and ciphertext base2k differ"
    );
    ensure!(
        key.rank_out() == res.rank(),
        "{op}: automorphism key and ciphertext ranks differ"
    );
    Ok(key)
}

/// Refuses the coefficients of a polynomial precomputed through `ptxt_mod`: a plaintext
/// modulus not prepared, a polynomial of degree below 1, coefficients that break `parity`, or
/// one wider than the plaintexts `ptxt_mod` is prepared for, `|c| > 2^(pt_k - 2)`. Returns the
/// plaintext modulus and the degree otherwise.
pub(crate) fn check_polynomial_coefficients<'a, BE: Backend>(
    op: &'static str,
    coeffs: &[IBig],
    parity: Parity,
    ptxt_mod: &'a GBFVPlaintextModulusPrepared<BE>,
) -> Result<(&'a GBFVPlaintextModulus, usize)> {
    let prepared = ptxt_mod
        .ptxt_mod()
        .ok_or_else(|| anyhow!("{op}: plaintext modulus not prepared"))?;
    let degree: usize = coeffs
        .iter()
        .rposition(|c| *c != IBig::ZERO)
        .filter(|&d| d >= 1)
        .ok_or_else(|| anyhow!("{op}: the polynomial must have degree at least 1"))?;
    let broken: Option<usize> = match parity {
        Parity::Full => None,
        Parity::Odd => (0..=degree).step_by(2).find(|&i| coeffs[i] != IBig::ZERO),
        Parity::Even => (1..=degree).step_by(2).find(|&i| coeffs[i] != IBig::ZERO),
    };
    if let Some(i) = broken {
        bail!("{op}: the coefficient of x^{i} breaks the parity of the polynomial");
    }
    // `|c| <= 2^b`, `b = pt_k - 2`, from the bit length, without building `2^b`; below 2 bits
    // only zero fits.
    let bound: Option<usize> = ptxt_mod.pt_k().as_usize().checked_sub(2);
    ensure!(
        coeffs.iter().all(|c| {
            let magnitude: UBig = c.unsigned_abs();
            let bits: usize = magnitude.bit_len();
            match bound {
                None => bits == 0,
                Some(b) => bits <= b || (bits == b + 1 && magnitude.is_power_of_two()),
            }
        }),
        "{op}: a coefficient is wider than the plaintext modulus is prepared for"
    );
    Ok((prepared, degree))
}

/// Whether the coefficient `c` of a prepared polynomial is zero or of the layout `ptxt_mod`
/// prepares.
fn polynomial_coefficient_serves<BE: Backend>(
    c: &GBFVPolynomialCoefficient<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> bool {
    match c {
        GBFVPolynomialCoefficient::Zero => true,
        GBFVPolynomialCoefficient::Constant(scaled) => scaled.lwe_layout() == ptxt_mod.scaled_layout().lwe_layout(),
        GBFVPolynomialCoefficient::Term(multiplier) => multiplier.lwe_layout() == ptxt_mod.t_layout().lwe_layout(),
    }
}

/// Refuses a prepared polynomial `res` that was not allocated for the coefficients `coeffs`, of
/// degree `degree`, and the layout of `ptxt_mod`: another degree, a coefficient allocated where
/// `coeffs` has a zero or missing where it has none, or a scaled or prepared coefficient of
/// another layout.
pub(crate) fn check_polynomial_prepare_operands<BE: Backend>(
    op: &'static str,
    res: &GBFVPolynomialPrepared<BE>,
    coeffs: &[IBig],
    degree: usize,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> Result<()> {
    let matches: bool = res.degree() == degree
        && res.baby_steps().iter().flatten().zip(coeffs).all(|(prepared, c)| {
            matches!(prepared, GBFVPolynomialCoefficient::Zero) == (*c == IBig::ZERO)
                && polynomial_coefficient_serves(prepared, ptxt_mod)
        });
    ensure!(
        matches,
        "{op}: the prepared polynomial was allocated for other coefficients or another layout"
    );
    Ok(())
}

/// Refuses the operands of the evaluation of `poly` at the ciphertext `a` into `res` through
/// `ptxt_mod`: a ciphertext and destination that do not match, as [`check_add_operands`]
/// refuses them, a ciphertext without a plaintext modulus, a plaintext modulus not prepared,
/// prepared for another ciphertext layout than `a`'s or another modulus than `a` records, or a
/// polynomial precomputed for another plaintext modulus or with a scaled constant term or a
/// multiplier of another degree, `base2k` or width than `ptxt_mod` prepares. Returns the
/// plaintext modulus otherwise.
pub(crate) fn check_polynomial_evaluation_operands<BE, D, A>(
    op: &'static str,
    module_n: usize,
    res: &D,
    a: &A,
    poly: &GBFVPolynomialPrepared<BE>,
    ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
) -> Result<GBFVPlaintextModulusId>
where
    BE: Backend,
    D: GLWEInfos,
    A: GLWEInfos + GBFVInfos,
{
    check_add_shape(op, "ciphertext", module_n, res, a)?;
    check_transform_degree::<BE, _>(op, res)?;
    let recorded = a
        .ptxt_mod_id()
        .ok_or_else(|| anyhow!("{op}: the ciphertext records no plaintext modulus"))?;
    let prepared = ptxt_mod
        .ptxt_mod()
        .ok_or_else(|| anyhow!("{op}: plaintext modulus not prepared"))?;
    ensure!(
        ptxt_mod.serves(a),
        "{op}: plaintext modulus prepared for another ciphertext layout"
    );
    ensure!(
        recorded == prepared.id(),
        "{op}: the ciphertext records another plaintext modulus than the prepared one"
    );
    ensure!(
        poly.ptxt_mod_id() == Some(recorded),
        "{op}: the polynomial is precomputed for another plaintext modulus"
    );
    ensure!(
        poly.baby_steps()
            .iter()
            .flatten()
            .all(|c| polynomial_coefficient_serves(c, ptxt_mod)),
        "{op}: the polynomial is prepared for another degree, base2k or width than the plaintext modulus"
    );
    Ok(recorded)
}
