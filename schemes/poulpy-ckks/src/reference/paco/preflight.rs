//! Preflight for the PaCo drivers: runtime validation and scratch sizing.
//!
//! Everything here inspects layouts, keys, and plans without mutating a ciphertext: conservative per-branch scratch bounds, the public tmp-bytes entry point, the branch-schedule arithmetic, and the encapsulation-key checks.
//! The concurrency-bearing branch drivers live in [`parallel`](super::parallel); keeping them free of validation logic keeps that code independently reviewable.
use crate::SlotLayout;

use crate::layouts::CKKSCiphertextOwned;
use crate::{CKKSResult as Result, ckks_ensure, ckks_ensure_operand, invalid_operand};

use anyhow::Context;
use poulpy_core::layouts::prepared::{GLWEAutomorphismKeyPreparedBackendRef, GLWETensorKeyPreparedBackendRef};
use poulpy_core::{
    GLWEBytesOf, GLWEKeyswitch, GLWERotate,
    layouts::{
        Degree, GGLWEInfos, GGLWEPreparedToBackendRef, GLWEInfos, GLWELayout, GLWEPlaintextInfos, GLWEPlaintextMeta,
        GLWESwitchingKeyDegrees, GLWEToBackendRef, GetAutomorphismKey, GetTensorKey, LWEInfos, Rank, Scale, TorusPrecision,
    },
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena};

use super::bootstrap::{branch_work_layout, validate_runtime};
use crate::SlotsKind;
use crate::layouts::paco::{
    context::{PaCoContext, PaCoPsiTailMaterial},
    keyset::{PaCoKeys, validate_gadget_backend_view},
};
use crate::{
    CKKSCtBounds, CKKSInfos, CKKSLayout,
    api::{
        CKKSAddOps, CKKSConjugateOps, CKKSCopyOps, CKKSDotProductOps, CKKSInnerSumOps, CKKSLinearTransformationOps,
        CKKSPaCoScalar, CKKSSubOps,
    },
    oep::CKKSEncodingImpl,
};

/// Ciphertext layout used to conservatively size every phase of a branch.
///
/// `k` tracks the widest intermediate while `max_size` preserves the caller's
/// actual destination capacity. A completed output may have a much smaller
/// effective width after compaction, so sizing directly from its current `k`
/// would understate the scratch needed when that buffer is reused.
#[derive(Clone, Copy)]
struct BranchScratchLayout {
    glwe_layout: GLWELayout,
    max_size: usize,
    meta: GLWEPlaintextMeta,
}

impl LWEInfos for BranchScratchLayout {
    fn n(&self) -> Degree {
        self.glwe_layout.n()
    }

    fn base2k(&self) -> poulpy_core::layouts::Base2K {
        self.glwe_layout.base2k()
    }

    fn max_size(&self) -> usize {
        self.max_size
    }

    fn k(&self) -> TorusPrecision {
        self.glwe_layout.k()
    }
}

impl GLWEInfos for BranchScratchLayout {
    fn rank(&self) -> Rank {
        self.glwe_layout.rank()
    }
}

impl GLWEPlaintextInfos for BranchScratchLayout {
    fn plaintext_meta(&self) -> Option<GLWEPlaintextMeta> {
        Some(self.meta)
    }
}

impl CKKSInfos for BranchScratchLayout {}

fn automorphism_layout_for<'a, BE: Backend, H>(
    keys: &'a H,
    element: i64,
    k: TorusPrecision,
) -> Result<GLWEAutomorphismKeyPreparedBackendRef<'a, BE>>
where
    H: GetAutomorphismKey<BE>,
{
    keys.get_automorphism_key(element, k)
        .with_context(|| format!("PaCo rotation-key layout is missing Galois element {element} at precision {k}"))
        .map_err(Into::into)
}

/// The relinearization key layout the helper resolves at `k`.
fn relinearization_layout_for<BE: Backend, H>(keys: &H, k: TorusPrecision) -> Result<GLWETensorKeyPreparedBackendRef<'_, BE>>
where
    H: GetTensorKey<BE>,
{
    keys.get_tensor_key(k)
        .with_context(|| format!("PaCo relinearization-key layout is missing precision {k}"))
        .map_err(Into::into)
}

/// Scratch for one public branch encoding, including the rotated ciphertext when its shift is nonzero.
pub fn paco_branch_encodings_tmp_bytes<BE, F, Src>(
    module: &Module<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    shifted: bool,
) -> Result<usize>
where
    BE: crate::oep::CKKSPaCoCoeffEncodingImpl + CKKSEncodingImpl<F> + crate::oep::CKKSCopyImpl + poulpy_core::oep::GLWERotateImpl,
    Src: CKKSCtBounds,
    F: CKKSPaCoScalar,
{
    BE::ckks_paco_branch_coeff_encodings_tmp_bytes(module, input, context, shifted)
}

pub(crate) fn branch_encoding_bytes<BE, F, Src>(
    module: &Module<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    shifted: bool,
) -> Result<usize>
where
    BE: crate::oep::CKKSPaCoCoeffEncodingImpl + CKKSEncodingImpl<F> + crate::oep::CKKSCopyImpl + poulpy_core::oep::GLWERotateImpl,
    Src: CKKSCtBounds,
    F: CKKSPaCoScalar,
{
    let encode = BE::ckks_paco_coeff_encodings_tmp_bytes::<F, _>(module, context, input)?;
    if !shifted {
        return Ok(encode);
    }
    Ok(BE::scratch_aligned(module.glwe_bytes_of_from_infos(input))
        .checked_add(
            encode
                .max(module.ckks_copy_tmp_bytes(input, input))
                .max(module.glwe_rotate_tmp_bytes()),
        )
        .context("PaCo encoding scratch size overflows usize")?)
}

fn encoding_bound(query: impl Fn(bool) -> Result<usize>) -> Result<usize> {
    Ok(query(false)?.max(query(true)?))
}

#[test]
fn test_paco_encoding_bound() {
    for larger in [false, true] {
        assert_eq!(
            encoding_bound(|shifted| Ok(if shifted == larger { 128 } else { 64 })).unwrap(),
            128
        );
    }
}

/// Computes a conservative scratch bound for one shifted branch on `input` after
/// the common runtime layouts have been validated: the shifted input, the
/// accumulator and the temporary it carves, and its largest stage.
///
/// Every stage is sized at the branch's working precision, the widest the
/// accumulator ever is, and every key-dependent term is taken over the
/// context's rotation keys resolved at that precision. The keys' effective
/// decompositions are resolved below this API, so each query only needs the
/// key itself.
pub(super) fn branch_tmp_bytes_validated<BE, F, K, I>(
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &I,
    context: &PaCoContext<BE, F>,
    keys: &K,
) -> Result<usize>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    I: CKKSCtBounds,
{
    let plan = context.plan();
    let canonical = &keys.bootstrapping_keys()[0];
    // The branch evaluates at working level `output.k() + circuit_depth` (see
    // `branch_working_k`), so size the op scratch from that, not the seed width.
    let working_k = super::bootstrap::branch_working_k(plan, output.k().as_usize())?;
    let working_precision = TorusPrecision(u32::try_from(working_k).context("PaCo branch working width does not fit u32")?);
    let branch_layout = BranchScratchLayout {
        glwe_layout: GLWELayout {
            n: canonical.n(),
            base2k: canonical.base2k(),
            k: working_precision,
            rank: canonical.rank(),
        },
        max_size: working_k.div_ceil(canonical.base2k().as_usize()),
        meta: canonical.meta(),
    };
    let beta_k = plan
        .log_delta_bsk()
        .checked_add(plan.log_beta_budget())
        .context("PaCo coefficient-encoding torus width overflows usize")?;
    let degree = u32::try_from(plan.n()).context("PaCo degree does not fit the layout type")?;
    let beta_k = u32::try_from(beta_k).context("PaCo coefficient-encoding width does not fit the layout type")?;
    let beta_layout = CKKSLayout {
        glwe_layout: poulpy_core::layouts::GLWELayout {
            n: Degree(degree),
            base2k: context.base2k(),
            k: TorusPrecision(beta_k),
            rank: Rank(1),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(plan.log_delta_bsk()),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
    };

    // Streamed linear transformations prepare a diagonal on demand. Size that
    // preparation from the widest compiled factor rather than using the output
    // ciphertext as an implicit plaintext proxy: custom factor budgets may
    // legitimately be wider than the final ciphertext.
    let factor_k = plan
        .c2s()
        .log_delta()
        .checked_add(plan.c2s().log_budget())
        .context("PaCo CoeffsToSlots factor width overflows usize")?
        .max(
            plan.stc()
                .log_delta()
                .checked_add(plan.stc().log_budget())
                .context("PaCo SlotsToCoeffs factor width overflows usize")?,
        );
    let factor_k = u32::try_from(factor_k).context("PaCo factor width does not fit the layout type")?;
    let factor_layout = CKKSLayout {
        glwe_layout: poulpy_core::layouts::GLWELayout {
            n: Degree(degree),
            base2k: context.base2k(),
            k: TorusPrecision(factor_k),
            rank: Rank(1),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(plan.c2s().log_delta().max(plan.stc().log_delta())),
            slots: SlotsKind::Complex,
            log_sparsity: 0,
            slot_layout: SlotLayout::Full,
        },
    };

    // The selected linear-transformation query reads one ciphertext as the proxy of both the evaluated ciphertext
    // and its diagonals, so it is taken at the wider of the branch and the factors.
    let lt_k = working_precision.max(factor_layout.k());
    let lt_layout = BranchScratchLayout {
        glwe_layout: GLWELayout {
            k: lt_k,
            ..branch_layout.glwe_layout
        },
        max_size: branch_layout.max_size.max(factor_layout.size()),
        meta: branch_layout.meta,
    };

    // A branch shifts the caller's input in direct mode and its dense-to-PaCo switch in encapsulated mode, so the
    // direct bound covers the parallel workers of both.
    let structured = encapsulated_input_layout(input, context);

    let relinearization = relinearization_layout_for(keys.tensor_key(), working_precision)?;
    let bsk = canonical;
    let mut required = module
        .ckks_dot_product_pt_tmp_bytes(&branch_layout, bsk, &beta_layout)
        .max(module.ckks_add_tmp_bytes(branch_layout.size()))
        .max(module.ckks_sub_tmp_bytes(branch_layout.size()))
        .max(module.ckks_copy_tmp_bytes(&branch_layout, &branch_layout))
        .max(module.ckks_copy_tmp_bytes(output, &branch_layout));

    // The transforms run through `ckks_linear_transformation_eval_self_assign`, each on its own schedule, with a
    // key per rotation.
    let psi_pair = match context.psi_tail() {
        PaCoPsiTailMaterial::Pair(pair) => &pair[..],
        PaCoPsiTailMaterial::Mask { .. } => &[],
    };
    let lt_plans: Vec<_> = context
        .coeffs_to_slots()
        .iter()
        .chain(psi_pair)
        .chain(context.slots_to_coeffs())
        .map(|lt| lt.index())
        .collect();
    let lt_diagonal = crate::api::ckks_plaintext_diagonal_layout(&lt_layout);
    for &element in context.galois_elements() {
        let key = automorphism_layout_for::<BE, _>(keys.rotation_keys(), element, working_precision)?;
        required = required
            .max(module.ckks_inner_sum_tmp_bytes(&branch_layout, &branch_layout, &key))
            .max(BE::ckks_slot_product_assign_tmp_bytes(
                module,
                &branch_layout,
                &key,
                &relinearization,
            ))
            .max(module.ckks_conjugate_tmp_bytes(&branch_layout, &key));
        for plan in &lt_plans {
            required = required.max(module.ckks_linear_transformation_eval_self_tmp_bytes(
                true,
                &lt_layout,
                &lt_diagonal,
                plan,
                &key,
                &key,
            ));
        }
    }
    // The branch holds its shifted input only until the four encodings are ready.
    let encode = encoding_bound(|shifted| paco_branch_encodings_tmp_bytes(module, input, context, shifted))?.max(encoding_bound(
        |shifted| paco_branch_encodings_tmp_bytes(module, &structured, context, shifted),
    )?);
    let work =
        BE::scratch_aligned(module.glwe_bytes_of_from_infos(&branch_work_layout(plan.n(), canonical.base2k(), working_k)?));
    let evaluate = work
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(required))
        .context("PaCo branch scratch size overflows usize")?;
    Ok(encode.max(evaluate))
}

/// [`branch_tmp_bytes_validated`] of the sequential driver, which carves its branch output, of `output`'s layout,
/// before its shifted branches.
pub(super) fn direct_tmp_bytes_validated<BE, F, K, I>(
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &I,
    context: &PaCoContext<BE, F>,
    keys: &K,
) -> Result<usize>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    I: CKKSCtBounds,
{
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(output))
        .checked_add(branch_tmp_bytes_validated(module, output, input, context, keys)?)
        .context("PaCo direct scratch size overflows usize")
        .map_err(Into::into)
}

/// The caller-arena bound of one public PaCo call and the sequential driver's bound within it, after the runtime
/// validation: with `encapsulated`, the structured input is carved first, the key switch filling it and the driver
/// running on the remainder.
fn call_tmp_bytes_validated<BE, F, K, Src>(
    op: &'static str,
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    encapsulated: bool,
) -> Result<(usize, usize)>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    if !encapsulated {
        let direct = direct_tmp_bytes_validated(module, output, input, context, keys)?;
        return Ok((direct, direct));
    }
    let switching_key = validate_encapsulation_key(op, input, context, keys)?;
    let structured = encapsulated_input_layout(input, context);
    let direct = direct_tmp_bytes_validated(module, output, &structured, context, keys)?;
    let required = BE::scratch_aligned(module.glwe_bytes_of_from_infos(&structured))
        .checked_add(direct.max(module.glwe_keyswitch_tmp_bytes(&structured, input, switching_key)))
        .context("PaCo encapsulated scratch size overflows usize")?;
    Ok((required, direct))
}

/// Scratch bytes for one public PaCo call. With `encapsulated`, includes the
/// one-time dense-to-structured key switch in addition to a direct branch.
fn paco_bootstrap_tmp_bytes<BE, F, K, Src>(
    op: &'static str,
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    encapsulated: bool,
) -> Result<usize>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    validate_runtime(op, module, context, output, input, keys)?;
    Ok(call_tmp_bytes_validated(op, module, output, input, context, keys, encapsulated)?.0)
}

pub(super) fn ckks_paco_bootstrap_direct_tmp_bytes<BE, F, K, Src>(
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
) -> Result<usize>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    paco_bootstrap_tmp_bytes(
        "ckks_paco_bootstrap_direct_tmp_bytes",
        module,
        output,
        input,
        context,
        keys,
        false,
    )
}

pub(super) fn ckks_paco_bootstrap_tmp_bytes<BE, F, K, Src>(
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
) -> Result<usize>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    paco_bootstrap_tmp_bytes("ckks_paco_bootstrap_tmp_bytes", module, output, input, context, keys, true)
}

/// Performs layout validation and rejects undersized scratch before an output
/// ciphertext or encapsulation temporary is mutated.
#[allow(clippy::too_many_arguments)]
pub(super) fn preflight<BE, F, K, Src>(
    op: &'static str,
    module: &Module<BE>,
    output: &CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    encapsulated: bool,
    scratch: &ScratchArena<'_, BE>,
) -> Result<((usize, usize), usize)>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    let output_meta = validate_runtime(op, module, context, output, input, keys)?;
    let (required, direct) = call_tmp_bytes_validated(op, module, output, input, context, keys, encapsulated)?;
    ckks_ensure!(
        scratch.available() >= required,
        "PaCo bootstrap needs {required} scratch bytes, but only {} are available",
        scratch.available(),
    );
    Ok((output_meta, direct))
}

/// Branch schedule for an input at `log_sparsity`: the number of branches
/// `kappa` and the coefficient stride between them.
///
/// A ciphertext at `log_sparsity = s` carries `M(X^(2^s))`, so its live
/// coefficients are the `N/2^s` multiples of `2^s`. One branch refreshes `C`
/// coefficient classes at gap `N/C` from position 0, and branch `b` is
/// evaluated on the input pre-rotated by `-b*stride`, so `kappa` branches
/// cover the multiples of `stride = N/(kappa*C)`. Taking
/// `kappa = N/(C*2^s)` makes that stride exactly `2^s`: every live
/// coefficient is refreshed once, and no branch spends work on a coefficient
/// the sparsity guarantees is zero.
pub(super) fn branch_schedule<BE: Backend, F: CKKSPaCoScalar>(
    op: &'static str,
    context: &PaCoContext<BE, F>,
    log_sparsity: usize,
) -> Result<(usize, usize)> {
    let (n, c) = (context.plan().n(), context.plan().c());
    let stride = u32::try_from(log_sparsity).ok().and_then(|log| 1usize.checked_shl(log));
    let live = stride.and_then(|stride| c.checked_mul(stride)).filter(|&live| live <= n);
    let (Some(stride), Some(live)) = (stride, live) else {
        let coefficients = stride.map_or(0, |stride| n / stride);
        return Err(invalid_operand(
            op,
            format!(
                "PaCo input at log_sparsity={log_sparsity} has {coefficients} live coefficients, fewer than the plan's C={c} classes"
            ),
        ));
    };
    ckks_ensure!(
        n.is_multiple_of(live),
        "PaCo C*2^log_sparsity={live} must divide the ring degree {n}"
    );
    let kappa = n / live;
    ckks_ensure!(
        kappa.is_power_of_two(),
        "PaCo branch count N/(C*2^log_sparsity)={kappa} is not a power of two"
    );
    Ok((kappa, stride))
}

pub(super) fn checked_branch_shift(branch: usize, stride: usize) -> Result<i64> {
    let shift = branch.checked_mul(stride).context("PaCo branch shift overflows usize")?;
    i64::try_from(shift)
        .context("PaCo branch shift does not fit i64")
        .map_err(Into::into)
}

/// Resolves and validates the dense-to-PaCo switching key an encapsulated
/// call requires, without touching the input ciphertext.
pub(super) fn validate_encapsulation_key<'a, BE, F, K, Src>(
    op: &'static str,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &'a K,
) -> Result<&'a K::SwitchingKey>
where
    BE: Backend,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    Src: CKKSCtBounds,
{
    let Some(switching_key) = keys.encapsulation_key() else {
        return Err(invalid_operand(
            op,
            "PaCo encapsulated bootstrap requires a dense-to-PaCo switching key",
        ));
    };
    ckks_ensure_operand!(
        op,
        input.n().as_usize() == context.plan().n(),
        "PaCo encapsulation input has incompatible degree {}",
        input.n()
    );
    ckks_ensure_operand!(op, input.rank().as_usize() == 1, "PaCo encapsulation input must have rank 1");
    let structured_size = input.k().as_usize().div_ceil(context.base2k().as_usize());
    let switching_key_view = GGLWEPreparedToBackendRef::to_backend_ref(switching_key);
    validate_gadget_backend_view(
        "PaCo encapsulation key",
        switching_key,
        &switching_key_view,
        context.plan().n(),
        context.base2k(),
        structured_size,
    )
    .map_err(|e| invalid_operand(op, e))?;
    ckks_ensure_operand!(
        op,
        switching_key.input_degree().as_usize() == context.plan().n()
            && switching_key.output_degree().as_usize() == context.plan().n(),
        "PaCo encapsulation-key input/output degrees must both equal {}",
        context.plan().n(),
    );
    ckks_ensure_operand!(
        op,
        input.k() <= switching_key.gglwe_layout().max_input_k(),
        "the input is wider than an encapsulation key's max_input_k"
    );
    Ok(switching_key)
}

/// Layout produced by dense-to-PaCo encapsulation. The key switch accepts an
/// input in a different limb radix, but its result must use the context radix
/// consumed by the compiled plaintexts and bootstrapping keys.
pub(super) fn encapsulated_input_layout<BE: Backend, F: CKKSPaCoScalar, Src: CKKSCtBounds>(
    input: &Src,
    context: &PaCoContext<BE, F>,
) -> CKKSLayout {
    CKKSLayout {
        glwe_layout: GLWELayout {
            n: input.n(),
            base2k: context.base2k(),
            k: input.k(),
            rank: input.rank(),
        },
        meta: input.meta(),
    }
}
