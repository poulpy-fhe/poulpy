//! Deterministic multi-branch PaCo evaluation.
//!
//! A branch rotates the exhausted ciphertext by one coefficient-class stride,
//! evaluates seqPaCo, and rotates the recovered class back. Sequential and
//! parallel drivers share that implementation. The parallel driver uses a
//! caller-bounded number of workers and a distinct backend [`Module`] handle
//! per worker; this avoids assuming that one backend handle is reentrant.
//!
//! Memory model: the per-branch **outputs** of the parallel driver are deliberately
//! heap-allocated (owned ciphertexts) rather than scratch-carved: they cross
//! worker-thread boundaries into the ordered merge and their count (`κ`) is
//! schedule-dependent. Stage-internal working memory, by contrast, comes from
//! each worker's own scratch arena (`PaCoWorker`), sized per worker, and the
//! sequential driver's branch output and the encapsulated input from the caller's.

use crate::layouts::CKKSCiphertextOwned;
use crate::{CKKSError, CKKSResult as Result, ckks_ensure, ckks_ensure_operand};
use poulpy_core::layouts::SetGLWEPlaintextInfos;
use poulpy_core::layouts::prepared::GGLWEPreparedToBackendRef;
use std::{sync::mpsc::sync_channel, thread};

use anyhow::Context;
use poulpy_core::{
    GLWEKeyswitch, GLWERotate,
    layouts::{GLWELayout, GLWEToBackendMut, GLWEToBackendRef, Rank, TorusPrecision},
};
use poulpy_hal::{
    api::ScratchOwnedBorrow,
    layouts::{Backend, Module, ScratchArena, ScratchOwned},
};

use super::{
    bootstrap::paco_bootstrap_branch_validated_into,
    preflight::{
        branch_schedule, branch_tmp_bytes_validated, checked_branch_shift, encapsulated_input_layout, preflight,
        validate_encapsulation_key,
    },
};
use crate::layouts::paco::{context::PaCoContext, keyset::PaCoKeys};
use crate::{
    CKKSCtBounds, GLWEPlaintextMeta, SetCKKSInfos,
    api::{CKKSAddOps, CKKSCopyOps, CKKSPaCoScalar},
    layouts::{CKKSCiphertextAlloc, CKKSCiphertextViewMut, PaCoWorker, ScratchArenaTakeCKKSCiphertext},
    oep::CKKSEncodingImpl,
};

#[derive(Clone, Copy)]
struct BranchExecution {
    shift: i64,
    output_meta: (usize, usize),
}

#[derive(Clone, Copy)]
struct ValidatedSchedule {
    kappa: usize,
    stride: usize,
    output_meta: (usize, usize),
    required_scratch: usize,
}

/// Evaluates one shifted branch into `output`, the shifted input carved from `scratch`.
fn run_branch_into<BE, F, K, Dst, Src>(
    module: &Module<BE>,
    output: &mut Dst,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    branch: BranchExecution,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    K: PaCoKeys<BE>,
    F: CKKSPaCoScalar,
    Dst: GLWEToBackendMut<BE> + CKKSCtBounds + SetCKKSInfos,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    let beta = paco_branch_encodings(module, input, context, branch.shift, scratch)?;
    paco_bootstrap_branch_validated_into::<BE, F, K, _, _>(
        module,
        output,
        input,
        context,
        keys,
        &beta,
        branch.output_meta,
        scratch,
    )?;
    if branch.shift != 0 {
        module.glwe_rotate_assign(branch.shift, output, scratch);
    }
    Ok(())
}

impl<BE: Backend, F: CKKSPaCoScalar> PaCoContext<BE, F> {
    /// Monomial shifts of the branches, in the order of the four encodings per branch.
    pub fn branch_shifts(&self, log_sparsity: usize) -> Result<impl ExactSizeIterator<Item = i64>> {
        let (count, stride) = branch_schedule("PaCoContext::branch_shifts", self, log_sparsity)?;
        checked_branch_shift(count - 1, stride)?;
        Ok((0..count).map(move |branch| (branch * stride) as i64))
    }
}

/// Encodes the four public plaintexts of a branch from its original ciphertext and agreed monomial shift.
/// The verifier uses the same normalization, rotation, and scalar-precision encoder as the evaluation.
/// Size its workspace with [`super::paco_branch_encodings_tmp_bytes`].
pub fn paco_branch_encodings<BE, F, Src>(
    module: &Module<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    shift: i64,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<[crate::layouts::CKKSPlaintextOwned<BE>; 4]>
where
    BE: crate::oep::CKKSPaCoCoeffEncodingImpl + CKKSEncodingImpl<F> + crate::oep::CKKSCopyImpl + poulpy_core::oep::GLWERotateImpl,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
    F: CKKSPaCoScalar,
{
    BE::ckks_paco_branch_coeff_encodings(module, input, context, shift, scratch)
}

/// Runs a backend encoder after the scheduled branch rotation, using the original view at shift zero.
pub fn with_paco_branch<BE, F, Src, T>(
    module: &Module<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    shift: i64,
    scratch: &mut ScratchArena<'_, BE>,
    encode: impl FnOnce(&crate::layouts::CKKSCiphertextViewRef<'_, BE>, &mut ScratchArena<'_, BE>) -> Result<T>,
) -> Result<T>
where
    BE: crate::oep::CKKSPaCoCoeffEncodingImpl + CKKSEncodingImpl<F> + crate::oep::CKKSCopyImpl + poulpy_core::oep::GLWERotateImpl,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
    F: CKKSPaCoScalar,
{
    use crate::layouts::CKKSCiphertextViewRef;
    ckks_ensure!(
        scratch.available() >= super::paco_branch_encodings_tmp_bytes(module, input, context, shift != 0)?,
        "PaCo branch encoding: scratch below its query"
    );
    if shift == 0 {
        return encode(&CKKSCiphertextViewRef::of(&input.to_backend_ref()), scratch);
    }
    let (count, stride) = branch_schedule("ckks_paco_coeff_encodings", context, input.log_sparsity())?;
    ckks_ensure!(
        shift > 0 && (shift as usize).is_multiple_of(stride) && (shift as usize) / stride < count,
        "PaCo shift is outside the branch schedule"
    );

    let (mut rotated, mut rest) = scratch.borrow().take_ckks_ciphertext_like_scratch(input);
    module.ckks_copy(&mut rotated, input, &mut rest.borrow())?;
    module.glwe_rotate_assign(-shift, &mut rotated, &mut rest.borrow());
    encode(&CKKSCiphertextViewRef::of(&rotated.to_backend_ref()), &mut rest)
}

fn set_recombined_sparsity<BE: Backend, F: CKKSPaCoScalar>(
    output: &mut CKKSCiphertextOwned<BE>,
    context: &PaCoContext<BE, F>,
    kappa: usize,
) -> Result<()> {
    let active = kappa
        .checked_mul(context.plan().c())
        .context("PaCo kappa*C overflows usize")?;
    let gap = context.plan().n() / active;
    ckks_ensure!(gap.is_power_of_two(), "PaCo recombination gap {gap} is not a power of two");
    output.set_log_sparsity(gap.trailing_zeros() as usize);
    Ok(())
}

/// Sequential direct-mode driver.
pub(super) fn ckks_paco_bootstrap_direct_into<BE, F, K, Src>(
    module: &Module<BE>,
    output: &mut CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    K: PaCoKeys<BE>,
    F: CKKSPaCoScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    const OP: &str = "ckks_paco_bootstrap_direct_into";
    let (kappa, stride) = branch_schedule(OP, context, input.log_sparsity())?;
    let (output_meta, required_scratch) = preflight(OP, module, output, input, context, keys, false, scratch)?;
    let schedule = ValidatedSchedule {
        kappa,
        stride,
        output_meta,
        required_scratch,
    };
    paco_bootstrap_direct_validated_into::<BE, F, K, _>(module, output, input, context, keys, schedule, scratch)
}

/// Runs the sequential branch schedule after the public-call preflight has
/// validated the common ciphertext, context, and key invariants once.
fn paco_bootstrap_direct_validated_into<BE, F, K, Src>(
    module: &Module<BE>,
    output: &mut CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    schedule: ValidatedSchedule,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    K: PaCoKeys<BE>,
    F: CKKSPaCoScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    ckks_ensure!(
        scratch.available() >= schedule.required_scratch,
        "PaCo direct branch needs {} scratch bytes, but only {} are available",
        schedule.required_scratch,
        scratch.available(),
    );
    run_branch_into::<BE, F, K, _, _>(
        module,
        output,
        input,
        context,
        keys,
        BranchExecution {
            shift: 0,
            output_meta: schedule.output_meta,
        },
        scratch,
    )?;
    if schedule.kappa == 1 {
        return set_recombined_sparsity(output, context, schedule.kappa);
    }
    // Each branch overwrites the whole branch output through its final copy, so one carve serves every branch.
    let (mut branch_output, mut scratch_rest) = scratch
        .borrow()
        .take_ckks_ciphertext_scratch(output, GLWEPlaintextMeta::default());
    for branch in 1..schedule.kappa {
        run_branch_into::<BE, F, K, _, _>(
            module,
            &mut branch_output,
            input,
            context,
            keys,
            BranchExecution {
                shift: checked_branch_shift(branch, schedule.stride)?,
                output_meta: schedule.output_meta,
            },
            &mut scratch_rest.borrow(),
        )?;
        module.ckks_add_assign(output, &branch_output, &mut scratch_rest.borrow())?;
    }
    set_recombined_sparsity(output, context, schedule.kappa)
}

/// Performs the optional dense-to-PaCo switch once, into a ciphertext carved from
/// `scratch`, preserving the exhausted ciphertext metadata for the direct branch
/// driver, which runs on the returned remainder.
fn encapsulate_input<'s, BE, F, K, Src>(
    op: &'static str,
    module: &Module<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    scratch: ScratchArena<'s, BE>,
) -> Result<(CKKSCiphertextViewMut<'s, BE>, ScratchArena<'s, BE>)>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    F: CKKSPaCoScalar,
    K: PaCoKeys<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    let switching_key = validate_encapsulation_key(op, input, context, keys)?;

    let (mut structured, mut scratch) = scratch.take_ckks_ciphertext_like_scratch(&encapsulated_input_layout(input, context));
    module.glwe_keyswitch(&mut structured, input, &switching_key.to_backend_ref(), &mut scratch.borrow());
    structured.set_meta_checked(input.meta())?;
    Ok((structured, scratch))
}

/// Sequential encapsulated driver.
pub(super) fn ckks_paco_bootstrap_into<BE, F, K, Src>(
    module: &Module<BE>,
    output: &mut CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    K: PaCoKeys<BE>,
    F: CKKSPaCoScalar,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    const OP: &str = "ckks_paco_bootstrap_into";
    let (kappa, stride) = branch_schedule(OP, context, input.log_sparsity())?;
    let (output_meta, required_scratch) = preflight(OP, module, output, input, context, keys, true, scratch)?;
    let schedule = ValidatedSchedule {
        kappa,
        stride,
        output_meta,
        required_scratch,
    };
    let (structured, mut scratch_rest) = encapsulate_input(OP, module, input, context, keys, scratch.borrow())?;
    paco_bootstrap_direct_validated_into::<BE, F, K, _>(module, output, &structured, context, keys, schedule, &mut scratch_rest)
}

/// Parallel direct-mode driver with reusable caller-owned workers and ordered
/// recombination.
#[allow(
    clippy::too_many_arguments,
    reason = "the internal driver mirrors the explicit caller-allocated public parallel operation"
)]
pub(super) fn ckks_paco_bootstrap_parallel_direct_into<BE, F, K, Src>(
    module: &Module<BE>,
    output: &mut CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    workers: &mut [PaCoWorker<BE>],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    K: PaCoKeys<BE> + Sync,
    F: CKKSPaCoScalar,
    ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds + Sync,
{
    const OP: &str = "ckks_paco_bootstrap_parallel_direct_into";
    let (kappa, stride) = branch_schedule(OP, context, input.log_sparsity())?;
    check_worker_degrees(OP, context, workers, kappa)?;
    let (output_meta, required_scratch) = preflight(OP, module, output, input, context, keys, false, scratch)?;
    let schedule = ValidatedSchedule {
        kappa,
        stride,
        output_meta,
        required_scratch,
    };
    paco_bootstrap_parallel_direct_validated_into::<BE, F, K, _>(module, output, input, context, keys, schedule, workers, scratch)
}

/// Runs the bounded branch pool after the common runtime preflight.
#[allow(
    clippy::too_many_arguments,
    reason = "validated schedule state is kept separate from the caller-owned execution resources"
)]
fn paco_bootstrap_parallel_direct_validated_into<BE, F, K, Src>(
    module: &Module<BE>,
    output: &mut CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    schedule: ValidatedSchedule,
    workers: &mut [PaCoWorker<BE>],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    K: PaCoKeys<BE> + Sync,
    F: CKKSPaCoScalar,
    ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds + Sync,
{
    // The caller thread evaluates branch zero while the remaining execution
    // contexts each receive their own Module and scratch arena.
    let background_workers = workers.len().min(schedule.kappa.saturating_sub(1));
    // Validate every borrowed execution context before any branch can mutate
    // the output or caller scratch. Scratch is queried on the worker's own
    // module because backend handles may have configuration-specific bounds.
    for (worker, worker_context) in workers[..background_workers].iter_mut().enumerate() {
        let (worker_module, worker_scratch) = worker_context.parts_mut();
        let worker_required = branch_tmp_bytes_validated(worker_module, output, input, context, keys)
            .with_context(|| format!("cannot size PaCo worker {} scratch", worker + 1))?;
        let worker_available = worker_scratch.borrow().available();
        ckks_ensure!(
            worker_available >= worker_required,
            "PaCo worker {} needs {} scratch bytes, but only {} are available",
            worker + 1,
            worker_required,
            worker_available,
        );
    }

    if BE::ORDERED_BRANCHES || background_workers == 0 {
        return paco_bootstrap_direct_validated_into::<BE, F, K, _>(module, output, input, context, keys, schedule, scratch);
    }

    // Per-worker one-slot channels keep peak branch-result storage
    // O(workers.len()), while round-robin receives preserve exact sequential
    // branch order. All predictable worker errors were rejected above before
    // the caller-owned output is touched.
    thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(background_workers);
        let mut receivers = Vec::with_capacity(background_workers);
        let mut spawn_error = None;
        for (worker, worker_context) in workers[..background_workers].iter_mut().enumerate() {
            let (worker_module, worker_scratch) = worker_context.parts_mut();
            let (sender, receiver) = sync_channel(1);
            let spawn = thread::Builder::new()
                .name(format!("paco-{}", worker + 1))
                .spawn_scoped(scope, move || {
                    for branch in ((worker + 1)..schedule.kappa).step_by(background_workers) {
                        let result = (|| -> Result<(usize, CKKSCiphertextOwned<BE>)> {
                            let mut branch_output = worker_module.ckks_ciphertext_alloc_from_glwe_infos(&GLWELayout {
                                n: input.n(),
                                base2k: context.base2k(),
                                k: TorusPrecision(schedule.output_meta.1 as u32),
                                rank: Rank(1),
                            });
                            run_branch_into::<BE, F, K, _, _>(
                                worker_module,
                                &mut branch_output,
                                input,
                                context,
                                keys,
                                BranchExecution {
                                    shift: checked_branch_shift(branch, schedule.stride)?,
                                    output_meta: schedule.output_meta,
                                },
                                &mut worker_scratch.borrow(),
                            )
                            .with_context(|| format!("PaCo worker {} failed branch {branch}", worker + 1))?;
                            Ok((branch, branch_output))
                        })();
                        let failed = result.is_err();
                        if sender.send(result).is_err() || failed {
                            return;
                        }
                    }
                });
            match spawn {
                Ok(handle) => {
                    handles.push((worker + 1, handle));
                    receivers.push(receiver);
                }
                Err(error) => {
                    spawn_error = Some(CKKSError::Internal(::anyhow::anyhow!(
                        "cannot spawn PaCo worker {}: {error}",
                        worker + 1
                    )));
                    break;
                }
            }
        }

        // This runs concurrently with all successfully spawned workers and
        // never shares the caller's Module handle with another thread.
        let branch_zero = if spawn_error.is_none() {
            run_branch_into::<BE, F, K, _, _>(
                module,
                output,
                input,
                context,
                keys,
                BranchExecution {
                    shift: 0,
                    output_meta: schedule.output_meta,
                },
                scratch,
            )
            .context("PaCo caller context failed branch 0")
        } else {
            Ok(())
        };

        let mut evaluation_error = spawn_error.or_else(|| branch_zero.err().map(CKKSError::from));
        if evaluation_error.is_none() {
            for expected in 1..schedule.kappa {
                let worker = (expected - 1) % background_workers;
                match receivers[worker].recv() {
                    Ok(Ok((branch, branch_output))) if branch == expected => {
                        if let Err(error) = module
                            .ckks_add_assign(output, &branch_output, scratch)
                            .with_context(|| format!("cannot recombine PaCo branch {expected}"))
                        {
                            evaluation_error = Some(CKKSError::from(error));
                            break;
                        }
                    }
                    Ok(Ok((branch, _))) => {
                        evaluation_error = Some(CKKSError::Internal(::anyhow::anyhow!(
                            "PaCo worker returned branch {branch}, expected deterministic branch {expected}"
                        )));
                        break;
                    }
                    Ok(Err(error)) => {
                        evaluation_error = Some(error);
                        break;
                    }
                    Err(error) => {
                        evaluation_error = Some(CKKSError::Internal(::anyhow::anyhow!(
                            "PaCo worker for branch {expected} disconnected: {error}"
                        )));
                        break;
                    }
                }
            }
        }

        // Dropping receivers unblocks any worker whose bounded send was
        // waiting after another branch failed.
        drop(receivers);
        for (worker, handle) in handles {
            if handle.join().is_err() && evaluation_error.is_none() {
                evaluation_error = Some(CKKSError::Internal(::anyhow::anyhow!("PaCo worker {worker} thread panicked")));
            }
        }

        if let Some(error) = evaluation_error {
            return Err(error);
        }
        Ok(())
    })?;
    set_recombined_sparsity(output, context, schedule.kappa)
}

/// `InvalidOperand` for `op` unless every worker that runs one of the `kappa` branches serves the plan's degree.
fn check_worker_degrees<BE, F>(
    op: &'static str,
    context: &PaCoContext<BE, F>,
    workers: &mut [PaCoWorker<BE>],
    kappa: usize,
) -> Result<()>
where
    BE: Backend,
    ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
{
    let background_workers = workers.len().min(kappa.saturating_sub(1));
    for (worker, worker_context) in workers[..background_workers].iter_mut().enumerate() {
        let (worker_module, _) = worker_context.parts_mut();
        ckks_ensure_operand!(
            op,
            context.plan().n() <= worker_module.n(),
            "PaCo plan degree {} exceeds the module degree {} of worker {}",
            context.plan().n(),
            worker_module.n(),
            worker + 1,
        );
    }
    Ok(())
}

/// Parallel encapsulated driver. Encapsulation is deliberately performed once
/// on the caller's module before read-only branch sharing begins.
#[allow(
    clippy::too_many_arguments,
    reason = "the internal driver mirrors the explicit caller-allocated public parallel operation"
)]
pub(super) fn ckks_paco_bootstrap_parallel_into<BE, F, K, Src>(
    module: &Module<BE>,
    output: &mut CKKSCiphertextOwned<BE>,
    input: &Src,
    context: &PaCoContext<BE, F>,
    keys: &K,
    workers: &mut [PaCoWorker<BE>],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: super::PaCoBackend + CKKSEncodingImpl<F>,
    K: PaCoKeys<BE> + Sync,
    F: CKKSPaCoScalar,
    ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
    Src: GLWEToBackendRef<BE> + CKKSCtBounds,
{
    const OP: &str = "ckks_paco_bootstrap_parallel_into";
    let (kappa, stride) = branch_schedule(OP, context, input.log_sparsity())?;
    check_worker_degrees(OP, context, workers, kappa)?;
    let (output_meta, required_scratch) = preflight(OP, module, output, input, context, keys, true, scratch)?;
    let schedule = ValidatedSchedule {
        kappa,
        stride,
        output_meta,
        required_scratch,
    };
    let (structured, mut scratch_rest) = encapsulate_input(OP, module, input, context, keys, scratch.borrow())?;
    paco_bootstrap_parallel_direct_validated_into::<BE, F, K, _>(
        module,
        output,
        &structured.to_backend_view_ref(),
        context,
        keys,
        schedule,
        workers,
        &mut scratch_rest,
    )
}
