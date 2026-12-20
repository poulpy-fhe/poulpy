//! Generic tests of `poulpy-vhe`. Arithmetic backends run
//! [`vhe_capture_test_suite!`](crate::vhe_capture_test_suite) and proof backends run
//! [`vhe_backend_test_suite!`](crate::vhe_backend_test_suite).
//!
//! The values a session is fed and a verifier is given are computed with `poulpy-hal` operations on an arithmetic
//! backend, so a suite checks a proof system against the arithmetic it proves, not against a reimplementation of it.

use std::{
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
};

use poulpy_hal::{
    api::{
        ScalarZnxFillDistribution, SvpApplyDft, SvpApplyDftTmpBytes, SvpPPolAlloc, SvpPPolPrepare, VecZnxAdd, VecZnxAddAssign,
        VecZnxAddNoise, VecZnxAutomorphism, VecZnxBigAddAssign, VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigFromSmall,
        VecZnxBigNormalize, VecZnxBigNormalizeCarryTmpBytes, VecZnxBigNormalizeTmpBytes, VecZnxCopy, VecZnxDftAlloc,
        VecZnxFillUniformSource, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply, VecZnxIdftApplyTmpBytes,
        VecZnxNormalize, VecZnxNormalizeTmpBytes, VecZnxRotate, VecZnxSubAssign, VecZnxSwitchRing,
    },
    layouts::{Backend, Ring, ScratchOwned},
};

use crate::{
    layouts::{ProverBackend, ProverSession},
    oep::{VHECircuitPrepareImpl, VHECommitSizeImpl, VHEHandleImpl, VHEProofImpl, VHESessionImpl},
};

pub mod capture;
pub(crate) mod fixtures;
pub mod proof;
pub mod replay;

pub(crate) fn poisoned_scratch<BE: Backend>(bytes: usize) -> ScratchOwned<BE> {
    ScratchOwned {
        data: BE::from_host_bytes(&vec![0xA5; BE::scratch_aligned(bytes)]),
        _phantom: PhantomData,
    }
}

/// The message `call` panics with, or `None` when it returns.
pub(crate) fn refusal<T>(call: impl FnOnce() -> T) -> Option<String> {
    let error = catch_unwind(AssertUnwindSafe(call)).err()?;
    let message = error
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| error.downcast_ref::<String>().map(String::as_str));
    Some(message.expect("a refusal panics with a message").to_owned())
}

#[track_caller]
pub(crate) fn assert_refusal<T>(expected: &str, call: impl FnOnce() -> T) {
    assert_eq!(refusal(call).as_deref(), Some(expected));
}

/// As [`assert_refusal`], for a call on `session`, which then still waits for what it waited for.
#[track_caller]
pub(crate) fn assert_session_refusal<'a, P: ProverBackend, Rg: Ring, T>(
    session: &mut ProverSession<'a, P, Rg>,
    message: &str,
    call: impl FnOnce(&mut ProverSession<'a, P, Rg>) -> T,
) {
    let pending = |s: &ProverSession<'_, P, Rg>| (s.block(), s.pending(), s.pending_accumulators(), s.pending_carries());
    let before = pending(session);
    assert_refusal(message, || call(session));
    assert_eq!(pending(session), before);
}

/// The `poulpy-hal` operations the suite computes its values with, on the ring `Rg`, and the rotation of the
/// standard ring.
pub trait VHETestModule<BE: Backend, Rg: Ring>:
    ScalarZnxFillDistribution<BE, Rg>
    + SvpApplyDft<BE, Rg>
    + SvpApplyDftTmpBytes
    + SvpPPolAlloc<BE>
    + SvpPPolPrepare<BE, Rg>
    + VecZnxAdd<BE, Rg>
    + VecZnxAddAssign<BE, Rg>
    + VecZnxAddNoise<BE, Rg>
    + VecZnxAutomorphism<BE, Rg>
    + VecZnxBigAddAssign<BE, Rg>
    + VecZnxBigAddSmallAssign<BE, Rg>
    + VecZnxBigAlloc<BE>
    + VecZnxBigFromSmall<BE, Rg>
    + VecZnxBigNormalize<BE, Rg>
    + VecZnxBigNormalizeCarryTmpBytes
    + VecZnxGadgetDecompose<BE, Rg>
    + VecZnxGadgetDecomposeTmpBytes
    + VecZnxBigNormalizeTmpBytes
    + VecZnxCopy<BE, Rg>
    + VecZnxDftAlloc<BE>
    + VecZnxFillUniformSource<BE, Rg>
    + VecZnxIdftApply<BE, Rg>
    + VecZnxIdftApplyTmpBytes
    + VecZnxNormalize<BE, Rg>
    + VecZnxNormalizeTmpBytes
    + VecZnxRotate<BE>
    + VecZnxSubAssign<BE, Rg>
    + VecZnxSwitchRing<BE, Rg>
{
}

impl<M, BE: Backend, Rg: Ring> VHETestModule<BE, Rg> for M where
    M: ScalarZnxFillDistribution<BE, Rg>
        + SvpApplyDft<BE, Rg>
        + SvpApplyDftTmpBytes
        + SvpPPolAlloc<BE>
        + SvpPPolPrepare<BE, Rg>
        + VecZnxAdd<BE, Rg>
        + VecZnxAddAssign<BE, Rg>
        + VecZnxAddNoise<BE, Rg>
        + VecZnxAutomorphism<BE, Rg>
        + VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeCarryTmpBytes
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes
        + VecZnxBigNormalizeTmpBytes
        + VecZnxCopy<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxFillUniformSource<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxNormalize<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxRotate<BE>
        + VecZnxSubAssign<BE, Rg>
        + VecZnxSwitchRing<BE, Rg>
{
}

/// A proof system implementing every family, for values of the backend `BE` on the ring `Rg`.
pub trait VHETestProver<BE: Backend, Rg: Ring>:
    VHEHandleImpl + VHECircuitPrepareImpl<Rg> + VHESessionImpl<Rg> + VHECommitSizeImpl<BE> + VHEProofImpl<BE, Rg>
{
}

impl<P, BE: Backend, Rg: Ring> VHETestProver<BE, Rg> for P where
    P: VHEHandleImpl + VHECircuitPrepareImpl<Rg> + VHESessionImpl<Rg> + VHECommitSizeImpl<BE> + VHEProofImpl<BE, Rg>
{
}

/// Runs replay and both rings of capture. Capture covers the module degree `$n` and
/// twice the minimum backend degree when these differ.
/// Use a module degree of at least twice the minimum backend degree and a radix width in `8..=62`.
/// The transform must round-trip signed digits of up to `min(base2k, 12)` bits at the selected degrees.
/// Use qualified paths for arguments resolved inside the generated module.
#[macro_export]
macro_rules! vhe_capture_test_suite {
    (mod $modname:ident, backend = $backend:ty, prng = $prng:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        mod $modname {
            use ::poulpy_hal::{
                layouts::{Backend, ConjugateInvariant, Module, Standard},
                test_suite::{TestParams, sweep_degrees},
            };
            use $crate::test_suite::{capture::test_capture, replay};

            fn params() -> TestParams {
                let size: u64 = $n;
                let n = 2 * <$backend as Backend>::MIN_DEGREE;
                assert!(size >= n as u64 && (8..=62).contains(&$base2k));
                TestParams {
                    n,
                    size: size as usize,
                    base2k: $base2k,
                }
            }

            #[test]
            fn test_capture_standard() {
                let params = params();
                let module = Module::<$backend>::with_prng::<$prng>(params.size as u64);
                for n in sweep_degrees(&params) {
                    test_capture::<$backend, $prng, Standard>(&TestParams { n, ..params }, &module);
                }
            }

            #[test]
            fn test_capture_invariant() {
                let params = params();
                let module = Module::<$backend>::with_prng::<$prng>(params.size as u64);
                for n in sweep_degrees(&params) {
                    test_capture::<$backend, $prng, ConjugateInvariant>(&TestParams { n, ..params }, &module);
                }
            }

            #[test]
            fn test_replay_refill() {
                replay::test_replay_refill::<$backend>(&params());
            }

            #[test]
            fn test_replay_coverage() {
                replay::test_replay_coverage::<$backend>(&params());
            }

            #[test]
            fn test_replay_refusals() {
                replay::test_replay_refusals::<$backend>(&params());
            }
        }
    };
}

/// Runs the proof tests on the proof system `$prover` at `$params`, with values of `$backend` of degree `$n`
/// and radix width `$base2k`, on the ring `$ring` (`Standard` when omitted).
///
/// Use qualified paths for arguments resolved inside the generated module. The module degree must
/// be at least 16 and greater than the backend minimum so the degree tests can build a smaller module.
/// The values hold three limbs. Use a width in `8..=61` small enough for `$backend` to multiply two
/// digits of `$base2k` bits at degree `$n` exactly.
#[macro_export]
macro_rules! vhe_backend_test_suite {
    (mod $modname:ident, prover = $prover:ty, params = $params:expr, backend = $backend:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        $crate::vhe_backend_test_suite!(
            mod $modname,
            prover = $prover,
            params = $params,
            backend = $backend,
            ring = ::poulpy_hal::layouts::Standard,
            n = $n,
            base2k = $base2k,
        );
    };
    (mod $modname:ident, prover = $prover:ty, params = $params:expr, backend = $backend:ty, ring = $ring:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        mod $modname {
            use ::poulpy_hal::layouts::{Backend, MAX_RING_DEGREE, Module};

            fn module() -> Module<$backend> {
                let degree: u64 = $n;
                assert!(degree >= 16 && degree > <$backend as Backend>::MIN_DEGREE as u64 && degree <= MAX_RING_DEGREE);
                assert!((8..=61).contains(&$base2k));
                Module::<$backend>::new(degree)
            }

            #[test]
            fn test_vhe_signed_permutations() {
                $crate::test_suite::proof::test_vhe_signed_permutations::<$prover, $backend, $ring>(
                    &module(),
                    &$params,
                );
            }

            #[test]
            fn test_vhe_empty_blocks() {
                $crate::test_suite::proof::test_vhe_empty_blocks::<$prover, $backend, $ring>(
                    &module(),
                    &$params,
                );
            }

            #[test]
            fn test_vhe_encryption_proof() {
                $crate::test_suite::proof::test_vhe_encryption_proof::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_coins() {
                $crate::test_suite::proof::test_vhe_coins::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_circuit_proof() {
                $crate::test_suite::proof::test_vhe_circuit_proof::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_forwarded_input() {
                $crate::test_suite::proof::test_vhe_forwarded_input::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_anchored_keys() {
                $crate::test_suite::proof::test_vhe_anchored_keys::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_block_keys() {
                $crate::test_suite::proof::test_vhe_block_keys::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session() {
                $crate::test_suite::proof::test_vhe_session::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_graph() {
                $crate::test_suite::proof::test_vhe_graph::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_accumulators() {
                $crate::test_suite::proof::test_vhe_accumulators::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_carries() {
                $crate::test_suite::proof::test_vhe_carries::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_raw_sums() {
                $crate::test_suite::proof::test_vhe_raw_sums::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_replay_operands() {
                $crate::test_suite::proof::test_vhe_replay_operands::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_derive_preflight() {
                $crate::test_suite::proof::test_vhe_derive_preflight::<$prover, $backend, $ring>(
                    &module(),
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_derive() {
                $crate::test_suite::proof::test_vhe_session_derive::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_embedded_degrees() {
                $crate::test_suite::proof::test_vhe_embedded_degrees::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_digits() {
                $crate::test_suite::proof::test_vhe_digits::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_verify_refusals() {
                $crate::test_suite::proof::test_vhe_verify_refusals::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_module_degrees() {
                $crate::test_suite::proof::test_vhe_module_degrees::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_public_binding() {
                $crate::test_suite::proof::test_vhe_public_binding::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_operand_refusals() {
                $crate::test_suite::proof::test_vhe_operand_refusals::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }
        }
    };
}

/// Runs the transfer test from the proof backend `$from` to `$to`, two implementations of one proof system, each on
/// the host or on a device. Supply qualified paths and the same arithmetic parameters as
/// [`vhe_backend_test_suite!`]. The ring defaults to `Standard`.
#[macro_export]
macro_rules! vhe_backend_transfer_test_suite {
    (mod $modname:ident, from = $from:ty, from_params = $from_params:expr, to = $to:ty, to_params = $to_params:expr, backend = $backend:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        $crate::vhe_backend_transfer_test_suite!(
            mod $modname,
            from = $from,
            from_params = $from_params,
            to = $to,
            to_params = $to_params,
            backend = $backend,
            ring = ::poulpy_hal::layouts::Standard,
            n = $n,
            base2k = $base2k,
        );
    };
    (mod $modname:ident, from = $from:ty, from_params = $from_params:expr, to = $to:ty, to_params = $to_params:expr, backend = $backend:ty, ring = $ring:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        mod $modname {
            use ::poulpy_hal::layouts::Module;

            #[test]
            fn test_vhe_transfer() {
                $crate::test_suite::proof::test_vhe_transfer::<$from, $to, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$from_params,
                    &$to_params,
                );
            }
        }
    };
}
