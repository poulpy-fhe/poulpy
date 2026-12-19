//! Proof-system-generic tests of `poulpy-vhe`, instantiated by proof backend crates through
//! [`vhe_backend_test_suite!`](crate::vhe_backend_test_suite).
//!
//! The values a session is fed and a verifier is given are computed with `poulpy-hal` operations on an arithmetic
//! backend, so a suite checks a proof system against the arithmetic it proves, not against a model of it.

use poulpy_hal::{
    api::{
        ScalarZnxFillDistribution, SvpApplyDft, SvpApplyDftTmpBytes, SvpPPolAlloc, SvpPPolPrepare, VecZnxAdd, VecZnxAddAssign,
        VecZnxAddNoise, VecZnxAutomorphism, VecZnxBigAddAssign, VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigFromSmall,
        VecZnxBigNormalize, VecZnxBigNormalizeCarryTmpBytes, VecZnxBigNormalizeTmpBytes, VecZnxBigSubSmallAssign, VecZnxCopy,
        VecZnxDftAlloc, VecZnxFillUniformSource, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply,
        VecZnxIdftApplyTmpBytes, VecZnxNormalize, VecZnxNormalizeTmpBytes, VecZnxRotate, VecZnxSubAssign,
    },
    layouts::{Backend, Ring},
};

use crate::oep::{VHECircuitPrepareImpl, VHEHandleImpl, VHEProofImpl, VHESessionImpl};

pub mod capture;
pub(crate) mod fixtures;
pub mod proof;
pub mod replay;

#[track_caller]
pub(crate) fn assert_refusal<T>(expected: &str, call: impl FnOnce() -> T) {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let Err(error) = catch_unwind(AssertUnwindSafe(call)) else {
        panic!("expected a refusal")
    };
    let message = error
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| error.downcast_ref::<String>().map(String::as_str));
    assert_eq!(message, Some(expected));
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
    + VecZnxBigSubSmallAssign<BE, Rg>
    + VecZnxCopy<BE, Rg>
    + VecZnxDftAlloc<BE>
    + VecZnxFillUniformSource<BE, Rg>
    + VecZnxIdftApply<BE, Rg>
    + VecZnxIdftApplyTmpBytes
    + VecZnxNormalize<BE, Rg>
    + VecZnxNormalizeTmpBytes
    + VecZnxRotate<BE>
    + VecZnxSubAssign<BE, Rg>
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
        + VecZnxBigSubSmallAssign<BE, Rg>
        + VecZnxCopy<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxFillUniformSource<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxNormalize<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxRotate<BE>
        + VecZnxSubAssign<BE, Rg>
{
}

/// A proof system implementing every family, for values of the backend `BE` on the ring `Rg`.
pub trait VHETestProver<BE: Backend, Rg: Ring>:
    VHEHandleImpl + VHECircuitPrepareImpl<Rg> + VHESessionImpl<Rg> + VHEProofImpl<BE, Rg>
{
}

impl<P, BE: Backend, Rg: Ring> VHETestProver<BE, Rg> for P where
    P: VHEHandleImpl + VHECircuitPrepareImpl<Rg> + VHESessionImpl<Rg> + VHEProofImpl<BE, Rg>
{
}

/// Runs every `poulpy-vhe` test on the proof system `$prover` at `$params`, with values of `$backend` of degree `$n`
/// and radix width `$base2k`, on the ring `$ring` (`Standard` when omitted).
///
/// The values hold three limbs. `$base2k` is at least 8 and small enough for `$backend` to multiply two digits of
/// `$base2k` bits at degree `$n` exactly.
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
            use ::poulpy_hal::{api::ModuleNew, layouts::Module};



            #[test]
            fn vhe_encryption_proof() {
                $crate::test_suite::proof::test_vhe_encryption_proof::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_coins() {
                $crate::test_suite::proof::test_vhe_coins::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_circuit_proof() {
                $crate::test_suite::proof::test_vhe_circuit_proof::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_forwarded_input() {
                $crate::test_suite::proof::test_vhe_forwarded_input::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_anchored_keys() {
                $crate::test_suite::proof::test_vhe_anchored_keys::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_block_keys() {
                $crate::test_suite::proof::test_vhe_block_keys::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_session() {
                $crate::test_suite::proof::test_vhe_session::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_graph() {
                $crate::test_suite::proof::test_vhe_graph::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_accumulators() {
                $crate::test_suite::proof::test_vhe_accumulators::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_carries() {
                $crate::test_suite::proof::test_vhe_carries::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_raw_sums() {
                $crate::test_suite::proof::test_vhe_raw_sums::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n), $base2k, &$params,
                );
            }

            #[test]
            fn vhe_replay_operands() {
                $crate::test_suite::proof::test_vhe_replay_operands::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n), $base2k, &$params,
                );
            }

            #[test]
            fn vhe_derive_preflight() {
                $crate::test_suite::proof::test_vhe_derive_preflight::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n), &$params,
                );
            }

            #[test]
            fn vhe_session_derive() {
                $crate::test_suite::proof::test_vhe_session_derive::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_digits() {
                $crate::test_suite::proof::test_vhe_digits::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_verify_refusals() {
                $crate::test_suite::proof::test_vhe_verify_refusals::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_module_degrees() {
                $crate::test_suite::proof::test_vhe_module_degrees::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn vhe_public_binding() {
                $crate::test_suite::proof::test_vhe_public_binding::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }
            #[test]
            fn vhe_operand_refusals() {
                $crate::test_suite::proof::test_vhe_operand_refusals::<$prover, $backend, $ring>(
                    &Module::<$backend>::new($n),
                    $base2k,
                    &$params,
                );
            }
        }
    };
}

/// Runs the transfer test from the proof backend `$from` to `$to`, two implementations of one proof system, each on
/// the host or on a device, with values of `$backend` as [`vhe_backend_test_suite!`] takes them.
#[macro_export]
macro_rules! vhe_backend_transfer_test_suite {
    (mod $modname:ident, from = $from:ty, from_params = $from_params:expr, to = $to:ty, to_params = $to_params:expr, backend = $backend:ty, ring = $ring:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        mod $modname {
            use ::poulpy_hal::{api::ModuleNew, layouts::Module};

            #[test]
            fn vhe_transfer() {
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
