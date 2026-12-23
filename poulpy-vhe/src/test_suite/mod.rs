//! Generic tests of `poulpy-vhe`. Arithmetic backends run
//! [`vhe_capture_test_suite!`](crate::vhe_capture_test_suite), proof backends run
//! [`vhe_backend_test_suite!`](crate::vhe_backend_test_suite) on each ring and
//! [`vhe_backend_rings_test_suite!`](crate::vhe_backend_rings_test_suite) across both, and two implementations of one proof system run
//! [`vhe_backend_transfer_test_suite!`](crate::vhe_backend_transfer_test_suite) for their opening transfers.
//!
//! The values a session is fed and a verifier is given are computed with `poulpy-hal` operations on an arithmetic
//! backend, so a suite checks a proof system against the arithmetic it proves. Where a suite needs what a circuit
//! states between those operations, the sum a term puts on each limb, a host model places the limbs, and the
//! carry fixtures size their output as the derivation does.

use std::{
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
};

use poulpy_hal::{
    api::{
        ModuleNew, ScalarZnxFillDistribution, SvpApplyDft, SvpApplyDftTmpBytes, SvpPPolAlloc, SvpPPolPrepare, VecZnxAdd,
        VecZnxAddAssign, VecZnxAddNoise, VecZnxAutomorphism, VecZnxBigAddAssign, VecZnxBigAddSmallAssign, VecZnxBigAlloc,
        VecZnxBigFromSmall, VecZnxBigNormalize, VecZnxBigNormalizeCarryTmpBytes, VecZnxBigNormalizeTmpBytes, VecZnxCopy,
        VecZnxDftAlloc, VecZnxFillUniformSource, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes, VecZnxIdftApply,
        VecZnxIdftApplyTmpBytes, VecZnxNormalize, VecZnxNormalizeTmpBytes, VecZnxRotate, VecZnxSubAssign, VecZnxSwitchRing,
    },
    layouts::{Backend, MAX_RING_DEGREE, Module, Ring, ScratchOwned},
};

use crate::{
    layouts::{ProverBackend, ProverSession},
    oep::{
        VHECircuitPrepareImpl, VHECommitImpl, VHECommitSizeImpl, VHEHandleImpl, VHESessionFeedImpl, VHESessionImpl, VHEVerifyImpl,
    },
};

pub mod capture;
pub mod derive;
pub(crate) mod fixtures;
pub mod proof;
pub mod replay;
pub(crate) mod retag;
pub mod rings;

pub(crate) fn poisoned_scratch<BE: Backend>(bytes: usize) -> ScratchOwned<BE> {
    ScratchOwned {
        data: BE::from_host_bytes(&vec![0xA5; BE::scratch_aligned(bytes)]),
        _phantom: PhantomData,
    }
}

/// The message `call` panics with, or `None` when it returns. Public for the tests a backend crate writes by hand.
#[doc(hidden)]
pub fn refusal<T>(call: impl FnOnce() -> T) -> Option<String> {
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
pub(crate) fn assert_session_refusal<'a, P: ProverBackend, T>(
    session: &mut ProverSession<'a, P>,
    message: &str,
    call: impl FnOnce(&mut ProverSession<'a, P>) -> T,
) {
    let pending = |s: &ProverSession<'_, P>| (s.block(), s.pending(), s.pending_accumulators(), s.pending_carries());
    let before = pending(session);
    assert_refusal(message, || call(session));
    assert_eq!(pending(session), before);
}

/// The module of degree `degree` the proof suites run on, once their envelope is checked: a degree of at least 16,
/// above the minimum of the backend and at most [`MAX_RING_DEGREE`], and a radix width in `8..=61`.
#[doc(hidden)]
pub fn proof_suite_module<BE: Backend>(degree: u64, base2k: usize) -> Module<BE>
where
    Module<BE>: ModuleNew<BE>,
{
    assert!(
        degree >= 16 && degree > BE::MIN_DEGREE as u64 && degree <= MAX_RING_DEGREE,
        "the proof suites run at a module degree of at least 16, above the backend minimum"
    );
    assert!((8..=61).contains(&base2k), "the proof suites run at a radix width in 8..=61");
    Module::<BE>::new(degree)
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
    VHEHandleImpl
    + VHECircuitPrepareImpl
    + VHESessionImpl
    + VHECommitSizeImpl<BE>
    + VHECommitImpl<BE, Rg>
    + VHESessionFeedImpl<BE, Rg>
    + VHEVerifyImpl<BE>
{
}

impl<P, BE: Backend, Rg: Ring> VHETestProver<BE, Rg> for P where
    P: VHEHandleImpl
        + VHECircuitPrepareImpl
        + VHESessionImpl
        + VHECommitSizeImpl<BE>
        + VHECommitImpl<BE, Rg>
        + VHESessionFeedImpl<BE, Rg>
        + VHEVerifyImpl<BE>
{
}

/// Runs the tests of `poulpy-vhe` that need an arithmetic backend and no proof system on `$backend`, every module
/// drawing under the PRNG `$prng`: capture on both rings, at `$base2k` and at the full radix width 62; the plain
/// forwarders and the word layouts of [`Capturing`](crate::capture::Capturing) against `$backend`; replay; the default
/// of `vhe_session_derive` on both rings, each column it feeds compared with the one its statement gives; and the
/// masks ([`proof::test_vhe_verify_masks_host`]), carries ([`proof::test_vhe_session_feed_carry_arithmetic`]) and
/// accumulators ([`proof::test_vhe_session_feed_accumulator_arithmetic`]) the proof suites compute.
/// `$n` is the degree of the module of capture and arithmetic, the `N` of the module, not an operand degree: capture
/// covers it and twice the minimum backend degree when these differ, and derivation runs at the latter.
/// Use a module degree of at least 16 and of twice the minimum backend degree, a backend whose minimum degree is at
/// least 8, and a radix width in `8..=61` for which a product of two digits at that degree is exact on `$backend`.
/// The transform must round-trip signed digits of up to `min(base2k, 12)` bits at the selected degrees.
/// The backend implements every family of `poulpy-hal` on both rings, and the sampling of `$prng`.
/// Use qualified paths for arguments resolved inside the generated module.
#[macro_export]
macro_rules! vhe_capture_test_suite {
    (mod $modname:ident, backend = $backend:ty, prng = $prng:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        mod $modname {
            use ::poulpy_hal::{
                layouts::{Backend, ConjugateInvariant, Module, Standard},
                test_suite::{TestParams, sweep_degrees},
            };
            use $crate::test_suite::{capture, derive, proof, replay};

            fn params() -> TestParams {
                let size: u64 = $n;
                let n = 2 * <$backend as Backend>::MIN_DEGREE;
                assert!(
                    size >= 16 && size >= n as u64 && (8..=61).contains(&$base2k),
                    "the capture suite runs at a module degree of at least 16 and a radix width in 8..=61"
                );
                assert!(
                    n >= 16,
                    "the capture suite derives at twice the minimum backend degree, at least 16"
                );
                TestParams {
                    n,
                    size: size as usize,
                    base2k: $base2k,
                }
            }

            fn module() -> Module<$backend> {
                Module::<$backend>::with_prng::<$prng>(params().size as u64)
            }

            #[test]
            fn test_capture_standard() {
                let (params, module) = (params(), module());
                for n in sweep_degrees(&params) {
                    capture::test_capture::<$backend, $prng, Standard>(&TestParams { n, ..params }, &module);
                }
            }

            #[test]
            fn test_capture_invariant() {
                let (params, module) = (params(), module());
                for n in sweep_degrees(&params) {
                    capture::test_capture::<$backend, $prng, ConjugateInvariant>(&TestParams { n, ..params }, &module);
                }
            }

            #[test]
            fn test_capture_full_radix() {
                let (params, module) = (TestParams { base2k: 62, ..params() }, module());
                capture::test_capture::<$backend, $prng, Standard>(&params, &module);
                capture::test_capture::<$backend, $prng, ConjugateInvariant>(&params, &module);
            }

            #[test]
            fn test_capture_forwarding_standard() {
                let (params, module) = (params(), module());
                for n in sweep_degrees(&params) {
                    capture::test_capture_forwarding::<$backend, Standard>(&TestParams { n, ..params }, &module);
                }
            }

            #[test]
            fn test_capture_forwarding_invariant() {
                let (params, module) = (params(), module());
                for n in sweep_degrees(&params) {
                    capture::test_capture_forwarding::<$backend, ConjugateInvariant>(&TestParams { n, ..params }, &module);
                }
            }

            #[test]
            fn test_capture_forwarding_ring_free() {
                let (params, module) = (params(), module());
                for n in sweep_degrees(&params) {
                    capture::test_capture_forwarding_ring_free::<$backend>(&TestParams { n, ..params }, &module);
                }
            }

            #[test]
            fn test_capture_word_layouts() {
                let (params, module) = (params(), module());
                let params = TestParams {
                    n: params.size,
                    ..params
                };
                capture::test_capture_word_layouts::<$backend, Standard>(&params, &module);
                capture::test_capture_word_layouts::<$backend, ConjugateInvariant>(&params, &module);
            }

            #[test]
            fn test_replay_refill() {
                replay::test_replay_refill::<$backend, $prng>(&params());
            }

            #[test]
            fn test_replay_coverage() {
                replay::test_replay_coverage::<$backend, $prng>(&params());
            }

            #[test]
            fn test_replay_refusals() {
                replay::test_replay_refusals::<$backend, $prng>(&params());
            }

            #[test]
            fn test_replay_binding_storage() {
                replay::test_replay_binding_storage::<$backend, $prng>(&params());
            }

            #[test]
            fn test_replay_uniform_declarations() {
                replay::test_replay_uniform_declarations::<$backend, $prng>(&params());
            }

            #[test]
            fn test_replay_committed_constants() {
                replay::test_replay_committed_constants::<$backend, $prng>(&params());
            }

            #[test]
            fn test_vhe_session_derive_reads_once_and_erases() {
                let params = params();
                derive::test_vhe_session_derive_reads_once_and_erases::<$backend, $prng, Standard>(&params);
                derive::test_vhe_session_derive_reads_once_and_erases::<$backend, $prng, ConjugateInvariant>(&params);
            }

            #[test]
            fn test_vhe_session_derive_manual_full_width_constants() {
                let params = params();
                derive::test_vhe_session_derive_manual_full_width_constants::<$backend, $prng, Standard>(&params);
                derive::test_vhe_session_derive_manual_full_width_constants::<$backend, $prng, ConjugateInvariant>(&params);
            }

            #[test]
            fn test_vhe_session_derive_retained_copies() {
                let params = params();
                derive::test_vhe_session_derive_retained_copies::<$backend, $prng, Standard>(&params);
                derive::test_vhe_session_derive_retained_copies::<$backend, $prng, ConjugateInvariant>(&params);
            }

            #[test]
            fn test_vhe_session_derive_sampled_and_raw_feeds() {
                let params = params();
                derive::test_vhe_session_derive_sampled_and_raw_feeds::<$backend, $prng, Standard>(&params);
                derive::test_vhe_session_derive_sampled_and_raw_feeds::<$backend, $prng, ConjugateInvariant>(&params);
            }

            #[test]
            fn test_vhe_session_derive_propagated_widths() {
                let params = params();
                derive::test_vhe_session_derive_propagated_widths::<$backend, $prng, Standard>(&params);
                derive::test_vhe_session_derive_propagated_widths::<$backend, $prng, ConjugateInvariant>(&params);
            }

            #[test]
            fn test_vhe_session_derive_signed_raw_sums() {
                let params = params();
                derive::test_vhe_session_derive_signed_raw_sums::<$backend, $prng, Standard>(&params);
                derive::test_vhe_session_derive_signed_raw_sums::<$backend, $prng, ConjugateInvariant>(&params);
            }

            #[test]
            fn test_vhe_verify_masks_host_standard() {
                proof::test_vhe_verify_masks_host::<$backend, Standard>(&module(), params().base2k);
            }

            #[test]
            fn test_vhe_verify_masks_host_invariant() {
                proof::test_vhe_verify_masks_host::<$backend, ConjugateInvariant>(&module(), params().base2k);
            }

            #[test]
            fn test_vhe_session_feed_carry_arithmetic_standard() {
                proof::test_vhe_session_feed_carry_arithmetic::<$backend, Standard>(&module(), params().base2k);
            }

            #[test]
            fn test_vhe_session_feed_carry_arithmetic_invariant() {
                proof::test_vhe_session_feed_carry_arithmetic::<$backend, ConjugateInvariant>(&module(), params().base2k);
            }

            #[test]
            fn test_vhe_session_feed_accumulator_arithmetic_standard() {
                proof::test_vhe_session_feed_accumulator_arithmetic::<$backend, Standard>(&module(), params().base2k);
            }

            #[test]
            fn test_vhe_session_feed_accumulator_arithmetic_invariant() {
                proof::test_vhe_session_feed_accumulator_arithmetic::<$backend, ConjugateInvariant>(&module(), params().base2k);
            }
        }
    };
}

/// Runs the proof tests on the proof system `$prover` at `$params`, with values of `$backend` of degree `$n`
/// and radix width `$base2k`, on the ring `$ring` (`Standard` when omitted).
///
/// The fixtures include secret inputs. Use a system with [zero knowledge](crate::ProverBackend::ZERO_KNOWLEDGE)
/// or a transparent system built for tests. A system limited to public statements can run the applicable
/// [individual tests](crate::test_suite::proof) directly.
///
/// Use qualified paths for arguments resolved inside the generated module. The module degree must
/// be at least 16 and greater than the backend minimum so the degree tests can build a smaller module
/// ([`proof_suite_module`]). The modules draw under ChaCha8, so a sampled value is proven under that PRNG alone.
/// The values hold three limbs. Use a width in `8..=61` small enough for `$backend` to
/// multiply two digits of `$base2k` bits at degree `$n` exactly.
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
            use ::poulpy_hal::layouts::Module;

            fn module() -> Module<$backend> {
                $crate::test_suite::proof_suite_module::<$backend>($n, $base2k)
            }

            #[test]
            fn test_vhe_verify_signed_permutations() {
                $crate::test_suite::proof::test_vhe_verify_signed_permutations::<$prover, $backend, $ring>(
                    &module(),
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_open_empty_blocks() {
                $crate::test_suite::proof::test_vhe_session_open_empty_blocks::<$prover, $backend, $ring>(
                    &module(),
                    &$params,
                );
            }

            #[test]
            fn test_vhe_verify_encryption() {
                $crate::test_suite::proof::test_vhe_verify_encryption::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_coins() {
                $crate::test_suite::proof::test_vhe_session_coins::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_verify_circuit() {
                $crate::test_suite::proof::test_vhe_verify_circuit::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_verify_forwarded_input() {
                $crate::test_suite::proof::test_vhe_verify_forwarded_input::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_verify_anchored_keys() {
                $crate::test_suite::proof::test_vhe_verify_anchored_keys::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_feed_block_keys() {
                $crate::test_suite::proof::test_vhe_session_feed_block_keys::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_feed_wired_blocks() {
                $crate::test_suite::proof::test_vhe_session_feed_wired_blocks::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_feed_graph() {
                $crate::test_suite::proof::test_vhe_session_feed_graph::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_feed_accumulator() {
                $crate::test_suite::proof::test_vhe_session_feed_accumulator::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_feed_carry() {
                $crate::test_suite::proof::test_vhe_session_feed_carry::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_feed_accumulator_at() {
                $crate::test_suite::proof::test_vhe_session_feed_accumulator_at::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_derive_replay_operands() {
                $crate::test_suite::proof::test_vhe_session_derive_replay_operands::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_derive_preflight() {
                $crate::test_suite::proof::test_vhe_session_derive_preflight::<$prover, $backend, $ring>(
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
            fn test_vhe_verify_embedded_degrees() {
                $crate::test_suite::proof::test_vhe_verify_embedded_degrees::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_verify_digits() {
                $crate::test_suite::proof::test_vhe_verify_digits::<$prover, $backend, $ring>(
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
            fn test_vhe_session_feed_degree_refusals() {
                $crate::test_suite::proof::test_vhe_session_feed_degree_refusals::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_verify_public_binding() {
                $crate::test_suite::proof::test_vhe_verify_public_binding::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_verify_wide_columns() {
                $crate::test_suite::proof::test_vhe_verify_wide_columns::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }

            #[test]
            fn test_vhe_session_operand_refusals() {
                $crate::test_suite::proof::test_vhe_session_operand_refusals::<$prover, $backend, $ring>(
                    &module(),
                    $base2k,
                    &$params,
                );
            }
        }
    };
}

/// Runs the tests of chains across both rings on the proof system `$prover` at `$params`, with values of `$backend` of
/// degrees `$n` and `$n / 2` and radix width `$base2k`: every map on a wire, a wire whose image leaves the word, and
/// coins in blocks of both rings. Its arguments are those of [`vhe_backend_test_suite!`], which covers one ring at a time.
#[macro_export]
macro_rules! vhe_backend_rings_test_suite {
    (mod $modname:ident, prover = $prover:ty, params = $params:expr, backend = $backend:ty, n = $n:expr, base2k = $base2k:expr $(,)?) => {
        mod $modname {
            use ::poulpy_hal::layouts::Module;
            use $crate::test_suite::rings;

            fn module() -> Module<$backend> {
                $crate::test_suite::proof_suite_module::<$backend>($n, $base2k)
            }

            #[test]
            fn test_vhe_verify_mapped_wires() {
                rings::test_vhe_verify_mapped_wires::<$prover, $backend>(&module(), $base2k, &$params);
            }

            #[test]
            fn test_vhe_verify_mapped_wire_overflow() {
                rings::test_vhe_verify_mapped_wire_overflow::<$prover, $backend>(&module(), $base2k, &$params);
            }

            #[test]
            fn test_vhe_session_coins_both_rings() {
                rings::test_vhe_session_coins_both_rings::<$prover, $backend>(&module(), $base2k, &$params);
            }
        }
    };
}

/// Runs the transfer test from the proof backend `$from` to `$to`, two implementations of one proof system, each on
/// the host or on a device. Both implementations must support the secret inputs of [`vhe_backend_test_suite!`].
/// Supply qualified paths and the same arithmetic parameters as that suite. The ring defaults to `Standard`.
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
            #[test]
            fn test_vhe_opening_transfer() {
                $crate::test_suite::proof::test_vhe_opening_transfer::<$from, $to, $backend, $ring>(
                    &$crate::test_suite::proof_suite_module::<$backend>($n, $base2k),
                    $base2k,
                    &$from_params,
                    &$to_params,
                );
            }
        }
    };
}
