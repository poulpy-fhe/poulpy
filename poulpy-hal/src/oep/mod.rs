//! Open Extension Points (OEP) for backend crates.
//!
//! This module defines the `unsafe` backend extension layer as a set of
//! per-family traits. Backend crates implement only the families they own.
//!
//! All extension points in this module are `unsafe` because implementations
//! must uphold the backend safety contract.
//!
//! # Columns
//!
//! A method that takes `cols` serves that many consecutive columns, as the
//! [API contracts](crate::api#columns) state. A backend whose kernels take one
//! column runs them through [`for_each_column`](crate::oep::for_each_column),
//! which checks every column before the first call. A backend that serves them
//! at once checks them with [`check_columns`](crate::oep::check_columns), and
//! its result must be that of one call per column. The scratch queries do not
//! take `cols`.
//!
//! # Derived operations and the implementation order
//!
//! Required methods form the backend implementation surface. Operations with
//! a default body compose those methods through backend-native views (see
//! [`crate::oep::derived`]); a backend inherits these compositions and may
//! override them with fused kernels. A *variant* classification does not imply
//! an inherited body: mutation variants such as
//! [`HalVecZnxBigImpl::vec_znx_big_add_small_assign`](crate::oep::HalVecZnxBigImpl::vec_znx_big_add_small_assign)
//! and [`HalSvpImpl::svp_apply_dft_to_dft_assign`](crate::oep::HalSvpImpl::svp_apply_dft_to_dft_assign) remain required because their
//! signatures cannot supply the temporary storage needed by a generic
//! composition. Their individual method docs explain these requirements.
//!
//! A derived default body defines the operation. Overrides must preserve its
//! result and scratch contract; override a body and its `_tmp_bytes` together
//! when the required scratch changes. [`crate::test_suite::derived`] compares
//! overrides directly against these bodies, and
//! [`crate::cross_backend_test_suite!`] compares backend implementations against
//! a comparison backend, `poulpy-cpu-oracle` in this workspace. Backend crates must register and execute the applicable
//! tests for each implementation; exporting a generic test does not execute it.
//!
//! The exception is a `_tmp_bytes` that sizes a whole family rather than one
//! body, `HalVecZnxImpl::vec_znx_lsh_tmp_bytes` and
//! `HalVecZnxImpl::vec_znx_rsh_tmp_bytes`, which must cover the temporary
//! every `_add` / `_sub` / `_assign` body of their family carves. There it is
//! correct to leave the family `_tmp_bytes` on its default while overriding
//! individual bodies, as a backend may do for `vec_znx_lsh_assign`; a
//! backend that does override such a `_tmp_bytes` must still return a value
//! large enough for the bodies of the family it left on the default.
//!
//! Those bodies cross family boundaries, so the family traits form a
//! composition graph, expressed as supertraits:
//!
//! ```text
//! HalVecZnxImpl         (root)
//! HalScalarZnxImpl      -> HalVecZnxImpl
//! HalVecZnxMonomialImpl -> HalVecZnxImpl (standard ring)
//! HalVecZnxCIImpl       (root, cross-ring)
//! HalScalarZnxCIImpl    -> HalVecZnxCIImpl
//! HalMatZnxImpl         -> HalVecZnxImpl
//! HalVecZnxBigImpl      (root)
//! HalVecZnxDftImpl      -> HalVecZnxBigImpl
//! HalSvpImpl            -> HalVecZnxDftImpl
//! HalVmpImpl            -> HalVecZnxDftImpl
//! HalCnvImpl    -> HalVecZnxDftImpl, HalVecZnxBigImpl
//! ```
//!
//! The graph is acyclic; a new backend implements the families in topological
//! order: `HalModuleImpl`, `HalVecZnxImpl` (and the standard-only
//! `HalVecZnxMonomialImpl`), the cross-ring `HalVecZnxCIImpl`, `HalScalarZnxImpl`,
//! the cross-ring `HalScalarZnxCIImpl`, `HalMatZnxImpl`, `HalVecZnxBigImpl`,
//! `HalVecZnxDftImpl`, then `HalSvpImpl` / `HalVmpImpl` / `HalCnvImpl` in any
//! order. Every family but the standard-only and cross-ring ones takes the
//! ring of its operands as a parameter and is implemented once per ring.
//!
//! [`HalSamplingPrngs`](crate::oep::HalSamplingPrngs) prepares each configured generator at module construction.
//! Secret draws and both widths of noise dispatch to [`HalSamplingImpl`](crate::oep::HalSamplingImpl) by
//! their respective [`SamplingPrngs`](crate::prng::SamplingPrngs) fields.
//! Uniform fills select the column generator with
//! [`Module::uniform_prng`](crate::layouts::Module::uniform_prng).

pub mod derived;
mod hal_impl;

pub use derived::*;
pub use hal_impl::*;
