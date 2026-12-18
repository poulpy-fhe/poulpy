//! Shared infrastructure for writing Criterion benchmarks against any
//! `poulpy` backend (`poulpy-cpu-portable`, `-avx`, `-avx512`, `-arm`, ...).
//!
//! Backend crates don't define their own benchmark logic — they write a thin
//! `benches/*.rs` binary that picks a backend type and calls into the runners
//! and suites defined here.
//!
//! # Layered module organization
//!
//! Benchmarks are organized by layer, mirroring the crate stack they exercise:
//!
//! - [`hal`]: raw `poulpy-hal` trait operations (`vec_znx`, `vec_znx_dft`,
//!   `vec_znx_big`, `svp`, `vmp`, `convolution`, `reim`).
//! - [`core`]: `poulpy-core` GLWE/GGSW operations (encryption, decryption,
//!   keyswitch, automorphism, external product, tensoring).
//! - [`schemes`]: full scheme-level operations (`ckks`, `bin_fhe`, and GBFV bootstrapping).
//! - [`blas`]: `poulpy-blas` encrypted matrix operations (`blas_matmul`, `blas_matmul_pt_right`, `blas_matmul_pt_left`,
//!   `blas_transpose`, `blas_sum_rows`, `blas_sum_cols`, `blas_rotate_rows`), and `blas::scale`, their validation at
//!   large blocks.
//! - [`libm`]: `poulpy-libm` function plans (`exp`, `log`, `pow`).
//! - `vhe`, behind the feature of that name: the cost of a trace of `poulpy-vhe`, a `poulpy-core` operation on a
//!   backend against the same operation on its capturing backend.
//!
//! [`heap`] holds a counting global allocator, which a binary installs to read the heap an operation holds.
//!
//! # The runner / `BenchOp` / suite pattern
//!
//! Every benchmarked operation is a **runner**: a
//! `fn(&mut Bencher<'_, M>, &P)` that sets up its inputs once and times the
//! operation via `bencher.iter(...)`, generic over the backend and scoped to
//! exactly the traits it needs. Each module groups its runners into a data
//! table of [`BenchOp`]s (e.g. `hal::suites::vec_znx_ops`) — plain data, not
//! yet wired to Criterion, so callers can filter, reorder, or merge tables
//! from different groups before running them. [`bench_ops`] drives a
//! `&[BenchOp<M, P>]` against a sweep of parameters `&[P]`, one Criterion
//! group per op.
//!
//! # Tiers: `bench_*` criterion_group targets
//!
//! Each layer's `suites` module (`hal::suites`, `core::suites`,
//! `schemes::suites`, `blas::suites`) additionally exposes single-backend-type-parameter
//! `bench_*` functions meant to be registered directly as `criterion_group!`
//! targets.
//!
//! - `bench_hal_ckks`/`bench_hal_binfhe`, `bench_core_ckks`/
//!   `bench_core_binfhe`, `bench_ckks`, `bench_binfhe`: the **full** tier.
//! - `suites::standard::{bench_hal_ckks, bench_hal_binfhe, ...}`: a smaller, representative cross-section of ops,
//!   with the `_ckks` sweep restricted to `log_n` 13/14/15.
//! - `suites::light::{...}`: same shape as `standard`, but the `_ckks`
//!   sweep is a single size (`log_n` = 14) instead of {13, 14, 15}.
//! - `blas::suites::{bench_blas, standard::bench_blas, light::bench_blas}`: the same three tiers for the BLAS layer,
//!   which targets NTT backends and runs under [`blas_criterion_config`].
//! - `libm::suites::{bench_libm, standard::bench_libm, light::bench_libm}`: the same three tiers for the libm layer,
//!   which targets NTT backends.
//!
//! # Params
//!
//! Each layer has its own `params` module (`hal::params`, `core::params`,
//! `schemes::params`, `blas::params`) holding the sweep-parameter structs its runners take
//! (`HalSweepParms`, `CoreParams`, `CkksBenchParams`, `BlasBenchParams`, ...) plus
//! `default_bench_params_*` functions giving every backend the same
//! reasonable default sweep, so results can be comparable across backends.
//!
//! # Adding a new backend
//!
//! Write a `benches/*.rs` binary in the backend crate that imports the
//! `bench_*` functions it needs from this crate and registers them in a
//! `criterion_group!`, e.g.:
//!
//! ```rust,ignore
//! use poulpy_bench::hal::suites::{bench_hal_binfhe, bench_hal_ckks};
//!
//! criterion_group! {
//!     name = benches;
//!     config = poulpy_bench::criterion_config();
//!     targets =
//!      bench_hal_ckks::<Ntt>,
//!      bench_hal_binfhe::<Fft>,
//!      // ... core, ckks, bin_fhe targets
//! }
//! ```
//!
//! No changes needed here — a backend implementing the full HAL/core/CKKS
//! surface just plugs its own marker types in via turbofish. A backend that
//! also wires `poulpy-blas` registers `blas::suites::bench_blas::<Ntt>` in a
//! second group configured by [`blas_criterion_config`], as the `benches/` of
//! the backend crates do.

pub mod blas;
pub mod core;
pub mod hal;
pub mod heap;
pub mod libm;
pub mod schemes;
#[cfg(feature = "vhe")]
pub mod vhe;

use std::fmt::Display;
use std::marker::PhantomData;

use criterion::{Bencher, BenchmarkId, Criterion, measurement::Measurement};

/// Ring degrees swept by each layer's `standard` tier — matches the CKKS
/// scheme-level cross-section, so an NTT-friendly backend's HAL/core/CKKS
/// results line up across layers.
pub(crate) const STANDARD_N: [u64; 3] = [1 << 13, 1 << 14, 1 << 15];

pub(crate) fn is_standard_n(n: u64) -> bool {
    STANDARD_N.contains(&n)
}

/// The single ring degree each layer's `light` tier sweeps.
pub(crate) const LIGHT_N: u64 = 1 << 14;

pub(crate) fn is_light_n(n: u64) -> bool {
    n == LIGHT_N
}

/// The ring degree bin-fhe's first representative param set uses — every
/// layer's `*_binfhe` tier function is pinned to this one size, to match
/// the FFT-friendly backend also used for [`schemes::suites::bench_binfhe`].
pub(crate) fn bin_fhe_n() -> u64 {
    schemes::params::default_bench_params_blind_rotate()[0].bin_fhe_params.n_glwe as u64
}

// #[cfg(any(feature = "core-bench", feature = "bin-fhe-bench", feature = "ckks-bench"))]
// type BenchHostBackend = poulpy_cpu_portable::FFT64Portable;

/// One call of a built point's operation.
pub type Call = Box<dyn FnMut()>;

thread_local! {
    static POINT: std::cell::RefCell<Option<(String, Call)>> = const { std::cell::RefCell::new(None) };
}

/// Criterion calls a runner once per warm-up round and once per sample, and building a point (maps, keys, encryptions)
/// costs far more than one call of its operation: the first call of a point builds it, `build` returning one call of the
/// operation, and the later calls reuse it. Only one point is kept, so the keys of the previous one are freed before the
/// next are made.
pub(crate) fn timed<BE: 'static, M: Measurement, P: Display>(
    bencher: &mut Bencher<'_, M>,
    op: &str,
    params: &P,
    build: impl FnOnce() -> Call,
) {
    let id = format!("{}/{op}/{params}", backend_name::<BE>());
    POINT.with_borrow_mut(|point| {
        if point.as_ref().is_none_or(|(have, _)| *have != id) {
            *point = None;
            *point = Some((id, build()));
        }
        let (_, call) = point.as_mut().expect("the point was just built");
        bencher.iter(|| {
            call();
            std::hint::black_box(())
        });
    });
}

/// Return the shared Criterion configuration used by all bench binaries.
///
/// Uses 100 samples with a 5-second measurement budget per benchmark.
/// Fast benchmarks complete in ~5 s; for slow benchmarks whose single
/// iteration exceeds the per-sample budget Criterion automatically extends
/// the run to collect at least a few samples (it will never cut a sample
/// short), so scheme-level benchmarks (blind rotate, CBS) may take longer.
pub fn criterion_config() -> criterion::Criterion {
    criterion::Criterion::default()
        .sample_size(100)
        .measurement_time(std::time::Duration::from_secs(5))
}

/// The configuration of the GBFV bootstrapping group: ten samples, since one bootstrapping at `N = 2^14` takes seconds.
pub fn gbfv_criterion_config() -> criterion::Criterion {
    // Called by the `gbfv_bootstrapping` bench binaries of the backend crates.
    criterion_config().sample_size(10)
}

pub fn ckks_criterion_config() -> criterion::Criterion {
    criterion_config()
}

/// The configuration of the BLAS group: ten samples, since one ciphertext by ciphertext product at `n = 2^16`,
/// `d = 128` takes seconds.
pub fn blas_criterion_config() -> criterion::Criterion {
    criterion_config().sample_size(10)
}

/// One named operation in a benchmark suite: a criterion group (`layer`,
/// `name`) and the runner that gets swept over every `P` entry. `layer`
/// (`"hal"`, `"core"`, `"ckks"`, `"bin_fhe"`, ...) is a property of which
/// suite table the op came from, not of how it's run.
pub struct BenchOp<M: Measurement, P> {
    pub layer: &'static str,
    pub name: &'static str,
    pub runner: fn(&mut Bencher<'_, M>, &P),
}

/// The short name Criterion group labels use for a type: paths stripped
/// (`poulpy_cpu_portable::NTT4x30Portable` -> `"NTT4x30Portable"`).
fn backend_name<BE: ?Sized>() -> String {
    std::any::type_name::<BE>()
        .split_inclusive(['<', ',', '>'])
        .map(|s| s.rsplit("::").next().unwrap())
        .collect()
}

/// Runs one criterion group per op in `ops`, each expanded over every entry
/// in `sweeps`. `BE` — the backend the ops were built against (e.g.
/// `Ntt`/`Fft` in the `poulpy-cpu-portable` benches) — names the run; it's given
/// as `PhantomData<BE>` rather than turbofish so this composes inside other
/// generic functions, where `BE` may be an abstract type parameter with no
/// nameable value. Each op's own `layer` field distinguishes it inside the
/// run, so results from multiple variants don't collide.
///
/// `ops` and `sweeps` are taken as iterators rather than slices, so callers
/// can feed them a suite's own `Vec`/array directly, or a lazy `.filter()`
/// chain, without first collecting into an intermediate collection.
pub fn bench_ops<'a, BE, M, P, O, S>(_backend: PhantomData<BE>, ops: O, sweeps: S, c: &mut Criterion<M>)
where
    M: Measurement,
    P: Display,
    O: IntoIterator<Item = &'a BenchOp<M, P>>,
    S: IntoIterator<Item = P>,
    M: 'a,
    P: 'a,
{
    let backend = backend_name::<BE>();
    // `sweeps` is expanded once per op, so it must be replayable even though
    // an arbitrary iterator/generator is only good for a single pass.
    let sweeps: Vec<P> = sweeps.into_iter().collect();
    for op in ops {
        let mut group = c.benchmark_group(format!("{}/{}/{}", backend, op.layer, op.name));
        for sweep in &sweeps {
            group.bench_with_input(BenchmarkId::from_parameter(sweep), sweep, op.runner);
        }
        group.finish();
    }
}
