//! A backend that runs a computation on another backend and reports what selected kernels wrote.
//!
//! [`Capturing<B>`] uses the storage, words and module handle of `B`. Its kernels and their reporting
//! compositions write the same bits as the base operations. The installed [`Tap`] receives normalizations,
//! decompositions, uniform masks, probabilistic ternary fills, noise, encoded columns and coefficient maps in
//! execution order. Fixed-weight fills do not emit a ternary event. Wide roundings ask the tap
//! for an optional sum or carry destination before the kernel writes its result.
//!
//! A value inside a computation is reported where the computation holds it, with no change to the computation:
//! this is how a proof of an operation is handed its internal values while the operation runs.
//!
//! A crate above this one gives [`Capturing<B>`] the families it dispatches through. One of them that runs a
//! fused step of `B` reports for the kernels it replaces with [`report`]. It provides the witnesses
//! requested by [`Tap::witnesses`] through the fused kernel or through the individual steps.
//!
//! A capturing module is a view of a module of `B`, [`Module::reinterpret`], and scratch and prepared operands
//! are retagged in place ([`ScratchArena::into_backend`](poulpy_hal::layouts::ScratchArena::into_backend),
//! [`retag`]): none is built, copied or prepared again.
//!
//! Operations and queries dispatch to `B`. While a matching tap is active, shift-add and shift-sub expose the
//! shifted column before accumulating it, and filling all columns reports each fill before drawing the next
//! column. These compositions use the base normalization, accumulation and single-column fill. Shift queries
//! cover both the base operation and the reporting composition, even when queried outside capture.
//!
//! ## The trace of a run
//!
//! A computation generic over its backend runs on [`Capturing<BE>`] step for step as it runs on `BE`, and reports
//! its normalizations and its samplings to the installed tap. [`TraceTap`] is that tap for a proof, which fills a
//! [`Trace`]: it hands each normalization of a product the columns of the trace, which the kernel of `BE` then
//! writes, and keeps each seed. The computation is not changed, and nothing it wrote is computed again.
//!
//! The run and the circuit are matched by a schedule: per normalization of a sum on wide words of the run, in
//! order, the place of the node that states it among the nodes with a product, or none.
//! A replay plan also checks each narrow normalization, decomposition, declaration and map before scratch reuse.

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc},
    layouts::{Backend, Module, Ring, ScratchOwned, Standard, VecZnxBackendRef},
    oep::{HalVecZnxDftImpl, HalVecZnxImpl},
    sampling::Noise,
    source::PrivateSeed,
};

mod backend;
mod chain;
mod encoding;
mod validate;

pub use backend::*;

use crate::layouts::{Rounding, Trace};
pub use chain::{BlockTrace, replay_chain};
pub(crate) use chain::{ReplayRoute, checked_route};
pub use encoding::bind_encodings;

/// A reporting kernel boundary in execution order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayEvent {
    pub kind: ColumnEvent,
    pub ring: u8,
    pub n: usize,
    pub size: usize,
    /// The value supplied at this boundary, from a verifier encoding or captured storage.
    pub value: Option<usize>,
    /// The wide sum or carry requested at this boundary.
    pub product: Option<usize>,
}

impl ReplayEvent {
    /// The numeric column needed after scratch reuse. Public encodings come from the verifier.
    pub(crate) fn retained(&self) -> Option<usize> {
        self.value
            .filter(|_| !matches!(self.kind, ColumnEvent::Encoded { .. } | ColumnEvent::Uniform { .. }))
    }
}

/// The reporting boundaries of an agreed computation, with final circuit indices.
/// Declare manual intermediates at [trace allocation](Trace::alloc_for_replay_with_manual).
/// Only boundaries reported by the live run belong in `events`.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct ReplayPlan {
    pub events: Vec<ReplayEvent>,
    /// Public wire projections that read an existing prover column without changing it.
    pub copies: Vec<(usize, usize)>,
}

/// A replay schedule for typed blocks interleaved within one numeric run.
#[derive(Clone, Debug)]
pub struct ChainReplayPlan {
    pub plans: Vec<ReplayPlan>,
    pub order: Vec<usize>,
}

/// Fills a [`Trace`] from what a run on [`Capturing<BE>`] reports.
///
/// Of normalization `i` of a sum on wide words of the run, with `rounds[i] = Some(j)`, it takes what the trace
/// keeps of the `j`-th node with a product: the sum, into column `j` of its sums, the carry, into its quotient and
/// its remainder, and the output when the trace keeps it. Of one with `rounds[i] = None` it takes nothing. It
/// keeps the seed of each sampling of the run, in order. The tap checks the degree, radix and precision of
/// tracked roundings and samples, their layouts and the sampling distribution. Raw sums may include padding.
///
/// A replay plan records the raw sum layout and signed offset of each normalization.
/// A legacy schedule uses logical accumulators at offset zero.
///
/// The run takes the scratch its operations ask for on [`Capturing<BE>`], whatever the trace keeps. A carry is
/// written by the normalization that rounds its sum where the carrying normalization of `BE` asks for no more
/// scratch than its plain one, as on a backend whose walk writes the carry. On a backend that derives it, the tap
/// takes the sum of that normalization instead and derives the carry from it once the normalization returned, on
/// buffers the trace keeps from one run to the next: a trace filled again allocates nothing.
pub struct TraceTap<'a, BE: Backend, Rg: Ring = Standard> {
    module: &'a Module<BE>,
    trace: &'a mut Trace<BE, Rg>,
    rounds: &'a [Option<usize>],
    replay: Option<&'a ReplayPlan>,
}

#[derive(Default)]
pub(crate) struct Progress {
    cursor: usize,
    pub(crate) remaining: usize,
    rounded: usize,
    noised: usize,
    pending: Option<SpareSum>,
    requested: Option<RoundingShape>,
}

/// What to do with the spare sum when the rounding returns.
enum SpareSum {
    Copy,
}

impl<'a, BE: Backend, Rg: Ring> TraceTap<'a, BE, Rg> {
    /// A tap that fills `trace` from a run of the schedule `rounds`.
    ///
    /// # Panics
    ///
    /// If the schedule differs, the module cannot serve a tracked degree or the sampling PRNG,
    /// or checkpoints still hold the feeds of `trace`.
    pub fn new(module: &'a Module<BE>, trace: &'a mut Trace<BE, Rg>, rounds: &'a [Option<usize>]) -> Self {
        assert!(
            trace.replay.is_none() && rounds.iter().flatten().copied().eq(0..trace.products()),
            "invalid legacy replay schedule"
        );
        trace.assert_capture_ready(module);
        Self::start(module, trace, rounds)
    }

    fn start(module: &'a Module<BE>, trace: &'a mut Trace<BE, Rg>, rounds: &'a [Option<usize>]) -> Self {
        trace.constants.reset();
        trace.progress = Progress {
            remaining: rounds.iter().flatten().count(),
            ..Default::default()
        };
        Self {
            module,
            trace,
            rounds,
            replay: None,
        }
    }

    fn check_replay(module: &Module<BE>, trace: &mut Trace<BE, Rg>, plan: &ReplayPlan) {
        trace.assert_capture_ready(module);
        assert!(
            trace.replay.as_ref() == Some(plan),
            "replay plan differs from allocated trace"
        );
    }

    fn for_replay(module: &'a Module<BE>, trace: &'a mut Trace<BE, Rg>, plan: &'a ReplayPlan) -> Self {
        let mut tap = Self::start(module, trace, &[]);
        tap.replay = Some(plan);
        tap.trace.progress.remaining = plan.events.iter().filter(|e| e.product.is_some()).count();
        tap
    }

    pub(crate) fn resume(module: &'a Module<BE>, trace: &'a mut Trace<BE, Rg>, plan: &'a ReplayPlan) -> Self {
        Self {
            module,
            trace,
            rounds: &[],
            replay: Some(plan),
        }
    }

    /// Ends the run.
    ///
    /// # Panics
    ///
    /// Unless the run took every normalization of the schedule and drew every sampled value of the trace: it is
    /// then not the run the circuit was rendered from.
    pub fn finish(self) {
        assert!(
            self.replay.map_or_else(
                || self.trace.progress.rounded == self.rounds.len(),
                |plan| self.trace.progress.cursor == plan.events.len()
            ) && self.trace.progress.noised == self.trace.seeds().len()
                && self.trace.progress.remaining == 0
                && self.trace.progress.pending.is_none()
                && self.trace.progress.requested.is_none(),
            "the run does not take the steps of the traced run"
        );
    }

    /// Checks the next reporting boundary and returns the column to retain, if any.
    fn event(&self, kind: ColumnEvent, n: usize, size: usize) -> Option<usize> {
        let plan = self.replay?;
        let event = plan.events.get(self.trace.progress.cursor).expect("unexpected replay event");
        assert!(
            (event.kind, event.ring, event.n, event.size) == (kind, Rg::WIRE_TAG, n, size),
            "misordered or mismatched replay event"
        );
        event.retained()
    }

    fn check_rounding(&self, product: usize, rounding: &RoundingShape) {
        if self.replay.is_none() {
            validate::check_product(
                &self.trace.circuit,
                self.trace.product_nodes[product],
                self.trace.kept(),
                rounding,
            );
        }
        if self.trace.kept() == Rounding::Sum {
            assert!(
                rounding.res_offset == self.trace.sum_offset(product),
                "the trace sum offset differs from the numeric rounding offset"
            );
        }
    }

    /// The place of the normalization in progress among the nodes with a product.
    fn product(&self) -> Option<usize> {
        if let Some(plan) = self.replay {
            return plan
                .events
                .get(self.trace.progress.cursor)
                .expect("unexpected rounding event")
                .product;
        }
        *self
            .rounds
            .get(self.trace.progress.rounded)
            .expect("the run rounds a sum the traced run did not")
    }
}

impl<'a, BE, Rg: Ring> TraceTap<'a, BE, Rg>
where
    BE: Backend + HalVecZnxImpl<Rg> + HalVecZnxDftImpl<Rg>,
    Module<BE>: VecZnxBigAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    pub(crate) fn into_witness(self, rounding: &RoundingShape) -> Option<TapWitness<'a, BE, Rg>> {
        if let Some(plan) = self.replay {
            assert!(
                plan.events.get(self.trace.progress.cursor).map(|event| event.kind) == Some(ColumnEvent::Round(*rounding)),
                "unexpected wide rounding witness"
            );
        }
        let product: usize = self.product()?;
        self.check_rounding(product, rounding);
        assert!(self.trace.progress.requested.is_none(), "duplicate rounding witness");
        self.trace.progress.requested = Some(*rounding);
        match self.trace.kept() {
            Rounding::Values => None,
            Rounding::Carry => {
                let (quotient, remainder): (usize, usize) = self.trace.carry_limbs(product)?;
                let bytes: usize = rounding.carry_tmp_bytes(self.module, quotient, remainder != 0);
                let (carry, arena) = self.trace.carry_with_arena(product, bytes)?;
                Some(TapWitness::Carry(carry, arena))
            }
            Rounding::Sum => {
                let fits = |sums: (usize, usize)| sums == (rounding.n, rounding.a_size);
                if self.trace.sum(product).is_some_and(|sums| fits((sums.n(), sums.size()))) {
                    return self.trace.sum_mut(product).map(|sum| TapWitness::Sum(sum, 0));
                }
                // The column of the trace takes whole a sum of the limbs of the operand.
                self.trace.progress.pending = Some(SpareSum::Copy);
                let sum = self.trace.spare_sum(self.module, rounding.n, rounding.a_size);
                Some(TapWitness::Sum(sum, 0))
            }
        }
    }
}

impl<BE, Rg: Ring> Tap<BE, Rg> for TraceTap<'_, BE, Rg>
where
    BE: Backend + HalVecZnxImpl<Rg> + HalVecZnxDftImpl<Rg>,
    Module<BE>: VecZnxBigAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    fn witnesses(&self) -> bool {
        self.trace.kept() != Rounding::Values && self.trace.progress.remaining != 0
    }

    fn constants(&mut self) -> Option<&mut PublicConstants> {
        Some(&mut self.trace.constants)
    }

    fn host_constant(&mut self, _: &Module<BE>, base2k: usize, words: &[i64])
    where
        BE: Backend<ZnxWord = i64>,
    {
        self.event(
            ColumnEvent::Encoded {
                role: poulpy_hal::layouts::EncodedRole::Constant,
                base2k,
            },
            words.len(),
            1,
        );
        self.trace.progress.cursor += 1;
    }

    fn host_column(&mut self, _: &Module<BE>, kind: ColumnEvent, n: usize, word: &dyn Fn(usize) -> i64)
    where
        BE: Backend<ZnxWord = i64>,
    {
        if let Some(value) = self.event(kind, n, 1) {
            self.trace.save_host_column(value, word);
        }
        self.trace.progress.cursor += 1;
    }

    fn column(&mut self, module: &Module<BE>, kind: ColumnEvent, column: &VecZnxBackendRef<'_, BE, Rg>, col: usize) {
        let mut retained = self.event(kind, column.n(), column.size());
        if retained.is_some() {
            crate::oep::assert_column_storage::<BE, BE::ZnxWord>(column.data(), column.shape(), col);
        }
        if let ColumnEvent::Round(shape) = kind {
            if let Some(product) = self.product() {
                assert!(
                    (shape.n, shape.res_size) == (column.n(), column.size()),
                    "wrong rounding result layout"
                );
                if let Some(requested) = self.trace.progress.requested {
                    assert!(requested == shape, "rounding differs from its witness request");
                } else {
                    self.check_rounding(product, &shape);
                }
                if self.trace.output_is_saved(product) {
                    // rounded writes this same column through output_mut.
                    retained = None;
                }
            }
            self.rounded(module, column, col);
        }
        if let Some(value) = retained {
            let mut saved = self.trace.saved_mut(value).expect("trace has no storage for a replay value");
            BE::vec_znx_copy(module, &mut saved, 0, column, col);
        }
        self.trace.progress.cursor += 1;
    }

    fn witness(&mut self, _: &Module<BE>, rounding: &RoundingShape) -> Option<TapWitness<'_, BE, Rg>> {
        TraceTap {
            module: self.module,
            trace: self.trace,
            rounds: self.rounds,
            replay: self.replay,
        }
        .into_witness(rounding)
    }

    fn rounded(&mut self, module: &Module<BE>, res: &VecZnxBackendRef<'_, BE, Rg>, res_col: usize) {
        if let Some(product) = self.product() {
            crate::oep::assert_column_storage::<BE, BE::ZnxWord>(res.data(), res.shape(), res_col);
            let requested = std::mem::take(&mut self.trace.progress.requested);
            assert!(
                requested.is_some() || self.trace.kept() == Rounding::Values,
                "missing rounding witness"
            );
            self.trace.progress.remaining -= 1;
            match self.trace.progress.pending.take() {
                Some(SpareSum::Copy) => self.trace.keep_spare_sum(module, product),
                None => {}
            }
            if let Some(mut output) = self.trace.output_mut(product) {
                BE::vec_znx_copy(module, &mut output, 0, res, res_col);
            }
        }
        self.trace.progress.rounded += 1;
    }

    fn sampled(
        &mut self,
        module: &Module<BE>,
        (n, size): (usize, usize),
        base2k: usize,
        k: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        self.trace.assert_prng(module);
        let Noise::CenteredBinomial { eta } = noise else {
            panic!("unexpected replay noise distribution")
        };
        let index = self.trace.progress.noised;
        if self.replay.is_some() {
            if let Some(value) = self.event(ColumnEvent::Sample { base2k, k, eta }, n, size) {
                {
                    let mut sample = self.trace.saved_mut(value).expect("trace has no sampled column storage");
                    crate::derived::draw_sample(module, &mut sample, base2k, k, noise, seed);
                }
            }
            self.trace.progress.cursor += 1;
        } else {
            let &value = self.trace.sample_values.get(index).expect("unexpected replay sample");
            validate::check_sample(&self.trace.circuit, value, (n, size), base2k, k, eta);
        }
        self.trace
            .seeds_mut()
            .get_mut(index)
            .expect("the run samples a value the traced run did not")
            .copy_from(seed);
        self.trace.progress.noised += 1;
    }
}

/// Runs `run` on the capturing backend of `module` and fills `trace` from it, on the schedule `rounds`: `run` is
/// the computation the circuit of `trace` was rendered from, on its operands, and what it returns is returned.
///
/// # Panics
///
/// As [`TraceTap::new`] and [`TraceTap::finish`], and as [`TraceTap`] states for a trace that keeps sums.
pub fn trace_run<BE, Rg: Ring, R>(
    module: &Module<BE>,
    trace: &mut Trace<BE, Rg>,
    rounds: &[Option<usize>],
    run: impl FnOnce(&Module<Capturing<BE>>) -> R,
) -> R
where
    BE: Backend + HalVecZnxImpl<Rg> + HalVecZnxDftImpl<Rg> + 'static,
    Module<BE>: VecZnxBigAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let mut tap: TraceTap<'_, BE, Rg> = TraceTap::new(module, trace, rounds);
    let res: R = capture_ring::<BE, Rg, _>(&mut tap, || run(module.reinterpret::<Capturing<BE>>()));
    tap.finish();
    res
}

/// Runs the agreed computation and records the columns and rounding witnesses named by its replay plan.
/// Drop any checkpoints holding the feeds of `trace` before replay.
///
/// # Panics
///
/// A schedule, module degree or sampling PRNG mismatch is refused before `run` starts. A block from a
/// chain must pair all maps locally to run alone. The events
/// reported by `run` must match the plan.
pub fn replay_run<BE, Rg: Ring, R>(
    module: &Module<BE>,
    trace: &mut Trace<BE, Rg>,
    plan: &ReplayPlan,
    run: impl FnOnce(&Module<Capturing<BE>>) -> R,
) -> R
where
    BE: Backend + HalVecZnxImpl<Rg> + HalVecZnxDftImpl<Rg> + 'static,
    Module<BE>: VecZnxBigAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    TraceTap::check_replay(module, trace, plan);
    if trace.route.is_some() {
        plan.validate_local_maps();
    }
    let mut tap = TraceTap::for_replay(module, trace, plan);
    let result = capture_ring::<BE, Rg, _>(&mut tap, || run(module.reinterpret::<Capturing<BE>>()));
    tap.finish();
    result
}
