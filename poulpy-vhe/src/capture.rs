//! A backend that runs a computation on another backend and reports what selected kernels wrote.
//!
//! [`Capturing<B>`] uses the storage, words and module handle of `B`. Its kernels and their reporting
//! compositions write the same bits as the base operations. The installed [`Tap`] receives normalizations,
//! decompositions, uniform masks, sampled secrets, noise, encoded columns and coefficient maps in
//! execution order. A probabilistic ternary fill is a private scalar, and a fill of another distribution a column of a
//! secret, which the prover commits to before it opens a session. Wide roundings ask the tap
//! for an optional sum or carry destination before the kernel writes its result.
//!
//! Capture covers HAL operations. The crates that own the core and scheme families implement them for the wrapper
//! under their own `capture` feature. A computation that fuses several HAL operations can call [`report`] to expose
//! their boundaries and [`Tap::witness`] to obtain destinations for requested witnesses. Reports must run on the
//! installing thread, in execution order.
//! A fused rounding follows the protocol of the capturing ones, which [`report_rounding`] runs for a step that has
//! checked its call. It first checks the call as its caller gives it, as
//! the kernels it fuses check it, and asks nothing of the tap for a call they refuse. It then reads
//! [`Tap::witnesses`] and asks [`Tap::witness`] once, and it refuses a witness the tap takes unannounced, and one the
//! tap takes when its caller gives one. When the tap takes a carry, it checks the call against the arena of the tap,
//! then the plain budget of its caller, before it writes. When it is refused after asking, it calls
//! [`Tap::refused`] in a later report, which leaves the tap as before the request. On success it reports
//! [`ColumnEvent::Round`] through [`Tap::column`]. A trace tap also accepts [`Tap::rounded`] after the
//! request and uses the requested shape to check and record that same event.
//!
//! A capturing module is a view of a module of `B`, [`Module::reinterpret`], and scratch and prepared operands
//! are retagged in place ([`ScratchArena::into_backend`](poulpy_hal::layouts::ScratchArena::into_backend) and the
//! layout-compatibility markers of [`Capturing<B>`]): none is built, copied or prepared again. The markers go from
//! [`Capturing<B>`] to `B` only, as the orphan rule forbids the other direction: allocate or compute the wide and
//! transformed operands of a run on the capturing module, outside capture when they are not part of the run, and
//! `B` reads them through the markers. A secret or a key prepared on `B` is read as it is through the views of
//! [`retag`], which `poulpy-core` wraps for its own containers.
//!
//! Operations and queries dispatch to `B`. While a matching tap is active, shift-add and shift-sub expose the
//! shifted column before accumulating it, and filling all columns reports each fill before drawing the next
//! column. Accumulations use the selected shift and accumulation of `B`. Fills use its selected
//! single-column operation. Shift queries cover both the base operation and the reporting composition,
//! even when queried outside capture.
//!
//! ## The trace of a run
//!
//! [`TraceTap`] fills a [`Trace`] during a run on [`Capturing<BE>`]. It supplies the witness destinations
//! for product normalizations and retains the seeds of sampled values.
//!
//! The caller supplies one schedule entry per wide normalization, in execution order. Each entry gives
//! the index of the corresponding product or `None` if no product is tracked. The tracked entries name the
//! products in the order of [`Circuit::products`](crate::layouts::Circuit::products), each once, so a circuit lists
//! its nodes in the order the computation rounds them. Node order is part of the encoded statement.
//! Assign [`Circuit::product_slots`] before running the computation. A kernel may parallelize its work,
//! but the installing thread must report even independent roundings in statement order. Preserve
//! sampling order and data dependencies. Worker completion order cannot identify equal-shaped products.
//! A replay plan also lists each narrow normalization, decomposition, declaration and map. The tap checks each
//! against the plan as it is reported, and copies a column the plan retains before the run can reuse its scratch.

use std::{convert::Infallible, ptr, sync::Arc};

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc},
    layouts::{Backend, EncodedRole, Module, Ring, ScratchOwned, Standard, VecZnxBackendRef},
    oep::{HalVecZnxDftImpl, HalVecZnxImpl},
    sampling::Noise,
    source::PrivateSeed,
};

mod backend;
mod chain;
mod encoding;
mod validate;

pub use backend::*;

use crate::{
    derived::draw_sample,
    layouts::{Circuit, CircuitChain, Rounding, Trace},
    oep::assert_column_storage,
};
pub use chain::BlockTrace;
pub(crate) use chain::{ReplayRoute, checked_route};
pub(crate) use validate::DeclarationMarkers;
pub use validate::ReplayPlanError;

/// A reporting kernel boundary in execution order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayEvent {
    /// Operation and its numeric parameters.
    pub kind: ColumnEvent,
    /// [`Ring::WIRE_TAG`] of the reported column.
    pub ring: u8,
    /// Visible degree of the column.
    pub n: usize,
    /// Number of visible limbs.
    pub size: usize,
    /// The value supplied at this boundary, from a verifier encoding or captured storage.
    pub value: Option<usize>,
    /// Slot from [`Circuit::product_slots`] of the requested wide sum or carry.
    /// The events of a plan name each slot once, in order.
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
/// Check the schedule and declare manual intermediates with [`Self::prepare`] or [`Self::prepare_for_block`].
/// Only boundaries reported by the live run belong in `events`. Its roundings that write a value, wide or narrow,
/// follow the order of the nodes of the circuit, and its wide roundings name the products in that order.
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct ReplayPlan {
    /// Kernel boundaries in execution order.
    pub events: Vec<ReplayEvent>,
    /// Exact public projections in `(destination, source)` order, both indexed by circuit value.
    pub copies: Vec<(usize, usize)>,
}

/// A validated schedule bound to one circuit, its carry widths, retention mode and manual inputs.
/// The schedule can be reused across modules. Each trace owns its writable storage.
#[derive(Debug)]
pub struct CheckedReplayPlan<Rg: Ring = Standard> {
    circuit: Circuit<Rg>,
    widths: Arc<[usize]>,
    kept: Rounding,
    manual: Box<[usize]>,
    plan: Arc<ReplayPlan>,
}

impl ReplayPlan {
    /// Check a standalone schedule before allocating backend storage. `manual` lists the
    /// caller-supplied values described by [`Trace::alloc_for_replay_with_manual`].
    ///
    /// # Errors
    ///
    /// Returns the violated rule and the relevant public schedule indices for an invalid plan.
    pub fn prepare<Rg: Ring>(
        self,
        circuit: &Circuit<Rg>,
        kept: Rounding,
        manual: &[usize],
    ) -> Result<CheckedReplayPlan<Rg>, ReplayPlanError> {
        self.prepare_with_widths(circuit, circuit.widths(), kept, manual)
    }

    /// Like [`Self::prepare`], using the carry widths inferred from the whole chain.
    /// Specify the ring of the selected block when the result type leaves it open.
    ///
    /// ```
    /// use poulpy_hal::layouts::{ConjugateInvariant, Standard};
    /// use poulpy_vhe::{Circuit, CircuitChain, CircuitChainBlock, Rounding, capture::ReplayPlan};
    ///
    /// let circuit = Circuit::<Standard>::new(vec![], vec![], vec![]);
    /// let chain = CircuitChain::new(vec![circuit], vec![CircuitChainBlock::new(0, vec![])]);
    /// let plan = ReplayPlan::default();
    /// let checked = plan
    ///     .clone()
    ///     .prepare_for_block::<Standard>(&chain, 0, Rounding::Carry, &[])
    ///     .unwrap();
    /// assert!(
    ///     plan.prepare_for_block::<ConjugateInvariant>(&chain, 0, Rounding::Carry, &[])
    ///         .is_err()
    /// );
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a setup error for an unknown block, a block of another ring or an invalid plan for its circuit.
    pub fn prepare_for_block<Rg: Ring>(
        self,
        chain: &CircuitChain,
        block: usize,
        kept: Rounding,
        manual: &[usize],
    ) -> Result<CheckedReplayPlan<Rg>, ReplayPlanError> {
        if block >= chain.blocks().len() {
            return Err(ReplayPlanError::invalid_block());
        }
        let circuit = chain.circuit(block).typed().ok_or_else(ReplayPlanError::invalid_ring)?;
        self.prepare_with_widths(circuit, chain.widths(block), kept, manual)
    }

    fn prepare_with_widths<Rg: Ring>(
        self,
        circuit: &Circuit<Rg>,
        widths: &Arc<[usize]>,
        kept: Rounding,
        manual: &[usize],
    ) -> Result<CheckedReplayPlan<Rg>, ReplayPlanError> {
        self.check(circuit, kept, manual)?;
        Ok(CheckedReplayPlan {
            circuit: circuit.clone(),
            widths: Arc::clone(widths),
            kept,
            manual: manual.into(),
            plan: Arc::new(self),
        })
    }
}

impl<Rg: Ring> CheckedReplayPlan<Rg> {
    /// The immutable schedule shared by traces allocated from this plan.
    pub fn plan(&self) -> &ReplayPlan {
        &self.plan
    }

    /// Allocate an independent trace with the checked schedule and the module's carry workspace.
    /// Use [`Trace::replay`] to fill it. Module and live event checks still run on every refill.
    pub fn allocate<BE: Backend + HalVecZnxDftImpl<Rg>>(&self, module: &Module<BE>) -> Trace<BE, Rg> {
        Trace::allocate(
            module,
            &self.circuit,
            &self.widths,
            self.kept,
            Some(Arc::clone(&self.plan)),
            &self.manual,
        )
    }
}

/// A replay schedule for typed blocks interleaved within one numeric run.
#[derive(Clone, Debug)]
pub struct ChainReplayPlan {
    /// One plan per block, in chain order.
    pub plans: Vec<ReplayPlan>,
    /// Block index of each successive event in the complete run.
    pub order: Vec<usize>,
}

/// Fills a [`Trace`] from what a run on [`Capturing<BE>`] reports.
///
/// With `rounds[i] = Some(j)`, wide normalization `i` fills the storage of product `j`. A `None` entry
/// skips that normalization. The tracked entries are `Some(0)`, `Some(1)` and so on, in the order of
/// [`Circuit::products`](crate::layouts::Circuit::products). The tap also keeps each sample's seed in order.
/// It checks the degree, radix, precision and layout of tracked roundings and samples, and the sampling
/// distribution. Raw sums may include padding.
///
/// A replay plan records the raw sum layout and signed offset of each normalization.
/// Without a plan every tracked rounding uses a logical accumulator at offset zero, with
/// residual bit shifts already applied to the limbs. This holds for every retention mode.
///
/// The run provides the ordinary scratch required by each operation. For [`Rounding::Carry`] the tap
/// supplies [`TapWitness::Carry`] with the trace's carry columns and the arena in which the backend
/// performs the carrying normalization. See [`Trace`] for workspace sizing and reuse.
pub struct TraceTap<'a, BE: Backend, Rg: Ring = Standard> {
    module: &'a Module<BE>,
    trace: &'a mut Trace<BE, Rg>,
    rounds: &'a [Option<usize>],
    replay: Option<&'a ReplayPlan>,
}

#[derive(Default)]
pub(crate) struct Progress {
    /// Only a complete routed run sets this. Starting any refill clears it.
    chain_complete: bool,
    cursor: usize,
    pub(crate) remaining: usize,
    rounded: usize,
    noised: usize,
    copy_spare: bool,
    requested: Option<RoundingShape>,
}

impl<'a, BE: Backend, Rg: Ring> TraceTap<'a, BE, Rg> {
    /// A tap that fills `trace` from a run of the schedule `rounds`.
    ///
    /// # Panics
    ///
    /// In this order: if `trace` was allocated for replay, the schedule does not name each product once in the order
    /// of the circuit, the module cannot serve the sampling PRNG or a tracked degree, or checkpoints still hold the
    /// feeds of `trace`.
    pub fn new(module: &'a Module<BE>, trace: &'a mut Trace<BE, Rg>, rounds: &'a [Option<usize>]) -> Self {
        assert!(trace.replay.is_none(), "a trace allocated for replay is filled by run_plan");
        assert!(
            rounds.iter().flatten().copied().eq(0..trace.products()),
            "invalid rounding schedule"
        );
        trace.assert_capture_ready(module);
        Self::start(module, trace, rounds)
    }

    fn start(module: &'a Module<BE>, trace: &'a mut Trace<BE, Rg>, rounds: &'a [Option<usize>]) -> Self {
        trace.start_run();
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
        assert!(trace.matches_plan(plan), "replay plan differs from allocated trace");
    }

    fn for_replay(module: &'a Module<BE>, trace: &'a mut Trace<BE, Rg>, plan: &'a ReplayPlan) -> Self
    where
        BE: HalVecZnxDftImpl<Rg>,
    {
        // A refill may use a different module. Finish resizing before entering the computation.
        trace.reserve_carries(module, plan);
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
    /// If the run omitted a scheduled normalization, sample or replay event.
    pub fn finish(self) {
        assert!(
            self.replay.map_or_else(
                || self.trace.progress.rounded == self.rounds.len(),
                |plan| self.trace.progress.cursor == plan.events.len()
            ) && self.trace.progress.noised == self.trace.seeds().len()
                && self.trace.progress.remaining == 0
                && !self.trace.progress.copy_spare
                && self.trace.progress.requested.is_none(),
            "the run does not take the steps of the traced run"
        );
        self.trace.finish_run();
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
            assert!(rounding.res_offset == 0, "a logical rounding has a nonzero offset");
            validate::check_product(
                &self.trace.circuit,
                self.trace.product_nodes[product],
                self.trace.kept(),
                rounding,
            );
        }
    }

    /// The place of the normalization in progress among the nodes that round a product.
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
        let product = self.product();
        if let Some(product) = product {
            self.check_rounding(product, rounding);
        }
        assert!(self.trace.progress.requested.is_none(), "duplicate rounding witness");
        self.trace.progress.requested = Some(*rounding);
        let product = product?;
        match self.trace.kept() {
            Rounding::Values => None,
            Rounding::Carry => {
                if self.replay.is_none() {
                    let (quotient, remainder) = self.trace.carry_limbs(product)?;
                    let bytes = rounding.carry_tmp_bytes::<BE, Rg>(self.module, quotient, remainder != 0);
                    self.trace.reserve_arena(bytes);
                }
                let (carry, arena) = self.trace.carry_with_arena(product)?;
                Some(TapWitness::Carry(carry, arena))
            }
            Rounding::Sum => {
                let fits = |sums: (usize, usize)| sums == (rounding.n, rounding.a_size);
                if self.trace.sum(product).is_some_and(|sums| fits((sums.n(), sums.size()))) {
                    return self.trace.sum_mut(product).map(|sum| TapWitness::Sum(sum, 0));
                }
                // The column of the trace takes whole a sum of the limbs of the operand.
                self.trace.progress.copy_spare = true;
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
        self.trace.kept() != Rounding::Values && self.trace.progress.remaining != 0 && self.product().is_some()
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
                role: EncodedRole::Constant,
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
        if let ColumnEvent::Round(shape) = kind {
            assert!(
                (shape.n, shape.res_size) == (column.n(), column.size()),
                "wrong rounding result layout"
            );
            if let Some(requested) = self.trace.progress.requested {
                assert!(requested == shape, "rounding differs from its witness request");
            }
            if let Some(product) = self.product() {
                if self.trace.progress.requested.is_none() {
                    self.check_rounding(product, &shape);
                    assert!(self.trace.kept() == Rounding::Values, "missing rounding witness");
                }
                assert_column_storage::<BE, BE::ZnxWord>(column.data(), column.shape(), col);
                if std::mem::take(&mut self.trace.progress.copy_spare) {
                    self.trace.keep_spare_sum(module, product);
                }
                if self.trace.output_is_saved(product) {
                    // output_mut writes this same column.
                    retained = None;
                }
                if let Some(mut output) = self.trace.output_mut(product) {
                    BE::vec_znx_copy(module, &mut output, 0, column, col);
                }
                self.trace.progress.remaining -= 1;
            }
            self.trace.progress.requested = None;
            self.trace.progress.rounded += 1;
        }
        if let Some(value) = retained {
            assert_column_storage::<BE, BE::ZnxWord>(column.data(), column.shape(), col);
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

    fn refused(&mut self, _: &Module<BE>, _: &RoundingShape) {
        self.trace.progress.requested = None;
        self.trace.progress.copy_spare = false;
    }

    fn rounded(&mut self, module: &Module<BE>, res: &VecZnxBackendRef<'_, BE, Rg>, res_col: usize) {
        let shape = self.trace.progress.requested.expect("missing rounding witness");
        self.column(module, ColumnEvent::Round(shape), res, res_col);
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
            panic!("unexpected sampling distribution")
        };
        let index = self.trace.progress.noised;
        if self.replay.is_some() {
            if let Some(value) = self.event(ColumnEvent::Sample { base2k, k, eta }, n, size) {
                {
                    let mut sample = self.trace.saved_mut(value).expect("trace has no sampled column storage");
                    draw_sample(module, &mut sample, base2k, k, noise, seed);
                }
            }
            self.trace.progress.cursor += 1;
        } else {
            let &value = self
                .trace
                .sample_values
                .get(index)
                .expect("the run samples a value the traced run did not");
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

impl<BE: Backend, Rg: Ring> Trace<BE, Rg> {
    fn matches_plan(&self, plan: &ReplayPlan) -> bool {
        self.replay
            .as_deref()
            .is_some_and(|bound| ptr::eq(bound, plan) || bound == plan)
    }
}

impl<BE, Rg: Ring> Trace<BE, Rg>
where
    BE: Backend + HalVecZnxImpl<Rg> + HalVecZnxDftImpl<Rg> + 'static,
    Module<BE>: VecZnxBigAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    /// Executes the caller's HAL computation on the capturing backend of `module`, fills this trace according to
    /// `rounds` and returns the computation's result. The caller supplies the operands of the agreed circuit.
    /// Use [`try_run`](Self::try_run) when the computation returns `Result`.
    ///
    /// `rounds` names the products in the order of [`Circuit::products`](crate::layouts::Circuit::products), each once
    /// ([`TraceTap`]). A run that unwinds, or is refused once it started, leaves a trace that
    /// [`vhe_session_derive`](crate::api::VHESessionDerive::vhe_session_derive) refuses until a run into it finishes.
    ///
    /// # Panics
    ///
    /// As [`TraceTap::new`] and [`TraceTap::finish`], and as [`TraceTap`] states for the roundings and samples of the run.
    pub fn run<R>(&mut self, module: &Module<BE>, rounds: &[Option<usize>], run: impl FnOnce(&Module<Capturing<BE>>) -> R) -> R {
        let Ok(value) = self.try_run(module, rounds, |captured| Ok::<_, Infallible>(run(captured)));
        value
    }

    /// Like [`run`](Self::run) for a fallible computation with a logical rounding schedule.
    ///
    /// # Errors
    ///
    /// Returns the computation's error unchanged and leaves the trace unfinished until a successful refill.
    /// Writes to caller buffers remain in place.
    ///
    /// # Panics
    ///
    /// As [`run`](Self::run). Missing steps are checked only on `Ok`.
    pub fn try_run<T, E>(
        &mut self,
        module: &Module<BE>,
        rounds: &[Option<usize>],
        run: impl FnOnce(&Module<Capturing<BE>>) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut tap: TraceTap<'_, BE, Rg> = TraceTap::new(module, self, rounds);
        let res = capture_ring::<BE, Rg, _>(&mut tap, || run(module.reinterpret()))?;
        tap.finish();
        Ok(res)
    }

    /// Run or refill this trace using the schedule bound at allocation.
    /// Drop any checkpoints holding its feeds first.
    /// Use [`try_replay`](Self::try_replay) when the computation returns `Result`.
    ///
    /// # Panics
    ///
    /// If allocated without a replay plan or if a check in [`run_plan`](Self::run_plan) fails.
    pub fn replay<R>(&mut self, module: &Module<BE>, run: impl FnOnce(&Module<Capturing<BE>>) -> R) -> R {
        let Ok(value) = self.try_replay(module, |captured| Ok::<_, Infallible>(run(captured)));
        value
    }

    /// Like [`replay`](Self::replay) for a fallible computation using the bound schedule.
    ///
    /// # Errors
    ///
    /// As [`try_run_plan`](Self::try_run_plan).
    ///
    /// # Panics
    ///
    /// As [`replay`](Self::replay). Missing events are checked only on `Ok`.
    pub fn try_replay<T, E>(
        &mut self,
        module: &Module<BE>,
        run: impl FnOnce(&Module<Capturing<BE>>) -> Result<T, E>,
    ) -> Result<T, E> {
        let plan = Arc::clone(self.replay.as_ref().expect("trace has no replay plan"));
        self.try_run_plan(module, &plan, run)
    }

    /// Runs the agreed computation and records the columns and rounding witnesses named by its replay plan.
    /// Use [`try_run_plan`](Self::try_run_plan) when the computation returns `Result`.
    /// Drop any checkpoints holding the feeds of this trace before replay. A replay refused once it started leaves a
    /// trace that [`vhe_session_derive`](crate::api::VHESessionDerive::vhe_session_derive) refuses until a replay
    /// finishes.
    ///
    /// # Panics
    ///
    /// A schedule, module degree or sampling PRNG mismatch is refused before `run` starts. A block from a
    /// chain must pair all maps locally to run alone. The events
    /// reported by `run` must match the plan.
    pub fn run_plan<R>(&mut self, module: &Module<BE>, plan: &ReplayPlan, run: impl FnOnce(&Module<Capturing<BE>>) -> R) -> R {
        let Ok(value) = self.try_run_plan(module, plan, |captured| Ok::<_, Infallible>(run(captured)));
        value
    }

    /// Like [`run_plan`](Self::run_plan) for a fallible computation with an explicit schedule.
    ///
    /// # Errors
    ///
    /// Returns the computation's error unchanged. The trace remains unfinished until a successful
    /// refill, even if the last event was reported. Writes to caller buffers remain in place.
    ///
    /// # Panics
    ///
    /// As [`run_plan`](Self::run_plan). Missing events are checked only on `Ok`.
    pub fn try_run_plan<T, E>(
        &mut self,
        module: &Module<BE>,
        plan: &ReplayPlan,
        run: impl FnOnce(&Module<Capturing<BE>>) -> Result<T, E>,
    ) -> Result<T, E> {
        TraceTap::check_replay(module, self, plan);
        if self.route.is_some() {
            plan.validate_local_maps();
        }
        let mut tap = TraceTap::for_replay(module, self, plan);
        let result = capture_ring::<BE, Rg, _>(&mut tap, || run(module.reinterpret()))?;
        tap.finish();
        Ok(result)
    }
}
