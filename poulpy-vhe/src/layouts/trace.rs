use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc},
    layouts::{
        Backend, DataViewMut, Module, Ring, RoundingCarry, ScratchArena, ScratchOwned, Standard, VecZnx, VecZnxBackendMut,
        VecZnxBackendRef, VecZnxBig, VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxBigOwned, VecZnxBigToBackendMut,
        VecZnxBigToBackendRef, vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    oep::{HalVecZnxBigImpl, HalVecZnxDftImpl},
    source::PrivateSeed,
    wipe_bytes,
};
use std::{collections::BTreeMap, marker::PhantomData, sync::Arc};

use crate::{
    capture::{ColumnEvent, Progress, PublicConstants, ReplayPlan, ReplayRoute},
    derived::DerivationPlan,
    layouts::{Circuit, CircuitChain, CircuitOutput, CircuitValueKind, CircuitValueLayout, Rounding},
};

/// What a run of the computation a [`Circuit`] states leaves for its proof, beside its operands: what each of its
/// products is rounded from, or what its rounding leaves, and the seed each of its sampled values was drawn from.
///
/// Together with the operands and any [manually supplied intermediates](Self::alloc_for_replay_with_manual),
/// it determines the remaining values, each the output of a kernel of [`poulpy_hal::api`] or kept here, which
/// [`vhe_session_derive`](crate::api::VHESessionDerive::vhe_session_derive) feeds: the computation runs once,
/// writes its trace, and is proven from it then or later.
///
/// A trace keeps, of each node of the circuit that rounds a product, what a [`Rounding`] names, chosen when it is
/// allocated:
///
/// - **Sums** ([`Rounding::Sum`]). Each rounded product has a wide column in a shared buffer.
///   With a replay plan the column has the exact degree, limb extent and signed offset of its numeric kernel.
///   The raw sum determines the output and carry at that offset.
/// - **Carries** ([`Rounding::Carry`]). Per node that rounds a product, its quotient and, when its rounding drops
///   bits, its remainder, at the layouts [`Self::quotient`] and [`Circuit::remainder`] give, all in one buffer,
///   and its output when that is an internal value. A few limbs per node where a sum is a wide word on every limb the product
///   reaches. It feeds a proof system that asks for carries, or for nothing.
/// - **Values** ([`Rounding::Values`]). Per node that rounds a product and writes an internal value, that value. It
///   feeds a proof system that asks for nothing of a rounding.
///
/// and one seed per sampled value of the circuit, in the order of the values ([`Circuit::sampled`]).
///
/// A trace retains the circuit and the checked schedule used to allocate its storage. Replay checks that schedule
/// before writing. Its plan sizes the raw sums, host staging and largest carry arena for the allocation module. A run
/// with a different module may need a larger carry arena. A run without a plan learns the raw sum layouts and carry
/// queries from the kernels as they run. The trace retains these buffers for subsequent runs and erases each replaced
/// arena before releasing it. The trace of a circuit with a secret input is a secret, all of it, and has neither
/// `Debug` nor serialization. Dropping the trace erases its data, except saved columns still held by
/// [`super::ChainCheckpoints`], which are erased by their last owner.
pub struct Trace<BE: Backend, Rg: Ring = Standard> {
    kept: Rounding,
    pub(crate) circuit: Circuit<Rg>,
    pub(crate) product_nodes: Vec<usize>,
    pub(crate) sample_values: Vec<usize>,
    pub(crate) derivation: DerivationPlan,
    pub(crate) widths: Arc<[usize]>,
    pub(crate) replay: Option<Arc<ReplayPlan>>,
    /// Largest tracked operation, including events that retain no column.
    capture_degree: usize,
    /// Only inverse transforms require the backend floor. A coefficient window may be narrower.
    min_idft_degree: Option<usize>,
    pub(crate) constants: PublicConstants,
    pub(crate) route: Option<(usize, Arc<ReplayRoute>)>,
    pub(crate) progress: Progress,
    /// Whether a run into the trace started and did not finish: its columns then mix two runs.
    interrupted: bool,
    sums: Option<Sums<BE>>,
    /// Per node that rounds a product, its quotient and its remainder: `None` unless the trace keeps carries.
    carries: Option<Carries<BE>>,
    /// Per node that rounds a product, its output when the trace keeps it: empty when the trace keeps sums.
    outputs: Vec<ProductOutput<BE, Rg>>,
    pub(super) feeds: Arc<TraceFeeds<BE, Rg>>,
    seeds: Vec<PrivateSeed>,
    work: Workspace<BE, Rg>,
}

type Column<BE, Rg> = VecZnx<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord, Rg>;

// A replay event may retain an internal product by value as well as by product index.
// In that case the saved feed owns the only copy, including while a checkpoint holds it.
enum ProductOutput<BE: Backend, Rg: Ring> {
    Absent,
    Owned(Column<BE, Rg>),
    Saved(usize),
}

/// The saved replay columns and their exact wire projections.
pub(super) struct TraceFeeds<BE: Backend, Rg: Ring> {
    saved: Vec<Option<Column<BE, Rg>>>,
    copies: BTreeMap<usize, usize>,
}

impl<BE: Backend, Rg: Ring> TraceFeeds<BE, Rg> {
    pub(super) fn source(&self, value: usize) -> usize {
        self.copies.get(&value).copied().unwrap_or(value)
    }

    pub(super) fn saved(&self, value: usize) -> Option<VecZnxBackendRef<'_, BE, Rg>> {
        self.saved.get(value)?.as_ref().map(vec_znx_backend_ref::<BE, Rg>)
    }
}

impl<BE: Backend, Rg: Ring> Drop for TraceFeeds<BE, Rg> {
    fn drop(&mut self) {
        for column in self.saved.iter_mut().flatten() {
            BE::wipe_view(vec_znx_backend_mut::<BE, Rg>(column).data_mut());
        }
    }
}

/// The raw accumulators, each in an aligned region of one backend buffer.
struct Sums<BE: Backend> {
    buffer: BE::OwnedBuf,
    places: Vec<SumPlace>,
}

struct SumPlace {
    start: usize,
    bytes: usize,
    n: usize,
    size: usize,
    offset: i64,
}

impl<BE: Backend> Sums<BE> {
    fn column_mut<Rg: Ring>(&mut self, product: usize) -> Option<VecZnxBigBackendMut<'_, BE, Rg>> {
        let p = self.places.get(product)?;
        Some(VecZnxBig::from_data(
            BE::region_mut(&mut self.buffer, p.start, p.bytes),
            p.n,
            1,
            p.size,
        ))
    }
}

/// Temporary storage reused across runs of this trace.
struct Workspace<BE: Backend, Rg: Ring> {
    host: HostStaging,
    /// The sum of a normalization whose limbs are not those of the sums of the trace.
    sum: Vec<VecZnxBigOwned<BE, Rg>>,
    arena: Option<CarryArena<BE>>,
}

/// Staging storage for columns generated on the host. It holds the words of a private column until a later column
/// overwrites them, which a shorter one does only on its prefix, so erase it when it is released.
struct HostStaging(Vec<u8>);

impl HostStaging {
    fn wipe(&mut self) {
        wipe_bytes(&mut self.0);
    }
}

impl Drop for HostStaging {
    fn drop(&mut self) {
        self.wipe();
    }
}

/// A carrying normalization can leave a canonical sum in the arena. Erase it on replacement as well as
/// when the trace is dropped.
struct CarryArena<BE: Backend>(ScratchOwned<BE>);

impl<BE: Backend> Drop for CarryArena<BE> {
    fn drop(&mut self) {
        BE::wipe_view(&mut BE::view_mut(&mut self.0.data));
    }
}

/// The carries of a trace, all in one buffer, so that a kernel that writes the quotient and the remainder of a
/// rounding binds one buffer for both: on a device each buffer a launch binds has a cost of its own.
struct Carries<BE: Backend> {
    buffer: ScratchOwned<BE>,
    /// Per node that rounds a product, where its carry is.
    places: Vec<CarryPlace>,
}

/// Where the carry of a node is in the buffer of the carries: its degree, and the byte offset and the limbs of
/// its quotient, and of its remainder when its rounding drops bits.
struct CarryPlace {
    n: usize,
    quotient: (usize, usize),
    remainder: Option<(usize, usize)>,
}

impl<BE: Backend> Carries<BE> {
    /// The quotient and the remainder of the `product`-th node, to read.
    #[allow(clippy::type_complexity)]
    fn columns<Rg: Ring>(&self, product: usize) -> (VecZnxBackendRef<'_, BE, Rg>, Option<VecZnxBackendRef<'_, BE, Rg>>) {
        let place: &CarryPlace = self
            .places
            .get(product)
            .expect("the trace has no such node that rounds a product");
        let column = |(offset, size): (usize, usize)| -> VecZnxBackendRef<'_, BE, Rg> {
            VecZnx::from_data(
                BE::region(&self.buffer.data, offset, BE::vec_znx_bytes_of(place.n, 1, size)),
                place.n,
                1,
                size,
            )
        };
        (column(place.quotient), place.remainder.map(column))
    }

    /// Disjoint mutable carry columns at the stored offset of this product.
    fn carry_mut<Rg: Ring>(&mut self, product: usize) -> RoundingCarry<'_, BE, Rg> {
        let bytes = |n: usize, size: usize| BE::vec_znx_bytes_of(n, 1, size);
        let place = self
            .places
            .get(product)
            .expect("the trace has no such node that rounds a product");
        let arena = self.buffer.arena().split_at(place.quotient.0).1;
        let (region, arena) = arena.take_region(bytes(place.n, place.quotient.1));
        let quotient: VecZnxBackendMut<'_, BE, Rg> = VecZnx::from_data(region, place.n, 1, place.quotient.1);
        let remainder: Option<VecZnxBackendMut<'_, BE, Rg>> = place.remainder.map(|(_, size)| {
            let (region, _) = arena.take_region(bytes(place.n, size));
            VecZnx::from_data(region, place.n, 1, size)
        });
        RoundingCarry {
            quotient: (quotient, 0),
            remainder: remainder.map(|remainder| (remainder, 0)),
        }
    }
}

/// Placement of columns that share one aligned backend buffer.
struct PackedColumns<P> {
    bytes: usize,
    places: Vec<P>,
}

fn place<BE: Backend>(end: &mut usize, bytes: usize) -> usize {
    let start = *end;
    *end = start.checked_add(BE::scratch_aligned(bytes)).expect("trace arena too large");
    start
}

struct TraceLayout {
    sums: Option<PackedColumns<SumPlace>>,
    carries: Option<PackedColumns<CarryPlace>>,
    outputs: Vec<Option<usize>>,
    saved: Vec<Option<CircuitValueLayout>>,
    product_nodes: Vec<usize>,
    sample_values: Vec<usize>,
}

impl TraceLayout {
    fn new<BE: Backend, Rg: Ring>(circuit: &Circuit<Rg>, widths: &[usize], kept: Rounding, plan: Option<&ReplayPlan>) -> Self {
        let products = circuit.products();
        let mut saved = plan.map_or_else(Vec::new, |_| vec![None; circuit.values().len()]);
        let mut raw = if kept == Rounding::Sum {
            vec![None; products.len()]
        } else {
            Vec::new()
        };
        for event in plan.into_iter().flat_map(|plan| &plan.events) {
            if let Some(value) = event.retained() {
                let layout = circuit.values()[value].layout;
                assert!(
                    (event.ring, event.n, event.size) == (Rg::WIRE_TAG, layout.n, layout.size),
                    "wrong retained column layout"
                );
                saved[value] = Some(layout);
            }
            if kept == Rounding::Sum
                && let (ColumnEvent::Round(shape), Some(p)) = (event.kind, event.product)
            {
                raw[p] = Some((shape.n, shape.a_size, shape.res_offset));
            }
        }
        let sums = (kept == Rounding::Sum).then(|| {
            let mut end = 0;
            let places = products
                .iter()
                .zip(raw)
                .map(|(&node, shape)| {
                    let (n, size, offset) = shape.unwrap_or_else(|| {
                        let layout = circuit.accumulator(node).expect("a product has an accumulator");
                        (layout.n, layout.size, 0)
                    });
                    let bytes = BE::vec_znx_big_bytes_of(n, 1, size);
                    SumPlace {
                        start: place::<BE>(&mut end, bytes),
                        bytes,
                        n,
                        size,
                        offset,
                    }
                })
                .collect();
            PackedColumns { bytes: end, places }
        });
        let carries = (kept == Rounding::Carry).then(|| {
            let mut end = 0;
            let mut column = |layout: CircuitValueLayout| {
                (
                    place::<BE>(&mut end, BE::vec_znx_bytes_of(layout.n, 1, layout.size)),
                    layout.size,
                )
            };
            let places = products
                .iter()
                .map(|&node| {
                    let quotient = circuit
                        .quotient_with_widths(node, widths)
                        .expect("a node that rounds a product has a quotient");
                    CarryPlace {
                        n: quotient.n,
                        quotient: column(quotient),
                        remainder: circuit.remainder(node).map(&mut column),
                    }
                })
                .collect();
            PackedColumns { bytes: end, places }
        });
        let outputs = if kept == Rounding::Sum {
            Vec::new()
        } else {
            products
                .iter()
                .copied()
                .map(|node| {
                    let CircuitOutput::Value(out) = circuit.nodes()[node].out else {
                        return None;
                    };
                    (circuit.values()[out].kind == CircuitValueKind::Internal).then_some(out)
                })
                .collect()
        };
        Self {
            sums,
            carries,
            outputs,
            saved,
            product_nodes: products,
            sample_values: circuit.sampled(),
        }
    }
}

impl<BE: Backend, Rg: Ring> Trace<BE, Rg> {
    /// Refuses a trace with a different intrinsic circuit before derivation.
    pub fn assert_circuit(&self, circuit: &Circuit<Rg>) {
        assert!(&self.circuit == circuit, "trace belongs to another circuit");
    }

    /// Marks a run into the trace as started. Until [`Self::finish_run`], derivation refuses the trace.
    pub(crate) fn start_run(&mut self) {
        self.interrupted = true;
    }

    /// Marks the run into the trace as finished, every step of the traced run taken.
    pub(crate) fn finish_run(&mut self) {
        self.interrupted = false;
    }

    /// Refuses a trace whose last run started and did not finish.
    pub(crate) fn assert_finished(&self) {
        assert!(!self.interrupted, "the last run into the trace did not finish");
    }

    /// A replay must use the generator named by its sampled operands.
    pub(crate) fn assert_prng(&self, module: &Module<BE>) {
        assert!(
            module.sampling_prngs().noise == module.prng(),
            "a proven module draws its seeds and its noise under one PRNG"
        );
        assert!(
            self.circuit.sampling_prng.is_none_or(|prng| prng == module.prng()),
            "a sampled value is not drawn under the PRNG of the module"
        );
    }

    /// Allocates a trace with each product at its logical accumulator layout.
    /// The module selects the storage backend. This schedule has no raw kernel shapes to query in advance.
    pub fn alloc(_module: &Module<BE>, circuit: &Circuit<Rg>, kept: Rounding) -> Self {
        Self::allocate_storage(circuit, circuit.widths(), kept, None, &[])
    }

    /// Allocates a block trace using the quotient widths of the complete chain.
    /// Supply the block's replay plan when capturing raw sums and internal columns.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain or is of another ring, or the plan is invalid, as [`Self::alloc_for_replay`] states, or omits
    /// an internal value that no kernel derives.
    pub fn alloc_for_block(
        module: &Module<BE>,
        chain: &CircuitChain,
        block: usize,
        kept: Rounding,
        plan: Option<&ReplayPlan>,
    ) -> Self
    where
        BE: HalVecZnxDftImpl<Rg>,
    {
        let circuit = chain
            .circuit(block)
            .typed()
            .expect("the block is of another ring than the trace");
        if let Some(plan) = plan {
            plan.validate(circuit, kept, &[]);
        }
        Self::allocate(module, circuit, chain.widths(block), kept, plan.cloned().map(Arc::new), &[])
    }

    /// Like [`Self::alloc_for_block`] with a replay plan and manual values as in
    /// [`Self::alloc_for_replay_with_manual`]. Uses the full chain's carry widths.
    ///
    /// # Panics
    ///
    /// If the block index, its ring, the schedule or the manual values are invalid.
    pub fn alloc_for_block_with_manual(
        module: &Module<BE>,
        chain: &CircuitChain,
        block: usize,
        kept: Rounding,
        plan: &ReplayPlan,
        manual: &[usize],
    ) -> Self
    where
        BE: HalVecZnxDftImpl<Rg>,
    {
        let circuit = chain
            .circuit(block)
            .typed()
            .expect("the block is of another ring than the trace");
        plan.validate(circuit, kept, manual);
        Self::allocate(
            module,
            circuit,
            chain.widths(block),
            kept,
            Some(Arc::new(plan.clone())),
            manual,
        )
    }

    pub(crate) fn allocate(
        module: &Module<BE>,
        circuit: &Circuit<Rg>,
        widths: &Arc<[usize]>,
        kept: Rounding,
        replay: Option<Arc<ReplayPlan>>,
        manual: &[usize],
    ) -> Self
    where
        BE: HalVecZnxDftImpl<Rg>,
    {
        let mut trace = Self::allocate_storage(circuit, widths, kept, replay.clone(), manual);
        if let Some(plan) = replay.as_deref() {
            trace.reserve_carries(module, plan);
        }
        trace
    }

    pub(crate) fn reserve_arena(&mut self, bytes: usize) {
        if self
            .work
            .arena
            .as_ref()
            .is_none_or(|held| BE::len_bytes(&held.0.data) < bytes)
        {
            self.work.arena = Some(CarryArena(ScratchOwned::alloc(bytes)));
        }
    }

    /// The largest carrying normalization determines the arena shared by the block's products.
    pub(crate) fn reserve_carries(&mut self, module: &Module<BE>, plan: &ReplayPlan)
    where
        BE: HalVecZnxDftImpl<Rg>,
    {
        if self.kept == Rounding::Carry
            && let Some(bytes) = plan
                .events
                .iter()
                .filter_map(|event| {
                    let (ColumnEvent::Round(shape), Some(product)) = (event.kind, event.product) else {
                        return None;
                    };
                    let (quotient, remainder) = self.carry_limbs(product)?;
                    Some(shape.carry_tmp_bytes::<BE, Rg>(module, quotient, remainder != 0))
                })
                .max()
        {
            self.reserve_arena(bytes);
        }
    }

    fn allocate_storage(
        circuit: &Circuit<Rg>,
        widths: &Arc<[usize]>,
        kept: Rounding,
        replay: Option<Arc<ReplayPlan>>,
        manual: &[usize],
    ) -> Self {
        let plan = replay.as_deref();
        let layout = TraceLayout::new::<BE, Rg>(circuit, widths, kept, plan);
        let host_words = layout
            .saved
            .iter()
            .flatten()
            .filter(|v| v.size == 1)
            .map(|v| v.n)
            .max()
            .unwrap_or(0);
        let column = |layout: CircuitValueLayout| -> Column<BE, Rg> { vec_znx_alloc_zeroed::<BE, Rg>(layout.n, 1, layout.size) };
        Self {
            kept,
            circuit: circuit.clone(),
            widths: widths.clone(),
            capture_degree: match plan {
                Some(plan) => plan.events.iter().map(|event| event.n).max(),
                None => layout
                    .product_nodes
                    .iter()
                    .map(|&i| circuit.node_degree(i))
                    .chain(layout.sample_values.iter().map(|&v| circuit.values()[v].layout.n))
                    .max(),
            }
            .unwrap_or(1),
            min_idft_degree: plan.and_then(|plan| {
                plan.events
                    .iter()
                    .filter_map(|event| match event.kind {
                        ColumnEvent::Round(shape) if shape.idft => Some(event.n),
                        _ => None,
                    })
                    .min()
            }),
            constants: Default::default(),
            route: None,
            progress: Default::default(),
            interrupted: false,
            sums: layout.sums.map(|sums| Sums {
                buffer: BE::alloc_zeroed_bytes(sums.bytes),
                places: sums.places,
            }),
            carries: layout.carries.map(|carries| Carries {
                buffer: ScratchOwned {
                    data: BE::alloc_zeroed_bytes(carries.bytes),
                    _phantom: PhantomData,
                },
                places: carries.places,
            }),
            outputs: layout
                .outputs
                .into_iter()
                .map(|out| match out {
                    None => ProductOutput::Absent,
                    Some(v) if layout.saved.get(v).is_some_and(Option::is_some) => ProductOutput::Saved(v),
                    Some(v) => ProductOutput::Owned(column(circuit.values()[v].layout)),
                })
                .collect(),
            derivation: DerivationPlan::new::<BE, Rg>(
                circuit,
                &layout.product_nodes,
                &layout.sample_values,
                &layout.saved,
                kept,
                manual,
            ),
            feeds: Arc::new(TraceFeeds {
                saved: layout.saved.into_iter().map(|layout| layout.map(column)).collect(),
                copies: plan.into_iter().flat_map(|plan| plan.copies.iter().copied()).collect(),
            }),
            seeds: (0..layout.sample_values.len())
                .map(|_| PrivateSeed::from([0u8; 32]))
                .collect(),
            replay,
            product_nodes: layout.product_nodes,
            sample_values: layout.sample_values,
            work: Workspace {
                host: HostStaging(vec![
                    0;
                    host_words.checked_mul(size_of::<i64>()).expect("host column too large")
                ]),
                sum: Vec::new(),
                arena: None,
            },
        }
    }

    /// Allocates the rounding witnesses and internal columns named by a replay plan, whose roundings follow the order
    /// of the nodes of `circuit` ([`ReplayPlan`]).
    ///
    /// # Panics
    ///
    /// If the plan is invalid, its roundings out of that order included, or omits an internal value that no kernel
    /// derives.
    pub fn alloc_for_replay(module: &Module<BE>, circuit: &Circuit<Rg>, kept: Rounding, plan: &ReplayPlan) -> Self
    where
        BE: HalVecZnxDftImpl<Rg>,
    {
        Self::alloc_for_replay_with_manual(module, circuit, kept, plan, &[])
    }

    /// Allocates a replay trace when the caller provides some intermediates directly.
    ///
    /// List each unsaved internal value with no derivation kernel once in `manual`.
    /// You may also list unsaved outputs of narrow normalization and digit decomposition,
    /// for example when their inputs exceed the kernel's numeric bounds. Product outputs
    /// are covered by the rounding schedule and cannot be listed.
    /// Feed those values before calling [`vhe_session_derive`](crate::VHESessionDerive::vhe_session_derive).
    /// Supply them through its `read` callback too if a later kernel reads them.
    /// Replay still checks every product, including raw sums at signed offsets.
    ///
    /// # Panics
    ///
    /// If the plan is invalid, an omission is undeclared or a manual index is extra or repeated.
    pub fn alloc_for_replay_with_manual(
        module: &Module<BE>,
        circuit: &Circuit<Rg>,
        kept: Rounding,
        plan: &ReplayPlan,
        manual: &[usize],
    ) -> Self
    where
        BE: HalVecZnxDftImpl<Rg>,
    {
        plan.validate(circuit, kept, manual);
        Self::allocate(module, circuit, circuit.widths(), kept, Some(Arc::new(plan.clone())), manual)
    }

    /// The quotient layout of a product node, including incoming wire bounds for a chain block.
    /// Returns `None` for a node that rounds no product, independently of the witnesses kept by this trace.
    ///
    /// # Panics
    ///
    /// If `node` is outside the circuit.
    pub fn quotient(&self, node: usize) -> Option<CircuitValueLayout> {
        self.circuit.quotient_with_widths(node, &self.widths)
    }

    /// The prover column from which an exact wire projection can be fed, or `value` itself.
    pub fn feed_source(&self, value: usize) -> usize {
        self.feeds.source(value)
    }

    /// The retained column for this value or its [exact source](Self::feed_source), if saved by replay.
    pub fn saved(&self, value: usize) -> Option<VecZnxBackendRef<'_, BE, Rg>> {
        self.feeds.saved(self.feed_source(value))
    }

    /// Check all known capture requirements before resetting any block of a run.
    pub(crate) fn assert_capture_ready(&mut self, module: &Module<BE>) {
        self.assert_prng(module);
        assert!(
            self.capture_degree <= module.n() && self.min_idft_degree.is_none_or(|n| n >= BE::MIN_DEGREE),
            "capture degree outside module"
        );
        Self::exclusive_feeds(&mut self.feeds);
    }

    /// Writable storage for a retained replay column, indexed by circuit value.
    pub(crate) fn saved_mut(&mut self, value: usize) -> Option<VecZnxBackendMut<'_, BE, Rg>> {
        Self::exclusive_feeds(&mut self.feeds)
            .saved
            .get_mut(value)?
            .as_mut()
            .map(vec_znx_backend_mut::<BE, Rg>)
    }

    fn exclusive_feeds(feeds: &mut Arc<TraceFeeds<BE, Rg>>) -> &mut TraceFeeds<BE, Rg> {
        Arc::get_mut(feeds).expect("drop the chain checkpoints before capturing into the trace again")
    }

    /// Upload directly into the retained column, reusing the largest staging
    /// buffer even when successive reports have different degrees.
    pub(crate) fn save_host_column(&mut self, value: usize, word: &dyn Fn(usize) -> i64)
    where
        BE: Backend<ZnxWord = i64>,
    {
        let column = Self::exclusive_feeds(&mut self.feeds).saved[value]
            .as_mut()
            .expect("missing host replay column");
        // Backend padding is not part of the producer's polynomial. The transfer zeroes the tail.
        let bytes = column.n().checked_mul(size_of::<i64>()).expect("host column too large");
        let host = &mut self.work.host.0;
        for (i, dst) in host[..bytes].chunks_exact_mut(size_of::<i64>()).enumerate() {
            dst.copy_from_slice(&word(i).to_ne_bytes());
        }
        BE::copy_from_host(column.data_mut(), &host[..bytes]);
    }

    /// The spare sum of the trace, of degree `n` and `size` limbs: the one kept from an earlier run when it has
    /// that shape.
    pub(crate) fn spare_sum(&mut self, module: &Module<BE>, n: usize, size: usize) -> VecZnxBigBackendMut<'_, BE, Rg>
    where
        Module<BE>: VecZnxBigAlloc<BE>,
    {
        let sums = &mut self.work.sum;
        if let Some(i) = sums.iter().position(|sum| (sum.n(), sum.size()) == (n, size)) {
            sums.swap(0, i);
        } else {
            sums.insert(0, module.vec_znx_big_alloc(n, 1, size));
        }
        sums[0].to_backend_mut()
    }

    /// Writes the spare sum into column `product` of the sums, which takes it whole.
    pub(crate) fn keep_spare_sum(&mut self, module: &Module<BE>, product: usize)
    where
        BE: HalVecZnxBigImpl<Rg>,
    {
        let spare = self.work.sum.first().expect("a sum was taken into the spare column");
        let sums = self.sums.as_mut().expect("a trace that keeps sums has them");
        // The identity automorphism writes a column from another whole, zero past its limbs.
        let mut sum = sums
            .column_mut(product)
            .expect("the trace has no such node that rounds a product");
        BE::vec_znx_big_automorphism(module, 1, &mut sum, 0, &spare.to_backend_ref(), 0);
    }

    /// The carry columns and the arena reserved for this normalization.
    #[allow(clippy::type_complexity)]
    pub(crate) fn carry_with_arena(&mut self, product: usize) -> Option<(RoundingCarry<'_, BE, Rg>, ScratchArena<'_, BE>)> {
        let carries = self.carries.as_mut()?;
        let scratch = &mut self.work.arena.as_mut().expect("missing carry arena").0;
        Some((carries.carry_mut::<Rg>(product), scratch.borrow()))
    }

    /// What the trace keeps of each node that rounds a product.
    pub fn kept(&self) -> Rounding {
        self.kept
    }

    /// The number of nodes that round a product the trace was allocated for.
    pub fn products(&self) -> usize {
        match self.kept {
            Rounding::Sum => self.sums.as_ref().map_or(0, |sums| sums.places.len()),
            _ => self.outputs.len(),
        }
    }

    /// The raw sum in column zero, or `None` if the trace keeps no sums or has no such product.
    pub fn sum(&self, product: usize) -> Option<VecZnxBigBackendRef<'_, BE, Rg>> {
        let sums = self.sums.as_ref()?;
        let p = sums.places.get(product)?;
        Some(VecZnxBig::from_data(
            BE::region(&sums.buffer, p.start, p.bytes),
            p.n,
            1,
            p.size,
        ))
    }

    /// The writable counterpart of [`Self::sum`], with the same absent cases.
    pub fn sum_mut(&mut self, product: usize) -> Option<VecZnxBigBackendMut<'_, BE, Rg>> {
        self.sums.as_mut()?.column_mut(product)
    }

    /// The signed binary shift applied when the raw sum was rounded.
    ///
    /// # Panics
    ///
    /// If this trace keeps no sums or has no such product.
    pub fn sum_offset(&self, product: usize) -> i64 {
        self.sums
            .as_ref()
            .expect("the trace keeps sums")
            .places
            .get(product)
            .expect("the trace has no such node that rounds a product")
            .offset
    }

    /// The quotient of the `product`-th node that rounds a product, and its remainder when its rounding drops bits, each
    /// column 0 of its vector: `None` for a trace that keeps no carries.
    ///
    /// # Panics
    ///
    /// If the trace keeps carries and has no such node.
    #[allow(clippy::type_complexity)]
    pub fn carry(&self, product: usize) -> Option<(VecZnxBackendRef<'_, BE, Rg>, Option<VecZnxBackendRef<'_, BE, Rg>>)> {
        self.carries.as_ref().map(|carries| carries.columns::<Rg>(product))
    }

    /// The limbs of the quotient of the `product`-th node that rounds a product and of its remainder, zero when its
    /// rounding drops no bit: `None` for a trace that keeps no carries.
    ///
    /// # Panics
    ///
    /// If the trace keeps carries and has no such node.
    pub fn carry_limbs(&self, product: usize) -> Option<(usize, usize)> {
        let place: &CarryPlace = self
            .carries
            .as_ref()?
            .places
            .get(product)
            .expect("the trace has no such node that rounds a product");
        Some((place.quotient.1, place.remainder.map_or(0, |(_, size)| size)))
    }

    /// The carry of the `product`-th node that rounds a product, as the columns the normalization that rounds it writes:
    /// `None` for a trace that keeps no carries.
    ///
    /// # Panics
    ///
    /// If the trace keeps carries and has no such node.
    pub fn carry_mut(&mut self, product: usize) -> Option<RoundingCarry<'_, BE, Rg>> {
        self.carries.as_mut().map(|carries| carries.carry_mut::<Rg>(product))
    }

    pub(crate) fn output_is_saved(&self, product: usize) -> bool {
        matches!(self.outputs.get(product), Some(ProductOutput::Saved(_)))
    }

    /// The output of the `product`-th node that rounds a product, column 0 of its vector: `None` for a trace that keeps
    /// sums, and for a node whose output is no internal value.
    /// When replay also retains the value, this is the same column as [`Self::saved`].
    ///
    /// # Panics
    ///
    /// If the trace keeps outputs and has no such node.
    pub fn output(&self, product: usize) -> Option<VecZnxBackendRef<'_, BE, Rg>> {
        if self.kept == Rounding::Sum {
            return None;
        }
        match self
            .outputs
            .get(product)
            .expect("the trace has no such node that rounds a product")
        {
            ProductOutput::Absent => None,
            ProductOutput::Owned(output) => Some(vec_znx_backend_ref::<BE, Rg>(output)),
            ProductOutput::Saved(value) => self.saved(*value),
        }
    }

    /// [`Self::output`], for the computation that writes it.
    ///
    /// # Panics
    ///
    /// If the trace keeps outputs and has no such node, or a checkpoint holds this saved output.
    pub fn output_mut(&mut self, product: usize) -> Option<VecZnxBackendMut<'_, BE, Rg>> {
        if self.kept == Rounding::Sum {
            return None;
        }
        match self
            .outputs
            .get_mut(product)
            .expect("the trace has no such node that rounds a product")
        {
            ProductOutput::Absent => None,
            ProductOutput::Owned(output) => Some(vec_znx_backend_mut::<BE, Rg>(output)),
            ProductOutput::Saved(value) => Self::exclusive_feeds(&mut self.feeds).saved[*value]
                .as_mut()
                .map(vec_znx_backend_mut::<BE, Rg>),
        }
    }

    /// The seeds of the sampled values.
    pub fn seeds(&self) -> &[PrivateSeed] {
        &self.seeds
    }

    /// The seeds of the sampled values, for the computation that writes them: each in place, with
    /// [`PrivateSeed::copy_from`].
    pub fn seeds_mut(&mut self) -> &mut [PrivateSeed] {
        &mut self.seeds
    }
}

impl<BE: Backend, Rg: Ring> Drop for Trace<BE, Rg> {
    fn drop(&mut self) {
        // The seeds and the host staging erase themselves.
        if let Some(sums) = self.sums.as_mut() {
            BE::wipe_view(&mut BE::view_mut(&mut sums.buffer));
        }
        for sums in &mut self.work.sum {
            BE::wipe_view(sums.to_backend_mut().data_mut());
        }
        if let Some(carries) = self.carries.as_mut() {
            BE::wipe_view(&mut BE::view_mut(&mut carries.buffer.data));
        }
        for output in &mut self.outputs {
            if let ProductOutput::Owned(column) = output {
                BE::wipe_view(vec_znx_backend_mut::<BE, Rg>(column).data_mut());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use poulpy_hal::{
        prng::{PRNGId, refuse_prng},
        source::Source,
    };
    use std::{
        cell::RefCell,
        panic::{AssertUnwindSafe, catch_unwind},
        ptr::NonNull,
    };

    use poulpy_hal::{
        AlignedBuf,
        execution::SerialTaskExecutor,
        layouts::{DataView, Host, HostBytesBackend},
    };

    use super::*;
    use crate::{
        capture::{ReplayEvent, Tap},
        layouts::{CircuitFactor, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitTerm, CircuitValue},
        test_suite::assert_refusal,
    };

    thread_local! {
        /// The address and the length of each view the test of this thread erased.
        static WIPED: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    }

    /// The host backend, recording each erasure.
    #[derive(PartialEq, Eq)]
    struct Recording;

    impl Backend for Recording {
        type TaskExecutor = SerialTaskExecutor;
        type ZnxWord = i64;
        type BigWord = i128;
        type DftWord = i64;
        type OwnedBuf = AlignedBuf;
        type BufRef<'a> = &'a [u8];
        type BufMut<'a> = &'a mut [u8];
        type Handle = ();
        type Location = Host;

        fn source(_module: &Module<Self>, prng: PRNGId, _seed: [u8; 32]) -> Source {
            refuse_prng(prng)
        }

        fn vec_znx_bytes_of(n: usize, cols: usize, size: usize) -> usize {
            HostBytesBackend::vec_znx_bytes_of(n, cols, size).next_multiple_of(256)
        }
        fn alloc_bytes(len: usize) -> AlignedBuf {
            HostBytesBackend::alloc_bytes(len)
        }
        fn from_host_bytes(bytes: &[u8]) -> AlignedBuf {
            HostBytesBackend::from_host_bytes(bytes)
        }
        fn to_host_bytes(buf: &AlignedBuf) -> Vec<u8> {
            HostBytesBackend::to_host_bytes(buf)
        }
        fn copy_to_host(buf: &AlignedBuf, dst: &mut [u8]) {
            HostBytesBackend::copy_to_host(buf, dst)
        }
        fn copy_from_host(buf: &mut AlignedBuf, src: &[u8]) {
            HostBytesBackend::copy_from_host(buf, src)
        }
        fn copy_view_to_host(buf: &&[u8], dst: &mut [u8]) {
            HostBytesBackend::copy_view_to_host(buf, dst)
        }
        fn copy_host_to_view(buf: &mut &mut [u8], src: &[u8]) {
            HostBytesBackend::copy_host_to_view(buf, src)
        }
        fn wipe_view(buf: &mut &mut [u8]) {
            WIPED.with_borrow_mut(|wiped| wiped.push((buf.as_ptr().addr(), buf.len())));
            HostBytesBackend::wipe_view(buf)
        }
        fn len_bytes(buf: &AlignedBuf) -> usize {
            HostBytesBackend::len_bytes(buf)
        }
        fn len_bytes_ref(buf: &&[u8]) -> usize {
            buf.len()
        }
        fn len_bytes_mut(buf: &&mut [u8]) -> usize {
            buf.len()
        }
        fn view(buf: &AlignedBuf) -> &[u8] {
            HostBytesBackend::view(buf)
        }
        fn view_ref<'a, 'b>(buf: &'a &'b [u8]) -> &'a [u8]
        where
            Self: 'b,
        {
            buf
        }
        fn view_ref_mut<'a, 'b>(buf: &'a &'b mut [u8]) -> &'a [u8]
        where
            Self: 'b,
        {
            buf
        }
        fn view_mut_ref<'a, 'b>(buf: &'a mut &'b mut [u8]) -> &'a mut [u8]
        where
            Self: 'b,
        {
            buf
        }
        fn view_mut(buf: &mut AlignedBuf) -> &mut [u8] {
            HostBytesBackend::view_mut(buf)
        }
        fn region(buf: &AlignedBuf, offset: usize, len: usize) -> &[u8] {
            HostBytesBackend::region(buf, offset, len)
        }
        fn region_mut(buf: &mut AlignedBuf, offset: usize, len: usize) -> &mut [u8] {
            HostBytesBackend::region_mut(buf, offset, len)
        }
        fn region_ref<'a, 'b>(buf: &'a &'b [u8], offset: usize, len: usize) -> &'a [u8]
        where
            Self: 'b,
        {
            &buf[offset..offset + len]
        }
        fn region_ref_mut<'a, 'b>(buf: &'a &'b mut [u8], offset: usize, len: usize) -> &'a [u8]
        where
            Self: 'b,
        {
            &buf[offset..offset + len]
        }
        fn region_mut_ref<'a, 'b>(buf: &'a mut &'b mut [u8], offset: usize, len: usize) -> &'a mut [u8]
        where
            Self: 'b,
        {
            &mut buf[offset..offset + len]
        }
        unsafe fn destroy(_: NonNull<()>) {}
    }

    const N: usize = 16;

    fn circuit(product: bool) -> Circuit {
        let layout = CircuitValueLayout {
            n: N,
            base2k: 8,
            size: 1,
        };
        let mut values = vec![
            CircuitValue {
                layout,
                kind: CircuitValueKind::Private { k: 8, bound: None },
            },
            CircuitValue {
                layout,
                kind: CircuitValueKind::Public,
            },
        ];
        let term = |count| CircuitTerm {
            coeff: 1,
            shift: 0,
            rotate: 0,
            factors: vec![CircuitFactor::new(0); count],
        };
        let mut nodes = vec![CircuitNode {
            k: 0,
            out: CircuitOutput::Limbs(1),
            terms: vec![term(1)],
        }];
        if product {
            values.push(CircuitValue {
                layout,
                kind: CircuitValueKind::Internal,
            });
            nodes.push(CircuitNode {
                k: 8,
                out: CircuitOutput::Value(2),
                terms: vec![term(2)],
            });
        }
        Circuit::new(
            values,
            vec![
                CircuitOperand {
                    role: CircuitOperandRole::Plaintext,
                    start: 0,
                    cols: 1,
                },
                CircuitOperand {
                    role: CircuitOperandRole::Output,
                    start: 1,
                    cols: 1,
                },
            ],
            nodes,
        )
    }

    fn region(view: &[u8]) -> (usize, usize) {
        (view.as_ptr().addr(), view.len())
    }

    #[test]
    fn test_trace_index_refusals() {
        let c = circuit(true);
        let mut trace: Trace<Recording> = Trace::allocate_storage(&c, c.widths(), Rounding::Carry, None, &[]);
        let message = "the trace has no such node that rounds a product";
        for i in [1, usize::MAX] {
            assert_refusal(message, || trace.carry(i));
            assert_refusal(message, || trace.carry_limbs(i));
            assert_refusal(message, || trace.output(i));
            assert_refusal(message, || {
                let _ = trace.output_mut(i);
            });
        }
    }

    #[test]
    fn test_trace_wipe_carry_arenas_and_outputs() {
        let c = circuit(true);
        let mut trace: Trace<Recording> = Trace::allocate_storage(&c, c.widths(), Rounding::Carry, None, &[]);
        let carries = region(Recording::view(&trace.carries.as_ref().unwrap().buffer.data));
        let output = region(trace.output(0).unwrap().data());
        let bytes = Recording::SCRATCH_ALIGN;
        WIPED.with_borrow_mut(Vec::clear);
        trace.reserve_arena(bytes);
        let (_, scratch) = trace.carry_with_arena(0).unwrap();
        let data = scratch.take_region(bytes).0;
        data.fill(17);
        let first = region(data);
        trace.reserve_arena(bytes);
        let (_, scratch) = trace.carry_with_arena(0).unwrap();
        assert_eq!(region(scratch.take_region(bytes).0), first);
        WIPED.with_borrow(|seen| assert!(seen.is_empty()));

        trace.reserve_arena(3 * bytes);
        let (_, scratch) = trace.carry_with_arena(0).unwrap();
        let second = region(scratch.take_region(3 * bytes).0);
        WIPED.with_borrow(|seen| assert_eq!(seen, &[first]));
        drop(trace);
        WIPED.with_borrow(|seen| {
            assert_eq!(seen.len(), 4);
            for expected in [first, second, carries, output] {
                assert!(seen.contains(&expected));
            }
        });
    }

    #[test]
    fn test_trace_wipe_sums() {
        let c = circuit(true);
        let mut trace: Trace<Recording> = Trace::allocate_storage(&c, c.widths(), Rounding::Sum, None, &[]);
        let module = Module::<HostBytesBackend>::new(N as u64);
        let sums = region(Recording::view(&trace.sums.as_ref().unwrap().buffer));
        let spare = [3, 5].map(|size| region(trace.spare_sum(module.reinterpret(), N, size).data()));
        WIPED.with_borrow_mut(Vec::clear);
        drop(trace);
        WIPED.with_borrow(|seen| {
            assert_eq!(seen.len(), 3);
            for expected in [sums, spare[0], spare[1]] {
                assert!(seen.contains(&expected));
            }
        });
    }

    #[test]
    fn test_trace_saved_padded_column() {
        let c = circuit(false);
        let plan = ReplayPlan {
            events: vec![ReplayEvent {
                n: N,
                size: 1,
                ring: Standard::WIRE_TAG,
                value: Some(0),
                product: None,
                kind: ColumnEvent::Private { base2k: 8, k: 8 },
            }],
            copies: vec![(1, 0)],
        };
        plan.validate(&c, Rounding::Values, &[]);
        let mut trace: Trace<Recording> = Trace::allocate_storage(&c, c.widths(), Rounding::Values, Some(Arc::new(plan)), &[]);
        let input = [3i64; N];
        trace.save_host_column(0, &|i| input[i]);
        assert_eq!(trace.work.host.0, bytemuck::cast_slice(&input));
        trace.work.host.wipe();
        assert!(trace.work.host.0.iter().all(|&b| b == 0));
        assert_eq!(trace.feed_source(1), 0);
        let copy = trace.saved(1).unwrap();
        let held = region(copy.data());
        assert_eq!(held, region(trace.saved(0).unwrap().data()));
        assert_eq!(held.1, 256);
        let (words, tail) = copy.data().split_at(size_of_val(&input));
        assert_eq!(words, bytemuck::cast_slice(&input));
        assert!(tail.iter().all(|&b| b == 0));
        let checkpoint = Arc::clone(&trace.feeds);
        WIPED.with_borrow_mut(Vec::clear);
        drop(trace);
        WIPED.with_borrow(|seen| assert!(seen.is_empty()));
        drop(checkpoint);
        WIPED.with_borrow(|seen| assert_eq!(seen, &[held]));
    }

    #[test]
    fn test_tap_host_column_wipe_on_unwind() {
        struct Visitor;
        impl Tap<Recording, Standard> for Visitor {
            fn column(&mut self, _: &Module<Recording>, _: ColumnEvent, column: &VecZnxBackendRef<'_, Recording>, _: usize) {
                assert_eq!(column.data().len(), 256);
                panic!("stop after upload");
            }
        }
        let module = Module::<HostBytesBackend>::new(N as u64);
        WIPED.with_borrow_mut(Vec::clear);
        let result = catch_unwind(AssertUnwindSafe(|| {
            Visitor.host_column(module.reinterpret(), ColumnEvent::Private { base2k: 8, k: 8 }, N, &|i| {
                i as i64
            });
        }));
        assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"stop after upload"));
        WIPED.with_borrow(|seen| assert!(matches!(seen.as_slice(), [(_, 256)])));
    }
}
