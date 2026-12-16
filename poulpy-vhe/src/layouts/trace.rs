use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc},
    capture::{ColumnEvent, RoundingShape},
    layouts::{
        Backend, DataViewMut, Module, Ring, RoundingCarry, RoundingWitness, ScratchOwned, Standard, VecZnx, VecZnxBackendMut,
        VecZnxBackendRef, VecZnxBig, VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxBigOwned, VecZnxBigToBackendMut,
        VecZnxBigToBackendRef, vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    oep::HalVecZnxBigImpl,
    source::PrivateSeed,
};
use std::{collections::BTreeMap, sync::Arc};

use crate::{
    capture::ReplayPlan,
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
/// A trace keeps, of each node of the circuit that has a product, what a [`Rounding`] names, chosen when it is
/// allocated:
///
/// - **Sums** ([`Rounding::Sum`]). Each rounded product has a wide column in a shared buffer.
///   With a replay plan the column has the exact degree, limb extent and signed offset of its numeric kernel.
///   The raw sum determines the output and carry at that offset.
/// - **Carries** ([`Rounding::Carry`]). Per node that has a product, its quotient and, when its rounding drops
///   bits, its remainder, at the layouts [`CircuitChain::quotient`] and [`Circuit::remainder`] give, all in one buffer,
///   and its output when that is an internal value. A few limbs per node where a sum is a wide word on every limb the product
///   reaches. It feeds a proof system that asks for carries, or for nothing.
/// - **Values** ([`Rounding::Values`]). Per node that has a product and writes an internal value, that value. It
///   feeds a proof system that asks for nothing of a rounding.
///
/// and one seed per sampled value of the circuit, in the order of the values ([`Circuit::sampled`]).
///
/// A trace retains the circuit and the checked schedule used to allocate its storage.
/// Replay checks that schedule before writing.
/// The trace of a circuit with a secret input is a secret, all of it, and has neither `Debug` nor serialization.
/// Dropping the trace erases its data, except saved columns still held by [`super::ChainCheckpoints`], which are erased by their last owner.
pub struct Trace<BE: Backend, Rg: Ring = Standard> {
    kept: Rounding,
    pub(crate) circuit: Circuit<Rg>,
    pub(crate) product_nodes: Vec<usize>,
    pub(crate) sample_values: Vec<usize>,
    pub(crate) derivation: crate::derived::DerivationPlan,
    pub(crate) widths: Arc<[usize]>,
    pub(crate) replay: Option<ReplayPlan>,
    /// Largest tracked operation, including events that retain no column.
    capture_degree: usize,
    pub(crate) constants: poulpy_hal::capture::PublicConstants,
    pub(crate) route: Option<(usize, Arc<crate::capture::ReplayRoute>)>,
    pub(crate) progress: crate::capture::Progress,
    sums: Option<Sums<BE>>,
    /// Per node with a product, its quotient and its remainder: `None` unless the trace keeps carries.
    carries: Option<Carries<BE>>,
    /// Per node with a product, its output when the trace keeps it: empty when the trace keeps sums.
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

/// What a run sets aside to fill a trace where a kernel cannot write into it, kept from one run to the next: a
/// trace filled again allocates nothing.
struct Workspace<BE: Backend, Rg: Ring> {
    /// Staging storage for columns generated on the host.
    host: Vec<u8>,
    /// The sum of a normalization whose limbs are not those of the sums of the trace, or whose carry is derived.
    sum: Vec<VecZnxBigOwned<BE, Rg>>,
    /// The output of the normalization a carry is derived with, which is not kept, and its scratch, of that many
    /// bytes.
    derive: Vec<(Column<BE, Rg>, ScratchOwned<BE>, usize)>,
}

/// The carries of a trace, all in one buffer, so that a kernel that writes the quotient and the remainder of a
/// rounding binds one buffer for both: on a device each buffer a launch binds has a cost of its own.
struct Carries<BE: Backend> {
    buffer: ScratchOwned<BE>,
    /// Per node with a product, where its carry is.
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
        let place: &CarryPlace = &self.places[product];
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
        assert!(product < self.places.len(), "the trace has no such node with a product");
        let bytes = |n: usize, size: usize| BE::vec_znx_bytes_of(n, 1, size);
        let place = &self.places[product];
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
                        .expect("a node with a product has a quotient");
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

    /// A replay must use the generator named by its sampled operands.
    pub(crate) fn assert_prng(&self, module: &Module<BE>) {
        assert!(
            self.circuit.sampling_prng.is_none_or(|prng| prng == module.prng()),
            "a sampled value is not drawn under the PRNG of the module"
        );
    }

    /// Allocates a trace with each product at its logical accumulator layout.
    pub fn alloc(_module: &Module<BE>, circuit: &Circuit<Rg>, kept: Rounding) -> Self {
        Self::allocate(circuit, circuit.widths(), kept, None)
    }

    /// Allocates a block trace using the quotient widths of the complete chain.
    /// Supply the block's replay plan when capturing raw sums and internal columns.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain, or the plan is invalid or omits an internal value that no kernel
    /// derives.
    pub fn alloc_for_block(
        _module: &Module<BE>,
        chain: &CircuitChain<Rg>,
        block: usize,
        kept: Rounding,
        plan: Option<&ReplayPlan>,
    ) -> Self {
        let circuit = chain.circuit(block);
        if let Some(plan) = plan {
            plan.validate(circuit, kept, &[]);
        }
        Self::allocate(circuit, chain.widths(block), kept, plan)
    }

    /// Like [`Self::alloc_for_block`] with a replay plan and manual values as in
    /// [`Self::alloc_for_replay_with_manual`]. Uses the full chain's carry widths.
    ///
    /// # Panics
    ///
    /// If the block index, schedule or manual values are invalid.
    pub fn alloc_for_block_with_manual(
        _module: &Module<BE>,
        chain: &CircuitChain<Rg>,
        block: usize,
        kept: Rounding,
        plan: &ReplayPlan,
        manual: &[usize],
    ) -> Self {
        let circuit = chain.circuit(block);
        plan.validate(circuit, kept, manual);
        Self::allocate(circuit, chain.widths(block), kept, Some(plan))
    }

    pub(crate) fn allocate(circuit: &Circuit<Rg>, widths: &Arc<[usize]>, kept: Rounding, plan: Option<&ReplayPlan>) -> Self {
        let layout = TraceLayout::new::<BE, Rg>(circuit, widths, kept, plan);
        let column = |layout: CircuitValueLayout| -> Column<BE, Rg> { vec_znx_alloc_zeroed::<BE, Rg>(layout.n, 1, layout.size) };
        Self {
            kept,
            circuit: circuit.clone(),
            widths: widths.clone(),
            replay: plan.cloned(),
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
            constants: Default::default(),
            route: None,
            progress: Default::default(),
            sums: layout.sums.map(|sums| Sums {
                buffer: BE::alloc_zeroed_bytes(sums.bytes),
                places: sums.places,
            }),
            carries: layout.carries.map(|carries| Carries {
                buffer: ScratchOwned {
                    data: BE::alloc_zeroed_bytes(carries.bytes),
                    _phantom: std::marker::PhantomData,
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
            derivation: crate::derived::DerivationPlan::new::<BE, Rg>(
                circuit,
                &layout.product_nodes,
                &layout.sample_values,
                &layout.saved,
                kept,
            ),
            feeds: Arc::new(TraceFeeds {
                saved: layout.saved.into_iter().map(|layout| layout.map(column)).collect(),
                copies: plan.into_iter().flat_map(|plan| plan.copies.iter().copied()).collect(),
            }),
            seeds: (0..layout.sample_values.len())
                .map(|_| PrivateSeed::from([0u8; 32]))
                .collect(),
            product_nodes: layout.product_nodes,
            sample_values: layout.sample_values,
            work: Workspace {
                host: Vec::new(),
                sum: Vec::new(),
                derive: Vec::new(),
            },
        }
    }

    /// Allocates the rounding witnesses and internal columns named by a replay plan.
    ///
    /// # Panics
    ///
    /// If the plan is invalid or omits an internal value that no kernel derives.
    pub fn alloc_for_replay(module: &Module<BE>, circuit: &Circuit<Rg>, kept: Rounding, plan: &ReplayPlan) -> Self {
        Self::alloc_for_replay_with_manual(module, circuit, kept, plan, &[])
    }

    /// Allocates a replay trace when the caller provides some intermediates directly.
    ///
    /// List each internal value without a retention event or a derivation kernel once in `manual`.
    /// Feed those values before calling [`vhe_session_derive`](crate::VHESessionDerive::vhe_session_derive).
    /// Supply them through its `read` callback too if a later kernel reads them.
    /// Replay still checks every product, including raw sums at signed offsets.
    ///
    /// # Panics
    ///
    /// If the plan is invalid, an omission is undeclared or a manual index is extra or repeated.
    pub fn alloc_for_replay_with_manual(
        _module: &Module<BE>,
        circuit: &Circuit<Rg>,
        kept: Rounding,
        plan: &ReplayPlan,
        manual: &[usize],
    ) -> Self {
        plan.validate(circuit, kept, manual);
        Self::allocate(circuit, circuit.widths(), kept, Some(plan))
    }

    /// The prover column from which an exact wire projection can be fed.
    pub(crate) fn feed_source(&self, value: usize) -> usize {
        self.feeds.source(value)
    }

    /// The column retained for a circuit value by the replay plan.
    pub fn saved(&self, value: usize) -> Option<VecZnxBackendRef<'_, BE, Rg>> {
        self.feeds.saved(value)
    }

    /// Check all known capture requirements before resetting any block of a run.
    pub(crate) fn assert_capture_ready(&mut self, module: &Module<BE>) {
        self.assert_prng(module);
        assert!(self.capture_degree <= module.n(), "capture degree outside module");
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
        let bytes = BE::vec_znx_bytes_of(column.n(), 1, 1);
        let host = &mut self.work.host;
        if host.len() < bytes {
            poulpy_hal::wipe_bytes(host);
            host.resize(bytes, 0);
        }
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
        let mut sum = sums.column_mut(product).expect("the trace has no such node with a product");
        BE::vec_znx_big_automorphism(module, 1, &mut sum, 0, &spare.to_backend_ref(), 0);
    }

    /// Sets aside what deriving a carry takes beside the spare sum: an output of degree `n` and `size` limbs, and
    /// `bytes` of scratch. What an earlier run set aside serves when it is as large.
    pub(crate) fn set_aside(&mut self, n: usize, size: usize, bytes: usize)
    where
        ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    {
        let serves = |(output, _, held): &(Column<BE, Rg>, ScratchOwned<BE>, usize)| {
            (output.n(), output.size()) == (n, size) && *held >= bytes
        };
        let work = &mut self.work.derive;
        if let Some(i) = work.iter().position(serves) {
            work.swap(0, i);
        } else {
            work.insert(
                0,
                (vec_znx_alloc_zeroed::<BE, Rg>(n, 1, size), ScratchOwned::alloc(bytes), bytes),
            );
        }
    }

    /// Writes the carry of the `product`-th node with a product from the spare sum, the sum the normalization
    /// `rounding` rounded, with the carrying normalization of the backend on what [`set_aside`](Self::set_aside)
    /// holds.
    pub(crate) fn derive_carry(&mut self, module: &Module<BE>, product: usize, rounding: &RoundingShape)
    where
        BE: HalVecZnxBigImpl<Rg>,
        ScratchOwned<BE>: ScratchOwnedBorrow<BE>,
    {
        let sum = self.work.sum.first().expect("a sum was taken into the spare column");
        let (output, scratch, bytes) = self
            .work
            .derive
            .first_mut()
            .expect("a carry is derived on what was set aside");
        let carries: &mut Carries<BE> = self.carries.as_mut().expect("a trace that keeps carries has them");
        BE::vec_znx_big_normalize(
            module,
            &mut vec_znx_backend_mut::<BE, Rg>(output),
            rounding.res_base2k,
            rounding.res_k,
            rounding.res_offset,
            0,
            &sum.to_backend_ref(),
            rounding.a_base2k,
            0,
            Some(RoundingWitness::Carry(carries.carry_mut::<Rg>(product))),
            &mut scratch.borrow(),
        );
        // The scratch held the sum made canonical, as secret as the trace.
        scratch.borrow().wipe(*bytes);
    }

    /// What the trace keeps of each node with a product.
    pub fn kept(&self) -> Rounding {
        self.kept
    }

    /// The nodes with a product the trace was allocated for.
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
            .expect("the trace has no such node with a product")
            .offset
    }

    /// The quotient of the `product`-th node with a product, and its remainder when its rounding drops bits, each
    /// column 0 of its vector: `None` for a trace that keeps no carries.
    ///
    /// # Panics
    ///
    /// If the trace keeps carries and has no such node.
    #[allow(clippy::type_complexity)]
    pub fn carry(&self, product: usize) -> Option<(VecZnxBackendRef<'_, BE, Rg>, Option<VecZnxBackendRef<'_, BE, Rg>>)> {
        self.carries.as_ref().map(|carries| carries.columns::<Rg>(product))
    }

    /// The limbs of the quotient of the `product`-th node with a product and of its remainder, zero when its
    /// rounding drops no bit: `None` for a trace that keeps no carries.
    ///
    /// # Panics
    ///
    /// If the trace keeps carries and has no such node.
    pub fn carry_limbs(&self, product: usize) -> Option<(usize, usize)> {
        let place: &CarryPlace = &self.carries.as_ref()?.places[product];
        Some((place.quotient.1, place.remainder.map_or(0, |(_, size)| size)))
    }

    /// The carry of the `product`-th node with a product, as the columns the normalization that rounds it writes:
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

    /// The output of the `product`-th node with a product, column 0 of its vector: `None` for a trace that keeps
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
        match &self.outputs[product] {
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
        match &mut self.outputs[product] {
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
        poulpy_hal::wipe_bytes(&mut self.work.host);
        // The seeds erase themselves.
        if let Some(sums) = self.sums.as_mut() {
            BE::wipe_view(&mut BE::view_mut(&mut sums.buffer));
        }
        for sums in &mut self.work.sum {
            BE::wipe_view(sums.to_backend_mut().data_mut());
        }
        for (output, scratch, bytes) in &mut self.work.derive {
            BE::wipe_view(vec_znx_backend_mut::<BE, Rg>(output).data_mut());
            // A normalization that unwound in derive_carry left the sum made canonical here.
            scratch.borrow().wipe(*bytes);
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
    use std::{cell::RefCell, ptr::NonNull};

    use poulpy_hal::{
        AlignedBuf,
        execution::SerialTaskExecutor,
        layouts::{Host, HostBytesBackend},
    };

    use super::*;
    use crate::layouts::{CircuitOperand, CircuitOperandRole, CircuitValue};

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

    #[test]
    fn test_trace_drop_wipes_set_aside_scratch() {
        let layout = CircuitValueLayout {
            n: 8,
            base2k: 8,
            size: 1,
        };
        let circuit: Circuit = Circuit::new(
            vec![CircuitValue {
                layout,
                kind: CircuitValueKind::Public,
            }],
            vec![CircuitOperand {
                role: CircuitOperandRole::Input,
                start: 0,
                cols: 1,
            }],
            vec![],
        );
        let mut trace: Trace<Recording> = Trace::allocate(&circuit, circuit.widths(), Rounding::Carry, None);
        let bytes = 3 * Recording::SCRATCH_ALIGN;
        trace.set_aside(8, 2, bytes);
        let (_, scratch, _) = &trace.work.derive[0];
        let held = (Recording::view(&scratch.data).as_ptr().addr(), bytes);
        WIPED.with_borrow_mut(Vec::clear);
        drop(trace);
        assert!(WIPED.with_borrow(|wiped| wiped.contains(&held)));
    }
}
