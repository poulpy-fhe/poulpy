//! Public bindings and prover feeds for a chain of typed standard and invariant circuits.

use std::{collections::HashMap, sync::Arc};

use crate::{
    VHEError,
    capture::{BlockTrace, ChainReplayPlan, ColumnMap, checked_route},
    error::Result,
    layouts::{ByRing, CircuitValueLayout, MixedChain, RingCircuit, validation::column_fits},
};
use poulpy_hal::layouts::{
    Backend, ConjugateInvariant, Module, Standard, VecZnx, VecZnxBackendRef, vec_znx_alloc_zeroed, vec_znx_backend_mut,
    vec_znx_backend_ref,
};
use poulpy_hal::oep::HalVecZnxImpl;

use super::trace::TraceFeeds;

/// A column in backend storage, with its ring.
pub type RingColumn<BE> = ByRing<OwnedColumn<BE, Standard>, OwnedColumn<BE, ConjugateInvariant>>;
type OwnedColumn<BE, Rg> = VecZnx<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord, Rg>;

/// A feed from backend storage, with its column number.
pub type RingFeed<'a, BE> =
    ByRing<(VecZnxBackendRef<'a, BE, Standard>, usize), (VecZnxBackendRef<'a, BE, ConjugateInvariant>, usize)>;

/// The public input and output columns of each block and one copy of each public shared operand.
pub struct ChainBindings<'a, BE: Backend> {
    chain: &'a MixedChain,
    columns: Vec<RingColumn<BE>>,
    slots: Vec<Vec<Option<usize>>>,
    /// Reused by the encoder, one cursor per block and one marker per distinct column.
    pub(crate) positions: Vec<usize>,
    declared: Vec<bool>,
}

impl MixedChain {
    /// Resolve every verifier-held endpoint to its storage slot, including aliases across blocks.
    pub(crate) fn binding_slots(&self, mut allocate: impl FnMut(&RingCircuit, CircuitValueLayout)) -> Vec<Vec<Option<usize>>> {
        let mut next = 0;
        let mut slots: Vec<Vec<Option<usize>>> = Vec::with_capacity(self.blocks().len());
        for i in 0..self.blocks().len() {
            let c = self.circuit(i);
            let mut reused = self.reused_columns(i).peekable();
            let local = self
                .public_layouts(i)
                .enumerate()
                .map(|(v, layout)| {
                    if let Some((_, (source, from))) = reused.next_if(|&(value, _)| value == v) {
                        return slots[source][from];
                    }
                    let layout = layout?;
                    allocate(c, layout);
                    let pos = next;
                    next += 1;
                    Some(pos)
                })
                .collect();
            slots.push(local);
        }
        slots
    }
}

impl<'a, BE: Backend> ChainBindings<'a, BE> {
    /// Allocates every verifier-held column at its agreed layout. It takes no module, as
    /// [`Instance::alloc`](crate::layouts::Instance::alloc) does not: [`Self::write`] checks the module's degree.
    pub fn alloc(chain: &'a MixedChain) -> Self {
        let mut columns = Vec::new();
        let slots = chain.binding_slots(|c, layout| {
            let CircuitValueLayout { n, size, .. } = layout;
            columns.push(match c {
                ByRing::Standard(_) => ByRing::Standard(vec_znx_alloc_zeroed::<BE, Standard>(n, 1, size)),
                ByRing::Invariant(_) => ByRing::Invariant(vec_znx_alloc_zeroed::<BE, ConjugateInvariant>(n, 1, size)),
            });
        });
        Self {
            chain,
            positions: vec![0; slots.len()],
            declared: vec![false; columns.len()],
            columns,
            slots,
        }
    }

    /// The statement that fixes the shared and external endpoints of these bindings.
    pub fn chain(&self) -> &MixedChain {
        self.chain
    }

    pub(crate) fn check_declarations(&mut self, module: &Module<BE>, plan: &ChainReplayPlan) -> bool {
        plan.valid_declarations(self.chain, &self.slots, &mut self.declared, module.n())
    }

    /// The external or shared column at this endpoint, if held by the verifier.
    pub fn get(&self, block: usize, value: usize) -> Option<&RingColumn<BE>> {
        self.columns.get((*self.slots.get(block)?.get(value)?)?)
    }

    /// Copies a column into a verifier-held binding after checking its ring, layout, index and backing storage.
    ///
    /// # Errors
    ///
    /// During verifier setup, [`VHEError::Circuit`] signals that an endpoint or source is
    /// incompatible with the statement. A missing binding, unsupported degree, wrong ring,
    /// radix, layout or column, or insufficient storage leaves the binding unchanged.
    /// Backend alignment and addressability failures also leave it unchanged.
    pub fn write(
        &mut self,
        module: &Module<BE>,
        block: usize,
        value: usize,
        base2k: usize,
        source: RingFeed<'_, BE>,
    ) -> Result<()>
    where
        BE: HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>,
    {
        let Some(slot) = self.slots.get(block).and_then(|values| values.get(value)).copied().flatten() else {
            return Err(VHEError::Circuit);
        };
        let layout = self.chain.circuit(block).values()[value].layout;
        if layout.n > module.n() || base2k != layout.base2k {
            return Err(VHEError::Circuit);
        }
        macro_rules! copy {
            ($ring:ty, $dst:expr, $src:expr, $col:expr) => {{
                let (dst, src, col) = ($dst, $src, $col);
                if (src.n(), src.size()) != (layout.n, layout.size)
                    || !column_fits::<BE, BE::ZnxWord>(src.data(), src.shape(), col)
                    || (dst.n(), dst.size(), dst.cols()) != (layout.n, layout.size, 1)
                {
                    return Err(VHEError::Circuit);
                }
                BE::try_check_znx_column::<BE::ZnxWord>(src.data(), src.shape(), col).map_err(|_| VHEError::Circuit)?;
                <BE as HalVecZnxImpl<$ring>>::vec_znx_copy(module, &mut vec_znx_backend_mut::<BE, $ring>(dst), 0, &src, col);
            }};
        }
        match (&mut self.columns[slot], source) {
            (ByRing::Standard(dst), ByRing::Standard((src, col))) => copy!(Standard, dst, src, col),
            (ByRing::Invariant(dst), ByRing::Invariant((src, col))) => copy!(ConjugateInvariant, dst, src, col),
            _ => return Err(VHEError::Circuit),
        }
        Ok(())
    }

    /// Borrow the verifier-held column until these bindings are mutated or dropped.
    /// Returns `None` for unknown endpoints and values supplied by the prover or a wire.
    pub fn feed(&self, block: usize, value: usize) -> Option<RingFeed<'_, BE>> {
        Some(match self.get(block, value)? {
            ByRing::Standard(v) => ByRing::Standard((vec_znx_backend_ref::<BE, Standard>(v), 0)),
            ByRing::Invariant(v) => ByRing::Invariant((vec_znx_backend_ref::<BE, ConjugateInvariant>(v), 0)),
        })
    }
}

type FeedSources = HashMap<(usize, usize), (usize, usize)>;
type SharedFeeds<BE> = ByRing<Arc<TraceFeeds<BE, Standard>>, Arc<TraceFeeds<BE, ConjugateInvariant>>>;
type BorrowedFeeds<'a, BE> = ByRing<&'a TraceFeeds<BE, Standard>, &'a TraceFeeds<BE, ConjugateInvariant>>;

fn resolve_feed<'a, BE: Backend>(
    sources: &FeedSources,
    feeds: impl FnOnce(usize) -> BorrowedFeeds<'a, BE>,
    block: usize,
    value: usize,
    read: &dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
) -> Option<RingFeed<'a, BE>> {
    let (block, from) = sources.get(&(block, value)).copied().unwrap_or((block, value));
    let (value, saved) = match feeds(block) {
        ByRing::Standard(feeds) => {
            let value = feeds.source(from);
            (value, feeds.saved(value).map(|a| ByRing::Standard((a, 0))))
        }
        ByRing::Invariant(feeds) => {
            let value = feeds.source(from);
            (value, feeds.saved(value).map(|a| ByRing::Invariant((a, 0))))
        }
    };
    saved.or_else(|| read(block, value))
}

/// The saved feeds of a mixed chain, kept while its block traces are consumed.
/// Treat checkpoints as secret and drop them when their feeds are no longer needed.
/// They hold no rounding witnesses, seeds or capture workspaces, and the last owner erases each saved column on drop.
pub struct ChainCheckpoints<BE: Backend> {
    feeds: Vec<SharedFeeds<BE>>,
    sources: FeedSources,
}

impl<BE: Backend> ChainCheckpoints<BE> {
    /// Borrows a feed with the same resolution as [`MixedChain::resolve_feeds`].
    ///
    /// ```text
    /// op         feed(block, value, read)
    /// definition follows a shared operand or identity wire to its source, then an exact replay copy to its saved column or to read at that source
    /// domain     block names a block of the chain, value names a value of that block, and read supplies the caller's operands by block and value
    /// ensures    returns a retained feed at column zero or the result of read when the feed is absent
    /// test       test_replay_refill
    /// ```
    pub fn feed<'a>(
        &'a self,
        block: usize,
        value: usize,
        read: &dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
    ) -> Option<RingFeed<'a, BE>> {
        let feeds = |source: usize| match self.feeds.get(source).expect("a circuit chain has no such block") {
            ByRing::Standard(feeds) => ByRing::Standard(feeds.as_ref()),
            ByRing::Invariant(feeds) => ByRing::Invariant(feeds.as_ref()),
        };
        resolve_feed(&self.sources, feeds, block, value, read)
    }
}

impl MixedChain {
    /// Check routed positions even when two blocks use the same circuit.
    fn assert_traces<BE: Backend>(&self, traces: &[BlockTrace<BE>]) {
        assert!(traces.len() == self.blocks().len(), "wrong checkpoint block count");
        if let Some(route) = checked_route(traces) {
            assert!(&route.blocks == self.block_schedule(), "replay belongs to another chain");
        }
        for (block, trace) in traces.iter().enumerate() {
            match (self.circuit(block), trace) {
                (ByRing::Standard(circuit), ByRing::Standard(trace)) => {
                    trace.assert_circuit(circuit);
                    trace.assert_finished();
                }
                (ByRing::Invariant(circuit), ByRing::Invariant(trace)) => {
                    trace.assert_circuit(circuit);
                    trace.assert_finished();
                }
                _ => panic!("wrong checkpoint ring"),
            }
        }
    }

    /// Resolve shared operands and identity wires from retained checkpoints.
    /// A mapped destination has its own saved value. The returned function takes a block
    /// and value index in this chain and resolves a saved column or calls `read` at its source.
    /// Resolution assumes that one run filled every routed trace: a block refilled alone by
    /// [`replay_run`](crate::capture::replay_run) passes the checks below with the columns of its own run.
    ///
    /// # Panics
    ///
    /// If a run started and did not finish, the block count, ring, circuit or recorded block position differs from this chain,
    /// or routed traces do not form a complete set from one allocation with the same block descriptions.
    pub fn resolve_feeds<'a, BE: Backend>(
        &self,
        traces: &'a [BlockTrace<BE>],
        read: &'a dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
    ) -> impl Fn(usize, usize) -> Option<RingFeed<'a, BE>> + use<'a, BE> {
        self.assert_traces(traces);
        let sources = self.feed_sources();
        let feeds = |source: usize| match traces.get(source).expect("a circuit chain has no such block") {
            ByRing::Standard(trace) => ByRing::Standard(trace.feeds.as_ref()),
            ByRing::Invariant(trace) => ByRing::Invariant(trace.feeds.as_ref()),
        };
        move |block, value| resolve_feed(&sources, feeds, block, value, read)
    }

    /// Retains the saved feeds while a prover takes and drops each block trace in turn.
    ///
    /// ```text
    /// op         checkpoints(traces)
    /// definition shares ownership of the saved feeds of each block trace
    /// domain     traces: one trace of this run per block, in block order, filled by one run, which is not checked
    /// ensures    feeds remain readable after dropping the traces, and capture into a retained trace requires dropping its checkpoints first
    /// test       test_replay_refill
    /// ```
    ///
    /// # Panics
    ///
    /// If a run started and did not finish, the block count, ring, circuit or recorded block position differs from this chain,
    /// or routed traces do not form a complete set from one allocation with the same block descriptions.
    pub fn checkpoints<BE: Backend>(&self, traces: &[BlockTrace<BE>]) -> ChainCheckpoints<BE> {
        self.assert_traces(traces);
        let feeds = traces
            .iter()
            .map(|trace| match trace {
                ByRing::Standard(trace) => ByRing::Standard(Arc::clone(&trace.feeds)),
                ByRing::Invariant(trace) => ByRing::Invariant(Arc::clone(&trace.feeds)),
            })
            .collect();
        ChainCheckpoints {
            feeds,
            sources: self.feed_sources(),
        }
    }

    fn feed_sources(&self) -> FeedSources {
        let mut reused = HashMap::new();
        for (i, b) in self.blocks().iter().enumerate() {
            for (value, source) in self.reused_columns(i) {
                reused.insert((i, value), source);
            }
            for (w, map) in b.incoming() {
                if map == ColumnMap::Identity {
                    reused.insert((i, w.to), (w.block, w.from));
                }
            }
        }
        reused
    }
}
