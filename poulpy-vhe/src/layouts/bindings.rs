//! What a verifier holds of a chain, and what a prover reads of its replay.

use std::sync::Arc;

use crate::{
    VHEError,
    capture::{BlockTrace, ChainReplayPlan, DeclarationMarkers, checked_route},
    error::Result,
    layouts::{ByRing, CircuitChain, CircuitChainBlock, CircuitValueLayout, RingCircuit, validation::column_fits},
};
use poulpy_hal::layouts::{
    Backend, ConjugateInvariant, Data, Module, Ring, Standard, VecZnx, VecZnxBackendRef, ZnxWord, vec_znx_alloc_zeroed,
    vec_znx_backend_mut, vec_znx_backend_ref,
};
use poulpy_hal::oep::HalVecZnxImpl;

use super::{chain::FeedSources, trace::TraceFeeds};

/// Columns of one layout in backend storage, with their ring.
pub type RingColumn<BE> = ByRing<OwnedColumn<BE, Standard>, OwnedColumn<BE, ConjugateInvariant>>;
type OwnedColumn<BE, Rg> = VecZnx<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord, Rg>;

/// A feed from backend storage, with its column number.
pub type RingFeed<'a, BE> =
    ByRing<(VecZnxBackendRef<'a, BE, Standard>, usize), (VecZnxBackendRef<'a, BE, ConjugateInvariant>, usize)>;

/// The vector `a` under the name `To` of its ring, `None` when that is another ring.
fn retag<D: Data, W: ZnxWord, From: Ring, To: Ring>(a: VecZnx<D, W, From>) -> Option<VecZnx<D, W, To>> {
    let shape = a.shape();
    (From::WIRE_TAG == To::WIRE_TAG).then(|| VecZnx::from_shape(a.into_data(), shape))
}

impl<D: Data, W: ZnxWord> ByRing<(VecZnx<D, W, Standard>, usize), (VecZnx<D, W, ConjugateInvariant>, usize)> {
    /// The feed, `None` when `Rg` is not its ring.
    pub fn typed<Rg: Ring>(self) -> Option<(VecZnx<D, W, Rg>, usize)> {
        match self {
            ByRing::Standard((a, col)) => Some((retag(a)?, col)),
            ByRing::Invariant((a, col)) => Some((retag(a)?, col)),
        }
    }
}

impl<D: Data, W: ZnxWord> ByRing<VecZnx<D, W, Standard>, VecZnx<D, W, ConjugateInvariant>> {
    /// Column `col`, as a session and its replay read it.
    pub fn feed<BE: Backend<OwnedBuf = D, ZnxWord = W>>(&self, col: usize) -> RingFeed<'_, BE> {
        match self {
            ByRing::Standard(a) => ByRing::Standard((vec_znx_backend_ref::<BE, Standard>(a), col)),
            ByRing::Invariant(a) => ByRing::Invariant((vec_znx_backend_ref::<BE, ConjugateInvariant>(a), col)),
        }
    }
}

/// The public values of a chain on the backend `BE`, as a verifier gives them to
/// [`vhe_verify`](crate::api::VHEVerify::vhe_verify): one single-column `VecZnx` per value held.
///
/// Per block they hold its public inputs, plaintexts and exposed outputs, a source forwarded to later blocks included
/// ([`CircuitChainBlock::is_external`](crate::layouts::CircuitChainBlock::is_external)). They hold each evaluation key
/// and constant of the chain that is not anchored once, and any block that reads it names that copy. The destination of
/// a wire, an intermediate output, a value the prover hides and an anchored column are absent.
///
/// The chain fixes every ring and layout. [`write`](Self::write) checks each column against them, and no caller reaches
/// the storage. A prover holds no such container: it feeds a [`ProverSession`](crate::layouts::ProverSession) the
/// columns it computed, where they are.
pub struct ChainBindings<'a, BE: Backend> {
    chain: &'a CircuitChain,
    columns: Vec<RingColumn<BE>>,
    slots: Vec<Vec<Option<usize>>>,
    /// Reused by the encoder, one cursor per block and one marker per distinct column.
    pub(crate) positions: Vec<usize>,
    declared: DeclarationMarkers,
}

impl CircuitChain {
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
    /// Zeroed columns for every value of `chain` a verifier holds. It takes no module, as hal's `vec_znx_alloc_zeroed`
    /// does not: [`Self::write`] and the verification check that theirs serves the degrees.
    pub fn alloc(chain: &'a CircuitChain) -> Self {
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
            declared: DeclarationMarkers::new(chain, columns.len()),
            columns,
            slots,
        }
    }

    /// The chain whose public values these are: the statement a verification checks.
    pub fn chain(&self) -> &'a CircuitChain {
        self.chain
    }

    /// The degrees of the columns held.
    pub(super) fn degrees(&self) -> impl Iterator<Item = usize> + '_ {
        self.columns.iter().map(|column| match column {
            ByRing::Standard(a) => a.n(),
            ByRing::Invariant(a) => a.n(),
        })
    }

    pub(crate) fn check_declarations(&mut self, module: &Module<BE>, plan: &ChainReplayPlan) -> bool {
        plan.valid_declarations(self.chain, &self.slots, &mut self.declared, module.n())
    }

    /// The column value `value` of block `block` reads, `None` for an unknown value and for one the verifier does not
    /// hold.
    pub fn get(&self, block: usize, value: usize) -> Option<&RingColumn<BE>> {
        self.columns.get((*self.slots.get(block)?.get(value)?)?)
    }

    /// Copies column `a_col` of `a`, of radix width `base2k`, into value `value` of block `block`, after checking its ring,
    /// layout, index and storage. A shared operand is written through any block that reads it.
    ///
    /// # Errors
    ///
    /// During verifier setup, [`VHEError::Circuit`] signals that an endpoint or source is
    /// incompatible with the statement. A missing binding, unsupported degree, wrong ring,
    /// radix, layout or column, or insufficient storage leaves the binding unchanged.
    /// Backend alignment and addressability failures also leave it unchanged.
    pub fn write<Rg: Ring>(
        &mut self,
        module: &Module<BE>,
        block: usize,
        value: usize,
        base2k: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
    ) -> Result<()>
    where
        BE: HalVecZnxImpl<Rg>,
    {
        let Some(slot) = self.slots.get(block).and_then(|values| values.get(value)).copied().flatten() else {
            return Err(VHEError::Circuit);
        };
        let layout = self.chain.circuit(block).values()[value].layout;
        if layout.n > module.n()
            || base2k != layout.base2k
            || (a.n(), a.size()) != (layout.n, layout.size)
            || !column_fits::<BE, BE::ZnxWord>(a.data(), a.shape(), a_col)
        {
            return Err(VHEError::Circuit);
        }
        let res = match &mut self.columns[slot] {
            ByRing::Standard(res) => retag::<_, _, _, Rg>(vec_znx_backend_mut::<BE, Standard>(res)),
            ByRing::Invariant(res) => retag::<_, _, _, Rg>(vec_znx_backend_mut::<BE, ConjugateInvariant>(res)),
        };
        let mut res = res.ok_or(VHEError::Circuit)?;
        BE::try_check_znx_column::<BE::ZnxWord>(a.data(), a.shape(), a_col).map_err(|_| VHEError::Circuit)?;
        BE::vec_znx_copy(module, &mut res, 0, a, a_col);
        Ok(())
    }

    /// Borrow the verifier-held column until these bindings are mutated or dropped.
    /// Returns `None` for unknown endpoints and values supplied by the prover or a wire.
    pub fn feed(&self, block: usize, value: usize) -> Option<RingFeed<'_, BE>> {
        Some(self.get(block, value)?.feed::<BE>(0))
    }
}

type SharedFeeds<BE> = ByRing<Arc<TraceFeeds<BE, Standard>>, Arc<TraceFeeds<BE, ConjugateInvariant>>>;
type BorrowedFeeds<'a, BE> = ByRing<&'a TraceFeeds<BE, Standard>, &'a TraceFeeds<BE, ConjugateInvariant>>;

fn resolve_feed<'a, BE: Backend>(
    sources: &FeedSources,
    feeds: impl FnOnce(usize) -> BorrowedFeeds<'a, BE>,
    block: usize,
    value: usize,
    read: &dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
) -> Option<RingFeed<'a, BE>> {
    let (block, from) = sources.resolve(block, value);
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

/// The saved feeds of a chain, kept while its block traces are consumed.
/// Treat checkpoints as secret and drop them when their feeds are no longer needed.
/// They hold no rounding witnesses, seeds or capture workspaces, and the last owner erases each saved column on drop.
pub struct ChainCheckpoints<BE: Backend> {
    blocks: Arc<[CircuitChainBlock]>,
    feeds: Vec<SharedFeeds<BE>>,
    sources: FeedSources,
}

type Reader<'a, BE> = dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>> + 'a;

fn trace_feed<'a, BE: Backend>(
    traces: &'a [BlockTrace<BE>],
    sources: &FeedSources,
    block: usize,
    value: usize,
    read: &Reader<'a, BE>,
) -> Option<RingFeed<'a, BE>> {
    let feeds = |source: usize| match traces.get(source).expect("a circuit chain has no such block") {
        ByRing::Standard(trace) => ByRing::Standard(trace.feeds.as_ref()),
        ByRing::Invariant(trace) => ByRing::Invariant(trace.feeds.as_ref()),
    };
    resolve_feed(sources, feeds, block, value, read)
}

enum Traces<'a, BE: Backend> {
    Borrowed(&'a [BlockTrace<BE>]),
    Owned(Vec<BlockTrace<BE>>, &'a ChainCheckpoints<BE>),
}

/// One completed run for [whole-chain proving](crate::VHEProveChain).
///
/// The chain determines the order and ring of the traces. The operand reader supplies the values the run
/// did not retain, including committed columns needed by derivation. It must give the same answer on every
/// read of an operand. As with [replay](crate::VHESessionReplay), the caller must supply data from one run.
/// Treat this view and the checkpoints it borrows as secret.
pub struct CapturedChain<'a, BE: Backend> {
    chain: &'a CircuitChain,
    traces: Traces<'a, BE>,
    read: &'a Reader<'a, BE>,
}

impl<'a, BE: Backend> CapturedChain<'a, BE> {
    /// Borrow the traces so the caller can refill them after proving.
    ///
    /// # Panics
    ///
    /// As [`CircuitChain::resolve_feeds`] if the traces do not belong to this chain or a run was interrupted.
    pub fn new(chain: &'a CircuitChain, traces: &'a [BlockTrace<BE>], read: &'a Reader<'a, BE>) -> Self {
        chain.assert_traces(traces);
        Self {
            chain,
            traces: Traces::Borrowed(traces),
            read,
        }
    }

    /// Take the traces so their rounding data can be released one block at a time.
    /// Create `checkpoints` with [`CircuitChain::checkpoints`] on these traces before moving them here.
    ///
    /// # Panics
    ///
    /// As [`Self::new`], or if the checkpoints belong to another schedule or trace allocation.
    pub fn from_owned(
        chain: &'a CircuitChain,
        traces: Vec<BlockTrace<BE>>,
        checkpoints: &'a ChainCheckpoints<BE>,
        read: &'a Reader<'a, BE>,
    ) -> Self {
        chain.assert_traces(&traces);
        assert!(
            checkpoints.blocks == *chain.block_schedule()
                && checkpoints
                    .feeds
                    .iter()
                    .zip(&traces)
                    .all(|(saved, trace)| match (saved, trace) {
                        (ByRing::Standard(a), ByRing::Standard(t)) => Arc::ptr_eq(a, &t.feeds),
                        (ByRing::Invariant(a), ByRing::Invariant(t)) => Arc::ptr_eq(a, &t.feeds),
                        _ => false,
                    }),
            "checkpoints do not belong to these traces"
        );
        Self {
            chain,
            traces: Traces::Owned(traces, checkpoints),
            read,
        }
    }

    /// The public statement of this run.
    pub fn chain(&self) -> &'a CircuitChain {
        self.chain
    }

    /// All traces in block order, before consumption.
    pub fn traces(&self) -> &[BlockTrace<BE>] {
        match &self.traces {
            Traces::Borrowed(traces) => traces,
            Traces::Owned(traces, _) => traces,
        }
    }

    /// Read a value in any block, including before the first block is proven.
    /// Identity wires resolve at their source. A mapped destination is a witness to the map,
    /// which the proof still has to establish. Neither destination is a session feed.
    pub fn feed(&self, block: usize, value: usize) -> Option<RingFeed<'a, BE>> {
        match &self.traces {
            Traces::Borrowed(traces) => trace_feed(traces, &self.chain.feed_sources, block, value, self.read),
            Traces::Owned(_, checkpoints) => checkpoints.feed(block, value, self.read),
        }
    }

    /// Visit blocks in order. The reader keeps the same resolution as [`Self::feed`] throughout.
    /// An owned trace drops after its visit. On failure the remaining owned traces drop too.
    ///
    /// # Errors
    ///
    /// Returns the first error from `visit`.
    pub fn try_for_each_block(
        self,
        mut visit: impl FnMut(usize, &BlockTrace<BE>, &dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>) -> Result<()>,
    ) -> Result<()> {
        match self.traces {
            Traces::Borrowed(traces) => {
                let feed = |block, value| self.feed(block, value);
                for (i, trace) in traces.iter().enumerate() {
                    visit(i, trace, &feed)?;
                }
            }
            Traces::Owned(traces, checkpoints) => {
                let feed = |block, value| checkpoints.feed(block, value, self.read);
                for (i, trace) in traces.into_iter().enumerate() {
                    visit(i, &trace, &feed)?;
                }
            }
        }
        Ok(())
    }
}

impl<BE: Backend> ChainCheckpoints<BE> {
    /// Borrows a feed with the same resolution as [`CircuitChain::resolve_feeds`].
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

impl CircuitChain {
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
    /// [`Trace::run_plan`](crate::layouts::Trace::run_plan) passes the checks below with the columns of its own run.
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
        let sources = self.feed_sources.clone();
        move |block, value| trace_feed(traces, &sources, block, value, read)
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
            blocks: Arc::clone(self.block_schedule()),
            feeds,
            sources: self.feed_sources.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use poulpy_hal::layouts::HostBytesBackend;

    use super::*;
    use crate::layouts::{
        Circuit, CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOperand, CircuitOperandRole, CircuitOutput, CircuitTerm,
        CircuitValue, CircuitValueKind, CircuitWire,
    };

    /// A plaintext, an input of two columns, a secret, an internal value, an output of two columns, a key, a
    /// second key of two columns of kind `key` and a constant, of 1, 2, 1, 1, 2, 5, 3 and 4 limbs, with
    /// `v4 = canon(v0 * v3)`, `v5 = canon(v1 + v4 + v8 * v10)` and `v6 = canon(v2 * v7 + v9)`.
    fn circuit_with(plaintext: CircuitValueKind, key: [CircuitValueKind; 2]) -> Circuit {
        let value = |size: usize, kind: CircuitValueKind| CircuitValue {
            layout: CircuitValueLayout { n: 8, base2k: 12, size },
            kind,
        };
        let node = |factors: &[&[usize]], out: usize| CircuitNode {
            terms: factors
                .iter()
                .map(|values| CircuitTerm {
                    coeff: 1,
                    shift: 0,
                    rotate: 0,
                    factors: values.iter().map(|&value| CircuitFactor::new(value)).collect(),
                })
                .collect(),
            k: 12,
            out: CircuitOutput::Value(out),
        };
        let operand = |role: CircuitOperandRole, start: usize, cols: usize| CircuitOperand { role, start, cols };
        Circuit::new(
            vec![
                value(1, plaintext),
                value(2, CircuitValueKind::Public),
                value(2, CircuitValueKind::Public),
                value(1, CircuitValueKind::Anchored { anchor: 0, col: 0 }),
                value(1, CircuitValueKind::Internal),
                value(2, CircuitValueKind::Public),
                value(2, CircuitValueKind::Public),
                value(5, CircuitValueKind::Public),
                value(3, key[0]),
                value(3, key[1]),
                value(4, CircuitValueKind::Public),
            ],
            vec![
                operand(CircuitOperandRole::Plaintext, 0, 1),
                operand(CircuitOperandRole::Input, 1, 2),
                operand(CircuitOperandRole::Secret, 3, 1),
                operand(CircuitOperandRole::Output, 5, 2),
                operand(CircuitOperandRole::Key, 7, 1),
                operand(CircuitOperandRole::Key, 8, 2),
                operand(CircuitOperandRole::Constant, 10, 1),
            ],
            vec![
                node(&[&[0, 3]], 4),
                node(&[&[1], &[4], &[8, 10]], 5),
                node(&[&[2, 7], &[9]], 6),
            ],
        )
    }

    fn circuit(plaintext: CircuitValueKind) -> Circuit {
        circuit_with(plaintext, [CircuitValueKind::Public; 2])
    }

    /// Two blocks of [`circuit`], the two columns of the output of the first the input of the second.
    fn chain(plaintext: CircuitValueKind) -> CircuitChain {
        let wires = [(5, 1), (6, 2)].map(|(from, to)| CircuitWire { block: 0, from, to }).to_vec();
        let circuit: Circuit = circuit(plaintext);
        let blocks: Vec<CircuitChainBlock> = [Vec::new(), wires]
            .map(|wires| CircuitChainBlock::in_order(0, &circuit, wires))
            .to_vec();
        CircuitChain::new(vec![circuit], blocks)
    }

    /// The values of block `block` the verifier holds.
    fn held(chain: &CircuitChain, block: usize) -> Vec<usize> {
        let bindings = ChainBindings::<HostBytesBackend>::alloc(chain);
        let values = 0..chain.circuit(block).values().len();
        values.filter(|&value| bindings.get(block, value).is_some()).collect()
    }

    #[test]
    fn test_chain_bindings_alloc_public_values() {
        // The first block: its input, its keys and its constant. A wire takes its output to the second, whose output
        // the verifier holds. The private plaintext is the prover's.
        let hidden = chain(CircuitValueKind::Private { k: 12, bound: None });
        assert_eq!(held(&hidden, 0), [1, 2, 7, 8, 9, 10]);
        assert_eq!(held(&hidden, 1), [5, 6, 7, 8, 9, 10]);
        // A plaintext the prover does not hide is the verifier's.
        assert_eq!(held(&chain(CircuitValueKind::Public), 1), [0, 5, 6, 7, 8, 9, 10]);
        // Unknown endpoints are absent.
        let bindings = ChainBindings::<HostBytesBackend>::alloc(&hidden);
        assert!(bindings.get(0, 11).is_none() && bindings.get(2, 0).is_none() && bindings.feed(0, 0).is_none());
        // A column holds the limbs of its layout, and both blocks read one copy of a key.
        let column = |block, value| bindings.feed(block, value).unwrap().typed::<Standard>().unwrap().0;
        assert_eq!([1, 7, 8, 10].map(|value| column(0, value).size()), [2, 5, 3, 4]);
        assert_eq!(column(0, 7).data().as_ptr(), column(1, 7).data().as_ptr());
        assert_ne!(column(0, 8).data().as_ptr(), column(0, 9).data().as_ptr());
    }

    #[test]
    fn test_chain_bindings_alloc_forwarded_inputs() {
        let c = circuit(CircuitValueKind::Public);
        let wire = |from, to| CircuitWire { block: 0, from, to };
        let build = |first| {
            let second = CircuitChainBlock::in_order(0, &c, vec![wire(1, 1), wire(6, 2)]);
            CircuitChain::new(vec![c.clone()], vec![first, second])
        };
        let first = CircuitChainBlock::in_order(0, &c, vec![]);
        let chain = build(first.clone());
        assert_eq!(chain.encoding(), build(first.external_inputs(vec![1])).encoding());
        assert_eq!(held(&chain, 0), [0, 1, 2, 5, 7, 8, 9, 10]);
        assert_eq!(held(&chain, 1), [0, 5, 6, 7, 8, 9, 10]);
    }

    #[test]
    fn test_chain_bindings_alloc_anchored_key() {
        let anchored = [0, 1].map(|col| CircuitValueKind::Anchored { anchor: 1, col });
        let circuit = circuit_with(CircuitValueKind::Public, anchored);
        let block = CircuitChainBlock::in_order(0, &circuit, Vec::new());
        let chain = CircuitChain::new(vec![circuit], vec![block]);
        // The second key is the first anchor of the chain, before its secret. The verifier holds neither.
        assert_eq!(chain.anchors().len(), 2);
        assert_eq!(chain.anchors()[0], chain.keys()[1]);
        assert_eq!(chain.block_anchors(0), [1, 0]);
        assert_eq!(chain.first_use(CircuitOperandRole::Key, 1), Some((0, 8)));
        assert_eq!(chain.first_use(CircuitOperandRole::Secret, 0), Some((0, 3)));
        assert_eq!(held(&chain, 0), [0, 1, 2, 5, 6, 7, 10]);
    }
}
