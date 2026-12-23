//! The operations of the crate that compose others, as the defaults of [`crate::oep`] run them.

mod plan;

pub(crate) use plan::DerivationPlan;
use plan::View;

use poulpy_hal::{
    api::ScratchArenaTakeVecZnx,
    layouts::{
        Backend, ConjugateInvariant, Module, Ring, RoundingCarry, RoundingWitness, ScratchArena, Standard, VecZnxBackendMut,
        VecZnxBackendRef, VecZnxBigBackendRef, VecZnxToBackendMut, VecZnxToBackendRef, rounding_remainder_size,
        vec_znx_backend_ref_from_ref,
    },
    oep::{HalVecZnxBigImpl, HalVecZnxImpl},
    sampling::Noise,
    source::{PrivateSeed, Source},
};

use crate::{
    capture::BlockTrace,
    layouts::{
        Anchor, ByRing, CapturedChain, Circuit, CircuitChain, CircuitFactor, CircuitLimbs, CircuitNode, CircuitOutput,
        CircuitValueKind, CircuitValueLayout, Opening, Proof, ProofArena, Prover, ProverBackend, ProverCircuitPrepared,
        ProverSession, RingFeed, Rounding, Trace,
    },
    oep::{VHEProveChainImpl, VHESessionFeedImpl, VHESessionImpl, assert_column_storage, vhe_prove_chain_preflight},
};

/// Writes the sampled operand independently of the column it was added to.
pub(crate) fn draw_sample<BE: HalVecZnxImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut VecZnxBackendMut<'_, BE, Rg>,
    base2k: usize,
    k: usize,
    noise: Noise,
    seed: &PrivateSeed,
) {
    BE::vec_znx_zero(module, dst, 0);
    BE::vec_znx_add_noise(module, base2k, k, dst, 0, noise, seed);
}

/// The kernel of [`poulpy_hal::api`] that defines the output of a node.
#[derive(Clone, Copy)]
enum Kernel {
    /// `vec_znx_big_normalize` of the accumulator of the node, the sum of that index among the products.
    Rounded(usize),
    Saved,
    Manual,
    Held(usize),
    /// `vec_znx_gadget_decompose` of what the factor of the node reads.
    Digits,
    /// `vec_znx_normalize` of what the factor of the node reads, scaled by the shift of its term: a factor of a
    /// smaller degree is included first, by `vec_znx_switch_ring`.
    Normalized,
}

/// The kernel that defines the output of node `node` of `circuit`, `None` when it has no output or no kernel
/// defines it.
fn kernel<Rg: Ring>(circuit: &Circuit<Rg>, product: Option<usize>, node: usize) -> Option<Kernel> {
    let CircuitNode { terms, out, .. } = &circuit.nodes()[node];
    match (out, product) {
        (CircuitOutput::Value(_), Some(product)) => Some(Kernel::Rounded(product)),
        (CircuitOutput::Digits(_), None) => Some(Kernel::Digits),
        (CircuitOutput::Value(v), None) => {
            let n: usize = circuit.values()[*v].layout.n;
            let included = |f: &CircuitFactor| n.is_multiple_of(circuit.values()[f.value].layout.n);
            matches!(terms.as_slice(), [t] if t.column().is_some_and(included)).then_some(Kernel::Normalized)
        }
        _ => None,
    }
}

/// Replay can omit a retained value only when derivation has a kernel for it.
pub(crate) fn can_derive<Rg: Ring>(circuit: &Circuit<Rg>, products: &[usize], node: usize) -> bool {
    kernel(circuit, products.binary_search(&node).ok(), node).is_some()
}

/// A kernel that reads a column of a vector: the digits of it, or its normalization.
struct Step {
    digits: bool,
    base2k: usize,
    k: usize,
    shift: i64,
    a_base2k: usize,
    limbs: Option<CircuitLimbs>,
}

impl Step {
    /// Writes column 0 of `res` from column `a_col` of `a`, on the limbs the factor reads, included in the ring
    /// of `res` when it is of a smaller degree.
    fn run<BE, Rg: Ring>(
        &self,
        module: &Module<BE>,
        res: &mut VecZnxBackendMut<'_, BE, Rg>,
        a: VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: HalVecZnxImpl<Rg>,
    {
        let a: VecZnxBackendRef<'_, BE, Rg> = match self.limbs {
            Some(limbs) => a.window_limbs(limbs.start, 1, limbs.size),
            None => a,
        };
        if a.n() < res.n() {
            let (mut included, mut rest) = scratch.borrow().take_vec_znx_scratch::<Rg>(res.n(), 1, a.size());
            if a.shape().is_dense() {
                BE::vec_znx_switch_ring(module, &mut included.to_backend_mut(), 0, &a, a_col);
            } else {
                // Ring switching needs dense storage. Gather the visible limbs once,
                // then reuse their scratch for the normalization.
                let (mut dense, _) = rest.borrow().take_vec_znx_scratch::<Rg>(a.n(), 1, a.size());
                BE::vec_znx_copy(module, &mut dense.to_backend_mut(), 0, &a, a_col);
                BE::vec_znx_switch_ring(module, &mut included.to_backend_mut(), 0, &dense.to_backend_ref(), 0);
            }
            return Self { limbs: None, ..*self }.run(module, res, included.to_backend_ref(), 0, &mut rest);
        }
        if self.digits {
            BE::vec_znx_gadget_decompose(module, res, 0, &a, a_col, self.base2k, self.k, scratch)
        } else {
            BE::vec_znx_normalize(
                module,
                res,
                self.base2k,
                self.k,
                self.shift,
                0,
                &a,
                self.a_base2k,
                a_col,
                scratch,
            )
        }
    }
}

/// The layout of the output a carrying normalization of node `node` writes beside its carry: that of the value
/// the node writes, and for a node that writes none a column at the radix width of its quotient, on the limbs of
/// its precision.
pub(crate) fn rounded_layout<Rg: Ring>(circuit: &Circuit<Rg>, node: usize, quotient: CircuitValueLayout) -> CircuitValueLayout {
    let CircuitNode { k, out, .. } = &circuit.nodes()[node];
    match out.value() {
        Some(out) => circuit.values()[out].layout,
        None => CircuitValueLayout {
            size: k.div_ceil(quotient.base2k).max(1),
            ..quotient
        },
    }
}

/// Scratch of [`vhe_session_derive_derived`] for a proof system fed `rounding`.
/// It takes a column per value that can be derived and is absent from the trace, then the largest workspace of those kernels.
/// A carrying normalization takes scratch for its output, quotient and remainder when deriving a carry from a sum.
#[doc(hidden)]
pub fn vhe_session_derive_tmp_bytes_derived<BE, Rg: Ring>(
    module: &Module<BE>,
    circuit: &Circuit<Rg>,
    trace: &Trace<BE, Rg>,
    rounding: Rounding,
) -> usize
where
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
{
    trace.assert_circuit(circuit);
    let values = circuit.values();
    let column = |layout: CircuitValueLayout| BE::scratch_aligned(BE::vec_znx_bytes_of(layout.n, 1, layout.size));
    let mut columns: usize = trace
        .sample_values
        .iter()
        .copied()
        .filter(|&value| trace.saved(value).is_none())
        .map(|value| column(values[value].layout))
        .try_fold(0usize, usize::checked_add)
        .expect("derivation workspace overflow");
    let carry = |product: usize, node: usize| -> usize {
        let quotient = circuit
            .quotient_with_widths(node, &trace.widths)
            .expect("a product has a quotient");
        let remainder: Option<CircuitValueLayout> = circuit.remainder(node);
        let rounded: CircuitValueLayout = rounded_layout(circuit, node, quotient);
        let raw = remainder.map_or(0, |r| {
            trace.sum(product).map_or(r.size, |sum| {
                rounding_remainder_size(circuit.nodes()[node].k, trace.sum_offset(product), sum.size(), r.base2k)
            })
        });
        [
            column(rounded),
            column(quotient),
            remainder.map_or(0, column),
            BE::vec_znx_big_normalize_carry_tmp_bytes(module, rounded.size, quotient.size, raw),
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .expect("carry workspace overflow")
    };
    let derive_carries = trace.kept() == Rounding::Sum && rounding == Rounding::Carry;
    let mut workspace = 0;
    if derive_carries {
        for (product, &node) in trace.product_nodes.iter().enumerate() {
            workspace = workspace.max(carry(product, node));
        }
    }
    for &(index, out, op) in &trace.derivation.steps {
        let node = &circuit.nodes()[index];
        let output = values[out].layout;
        let bytes = match op {
            Kernel::Saved | Kernel::Held(_) | Kernel::Manual => continue,
            Kernel::Rounded(_) => BE::vec_znx_big_normalize_tmp_bytes(module),
            Kernel::Digits | Kernel::Normalized => {
                let tmp = if matches!(op, Kernel::Digits) {
                    BE::vec_znx_gadget_decompose_tmp_bytes(module)
                } else {
                    BE::vec_znx_normalize_tmp_bytes(module)
                };
                let factor = &node.terms[0].factors[0];
                let read = values[factor.value].layout;
                if read.n < output.n {
                    // Step::run reuses the space for gathering strided limbs after inclusion.
                    let size = factor.limbs.map_or(read.size, |limbs| limbs.size);
                    column(CircuitValueLayout { size, ..output })
                        .checked_add(column(CircuitValueLayout { size, ..read }).max(tmp))
                        .expect("inclusion workspace overflow")
                } else {
                    tmp
                }
            }
        };
        columns = columns.checked_add(column(output)).expect("derivation workspace overflow");
        workspace = workspace.max(bytes);
    }
    columns.checked_add(workspace).expect("derivation workspace overflow")
}

// An anchor can hide a constant or key, and a wire can bring a secret from an earlier block.
// Erase exactly the queried region even if a backend unwinds after a draw or a feed.
struct DerivationScratch<'a, BE: Backend> {
    arena: ScratchArena<'a, BE>,
    bytes: usize,
}

impl<BE: Backend> Drop for DerivationScratch<'_, BE> {
    fn drop(&mut self) {
        self.arena.wipe(self.bytes);
    }
}

/// The circuit of block `block`, which a trace of the ring `Rg` was filled for.
fn block_circuit<Rg: Ring>(chain: &CircuitChain, block: usize) -> &Circuit<Rg> {
    chain.circuit(block).typed().expect("trace belongs to another ring")
}

/// Checks the active block, trace, carry widths, sampler, module degrees and pending kernels.
/// Returns whether any pending feed can be supplied by derivation.
/// Validate scratch and external columns separately before performing any feed.
///
/// # Panics
///
/// In this order, if there is no active block, the trace is of another ring or circuit or of a run that did not finish, the
/// trace does not keep the witnesses the pending products need at the carry layout of the chain, the module does not
/// draw under the PRNG of the sampled values, a pending column exceeds the module degree, or an internal value with
/// no kernel or declared manual is pending.
pub fn assert_derive_operands<P: ProverBackend, BE: Backend, Rg: Ring>(
    module: &Module<BE>,
    session: &ProverSession<'_, P>,
    trace: &Trace<BE, Rg>,
) -> bool {
    let chain = session.chain();
    assert!(session.block() < chain.blocks().len(), "the session has no block in progress");
    let block = session.block();
    let circuit = block_circuit::<Rg>(chain, block);
    trace.assert_circuit(circuit);
    trace.assert_finished();
    let values = circuit.values();
    let plan = &trace.derivation;
    let pending = |value| session.needs_value(block, value);
    let products = &trace.product_nodes;
    let samples = &trace.sample_values;
    if products.is_empty() && samples.is_empty() && plan.steps.is_empty() && plan.private.is_empty() {
        return false;
    }
    let needs_product = products.iter().any(|&node| session.needs_product(block, node));
    let draws = samples.iter().copied().any(pending);
    let steps = plan.steps.iter().any(|&(_, out, _)| pending(out));
    let private = plan.private.iter().copied().any(pending);
    if needs_product {
        assert!(
            P::ROUNDING != Rounding::Carry || &trace.widths == chain.widths(block),
            "trace has the wrong chain carry layout"
        );
        assert!(
            P::ROUNDING != Rounding::Sum || trace.kept() == Rounding::Sum,
            "the trace keeps no sums, which the proof system asks for"
        );
        assert!(
            P::ROUNDING != Rounding::Carry || trace.kept() != Rounding::Values,
            "the trace keeps neither the carries the proof system asks for nor the sums they follow from"
        );
    }
    if draws {
        trace.assert_prng(module);
    }
    // A normalization or decomposition reads only factors whose degrees divide its output degree.
    // Check every pending column before invoking a reader or feeding the first sample.
    let fits = |v: &usize| !pending(*v) || values[*v].layout.n <= module.n();
    assert!(
        samples.iter().all(fits)
            && plan.private.iter().all(fits)
            && plan.steps.iter().all(|(_, out, _)| fits(out))
            && products
                .iter()
                .all(|&node| !session.needs_product(block, node) || circuit.node_degree(node) <= module.n()),
        "derivation degree outside module"
    );
    for &(_, out, op) in &plan.steps {
        assert!(
            !pending(out) || !matches!(op, Kernel::Manual),
            "an internal value must be fed before derivation"
        );
    }
    needs_product || draws || steps || private
}

/// Checks an override's own scratch query before reading columns or feeding the session.
///
/// # Panics
///
/// If the available byte count is less than `bytes`.
pub fn assert_derive_scratch<BE: Backend>(scratch: &ScratchArena<'_, BE>, bytes: usize) {
    assert!(
        scratch.available() >= bytes,
        "scratch.available() < vhe_session_derive_tmp_bytes"
    );
}

/// Validates a reader result. Keep this view for every use of the value in this call.
///
/// # Panics
///
/// If the reader omitted the value or returned the wrong layout or storage.
pub fn assert_derive_column<'a, BE: Backend, Rg: Ring>(
    layout: CircuitValueLayout,
    input: Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
) -> (VecZnxBackendRef<'a, BE, Rg>, usize) {
    let (a, col) = input.expect("a value the derivation reads was not given");
    assert!(
        a.n() == layout.n && a.size() == layout.size && col < a.cols(),
        "a value the derivation reads was not given at its layout"
    );
    assert_column_storage::<BE, BE::ZnxWord>(a.data(), a.shape(), col);
    (a, col)
}

/// [`vhe_session_derive`](crate::api::VHESessionDerive::vhe_session_derive) on the arithmetic backend: each value
/// the trace does not keep is computed there by its kernel into a column of the scratch, then fed.
///
/// # Panics
///
/// As the contract of the operation states.
#[doc(hidden)]
pub fn vhe_session_derive_derived<'a, P, BE, Rg: Ring>(
    prover: &Prover<P>,
    module: &Module<BE>,
    session: &mut ProverSession<'_, P>,
    trace: &Trace<BE, Rg>,
    read: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    P: VHESessionFeedImpl<BE, Rg>,
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
{
    let work = assert_derive_operands(module, session, trace);
    let block = session.block();
    let chain = session.chain();
    let circuit = block_circuit::<Rg>(chain, block);
    let tmp_bytes = vhe_session_derive_tmp_bytes_derived::<BE, Rg>(module, circuit, trace, P::ROUNDING);
    assert_derive_scratch(scratch, tmp_bytes);
    if !work {
        scratch.wipe(tmp_bytes);
        return;
    }
    let values = circuit.values();
    let plan = &trace.derivation;
    let pending = |value| session.needs_value(block, value);
    let products = &trace.product_nodes;
    let samples = &trace.sample_values;
    let mut workspace = DerivationScratch {
        arena: scratch.borrow(),
        bytes: 0,
    };
    {
        let mut arena = workspace.arena.borrow();
        let table = plan.table();
        let mut views = table.views::<BE, Rg>();
        let seeds = trace.seeds();
        // Carve the columns without writing them. Check each external source once and keep that exact
        // view until the last consumer runs, even when the callback has interior state.
        for value in samples.iter().copied().filter(|&v| pending(v) && trace.saved(v).is_none()) {
            let CircuitValueLayout { n, size, .. } = values[value].layout;
            let (column, rest) = arena.take_vec_znx_scratch::<Rg>(n, 1, size);
            views[plan.slot(value)] = View::Derived(column);
            arena = rest;
        }
        for &(node, out, op) in &plan.steps {
            if let Kernel::Held(product) = op {
                views[plan.slot(out)] = View::Held(product);
                continue;
            }
            if !pending(out) || matches!(op, Kernel::Saved) {
                continue;
            }
            if matches!(op, Kernel::Normalized | Kernel::Digits) {
                let value = circuit.nodes()[node].terms[0].factors[0].value;
                let slot = &mut views[plan.slot(value)];
                if matches!(slot, View::Empty) && trace.saved(value).is_none() {
                    let (a, col) = assert_derive_column::<BE, Rg>(values[value].layout, read(value));
                    *slot = View::Input(a, col);
                }
            }
            let CircuitValueLayout { n, size, .. } = values[out].layout;
            let (column, rest) = arena.take_vec_znx_scratch::<Rg>(n, 1, size);
            views[plan.slot(out)] = View::Derived(column);
            arena = rest;
        }

        // The checks above only borrowed scratch. Arm the wipe just before the first effect.
        workspace.bytes = tmp_bytes;
        for (index, &value) in samples.iter().enumerate() {
            if !session.needs_value(block, value) {
                continue;
            }
            let CircuitValueKind::Sampled { eta, k, .. } = values[value].kind else {
                unreachable!("a sampled value is of the sampled kind")
            };
            let sample = if let Some(saved) = trace.saved(value) {
                saved
            } else {
                let View::Derived(column) = &mut views[plan.slot(value)] else {
                    unreachable!()
                };
                draw_sample(
                    module,
                    &mut column.to_backend_mut(),
                    values[value].layout.base2k,
                    k,
                    Noise::CenteredBinomial { eta },
                    &seeds[index],
                );
                column.to_backend_ref()
            };
            P::vhe_session_feed_sampled(prover, module, session, value, &sample, 0, &seeds[index]);
        }
        for (product, &node) in products.iter().enumerate() {
            if !session.needs_product(block, node) {
                continue;
            }
            if P::ROUNDING == Rounding::Sum {
                P::vhe_session_feed_accumulator_at(
                    prover,
                    module,
                    session,
                    node,
                    &trace.sum(product).expect("the trace keeps sums"),
                    0,
                    trace.sum_offset(product),
                );
                continue;
            }
            if let Some((quotient, remainder)) = trace.carry(product) {
                P::vhe_session_feed_carry(
                    prover,
                    module,
                    session,
                    node,
                    &quotient,
                    0,
                    remainder.as_ref().map(|remainder| (remainder, 0)),
                );
                continue;
            }
            // The carry of the rounding of the sum, as the carrying normalization writes it beside the output.
            let accumulator: CircuitValueLayout = circuit.accumulator(node).expect("a node with a carry has a product");
            let quotient: CircuitValueLayout = chain
                .quotient(block, node)
                .expect("a node that rounds a product has a quotient");
            let rounded: CircuitValueLayout = rounded_layout(circuit, node, quotient);
            let sum: VecZnxBigBackendRef<'_, BE, Rg> = trace.sum(product).expect("the trace keeps sums");
            let (mut res, rest) = arena.borrow().take_vec_znx_scratch::<Rg>(rounded.n, 1, rounded.size);
            let (mut q, rest) = rest.take_vec_znx_scratch::<Rg>(quotient.n, 1, quotient.size);
            let (mut r, mut rest) = match circuit.remainder(node) {
                Some(remainder) => {
                    let (r, rest) = rest.take_vec_znx_scratch::<Rg>(remainder.n, 1, remainder.size);
                    (Some(r), rest)
                }
                None => (None, rest),
            };
            let k = circuit.nodes()[node].k;
            let offset = trace.sum_offset(product);
            BE::vec_znx_big_normalize(
                module,
                &mut res.to_backend_mut(),
                rounded.base2k,
                k,
                offset,
                0,
                &sum,
                accumulator.base2k,
                0,
                Some(RoundingWitness::Carry(RoundingCarry {
                    quotient: (q.to_backend_mut(), 0),
                    remainder: r.as_mut().map(|r| (r.to_backend_mut(), 0)),
                })),
                &mut rest,
            );
            let remainder = r.as_ref().map(|r| r.to_backend_ref());
            P::vhe_session_feed_carry(
                prover,
                module,
                session,
                node,
                &q.to_backend_ref(),
                0,
                remainder.as_ref().map(|r| (r, 0)),
            );
        }

        for &(node, out, kernel) in &plan.steps {
            if !session.needs_value(block, out) {
                continue;
            }
            let CircuitNode { terms, k, .. } = &circuit.nodes()[node];
            let layout: CircuitValueLayout = values[out].layout;
            if matches!(kernel, Kernel::Saved) {
                P::vhe_session_feed(prover, module, session, out, &trace.saved(out).expect("saved column"), 0);
                continue;
            }
            if let Kernel::Held(product) = kernel {
                let output: VecZnxBackendRef<'_, BE, Rg> = trace.output(product).expect("the trace keeps this output");
                P::vhe_session_feed(prover, module, session, out, &output, 0);
                continue;
            }
            let View::Derived(mut column) = std::mem::replace(&mut views[plan.slot(out)], View::Empty) else {
                unreachable!()
            };
            match kernel {
                Kernel::Saved | Kernel::Manual | Kernel::Held(_) => unreachable!(),
                Kernel::Rounded(product) => {
                    let accumulator: CircuitValueLayout = circuit.accumulator(node).expect("a rounded node has a product");
                    let sum: VecZnxBigBackendRef<'_, BE, Rg> = trace.sum(product).expect("the trace keeps sums");
                    BE::vec_znx_big_normalize(
                        module,
                        &mut column.to_backend_mut(),
                        layout.base2k,
                        *k,
                        trace.sum_offset(product),
                        0,
                        &sum,
                        accumulator.base2k,
                        0,
                        None,
                        &mut arena.borrow(),
                    );
                }
                Kernel::Digits | Kernel::Normalized => {
                    let factor: &CircuitFactor = &terms[0].factors[0];
                    let step = Step {
                        digits: matches!(kernel, Kernel::Digits),
                        base2k: layout.base2k,
                        k: *k,
                        shift: terms[0].shift,
                        a_base2k: values[factor.value].layout.base2k,
                        limbs: factor.limbs,
                    };
                    let res = &mut column.to_backend_mut();
                    match &views[plan.slot(factor.value)] {
                        View::Derived(derived) => step.run(module, res, derived.to_backend_ref(), 0, &mut arena.borrow()),
                        View::Held(product) => {
                            let output = trace.output(*product).expect("the trace keeps this output");
                            step.run(module, res, output, 0, &mut arena.borrow())
                        }
                        View::Input(a, col) => step.run(
                            module,
                            res,
                            vec_znx_backend_ref_from_ref::<BE, Rg>(a),
                            *col,
                            &mut arena.borrow(),
                        ),
                        View::Empty => {
                            let saved = trace.saved(factor.value).expect("the trace keeps this column");
                            step.run(module, res, saved, 0, &mut arena.borrow());
                        }
                    }
                }
            }
            P::vhe_session_feed(prover, module, session, out, &column.to_backend_ref(), 0);
            views[plan.slot(out)] = View::Derived(column);
        }

        for &value in &plan.private {
            if session.needs_value(block, value) {
                let column = trace.saved(value).expect("the trace keeps this private operand");
                P::vhe_session_feed(prover, module, session, value, &column, 0);
            }
        }
    }
}

/// Scratch of [`vhe_session_replay_derived`]: that of the derivation of its widest block.
pub(crate) fn vhe_session_replay_tmp_bytes_derived<P, BE>(
    prover: &Prover<P>,
    module: &Module<BE>,
    chain: &CircuitChain,
    traces: &[BlockTrace<BE>],
) -> usize
where
    P: VHESessionFeedImpl<BE, Standard> + VHESessionFeedImpl<BE, ConjugateInvariant>,
    BE: HalVecZnxImpl<Standard>
        + HalVecZnxBigImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxBigImpl<ConjugateInvariant>,
{
    assert!(
        traces.len() == chain.blocks().len(),
        "a replay needs one trace per block of its chain"
    );
    let bytes = |(block, trace): (usize, &BlockTrace<BE>)| match trace {
        ByRing::Standard(trace) => {
            P::vhe_session_derive_tmp_bytes(prover, module, block_circuit::<Standard>(chain, block), trace)
        }
        ByRing::Invariant(trace) => {
            P::vhe_session_derive_tmp_bytes(prover, module, block_circuit::<ConjugateInvariant>(chain, block), trace)
        }
    };
    traces.iter().enumerate().map(bytes).max().unwrap_or(0)
}

/// [`vhe_session_replay`](crate::api::VHESessionReplay::vhe_session_replay) by the derivation and the feeds of `P`.
pub(crate) fn vhe_session_replay_derived<'a, P, BE>(
    prover: &Prover<P>,
    module: &Module<BE>,
    session: &mut ProverSession<'_, P>,
    traces: &'a [BlockTrace<BE>],
    read: &'a dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    P: VHESessionFeedImpl<BE, Standard> + VHESessionFeedImpl<BE, ConjugateInvariant>,
    BE: HalVecZnxImpl<Standard>
        + HalVecZnxBigImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxBigImpl<ConjugateInvariant>,
{
    let chain = session.chain();
    let feed = chain.resolve_feeds(traces, read);
    assert!(
        scratch.available() >= vhe_session_replay_tmp_bytes_derived(prover, module, chain, traces),
        "scratch.available() < vhe_session_replay_tmp_bytes"
    );
    for (block, trace) in traces.iter().enumerate().skip(session.block()) {
        replay_trace(prover, module, session, block, trace, &feed, scratch);
    }
}

/// Run the same block derivations and feeds as an incremental replay, starting with a fresh session.
///
/// # Errors
///
/// Returns [`crate::VHEError::SessionRequired`] for a chain with coins.
///
/// # Panics
///
/// As [`crate::VHEProveChain::vhe_prove_chain`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn vhe_prove_chain_derived<P, BE>(
    prover: &Prover<P>,
    module: &Module<BE>,
    circuits: &[&ProverCircuitPrepared<P>],
    capture: CapturedChain<'_, BE>,
    anchors: &[&Anchor],
    openings: &[&Opening<P>],
    source_xr: &mut Source,
    arena: &mut ProofArena<P>,
    scratch: &mut ScratchArena<'_, BE>,
) -> crate::Result<Proof>
where
    P: VHEProveChainImpl<BE> + VHESessionImpl + VHESessionFeedImpl<BE, Standard> + VHESessionFeedImpl<BE, ConjugateInvariant>,
    BE: HalVecZnxImpl<Standard>
        + HalVecZnxBigImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxBigImpl<ConjugateInvariant>,
{
    vhe_prove_chain_preflight(prover, module, circuits, &capture, anchors, openings, arena, scratch)?;
    let mut session = P::vhe_session_open(prover, circuits, capture.chain(), anchors, openings, source_xr, arena);
    capture.try_for_each_block(|block, trace, feed| {
        replay_trace(prover, module, &mut session, block, trace, feed, scratch);
        Ok(())
    })?;
    let mut proof = Proof::default();
    P::vhe_session_finish(prover, &mut proof, session);
    Ok(proof)
}

fn replay_trace<'a, P, BE>(
    prover: &Prover<P>,
    module: &Module<BE>,
    session: &mut ProverSession<'_, P>,
    block: usize,
    trace: &BlockTrace<BE>,
    feed: &dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    P: VHESessionFeedImpl<BE, Standard> + VHESessionFeedImpl<BE, ConjugateInvariant>,
    BE: HalVecZnxImpl<Standard>
        + HalVecZnxBigImpl<Standard>
        + HalVecZnxImpl<ConjugateInvariant>
        + HalVecZnxBigImpl<ConjugateInvariant>
        + 'a,
{
    match trace {
        ByRing::Standard(trace) => replay_block(prover, module, session, block, trace, feed, scratch),
        ByRing::Invariant(trace) => replay_block(prover, module, session, block, trace, feed, scratch),
    }
}

/// Feeds `session` block `block`, unless it is already past it: a block with no pending feed completes on its own.
fn replay_block<'a, P, BE, Rg: Ring>(
    prover: &Prover<P>,
    module: &Module<BE>,
    session: &mut ProverSession<'_, P>,
    block: usize,
    trace: &Trace<BE, Rg>,
    feed: &dyn Fn(usize, usize) -> Option<RingFeed<'a, BE>>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    P: VHESessionFeedImpl<BE, Rg>,
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg> + 'a,
{
    if session.block() != block {
        return;
    }
    let read = |value: usize| feed(block, value)?.typed::<Rg>();
    P::vhe_session_derive(prover, module, session, trace, &read, scratch);
    for value in 0..session.chain().circuit(block).values().len() {
        if session.needs_value(block, value) {
            let (a, col) = read(value).expect("a value the session waits for was not given");
            P::vhe_session_feed(prover, module, session, value, &a, col);
        }
    }
}

#[cfg(test)]
mod tests {
    use poulpy_hal::{
        api::ScratchOwnedBorrow,
        layouts::{HostBytesBackend, Standard, VecZnxOwned, VecZnxShape, vec_znx_alloc_zeroed, vec_znx_backend_ref},
        prng::PRNGId,
    };

    use super::*;
    use crate::{
        layouts::{
            CircuitChain, CircuitChainBlock, CircuitOperand, CircuitOperandRole, CircuitTerm, CircuitValue, CircuitWire, Digest,
            ProofArena, ProverCircuitPrepared,
        },
        test_suite::{assert_refusal, poisoned_scratch, refusal},
    };

    /// A proof system fed what `$rounding` names of each node that rounds a product, whose sessions a test only books.
    macro_rules! system {
        ($name:ident, $rounding:ident) => {
            struct $name;

            impl ProverBackend for $name {
                const WIRE_TAG: u32 = 9;
                const ROUNDING: Rounding = Rounding::$rounding;
                const ZERO_KNOWLEDGE: bool = true;
                type Params = ();
                type ProverHandle = ();
                type VerifierHandle = ();
                type ProverCircuit = ();
                type VerifierCircuit = ();
                type Opening = ();
                type Arena = ();
                type Session = ();
            }
        };
    }
    system!(Valued, Values);
    system!(Summed, Sum);
    system!(Carried, Carry);

    const N: usize = 8;

    fn layout(size: usize) -> CircuitValueLayout {
        CircuitValueLayout { n: N, base2k: 12, size }
    }

    fn column(size: usize) -> VecZnxOwned<i64> {
        vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(N, 1, size)
    }

    fn term(coeff: i64, factors: &[usize]) -> CircuitTerm {
        CircuitTerm {
            coeff,
            shift: 0,
            rotate: 0,
            factors: factors.iter().map(|&value| CircuitFactor::new(value)).collect(),
        }
    }

    /// An input, a key of two limbs and an output, the output written by `node` of the input and of the key.
    fn circuit(node: CircuitNode) -> Circuit {
        let public = |size: usize| CircuitValue {
            layout: layout(size),
            kind: CircuitValueKind::Public,
        };
        let operand = |role: CircuitOperandRole, start: usize| CircuitOperand { role, start, cols: 1 };
        Circuit::new(
            vec![public(1), public(2), public(1)],
            vec![
                operand(CircuitOperandRole::Input, 0),
                operand(CircuitOperandRole::Key, 1),
                operand(CircuitOperandRole::Output, 2),
            ],
            vec![node],
        )
    }

    /// `v2 = canon(v0 * v1)`: one node that rounds a product.
    fn product() -> Circuit {
        circuit(CircuitNode {
            terms: vec![term(1, &[0, 1])],
            k: 12,
            out: CircuitOutput::Value(2),
        })
    }

    /// An internal value no kernel derives, `v1 = v0` limb by limb.
    fn limbs() -> Circuit {
        let value = |kind: CircuitValueKind| CircuitValue { layout: layout(1), kind };
        Circuit::new(
            vec![value(CircuitValueKind::Public), value(CircuitValueKind::Internal)],
            vec![CircuitOperand {
                role: CircuitOperandRole::Input,
                start: 0,
                cols: 1,
            }],
            vec![CircuitNode {
                terms: vec![term(1, &[0])],
                k: 0,
                out: CircuitOutput::Limbs(1),
            }],
        )
    }

    fn one(circuit: &Circuit) -> CircuitChain {
        CircuitChain::new(vec![circuit.clone()], vec![CircuitChainBlock::in_order(0, circuit, vec![])])
    }

    /// What the shared preflight of a derivation refuses on `trace`, in a session of `P` on `chain` first fed by
    /// `feed`.
    fn preflight<P>(
        module: &Module<HostBytesBackend>,
        chain: &CircuitChain,
        trace: &Trace<HostBytesBackend>,
        feed: impl FnOnce(&mut ProverSession<'_, P>),
    ) -> Option<String>
    where
        P: ProverBackend<ProverCircuit = (), Arena = (), Session = ()>,
    {
        let prepared: Vec<ProverCircuitPrepared<P>> = chain
            .circuits()
            .iter()
            .map(|circuit| ProverCircuitPrepared::from_data(circuit.clone(), Digest::default(), ()))
            .collect();
        let circuits: Vec<&ProverCircuitPrepared<P>> = prepared.iter().collect();
        let mut arena: ProofArena<P> = ProofArena::from_data(0, ());
        let mut session: ProverSession<'_, P> = ProverSession::from_data(&circuits, chain, &mut arena, ());
        feed(&mut session);
        refusal(|| assert_derive_operands(module, &session, trace))
    }

    #[test]
    fn test_vhe_session_derive_preflight_refusals() {
        let module = Module::<HostBytesBackend>::new(N as u64);
        let refused = |message: &str| Some(message.to_owned());
        let trace = |circuit: &Circuit, kept: Rounding| Trace::<HostBytesBackend>::alloc(&module, circuit, kept);
        let (product, limbs) = (product(), limbs());
        let (chain, limbed) = (one(&product), one(&limbs));

        // The trace keeps what the proof system asks for, of the circuit of the block, at a degree of the module.
        assert_eq!(
            preflight::<Summed>(&module, &chain, &trace(&product, Rounding::Sum), |_| {}),
            None
        );
        assert_eq!(
            preflight::<Carried>(&module, &chain, &trace(&product, Rounding::Sum), |_| {}),
            None
        );
        assert_eq!(
            preflight::<Summed>(&module, &chain, &trace(&product, Rounding::Carry), |_| {}),
            refused("the trace keeps no sums, which the proof system asks for")
        );
        assert_eq!(
            preflight::<Carried>(&module, &chain, &trace(&product, Rounding::Values), |_| {}),
            refused("the trace keeps neither the carries the proof system asks for nor the sums they follow from")
        );
        assert_eq!(
            preflight::<Summed>(&module, &chain, &trace(&limbs, Rounding::Sum), |_| {}),
            refused("trace belongs to another circuit")
        );
        let small = Module::<HostBytesBackend>::new(N as u64 / 2);
        assert_eq!(
            preflight::<Summed>(&small, &chain, &trace(&product, Rounding::Sum), |_| {}),
            refused("derivation degree outside module")
        );

        // A trace of a run that did not finish, until a run into it finishes.
        let mut interrupted = trace(&product, Rounding::Sum);
        interrupted.start_run();
        assert_eq!(
            preflight::<Summed>(&module, &chain, &interrupted, |_| {}),
            refused("the last run into the trace did not finish")
        );
        interrupted.finish_run();
        assert_eq!(preflight::<Summed>(&module, &chain, &interrupted, |_| {}), None);

        // An internal value no kernel derives is fed first, and a session past its last block derives nothing.
        let (input, internal) = (column(1), column(1));
        let traced = trace(&limbs, Rounding::Values);
        assert_eq!(
            preflight::<Valued>(&module, &limbed, &traced, |_| {}),
            refused("an internal value must be fed before derivation")
        );
        let fed = |session: &mut ProverSession<'_, Valued>| assert!(!session.accept(1, &internal, 0));
        assert_eq!(preflight::<Valued>(&module, &limbed, &traced, fed), None);
        let complete = |session: &mut ProverSession<'_, Valued>| {
            assert!(!session.accept(1, &internal, 0));
            assert!(session.accept(0, &input, 0));
        };
        assert_eq!(
            preflight::<Valued>(&module, &limbed, &traced, complete),
            refused("the session has no block in progress")
        );

        // A carry is at the widths of the chain: an input wired from a scaled limb sum widens the quotient.
        let source = circuit(CircuitNode {
            terms: vec![term(1 << 30, &[0])],
            k: 0,
            out: CircuitOutput::Limbs(2),
        });
        let wire = CircuitWire {
            block: 0,
            from: 2,
            to: 0,
        };
        let wired = CircuitChain::new(
            vec![source.clone(), product.clone()],
            vec![
                CircuitChainBlock::in_order(0, &source, vec![]),
                CircuitChainBlock::in_order(1, &product, vec![wire]),
            ],
        );
        assert!(wired.quotient(1, 0) != product.quotient(0));
        let (key, output) = (column(2), column(1));
        let first = |session: &mut ProverSession<'_, Carried>| {
            assert!(!session.accept(0, &input, 0) && !session.accept(1, &key, 0));
            assert!(session.accept(2, &output, 0));
        };
        assert_eq!(
            preflight::<Carried>(&module, &wired, &trace(&product, Rounding::Carry), first),
            refused("trace has the wrong chain carry layout")
        );
    }

    #[test]
    fn test_vhe_session_derive_sampler_scratch_and_reader_refusals() {
        let module = Module::<HostBytesBackend>::new(N as u64);
        let other = match module.prng() {
            PRNGId::ChaCha8 => PRNGId::Poseidon2,
            PRNGId::Poseidon2 => PRNGId::ChaCha8,
        };
        let sampled = |prng: PRNGId| {
            let kind = CircuitValueKind::Sampled { prng, eta: 2, k: 12 };
            let value = CircuitValue { layout: layout(1), kind };
            let noise = CircuitOperand {
                role: CircuitOperandRole::Noise,
                start: 0,
                cols: 1,
            };
            Circuit::new(vec![value], vec![noise], vec![])
        };
        for (prng, expected) in [
            (module.prng(), None),
            (
                other,
                Some("a sampled value is not drawn under the PRNG of the module".to_owned()),
            ),
        ] {
            let circuit = sampled(prng);
            let trace = Trace::<HostBytesBackend>::alloc(&module, &circuit, Rounding::Values);
            assert_eq!(preflight::<Valued>(&module, &one(&circuit), &trace, |_| {}), expected);
        }

        let mut scratch = poisoned_scratch::<HostBytesBackend>(64);
        let arena = scratch.borrow();
        let available = arena.available();
        assert_derive_scratch(&arena, available);
        assert_refusal("scratch.available() < vhe_session_derive_tmp_bytes", || {
            assert_derive_scratch(&arena, available + 1)
        });

        let a = column(1);
        let view = || vec_znx_backend_ref::<HostBytesBackend, Standard>(&a);
        assert_derive_column::<HostBytesBackend, Standard>(layout(1), Some((view(), 0)));
        assert_refusal("a value the derivation reads was not given", || {
            assert_derive_column::<HostBytesBackend, Standard>(layout(1), None)
        });
        let off = "a value the derivation reads was not given at its layout";
        assert_refusal(off, || {
            assert_derive_column::<HostBytesBackend, Standard>(layout(2), Some((view(), 0)))
        });
        assert_refusal(off, || {
            assert_derive_column::<HostBytesBackend, Standard>(layout(1), Some((view(), 1)))
        });
        assert_refusal("column exceeds the backing buffer", || {
            assert_derive_column::<HostBytesBackend, Standard>(layout(2), Some((view().with_shape(VecZnxShape::new(N, 1, 2)), 0)))
        });
    }
}
