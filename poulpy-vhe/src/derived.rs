//! The operations of the crate that compose others, as the defaults of [`crate::oep`] run them, and the check of
//! the masks of a chain, which every verifier runs.

mod plan;

pub(crate) use plan::DerivationPlan;
use plan::View;

use poulpy_hal::{
    api::ScratchArenaTakeVecZnx,
    layouts::{
        Backend, Module, Ring, RoundingCarry, RoundingWitness, ScratchArena, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxBigBackendRef, VecZnxToBackendMut, VecZnxToBackendRef, rounding_remainder_size, vec_znx_backend_ref,
        vec_znx_backend_ref_from_ref,
    },
    oep::{HalVecZnxBigImpl, HalVecZnxImpl},
    sampling::Noise,
    source::{PublicSeed, Source},
};

use crate::{
    error::{Result, VHEError},
    layouts::{
        Circuit, CircuitChain, CircuitFactor, CircuitLimbs, CircuitNode, CircuitOutput, CircuitValueKind, CircuitValueLayout,
        Instance, Prover, ProverSession, Rounding, Trace,
    },
    oep::VHEProofImpl,
};

/// Writes the sampled operand independently of the column it was added to.
pub(crate) fn draw_sample<BE: HalVecZnxImpl<Rg>, Rg: Ring>(
    module: &Module<BE>,
    dst: &mut VecZnxBackendMut<'_, BE, Rg>,
    base2k: usize,
    k: usize,
    noise: Noise,
    seed: &poulpy_hal::source::PrivateSeed,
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
pub(crate) fn vhe_session_derive_tmp_bytes_derived<BE, Rg: Ring>(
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

/// [`vhe_session_derive`](crate::api::VHESessionDerive::vhe_session_derive) on the arithmetic backend: each value
/// the trace does not keep is computed there by its kernel into a column of the scratch, then fed.
///
/// # Panics
///
/// As the contract of the operation states.
pub(crate) fn vhe_session_derive_derived<'a, P, BE, Rg: Ring>(
    prover: &Prover<P>,
    module: &Module<BE>,
    session: &mut ProverSession<'_, P, Rg>,
    trace: &Trace<BE, Rg>,
    read: &dyn Fn(usize) -> Option<(VecZnxBackendRef<'a, BE, Rg>, usize)>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    P: VHEProofImpl<BE, Rg>,
    BE: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg>,
{
    let chain = session.chain();
    assert!(session.block() < chain.blocks().len(), "the session has no block in progress");
    let block = session.block();
    let circuit = chain.circuit(block);
    trace.assert_circuit(circuit);
    let values = circuit.values();
    let plan = &trace.derivation;
    let pending = |value| session.needs_value(block, value);
    let products = &trace.product_nodes;
    let samples = &trace.sample_values;
    if products.is_empty() && samples.is_empty() && plan.steps.is_empty() && plan.private.is_empty() {
        return;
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
            "an internal value the session waits for has no kernel that derives it"
        );
    }
    let tmp_bytes = vhe_session_derive_tmp_bytes_derived::<BE, Rg>(module, circuit, trace, P::ROUNDING);
    assert!(
        scratch.available() >= tmp_bytes,
        "scratch.available() < vhe_session_derive_tmp_bytes"
    );
    if !needs_product && !draws && !steps && !private {
        scratch.wipe(tmp_bytes);
        return;
    }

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
                if matches!(slot, View::Empty) && trace.saved(trace.feed_source(value)).is_none() {
                    let Some((a, col)) = read(value) else {
                        panic!("a value the derivation reads was not given");
                    };
                    let layout = values[value].layout;
                    assert!(
                        a.n() == layout.n && a.size() == layout.size && col < a.cols(),
                        "a value the derivation reads was not given at its layout"
                    );
                    crate::oep::assert_column_storage::<BE, BE::ZnxWord>(a.data(), a.shape(), col);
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
            let quotient: CircuitValueLayout = chain.quotient(block, node).expect("a node with a product has a quotient");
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
                            let saved = trace
                                .saved(trace.feed_source(factor.value))
                                .expect("the trace keeps this column");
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

/// The layouts of the masks of the blocks of `chain` with coins.
fn mask_layouts<Rg: Ring>(chain: &CircuitChain<Rg>) -> impl Iterator<Item = CircuitValueLayout> + '_ {
    chain.coined().flat_map(move |block| {
        let circuit: &Circuit<Rg> = chain.circuit(block);
        circuit.masks().iter().map(move |mask| circuit.values()[mask.value].layout)
    })
}

/// Scratch of [`vhe_verify_masks`]: a column of the widest mask of a block of `chain` with coins.
pub fn vhe_verify_masks_tmp_bytes<BE, Rg: Ring>(chain: &CircuitChain<Rg>) -> usize
where
    BE: HalVecZnxImpl<Rg>,
{
    let column = |layout: CircuitValueLayout| BE::scratch_aligned(BE::vec_znx_bytes_of(layout.n, 1, layout.size));
    mask_layouts(chain).map(column).max().unwrap_or(0)
}

/// Refuses ([`VHEError::Rejected`]) unless the masks of every block of `chain` with coins are the draws of its
/// tag: mask `j` of the circuit of the block is what the `j`-th `vec_znx_fill_uniform_source` of `module` writes
/// from one source seeded with the tag, at the precision of the mask and the radix width of its value.
///
/// `tags` are the tags of a proof, one per block with coins in the order of the blocks, which
/// [`proof_header_check`](crate::oep::proof_header_check) ensures, and `instances` the public values of the
/// blocks, as [`assert_instances`](crate::oep::assert_instances) accepts them: they hold every mask of a block
/// with coins. Every implementation of `vhe_verify` calls it after that check, before it reads the payload. The
/// columns are compared on the host.
///
/// # Panics
///
/// If a mask exceeds the module degree, `tags` are not one per block with coins, `instances` not one per block, or
/// `scratch.available() < vhe_verify_masks_tmp_bytes`.
pub fn vhe_verify_masks<BE, Rg: Ring>(
    module: &Module<BE>,
    chain: &CircuitChain<Rg>,
    instances: &[&Instance<BE, Rg>],
    tags: &[PublicSeed],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: HalVecZnxImpl<Rg>,
{
    assert!(
        tags.len() == chain.coined().count(),
        "the tags are not one per block of the chain with coins"
    );
    assert!(
        instances.len() == chain.blocks().len(),
        "the instances are not one per block of the chain"
    );
    assert!(
        scratch.available() >= vhe_verify_masks_tmp_bytes::<BE, Rg>(chain),
        "scratch.available() < vhe_verify_masks_tmp_bytes"
    );
    // Compare visible words only, including when a verifier keeps a strided window.
    for layout in mask_layouts(chain) {
        crate::oep::assert_module_degree(module, layout.n);
    }

    const CHUNK: usize = 4096;
    let (mut drawn, mut held) = ([0u8; CHUNK], [0u8; CHUNK]);
    for (block, tag) in chain.coined().zip(tags) {
        let circuit: &Circuit<Rg> = chain.circuit(block);
        let mut source: Source = module.public_mask_source((*tag.as_bytes()).into());
        for mask in circuit.masks() {
            let layout: CircuitValueLayout = circuit.values()[mask.value].layout;
            let (mut column, _) = scratch.borrow().take_vec_znx_scratch::<Rg>(layout.n, 1, layout.size);
            BE::vec_znx_fill_uniform_source(module, layout.base2k, mask.k, &mut column.to_backend_mut(), 0, &mut source);
            let actual = column.to_backend_ref();
            let expected = vec_znx_backend_ref::<BE, Rg>(instances[block].at(mask.value));
            let word = size_of::<BE::ZnxWord>();
            let bytes = layout.n * word;
            for limb in 0..layout.size {
                let start = expected.shape().scalar_offset(0, limb) * word;
                for at in (0..bytes).step_by(CHUNK) {
                    let len = (bytes - at).min(CHUNK);
                    BE::copy_view_to_host(&BE::region_ref(actual.data(), limb * bytes + at, len), &mut drawn[..len]);
                    BE::copy_view_to_host(&BE::region_ref(expected.data(), start + at, len), &mut held[..len]);
                    if drawn[..len] != held[..len] {
                        return Err(VHEError::Rejected);
                    }
                }
            }
        }
    }
    Ok(())
}
