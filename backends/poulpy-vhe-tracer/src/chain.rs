//! Partitions a symbolic computation at its coefficient maps.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    iter, ptr,
};

use crate::state::{BlockId, RunGraph};
use bytemuck::cast_slice;
use poulpy_hal::{
    layouts::{Backend, ConjugateInvariant, Module, Ring, Standard, VecZnx, VecZnxBackendRef, VecZnxShape, vec_znx_backend_ref},
    oep::HalVecZnxImpl,
    sampling::Distribution,
};
use poulpy_vhe::{
    ChainBindings, RingColumn,
    capture::{BlockTrace, ChainReplayPlan, ColumnEvent, ColumnMap, ReplayPlan},
    error::{Result, VHEError},
    layouts::{
        AnchorLaw, ByRing, Circuit, CircuitChain, CircuitChainBlock, CircuitChainOperand, CircuitFactor, CircuitMask,
        CircuitNode, CircuitOperand, CircuitOperandRole as Role, CircuitOutput, CircuitTerm, CircuitValue,
        CircuitValueKind as Kind, CircuitValueLayout, CircuitWire, RingCircuit,
    },
};

/// The statement of a run, its replay schedule, and the block-local indices of the operands.
pub struct TracedChain {
    /// The statement: a block per ring and level of coefficient maps, none with coins, the uniform columns of its
    /// circuits their [masks](Circuit::masks). The verifier binds the uniform columns it regenerates and the public
    /// encodings with [`write_encodings`](ChainBindings::write_encodings). [`Self::bind_constants`] binds the
    /// constants without an encoder.
    pub chain: CircuitChain,
    /// What a numeric run reports, in order, and where each block keeps it.
    pub replay: ChainReplayPlan,
    /// The operands of the whole run, over its values: the declared ones and what each map writes, in the order of
    /// the run, the masks that are no output, the noise, then the outputs.
    pub operands: Vec<CircuitOperand>,
    /// Per value of the run, the block that owns it and its index there. Another block that reads a key, a constant
    /// or a secret key names the operand in its descriptor.
    pub locations: Vec<(usize, usize)>,
    /// The digits of the constants the run encoded, by value of the run, `None` for a column that held symbols.
    constants: Vec<(usize, Option<Vec<i64>>)>,
    /// Secret columns with known laws, by block and local value. A chain may rename the shared operands.
    secrets: HashMap<(usize, usize), SecretColumn>,
}

struct SecretColumn {
    dist: Distribution,
    /// Position in the block's replay schedule, absent for a declared column.
    draw: Option<usize>,
}

/// The columns of a secret a run sampled, one per vector, borrowed from the trace of the run.
/// The views borrow secret data. Keep them out of diagnostics.
pub enum SampledSecret<'a, BE: Backend + 'a> {
    /// Columns in the standard ring, in commitment order.
    Standard(Vec<VecZnxBackendRef<'a, BE, Standard>>),
    /// Columns in the conjugate-invariant ring, in commitment order.
    Invariant(Vec<VecZnxBackendRef<'a, BE, ConjugateInvariant>>),
}

impl TracedChain {
    /// Writes into `bindings` the constants the run encoded: the diagonals, coefficients and units of its setup and of
    /// its operations. A verifier that traced the computation itself needs no other source for them.
    ///
    /// The verifier holds an anchor to an anchored constant, so nothing is written for it. A plaintext of the run is not a
    /// constant, and a constant declared with [`Tracing`](crate::Tracing) has no digits here: the caller binds both.
    /// For an unnormalized public column whose first coefficient in any limb reaches `2^62`, use
    /// [`declare_vec_znx`](crate::Tracing::declare_vec_znx) and [`ChainBindings::write`] directly. Tracing
    /// reserves leading words in this range for symbolic handles.
    ///
    /// # Errors
    ///
    /// [`VHEError::Circuit`] for bindings of another chain or a public encoding whose degree exceeds the module's
    /// or whose column already held symbols. Build lookup tables on a numeric module before declaring them.
    /// Discard the bindings on error.
    pub fn bind_constants<BE>(&self, module: &Module<BE>, bindings: &mut ChainBindings<'_, BE>) -> Result<()>
    where
        BE: Backend<ZnxWord = i64> + HalVecZnxImpl<Standard> + HalVecZnxImpl<ConjugateInvariant>,
    {
        self.check(bindings)?;
        for (constant, words) in &self.constants {
            let (block, value) = self.locations[*constant];
            let circuit = self.chain.circuit(block);
            if matches!(circuit.values()[value].kind, Kind::Anchored { .. }) {
                continue;
            }
            let words = words.as_deref().ok_or(VHEError::Circuit)?;
            let CircuitValueLayout { n, base2k, size } = circuit.values()[value].layout;
            if n > module.n() || n.checked_mul(size) != Some(words.len()) {
                return Err(VHEError::Circuit);
            }
            let mut data = BE::alloc_bytes(BE::vec_znx_bytes_of(n, 1, size));
            BE::copy_from_host(&mut data, cast_slice(words));
            macro_rules! write {
                ($ring:ident) => {{
                    let column = VecZnx::<_, i64, $ring>::from_data(data, n, 1, size);
                    bindings.write(
                        module,
                        block,
                        value,
                        base2k,
                        &vec_znx_backend_ref::<BE, $ring>(&column),
                        0,
                    )?
                }};
            }
            match circuit {
                ByRing::Standard(_) => write!(Standard),
                ByRing::Invariant(_) => write!(ConjugateInvariant),
            }
        }
        Ok(())
    }

    /// The columns anchor `anchor` of the chain commits to, a constant the run encoded inside
    /// [`with_constants`](crate::Tracing::with_constants): what [`vhe_commit`](poulpy_vhe::VHECommit::vhe_commit) reads
    /// under [`AnchorLaw::Canonical`](poulpy_vhe::AnchorLaw::Canonical), at the layouts of
    /// [`CircuitChain::anchors`], and what a session reads at [`CircuitChain::anchored_column`].
    ///
    /// They are the digits of this run. A prover whose constants are private traces the run on others of the same
    /// layouts, and commits to its own columns, in the order it encodes them. The caller must ensure every digit
    /// is in `[-2^(base2k - 1), 2^(base2k - 1))` at its column's radix. This method copies the words unchanged
    /// without checking their range. Keep unnormalized constants public.
    ///
    /// The law establishes the range. To identify a specific setup, the verifier checks the expected anchor
    /// identity or recomputes a shared commitment with agreed randomness.
    ///
    /// # Errors
    ///
    /// [`VHEError::Circuit`] for an anchor the chain does not have or that is not to an encoded constant, a module below the
    /// degree of the constant, missing or inconsistent columns, or a size overflow.
    pub fn anchored_constant<BE: Backend<ZnxWord = i64>>(&self, module: &Module<BE>, anchor: usize) -> Result<RingColumn<BE>> {
        let of_anchor = |constant: &CircuitChainOperand| constant.anchor == Some(anchor);
        let index = self.chain.constants().iter().position(of_anchor).ok_or(VHEError::Circuit)?;
        let (block, start) = self.chain.first_use(Role::Constant, index).ok_or(VHEError::Circuit)?;
        let constant = &self.chain.constants()[index];
        let CircuitValueLayout { n, size, .. } = constant.layouts[0];
        let cols: usize = constant.layouts.len();
        if n > module.n() {
            return Err(VHEError::Circuit);
        }
        let words = n.checked_mul(size).ok_or(VHEError::Circuit)?;
        let bytes = words
            .checked_mul(cols)
            .and_then(|len| len.checked_mul(size_of::<i64>()))
            .ok_or(VHEError::Circuit)?;
        // Encodings are in declaration order. An explicitly declared constant has no entry.
        let operand = self
            .operands
            .iter()
            .filter(|op| op.role == Role::Constant)
            .nth(index)
            .ok_or(VHEError::Circuit)?;
        let first = self
            .constants
            .binary_search_by_key(&operand.start, |(value, _)| *value)
            .map_err(|_| VHEError::Circuit)?;
        let columns = self.constants[first..].get(..cols).ok_or(VHEError::Circuit)?;
        if operand.cols != cols
            || !columns.iter().enumerate().all(|(col, (value, digits))| {
                operand.start.checked_add(col) == Some(*value)
                    && self.locations.get(*value) == Some(&(block, start + col))
                    && digits.as_ref().is_some_and(|d| d.len() == words)
            })
        {
            return Err(VHEError::Circuit);
        }
        let shape = VecZnxShape::new(n, cols, size);
        let mut data = BE::alloc_bytes(BE::vec_znx_bytes_of(n, cols, size));
        // One column is already contiguous. Interleave wider groups directly in backend storage,
        // including the padding in the final transfer so the backend clears it.
        let chunk = if cols == 1 { words } else { n };
        for (col, (_, digits)) in columns.iter().enumerate() {
            let digits = digits.as_deref().expect("the encoded column has digits");
            for (j, limb) in digits.chunks_exact(chunk).enumerate() {
                let offset = shape.scalar_offset(col, j) * size_of::<i64>();
                let len = if offset + size_of_val(limb) == bytes {
                    BE::len_bytes(&data) - offset
                } else {
                    size_of_val(limb)
                };
                BE::copy_host_to_view(&mut BE::region_mut(&mut data, offset, len), cast_slice(limb));
            }
        }
        Ok(match constant.ring == Standard::WIRE_TAG {
            true => ByRing::Standard(VecZnx::from_data(data, n, cols, size)),
            false => ByRing::Invariant(VecZnx::from_data(data, n, cols, size)),
        })
    }

    /// The law of anchor `anchor` of the chain, which [`vhe_commit`](poulpy_vhe::VHECommit::vhe_commit) states and the
    /// verifier expects of it: canonical columns for a key or a constant, and the distribution of a secret. `None` for an
    /// anchor the chain does not have, or to a secret the run declared without its distribution.
    pub fn anchor_law(&self, anchor: usize) -> Option<AnchorLaw> {
        match self.chain.anchors().get(anchor)?.role {
            Role::Secret => Some(AnchorLaw::Secret(self.secrets.get(&self.secret(anchor)?)?.dist)),
            _ => Some(AnchorLaw::Canonical),
        }
    }

    /// The columns of the secret the run sampled that anchor `anchor` of the chain commits to, from the `traces` its
    /// [`replay`](Self::replay) filled. The prover commits to them under [`Self::anchor_law`] after the run and before it
    /// opens a session, and the traces hold them for the replay of that session.
    ///
    /// An anchor supplied with the proof lets the verifier check the law without knowing which secret to expect
    /// in advance. The law constrains the columns without certifying how their randomness was chosen. Disclosure
    /// depends on [the anchor](poulpy_vhe::ProverBackend::ANCHOR_DISCLOSURE) and independently on
    /// [the proof](poulpy_vhe::ProverBackend::ZERO_KNOWLEDGE).
    ///
    /// # Errors
    ///
    /// [`VHEError::Circuit`] for an anchor the chain does not have or that is not to a secret the run sampled, or traces
    /// that do not hold a complete run of this chain and plan.
    ///
    /// # Panics
    ///
    /// If the trace of the block that samples the secret is of another circuit.
    pub fn sampled_secret<'a, BE: Backend>(&self, traces: &'a [BlockTrace<BE>], anchor: usize) -> Result<SampledSecret<'a, BE>> {
        let (block, start) = self.secret(anchor).ok_or(VHEError::Circuit)?;
        if traces.len() != self.chain.blocks().len() {
            return Err(VHEError::Circuit);
        }
        let columns = start..start + self.chain.anchors()[anchor].layouts.len();
        let plan = self.replay.plans.get(block).ok_or(VHEError::Circuit)?;
        for value in columns.clone() {
            let column = self.secrets.get(&(block, value)).ok_or(VHEError::Circuit)?;
            let event = column.draw.and_then(|i| plan.events.get(i)).ok_or(VHEError::Circuit)?;
            if event.value != Some(value) || event.kind != ColumnEvent::Secret(column.dist) {
                return Err(VHEError::Circuit);
            }
        }
        macro_rules! saved {
            ($ring:ident, $circuit:expr, $trace:expr) => {{
                $trace.assert_circuit($circuit);
                if !self.replay.is_complete(&self.chain, traces) {
                    return Err(VHEError::Circuit);
                }
                let columns = columns.map(|value| $trace.saved(value).ok_or(VHEError::Circuit));
                Ok(SampledSecret::$ring(columns.collect::<Result<_>>()?))
            }};
        }
        match (self.chain.circuit(block), &traces[block]) {
            (ByRing::Standard(circuit), ByRing::Standard(trace)) => saved!(Standard, circuit, trace),
            (ByRing::Invariant(circuit), ByRing::Invariant(trace)) => saved!(Invariant, circuit, trace),
            _ => Err(VHEError::Circuit),
        }
    }

    /// The first use of the secret that anchor `anchor` commits to.
    fn secret(&self, anchor: usize) -> Option<(usize, usize)> {
        let index = self.chain.secrets().iter().position(|secret| secret.anchor == Some(anchor))?;
        self.chain.first_use(Role::Secret, index)
    }

    pub(crate) fn check<BE: Backend>(&self, bindings: &ChainBindings<'_, BE>) -> Result<()> {
        let same = ptr::eq(&self.chain, bindings.chain()) || &self.chain == bindings.chain();
        same.then_some(()).ok_or(VHEError::Circuit)
    }
}

#[derive(Default)]
struct Part {
    values: BTreeSet<usize>,
    nodes: Vec<usize>,
    /// Destination value, source value and map.
    wires: BTreeMap<usize, (usize, ColumnMap)>,
    exports: BTreeSet<usize>,
}

/// Connects the typed circuits of a run in dependency order.
pub(crate) fn partition(graph: RunGraph) -> TracedChain {
    let ids: BTreeSet<_> = graph.blocks.iter().chain(&graph.events).copied().collect();
    let ids: BTreeMap<_, _> = ids.into_iter().enumerate().map(|(i, id)| (id, i)).collect();
    let mut parts = (0..ids.len()).map(|_| Part::default()).collect::<Vec<_>>();
    let home = |v: usize| ids[&graph.blocks[v]];
    let mut owner = vec![None; graph.values.len()];
    let mut shared = HashMap::new();
    let mut counts = HashMap::new();
    for (i, operand) in graph.operands.iter().enumerate() {
        owner[operand.start..operand.start + operand.cols].fill(Some(i));
        if matches!(operand.role, Role::Key | Role::Secret | Role::Constant) {
            let count = counts.entry(operand.role).or_insert(0usize);
            shared.insert(i, *count);
            *count += 1;
        }
    }
    for v in 0..graph.values.len() {
        parts[home(v)].values.insert(v);
    }
    for &(from, to, map) in &graph.maps {
        parts[home(from)].exports.insert(from);
        parts[home(to)].wires.insert(to, (from, map));
    }
    let mut products = Vec::new();
    let mut next = vec![0; parts.len()];
    for (i, node) in graph.nodes.iter().enumerate() {
        let factors = || {
            node.terms.iter().flat_map(|t| {
                t.factors
                    .iter()
                    .flat_map(|f| iter::once(f.value).chain(f.rotate_by.map(|(v, _)| v)))
            })
        };
        let block = node
            .out
            .value()
            .map(home)
            .unwrap_or_else(|| factors().map(home).max().unwrap());
        parts[block].nodes.push(i);
        if node.has_product() {
            products.push(next[block]);
            next[block] += 1;
        }
        for v in factors().filter(|&v| home(v) != block) {
            if let Some(o) = owner[v].filter(|o| shared.contains_key(o)) {
                let op = graph.operands[o];
                parts[block].values.extend(op.start..op.start + op.cols);
            } else {
                parts[block].values.insert(v);
                parts[block].wires.insert(v, (v, ColumnMap::Identity));
                parts[home(v)].exports.insert(v);
            }
        }
    }

    let mut distinct = HashMap::new();
    let mut blocks = Vec::new();
    let mut local = Vec::new();
    let mut exported = HashMap::new();
    let mut plans = vec![ReplayPlan::default(); parts.len()];
    for (&BlockId { ring, .. }, &block) in &ids {
        let part = &parts[block];
        let index: HashMap<_, _> = part.values.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
        let mut values = part.values.iter().map(|&v| graph.values[v]).collect::<Vec<_>>();
        let mut operands = Vec::<CircuitOperand>::new();
        let mut descriptor = CircuitChainBlock::new(block, Vec::new());
        let mut external = Vec::new();
        let mut last = None;
        let mut anchors = 0;
        for &v in &part.values {
            let pos = index[&v];
            let imported = home(v) != block && part.wires.contains_key(&v);
            let op = owner[v];
            let role = if imported {
                Some(Role::Input)
            } else {
                op.map(|o| graph.operands[o].role)
                    .or_else(|| part.exports.contains(&v).then_some(Role::Output))
            };
            if let Some(role) = role {
                if imported || graph.values[v].kind == Kind::Internal {
                    values[pos].kind = Kind::Public;
                }
                let group = (role, op, imported);
                if op.is_some() && last == Some(group) {
                    operands.last_mut().unwrap().cols += 1;
                } else {
                    operands.push(CircuitOperand {
                        role,
                        start: pos,
                        cols: 1,
                    });
                    if let Some(name) = op.and_then(|o| shared.get(&o)).copied() {
                        match role {
                            Role::Key => descriptor.keys.push(name),
                            Role::Secret => descriptor.secrets.push(name),
                            Role::Constant => descriptor.constants.push(name),
                            _ => unreachable!(),
                        }
                    }
                    if matches!(values[pos].kind, Kind::Anchored { .. }) {
                        anchors += 1;
                    }
                }
                if let Kind::Anchored { col, .. } = values[pos].kind {
                    values[pos].kind = Kind::Anchored {
                        anchor: anchors - 1,
                        col,
                    };
                }
                if part.exports.contains(&v)
                    && graph.values[v].kind == Kind::Public
                    && op.is_some()
                    && !part.wires.contains_key(&v)
                {
                    external.push(pos);
                }
                last = Some(group);
            } else {
                last = None;
            }
        }
        let mut nodes: Vec<_> = part
            .nodes
            .iter()
            .map(|&i| {
                let mut node: CircuitNode = graph.nodes[i].clone();
                for f in node.terms.iter_mut().flat_map(|t| &mut t.factors) {
                    f.value = index[&f.value];
                    f.rotate_by = f.rotate_by.map(|(v, i)| (index[&v], i));
                }
                node.out = match node.out {
                    CircuitOutput::Value(v) => CircuitOutput::Value(index[&v]),
                    CircuitOutput::Limbs(v) => CircuitOutput::Limbs(index[&v]),
                    CircuitOutput::Digits(v) => CircuitOutput::Digits(index[&v]),
                    CircuitOutput::Zero => CircuitOutput::Zero,
                };
                node
            })
            .collect();
        for &v in &part.exports {
            let from = index[&v];
            let mut endpoint = from;
            if values[from].kind != Kind::Public {
                endpoint = values.len();
                values.push(CircuitValue {
                    layout: values[from].layout,
                    kind: Kind::Public,
                });
                operands.push(CircuitOperand {
                    role: Role::Output,
                    start: endpoint,
                    cols: 1,
                });
                nodes.push(CircuitNode {
                    terms: vec![CircuitTerm {
                        coeff: 1,
                        shift: 0,
                        rotate: 0,
                        factors: vec![CircuitFactor::new(from)],
                    }],
                    k: 0,
                    out: CircuitOutput::Limbs(endpoint),
                });
                plans[block].copies.push((endpoint, from));
            }
            exported.insert(v, endpoint);
        }
        let assertions = part
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| Some((i, *graph.assertion_degrees.get(node)?)));
        let masks = graph.masks.iter().filter(|mask| home(mask.value) == block);
        let masks = masks
            .map(|mask| CircuitMask {
                value: index[&mask.value],
                k: mask.k,
            })
            .collect();
        let circuit: RingCircuit = if ring == Standard::WIRE_TAG {
            ByRing::Standard(Circuit::with_assertion_degrees(values, operands, nodes, assertions).with_masks(masks))
        } else {
            ByRing::Invariant(Circuit::with_assertion_degrees(values, operands, nodes, assertions).with_masks(masks))
        };
        let next = distinct.len();
        descriptor.circuit = *distinct.entry(circuit).or_insert(next);
        for (&to, &(from, map)) in &part.wires {
            descriptor = descriptor.mapped(
                CircuitWire {
                    block: home(from),
                    from: exported[&from],
                    to: index[&to],
                },
                map,
            );
        }
        blocks.push(descriptor.external_inputs(external));
        local.push(index);
    }
    let locations: Vec<_> = (0..graph.values.len()).map(|v| (home(v), local[home(v)][&v])).collect();
    let mut secrets = HashMap::new();
    let operands = graph.operands.iter().filter(|op| op.role == Role::Secret);
    for (op, dist) in operands.zip(graph.secrets) {
        if let Some(dist) = dist {
            for &place in &locations[op.start..op.start + op.cols] {
                secrets.insert(place, SecretColumn { dist, draw: None });
            }
        }
    }
    let mut order = Vec::new();
    let mut retained = HashSet::new();
    for ((mut event, id), available) in graph.replay.events.into_iter().zip(graph.events).zip(graph.available) {
        let block = ids[&id];
        event.product = event.product.map(|p| products[p]);
        let export = available.filter(|&v| parts[block].exports.contains(&v) && graph.values[v].kind != Kind::Public);
        event.value = event
            .value
            .or(export)
            .filter(|&v| match event.kind {
                ColumnEvent::Encoded { .. } | ColumnEvent::Uniform { .. } => true,
                ColumnEvent::MapInput(_) if graph.values[v].kind == Kind::Public => false,
                _ => retained.insert(v),
            })
            .map(|v| local[block][&v]);
        if let (ColumnEvent::Secret(_), Some(value)) = (event.kind, event.value) {
            secrets.get_mut(&(block, value)).unwrap().draw = Some(plans[block].events.len());
        }
        plans[block].events.push(event);
        order.push(block);
    }
    let mut circuits: Vec<_> = distinct.into_iter().collect();
    circuits.sort_unstable_by_key(|(_, index)| *index);
    let circuits = circuits.into_iter().map(|(circuit, _)| circuit).collect();
    TracedChain {
        chain: CircuitChain::new(circuits, blocks),
        replay: ChainReplayPlan { plans, order },
        operands: graph.operands,
        locations,
        constants: graph.constants,
        secrets,
    }
}
