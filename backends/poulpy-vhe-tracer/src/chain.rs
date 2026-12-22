//! Partitions a symbolic computation at its coefficient maps.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    iter,
};

use crate::{
    Output, Tracer,
    backend::take,
    state::{BlockId, RunGraph},
};
use poulpy_hal::layouts::{Module, Ring, Standard};
use poulpy_vhe::{
    capture::{ChainReplayPlan, ColumnEvent, ColumnMap, ReplayPlan},
    layouts::{
        ByRing, Circuit, CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOperand, CircuitOperandRole as Role,
        CircuitOutput, CircuitTerm, CircuitValue, CircuitValueKind as Kind, CircuitWire, MixedChain, RingCircuit,
    },
};

/// A mixed-ring statement, its replay schedule, and the block-local indices of the operands.
pub struct TracedChain {
    /// The statement: a block per ring and level of coefficient maps. Its circuits list no masks, so the verifier
    /// binds the uniform columns it regenerates with [`bind_encodings`](poulpy_vhe::capture::bind_encodings).
    pub chain: MixedChain,
    /// What a numeric run reports, in order, and where each block keeps it.
    pub replay: ChainReplayPlan,
    /// The operands of the whole run, over its values: the declared ones and what each map writes, in the order of
    /// the run, the masks that are no output, the noise, then the outputs.
    pub operands: Vec<CircuitOperand>,
    /// Per value of the run, the block that owns it and its index there. Another block that reads a key, a constant
    /// or a secret key names the operand in its descriptor.
    pub locations: Vec<(usize, usize)>,
}

/// Ends the run and connects its typed circuits in dependency order.
pub fn end_chain(module: &Module<Tracer>, outputs: &[Output]) -> TracedChain {
    partition(take(module).finish(outputs))
}

#[derive(Default)]
struct Part {
    values: BTreeSet<usize>,
    nodes: Vec<usize>,
    /// Destination value, source value and map.
    wires: BTreeMap<usize, (usize, ColumnMap)>,
    exports: BTreeSet<usize>,
}

fn partition(graph: RunGraph) -> TracedChain {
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
        let circuit: RingCircuit = if ring == Standard::WIRE_TAG {
            ByRing::Standard(Circuit::with_assertion_degrees(values, operands, nodes, assertions))
        } else {
            ByRing::Invariant(Circuit::with_assertion_degrees(values, operands, nodes, assertions))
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
        plans[block].events.push(event);
        order.push(block);
    }
    let locations = (0..graph.values.len()).map(|v| (home(v), local[home(v)][&v])).collect();
    let mut circuits: Vec<_> = distinct.into_iter().collect();
    circuits.sort_unstable_by_key(|(_, index)| *index);
    let circuits = circuits.into_iter().map(|(circuit, _)| circuit).collect();
    TracedChain {
        chain: MixedChain::new(circuits, blocks),
        replay: ChainReplayPlan { plans, order },
        operands: graph.operands,
        locations,
    }
}
