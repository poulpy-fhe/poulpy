//! Check the full witness schedule before allocating its storage.

use super::{ChainReplayPlan, ReplayEvent, ReplayPlan};
use crate::capture::{ColumnEvent, ColumnMap, RoundingShape};
use crate::derived::can_derive;
use crate::layouts::{ByRing, Circuit, CircuitOperandRole, CircuitOutput, CircuitValueKind, MixedChain, Rounding};
use poulpy_hal::layouts::{EncodedRole, MAX_RING_DEGREE, Ring};
use std::{collections::BTreeSet, mem::replace};

impl ReplayEvent {
    pub(crate) fn declaration(&self) -> bool {
        matches!(self.kind, ColumnEvent::Encoded { .. })
            || matches!(self.kind, ColumnEvent::Uniform { .. }) && self.value.is_some()
    }

    fn valid_declaration<Rg: Ring>(&self, c: &Circuit<Rg>) -> bool {
        let (role, base2k) = match self.kind {
            ColumnEvent::Encoded { role, base2k } => (
                match role {
                    EncodedRole::Constant => CircuitOperandRole::Constant,
                    EncodedRole::Plaintext => CircuitOperandRole::Plaintext,
                },
                base2k,
            ),
            ColumnEvent::Uniform { base2k, k } => {
                if !(1..=62).contains(&base2k) || k == 0 || k.div_ceil(base2k) > self.size {
                    return false;
                }
                if self.value.is_none() {
                    return true;
                }
                (CircuitOperandRole::Plaintext, base2k)
            }
            _ => return false,
        };
        let Some(i) = self.value else { return false };
        self.ring == Rg::WIRE_TAG
            && self.product.is_none()
            && c.values().get(i).is_some_and(|v| {
                v.kind == CircuitValueKind::Public && (v.layout.n, v.layout.size, v.layout.base2k) == (self.n, self.size, base2k)
            })
            && c.operands()
                .iter()
                .any(|op| op.role == role && (op.start..op.start + op.cols).contains(&i))
    }
}

pub(super) fn check_sample<Rg: Ring>(c: &Circuit<Rg>, i: usize, shape: (usize, usize), base2k: usize, k: usize, eta: usize) {
    let v = c.values()[i];
    assert!(
        (v.layout.n, v.layout.size) == shape
            && v.layout.base2k == base2k
            && matches!(v.kind, CircuitValueKind::Sampled { k: bits, eta: a, .. } if bits == k && a == eta),
        "wrong replay sample"
    );
}

pub(super) fn check_product<Rg: Ring>(c: &Circuit<Rg>, i: usize, kept: Rounding, s: &RoundingShape) {
    let node = &c.nodes()[i];
    assert!(
        c.node_degree(i) == s.n
            && node.k == s.res_k
            && node.out.value().is_none_or(|v| {
                let l = c.values()[v].layout;
                l.n == s.n && l.size == s.res_size && l.base2k == s.res_base2k
            }),
        "wrong replay rounding target"
    );
    let (base2k, extent) = c.accumulator_extent(i).expect("missing product accumulator");
    let b = base2k as i64;
    let offset = i128::from(s.res_offset.div_euclid(b));
    assert!(
        base2k == s.a_base2k
            && (extent <= 0 || s.a_size as i128 >= extent + offset)
            // At offset zero the logical limbs already include each term's residual bit shift.
            // A shifted raw column must align every term and can omit only leading zeros.
            && (s.res_offset == 0 || node.terms.iter().all(|t| {
                let logical = t.factors.len() as i128 - 1 - i128::from(t.shift.div_euclid(b));
                offset + logical.max(0) >= 0 && t.shift.rem_euclid(b) == s.res_offset.rem_euclid(b)
            })),
        "wrong raw replay accumulator"
    );
    if kept == Rounding::Carry {
        let q = c.quotient(i).expect("missing replay quotient");
        assert!(q.n == s.n && q.base2k == s.res_base2k, "wrong replay quotient layout");
    }
}

fn check_inclusion(input: &ReplayEvent, output: &ReplayEvent) {
    let map = if input.n == output.n {
        ColumnMap::Identity
    } else {
        ColumnMap::SwitchDegree
    };
    assert!(
        input.kind == ColumnEvent::MapInput(map)
            && output.kind == ColumnEvent::MapOutput(map)
            && input.value.is_none()
            && output.value.is_none()
            && map.applies((input.ring, input.n), (output.ring, output.n))
            && output.n.is_multiple_of(input.n),
        "invalid local replay inclusion"
    );
}

impl ReplayPlan {
    pub(crate) fn validate<Rg: Ring>(&self, c: &Circuit<Rg>, kept: Rounding, manual: &[usize]) {
        self.validate_events(c, kept, manual);
        self.validate_local_maps();
    }

    pub(super) fn validate_local_maps(&self) {
        let mut events = self.events.iter();
        while let Some(event) = events.next() {
            match event.kind {
                ColumnEvent::MapInput(_) => check_inclusion(event, events.next().expect("missing replay map destination")),
                ColumnEvent::MapOutput(_) => panic!("unexpected replay map destination"),
                _ => {}
            }
        }
    }

    // A chain pairs map boundaries in global execution order, across block schedules.
    fn validate_events<Rg: Ring>(&self, c: &Circuit<Rg>, kept: Rounding, manual: &[usize]) {
        let values = c.values();
        let products = c.products();
        let mut sample = c.sampled().into_iter();
        let mut next = 0;
        let mut declared = BTreeSet::new();
        let mut saved = vec![false; values.len()];
        let mut writers = vec![None; values.len()];
        for (i, node) in c.nodes().iter().enumerate() {
            if let Some(v) = node.out.value() {
                writers[v] = Some(i);
            }
        }
        let mut previous = None;
        let mut decomposition: Option<&ReplayEvent> = None;
        for e in &self.events {
            assert!(
                decomposition.is_none() || matches!(e.kind, ColumnEvent::Digits { .. }),
                "invalid replay digit decomposition"
            );
            assert!(
                e.ring == Rg::WIRE_TAG && e.n.is_power_of_two() && e.n <= MAX_RING_DEGREE as usize && e.size > 0,
                "invalid replay event layout"
            );
            let target = e.value.map(|v| {
                let value = values.get(v).expect("unknown replay value");
                assert!(
                    value.layout.n == e.n && value.layout.size == e.size,
                    "wrong replay target layout"
                );
                if e.declaration() {
                    assert!(declared.insert(v), "duplicate replay declaration");
                } else {
                    assert!(!replace(&mut saved[v], true), "duplicate retained column");
                }
                (v, value)
            });
            assert!(
                e.product.is_none() || matches!(e.kind, ColumnEvent::Round(_)),
                "only wide roundings supply products"
            );
            match e.kind {
                ColumnEvent::Round(s) | ColumnEvent::Normalize(s) => {
                    assert!(
                        s.n == e.n
                            && s.res_size == e.size
                            && s.a_size > 0
                            && (1..=62).contains(&s.a_base2k)
                            && (1..=62).contains(&s.res_base2k)
                            && s.res_size.checked_mul(s.res_base2k).is_some_and(|bits| s.res_k <= bits)
                            && s.a_size.checked_mul(s.a_base2k).is_some(),
                        "invalid replay rounding layout"
                    );
                    let index = if let Some(product) = e.product {
                        assert!(product == next && next < products.len(), "wrong replay product order");
                        next += 1;
                        let i = products[product];
                        check_product(c, i, kept, &s);
                        Some(i)
                    } else {
                        e.value.and_then(|v| writers[v])
                    };
                    assert!(e.value.is_none() || index.is_some(), "rounding target has no writer");
                    if let Some(i) = index {
                        let node = &c.nodes()[i];
                        // A linear term starts at raw limb j when its shift is offset - j * radix.
                        // Windows reindex their first limb to zero. Leading and trailing padding are legal.
                        let compatible = e.product.is_some()
                            || node.terms.iter().all(|term| {
                                let [f] = term.factors.as_slice() else { return false };
                                let layout = values[f.value].layout;
                                let radix = layout.base2k;
                                let size = f.limbs.map_or(layout.size, |l| l.size);
                                if radix != s.a_base2k {
                                    // Only a narrow scalar view can change weight without changing storage.
                                    return matches!(e.kind, ColumnEvent::Normalize(_))
                                        && s.a_size == 1
                                        && size == 1
                                        && s.res_offset.checked_add(radix as i64 - s.a_base2k as i64) == Some(term.shift);
                                }
                                let gap = i128::from(s.res_offset) - i128::from(term.shift);
                                gap >= 0 && gap % radix as i128 == 0 && gap / radix as i128 + size as i128 <= s.a_size as i128
                            });
                        assert!(
                            node.has_product() == e.product.is_some()
                                && node.k == s.res_k
                                && e.value.is_none_or(|v| node.out.value() == Some(v))
                                && matches!(node.out, CircuitOutput::Value(_) | CircuitOutput::Zero)
                                && node.out.value().is_none_or(|v| {
                                    let l = values[v].layout;
                                    l.n == e.n && l.size == e.size && l.base2k == s.res_base2k
                                })
                                && compatible,
                            "wrong replay rounding target"
                        );
                        assert!(previous.is_none_or(|j| j < i), "misordered replay roundings");
                        previous = Some(i);
                    }
                }
                ColumnEvent::Sample { base2k, k, eta } => {
                    let i = sample.next().expect("unexpected replay sample");
                    assert!(e.value.is_none_or(|j| i == j), "wrong replay sample");
                    check_sample(c, i, (e.n, e.size), base2k, k, eta);
                }
                ColumnEvent::Uniform { .. } | ColumnEvent::Encoded { .. } => {
                    assert!(e.valid_declaration(c), "invalid replay declaration");
                }
                ColumnEvent::Ternary => {
                    let (_, v) = target.expect("missing private scalar");
                    assert!(
                        e.size == 1
                            && v.layout.base2k >= 2
                            && v.kind
                                == CircuitValueKind::Private {
                                    k: v.layout.base2k,
                                    bound: Some(1)
                                },
                        "invalid ternary scalar"
                    );
                }
                ColumnEvent::Private { base2k, k } => {
                    let (_, v) = target.expect("missing private operand");
                    assert!(
                        v.layout.base2k == base2k && matches!(v.kind, CircuitValueKind::Private { k: bits, .. } if bits == k),
                        "wrong private operand"
                    );
                }
                ColumnEvent::Digits { base2k, k } => {
                    let input = decomposition.take().expect("missing replay decomposition input");
                    assert!(
                        input.kind == ColumnEvent::DecomposeInput { base2k, k }
                            && input.n == e.n
                            && (1..=62).contains(&base2k)
                            && k > 0
                            && e.size.is_multiple_of(k.div_ceil(base2k)),
                        "invalid replay digit decomposition"
                    );
                    if let Some((v, value)) = target {
                        let node = &c.nodes()[writers[v].expect("missing replay column writer")];
                        assert!(
                            value.layout.base2k == base2k && node.out == CircuitOutput::Digits(v) && k == node.k,
                            "wrong replay column kind"
                        );
                        // A digit node reads one column or window. A temporary may have trailing
                        // zero padding. A named input retains the whole column that was read.
                        let factor = &node.terms[0].factors[0];
                        let size = factor.limbs.map_or(values[factor.value].layout.size, |l| l.size);
                        assert!(
                            input.size >= size && input.value.is_none_or(|i| i == factor.value && input.size == size),
                            "wrong replay decomposition source"
                        );
                    }
                }
                ColumnEvent::Limbs { base2k } | ColumnEvent::DecomposeInput { base2k, .. } => {
                    if matches!(e.kind, ColumnEvent::DecomposeInput { .. }) {
                        decomposition = Some(e);
                    }
                    if let Some((v, value)) = target {
                        let node = &c.nodes()[writers[v].expect("missing replay column writer")];
                        assert!(
                            value.layout.base2k == base2k
                                && (node.out == CircuitOutput::Limbs(v)
                                    || (matches!(e.kind, ColumnEvent::Limbs { .. })
                                        && node.out == CircuitOutput::Value(v)
                                        && !node.has_product()
                                        && node.k == base2k
                                        && e.size == 1)),
                            "wrong replay column kind"
                        );
                    }
                }
                ColumnEvent::MapInput(_) | ColumnEvent::MapOutput(_) => {}
            }
        }
        assert!(
            decomposition.is_none() && next == products.len() && sample.next().is_none(),
            "incomplete replay coverage"
        );
        let mut supplied = BTreeSet::new();
        for &v in manual {
            assert!(
                values.get(v).is_some_and(|value| value.kind == CircuitValueKind::Internal)
                    && !saved[v]
                    && supplied.insert(v)
                    && writers[v].is_some_and(|i| !c.nodes()[i].has_product()),
                "invalid manual replay value"
            );
        }
        for (v, value) in values.iter().enumerate() {
            if value.kind == CircuitValueKind::Internal && !saved[v] {
                let i = writers[v].expect("internal value has no writer");
                assert!(
                    supplied.contains(&v) || can_derive(c, &products, i),
                    "replay omits an internal witness"
                );
            }
        }
        let mut copied = vec![false; values.len()];
        for &(to, from) in &self.copies {
            assert!(to < values.len() && from < values.len(), "unknown replay copy endpoint");
            let node = &c.nodes()[writers[to].expect("copy has no writer")];
            let reads_whole_source = matches!(
                node.terms.as_slice(),
                [t] if t.shift == 0 && t.column().is_some_and(|f| f.value == from && f.limbs.is_none())
            );
            assert!(
                !replace(&mut copied[to], true)
                    && values[to].kind == CircuitValueKind::Public
                    && values[to].layout == values[from].layout
                    && (saved[from] || matches!(values[from].kind, CircuitValueKind::Private { .. }))
                    && !saved[to]
                    && node.out == CircuitOutput::Limbs(to)
                    && reads_whole_source,
                "invalid replay copy source"
            );
        }
    }
}

impl ChainReplayPlan {
    /// Resolve aliases before running an encoder or allocating a replay trace.
    pub(crate) fn valid_declarations(
        &self,
        chain: &MixedChain,
        slots: &[Vec<Option<usize>>],
        declared: &mut [bool],
        max_degree: usize,
    ) -> bool {
        declared.fill(false);
        self.plans.len() == chain.blocks().len()
            && self.plans.iter().enumerate().all(|(i, plan)| {
                plan.events.iter().filter(|e| e.declaration()).all(|e| {
                    let valid = match chain.circuit(i) {
                        ByRing::Standard(c) => e.valid_declaration(c),
                        ByRing::Invariant(c) => e.valid_declaration(c),
                    };
                    valid
                        && e.n <= max_degree
                        && e.value
                            .and_then(|v| slots[i][v])
                            .is_some_and(|slot| !replace(&mut declared[slot], true))
                })
            })
    }

    pub(crate) fn validate(&self, chain: &MixedChain, kept: Rounding, manual: Option<&[&[usize]]>) {
        assert!(
            manual.is_none_or(|lists| lists.len() == self.plans.len()),
            "wrong manual replay block count"
        );
        assert!(self.plans.len() == chain.blocks().len(), "wrong replay block count");
        for (i, plan) in self.plans.iter().enumerate() {
            let values = manual.map_or(&[][..], |lists| lists[i]);
            match chain.circuit(i) {
                ByRing::Standard(c) => plan.validate_events(c, kept, values),
                ByRing::Invariant(c) => plan.validate_events(c, kept, values),
            }
        }
        let mut declared = Vec::new();
        let slots = chain.binding_slots(|_, _| declared.push(false));
        assert!(
            self.valid_declarations(chain, &slots, &mut declared, MAX_RING_DEGREE as usize),
            "invalid chain replay declarations"
        );
        let mut next = vec![0; self.plans.len()];
        let mut mapping: Option<(usize, &ReplayEvent)> = None;
        let mut destinations = BTreeSet::new();
        for &block in &self.order {
            let i = next.get_mut(block).expect("unknown replay block");
            let event = self.plans[block].events.get(*i).expect("unexpected routed event");
            *i += 1;
            if let Some((source, input)) = mapping.take() {
                if source == block {
                    check_inclusion(input, event);
                    continue;
                }
                let ColumnEvent::MapInput(map) = input.kind else {
                    unreachable!()
                };
                let v = event.value.expect("missing mapped replay destination");
                assert!(
                    event.kind == ColumnEvent::MapOutput(map)
                        && destinations.insert((block, v))
                        && chain.blocks()[block].incoming().any(|(wire, m)| {
                            let l = chain.circuit(wire.block).values()[wire.from].layout;
                            wire.to == v
                                && wire.block == source
                                && m == map
                                && l.n == input.n
                                && l.size == input.size
                                && input
                                    .value
                                    .is_none_or(|s| s == wire.from || self.plans[wire.block].copies.contains(&(wire.from, s)))
                        }),
                    "wrong replay map route"
                );
            } else if let ColumnEvent::MapInput(_) = event.kind {
                mapping = Some((block, event));
            } else {
                assert!(
                    !matches!(event.kind, ColumnEvent::MapOutput(_)),
                    "unexpected replay map destination"
                );
            }
        }
        assert!(
            mapping.is_none() && self.plans.iter().zip(next).all(|(p, i)| i == p.events.len()),
            "incomplete replay routing"
        );
        for (block, b) in chain.blocks().iter().enumerate() {
            for (wire, map) in b.incoming() {
                assert!(
                    map == ColumnMap::Identity || destinations.contains(&(block, wire.to)),
                    "missing mapped replay endpoint"
                );
            }
        }
    }
}
