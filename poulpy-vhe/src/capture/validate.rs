//! Check the full witness schedule before allocating its storage.

use super::{ChainReplayPlan, ReplayEvent, ReplayPlan};
use crate::capture::{ColumnEvent, ColumnMap, RoundingShape};
use crate::derived::can_derive;
use crate::layouts::{
    AnchorLaw, ByRing, Circuit, CircuitChain, CircuitOperandRole, CircuitOutput, CircuitValueKind, Rounding,
    validation::validate_anchor_law,
};
use poulpy_hal::{
    layouts::{EncodedRole, MAX_RING_DEGREE, Ring},
    sampling::Distribution,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    mem::replace,
    panic::panic_any,
};

/// A structural error in a replay schedule. The message is static. The optional
/// indices refer only to public schedule and circuit metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplayPlanError {
    event: Option<usize>,
    value: Option<usize>,
    message: &'static str,
}

impl ReplayPlanError {
    pub(super) fn invalid_block() -> Self {
        Self::for_value(None, "unknown replay block")
    }

    pub(super) fn invalid_ring() -> Self {
        Self::for_value(None, "the replay block is of another ring")
    }

    fn at_event(index: usize, event: &ReplayEvent, message: &'static str) -> Self {
        Self {
            event: Some(index),
            value: event.value,
            message,
        }
    }

    fn for_value(value: Option<usize>, message: &'static str) -> Self {
        Self {
            event: None,
            value,
            message,
        }
    }

    /// Zero-based index in [`ReplayPlan::events`] when one event failed a check.
    pub fn event(&self) -> Option<usize> {
        self.event
    }

    /// Circuit value named by the event, or the value implicated in a coverage,
    /// manual input or copy error. An out-of-range index is returned as supplied.
    pub fn value(&self) -> Option<usize> {
        self.value
    }

    /// Static diagnostic suitable for reporting independently of the indices.
    pub fn message(&self) -> &'static str {
        self.message
    }
}

impl fmt::Display for ReplayPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message)
    }
}

impl std::error::Error for ReplayPlanError {}

fn require(valid: bool, message: &'static str) -> Result<(), &'static str> {
    valid.then_some(()).ok_or(message)
}

impl ReplayEvent {
    pub(crate) fn declaration(&self) -> bool {
        matches!(self.kind, ColumnEvent::Encoded { .. })
            || matches!(self.kind, ColumnEvent::Uniform { .. }) && self.value.is_some()
    }

    fn valid_declaration<Rg: Ring>(&self, c: &Circuit<Rg>) -> bool {
        use CircuitOperandRole::{Constant, Plaintext};
        // A computation can fix the plaintexts it encodes, which are then constants of its circuit.
        let (roles, base2k): (&[CircuitOperandRole], usize) = match self.kind {
            ColumnEvent::Encoded { role, base2k } => (
                match role {
                    EncodedRole::Constant => &[Constant],
                    EncodedRole::Plaintext => &[Plaintext, Constant],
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
                (&[Plaintext], base2k)
            }
            _ => return false,
        };
        let Some(i) = self.value else { return false };
        self.ring == Rg::WIRE_TAG
            && self.product.is_none()
            && c.values().get(i).is_some_and(|v| {
                (v.layout.n, v.layout.size, v.layout.base2k) == (self.n, self.size, base2k)
                    && c.operands()
                        .iter()
                        .find(|op| (op.start..op.start + op.cols).contains(&i))
                        .is_some_and(|op| {
                            let held = match v.kind {
                                CircuitValueKind::Public => true,
                                CircuitValueKind::Anchored { .. } => op.role == Constant,
                                _ => false,
                            };
                            held && roles.contains(&op.role)
                        })
            })
    }
}

pub(super) fn check_sample<Rg: Ring>(c: &Circuit<Rg>, i: usize, shape: (usize, usize), base2k: usize, k: usize, eta: usize) {
    sample_layout(c, i, shape, base2k, k, eta).unwrap_or_else(|message| panic_any(message));
}

fn sample_layout<Rg: Ring>(
    c: &Circuit<Rg>,
    i: usize,
    shape: (usize, usize),
    base2k: usize,
    k: usize,
    eta: usize,
) -> Result<(), &'static str> {
    let v = c.values()[i];
    require(
        (v.layout.n, v.layout.size) == shape
            && v.layout.base2k == base2k
            && matches!(v.kind, CircuitValueKind::Sampled { k: bits, eta: a, .. } if bits == k && a == eta),
        "wrong sample",
    )
}

pub(super) fn check_product<Rg: Ring>(c: &Circuit<Rg>, i: usize, kept: Rounding, s: &RoundingShape) {
    product_layout(c, i, kept, s).unwrap_or_else(|message| panic_any(message));
}

fn product_layout<Rg: Ring>(c: &Circuit<Rg>, i: usize, kept: Rounding, s: &RoundingShape) -> Result<(), &'static str> {
    let node = &c.nodes()[i];
    require(
        c.node_degree(i) == s.n
            && node.k == s.res_k
            && node.out.value().is_none_or(|v| {
                let l = c.values()[v].layout;
                l.n == s.n && l.size == s.res_size && l.base2k == s.res_base2k
            }),
        "wrong rounding target",
    )?;
    let (base2k, extent) = c.accumulator_extent(i).ok_or("missing product accumulator")?;
    let b = base2k as i64;
    let offset = i128::from(s.res_offset.div_euclid(b));
    require(
        base2k == s.a_base2k
            && (extent <= 0 || s.a_size as i128 >= extent + offset)
            // At offset zero the logical limbs already include each term's residual bit shift.
            // A shifted raw column must align every term and can omit only leading zeros.
            && (s.res_offset == 0 || node.terms.iter().all(|t| {
                let logical = t.factors.len() as i128 - 1 - i128::from(t.shift.div_euclid(b));
                offset + logical.max(0) >= 0 && t.shift.rem_euclid(b) == s.res_offset.rem_euclid(b)
            })),
        "wrong raw accumulator",
    )?;
    if kept == Rounding::Carry {
        let q = c.quotient(i).ok_or("missing product quotient")?;
        require(q.n == s.n && q.base2k == s.res_base2k, "wrong quotient layout")?;
    }
    Ok(())
}

fn check_inclusion(input: &ReplayEvent, output: &ReplayEvent) -> Result<(), &'static str> {
    let map = if input.n == output.n {
        ColumnMap::Identity
    } else {
        ColumnMap::SwitchDegree
    };
    require(
        input.kind == ColumnEvent::MapInput(map)
            && output.kind == ColumnEvent::MapOutput(map)
            && input.value.is_none()
            && output.value.is_none()
            && map.applies((input.ring, input.n), (output.ring, output.n))
            && output.n.is_multiple_of(input.n),
        "invalid local replay inclusion",
    )
}

impl ReplayPlan {
    pub(super) fn check<Rg: Ring>(&self, c: &Circuit<Rg>, kept: Rounding, manual: &[usize]) -> Result<(), ReplayPlanError> {
        self.check_events(c, kept, manual)?;
        self.check_local_maps()
    }

    pub(crate) fn validate<Rg: Ring>(&self, c: &Circuit<Rg>, kept: Rounding, manual: &[usize]) {
        self.check(c, kept, manual).unwrap_or_else(|e| panic_any(e.message));
    }

    pub(super) fn validate_local_maps(&self) {
        self.check_local_maps().unwrap_or_else(|e| panic_any(e.message));
    }

    fn check_local_maps(&self) -> Result<(), ReplayPlanError> {
        let mut events = self.events.iter().enumerate();
        while let Some((index, event)) = events.next() {
            match event.kind {
                ColumnEvent::MapInput(_) => {
                    let (i, output) = events
                        .next()
                        .ok_or_else(|| ReplayPlanError::at_event(index, event, "missing replay map destination"))?;
                    check_inclusion(event, output).map_err(|message| ReplayPlanError::at_event(i, output, message))?;
                }
                ColumnEvent::MapOutput(_) => {
                    return Err(ReplayPlanError::at_event(index, event, "unexpected replay map destination"));
                }
                _ => {}
            }
        }
        Ok(())
    }

    // A chain pairs maps and checks the laws of shared secrets across block schedules.
    fn check_events<Rg: Ring>(
        &self,
        c: &Circuit<Rg>,
        kept: Rounding,
        manual: &[usize],
    ) -> Result<BTreeMap<usize, Distribution>, ReplayPlanError> {
        let mut checks = EventChecks::new(c, kept);
        for (index, event) in self.events.iter().enumerate() {
            checks
                .check_event(event)
                .map_err(|message| ReplayPlanError::at_event(index, event, message))?;
        }
        if let Some(input) = checks.decomposition {
            return Err(ReplayPlanError::at_event(
                self.events.len() - 1,
                input,
                "incomplete replay coverage",
            ));
        }
        if let Some(&node) = checks.products.get(checks.next) {
            return Err(ReplayPlanError::for_value(
                c.nodes()[node].out.value(),
                "incomplete replay coverage",
            ));
        }
        if let Some(v) = checks.sample.next() {
            return Err(ReplayPlanError::for_value(Some(v), "incomplete replay coverage"));
        }
        let values = c.values();
        let mut supplied = BTreeSet::new();
        for &v in manual {
            require(
                values.get(v).is_some_and(|value| value.kind == CircuitValueKind::Internal)
                    && !checks.saved[v]
                    && supplied.insert(v)
                    && checks.writers[v].is_some_and(|i| !c.nodes()[i].has_product()),
                "invalid manual replay value",
            )
            .map_err(|message| ReplayPlanError::for_value(Some(v), message))?;
        }
        for (v, value) in values.iter().enumerate() {
            if value.kind == CircuitValueKind::Internal && !checks.saved[v] {
                let i = checks.writers[v].ok_or_else(|| ReplayPlanError::for_value(Some(v), "internal value has no writer"))?;
                if !supplied.contains(&v) && !can_derive(c, &checks.products, i) {
                    return Err(ReplayPlanError::for_value(Some(v), "replay omits an internal witness"));
                }
            }
        }
        let mut copied = vec![false; values.len()];
        for &(to, from) in &self.copies {
            for v in [to, from] {
                if v >= values.len() {
                    return Err(ReplayPlanError::for_value(Some(v), "unknown replay copy endpoint"));
                }
            }
            let writer = checks.writers[to].ok_or_else(|| ReplayPlanError::for_value(Some(to), "copy has no writer"))?;
            let node = &c.nodes()[writer];
            let reads_whole_source = matches!(
                node.terms.as_slice(),
                [t] if t.shift == 0 && t.column().is_some_and(|f| f.value == from && f.limbs.is_none())
            );
            require(
                !replace(&mut copied[to], true)
                    && values[to].kind == CircuitValueKind::Public
                    && values[to].layout == values[from].layout
                    && (checks.saved[from] || matches!(values[from].kind, CircuitValueKind::Private { .. }))
                    && !checks.saved[to]
                    && node.out == CircuitOutput::Limbs(to)
                    && reads_whole_source,
                "invalid replay copy source",
            )
            .map_err(|message| ReplayPlanError::for_value(Some(to), message))?;
        }
        Ok(checks.secrets)
    }
}

// One anchor states one distribution for all of its columns, including across uses of the same secret.
fn record_secret(secrets: &mut BTreeMap<usize, Distribution>, anchor: usize, dist: Distribution) -> Result<(), &'static str> {
    require(
        *secrets.entry(anchor).or_insert(dist) == dist,
        "inconsistent sampled secret distributions",
    )
}

// One pass over a block. Keep the event checks independent of local and routed map pairing.
struct EventChecks<'a, Rg: Ring> {
    circuit: &'a Circuit<Rg>,
    kept: Rounding,
    products: Vec<usize>,
    next: usize,
    sample: std::vec::IntoIter<usize>,
    secrets: BTreeMap<usize, Distribution>,
    declared: BTreeSet<usize>,
    saved: Vec<bool>,
    writers: Vec<Option<usize>>,
    previous: Option<usize>,
    decomposition: Option<&'a ReplayEvent>,
}

impl<'a, Rg: Ring> EventChecks<'a, Rg> {
    fn new(circuit: &'a Circuit<Rg>, kept: Rounding) -> Self {
        let mut writers = vec![None; circuit.values().len()];
        for (i, node) in circuit.nodes().iter().enumerate() {
            if let Some(v) = node.out.value() {
                writers[v] = Some(i);
            }
        }
        Self {
            circuit,
            kept,
            products: circuit.products(),
            next: 0,
            sample: circuit.sampled().into_iter(),
            secrets: BTreeMap::new(),
            declared: BTreeSet::new(),
            saved: vec![false; writers.len()],
            writers,
            previous: None,
            decomposition: None,
        }
    }

    fn check_event(&mut self, e: &'a ReplayEvent) -> Result<(), &'static str> {
        let c = self.circuit;
        let values = c.values();
        require(
            self.decomposition.is_none() || matches!(e.kind, ColumnEvent::Digits { .. }),
            "invalid replay digit decomposition",
        )?;
        require(
            e.ring == Rg::WIRE_TAG && e.n.is_power_of_two() && e.n <= MAX_RING_DEGREE as usize && e.size > 0,
            "invalid replay event layout",
        )?;
        let target = if let Some(v) = e.value {
            let value = values.get(v).ok_or("unknown replay value")?;
            require(
                value.layout.n == e.n && value.layout.size == e.size,
                "wrong replay target layout",
            )?;
            if e.declaration() {
                require(self.declared.insert(v), "duplicate replay declaration")?;
            } else {
                require(!replace(&mut self.saved[v], true), "duplicate retained column")?;
            }
            Some((v, value))
        } else {
            None
        };
        require(
            e.product.is_none() || matches!(e.kind, ColumnEvent::Round(_)),
            "only wide roundings supply products",
        )?;
        match e.kind {
            ColumnEvent::Round(s) | ColumnEvent::Normalize(s) => {
                self.check_rounding(e, &s)?;
            }
            ColumnEvent::Sample { base2k, k, eta } => {
                let i = self.sample.next().ok_or("unexpected replay sample")?;
                require(e.value.is_none_or(|j| i == j), "wrong sample")?;
                sample_layout(c, i, (e.n, e.size), base2k, k, eta)?;
            }
            ColumnEvent::Uniform { .. } | ColumnEvent::Encoded { .. } => {
                require(e.valid_declaration(c), "invalid replay declaration")?;
            }
            ColumnEvent::Ternary => {
                let (_, v) = target.ok_or("missing private scalar")?;
                require(
                    e.size == 1
                        && v.layout.base2k >= 2
                        && v.kind
                            == CircuitValueKind::Private {
                                k: v.layout.base2k,
                                bound: Some(1),
                            },
                    "invalid ternary scalar",
                )?;
            }
            ColumnEvent::Secret(dist) => {
                let (_, value) = target.ok_or("missing sampled secret")?;
                let CircuitValueKind::Anchored { anchor, .. } = value.kind else {
                    return Err("invalid sampled secret");
                };
                require(
                    value.layout.base2k >= 2 && c.anchors()[anchor].role == CircuitOperandRole::Secret,
                    "invalid sampled secret",
                )?;
                validate_anchor_law(AnchorLaw::Secret(dist), &[value.layout])?;
                require(
                    !matches!(dist, Distribution::TernaryProb(_)),
                    "a probabilistic ternary fill is a private scalar",
                )?;
                record_secret(&mut self.secrets, anchor, dist)?;
            }
            ColumnEvent::Private { base2k, k } => {
                let (_, v) = target.ok_or("missing private operand")?;
                require(
                    v.layout.base2k == base2k && matches!(v.kind, CircuitValueKind::Private { k: bits, .. } if bits == k),
                    "wrong private operand",
                )?;
            }
            ColumnEvent::Digits { base2k, k } => {
                let input = self.decomposition.take().ok_or("missing replay decomposition input")?;
                require(
                    input.kind == ColumnEvent::DecomposeInput { base2k, k }
                        && input.n == e.n
                        && (1..=62).contains(&base2k)
                        && k > 0
                        && e.size.is_multiple_of(k.div_ceil(base2k)),
                    "invalid replay digit decomposition",
                )?;
                if let Some((v, value)) = target {
                    let node = &c.nodes()[self.writers[v].ok_or("missing replay column writer")?];
                    require(
                        value.layout.base2k == base2k && node.out == CircuitOutput::Digits(v) && k == node.k,
                        "wrong replay column kind",
                    )?;
                    // A digit node reads one column or window. A temporary may have trailing
                    // zero padding. A named input retains the whole column that was read.
                    let factor = &node.terms[0].factors[0];
                    let size = factor.limbs.map_or(values[factor.value].layout.size, |l| l.size);
                    require(
                        input.size >= size && input.value.is_none_or(|i| i == factor.value && input.size == size),
                        "wrong replay decomposition source",
                    )?;
                }
            }
            ColumnEvent::Limbs { base2k } | ColumnEvent::DecomposeInput { base2k, .. } => {
                if matches!(e.kind, ColumnEvent::DecomposeInput { .. }) {
                    self.decomposition = Some(e);
                }
                if let Some((v, value)) = target {
                    let node = &c.nodes()[self.writers[v].ok_or("missing replay column writer")?];
                    require(
                        value.layout.base2k == base2k
                            && (node.out == CircuitOutput::Limbs(v)
                                || (matches!(e.kind, ColumnEvent::Limbs { .. })
                                    && node.out == CircuitOutput::Value(v)
                                    && !node.has_product()
                                    && node.k == base2k
                                    && e.size == 1)),
                        "wrong replay column kind",
                    )?;
                }
            }
            ColumnEvent::MapInput(_) | ColumnEvent::MapOutput(_) => {}
        }
        Ok(())
    }

    fn check_rounding(&mut self, e: &ReplayEvent, s: &RoundingShape) -> Result<(), &'static str> {
        let c = self.circuit;
        let values = c.values();
        require(
            s.n == e.n
                && s.res_size == e.size
                && s.a_size > 0
                && (1..=62).contains(&s.a_base2k)
                && (1..=62).contains(&s.res_base2k)
                && s.res_size.checked_mul(s.res_base2k).is_some_and(|bits| s.res_k <= bits)
                && s.a_size.checked_mul(s.a_base2k).is_some(),
            "invalid replay rounding layout",
        )?;
        let index = if let Some(product) = e.product {
            require(
                product == self.next && self.next < self.products.len(),
                "wrong replay product order",
            )?;
            self.next += 1;
            let i = self.products[product];
            product_layout(c, i, self.kept, s)?;
            Some(i)
        } else {
            e.value.and_then(|v| self.writers[v])
        };
        require(e.value.is_none() || index.is_some(), "rounding target has no writer")?;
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
                        // A value of one limb is an integer, which raw limb j reads whole at the weight it has there.
                        let below = i128::from(s.res_offset) + radix as i128 - i128::from(term.shift);
                        let limbs = below / s.a_base2k as i128;
                        return size == 1 && below % s.a_base2k as i128 == 0 && (1..=s.a_size as i128).contains(&limbs);
                    }
                    let gap = i128::from(s.res_offset) - i128::from(term.shift);
                    gap >= 0 && gap % radix as i128 == 0 && gap / radix as i128 + size as i128 <= s.a_size as i128
                });
            require(
                node.has_product() == e.product.is_some()
                    && node.k == s.res_k
                    && e.value.is_none_or(|v| node.out.value() == Some(v))
                    && matches!(node.out, CircuitOutput::Value(_) | CircuitOutput::Zero)
                    && node.out.value().is_none_or(|v| {
                        let l = values[v].layout;
                        l.n == e.n && l.size == e.size && l.base2k == s.res_base2k
                    })
                    && compatible,
                "wrong rounding target",
            )?;
            require(self.previous.is_none_or(|j| j < i), "misordered replay roundings")?;
            self.previous = Some(i);
        }
        Ok(())
    }
}

/// Committed constants have no binding slot. Give each column a marker after the public slots,
/// shared by every block that names its anchor.
pub(crate) struct DeclarationMarkers {
    marked: Vec<bool>,
    anchor_starts: Vec<usize>,
}

impl DeclarationMarkers {
    pub(crate) fn new(chain: &CircuitChain, public: usize) -> Self {
        let mut count = public;
        let anchor_starts = chain
            .anchors()
            .iter()
            .map(|operand| {
                let start = count;
                if operand.role == CircuitOperandRole::Constant {
                    count = count
                        .checked_add(operand.layouts.len())
                        .expect("too many declaration markers");
                }
                start
            })
            .collect();
        Self {
            marked: vec![false; count],
            anchor_starts,
        }
    }
}

impl ChainReplayPlan {
    /// Resolve aliases before running an encoder or allocating a replay trace.
    pub(crate) fn valid_declarations(
        &self,
        chain: &CircuitChain,
        slots: &[Vec<Option<usize>>],
        declared: &mut DeclarationMarkers,
        max_degree: usize,
    ) -> bool {
        declared.marked.fill(false);
        self.plans.len() == chain.blocks().len()
            && self.plans.iter().enumerate().all(|(i, plan)| {
                plan.events.iter().filter(|e| e.declaration()).all(|e| {
                    let valid = match chain.circuit(i) {
                        ByRing::Standard(c) => e.valid_declaration(c),
                        ByRing::Invariant(c) => e.valid_declaration(c),
                    };
                    valid
                        && e.n <= max_degree
                        && e.value.is_some_and(|v| {
                            let slot = slots[i][v].or_else(|| {
                                let (anchor, col) = chain.anchored_column(i, v)?;
                                Some(declared.anchor_starts[anchor] + col)
                            });
                            slot.is_some_and(|slot| !replace(&mut declared.marked[slot], true))
                        })
                })
            })
    }

    pub(crate) fn validate(&self, chain: &CircuitChain, kept: Rounding, manual: Option<&[&[usize]]>) {
        assert!(
            manual.is_none_or(|lists| lists.len() == self.plans.len()),
            "wrong manual replay block count"
        );
        assert!(self.plans.len() == chain.blocks().len(), "wrong replay block count");
        let mut secrets = BTreeMap::new();
        for (i, plan) in self.plans.iter().enumerate() {
            let values = manual.map_or(&[][..], |lists| lists[i]);
            let local = match chain.circuit(i) {
                ByRing::Standard(c) => plan.check_events(c, kept, values),
                ByRing::Invariant(c) => plan.check_events(c, kept, values),
            }
            .unwrap_or_else(|e| panic_any(e.message));
            if !local.is_empty() {
                let anchors = chain.block_anchors(i);
                for (anchor, dist) in local {
                    record_secret(&mut secrets, anchors[anchor], dist).unwrap_or_else(|message| panic_any(message));
                }
            }
        }
        let mut public = 0;
        let slots = chain.binding_slots(|_, _| public += 1);
        let mut declared = DeclarationMarkers::new(chain, public);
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
                    check_inclusion(input, event).unwrap_or_else(|message| panic_any(message));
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

#[cfg(test)]
mod tests {
    use super::*;
    use poulpy_hal::layouts::Standard;

    #[test]
    fn test_replay_plan_out_of_range_indices() {
        let c = Circuit::<Standard>::new(vec![], vec![], vec![]);
        let refuse = |events, copies, manual: &[usize]| {
            ReplayPlan { events, copies }
                .prepare(&c, Rounding::Values, manual)
                .unwrap_err()
        };
        let invalid = usize::MAX;
        let event = ReplayEvent {
            kind: ColumnEvent::Limbs { base2k: 8 },
            ring: Standard::WIRE_TAG,
            n: 8,
            size: 1,
            value: None,
            product: None,
        };
        let bad = ReplayEvent {
            value: Some(invalid),
            ..event
        };
        let error = refuse(vec![event, bad], vec![], &[]);
        assert_eq!((error.event(), error.value()), (Some(1), Some(invalid)));
        assert_eq!(error.to_string(), "unknown replay value");
        for error in [refuse(vec![], vec![], &[invalid]), refuse(vec![], vec![(invalid, 0)], &[])] {
            assert_eq!((error.event(), error.value()), (None, Some(invalid)));
        }
    }

    #[test]
    fn test_replay_plan_invalid_shapes() {
        let c = Circuit::<Standard>::new(vec![], vec![], vec![]);
        let event = |kind| ReplayEvent {
            kind,
            ring: Standard::WIRE_TAG,
            n: 8,
            size: 1,
            value: None,
            product: None,
        };
        let shape = RoundingShape {
            n: 8,
            res_size: 1,
            res_k: 8,
            res_offset: i64::MIN,
            res_base2k: 8,
            a_base2k: 8,
            a_size: 2,
            idft: false,
        };
        let input = event(ColumnEvent::DecomposeInput { base2k: 0, k: 8 });
        let digits = event(ColumnEvent::Digits { base2k: 0, k: 8 });
        let overflow = event(ColumnEvent::Round(RoundingShape {
            a_size: usize::MAX,
            ..shape
        }));
        let product = ReplayEvent {
            product: Some(usize::MAX),
            ..event(ColumnEvent::Round(shape))
        };
        let map = event(ColumnEvent::MapInput(ColumnMap::Identity));
        for (events, index, message) in [
            (vec![input, digits], 1, "invalid replay digit decomposition"),
            (vec![input], 0, "incomplete replay coverage"),
            (vec![overflow], 0, "invalid replay rounding layout"),
            (vec![product], 0, "wrong replay product order"),
            (vec![map], 0, "missing replay map destination"),
        ] {
            let plan = ReplayPlan { events, copies: vec![] };
            let error = plan.prepare(&c, Rounding::Carry, &[]).unwrap_err();
            assert_eq!((error.event(), error.value(), error.message()), (Some(index), None, message));
        }
    }
}
