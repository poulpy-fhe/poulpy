use std::{ops::Range, panic::panic_any};

use poulpy_hal::layouts::{Backend, Ring, Standard, VecZnx, vec_znx_alloc_zeroed, vec_znx_backend_ref};

use crate::layouts::{
    CircuitChain, CircuitChainOperand, CircuitOperand, CircuitOperandRole, CircuitValueLayout, validation::column_fits,
};

/// The public values of one block of a chain that a verifier holds: its encrypted inputs, its outputs and the
/// plaintexts the prover does not hide, including external sources forwarded to later blocks.
/// Wire destinations and unexposed computed intermediates are absent.
pub type Instance<BE, Rg = Standard> = CircuitValues<BE, Rg, false>;

/// The evaluation keys and the constants of a chain that are not anchored, which the blocks that name them share and a
/// verifier holds once.
pub type VerifierKeys<BE, Rg = Standard> = CircuitValues<BE, Rg, true>;

/// Public values of a chain on the backend `BE`, one single-column `VecZnx` per value held, as a verifier gives
/// them to [`vhe_verify`](crate::api::VHEVerify::vhe_verify): an [`Instance`] per block, and the [`VerifierKeys`]
/// the blocks share, which are distinct types.
///
/// An instance holds the public inputs and outputs of its block, including external wire sources, declared or forwarded.
/// The chain supplies intermediate wire endpoints. The keys hold the columns of the evaluation
/// keys and of the constants the verifier has no anchor to. A prover holds no such container: it feeds a
/// [`ProverSession`](crate::layouts::ProverSession) the columns it computed, where they are.
///
/// A caller fills and reads them operand by operand, by role: `input`, `plaintext` and `output` on an instance,
/// `key` and `constant` on the keys, each giving the columns of the operand of that index among the operands of
/// the role. For partly wired operands, [`Self::operand_columns`] preserves the original
/// column indices and [`Self::column_mut`] gives access to one held column.
/// A proof system reads them value by value, with [`get`](Self::get) and [`at`](Self::at): the values of
/// an instance are those of the circuit of its block, and the values of the keys the columns of the keys of the
/// chain then of its constants, in order, as [`CircuitChain::shared_columns`] counts them, an anchored one absent.
pub struct CircuitValues<BE: Backend, Rg: Ring, const SHARED: bool> {
    // All columns of an operand have the same layout. VecZnx alone does not record their radix.
    operands: Vec<(CircuitOperand, CircuitValueLayout)>,
    /// Per value, its index in `values`, `None` when absent.
    slots: Vec<Option<usize>>,
    /// The values held, in order.
    values: Vec<VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>>,
}

impl<BE: Backend, Rg: Ring> CircuitValues<BE, Rg, false> {
    pub(super) fn instance_operands(
        chain: &CircuitChain<Rg>,
        block: usize,
    ) -> impl Iterator<Item = (CircuitOperand, CircuitValueLayout)> {
        let circuit = chain.circuit(block);
        circuit.operands().iter().map(|&op| (op, circuit.values()[op.start].layout))
    }

    /// Zeroed public values of block `block` of `chain`, those a verifier holds.
    ///
    /// It takes no module, as hal's `vec_znx_alloc_zeroed` does not: the chain fixes every layout, and the operation
    /// that reads the columns checks that its module serves their degrees.
    ///
    /// # Panics
    ///
    /// If `block` is not a block of the chain.
    pub fn alloc(chain: &CircuitChain<Rg>, block: usize) -> Self {
        Self::from_layouts(Self::instance_operands(chain, block), chain.instance_layouts(block))
    }
}

impl<BE: Backend, Rg: Ring> CircuitValues<BE, Rg, true> {
    /// Per column of the keys of `chain` then of its constants, in order, its layout when the keys hold it: a
    /// column the verifier has an anchor to is absent.
    pub(super) fn keys_layouts(chain: &CircuitChain<Rg>) -> impl Iterator<Item = Option<CircuitValueLayout>> {
        chain.keys().iter().chain(chain.constants()).flat_map(|operand| {
            let held = operand.anchor.is_none();
            operand.layouts.iter().map(move |layout| held.then_some(*layout))
        })
    }

    pub(super) fn keys_operands(chain: &CircuitChain<Rg>) -> impl Iterator<Item = (CircuitOperand, CircuitValueLayout)> {
        let mut start: usize = 0;
        let operand = move |shared: &CircuitChainOperand| {
            let operand = CircuitOperand {
                role: shared.role,
                start,
                cols: shared.layouts.len(),
            };
            start += operand.cols;
            (operand, shared.layouts[0])
        };
        chain.keys().iter().chain(chain.constants()).map(operand)
    }

    /// Zeroed evaluation keys and constants of `chain`, those a verifier holds. It takes no module, as
    /// [`Instance::alloc`] does not.
    pub fn alloc(chain: &CircuitChain<Rg>) -> Self {
        Self::from_layouts(Self::keys_operands(chain), Self::keys_layouts(chain))
    }
}

impl<BE: Backend, Rg: Ring, const SHARED: bool> CircuitValues<BE, Rg, SHARED> {
    fn from_layouts(
        operands: impl Iterator<Item = (CircuitOperand, CircuitValueLayout)>,
        layouts: impl Iterator<Item = Option<CircuitValueLayout>>,
    ) -> Self {
        let mut values: Vec<VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>> = Vec::new();
        let slot = |layout: Option<CircuitValueLayout>| {
            layout.map(|layout| {
                values.push(vec_znx_alloc_zeroed::<BE, Rg>(layout.n, 1, layout.size));
                values.len() - 1
            })
        };
        Self {
            operands: operands.collect(),
            slots: layouts.map(slot).collect(),
            values,
        }
    }

    pub(super) fn degrees(&self) -> impl Iterator<Item = usize> + '_ {
        self.values.iter().map(|column| column.n())
    }

    /// Check the caller's role mapping and radix as well as the actual buffers, which can be replaced via `at_mut`.
    pub(super) fn assert_fits(
        &self,
        operands: impl Iterator<Item = (CircuitOperand, CircuitValueLayout)>,
        mut layouts: impl Iterator<Item = Option<CircuitValueLayout>>,
    ) {
        assert!(
            self.operands.iter().copied().eq(operands),
            "the operand roles or layouts do not match the block"
        );
        const COUNT_ERROR: &str = "the values do not have the value count of their block";
        for index in 0..self.len() {
            let layout = layouts.next().expect(COUNT_ERROR);
            let column = self.get(index).map(vec_znx_backend_ref::<BE, Rg>);
            let fits = match (column.as_ref(), layout) {
                (Some(data), Some(layout)) => {
                    data.n() == layout.n
                        && data.cols() == 1
                        && data.size() == layout.size
                        && column_fits::<BE, BE::ZnxWord>(data.data(), data.shape(), 0)
                }
                (None, None) => true,
                _ => false,
            };
            assert!(
                fits,
                "the values do not hold exactly the values of their block, at their layouts"
            );
            if let Some(data) = column {
                BE::check_znx_column::<BE::ZnxWord>(data.data(), data.shape(), 0);
            }
        }
        if layouts.next().is_some() {
            panic_any(COUNT_ERROR);
        }
    }

    /// Number of values, held or absent.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Value `index`, `None` when absent.
    ///
    /// # Panics
    ///
    /// If `index` is out of range.
    pub fn get(&self, index: usize) -> Option<&VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>> {
        self.slots
            .get(index)
            .expect("the circuit has no such value")
            .map(|slot| &self.values[slot])
    }

    /// Value `index`.
    ///
    /// # Panics
    ///
    /// If `index` is out of range or the value is absent.
    pub fn at(&self, index: usize) -> &VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> {
        &self.values[self
            .slots
            .get(index)
            .expect("the circuit has no such value")
            .expect("the circuit value is absent")]
    }

    /// Value `index`, mutably.
    ///
    /// # Panics
    ///
    /// If `index` is out of range or the value is absent.
    pub fn at_mut(&mut self, index: usize) -> &mut VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> {
        &mut self.values[self
            .slots
            .get(index)
            .expect("the circuit has no such value")
            .expect("the circuit value is absent")]
    }

    /// The common column layout of operand `index` among the operands of `role`, even when a wire or anchor
    /// supplies some of its columns.
    ///
    /// # Panics
    ///
    /// If the circuit has no such operand.
    pub fn operand_layout(&self, role: CircuitOperandRole, index: usize) -> CircuitValueLayout {
        self.descriptor(role, index).1
    }

    /// All columns of an operand in circuit order. An absent column occupies a
    /// `None` slot so that `enumerate()` gives the original column numbers.
    ///
    /// # Panics
    ///
    /// If there is no such operand.
    pub fn operand_columns(
        &self,
        role: CircuitOperandRole,
        index: usize,
    ) -> impl ExactSizeIterator<Item = Option<&VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>>> {
        self.slots(role, index).iter().map(|slot| slot.map(|i| &self.values[i]))
    }

    /// The verifier's column of this operand, or `None` if supplied by a wire,
    /// anchor or prover.
    ///
    /// # Panics
    ///
    /// If the operand or column index is out of range.
    pub fn column(&self, role: CircuitOperandRole, index: usize, col: usize) -> Option<&VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>> {
        self.slots(role, index)
            .get(col)
            .expect("the circuit operand has no such column")
            .map(|i| &self.values[i])
    }

    /// Mutable counterpart of [`Self::column`]. Leaves absent columns absent.
    ///
    /// # Panics
    ///
    /// If the operand or column index is out of range.
    pub fn column_mut(
        &mut self,
        role: CircuitOperandRole,
        index: usize,
        col: usize,
    ) -> Option<&mut VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>> {
        let i = (*self
            .slots(role, index)
            .get(col)
            .expect("the circuit operand has no such column"))?;
        Some(&mut self.values[i])
    }

    /// The columns of operand `index` among the operands of role `role`, in order.
    ///
    /// # Panics
    ///
    /// If the circuit has no such operand or the values do not hold it.
    pub fn operand(&self, role: CircuitOperandRole, index: usize) -> &[VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        &self.values[self.columns(role, index)]
    }

    /// The columns of operand `index` among the operands of role `role`, in order, mutably.
    ///
    /// # Panics
    ///
    /// If the circuit has no such operand or the values do not hold it.
    pub fn operand_mut(&mut self, role: CircuitOperandRole, index: usize) -> &mut [VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        let columns: Range<usize> = self.columns(role, index);
        &mut self.values[columns]
    }

    /// Whether the values hold every column of operand `index` among the operands of role `role`: a column a wire
    /// brings or an anchor commits to is absent. See [`Self::operand_columns`] for partial operands.
    ///
    /// # Panics
    ///
    /// If the circuit has no such operand.
    pub fn holds(&self, role: CircuitOperandRole, index: usize) -> bool {
        self.slots(role, index).iter().all(Option::is_some)
    }

    fn descriptor(&self, role: CircuitOperandRole, index: usize) -> &(CircuitOperand, CircuitValueLayout) {
        self.operands
            .iter()
            .filter(|(op, _)| op.role == role)
            .nth(index)
            .expect("the circuit has no such operand")
    }

    /// Per column of operand `index` of role `role`, its index in `values`, `None` when absent.
    fn slots(&self, role: CircuitOperandRole, index: usize) -> &[Option<usize>] {
        let (operand, _) = self.descriptor(role, index);
        &self.slots[operand.start..operand.start + operand.cols]
    }

    /// Where `values` holds the columns of operand `index` of role `role`, which is held whole.
    fn columns(&self, role: CircuitOperandRole, index: usize) -> Range<usize> {
        let slots: &[Option<usize>] = self.slots(role, index);
        assert!(slots.iter().all(Option::is_some), "the circuit operand is not held whole");
        let first: usize = slots[0].expect("an operand has a column");
        first..first + slots.len()
    }
}

impl<BE: Backend, Rg: Ring> CircuitValues<BE, Rg, false> {
    /// The columns of encrypted input `index`. Panics as [`operand`](Self::operand).
    pub fn input(&self, index: usize) -> &[VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand(CircuitOperandRole::Input, index)
    }

    /// The columns of encrypted input `index`, mutably. Panics as [`operand`](Self::operand).
    pub fn input_mut(&mut self, index: usize) -> &mut [VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand_mut(CircuitOperandRole::Input, index)
    }

    /// The columns of plaintext input `index`. Panics as [`operand`](Self::operand).
    pub fn plaintext(&self, index: usize) -> &[VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand(CircuitOperandRole::Plaintext, index)
    }

    /// The columns of plaintext input `index`, mutably. Panics as [`operand`](Self::operand).
    pub fn plaintext_mut(&mut self, index: usize) -> &mut [VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand_mut(CircuitOperandRole::Plaintext, index)
    }

    /// The columns of encrypted output `index`. Panics as [`operand`](Self::operand).
    pub fn output(&self, index: usize) -> &[VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand(CircuitOperandRole::Output, index)
    }

    /// The columns of encrypted output `index`, mutably. Panics as [`operand`](Self::operand).
    pub fn output_mut(&mut self, index: usize) -> &mut [VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand_mut(CircuitOperandRole::Output, index)
    }
}

impl<BE: Backend, Rg: Ring> CircuitValues<BE, Rg, true> {
    /// The columns of evaluation key `index`. Panics as [`operand`](Self::operand).
    pub fn key(&self, index: usize) -> &[VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand(CircuitOperandRole::Key, index)
    }

    /// The columns of evaluation key `index`, mutably. Panics as [`operand`](Self::operand).
    pub fn key_mut(&mut self, index: usize) -> &mut [VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand_mut(CircuitOperandRole::Key, index)
    }

    /// The columns of constant `index`. Panics as [`operand`](Self::operand).
    pub fn constant(&self, index: usize) -> &[VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand(CircuitOperandRole::Constant, index)
    }

    /// The columns of constant `index`, mutably. Panics as [`operand`](Self::operand).
    pub fn constant_mut(&mut self, index: usize) -> &mut [VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg>] {
        self.operand_mut(CircuitOperandRole::Constant, index)
    }
}

#[cfg(test)]
mod tests {
    use crate::layouts::CircuitValueKind;
    use crate::test_suite::assert_refusal;
    use std::ptr;

    use poulpy_hal::layouts::{HostBytesBackend, VecZnxOwned};

    use super::*;
    use crate::layouts::{
        Circuit, CircuitChainBlock, CircuitFactor, CircuitNode, CircuitOutput, CircuitTerm, CircuitValue, CircuitWire,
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

    fn held<const SHARED: bool>(values: &CircuitValues<HostBytesBackend, Standard, SHARED>) -> Vec<usize> {
        (0..values.len()).filter(|&index| values.get(index).is_some()).collect()
    }

    fn sizes(columns: &[VecZnxOwned<i64>]) -> Vec<usize> {
        columns.iter().map(|column| column.size()).collect()
    }

    #[test]
    fn test_instance_alloc_forwarded_inputs() {
        let c = circuit(CircuitValueKind::Public);
        let wire = |from, to| CircuitWire { block: 0, from, to };
        let build = |first| {
            let second = CircuitChainBlock::in_order(0, &c, vec![wire(1, 1), wire(6, 2)]);
            CircuitChain::new(vec![c.clone()], vec![first, second])
        };
        let first = CircuitChainBlock::in_order(0, &c, vec![]);
        let chain = build(first.clone());
        assert_eq!(chain.encoding(), build(first.external_inputs(vec![1])).encoding());
        assert_eq!(held(&Instance::alloc(&chain, 0)), [0, 1, 2, 5]);
        assert_eq!(held(&Instance::alloc(&chain, 1)), [0, 5, 6]);
    }

    #[test]
    fn test_instance_operand_columns() {
        let c = circuit(CircuitValueKind::Public);
        let wire = CircuitWire {
            block: 0,
            from: 5,
            to: 1,
        };
        let blocks = [vec![], vec![wire]].map(|wires| CircuitChainBlock::in_order(0, &c, wires));
        let chain = CircuitChain::new(vec![c], blocks.to_vec());
        let mut instance = Instance::<HostBytesBackend>::alloc(&chain, 1);
        let role = CircuitOperandRole::Input;
        assert!(!instance.holds(role, 0));
        assert!(instance.column_mut(role, 0, 0).is_none());
        let held: *const VecZnxOwned<i64> = instance.column_mut(role, 0, 1).unwrap();
        assert!(ptr::eq(held, instance.at(2)));
        assert!(ptr::eq(held, instance.column(role, 0, 1).unwrap()));
        assert!(instance.operand_columns(role, 0).map(|c| c.is_some()).eq([false, true]));
    }

    #[test]
    fn test_instance_alloc_public_values() {
        let hidden: CircuitChain = chain(CircuitValueKind::Private { k: 12, bound: None });
        // The first block: its input. A wire takes its output to the second.
        let mut first: Instance<HostBytesBackend> = Instance::alloc(&hidden, 0);
        assert_eq!(first.len(), 11);
        assert_eq!(held(&first), [1, 2]);
        assert_eq!(sizes(first.input(0)), [2, 2]);
        assert!(ptr::eq(&first.input(0)[1], first.at(2)));
        let column: *const VecZnxOwned<i64> = &first.input_mut(0)[0];
        assert!(ptr::eq(column, first.at(1)));
        // The second block: its output. A wire brings its input from the first.
        let second: Instance<HostBytesBackend> = Instance::alloc(&hidden, 1);
        assert_eq!(held(&second), [5, 6]);
        assert!(ptr::eq(&second.operand(CircuitOperandRole::Output, 0)[1], second.at(6)));

        // Which operands an instance holds, the one a wire carries excepted.
        assert!(first.holds(CircuitOperandRole::Input, 0) && !first.holds(CircuitOperandRole::Output, 0));
        assert!(!second.holds(CircuitOperandRole::Input, 0) && second.holds(CircuitOperandRole::Output, 0));
        assert!(!first.holds(CircuitOperandRole::Plaintext, 0) && !first.holds(CircuitOperandRole::Key, 0));
        let missing = "the circuit has no such operand";
        let absent = "the circuit operand is not held whole";
        assert_refusal(missing, || first.holds(CircuitOperandRole::Input, 1));
        assert_refusal(absent, || first.output(0));
        assert_refusal(absent, || second.input(0));
        assert_refusal(absent, || first.plaintext(0));
        assert_refusal(missing, || first.input(1));
        assert_refusal(absent, || first.operand(CircuitOperandRole::Key, 0));
        assert_refusal("a circuit chain has no such block", || {
            Instance::<HostBytesBackend>::alloc(&hidden, 2)
        });
        assert_refusal("the circuit has no such value", || first.get(first.len()));
        assert_refusal("the circuit has no such value", || first.at(first.len()));
        // The private plaintext is the prover's: no instance holds it.
        assert_refusal("the circuit value is absent", || first.at(0));
        assert_refusal("the circuit value is absent", || {
            first.at_mut(0);
        });
        assert_refusal("the circuit operand has no such column", || {
            first.column(CircuitOperandRole::Input, 0, 2)
        });

        // A plaintext the prover does not hide is part of the instance.
        let shown: CircuitChain = chain(CircuitValueKind::Public);
        let instance: Instance<HostBytesBackend> = Instance::alloc(&shown, 1);
        assert_eq!(held(&instance), [0, 5, 6]);
        assert!(ptr::eq(&instance.plaintext(0)[0], instance.at(0)));
    }

    #[test]
    fn test_verifier_keys_alloc() {
        let chain: CircuitChain = chain(CircuitValueKind::Private { k: 12, bound: None });
        let mut keys: VerifierKeys<HostBytesBackend> = VerifierKeys::alloc(&chain);
        assert_eq!(held(&keys), [0, 1, 2, 3]);
        assert_eq!(sizes(keys.key(0)), [5]);
        assert_eq!(sizes(keys.key(1)), [3, 3]);
        assert_eq!(sizes(keys.constant(0)), [4]);
        assert!(ptr::eq(&keys.key(0)[0], keys.at(0)));
        assert!(ptr::eq(&keys.constant(0)[0], keys.at(3)));
        assert_eq!(keys.key_mut(0).len(), 1);
        assert_eq!(keys.constant_mut(0).len(), 1);
        assert_refusal("the circuit has no such operand", || keys.key(2));
        assert_refusal("the circuit has no such operand", || keys.constant(1));
    }

    #[test]
    fn test_verifier_keys_alloc_anchored_key() {
        let anchored = [0, 1].map(|col| CircuitValueKind::Anchored { anchor: 1, col });
        let circuit: Circuit = circuit_with(CircuitValueKind::Public, anchored);
        let block: CircuitChainBlock = CircuitChainBlock::in_order(0, &circuit, Vec::new());
        let chain: CircuitChain = CircuitChain::new(vec![circuit], vec![block]);
        // The second key is the first anchor of the chain, before its secret: the keys keep its place, empty.
        assert_eq!(chain.anchors().len(), 2);
        assert_eq!(chain.anchors()[0], chain.keys()[1]);
        assert_eq!(chain.block_anchors(0), [1, 0]);
        let keys: VerifierKeys<HostBytesBackend> = VerifierKeys::alloc(&chain);
        assert_eq!(keys.len(), 4);
        assert_eq!(held(&keys), [0, 3]);
        assert_eq!(sizes(keys.constant(0)), [4]);
        assert_refusal("the circuit operand is not held whole", || keys.key(1));
        assert!(keys.holds(CircuitOperandRole::Key, 0) && !keys.holds(CircuitOperandRole::Key, 1));
        // No instance holds it either.
        assert_eq!(held(&Instance::<HostBytesBackend>::alloc(&chain, 0)), [0, 1, 2, 5, 6]);
    }
}
