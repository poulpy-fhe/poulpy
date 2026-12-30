use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 16;
    const OUTPUT_BITS: usize = 16;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 16> = Circuit([
    AnyBitCircuit(&[
        Node::Cmux(0, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(1, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(2, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(3, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(4, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(5, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(6, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(7, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(8, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(9, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(10, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(11, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(12, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(13, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(14, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(15, 0, 1), Node::None,
    ], 2),
]);
