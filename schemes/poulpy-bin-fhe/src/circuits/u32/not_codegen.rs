use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 32;
    const OUTPUT_BITS: usize = 32;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 32> = Circuit([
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
    AnyBitCircuit(&[
        Node::Cmux(16, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(17, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(18, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(19, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(20, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(21, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(22, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(23, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(24, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(25, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(26, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(27, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(28, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(29, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(30, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(31, 0, 1), Node::None,
    ], 2),
]);
