use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 32;
    const OUTPUT_BITS: usize = 16;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 16> = Circuit([
    AnyBitCircuit(&[
        Node::Cmux(16, 1, 0), Node::Cmux(16, 0, 1),
        Node::Cmux(0, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(17, 1, 0), Node::Cmux(17, 0, 1),
        Node::Cmux(1, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(18, 1, 0), Node::Cmux(18, 0, 1),
        Node::Cmux(2, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(19, 1, 0), Node::Cmux(19, 0, 1),
        Node::Cmux(3, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(20, 1, 0), Node::Cmux(20, 0, 1),
        Node::Cmux(4, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(21, 1, 0), Node::Cmux(21, 0, 1),
        Node::Cmux(5, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(22, 1, 0), Node::Cmux(22, 0, 1),
        Node::Cmux(6, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(23, 1, 0), Node::Cmux(23, 0, 1),
        Node::Cmux(7, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(24, 1, 0), Node::Cmux(24, 0, 1),
        Node::Cmux(8, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(25, 1, 0), Node::Cmux(25, 0, 1),
        Node::Cmux(9, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(26, 1, 0), Node::Cmux(26, 0, 1),
        Node::Cmux(10, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(27, 1, 0), Node::Cmux(27, 0, 1),
        Node::Cmux(11, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(28, 1, 0), Node::Cmux(28, 0, 1),
        Node::Cmux(12, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(29, 1, 0), Node::Cmux(29, 0, 1),
        Node::Cmux(13, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(30, 1, 0), Node::Cmux(30, 0, 1),
        Node::Cmux(14, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(31, 1, 0), Node::Cmux(31, 0, 1),
        Node::Cmux(15, 1, 0), Node::None,
    ], 2),
]);
