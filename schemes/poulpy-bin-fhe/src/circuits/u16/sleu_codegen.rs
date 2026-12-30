use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 32;
    const OUTPUT_BITS: usize = 1;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 1> = Circuit([
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(0, 0, 1), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(16, 1, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(1, 0, 2), Node::Cmux(1, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(17, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(2, 0, 2), Node::Cmux(2, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(18, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(3, 0, 2), Node::Cmux(3, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(19, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(4, 0, 2), Node::Cmux(4, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(20, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(5, 0, 2), Node::Cmux(5, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(21, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(6, 0, 2), Node::Cmux(6, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(22, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(7, 0, 2), Node::Cmux(7, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(23, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(8, 0, 2), Node::Cmux(8, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(24, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(9, 0, 2), Node::Cmux(9, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(25, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(10, 0, 2), Node::Cmux(10, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(26, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(11, 0, 2), Node::Cmux(11, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(27, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(12, 0, 2), Node::Cmux(12, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(28, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(13, 0, 2), Node::Cmux(13, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(29, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(14, 0, 2), Node::Cmux(14, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(30, 3, 2), Node::None,
        Node::None, Node::None, Node::Cmux(15, 0, 2), Node::Cmux(15, 2, 1),
        Node::Cmux(31, 3, 2), Node::None, Node::None, Node::None,
    ], 4),
]);
