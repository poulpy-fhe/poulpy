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
        Node::Copy, Node::Copy, Node::Cmux(16, 0, 1), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(0, 1, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(17, 0, 2), Node::Cmux(17, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(1, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(18, 0, 2), Node::Cmux(18, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(2, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(19, 0, 2), Node::Cmux(19, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(3, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(20, 0, 2), Node::Cmux(20, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(4, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(21, 0, 2), Node::Cmux(21, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(5, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(22, 0, 2), Node::Cmux(22, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(6, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(23, 0, 2), Node::Cmux(23, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(7, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(24, 0, 2), Node::Cmux(24, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(8, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(25, 0, 2), Node::Cmux(25, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(9, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(26, 0, 2), Node::Cmux(26, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(10, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(27, 0, 2), Node::Cmux(27, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(11, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(28, 0, 2), Node::Cmux(28, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(12, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(29, 0, 2), Node::Cmux(29, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(13, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(30, 0, 2), Node::Cmux(30, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(14, 3, 2), Node::None,
        Node::None, Node::None, Node::Cmux(31, 0, 2), Node::Cmux(31, 2, 1),
        Node::Cmux(15, 3, 2), Node::None, Node::None, Node::None,
    ], 4),
]);
