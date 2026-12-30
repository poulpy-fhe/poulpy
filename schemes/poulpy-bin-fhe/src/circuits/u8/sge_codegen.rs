use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 16;
    const OUTPUT_BITS: usize = 1;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 1> = Circuit([
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(8, 0, 1), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(0, 1, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(9, 0, 2), Node::Cmux(9, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(1, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(10, 0, 2), Node::Cmux(10, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(2, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(11, 0, 2), Node::Cmux(11, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(3, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(12, 0, 2), Node::Cmux(12, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(4, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(13, 0, 2), Node::Cmux(13, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(5, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(14, 0, 2), Node::Cmux(14, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(6, 3, 2), Node::None,
        Node::None, Node::None, Node::Cmux(15, 2, 0), Node::Cmux(15, 1, 2),
        Node::Cmux(7, 2, 3), Node::None, Node::None, Node::None,
    ], 4),
]);
