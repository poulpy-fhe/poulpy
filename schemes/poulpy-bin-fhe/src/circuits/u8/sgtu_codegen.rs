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
        Node::Copy, Node::Copy, Node::Cmux(0, 1, 0), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(8, 0, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(1, 1, 2), Node::Cmux(1, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(9, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(2, 1, 2), Node::Cmux(2, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(10, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(3, 1, 2), Node::Cmux(3, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(11, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(4, 1, 2), Node::Cmux(4, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(12, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(5, 1, 2), Node::Cmux(5, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(13, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(6, 1, 2), Node::Cmux(6, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(14, 3, 2), Node::None,
        Node::None, Node::None, Node::Cmux(7, 1, 2), Node::Cmux(7, 2, 0),
        Node::Cmux(15, 3, 2), Node::None, Node::None, Node::None,
    ], 4),
]);
