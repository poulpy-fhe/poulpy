use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 11;
    const OUTPUT_BITS: usize = 8;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 8> = Circuit([
    AnyBitCircuit(&[
        Node::Copy, Node::Cmux(0, 1, 0),
        Node::Copy, Node::Cmux(8, 0, 1),
        Node::Copy, Node::Cmux(9, 0, 1),
        Node::Cmux(10, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Copy, Node::Cmux(0, 1, 0), Node::Cmux(1, 1, 0),
        Node::Copy, Node::Cmux(8, 1, 2), Node::None,
        Node::Copy, Node::Cmux(9, 0, 1), Node::None,
        Node::Cmux(10, 0, 1), Node::None, Node::None,
    ], 3),
    AnyBitCircuit(&[
        Node::Copy, Node::Cmux(0, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(2, 1, 0),
        Node::Copy, Node::Cmux(8, 0, 1), Node::Cmux(8, 2, 3), Node::None,
        Node::Copy, Node::Cmux(9, 1, 2), Node::None, Node::None,
        Node::Cmux(10, 0, 1), Node::None, Node::None, Node::None,
    ], 4),
    AnyBitCircuit(&[
        Node::Copy, Node::Cmux(0, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(3, 1, 0),
        Node::Copy, Node::Cmux(8, 1, 2), Node::Cmux(8, 3, 4), Node::None, Node::None,
        Node::Copy, Node::Cmux(9, 1, 2), Node::None, Node::None, Node::None,
        Node::Cmux(10, 0, 1), Node::None, Node::None, Node::None, Node::None,
    ], 5),
    AnyBitCircuit(&[
        Node::Copy, Node::Cmux(0, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(4, 1, 0),
        Node::Copy, Node::Cmux(8, 0, 1), Node::Cmux(8, 2, 3), Node::Cmux(8, 4, 5), Node::None, Node::None,
        Node::Cmux(9, 0, 1), Node::Cmux(9, 2, 3), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(10, 0, 1), Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 6),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(0, 1, 0), Node::Cmux(1, 1, 0), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(8, 2, 3), Node::None, Node::None,
        Node::Cmux(9, 0, 2), Node::Cmux(2, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(5, 1, 0),
        Node::Copy, Node::Cmux(8, 1, 2), Node::Cmux(8, 3, 4), Node::None, Node::None,
        Node::Copy, Node::Cmux(9, 1, 2), Node::None, Node::None, Node::None,
        Node::Cmux(10, 0, 1), Node::None, Node::None, Node::None, Node::None,
    ], 5),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(0, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(2, 1, 0), Node::None,
        Node::Cmux(8, 0, 2), Node::Cmux(8, 3, 4), Node::Cmux(3, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(6, 1, 0),
        Node::Cmux(9, 0, 1), Node::Cmux(8, 2, 3), Node::Cmux(8, 4, 5), Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(9, 1, 2), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(10, 0, 1), Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 6),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(4, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(7, 1, 0),
        Node::Cmux(8, 2, 3), Node::Cmux(8, 4, 5), Node::Cmux(0, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(3, 1, 0),
        Node::Cmux(9, 0, 1), Node::Cmux(8, 2, 3), Node::Cmux(8, 4, 5), Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(9, 1, 2), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(10, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 6),
]);
