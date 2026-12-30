use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 16;
    const OUTPUT_BITS: usize = 8;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 8> = Circuit([
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(8, 1, 0), Node::None,
        Node::Cmux(0, 1, 0), Node::Cmux(0, 2, 0), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(9, 0, 1), Node::Copy, Node::Cmux(9, 1, 2),
        Node::Copy, Node::Cmux(1, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(10, 0, 1), Node::Copy, Node::Cmux(10, 1, 2),
        Node::Copy, Node::Cmux(2, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(11, 0, 1), Node::Copy, Node::Cmux(11, 1, 2),
        Node::Copy, Node::Cmux(3, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(12, 0, 1), Node::Copy, Node::Cmux(12, 1, 2),
        Node::Copy, Node::Cmux(4, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(13, 0, 1), Node::Copy, Node::Cmux(13, 1, 2),
        Node::Copy, Node::Cmux(5, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(14, 0, 1), Node::Copy, Node::Cmux(14, 1, 2),
        Node::Copy, Node::Cmux(6, 3, 1), Node::Copy, Node::None,
        Node::None, Node::Cmux(15, 0, 1), Node::None, Node::Cmux(15, 1, 2),
        Node::Cmux(7, 3, 1), Node::None, Node::None, Node::None,
    ], 4),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(9, 1, 0), Node::None,
        Node::Cmux(1, 1, 0), Node::Cmux(1, 2, 0), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(10, 0, 1), Node::Copy, Node::Cmux(10, 1, 2),
        Node::Copy, Node::Cmux(2, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(11, 0, 1), Node::Copy, Node::Cmux(11, 1, 2),
        Node::Copy, Node::Cmux(3, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(12, 0, 1), Node::Copy, Node::Cmux(12, 1, 2),
        Node::Copy, Node::Cmux(4, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(13, 0, 1), Node::Copy, Node::Cmux(13, 1, 2),
        Node::Copy, Node::Cmux(5, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(14, 0, 1), Node::Copy, Node::Cmux(14, 1, 2),
        Node::Copy, Node::Cmux(6, 3, 1), Node::Copy, Node::None,
        Node::None, Node::Cmux(15, 0, 1), Node::None, Node::Cmux(15, 1, 2),
        Node::Cmux(7, 3, 1), Node::None, Node::None, Node::None,
    ], 4),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(10, 1, 0), Node::None,
        Node::Cmux(2, 1, 0), Node::Cmux(2, 2, 0), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(11, 0, 1), Node::Copy, Node::Cmux(11, 1, 2),
        Node::Copy, Node::Cmux(3, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(12, 0, 1), Node::Copy, Node::Cmux(12, 1, 2),
        Node::Copy, Node::Cmux(4, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(13, 0, 1), Node::Copy, Node::Cmux(13, 1, 2),
        Node::Copy, Node::Cmux(5, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(14, 0, 1), Node::Copy, Node::Cmux(14, 1, 2),
        Node::Copy, Node::Cmux(6, 3, 1), Node::Copy, Node::None,
        Node::None, Node::Cmux(15, 0, 1), Node::None, Node::Cmux(15, 1, 2),
        Node::Cmux(7, 3, 1), Node::None, Node::None, Node::None,
    ], 4),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(11, 1, 0), Node::None,
        Node::Cmux(3, 1, 0), Node::Cmux(3, 2, 0), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(12, 0, 1), Node::Copy, Node::Cmux(12, 1, 2),
        Node::Copy, Node::Cmux(4, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(13, 0, 1), Node::Copy, Node::Cmux(13, 1, 2),
        Node::Copy, Node::Cmux(5, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(14, 0, 1), Node::Copy, Node::Cmux(14, 1, 2),
        Node::Copy, Node::Cmux(6, 3, 1), Node::Copy, Node::None,
        Node::None, Node::Cmux(15, 0, 1), Node::None, Node::Cmux(15, 1, 2),
        Node::Cmux(7, 3, 1), Node::None, Node::None, Node::None,
    ], 4),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(12, 1, 0), Node::None,
        Node::Cmux(4, 1, 0), Node::Cmux(4, 2, 0), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(13, 0, 1), Node::Copy, Node::Cmux(13, 1, 2),
        Node::Copy, Node::Cmux(5, 3, 1), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(14, 0, 1), Node::Copy, Node::Cmux(14, 1, 2),
        Node::Copy, Node::Cmux(6, 3, 1), Node::Copy, Node::None,
        Node::None, Node::Cmux(15, 0, 1), Node::None, Node::Cmux(15, 1, 2),
        Node::Cmux(7, 3, 1), Node::None, Node::None, Node::None,
    ], 4),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(13, 1, 0), Node::None,
        Node::Cmux(5, 1, 0), Node::Cmux(5, 2, 0), Node::Copy, Node::None,
        Node::Copy, Node::Cmux(14, 0, 1), Node::Copy, Node::Cmux(14, 1, 2),
        Node::Copy, Node::Cmux(6, 3, 1), Node::Copy, Node::None,
        Node::None, Node::Cmux(15, 0, 1), Node::None, Node::Cmux(15, 1, 2),
        Node::Cmux(7, 3, 1), Node::None, Node::None, Node::None,
    ], 4),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(14, 1, 0), Node::None,
        Node::Cmux(6, 1, 0), Node::Cmux(6, 2, 0), Node::Copy, Node::None,
        Node::None, Node::Cmux(15, 0, 1), Node::None, Node::Cmux(15, 1, 2),
        Node::Cmux(7, 3, 1), Node::None, Node::None, Node::None,
    ], 4),
    AnyBitCircuit(&[
        Node::Copy, Node::Cmux(15, 1, 0),
        Node::Cmux(7, 1, 0), Node::None,
    ], 2),
]);
