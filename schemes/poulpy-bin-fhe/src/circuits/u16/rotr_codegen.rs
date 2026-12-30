use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 20;
    const OUTPUT_BITS: usize = 16;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 16> = Circuit([
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0), Node::Cmux(14, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0), Node::Cmux(6, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(6, 1, 0), Node::Cmux(5, 1, 0), Node::Cmux(4, 1, 0), Node::Cmux(3, 1, 0), Node::Cmux(2, 1, 0), Node::Cmux(1, 1, 0), Node::Cmux(0, 1, 0), Node::Cmux(15, 1, 0),
        Node::Copy, Node::Copy, Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(17, 2, 3), Node::Cmux(17, 4, 5), Node::Cmux(14, 1, 0), Node::Cmux(13, 1, 0), Node::Cmux(12, 1, 0), Node::Cmux(11, 1, 0), Node::Cmux(10, 1, 0), Node::Cmux(9, 1, 0), Node::Cmux(8, 1, 0), Node::Cmux(7, 1, 0),
        Node::Cmux(18, 0, 1), Node::Cmux(16, 2, 3), Node::Cmux(16, 4, 5), Node::Cmux(16, 6, 7), Node::Cmux(16, 8, 9), Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 3, 4), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Copy, Node::Cmux(18, 1, 2), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
        Node::Cmux(19, 1, 0), Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None, Node::None,
    ], 10),
]);
