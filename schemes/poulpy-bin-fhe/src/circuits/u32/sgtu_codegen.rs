use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 64;
    const OUTPUT_BITS: usize = 1;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 1> = Circuit([
    AnyBitCircuit(&[
        Node::Copy, Node::Copy, Node::Cmux(0, 1, 0), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(32, 0, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(1, 1, 2), Node::Cmux(1, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(33, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(2, 1, 2), Node::Cmux(2, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(34, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(3, 1, 2), Node::Cmux(3, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(35, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(4, 1, 2), Node::Cmux(4, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(36, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(5, 1, 2), Node::Cmux(5, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(37, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(6, 1, 2), Node::Cmux(6, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(38, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(7, 1, 2), Node::Cmux(7, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(39, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(8, 1, 2), Node::Cmux(8, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(40, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(9, 1, 2), Node::Cmux(9, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(41, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(10, 1, 2), Node::Cmux(10, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(42, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(11, 1, 2), Node::Cmux(11, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(43, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(12, 1, 2), Node::Cmux(12, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(44, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(13, 1, 2), Node::Cmux(13, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(45, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(14, 1, 2), Node::Cmux(14, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(46, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(15, 1, 2), Node::Cmux(15, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(47, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(16, 1, 2), Node::Cmux(16, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(48, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(17, 1, 2), Node::Cmux(17, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(49, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(18, 1, 2), Node::Cmux(18, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(50, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(19, 1, 2), Node::Cmux(19, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(51, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(20, 1, 2), Node::Cmux(20, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(52, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(21, 1, 2), Node::Cmux(21, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(53, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(22, 1, 2), Node::Cmux(22, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(54, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(23, 1, 2), Node::Cmux(23, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(55, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(24, 1, 2), Node::Cmux(24, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(56, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(25, 1, 2), Node::Cmux(25, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(57, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(26, 1, 2), Node::Cmux(26, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(58, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(27, 1, 2), Node::Cmux(27, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(59, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(28, 1, 2), Node::Cmux(28, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(60, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(29, 1, 2), Node::Cmux(29, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(61, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(30, 1, 2), Node::Cmux(30, 2, 0),
        Node::Copy, Node::Copy, Node::Cmux(62, 3, 2), Node::None,
        Node::None, Node::None, Node::Cmux(31, 1, 2), Node::Cmux(31, 2, 0),
        Node::Cmux(63, 3, 2), Node::None, Node::None, Node::None,
    ], 4),
]);
