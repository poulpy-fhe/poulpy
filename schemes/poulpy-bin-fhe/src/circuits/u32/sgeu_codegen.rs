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
        Node::Copy, Node::Copy, Node::Cmux(32, 0, 1), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(0, 1, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(33, 0, 2), Node::Cmux(33, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(1, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(34, 0, 2), Node::Cmux(34, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(2, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(35, 0, 2), Node::Cmux(35, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(3, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(36, 0, 2), Node::Cmux(36, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(4, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(37, 0, 2), Node::Cmux(37, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(5, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(38, 0, 2), Node::Cmux(38, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(6, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(39, 0, 2), Node::Cmux(39, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(7, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(40, 0, 2), Node::Cmux(40, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(8, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(41, 0, 2), Node::Cmux(41, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(9, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(42, 0, 2), Node::Cmux(42, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(10, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(43, 0, 2), Node::Cmux(43, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(11, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(44, 0, 2), Node::Cmux(44, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(12, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(45, 0, 2), Node::Cmux(45, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(13, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(46, 0, 2), Node::Cmux(46, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(14, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(47, 0, 2), Node::Cmux(47, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(15, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(48, 0, 2), Node::Cmux(48, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(16, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(49, 0, 2), Node::Cmux(49, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(17, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(50, 0, 2), Node::Cmux(50, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(18, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(51, 0, 2), Node::Cmux(51, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(19, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(52, 0, 2), Node::Cmux(52, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(20, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(53, 0, 2), Node::Cmux(53, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(21, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(54, 0, 2), Node::Cmux(54, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(22, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(55, 0, 2), Node::Cmux(55, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(23, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(56, 0, 2), Node::Cmux(56, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(24, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(57, 0, 2), Node::Cmux(57, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(25, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(58, 0, 2), Node::Cmux(58, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(26, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(59, 0, 2), Node::Cmux(59, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(27, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(60, 0, 2), Node::Cmux(60, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(28, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(61, 0, 2), Node::Cmux(61, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(29, 3, 2), Node::None,
        Node::Copy, Node::Copy, Node::Cmux(62, 0, 2), Node::Cmux(62, 2, 1),
        Node::Copy, Node::Copy, Node::Cmux(30, 3, 2), Node::None,
        Node::None, Node::None, Node::Cmux(63, 0, 2), Node::Cmux(63, 2, 1),
        Node::Cmux(31, 3, 2), Node::None, Node::None, Node::None,
    ], 4),
]);
