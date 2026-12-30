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
        Node::Cmux(32, 1, 0), Node::Copy, Node::Cmux(32, 0, 1),
        Node::Cmux(0, 2, 0), Node::Copy, Node::None,
        Node::Cmux(33, 1, 0), Node::Copy, Node::Cmux(33, 0, 1),
        Node::Cmux(1, 2, 0), Node::Copy, Node::None,
        Node::Cmux(34, 1, 0), Node::Copy, Node::Cmux(34, 0, 1),
        Node::Cmux(2, 2, 0), Node::Copy, Node::None,
        Node::Cmux(35, 1, 0), Node::Copy, Node::Cmux(35, 0, 1),
        Node::Cmux(3, 2, 0), Node::Copy, Node::None,
        Node::Cmux(36, 1, 0), Node::Copy, Node::Cmux(36, 0, 1),
        Node::Cmux(4, 2, 0), Node::Copy, Node::None,
        Node::Cmux(37, 1, 0), Node::Copy, Node::Cmux(37, 0, 1),
        Node::Cmux(5, 2, 0), Node::Copy, Node::None,
        Node::Cmux(38, 1, 0), Node::Copy, Node::Cmux(38, 0, 1),
        Node::Cmux(6, 2, 0), Node::Copy, Node::None,
        Node::Cmux(39, 1, 0), Node::Copy, Node::Cmux(39, 0, 1),
        Node::Cmux(7, 2, 0), Node::Copy, Node::None,
        Node::Cmux(40, 1, 0), Node::Copy, Node::Cmux(40, 0, 1),
        Node::Cmux(8, 2, 0), Node::Copy, Node::None,
        Node::Cmux(41, 1, 0), Node::Copy, Node::Cmux(41, 0, 1),
        Node::Cmux(9, 2, 0), Node::Copy, Node::None,
        Node::Cmux(42, 1, 0), Node::Copy, Node::Cmux(42, 0, 1),
        Node::Cmux(10, 2, 0), Node::Copy, Node::None,
        Node::Cmux(43, 1, 0), Node::Copy, Node::Cmux(43, 0, 1),
        Node::Cmux(11, 2, 0), Node::Copy, Node::None,
        Node::Cmux(44, 1, 0), Node::Copy, Node::Cmux(44, 0, 1),
        Node::Cmux(12, 2, 0), Node::Copy, Node::None,
        Node::Cmux(45, 1, 0), Node::Copy, Node::Cmux(45, 0, 1),
        Node::Cmux(13, 2, 0), Node::Copy, Node::None,
        Node::Cmux(46, 1, 0), Node::Copy, Node::Cmux(46, 0, 1),
        Node::Cmux(14, 2, 0), Node::Copy, Node::None,
        Node::Cmux(47, 1, 0), Node::Copy, Node::Cmux(47, 0, 1),
        Node::Cmux(15, 2, 0), Node::Copy, Node::None,
        Node::Cmux(48, 1, 0), Node::Copy, Node::Cmux(48, 0, 1),
        Node::Cmux(16, 2, 0), Node::Copy, Node::None,
        Node::Cmux(49, 1, 0), Node::Copy, Node::Cmux(49, 0, 1),
        Node::Cmux(17, 2, 0), Node::Copy, Node::None,
        Node::Cmux(50, 1, 0), Node::Copy, Node::Cmux(50, 0, 1),
        Node::Cmux(18, 2, 0), Node::Copy, Node::None,
        Node::Cmux(51, 1, 0), Node::Copy, Node::Cmux(51, 0, 1),
        Node::Cmux(19, 2, 0), Node::Copy, Node::None,
        Node::Cmux(52, 1, 0), Node::Copy, Node::Cmux(52, 0, 1),
        Node::Cmux(20, 2, 0), Node::Copy, Node::None,
        Node::Cmux(53, 1, 0), Node::Copy, Node::Cmux(53, 0, 1),
        Node::Cmux(21, 2, 0), Node::Copy, Node::None,
        Node::Cmux(54, 1, 0), Node::Copy, Node::Cmux(54, 0, 1),
        Node::Cmux(22, 2, 0), Node::Copy, Node::None,
        Node::Cmux(55, 1, 0), Node::Copy, Node::Cmux(55, 0, 1),
        Node::Cmux(23, 2, 0), Node::Copy, Node::None,
        Node::Cmux(56, 1, 0), Node::Copy, Node::Cmux(56, 0, 1),
        Node::Cmux(24, 2, 0), Node::Copy, Node::None,
        Node::Cmux(57, 1, 0), Node::Copy, Node::Cmux(57, 0, 1),
        Node::Cmux(25, 2, 0), Node::Copy, Node::None,
        Node::Cmux(58, 1, 0), Node::Copy, Node::Cmux(58, 0, 1),
        Node::Cmux(26, 2, 0), Node::Copy, Node::None,
        Node::Cmux(59, 1, 0), Node::Copy, Node::Cmux(59, 0, 1),
        Node::Cmux(27, 2, 0), Node::Copy, Node::None,
        Node::Cmux(60, 1, 0), Node::Copy, Node::Cmux(60, 0, 1),
        Node::Cmux(28, 2, 0), Node::Copy, Node::None,
        Node::Cmux(61, 1, 0), Node::Copy, Node::Cmux(61, 0, 1),
        Node::Cmux(29, 2, 0), Node::Copy, Node::None,
        Node::Cmux(62, 1, 0), Node::Copy, Node::Cmux(62, 0, 1),
        Node::Cmux(30, 2, 0), Node::Copy, Node::None,
        Node::Cmux(63, 1, 0), Node::None, Node::Cmux(63, 0, 1),
        Node::Cmux(31, 2, 0), Node::None, Node::None,
    ], 3),
]);
