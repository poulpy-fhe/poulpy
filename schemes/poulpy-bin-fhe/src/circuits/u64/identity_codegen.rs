use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 64;
    const OUTPUT_BITS: usize = 64;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 64> = Circuit([
    AnyBitCircuit(&[
        Node::Cmux(0, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(1, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(2, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(3, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(4, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(5, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(6, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(7, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(8, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(9, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(10, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(11, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(12, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(13, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(14, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(15, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(16, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(17, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(18, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(19, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(20, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(21, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(22, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(23, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(24, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(25, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(26, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(27, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(28, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(29, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(30, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(31, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(32, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(33, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(34, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(35, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(36, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(37, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(38, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(39, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(40, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(41, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(42, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(43, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(44, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(45, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(46, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(47, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(48, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(49, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(50, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(51, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(52, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(53, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(54, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(55, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(56, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(57, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(58, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(59, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(60, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(61, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(62, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(63, 1, 0), Node::None,
    ], 2),
]);
