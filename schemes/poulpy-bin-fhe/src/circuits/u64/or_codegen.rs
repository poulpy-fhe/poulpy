use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 128;
    const OUTPUT_BITS: usize = 64;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 64> = Circuit([
    AnyBitCircuit(&[
        Node::Cmux(64, 1, 0), Node::Copy,
        Node::Cmux(0, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(65, 1, 0), Node::Copy,
        Node::Cmux(1, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(66, 1, 0), Node::Copy,
        Node::Cmux(2, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(67, 1, 0), Node::Copy,
        Node::Cmux(3, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(68, 1, 0), Node::Copy,
        Node::Cmux(4, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(69, 1, 0), Node::Copy,
        Node::Cmux(5, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(70, 1, 0), Node::Copy,
        Node::Cmux(6, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(71, 1, 0), Node::Copy,
        Node::Cmux(7, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(72, 1, 0), Node::Copy,
        Node::Cmux(8, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(73, 1, 0), Node::Copy,
        Node::Cmux(9, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(74, 1, 0), Node::Copy,
        Node::Cmux(10, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(75, 1, 0), Node::Copy,
        Node::Cmux(11, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(76, 1, 0), Node::Copy,
        Node::Cmux(12, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(77, 1, 0), Node::Copy,
        Node::Cmux(13, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(78, 1, 0), Node::Copy,
        Node::Cmux(14, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(79, 1, 0), Node::Copy,
        Node::Cmux(15, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(80, 1, 0), Node::Copy,
        Node::Cmux(16, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(81, 1, 0), Node::Copy,
        Node::Cmux(17, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(82, 1, 0), Node::Copy,
        Node::Cmux(18, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(83, 1, 0), Node::Copy,
        Node::Cmux(19, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(84, 1, 0), Node::Copy,
        Node::Cmux(20, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(85, 1, 0), Node::Copy,
        Node::Cmux(21, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(86, 1, 0), Node::Copy,
        Node::Cmux(22, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(87, 1, 0), Node::Copy,
        Node::Cmux(23, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(88, 1, 0), Node::Copy,
        Node::Cmux(24, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(89, 1, 0), Node::Copy,
        Node::Cmux(25, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(90, 1, 0), Node::Copy,
        Node::Cmux(26, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(91, 1, 0), Node::Copy,
        Node::Cmux(27, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(92, 1, 0), Node::Copy,
        Node::Cmux(28, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(93, 1, 0), Node::Copy,
        Node::Cmux(29, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(94, 1, 0), Node::Copy,
        Node::Cmux(30, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(95, 1, 0), Node::Copy,
        Node::Cmux(31, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(96, 1, 0), Node::Copy,
        Node::Cmux(32, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(97, 1, 0), Node::Copy,
        Node::Cmux(33, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(98, 1, 0), Node::Copy,
        Node::Cmux(34, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(99, 1, 0), Node::Copy,
        Node::Cmux(35, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(100, 1, 0), Node::Copy,
        Node::Cmux(36, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(101, 1, 0), Node::Copy,
        Node::Cmux(37, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(102, 1, 0), Node::Copy,
        Node::Cmux(38, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(103, 1, 0), Node::Copy,
        Node::Cmux(39, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(104, 1, 0), Node::Copy,
        Node::Cmux(40, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(105, 1, 0), Node::Copy,
        Node::Cmux(41, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(106, 1, 0), Node::Copy,
        Node::Cmux(42, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(107, 1, 0), Node::Copy,
        Node::Cmux(43, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(108, 1, 0), Node::Copy,
        Node::Cmux(44, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(109, 1, 0), Node::Copy,
        Node::Cmux(45, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(110, 1, 0), Node::Copy,
        Node::Cmux(46, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(111, 1, 0), Node::Copy,
        Node::Cmux(47, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(112, 1, 0), Node::Copy,
        Node::Cmux(48, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(113, 1, 0), Node::Copy,
        Node::Cmux(49, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(114, 1, 0), Node::Copy,
        Node::Cmux(50, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(115, 1, 0), Node::Copy,
        Node::Cmux(51, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(116, 1, 0), Node::Copy,
        Node::Cmux(52, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(117, 1, 0), Node::Copy,
        Node::Cmux(53, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(118, 1, 0), Node::Copy,
        Node::Cmux(54, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(119, 1, 0), Node::Copy,
        Node::Cmux(55, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(120, 1, 0), Node::Copy,
        Node::Cmux(56, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(121, 1, 0), Node::Copy,
        Node::Cmux(57, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(122, 1, 0), Node::Copy,
        Node::Cmux(58, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(123, 1, 0), Node::Copy,
        Node::Cmux(59, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(124, 1, 0), Node::Copy,
        Node::Cmux(60, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(125, 1, 0), Node::Copy,
        Node::Cmux(61, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(126, 1, 0), Node::Copy,
        Node::Cmux(62, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(127, 1, 0), Node::Copy,
        Node::Cmux(63, 1, 0), Node::None,
    ], 2),
]);
