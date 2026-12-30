use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 128;
    const OUTPUT_BITS: usize = 128;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 128> = Circuit([
    AnyBitCircuit(&[
        Node::Cmux(0, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(1, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(2, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(3, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(4, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(5, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(6, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(7, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(8, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(9, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(10, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(11, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(12, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(13, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(14, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(15, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(16, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(17, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(18, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(19, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(20, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(21, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(22, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(23, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(24, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(25, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(26, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(27, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(28, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(29, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(30, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(31, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(32, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(33, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(34, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(35, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(36, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(37, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(38, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(39, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(40, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(41, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(42, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(43, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(44, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(45, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(46, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(47, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(48, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(49, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(50, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(51, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(52, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(53, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(54, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(55, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(56, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(57, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(58, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(59, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(60, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(61, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(62, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(63, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(64, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(65, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(66, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(67, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(68, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(69, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(70, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(71, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(72, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(73, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(74, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(75, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(76, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(77, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(78, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(79, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(80, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(81, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(82, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(83, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(84, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(85, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(86, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(87, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(88, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(89, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(90, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(91, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(92, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(93, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(94, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(95, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(96, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(97, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(98, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(99, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(100, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(101, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(102, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(103, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(104, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(105, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(106, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(107, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(108, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(109, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(110, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(111, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(112, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(113, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(114, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(115, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(116, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(117, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(118, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(119, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(120, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(121, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(122, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(123, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(124, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(125, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(126, 0, 1), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(127, 0, 1), Node::None,
    ], 2),
]);
