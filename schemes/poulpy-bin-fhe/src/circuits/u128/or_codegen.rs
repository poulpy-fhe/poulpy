use crate::bdd_arithmetic::{BitCircuitFamily, BitCircuitInfo, Circuit, Node};

pub(crate) struct AnyBitCircuit(&'static [Node], usize);

impl BitCircuitInfo for AnyBitCircuit {
    fn info(&self) -> (&[Node], usize) {
        (self.0, self.1)
    }
}

impl BitCircuitFamily for AnyBitCircuit {
    const INPUT_BITS: usize = 256;
    const OUTPUT_BITS: usize = 128;
}

#[rustfmt::skip]
pub(crate) static OUTPUT_CIRCUITS: Circuit<AnyBitCircuit, 128> = Circuit([
    AnyBitCircuit(&[
        Node::Cmux(128, 1, 0), Node::Copy,
        Node::Cmux(0, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(129, 1, 0), Node::Copy,
        Node::Cmux(1, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(130, 1, 0), Node::Copy,
        Node::Cmux(2, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(131, 1, 0), Node::Copy,
        Node::Cmux(3, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(132, 1, 0), Node::Copy,
        Node::Cmux(4, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(133, 1, 0), Node::Copy,
        Node::Cmux(5, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(134, 1, 0), Node::Copy,
        Node::Cmux(6, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(135, 1, 0), Node::Copy,
        Node::Cmux(7, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(136, 1, 0), Node::Copy,
        Node::Cmux(8, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(137, 1, 0), Node::Copy,
        Node::Cmux(9, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(138, 1, 0), Node::Copy,
        Node::Cmux(10, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(139, 1, 0), Node::Copy,
        Node::Cmux(11, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(140, 1, 0), Node::Copy,
        Node::Cmux(12, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(141, 1, 0), Node::Copy,
        Node::Cmux(13, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(142, 1, 0), Node::Copy,
        Node::Cmux(14, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(143, 1, 0), Node::Copy,
        Node::Cmux(15, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(144, 1, 0), Node::Copy,
        Node::Cmux(16, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(145, 1, 0), Node::Copy,
        Node::Cmux(17, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(146, 1, 0), Node::Copy,
        Node::Cmux(18, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(147, 1, 0), Node::Copy,
        Node::Cmux(19, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(148, 1, 0), Node::Copy,
        Node::Cmux(20, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(149, 1, 0), Node::Copy,
        Node::Cmux(21, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(150, 1, 0), Node::Copy,
        Node::Cmux(22, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(151, 1, 0), Node::Copy,
        Node::Cmux(23, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(152, 1, 0), Node::Copy,
        Node::Cmux(24, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(153, 1, 0), Node::Copy,
        Node::Cmux(25, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(154, 1, 0), Node::Copy,
        Node::Cmux(26, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(155, 1, 0), Node::Copy,
        Node::Cmux(27, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(156, 1, 0), Node::Copy,
        Node::Cmux(28, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(157, 1, 0), Node::Copy,
        Node::Cmux(29, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(158, 1, 0), Node::Copy,
        Node::Cmux(30, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(159, 1, 0), Node::Copy,
        Node::Cmux(31, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(160, 1, 0), Node::Copy,
        Node::Cmux(32, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(161, 1, 0), Node::Copy,
        Node::Cmux(33, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(162, 1, 0), Node::Copy,
        Node::Cmux(34, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(163, 1, 0), Node::Copy,
        Node::Cmux(35, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(164, 1, 0), Node::Copy,
        Node::Cmux(36, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(165, 1, 0), Node::Copy,
        Node::Cmux(37, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(166, 1, 0), Node::Copy,
        Node::Cmux(38, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(167, 1, 0), Node::Copy,
        Node::Cmux(39, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(168, 1, 0), Node::Copy,
        Node::Cmux(40, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(169, 1, 0), Node::Copy,
        Node::Cmux(41, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(170, 1, 0), Node::Copy,
        Node::Cmux(42, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(171, 1, 0), Node::Copy,
        Node::Cmux(43, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(172, 1, 0), Node::Copy,
        Node::Cmux(44, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(173, 1, 0), Node::Copy,
        Node::Cmux(45, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(174, 1, 0), Node::Copy,
        Node::Cmux(46, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(175, 1, 0), Node::Copy,
        Node::Cmux(47, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(176, 1, 0), Node::Copy,
        Node::Cmux(48, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(177, 1, 0), Node::Copy,
        Node::Cmux(49, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(178, 1, 0), Node::Copy,
        Node::Cmux(50, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(179, 1, 0), Node::Copy,
        Node::Cmux(51, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(180, 1, 0), Node::Copy,
        Node::Cmux(52, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(181, 1, 0), Node::Copy,
        Node::Cmux(53, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(182, 1, 0), Node::Copy,
        Node::Cmux(54, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(183, 1, 0), Node::Copy,
        Node::Cmux(55, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(184, 1, 0), Node::Copy,
        Node::Cmux(56, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(185, 1, 0), Node::Copy,
        Node::Cmux(57, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(186, 1, 0), Node::Copy,
        Node::Cmux(58, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(187, 1, 0), Node::Copy,
        Node::Cmux(59, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(188, 1, 0), Node::Copy,
        Node::Cmux(60, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(189, 1, 0), Node::Copy,
        Node::Cmux(61, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(190, 1, 0), Node::Copy,
        Node::Cmux(62, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(191, 1, 0), Node::Copy,
        Node::Cmux(63, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(192, 1, 0), Node::Copy,
        Node::Cmux(64, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(193, 1, 0), Node::Copy,
        Node::Cmux(65, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(194, 1, 0), Node::Copy,
        Node::Cmux(66, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(195, 1, 0), Node::Copy,
        Node::Cmux(67, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(196, 1, 0), Node::Copy,
        Node::Cmux(68, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(197, 1, 0), Node::Copy,
        Node::Cmux(69, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(198, 1, 0), Node::Copy,
        Node::Cmux(70, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(199, 1, 0), Node::Copy,
        Node::Cmux(71, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(200, 1, 0), Node::Copy,
        Node::Cmux(72, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(201, 1, 0), Node::Copy,
        Node::Cmux(73, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(202, 1, 0), Node::Copy,
        Node::Cmux(74, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(203, 1, 0), Node::Copy,
        Node::Cmux(75, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(204, 1, 0), Node::Copy,
        Node::Cmux(76, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(205, 1, 0), Node::Copy,
        Node::Cmux(77, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(206, 1, 0), Node::Copy,
        Node::Cmux(78, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(207, 1, 0), Node::Copy,
        Node::Cmux(79, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(208, 1, 0), Node::Copy,
        Node::Cmux(80, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(209, 1, 0), Node::Copy,
        Node::Cmux(81, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(210, 1, 0), Node::Copy,
        Node::Cmux(82, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(211, 1, 0), Node::Copy,
        Node::Cmux(83, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(212, 1, 0), Node::Copy,
        Node::Cmux(84, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(213, 1, 0), Node::Copy,
        Node::Cmux(85, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(214, 1, 0), Node::Copy,
        Node::Cmux(86, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(215, 1, 0), Node::Copy,
        Node::Cmux(87, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(216, 1, 0), Node::Copy,
        Node::Cmux(88, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(217, 1, 0), Node::Copy,
        Node::Cmux(89, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(218, 1, 0), Node::Copy,
        Node::Cmux(90, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(219, 1, 0), Node::Copy,
        Node::Cmux(91, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(220, 1, 0), Node::Copy,
        Node::Cmux(92, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(221, 1, 0), Node::Copy,
        Node::Cmux(93, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(222, 1, 0), Node::Copy,
        Node::Cmux(94, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(223, 1, 0), Node::Copy,
        Node::Cmux(95, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(224, 1, 0), Node::Copy,
        Node::Cmux(96, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(225, 1, 0), Node::Copy,
        Node::Cmux(97, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(226, 1, 0), Node::Copy,
        Node::Cmux(98, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(227, 1, 0), Node::Copy,
        Node::Cmux(99, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(228, 1, 0), Node::Copy,
        Node::Cmux(100, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(229, 1, 0), Node::Copy,
        Node::Cmux(101, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(230, 1, 0), Node::Copy,
        Node::Cmux(102, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(231, 1, 0), Node::Copy,
        Node::Cmux(103, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(232, 1, 0), Node::Copy,
        Node::Cmux(104, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(233, 1, 0), Node::Copy,
        Node::Cmux(105, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(234, 1, 0), Node::Copy,
        Node::Cmux(106, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(235, 1, 0), Node::Copy,
        Node::Cmux(107, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(236, 1, 0), Node::Copy,
        Node::Cmux(108, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(237, 1, 0), Node::Copy,
        Node::Cmux(109, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(238, 1, 0), Node::Copy,
        Node::Cmux(110, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(239, 1, 0), Node::Copy,
        Node::Cmux(111, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(240, 1, 0), Node::Copy,
        Node::Cmux(112, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(241, 1, 0), Node::Copy,
        Node::Cmux(113, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(242, 1, 0), Node::Copy,
        Node::Cmux(114, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(243, 1, 0), Node::Copy,
        Node::Cmux(115, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(244, 1, 0), Node::Copy,
        Node::Cmux(116, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(245, 1, 0), Node::Copy,
        Node::Cmux(117, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(246, 1, 0), Node::Copy,
        Node::Cmux(118, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(247, 1, 0), Node::Copy,
        Node::Cmux(119, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(248, 1, 0), Node::Copy,
        Node::Cmux(120, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(249, 1, 0), Node::Copy,
        Node::Cmux(121, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(250, 1, 0), Node::Copy,
        Node::Cmux(122, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(251, 1, 0), Node::Copy,
        Node::Cmux(123, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(252, 1, 0), Node::Copy,
        Node::Cmux(124, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(253, 1, 0), Node::Copy,
        Node::Cmux(125, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(254, 1, 0), Node::Copy,
        Node::Cmux(126, 1, 0), Node::None,
    ], 2),
    AnyBitCircuit(&[
        Node::Cmux(255, 1, 0), Node::Copy,
        Node::Cmux(127, 1, 0), Node::None,
    ], 2),
]);
