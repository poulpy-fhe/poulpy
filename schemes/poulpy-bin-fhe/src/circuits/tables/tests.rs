use super::{u8, u16, u32, u64, u128};
use crate::circuits::{GetBitCircuitInfo, Node};

// Plaintext equality alone cannot detect a change of CMux order or intermediate states.
fn fingerprint(circuits: &[&dyn GetBitCircuitInfo]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |value: usize| hash = (hash ^ value as u64).wrapping_mul(0x100_0000_01b3);
    for circuit in circuits {
        mix(circuit.input_size());
        mix(circuit.output_size());
        for bit in 0..circuit.output_size() {
            let (nodes, states) = circuit.get_circuit(bit);
            mix(states);
            mix(nodes.len());
            for node in nodes {
                match *node {
                    Node::None => mix(0),
                    Node::Copy => mix(1),
                    Node::Cmux(selector, hi, lo) => {
                        mix(2);
                        mix(selector);
                        mix(hi);
                        mix(lo);
                    }
                }
            }
        }
    }
    hash
}

#[test]
fn test_circuit_tables() {
    macro_rules! check {
        ($width:ident, $expected:literal) => {{
            let actual = fingerprint(&[
                &$width::IDENTITY,
                &$width::NOT,
                &$width::NEG,
                &$width::AND,
                &$width::OR,
                &$width::XOR,
                &$width::ADD,
                &$width::SUB,
                &$width::EQ,
                &$width::NE,
                &$width::SLT,
                &$width::SLTU,
                &$width::SGE,
                &$width::SGEU,
                &$width::SLE,
                &$width::SLEU,
                &$width::SGT,
                &$width::SGTU,
                &$width::MAX,
                &$width::MAXU,
                &$width::MIN,
                &$width::MINU,
                &$width::SLL,
                &$width::SRL,
                &$width::SRA,
                &$width::ROTL,
                &$width::ROTR,
            ]);
            assert_eq!(actual, $expected, stringify!($width));
        }};
    }
    check!(u8, 0x50f4_365e_90a7_fae8);
    check!(u16, 0x50bd_681a_23a7_f1b3);
    check!(u32, 0x4e84_334f_1510_0795);
    check!(u64, 0x1e60_73cb_6c2c_f5f5);
    check!(u128, 0x5417_fdd5_c448_7a50);
}
