mod patterns;
#[cfg(test)]
mod tests;

use super::{
    BitCircuitFamily, BitCircuitInfo, Circuit,
    Node::{self, Cmux, Copy, None},
};

pub(crate) struct Output<const INPUTS: usize, const OUTPUTS: usize> {
    nodes: &'static [Node],
    states: usize,
}

impl<const I: usize, const O: usize> BitCircuitFamily for Output<I, O> {
    const INPUT_BITS: usize = I;
    const OUTPUT_BITS: usize = O;
}

impl<const I: usize, const O: usize> BitCircuitInfo for Output<I, O> {
    fn info(&self) -> (&[Node], usize) {
        (self.nodes, self.states)
    }
}

struct Table<const LEN: usize, const BITS: usize> {
    nodes: [Node; LEN],
    ends: [(usize, usize); BITS],
    len: usize,
}

impl<const LEN: usize, const BITS: usize> Table<LEN, BITS> {
    const fn new() -> Self {
        Self {
            nodes: [const { None }; LEN],
            ends: [(0, 0); BITS],
            len: 0,
        }
    }

    const fn push(&mut self, node: Node) {
        self.nodes[self.len] = node;
        self.len += 1;
    }

    const fn finish(&mut self, bit: usize, states: usize) {
        self.ends[bit] = (self.len, states);
    }

    const fn circuit<const I: usize>(&'static self) -> Circuit<Output<I, BITS>, BITS> {
        let mut outputs = [const { Output { nodes: &[], states: 0 } }; BITS];
        let mut bit = 0;
        let mut start = 0;
        let mut tail = self.nodes.as_slice();
        while bit < BITS {
            let (end, states) = self.ends[bit];
            let (nodes, rest) = tail.split_at(end - start);
            assert!(!nodes.is_empty() && nodes.len().is_multiple_of(states));
            outputs[bit] = Output { nodes, states };
            tail = rest;
            start = end;
            bit += 1;
        }
        assert!(tail.is_empty());
        Circuit(outputs)
    }
}

struct Run {
    states: usize,
    first: &'static [Node],
    middle: &'static [Node],
    last: &'static [Node],
}

impl Run {
    const fn single(states: usize, first: &'static [Node]) -> Self {
        Self {
            states,
            first,
            middle: &[],
            last: &[],
        }
    }
}

enum Pattern {
    Bit(Run),
    Compare(Run),
    // The first two outputs have no interior carry or borrow stages.
    Down([Run; 3]),
    Up(Run, Run),
}

impl Pattern {
    const fn span(&self, width: usize, bit: usize) -> (&Run, usize, usize) {
        match self {
            Self::Bit(run) => (run, bit, bit),
            Self::Compare(run) => (run, 0, width - 1),
            Self::Down(runs) => (&runs[if bit < 2 { bit } else { 2 }], bit, 0),
            Self::Up(single, run) => (if bit == width - 1 { single } else { run }, bit, width - 1),
        }
    }

    const fn node_count(&self, width: usize, outputs: usize) -> usize {
        let mut len = 0;
        let mut bit = 0;
        while bit < outputs {
            let (run, start, end) = self.span(width, bit);
            len += run.first.len() + start.abs_diff(end).saturating_sub(1) * run.middle.len() + run.last.len();
            bit += 1;
        }
        len
    }

    const fn expand<const LEN: usize, const BITS: usize>(&self, width: usize) -> Table<LEN, BITS> {
        let mut table = Table::new();
        let mut bit = 0;
        while bit < BITS {
            let (run, start, end) = self.span(width, bit);
            let mut input = start;
            loop {
                let level = if input == start {
                    run.first
                } else if input == end {
                    run.last
                } else {
                    run.middle
                };
                let mut i = 0;
                while i < level.len() {
                    table.push(match level[i] {
                        Cmux(word, hi, lo) => Cmux(word * width + input, hi, lo),
                        Copy => Copy,
                        None => None,
                    });
                    i += 1;
                }
                if input == end {
                    break;
                }
                if start < end {
                    input += 1;
                } else {
                    input -= 1;
                }
            }
            table.finish(bit, run.states);
            bit += 1;
        }
        table
    }
}

const fn shift_inputs(width: usize) -> usize {
    width + width.ilog2() as usize
}

const fn node_count(bytes: &[u8]) -> usize {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize
}

// Each output stores its state width and level count, then one tag per node.
// Only a CMux carries a payload (selector, high slot, low slot).
const fn decode<const LEN: usize, const BITS: usize>(bytes: &[u8], width: usize) -> Table<LEN, BITS> {
    let mut table = Table::new();
    let mut offset = 4;
    let mut bit = 0;
    while bit < BITS {
        let states = bytes[offset] as usize;
        let end = table.len + states * bytes[offset + 1] as usize;
        offset += 2;
        while table.len < end {
            let tag = bytes[offset];
            offset += 1;
            table.push(match tag {
                0 => None,
                1 => Copy,
                2 => {
                    let selector = bytes[offset] as usize;
                    let hi = bytes[offset + 1] as usize;
                    let lo = bytes[offset + 2] as usize;
                    assert!(selector < shift_inputs(width) && hi < states && lo < states);
                    offset += 3;
                    Cmux(selector, hi, lo)
                }
                _ => panic!("invalid shift node"),
            });
        }
        table.finish(bit, states);
        bit += 1;
    }
    assert!(offset == bytes.len());
    table
}

enum Permutation {
    Mirror,
    RotateLeft,
    RotateRight,
}

const fn permute<const I: usize, const O: usize, const LEN: usize, const W: usize>(
    source: &Circuit<Output<I, O>, O>,
    permutation: Permutation,
) -> Table<LEN, W> {
    let mut table = Table::new();
    let mut bit = 0;
    while bit < W {
        // A right shift at bit zero covers every source bit, so it also seeds both rotations.
        let index = match permutation {
            Permutation::Mirror => W - 1 - bit,
            _ => 0,
        };
        let Output { nodes, states } = source.0[index];
        let mut i = 0;
        while i < nodes.len() {
            table.push(match nodes[i] {
                Cmux(input, hi, lo) if input < W => {
                    let selector = match permutation {
                        Permutation::Mirror => W - 1 - input,
                        Permutation::RotateLeft => (bit + W - input) % W,
                        Permutation::RotateRight => (bit + input) % W,
                    };
                    Cmux(selector, hi, lo)
                }
                Cmux(shift, hi, lo) => Cmux(shift, hi, lo),
                Copy => Copy,
                None => None,
            });
            i += 1;
        }
        table.finish(bit, states);
        bit += 1;
    }
    table
}

macro_rules! table {
    ($vis:vis $name:ident, $inputs:expr, $outputs:expr, $len:expr, $build:expr) => {
        $vis static $name: Circuit<Output<{ $inputs }, { $outputs }>, { $outputs }> = {
            const DATA: Table<{ $len }, { $outputs }> = $build;
            DATA.circuit()
        };
    };
}

macro_rules! expand_patterns {
    ($inputs:expr, $outputs:expr; $($name:ident),+) => {
        $(table!(pub(crate) $name, $inputs, $outputs, patterns::$name.node_count(W, $outputs), patterns::$name.expand(W));)+
    };
}

macro_rules! common {
    ($seed:ident) => {
        expand_patterns!(W, W; NOT, NEG);
        expand_patterns!(2 * W, W; MAX, MAXU, MIN, MINU);
        expand_patterns!(2 * W, 1; EQ, NE, SGE, SGEU, SGT, SGTU, SLE, SLEU);
        const ROTATION_LEN: usize = $seed.0[0].nodes.len() * W;
        table!(pub(crate) ROTL, shift_inputs(W), W, ROTATION_LEN, permute(&$seed, Permutation::RotateLeft));
        table!(pub(crate) ROTR, shift_inputs(W), W, ROTATION_LEN, permute(&$seed, Permutation::RotateRight));
    };
}

macro_rules! width {
    ($name:ident, $width:literal) => {
        pub(crate) mod $name {
            use super::{Circuit, Output, Permutation, Table, decode, node_count, patterns, permute, shift_inputs};

            const W: usize = $width;
            const LOGICAL: &[u8] = include_bytes!(concat!(stringify!($name), "/srl.bin"));
            const ARITHMETIC: &[u8] = include_bytes!(concat!(stringify!($name), "/sra.bin"));

            expand_patterns!(W, W; IDENTITY);
            expand_patterns!(2 * W, W; AND, OR, XOR, ADD, SUB);
            expand_patterns!(2 * W, 1; SLT, SLTU);
            table!(pub(crate) SRL, shift_inputs(W), W, node_count(LOGICAL), decode(LOGICAL, W));
            table!(pub(crate) SRA, shift_inputs(W), W, node_count(ARITHMETIC), decode(ARITHMETIC, W));
            table!(pub(crate) SLL, shift_inputs(W), W, node_count(LOGICAL), permute(&SRL, Permutation::Mirror));
            common!(SRL);
        }
    };
}

width!(u8, 8);
width!(u16, 16);
#[path = "u32/mod.rs"]
pub(crate) mod u32;
width!(u64, 64);
width!(u128, 128);
