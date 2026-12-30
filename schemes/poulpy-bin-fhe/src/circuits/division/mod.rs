mod gates;
mod radix;

use gates::Gates;
use radix::Prepare;
use std::{cell::RefCell, rc::Rc};

// Two live words plus the radix-eight digit and signed correction temporaries.
pub(crate) const MAX_REGISTERS: usize = 2 * u128::BITS as usize + 18;

pub(crate) enum Step {
    Mux {
        dst: usize,
        word: usize,
        bit: usize,
        yes: usize,
        no: usize,
    },
    Sub {
        dst: usize,
        x: usize,
        y: usize,
    },
    Prepare {
        word: usize,
        bits: Box<[usize]>,
    },
}

pub(crate) struct Division {
    pub(crate) steps: Vec<Step>,
    pub(crate) output: Box<[usize]>,
    pub(crate) words: usize,
    pub(crate) registers: usize,
    pub(crate) batch_sizes: u128,
}

#[derive(Default)]
struct Pool {
    free: Vec<usize>,
    count: usize,
}

// Only the builder holds leases. The executable circuit stores plain slot numbers.
struct Slot {
    index: usize,
    pool: Rc<RefCell<Pool>>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.pool.borrow_mut().free.push(self.index);
    }
}

fn allocate(pool: &Rc<RefCell<Pool>>) -> Rc<Slot> {
    let mut p = pool.borrow_mut();
    let index = p.free.pop().unwrap_or_else(|| {
        p.count += 1;
        p.count - 1
    });
    Rc::new(Slot {
        index,
        pool: pool.clone(),
    })
}

struct Builder {
    constants: [Rc<Slot>; 2],
    registers: Rc<RefCell<Pool>>,
    words: Rc<RefCell<Pool>>,
    steps: RefCell<Vec<Step>>,
}

impl Gates for Builder {
    type Bit = Rc<Slot>;
    type Selector = (Rc<Slot>, usize);

    fn constant(&self, value: bool) -> Self::Bit {
        self.constants[usize::from(value)].clone()
    }

    fn mux(&self, selector: &Self::Selector, yes: &Self::Bit, no: &Self::Bit) -> Self::Bit {
        let out = allocate(&self.registers);
        self.steps.borrow_mut().push(Step::Mux {
            dst: out.index,
            word: selector.0.index,
            bit: selector.1,
            yes: yes.index,
            no: no.index,
        });
        out
    }

    fn sub(&self, x: &Self::Bit, y: &Self::Bit) -> Self::Bit {
        let out = allocate(&self.registers);
        self.steps.borrow_mut().push(Step::Sub {
            dst: out.index,
            x: x.index,
            y: y.index,
        });
        out
    }
}

fn indices(bits: &[Rc<Slot>]) -> Box<[usize]> {
    bits.iter().map(|b| b.index).collect()
}

impl Builder {
    fn word(&self, count: usize) -> Vec<(Rc<Slot>, usize)> {
        let word = allocate(&self.words);
        (0..count).map(|i| (word.clone(), i)).collect()
    }
}

impl Prepare for Builder {
    fn prepare(&self, bits: Vec<Self::Bit>) -> Vec<Self::Selector> {
        let out = self.word(bits.len());
        self.steps.borrow_mut().push(Step::Prepare {
            word: out[0].0.index,
            bits: indices(&bits),
        });
        out
    }
}

impl Division {
    pub(crate) fn new(width: usize, signed: bool) -> Self {
        let registers = Rc::default();
        let builder = Builder {
            constants: [allocate(&registers), allocate(&registers)],
            registers,
            words: Rc::default(),
            steps: RefCell::default(),
        };
        let a = builder.word(width);
        let b = builder.word(width);
        let mut digits = vec![3; width.div_ceil(3)];
        digits[0] = (width - 1) % 3 + 1;
        let bits = radix::evaluate(&builder, &a, &b, signed, &digits);
        let steps = builder.steps.into_inner();
        assert!(builder.registers.borrow().count <= MAX_REGISTERS);
        let mut batch_sizes = 0;
        for step in &steps {
            if let Step::Prepare { bits, .. } = step {
                batch_sizes |= 1u128 << (bits.len() - 1);
            }
        }
        Self {
            steps,
            batch_sizes,
            output: indices(&bits),
            words: builder.words.borrow().count - 2,
            registers: builder.registers.borrow().count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Division, Step};

    #[test]
    fn exhaustive_byte_quotients() {
        for signed in [false, true] {
            let circuit = Division::new(8, signed);
            let mut words = vec![0u8; circuit.words + 2];
            let mut slots = vec![0i32; circuit.registers];
            slots[1] = 1;
            let pack = |slots: &[i32], bits: &[usize]| {
                bits.iter().enumerate().fold(0u8, |x, (i, &slot)| {
                    assert!(matches!(slots[slot], 0 | 1));
                    x | ((slots[slot] as u8) << i)
                })
            };
            for a in 0..=u8::MAX {
                for b in 0..=u8::MAX {
                    words[0] = a;
                    words[1] = b;
                    for step in &circuit.steps {
                        match *step {
                            Step::Mux { dst, word, bit, yes, no } => {
                                slots[dst] = slots[if words[word] >> bit & 1 == 1 { yes } else { no }]
                            }
                            Step::Sub { dst, x, y } => slots[dst] = slots[x] - slots[y],
                            Step::Prepare { word, ref bits } => words[word] = pack(&slots, bits),
                        }
                    }
                    let expected = if b == 0 {
                        u8::MAX
                    } else if signed {
                        (a as i8).wrapping_div(b as i8) as u8
                    } else {
                        a / b
                    };
                    assert_eq!(pack(&slots, &circuit.output), expected);
                }
            }
        }
    }
}
