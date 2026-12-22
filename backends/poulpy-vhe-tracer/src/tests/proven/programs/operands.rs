//! Random programs on the operands the other ones leave out: windows of coefficients, an LWE column the verifier pads,
//! constants, a column the verifier does not hold, noise and masks, at radix widths down to one bit.
//!
//! A program drops the steps the tracer refuses, so that every step it takes is proven.

use poulpy_vhe::CircuitOperand;

use super::*;
use crate::{backend::state, limbs};

const N: usize = DEGREES[1];
/// Coefficients of the LWE column.
const LWE: usize = 5;
/// The degrees of the first declared columns, the LWE one last. The column the verifier does not hold follows.
const COLUMNS: [usize; 6] = [DEGREES[0], N, N, 1, 1, LWE];
const PADDED: usize = COLUMNS.len() - 1;
const HIDDEN: usize = COLUMNS.len();
const STEPS: usize = 8;

/// What the tracer says of a step it refuses, besides [`REFUSALS`].
const STEP_REFUSALS: [&str; 5] = [
    "a kernel reads the first coefficients of a longer column: only a copy or a blind rotation takes them",
    "a limb holds no symbolic content: it was written outside the traced kernels, is the carry of a rounding, or starts \
     after the first coefficient of a column",
    "a window of coefficients takes a constant or a zero-padded column, over zeros",
    "the first coefficients of a column of a smaller degree have no symbolic content",
    "a product reads a secret key of another radix width at one bit, which has no limb for 1",
];

/// A uniform column of a run: its degree, radix width, limbs and precision, and its seed.
#[derive(Clone, Copy)]
struct Mask {
    n: usize,
    base2k: usize,
    size: usize,
    k: usize,
    seed: [u8; 32],
}

impl Mask {
    fn draw<B: Kernels<Standard>>(&self, m: &Module<B>) -> VecZnxOwned<i64> {
        let mut data = vec_znx_alloc_zeroed::<B, Standard>(self.n, 1, self.size);
        let mut res = vec_znx_backend_mut::<B, Standard>(&mut data);
        B::vec_znx_fill_uniform_source(m, self.base2k, self.k, &mut res, 0, &mut m.source(self.seed));
        drop(res);
        data
    }
}

/// The columns of a program and the masks it drew.
#[derive(Clone)]
struct Program {
    pool: Pool<Standard>,
    masks: Vec<Mask>,
    /// Whether the hidden column is an anchored secret key, or a private plaintext.
    secret: bool,
}

impl Program {
    fn new(m: &Module<BE>, choose: &mut Choices) -> Self {
        let radix = |choose: &mut Choices| [1, 2, 3, 5, 9, 12][choose.below(6)];
        let base2k: usize = radix(choose);
        let mut pool: Pool<Standard> = Pool::new(m, choose, &COLUMNS, base2k);
        let secret: bool = choose.chance(50);
        let mut data = vec_znx_alloc_zeroed::<BE, Standard>(DEGREES[choose.below(2)], 1, 1);
        for word in data.raw_mut() {
            *word = if secret {
                choose.signed(1)
            } else {
                choose.0.next_i64() >> (64 - base2k)
            };
        }
        let own: usize = if secret { radix(choose) } else { base2k };
        pool.columns.push(Column {
            data,
            base2k: own,
            bits: own,
        });
        let other: usize = radix(choose);
        pool.columns.append(&mut Pool::new(m, choose, &[N], other).columns);
        pool.declared = pool.columns.len();
        Self {
            pool,
            masks: Vec::new(),
            secret,
        }
    }

    /// One random step, unless the pool has no operand for it.
    fn step<B>(&mut self, m: &Module<B>, choose: &mut Choices, scratch: &mut ScratchOwned<B>) -> Option<Column<Standard>>
    where
        B: Kernels<Standard>,
        ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
    {
        let n: usize = [DEGREES[0], N, N][choose.below(3)];
        let kind: usize = choose.below(10);
        if kind < 4 {
            return Some(self.windows(m, choose, n));
        }
        if kind == 4 {
            let (base2k, size) = (self.pool.base2k, choose.up_to(3));
            let mask = Mask {
                n,
                base2k,
                size,
                k: choose.up_to(size * base2k),
                seed: [choose.below(256) as u8; 32],
            };
            self.masks.push(mask);
            return Some(Column {
                data: mask.draw(m),
                base2k,
                bits: base2k,
            });
        }
        if kind == 5 {
            return self.hidden_product(m, choose, scratch);
        }
        if kind > 7 {
            let mut runner = Runner {
                m,
                choose,
                scratch,
                pool: &self.pool,
                n,
                radixes: true,
            };
            return runner.step();
        }
        let a: &Column<Standard> = self.pool.pick(choose, n, None, DIGIT_BITS - 10)?;
        let mut res: Column<Standard> = a.clone();
        if kind == 6 {
            let (k, noise) = (choose.up_to(a.data.size() * a.base2k), Noise::CenteredBinomial { eta: 3 });
            let seed = PrivateSeed::from([choose.below(256) as u8; 32]);
            let view = &mut vec_znx_backend_mut::<B, Standard>(&mut res.data);
            B::vec_znx_add_noise(m, a.base2k, k, view, 0, noise, &seed);
            res.bits = a.bits.max(a.base2k) + 4;
        } else {
            res.data = vec_znx_alloc_zeroed::<B, Standard>(DEGREES[choose.below(2)], 1, choose.up_to(4));
            let view = &mut vec_znx_backend_mut::<B, Standard>(&mut res.data);
            B::vec_znx_switch_ring(m, view, 0, &vec_znx_backend_ref::<B, Standard>(&a.data), 0);
        }
        Some(res)
    }

    /// A column of degree `n` that copies write windows of another to, over zeros or a column.
    fn windows<B: Kernels<Standard>>(&self, m: &Module<B>, choose: &mut Choices, n: usize) -> Column<Standard> {
        let columns: &[Column<Standard>] = &self.pool.columns;
        let last: usize = if choose.chance(50) { columns.len() } else { PADDED + 1 };
        let a: &Column<Standard> = &columns[if last > HIDDEN {
            choose.below(last)
        } else {
            last - choose.up_to(3)
        }];
        let mut res = Column {
            data: vec_znx_alloc_zeroed::<B, Standard>(n, 1, choose.up_to(4)),
            ..*a
        };
        let mut view = vec_znx_backend_mut::<B, Standard>(&mut res.data);
        if choose.chance(40)
            && let Some(b) = self.pool.pick(choose, n, Some(a.base2k), DIGIT_BITS)
        {
            res.bits = a.bits.max(b.bits);
            B::vec_znx_copy(m, &mut view, 0, &vec_znx_backend_ref::<B, Standard>(&b.data), 0);
        }
        for _ in 0..choose.up_to(2) {
            let whole: usize = n.min(a.data.n());
            let len: usize = if choose.chance(75) { whole } else { choose.up_to(whole) };
            let mut offset = |n: usize| if choose.chance(70) { 0 } else { choose.below(n - len + 1) };
            let (to, from) = (offset(n), offset(a.data.n()));
            let to = &mut vec_znx_reborrow_backend_mut::<B, Standard>(&mut view).window_coeffs(to, len);
            let from = &vec_znx_backend_ref::<B, Standard>(&a.data).window_coeffs(from, len);
            B::vec_znx_copy(m, to, 0, from, 0);
        }
        drop(view);
        res
    }

    /// A column times the hidden one, rounded.
    fn hidden_product<B>(&self, m: &Module<B>, choose: &mut Choices, scratch: &mut ScratchOwned<B>) -> Option<Column<Standard>>
    where
        B: Kernels<Standard>,
        ScratchOwned<B>: ScratchOwnedBorrow<B>,
    {
        let hidden: &VecZnxOwned<i64> = &self.pool.columns[HIDDEN].data;
        let n: usize = hidden.n();
        let a: &Column<Standard> = self.pool.pick(choose, n, None, FACTOR_BITS)?;
        let (x, size) = (vec_znx_backend_ref::<B, Standard>(&a.data), choose.up_to(4));
        let scalar = VecZnxAsScalarBackendRef::<B, Standard>::as_scalar_znx_backend_ref(hidden, 0, 0);
        let mut prepared = m.svp_ppol_alloc::<Standard>(n, 1, PrepareHint::Reuse);
        B::svp_ppol_prepare(m, &mut prepared.to_backend_mut(), 0, &scalar, 0);
        let mut dft: VecZnxDftOwned<B, Standard> = m.vec_znx_dft_alloc(n, 1, size);
        let dft = &mut dft.to_backend_mut();
        B::vec_znx_dft_apply(m, 1, 0, dft, 0, &x, 0);
        B::svp_apply_dft_to_dft_assign(m, dft, 0, &prepared.to_backend_ref(), 0);
        let to: usize = choose.base2k(a.base2k);
        let (k, offset) = (choose.up_to(size * to), choose.signed(6));
        let addend = choose.chance(50).then_some((&x, 0));
        let mut data = vec_znx_alloc_zeroed::<B, Standard>(n, 1, size);
        let mut res = vec_znx_backend_mut::<B, Standard>(&mut data);
        let scratch = &mut scratch.borrow();
        B::vec_znx_idft_normalize(m, &mut res, to, k, offset, 0, dft, 0, a.base2k, addend, None, scratch);
        drop(res);
        Some(Column {
            data,
            base2k: to,
            bits: to,
        })
    }

    /// Runs the steps `steps` of program `index`, with `at` the place of the current one, and rounds the outputs.
    fn run<B>(&mut self, m: &Module<B>, choices: impl Fn(usize) -> Choices, steps: &[usize], at: &mut usize)
    where
        B: Kernels<Standard>,
        ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
    {
        let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(1 << 20);
        for (place, &step) in steps.iter().enumerate() {
            *at = place;
            let column = self.step(m, &mut choices(step), &mut scratch);
            self.pool.columns.extend(column);
        }
        round_outputs(m, &mut self.pool, &mut scratch);
    }

    /// Declares the operands of the program on `t`, and gives how many they are.
    fn declare(&mut self, t: &Module<Tracer>) -> usize {
        for (index, Column { data, base2k, .. }) in self.pool.columns.iter_mut().enumerate() {
            let (role, holder) = match (index, self.secret) {
                (PADDED, _) => {
                    // `tfhe::public_input` of one column, whatever the features.
                    let layout = CircuitValueLayout {
                        n: N,
                        base2k: *base2k,
                        size: data.size(),
                    };
                    let mut state = state(t);
                    let value: usize = state.operand::<Standard>(CircuitOperandRole::Input, Holder::Public, layout, 1)[0];
                    state.padded.push((value, LWE));
                    limbs::write(&mut state, data, 0, Some(value));
                    continue;
                }
                (HIDDEN, true) => (CircuitOperandRole::Secret, Holder::Anchored),
                (HIDDEN, false) => (CircuitOperandRole::Plaintext, Holder::Private { k: *base2k, bound: None }),
                _ => (CircuitOperandRole::Input, Holder::Public),
            };
            let view = &mut vec_znx_backend_mut::<Tracer, Standard>(data);
            declare_vec_znx(t, role, holder, *base2k, view, 0..1);
        }
        declare_shared(t, &mut self.pool);
        self.pool.columns.len() + 2
    }
}

/// The run of one block `trace` states, ended as a circuit of its own: the same statement and schedule, with its masks.
/// The masks, the noise and the outputs follow the `declared` operands, in that order.
fn assert_single(trace: &TracedChain, traced: &Traced<Standard>, plan: &ReplayPlan, declared: usize) {
    let ByRing::Standard(block) = trace.chain.circuit(0) else {
        unreachable!()
    };
    let masks = traced.circuit.masks();
    assert_eq!(traced.circuit, block.clone().with_masks(masks.to_vec()));
    assert_eq!(*plan, trace.replay.plans[0]);
    let drawn = plan.events.iter().filter_map(|event| match event.kind {
        ColumnEvent::Uniform { k, .. } => Some((event.value.unwrap(), k)),
        _ => None,
    });
    assert!(drawn.eq(masks.iter().map(|mask| (mask.value, mask.k))));
    let order = [
        CircuitOperandRole::Plaintext,
        CircuitOperandRole::Noise,
        CircuitOperandRole::Output,
    ];
    let rank = |operand: &CircuitOperand| order.iter().position(|&role| role == operand.role).expect("a drawn operand");
    assert!(traced.circuit.operands()[declared..].is_sorted_by_key(rank));
    for kept in KEPT {
        plan.clone().prepare(&traced.circuit, kept, &[]).unwrap();
    }
}

#[test]
fn test_random_operand_programs() {
    let (t, m) = (Module::<Tracer>::new(N as u64), Module::<BE>::new(N as u64));
    let (mut kept, mut single) = (0, 0);
    for index in 0..PROGRAMS {
        println!("operand program {index}");
        let choices = |step: usize| Choices::new(&m, index * (STEPS + 1) + step);
        let program = Program::new(&m, &mut choices(STEPS));
        let mut steps: Vec<usize> = (0..STEPS).collect();
        let run = |steps: &[usize], at: &mut usize| {
            begin(&t);
            let mut program: Program = program.clone();
            let declared: usize = program.declare(&t);
            program.run(&t, choices, steps, at);
            (outputs_of(&program.pool).collect::<Vec<Output>>(), declared)
        };
        let (trace, declared) = loop {
            let mut at: usize = 0;
            let traced = catch_unwind(AssertUnwindSafe(|| {
                let (outputs, declared) = run(&steps, &mut at);
                (tracer::end_chain(&t, &outputs), declared)
            }));
            match traced {
                Ok(traced) => break traced,
                Err(refusal) => {
                    let message = refusal.downcast_ref::<&str>().copied();
                    let known = |message| REFUSALS.contains(&message) || STEP_REFUSALS.contains(&message);
                    assert!(message.is_some_and(known), "a refused step: {message:?}");
                    // The last step is the one at fault when only an output is refused.
                    steps.remove(at);
                }
            }
        };
        kept += steps.len();
        if trace.chain.blocks().len() == 1 {
            let (outputs, _) = run(&steps, &mut 0);
            let (traced, plan) = tracer::end_with_replay::<Standard>(&t, &outputs);
            assert_single(&trace, &traced, &plan, declared);
            single += 1;
        }

        let mut values: Program = program.clone();
        values.run(&m, choices, &steps, &mut 0);
        let lwe: &VecZnxOwned<i64> = &values.pool.columns[PADDED].data;
        let mut padded = vec_znx_alloc_zeroed::<BE, Standard>(N, 1, lwe.size());
        for j in 0..lwe.size() {
            padded.at_mut(0, j)[..LWE].copy_from_slice(lwe.at(0, j));
        }
        let [mut feeds, outputs] = feeds_of(&values.pool);
        feeds[PADDED].1 = (vec_znx_backend_ref::<BE, Standard>(&padded), 0);
        let feeds = (feeds.into_iter().chain(outputs))
            .map(|(base2k, feed)| (base2k, ByRing::Standard(feed)))
            .collect();
        let masks = |m: &Module<Capturing<BE>>| {
            for mask in &values.masks {
                mask.draw(m);
            }
        };
        let replay = |m: &Module<Capturing<BE>>| program.clone().run(m, choices, &steps, &mut 0);
        match index % 3 {
            0 => prove::<Values>(&m, &trace, declared, feeds, Some(HIDDEN), masks, replay),
            1 => prove::<Sums>(&m, &trace, declared, feeds, Some(HIDDEN), masks, replay),
            _ => prove::<Carries>(&m, &trace, declared, feeds, Some(HIDDEN), masks, replay),
        }
    }
    assert!(kept > PROGRAMS * STEPS / 2, "most steps are proven");
    assert!(single > PROGRAMS / 4, "many programs are one block");
}
