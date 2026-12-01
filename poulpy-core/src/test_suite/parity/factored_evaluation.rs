//! Factored-program schedule parity with a small exact-integer policy.
//!
//! Core owns the schedule; schemes own arithmetic, scaling and key selection.
//! This policy stores exact integers in backend buffers, transfers them through
//! the backend API, and checks scheduling independently of CKKS arithmetic.

use crate::{
    GLWEFactoredEvaluation, GLWEFactoredOps, GLWEFactoredPrepare,
    layouts::{
        BackendGLWE, Base2K, Degree, EncodedFactoredPolynomial, Factor, FactorStep, FactorUpdate, FactoredPolynomial, GLWEAlloc,
        GLWEBackendRef, GLWELayout, GLWEPlaintextInfos, GLWEPlaintextMeta, GLWETensorKeyPreparedBackendRef, GLWEToBackendMut,
        GLWEToBackendRef, GetTensorKey, LWEInfos, ModuleCoreAlloc, Parity, Rank, Scale, TorusPrecision,
    },
    test_suite::parity::{ParityBackend, ParityShapes},
};
use anyhow::{Result, bail};
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, Module, Ring, ScratchArena, ScratchOwned},
    test_suite::TestParams,
};
use std::cell::{Cell, RefCell};

/// The integer an exact value holds in its first word, its budget, stored as its `k`, and its scale, stored as its
/// plaintext metadata.
fn read<BE: Backend, Rg: Ring>(a: &GLWEBackendRef<'_, BE, Rg>) -> (i64, usize, usize) {
    let mut word = [0; 8];
    BE::copy_view_to_host(a.data().data(), &mut word);
    let Scale::Log(delta) = a.plaintext_meta().unwrap_or_default().scale;
    (i64::from_ne_bytes(word), a.k().as_usize(), delta)
}

struct Value<BE: Backend, Rg: Ring> {
    data: BackendGLWE<BE, Rg>,
}

impl<BE: Backend, Rg: Ring> Value<BE, Rg> {
    fn read(&self) -> (i64, usize, usize) {
        read::<BE, Rg>(&self.to_backend_ref())
    }
    fn write(&mut self, (value, budget, delta): (i64, usize, usize)) {
        BE::copy_from_host(self.data.data_mut().data_mut(), bytemuck::cast_slice(&[value]));
        self.label(budget, delta);
    }
    fn label(&mut self, budget: usize, delta: usize) {
        self.data.k = budget.into();
        self.data.plaintext_meta = Some(GLWEPlaintextMeta {
            scale: Scale::Log(delta),
            ..Default::default()
        });
    }
    fn noise(&self) -> Option<crate::ComponentNoise> {
        self.data.noise()
    }
    fn set_noise(&mut self, noise: Option<crate::ComponentNoise>) {
        GLWEToBackendMut::<BE, Rg>::set_noise(&mut self.data, noise)
    }
    fn snapshot(&self) -> ((i64, usize, usize), Option<crate::ComponentNoise>) {
        (self.read(), self.noise())
    }
}

impl<BE: Backend, Rg: Ring> GLWEToBackendRef<BE, Rg> for Value<BE, Rg> {
    fn to_backend_ref(&self) -> GLWEBackendRef<'_, BE, Rg> {
        GLWEToBackendRef::<BE, Rg>::to_backend_ref(&self.data)
    }
}

fn value<BE: ParityBackend<Rg>, Rg: Ring>(module: &Module<BE>, value: i64, budget: usize) -> Value<BE, Rg>
where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64>,
{
    let data = module.glwe_alloc_from_infos(&GLWELayout {
        n: Degree(1),
        base2k: Base2K(12),
        k: TorusPrecision(12),
        rank: Rank(0),
    });
    let mut out = Value { data };
    out.write((value, budget, 3));
    out.set_noise(Some(crate::ComponentNoise::from_secret_at(
        crate::Distribution::TernaryProb(0.5),
        TorusPrecision(12),
        0,
    )));
    out
}

struct NoKey;
impl<BE: Backend, Rg: Ring> GetTensorKey<BE, Rg> for NoKey {
    fn lookup_tensor_key(&self, _: TorusPrecision) -> crate::Result<GLWETensorKeyPreparedBackendRef<'_, BE, Rg>> {
        panic!("exact scalar policy must not request a cryptographic key")
    }
}

#[derive(Default)]
struct ExactOps {
    fused: bool,
    fail: bool,
    prepared: Cell<usize>,
    finished: Cell<usize>,
    released: RefCell<Vec<usize>>,
}

type Exact<BE, Rg> = Value<BE, Rg>;

impl<BE: Backend, Rg: Ring> GLWEFactoredPrepare<BE, Rg> for ExactOps {
    type Prepared = (i64, usize);
    fn prepare_right(
        &self,
        _: &Module<BE>,
        dst: &mut Self::Prepared,
        a: &GLWEBackendRef<'_, BE, Rg>,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        self.prepared.set(self.prepared.get() + 1);
        let (a, budget, _) = read::<BE, Rg>(a);
        *dst = (a, budget);
        Ok(())
    }
    fn release(&self, value: usize) {
        self.released.borrow_mut().push(value);
    }
}

impl<BE: Backend, Rg: Ring> GLWEFactoredOps<BE, Exact<BE, Rg>, Exact<BE, Rg>, Rg> for ExactOps {
    fn reset(&self, dst: &mut Exact<BE, Rg>, like: &GLWEBackendRef<'_, BE, Rg>) {
        let (_, budget, delta) = read::<BE, Rg>(like);
        dst.label(budget, delta);
    }
    fn copy(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        a: &GLWEBackendRef<'_, BE, Rg>,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        dst.write(read::<BE, Rg>(a));
        Ok(())
    }
    fn zero_like(&self, _: &Module<BE>, dst: &mut Exact<BE, Rg>, seed: &GLWEBackendRef<'_, BE, Rg>) -> Result<()> {
        let (_, budget, delta) = read::<BE, Rg>(seed);
        dst.write((0, budget, delta));
        Ok(())
    }
    fn square_into<H: GetTensorKey<BE, Rg>>(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        a: &GLWEBackendRef<'_, BE, Rg>,
        _: &H,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let (a, budget, delta) = read::<BE, Rg>(a);
        dst.write((a * a, budget - 1, delta));
        Ok(())
    }
    fn square_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        _: &H,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let (d, budget, delta) = dst.read();
        dst.write((d * d, budget - 1, delta));
        Ok(())
    }
    fn mul_into<H: GetTensorKey<BE, Rg>>(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        a: &GLWEBackendRef<'_, BE, Rg>,
        b: &GLWEBackendRef<'_, BE, Rg>,
        _: &H,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let ((a, a_budget, delta), (b, b_budget, _)) = (read::<BE, Rg>(a), read::<BE, Rg>(b));
        dst.write((a * b, a_budget.min(b_budget) - 1, delta));
        Ok(())
    }
    fn mul_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        b: &GLWEBackendRef<'_, BE, Rg>,
        _: &H,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let ((d, d_budget, delta), (b, b_budget, _)) = (dst.read(), read::<BE, Rg>(b));
        dst.write((d * b, d_budget.min(b_budget) - 1, delta));
        Ok(())
    }
    fn mul_prepared_assign<H: GetTensorKey<BE, Rg>>(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        b: &Self::Prepared,
        _: &H,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let (d, budget, delta) = dst.read();
        dst.write((d * b.0, budget.min(b.1) - 1, delta));
        Ok(())
    }
    fn try_weighted_sum(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        operands: &[GLWEBackendRef<'_, BE, Rg>],
        _: &[usize],
        coefficients: &[usize],
        table: &[Exact<BE, Rg>],
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<bool> {
        if self.fail {
            bail!("policy sentinel");
        }
        let (true, Some(seed)) = (self.fused, operands.last()) else {
            return Ok(false);
        };
        let (_, budget, delta) = read::<BE, Rg>(seed);
        let sum = operands
            .iter()
            .zip(coefficients)
            .map(|(a, &c)| read::<BE, Rg>(a).0 * table[c].read().0)
            .sum();
        dst.write((sum, budget, delta));
        Ok(true)
    }
    fn add_assign(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        a: &GLWEBackendRef<'_, BE, Rg>,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let ((d, d_budget, delta), (a, a_budget, _)) = (dst.read(), read::<BE, Rg>(a));
        dst.write((d + a, d_budget.min(a_budget), delta));
        Ok(())
    }
    fn sub_assign(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        a: &GLWEBackendRef<'_, BE, Rg>,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let ((d, d_budget, delta), (a, a_budget, _)) = (dst.read(), read::<BE, Rg>(a));
        dst.write((d - a, d_budget.min(a_budget), delta));
        Ok(())
    }
    fn add_plaintext(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        pt: &Exact<BE, Rg>,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let ((d, budget, delta), (pt, ..)) = (dst.read(), pt.read());
        dst.write((d + pt, budget, delta));
        Ok(())
    }
    fn mul_add_plaintext(
        &self,
        _: &Module<BE>,
        dst: &mut Exact<BE, Rg>,
        a: &GLWEBackendRef<'_, BE, Rg>,
        pt: &Exact<BE, Rg>,
        _: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        let ((d, d_budget, delta), (a, a_budget, _), (pt, ..)) = (dst.read(), read::<BE, Rg>(a), pt.read());
        dst.write((d + a * pt, d_budget.min(a_budget), delta));
        Ok(())
    }
    fn mul_pow2(&self, _: &Module<BE>, dst: &mut Exact<BE, Rg>, bits: u32, _: &mut ScratchArena<'_, BE>) -> Result<()> {
        let (d, budget, delta) = dst.read();
        dst.write((d << bits, budget, delta));
        Ok(())
    }
    fn finish(&self, dst: &mut Exact<BE, Rg>) {
        self.finished.set(self.finished.get() + 1);
        dst.set_noise(None);
    }
}

/// A compiled BSGS program: degree, block sizes, fold, preparations and the result's budget per parity.
type Case = (usize, &'static [usize], bool, usize, [usize; 3]);

/// The value, budget and scale of the result, the preparations and the released values, in release order.
type Outcome = (i64, usize, usize, usize, Vec<usize>);

/// A prepared slot of the exact policy: the operand's integer and budget.
type Slot = (i64, usize);

fn evaluate<BE: ParityBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    ops: &ExactOps,
    res: &mut Exact<BE, Rg>,
    inputs: &[Exact<BE, Rg>],
    temporaries: &mut [Exact<BE, Rg>],
    prepared: &mut [Slot],
    encoded: &EncodedFactoredPolynomial<'_, Exact<BE, Rg>>,
) -> Result<()>
where
    Module<BE>: GLWEFactoredEvaluation<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let inputs: Vec<_> = inputs.iter().collect();
    let mut scratch = ScratchOwned::<BE>::alloc(0); // The exact policy needs no arena storage.
    module.glwe_eval_factored(
        res,
        &inputs,
        temporaries,
        prepared,
        encoded,
        ops,
        &NoKey,
        &mut scratch.borrow(),
    )
}

/// Runs `program` with exactly its temporaries and prepared slots and checks the outcome every program shares: the inputs keep their
/// tags, every step but the last is released once and every step but a preparation finishes once.
fn run<BE: ParityBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    ops: &ExactOps,
    inputs: &[Exact<BE, Rg>],
    encoded: &EncodedFactoredPolynomial<'_, Exact<BE, Rg>>,
) -> Outcome
where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64> + GLWEFactoredEvaluation<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let program = encoded.program();
    let mut temporaries: Vec<_> = (0..program.temporaries()).map(|_| value(module, -77, 0)).collect();
    let mut prepared = vec![(0, 0); program.prepared_operands()];
    let mut res = value(module, -99, 1);
    evaluate(module, ops, &mut res, inputs, &mut temporaries, &mut prepared, encoded).unwrap();
    assert_eq!(res.noise(), None);
    assert!(inputs.iter().all(|a| a.noise().is_some()), "an input was written");
    let mut released = ops.released.borrow().clone();
    released.sort_unstable();
    let values = program.input_count()..program.input_count() + program.steps().len() - 1;
    assert_eq!(released, values.collect::<Vec<_>>());
    let ciphertexts = program
        .steps()
        .iter()
        .filter(|s| !matches!(s.factor, Factor::PrepareRight(_)))
        .count();
    assert_eq!(ops.finished.get(), ciphertexts);
    let (value, budget, delta) = res.read();
    (value, budget, delta, ops.prepared.get(), ops.released.take())
}

/// Runs a refused evaluation and checks that it wrote neither the result nor a temporary nor a prepared slot.
fn refuse<BE: ParityBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    ops: &ExactOps,
    inputs: &[Exact<BE, Rg>],
    (temporaries, prepared): (usize, usize),
    encoded: &EncodedFactoredPolynomial<'_, Exact<BE, Rg>>,
    expected: &str,
) where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64> + GLWEFactoredEvaluation<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let mut temporaries: Vec<_> = (0..temporaries).map(|_| value(module, -77, 0)).collect();
    let mut res = value(module, -99, 1);
    let snapshot = |res: &Exact<BE, Rg>, temporaries: &[Exact<BE, Rg>]| {
        (res.snapshot(), temporaries.iter().map(Value::snapshot).collect::<Vec<_>>())
    };
    let before = snapshot(&res, &temporaries);
    let slots: Vec<Slot> = (0..prepared as i64).map(|i| (-55 - i, 7)).collect();
    let mut prepared = slots.clone();
    let error = evaluate(module, ops, &mut res, inputs, &mut temporaries, &mut prepared, encoded).unwrap_err();
    assert_eq!(error.to_string(), expected);
    assert_eq!(snapshot(&res, &temporaries), before);
    assert_eq!(prepared, slots, "a refused evaluation wrote a prepared slot");
}

/// A program over `x = 3` and `y = 2` of every factor kind but the zero and the weighted sum, with products in place
/// and into a free temporary, and a prepared product as its last step.
fn handwritten() -> FactoredPolynomial {
    use Factor::*;
    use FactorUpdate::*;
    FactoredPolynomial::new(
        2,
        vec![2],
        vec![
            FactorStep::new(PrepareRight(1), []),
            FactorStep::new(Square(0), [MulPow2(1)]),
            FactorStep::new(Square(3), []),
            FactorStep::new(Product(0, 1), [Sub(4)]),
            FactorStep::new(Value(5), [AddPlaintext((0, 0))]),
            FactorStep::new(PreparedProduct(5, 2), [Add(6)]),
            FactorStep::new(Product(7, 6), [MulAddPlaintext(0, (0, 1))]),
            FactorStep::new(PreparedProduct(1, 2), [Sub(8), MulPow2(2)]),
        ],
    )
    .unwrap()
}

fn exercise<BE: ParityBackend<Rg>, Rg: Ring>(module: &Module<BE>) -> Vec<Outcome>
where
    Module<BE>: ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = i64> + GLWEFactoredEvaluation<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    // x = 2: power p holds 2^p at budget 30 - p.
    let power = |p: usize| value(module, 1 << p, 30 - p);
    let coefficient = |block: usize, j: usize| ((5 * block + 3 * j) % 11) as i64 - 5;
    let mut out = Vec::new();
    let cases: [Case; 4] = [
        (3, &[4], false, 0, [27, 28, 27]),
        (0, &[1], false, 0, [29, 29, 29]),
        (7, &[2, 2, 2, 2], false, 2, [25, 25, 25]),
        (8, &[4, 4, 1], true, 1, [22, 22, 22]),
    ];
    for fused in [false, true] {
        for (parity_index, parity) in [Parity::Full, Parity::Even, Parity::Odd].into_iter().enumerate() {
            for &(degree, sizes, fold, preparations, budgets) in &cases {
                let bsgs = FactoredPolynomial::bsgs(degree, parity, sizes, fold).unwrap();
                let inputs: Vec<_> = bsgs.powers().iter().map(|&p| power(p)).collect();
                let tables = sizes
                    .iter()
                    .enumerate()
                    .map(|(block, &n)| (0..n).map(|j| value(module, coefficient(block, j), 30)).collect())
                    .collect();
                let read = |block: usize, j: usize| match parity {
                    _ if fold && block == sizes.len() - 1 => true,
                    Parity::Full => true,
                    Parity::Even => j.is_multiple_of(2),
                    Parity::Odd => j % 2 == 1,
                };
                let expected: i64 = sizes
                    .iter()
                    .enumerate()
                    .flat_map(|(block, &n)| (0..n).map(move |j| (block, j)))
                    .filter(|&(block, j)| read(block, j))
                    .map(|(block, j)| coefficient(block, j) << (block * sizes[0] + j))
                    .sum();
                let encoded = bsgs.program().owned(tables).unwrap();
                let ops = ExactOps {
                    fused,
                    ..Default::default()
                };
                let outcome = run(module, &ops, &inputs, &encoded);
                assert_eq!((outcome.0, outcome.1, outcome.2), (expected, budgets[parity_index], 3));
                assert_eq!(outcome.3, preparations);
                out.push(outcome);
            }
        }
    }

    let program = handwritten();
    let table = vec![vec![value(module, 5, 30), value(module, -7, 30)]];
    let encoded = program.owned(table).unwrap();
    let inputs = [value(module, 3, 29), value(module, 2, 28)];
    let outcome = run(module, &ExactOps::default(), &inputs, &encoded);
    assert_eq!(outcome, (-1188048, 25, 3, 1, vec![3, 4, 5, 6, 7, 2, 8]));
    out.push(outcome);

    let ops = ExactOps::default();
    refuse(
        module,
        &ops,
        &inputs[..1],
        (2, 1),
        &encoded,
        "the program reads 2 inputs, 1 given",
    );
    refuse(
        module,
        &ops,
        &inputs,
        (1, 1),
        &encoded,
        "the program needs 2 temporaries, 1 given",
    );
    refuse(
        module,
        &ops,
        &inputs,
        (2, 0),
        &encoded,
        "the program needs 1 prepared slots, 0 given",
    );
    let bsgs = FactoredPolynomial::bsgs(3, Parity::Full, &[4], false).unwrap();
    let inputs: Vec<_> = bsgs.powers().iter().map(|&p| power(p)).collect();
    let encoded = bsgs
        .program()
        .owned(vec![(0..4).map(|j| value(module, j, 30)).collect()])
        .unwrap();
    let failing = ExactOps {
        fail: true,
        ..Default::default()
    };
    // A policy error leaves the result unwritten; the temporaries are the evaluation's own.
    let mut temporaries = vec![value(module, -77, 0)];
    let mut res = value(module, -99, 1);
    let before = res.snapshot();
    let error = evaluate(module, &failing, &mut res, &inputs, &mut temporaries, &mut [], &encoded).unwrap_err();
    assert_eq!(error.to_string(), "policy sentinel");
    assert_eq!(res.snapshot(), before);
    out
}

/// The factored schedule agrees with the selected comparison backend and exact
/// integer expectations: compiled BSGS programs of every parity, with and
/// without the fold and the one-pass weighted sum, and a hand-written program of
/// every other factor and update, through results, metadata, preparations,
/// releases, zero scratch and the refusals before any write.
pub fn test_glwe_eval_factored_parity<BR: ParityBackend<Rg>, BT: ParityBackend<Rg>, Rg: Ring>(
    _: &TestParams,
    _: &ParityShapes,
    r: &Module<BR>,
    t: &Module<BT>,
) where
    Module<BR>: ModuleCoreAlloc<OwnedBuf = BR::OwnedBuf, ZnxWord = i64> + GLWEFactoredEvaluation<BR, Rg>,
    Module<BT>: ModuleCoreAlloc<OwnedBuf = BT::OwnedBuf, ZnxWord = i64> + GLWEFactoredEvaluation<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert_eq!(exercise(r), exercise(t));
}
