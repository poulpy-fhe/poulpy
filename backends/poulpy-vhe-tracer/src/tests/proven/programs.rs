//! Random programs over the kernels of `poulpy-hal`, traced, then proven on the values of a numeric run: a kernel
//! whose symbols say anything but what its arithmetic computes gives a circuit its own run does not satisfy.

use std::panic::{AssertUnwindSafe, catch_unwind};

use poulpy_hal::{
    api::{VecZnxCIEmbed, VecZnxCITrace, VmpPMatAlloc},
    layouts::{
        CnvDftAccTerm, MatZnxToBackendMut, Ring, VecZnxBigOwned, VecZnxDftBackendMut, VecZnxDftOwned, VecZnxOwned,
        VmpPMatToBackendMut, VmpPMatToBackendRef, vec_znx_alloc_zeroed, vec_znx_reborrow_backend_mut,
    },
    oep::HalVmpImpl,
};

use super::*;
use crate::Output;

mod operands;

/// The degrees of a program that maps columns: the invariant ring of the first embeds in the second.
const DEGREES: [usize; 2] = [16, 32];
/// Rows, input columns, output columns and limbs of the key of a program.
const KEY: [usize; 4] = [3, 2, 2, 3];
/// Bits of a digit that a product takes, and that any other kernel takes.
const FACTOR_BITS: usize = 24;
const DIGIT_BITS: usize = 50;
/// Programs of a test, enough for each kernel to be in tens of them.
const PROGRAMS: usize = 400;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    /// One ring at one degree.
    Standard,
    Invariant,
    /// Both rings and both degrees, with the maps between them.
    Mapped,
    /// Columns of two radix widths, whose limbs a kernel may read at the other one.
    Radixes,
}

/// The choices of a program, the same for every backend that runs it.
struct Choices(Source);

impl Choices {
    fn new(m: &Module<BE>, program: usize) -> Self {
        let mut seed = [0; 32];
        seed[..8].copy_from_slice(&(program as u64).to_le_bytes());
        Self(m.source(seed))
    }

    fn below(&mut self, n: usize) -> usize {
        (self.0.next_i64() as u64 % n as u64) as usize
    }

    /// One of `1..=n`.
    fn up_to(&mut self, n: usize) -> usize {
        1 + self.below(n)
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn signed(&mut self, bound: usize) -> i64 {
        self.below(2 * bound + 1) as i64 - bound as i64
    }

    fn galois(&mut self, n: usize) -> i64 {
        match self.below(4) {
            0 => 1,
            1 => -1,
            _ => self.signed(2 * n) | 1,
        }
    }

    /// A window over `size` limbs: its first limb, its step and its count.
    fn window(&mut self, size: usize) -> (usize, usize, usize) {
        if self.chance(50) {
            return (0, 1, size);
        }
        let (offset, step) = (self.below(size), self.up_to(2));
        (offset, step, self.up_to((size - offset).div_ceil(step)))
    }

    fn base2k(&mut self, own: usize) -> usize {
        [own, own, 7, 13][self.below(4)]
    }
}

/// A column, its radix width and a bound on the bits of its digits.
#[derive(Clone)]
struct Column<R: Ring> {
    data: VecZnxOwned<i64, R>,
    base2k: usize,
    bits: usize,
}

/// The columns of a program in one ring: the declared ones, then one a step, then its outputs.
#[derive(Clone)]
struct Pool<R: Ring> {
    columns: Vec<Column<R>>,
    declared: usize,
    outputs: usize,
    key: MatZnx<Buf, i64, R>,
    constant: VecZnxOwned<i64, R>,
    base2k: usize,
}

impl<R: Ring> Pool<R> {
    /// A pool of declared columns with random digits, one a degree of `degrees`.
    fn new(m: &Module<BE>, choose: &mut Choices, degrees: &[usize], base2k: usize) -> Self {
        let [rows, cols_in, cols_out, size] = KEY;
        let digit = |choose: &mut Choices, base2k: usize| choose.0.next_i64() >> (64 - base2k);
        let mut key: MatZnx<Buf, i64, R> = m.mat_znx_alloc(DEGREES[0], rows, cols_in, cols_out, size);
        let mut constant = vec_znx_alloc_zeroed::<BE, R>(1, 1, 2);
        for word in key.raw_mut().iter_mut().chain(constant.raw_mut()) {
            *word = digit(choose, base2k);
        }
        let columns: Vec<Column<R>> = degrees
            .iter()
            .map(|&n| {
                let mut data = vec_znx_alloc_zeroed::<BE, R>(n, 1, choose.up_to(4));
                data.raw_mut().iter_mut().for_each(|word| *word = digit(choose, base2k));
                Column {
                    data,
                    base2k,
                    bits: base2k,
                }
            })
            .collect();
        Self {
            declared: columns.len(),
            outputs: 0,
            columns,
            key,
            constant,
            base2k,
        }
    }

    /// A column of degree `n` whose digits have at most `bits` bits, more often a recent one, at radix width
    /// `base2k` when it is given.
    fn pick(&self, choose: &mut Choices, n: usize, base2k: Option<usize>, bits: usize) -> Option<&Column<R>> {
        let fits = |c: &&Column<R>| c.data.n() == n && c.bits <= bits && base2k.is_none_or(|base2k| base2k == c.base2k);
        let fit: Vec<&Column<R>> = self.columns.iter().filter(fits).collect();
        let last: usize = if choose.chance(60) { fit.len().min(3) } else { fit.len() };
        (last > 0).then(|| fit[fit.len() - 1 - choose.below(last)])
    }

    fn written(&self) -> &[Column<R>] {
        &self.columns[self.columns.len() - self.outputs..]
    }
}

#[derive(Clone)]
struct Pools {
    standard: Pool<Standard>,
    invariant: Pool<ConjugateInvariant>,
}

impl Pools {
    fn new(m: &Module<BE>, choose: &mut Choices, family: Family) -> Self {
        let base2k: usize = [9, 12][choose.below(2)];
        let [n, large] = DEGREES;
        let degrees: [usize; 4] = if family == Family::Mapped {
            [n, large, n, large]
        } else {
            [n; 4]
        };
        let mut standard = Pool::new(m, choose, &degrees, base2k);
        if family == Family::Radixes {
            let mut foreign = Pool::new(m, choose, &[n; 2], 21 - base2k);
            standard.columns.append(&mut foreign.columns);
            standard.declared = standard.columns.len();
        }
        Self {
            standard,
            invariant: Pool::new(m, choose, &[n; 2], base2k),
        }
    }
}

/// The kernels a program is made of in the ring `R`.
trait Kernels<R: Ring>:
    Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>
    + HalVecZnxImpl<R>
    + HalVecZnxMonomialImpl
    + HalVecZnxBigImpl<R>
    + HalVecZnxDftImpl<R>
    + HalSvpImpl<R>
    + HalVmpImpl<R>
    + HalCnvImpl<R>
{
}

impl<R: Ring, B> Kernels<R> for B where
    B: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>
        + HalVecZnxImpl<R>
        + HalVecZnxMonomialImpl
        + HalVecZnxBigImpl<R>
        + HalVecZnxDftImpl<R>
        + HalSvpImpl<R>
        + HalVmpImpl<R>
        + HalCnvImpl<R>
{
}

/// A ring of a program, with the products by a monomial only the standard one has.
trait ProgramRing: Ring {
    /// `res = X^k * a`, or `(X^k - 1) * a`, by the kernel `kind`, or `None` in the invariant ring.
    fn monomial<B: Kernels<Standard>>(
        m: &Module<B>,
        kind: usize,
        k: i64,
        res: &mut VecZnxOwned<i64, Self>,
        a: &VecZnxOwned<i64, Self>,
        scratch: &mut ScratchOwned<B>,
    ) -> Option<()>
    where
        ScratchOwned<B>: ScratchOwnedBorrow<B>;
}

impl ProgramRing for ConjugateInvariant {
    fn monomial<B: Kernels<Standard>>(
        _: &Module<B>,
        _: usize,
        _: i64,
        _: &mut VecZnxOwned<i64, Self>,
        _: &VecZnxOwned<i64, Self>,
        _: &mut ScratchOwned<B>,
    ) -> Option<()>
    where
        ScratchOwned<B>: ScratchOwnedBorrow<B>,
    {
        None
    }
}

impl ProgramRing for Standard {
    fn monomial<B: Kernels<Standard>>(
        m: &Module<B>,
        kind: usize,
        k: i64,
        res: &mut VecZnxOwned<i64, Self>,
        a: &VecZnxOwned<i64, Self>,
        scratch: &mut ScratchOwned<B>,
    ) -> Option<()>
    where
        ScratchOwned<B>: ScratchOwnedBorrow<B>,
    {
        let (res, a) = (&mut vec_znx_backend_mut::<B, _>(res), &vec_znx_backend_ref::<B, _>(a));
        B::vec_znx_copy(m, res, 0, a, 0);
        match kind {
            0 => B::vec_znx_rotate(m, k, res, 0, a, 0),
            1 => B::vec_znx_rotate_assign(m, k, res, 0, &mut scratch.borrow()),
            2 => B::vec_znx_mul_xp_minus_one(m, k, res, 0, a, 0),
            _ => B::vec_znx_mul_xp_minus_one_assign(m, k, res, 0, &mut scratch.borrow()),
        }
        Some(())
    }
}

/// A backend running a program in the ring `R` at the degree `n`.
struct Runner<'a, B: Backend, R: Ring> {
    m: &'a Module<B>,
    choose: &'a mut Choices,
    scratch: &'a mut ScratchOwned<B>,
    pool: &'a Pool<R>,
    n: usize,
    /// Whether an operand may have another radix width than the one it is read at.
    radixes: bool,
}

impl<'a, B, R> Runner<'a, B, R>
where
    R: ProgramRing,
    B: Kernels<R> + Kernels<Standard>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    /// One random step, unless the pool has no operand for it.
    fn step(&mut self) -> Option<Column<R>> {
        match self.choose.below(10) {
            0..=3 => self.linear(),
            4..=6 => self.rounding(),
            _ => self.product(),
        }
    }

    fn alloc(&mut self, size: usize) -> VecZnxOwned<i64, R> {
        vec_znx_alloc_zeroed::<B, R>(self.n, 1, size)
    }

    /// An operand of a kernel that reads it at the radix width `base2k`.
    fn operand(&mut self, base2k: usize, bits: usize) -> Option<&'a Column<R>> {
        let base2k = (!self.radixes || self.choose.chance(90)).then_some(base2k);
        self.pool.pick(self.choose, self.n, base2k, bits)
    }

    /// Sums, negations, automorphisms, rotations, copies of limbs and operands of a smaller degree.
    fn linear(&mut self) -> Option<Column<R>> {
        let (m, n) = (self.m, self.n);
        let a: &Column<R> = self.pool.pick(self.choose, n, None, DIGIT_BITS)?;
        let embeds: bool = n == DEGREES[1] && self.choose.chance(30);
        let b: &Column<R> = match embeds {
            true => self.pool.pick(self.choose, DEGREES[0], Some(a.base2k), DIGIT_BITS)?,
            false => self.operand(a.base2k, DIGIT_BITS)?,
        };
        let size: usize = self.choose.up_to(5);
        let mut data = self.alloc(size);
        let kind: usize = self.choose.below(if embeds { 7 } else { 14 });
        let bits: usize = a.bits.max(b.bits) + 1;
        let base2k: usize = a.base2k;
        if kind == 11 {
            let (kind, k) = (self.choose.below(4), self.choose.signed(4 * n));
            R::monomial(m, kind, k, &mut data, &a.data, self.scratch)?;
            return Some(Column { data, base2k, bits });
        }
        let mut res = vec_znx_backend_mut::<B, R>(&mut data);
        let (x, y) = (&vec_znx_backend_ref::<B, R>(&a.data), &vec_znx_backend_ref::<B, R>(&b.data));
        B::vec_znx_copy(m, &mut res, 0, x, 0);
        match kind {
            0 => B::vec_znx_add(m, &mut res, 0, x, 0, y, 0),
            1 => B::vec_znx_add(m, &mut res, 0, y, 0, x, 0),
            2 => B::vec_znx_sub(m, &mut res, 0, x, 0, y, 0),
            3 => B::vec_znx_sub(m, &mut res, 0, y, 0, x, 0),
            4 => B::vec_znx_add_assign(m, &mut res, 0, y, 0),
            5 => B::vec_znx_sub_assign(m, &mut res, 0, y, 0),
            6 => B::vec_znx_sub_negate_assign(m, &mut res, 0, y, 0),
            7 => B::vec_znx_negate(m, &mut res, 0, y, 0),
            8 => B::vec_znx_negate_assign(m, &mut res, 0),
            9 => B::vec_znx_automorphism(m, self.choose.galois(n), &mut res, 0, y, 0),
            10 => B::vec_znx_automorphism_assign(m, self.choose.galois(n), &mut res, 0, &mut self.scratch.borrow()),
            kind => {
                let (offset, step, count) = self.choose.window(b.data.size());
                let y = &vec_znx_backend_ref::<B, R>(&b.data).window_limbs(offset, step, count);
                let (offset, step, count) = self.choose.window(size);
                let res = &mut vec_znx_reborrow_backend_mut::<B, R>(&mut res).window_limbs(offset, step, count);
                match kind {
                    12 => B::vec_znx_copy(m, res, 0, y, 0),
                    _ => B::vec_znx_add_assign(m, res, 0, y, 0),
                }
            }
        }
        drop(res);
        Some(Column { data, base2k, bits })
    }

    /// Normalizations between windows of limbs, shifts and gadget digits.
    fn rounding(&mut self) -> Option<Column<R>> {
        let (m, n) = (self.m, self.n);
        let a: &Column<R> = self.pool.pick(self.choose, n, None, DIGIT_BITS)?;
        let b: &Column<R> = self.operand(a.base2k, DIGIT_BITS)?;
        let base2k: usize = a.base2k;
        let mut size: usize = self.choose.up_to(5);
        let kind: usize = self.choose.below(14);
        let k_digit: usize = self.choose.up_to(2 * base2k);
        if kind == 13 {
            size = self.choose.up_to(3) * k_digit.div_ceil(base2k);
        }
        let mut data = self.alloc(size);
        let mut res = vec_znx_backend_mut::<B, R>(&mut data);
        let x = vec_znx_backend_ref::<B, R>(&a.data);
        B::vec_znx_copy(m, &mut res, 0, &vec_znx_backend_ref::<B, R>(&b.data), 0);
        let (k, offset) = (self.choose.below(3 * base2k), self.choose.signed(20));
        let (k_res, window) = (self.choose.up_to(size * base2k), self.choose.window(size));
        let scratch = &mut self.scratch.borrow();
        match kind {
            0..=2 => {
                let (first, step, count) = self.choose.window(a.data.size());
                let x = x.window_limbs(first, step, count);
                let (first, step, count) = window;
                let to: usize = if count == size { self.choose.base2k(base2k) } else { base2k };
                let k: usize = self.choose.up_to(count * to);
                B::vec_znx_normalize(
                    m,
                    &mut vec_znx_reborrow_backend_mut::<B, R>(&mut res).window_limbs(first, step, count),
                    to,
                    k,
                    offset,
                    0,
                    &x,
                    base2k,
                    0,
                    scratch,
                );
                let bits: usize = if count == size { to } else { b.bits.max(to) };
                drop(res);
                return Some(Column { data, base2k: to, bits });
            }
            3 => B::vec_znx_normalize_assign(m, base2k, k_res, 0, &mut res, 0, scratch),
            4 => B::vec_znx_normalize_assign(m, base2k, size * base2k, -(k as i64), &mut res, 0, scratch),
            5 => B::vec_znx_rsh(m, base2k, k, &mut res, 0, &x, 0, scratch),
            6 => B::vec_znx_rsh_add(m, base2k, k, &mut res, 0, &x, 0, scratch),
            7 => B::vec_znx_rsh_sub(m, base2k, k, &mut res, 0, &x, 0, scratch),
            8 => B::vec_znx_lsh(m, base2k, k, &mut res, 0, &x, 0, scratch),
            9 => B::vec_znx_lsh_add(m, base2k, k, &mut res, 0, &x, 0, scratch),
            10 => B::vec_znx_lsh_sub(m, base2k, k, &mut res, 0, &x, 0, scratch),
            11 => B::vec_znx_rsh_assign(m, base2k, k, &mut res, 0, scratch),
            12 => B::vec_znx_lsh_assign(m, base2k, k, &mut res, 0, scratch),
            _ => B::vec_znx_gadget_decompose(m, &mut res, 0, &x, 0, base2k, k_digit, scratch),
        }
        drop(res);
        Some(Column {
            data,
            base2k,
            bits: b.bits.max(base2k) + 1,
        })
    }

    /// A sum of products in the transform domain, then of wide words, rounded once.
    fn product(&mut self) -> Option<Column<R>> {
        let (m, n) = (self.m, self.n);
        let base2k: usize = self.pool.pick(self.choose, n, None, FACTOR_BITS)?.base2k;
        let (size, dft_size) = (self.choose.up_to(5), self.choose.up_to(5));
        let mut sum: VecZnxDftOwned<B, R> = m.vec_znx_dft_alloc(n, 1, dft_size);
        B::vec_znx_dft_zero(m, &mut sum.to_backend_mut(), 0);
        for _ in 0..self.choose.up_to(3) {
            let term = self.term(base2k, dft_size)?;
            let (acc, term) = (&mut sum.to_backend_mut(), &term.to_backend_ref());
            match self.choose.below(3) {
                0 => B::vec_znx_dft_add_assign(m, acc, 0, term, 0),
                1 => B::vec_znx_dft_sub_assign(m, acc, 0, term, 0),
                _ => B::vec_znx_dft_sub_negate_assign(m, acc, 0, term, 0),
            }
        }
        let to: usize = self.choose.base2k(base2k);
        let (k, offset) = (self.choose.up_to(size * to), self.choose.signed(20));
        let addend = vec_znx_backend_ref::<B, R>(&self.operand(base2k, DIGIT_BITS)?.data);
        let mut data = self.alloc(size);
        let mut res = vec_znx_backend_mut::<B, R>(&mut data);
        if self.choose.chance(30) {
            let addend = self.choose.chance(50).then_some((&addend, 0));
            let (sum, scratch) = (&mut sum.to_backend_mut(), &mut self.scratch.borrow());
            B::vec_znx_idft_normalize(m, &mut res, to, k, offset, 0, sum, 0, base2k, addend, None, scratch);
        } else {
            let mut wide: VecZnxBigOwned<B, R> = m.vec_znx_big_alloc(n, 1, self.choose.up_to(5));
            let scratch = &mut self.scratch.borrow();
            B::vec_znx_idft_apply(m, &mut wide.to_backend_mut(), 0, &sum.to_backend_ref(), 0, scratch);
            for _ in 0..self.choose.below(4) {
                wide = self.wide(wide, base2k, &addend);
            }
            let (wide, scratch) = (&wide.to_backend_ref(), &mut self.scratch.borrow());
            B::vec_znx_big_normalize(m, &mut res, to, k, offset, 0, wide, base2k, 0, None, scratch);
        }
        drop(res);
        Some(Column {
            data,
            base2k: to,
            bits: to,
        })
    }

    /// One product of `size` limbs in the transform domain, possibly seen through an automorphism or a stride.
    fn term(&mut self, base2k: usize, size: usize) -> Option<VecZnxDftOwned<B, R>> {
        let (m, n) = (self.m, self.n);
        let a: &Column<R> = self.operand(base2k, FACTOR_BITS)?;
        let b: &Column<R> = self.operand(base2k, FACTOR_BITS)?;
        let both = [&a.data, &b.data];
        let mut res: VecZnxDftOwned<B, R> = m.vec_znx_dft_alloc(n, 1, size);
        let (step, first, dim) = (self.choose.up_to(2), self.choose.below(3), self.choose.up_to(4));
        let mut dft: VecZnxDftOwned<B, R> = m.vec_znx_dft_alloc(n, 2, dim);
        for (col, x) in both.into_iter().enumerate() {
            B::vec_znx_dft_apply(
                m,
                step,
                first,
                &mut dft.to_backend_mut(),
                col,
                &vec_znx_backend_ref::<B, R>(x),
                0,
            );
        }
        match self.choose.below(5) {
            kind @ 0..=1 => {
                let limb: usize = self.choose.below(b.data.size());
                let mut scalar = self.alloc(1);
                let y = vec_znx_backend_ref::<B, R>(&b.data).window_limbs(limb, 1, 1);
                B::vec_znx_copy(m, &mut vec_znx_backend_mut::<B, R>(&mut scalar), 0, &y, 0);
                let scalar = VecZnxAsScalarBackendRef::<B, R>::as_scalar_znx_backend_ref(&scalar, 0, 0);
                let mut prepared = m.svp_ppol_alloc::<R>(n, 1, PrepareHint::Reuse);
                B::svp_ppol_prepare(m, &mut prepared.to_backend_mut(), 0, &scalar, 0);
                let (res, prepared) = (&mut res.to_backend_mut(), &prepared.to_backend_ref());
                if kind == 0 {
                    B::svp_apply_dft_to_dft(m, res, 0, prepared, 0, &dft.to_backend_ref(), 0);
                } else {
                    B::vec_znx_dft_copy(m, 1, 0, res, 0, &dft.to_backend_ref(), 0);
                    B::svp_apply_dft_to_dft_assign(m, res, 0, prepared, 0);
                }
            }
            2 => res = self.key_product(base2k, &dft, size)?,
            _ => self.convolution(both, &mut res.to_backend_mut()),
        }
        let mut seen: VecZnxDftOwned<B, R> = m.vec_znx_dft_alloc(n, 1, size);
        let p: i64 = self.choose.galois(n);
        let kind: usize = self.choose.below(6);
        if kind == 5 {
            return Some(res);
        }
        let (mut out, term) = (seen.to_backend_mut(), &res.to_backend_ref());
        match kind {
            0 => B::vec_znx_dft_automorphism(m, p, &mut out, 0, term, 0),
            1 => {
                B::vec_znx_dft_copy(m, 1, 1, &mut out, 0, term, 0);
                let plan = <B as HalVecZnxDftImpl<R>>::vec_znx_dft_automorphism_plan(m, n, p);
                B::vec_znx_dft_automorphism_add_with_plan(m, &plan, &mut out, 0, term, 0, &mut self.scratch.borrow());
            }
            2 => B::vec_znx_dft_copy(m, self.choose.up_to(2), self.choose.below(3), &mut out, 0, term, 0),
            3 => B::vec_znx_dft_add(m, &mut out, 0, term, 0, &dft.to_backend_ref(), 1),
            _ => B::vec_znx_dft_sub(m, &mut out, 0, term, 0, &dft.to_backend_ref(), 1),
        }
        drop(out);
        Some(seen)
    }

    /// A column of the product of `dft` by the key of the program, or by some of its rows.
    fn key_product(&mut self, base2k: usize, dft: &VecZnxDftOwned<B, R>, size: usize) -> Option<VecZnxDftOwned<B, R>> {
        let (m, n, pool) = (self.m, self.n, self.pool);
        let [rows, cols_in, cols_out, key_size] = KEY;
        if pool.key.n() != n || pool.base2k != base2k {
            return None;
        }
        let mut key = m.vmp_pmat_alloc::<R>(n, rows, cols_in, cols_out, key_size, PrepareHint::Reuse);
        let matrix = MatZnxToBackendRef::<B, R>::to_backend_ref(&pool.key);
        B::vmp_pmat_prepare(m, &mut key.to_backend_mut(), &matrix, &mut self.scratch.borrow());
        if self.choose.chance(30) {
            let (first, step, count) = self.choose.window(rows);
            let some_size: usize = self.choose.up_to(key_size);
            let mut some = m.vmp_pmat_alloc::<R>(n, count, cols_in, cols_out, some_size, PrepareHint::Reuse);
            B::vmp_extract_selected_rows(m, &mut some.to_backend_mut(), &key.to_backend_ref(), first, step);
            key = some;
        }
        let mut products: VecZnxDftOwned<B, R> = m.vec_znx_dft_alloc(n, cols_out, size);
        let (dft, key, limb) = (&dft.to_backend_ref(), &key.to_backend_ref(), self.choose.below(4));
        let scratch = &mut self.scratch.borrow();
        if self.choose.chance(50) {
            B::vmp_apply_dft_to_dft(m, &mut products.to_backend_mut(), dft, key, limb, scratch);
        } else {
            for col in 0..cols_out {
                B::vec_znx_dft_copy(m, 1, 1, &mut products.to_backend_mut(), col, dft, col);
            }
            B::vmp_apply_dft_to_dft_add(m, &mut products.to_backend_mut(), dft, key, limb, scratch);
        }
        let mut res: VecZnxDftOwned<B, R> = m.vec_znx_dft_alloc(n, 1, size);
        let col: usize = self.choose.below(cols_out);
        B::vec_znx_dft_copy(m, 1, 0, &mut res.to_backend_mut(), 0, &products.to_backend_ref(), col);
        Some(res)
    }

    /// `res` a convolution of the columns `both`, prepared apart or together.
    fn convolution(&mut self, both: [&VecZnxOwned<i64, R>; 2], res: &mut VecZnxDftBackendMut<'_, B, R>) {
        let (m, n) = (self.m, self.n);
        let mut columns = vec_znx_alloc_zeroed::<B, R>(n, 2, both[0].size().max(both[1].size()));
        for (col, x) in both.into_iter().enumerate() {
            let columns = &mut vec_znx_backend_mut::<B, R>(&mut columns);
            B::vec_znx_copy(m, columns, col, &vec_znx_backend_ref::<B, R>(x), 0);
        }
        let columns = &vec_znx_backend_ref::<B, R>(&columns);
        let (left_size, right_size) = (self.choose.up_to(4), self.choose.up_to(4));
        let mut left = m.cnv_pvec_left_alloc::<R>(n, 2, left_size, PrepareHint::Reuse);
        let kind: usize = self.choose.below(4);
        let right_size: usize = if kind == 3 { left_size } else { right_size };
        let mut right = m.cnv_pvec_right_alloc::<R>(n, 2, right_size, PrepareHint::Reuse);
        let scratch = &mut self.scratch.borrow();
        if kind == 3 {
            B::cnv_pvec_self_prepare(m, &mut left.to_backend_mut(), &mut right.to_backend_mut(), columns, scratch);
        } else {
            B::cnv_pvec_left_prepare(m, &mut left.to_backend_mut(), columns, scratch);
            B::cnv_pvec_right_prepare(m, &mut right.to_backend_mut(), columns, scratch);
        }
        let (left, right) = (|| left.to_backend_ref(), || right.to_backend_ref());
        let (limb, i, j) = (self.choose.below(4), self.choose.below(2), self.choose.below(2));
        let p: i64 = self.choose.galois(n);
        match kind {
            0 => B::cnv_apply_dft(m, limb, res, 0, &left(), i, &right(), j, p, scratch),
            1 => {
                B::cnv_apply_dft(m, limb, res, 0, &left(), j, &right(), i, 1, scratch);
                B::cnv_apply_dft_add(m, limb, res, 0, &left(), i, &right(), j, p, scratch);
            }
            2 => B::cnv_pairwise_apply_dft(m, limb, res, 0, &left(), &right(), i, j, scratch),
            _ => {
                let term = |a_col: usize, b_col: usize, b_galois: i64| CnvDftAccTerm {
                    a: left(),
                    a_col,
                    b: right(),
                    b_col,
                    b_galois,
                };
                B::cnv_apply_dft_sum(m, limb, res, 0, &[term(i, j, p), term(1, 0, 1)], scratch);
            }
        }
    }

    /// One operation on wide words at the radix width `base2k`, with the small column `small` or a product by the
    /// constant of the program.
    fn wide(&mut self, mut a: VecZnxBigOwned<B, R>, base2k: usize, small: &VecZnxBackendRef<'_, B, R>) -> VecZnxBigOwned<B, R> {
        let (m, n, pool) = (self.m, self.n, self.pool);
        let mut b: VecZnxBigOwned<B, R> = m.vec_znx_big_alloc(n, 1, self.choose.up_to(4));
        let first: &Column<R> = &pool.columns[0];
        if first.data.n() == n && (first.base2k, pool.base2k) == (base2k, base2k) && self.choose.chance(40) {
            let (x, y) = (
                &vec_znx_backend_ref::<B, R>(&first.data),
                &vec_znx_backend_ref::<B, R>(&pool.constant),
            );
            let (b, scratch) = (&mut b.to_backend_mut(), &mut self.scratch.borrow());
            B::cnv_by_const_apply(m, self.choose.below(3), b, 0, x, 0, y, 0, scratch);
            B::cnv_by_const_apply_add(m, self.choose.below(3), b, 0, x, 0, y, 0, scratch);
        } else {
            B::vec_znx_big_from_small(&mut b.to_backend_mut(), 0, small, 0);
        }
        let mut out: VecZnxBigOwned<B, R> = m.vec_znx_big_alloc(n, 1, a.size());
        let p: i64 = self.choose.galois(n);
        let kind: usize = self.choose.below(15);
        {
            let (x, y) = (&mut a.to_backend_mut(), &b.to_backend_ref());
            match kind {
                0 => B::vec_znx_big_add_small_assign(m, x, 0, small, 0),
                1 => B::vec_znx_big_sub_small_assign(m, x, 0, small, 0),
                2 => B::vec_znx_big_sub_small_negate_assign(m, x, 0, small, 0),
                3 => B::vec_znx_big_negate_assign(m, x, 0),
                4 => B::vec_znx_big_add_assign(m, x, 0, y, 0),
                5 => B::vec_znx_big_sub_assign(m, x, 0, y, 0),
                6 => B::vec_znx_big_sub_negate_assign(m, x, 0, y, 0),
                7 => B::vec_znx_big_automorphism_assign(m, p, x, 0, &mut self.scratch.borrow()),
                _ => {}
            }
        }
        if kind < 8 {
            return a;
        }
        let (mut res, x, y) = (out.to_backend_mut(), &a.to_backend_ref(), &b.to_backend_ref());
        match kind {
            8 => B::vec_znx_big_add(m, &mut res, 0, x, 0, y, 0),
            9 => B::vec_znx_big_sub(m, &mut res, 0, x, 0, y, 0),
            10 => B::vec_znx_big_add_small(m, &mut res, 0, x, 0, small, 0),
            11 => B::vec_znx_big_sub_small_a(m, &mut res, 0, small, 0, x, 0),
            12 => B::vec_znx_big_sub_small_b(m, &mut res, 0, x, 0, small, 0),
            13 => B::vec_znx_big_negate(m, &mut res, 0, x, 0),
            _ => B::vec_znx_big_automorphism(m, p, &mut res, 0, x, 0),
        }
        drop(res);
        out
    }
}

/// Rounds the last columns of `pool` into its outputs.
fn round_outputs<B: Kernels<R>, R: Ring>(m: &Module<B>, pool: &mut Pool<R>, scratch: &mut ScratchOwned<B>)
where
    ScratchOwned<B>: ScratchOwnedBorrow<B>,
{
    let last: usize = pool.columns.len();
    pool.outputs = (last - pool.declared).min(3);
    for index in last - pool.outputs..last {
        let Column { data, base2k, .. } = &pool.columns[index];
        let (base2k, size) = (*base2k, data.size());
        let mut rounded = vec_znx_alloc_zeroed::<B, R>(data.n(), 1, size);
        B::vec_znx_normalize(
            m,
            &mut vec_znx_backend_mut::<B, R>(&mut rounded),
            base2k,
            size * base2k,
            0,
            0,
            &vec_znx_backend_ref::<B, R>(data),
            base2k,
            0,
            &mut scratch.borrow(),
        );
        pool.columns.push(Column {
            data: rounded,
            base2k,
            bits: base2k,
        });
    }
}

/// Runs the program of `choose` on the declared columns of `pools`.
fn run<B>(m: &Module<B>, mut choose: Choices, family: Family, pools: &mut Pools)
where
    B: Kernels<Standard> + Kernels<ConjugateInvariant>,
    Module<B>: VecZnxCITrace<B> + VecZnxCIEmbed<B>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + ScratchOwnedBorrow<B>,
{
    let mut scratch: ScratchOwned<B> = ScratchOwned::alloc(1 << 20);
    let choose = &mut choose;
    let [small, large] = DEGREES;
    macro_rules! step {
        ($pool:expr, $n:expr) => {{
            let (scratch, radixes) = (&mut scratch, family == Family::Radixes);
            let mut runner = Runner {
                m,
                choose,
                scratch,
                pool: &$pool,
                n: $n,
                radixes,
            };
            if let Some(column) = runner.step() {
                $pool.columns.push(column);
            }
        }};
    }
    macro_rules! map {
        ($map:expr, $from:expr, $n:expr => $to:expr, $m:expr) => {{
            let size: usize = choose.up_to(4);
            if let Some(a) = $from.pick(choose, $n, None, DIGIT_BITS) {
                let mut data = vec_znx_alloc_zeroed::<B, _>($m, 1, size);
                $map(m, &mut vec_znx_backend_mut::<B, _>(&mut data), 0, &vec_znx_backend_ref::<B, _>(&a.data), 0);
                let (base2k, bits) = (a.base2k, a.bits + 1);
                $to.columns.push(Column { data, base2k, bits });
            }
        }};
    }
    for _ in 0..10 {
        match (family, choose.below(8)) {
            (Family::Mapped, 0) => map!(B::vec_znx_switch_ring, pools.standard, small => pools.standard, large),
            (Family::Mapped, 1) => map!(B::vec_znx_switch_ring, pools.standard, large => pools.standard, small),
            (Family::Mapped, 2) => map!(Module::<B>::vec_znx_ci_trace, pools.standard, large => pools.invariant, small),
            (Family::Mapped, 3) => map!(Module::<B>::vec_znx_ci_embed, pools.invariant, small => pools.standard, large),
            (Family::Mapped, 4) | (Family::Invariant, _) => step!(pools.invariant, small),
            (Family::Mapped, 5) => step!(pools.standard, large),
            _ => step!(pools.standard, small),
        }
    }
    round_outputs(m, &mut pools.standard, &mut scratch);
    round_outputs(m, &mut pools.invariant, &mut scratch);
}

/// Declares the key and the constant of `pool`, after its columns.
fn declare_shared<R: Ring>(t: &Module<Tracer>, pool: &mut Pool<R>) {
    let key = &mut MatZnxToBackendMut::<Tracer, R>::to_backend_mut(&mut pool.key);
    tracer::declare_mat_znx(t, CircuitOperandRole::Key, Holder::Public, pool.base2k, key);
    let constant = &mut vec_znx_backend_mut::<Tracer, R>(&mut pool.constant);
    declare_vec_znx(t, CircuitOperandRole::Constant, Holder::Public, pool.base2k, constant, 0..1);
}

/// The outputs of `pool`, as the run left them.
fn outputs_of<R: Ring>(pool: &Pool<R>) -> impl Iterator<Item = Output> + '_ {
    let output = |c: &Column<R>| output_vec_znx(&vec_znx_backend_ref::<Tracer, R>(&c.data), c.base2k, 0..1);
    pool.written().iter().map(output)
}

/// The program of `choose` on the symbols of columns laid out as those of `pools`, and how many operands it declares.
fn traced(t: &Module<Tracer>, choose: Choices, family: Family, mut pools: Pools) -> (TracedChain, usize) {
    begin(t);
    fn declare<R: Ring>(t: &Module<Tracer>, pool: &mut Pool<R>) -> usize {
        for Column { data, base2k, .. } in &mut pool.columns {
            let view = &mut vec_znx_backend_mut::<Tracer, R>(data);
            declare_vec_znx(t, CircuitOperandRole::Input, Holder::Public, *base2k, view, 0..1);
        }
        declare_shared(t, pool);
        pool.columns.len() + 2
    }
    let declared: usize = declare(t, &mut pools.standard) + declare(t, &mut pools.invariant);
    run(t, choose, family, &mut pools);
    let outputs: Vec<_> = outputs_of(&pools.standard).chain(outputs_of(&pools.invariant)).collect();
    (tracer::end_chain(t, &outputs), declared)
}

/// A column of a numeric run, with its radix width.
type Feed<'a, R> = (usize, (VecZnxBackendRef<'a, BE, R>, usize));

/// The columns [`traced`] declares in one ring, then the ones it outputs, in order.
fn feeds_of<R: Ring>(pool: &Pool<R>) -> [Vec<Feed<'_, R>>; 2] {
    fn feed<R: Ring>(column: &Column<R>) -> Feed<'_, R> {
        (column.base2k, (vec_znx_backend_ref::<BE, R>(&column.data), 0))
    }
    let [rows, cols_in, cols_out, _] = KEY;
    let mut declared: Vec<Feed<'_, R>> = pool.columns[..pool.declared].iter().map(feed).collect();
    for index in 0..rows * cols_in * cols_out {
        let (cell, col): (usize, usize) = (index / cols_out, index % cols_out);
        declared.push((pool.base2k, (pool.key.at(cell / cols_in, cell % cols_in), col)));
    }
    declared.push((pool.base2k, (vec_znx_backend_ref::<BE, R>(&pool.constant), 0)));
    [declared, pool.written().iter().map(feed).collect()]
}

/// The columns `traced` declares, then the ones it outputs, in order.
fn feeds_of_both(pools: &Pools) -> Vec<(usize, RingFeed<'_, BE>)> {
    let ([standard, standard_out], [invariant, invariant_out]) = (feeds_of(&pools.standard), feeds_of(&pools.invariant));
    let standard_ring = |(base2k, feed)| (base2k, ByRing::Standard(feed));
    let invariant_ring = |(base2k, feed)| (base2k, ByRing::Invariant(feed));
    (standard.into_iter().map(standard_ring))
        .chain(invariant.into_iter().map(invariant_ring))
        .chain(standard_out.into_iter().map(standard_ring))
        .chain(invariant_out.into_iter().map(invariant_ring))
        .collect()
}

/// Proves the numeric run of a traced program of `declared` operands on `W`, and that a verifier holding another
/// output refuses it. The verifier holds the columns `feeds` but the one of operand `hidden`, and repeats `masks`.
fn prove<W: OracleRounding>(
    m: &Module<BE>,
    trace: &TracedChain,
    declared: usize,
    feeds: Vec<(usize, RingFeed<'_, BE>)>,
    hidden: Option<usize>,
    masks: impl FnOnce(&Module<Capturing<BE>>),
    replay: impl Fn(&Module<Capturing<BE>>),
) {
    let mut columns = feeds.into_iter();
    let mut bindings = ChainBindings::alloc(&trace.chain);
    let mut witness: Option<WitnessColumn<'_>> = None;
    let mut output: Option<usize> = None;
    for (index, operand) in trace.operands.iter().enumerate() {
        let written: bool = operand.role == CircuitOperandRole::Output;
        // What a map writes is an operand no caller declares.
        if index >= declared && !written {
            continue;
        }
        for value in operand.start..operand.start + operand.cols {
            let (base2k, feed) = columns.next().expect("the run has a column an operand names");
            let (block, local) = trace.locations[value];
            if hidden == Some(index) {
                witness = Some(((block, local), feed));
            } else if bindings.get(block, local).is_some() {
                bind_column(m, trace, &mut bindings, value, base2k, feed);
                output = output.or(written.then_some(value));
            }
        }
    }
    assert!(columns.next().is_none(), "an operand names every column of the run");
    bind_encodings(m, &trace.replay, &mut bindings, |m, _| masks(m)).unwrap();
    let traces = check_chain_as::<W>(m, trace, &bindings, witness.as_ref(), &[], replay);
    if let Some(output) = output {
        change_binding(m, &mut bindings, trace.locations[output], |words| words[1] ^= 1);
        assert_eq!(
            prove_mixed::<W>(m, &traces, &bindings, witness.as_ref(), &[]),
            Err(VHEError::Rejected)
        );
    }
}

/// What the tracer says of a program that reads a limb at another radix width than its own, when it has no circuit.
const REFUSALS: [&str; 4] = [
    "a normalization reads a value of several limbs at another radix width than its own",
    "a product reads a value of another radix width than the one it is told, which is no secret key",
    "the values a circuit node reads differ in base2k",
    "a circuit node that writes limbs has another base2k than its output or a precision",
];

/// Traces [`PROGRAMS`] programs of `family` on one module, and proves each on its numeric run, or checks why one
/// with two radix widths has no circuit.
fn check(family: Family) {
    let degree: u64 = DEGREES[1] as u64;
    let (t, m) = (Module::<Tracer>::new(degree), Module::<BE>::new(degree));
    let mut refused: usize = 0;
    for program in 0..PROGRAMS {
        println!("{family:?} program {program}");
        let pools = Pools::new(&m, &mut Choices::new(&m, program), family);
        let steps = || Choices::new(&m, PROGRAMS + program);
        let trace = catch_unwind(AssertUnwindSafe(|| traced(&t, steps(), family, pools.clone())));
        let (trace, declared) = match trace {
            Ok(trace) => trace,
            Err(refusal) => {
                let message = refusal.downcast_ref::<&str>().copied();
                let known: bool = message.is_some_and(|message| REFUSALS.contains(&message));
                assert!(family == Family::Radixes && known, "a refused program: {message:?}");
                refused += 1;
                continue;
            }
        };
        let mut values: Pools = pools.clone();
        run(&m, steps(), family, &mut values);
        let replay = |m: &Module<Capturing<BE>>| run(m, steps(), family, &mut pools.clone());
        match program % 3 {
            0 => prove::<Values>(&m, &trace, declared, feeds_of_both(&values), None, |_| (), replay),
            1 => prove::<Sums>(&m, &trace, declared, feeds_of_both(&values), None, |_| (), replay),
            _ => prove::<Carries>(&m, &trace, declared, feeds_of_both(&values), None, |_| (), replay),
        }
    }
    assert!(refused < PROGRAMS / 2, "most programs are proven");
}

#[test]
fn test_random_standard_programs() {
    check(Family::Standard);
}

#[test]
fn test_random_invariant_programs() {
    check(Family::Invariant);
}

#[test]
fn test_random_mapped_programs() {
    check(Family::Mapped);
}

#[test]
fn test_random_programs_of_two_radixes() {
    check(Family::Radixes);
}
