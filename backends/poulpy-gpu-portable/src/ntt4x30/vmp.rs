//! Vector-matrix product over interleaved gadget digits.
//!
//! A prepared matrix holds, for every `(row, input column)` entry, a
//! DFT-domain vector of `cols_out` columns and `size` limbs in the layout of
//! such a vector: block `((row * cols_in + col_in) * size + limb) * cols_out + col_out`,
//! four planes of canonical residues each. Preparing is one batched forward
//! transform of the coefficient-domain matrix, which has the same block order.
//!
//! The product: digit `di` of the source `a` gathers its limbs congruent to
//! `dsize - 1 - di` modulo `dsize`, row `r` of the digit being limb
//! `dsize - 1 - di + r * dsize`, and
//!
//! `res[d][j] = sum_di sum_{r, c} a[c][dsize - 1 - di + r dsize] * K[r][c][d][j + di + limb_offset]`
//!
//! where digit `di` contributes to the result limbs `j < w_di` only (see
//! [`digit_product`]). One thread per (prime, coefficient) loads the source
//! limbs once into registers, then walks the matrix limbs once for every
//! output column and computes each result limb whole: limb `j` reads matrix
//! limbs `j + limb_offset .. j + limb_offset + dsize` of every lane
//! `(row, input column)`, so the thread keeps, per lane, a window of the
//! matrix words those limbs read, some loaded ahead of them (see
//! [`product_inverse_kernel`]). Each matrix element is loaded once.
//! Accumulators are `u64` sums of products of canonical residues, folded every
//! [`FOLD_TERMS`] terms.
//!
//! The kernels are specialized for the terms of one result limb: the number of
//! source limbs they read, the input and output columns and the digit size.

use cubecl::prelude::*;

use super::{
    DftColumn, Substitution,
    ntt::gs,
    primes::{Consts, FOLD_TERMS, barrett60, fold64, sel4},
};
use crate::runtime::{Binding, GpuBuf, GpuRuntime, Label, launch};

/// A prepared matrix as a kernel addresses it.
pub(crate) struct Pmat {
    pub(crate) binding: Binding,
    /// `u32` word of block 0.
    pub(crate) base: u32,
    pub(crate) n: usize,
    pub(crate) rows: usize,
    pub(crate) cols_in: usize,
    pub(crate) cols_out: usize,
    pub(crate) size: usize,
}

impl Pmat {
    /// Every block of the matrix as the limbs of one column.
    pub(crate) fn blocks(&self) -> DftColumn {
        DftColumn {
            binding: self.binding.clone(),
            base: self.base,
            stride: (4 * self.n) as u32,
            n: self.n,
            size: self.rows * self.cols_in * self.cols_out * self.size,
        }
    }
}

/// The terms of one result limb, fixed at compile time.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Terms {
    cols_in: u32,
    cols_out: u32,
    dsize: u32,
    /// Source limbs the product reads: `min(a.size, rows * dsize)`.
    limbs: u32,
    /// Output columns 0 and 1 that receive an addend, one bit each.
    addend: u32,
    /// Whether the result is stored through an automorphism.
    permute: bool,
}

/// What a product does with its result besides storing it.
#[derive(Default)]
pub(crate) struct Tail<'a> {
    /// Columns added to output columns 0 and 1 of the product, each over the
    /// limbs both have.
    pub(crate) addends: [Option<&'a DftColumn>; 2],
    /// The result is `sigma(product + addend)`.
    pub(crate) automorphism: Option<&'a Substitution>,
}

impl Terms {
    /// Matrix rows the product reads.
    fn rows(&self) -> u32 {
        self.limbs.div_ceil(self.dsize)
    }

    /// Rows of digit `di`.
    fn digit_rows(&self, di: u32) -> u32 {
        (self.limbs + di) / self.dsize
    }

    /// Position of term `(di, row, col)` in the sum of one result limb, the
    /// digits in order.
    fn term(&self, di: u32, row: u32, col: u32) -> u32 {
        ((0..di).map(|digit| self.digit_rows(digit)).sum::<u32>() + row) * self.cols_in + col
    }

    /// Whether an accumulator that takes every term of a result limb in turn,
    /// from zero, is folded before term `index`: after the sixteenth product,
    /// then every [`FOLD_TERMS`].
    fn fold_at(index: u32) -> bool {
        index > FOLD_TERMS && (index - FOLD_TERMS - 1).is_multiple_of(FOLD_TERMS)
    }
}

/// Matrix limb `limb` of lane `index`, `row * cols_in + col`, of the output column whose lane 0
/// starts at word `lane`, or zero from limb `key_end` on, `key_end` at most `key_size`: the
/// products past it vanish without a test, and the load, clamped to limb `key_end - 1`, stays
/// inside the matrix and, past the limbs the products read, on a word the thread has just loaded
/// (see [`Walk::bounded`]).
#[cube]
#[allow(clippy::too_many_arguments)]
fn key_word(
    key: &[u32],
    lane: u32,
    limb: u32,
    key_size: u32,
    key_end: u32,
    log_block: u32,
    #[comptime] index: u32,
    #[comptime] cols_out: u32,
) -> u32 {
    let block = (index * key_size + min(limb, key_end - 1u32)) * cols_out;
    select(limb < key_end, key[(lane + (block << log_block)) as usize], 0u32)
}

/// Word `word` of limb `j` of the addend on output column `d`, `add0` on column 0 and `add1` on
/// column 1 as `addend` has them, or zero past the limbs of that addend.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn addend_word(
    add0: &[u32],
    add1: &[u32],
    d: u32,
    j: u32,
    add0_base: u32,
    add0_stride: u32,
    add0_size: u32,
    add1_base: u32,
    add1_stride: u32,
    add1_size: u32,
    word: u32,
    #[comptime] addend: u32,
) -> u32 {
    let mut y = 0u32;
    if comptime!(addend & 1 == 1) {
        if d == 0u32 && j < add0_size {
            y = add0[(add0_base + j * add0_stride + word) as usize];
        }
    }
    if comptime!(addend >> 1 & 1 == 1) {
        if d == 1u32 && j < add1_size {
            y = add1[(add1_base + j * add1_stride + word) as usize];
        }
    }
    y
}

/// The `count` source words `xs`, as values of the iteration of the walk at limb `jb`.
///
/// A source word is the same at every iteration, and LLVM loads it zero-extended to 64 bits once
/// before the walk. An `or` with `jb >> 31`, zero, ties the words to the iteration at one
/// instruction each. Measured on CUDA (CubeCL 0.11.3 through LLVM) with the fused product of a
/// rank-1 key switch at digit size 24 (n = 2^16, base2k 52, k 1248): 173 us with the `or`, 225 to
/// 230 us without, though ptxas then takes 172 registers against 234.
#[cube]
fn refresh(xs: &Sequence<u32>, jb: u32, #[comptime] count: u32) -> Sequence<u32> {
    let zero = jb >> 31u32;
    let mut xr = Sequence::<u32>::new();
    #[unroll]
    for i in 0..count {
        xr.push(*xs.index(i as usize) | zero);
    }
    xr
}

/// Result limb `j` of source `s` before its reduction, at step `ts` of an iteration of the walk
/// (see [`product_inverse_kernel`]): matrix limb `j - ts + p` of lane `l` is in cell
/// `l * cells + p` of the window, and a cell past the matrix holds zero (see [`key_word`]).
///
/// Unchecked, every digit contributes. Checked, digit `di >= 1` contributes while
/// `j + dropped - di`, `dropped = dsize - product_limbs`, stays below `key_size` (see
/// [`digit_product`]): its matrix words are selected to zero past that, not branched around,
/// so that the products stay one block.
#[cube]
#[allow(clippy::too_many_arguments)]
fn limb_sum(
    xs: &Sequence<u32>,
    window: &Sequence<RuntimeCell<u32>>,
    j: u32,
    key_size: u32,
    dropped: u32,
    r: u32,
    #[comptime] t: Terms,
    #[comptime] cells: u32,
    #[comptime] s: u32,
    #[comptime] ts: u32,
    #[comptime] checked: bool,
) -> u64 {
    let dsize = t.dsize;
    let cols_in = t.cols_in;
    let shifted = j + dropped;
    let mut acc = 0u64;
    #[unroll]
    for di in 0..dsize {
        let mut live = true;
        if comptime!(checked && di > 0) {
            live = shifted < key_size + di;
        }
        #[unroll]
        for row in 0..comptime!(t.digit_rows(di)) {
            #[unroll]
            for col in 0..cols_in {
                if comptime!(Terms::fold_at(t.term(di, row, col))) {
                    acc = fold64(acc, r);
                }
                let x = *xs.index(comptime!(
                    ((s * t.limbs + dsize - 1 - di + row * dsize) * cols_in + col) as usize
                ));
                let mut kw = window
                    .index(comptime!(((row * cols_in + col) * cells + ts + di) as usize))
                    .read();
                if comptime!(checked && di > 0) {
                    kw = select(live, kw, 0u32);
                }
                acc += u64::cast_from(x) * u64::cast_from(kw);
            }
        }
    }
    acc
}

/// The product of up to [`MANY_SOURCES`] sources by one key into every output column of their
/// results, stored through an automorphism or not, with addends, stored or accumulated. Source
/// `s` reads `a` from word `a_base{s}`, an addend on output column 0 from `add0_base{s}` and
/// stores from `res_base{s}`; a single source may take an addend on output column 1 as well.
///
/// The thread walks the key as [`product_inverse_kernel`] does and stores each result limb as it
/// completes.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn product_kernel(
    res: &mut [u32],
    a: &[u32],
    key: &[u32],
    add0: &[u32],
    add1: &[u32],
    log_n: u32,
    res_size: u32,
    key_base: u32,
    key_size: u32,
    limb_offset: u32,
    product_limbs: u32,
    cols_out: u32,
    add0_stride: u32,
    add0_size: u32,
    add1_base: u32,
    add1_stride: u32,
    add1_size: u32,
    mul: u32,
    shift: u32,
    res_base0: u32,
    res_base1: u32,
    res_base2: u32,
    res_base3: u32,
    a_base0: u32,
    a_base1: u32,
    a_base2: u32,
    a_base3: u32,
    add0_base0: u32,
    add0_base1: u32,
    add0_base2: u32,
    add0_base3: u32,
    #[comptime] c: Consts,
    #[comptime] t: Terms,
    #[comptime] k: Walk,
    #[comptime] accumulate: bool,
) {
    let log_block = log_n + 2u32;
    let word = ABSOLUTE_POS as u32;
    if word < (1u32 << log_block) {
        let plane = word >> log_n;
        let q = sel4(plane, c.q);
        let r = sel4(plane, c.r);
        let mu = sel4(plane, c.mu60);
        let cols_in = t.cols_in;
        let dsize = t.dsize;
        let rows = comptime!(t.rows());
        let m = k.sources;
        let slots = k.slots;
        let cells = comptime!(k.cells());

        // Where the thread stores: its own word, or the word whose slot the
        // automorphism reads this one from.
        let mut out = word;
        if comptime!(t.permute) {
            let slot = word - (plane << log_n);
            let up = 32u32 - log_n;
            let point = slot.reverse_bits() >> up;
            let exponent = (mul * ((point << shift) + 1u32)) & ((1u32 << (log_n + shift)) - 1u32);
            out = (plane << log_n) + ((exponent >> shift).reverse_bits() >> up);
        }

        // Source limb `l` of input column `col` of source `s` is register `(s * limbs + l) * cols_in + col`.
        let mut xs = Sequence::<u32>::new();
        #[unroll]
        for s in 0..m {
            let a_base = pick4(a_base0, a_base1, a_base2, a_base3, s);
            #[unroll]
            for l in 0..t.limbs {
                #[unroll]
                for col in 0..cols_in {
                    xs.push(a[(a_base + ((l * cols_in + col) << log_block) + word) as usize]);
                }
            }
        }

        let reach = key_size - min(key_size, limb_offset);
        let first = min(res_size, reach);
        // The limbs the products of the result read end at `key_end` (see `Walk::bounded`).
        let mut key_end = key_size;
        if comptime!(k.bounded) {
            key_end = min(key_size, limb_offset + first + dsize - 1u32);
        }
        // Every digit contributes below `edge`, where `j + dropped - 1` reaches `key_size` for
        // digit 1; the matrix limbs past the reach are zero (see `key_word`).
        let clip = key_size + 1u32 + product_limbs;
        let edge = clip - min(clip, dsize);
        let dropped = dsize - product_limbs;

        // Slot `p` of lane `(row, col)` is cell `(row * cols_in + col) * slots + p`.
        let mut window = Sequence::<RuntimeCell<u32>>::new();
        #[unroll]
        for _ in 0..comptime!(rows * t.cols_in * k.cells()) {
            window.push(RuntimeCell::<u32>::new(0u32));
        }

        for d in 0..cols_out {
            let lane = key_base + (d << log_block) + word;
            #[unroll]
            for row in 0..rows {
                #[unroll]
                for col in 0..cols_in {
                    #[unroll]
                    for p in 0..slots {
                        window
                            .index(comptime!(((row * cols_in + col) * cells + p) as usize))
                            .store(key_word(
                                key,
                                lane,
                                limb_offset + p,
                                key_size,
                                key_end,
                                log_block,
                                comptime!(row * cols_in + col),
                                t.cols_out,
                            ));
                    }
                }
            }
            let mut jb = 0u32;
            while jb < first {
                let xr = refresh(&xs, jb, comptime!(m * t.limbs * t.cols_in));
                // See `product_inverse_kernel`: a span whose limbs all take every digit runs straight.
                let straight = min(jb + k.span, first) <= edge;
                #[unroll]
                for version in 0..2u32 {
                    let checked = comptime!(version == 1);
                    if comptime!(if checked { k.checked } else { k.straight }) {
                        let mut run = true;
                        if comptime!(k.straight && k.checked) {
                            run = straight;
                            if comptime!(checked) {
                                run = !straight;
                            }
                        }
                        if run {
                            #[unroll]
                            for ts in 0..k.span {
                                let j = jb + ts;
                                let mut wanted = true;
                                if comptime!(checked) {
                                    wanted = j < first;
                                }
                                if wanted {
                                    #[unroll]
                                    for s in 0..m {
                                        let acc = limb_sum(&xr, &window, j, key_size, dropped, r, t, cells, s, ts, checked);
                                        let mut value = barrett60(fold64(acc, r), q, mu);
                                        if j < first {
                                            if comptime!(t.addend & 1 == 1) {
                                                if d == 0u32 && j < add0_size {
                                                    let add_base = pick4(add0_base0, add0_base1, add0_base2, add0_base3, s);
                                                    let sum = value + add0[(add_base + j * add0_stride + word) as usize];
                                                    value = min(sum, sum - q);
                                                }
                                            }
                                            if comptime!(t.addend >> 1 & 1 == 1) {
                                                if d == 1u32 && j < add1_size {
                                                    let sum = value + add1[(add1_base + j * add1_stride + word) as usize];
                                                    value = min(sum, sum - q);
                                                }
                                            }
                                            let res_base = pick4(res_base0, res_base1, res_base2, res_base3, s);
                                            let index = res_base + ((j * comptime!(t.cols_out) + d) << log_block) + out;
                                            if accumulate {
                                                let sum = value + res[index as usize];
                                                value = min(sum, sum - q);
                                            }
                                            res[index as usize] = value;
                                        }
                                    }
                                }
                                // The window takes matrix limb `j + slots`, which the limbs from `j + 1` on read.
                                #[unroll]
                                for row in 0..rows {
                                    #[unroll]
                                    for col in 0..cols_in {
                                        window
                                            .index(comptime!(((row * cols_in + col) * cells + slots + ts) as usize))
                                            .store(key_word(
                                                key,
                                                lane,
                                                limb_offset + j + slots,
                                                key_size,
                                                key_end,
                                                log_block,
                                                comptime!(row * cols_in + col),
                                                t.cols_out,
                                            ));
                                    }
                                }
                            }
                        }
                    }
                }
                // The window moves on `span` limbs: cell `p` takes the word of cell `p + span`.
                #[unroll]
                for lane_cells in 0..comptime!(rows * t.cols_in) {
                    #[unroll]
                    for p in 0..slots {
                        let kept = window.index(comptime!((lane_cells * cells + p + k.span) as usize)).read();
                        window.index(comptime!((lane_cells * cells + p) as usize)).store(kept);
                    }
                }
                jb += k.span;
            }
            // Past the product: the addend alone, or zero.
            let mut write = false;
            if comptime!(!accumulate) {
                write = true;
            }
            if comptime!(t.addend & 1 == 1) {
                if d == 0u32 {
                    write = true;
                }
            }
            if comptime!(t.addend >> 1 & 1 == 1) {
                if d == 1u32 {
                    write = true;
                }
            }
            if write {
                #[unroll]
                for s in 0..m {
                    let res_base = pick4(res_base0, res_base1, res_base2, res_base3, s);
                    for j in first..res_size {
                        let index = res_base + ((j * comptime!(t.cols_out) + d) << log_block) + out;
                        let mut value = 0u32;
                        if comptime!(t.addend & 1 == 1) {
                            if d == 0u32 && j < add0_size {
                                let add_base = pick4(add0_base0, add0_base1, add0_base2, add0_base3, s);
                                value = add0[(add_base + j * add0_stride + word) as usize];
                            }
                        }
                        if comptime!(t.addend >> 1 & 1 == 1) {
                            if d == 1u32 && j < add1_size {
                                value = add1[(add1_base + j * add1_stride + word) as usize];
                            }
                        }
                        if accumulate {
                            let sum = value + res[index as usize];
                            value = min(sum, sum - q);
                        }
                        res[index as usize] = value;
                    }
                }
            }
        }
    }
}

/// The product of `a` by `pmat` over `dsize` interleaved digits, into every
/// column of `res`. `res` and `a` are column 0 of dense vectors of
/// `pmat.cols_out` and `pmat.cols_in` columns.
///
/// Digit 0 contributes to the result limbs below
/// `w_0 = min(res.size, pmat.size - limb_offset)`; digit `di >= 1` to those below
/// `min(res.size, pmat.size - max(dsize - di - product_limbs, 0), pmat.size - limb_offset - di)`.
/// Without `accumulate` every limb of `res` is written, those from `w_0` on
/// with zero. With `accumulate` the product is added to `res`, whose limbs
/// from `w_0` on are left untouched.
///
/// With a [`Tail`] the value stored or added is `sigma(product + addend)`,
/// the addend reaching past `w_0` over the limbs it has.
#[allow(clippy::too_many_arguments)]
pub(crate) fn digit_product<RT: GpuRuntime>(
    res: &DftColumn,
    a: &DftColumn,
    pmat: &Pmat,
    dsize: usize,
    product_limbs: usize,
    limb_offset: usize,
    accumulate: bool,
    tail: Tail<'_>,
) {
    let n = pmat.n;
    let block = 4 * n;
    assert!(dsize >= 1, "digit size must be positive");
    assert!(res.n == n && a.n == n, "vector-matrix product between different degrees");
    assert!(a.stride as usize == pmat.cols_in * block, "a.cols() != pmat.cols_in()");
    assert!(res.stride as usize == pmat.cols_out * block, "res.cols() != pmat.cols_out()");
    let limbs = a.size.min(pmat.rows * dsize);
    if res.size == 0 {
        return;
    }
    for (col, addend) in tail.addends.iter().enumerate() {
        if let Some(addend) = addend {
            assert_eq!(addend.n, n, "vector-matrix product: addend of another degree");
            assert!(col < pmat.cols_out, "vector-matrix product: addend column out of range");
        }
    }
    if let Some(plan) = tail.automorphism {
        assert_eq!(plan.n(), n, "vector-matrix product: automorphism plan of another degree");
    }
    let plain = tail.addends.iter().all(Option::is_none) && tail.automorphism.is_none();
    assert!(
        plain || (limbs != 0 && limb_offset < pmat.size),
        "vector-matrix product: a tail needs a product"
    );
    if limbs == 0 || limb_offset >= pmat.size {
        // No term: the product is zero.
        if !accumulate {
            let all = DftColumn {
                binding: res.binding.clone(),
                base: res.base,
                stride: block as u32,
                n,
                size: res.size * pmat.cols_out,
            };
            super::combine::<RT>(&all, all.size, super::DftTerm::zero(&all), super::DftTerm::zero(&all));
        }
        return;
    }
    let narrow = |value: usize| u32::try_from(value).expect("vector-matrix product beyond the 32-bit range");
    narrow(pmat.base as usize + pmat.blocks().size * block);
    let terms = Terms {
        cols_in: narrow(pmat.cols_in),
        cols_out: narrow(pmat.cols_out),
        dsize: narrow(dsize),
        limbs: narrow(limbs),
        addend: tail.addends[0].is_some() as u32 | (tail.addends[1].is_some() as u32) << 1,
        permute: tail.automorphism.is_some(),
    };
    // An absent addend is bound to a buffer of the launch and never read.
    let [(add0, add0_size), (add1, add1_size)] = tail
        .addends
        .map(|addend| addend.map_or((a, 0), |addend| (addend, addend.size.min(res.size))));
    let (mul, shift) = tail.automorphism.map_or((1, 1), Substitution::scatter);
    let units = block;
    let first = res.size.min(pmat.size - limb_offset);
    let walk = Walk::new(&terms, 1, false)
        .bound(limb_offset + first + dsize - 1, pmat.size)
        .copies(first, pmat.size, dsize, product_limbs);
    let key_limbs = pmat.size.min(res.size + dsize - 1);
    let words = limbs * pmat.cols_in
        + pmat.cols_out * (terms.rows() as usize * pmat.cols_in * key_limbs + res.size * (1 + accumulate as usize))
        + add0_size
        + add1_size;
    launch!(
        RT, if accumulate { Label::VmpDigitProductAdd } else { Label::VmpDigitProduct }, units * 4 * words, product_kernel, (units, RT::GROUP, RT::GROUP);
        [
            res.binding => u32,
            a.binding => u32,
            pmat.binding => u32,
            add0.binding => u32,
            add1.binding => u32,
        ];
        [
            n.ilog2(),
            narrow(res.size),
            pmat.base,
            narrow(pmat.size),
            narrow(limb_offset),
            narrow(product_limbs.min(dsize)),
            narrow(pmat.cols_out),
            add0.stride,
            narrow(add0_size),
            add1.base,
            add1.stride,
            narrow(add1_size),
            mul,
            shift,
            res.base,
            res.base,
            res.base,
            res.base,
            a.base,
            a.base,
            a.base,
            a.base,
            add0.base,
            add0.base,
            add0.base,
            add0.base,
        ];
        [Consts::get(), terms, walk, accumulate]
    );
}

/// Most sources [`digit_products`] and [`digit_products_inverse`] take per launch: the
/// kernels address their sources through the four base words of `pick4`. A giant-tree
/// level or a doubling pass with more sources takes several launches.
pub(crate) const MANY_SOURCES: usize = 4;

/// Base word `s` of four, chosen at compile time.
#[cube]
fn pick4(b0: u32, b1: u32, b2: u32, b3: u32, #[comptime] s: u32) -> u32 {
    let mut base = b3;
    if comptime!(s == 0) {
        base = b0;
    } else if comptime!(s == 1) {
        base = b1;
    } else if comptime!(s == 2) {
        base = b2;
    }
    base
}

/// [`digit_product`] with no limb offset for the sources `a` against one key, at most
/// [`MANY_SOURCES`], into `res`, with `addends` on output column 0 when given and the
/// automorphism `automorphism` shared: one launch that reads `pmat` once. The views of each
/// role share an allocation, a layout and a size.
#[allow(clippy::too_many_arguments)]
pub(crate) fn digit_products<RT: GpuRuntime>(
    res: &[DftColumn],
    a: &[DftColumn],
    pmat: &Pmat,
    dsize: usize,
    product_limbs: usize,
    accumulate: bool,
    addends: Option<&[DftColumn]>,
    automorphism: Option<&Substitution>,
) {
    let m = res.len();
    assert!((1..=MANY_SOURCES).contains(&m), "vector-matrix products: {m} sources");
    assert_eq!(
        a.len(),
        m,
        "vector-matrix products: sources and destinations differ in number"
    );
    let n = pmat.n;
    let block = 4 * n;
    assert!(dsize >= 1, "digit size must be positive");
    let alike = |views: &[DftColumn], what: &str| {
        let first = &views[0];
        assert!(
            views
                .iter()
                .all(|v| v.binding.id == first.binding.id && v.stride == first.stride && v.size == first.size && v.n == n),
            "vector-matrix products: {what} of different allocations or layouts"
        );
    };
    alike(res, "destinations");
    alike(a, "sources");
    assert_eq!(a[0].stride as usize, pmat.cols_in * block, "a.cols() != pmat.cols_in()");
    assert_eq!(res[0].stride as usize, pmat.cols_out * block, "res.cols() != pmat.cols_out()");
    if let Some(addends) = addends {
        assert_eq!(addends.len(), m, "vector-matrix products: one addend per source");
        alike(addends, "addends");
    }
    if let Some(plan) = automorphism {
        assert_eq!(plan.n(), n, "vector-matrix products: automorphism plan of another degree");
    }
    let limbs = a[0].size.min(pmat.rows * dsize);
    assert!(
        limbs != 0 && res[0].size != 0 && pmat.size != 0,
        "vector-matrix products: no product"
    );
    let narrow = |value: usize| u32::try_from(value).expect("vector-matrix product beyond the 32-bit range");
    narrow(pmat.base as usize + pmat.blocks().size * block);
    let terms = Terms {
        cols_in: narrow(pmat.cols_in),
        cols_out: narrow(pmat.cols_out),
        dsize: narrow(dsize),
        limbs: narrow(limbs),
        addend: addends.is_some() as u32,
        permute: automorphism.is_some(),
    };
    let add = addends.map_or(&a[0], |addends| &addends[0]);
    let add_size = addends.map_or(0, |addends| addends[0].size.min(res[0].size));
    let base = |views: &[DftColumn], s: usize| views.get(s).map_or(views[0].base, |v| v.base);
    let add_base = |s: usize| addends.map_or(0, |addends| base(addends, s));
    let (mul, shift) = automorphism.map_or((1, 1), Substitution::scatter);
    let key_limbs = pmat.size.min(res[0].size + dsize - 1);
    let words = pmat.cols_out * terms.rows() as usize * pmat.cols_in * key_limbs
        + m * (limbs * pmat.cols_in + pmat.cols_out * res[0].size * (1 + accumulate as usize) + add_size);
    let walk = Walk::new(&terms, narrow(m), false)
        .bound(res[0].size.min(pmat.size) + dsize - 1, pmat.size)
        .copies(res[0].size.min(pmat.size), pmat.size, dsize, product_limbs);
    // No addend on output column 1: the sources stand in for it.
    launch!(
        RT, if accumulate { Label::VmpDigitProductsAdd } else { Label::VmpDigitProducts }, block * 4 * words, product_kernel, (block, RT::GROUP, RT::GROUP);
        [
            res[0].binding => u32,
            a[0].binding => u32,
            pmat.binding => u32,
            add.binding => u32,
            a[0].binding => u32,
        ];
        [
            n.ilog2(),
            narrow(res[0].size),
            pmat.base,
            narrow(pmat.size),
            0u32,
            narrow(product_limbs.min(dsize)),
            narrow(pmat.cols_out),
            add.stride,
            narrow(add_size),
            0u32,
            0u32,
            0u32,
            mul,
            shift,
            base(res, 0),
            base(res, 1),
            base(res, 2),
            base(res, 3),
            base(a, 0),
            base(a, 1),
            base(a, 2),
            base(a, 3),
            add_base(0),
            add_base(1),
            add_base(2),
            add_base(3),
        ];
        [Consts::get(), terms, walk, accumulate]
    );
}

/// Tiles of `2^mt` lanes [`product_inverse_kernel`] passes through the inverse stages at once:
/// result limbs of one output column, of every source. Two butterflies per thread and stage
/// with four of them.
///
/// Measured on CUDA (CubeCL 0.11.3) with the fused product of a rank-1 key switch (n = 2^16, base2k
/// 52, k 1248) at digit sizes 24, 12 and 8: 173, 214 and 238 us with four tiles, 219, 232 and 252
/// us with two, 183, 223 and 235 us with eight.
const PASS_TILES: u32 = 4;

/// Matrix words a thread keeps in flight ahead of the products that read them: with one matrix
/// row, four limbs ahead. A result limb that reads at least twice as many words, one per lane,
/// loads none ahead: the words of its last digit arrive while it multiplies those of the others.
/// At digit size 1 it has no other digit, and with the inverse stages, whose barriers make a
/// workgroup wait for its slowest load, it loads one limb ahead.
///
/// Measured as [`PASS_TILES`]: 181, 211 and 243 us with eight words, 206, 220 and 237 us with
/// sixteen. At digit size 1, with fused products replayed alone: 342, 203 and 203 us with no limb,
/// one and two limbs ahead for the key switch of the `n15_d35_k180_p18_c2s` bootstrap (n = 2^15, 15
/// rows, 15 limbs into 17), against 213 us for the former kernel, and 985, 938 and 958 us for 24
/// rows (n = 2^16, 24 limbs into 26).
const AHEAD_LOADS: u32 = 4;

/// Result limbs one iteration of a product walk unrolls, for one source and for several, before
/// its window moves on. A walk that unrolls whole cycles of its window moves no word between
/// registers, but its code grows with the digit size and the sources, and compiling it took
/// the time of hundreds of bootstraps.
///
/// Measured on CUDA (CubeCL 0.11.3, the driver's cache off) against whole cycles of the window, up
/// to 28 limbs per iteration: the first `n16_d35_k733_p20_s2c` bootstrap of a process (n = 2^16)
/// in 10.3 s against 21.1 s (8.8 s for the former kernel), and the bootstraps after it in 47.5 ms
/// against 47.5 ms (medians of 23, two runs each). The fused product of four sources at digit size
/// 24 (one row, 24 limbs into 26) compiled in 0.35 s against 15.1 s and ran in 0.63 ms against
/// 0.73 ms; at digit size 8 (3 rows, 24 limbs into 26), 0.35 s against 3.0 s and 0.68 ms against
/// 0.77 ms.
const SPAN_LIMBS: u32 = 4;
const SPAN_LIMBS_MANY: u32 = 2;

/// How a product walks the matrix, fixed at compile time.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Walk {
    /// Sources against the matrix.
    sources: u32,
    /// Matrix words of one lane `(row, input column)` the window holds when an iteration starts:
    /// the digit size and the limbs loaded ahead.
    slots: u32,
    /// Result limbs of one output column per pass through the inverse stages; 1 without them.
    steps: u32,
    /// Result limbs one iteration of the walk unrolls (see [`SPAN_LIMBS`]): a multiple of `steps`,
    /// so that the tile of every result is known at compile time.
    span: u32,
    /// Whether the products of the result read fewer matrix limbs than the matrix has, so that
    /// the loads stop at the last limb they read, `key_end`: the window takes the limbs from
    /// the next one on as zero, through loads clamped to that last limb. Without it the walk
    /// loads limbs up to the end of the matrix, `span + slots` past the last result limb of a
    /// span (see [`key_word`]).
    ///
    /// Measured on CUDA (CubeCL 0.11.3) with the fused products of the `n16_d35_k733_p20_s2c`
    /// bootstrap (n = 2^16), each replayed alone: 370 us against 390 us at digit size 4 (a key of 7
    /// rows and 33 limbs, 26 limbs into 28), 194 against 218 us at digit size 8 with two addends (3
    /// rows, 33 limbs, 17 limbs into 19), and 10.29 against 10.59 ms for the 59 of one bootstrap. A
    /// bound in every launch cost 218 against 213 us at digit size 8, 24 limbs into 26, where the
    /// products read the whole matrix: hence a flag the launch sets.
    bounded: bool,
    /// Whether the walk emits its straight copy, its checked copy, or both (see [`Walk::copies`]).
    straight: bool,
    checked: bool,
}

impl Walk {
    /// The walk of `sources` sources for the terms `t`, with passes through the inverse stages
    /// or without.
    fn new(t: &Terms, sources: u32, passes: bool) -> Self {
        // Matrix words a result limb reads, one per lane.
        let lanes = t.rows() * t.cols_in;
        let ahead = if lanes < 2 * AHEAD_LOADS {
            AHEAD_LOADS.div_ceil(lanes)
        } else {
            u32::from(passes && t.dsize == 1)
        };
        let steps = if passes { (PASS_TILES / sources).max(1) } else { 1 };
        let span = if sources == 1 { SPAN_LIMBS } else { SPAN_LIMBS_MANY };
        Self {
            sources,
            slots: t.dsize + ahead,
            steps,
            span: span.next_multiple_of(steps),
            bounded: false,
            straight: true,
            checked: true,
        }
    }

    /// Window cells of one lane: the words of `slots`, and one more for each limb of an iteration.
    fn cells(&self) -> u32 {
        self.slots + self.span
    }

    /// The walk emitting the copies a launch of `filled` result limbs runs: the straight one while
    /// its spans end at or below `edge`, where the last digit stops contributing (see
    /// [`product_inverse_kernel`]), and the checked one for a span past it. One copy alone needs
    /// no test between them.
    fn copies(mut self, filled: usize, key_size: usize, dsize: usize, product_limbs: usize) -> Self {
        let edge = (key_size + 1 + product_limbs.min(dsize)).saturating_sub(dsize);
        self.straight = (self.span as usize).min(filled) <= edge;
        self.checked = filled > edge;
        self
    }

    /// The walk with its loads bounded when the products of the result read the matrix limbs
    /// below `key_end` alone, fewer than the `key_size` it has.
    fn bound(mut self, key_end: usize, key_size: usize) -> Self {
        self.bounded = key_end < key_size;
        self
    }

    /// Panics unless the tiles the passes hold, `steps * sources` of `2^mt` lanes, fit the
    /// runtime's workgroup memory: `inverse_head` admits `mt` for the blocks of the result
    /// columns, which is not that count.
    fn assert_fits<RT: GpuRuntime>(&self, mt: u32) {
        assert!(
            (self.steps * self.sources) << mt <= 1 << RT::NTT.log_shared_lanes,
            "fused product: the inverse passes take more workgroup memory than the runtime has"
        );
    }
}

/// The product of up to [`MANY_SOURCES`] sources by a key of two output columns, each followed
/// by the first launch of the inverse transform of its result: its last `mt` stages, on the
/// contiguous block of `2^mt` lanes a workgroup owns in one plane. Source `s` reads `a` from word
/// `a_base{s}` and stores from `res_base{s}`; a single source may take addends on its two output
/// columns.
///
/// A thread computes the result limbs at its own point one output column after the other, each
/// limb whole: limb `j` reads key limbs `j .. j + dsize` of every lane `(row, input column)`, and
/// the thread keeps, per lane, a window of the key words of the limbs of one iteration of the
/// walk: `slots` words from its first limb on, those it reads and the next `slots - dsize`, loaded
/// ahead of the limbs that read them, then one more for each of its `span` limbs. Every word sits
/// at an index fixed at compile time, and the products hold the source limbs, the window and one
/// accumulator. After an iteration the window moves `span` limbs on, `slots` words per lane
/// (see [`SPAN_LIMBS`]). Every `steps` limbs, the workgroup passes the results of those limbs of every
/// source through shared memory, one barrier per stage, and stores the lanes the inverse launch
/// would have stored.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if, clippy::collapsible_else_if)]
fn product_inverse_kernel(
    res: &mut [u32],
    a: &[u32],
    key: &[u32],
    tw: &[u32],
    add0: &[u32],
    add1: &[u32],
    log_n: u32,
    res_size: u32,
    key_base: u32,
    key_size: u32,
    product_limbs: u32,
    cols_out: u32,
    add0_base: u32,
    add0_stride: u32,
    add0_size: u32,
    add1_base: u32,
    add1_stride: u32,
    add1_size: u32,
    res_base0: u32,
    res_base1: u32,
    res_base2: u32,
    res_base3: u32,
    a_base0: u32,
    a_base1: u32,
    a_base2: u32,
    a_base3: u32,
    #[comptime] c: Consts,
    #[comptime] t: Terms,
    #[comptime] mt: u32,
    #[comptime] k: Walk,
) {
    let log_block = log_n + 2u32;
    let cols_in = t.cols_in;
    let dsize = t.dsize;
    let rows = comptime!(t.rows());
    let m = k.sources;
    let slots = k.slots;
    let cells = comptime!(k.cells());
    let steps = k.steps;
    let tiles = comptime!(k.steps * k.sources);
    // Tile `step * sources + s` holds limb `step` of the pass of source `s`.
    let mut sh = Shared::<[u32]>::new_slice(comptime!((tiles as usize) << mt));
    let u = UNIT_POS;
    let tile = CUBE_POS as u32;
    let word = (tile << mt) + u;
    // Workgroups past the planes have nothing to do. The test reads the workgroup alone, so
    // that the barriers inside stay in uniform control flow.
    if tile < (1u32 << (log_block - mt)) {
        let plane = word >> log_n;
        let q = sel4(plane, c.q);
        let nq = sel4(plane, c.nq);
        let nq2 = sel4(plane, c.nq2);
        let r = sel4(plane, c.r);
        let mu = sel4(plane, c.mu60);
        // The block of the workgroup in its plane, and its twiddle entry at the first of the
        // stages: see `tile_pass`.
        let block = tile - (plane << (log_n - mt));
        let tile_tb = (1u32 << (log_n - mt)) + block;
        let toff = (plane << log_n) + (4u32 << log_n);
        // Stage `mt - 1 - e` of a tile pairs lanes `2^e` apart. Thread `u` runs butterfly
        // `u mod 2^(mt-1)` of every tile of the parity of `u >> (mt - 1)`, with one twiddle per
        // stage for all of them and every pass.
        let pair_index = u & comptime!((1u32 << (mt - 1)) - 1);
        let parity = u >> comptime!(mt - 1);
        let mut wqs = Sequence::<u32>::new();
        #[unroll]
        for e in 0..mt {
            wqs.push(tw[(toff + tile_tb * comptime!(1u32 << (mt - 1 - e)) + (pair_index >> e)) as usize]);
        }

        // Source limb `l` of input column `col` of source `s` is register `(s * limbs + l) * cols_in + col`.
        let mut xs = Sequence::<u32>::new();
        #[unroll]
        for s in 0..m {
            let a_base = pick4(a_base0, a_base1, a_base2, a_base3, s);
            #[unroll]
            for l in 0..t.limbs {
                #[unroll]
                for col in 0..cols_in {
                    xs.push(a[(a_base + ((l * cols_in + col) << log_block) + word) as usize]);
                }
            }
        }

        let first = min(res_size, key_size);
        // The limbs the products of the result read end at `key_end` (see `Walk::bounded`): a
        // limb past `first` that an addend fills reads none, `first` being then `key_size`.
        let mut key_end = key_size;
        if comptime!(k.bounded) {
            key_end = min(key_size, first + dsize - 1u32);
        }
        // Result limbs that are not zero: those of the product and of the addends.
        let filled = max(first, max(add0_size, add1_size));
        // Every digit contributes below `edge`, where `j + dropped - 1` reaches `key_size` for
        // digit 1; the matrix limbs past the matrix are zero (see `key_word`), and so are the
        // products of the limbs past `first`.
        let clip = key_size + 1u32 + product_limbs;
        let edge = clip - min(clip, dsize);
        let dropped = dsize - product_limbs;

        // Slot `p` of lane `(row, col)` is cell `(row * cols_in + col) * slots + p`.
        let mut window = Sequence::<RuntimeCell<u32>>::new();
        #[unroll]
        for _ in 0..comptime!(rows * t.cols_in * k.cells()) {
            window.push(RuntimeCell::<u32>::new(0u32));
        }

        for d in 0..cols_out {
            let lane = key_base + (d << log_block) + word;
            #[unroll]
            for row in 0..rows {
                #[unroll]
                for col in 0..cols_in {
                    #[unroll]
                    for p in 0..slots {
                        window
                            .index(comptime!(((row * cols_in + col) * cells + p) as usize))
                            .store(key_word(
                                key,
                                lane,
                                p,
                                key_size,
                                key_end,
                                log_block,
                                comptime!(row * cols_in + col),
                                t.cols_out,
                            ));
                    }
                }
            }
            // Addend `j` of the output column sits in cell `j mod steps` of a window filled `steps`
            // limbs ahead of the limb that adds it, as the key words are: loaded after the
            // products of its limb, its latency stalls the whole workgroup, one per multiprocessor
            // at the registers the walk takes. Measured on CUDA (CubeCL 0.11.3) with the
            // relinearizations of the `n16_d35_k733_p20_s2c` bootstrap (n = 2^16, digit size 8, a
            // key of 3 rows and 33 limbs, two addends), each replayed alone: 246 and 194 us at 24
            // limbs into 26 and 17 into 19, against 416 and 289 us with the addends loaded after
            // the products, and 293 and 193 us for the former kernel.
            let mut ahead = Sequence::<RuntimeCell<u32>>::new();
            if comptime!(t.addend != 0) {
                #[unroll]
                for p in 0..steps {
                    ahead.push(RuntimeCell::<u32>::new(addend_word(
                        add0,
                        add1,
                        d,
                        p,
                        add0_base,
                        add0_stride,
                        add0_size,
                        add1_base,
                        add1_stride,
                        add1_size,
                        word,
                        t.addend,
                    )));
                }
            }
            let mut jb = 0u32;
            while jb < filled {
                let xr = refresh(&xs, jb, comptime!(m * t.limbs * t.cols_in));
                // A span whose limbs all take every digit runs straight: no test between two limbs,
                // its limbs past the result computed for nothing, not stored, and passed through the
                // stages for nothing when a pass holds a limb of the result. The others test every
                // limb and every digit. A launch emits the copies its spans take (see `Walk::copies`).
                let straight = min(jb + k.span, filled) <= edge;
                #[unroll]
                for version in 0..2u32 {
                    let checked = comptime!(version == 1);
                    if comptime!(if checked { k.checked } else { k.straight }) {
                        let mut run = true;
                        if comptime!(k.straight && k.checked) {
                            run = straight;
                            if comptime!(checked) {
                                run = !straight;
                            }
                        }
                        if run {
                            #[unroll]
                            for ts in 0..k.span {
                                let j = jb + ts;
                                let mut wanted = true;
                                if comptime!(checked) {
                                    wanted = j < filled;
                                }
                                if wanted {
                                    // The addend of limb `j`, zero past the addend, whose cell takes
                                    // that of limb `j + steps`. Only a single source takes addends.
                                    let mut y = 0u32;
                                    if comptime!(t.addend != 0) {
                                        let cell = ahead.index(comptime!((ts % steps) as usize));
                                        y = cell.read();
                                        cell.store(addend_word(
                                            add0,
                                            add1,
                                            d,
                                            j + steps,
                                            add0_base,
                                            add0_stride,
                                            add0_size,
                                            add1_base,
                                            add1_stride,
                                            add1_size,
                                            word,
                                            t.addend,
                                        ));
                                    }
                                    #[unroll]
                                    for s in 0..m {
                                        let acc = limb_sum(&xr, &window, j, key_size, dropped, r, t, cells, s, ts, checked);
                                        let mut value = barrett60(fold64(acc, r), q, mu);
                                        if comptime!(t.addend != 0) {
                                            let sum = value + y;
                                            value = min(sum, sum - q);
                                        }
                                        sh[((comptime!((ts % steps) * m + s) << mt) + u) as usize] = value;
                                    }
                                }
                                // The window takes key limb `j + slots`, which the limbs from `j + 1` on read.
                                #[unroll]
                                for row in 0..rows {
                                    #[unroll]
                                    for col in 0..cols_in {
                                        window
                                            .index(comptime!(((row * cols_in + col) * cells + slots + ts) as usize))
                                            .store(key_word(
                                                key,
                                                lane,
                                                j + slots,
                                                key_size,
                                                key_end,
                                                log_block,
                                                comptime!(row * cols_in + col),
                                                t.cols_out,
                                            ));
                                    }
                                }
                                if comptime!((ts + 1) % steps == 0) {
                                    let start = jb + comptime!(ts + 1 - steps);
                                    // A pass of limbs all past the result is skipped, also in a
                                    // straight span: the test is one per pass, and the same for the
                                    // workgroup. Measured on CUDA (CubeCL 0.11.3) with the 59 fused
                                    // products of one `n16_d35_k733_p20_s2c` bootstrap, each replayed
                                    // alone: 10.28 ms in all against 10.52 ms with every pass of a
                                    // straight span run (10.74 ms for the former kernel), and 12.9
                                    // against 20.5 us for a key switch of 2 limbs into 4 at digit size
                                    // 4 (7 rows, a 33-limb key), whose span of 8 limbs held one pass of
                                    // the result. A test per limb in a straight span as well took 12.24
                                    // ms in all.
                                    if start < filled {
                                        // Tiles that hold a result limb; the others are skipped. A
                                        // straight span passes them all.
                                        let mut held = tiles.runtime();
                                        if comptime!(checked) {
                                            held = min(filled - start, steps) * m;
                                        }
                                        sync_cube();
                                        #[unroll]
                                        for e in 0..mt {
                                            let half = comptime!(1u32 << e);
                                            let low =
                                                ((pair_index >> e) << comptime!(e + 1)) | (pair_index & comptime!(half - 1));
                                            let wq = *wqs.index(e as usize);
                                            let w = wq.mul_hi(q) + 1u32;
                                            #[unroll]
                                            for pair in 0..comptime!(tiles.div_ceil(2)) {
                                                let b = pair * 2u32 + parity;
                                                // An even count of tiles pairs every thread with one.
                                                let i0 = ((b << mt) + low) as usize;
                                                let i1 = i0 + half as usize;
                                                if comptime!(checked || tiles % 2 == 1) {
                                                    if b < held {
                                                        let out = gs(sh[i0], sh[i1], wq, w, nq, nq2);
                                                        sh[i0] = out.0;
                                                        sh[i1] = out.1;
                                                    }
                                                } else {
                                                    let out = gs(sh[i0], sh[i1], wq, w, nq, nq2);
                                                    sh[i0] = out.0;
                                                    sh[i1] = out.1;
                                                }
                                            }
                                            sync_cube();
                                        }
                                        #[unroll]
                                        for step in 0..steps {
                                            let jj = start + step;
                                            if jj < filled {
                                                #[unroll]
                                                for s in 0..m {
                                                    let res_base = pick4(res_base0, res_base1, res_base2, res_base3, s);
                                                    res[(res_base + ((jj * comptime!(t.cols_out) + d) << log_block) + word)
                                                        as usize] = sh[((comptime!(step * m + s) << mt) + u) as usize];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // The window moves on `span` limbs: cell `p` takes the word of cell `p + span`.
                #[unroll]
                for lane_cells in 0..comptime!(rows * t.cols_in) {
                    #[unroll]
                    for p in 0..slots {
                        let kept = window.index(comptime!((lane_cells * cells + p + k.span) as usize)).read();
                        window.index(comptime!((lane_cells * cells + p) as usize)).store(kept);
                    }
                }
                jb += k.span;
            }
            // Past the product and the addends the result is zero, and so is its transform.
            #[unroll]
            for s in 0..m {
                let res_base = pick4(res_base0, res_base1, res_base2, res_base3, s);
                for jj in filled..res_size {
                    res[(res_base + ((jj * comptime!(t.cols_out) + d) << log_block) + word) as usize] = 0u32;
                }
            }
        }
    }
}

/// [`digit_product`] of one source into a fresh result, with `addends` on its
/// first two columns and no automorphism, and with the first launch of the
/// inverse transform of the result fused in:
/// `res` receives the lanes [`super::inverse_tail`] completes. `mt` is the
/// stage count of that launch ([`super::inverse_head`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn digit_product_inverse<RT: GpuRuntime>(
    twiddles: &GpuBuf<RT>,
    res: &DftColumn,
    a: &DftColumn,
    pmat: &Pmat,
    dsize: usize,
    product_limbs: usize,
    addends: [Option<&DftColumn>; 2],
    mt: u32,
) {
    let n = pmat.n;
    let block = 4 * n;
    assert!(dsize >= 1, "digit size must be positive");
    assert!(res.n == n && a.n == n, "vector-matrix product between different degrees");
    assert_eq!(a.stride as usize, pmat.cols_in * block, "a.cols() != pmat.cols_in()");
    assert_eq!(res.stride as usize, pmat.cols_out * block, "res.cols() != pmat.cols_out()");
    assert_eq!(pmat.cols_out, 2, "fused inverse products take two output columns");
    assert!(
        (1..=10).contains(&mt) && mt < n.ilog2(),
        "fused product: no such inverse launch"
    );
    let limbs = a.size.min(pmat.rows * dsize);
    assert!(
        limbs != 0 && res.size != 0 && pmat.size != 0,
        "fused product: nothing to multiply"
    );
    let narrow = |value: usize| u32::try_from(value).expect("vector-matrix product beyond the 32-bit range");
    narrow(pmat.base as usize + pmat.blocks().size * block);
    let terms = Terms {
        cols_in: narrow(pmat.cols_in),
        cols_out: narrow(pmat.cols_out),
        dsize: narrow(dsize),
        limbs: narrow(limbs),
        addend: addends[0].is_some() as u32 | (addends[1].is_some() as u32) << 1,
        permute: false,
    };
    for (col, addend) in addends.iter().enumerate() {
        if let Some(addend) = addend {
            assert_eq!(addend.n, n, "fused product: addend of another degree");
            assert!(col < pmat.cols_out, "fused product: addend column out of range");
        }
    }
    // An absent addend is bound to a buffer of the launch and never read.
    let [(add0, add0_size), (add1, add1_size)] =
        addends.map(|addend| addend.map_or((a, 0), |addend| (addend, addend.size.min(res.size))));
    let twiddles = twiddles.view().binding().expect("transform tables hold storage");
    let key_limbs = pmat.size.min(res.size + dsize - 1);
    let words = limbs * pmat.cols_in
        + pmat.cols_out * (terms.rows() as usize * pmat.cols_in * key_limbs + res.size)
        + add0_size
        + add1_size;
    let walk = Walk::new(&terms, 1, true)
        .bound(res.size.min(pmat.size) + dsize - 1, pmat.size)
        .copies(
            res.size.min(pmat.size).max(add0_size).max(add1_size),
            pmat.size,
            dsize,
            product_limbs,
        );
    walk.assert_fits::<RT>(mt);
    launch!(
        RT, Label::VmpDigitProductInverse, block * 4 * words, product_inverse_kernel, (block, 1 << mt, 1 << mt);
        [
            res.binding => u32,
            a.binding => u32,
            pmat.binding => u32,
            twiddles => u32,
            add0.binding => u32,
            add1.binding => u32,
        ];
        [
            n.ilog2(),
            narrow(res.size),
            pmat.base,
            narrow(pmat.size),
            narrow(product_limbs.min(dsize)),
            narrow(pmat.cols_out),
            add0.base,
            add0.stride,
            narrow(add0_size),
            add1.base,
            add1.stride,
            narrow(add1_size),
            res.base,
            res.base,
            res.base,
            res.base,
            a.base,
            a.base,
            a.base,
            a.base,
        ];
        [Consts::get(), terms, mt, walk]
    );
}

/// [`digit_product_inverse`] without addends for the sources `a` against one key, at most
/// [`MANY_SOURCES`], into fresh results `res`: one launch that reads `pmat` once. The views of
/// each role share an allocation, a layout and a size.
pub(crate) fn digit_products_inverse<RT: GpuRuntime>(
    twiddles: &GpuBuf<RT>,
    res: &[DftColumn],
    a: &[DftColumn],
    pmat: &Pmat,
    dsize: usize,
    product_limbs: usize,
    mt: u32,
) {
    let m = res.len();
    assert!((1..=MANY_SOURCES).contains(&m), "fused products: {m} sources");
    assert_eq!(a.len(), m, "fused products: sources and destinations differ in number");
    let n = pmat.n;
    let block = 4 * n;
    assert!(dsize >= 1, "digit size must be positive");
    let alike = |views: &[DftColumn], what: &str| {
        let first = &views[0];
        assert!(
            views
                .iter()
                .all(|v| v.binding.id == first.binding.id && v.stride == first.stride && v.size == first.size && v.n == n),
            "fused products: {what} of different allocations or layouts"
        );
    };
    alike(res, "destinations");
    alike(a, "sources");
    assert_eq!(a[0].stride as usize, pmat.cols_in * block, "a.cols() != pmat.cols_in()");
    assert_eq!(res[0].stride as usize, pmat.cols_out * block, "res.cols() != pmat.cols_out()");
    assert_eq!(pmat.cols_out, 2, "fused inverse products take two output columns");
    assert!(
        (1..=10).contains(&mt) && mt < n.ilog2(),
        "fused products: no such inverse launch"
    );
    let limbs = a[0].size.min(pmat.rows * dsize);
    assert!(
        limbs != 0 && res[0].size != 0 && pmat.size != 0,
        "fused products: nothing to multiply"
    );
    let narrow = |value: usize| u32::try_from(value).expect("vector-matrix product beyond the 32-bit range");
    narrow(pmat.base as usize + pmat.blocks().size * block);
    let terms = Terms {
        cols_in: narrow(pmat.cols_in),
        cols_out: narrow(pmat.cols_out),
        dsize: narrow(dsize),
        limbs: narrow(limbs),
        addend: 0,
        permute: false,
    };
    let base = |views: &[DftColumn], s: usize| views.get(s).map_or(views[0].base, |v| v.base);
    let twiddles = twiddles.view().binding().expect("transform tables hold storage");
    let key_limbs = pmat.size.min(res[0].size + dsize - 1);
    let words = pmat.cols_out * terms.rows() as usize * pmat.cols_in * key_limbs
        + m * (limbs * pmat.cols_in + pmat.cols_out * res[0].size);
    let walk = Walk::new(&terms, narrow(m), true)
        .bound(res[0].size.min(pmat.size) + dsize - 1, pmat.size)
        .copies(res[0].size.min(pmat.size), pmat.size, dsize, product_limbs);
    walk.assert_fits::<RT>(mt);
    // No addend: the sources stand in for both.
    launch!(
        RT, Label::VmpDigitProductsInverse, block * 4 * words, product_inverse_kernel, (block, 1 << mt, 1 << mt);
        [
            res[0].binding => u32,
            a[0].binding => u32,
            pmat.binding => u32,
            twiddles => u32,
            a[0].binding => u32,
            a[0].binding => u32,
        ];
        [
            n.ilog2(),
            narrow(res[0].size),
            pmat.base,
            narrow(pmat.size),
            narrow(product_limbs.min(dsize)),
            narrow(pmat.cols_out),
            0u32,
            0u32,
            0u32,
            0u32,
            0u32,
            0u32,
            base(res, 0),
            base(res, 1),
            base(res, 2),
            base(res, 3),
            base(a, 0),
            base(a, 1),
            base(a, 2),
            base(a, 3),
        ];
        [Consts::get(), terms, mt, walk]
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn extract_rows_kernel(
    res: &mut [u32],
    a: &[u32],
    // Words of one `(row, input column)` entry of `res`.
    entry: u32,
    entries: u32,
    cols_in: u32,
    res_base: u32,
    a_base: u32,
    // Words of one entry of `a`.
    a_entry: u32,
    first_row: u32,
    row_step: u32,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < entries * entry {
        let index = pos / entry;
        let word = pos - index * entry;
        let row = index / cols_in;
        let col = index - row * cols_in;
        let from = (first_row + row * row_step) * cols_in + col;
        res[(res_base + pos) as usize] = a[(a_base + from * a_entry + word) as usize];
    }
}

/// `res[r] = a[first_row + r * row_step]` for every row of `res`, over the
/// leading `res.size` limbs.
pub(crate) fn extract_rows<RT: GpuRuntime>(res: &Pmat, a: &Pmat, first_row: usize, row_step: usize) {
    assert!(
        res.n == a.n && res.cols_in == a.cols_in && res.cols_out == a.cols_out,
        "row extraction between matrices of different shapes"
    );
    assert!(res.size <= a.size, "row extraction: res.size() > a.size()");
    assert!(row_step > 0, "row extraction: row_step must be positive");
    if res.rows == 0 || res.size == 0 {
        return;
    }
    assert!(
        first_row + (res.rows - 1) * row_step < a.rows,
        "row extraction: selected rows out of range"
    );
    let block = 4 * res.n;
    let entry = res.size * res.cols_out * block;
    let entries = res.rows * res.cols_in;
    let narrow = |value: usize| u32::try_from(value).expect("prepared matrix beyond the 32-bit word range");
    narrow(a.base as usize + a.blocks().size * block);
    narrow(res.base as usize + entries * entry);
    launch!(
        RT, Label::VmpExtractRows, entries * entry * 8, extract_rows_kernel, (entries * entry, RT::GROUP, RT::GROUP);
        [
            res.binding => u32,
            a.binding => u32,
        ];
        [
            narrow(entry),
            narrow(entries),
            narrow(res.cols_in),
            res.base,
            a.base,
            narrow(a.size * a.cols_out * block),
            narrow(first_row),
            narrow(row_step),
        ];
        []
    );
}
