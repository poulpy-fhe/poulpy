//! The products of a batch of ciphertexts by the same keys: the step of block-binary blind rotations, and the gadget
//! product of key switches.
//!
//! The step of block-binary blind rotations under one key: the accumulator of each by the keys of a block, each
//! product by `X^a - 1`, summed.
//!
//! `res[b][d][j] = sum_i (X^a_{i,b} - 1) * sum_{r, c} acc[b][c][r] * K_i[r][c][d][j]`
//!
//! One thread per (prime, coefficient) and rotation `b` loads the accumulator once, then takes the keys one after the
//! other: it scales the accumulator by the value of `X^a_{i,b} - 1` at its own slot, and adds the products by the words
//! of the key to one sum per result word. Slot `s` holds the value at `psi^(2 bitrev(s) + 1)`, so that of `X^a` is a
//! power of `psi` the forward twiddles hold: no monomial is bound. The rotations of a launch read the same words of the
//! keys, which the caches of the device hold.

use cubecl::prelude::*;

use super::{
    DftColumn, Pmat,
    primes::{Consts, FOLD_TERMS, barrett60, fold64, mul_lazy, sel4},
    tables::RingTables,
};
use crate::runtime::{Binding, GpuRuntime, Label, launch};

/// Keys a launch multiplies by: the kernel binds eight key buffers, one launch for the blocks of 7 of the binary-FHE
/// parameters. A longer block takes several launches.
pub(crate) const BLOCK_KEYS: usize = 8;

/// Result words a thread sums at once, each on 64 bits: the four limbs of the two columns of the binary-FHE parameters.
/// A wider result takes several launches, a run of its limbs each.
const BLOCK_SUMS: usize = 8;

/// The shape of a launch, fixed at compile time.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Block {
    keys: u32,
    /// Limbs and columns of an accumulator.
    rows: u32,
    cols_in: u32,
    cols: u32,
    /// Limbs of the result the launch writes.
    limbs: u32,
    accumulate: bool,
}

impl Block {
    /// Words a thread reads of an accumulator, one per limb and column.
    fn lanes(&self) -> u32 {
        self.rows * self.cols_in
    }

    /// Words a thread writes of a result, one per limb and column.
    fn words(&self) -> u32 {
        self.cols * self.limbs
    }

    /// Whether a sum is folded before its term `index`: every [`FOLD_TERMS`] terms after the first.
    fn fold_at(index: u32) -> bool {
        index != 0 && index.is_multiple_of(FOLD_TERMS)
    }
}

/// Word `index` past the start of key `i`.
#[cube]
#[allow(clippy::too_many_arguments, unused_assignments)]
fn key_word(
    k0: &[u32],
    k1: &[u32],
    k2: &[u32],
    k3: &[u32],
    k4: &[u32],
    k5: &[u32],
    k6: &[u32],
    k7: &[u32],
    index: u32,
    #[comptime] i: u32,
) -> u32 {
    let mut word = 0u32;
    if comptime!(i == 0) {
        word = k0[index as usize];
    } else if comptime!(i == 1) {
        word = k1[index as usize];
    } else if comptime!(i == 2) {
        word = k2[index as usize];
    } else if comptime!(i == 3) {
        word = k3[index as usize];
    } else if comptime!(i == 4) {
        word = k4[index as usize];
    } else if comptime!(i == 5) {
        word = k5[index as usize];
    } else if comptime!(i == 6) {
        word = k6[index as usize];
    } else {
        word = k7[index as usize];
    }
    word
}

/// Scalar `i` of eight, chosen at compile time.
#[cube]
#[allow(clippy::too_many_arguments)]
fn pick8(s0: u32, s1: u32, s2: u32, s3: u32, s4: u32, s5: u32, s6: u32, s7: u32, #[comptime] i: u32) -> u32 {
    let mut s = s0;
    if comptime!(i == 1) {
        s = s1;
    } else if comptime!(i == 2) {
        s = s2;
    } else if comptime!(i == 3) {
        s = s3;
    } else if comptime!(i == 4) {
        s = s4;
    } else if comptime!(i == 5) {
        s = s5;
    } else if comptime!(i == 6) {
        s = s6;
    } else if comptime!(i == 7) {
        s = s7;
    }
    s
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn block_product_kernel(
    res: &mut [u32],
    acc: &[u32],
    twiddles: &[u32],
    powers: &[u32],
    k0: &[u32],
    k1: &[u32],
    k2: &[u32],
    k3: &[u32],
    k4: &[u32],
    k5: &[u32],
    k6: &[u32],
    k7: &[u32],
    log_n: u32,
    // Words of the limbs of one entry of a key.
    entry: u32,
    res_base: u32,
    acc_base: u32,
    // The first word the launch reads in each key.
    b0: u32,
    b1: u32,
    b2: u32,
    b3: u32,
    b4: u32,
    b5: u32,
    b6: u32,
    b7: u32,
    // The powers of `X`, below `2n`: `batch` per key, one for each rotation.
    powers_base: u32,
    batch: u32,
    #[comptime] c: Consts,
    #[comptime] t: Block,
) {
    let log_block = log_n + 2u32;
    let pos = ABSOLUTE_POS as u32;
    if pos < (batch << log_block) {
        let rotation = pos >> log_block;
        let word = pos - (rotation << log_block);
        let plane = word >> log_n;
        let slot = word - (plane << log_n);
        let q = sel4(plane, c.q);
        let q2 = sel4(plane, c.q2);
        let nq = sel4(plane, c.nq);
        let r = sel4(plane, c.r);
        let mu = sel4(plane, c.mu60);
        let up = 32u32 - log_n;
        let n = 1u32 << log_n;
        // The slot holds the value at `psi^point`.
        let point = ((slot.reverse_bits() >> up) << 1u32) + 1u32;

        let mut xs = Sequence::<u32>::new();
        #[unroll]
        for row in 0..t.rows {
            #[unroll]
            for col in 0..t.cols_in {
                let block = (row * batch + rotation) * comptime!(t.cols_in) + col;
                xs.push(acc[(acc_base + (block << log_block) + word) as usize]);
            }
        }
        let mut sums = Sequence::<RuntimeCell<u64>>::new();
        #[unroll]
        for _ in 0..comptime!(t.words()) {
            sums.push(RuntimeCell::<u64>::new(0u64));
        }

        #[unroll]
        for i in 0..t.keys {
            // `X^e` is `psi^(e * point)`, and `psi^n = -1`.
            let e = powers[(powers_base + i * batch + rotation) as usize];
            let exponent = (e * point) & (2u32 * n - 1u32);
            let power = exponent & (n - 1u32);
            let w = twiddles[((plane << log_n) + (power.reverse_bits() >> up)) as usize];
            let base = pick8(b0, b1, b2, b3, b4, b5, b6, b7, i) + word;
            #[unroll]
            for lane in 0..comptime!(t.lanes()) {
                let x = *xs.index(comptime!(lane as usize));
                let y = mul_lazy(x, w, q, nq);
                // `(X^e - 1) x`: `y` or `2q - y`, at most `2q`, plus `q - x`.
                let s = select(exponent < n, y, q2 - y) + q - x;
                let s = min(s, s - q2);
                let s = min(s, s - q);
                #[unroll]
                for j in 0..comptime!(t.words()) {
                    let cell = sums.index(comptime!(j as usize));
                    let key = key_word(k0, k1, k2, k3, k4, k5, k6, k7, base + lane * entry + (j << log_block), i);
                    let mut sum = cell.read();
                    if comptime!(Block::fold_at(i * t.lanes() + lane)) {
                        sum = fold64(sum, r);
                    }
                    cell.store(sum + u64::cast_from(s) * u64::cast_from(key));
                }
            }
        }

        #[unroll]
        for limb in 0..t.limbs {
            #[unroll]
            for col in 0..t.cols {
                let block = (limb * batch + rotation) * comptime!(t.cols) + col;
                let index = (res_base + (block << log_block) + word) as usize;
                let cell = sums.index(comptime!((limb * t.cols + col) as usize));
                let mut x = barrett60(fold64(cell.read(), r), q, mu);
                if comptime!(t.accumulate) {
                    let sum = x + res[index];
                    x = min(sum, sum - q);
                }
                res[index] = x;
            }
        }
    }
}

/// The powers of `X` of a batch of rotations, below `2n`: those of key `i` are the `batch` words from
/// `base + i * batch` of `binding`.
pub(crate) struct Powers {
    pub(crate) binding: Binding,
    pub(crate) base: u32,
    pub(crate) batch: usize,
}

/// `res[b] = sum_i (X^powers[i][b] - 1) * (acc[b] * keys[i])` for every rotation `b` of the batch, over every column and
/// limb of the keys, which share one shape: row `r` of a key multiplies limb `r` of `acc[b]`. `res` and `acc` are column
/// 0 of dense vectors of the output and input columns of the keys, once per rotation, `acc` of at most as many limbs as
/// the keys have rows, over the standard ring. `res` overlaps no operand.
pub(crate) fn block_product<RT: GpuRuntime>(
    tables: RingTables<'_, RT>,
    res: &DftColumn,
    acc: &DftColumn,
    keys: &[Pmat],
    powers: &Powers,
) {
    let first = keys.first().expect("a block has a key");
    let (n, size, cols, batch) = (first.n, first.size, first.cols_out, powers.batch);
    let block = 4 * n;
    assert!(!tables.invariant(), "a blind rotation is over the standard ring");
    assert!(
        (powers.base as usize + keys.len() * batch) * 4 <= powers.binding.offset + powers.binding.len,
        "a block takes one power per key and rotation"
    );
    assert!(
        keys.iter()
            .all(|key| (key.n, key.rows, key.cols_in, key.cols_out, key.size) == (n, first.rows, first.cols_in, cols, size)),
        "the keys of a block share one shape"
    );
    assert!(res.n == n && acc.n == n, "block product between different degrees");
    assert!(
        acc.stride as usize == batch * first.cols_in * block && acc.size <= first.rows,
        "block product: the accumulators differ from the input of the keys"
    );
    assert!(
        res.stride as usize == batch * cols * block && res.size == size,
        "block product: the results differ from the output of the keys"
    );
    assert!(acc.size > 0 && size > 0 && batch > 0, "block product of empty operands");
    let narrow = |value: usize| u32::try_from(value).expect("block product beyond the 32-bit word range");
    for key in keys {
        narrow(key.base as usize + key.blocks().size * block);
    }
    let table = tables.of(n);
    let twiddles = table.twiddles.view().binding().expect("transform tables hold storage");
    let lanes = acc.size * first.cols_in;
    let run = (BLOCK_SUMS / cols).max(1);
    for (group, keys) in keys.chunks(BLOCK_KEYS).enumerate() {
        for limb in (0..size).step_by(run) {
            let shape = Block {
                keys: narrow(keys.len()),
                rows: narrow(acc.size),
                cols_in: narrow(first.cols_in),
                cols: narrow(cols),
                limbs: narrow(run.min(size - limb)),
                accumulate: group > 0,
            };
            let words = shape.words() as usize;
            // Keys past the last repeat it: the kernel does not read them.
            let key = |i: usize| -> &Binding { &keys[i.min(keys.len() - 1)].binding };
            let base = |i: usize| keys.get(i).map_or(0, |key| key.base + narrow(limb * cols * block));
            launch!(
                RT, Label::VmpBlockProduct, batch * block * 4 * (lanes + keys.len() * (lanes * words + 2) + words * (1 + shape.accumulate as usize)), block_product_kernel, (batch * block, RT::GROUP, RT::GROUP);
                [
                    res.binding => u32,
                    acc.binding => u32,
                    twiddles => u32,
                    powers.binding => u32,
                    key(0) => u32,
                    key(1) => u32,
                    key(2) => u32,
                    key(3) => u32,
                    key(4) => u32,
                    key(5) => u32,
                    key(6) => u32,
                    key(7) => u32,
                ];
                [
                    n.ilog2(),
                    narrow(size * cols * block),
                    res.base + narrow(limb * batch * cols * block),
                    acc.base,
                    base(0),
                    base(1),
                    base(2),
                    base(3),
                    base(4),
                    base(5),
                    base(6),
                    base(7),
                    powers.base + narrow(group * BLOCK_KEYS * batch),
                    narrow(batch),
                ];
                [Consts::get(), shape]
            );
        }
    }
}

/// The shape of a launch of [`batch_product`], fixed at compile time.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Shared {
    /// Limbs and columns of an operand.
    rows: u32,
    cols_in: u32,
    cols: u32,
    /// Limbs of the result the launch writes.
    limbs: u32,
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn batch_product_kernel(
    res: &mut [u32],
    a: &[u32],
    key: &[u32],
    log_n: u32,
    batch: u32,
    // Words of the limbs of one entry of the key.
    entry: u32,
    // Limbs from a column of a result to the next.
    size: u32,
    res_base: u32,
    a_base: u32,
    key_base: u32,
    #[comptime] c: Consts,
    #[comptime] t: Shared,
) {
    let log_block = log_n + 2u32;
    let pos = ABSOLUTE_POS as u32;
    if pos < (batch << log_block) {
        let index = pos >> log_block;
        let word = pos - (index << log_block);
        let plane = word >> log_n;
        let q = sel4(plane, c.q);
        let r = sel4(plane, c.r);
        let mu = sel4(plane, c.mu60);

        let mut xs = Sequence::<u32>::new();
        #[unroll]
        for row in 0..t.rows {
            #[unroll]
            for col in 0..t.cols_in {
                let block = (col * batch + index) * comptime!(t.rows) + row;
                xs.push(a[(a_base + (block << log_block) + word) as usize]);
            }
        }
        #[unroll]
        for limb in 0..t.limbs {
            #[unroll]
            for col in 0..t.cols {
                let mut sum = 0u64;
                #[unroll]
                for lane in 0..comptime!(t.rows * t.cols_in) {
                    let x = *xs.index(comptime!(lane as usize));
                    let y = key[(key_base + lane * entry + (comptime!(limb * t.cols + col) << log_block) + word) as usize];
                    if comptime!(Block::fold_at(lane)) {
                        sum = fold64(sum, r);
                    }
                    sum += u64::cast_from(x) * u64::cast_from(y);
                }
                let block = (col * batch + index) * size + limb;
                res[(res_base + (block << log_block) + word) as usize] = barrett60(fold64(sum, r), q, mu);
            }
        }
    }
}

/// `res[b] = a[b] * key` for each of the `batch` operands `b`, over every column of the key and the first limbs of its
/// entries: row `r` of the key multiplies limb `r` of `a[b]`. Both are dense vectors given by their blocks, limb `j` of
/// column `c` of `b` being block `(c * batch + b) * size + j`, `a` of at most as many limbs as the key has rows. `res`
/// overlaps no operand.
pub(crate) fn batch_product<RT: GpuRuntime>(res: &DftColumn, a: &DftColumn, key: &Pmat, batch: usize) {
    let (n, cols) = (key.n, key.cols_out);
    let block = 4 * n;
    assert!(res.n == n && a.n == n, "batch product between different degrees");
    assert!(
        res.stride as usize == block && a.stride as usize == block,
        "a batch product takes dense operands"
    );
    let (rows, size) = (a.size / (batch * key.cols_in), res.size / (batch * cols));
    assert!(
        rows > 0 && a.size == batch * key.cols_in * rows && rows <= key.rows,
        "batch product: the operands differ from the input of the key"
    );
    assert!(
        size > 0 && res.size == batch * cols * size && size <= key.size,
        "batch product: the results differ from the output of the key"
    );
    let narrow = |value: usize| u32::try_from(value).expect("batch product beyond the 32-bit word range");
    narrow(key.base as usize + key.blocks().size * block);
    let lanes = rows * key.cols_in;
    let run = (BLOCK_SUMS / cols).max(1);
    for limb in (0..size).step_by(run) {
        let shape = Shared {
            rows: narrow(rows),
            cols_in: narrow(key.cols_in),
            cols: narrow(cols),
            limbs: narrow(run.min(size - limb)),
        };
        let words = cols * shape.limbs as usize;
        launch!(
            RT, Label::VmpBatchProduct, batch * block * 4 * (lanes + lanes * words + words), batch_product_kernel, (batch * block, RT::GROUP, RT::GROUP);
            [
                res.binding => u32,
                a.binding => u32,
                key.binding => u32,
            ];
            [
                n.ilog2(),
                narrow(batch),
                narrow(key.size * cols * block),
                narrow(size),
                res.base + narrow(limb * block),
                a.base,
                key.base + narrow(limb * cols * block),
            ];
            [Consts::get(), shape]
        );
    }
}
