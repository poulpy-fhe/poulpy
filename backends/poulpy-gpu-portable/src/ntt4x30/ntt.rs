//! The negacyclic NTT over the four primes, on lazy 32-bit lanes.
//!
//! Forward: Cooley-Tukey butterflies `(x, y) -> (x + w y, x - w y)` on lanes in
//! `[0, 4q)`, natural-order input, bit-reversed-order output
//! `out[i] = a(psi^(2 bitrev(i) + 1))`. Inverse: the stages in the opposite
//! order with Gentleman-Sande butterflies `(u, v) -> (u + v, (u - v) w^-1)` on
//! lanes in `[0, 2q)`, `n^-1` folded into stage 0. A product by a twiddle is
//! a Shoup product in `[0, 2q)` for any 32-bit multiplicand. Buffers hold
//! canonical residues outside a transform.
//!
//! A launch runs `mt` consecutive stages. One workgroup owns `2^log_w` tiles of
//! `2^mt` lanes that the stages close over, and runs them as up to three
//! register sub-passes that hand their lanes over through workgroup shared
//! memory, one barrier apart. A transform is as few launches as the runtime's
//! stage count per launch allows (`NttGeometry`): on a GPU one launch over
//! whole polynomials up to degree `2^12` and two above, stages `0..m` on
//! strided columns and stages `m..log_n` on contiguous blocks.
//!
//! A launch transforms a batch of limbs. Polynomial `p` of the batch is prime
//! `p % 4` of limb `p / 4`; its plane starts `limb * stride + (p % 4) * n`
//! words after the base of its buffer.

use cubecl::prelude::*;

use super::{
    DftColumn,
    primes::{Consts, mul_lazy, sel4},
    tables::{RingTables, Table},
};
use crate::{
    runtime::{Binding, GpuBuf, GpuRuntime, Label, NttGeometry, launch},
    znx::Column,
};

/// Most stages of one launch.
const MAX_TILE_STAGES: u32 = 12;
const MAX_SUBS: usize = 3;

/// Lanes stay lazy between the launches of a transform.
const STORE_LAZY: u32 = 0;
/// The last forward launch: from `[0, 4q)` to `[0, q)`.
const STORE_FORWARD: u32 = 1;
/// The last inverse launch: from the `[0, 2q)` of the scaling stage to `[0, q)`.
const STORE_INVERSE: u32 = 2;

/// The first sub-pass reads lanes of the transform.
const SOURCE_RESIDUES: u32 = 0;
/// The first sub-pass reads `i64` coefficients and reduces them modulo the plane's prime.
const SOURCE_LIMBS: u32 = 1;
/// [`SOURCE_LIMBS`] of the conjugate-invariant ring: the coefficients go
/// through the change to the negacyclic basis, `b_j = alpha^-j (c_j - i c_{n-j})`.
const SOURCE_LIMBS_INVARIANT: u32 = 2;

/// Compile-time geometry of a launch.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Tile {
    log_n: u32,
    /// A tile has `2^mt` lanes and closes over `mt` stages.
    mt: u32,
    /// The first stage of the launch: the tile closes over stages
    /// `first..first + mt`, on lanes `2^(log_n - first - mt)` apart inside one
    /// of the `2^first` blocks the earlier stages left independent. A launch
    /// from stage 0 works on strided columns of the whole polynomial, the
    /// launch of the last stages on contiguous blocks.
    first: u32,
    /// log2 of the tiles one workgroup owns.
    log_w: u32,
    /// The tiles of a launch on contiguous blocks that reads residues are
    /// numbered limb first; false elsewhere, and for a single limb, whose
    /// tiles that numbering would leave in place.
    by_limb: bool,
    /// log2 of the threads per tile.
    log_tpt: u32,
    nsubs: u32,
    /// Stages of each sub-pass, in processing order.
    sub_k: [u32; MAX_SUBS],
    /// First in-tile stage of each sub-pass, in processing order.
    sub_a: [u32; MAX_SUBS],
    /// The swizzle of the tiles in shared memory, see [`slot`]: the chunks of
    /// `2^grain` lanes of each row of 32 lanes of a tile are permuted, chunk
    /// `c` of lane `e` of tile `w` moved to chunk `c ^ h`. `h` has the low
    /// `5 - grain` bits of the terms `e >> 5` (with `rows`),
    /// `(e >> blocks) << blocks_up` (with `blocks` not 0) and
    /// `(w & tiles) << tiles_up`.
    grain: u32,
    rows: bool,
    blocks: u32,
    blocks_up: u32,
    tiles: u32,
    tiles_up: u32,
    /// The lanes are loaded into shared memory lane-major before the first
    /// sub-pass; see [`tile_pass`].
    gather: bool,
}

impl Tile {
    /// `mt` stages as `ceil(mt / 4)` sub-passes of near-equal radix, with as
    /// many tiles per workgroup as reach the runtime's thread count (and its
    /// least tile count, strided or not) within its shared memory and 1024
    /// threads. `busy` sizes the threads of a contiguous tile by its largest
    /// sub-pass (see [`BUSY_TILES`]).
    fn new(geometry: NttGeometry, log_n: u32, first: u32, mt: u32, inverse: bool, busy: bool) -> Self {
        assert!((1..=MAX_TILE_STAGES).contains(&mt) && first + mt <= log_n);
        let nsubs = mt.div_ceil(4);
        let radix = |i: u32| mt / nsubs + (i < mt % nsubs) as u32;
        let strided = first + mt < log_n;
        // A sub-pass of `k` stages has `2^(mt - k)` groups of lanes, one per
        // thread when the tile has that many threads, which its smallest
        // sub-pass keeps busy. The larger sub-passes leave the others idle:
        // whole warps when the tile spans warps, or when its threads are
        // tile-minor (strided); threads of every warp otherwise. A busy
        // contiguous tile of fewer than 32 threads has as many as its largest
        // sub-pass keeps busy, and its threads take two groups or more in the
        // smaller ones.
        let mut log_tpt = mt - radix(nsubs - 1);
        if busy && !strided && log_tpt < 5 {
            log_tpt = mt - radix(0);
        }
        let least = if strided {
            geometry.log_strided_tiles
        } else {
            geometry.log_tiles
        };
        let lanes = geometry.log_shared_lanes;
        let mut log_w = geometry.log_threads.saturating_sub(log_tpt).max(least);
        while log_w > 0 && (mt + log_w > lanes || log_tpt + log_w > 10) {
            log_w -= 1;
        }
        assert!(mt + log_w <= lanes && log_tpt + log_w <= 10);
        let (mut sub_k, mut sub_a) = ([0; MAX_SUBS], [0; MAX_SUBS]);
        for step in 0..nsubs {
            // Sub-passes in stage order are 0, 1, ..; the inverse runs them backwards.
            let i = if inverse { nsubs - 1 - step } else { step };
            sub_k[step as usize] = radix(i);
            sub_a[step as usize] = (0..i).map(radix).sum();
        }
        // Shared memory serves the access of a warp in as many passes as it
        // asks distinct words of one of its 32 banks. The swizzle spreads the
        // lanes that one access reaches over the banks, and keeps whole the
        // runs of adjacent lanes a thread reads or writes in one vector
        // access. A warp of a strided launch holds 2^log_w tiles, starting on
        // the same bank, and 32 / 2^log_w threads of each, which reach that
        // many adjacent lanes: the tile moves chunks of that many lanes. A
        // warp of a contiguous launch holds 32 / 2^log_tpt tiles (one from 32
        // threads per tile on), whose threads reach runs of adjacent lanes in
        // distinct rows: the tile and the row move chunks of 4 lanes. So does
        // the block of `2^(k1 + k2)` lanes of the middle sub-pass of three,
        // whose threads reach several blocks: with `k1 = 4`, their rows differ
        // only above the three bits of `h`.
        //
        // Measured on CUDA (CubeCL 0.11.3) with the forward transform of 32
        // limbs at degree `2^16`: 39.0 µs, against 46.7 µs with the lanes in
        // order, which took 12 and 3 times the passes its two launches need.
        // Padding the rows and the tiles instead spares the XOR of an access, 1
        // to 2% faster there and 4 to 5% on the inverse, but from degree `2^9`
        // a single launch then takes more than `2^12` words, the 16 KiB WebGPU
        // guarantees.
        let (grain, tiles, tiles_up) = if strided {
            let lw = log_w.min(5);
            (5 - lw, (1 << lw) - 1, 0)
        } else if log_tpt < 5 {
            (2, (1 << (5 - log_tpt)) - 1, log_tpt.saturating_sub(2))
        } else {
            (2, 0, 0)
        };
        let (blocks, blocks_up) = if !strided && nsubs == 3 && radix(1) == 4 {
            (radix(1) + radix(2), radix(2) - 2)
        } else {
            (0, 0)
        };
        Self {
            log_n,
            mt,
            first,
            log_w,
            by_limb: false,
            log_tpt,
            nsubs,
            sub_k,
            sub_a,
            grain,
            rows: !strided,
            blocks,
            blocks_up,
            tiles,
            tiles_up,
            // Runs of 16 lanes or more. Measured on CUDA (CubeCL 0.11.3) with
            // the inverse transform of 32 limbs: 35.7 µs against 48.1 µs at
            // degree `2^16` and 3.98 against 4.40 µs at `2^12`; with runs of 8
            // lanes, at `2^14` and `2^15`, 1 to 2% slower.
            gather: inverse && !strided && nsubs > 1 && radix(nsubs - 1) >= 4,
        }
    }

    /// The lane bits that index a chunk in its row.
    fn chunks(&self) -> usize {
        32 - (1 << self.grain)
    }

    /// How the bits `lane` of a lane flip the slot of the lane without them:
    /// their chunk bits, and the terms of `h` they make.
    fn flip(&self, lane: usize) -> usize {
        let mut h = 0;
        if self.rows {
            h ^= lane >> 5;
        }
        if self.blocks != 0 {
            h ^= (lane >> self.blocks) << self.blocks_up;
        }
        (lane ^ (h << self.grain)) & self.chunks()
    }
}

/// `x mod q` in `[0, q)` for the `i64` of words `(lo, hi)`; `nq` is `-q`
/// modulo `2^32` (see [`Consts::nq`]).
///
/// `x + 2^63 = lo + hb 2^32` with `hb = hi ^ 2^31`, so `x = lo + hb r + c63`
/// modulo `q`; that sum is below `2^60` and one Barrett step with
/// `mu = floor(2^61 / q)` leaves it in `[0, 2q)`. The sum's top 32 of 60 bits
/// make the quotient as a high product, and the remainder, below `2q`, is
/// exact in the low words.
#[cube]
fn load_limb(lo: u32, hi: u32, nq: u32, r: u32, c63: u32, mu: u32) -> u32 {
    let hb = hi ^ 0x8000_0000u32;
    let t = (lo as u64) + (hb as u64) * (r as u64) + (c63 as u64);
    let quotient = u32::cast_from(t >> 28u64).mul_hi(mu) >> 1u32;
    let d = u32::cast_from(t) + quotient * nq;
    min(d, d + nq)
}

/// [`load_limb`] of an `i64` loaded as one 64-bit word.
#[cube]
fn load_word<S: Int>(word: S, nq: u32, r: u32, c63: u32, mu: u32) -> u32 {
    let v = u64::cast_from(word);
    load_limb(u32::cast_from(v), u32::cast_from(v >> 32u64), nq, r, c63, mu)
}

/// Forward butterfly on lanes in `[0, 4q)`; `wq` is the twiddle's companion,
/// `nq` and `nq2` are `-q` and `-2q` modulo `2^32` (see [`Consts::nq`]).
#[cube]
fn ct(x: u32, y: u32, wq: u32, w: u32, nq: u32, nq2: u32) -> (u32, u32) {
    let t = y * w + y.mul_hi(wq) * nq;
    let x1 = min(x, x + nq2);
    (x1 + t, x1 - t - nq2)
}

/// Inverse butterfly on lanes in `[0, 2q)`; `nq` and `nq2` as in [`ct`].
#[cube]
pub(super) fn gs(u: u32, v: u32, wq: u32, w: u32, nq: u32, nq2: u32) -> (u32, u32) {
    let s = u + v;
    let d = u - v - nq2;
    (min(s, s + nq2), d * w + d.mul_hi(wq) * nq)
}

/// Stage 0 of the inverse: the sum is multiplied by `n^-1` (`sq`, `sw`), the
/// difference by the twiddle that has `n^-1` folded in. Both leave in `[0, 2q)`.
#[cube]
fn gs_scaled(u: u32, v: u32, sq: u32, sw: u32, wq: u32, w: u32, nq: u32, nq2: u32) -> (u32, u32) {
    let s = u + v;
    let d = u - v - nq2;
    (s * sw + s.mul_hi(sq) * nq, d * w + d.mul_hi(wq) * nq)
}

/// `k` forward stages over the `2^k` lanes of `x`. Step `d` pairs lanes
/// `2^(k-1-d)` apart in `2^d` blocks; `tb` is the twiddle entry of the thread's
/// block at step 0, so block `b` of step `d` uses entry `tb * 2^d + b` of the
/// plane starting at `toff`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn ct_net(x: &mut Sequence<u32>, tw: &[u32], toff: usize, tb: usize, q: u32, nq: u32, nq2: u32, #[comptime] k: u32) {
    #[unroll]
    for d in 0..k {
        let half = 1usize << (k - 1 - d);
        let mult = 1usize << d;
        #[unroll]
        for b in 0..mult {
            let wq = tw[toff + tb * mult + b];
            let w = wq.mul_hi(q) + 1u32;
            #[unroll]
            for j in 0..half {
                let i0 = b * 2 * half + j;
                let i1 = i0 + half;
                let r = ct(*x.index(i0), *x.index(i1), wq, w, nq, nq2);
                x.insert(i0, r.0);
                x.insert(i1, r.1);
            }
        }
    }
}

/// The same `k` stages in the opposite order, with inverse butterflies. With
/// `scale` the last one is stage 0 of the transform (`tb` is then 1).
#[cube]
#[allow(clippy::too_many_arguments)]
fn gs_net(
    x: &mut Sequence<u32>,
    tw: &[u32],
    toff: usize,
    tb: usize,
    q: u32,
    nq: u32,
    nq2: u32,
    #[comptime] k: u32,
    #[comptime] scale: bool,
) {
    #[unroll]
    for e in 0..k {
        let d = k - 1 - e;
        let half = 1usize << e;
        let mult = 1usize << d;
        #[unroll]
        for b in 0..mult {
            let wq = tw[toff + tb * mult + b];
            let w = wq.mul_hi(q) + 1u32;
            if scale && d == 0u32 {
                let sq = tw[toff];
                let sw = sq.mul_hi(q) + 1u32;
                #[unroll]
                for j in 0..half {
                    let i0 = b * 2 * half + j;
                    let i1 = i0 + half;
                    let r = gs_scaled(*x.index(i0), *x.index(i1), sq, sw, wq, w, nq, nq2);
                    x.insert(i0, r.0);
                    x.insert(i1, r.1);
                }
            } else {
                #[unroll]
                for j in 0..half {
                    let i0 = b * 2 * half + j;
                    let i1 = i0 + half;
                    let r = gs(*x.index(i0), *x.index(i1), wq, w, nq, nq2);
                    x.insert(i0, r.0);
                    x.insert(i1, r.1);
                }
            }
        }
    }
}

/// The word of shared memory that holds lane `e` of the workgroup's tile `w`:
/// tile after tile, the chunks of each row of 32 lanes swizzled (see [`Tile`]).
#[cube]
fn slot(w: usize, e: usize, #[comptime] g: Tile) -> usize {
    let mut h = 0usize;
    if comptime!(g.rows) {
        h = e >> 5usize;
    }
    if comptime!(g.blocks != 0) {
        h ^= (e >> g.blocks as usize) << g.blocks_up as usize;
    }
    if comptime!(g.tiles != 0) {
        h ^= (w & g.tiles as usize) << g.tiles_up as usize;
    }
    (w << g.mt as usize) + (e ^ ((h & comptime!((1usize << (5 - g.grain)) - 1)) << g.grain as usize))
}

/// [`slot`] of lane `e0 + lane`, `at` the slot of `e0` and `lane` sharing no
/// bit with `e0`: the chunk bits of `lane` and the terms of the swizzle it
/// makes flip `at`, its other bits add to it. A thread computes the slot of
/// its first lane once: each of its accesses then takes at most one XOR, and
/// its runs of adjacent lanes stay vector accesses.
///
/// The XOR is left out where it flips nothing, and [`slot`] masks `h` before
/// the shift. Written with an XOR at every access and the mask after the
/// shift, the same slots made the forward transform of 32 limbs at degree
/// `2^16` take 41.2 µs, against 39.0 µs, on CUDA (CubeCL 0.11.3): its launch on
/// contiguous tiles ran as many instructions but read 107 MB from L2, against
/// 72 MB.
#[cube]
fn slot_from(at: usize, #[comptime] lane: usize, #[comptime] g: Tile) -> usize {
    let flip = comptime!(g.flip(lane));
    let mut s = at + comptime!(lane & !g.chunks());
    if comptime!(flip != 0) {
        s = (at ^ flip) + comptime!(lane & !g.chunks());
    }
    s
}

/// One launch of a transform; see the module documentation. Thread `u` of
/// workgroup `grp` serves tile `grp * 2^log_w + w` of the batch, tiles being
/// numbered polynomial after polynomial, except in the strided launch that
/// loads coefficients and in the launches on contiguous blocks that read
/// residues (see below). A sub-pass of `kj` stages runs `2^(mt - kj)` groups
/// of lanes of a tile, one per thread or several (see [`Tile::new`]); each
/// lane of a tile is read and written by exactly one thread, so the barrier
/// is the only synchronization. Threads past the batch take the barriers and
/// touch no memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments)]
fn tile_pass<S: Int>(
    dst: &mut [u32],
    src: &[S],
    tw: &[u32],
    basis: &[u32],
    polys: u32,
    dst_base: u32,
    dst_stride: u32,
    src_base: u32,
    src_stride: u32,
    src_log_gap: u32,
    limb_magic: u32,
    limb_log: u32,
    #[comptime] c: Consts,
    #[comptime] g: Tile,
    #[comptime] inverse: bool,
    #[comptime] scale: bool,
    #[comptime] mode: u32,
    #[comptime] source: u32,
    // The source is embedded: `src_log_gap` is not zero. A source of the degree of the transform pays nothing for it.
    #[comptime] embeds: bool,
) {
    let mt = g.mt as usize;
    let ln = g.log_n as usize;
    let rest = ln - mt;
    let lw = g.log_w as usize;
    let ltp = g.log_tpt as usize;
    let mut sh = Shared::<[u32]>::new_slice(1usize << (mt + lw));
    let u = UNIT_POS as usize;
    // Threads of adjacent addresses are adjacent: tile-major for contiguous
    // tiles, tile-minor for strided ones.
    // log2 of the distance between two lanes of a tile.
    let lgs = ln - g.first as usize - mt;
    let mut w = u >> ltp;
    let mut r = u - (w << ltp);
    if comptime!(lgs != 0) {
        r = u >> lw;
        w = u - (r << lw);
    }
    let mut tile = (CUBE_POS << lw) + w;
    let mut p = tile >> rest;
    let mut ti = tile - (p << rest);
    let mut active = p < polys as usize;
    // A launch that loads coefficients: the workgroups of the four planes of
    // a limb take the same columns in turn. Measured on an Apple M5 Pro (Metal
    // through wgpu, CubeCL 0.11.3) with the replayed bootstrap of
    // `n16_d35_k685_p19_s2c_ffr_ci+pow2`: 1.3 ms less; unchanged on an RTX 5090
    // (CUDA).
    if comptime!(source != SOURCE_RESIDUES && rest >= lw) {
        let cube = CUBE_POS;
        let groups = rest - lw;
        let prime = cube & 3usize;
        let group = (cube >> 2usize) & ((1usize << groups) - 1usize);
        let limb = cube >> (groups + 2usize);
        p = (limb << 2usize) + prime;
        tile = (group << lw) + w;
        ti = tile;
        active = p < polys as usize;
    }
    // A launch on contiguous blocks that reads residues: a tile's twiddles
    // depend on its prime and its block alone, so the tiles are numbered limb
    // first, then block, then prime. A workgroup then holds the same block of
    // consecutive limbs, or a few adjacent blocks, and its threads share their
    // twiddles in place of loading `2^log_w` disjoint runs of them. Measured
    // on CUDA (CubeCL 0.11.3) at degree `2^16`, replayed graphs: the inverse
    // transform of 32 limbs 46.7 us against 48.9 us, of 64 limbs 89.1 us
    // against 97.9 us; on 32 limbs its first launch reads 77 MB from the L2
    // against 123 MB, and the last forward launch 38 MB against 76 MB (Nsight
    // Compute).
    if comptime!(g.by_limb) {
        // `tile / limbs` by the multiplier of `limb_div`: with a division
        // instead, ahead of every load, the inverse transform of 8 to 32 limbs
        // at degree `2^12`, a single launch, took 3% to 4% longer; the two are
        // even at degree `2^16`.
        let t = u32::cast_from(tile);
        let high = t.mul_hi(limb_magic);
        let near = min(limb_log, 1u32);
        let row = usize::cast_from((high + ((t - high) >> near)) >> (limb_log - near));
        let prime = row >> rest;
        ti = row - (prime << rest);
        p = ((tile - row * (polys as usize >> 2usize)) << 2usize) + prime;
        active = prime < 4usize;
    }
    let limb = p >> 2usize;
    let pi = u32::cast_from(p) & 3u32;
    let q = sel4(pi, c.q);
    let nq = sel4(pi, c.nq);
    let nq2 = sel4(pi, c.nq2);
    let plane = usize::cast_from(pi) << ln;
    // The block of the tile and its column in the block; from them the
    // first lane of the tile in its plane and the twiddle entry of the tile
    // at its first stage.
    let block = ti >> lgs;
    let column = ti - (block << lgs);
    let first = (block << (ln - g.first as usize)) + column;
    let tile_tb = (1usize << g.first as usize) + block;
    let dbase = dst_base as usize + limb * (dst_stride as usize) + plane + first;
    let sbase = src_base as usize + limb * (src_stride as usize);
    let mut toff = plane;
    if inverse {
        toff += 4usize << ln;
    }
    let mut load_r = q;
    let mut load_c63 = q;
    let mut load_mu = q;
    let mut unit = q;
    let mut unit_q = q;
    if source != SOURCE_RESIDUES {
        load_r = sel4(pi, c.r);
        load_c63 = sel4(pi, c.c63);
        load_mu = sel4(pi, c.mu61);
    }
    if source == SOURCE_LIMBS_INVARIANT {
        unit = sel4(pi, c.i);
        unit_q = sel4(pi, c.i_shoup);
    }
    // An embedded source holds coefficient `j` of its image at `j >> src_lg` when the gap divides `j`, zero elsewhere.
    let src_lg = usize::cast_from(src_log_gap);
    let src_mask = (1usize << src_lg) - 1usize;
    // A forward launch on contiguous tiles ends on adjacent lanes: a thread
    // would store a run of them, and the threads of a warp runs apart. The
    // lanes go through shared memory once more and are stored lane-major,
    // neighbouring threads writing neighbouring words.
    let regroup = comptime!(!inverse && lgs == 0 && g.nsubs > 1);
    // The first sub-pass of an inverse launch on contiguous tiles starts on
    // adjacent lanes, the mirror of the regroup: a thread would load a run of
    // them, and the threads of a warp runs apart. With runs of 16 lanes, the
    // warp misses L1 again on lines it has fetched: on CUDA (CubeCL 0.11.3), at
    // degree `2^16` and 32 limbs, the launch read 207 MB from L2, against 91 MB
    // when its lanes are loaded lane-major into shared memory first, as here.
    if comptime!(g.gather) {
        if active {
            let at = slot(w, r, g);
            #[unroll]
            for l in 0..comptime!(1usize << (mt - ltp)) {
                sh[slot_from(at, comptime!(l << ltp), g)] = u32::cast_from(src[sbase + plane + first + r + (l << ltp)]);
            }
        }
        sync_cube();
    }
    #[unroll]
    for step in 0..g.nsubs {
        let kj = g.sub_k[step as usize];
        let a = g.sub_a[step as usize] as usize;
        // log2 of the smallest distance of this sub-pass, in tile coordinates.
        let ltl = mt - a - kj as usize;
        let lanes = 1usize << kj;
        // log2 of the groups of `2^kj` lanes of the sub-pass: a thread takes
        // `2^(span - ltp)` of them, or one when the tile has more threads. The
        // test of a sub-pass with as many groups as threads is always true;
        // without it, ptxas laid out the launches on contiguous blocks of
        // degree `2^16` differently, and the inverse of 32 limbs took 1.6%
        // longer (measured as [`BUSY_TILES`]).
        let span = mt - kj as usize;
        if step > 0u32 {
            sync_cube();
        }
        let mut busy = active;
        if comptime!(span <= ltp) {
            busy = active && r < (1usize << span);
        }
        if busy {
            #[unroll]
            for grp in 0..comptime!(1usize << span.saturating_sub(ltp)) {
                let rr = r + (grp << ltp);
                let i0 = rr >> ltl;
                let e0 = (i0 << (ltl + kj as usize)) + (rr - (i0 << ltl));
                let tb = tile_tb * (1usize << a) + i0;
                let at = slot(w, e0, g);
                let mut x = Sequence::<u32>::new();
                #[unroll]
                for l in 0..lanes {
                    let e = e0 + (l << ltl);
                    if step > 0u32 || g.gather {
                        x.push(sh[slot_from(at, comptime!(l << ltl), g)]);
                    } else if source == SOURCE_RESIDUES {
                        x.push(u32::cast_from(src[sbase + plane + first + (e << lgs)]));
                    } else {
                        let j = first + (e << lgs);
                        let mut js = j;
                        if embeds {
                            js = j >> src_lg;
                        }
                        let mut direct = load_word::<S>(src[sbase + js], nq, load_r, load_c63, load_mu);
                        if embeds {
                            direct = select((j & src_mask) == 0usize, direct, 0u32);
                        }
                        if source == SOURCE_LIMBS_INVARIANT {
                            let n = 1usize << ln;
                            let mut other = (n - j) & (n - 1);
                            if embeds {
                                // `other` is a multiple of the gap exactly when `j` is.
                                other >>= src_lg;
                            }
                            let mut reflected = load_word::<S>(src[sbase + other], nq, load_r, load_c63, load_mu);
                            if embeds {
                                reflected = select((j & src_mask) == 0usize, reflected, 0u32);
                            }
                            // `i * reflected` is in `[0, 2q)`, the difference in `(0, 3q)`.
                            let turned = reflected * unit + reflected.mul_hi(unit_q) * nq;
                            let mixed = mul_lazy(direct - nq2 - turned, basis[plane + j], q, nq);
                            x.push(select(j == 0usize, direct, mixed));
                        } else {
                            x.push(direct);
                        }
                    }
                }
                if inverse {
                    gs_net(&mut x, tw, toff, tb, q, nq, nq2, kj, scale && step == g.nsubs - 1u32);
                } else {
                    ct_net(&mut x, tw, toff, tb, q, nq, nq2, kj);
                }
                #[unroll]
                for l in 0..lanes {
                    let e = e0 + (l << ltl);
                    let lane = *x.index(l);
                    if step < g.nsubs - 1u32 {
                        sh[slot_from(at, comptime!(l << ltl), g)] = lane;
                    } else if regroup {
                        let mut value = lane;
                        if mode == STORE_FORWARD {
                            let reduced = min(lane, lane + nq2);
                            value = min(reduced, reduced + nq);
                        }
                        sh[slot_from(at, comptime!(l << ltl), g)] = value;
                    } else if mode == STORE_FORWARD {
                        let reduced = min(lane, lane + nq2);
                        dst[dbase + (e << lgs)] = min(reduced, reduced + nq);
                    } else if mode == STORE_INVERSE {
                        dst[dbase + (e << lgs)] = min(lane, lane + nq);
                    } else {
                        dst[dbase + (e << lgs)] = lane;
                    }
                }
            }
        }
    }
    if regroup {
        sync_cube();
        if active {
            let at = slot(w, r, g);
            #[unroll]
            for l in 0..comptime!(1usize << (mt - ltp)) {
                dst[dbase + r + (l << ltp)] = sh[slot_from(at, comptime!(l << ltp), g)];
            }
        }
    }
}

/// The multiplier and the shift of an exact division of a 32-bit word by
/// `limbs` (Granlund and Montgomery, 1994): `x / limbs` is
/// `(h + ((x - h) >> min(l, 1))) >> (l - min(l, 1))` with `h = mul_hi(x, m)`.
fn limb_div(limbs: usize) -> (u32, u32) {
    let d = limbs as u64;
    assert!((1..=1 << 31).contains(&d), "limb count outside the 32-bit division");
    let l = d.next_power_of_two().trailing_zeros();
    let m = (((1u64 << 32) * ((1u64 << l) - d)) / d + 1) as u32;
    (m, l)
}

/// Where the planes of a batch are in a buffer.
struct Span<'a> {
    binding: &'a Binding,
    base: u32,
    stride: u32,
}

/// The least tiles of a launch whose contiguous tiles of fewer than 32
/// threads have as many as their largest sub-pass keeps busy (see
/// [`Tile::new`]): the launches of 7 stages of degrees `2^14` and `2^15`, with
/// sub-passes of 4 and 3 stages. They then run 36% to 38% fewer warp
/// instructions, on paths a fourth longer per thread: a large batch spends
/// fewer cycles, a small one, which keeps few warps on each core, waits
/// longer for its slowest. Measured on CUDA (CubeCL 0.11.3), the forward and
/// inverse transforms against threads sized by the smallest sub-pass: at degree
/// `2^15`, 64 limbs (`2^16` tiles) 9.8% and 9.4% faster, 32 limbs 3.4% and
/// 4.4%, 8 limbs (`2^13` tiles) 3.0% and 0.4%; 4 limbs 3.8% and 8.6% slower, 1
/// limb 7.5% and 14%; at `2^14`, 64 limbs 4.5% and 5.0% faster, 16 limbs
/// (`2^13` tiles) 2.1% faster and 0.4% slower, 8 limbs 4.7% and 8.9% slower.
const BUSY_TILES: usize = 1 << 13;

/// A launch of `tile_pass` whose source holds words `S`: `u64` for the
/// coefficients, `u32` for the residues.
#[allow(clippy::too_many_arguments)]
fn launch<RT: GpuRuntime, S: Int>(
    table: &Table<'_, RT>,
    tile: Tile,
    inverse: bool,
    scale: bool,
    mode: u32,
    source: u32,
    limbs: usize,
    dst: Span<'_>,
    src: Span<'_>,
    src_log_gap: u32,
) {
    let polys = 4 * limbs;
    let tiles = polys << (tile.log_n - tile.mt);
    let tile = if tiles >= BUSY_TILES {
        Tile::new(RT::NTT, tile.log_n, tile.first, tile.mt, inverse, true)
    } else {
        tile
    };
    let binding = |buffer: &GpuBuf<RT>| buffer.view().binding().expect("transform tables hold storage");
    let twiddles = binding(table.twiddles);
    // Launches that read no basis factor bind the twiddles in its place: both rings share their compiled kernels.
    let basis = binding(if source == SOURCE_LIMBS_INVARIANT {
        table.basis
    } else {
        table.twiddles
    });
    let label = match (inverse, tile.mt == tile.log_n, tile.first + tile.mt < tile.log_n) {
        (false, true, _) => Label::NttForwardSingle,
        (false, false, true) => Label::NttForwardStrided,
        (false, false, false) => Label::NttForwardContiguous,
        (true, true, _) => Label::NttInverseSingle,
        (true, false, true) => Label::NttInverseStrided,
        (true, false, false) => Label::NttInverseContiguous,
    };
    // The numbering leaves the tiles of a single limb in place, and its index
    // arithmetic, ahead of every load, made the forward and inverse
    // transforms of one limb at degree `2^16` 7.5% and 6.2% slower: one limb
    // goes without it.
    let tile = Tile {
        by_limb: source == SOURCE_RESIDUES && tile.first + tile.mt == tile.log_n && limbs > 1,
        ..tile
    };
    let (limb_magic, limb_log) = limb_div(limbs);
    launch!(
        RT, label, (polys << tile.log_n) * 8, tile_pass::<S>, (tiles, 1 << tile.log_w, 1 << (tile.log_w + tile.log_tpt));
        [
            dst.binding => u32,
            src.binding => S,
            twiddles => u32,
            basis => u32,
        ];
        [
            u32::try_from(polys).expect("batch beyond the 32-bit polynomial range"),
            dst.base,
            dst.stride,
            src.base,
            src.stride,
            src_log_gap,
            limb_magic,
            limb_log,
        ];
        [Consts::get(), tile, inverse, scale, mode, source, src_log_gap != 0]
    );
}

/// The launches of a transform of degree `2^log_n`, in order.
fn passes(geometry: NttGeometry, log_n: u32, inverse: bool) -> Vec<Tile> {
    // As few launches as the runtime's stage count allows, of near-equal
    // stage counts, the longer ones first in stage order.
    let launches = log_n.div_ceil(geometry.max_stages);
    let stages = |i: u32| log_n / launches + (i < log_n % launches) as u32;
    let mut passes: Vec<Tile> = (0..launches)
        .map(|i| Tile::new(geometry, log_n, (0..i).map(stages).sum(), stages(i), inverse, false))
        .collect();
    if inverse {
        passes.reverse();
    }
    passes
}

/// `res[j] = dft(a[j])` for the first `limbs` limbs: the `i64` coefficients of
/// `a` are reduced by the first launch. A degree of `a` below the one of `res`
/// transforms its image under `X -> X^(res.n / a.n)`.
pub(crate) fn forward<RT: GpuRuntime>(tables: RingTables<'_, RT>, res: &DftColumn, a: &Column, limbs: usize) {
    assert!(
        a.n.is_power_of_two() && res.n.is_multiple_of(a.n),
        "transform from a degree not dividing its own"
    );
    assert!(a.words == 1 && limbs <= res.size.min(a.size));
    if limbs == 0 {
        return;
    }
    let log_n = res.n.ilog2();
    let table = tables.of(res.n);
    let passes = passes(RT::NTT, log_n, false);
    let load = if tables.invariant() {
        SOURCE_LIMBS_INVARIANT
    } else {
        SOURCE_LIMBS
    };
    for (index, &tile) in passes.iter().enumerate() {
        let last = index + 1 == passes.len();
        let mode = if last { STORE_FORWARD } else { STORE_LAZY };
        let dst = Span {
            binding: &res.binding,
            base: res.base,
            stride: res.stride,
        };
        if index == 0 {
            let src = Span {
                binding: &a.binding,
                base: a.base,
                stride: a.stride,
            };
            let log_gap = (res.n / a.n).trailing_zeros();
            launch::<RT, u64>(&table, tile, false, false, mode, load, limbs, dst, src, log_gap);
        } else {
            let src = Span {
                binding: &res.binding,
                base: res.base,
                stride: res.stride,
            };
            launch::<RT, u32>(&table, tile, false, false, mode, SOURCE_RESIDUES, limbs, dst, src, 0);
        }
    }
}

/// Stages of the first launch of an inverse transform of degree `2^log_n`
/// when it has two launches: the last `mt` stages of the transform, on
/// contiguous blocks of `2^mt` lanes. `None` when the transform is one launch
/// or has more than two, or when a kernel running those stages on `blocks`
/// blocks at once would hold more lanes in shared memory than
/// `NttGeometry::log_shared_lanes` allows.
pub(crate) fn inverse_head<RT: GpuRuntime>(log_n: u32, blocks: usize) -> Option<u32> {
    let passes = passes(RT::NTT, log_n, true);
    let mt = passes[0].mt;
    (passes.len() == 2 && passes[0].first + mt == log_n && blocks << mt <= 1 << RT::NTT.log_shared_lanes).then_some(mt)
}

/// The launches of [`inverse`] after the first, in place: `dst` holds the
/// lanes the first launch leaves, written by it or by a kernel that ran its
/// stages itself.
pub(crate) fn inverse_tail<RT: GpuRuntime>(tables: RingTables<'_, RT>, dst: &DftColumn, limbs: usize) {
    inverse_from::<RT>(tables, dst, dst, limbs, 1);
}

/// `dst[j] = idft(src[j])` in the negacyclic basis for the first `limbs`
/// limbs. `dst` may be `src` itself; otherwise `src` is left unchanged.
pub(crate) fn inverse<RT: GpuRuntime>(tables: RingTables<'_, RT>, dst: &DftColumn, src: &DftColumn, limbs: usize) {
    inverse_from::<RT>(tables, dst, src, limbs, 0);
}

fn inverse_from<RT: GpuRuntime>(tables: RingTables<'_, RT>, dst: &DftColumn, src: &DftColumn, limbs: usize, skip: usize) {
    assert!(dst.n == src.n, "transform between different degrees");
    assert!(limbs <= dst.size.min(src.size));
    if limbs == 0 {
        return;
    }
    let table = tables.of(dst.n);
    let passes = passes(RT::NTT, dst.n.ilog2(), true);
    for (index, &tile) in passes.iter().enumerate().skip(skip) {
        let last = index + 1 == passes.len();
        let from = if index == 0 { src } else { dst };
        launch::<RT, u32>(
            &table,
            tile,
            true,
            last,
            if last { STORE_INVERSE } else { STORE_LAZY },
            SOURCE_RESIDUES,
            limbs,
            Span {
                binding: &dst.binding,
                base: dst.base,
                stride: dst.stride,
            },
            Span {
                binding: &from.binding,
                base: from.base,
                stride: from.stride,
            },
            0,
        );
    }
}
