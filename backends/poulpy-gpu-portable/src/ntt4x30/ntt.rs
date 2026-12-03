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
    /// log2 of the threads per tile.
    log_tpt: u32,
    nsubs: u32,
    /// Stages of each sub-pass, in processing order.
    sub_k: [u32; MAX_SUBS],
    /// First in-tile stage of each sub-pass, in processing order.
    sub_a: [u32; MAX_SUBS],
}

impl Tile {
    /// `mt` stages as `ceil(mt / 4)` sub-passes of near-equal radix, with as
    /// many tiles per workgroup as reach the runtime's thread count (and its
    /// least tile count, strided or not) within its shared memory and 1024
    /// threads.
    fn new(geometry: NttGeometry, log_n: u32, first: u32, mt: u32, inverse: bool) -> Self {
        assert!((1..=MAX_TILE_STAGES).contains(&mt) && first + mt <= log_n);
        let nsubs = mt.div_ceil(4);
        let radix = |i: u32| mt / nsubs + (i < mt % nsubs) as u32;
        let log_tpt = mt - radix(nsubs - 1);
        let least = if first + mt < log_n {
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
        Self {
            log_n,
            mt,
            first,
            log_w,
            log_tpt,
            nsubs,
            sub_k,
            sub_a,
        }
    }
}

/// `x mod q` in `[0, q)` for the `i64` of words `(lo, hi)`.
///
/// `x + 2^63 = lo + hb 2^32` with `hb = hi ^ 2^31`, so `x = lo + hb r + c63`
/// modulo `q`; that sum is below `2^60` and one Barrett step with
/// `mu = floor(2^61 / q)` leaves it in `[0, 2q)`.
#[cube]
fn load_limb(lo: u32, hi: u32, q: u32, r: u32, c63: u32, mu: u32) -> u32 {
    let hb = hi ^ 0x8000_0000u32;
    let t = (lo as u64) + (hb as u64) * (r as u64) + (c63 as u64);
    let quotient = ((t >> 28u64) * (mu as u64)) >> 33u64;
    let d = u32::cast_from(t - quotient * (q as u64));
    min(d, d - q)
}

/// Forward butterfly on lanes in `[0, 4q)`; `wq` is the twiddle's companion.
#[cube]
fn ct(x: u32, y: u32, wq: u32, w: u32, q: u32) -> (u32, u32) {
    let q2 = q + q;
    let t = y * w - y.mul_hi(wq) * q;
    let x1 = min(x, x - q2);
    (x1 + t, x1 + q2 - t)
}

/// Inverse butterfly on lanes in `[0, 2q)`.
#[cube]
pub(super) fn gs(u: u32, v: u32, wq: u32, w: u32, q: u32) -> (u32, u32) {
    let q2 = q + q;
    let s = u + v;
    let d = u - v + q2;
    (min(s, s - q2), d * w - d.mul_hi(wq) * q)
}

/// Stage 0 of the inverse: the sum is multiplied by `n^-1` (`nq`, `nw`), the
/// difference by the twiddle that has `n^-1` folded in. Both leave in `[0, 2q)`.
#[cube]
fn gs_scaled(u: u32, v: u32, nq: u32, nw: u32, wq: u32, w: u32, q: u32) -> (u32, u32) {
    let s = u + v;
    let d = u - v + q + q;
    (s * nw - s.mul_hi(nq) * q, d * w - d.mul_hi(wq) * q)
}

/// `k` forward stages over the `2^k` lanes of `x`. Step `d` pairs lanes
/// `2^(k-1-d)` apart in `2^d` blocks; `tb` is the twiddle entry of the thread's
/// block at step 0, so block `b` of step `d` uses entry `tb * 2^d + b` of the
/// plane starting at `toff`.
#[cube]
fn ct_net(x: &mut Sequence<u32>, tw: &[u32], toff: usize, tb: usize, q: u32, #[comptime] k: u32) {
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
                let r = ct(*x.index(i0), *x.index(i1), wq, w, q);
                x.insert(i0, r.0);
                x.insert(i1, r.1);
            }
        }
    }
}

/// The same `k` stages in the opposite order, with inverse butterflies. With
/// `scale` the last one is stage 0 of the transform (`tb` is then 1).
#[cube]
fn gs_net(x: &mut Sequence<u32>, tw: &[u32], toff: usize, tb: usize, q: u32, #[comptime] k: u32, #[comptime] scale: bool) {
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
                let nq = tw[toff];
                let nw = nq.mul_hi(q) + 1u32;
                #[unroll]
                for j in 0..half {
                    let i0 = b * 2 * half + j;
                    let i1 = i0 + half;
                    let r = gs_scaled(*x.index(i0), *x.index(i1), nq, nw, wq, w, q);
                    x.insert(i0, r.0);
                    x.insert(i1, r.1);
                }
            } else {
                #[unroll]
                for j in 0..half {
                    let i0 = b * 2 * half + j;
                    let i1 = i0 + half;
                    let r = gs(*x.index(i0), *x.index(i1), wq, w, q);
                    x.insert(i0, r.0);
                    x.insert(i1, r.1);
                }
            }
        }
    }
}

/// One launch of a transform; see the module documentation. Thread `u` of
/// workgroup `grp` serves tile `grp * 2^log_w + w` of the batch, tiles being
/// numbered polynomial after polynomial. A sub-pass of `kj` stages keeps
/// `2^(mt - kj)` threads per tile busy; each lane of a tile is read and
/// written by exactly one of them, so the barrier is the only synchronization.
/// Threads past the batch take the barriers and touch no memory.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, unused_assignments)]
fn tile_pass(
    dst: &mut [u32],
    src: &[u32],
    tw: &[u32],
    basis: &[u32],
    polys: u32,
    dst_base: u32,
    dst_stride: u32,
    src_base: u32,
    src_stride: u32,
    src_log_gap: u32,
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
    let limb = p >> 2usize;
    let pi = u32::cast_from(p) & 3u32;
    let q = sel4(pi, c.q);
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
    let shared = w << mt;
    // A forward launch on contiguous tiles ends on adjacent lanes: a thread
    // would store a run of them, and the threads of a warp runs apart. The
    // lanes go through shared memory once more and are stored lane-major,
    // neighbouring threads writing neighbouring words.
    let regroup = comptime!(!inverse && lgs == 0 && g.nsubs > 1);
    #[unroll]
    for step in 0..g.nsubs {
        let kj = g.sub_k[step as usize];
        let a = g.sub_a[step as usize] as usize;
        // log2 of the smallest distance of this sub-pass, in tile coordinates.
        let ltl = mt - a - kj as usize;
        let lanes = 1usize << kj;
        if step > 0u32 {
            sync_cube();
        }
        if active && r < (1usize << (mt - kj as usize)) {
            let i0 = r >> ltl;
            let e0 = (i0 << (ltl + kj as usize)) + (r - (i0 << ltl));
            let tb = tile_tb * (1usize << a) + i0;
            let mut x = Sequence::<u32>::new();
            #[unroll]
            for l in 0..lanes {
                let e = e0 + (l << ltl);
                if step > 0u32 {
                    x.push(sh[shared + e]);
                } else if source == SOURCE_RESIDUES {
                    x.push(src[sbase + plane + first + (e << lgs)]);
                } else {
                    let j = first + (e << lgs);
                    let mut js = j;
                    if embeds {
                        js = j >> src_lg;
                    }
                    let mut direct = load_limb(src[sbase + 2 * js], src[sbase + 2 * js + 1], q, load_r, load_c63, load_mu);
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
                        let mut reflected = load_limb(
                            src[sbase + 2 * other],
                            src[sbase + 2 * other + 1],
                            q,
                            load_r,
                            load_c63,
                            load_mu,
                        );
                        if embeds {
                            reflected = select((j & src_mask) == 0usize, reflected, 0u32);
                        }
                        // `i * reflected` is in `[0, 2q)`, the difference in `(0, 3q)`.
                        let turned = reflected * unit - reflected.mul_hi(unit_q) * q;
                        let mixed = mul_lazy(direct + q + q - turned, basis[plane + j], q);
                        x.push(select(j == 0usize, direct, mixed));
                    } else {
                        x.push(direct);
                    }
                }
            }
            if inverse {
                gs_net(&mut x, tw, toff, tb, q, kj, scale && step == g.nsubs - 1u32);
            } else {
                ct_net(&mut x, tw, toff, tb, q, kj);
            }
            #[unroll]
            for l in 0..lanes {
                let e = e0 + (l << ltl);
                let lane = *x.index(l);
                if step < g.nsubs - 1u32 {
                    sh[shared + e] = lane;
                } else if regroup {
                    let mut value = lane;
                    if mode == STORE_FORWARD {
                        let q2 = q + q;
                        let reduced = min(lane, lane - q2);
                        value = min(reduced, reduced - q);
                    }
                    sh[shared + e] = value;
                } else if mode == STORE_FORWARD {
                    let q2 = q + q;
                    let reduced = min(lane, lane - q2);
                    dst[dbase + (e << lgs)] = min(reduced, reduced - q);
                } else if mode == STORE_INVERSE {
                    dst[dbase + (e << lgs)] = min(lane, lane - q);
                } else {
                    dst[dbase + (e << lgs)] = lane;
                }
            }
        }
    }
    if regroup {
        sync_cube();
        if active {
            #[unroll]
            for l in 0..comptime!(1usize << (mt - ltp)) {
                let e = r + (l << ltp);
                dst[dbase + e] = sh[shared + e];
            }
        }
    }
}

/// Where the planes of a batch are in a buffer.
struct Span<'a> {
    binding: &'a Binding,
    base: u32,
    stride: u32,
}

#[allow(clippy::too_many_arguments)]
fn launch<RT: GpuRuntime>(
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
    launch!(
        RT, label, (polys << tile.log_n) * 8, tile_pass, (tiles, 1 << tile.log_w, 1 << (tile.log_w + tile.log_tpt));
        [
            dst.binding => u32,
            src.binding => u32,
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
        .map(|i| Tile::new(geometry, log_n, (0..i).map(stages).sum(), stages(i), inverse))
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
        let dst = Span {
            binding: &res.binding,
            base: res.base,
            stride: res.stride,
        };
        let (src, source, log_gap) = if index == 0 {
            let base = a.base.checked_mul(2).expect("source beyond the 32-bit word range");
            let stride = a.stride.checked_mul(2).expect("source beyond the 32-bit word range");
            (
                Span {
                    binding: &a.binding,
                    base,
                    stride,
                },
                load,
                (res.n / a.n).trailing_zeros(),
            )
        } else {
            (
                Span {
                    binding: &res.binding,
                    base: res.base,
                    stride: res.stride,
                },
                SOURCE_RESIDUES,
                0,
            )
        };
        let mode = if last { STORE_FORWARD } else { STORE_LAZY };
        launch::<RT>(&table, tile, false, false, mode, source, limbs, dst, src, log_gap);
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
        launch::<RT>(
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
