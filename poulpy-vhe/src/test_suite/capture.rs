//! The capturing backend, [`Capturing<BE>`], against the backend it runs on.

use std::{marker::PhantomData, slice};

use poulpy_hal::{
    AlignedBuf,
    layouts::{
        Backend, ConjugateInvariant, DataView, EncodedRole, HostBytesBackend, MatZnx, MatZnxAtBackendMut, MatZnxAtBackendRef,
        MatZnxToBackendMut, MatZnxToBackendRef, Module, Ring, RoundingCarry, RoundingWitness, ScalarZnx, ScratchArena,
        ScratchOwned, Standard, VecZnx, VecZnxBackendMut, VecZnxBackendRef, VecZnxBig, VecZnxBigOwned, VecZnxBigToBackendMut,
        VecZnxBigToBackendRef, VecZnxDftOwned, VecZnxDftToBackendMut, VecZnxDftToBackendRef, ZnxViewMut, rounding_remainder_size,
        scalar_znx_as_vec_znx_backend_mut_from_mut, scalar_znx_as_vec_znx_backend_ref_from_ref, vec_znx_alloc_zeroed,
    },
    oep::{
        HalCnvImpl, HalMatZnxImpl, HalSamplingImpl, HalScalarZnxCIImpl, HalScalarZnxImpl, HalSvpImpl, HalVecZnxBigImpl,
        HalVecZnxCIImpl, HalVecZnxDftImpl, HalVecZnxImpl, HalVecZnxMonomialImpl, HalVmpImpl,
    },
    prng::PRNG,
    sampling::{Distribution, Noise},
    source::PrivateSeed,
    test_suite::{
        TestBackend, TestParams, download_vec_znx, scalar_znx_backend_mut, scalar_znx_backend_ref, upload_scalar_znx,
        upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref,
    },
};

use super::{
    assert_refusal,
    fixtures::{node, operand, term, value},
    poisoned_scratch, refusal,
};
use crate::capture::{
    Capturing, ColumnEvent, ColumnMap, ReplayEvent, ReplayPlan, RoundingShape, Tap, TapWitness, capture, capture_ring,
    replay_run, report,
    retag::{capturing_big_mut, capturing_big_ref, capturing_dft_mut},
    trace_run,
};
use crate::{Circuit, CircuitOperandRole, CircuitOutput, CircuitValueKind, Rounding, Trace};

mod metered;

/// A scratch arena of exactly `bytes`, every byte filled with `0xA5` so that an operation reading scratch it did not
/// write, or needing more than its query reported, shows in the result.
fn poisoned_arena<BE: Backend>(bytes: usize) -> PoisonedArena<BE> {
    PoisonedArena {
        owned: poisoned_scratch::<BE>(bytes),
        bytes,
    }
}

/// The owner of a [`poisoned_arena`].
struct PoisonedArena<BE: Backend> {
    owned: ScratchOwned<BE>,
    bytes: usize,
}

impl<BE: Backend> PoisonedArena<BE> {
    /// The first `bytes` of the buffer: the allocation is padded to the backend's alignment, the arena is not.
    fn arena(&mut self) -> ScratchArena<'_, BE> {
        self.owned.arena().split_at(self.bytes).0
    }
}

/// A zero scalar vector on the host.
fn host_scalar<Rg: Ring>(n: usize, cols: usize) -> ScalarZnx<AlignedBuf, i64, Rg> {
    ScalarZnx::from_bytes(n, cols, vec![0u8; ScalarZnx::<AlignedBuf, i64, Rg>::bytes_of(n, cols)])
}

/// A zero vector of wide words of `B`.
fn big_alloc<B: Backend, Rg: Ring>(n: usize, cols: usize, size: usize) -> VecZnxBigOwned<B, Rg> {
    VecZnxBig::from_data(B::alloc_zeroed_bytes(B::vec_znx_big_bytes_of(n, cols, size)), n, cols, size)
}

/// What a tap was told, each vector as its bytes.
#[derive(Debug, PartialEq)]
enum Report {
    Sampled((usize, usize), usize, usize, Noise),
    Normalized {
        res: Vec<u8>,
        res_col: usize,
    },
    Decomposed {
        res: Vec<u8>,
        res_col: usize,
    },
    /// `asked` is the rounding the tap was asked about before it, and `taken` the bytes of the vectors it gave
    /// for it, as the kernel left them: the sum, or the quotient and the remainder.
    Rounded {
        res: Vec<u8>,
        res_col: usize,
        asked: RoundingShape,
        taken: Vec<Vec<u8>>,
    },
    /// `drawn` is the noise the reported seed draws into a zeroed column of the degree of `res`, on the module the
    /// tap was handed.
    Noised {
        res: Vec<u8>,
        res_col: usize,
        base2k: usize,
        k: usize,
        noise: Noise,
        drawn: Vec<u8>,
    },
}

/// The bytes of a view.
fn bytes<B: Backend>(view: &B::BufRef<'_>) -> Vec<u8> {
    let mut dst: Vec<u8> = vec![0u8; B::len_bytes_ref(view)];
    B::copy_view_to_host(view, &mut dst);
    dst
}

/// What a [`Recorder`] takes of a rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Take {
    Nothing,
    Sum,
    Carry,
}

/// The limbs of the quotient a [`Recorder`] takes, and of the one the suite gives as a caller.
const QUOTIENT_SIZE: usize = 2;
const NOISE_SEED: [u8; 32] = [5; 32];

/// The quotient and the remainder a [`Recorder`] takes of a rounding.
type Taken<B, Rg> = [VecZnx<<B as Backend>::OwnedBuf, <B as Backend>::ZnxWord, Rg>; 2];

/// A tap that keeps what it is told, and takes of a rounding what `take` says: into the second column of vectors
/// of two, the first of which stays zero. With a carry it hands over a poisoned arena of the carry query of the
/// rounding, less `short` bytes. `refused` lists the roundings refused after it was asked about them.
struct Recorder<B: Backend, Rg: Ring> {
    take: Take,
    announced: bool,
    short: usize,
    reports: Vec<Report>,
    asked: Option<RoundingShape>,
    refused: Vec<RoundingShape>,
    sum: Option<VecZnxBigOwned<B, Rg>>,
    carry: Option<Taken<B, Rg>>,
    arena: Option<PoisonedArena<B>>,
    _phantom: PhantomData<fn() -> (B, Rg)>,
}

impl<B: Backend, Rg: Ring> Recorder<B, Rg> {
    fn new(take: Take) -> Self {
        Self {
            take,
            announced: true,
            short: 0,
            reports: Vec::new(),
            asked: None,
            refused: Vec::new(),
            sum: None,
            carry: None,
            arena: None,
            _phantom: PhantomData,
        }
    }

    /// The same tap, handing over an arena one byte below the carry query.
    fn short(mut self) -> Self {
        self.short = 1;
        self
    }

    /// The same tap, taking its witness while [`Tap::witnesses`] says it takes none.
    fn unannounced(mut self) -> Self {
        self.announced = false;
        self
    }
}

impl<B: HalVecZnxImpl<Rg> + HalVecZnxDftImpl<Rg> + Backend<ZnxWord = i64>, Rg: Ring> Tap<B, Rg> for Recorder<B, Rg> {
    fn witnesses(&self) -> bool {
        self.announced && self.take != Take::Nothing
    }

    fn witness(&mut self, module: &Module<B>, rounding: &RoundingShape) -> Option<TapWitness<'_, B, Rg>> {
        assert!(
            self.asked.replace(*rounding).is_none(),
            "a tap was asked twice for one rounding"
        );
        match self.take {
            Take::Nothing => None,
            Take::Sum => {
                let sum = self.sum.insert(dirty_sum::<B, Rg>(rounding.n, rounding.a_size));
                Some(TapWitness::Sum(sum.to_backend_mut(), 1))
            }
            Take::Carry => {
                let column = |size| dirty_last_column::<B, Rg>(rounding.n, 2, size);
                let [quotient, remainder] = self
                    .carry
                    .insert([column(QUOTIENT_SIZE), column(rounding.remainder_size().max(1))]);
                let bytes: usize = rounding.carry_tmp_bytes::<B, Rg>(module, QUOTIENT_SIZE, true) - self.short;
                let arena = self.arena.insert(poisoned_arena::<B>(bytes));
                Some(TapWitness::Carry(
                    RoundingCarry {
                        quotient: (vec_znx_backend_mut::<B, Rg>(quotient), 1),
                        remainder: Some((vec_znx_backend_mut::<B, Rg>(remainder), 1)),
                    },
                    arena.arena(),
                ))
            }
        }
    }

    // Called while a refusal unwinds: record, never panic.
    fn refused(&mut self, _module: &Module<B>, rounding: &RoundingShape) {
        self.refused.extend(self.asked.take().filter(|asked| asked == rounding));
    }

    fn normalized(&mut self, _module: &Module<B>, res: &VecZnxBackendRef<'_, B, Rg>, res_col: usize) {
        self.reports.push(Report::Normalized {
            res: bytes::<B>(res.data()),
            res_col,
        });
    }

    fn decomposed(&mut self, _module: &Module<B>, res: &VecZnxBackendRef<'_, B, Rg>, res_col: usize) {
        self.reports.push(Report::Decomposed {
            res: bytes::<B>(res.data()),
            res_col,
        });
    }

    fn rounded(&mut self, _module: &Module<B>, res: &VecZnxBackendRef<'_, B, Rg>, res_col: usize) {
        let sum = self.sum.take().map(|sum| B::to_host_bytes(sum.data()));
        let carry = self.carry.take().map(|carry| carry.map(|v| B::to_host_bytes(v.data())));
        self.reports.push(Report::Rounded {
            res: bytes::<B>(res.data()),
            res_col,
            asked: self
                .asked
                .take()
                .expect("a tap was told of a rounding it was not asked about"),
            taken: sum.into_iter().chain(carry.into_iter().flatten()).collect(),
        });
    }

    fn sampled(&mut self, _: &Module<B>, shape: (usize, usize), base2k: usize, k: usize, noise: Noise, seed: &PrivateSeed) {
        assert!(seed.as_bytes() == &NOISE_SEED);
        self.reports.push(Report::Sampled(shape, base2k, k, noise));
    }

    fn noised(
        &mut self,
        module: &Module<B>,
        res: &VecZnxBackendRef<'_, B, Rg>,
        res_col: usize,
        base2k: usize,
        k: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        let mut drawn = vec_znx_alloc_zeroed::<B, Rg>(res.n(), 1, res.size());
        B::vec_znx_add_noise(
            module,
            base2k,
            k,
            &mut vec_znx_backend_mut::<B, Rg>(&mut drawn),
            0,
            noise,
            seed,
        );
        self.reports.push(Report::Noised {
            res: bytes::<B>(res.data()),
            res_col,
            base2k,
            k,
            noise,
            drawn: B::to_host_bytes(drawn.data()),
        });
    }
}

#[derive(Default)]
struct Columns(Vec<(u8, ColumnEvent, usize, Vec<u8>)>);

impl<B: Backend, Rg: Ring> Tap<B, Rg> for Columns {
    fn column(&mut self, _: &Module<B>, event: ColumnEvent, a: &VecZnxBackendRef<'_, B, Rg>, col: usize) {
        self.0.push((Rg::WIRE_TAG, event, col, bytes::<B>(a.data())));
    }
}

fn check_ci_embedding<B: Backend<ZnxWord = i64> + HalScalarZnxCIImpl + 'static, Rg: Ring>(module: &Module<B>, n: usize) {
    let marker = module.reinterpret::<Capturing<B>>();
    let mut src = host_scalar(n / 2, 2);
    src.at_mut(1, 0).fill(1);
    let src = upload_scalar_znx::<B, ConjugateInvariant>(&src);
    let a = scalar_znx_backend_ref::<B, _>(&src);
    let v = scalar_znx_as_vec_znx_backend_ref_from_ref::<B, _>(&a);
    let mut dirty = host_scalar(n, 2);
    dirty.at_mut(0, 0).fill(-7);
    dirty.at_mut(1, 0).fill(3);
    let mut want = upload_scalar_znx::<B, Standard>(&dirty);
    B::scalar_znx_ci_embed(module, &mut scalar_znx_backend_mut::<B, _>(&mut want), 0, &a, 1);
    // Into a column out of range: the refusal of `B`, whose message is its own.
    let mut base_out = upload_scalar_znx::<B, Standard>(&dirty);
    let base_refusal = refusal(|| B::scalar_znx_ci_embed(module, &mut scalar_znx_backend_mut::<B, _>(&mut base_out), 2, &a, 1));
    assert!(base_refusal.is_some(), "the base embeds into a column out of range");
    let expected = [
        (
            ConjugateInvariant::WIRE_TAG,
            ColumnEvent::MapInput(ColumnMap::EmbedCI),
            1,
            B::to_host_bytes(src.data()),
        ),
        (
            Standard::WIRE_TAG,
            ColumnEvent::MapOutput(ColumnMap::EmbedCI),
            0,
            B::to_host_bytes(want.data()),
        ),
    ];
    for scalar in [false, true] {
        for paired in [false, true] {
            let mut out = upload_scalar_znx::<B, Standard>(&dirty);
            let mut columns = Columns::default();
            let run = || {
                if scalar && paired {
                    // A rejected map must leave both the output and the event sequence intact.
                    let before = B::to_host_bytes(out.data());
                    let refused = refusal(|| {
                        Capturing::<B>::scalar_znx_ci_embed(marker, &mut scalar_znx_backend_mut::<B, _>(&mut out), 2, &a, 1)
                    });
                    assert_eq!(refused, base_refusal, "a map refused unlike the base");
                    assert_eq!(B::to_host_bytes(out.data()), before);
                }
                let mut dst = scalar_znx_backend_mut::<B, _>(&mut out);
                if scalar {
                    Capturing::<B>::scalar_znx_ci_embed(marker, &mut dst, 0, &a, 1);
                } else {
                    let mut dst = scalar_znx_as_vec_znx_backend_mut_from_mut::<B, _>(&mut dst);
                    Capturing::<B>::vec_znx_ci_embed(marker, &mut dst, 0, &v, 1);
                }
            };
            if paired {
                capture::<B, _>(&mut columns, run);
            } else {
                capture_ring::<B, Rg, _>(&mut columns, run);
            }
            assert_eq!(B::to_host_bytes(out.data()), expected[1].3);
            assert!(columns.0.iter().eq(expected.iter().filter(|e| paired || e.0 == Rg::WIRE_TAG)));
        }
    }
}

fn check_columns<B, P: PRNG, Rg: Ring>(module: &Module<B>, n: usize, base2k: usize)
where
    B: TestBackend<Rg> + HalScalarZnxImpl<Rg> + HalSamplingImpl<P, Rg> + 'static,
{
    let marker = module.reinterpret::<Capturing<B>>();
    let mut columns = Columns::default();
    let mut expected = Vec::new();
    let mut want = dirty_last_column::<B, Rg>(n, 2, 1);
    let mut have = dirty_last_column::<B, Rg>(n, 2, 1);
    let (mut source, mut replay) = (module.source([7; 32]), module.source([7; 32]));
    let k = base2k - 1;
    capture::<B, _>(&mut columns, || {
        Capturing::<B>::vec_znx_fill_uniform_source_all(marker, base2k, k, &mut have, &mut source);
        let mut dst = vec_znx_backend_mut::<B, Rg>(&mut have);
        Capturing::<B>::vec_znx_fill_uniform_source(marker, base2k, k, &mut dst, 1, &mut source);
        Capturing::<B>::declare_encoded(marker, EncodedRole::Plaintext, base2k, &mut dst, 1);
        Capturing::<B>::declare_encoded(marker, EncodedRole::Constant, base2k, &mut dst, 0);
    });
    let event = |kind, col, data: &B::OwnedBuf| (Rg::WIRE_TAG, kind, col, B::to_host_bytes(data));
    for col in [0, 1, 1] {
        {
            let mut dst = vec_znx_backend_mut::<B, Rg>(&mut want);
            B::vec_znx_fill_uniform_source(module, base2k, k, &mut dst, col, &mut replay);
        }
        expected.push(event(ColumnEvent::Uniform { base2k, k }, col, want.data()));
    }
    for (role, col) in [(EncodedRole::Plaintext, 1), (EncodedRole::Constant, 0)] {
        expected.push(event(ColumnEvent::Encoded { role, base2k }, col, want.data()));
    }
    assert_eq!(source.new_public_seed(), replay.new_public_seed());
    assert_eq!(B::to_host_bytes(have.data()), B::to_host_bytes(want.data()));

    let k = base2k;
    let shape = RoundingShape {
        n,
        res_base2k: base2k,
        res_k: k,
        res_size: 1,
        res_offset: -1,
        a_size: 1,
        a_base2k: base2k,
        idft: false,
    };
    let bytes = <B as HalVecZnxImpl<Rg>>::vec_znx_normalize_tmp_bytes(module);
    let shift = <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_lsh_tmp_bytes(marker, 1);
    capture::<B, _>(&mut columns, || {
        let mut dst = vec_znx_backend_mut::<B, Rg>(&mut have);
        Capturing::<B>::vec_znx_normalize_assign(marker, base2k, k, -1, &mut dst, 1, &mut poisoned_arena(bytes).arena());
        Capturing::<B>::vec_znx_lsh_assign(marker, base2k, base2k + 1, &mut dst, 1, &mut poisoned_arena(shift).arena());
    });
    B::vec_znx_normalize_assign(
        module,
        base2k,
        k,
        -1,
        &mut vec_znx_backend_mut::<B, Rg>(&mut want),
        1,
        &mut poisoned_arena(bytes).arena(),
    );
    expected.push(event(ColumnEvent::Normalize(shape), 1, want.data()));
    B::vec_znx_zero(module, &mut vec_znx_backend_mut::<B, Rg>(&mut want), 1);
    let shifted = RoundingShape {
        res_offset: base2k as i64,
        ..shape
    };
    expected.push(event(ColumnEvent::Normalize(shifted), 1, want.data()));
    assert_eq!(B::to_host_bytes(have.data()), B::to_host_bytes(want.data()));
    assert_eq!(columns.0, expected);

    let seed = PrivateSeed::from([9; 32]);
    let mut start = host_scalar(n, 2);
    start.at_mut(1, 0).fill(-7);
    for dist in [Distribution::TernaryProb(0.5), Distribution::TernaryFixed(2)] {
        let mut want = upload_scalar_znx::<B, Rg>(&start);
        <B as HalScalarZnxImpl<Rg>>::scalar_znx_fill_distribution(
            module,
            &mut scalar_znx_backend_mut::<B, _>(&mut want),
            1,
            dist,
            &seed,
        );
        let want = B::to_host_bytes(want.data());
        for fill in [
            <Capturing<B> as HalScalarZnxImpl<Rg>>::scalar_znx_fill_distribution,
            <Capturing<B> as HalSamplingImpl<P, Rg>>::scalar_znx_fill_distribution,
        ] {
            let mut have = upload_scalar_znx::<B, Rg>(&start);
            let mut columns = Columns::default();
            capture::<B, _>(&mut columns, || {
                fill(marker, &mut scalar_znx_backend_mut::<B, _>(&mut have), 1, dist, &seed);
            });
            assert_eq!(B::to_host_bytes(have.data()), want);
            if matches!(dist, Distribution::TernaryProb(_)) {
                assert_eq!(columns.0, [(Rg::WIRE_TAG, ColumnEvent::Ternary, 1, want.clone())]);
            } else {
                assert!(columns.0.is_empty());
            }
        }
    }
}

/// A shift of `module`: `(base2k, k, res, res_col, a, a_col, scratch)`.
type ShiftOp<X, Rg> = fn(
    &Module<X>,
    usize,
    usize,
    &mut VecZnxBackendMut<'_, X, Rg>,
    usize,
    &VecZnxBackendRef<'_, X, Rg>,
    usize,
    &mut ScratchArena<'_, X>,
);

/// An in-place shift of `module`: `(base2k, k, a, a_col, scratch)`.
type InPlaceShift<X, Rg> = fn(&Module<X>, usize, usize, &mut VecZnxBackendMut<'_, X, Rg>, usize, &mut ScratchArena<'_, X>);

/// An in-place shift checked by [`check_shifts`] on `B` and [`Capturing<B>`], the base and capturing queries, and the
/// offset of its normalization.
type InPlaceCase<B, Rg> = (InPlaceShift<B, Rg>, InPlaceShift<Capturing<B>, Rg>, usize, usize, i64);

/// What [`check_shifts`] expects of a call `B` may refuse: either outcome, a refusal with the message of `B`, or a
/// refusal with the message of a shared check of HAL.
#[derive(Clone, Copy)]
enum Refused {
    Either,
    ByBase,
    Pinned(&'static str),
}

/// A shift checked by [`check_shifts`] on `B` and [`Capturing<B>`], the inner shift of an accumulation,
/// the capturing and base queries, and the offset of its normalization.
type ShiftCase<B, Rg> = (
    ShiftOp<B, Rg>,
    ShiftOp<Capturing<B>, Rg>,
    Option<ShiftOp<B, Rg>>,
    (usize, usize),
    i64,
);

/// The out-of-place shifts, the shifts that accumulate and the in-place shifts on [`Capturing<B>`], against those of
/// `B`: the same output, the normalization each runs reported with the column it wrote (the shifted temporary for
/// an accumulation), on exactly the capturing query, and an accumulation that reports accepted or refused as on
/// `B`, with the same message, a refusal before any write or report.
fn check_shifts<B: TestBackend<Rg> + 'static, Rg: Ring>(module: &Module<B>, n: usize, base2k: usize) {
    let marker = module.reinterpret::<Capturing<B>>();
    let (a_size, res_size, k): (usize, usize, usize) = (3, 2, base2k + 3);
    let mut source = module.source([11; 32]);
    let mut a = vec_znx_alloc_zeroed::<B, Rg>(n, 2, a_size);
    B::vec_znx_fill_uniform_source_all(module, base2k, a_size * base2k, &mut a, &mut source);
    let a_ref = vec_znx_backend_ref::<B, Rg>(&a);
    let lsh_bytes = <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_lsh_tmp_bytes(marker, res_size);
    let rsh_bytes = <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_rsh_tmp_bytes(marker, res_size);
    let base_lsh = <B as HalVecZnxImpl<Rg>>::vec_znx_lsh_tmp_bytes(module, res_size);
    let base_rsh = <B as HalVecZnxImpl<Rg>>::vec_znx_rsh_tmp_bytes(module, res_size);
    let normalize = |n: usize, res_size: usize, a_size: usize, res_offset: i64| {
        ColumnEvent::Normalize(RoundingShape {
            n,
            res_size,
            res_base2k: base2k,
            res_k: res_size * base2k,
            res_offset,
            a_size,
            a_base2k: base2k,
            idft: false,
        })
    };
    // A left shift scales by 2^min(k, source bits), a right one by 2^-min(k, destination bits + 64).
    let lsh_offset = k.min(a_size * base2k) as i64;
    let rsh_offset = |size: usize| -(k.min(size * base2k + 64) as i64);
    let lsh: ShiftOp<B, Rg> = <B as HalVecZnxImpl<Rg>>::vec_znx_lsh;
    let rsh: ShiftOp<B, Rg> = <B as HalVecZnxImpl<Rg>>::vec_znx_rsh;
    let cases: [ShiftCase<B, Rg>; 6] = [
        (
            lsh,
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_lsh,
            None,
            (lsh_bytes, base_lsh),
            lsh_offset,
        ),
        (
            rsh,
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_rsh,
            None,
            (rsh_bytes, base_rsh),
            rsh_offset(res_size),
        ),
        (
            <B as HalVecZnxImpl<Rg>>::vec_znx_lsh_add,
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_lsh_add,
            Some(lsh),
            (lsh_bytes, base_lsh),
            lsh_offset,
        ),
        (
            <B as HalVecZnxImpl<Rg>>::vec_znx_lsh_sub,
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_lsh_sub,
            Some(lsh),
            (lsh_bytes, base_lsh),
            lsh_offset,
        ),
        (
            <B as HalVecZnxImpl<Rg>>::vec_znx_rsh_add,
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_rsh_add,
            Some(rsh),
            (rsh_bytes, base_rsh),
            rsh_offset(res_size),
        ),
        (
            <B as HalVecZnxImpl<Rg>>::vec_znx_rsh_sub,
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_rsh_sub,
            Some(rsh),
            (rsh_bytes, base_rsh),
            rsh_offset(res_size),
        ),
    ];
    for (case, (base, capturing, shifted, (bytes, base_bytes), offset)) in cases.into_iter().enumerate() {
        let mut want = dirty_last_column::<B, Rg>(n, 2, res_size);
        base(
            module,
            base2k,
            k,
            &mut vec_znx_backend_mut::<B, Rg>(&mut want),
            1,
            &a_ref,
            0,
            &mut poisoned_arena::<B>(base_bytes).arena(),
        );
        let mut have = dirty_last_column::<B, Rg>(n, 2, res_size);
        let run = |input: &VecZnxBackendRef<'_, B, Rg>,
                   have: &mut VecZnx<B::OwnedBuf, i64, Rg>,
                   col: usize,
                   bytes: usize,
                   columns: &mut Columns| {
            capture_ring::<B, Rg, _>(columns, || {
                capturing(
                    marker,
                    base2k,
                    k,
                    &mut vec_znx_backend_mut::<B, Rg>(have),
                    col,
                    input,
                    0,
                    &mut poisoned_arena::<B>(bytes).arena().into_backend::<Capturing<B>>(),
                )
            });
        };
        let mut columns = Columns::default();
        run(&a_ref, &mut have, 1, bytes, &mut columns);
        assert_eq!(
            (case, owned_bytes::<B>(&have)),
            (case, owned_bytes::<B>(&want)),
            "a shift writes unlike the base"
        );
        let expected = match shifted {
            Some(shift) => {
                let mut tmp = vec_znx_alloc_zeroed::<B, Rg>(n, 1, res_size);
                shift(
                    module,
                    base2k,
                    k,
                    &mut vec_znx_backend_mut::<B, Rg>(&mut tmp),
                    0,
                    &a_ref,
                    0,
                    &mut poisoned_arena::<B>(base_bytes).arena(),
                );
                (
                    Rg::WIRE_TAG,
                    normalize(n, res_size, a_size, offset),
                    0,
                    owned_bytes::<B>(&tmp),
                )
            }
            None => (
                Rg::WIRE_TAG,
                normalize(n, res_size, a_size, offset),
                1,
                owned_bytes::<B>(&want),
            ),
        };
        assert_eq!(
            (case, &columns.0[..]),
            (case, slice::from_ref(&expected)),
            "the report of a shift"
        );
        if shifted.is_some() {
            // Equal-width windows accumulate coefficient by coefficient, even at a non-power-of-two width.
            if n >= 8 {
                let mut host = vec_znx_alloc_zeroed::<HostBytesBackend, Rg>(n, 1, a_size);
                host.at_mut(0, 0)[3..8].fill(4);
                let input = upload_vec_znx::<B, Rg>(&host);
                let window = vec_znx_backend_ref::<B, Rg>(&input).window_coeffs(3, 5);
                let mut want = dirty_last_column::<B, Rg>(n, 2, res_size);
                let mut have = dirty_last_column::<B, Rg>(n, 2, res_size);
                base(
                    module,
                    base2k,
                    1,
                    &mut vec_znx_backend_mut::<B, Rg>(&mut want).window_coeffs(3, 5),
                    1,
                    &window,
                    0,
                    &mut poisoned_arena::<B>(base_bytes).arena(),
                );
                let mut reports = Columns::default();
                capture_ring::<B, Rg, _>(&mut reports, || {
                    capturing(
                        marker,
                        base2k,
                        1,
                        &mut vec_znx_backend_mut::<B, Rg>(&mut have).window_coeffs(3, 5),
                        1,
                        &window,
                        0,
                        &mut poisoned_arena::<B>(bytes).arena().into_backend::<Capturing<B>>(),
                    )
                });
                assert_eq!(
                    (case, owned_bytes::<B>(&have)),
                    (case, owned_bytes::<B>(&want)),
                    "a shift of a window writes unlike the base"
                );
                let [(ring, event, col, data)] = reports.0.as_slice() else {
                    panic!("an accumulation of a window reports once");
                };
                assert_eq!(
                    (case, *ring, *event, *col),
                    (case, Rg::WIRE_TAG, normalize(5, res_size, a_size, offset.signum()), 0)
                );
                let mut tmp = vec![0i64; 5 * res_size];
                tmp[..5].fill(if offset > 0 { 8 } else { 2 });
                assert!(
                    data.starts_with(bytemuck::cast_slice(&tmp)),
                    "an accumulation of a window reports another column"
                );
            }

            // Below the query, into a column out of range or from an operand whose degree does not embed into the
            // destination's, an accumulation is accepted or refused as on `B`, a refusal before any write or report.
            // Only the messages of the shared checks of HAL are pinned: a column out of range is refused with the
            // message of `B`.
            let narrow = vec_znx_backend_ref::<B, Rg>(&a).window_coeffs(0, n / 2);
            let invalid_degree = Refused::Pinned("operand degree does not embed into the result degree");
            for (input, res_n, col, available, expect) in [
                (&a_ref, n, 1, bytes - 1, Refused::Either),
                (&a_ref, n, 1, 0, Refused::Pinned("insufficient scratch arena capacity")),
                (&a_ref, n, 2, bytes, Refused::ByBase),
                (&a_ref, n / 2, 1, bytes, invalid_degree),
                (&narrow, n, 1, bytes, invalid_degree),
            ] {
                let mut want = dirty_last_column::<B, Rg>(res_n, 2, res_size);
                let refused = refusal(|| {
                    base(
                        module,
                        base2k,
                        k,
                        &mut vec_znx_backend_mut::<B, Rg>(&mut want),
                        col,
                        input,
                        0,
                        &mut poisoned_arena::<B>(available).arena(),
                    )
                });
                match expect {
                    Refused::Either => {}
                    Refused::ByBase => assert!(refused.is_some(), "the base accepts a column out of range"),
                    Refused::Pinned(message) => {
                        assert_eq!((case, refused.as_deref()), (case, Some(message)), "the refusal of the base")
                    }
                }
                let mut have = dirty_last_column::<B, Rg>(res_n, 2, res_size);
                let before = owned_bytes::<B>(&have);
                let mut columns = Columns::default();
                assert_eq!(
                    (case, refusal(|| run(input, &mut have, col, available, &mut columns))),
                    (case, refused.clone()),
                    "an accumulation refused unlike the base"
                );
                if refused.is_some() {
                    assert!(columns.0.is_empty(), "a refused accumulation reports");
                    assert_eq!(
                        (case, owned_bytes::<B>(&want)),
                        (case, before.clone()),
                        "the base wrote before refusal"
                    );
                    assert_eq!(
                        (case, owned_bytes::<B>(&have)),
                        (case, before),
                        "an accumulation wrote before refusal"
                    );
                } else {
                    assert_eq!(
                        (case, owned_bytes::<B>(&have)),
                        (case, owned_bytes::<B>(&want)),
                        "an accumulation below its query writes unlike the base"
                    );
                    assert_eq!(
                        (case, &columns.0[..]),
                        (case, slice::from_ref(&expected)),
                        "the report of an accumulation below its query"
                    );
                }
            }
        }
    }

    // The in-place shifts.
    let assigns: [InPlaceCase<B, Rg>; 2] = [
        (
            <B as HalVecZnxImpl<Rg>>::vec_znx_lsh_assign,
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_lsh_assign,
            <B as HalVecZnxImpl<Rg>>::vec_znx_lsh_tmp_bytes(module, a_size),
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_lsh_tmp_bytes(marker, a_size),
            lsh_offset,
        ),
        (
            <B as HalVecZnxImpl<Rg>>::vec_znx_rsh_assign,
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_rsh_assign,
            <B as HalVecZnxImpl<Rg>>::vec_znx_rsh_tmp_bytes(module, a_size),
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_rsh_tmp_bytes(marker, a_size),
            rsh_offset(a_size),
        ),
    ];
    for (case, (base, capturing, base_bytes, bytes, offset)) in assigns.into_iter().enumerate() {
        let mut want = upload_vec_znx::<B, Rg>(&download_vec_znx::<B, Rg>(&a));
        base(
            module,
            base2k,
            k,
            &mut vec_znx_backend_mut::<B, Rg>(&mut want),
            1,
            &mut poisoned_arena::<B>(base_bytes).arena(),
        );
        let mut have = upload_vec_znx::<B, Rg>(&download_vec_znx::<B, Rg>(&a));
        let mut columns = Columns::default();
        capture_ring::<B, Rg, _>(&mut columns, || {
            capturing(
                marker,
                base2k,
                k,
                &mut vec_znx_backend_mut::<B, Rg>(&mut have),
                1,
                &mut poisoned_arena::<B>(bytes).arena().into_backend::<Capturing<B>>(),
            )
        });
        assert_eq!(
            (case, owned_bytes::<B>(&have)),
            (case, owned_bytes::<B>(&want)),
            "an in-place shift writes unlike the base"
        );
        assert_eq!(
            (case, &columns.0[..]),
            (
                case,
                &[(Rg::WIRE_TAG, normalize(n, a_size, a_size, offset), 1, owned_bytes::<B>(&want))][..]
            ),
            "the report of an in-place shift"
        );
    }
}

/// The bytes of an owned vector of `B`.
fn owned_bytes<B: Backend>(v: &VecZnx<B::OwnedBuf, B::ZnxWord, impl Ring>) -> Vec<u8> {
    B::to_host_bytes(v.data())
}

/// A matrix of `B` of `rows` rows and two input and output columns of `size` limbs, every entry filled from `seed`.
fn filled_matrix<B: TestBackend<Rg>, Rg: Ring>(
    module: &Module<B>,
    n: usize,
    rows: usize,
    size: usize,
    base2k: usize,
    seed: u8,
) -> MatZnx<B::OwnedBuf, i64, Rg> {
    let mut source = module.source([seed; 32]);
    let mut m = module.mat_znx_alloc::<Rg>(n, rows, 2, 2, size);
    for row in 0..rows {
        for input in 0..2 {
            let mut entry = MatZnxAtBackendMut::<B, Rg>::at_backend_mut(&mut m, row, input);
            for col in 0..2 {
                <B as HalVecZnxImpl<Rg>>::vec_znx_fill_uniform_source(
                    module,
                    base2k,
                    size * base2k,
                    &mut entry,
                    col,
                    &mut source,
                );
            }
        }
    }
    m
}

/// The normalizations of a matrix on [`Capturing<B>`] against those of `B`: the same output, and each entry the
/// source has reported with the column it wrote, row by row; the rows of the destination past those of the source
/// are zero and report nothing.
fn check_matrix<B: TestBackend<Rg> + HalMatZnxImpl<Rg> + 'static, Rg: Ring>(module: &Module<B>, n: usize, base2k: usize) {
    let marker = module.reinterpret::<Capturing<B>>();
    let (rows, size) = (2, 2);
    let (res_base2k, res_k) = (base2k - 1, size * (base2k - 1));
    let tmp_bytes = <B as HalMatZnxImpl<Rg>>::mat_znx_normalize_tmp_bytes(module);
    let a = filled_matrix::<B, Rg>(module, n, rows, size, base2k, 13);
    let shape = |res_base2k, res_k| {
        ColumnEvent::Normalize(RoundingShape {
            n,
            res_size: size,
            res_base2k,
            res_k,
            res_offset: 0,
            a_size: size,
            a_base2k: base2k,
            idft: false,
        })
    };
    let entries = |m: &MatZnx<B::OwnedBuf, i64, Rg>, rows: usize, event: ColumnEvent| {
        (0..rows)
            .flat_map(|row| (0..2).map(move |input| (row, input)))
            .map(|(row, input)| {
                let entry = MatZnxAtBackendRef::<B, Rg>::at_backend(m, row, input);
                (Rg::WIRE_TAG, event, 1, bytes::<B>(entry.data()))
            })
            .collect::<Vec<_>>()
    };

    let mut want = filled_matrix::<B, Rg>(module, n, rows + 1, size, base2k, 17);
    <B as HalMatZnxImpl<Rg>>::mat_znx_normalize(
        module,
        &mut MatZnxToBackendMut::<B, Rg>::to_backend_mut(&mut want),
        res_base2k,
        res_k,
        0,
        1,
        &MatZnxToBackendRef::<B, Rg>::to_backend_ref(&a),
        base2k,
        0,
        &mut poisoned_arena::<B>(tmp_bytes).arena(),
    );
    let mut have = filled_matrix::<B, Rg>(module, n, rows + 1, size, base2k, 17);
    let mut columns = Columns::default();
    capture_ring::<B, Rg, _>(&mut columns, || {
        <Capturing<B> as HalMatZnxImpl<Rg>>::mat_znx_normalize(
            marker,
            &mut MatZnxToBackendMut::<B, Rg>::to_backend_mut(&mut have),
            res_base2k,
            res_k,
            0,
            1,
            &MatZnxToBackendRef::<B, Rg>::to_backend_ref(&a),
            base2k,
            0,
            &mut poisoned_arena::<B>(tmp_bytes).arena().into_backend::<Capturing<B>>(),
        )
    });
    assert_eq!(
        B::to_host_bytes(have.data()),
        B::to_host_bytes(want.data()),
        "a matrix normalization"
    );
    assert_eq!(columns.0, entries(&want, rows, shape(res_base2k, res_k)));

    let k = size * base2k - 1;
    let mut want = filled_matrix::<B, Rg>(module, n, rows, size, base2k, 19);
    <B as HalMatZnxImpl<Rg>>::mat_znx_normalize_assign(
        module,
        base2k,
        k,
        0,
        &mut MatZnxToBackendMut::<B, Rg>::to_backend_mut(&mut want),
        1,
        &mut poisoned_arena::<B>(tmp_bytes).arena(),
    );
    let mut have = filled_matrix::<B, Rg>(module, n, rows, size, base2k, 19);
    let mut columns = Columns::default();
    capture_ring::<B, Rg, _>(&mut columns, || {
        <Capturing<B> as HalMatZnxImpl<Rg>>::mat_znx_normalize_assign(
            marker,
            base2k,
            k,
            0,
            &mut MatZnxToBackendMut::<B, Rg>::to_backend_mut(&mut have),
            1,
            &mut poisoned_arena::<B>(tmp_bytes).arena().into_backend::<Capturing<B>>(),
        )
    });
    assert_eq!(
        B::to_host_bytes(have.data()),
        B::to_host_bytes(want.data()),
        "an in-place matrix normalization"
    );
    assert_eq!(columns.0, entries(&want, rows, shape(base2k, k)));
}

/// The degree switch and the relative trace on [`Capturing<B>`] against those of `B`: the same output, and both
/// endpoints reported in order, each on its own ring, the input first.
fn check_maps<B: TestBackend<Rg> + HalVecZnxCIImpl + 'static, Rg: Ring>(module: &Module<B>, n: usize, base2k: usize) {
    let marker = module.reinterpret::<Capturing<B>>();
    let size = 2;
    let mut source = module.source([23; 32]);

    let mut a = vec_znx_alloc_zeroed::<B, Rg>(n, 2, size);
    B::vec_znx_fill_uniform_source_all(module, base2k, size * base2k, &mut a, &mut source);
    for (out_n, map) in [(n / 2, ColumnMap::SwitchDegree), (n, ColumnMap::Identity)] {
        let mut want = dirty_last_column::<B, Rg>(out_n, 2, size);
        <B as HalVecZnxImpl<Rg>>::vec_znx_switch_ring(
            module,
            &mut vec_znx_backend_mut::<B, Rg>(&mut want),
            1,
            &vec_znx_backend_ref::<B, Rg>(&a),
            0,
        );
        let mut have = dirty_last_column::<B, Rg>(out_n, 2, size);
        let mut columns = Columns::default();
        capture_ring::<B, Rg, _>(&mut columns, || {
            <Capturing<B> as HalVecZnxImpl<Rg>>::vec_znx_switch_ring(
                marker,
                &mut vec_znx_backend_mut::<B, Rg>(&mut have),
                1,
                &vec_znx_backend_ref::<B, Rg>(&a),
                0,
            )
        });
        assert_eq!(owned_bytes::<B>(&have), owned_bytes::<B>(&want), "a degree switch");
        assert_eq!(
            columns.0,
            [
                (Rg::WIRE_TAG, ColumnEvent::MapInput(map), 0, owned_bytes::<B>(&a)),
                (Rg::WIRE_TAG, ColumnEvent::MapOutput(map), 1, owned_bytes::<B>(&want)),
            ]
        );
    }
    let mut a = vec_znx_alloc_zeroed::<B, Standard>(n, 2, size);
    B::vec_znx_fill_uniform_source_all(module, base2k, size * base2k, &mut a, &mut source);
    let mut want = dirty_last_column::<B, ConjugateInvariant>(n / 2, 2, size);
    B::vec_znx_ci_trace(
        module,
        &mut vec_znx_backend_mut::<B, ConjugateInvariant>(&mut want),
        1,
        &vec_znx_backend_ref::<B, Standard>(&a),
        0,
    );
    let expected = [
        (
            Standard::WIRE_TAG,
            ColumnEvent::MapInput(ColumnMap::RelativeTrace),
            0,
            owned_bytes::<B>(&a),
        ),
        (
            ConjugateInvariant::WIRE_TAG,
            ColumnEvent::MapOutput(ColumnMap::RelativeTrace),
            1,
            owned_bytes::<B>(&want),
        ),
    ];
    for paired in [false, true] {
        let mut have = dirty_last_column::<B, ConjugateInvariant>(n / 2, 2, size);
        let mut columns = Columns::default();
        let run = || {
            Capturing::<B>::vec_znx_ci_trace(
                marker,
                &mut vec_znx_backend_mut::<B, ConjugateInvariant>(&mut have),
                1,
                &vec_znx_backend_ref::<B, Standard>(&a),
                0,
            )
        };
        if paired {
            capture::<B, _>(&mut columns, run);
        } else {
            capture_ring::<B, Rg, _>(&mut columns, run);
        }
        assert_eq!(owned_bytes::<B>(&have), owned_bytes::<B>(&want), "a relative trace");
        assert!(columns.0.iter().eq(expected.iter().filter(|e| paired || e.0 == Rg::WIRE_TAG)));
    }
}

fn dirty_last_column<B: Backend<ZnxWord = i64>, Rg: Ring>(n: usize, cols: usize, size: usize) -> VecZnx<B::OwnedBuf, i64, Rg> {
    let mut host = vec_znx_alloc_zeroed::<HostBytesBackend, Rg>(n, cols, size);
    for limb in 0..size {
        host.at_mut(cols - 1, limb).fill(-7);
    }
    upload_vec_znx::<B, Rg>(&host)
}

fn dirty_sum<B: HalVecZnxBigImpl<Rg> + Backend<ZnxWord = i64>, Rg: Ring>(n: usize, size: usize) -> VecZnxBigOwned<B, Rg> {
    let small = dirty_last_column::<B, Rg>(n, 2, size);
    let mut wide = big_alloc::<B, Rg>(n, 2, size);
    B::vec_znx_big_from_small(&mut wide.to_backend_mut(), 1, &vec_znx_backend_ref::<B, Rg>(&small), 1);
    wide
}

// One coefficient of the product 71 * 73, with the shift already applied to the logical limbs, rounded wide or
// from the transform domain. Untracked rounds before a product must not announce that product's witness. A rounding
// refused into a column out of range writes nothing, and its retry is captured as a first call. A rounding `B`
// refuses, whose shape departs from the circuit too, is refused as `B` refuses it in every retention mode, before the
// trace sees it.
fn check_logical_products<B: TestBackend<Rg> + HalVecZnxDftImpl<Rg> + 'static, Rg: Ring>(module: &Module<B>, n: usize) {
    let input = value(n, 8, 1, CircuitValueKind::Public);
    for (shift, size, word, expected) in [(-9, 4, 5183 << 7, [0, 10, 32]), (9, 1, 5183 << 1, [126, 0, 0])] {
        let c = Circuit::<Rg>::new(
            vec![input, input, value(n, 8, 3, CircuitValueKind::Internal)],
            vec![operand(CircuitOperandRole::Input, 0, 2)],
            vec![node(vec![term(1, shift, &[(0, 1), (1, 1)])], 19, CircuitOutput::Value(2))],
        );
        let mut words = vec_znx_alloc_zeroed::<HostBytesBackend, Rg>(n, 1, size);
        words.at_mut(0, size - 1)[0] = word;
        let small = upload_vec_znx::<B, Rg>(&words);
        let mut sum = big_alloc::<B, Rg>(n, 1, size);
        B::vec_znx_big_from_small(&mut sum.to_backend_mut(), 0, &vec_znx_backend_ref::<B, Rg>(&small), 0);
        let mut want = vec_znx_alloc_zeroed::<HostBytesBackend, Rg>(n, 1, 3);
        for (i, digit) in expected.into_iter().enumerate() {
            want.at_mut(0, i)[0] = digit;
        }
        let want = upload_vec_znx::<B, Rg>(&want);
        for (idft, kept) in [false, true]
            .into_iter()
            .flat_map(|idft| [Rounding::Sum, Rounding::Carry, Rounding::Values].map(|kept| (idft, kept)))
        {
            let mut trace = Trace::alloc(module, &c, kept);
            let budget = if idft {
                <B as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(module, 3, size)
            } else {
                <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_tmp_bytes(module)
            };
            // On the capturing module, or on `B` with none.
            let round = |marker: Option<&Module<Capturing<B>>>,
                         out: &mut VecZnx<B::OwnedBuf, i64, Rg>,
                         res_k: usize,
                         res_col: usize| {
                let mut arena = poisoned_arena::<B>(budget);
                let res = &mut vec_znx_backend_mut::<B, Rg>(out);
                if idft {
                    let mut a_dft = VecZnxDftOwned::<B, Rg>::alloc(n, 1, size);
                    B::vec_znx_dft_apply(
                        module,
                        1,
                        0,
                        &mut a_dft.to_backend_mut(),
                        0,
                        &vec_znx_backend_ref::<B, Rg>(&small),
                        0,
                    );
                    let mut a = a_dft.to_backend_mut();
                    match marker {
                        Some(marker) => {
                            let a = &mut capturing_dft_mut(&mut a);
                            let scratch = &mut arena.arena().into_backend::<Capturing<B>>();
                            Capturing::<B>::vec_znx_idft_normalize(
                                marker, res, 8, res_k, 0, res_col, a, 0, 8, None, None, scratch,
                            );
                        }
                        None => B::vec_znx_idft_normalize(
                            module,
                            res,
                            8,
                            res_k,
                            0,
                            res_col,
                            &mut a,
                            0,
                            8,
                            None,
                            None,
                            &mut arena.arena(),
                        ),
                    }
                } else {
                    let a = sum.to_backend_ref();
                    match marker {
                        Some(marker) => {
                            let a = &capturing_big_ref(&a);
                            let scratch = &mut arena.arena().into_backend::<Capturing<B>>();
                            Capturing::<B>::vec_znx_big_normalize(marker, res, 8, res_k, 0, res_col, a, 8, 0, None, scratch);
                        }
                        None => B::vec_znx_big_normalize(module, res, 8, res_k, 0, res_col, &a, 8, 0, None, &mut arena.arena()),
                    }
                }
            };
            // Past the precision of the output, which the node's does not reach either: refused by `B`.
            let past = refusal(|| round(None, &mut dirty_last_column::<B, Rg>(n, 1, 3), 25, 0));
            assert!(past.is_some(), "the base accepts a precision past the output");
            trace_run(module, &mut trace, &[None, Some(0)], |marker| {
                for tracked in [false, true] {
                    report::<B, Rg, _>(|tap| {
                        assert_eq!(tap.witnesses(), tracked && kept != Rounding::Values);
                    })
                    .unwrap();
                    // Refused as `B` refuses it, before the tap is asked and before any write, so the trace is as
                    // before.
                    let mut out = dirty_last_column::<B, Rg>(n, 1, 3);
                    let before = B::to_host_bytes(out.data());
                    assert_eq!(
                        (idft, kept, tracked, refusal(|| round(Some(marker), &mut out, 25, 0))),
                        (idft, kept, tracked, past.clone())
                    );
                    assert_eq!(B::to_host_bytes(out.data()), before);
                    for res_col in [1, 0] {
                        let mut out = dirty_last_column::<B, Rg>(n, 1, 3);
                        let before = B::to_host_bytes(out.data());
                        let refused = refusal(|| round(Some(marker), &mut out, 19, res_col));
                        assert_eq!(refused.is_some(), res_col == 1, "a rounding into a column out of range");
                        let written = if res_col == 1 { before } else { B::to_host_bytes(want.data()) };
                        assert_eq!(B::to_host_bytes(out.data()), written);
                    }
                }
                report::<B, Rg, _>(|tap| assert!(!tap.witnesses())).unwrap();
            });
            if kept == Rounding::Sum {
                assert_eq!(trace.sum_offset(0), 0);
                assert_eq!(bytes::<B>(trace.sum(0).unwrap().data()), B::to_host_bytes(sum.data()));
            } else {
                assert_eq!(bytes::<B>(trace.output(0).unwrap().data()), B::to_host_bytes(want.data()));
                if kept == Rounding::Carry {
                    let (q, r) = trace.carry(0).unwrap();
                    let mut quotient = vec_znx_alloc_zeroed::<HostBytesBackend, Rg>(n, 1, q.size());
                    if shift > 0 {
                        // 5183 * 2 = 40 * 256 + 126.
                        quotient.at_mut(0, q.size() - 1)[0] = 40;
                    }
                    assert_eq!(
                        bytes::<B>(q.data()),
                        B::to_host_bytes(upload_vec_znx::<B, Rg>(&quotient).data())
                    );
                    assert_eq!(r.is_some(), shift < 0);
                    if let Some(r) = r {
                        // 5183 * 128 = 10 * 256^2 + 32 * 256 - 128.
                        let mut remainder = vec_znx_alloc_zeroed::<HostBytesBackend, Rg>(n, 1, 2);
                        remainder.at_mut(0, 1)[0] = -128;
                        assert_eq!(
                            bytes::<B>(r.data()),
                            B::to_host_bytes(upload_vec_znx::<B, Rg>(&remainder).data())
                        );
                    }
                }
            }
        }
    }
}

/// A product rounded at a signed raw offset past one limb, through the wide normalization and through the fused
/// inverse transform with an addend, replayed into a trace of each retention mode: the output, the raw sum and its
/// offset, and the quotient and remainder are those `B` writes when it is handed the carry of the trace's layout.
fn check_signed_offsets<B: TestBackend<Rg> + HalVecZnxDftImpl<Rg> + 'static, Rg: Ring>(
    module: &Module<B>,
    n: usize,
    base2k: usize,
) {
    let res_size: usize = 2;
    let width = base2k as i64;
    // Whole digits keep the inverse transform exact.
    let digits = base2k.min(12);
    let mut source = module.source([31; 32]);
    for (shift, a_size, k) in [
        (-(width + 3), 2, 2 * base2k - 5),
        (-(width + 3), 3, 2 * base2k - 5),
        (width + 3, 2, 2 * base2k - 5),
        (width + 3, 3, 2 * base2k - 5),
        (-2 * width, 4, 2 * base2k),
    ] {
        let c = Circuit::<Rg>::new(
            vec![
                value(n, base2k, 1, CircuitValueKind::Public),
                value(n, base2k, res_size, CircuitValueKind::Internal),
            ],
            vec![operand(CircuitOperandRole::Input, 0, 1)],
            vec![node(vec![term(1, shift, &[(0, 1), (0, 1)])], k, CircuitOutput::Value(1))],
        );
        let mut small = vec_znx_alloc_zeroed::<B, Rg>(n, 2, a_size);
        B::vec_znx_fill_uniform_source_all(module, digits, a_size * digits, &mut small, &mut source);
        let small_ref = vec_znx_backend_ref::<B, Rg>(&small);
        for idft in [false, true] {
            let shape = RoundingShape {
                n,
                res_size,
                res_base2k: base2k,
                res_k: k,
                res_offset: shift,
                a_size,
                a_base2k: base2k,
                idft,
            };
            let plan = ReplayPlan {
                events: vec![ReplayEvent {
                    kind: ColumnEvent::Round(shape),
                    ring: Rg::WIRE_TAG,
                    n,
                    size: res_size,
                    value: Some(1),
                    product: Some(0),
                }],
                copies: vec![],
            };
            // The sum: column 0 of `small`, plus column 1 when the transform adds it.
            let mut sum = big_alloc::<B, Rg>(n, 1, a_size);
            B::vec_znx_big_from_small(&mut sum.to_backend_mut(), 0, &small_ref, 0);
            if idft {
                B::vec_znx_big_add_small_assign(module, &mut sum.to_backend_mut(), 0, &small_ref, 1);
            }
            let transform = || {
                let mut a_dft = VecZnxDftOwned::<B, Rg>::alloc(n, 1, a_size);
                B::vec_znx_dft_apply(module, 1, 0, &mut a_dft.to_backend_mut(), 0, &small_ref, 0);
                a_dft
            };
            // `B`, handed the carry of the layout the trace keeps.
            let (quotient_size, remainder_size) = Trace::alloc_for_replay(module, &c, Rounding::Carry, &plan)
                .carry_limbs(0)
                .expect("a carry trace keeps the carry of its product");
            let mut want = dirty_last_column::<B, Rg>(n, 1, res_size);
            let mut quotient = dirty_last_column::<B, Rg>(n, 1, quotient_size);
            let mut remainder = dirty_last_column::<B, Rg>(n, 1, remainder_size.max(1));
            let carry = RoundingWitness::Carry(RoundingCarry {
                quotient: (vec_znx_backend_mut::<B, Rg>(&mut quotient), 0),
                remainder: (remainder_size > 0).then(|| (vec_znx_backend_mut::<B, Rg>(&mut remainder), 0)),
            });
            {
                let res = &mut vec_znx_backend_mut::<B, Rg>(&mut want);
                if idft {
                    let bytes = shape.carry_tmp_bytes::<B, Rg>(module, quotient_size, remainder_size > 0);
                    B::vec_znx_idft_normalize(
                        module,
                        res,
                        base2k,
                        k,
                        shift,
                        0,
                        &mut transform().to_backend_mut(),
                        0,
                        base2k,
                        Some((&small_ref, 1)),
                        Some(carry),
                        &mut poisoned_arena::<B>(bytes).arena(),
                    );
                } else {
                    let bytes = shape.carry_tmp_bytes::<B, Rg>(module, quotient_size, remainder_size > 0);
                    B::vec_znx_big_normalize(
                        module,
                        res,
                        base2k,
                        k,
                        shift,
                        0,
                        &sum.to_backend_ref(),
                        base2k,
                        0,
                        Some(carry),
                        &mut poisoned_arena::<B>(bytes).arena(),
                    );
                }
            }
            let want = B::to_host_bytes(want.data());
            let want_carry = (
                B::to_host_bytes(quotient.data()),
                (remainder_size > 0).then(|| B::to_host_bytes(remainder.data())),
            );

            // The same rounding on the plain budget of its caller, replayed into each retention mode.
            let budget = if idft {
                <B as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(module, res_size, a_size)
            } else {
                <B as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_tmp_bytes(module)
            };
            for kept in [Rounding::Sum, Rounding::Carry, Rounding::Values] {
                let mut trace = Trace::alloc_for_replay(module, &c, kept, &plan);
                let mut out = dirty_last_column::<B, Rg>(n, 1, res_size);
                replay_run(module, &mut trace, &plan, |marker| {
                    let mut arena = poisoned_arena::<B>(budget);
                    let scratch = &mut arena.arena().into_backend::<Capturing<B>>();
                    let res = &mut vec_znx_backend_mut::<B, Rg>(&mut out);
                    if idft {
                        let mut a_dft = transform();
                        let mut a = a_dft.to_backend_mut();
                        let a = &mut capturing_dft_mut(&mut a);
                        let addend = Some((&small_ref, 1));
                        Capturing::<B>::vec_znx_idft_normalize(
                            marker, res, base2k, k, shift, 0, a, 0, base2k, addend, None, scratch,
                        );
                    } else {
                        let a = sum.to_backend_ref();
                        let a = &capturing_big_ref(&a);
                        Capturing::<B>::vec_znx_big_normalize(marker, res, base2k, k, shift, 0, a, base2k, 0, None, scratch);
                    }
                });
                let case = (shift, a_size, idft, kept);
                assert_eq!(
                    (case, B::to_host_bytes(out.data())),
                    (case, want.clone()),
                    "a replayed rounding"
                );
                match kept {
                    Rounding::Sum => {
                        let kept_sum = bytes::<B>(trace.sum(0).expect("a sum trace keeps the sum").data());
                        assert_eq!((case, trace.sum_offset(0)), (case, shift), "the offset of a raw sum");
                        assert_eq!((case, kept_sum), (case, B::to_host_bytes(sum.data())), "a raw sum");
                    }
                    Rounding::Carry => {
                        let (q, r) = trace.carry(0).expect("a carry trace keeps the carry");
                        let kept_carry = (bytes::<B>(q.data()), r.map(|r| bytes::<B>(r.data())));
                        assert_eq!((case, kept_carry), (case, want_carry.clone()), "a replayed carry");
                    }
                    Rounding::Values => {}
                }
                if kept != Rounding::Sum {
                    let output = bytes::<B>(trace.output(0).expect("the trace keeps the output").data());
                    assert_eq!((case, output), (case, want.clone()), "a replayed output");
                }
            }
        }
    }
}

/// Verifies capture against `BE` for normalization, shifts, matrix normalization, rounding, decomposition, sampling,
/// encoding, degree switching, CI embedding and relative trace.
///
/// Checks the output bytes, event order, reported columns and seeds, and both endpoints of scalar and vector
/// embedding with and without a ring filter. Also checks the following properties.
///
/// - a rounding refuses a call `BE` refuses with the message of `BE`, before it asks the tap what it takes of it and
///   before any write, and writes the sum it rounds or the carry of its rounding where the tap says, as the kernels
///   of `BE` define them, on the scratch of the kernel of `BE` that writes it;
/// - a rounding hands over one witness: the one of its caller is written as `BE` writes it when the tap takes
///   none, and refused before any write when the tap takes one;
/// - a tap takes a witness only when it announces one, or the rounding is refused before any write;
/// - a tap receives no events from another backend.
pub fn test_capture<BE, P: PRNG, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: TestBackend<Rg>
        + HalScalarZnxImpl<Rg>
        + HalScalarZnxCIImpl
        + HalMatZnxImpl<Rg>
        + HalVecZnxDftImpl<Rg>
        + HalSamplingImpl<P, Rg>
        + 'static,
{
    assert_eq!(P::ID, module.prng(), "P is not the PRNG of the module");
    let (n, base2k): (usize, usize) = (params.n, params.base2k);
    check_columns::<BE, P, Rg>(module, n, base2k);
    check_ci_embedding::<BE, Rg>(module, n);
    check_shifts::<BE, Rg>(module, n, base2k);
    check_matrix::<BE, Rg>(module, n, base2k);
    check_maps::<BE, Rg>(module, n, base2k);
    check_logical_products::<BE, Rg>(module, n);
    check_signed_offsets::<BE, Rg>(module, n, base2k);
    metered::check_plain_budget::<BE, Rg>(module, n, base2k);
    let size: usize = 3;
    let k: usize = size * base2k;
    let marker: &Module<Capturing<BE>> = module.reinterpret::<Capturing<BE>>();
    let mut source = marker.source([3u8; 32]);

    let mut a = vec_znx_alloc_zeroed::<BE, Rg>(n, 2, size);
    BE::vec_znx_fill_uniform_source_all(module, base2k, k, &mut a, &mut source);
    let a_ref = vec_znx_backend_ref::<BE, Rg>(&a);
    let dirty_output = |cols, limbs| dirty_last_column::<BE, Rg>(n, cols, limbs);
    // Keep the transform exact even when the narrow operations exercise full-width digits.
    let width = base2k.min(12);
    let mut exact = vec_znx_alloc_zeroed::<BE, Rg>(n, 2, size);
    BE::vec_znx_fill_uniform_source_all(module, width, size * width, &mut exact, &mut source);
    let exact_ref = vec_znx_backend_ref::<BE, Rg>(&exact);
    let transform = || {
        let mut a_dft = VecZnxDftOwned::<BE, Rg>::alloc(n, 2, size);
        for col in 0..2 {
            BE::vec_znx_dft_apply(module, 1, 0, &mut a_dft.to_backend_mut(), col, &exact_ref, col);
        }
        a_dft
    };

    // A normalization to another radix.
    let (res_base2k, res_k): (usize, usize) = (base2k - 1, size * (base2k - 1));
    let normalize_bytes: usize = <BE as HalVecZnxImpl<Rg>>::vec_znx_normalize_tmp_bytes(module);
    let normalize_on_base = || {
        let mut res = dirty_output(2, size);
        BE::vec_znx_normalize(
            module,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            res_base2k,
            res_k,
            0,
            1,
            &a_ref,
            base2k,
            0,
            &mut poisoned_arena::<BE>(normalize_bytes).arena(),
        );
        BE::to_host_bytes(res.data())
    };
    let normalize_on_marker = || {
        let mut res = dirty_output(2, size);
        Capturing::<BE>::vec_znx_normalize(
            marker,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            res_base2k,
            res_k,
            0,
            1,
            &a_ref,
            base2k,
            0,
            &mut poisoned_arena::<BE>(normalize_bytes).arena().into_backend::<Capturing<BE>>(),
        );
        BE::to_host_bytes(res.data())
    };
    let normalized: Vec<u8> = normalize_on_base();
    let normalized_report = || Report::Normalized {
        res: normalized.clone(),
        res_col: 1,
    };
    assert_eq!(normalize_on_marker(), normalized, "a normalization with no tap");
    let mut recorder = Recorder::<BE, Rg>::new(Take::Sum);
    assert_eq!(capture_ring::<BE, Rg, _>(&mut recorder, normalize_on_marker), normalized);
    assert_eq!(recorder.reports, [normalized_report()]);

    // A tap of another backend is told nothing.
    let mut other = Recorder::<Capturing<BE>, Rg>::new(Take::Sum);
    assert_eq!(
        capture_ring::<Capturing<BE>, Rg, _>(&mut other, normalize_on_marker),
        normalized
    );
    assert!(other.reports.is_empty(), "a tap of another backend was told of a kernel");

    // A decomposition in digits of two limbs.
    let (k_digit, digits_size): (usize, usize) = (2 * base2k - 1, 4);
    let decompose_bytes: usize = <BE as HalVecZnxImpl<Rg>>::vec_znx_gadget_decompose_tmp_bytes(module);
    let mut want = dirty_output(1, digits_size);
    BE::vec_znx_gadget_decompose(
        module,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut want),
        0,
        &a_ref,
        1,
        base2k,
        k_digit,
        &mut poisoned_arena::<BE>(decompose_bytes).arena(),
    );
    let mut have = dirty_output(1, digits_size);
    let mut recorder = Recorder::<BE, Rg>::new(Take::Sum);
    capture_ring::<BE, Rg, _>(&mut recorder, || {
        Capturing::<BE>::vec_znx_gadget_decompose(
            marker,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
            0,
            &a_ref,
            1,
            base2k,
            k_digit,
            &mut poisoned_arena::<BE>(decompose_bytes).arena().into_backend::<Capturing<BE>>(),
        )
    });
    let want: Vec<u8> = BE::to_host_bytes(want.data());
    assert_eq!(BE::to_host_bytes(have.data()), want, "a decomposition");
    assert_eq!(recorder.reports, [Report::Decomposed { res: want, res_col: 0 }]);

    // A noise, added to the second column of a vector that holds `a`.
    let noise = Noise::CenteredBinomial { eta: 8 };
    let seed = PrivateSeed::from(NOISE_SEED);
    let mut drawn = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, size);
    <BE as HalVecZnxImpl<Rg>>::vec_znx_add_noise(
        module,
        base2k,
        k,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut drawn),
        0,
        noise,
        &seed,
    );
    let mut want = upload_vec_znx::<BE, Rg>(&download_vec_znx::<BE, Rg>(&a));
    <BE as HalVecZnxImpl<Rg>>::vec_znx_add_noise(
        module,
        base2k,
        k,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut want),
        1,
        noise,
        &seed,
    );
    let wide = || {
        let mut acc = big_alloc::<BE, Rg>(n, 2, size);
        for col in 0..2 {
            BE::vec_znx_big_from_small(&mut acc.to_backend_mut(), col, &a_ref, col);
        }
        acc
    };
    let mut expected = wide();
    <BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_noise(module, base2k, k, &mut expected.to_backend_mut(), 1, noise, &seed);
    for explicit in [false, true] {
        let narrow_add = if explicit {
            <Capturing<BE> as HalSamplingImpl<P, Rg>>::vec_znx_add_noise
        } else {
            <Capturing<BE> as HalVecZnxImpl<Rg>>::vec_znx_add_noise
        };
        let wide_add = if explicit {
            <Capturing<BE> as HalSamplingImpl<P, Rg>>::vec_znx_big_add_noise
        } else {
            <Capturing<BE> as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_noise
        };
        let mut have = upload_vec_znx::<BE, Rg>(&download_vec_znx::<BE, Rg>(&a));
        let mut acc = wide();
        let mut recorder = Recorder::<BE, Rg>::new(Take::Nothing);
        capture_ring::<BE, Rg, _>(&mut recorder, || {
            narrow_add(
                marker,
                base2k,
                k,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
                1,
                noise,
                &seed,
            );
            wide_add(
                marker,
                base2k,
                k,
                &mut capturing_big_mut(&mut acc.to_backend_mut()),
                1,
                noise,
                &seed,
            );
        });
        assert_eq!(BE::to_host_bytes(have.data()), BE::to_host_bytes(want.data()));
        assert_eq!(BE::to_host_bytes(acc.data()), BE::to_host_bytes(expected.data()));
        assert_eq!(
            recorder.reports,
            [
                Report::Noised {
                    res: BE::to_host_bytes(want.data()),
                    res_col: 1,
                    base2k,
                    k,
                    noise,
                    drawn: BE::to_host_bytes(drawn.data())
                },
                Report::Sampled((n, size), base2k, k, noise),
            ]
        );
    }

    // The sum `idft(a[1]) + a[0]`, its normalization, and the carry of that rounding, each in the second column
    // of a vector of two.
    let idft_bytes: usize = <BE as HalVecZnxDftImpl<Rg>>::vec_znx_idft_apply_tmp_bytes(module);
    let big_normalize_bytes: usize = <BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_tmp_bytes(module);
    let dropped: usize = rounding_remainder_size(res_k, 0, size, base2k);
    let carry_bytes: usize =
        <BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(module, size, QUOTIENT_SIZE, dropped);
    let mut sum = dirty_sum::<BE, Rg>(n, size);
    BE::vec_znx_idft_apply(
        module,
        &mut sum.to_backend_mut(),
        1,
        &transform().to_backend_ref(),
        1,
        &mut poisoned_arena::<BE>(idft_bytes).arena(),
    );
    let mut widened = big_alloc::<BE, Rg>(n, 2, size);
    BE::vec_znx_big_from_small(&mut widened.to_backend_mut(), 1, &exact_ref, 1);
    assert_eq!(
        BE::to_host_bytes(sum.data()),
        BE::to_host_bytes(widened.data()),
        "the transform fixture must be exact"
    );
    BE::vec_znx_big_add_small_assign(module, &mut sum.to_backend_mut(), 1, &a_ref, 0);
    let mut want = dirty_output(1, size);
    BE::vec_znx_big_normalize(
        module,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut want),
        res_base2k,
        res_k,
        0,
        0,
        &sum.to_backend_ref(),
        base2k,
        1,
        None,
        &mut poisoned_arena::<BE>(big_normalize_bytes).arena(),
    );
    let rounded: Vec<u8> = BE::to_host_bytes(want.data());
    let sum_bytes: Vec<u8> = BE::to_host_bytes(sum.data());
    let (mut quotient, mut remainder) = (dirty_output(2, QUOTIENT_SIZE), dirty_output(2, dropped.max(1)));
    BE::vec_znx_big_normalize(
        module,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut dirty_output(1, size)),
        res_base2k,
        res_k,
        0,
        0,
        &sum.to_backend_ref(),
        base2k,
        1,
        Some(RoundingWitness::Carry(RoundingCarry {
            quotient: (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 1),
            remainder: Some((vec_znx_backend_mut::<BE, Rg>(&mut remainder), 1)),
        })),
        &mut poisoned_arena::<BE>(carry_bytes).arena(),
    );
    let carry_bytes_of: [Vec<u8>; 2] = [BE::to_host_bytes(quotient.data()), BE::to_host_bytes(remainder.data())];
    let big_asked = RoundingShape {
        n,
        res_size: size,
        res_base2k,
        res_k,
        res_offset: 0,
        a_size: size,
        a_base2k: base2k,
        idft: false,
    };
    let idft_asked = RoundingShape { idft: true, ..big_asked };
    // What a tap that takes `take` is told of that rounding.
    let rounded_report = |take: Take, asked: RoundingShape| Report::Rounded {
        res: rounded.clone(),
        res_col: 0,
        asked,
        taken: match take {
            Take::Nothing => vec![],
            Take::Sum => vec![sum_bytes.clone()],
            Take::Carry => carry_bytes_of.to_vec(),
        },
    };
    let initial_sum = BE::to_host_bytes(dirty_sum::<BE, Rg>(n, size).data());
    let initial_carry =
        [QUOTIENT_SIZE, dropped.max(1)].map(|len| BE::to_host_bytes(dirty_last_column::<BE, Rg>(n, 2, len).data()));

    // A normalization of a wide vector on the plain budget of its caller: the tap takes its operand, or its carry
    // on an arena of its own of exactly the carry query. One byte short, that arena is refused before any write.
    // One byte below the plain budget, `BE` refuses a sum the tap takes, the rounding refuses a carry the tap takes
    // before any write with the budget message of `BE`, and the call is accepted or refused as on `BE` under a tap that
    // takes nothing. The witness of its caller is written as `BE` writes it when the tap takes none, and refused
    // before any write when the tap takes one. A rounding refused after the tap was asked tells it so.
    for (take, given, short, short_caller) in [
        (Take::Nothing, Take::Nothing, false, false),
        (Take::Sum, Take::Nothing, false, false),
        (Take::Carry, Take::Nothing, false, false),
        (Take::Carry, Take::Nothing, true, false),
        (Take::Nothing, Take::Nothing, false, true),
        (Take::Sum, Take::Nothing, false, true),
        (Take::Carry, Take::Nothing, false, true),
        (Take::Nothing, Take::Sum, false, false),
        (Take::Nothing, Take::Carry, false, false),
        (Take::Carry, Take::Sum, false, false),
    ] {
        if short_caller && big_normalize_bytes == 0 {
            continue;
        }
        // An arena of zero bytes, on a backend whose walk writes the carry, is never short.
        if short && big_asked.carry_tmp_bytes::<BE, Rg>(module, QUOTIENT_SIZE, true) == 0 {
            continue;
        }
        // A carry the caller takes runs on its scratch, one the tap takes on the arena of the tap.
        let scratch_bytes: usize = if given == Take::Carry {
            carry_bytes
        } else {
            big_normalize_bytes - usize::from(short_caller)
        };
        let mut have = dirty_output(1, size);
        let before = BE::to_host_bytes(have.data());
        let mut witness = dirty_sum::<BE, Rg>(n, size);
        let (mut quotient, mut remainder) = (dirty_output(2, QUOTIENT_SIZE), dirty_output(2, dropped.max(1)));
        let mut recorder = Recorder::<BE, Rg>::new(take);
        if short {
            recorder = recorder.short();
        }
        let mut call = || {
            let mut witness_view = witness.to_backend_mut();
            capture_ring::<BE, Rg, _>(&mut recorder, || {
                Capturing::<BE>::vec_znx_big_normalize(
                    marker,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
                    res_base2k,
                    res_k,
                    0,
                    0,
                    &capturing_big_ref(&sum.to_backend_ref()),
                    base2k,
                    1,
                    match given {
                        Take::Nothing => None,
                        Take::Sum => Some(RoundingWitness::Sum(capturing_big_mut(&mut witness_view), 1)),
                        Take::Carry => Some(RoundingWitness::Carry(RoundingCarry {
                            quotient: (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 1),
                            remainder: Some((vec_znx_backend_mut::<BE, Rg>(&mut remainder), 1)),
                        })),
                    },
                    &mut poisoned_arena::<BE>(scratch_bytes).arena().into_backend::<Capturing<BE>>(),
                )
            })
        };
        let refused = short_caller || short || (take != Take::Nothing && given != Take::Nothing);
        if short_caller && take == Take::Nothing {
            let mut want = dirty_output(1, size);
            let base = refusal(|| {
                BE::vec_znx_big_normalize(
                    module,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut want),
                    res_base2k,
                    res_k,
                    0,
                    0,
                    &sum.to_backend_ref(),
                    base2k,
                    1,
                    None,
                    &mut poisoned_arena::<BE>(scratch_bytes).arena(),
                )
            });
            assert_eq!(refusal(call), base, "a short plain normalization refused unlike the base");
            assert_eq!(BE::to_host_bytes(have.data()), BE::to_host_bytes(want.data()));
            let reported: Vec<Report> = base.map_or_else(|| vec![rounded_report(take, big_asked)], |_| Vec::new());
            assert_eq!(recorder.reports, reported);
        } else if refused {
            let message = if short_caller || short {
                "vec_znx_big_normalize: insufficient scratch"
            } else {
                "a rounding hands over one witness: its caller takes one, and so does the tap of the capture"
            };
            assert_refusal(message, call);
            assert_eq!(BE::to_host_bytes(have.data()), before);
            assert!(recorder.reports.is_empty() && recorder.asked.is_none());
            assert_eq!(recorder.refused, [big_asked]);
            if let Some(sum) = &recorder.sum {
                assert_eq!(BE::to_host_bytes(sum.data()), initial_sum);
            }
            if let Some(carry) = &recorder.carry {
                assert_eq!(carry.each_ref().map(|v| BE::to_host_bytes(v.data())), initial_carry);
            }
        } else {
            call();
            assert_eq!(
                (take, given, BE::to_host_bytes(have.data())),
                (take, given, rounded.clone()),
                "a normalization of a wide vector"
            );
            assert_eq!(
                (take, given, &recorder.reports[..]),
                (take, given, &[rounded_report(take, big_asked)][..]),
                "the report of a normalization of a wide vector"
            );
        }
        let written = if refused { Take::Nothing } else { given };
        let expected_sum = if written == Take::Sum { &sum_bytes } else { &initial_sum };
        let expected_carry = if written == Take::Carry {
            &carry_bytes_of
        } else {
            &initial_carry
        };
        assert_eq!(&BE::to_host_bytes(witness.data()), expected_sum);
        assert_eq!(&[quotient.data(), remainder.data()].map(BE::to_host_bytes), expected_carry);
    }

    // A tap that takes a witness it does not announce is refused before the rounding writes.
    for take in [Take::Sum, Take::Carry] {
        let mut have = dirty_output(1, size);
        let before = BE::to_host_bytes(have.data());
        let mut recorder = Recorder::<BE, Rg>::new(take).unannounced();
        assert_refusal("a tap takes the witness of a rounding it does not announce", || {
            capture_ring::<BE, Rg, _>(&mut recorder, || {
                Capturing::<BE>::vec_znx_big_normalize(
                    marker,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
                    res_base2k,
                    res_k,
                    0,
                    0,
                    &capturing_big_ref(&sum.to_backend_ref()),
                    base2k,
                    1,
                    None,
                    &mut poisoned_arena::<BE>(big_normalize_bytes)
                        .arena()
                        .into_backend::<Capturing<BE>>(),
                )
            })
        });
        assert_eq!(
            (take, BE::to_host_bytes(have.data())),
            (take, before),
            "an unannounced witness wrote the output"
        );
        assert!(recorder.reports.is_empty());
        assert_eq!(recorder.refused, [big_asked]);
    }

    // Check both the caller's and the tap's storage on refusal.
    // The fused inverse transform and normalization: what the tap takes of it, or the witness of its caller.
    let fused_bytes: usize = <Capturing<BE> as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(marker, size, size);
    let fused_carry_bytes: usize = <Capturing<BE> as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_carry_tmp_bytes(
        marker,
        size,
        size,
        QUOTIENT_SIZE,
        dropped,
    );
    for (take, given, short, short_caller) in [
        (Take::Nothing, Take::Nothing, false, false),
        (Take::Sum, Take::Nothing, false, false),
        (Take::Carry, Take::Nothing, false, false),
        (Take::Carry, Take::Nothing, true, false),
        (Take::Nothing, Take::Nothing, false, true),
        (Take::Sum, Take::Nothing, false, true),
        (Take::Carry, Take::Nothing, false, true),
        (Take::Nothing, Take::Sum, false, false),
        (Take::Nothing, Take::Carry, false, false),
        (Take::Carry, Take::Sum, false, false),
    ] {
        if short_caller && fused_bytes == 0 {
            continue;
        }
        if short && idft_asked.carry_tmp_bytes::<BE, Rg>(module, QUOTIENT_SIZE, true) == 0 {
            continue;
        }
        let mut a_dft = transform();
        let mut have = dirty_output(1, size);
        let mut witness = dirty_sum::<BE, Rg>(n, size);
        let (mut quotient, mut remainder) = (dirty_output(2, QUOTIENT_SIZE), dirty_output(2, dropped.max(1)));
        let mut recorder = Recorder::<BE, Rg>::new(take);
        if short {
            recorder = recorder.short();
        }
        // A carry the caller takes runs on its scratch, one the tap takes on the arena of the tap.
        let scratch_bytes: usize = if given == Take::Carry {
            fused_carry_bytes
        } else {
            fused_bytes - usize::from(short_caller)
        };
        let before = [a_dft.data(), have.data()].map(BE::to_host_bytes);
        let mut call = || {
            let mut witness_view = witness.to_backend_mut();
            capture_ring::<BE, Rg, _>(&mut recorder, || {
                Capturing::<BE>::vec_znx_idft_normalize(
                    marker,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
                    res_base2k,
                    res_k,
                    0,
                    0,
                    &mut capturing_dft_mut(&mut a_dft.to_backend_mut()),
                    1,
                    base2k,
                    Some((&a_ref, 0)),
                    match given {
                        Take::Nothing => None,
                        Take::Sum => Some(RoundingWitness::Sum(capturing_big_mut(&mut witness_view), 1)),
                        Take::Carry => Some(RoundingWitness::Carry(RoundingCarry {
                            quotient: (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 1),
                            remainder: Some((vec_znx_backend_mut::<BE, Rg>(&mut remainder), 1)),
                        })),
                    },
                    &mut poisoned_arena(scratch_bytes).arena(),
                )
            })
        };
        let refused = short_caller || short || (take != Take::Nothing && given != Take::Nothing);
        if short_caller && take == Take::Nothing {
            let (mut base_dft, mut want) = (transform(), dirty_output(1, size));
            let base = refusal(|| {
                BE::vec_znx_idft_normalize(
                    module,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut want),
                    res_base2k,
                    res_k,
                    0,
                    0,
                    &mut base_dft.to_backend_mut(),
                    1,
                    base2k,
                    Some((&a_ref, 0)),
                    None,
                    &mut poisoned_arena::<BE>(scratch_bytes).arena(),
                )
            });
            assert_eq!(
                refusal(call),
                base,
                "a short plain fused normalization refused unlike the base"
            );
            assert_eq!(BE::to_host_bytes(have.data()), BE::to_host_bytes(want.data()));
            if base.is_some() {
                assert_eq!([a_dft.data(), have.data()].map(BE::to_host_bytes), before);
                assert!(recorder.reports.is_empty());
            } else {
                assert_eq!(recorder.reports, [rounded_report(take, idft_asked)]);
            }
        } else if refused {
            let message = if short_caller || short {
                "vec_znx_idft_normalize: insufficient scratch"
            } else {
                "a rounding hands over one witness: its caller takes one, and so does the tap of the capture"
            };
            assert_refusal(message, call);
            assert_eq!([a_dft.data(), have.data()].map(BE::to_host_bytes), before);
            assert!(recorder.reports.is_empty() && recorder.asked.is_none());
            assert_eq!(recorder.refused, [idft_asked]);
            if let Some(sum) = &recorder.sum {
                assert_eq!(BE::to_host_bytes(sum.data()), initial_sum);
            }
            if let Some(carry) = &recorder.carry {
                assert_eq!(carry.each_ref().map(|v| BE::to_host_bytes(v.data())), initial_carry);
            }
        } else {
            call();
            assert_eq!(BE::to_host_bytes(have.data()), rounded);
            assert_eq!(recorder.reports, [rounded_report(take, idft_asked)]);
        }
        let written = if refused { Take::Nothing } else { given };
        let expected_sum = if written == Take::Sum { &sum_bytes } else { &initial_sum };
        let expected_carry = if written == Take::Carry {
            &carry_bytes_of
        } else {
            &initial_carry
        };
        assert_eq!(&BE::to_host_bytes(witness.data()), expected_sum);
        assert_eq!(&[quotient.data(), remainder.data()].map(BE::to_host_bytes), expected_carry);
    }

    // Invalid in two operands, under a tap that takes the carry: refused as `BE` refuses the call, on its first invalid
    // operand, before the tap is asked. Into a column out of range one byte below the plain budget, then past the
    // precision of the output at a source radix that the carry of the caller narrows.
    for (res_k, res_col, a_base2k, carry, scratch_bytes) in [
        (res_k, 1, base2k, false, fused_bytes.saturating_sub(1)),
        (size * res_base2k + 1, 0, 63, true, fused_carry_bytes),
    ] {
        let fused = |have: &mut VecZnx<BE::OwnedBuf, i64, Rg>, capturing: bool| {
            let mut a_dft = transform();
            let mut arena = poisoned_arena::<BE>(scratch_bytes);
            let (mut quotient, mut remainder) = (dirty_output(2, QUOTIENT_SIZE), dirty_output(2, dropped.max(1)));
            let quotient = (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 1);
            let remainder = Some((vec_znx_backend_mut::<BE, Rg>(&mut remainder), 1));
            if capturing {
                Capturing::<BE>::vec_znx_idft_normalize(
                    marker,
                    &mut vec_znx_backend_mut::<BE, Rg>(have),
                    res_base2k,
                    res_k,
                    0,
                    res_col,
                    &mut capturing_dft_mut(&mut a_dft.to_backend_mut()),
                    1,
                    a_base2k,
                    Some((&a_ref, 0)),
                    carry.then_some(RoundingWitness::Carry(RoundingCarry { quotient, remainder })),
                    &mut arena.arena().into_backend::<Capturing<BE>>(),
                )
            } else {
                BE::vec_znx_idft_normalize(
                    module,
                    &mut vec_znx_backend_mut::<BE, Rg>(have),
                    res_base2k,
                    res_k,
                    0,
                    res_col,
                    &mut a_dft.to_backend_mut(),
                    1,
                    a_base2k,
                    Some((&a_ref, 0)),
                    carry.then_some(RoundingWitness::Carry(RoundingCarry { quotient, remainder })),
                    &mut arena.arena(),
                )
            }
        };
        let mut have = dirty_output(1, size);
        let before = BE::to_host_bytes(have.data());
        let base = refusal(|| fused(&mut dirty_output(1, size), false));
        assert!(base.is_some(), "the base accepts a doubly invalid fused normalization");
        let mut recorder = Recorder::<BE, Rg>::new(Take::Carry);
        assert_eq!(
            refusal(|| capture_ring::<BE, Rg, _>(&mut recorder, || fused(&mut have, true))),
            base,
            "a doubly invalid fused normalization refused unlike the base"
        );
        assert_eq!(BE::to_host_bytes(have.data()), before);
        assert!(recorder.asked.is_none() && recorder.refused.is_empty() && recorder.reports.is_empty());
    }

    // The same for the normalization of a wide vector: into a column out of range one byte below the plain budget,
    // when there is one, then past the precision of the output at a source radix that the carry of the caller narrows,
    // under a tap that takes the carry and under one that takes nothing.
    for (take, res_k, res_col, a_base2k, carry, scratch_bytes) in [
        (Take::Carry, res_k, 1, base2k, false, big_normalize_bytes.saturating_sub(1)),
        (Take::Carry, size * res_base2k + 1, 0, 63, true, carry_bytes),
        (Take::Nothing, res_k, 1, base2k, false, big_normalize_bytes.saturating_sub(1)),
        (Take::Nothing, size * res_base2k + 1, 0, 63, true, carry_bytes),
    ] {
        let wide = |have: &mut VecZnx<BE::OwnedBuf, i64, Rg>, capturing: bool| {
            let mut arena = poisoned_arena::<BE>(scratch_bytes);
            let (mut quotient, mut remainder) = (dirty_output(2, QUOTIENT_SIZE), dirty_output(2, dropped.max(1)));
            let quotient = (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 1);
            let remainder = Some((vec_znx_backend_mut::<BE, Rg>(&mut remainder), 1));
            let a = sum.to_backend_ref();
            if capturing {
                Capturing::<BE>::vec_znx_big_normalize(
                    marker,
                    &mut vec_znx_backend_mut::<BE, Rg>(have),
                    res_base2k,
                    res_k,
                    0,
                    res_col,
                    &capturing_big_ref(&a),
                    a_base2k,
                    1,
                    carry.then_some(RoundingWitness::Carry(RoundingCarry { quotient, remainder })),
                    &mut arena.arena().into_backend::<Capturing<BE>>(),
                )
            } else {
                BE::vec_znx_big_normalize(
                    module,
                    &mut vec_znx_backend_mut::<BE, Rg>(have),
                    res_base2k,
                    res_k,
                    0,
                    res_col,
                    &a,
                    a_base2k,
                    1,
                    carry.then_some(RoundingWitness::Carry(RoundingCarry { quotient, remainder })),
                    &mut arena.arena(),
                )
            }
        };
        let mut have = dirty_output(1, size);
        let before = BE::to_host_bytes(have.data());
        let base = refusal(|| wide(&mut dirty_output(1, size), false));
        assert!(
            base.is_some(),
            "the base accepts a doubly invalid normalization of a wide vector"
        );
        let mut recorder = Recorder::<BE, Rg>::new(take);
        assert_eq!(
            (
                take,
                carry,
                refusal(|| capture_ring::<BE, Rg, _>(&mut recorder, || wide(&mut have, true)))
            ),
            (take, carry, base),
            "a doubly invalid normalization of a wide vector refused unlike the base"
        );
        assert_eq!(BE::to_host_bytes(have.data()), before);
        assert!(recorder.asked.is_none() && recorder.refused.is_empty() && recorder.reports.is_empty());
    }

    // With no tap the fused kernel is the one of the base.
    let mut a_dft = transform();
    let mut have = dirty_output(1, size);
    Capturing::<BE>::vec_znx_idft_normalize(
        marker,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
        res_base2k,
        res_k,
        0,
        0,
        &mut capturing_dft_mut(&mut a_dft.to_backend_mut()),
        1,
        base2k,
        Some((&a_ref, 0)),
        None,
        &mut poisoned_arena::<BE>(fused_bytes).arena().into_backend::<Capturing<BE>>(),
    );
    assert_eq!(BE::to_host_bytes(have.data()), rounded, "a fused normalization with no tap");
}

/// The plain forwarders of [`Capturing<BE>`] against `BE`, with no tap: the parity tests of `poulpy-hal`, with `BE` as
/// the reference and a capturing view of its module as the backend under test, at `params.n`, and its derived tests of
/// the forwarders those reach only through another item, on the capturing module.
pub fn test_capture_forwarding<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: TestBackend<Rg>
        + HalScalarZnxImpl<Rg>
        + HalMatZnxImpl<Rg>
        + HalSvpImpl<Rg>
        + HalVmpImpl<Rg>
        + HalMatZnxImpl
        + HalSvpImpl
        + HalVmpImpl
        + 'static,
{
    use poulpy_hal::test_suite::{mat_znx, svp, vec_znx, vec_znx_big, vec_znx_dft, vmp};
    let marker = module.reinterpret::<Capturing<BE>>();
    macro_rules! parity {
        ($($family:ident::$test:ident),* $(,)?) => {
            $($family::$test::<BE, Capturing<BE>, Rg>(params, module, marker);)*
        };
    }
    parity!(
        vec_znx::test_vec_znx_zero_matches_wrapper,
        vec_znx::test_vec_znx_add_matches_reference,
        vec_znx::test_vec_znx_add_assign,
        vec_znx::test_vec_znx_add_scalar_assign,
        vec_znx::test_vec_znx_sub,
        vec_znx::test_vec_znx_sub_assign,
        vec_znx::test_vec_znx_sub_negate_assign,
        vec_znx::test_vec_znx_negate,
        vec_znx::test_vec_znx_negate_assign,
        vec_znx::test_vec_znx_automorphism,
        vec_znx::test_vec_znx_automorphism_assign,
        vec_znx::test_scalar_znx_automorphism,
        vec_znx::test_vec_znx_copy,
        vec_znx::test_vec_znx_switch_ring,
        vec_znx::test_vec_znx_normalize,
        vec_znx::test_vec_znx_normalize_assign,
        vec_znx::test_vec_znx_lsh,
        vec_znx::test_vec_znx_lsh_assign,
        vec_znx::test_vec_znx_rsh,
        vec_znx::test_vec_znx_rsh_assign,
        vec_znx::test_vec_znx_gadget_decompose,
        mat_znx::test_mat_znx_add_assign,
        mat_znx::test_mat_znx_copy,
        mat_znx::test_mat_znx_normalize,
        vec_znx_big::test_vec_znx_big_add,
        vec_znx_big::test_vec_znx_big_add_assign,
        vec_znx_big::test_vec_znx_big_add_small,
        vec_znx_big::test_vec_znx_big_add_small_assign,
        vec_znx_big::test_vec_znx_big_sub,
        vec_znx_big::test_vec_znx_big_sub_assign,
        vec_znx_big::test_vec_znx_big_sub_negate_assign,
        vec_znx_big::test_vec_znx_big_sub_small_a,
        vec_znx_big::test_vec_znx_big_sub_small_a_assign,
        vec_znx_big::test_vec_znx_big_sub_small_b,
        vec_znx_big::test_vec_znx_big_sub_small_b_assign,
        vec_znx_big::test_vec_znx_big_from_small,
        vec_znx_big::test_vec_znx_big_inner_sum,
        vec_znx_big::test_vec_znx_big_col_weighted_sum,
        vec_znx_big::test_vec_znx_big_scalar_product,
        vec_znx_big::test_vec_znx_big_negate,
        vec_znx_big::test_vec_znx_big_negate_assign,
        vec_znx_big::test_vec_znx_big_automorphism,
        vec_znx_big::test_vec_znx_big_automorphism_assign,
        vec_znx_big::test_vec_znx_big_normalize,
        vec_znx_big::test_vec_znx_big_normalize_carry,
        vec_znx_dft::test_vec_znx_dft_add,
        vec_znx_dft::test_vec_znx_dft_add_assign,
        vec_znx_dft::test_vec_znx_dft_sub,
        vec_znx_dft::test_vec_znx_dft_sub_assign,
        vec_znx_dft::test_vec_znx_dft_sub_negate_assign,
        vec_znx_dft::test_vec_znx_dft_copy,
        vec_znx_dft::test_vec_znx_dft_apply,
        vec_znx_dft::test_vec_znx_idft_apply,
        vec_znx_dft::test_vec_znx_idft_normalize,
        vec_znx_dft::test_vec_znx_dft_zero,
        vec_znx_dft::test_vec_znx_dft_automorphism,
        vec_znx_dft::test_vec_znx_dft_automorphism_add,
        svp::test_svp_apply_dft,
        svp::test_svp_apply_dft_to_dft,
        svp::test_svp_apply_dft_to_dft_assign,
        vmp::test_vmp_apply_dft,
        vmp::test_vmp_apply_dft_to_dft,
        vmp::test_vmp_apply_dft_to_dft_add,
        vmp::test_vmp_extract_selected_rows,
        vmp::test_vmp_zero,
    );
    poulpy_hal::test_suite::derived::test_vec_znx_dft_automorphism_derived::<Capturing<BE>, Rg>(params, marker);
}

/// The forwarders of the monomial and convolution families of [`Capturing<BE>`], on the standard ring, as
/// [`test_capture_forwarding`] checks the others; the convolutions and the joint preparation of both operands run on
/// the capturing module against their own reference.
pub fn test_capture_forwarding_ring_free<BE>(params: &TestParams, module: &Module<BE>)
where
    BE: TestBackend + HalVecZnxMonomialImpl + HalCnvImpl + 'static,
{
    use poulpy_hal::test_suite::{convolution, vec_znx};
    let marker = module.reinterpret::<Capturing<BE>>();
    vec_znx::test_vec_znx_rotate::<BE, Capturing<BE>>(params, module, marker);
    vec_znx::test_vec_znx_rotate_assign::<BE, Capturing<BE>>(params, module, marker);
    vec_znx::test_vec_znx_mul_xp_minus_one::<BE, Capturing<BE>>(params, module, marker);
    vec_znx::test_vec_znx_mul_xp_minus_one_assign::<BE, Capturing<BE>>(params, module, marker);
    let (n, base2k) = (params.n, params.base2k);
    convolution::test_convolution::<_, Capturing<BE>, Standard>(marker, n, base2k);
    convolution::test_convolution_add::<_, Capturing<BE>, Standard>(marker, n, base2k);
    convolution::test_convolution_sum::<_, Capturing<BE>, Standard>(marker, n, base2k);
    convolution::test_convolution_pairwise::<_, Capturing<BE>, Standard>(marker, n, base2k);
    convolution::test_convolution_by_const::<_, Capturing<BE>, Standard>(marker, n, base2k);
    convolution::test_convolution_by_const_add::<_, Capturing<BE>, Standard>(marker, n, base2k);
    poulpy_hal::test_suite::derived::test_cnv_pvec_self_prepare_derived::<Capturing<BE>, Standard>(params, marker);
}

/// The containers of [`Capturing<BE>`] are those of `BE`, byte for byte: transform vectors and prepared operands it
/// writes read back on `BE` through its layout-compatibility markers, and its prepared sizes are those of `BE`.
pub fn test_capture_word_layouts<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: TestBackend<Rg> + HalSvpImpl<Rg> + HalVmpImpl<Rg> + HalVmpImpl + 'static,
{
    use poulpy_hal::test_suite::word_compat::{
        test_word_compat_dft_bytes, test_word_compat_prepare_hint_sizes, test_word_compat_svp_ppol_prepare_bytes,
        test_word_compat_vmp_pmat_prepare_bytes,
    };
    let marker = module.reinterpret::<Capturing<BE>>();
    test_word_compat_dft_bytes::<Capturing<BE>, BE, Rg>(params, marker, module);
    test_word_compat_svp_ppol_prepare_bytes::<Capturing<BE>, BE, Rg>(params, marker, module);
    test_word_compat_vmp_pmat_prepare_bytes::<Capturing<BE>, BE, Rg>(params, marker, module);
    test_word_compat_prepare_hint_sizes::<Capturing<BE>, BE, Rg>(params, marker, module);
}
