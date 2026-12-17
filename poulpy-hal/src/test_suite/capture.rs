//! The capturing backend, [`Capturing<BE>`], against the backend it runs on.

use std::marker::PhantomData;

use super::{
    TestBackend, TestParams, assert_refused, download_vec_znx, poisoned_arena, scalar_znx_backend_mut, scalar_znx_backend_ref,
    upload_scalar_znx, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref,
};
use crate::{
    capture::{Capturing, ColumnEvent, RoundingShape, Tap, capture, capture_ring},
    layouts::{
        Backend, ColumnMap, ConjugateInvariant, DataView, DataViewMut, EncodedRole, Module, Ring, RoundingCarry, RoundingWitness,
        ScalarZnx, Standard, VecZnx, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxBigOwned,
        VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDft, VecZnxDftBackendMut, VecZnxDftOwned, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, ZnxViewMut, rounding_remainder_size, scalar_znx_as_vec_znx_backend_mut_from_mut,
        scalar_znx_as_vec_znx_backend_ref_from_ref,
    },
    oep::{
        HalSamplingImpl, HalScalarZnxCIImpl, HalScalarZnxImpl, HalVecZnxBigImpl, HalVecZnxCIImpl, HalVecZnxDftImpl, HalVecZnxImpl,
    },
    prng::ChaCha8,
    sampling::{Distribution, Noise},
    source::{PrivateSeed, Source},
};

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
/// of two, the first of which stays zero.
struct Recorder<B: Backend, Rg: Ring> {
    take: Take,
    reports: Vec<Report>,
    asked: Option<RoundingShape>,
    sum: Option<VecZnxBigOwned<B, Rg>>,
    carry: Option<Taken<B, Rg>>,
    _phantom: PhantomData<fn() -> (B, Rg)>,
}

impl<B: Backend, Rg: Ring> Recorder<B, Rg> {
    fn new(take: Take) -> Self {
        Self {
            take,
            reports: Vec::new(),
            asked: None,
            sum: None,
            carry: None,
            _phantom: PhantomData,
        }
    }
}

impl<B: HalVecZnxImpl<Rg> + HalVecZnxBigImpl<Rg> + Backend<ZnxWord = i64>, Rg: Ring> Tap<B, Rg> for Recorder<B, Rg> {
    fn witnesses(&self) -> bool {
        self.take != Take::Nothing
    }

    fn witness(&mut self, rounding: &RoundingShape) -> Option<RoundingWitness<'_, B, Rg>> {
        assert!(
            self.asked.replace(*rounding).is_none(),
            "a tap was asked twice for one rounding"
        );
        match self.take {
            Take::Nothing => None,
            Take::Sum => {
                let sum = self.sum.insert(dirty_sum::<B, Rg>(rounding.n, rounding.a_size));
                Some(RoundingWitness::Sum(sum.to_backend_mut(), 1))
            }
            Take::Carry => {
                let column = |size| dirty_last_column::<B, Rg>(rounding.n, 2, size);
                let [quotient, remainder] = self
                    .carry
                    .insert([column(QUOTIENT_SIZE), column(rounding.remainder_size().max(1))]);
                Some(RoundingWitness::Carry(RoundingCarry {
                    quotient: (vec_znx_backend_mut::<B, Rg>(quotient), 1),
                    remainder: Some((vec_znx_backend_mut::<B, Rg>(remainder), 1)),
                }))
            }
        }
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
        let mut drawn = upload_vec_znx::<B, Rg>(&VecZnx::alloc(res.n(), 1, res.size()));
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

/// The wide vector `a` of `BE`, as its capturing backend reads it.
fn big_ref<BE: Backend + 'static, Rg: Ring>(a: &VecZnxBigOwned<BE, Rg>) -> VecZnxBigBackendRef<'_, Capturing<BE>, Rg> {
    VecZnxBig::from_shape(BE::view(a.data()), a.shape())
}

/// The wide vector `a` of `BE`, as its capturing backend writes it.
fn big_mut<BE: Backend + 'static, Rg: Ring>(a: &mut VecZnxBigOwned<BE, Rg>) -> VecZnxBigBackendMut<'_, Capturing<BE>, Rg> {
    let shape = a.shape();
    VecZnxBig::from_shape(BE::view_mut(a.data_mut()), shape)
}

/// The vector `a` of `BE` in the transform domain, as its capturing backend writes it.
fn dft_mut<BE: Backend + 'static, Rg: Ring>(a: &mut VecZnxDftOwned<BE, Rg>) -> VecZnxDftBackendMut<'_, Capturing<BE>, Rg> {
    let shape = a.shape();
    VecZnxDft::from_shape(BE::view_mut(a.data_mut()), shape)
}

#[derive(Default)]
struct Columns(Vec<(u8, ColumnEvent, usize, Vec<u8>)>);

impl<B: Backend, Rg: Ring> Tap<B, Rg> for Columns {
    fn column(&mut self, _: &Module<B>, event: ColumnEvent, a: &VecZnxBackendRef<'_, B, Rg>, col: usize) {
        self.0.push((Rg::WIRE_TAG, event, col, bytes::<B>(a.data())));
    }
}

fn check_embedding<B: Backend<ZnxWord = i64> + HalScalarZnxCIImpl + 'static, Rg: Ring>(module: &Module<B>, n: usize) {
    let marker = module.reinterpret::<Capturing<B>>();
    let mut src = ScalarZnx::alloc(n / 2, 2);
    src.at_mut(1, 0).fill(1);
    let src = upload_scalar_znx::<B, ConjugateInvariant>(&src);
    let a = scalar_znx_backend_ref::<B, _>(&src);
    let v = scalar_znx_as_vec_znx_backend_ref_from_ref::<B, _>(&a);
    let mut dirty = ScalarZnx::alloc(n, 2);
    dirty.at_mut(0, 0).fill(-7);
    dirty.at_mut(1, 0).fill(3);
    let mut want = upload_scalar_znx::<B, Standard>(&dirty);
    B::scalar_znx_ci_embed(module, &mut scalar_znx_backend_mut::<B, _>(&mut want), 0, &a, 1);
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
                    assert_refused("column", || {
                        Capturing::<B>::scalar_znx_ci_embed(marker, &mut scalar_znx_backend_mut::<B, _>(&mut out), 2, &a, 1)
                    });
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

fn check_columns<B, Rg: Ring>(module: &Module<B>, n: usize, base2k: usize)
where
    B: TestBackend<Rg> + HalScalarZnxImpl<Rg> + HalSamplingImpl<ChaCha8, Rg> + 'static,
{
    let marker = module.reinterpret::<Capturing<B>>();
    let mut columns = Columns::default();
    let mut expected = Vec::new();
    let mut want = dirty_last_column::<B, Rg>(n, 2, 1);
    let mut have = dirty_last_column::<B, Rg>(n, 2, 1);
    let (mut source, mut replay) = (Source::new([7; 32]), Source::new([7; 32]));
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
    let mut start = ScalarZnx::alloc(n, 2);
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
            <Capturing<B> as HalSamplingImpl<ChaCha8, Rg>>::scalar_znx_fill_distribution,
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

fn dirty_last_column<B: Backend<ZnxWord = i64>, Rg: Ring>(n: usize, cols: usize, size: usize) -> VecZnx<B::OwnedBuf, i64, Rg> {
    let mut host = VecZnx::alloc(n, cols, size);
    for limb in 0..size {
        host.at_mut(cols - 1, limb).fill(-7);
    }
    upload_vec_znx::<B, Rg>(&host)
}

fn dirty_sum<B: HalVecZnxBigImpl<Rg> + Backend<ZnxWord = i64>, Rg: Ring>(n: usize, size: usize) -> VecZnxBigOwned<B, Rg> {
    let small = dirty_last_column::<B, Rg>(n, 2, size);
    let mut wide = VecZnxBigOwned::<B, Rg>::alloc(n, 2, size);
    B::vec_znx_big_from_small(&mut wide.to_backend_mut(), 1, &vec_znx_backend_ref::<B, Rg>(&small), 1);
    wide
}

/// Verifies capture against `BE` for normalization, shifts, rounding, decomposition, sampling, encoding and CI embedding.
///
/// Checks the output bytes, event order, reported columns and seeds, and both endpoints of scalar and vector
/// embedding with and without a ring filter. Also checks the following properties.
///
/// - a rounding asks the tap first what it takes of it, and writes the sum it rounds or the carry of its rounding
///   where the tap says, as the kernels of `BE` define them, on the scratch of the kernel of `BE` that writes it;
/// - a rounding hands over one witness: the one of its caller is written as `BE` writes it when the tap takes
///   none, and refused before any write when the tap takes one;
/// - a tap receives no events from another backend.
pub fn test_capture<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: TestBackend<Rg>
        + HalScalarZnxImpl<Rg>
        + HalScalarZnxCIImpl
        + HalVecZnxDftImpl<Rg>
        + HalSamplingImpl<ChaCha8, Rg>
        + 'static,
{
    let (n, base2k): (usize, usize) = (params.n, params.base2k);
    check_columns::<BE, Rg>(module, n, base2k);
    check_embedding::<BE, Rg>(module, n);
    let size: usize = 3;
    let k: usize = size * base2k;
    let marker: &Module<Capturing<BE>> = module.reinterpret::<Capturing<BE>>();
    let mut source = Source::new([3u8; 32]);

    let mut a = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(n, 2, size));
    BE::vec_znx_fill_uniform_source_all(module, base2k, k, &mut a, &mut source);
    let a_ref = vec_znx_backend_ref::<BE, Rg>(&a);
    let zeroed = |cols: usize, size: usize| upload_vec_znx::<BE, Rg>(&VecZnx::alloc(n, cols, size));
    let transform = || {
        let mut a_dft = VecZnxDftOwned::<BE, Rg>::alloc(n, 2, size);
        for col in 0..2 {
            BE::vec_znx_dft_apply(module, 1, 0, &mut a_dft.to_backend_mut(), col, &a_ref, col);
        }
        a_dft
    };

    // A normalization to another radix.
    let (res_base2k, res_k): (usize, usize) = (base2k - 1, size * (base2k - 1));
    let normalize_bytes: usize = <BE as HalVecZnxImpl<Rg>>::vec_znx_normalize_tmp_bytes(module);
    let normalize_on_base = || {
        let mut res = zeroed(2, size);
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
        let mut res = zeroed(2, size);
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
    let mut want = zeroed(1, digits_size);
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
    let mut have = zeroed(1, digits_size);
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
    let mut drawn = zeroed(1, size);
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
        let mut acc = VecZnxBigOwned::<BE, Rg>::alloc(n, 2, size);
        for col in 0..2 {
            BE::vec_znx_big_from_small(&mut acc.to_backend_mut(), col, &a_ref, col);
        }
        acc
    };
    let mut expected = wide();
    <BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_add_noise(module, base2k, k, &mut expected.to_backend_mut(), 1, noise, &seed);
    for explicit in [false, true] {
        let narrow_add = if explicit {
            <Capturing<BE> as HalSamplingImpl<ChaCha8, Rg>>::vec_znx_add_noise
        } else {
            <Capturing<BE> as HalVecZnxImpl<Rg>>::vec_znx_add_noise
        };
        let wide_add = if explicit {
            <Capturing<BE> as HalSamplingImpl<ChaCha8, Rg>>::vec_znx_big_add_noise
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
            wide_add(marker, base2k, k, &mut big_mut(&mut acc), 1, noise, &seed);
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
    let mut sum = VecZnxBigOwned::<BE, Rg>::alloc(n, 2, size);
    BE::vec_znx_idft_apply(
        module,
        &mut sum.to_backend_mut(),
        1,
        &transform().to_backend_ref(),
        1,
        &mut poisoned_arena::<BE>(idft_bytes).arena(),
    );
    BE::vec_znx_big_add_small_assign(module, &mut sum.to_backend_mut(), 1, &a_ref, 0);
    let mut want = zeroed(1, size);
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
    let (mut quotient, mut remainder) = (zeroed(2, QUOTIENT_SIZE), zeroed(2, dropped.max(1)));
    BE::vec_znx_big_normalize(
        module,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut zeroed(1, size)),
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
    let asked = RoundingShape {
        n,
        res_size: size,
        res_base2k,
        res_k,
        res_offset: 0,
        a_size: size,
        a_base2k: base2k,
    };
    // What a tap that takes `take` is told of that rounding.
    let rounded_report = |take: Take| Report::Rounded {
        res: rounded.clone(),
        res_col: 0,
        asked,
        taken: match take {
            Take::Nothing => vec![],
            Take::Sum => vec![sum_bytes.clone()],
            Take::Carry => carry_bytes_of.to_vec(),
        },
    };
    // The scratch of the kernel of `BE` that writes what the tap takes, past the one of the plain kernel.
    let carrying = |take: Take, plain: usize| if take == Take::Carry { plain.max(carry_bytes) } else { plain };

    // A normalization of a wide vector: the tap takes its operand, or its carry.
    for take in [Take::Nothing, Take::Sum, Take::Carry] {
        let mut have = zeroed(1, size);
        let mut recorder = Recorder::<BE, Rg>::new(take);
        capture_ring::<BE, Rg, _>(&mut recorder, || {
            Capturing::<BE>::vec_znx_big_normalize(
                marker,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
                res_base2k,
                res_k,
                0,
                0,
                &big_ref(&sum),
                base2k,
                1,
                None,
                &mut poisoned_arena::<BE>(carrying(take, big_normalize_bytes))
                    .arena()
                    .into_backend::<Capturing<BE>>(),
            )
        });
        assert_eq!(
            BE::to_host_bytes(have.data()),
            rounded,
            "a normalization of a wide vector, {take:?}"
        );
        assert_eq!(
            recorder.reports,
            [rounded_report(take)],
            "the report of a normalization of a wide vector, {take:?}"
        );
    }

    // Check both the caller's and the tap's storage on refusal.
    let initial_sum = BE::to_host_bytes(dirty_sum::<BE, Rg>(n, size).data());
    let initial_carry =
        [QUOTIENT_SIZE, dropped.max(1)].map(|len| BE::to_host_bytes(dirty_last_column::<BE, Rg>(n, 2, len).data()));
    let dirty_output = |cols, limbs| dirty_last_column::<BE, Rg>(n, cols, limbs);
    // The fused inverse transform and normalization: what the tap takes of it, or the witness of its caller.
    let fused_bytes: usize = <Capturing<BE> as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(marker, size, size);
    for (take, given) in [
        (Take::Nothing, Take::Nothing),
        (Take::Sum, Take::Nothing),
        (Take::Carry, Take::Nothing),
        (Take::Nothing, Take::Sum),
        (Take::Nothing, Take::Carry),
        (Take::Carry, Take::Sum),
    ] {
        let mut a_dft = transform();
        let mut have = dirty_output(1, size);
        let mut witness = dirty_sum::<BE, Rg>(n, size);
        let (mut quotient, mut remainder) = (dirty_output(2, QUOTIENT_SIZE), dirty_output(2, dropped.max(1)));
        let mut recorder = Recorder::<BE, Rg>::new(take);
        let scratch_bytes: usize = if take == Take::Carry || given == Take::Carry {
            fused_bytes + carry_bytes
        } else {
            fused_bytes
        };
        let before = [a_dft.data(), have.data()].map(BE::to_host_bytes);
        let mut call = || {
            capture_ring::<BE, Rg, _>(&mut recorder, || {
                Capturing::<BE>::vec_znx_idft_normalize(
                    marker,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
                    res_base2k,
                    res_k,
                    0,
                    0,
                    &mut dft_mut(&mut a_dft),
                    1,
                    base2k,
                    Some((&a_ref, 0)),
                    match given {
                        Take::Nothing => None,
                        Take::Sum => Some(RoundingWitness::Sum(big_mut(&mut witness), 1)),
                        Take::Carry => Some(RoundingWitness::Carry(RoundingCarry {
                            quotient: (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 1),
                            remainder: Some((vec_znx_backend_mut::<BE, Rg>(&mut remainder), 1)),
                        })),
                    },
                    &mut poisoned_arena(scratch_bytes).arena(),
                )
            })
        };
        let refused = take != Take::Nothing && given != Take::Nothing;
        if refused {
            assert_refused("a rounding hands over one witness", call);
            assert_eq!([a_dft.data(), have.data()].map(BE::to_host_bytes), before);
            assert!(recorder.reports.is_empty());
            if let Some(carry) = &recorder.carry {
                assert_eq!(carry.each_ref().map(|v| BE::to_host_bytes(v.data())), initial_carry);
            }
        } else {
            call();
            assert_eq!(BE::to_host_bytes(have.data()), rounded);
            assert_eq!(recorder.reports, [rounded_report(take)]);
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

    // With no tap the fused kernel is the one of the base.
    let mut a_dft = transform();
    let mut have = zeroed(1, size);
    Capturing::<BE>::vec_znx_idft_normalize(
        marker,
        &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
        res_base2k,
        res_k,
        0,
        0,
        &mut dft_mut(&mut a_dft),
        1,
        base2k,
        Some((&a_ref, 0)),
        None,
        &mut poisoned_arena::<BE>(fused_bytes).arena().into_backend::<Capturing<BE>>(),
    );
    assert_eq!(BE::to_host_bytes(have.data()), rounded, "a fused normalization with no tap");
}
