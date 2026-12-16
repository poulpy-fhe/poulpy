//! The capturing backend, [`Capturing<BE>`], against the backend it runs on.

use std::{
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
};

use super::{TestParams, download_vec_znx, poisoned_arena, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref};
use crate::{
    capture::{Capturing, RoundingShape, Tap, capture},
    layouts::{
        Backend, DataView, DataViewMut, Module, Ring, RoundingCarry, RoundingWitness, VecZnx, VecZnxBackendRef, VecZnxBig,
        VecZnxBigBackendMut, VecZnxBigBackendRef, VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDft,
        VecZnxDftBackendMut, VecZnxDftOwned, VecZnxDftToBackendMut, VecZnxDftToBackendRef, rounding_remainder_size,
    },
    oep::{HalVecZnxBigImpl, HalVecZnxDftImpl, HalVecZnxImpl},
    sampling::Noise,
    source::{PrivateSeed, Source},
};

/// What a tap was told, each vector as its bytes.
#[derive(Debug, PartialEq)]
enum Report {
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

impl<B: HalVecZnxImpl<Rg>, Rg: Ring> Tap<B, Rg> for Recorder<B, Rg> {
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
                let sum = self.sum.insert(VecZnxBigOwned::alloc(rounding.n, 2, rounding.a_size));
                Some(RoundingWitness::Sum(sum.to_backend_mut(), 1))
            }
            Take::Carry => {
                let zeroed = |size: usize| upload_vec_znx::<B, Rg>(&VecZnx::alloc(rounding.n, 2, size));
                let [quotient, remainder] = self
                    .carry
                    .insert([zeroed(QUOTIENT_SIZE), zeroed(rounding.remainder_size().max(1))]);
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

/// A tap whose handler runs a capturing kernel again, and counts what it is told.
struct Reentrant<'t> {
    told: usize,
    again: &'t mut dyn FnMut(),
}

impl<B: Backend, Rg: Ring> Tap<B, Rg> for Reentrant<'_> {
    fn witnesses(&self) -> bool {
        false
    }

    fn witness(&mut self, _rounding: &RoundingShape) -> Option<RoundingWitness<'_, B, Rg>> {
        None
    }

    fn normalized(&mut self, _module: &Module<B>, _res: &VecZnxBackendRef<'_, B, Rg>, _res_col: usize) {
        self.told += 1;
        (self.again)();
    }

    fn decomposed(&mut self, _module: &Module<B>, _res: &VecZnxBackendRef<'_, B, Rg>, _res_col: usize) {
        self.told += 1;
    }

    fn rounded(&mut self, _module: &Module<B>, _res: &VecZnxBackendRef<'_, B, Rg>, _res_col: usize) {
        self.told += 1;
    }

    fn noised(
        &mut self,
        _module: &Module<B>,
        _res: &VecZnxBackendRef<'_, B, Rg>,
        _res_col: usize,
        _base2k: usize,
        _k: usize,
        _noise: Noise,
        _seed: &PrivateSeed,
    ) {
        self.told += 1;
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

/// Verifies the capturing backend of `BE` on the kernels that report:
///
/// - each writes the bytes the kernel of `BE` writes, with a tap and with none;
/// - each reports the column it wrote, once, after it wrote it: a normalization, a decomposition, the noise its seed
///   draws, and a rounding;
/// - a rounding asks the tap first what it takes of it, and writes the sum it rounds or the carry of its rounding
///   where the tap says, as the kernels of `BE` define them, on the scratch of the kernel of `BE` that writes it;
/// - a rounding hands over one witness: the one of its caller is written as `BE` writes it when the tap takes
///   none, and refused before any write when the tap takes one;
/// - a tap is told nothing by a kernel its own handler runs, nor by a kernel of another backend, and a capture
///   inside another gives way to it when it returns or unwinds.
pub fn test_capture<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: crate::test_suite::TestBackend<Rg>
        + HalVecZnxDftImpl<Rg>
        + crate::oep::HalSamplingImpl<crate::prng::ChaCha8, Rg>
        + 'static,
{
    let (n, base2k): (usize, usize) = (params.n, params.base2k);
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
    assert_eq!(capture::<BE, Rg, _>(&mut recorder, normalize_on_marker), normalized);
    assert_eq!(recorder.reports, [normalized_report()]);

    // A tap of another backend is told nothing.
    let mut other = Recorder::<Capturing<BE>, Rg>::new(Take::Sum);
    assert_eq!(capture::<Capturing<BE>, Rg, _>(&mut other, normalize_on_marker), normalized);
    assert!(other.reports.is_empty(), "a tap of another backend was told of a kernel");

    // A capture inside another gives way to it when it returns, and when it unwinds.
    let (mut outer, mut inner) = (Recorder::<BE, Rg>::new(Take::Sum), Recorder::<BE, Rg>::new(Take::Sum));
    capture::<BE, Rg, _>(&mut outer, || {
        capture::<BE, Rg, _>(&mut inner, normalize_on_marker);
        normalize_on_marker();
        let unwound = catch_unwind(AssertUnwindSafe(|| {
            capture::<BE, Rg, _>(&mut Recorder::<BE, Rg>::new(Take::Sum), || {
                panic!("unwinding out of a capture")
            })
        }));
        assert!(unwound.is_err());
        normalize_on_marker();
    });
    assert_eq!(inner.reports, [normalized_report()]);
    assert_eq!(outer.reports, [normalized_report(), normalized_report()]);
    assert_eq!(
        normalize_on_marker(),
        normalized,
        "a normalization after the captures returned"
    );

    // A tap is told nothing by the kernel its handler runs.
    let mut again = || assert_eq!(normalize_on_marker(), normalized);
    let mut reentrant = Reentrant {
        told: 0,
        again: &mut again,
    };
    capture::<BE, Rg, _>(&mut reentrant, normalize_on_marker);
    assert_eq!(reentrant.told, 1, "a tap was told of a kernel its own handler ran");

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
    capture::<BE, Rg, _>(&mut recorder, || {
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
    let seed = PrivateSeed::from([5u8; 32]);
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
    let mut have = upload_vec_znx::<BE, Rg>(&download_vec_znx::<BE, Rg>(&a));
    let mut recorder = Recorder::<BE, Rg>::new(Take::Sum);
    capture::<BE, Rg, _>(&mut recorder, || {
        Capturing::<BE>::vec_znx_add_noise(
            marker,
            base2k,
            k,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
            1,
            noise,
            &seed,
        )
    });
    let want: Vec<u8> = BE::to_host_bytes(want.data());
    assert_eq!(BE::to_host_bytes(have.data()), want, "a noise");
    assert_eq!(
        recorder.reports,
        [Report::Noised {
            res: want,
            res_col: 1,
            base2k,
            k,
            noise,
            drawn: BE::to_host_bytes(drawn.data())
        }]
    );

    let mut explicit = upload_vec_znx::<BE, Rg>(&download_vec_znx::<BE, Rg>(&a));
    let mut reports = Recorder::<BE, Rg>::new(Take::Sum);
    capture::<BE, Rg, _>(&mut reports, || {
        <Capturing<BE> as crate::oep::HalSamplingImpl<crate::prng::ChaCha8, Rg>>::vec_znx_add_noise(
            marker,
            base2k,
            k,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut explicit),
            1,
            noise,
            &seed,
        );
    });
    assert_eq!(reports.reports, recorder.reports);
    assert_eq!(BE::to_host_bytes(explicit.data()), BE::to_host_bytes(have.data()));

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
        Some(crate::layouts::RoundingWitness::Carry(RoundingCarry {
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
        capture::<BE, Rg, _>(&mut recorder, || {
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

    // The carrying normalization: its carry is its caller's, and a tap that takes a witness of it is refused.
    for take in [Take::Nothing, Take::Sum, Take::Carry] {
        let mut have = zeroed(1, size);
        let (mut quotient, mut remainder) = (zeroed(2, QUOTIENT_SIZE), zeroed(2, dropped.max(1)));
        let mut recorder = Recorder::<BE, Rg>::new(take);
        let refused = catch_unwind(AssertUnwindSafe(|| {
            capture::<BE, Rg, _>(&mut recorder, || {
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
                    Some(crate::layouts::RoundingWitness::Carry(RoundingCarry {
                        quotient: (vec_znx_backend_mut::<BE, Rg>(&mut quotient), 1),
                        remainder: Some((vec_znx_backend_mut::<BE, Rg>(&mut remainder), 1)),
                    })),
                    &mut poisoned_arena::<BE>(carry_bytes).arena().into_backend::<Capturing<BE>>(),
                )
            })
        }))
        .is_err();
        let written = [
            BE::to_host_bytes(have.data()),
            BE::to_host_bytes(quotient.data()),
            BE::to_host_bytes(remainder.data()),
        ];
        if take == Take::Nothing {
            assert!(!refused, "a carrying normalization under a tap that takes nothing");
            let [quotient, remainder] = carry_bytes_of.clone();
            assert_eq!(written, [rounded.clone(), quotient, remainder], "a carrying normalization");
            assert_eq!(recorder.reports, [rounded_report(take)]);
        } else {
            assert!(refused, "a rounding handed over two witnesses, {take:?}");
            assert!(
                written.iter().all(|bytes| bytes.iter().all(|&byte| byte == 0)),
                "a carrying normalization wrote before it was refused, {take:?}"
            );
            assert!(recorder.reports.is_empty());
        }
    }

    // The fused inverse transform and normalization: what the tap takes of it, or the witness of its caller.
    let fused_bytes: usize = <Capturing<BE> as HalVecZnxDftImpl<Rg>>::vec_znx_idft_normalize_tmp_bytes(marker, size, size);
    let pairs = [Take::Nothing, Take::Sum, Take::Carry].map(|take| (take, Take::Nothing));
    for (take, given) in pairs.into_iter().chain([
        (Take::Nothing, Take::Sum),
        (Take::Nothing, Take::Carry),
        (Take::Sum, Take::Carry),
        (Take::Carry, Take::Sum),
    ]) {
        let mut a_dft = transform();
        let mut have = zeroed(1, size);
        let mut witness = VecZnxBigOwned::<BE, Rg>::alloc(n, 2, size);
        let (mut quotient, mut remainder) = (zeroed(2, QUOTIENT_SIZE), zeroed(2, dropped.max(1)));
        let mut recorder = Recorder::<BE, Rg>::new(take);
        let scratch_bytes: usize = if take == Take::Carry || given == Take::Carry {
            fused_bytes + carry_bytes
        } else {
            fused_bytes
        };
        let refused = catch_unwind(AssertUnwindSafe(|| {
            capture::<BE, Rg, _>(&mut recorder, || {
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
                    &mut poisoned_arena::<BE>(scratch_bytes).arena().into_backend::<Capturing<BE>>(),
                )
            })
        }))
        .is_err();
        let case = format!("the tap takes {take:?}, the caller {given:?}");
        let given_bytes = [
            BE::to_host_bytes(witness.data()),
            BE::to_host_bytes(quotient.data()),
            BE::to_host_bytes(remainder.data()),
        ];
        let zero = |bytes: &Vec<u8>| bytes.iter().all(|&byte| byte == 0);
        if take != Take::Nothing && given != Take::Nothing {
            assert!(refused, "a rounding handed over two witnesses: {case}");
            assert!(
                zero(&BE::to_host_bytes(have.data())) && given_bytes.iter().all(zero),
                "a fused normalization wrote before it was refused: {case}"
            );
            assert!(recorder.reports.is_empty());
            continue;
        }
        assert!(!refused, "a fused normalization: {case}");
        assert_eq!(BE::to_host_bytes(have.data()), rounded, "a fused normalization: {case}");
        assert_eq!(
            recorder.reports,
            [rounded_report(take)],
            "the report of a fused normalization: {case}"
        );
        // The witness of the caller is the one the kernel of `BE` writes: the other vectors stay zero.
        let [witness, quotient, remainder] = &given_bytes;
        let [want_quotient, want_remainder] = &carry_bytes_of;
        match given {
            Take::Nothing => assert!(given_bytes.iter().all(zero), "a witness nobody gave was written: {case}"),
            Take::Sum => assert!(
                witness == &sum_bytes && zero(quotient) && zero(remainder),
                "the sum of the caller: {case}"
            ),
            Take::Carry => assert!(
                zero(witness) && quotient == want_quotient && remainder == want_remainder,
                "the carry of the caller: {case}"
            ),
        }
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
