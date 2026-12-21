//! Tests of the operations of the crate on the capturing backend.

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc, VecZnxDftAlloc},
    layouts::{
        Backend, DataView, Module, Ring, RoundingCarry, ScratchArena, ScratchOwned, VecZnx, VecZnxBackendMut, VecZnxBackendRef,
        VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDftOwned, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    oep::{HalVecZnxBigImpl, HalVecZnxDftImpl},
    sampling::Noise,
    source::{PrivateSeed, Source},
};
use poulpy_vhe::capture::{Capturing, RoundingShape, Tap, TapWitness, capture_ring, retag};

use crate::{
    GLWEEncryptSk, GLWEFill, GLWEKeyswitch,
    api::{GGLWEPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
    capture::{CaptureBase, Captured, CapturedSecret, captured_key},
    layouts::{
        GGLWE, GGLWEAlloc, GGLWEInfos, GGLWELayout, GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWESecret,
        GLWESecretAlloc, GLWESwitchingKeyLayout, LWEInfos, TorusPrecision,
        prepared::{GGLWEPrepared, GGLWEPreparedToBackendRef, GLWESecretPrepared, GLWESecretPreparedToBackendRef},
    },
    oep::{GGLWEProductDigitsStridedImpl, GGLWEProductRound, GGLWEProductRoundings},
    test_suite::{assert_refuses_before_scratch, keys::fill_by_digit, refusal::assert_refusal, with_scratch},
};

pub(crate) type Column<BE, Rg> = VecZnx<<BE as Backend>::OwnedBuf, i64, Rg>;
pub(crate) type Ct<BE, Rg> = GLWE<<BE as Backend>::OwnedBuf, i64, Rg>;
/// The input of a key switch, then its key as it is stored and prepared.
pub(crate) type SwitchOperands<BE, Rg> = (
    Ct<BE, Rg>,
    GGLWE<<BE as Backend>::OwnedBuf, i64, Rg>,
    GGLWEPrepared<<BE as Backend>::OwnedBuf, BE, Rg>,
);

/// Limbs of the quotient a [`Probe`] takes of a rounding.
const QUOTIENT: usize = 2;

/// What a [`Probe`] takes of each rounding of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Take {
    Nothing,
    Sums,
    Carries,
}

/// A tap that keeps what a run reports: the column each rounding wrote, and of each rounding it is asked about,
/// its shape and what it takes of it, the sum or the carry.
struct Probe<'a, BE: Backend<ZnxWord = i64>, Rg: Ring> {
    module: &'a Module<BE>,
    take: Take,
    shapes: Vec<RoundingShape>,
    sums: Vec<VecZnxBigOwned<BE, Rg>>,
    carries: Vec<[Column<BE, Rg>; 2]>,
    arenas: Vec<ScratchOwned<BE>>,
    rounded: Vec<Column<BE, Rg>>,
    seeds: usize,
}

impl<'a, BE: Backend<ZnxWord = i64>, Rg: Ring> Probe<'a, BE, Rg> {
    fn new(module: &'a Module<BE>, take: Take) -> Self {
        Self {
            module,
            take,
            shapes: Vec::new(),
            sums: Vec::new(),
            carries: Vec::new(),
            arenas: Vec::new(),
            rounded: Vec::new(),
            seeds: 0,
        }
    }
}

impl<BE: CaptureBase<Rg>, Rg: Ring> Tap<BE, Rg> for Probe<'_, BE, Rg>
where
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    fn witnesses(&self) -> bool {
        self.take != Take::Nothing
    }

    fn normalized(&mut self, _module: &Module<BE>, _res: &VecZnxBackendRef<'_, BE, Rg>, _res_col: usize) {}

    fn decomposed(&mut self, _module: &Module<BE>, _res: &VecZnxBackendRef<'_, BE, Rg>, _res_col: usize) {}

    fn witness(&mut self, module: &Module<BE>, rounding: &RoundingShape) -> Option<TapWitness<'_, BE, Rg>> {
        self.shapes.push(*rounding);
        match self.take {
            Take::Nothing => None,
            Take::Sums => {
                self.sums
                    .push(self.module.vec_znx_big_alloc::<Rg>(rounding.n, 1, rounding.a_size));
                Some(TapWitness::Sum(self.sums.last_mut()?.to_backend_mut(), 0))
            }
            Take::Carries => {
                let remainder: usize = rounding.remainder_size();
                self.carries.push([
                    vec_znx_alloc_zeroed::<BE, Rg>(rounding.n, 1, QUOTIENT),
                    vec_znx_alloc_zeroed::<BE, Rg>(rounding.n, 1, remainder.max(1)),
                ]);
                self.arenas.push(ScratchOwned::alloc(rounding.carry_tmp_bytes::<BE, Rg>(
                    module,
                    QUOTIENT,
                    remainder != 0,
                )));
                let [quotient, kept] = self.carries.last_mut()?;
                Some(TapWitness::Carry(
                    RoundingCarry {
                        quotient: (vec_znx_backend_mut::<BE, Rg>(quotient), 0),
                        remainder: (remainder != 0).then(|| (vec_znx_backend_mut::<BE, Rg>(kept), 0)),
                    },
                    self.arenas.last_mut()?.borrow(),
                ))
            }
        }
    }

    fn rounded(&mut self, module: &Module<BE>, res: &VecZnxBackendRef<'_, BE, Rg>, res_col: usize) {
        let mut column: Column<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(res.n(), 1, res.size());
        BE::vec_znx_copy(module, &mut vec_znx_backend_mut::<BE, Rg>(&mut column), 0, res, res_col);
        self.rounded.push(column);
    }

    fn sampled(
        &mut self,
        _module: &Module<BE>,
        _shape: (usize, usize),
        _base2k: usize,
        _k: usize,
        _noise: Noise,
        _seed: &PrivateSeed,
    ) {
        self.seeds += 1;
    }
}

/// The bytes of `column`, on the host.
pub(crate) fn bytes<BE: Backend<ZnxWord = i64>, Rg: Ring>(column: &Column<BE, Rg>) -> Vec<u8> {
    BE::to_host_bytes(column.data())
}

/// Runs `run` on the capturing backend of `module` under a probe that takes `take` of each rounding.
fn probed<BE: CaptureBase<Rg>, Rg: Ring>(
    module: &Module<BE>,
    take: Take,
    run: impl FnOnce(&Module<Capturing<BE>>),
) -> Probe<'_, BE, Rg> {
    let mut probe: Probe<'_, BE, Rg> = Probe::new(module, take);
    capture_ring::<BE, Rg, _>(&mut probe, || run(module.reinterpret::<Capturing<BE>>()));
    probe
}

/// Holds the three probes of one run, which took nothing, the sums and the carries, to one another and to the
/// kernels of `BE`:
///
/// - the three were told of the same roundings, `roundings` of them or more, each of the same column;
/// - a rounding that is asked what the tap takes is asked once, with the same shape whatever the tap takes;
/// - each sum, normalized as its shape states, is the column the rounding wrote;
/// - each carry is the one `vec_znx_big_normalize` writes of that sum.
fn assert_probes<BE: CaptureBase<Rg>, Rg: Ring>(module: &Module<BE>, probes: &[Probe<'_, BE, Rg>; 3], roundings: usize)
where
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let [plain, sums, carries] = probes;
    let columns = |probe: &Probe<'_, BE, Rg>| -> Vec<Vec<u8>> { probe.rounded.iter().map(bytes::<BE, Rg>).collect() };
    let rounded: Vec<Vec<u8>> = columns(plain);
    assert!(rounded.len() >= roundings, "the run reported fewer roundings than it has");
    assert!(
        rounded == columns(sums) && rounded == columns(carries),
        "a run reports other roundings when a tap takes a witness of them"
    );
    assert_eq!(sums.shapes, carries.shapes);
    assert_eq!(
        (sums.shapes.len(), sums.sums.len(), carries.carries.len()),
        (sums.rounded.len(), sums.rounded.len(), sums.rounded.len()),
        "a rounding is asked once what the tap takes of it"
    );
    for (i, shape) in sums.shapes.iter().enumerate() {
        let remainder: usize = shape.remainder_size();
        let mut scratch: ScratchOwned<BE> =
            ScratchOwned::alloc(<BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_tmp_bytes(module).max(
                <BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(module, shape.res_size, QUOTIENT, remainder),
            ));
        let sum = sums.sums[i].to_backend_ref();
        let mut res: Column<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(shape.n, 1, shape.res_size);
        BE::vec_znx_big_normalize(
            module,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            shape.res_base2k,
            shape.res_k,
            shape.res_offset,
            0,
            &sum,
            shape.a_base2k,
            0,
            None,
            &mut scratch.borrow(),
        );
        assert!(
            bytes::<BE, Rg>(&res) == rounded[i],
            "rounding {i}: the sum a tap took is not the one rounded"
        );

        let mut res: Column<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(shape.n, 1, shape.res_size);
        let mut carry: [Column<BE, Rg>; 2] = [
            vec_znx_alloc_zeroed::<BE, Rg>(shape.n, 1, QUOTIENT),
            vec_znx_alloc_zeroed::<BE, Rg>(shape.n, 1, remainder.max(1)),
        ];
        let [quotient, kept] = &mut carry;
        BE::vec_znx_big_normalize(
            module,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            shape.res_base2k,
            shape.res_k,
            shape.res_offset,
            0,
            &sum,
            shape.a_base2k,
            0,
            Some(poulpy_hal::layouts::RoundingWitness::Carry(RoundingCarry {
                quotient: (vec_znx_backend_mut::<BE, Rg>(quotient), 0),
                remainder: (remainder != 0).then(|| (vec_znx_backend_mut::<BE, Rg>(kept), 0)),
            })),
            &mut scratch.borrow(),
        );
        assert!(
            bytes::<BE, Rg>(&res) == rounded[i],
            "rounding {i}: the carrying normalization writes another output"
        );
        assert!(
            carry.each_ref().map(bytes::<BE, Rg>) == carries.carries[i].each_ref().map(bytes::<BE, Rg>),
            "rounding {i}: the carry a tap took is not the one of the sum"
        );
    }
}

/// One key switch of the suites on the capturing backend.
pub(crate) struct Case {
    /// Ranks of the input and of the output.
    pub(crate) ranks: [usize; 2],
    /// Bits of a digit of the key as it is stored.
    pub(crate) k_digit: usize,
    /// Stored digits the key is read as one.
    pub(crate) stride: usize,
    /// Row offset of the key, in bits.
    pub(crate) k_offset: usize,
    /// Radix of the input.
    pub(crate) a_base2k: usize,
}

/// Key switches at several ranks, with digits of whole limbs and not, a key read at the digit width it is stored
/// at and at a coarser one, with a row offset and without, and an input at the radix of its key and at another.
pub(crate) fn cases(base2k: usize) -> [Case; 6] {
    let case = |ranks: [usize; 2], k_digit: usize| Case {
        ranks,
        k_digit,
        stride: 1,
        k_offset: 0,
        a_base2k: base2k,
    };
    [
        case([1, 1], base2k),
        case([2, 1], 2 * base2k),
        // Digits that are not whole limbs.
        case([1, 2], base2k + base2k / 2),
        // An input at another radix than its key.
        Case {
            a_base2k: base2k - 1,
            ..case([1, 2], 2 * base2k)
        },
        // A key with a row offset.
        Case {
            k_offset: base2k / 2 + 1,
            ..case([2, 1], base2k)
        },
        // A key read at a coarser digit width than it is stored at.
        Case {
            stride: 2,
            ..case([1, 2], base2k)
        },
    ]
}

/// The layouts of a key switch of `case` at degree `n` under a key at radix `base2k`: its input, its output, at a
/// radix two bits below, its key as it is stored, and the digit width the key is read at.
pub(crate) fn layouts(
    n: usize,
    log_n: usize,
    base2k: usize,
    case: &Case,
) -> (GLWELayout, GLWELayout, GGLWELayout, TorusPrecision) {
    let glwe = |base2k: usize, k: usize, rank: usize| GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: k.into(),
        rank: rank.into(),
    };
    let (a_infos, res_infos): (GLWELayout, GLWELayout) = (
        glwe(case.a_base2k, 3 * base2k + 1, case.ranks[0]),
        glwe(base2k - 2, 4 * base2k + 2, case.ranks[1]),
    );
    let read: usize = case.stride * case.k_digit;
    let key_infos = GLWESwitchingKeyLayout {
        n: n.into(),
        base2k: base2k.into(),
        dnum: (usize::from(a_infos.k).div_ceil(read) * case.stride).into(),
        k_aux: (read + log_n).into(),
        k_digit: case.k_digit.into(),
        k_offset: case.k_offset.into(),
        rank_in: case.ranks[0].into(),
        rank_out: case.ranks[1].into(),
    };
    (a_infos, res_infos, key_infos.gglwe_layout(), read.into())
}

/// An input of layout `a_infos` and a key of layout `key_infos`, as it is stored and prepared, each filled through
/// the backend, uniform at its radix: a key switch does not depend on what its operands hold, and a backend needs
/// no sampling kernel for them. The input is canonical.
pub(crate) fn operands<BE, Rg: Ring>(module: &Module<BE>, a_infos: &GLWELayout, key_infos: &GGLWELayout) -> SwitchOperands<BE, Rg>
where
    BE: Backend<ZnxWord = i64>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let mut source: Source = module.source([20; 32]);
    let mut a: Ct<BE, Rg> = module.glwe_alloc_from_infos(a_infos);
    module.glwe_fill_from_source(&mut a, &mut source);
    let mut key: GGLWE<BE::OwnedBuf, i64, Rg> = module.gglwe_alloc_from_infos(key_infos);
    fill_by_digit(module, &mut key, 1, &mut source);
    let mut key_prepared: GGLWEPrepared<BE::OwnedBuf, BE, Rg> = module.gglwe_prepared_alloc_from_infos(key_infos);
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.gglwe_prepare_tmp_bytes(key_infos));
    module.gglwe_prepare(&mut key_prepared, &key, &mut scratch.borrow());
    (a, key, key_prepared)
}

/// A key switch on the capturing backend of `BE`: at several ranks, with digits of whole limbs and not, a key read
/// at the digit width it is stored at and at a coarser one, with a row offset and without, an input at the radix
/// of its key and at another, and an output at another radix than the key.
///
/// It writes the ciphertext `glwe_keyswitch` of `BE` writes on the scratch its own query names, under a tap that
/// takes nothing of its roundings, which runs the fused step of `BE`, and under one that takes their sums or their
/// carries, which runs them one by one. A tap that takes carries adds the scratch the carrying normalization of
/// `BE` asks for beyond its plain one: none on a backend whose walk writes the carry. The three runs report the
/// same roundings, one or more per column of the output, and what the taps took is what the kernels of `BE`
/// define: each sum, normalized as its rounding was, is the column the run wrote, and each carry is the one
/// `vec_znx_big_normalize` writes of that sum.
///
/// The operands are filled through the backend, so a device backend runs the suite.
pub fn test_glwe_keyswitch_captured<BE, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    BE: CaptureBase<Rg>,
    Module<BE>: GLWEKeyswitch<BE, Rg> + GGLWEPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
    Module<Capturing<BE>>: GLWEKeyswitch<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    for case in cases(base2k) {
        let (a_infos, res_infos, key_infos, read) = layouts(module.n(), module.log_n(), base2k, &case);
        let view_infos: GGLWELayout = key_infos.at_k_digit(read).unwrap();
        let (a, _, key_prepared) = operands::<BE, Rg>(module, &a_infos, &key_infos);
        let view = key_prepared.with_k_digit(read).unwrap();

        let mut plain: Ct<BE, Rg> = module.glwe_alloc_from_infos(&res_infos);
        let mut scratch: ScratchOwned<BE> =
            ScratchOwned::alloc(module.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &view_infos));
        module.glwe_keyswitch(&mut plain, &a, &view, &mut scratch.borrow());

        // What a carry asks of the scratch beyond a plain rounding, on limbs no rounding of the run exceeds.
        let limbs: usize = a_infos.max_size() + res_infos.max_size() + key_infos.max_size();
        let carried: usize = <BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(module, limbs, QUOTIENT, limbs)
            .saturating_sub(<BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_tmp_bytes(module));
        let probes: [Probe<'_, BE, Rg>; 3] = [Take::Nothing, Take::Sums, Take::Carries].map(|take| {
            let mut res: Ct<BE, Rg> = module.glwe_alloc_from_infos(&res_infos);
            let probe: Probe<'_, BE, Rg> = probed(module, take, |captured| {
                let extra: usize = if take == Take::Carries { carried } else { 0 };
                let mut scratch: ScratchOwned<BE> =
                    ScratchOwned::alloc(captured.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &view_infos) + extra);
                captured.glwe_keyswitch(
                    &mut Captured::new(&mut res),
                    &Captured::new(&a),
                    &captured_key(&view),
                    &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                );
            });
            assert!(
                bytes::<BE, Rg>(res.data()) == bytes::<BE, Rg>(plain.data()),
                "a captured key switch is not the key switch, under a tap that takes {take:?}"
            );
            assert_eq!(probe.seeds, 0);
            probe
        });
        assert_probes(module, &probes, case.ranks[1] + 1);
    }
}

/// A secret-key encryption on the capturing backend of `BE`, at ranks 1 and 2.
///
/// It writes the ciphertext `glwe_encrypt_sk` of `BE` writes from the same sources on the scratch its own query
/// names, whatever the tap takes. Each run samples one error and rounds the complete body once
/// at the ciphertext precision. [`test_glwe_keyswitch_captured`] describes the witness checks.
pub fn test_glwe_encrypt_sk_captured<BE, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    BE: CaptureBase<Rg>,
    Module<BE>: GLWEEncryptSk<BE, Rg> + GLWESecretSampling<BE, Rg> + GLWESecretPreparedFactory<BE, Rg>,
    Module<Capturing<BE>>: GLWEEncryptSk<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let n: usize = module.n();
    for rank in [1usize, 2] {
        let infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: (3 * base2k + 1).into(),
            rank: rank.into(),
        };
        let mut sk: GLWESecret<BE::OwnedBuf, i64, Rg> = module.glwe_secret_alloc(rank.into());
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut module.source([1; 32]));
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc(rank.into());
        module.glwe_secret_prepare(&mut sk_prepared, &sk);
        let pt: GLWEPlaintext<BE::OwnedBuf, i64, Rg> = module.glwe_plaintext_alloc_from_infos(&infos);

        let mut plain: Ct<BE, Rg> = module.glwe_alloc_from_infos(&infos);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(module.glwe_encrypt_sk_tmp_bytes(&infos));
        module.glwe_encrypt_sk(
            &mut plain,
            &pt,
            &sk_prepared,
            &mut module.source([2; 32]),
            &mut module.source([3; 32]),
            &mut scratch.borrow(),
        );

        let probes: [Probe<'_, BE, Rg>; 3] = [Take::Nothing, Take::Sums, Take::Carries].map(|take| {
            let mut res: Ct<BE, Rg> = module.glwe_alloc_from_infos(&infos);
            let probe: Probe<'_, BE, Rg> = probed(module, take, |captured| {
                let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(captured.glwe_encrypt_sk_tmp_bytes(&infos));
                captured.glwe_encrypt_sk(
                    &mut Captured::new(&mut res),
                    &Captured::new(&pt),
                    &CapturedSecret(GLWESecretPreparedToBackendRef::<BE, Rg>::to_backend_ref(&sk_prepared)),
                    &mut module.source([2; 32]),
                    &mut module.source([3; 32]),
                    &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                );
            });
            assert!(
                bytes::<BE, Rg>(res.data()) == bytes::<BE, Rg>(plain.data()),
                "a captured encryption is not the encryption, under a tap that takes {take:?}"
            );
            assert_eq!(probe.seeds, 1, "an encryption samples its noise once");
            probe
        });
        assert_eq!(probes[1].shapes.len(), 1);
        assert_eq!(probes[1].shapes[0].res_k, infos.k.as_usize());
        assert_probes(module, &probes, 1);

        // Omitting the all-zero plaintext preserves the body, seed count and rounding.
        let mut zero: Ct<BE, Rg> = module.glwe_alloc_from_infos(&infos);
        let probe: Probe<'_, BE, Rg> = probed(module, Take::Sums, |captured| {
            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(captured.glwe_encrypt_sk_tmp_bytes(&infos));
            captured.glwe_encrypt_zero_sk(
                &mut Captured::new(&mut zero),
                &CapturedSecret(GLWESecretPreparedToBackendRef::<BE, Rg>::to_backend_ref(&sk_prepared)),
                &mut module.source([2; 32]),
                &mut module.source([3; 32]),
                &mut scratch.borrow().into_backend::<Capturing<BE>>(),
            );
        });
        assert_eq!(probe.seeds, 1);
        assert_eq!(probe.shapes, probes[1].shapes);
        assert!(bytes::<BE, Rg>(zero.data()) == bytes::<BE, Rg>(plain.data()));
    }
}

/// A tap that takes the sum of each rounding, over a limb it lacks for the first `short` requests, and announces it
/// or not. It counts what it is asked and told.
struct Faulty<'a, BE: Backend<ZnxWord = i64>, Rg: Ring> {
    module: &'a Module<BE>,
    announces: bool,
    short: usize,
    sum: Option<VecZnxBigOwned<BE, Rg>>,
    /// Requests, refusals and columns reported.
    told: [usize; 3],
}

impl<BE: Backend<ZnxWord = i64>, Rg: Ring> Tap<BE, Rg> for Faulty<'_, BE, Rg> {
    fn witnesses(&self) -> bool {
        self.announces
    }

    fn witness(&mut self, _module: &Module<BE>, rounding: &RoundingShape) -> Option<TapWitness<'_, BE, Rg>> {
        let size: usize = rounding.a_size - usize::from(self.told[0] < self.short);
        self.told[0] += 1;
        let sum = self.sum.insert(self.module.vec_znx_big_alloc::<Rg>(rounding.n, 1, size));
        Some(TapWitness::Sum(sum.to_backend_mut(), 0))
    }

    fn refused(&mut self, _module: &Module<BE>, _rounding: &RoundingShape) {
        self.told[1] += 1;
    }

    fn rounded(&mut self, _module: &Module<BE>, _res: &VecZnxBackendRef<'_, BE, Rg>, _res_col: usize) {
        self.told[2] += 1;
    }
}

/// The witness of a caller that must not be asked.
struct Unasked;

impl<BE: Backend, Rg: Ring> GGLWEProductRoundings<BE, Rg> for Unasked {
    fn round(&mut self, _res: &mut VecZnxBackendMut<'_, BE, Rg>, _col: usize, _round: &mut GGLWEProductRound<'_, BE, Rg>) {
        panic!("a refused product step asked its witness");
    }
}

/// The refusals of the product step fused with its normalization, on the capturing backend of `BE` and, with a
/// witness of its caller, on both backends.
///
/// - A precision past the destination is refused with the message of `BE`, before the scratch check, before the tap
///   or the caller's witness is asked and before the output or the transform is written.
/// - A witness of the tap at another limb count than the sum is refused, the tap is told once, and the same step run
///   again under that tap asks for each column and writes the output of `BE`.
/// - A witness the tap does not announce is refused and the tap is told.
pub fn test_gglwe_product_idft_normalize_captured_refusals<BE, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    BE: CaptureBase<Rg>,
    Module<BE>: GGLWEPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    type C<BE> = Capturing<BE>;
    let captured: &Module<C<BE>> = module.reinterpret::<C<BE>>();
    let n: usize = module.n();
    let (a_infos, _, key_infos, _) = layouts(n, module.log_n(), base2k, &cases(base2k)[0]);
    let (a, _, key) = operands::<BE, Rg>(module, &a_infos, &key_infos);
    let (cols, size): (usize, usize) = (key_infos.rank_out().as_usize() + 1, 3);
    let mut a_dft: VecZnxDftOwned<C<BE>, Rg> = captured.vec_znx_dft_alloc(n, 1, a_infos.size());
    <C<BE> as HalVecZnxDftImpl<Rg>>::vec_znx_dft_apply(
        captured,
        1,
        0,
        &mut a_dft.to_backend_mut(),
        0,
        &vec_znx_backend_ref::<C<BE>, Rg>(a.data()),
        1,
    );
    let view = GGLWEPreparedToBackendRef::<BE, Rg>::to_backend_ref(&key);
    let bytes: usize = <C<BE> as GGLWEProductDigitsStridedImpl<Rg>>::gglwe_product_idft_normalize_tmp_bytes(
        captured,
        size,
        key_infos.size(),
        a_infos.size(),
        &key_infos,
    );

    type State<BE, Rg> = (Column<BE, Rg>, VecZnxDftOwned<Capturing<BE>, Rg>);
    let fresh = || -> State<BE, Rg> {
        (
            vec_znx_alloc_zeroed::<BE, Rg>(n, cols, size),
            captured.vec_znx_dft_alloc(n, cols, key_infos.size()),
        )
    };
    let step = |(res, res_dft): &mut State<BE, Rg>,
                res_k: usize,
                witness: Option<&mut dyn GGLWEProductRoundings<C<BE>, Rg>>,
                scratch: &mut ScratchArena<'_, BE>| {
        <C<BE> as GGLWEProductDigitsStridedImpl<Rg>>::gglwe_product_idft_normalize(
            captured,
            &mut vec_znx_backend_mut::<C<BE>, Rg>(res),
            base2k,
            res_k,
            0,
            &mut res_dft.to_backend_mut(),
            &a_dft.to_backend_ref(),
            &captured_key(&view),
            1,
            &[],
            None,
            base2k,
            witness,
            &mut scratch.borrow().into_backend::<C<BE>>(),
        );
    };
    let base_step = |(res, res_dft): &mut State<BE, Rg>,
                     res_k: usize,
                     witness: Option<&mut dyn GGLWEProductRoundings<BE, Rg>>,
                     scratch: &mut ScratchArena<'_, BE>| {
        BE::gglwe_product_idft_normalize(
            module,
            &mut vec_znx_backend_mut::<BE, Rg>(res),
            base2k,
            res_k,
            0,
            &mut retag::dft_mut(&mut res_dft.to_backend_mut()),
            &retag::dft_ref(&a_dft.to_backend_ref()),
            &view,
            1,
            &[],
            None,
            base2k,
            witness,
            scratch,
        );
    };
    let snapshot = |(res, res_dft): &State<BE, Rg>| (BE::to_host_bytes(res.data()), BE::to_host_bytes(res_dft.data()));
    let tap = |announces: bool, short: usize| Faulty::<BE, Rg> {
        module,
        announces,
        short,
        sum: None,
        told: [0; 3],
    };
    let (exact, past): (usize, usize) = (size * base2k, size * base2k + 1);
    let mut expected: State<BE, Rg> = fresh();
    with_scratch::<BE, _>(bytes, |scratch| base_step(&mut expected, exact, None, scratch));

    // The precision, on the steps of both backends, with and without a witness of the caller.
    const PRECISION: &str = "normalize: precision exceeds the destination";
    let mut state: State<BE, Rg> = fresh();
    let mut asked = tap(true, 0);
    assert_refusal(PRECISION, &mut state, snapshot, |state| {
        capture_ring::<BE, Rg, _>(&mut asked, || {
            with_scratch::<BE, _>(0, |scratch| step(state, past, None, scratch))
        })
    });
    assert_eq!(
        asked.told, [0; 3],
        "a refused product step asked the tap or told it of a rounding"
    );
    assert_refusal(PRECISION, &mut state, snapshot, |state| {
        with_scratch::<BE, _>(0, |scratch| step(state, past, Some(&mut Unasked), scratch))
    });
    for unasked in [false, true] {
        assert_refusal(PRECISION, &mut state, snapshot, |state| {
            with_scratch::<BE, _>(0, |scratch| {
                let mut witness = Unasked;
                let witness: Option<&mut dyn GGLWEProductRoundings<BE, Rg>> = if unasked { Some(&mut witness) } else { None };
                base_step(state, past, witness, scratch)
            })
        });
    }
    // One byte below its query, a valid call asks nothing either.
    if bytes > 0 {
        let mut asked = tap(true, 0);
        assert_refuses_before_scratch::<BE>(
            bytes - 1,
            "gglwe_product_idft_normalize: scratch below its query",
            |scratch| capture_ring::<BE, Rg, _>(&mut asked, || step(&mut state, exact, None, scratch)),
        );
        assert_eq!(asked.told, [0; 3]);
    }

    // The witness of the tap: the product is computed by then, and the output is not written.
    let output = |(res, _): &State<BE, Rg>| BE::to_host_bytes(res.data());
    for (announces, short, message) in [
        (
            true,
            1,
            "vec_znx_idft_normalize: the witness has another limb count than the source",
        ),
        (false, 0, "a tap takes the witness of a rounding it does not announce"),
    ] {
        let mut state: State<BE, Rg> = fresh();
        let mut tap = tap(announces, short);
        assert_refusal(message, &mut state, output, |state| {
            capture_ring::<BE, Rg, _>(&mut tap, || {
                with_scratch::<BE, _>(bytes, |scratch| step(state, exact, None, scratch))
            })
        });
        assert_eq!(tap.told, [1, 1, 0], "a tap is told once that its rounding was refused");
        tap.announces = true;
        capture_ring::<BE, Rg, _>(&mut tap, || {
            with_scratch::<BE, _>(bytes, |scratch| step(&mut state, exact, None, scratch))
        });
        assert_eq!(tap.told, [1 + cols, 1, cols]);
        assert!(
            output(&state) == output(&expected),
            "a product step retried under its tap is not the step"
        );
    }
}

/// Registers captured encryption, key switching and the refusals of its product step on both rings at the given
/// degree and radix.
#[macro_export]
macro_rules! core_capture_test_suite {
    ($($(#[$attr:meta])* $name:ident: $be:ty, n = $n:expr, base2k = $base2k:expr;)+) => {$(
        $(#[$attr])*
        #[test]
        fn $name() {
            use ::poulpy_hal::layouts::{ConjugateInvariant, Module, Standard};
            let module = Module::<$be>::new($n as u64);
            $crate::test_suite::capture::test_glwe_keyswitch_captured::<$be, Standard>(&module, $base2k);
            $crate::test_suite::capture::test_glwe_encrypt_sk_captured::<$be, Standard>(&module, $base2k);
            $crate::test_suite::capture::test_gglwe_product_idft_normalize_captured_refusals::<$be, Standard>(&module, $base2k);
            $crate::test_suite::capture::test_glwe_keyswitch_captured::<$be, ConjugateInvariant>(&module, $base2k);
            $crate::test_suite::capture::test_glwe_encrypt_sk_captured::<$be, ConjugateInvariant>(&module, $base2k);
            $crate::test_suite::capture::test_gglwe_product_idft_normalize_captured_refusals::<$be, ConjugateInvariant>(
                &module, $base2k,
            );
        }
    )+};
}
