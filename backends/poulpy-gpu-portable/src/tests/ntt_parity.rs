//! Parity of the device with the scalar oracle of `poulpy-cpu-oracle` on every
//! integer that leaves the transform domain.
//!
//! The transform-domain words of the device are free: their layout, their
//! order and the primes behind them may change. What is fixed is what comes
//! back out, the inverse transform in big words, its normalizations, and the
//! products and automorphisms read through it, and those are compared exactly
//! with `NTT4x30Oracle`, which shares no code with the device. The input widths
//! keep every exact result of the HAL cases below `2^112` in magnitude, so a
//! prime set whose product exceeds `2^113` reproduces it; the core cases run at
//! `base2k = 46` for the same margin. The degrees are those where the launches
//! change shape: one launch up to `2^12`, two from `2^13`.
//!
//! The device runs each case on the test's thread, then a worker runs the same
//! calls on the oracle and compares (`NTT_PARITY_THREADS` workers, 16 by
//! default): the oracle is a scalar transform with `%` reductions and an `i128`
//! CRT, the bulk of the time. Every mismatch is collected, and the test fails
//! at the end with all of them (`PARITY_FAIL` lines). The core cases run both
//! backends interleaved on the test's thread and stop at their first mismatch.
//! Each forward case also prints `DFTWORDS <case> <hash>`, the FNV-1a hash of
//! the device's transform words: informational, a layout or prime change moves
//! it.
//!
//! ```text
//! cargo test --release -p poulpy-gpu-portable --features enable-core,enable-ckks,enable-cuda \
//!     --target-dir target/cuda --lib ntt_parity -- --ignored --nocapture --test-threads=1
//! ```

use std::{
    any::Any,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread::JoinHandle,
    time::Instant,
};

use poulpy_core::test_suite::parity::{
    ParityShapes, test_glwe_external_product_parity, test_glwe_keyswitch_parity, test_linear_transformation_powers_of_two_parity,
};
use poulpy_cpu_oracle::NTT4x30Oracle;
use poulpy_hal::{
    api::{
        ScratchOwnedAlloc, SvpApplyDftToDft, SvpPPolAlloc, SvpPPolPrepare, VecZnxBigBytesOf, VecZnxBigNormalize,
        VecZnxBigNormalizeTmpBytes, VecZnxDftApply, VecZnxDftAutomorphism, VecZnxDftAutomorphismAddWithPlanTmpBytes,
        VecZnxDftAutomorphismPlan, VecZnxDftBytesOf, VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VecZnxIdftNormalize,
        VecZnxIdftNormalizeTmpBytes, VmpApplyDftToDft, VmpApplyDftToDftTmpBytes, VmpPMatAlloc, VmpPMatPrepare,
        VmpPMatPrepareTmpBytes,
    },
    layouts::{
        Backend, ConjugateInvariant, MatZnx, MatZnxToBackendRef, Module, PrepareHint, Ring, ScalarZnx, ScratchArena,
        ScratchOwned, Standard, SvpPPolToBackendMut, SvpPPolToBackendRef, VecZnx, VecZnxBackendMut, VecZnxBig,
        VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxDft, VecZnxDftToBackendMut, VecZnxDftToBackendRef,
        VmpPMatToBackendMut, VmpPMatToBackendRef,
    },
    test_suite::{TestParams, scalar_znx_backend_ref, vec_znx_backend_mut, vec_znx_backend_ref},
};

type Gpu = crate::NTT4x30Gpu<super::Runtime>;
type Oracle = NTT4x30Oracle;

/// Mismatches the unmodified library already shows, by case prefix, with why:
/// printed as `PARITY_KNOWN`, not failed. Empty: the library this test was
/// written against passes every case.
const KNOWN: &[(&str, &str)] = &[];

/// Radix of the core cases: with at most eight products of `46`-bit digits per
/// coefficient at `2^17` terms (the conjugate-invariant ring at `2^16`), every
/// exact sum stays below `2^110`.
const CORE_BASE2K: usize = 46;

/// The operations the HAL cases call, on either backend.
trait Ops<B: Backend, Rg: Ring>:
    VecZnxDftBytesOf
    + VecZnxBigBytesOf
    + VecZnxDftApply<B, Rg>
    + VecZnxIdftApply<B, Rg>
    + VecZnxIdftApplyTmpBytes
    + VecZnxBigNormalize<B, Rg>
    + VecZnxBigNormalizeTmpBytes
    + VecZnxIdftNormalize<B, Rg>
    + VecZnxIdftNormalizeTmpBytes
    + SvpPPolAlloc<B>
    + SvpPPolPrepare<B, Rg>
    + SvpApplyDftToDft<B, Rg>
    + VmpPMatAlloc<B>
    + VmpPMatPrepare<B, Rg>
    + VmpPMatPrepareTmpBytes
    + VmpApplyDftToDft<B, Rg>
    + VmpApplyDftToDftTmpBytes
    + VecZnxDftAutomorphism<B, Rg>
    + VecZnxDftAutomorphismAddWithPlanTmpBytes
{
}

impl<B: Backend, Rg: Ring, M> Ops<B, Rg> for M where
    M: VecZnxDftBytesOf
        + VecZnxBigBytesOf
        + VecZnxDftApply<B, Rg>
        + VecZnxIdftApply<B, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigNormalize<B, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxIdftNormalize<B, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + SvpPPolAlloc<B>
        + SvpPPolPrepare<B, Rg>
        + SvpApplyDftToDft<B, Rg>
        + VmpPMatAlloc<B>
        + VmpPMatPrepare<B, Rg>
        + VmpPMatPrepareTmpBytes
        + VmpApplyDftToDft<B, Rg>
        + VmpApplyDftToDftTmpBytes
        + VecZnxDftAutomorphism<B, Rg>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes
{
}

/// A backend both sides of a case run on: coefficient words of 64 bits, big words of 128.
trait Side: Backend<ZnxWord = i64, BigWord = i128> {}

impl<B: Backend<ZnxWord = i64, BigWord = i128>> Side for B {}

fn ring<Rg: Ring>() -> &'static str {
    if Rg::CYCLOTOMIC_ORDER_FACTOR == ConjugateInvariant::CYCLOTOMIC_ORDER_FACTOR {
        "ci"
    } else {
        "std"
    }
}

/// FNV-1a, 64 bits.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// SplitMix64 seeded from a case's name: the same words on every run and on both backends.
struct Rng(u64);

impl Rng {
    fn new(label: &str) -> Self {
        Self(fnv1a(label.as_bytes()))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// `count` signed words of `bits` bits, uniform in `[-2^(bits - 1), 2^(bits - 1))`, as
    /// bytes. With `extremes`, eight coefficients of each limb spread over its degree `n` take
    /// the ends of the range and the values around zero.
    fn words(&mut self, count: usize, n: usize, bits: u32, extremes: bool) -> Vec<u8> {
        let max = if bits == 64 { i64::MAX } else { (1i64 << (bits - 1)) - 1 };
        let specials = [-max - 1, max, -1, 0, 1, -max, max - 1, 2];
        let spacing = (n / specials.len()).max(1);
        let mut bytes = Vec::with_capacity(count * 8);
        for i in 0..count {
            let j = i % n;
            let value = if extremes && j.is_multiple_of(spacing) && j / spacing < specials.len() {
                specials[j / spacing]
            } else {
                (self.next() as i64) >> (64 - bits)
            };
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

/// One output of a case, as the host reads it back.
struct Output {
    what: String,
    cols: usize,
    words: Words,
}

enum Words {
    Small(Vec<i64>),
    Big(Vec<i128>),
}

impl Output {
    /// The first `n * cols * size` coefficient words of `buf`.
    fn small<B: Backend>(what: impl Into<String>, buf: &B::OwnedBuf, n: usize, cols: usize, size: usize) -> Self {
        let words = B::to_host_bytes(buf)
            .chunks_exact(8)
            .take(n * cols * size)
            .map(|w| i64::from_le_bytes(w.try_into().unwrap()))
            .collect();
        Self {
            what: what.into(),
            cols,
            words: Words::Small(words),
        }
    }

    /// The first `n * cols * size` big words of `buf`.
    fn big<B: Backend>(what: impl Into<String>, buf: &B::OwnedBuf, n: usize, cols: usize, size: usize) -> Self {
        let words = B::to_host_bytes(buf)
            .chunks_exact(16)
            .take(n * cols * size)
            .map(|w| i128::from_le_bytes(w.try_into().unwrap()))
            .collect();
        Self {
            what: what.into(),
            cols,
            words: Words::Big(words),
        }
    }
}

/// The mismatches of the device's outputs against the oracle's: per output, how many words differ
/// and where the first one is, by limb, column and coefficient.
fn compare(case: &str, n: usize, want: &[Output], have: &[Output]) -> Vec<String> {
    let mut found = Vec::new();
    if want.len() != have.len() {
        found.push(format!("{case}: {} outputs, the oracle {}", have.len(), want.len()));
    }
    for (want, have) in want.iter().zip(have) {
        let what = format!("{case}: {}", want.what);
        match (&want.words, &have.words) {
            (Words::Small(w), Words::Small(h)) => differ(&mut found, &what, n, want.cols, w, h),
            (Words::Big(w), Words::Big(h)) => differ(&mut found, &what, n, want.cols, w, h),
            _ => found.push(format!("{what}: outputs of different kinds")),
        }
    }
    found
}

fn differ<T: PartialEq + std::fmt::Display>(found: &mut Vec<String>, what: &str, n: usize, cols: usize, want: &[T], have: &[T]) {
    if want.len() != have.len() {
        found.push(format!("{what}: {} words, the oracle {}", have.len(), want.len()));
        return;
    }
    let mut wrong = (0..want.len()).filter(|&i| want[i] != have[i]);
    if let Some(first) = wrong.next() {
        let count = 1 + wrong.count();
        let (limb, col, coeff) = (first / n / cols, first / n % cols, first % n);
        found.push(format!(
            "{what}: {count} of {} words differ, the first at limb {limb} column {col} coefficient {coeff}: device {}, oracle {}",
            want.len(),
            have[first],
            want[first]
        ));
    }
}

fn message(panic: &(dyn Any + Send)) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "a panic without a message".to_string())
}

/// Prints every mismatch and fails on any that [`KNOWN`] does not name.
fn conclude(test: &str, mut failures: Vec<String>) {
    failures.sort();
    let (known, new): (Vec<String>, Vec<String>) = failures
        .into_iter()
        .partition(|failure| KNOWN.iter().any(|(prefix, _)| failure.starts_with(prefix)));
    for failure in &known {
        println!("PARITY_KNOWN {failure}");
    }
    for failure in &new {
        println!("PARITY_FAIL {failure}");
    }
    assert!(
        new.is_empty(),
        "{test}: {} mismatches with the oracle, the PARITY_FAIL lines above",
        new.len()
    );
    println!("PARITY_OK {test} known={}", known.len());
}

type Job = Box<dyn FnOnce() + Send>;

/// The mismatches of every case and the time each side takes.
#[derive(Default)]
struct Report {
    failures: Mutex<Vec<String>>,
    device_nanos: AtomicU64,
    oracle_nanos: AtomicU64,
    cases: AtomicU64,
}

impl Report {
    fn fail(&self, failures: impl IntoIterator<Item = String>) {
        self.failures.lock().unwrap().extend(failures);
    }
}

/// Workers that run the oracle's side of the cases while the device runs the next ones.
struct Pool {
    sender: Option<mpsc::SyncSender<Job>>,
    workers: Vec<JoinHandle<()>>,
    report: Arc<Report>,
    start: Instant,
}

impl Pool {
    fn new() -> Self {
        let threads = std::env::var("NTT_PARITY_THREADS")
            .ok()
            .and_then(|threads| threads.parse().ok())
            .unwrap_or(16usize)
            .max(1);
        // A bounded queue: the device waits for a worker rather than hold the inputs of every case.
        let (sender, receiver) = mpsc::sync_channel::<Job>(threads);
        let receiver = Arc::new(Mutex::new(receiver));
        let workers = (0..threads)
            .map(|_| {
                let receiver = receiver.clone();
                std::thread::spawn(move || {
                    loop {
                        let job = receiver.lock().unwrap().recv();
                        match job {
                            Ok(job) => job(),
                            Err(_) => break,
                        }
                    }
                })
            })
            .collect();
        Self {
            sender: Some(sender),
            workers,
            report: Arc::new(Report::default()),
            start: Instant::now(),
        }
    }

    /// Runs `device` on this thread, then `oracle` on a worker with the inputs and what the device
    /// returned; a panic on either side is a mismatch of the case.
    fn case<I, T>(
        &self,
        case: String,
        inputs: I,
        device: impl FnOnce(&I) -> T,
        oracle: impl FnOnce(&I, T) -> Vec<String> + Send + 'static,
    ) where
        I: Send + 'static,
        T: Send + 'static,
    {
        let start = Instant::now();
        let have = catch_unwind(AssertUnwindSafe(|| device(&inputs)));
        self.report
            .device_nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.report.cases.fetch_add(1, Ordering::Relaxed);
        let have = match have {
            Ok(have) => have,
            Err(panic) => {
                self.report
                    .fail([format!("{case}: the device panicked: {}", message(&*panic))]);
                return;
            }
        };
        let report = self.report.clone();
        let job = move || {
            let start = Instant::now();
            let found = catch_unwind(AssertUnwindSafe(|| oracle(&inputs, have)));
            report
                .oracle_nanos
                .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            match found {
                Ok(found) => report.fail(found),
                Err(panic) => report.fail([format!("{case}: the oracle side panicked: {}", message(&*panic))]),
            }
        };
        self.sender.as_ref().unwrap().send(Box::new(job)).unwrap();
    }

    /// Waits for the workers, prints where the time went and every mismatch, and fails on any
    /// mismatch [`KNOWN`] does not name.
    fn finish(mut self, test: &str) {
        let tail = Instant::now();
        drop(self.sender.take());
        for worker in self.workers.drain(..) {
            worker.join().unwrap();
        }
        let seconds = |nanos: &AtomicU64| nanos.load(Ordering::Relaxed) as f64 * 1e-9;
        println!(
            "PARITY_TIME {test} wall={:.1}s device_thread={:.1}s oracle_cpu={:.1}s oracle_tail={:.1}s cases={}",
            self.start.elapsed().as_secs_f64(),
            seconds(&self.report.device_nanos),
            seconds(&self.report.oracle_nanos),
            tail.elapsed().as_secs_f64(),
            self.report.cases.load(Ordering::Relaxed)
        );
        conclude(test, std::mem::take(&mut *self.report.failures.lock().unwrap()));
    }
}

/// A transform-domain vector of zero bytes: a case's destinations start the same on both backends.
fn zero_dft<B: Backend, Rg: Ring>(module: &Module<B>, cols: usize, size: usize) -> VecZnxDft<B::OwnedBuf, B::DftWord, B, Rg>
where
    Module<B>: VecZnxDftBytesOf,
{
    let n = module.n();
    VecZnxDft::from_data(
        B::from_host_bytes(&vec![0u8; module.vec_znx_dft_bytes_of(n, cols, size)]),
        n,
        cols,
        size,
    )
}

/// A vector of arbitrary words, the same on both backends, so that what a call leaves alone is
/// compared too.
fn poisoned_vec<B: Side, Rg: Ring>(poison: &mut Rng, n: usize, cols: usize, size: usize) -> VecZnx<B::OwnedBuf, i64, Rg> {
    VecZnx::from_data(
        B::from_host_bytes(&poison.words(n * cols * size, n, 64, false)),
        n,
        cols,
        size,
    )
}

fn poisoned_big<B: Side, Rg: Ring>(
    module: &Module<B>,
    poison: &mut Rng,
    cols: usize,
    size: usize,
) -> VecZnxBig<B::OwnedBuf, i128, B, Rg>
where
    Module<B>: VecZnxBigBytesOf,
{
    let n = module.n();
    let mut bytes = poison.words(2 * n * cols * size, n, 64, false);
    bytes.resize(module.vec_znx_big_bytes_of(n, cols, size).max(bytes.len()), 0);
    VecZnxBig::from_data(B::from_host_bytes(&bytes), n, cols, size)
}

/// The inverse transform of every column of `dft` into poisoned big words.
fn inverse_outputs<B: Side, Rg: Ring>(
    module: &Module<B>,
    poison: &mut Rng,
    what: &str,
    dft: &VecZnxDft<B::OwnedBuf, B::DftWord, B, Rg>,
) -> Vec<Output>
where
    Module<B>: Ops<B, Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B>,
{
    let (n, cols, size) = (module.n(), dft.cols(), dft.size());
    let mut big = poisoned_big::<B, Rg>(module, poison, cols, size);
    let mut scratch = ScratchOwned::<B>::alloc(module.vec_znx_idft_apply_tmp_bytes());
    for col in 0..cols {
        module.vec_znx_idft_apply(
            &mut big.to_backend_mut(),
            col,
            &dft.to_backend_ref(),
            col,
            &mut scratch.arena(),
        );
    }
    vec![Output::big::<B>(what, &big.data, n, cols, size)]
}

/// One normalization of an inverse transform, by `vec_znx_big_normalize` and by
/// `vec_znx_idft_normalize`, the latter with the addend when `addend` is set.
#[derive(Clone, Copy, Debug)]
struct Rounding {
    res_base2k: usize,
    a_base2k: usize,
    res_offset: i64,
    res_size: usize,
    res_k: usize,
    addend: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Roundings {
    None,
    Plain,
    All,
}

impl Roundings {
    /// The normalizations of an inverse transform of `size` limbs.
    fn list(self, size: usize) -> Vec<Rounding> {
        let plain = Rounding {
            res_base2k: 50,
            a_base2k: 50,
            res_offset: 0,
            res_size: size,
            res_k: 50 * size,
            addend: false,
        };
        let narrow = size.saturating_sub(1).max(1);
        match self {
            Self::None => Vec::new(),
            Self::Plain => vec![plain],
            Self::All => vec![
                plain,
                // Another radix on each side, a destination one limb wider, a precision off its limbs.
                Rounding {
                    res_base2k: 52,
                    a_base2k: 40,
                    res_size: size + 1,
                    res_k: 52 * (size + 1) - 7,
                    addend: true,
                    ..plain
                },
                // A positive offset into a narrower destination.
                Rounding {
                    res_base2k: 40,
                    res_offset: 13,
                    res_size: narrow,
                    res_k: 40 * narrow,
                    ..plain
                },
                // Radices above the kernel's: the host stage, with a negative offset.
                Rounding {
                    res_base2k: 64,
                    a_base2k: 63,
                    res_offset: -5,
                    res_k: 64 * size - 1,
                    addend: true,
                    ..plain
                },
                // Other precisions, offsets and radices, in the kernel and in the host stage.
                Rounding {
                    res_k: 50 * size - 3,
                    addend: true,
                    ..plain
                },
                Rounding {
                    res_base2k: 52,
                    res_offset: 7,
                    res_k: 52 * size - 9,
                    ..plain
                },
                Rounding {
                    res_base2k: 64,
                    a_base2k: 62,
                    res_k: 64 * size,
                    addend: true,
                    ..plain
                },
                Rounding {
                    res_base2k: 63,
                    a_base2k: 70,
                    res_k: 63 * size,
                    ..plain
                },
            ],
        }
    }
}

/// Runs `call` into a poisoned destination of the limbs of `rounding` and reads it back.
fn rounded<B: Side, Rg: Ring>(
    module: &Module<B>,
    poison: &mut Rng,
    what: &str,
    rounding: &Rounding,
    scratch: &mut ScratchOwned<B>,
    call: impl FnOnce(&mut VecZnxBackendMut<'_, B, Rg>, &mut ScratchArena<'_, B>),
) -> Output
where
    Module<B>: Ops<B, Rg>,
{
    let n = module.n();
    let mut res = poisoned_vec::<B, Rg>(poison, n, 2, rounding.res_size);
    call(&mut vec_znx_backend_mut::<B, Rg>(&mut res), &mut scratch.arena());
    Output::small::<B>(format!("{what} res"), res.data(), n, 2, rounding.res_size)
}

/// A forward transform of the limbs `step` and `offset` select from `limbs` limbs into `size`
/// limbs, its inverse, and the normalizations of that inverse.
#[derive(Clone, Copy, Debug)]
struct Forward {
    limbs: usize,
    step: usize,
    offset: usize,
    size: usize,
    roundings: Roundings,
}

/// Every limb count at every degree, the long ones at `2^14` and `2^16`, and the selections of a
/// step and an offset into destinations wider and narrower than they are.
fn forward_cases(log_n: u32) -> Vec<Forward> {
    let long = log_n == 14 || log_n == 16;
    let mut limbs = vec![1, 3, 8];
    if long {
        limbs.extend([25, 32]);
    }
    let mut cases: Vec<Forward> = limbs
        .into_iter()
        .map(|limbs| Forward {
            limbs,
            step: 1,
            offset: 0,
            size: limbs,
            // Every normalization on eight limbs below `2^17`, and on 25 at `2^14`.
            roundings: if (limbs == 8 && log_n < 17) || (limbs == 25 && log_n == 14) {
                Roundings::All
            } else {
                Roundings::Plain
            },
        })
        .collect();
    cases.extend([
        Forward {
            limbs: 8,
            step: 2,
            offset: 1,
            size: 4,
            roundings: Roundings::Plain,
        },
        // Five selected limbs into seven: two zero limbs.
        Forward {
            limbs: 8,
            step: 1,
            offset: 3,
            size: 7,
            roundings: Roundings::Plain,
        },
        // Three selected limbs into two.
        Forward {
            limbs: 8,
            step: 3,
            offset: 0,
            size: 2,
            roundings: Roundings::None,
        },
    ]);
    if long {
        cases.push(Forward {
            limbs: 32,
            step: 1,
            offset: 0,
            size: 25,
            roundings: Roundings::Plain,
        });
    }
    cases
}

/// The transform words and the outputs of `case`: the source's column 1 into the destination's
/// column 0, its inverse into column 1 of the big words, and each normalization of that column, by
/// `vec_znx_big_normalize` and by `vec_znx_idft_normalize` on a fresh transform.
fn forward_case<B: Side, Rg: Ring>(
    module: &Module<B>,
    case: &Forward,
    label: &str,
    a: &[u8],
    addend: &[u8],
) -> (Vec<u8>, Vec<Output>)
where
    Module<B>: Ops<B, Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B>,
{
    let (n, size) = (module.n(), case.size);
    let mut poison = Rng::new(&format!("{label} poison"));
    let a = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(a), n, 2, case.limbs);
    let addend = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(addend), n, 2, size);
    let roundings = case.roundings.list(size);
    let mut bytes = module.vec_znx_idft_apply_tmp_bytes();
    for rounding in &roundings {
        bytes = bytes
            .max(module.vec_znx_big_normalize_tmp_bytes())
            .max(module.vec_znx_idft_normalize_tmp_bytes(rounding.res_size, size));
    }
    let mut scratch = ScratchOwned::<B>::alloc(bytes);
    let transform = || {
        let mut dft = zero_dft::<B, Rg>(module, 2, size);
        module.vec_znx_dft_apply(
            case.step,
            case.offset,
            &mut dft.to_backend_mut(),
            0,
            &vec_znx_backend_ref::<B, Rg>(&a),
            1,
        );
        dft
    };
    let dft = transform();
    let words = B::to_host_bytes(&dft.data);
    let mut big = poisoned_big::<B, Rg>(module, &mut poison, 2, size);
    module.vec_znx_idft_apply(&mut big.to_backend_mut(), 1, &dft.to_backend_ref(), 0, &mut scratch.arena());
    let mut out = vec![Output::big::<B>("idft", &big.data, n, 2, size)];
    let addend = vec_znx_backend_ref::<B, Rg>(&addend);
    for (index, rounding) in roundings.iter().enumerate() {
        out.push(rounded::<B, Rg>(
            module,
            &mut poison,
            &format!("big_normalize {index} {rounding:?}"),
            rounding,
            &mut scratch,
            |res, scratch| {
                module.vec_znx_big_normalize(
                    res,
                    rounding.res_base2k,
                    rounding.res_k,
                    rounding.res_offset,
                    0,
                    &big.to_backend_ref(),
                    rounding.a_base2k,
                    1,
                    scratch,
                )
            },
        ));
        let mut fresh = transform();
        out.push(rounded::<B, Rg>(
            module,
            &mut poison,
            &format!("idft_normalize {index} {rounding:?}"),
            rounding,
            &mut scratch,
            |res, scratch| {
                module.vec_znx_idft_normalize(
                    res,
                    rounding.res_base2k,
                    rounding.res_k,
                    rounding.res_offset,
                    0,
                    &mut fresh.to_backend_mut(),
                    0,
                    rounding.a_base2k,
                    rounding.addend.then_some((&addend, 1)),
                    scratch,
                )
            },
        ));
    }
    (words, out)
}

/// The forward cases of one ring at the degree of `gpu`.
fn transforms<Rg: Ring>(pool: &Pool, gpu: &Module<Gpu>, oracle: &Arc<Module<Oracle>>)
where
    Module<Gpu>: Ops<Gpu, Rg>,
    Module<Oracle>: Ops<Oracle, Rg>,
{
    let n = gpu.n();
    let log_n = n.ilog2();
    for case in forward_cases(log_n) {
        let label = format!(
            "transforms {} n=2^{log_n} limbs={} step={} offset={} size={}",
            ring::<Rg>(),
            case.limbs,
            case.step,
            case.offset,
            case.size
        );
        let mut rng = Rng::new(&label);
        let inputs = (
            rng.words(n * 2 * case.limbs, n, 64, true),
            rng.words(n * 2 * case.size, n, 62, false),
        );
        let (oracle, oracle_label) = (oracle.clone(), label.clone());
        pool.case(
            label.clone(),
            inputs,
            |(a, addend)| {
                let (words, have) = forward_case::<Gpu, Rg>(gpu, &case, &label, a, addend);
                println!("DFTWORDS {label} {:016x}", fnv1a(&words));
                have
            },
            move |(a, addend), have| {
                let (_, want) = forward_case::<Oracle, Rg>(&oracle, &case, &oracle_label, a, addend);
                compare(&oracle_label, n, &want, &have)
            },
        );
    }
}

/// `svp_apply_dft_to_dft` of a prepared scalar by the transform of `limbs` limbs into `size` limbs,
/// and its inverse.
fn svp_case<B: Side, Rg: Ring>(
    module: &Module<B>,
    label: &str,
    (limbs, size, hint): (usize, usize, PrepareHint),
    scalar: &[u8],
    b: &[u8],
) -> Vec<Output>
where
    Module<B>: Ops<B, Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B>,
{
    let n = module.n();
    let mut poison = Rng::new(&format!("{label} poison"));
    let scalar = ScalarZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(scalar), n, 2);
    let mut ppol = module.svp_ppol_alloc::<Rg>(n, 2, hint);
    module.svp_ppol_prepare(&mut ppol.to_backend_mut(), 1, &scalar_znx_backend_ref::<B, Rg>(&scalar), 0);
    let b = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(b), n, 2, limbs);
    let mut b_dft = zero_dft::<B, Rg>(module, 2, limbs);
    module.vec_znx_dft_apply(1, 0, &mut b_dft.to_backend_mut(), 1, &vec_znx_backend_ref::<B, Rg>(&b), 0);
    let mut res = zero_dft::<B, Rg>(module, 2, size);
    module.svp_apply_dft_to_dft(
        &mut res.to_backend_mut(),
        0,
        &ppol.to_backend_ref(),
        1,
        &b_dft.to_backend_ref(),
        1,
    );
    inverse_outputs::<B, Rg>(module, &mut poison, "svp idft", &res)
}

/// A product by a prepared matrix: its shape, the source's limbs, the destination's limbs, the
/// first matrix limb it reads and how the matrix is prepared.
#[derive(Clone, Copy, Debug)]
struct Vmp {
    rows: usize,
    cols_in: usize,
    cols_out: usize,
    size: usize,
    a_size: usize,
    res_size: usize,
    limb_offset: usize,
    hint: PrepareHint,
}

/// `vmp_apply_dft_to_dft` of the transform of `a` by the prepared `mat`, and its inverse.
fn vmp_case<B: Side, Rg: Ring>(module: &Module<B>, label: &str, v: &Vmp, mat: &[u8], a: &[u8]) -> Vec<Output>
where
    Module<B>: Ops<B, Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B>,
{
    let n = module.n();
    let mut poison = Rng::new(&format!("{label} poison"));
    let mut scratch = ScratchOwned::<B>::alloc(
        module
            .vmp_pmat_prepare_tmp_bytes(v.rows, v.cols_in, v.cols_out, v.size)
            .max(module.vmp_apply_dft_to_dft_tmp_bytes(v.res_size, v.a_size, v.rows, v.cols_in, v.cols_out, v.size)),
    );
    let mat = MatZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(mat), n, v.rows, v.cols_in, v.cols_out, v.size);
    let mut pmat = module.vmp_pmat_alloc::<Rg>(n, v.rows, v.cols_in, v.cols_out, v.size, v.hint);
    module.vmp_pmat_prepare(
        &mut pmat.to_backend_mut(),
        &MatZnxToBackendRef::<B, Rg>::to_backend_ref(&mat),
        &mut scratch.arena(),
    );
    let a = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(a), n, v.cols_in, v.a_size);
    let mut a_dft = zero_dft::<B, Rg>(module, v.cols_in, v.a_size);
    for col in 0..v.cols_in {
        module.vec_znx_dft_apply(1, 0, &mut a_dft.to_backend_mut(), col, &vec_znx_backend_ref::<B, Rg>(&a), col);
    }
    let mut res = zero_dft::<B, Rg>(module, v.cols_out, v.res_size);
    module.vmp_apply_dft_to_dft(
        &mut res.to_backend_mut(),
        &a_dft.to_backend_ref(),
        &pmat.to_backend_ref(),
        v.limb_offset,
        &mut scratch.arena(),
    );
    inverse_outputs::<B, Rg>(module, &mut poison, "vmp idft", &res)
}

/// The products of one ring at the degree of `gpu`. A scalar and a source of 48 bits give sums of
/// `2n` products below `2^(17 + 94) = 2^111` at `2^16`; matrices and sources of 46 bits, with at
/// most 25 rows of one column, sums below `2^(4.7 + 17 + 90) < 2^112`.
fn products<Rg: Ring>(pool: &Pool, gpu: &Module<Gpu>, oracle: &Arc<Module<Oracle>>)
where
    Module<Gpu>: Ops<Gpu, Rg>,
    Module<Oracle>: Ops<Oracle, Rg>,
{
    let n = gpu.n();
    let log_n = n.ilog2();
    let svps = [
        (1, 1, PrepareHint::Reuse),
        (8, 8, PrepareHint::Reuse),
        (8, 10, PrepareHint::OneShot),
        (25, 25, PrepareHint::Reuse),
    ];
    for shape in svps {
        let label = format!(
            "svp {} n=2^{log_n} limbs={} size={} hint={:?}",
            ring::<Rg>(),
            shape.0,
            shape.1,
            shape.2
        );
        let mut rng = Rng::new(&label);
        let inputs = (rng.words(n * 2, n, 48, true), rng.words(n * 2 * shape.0, n, 48, true));
        let (oracle, oracle_label) = (oracle.clone(), label.clone());
        pool.case(
            label.clone(),
            inputs,
            |(scalar, b)| svp_case::<Gpu, Rg>(gpu, &label, shape, scalar, b),
            move |(scalar, b), have| {
                compare(
                    &oracle_label,
                    n,
                    &svp_case::<Oracle, Rg>(&oracle, &oracle_label, shape, scalar, b),
                    &have,
                )
            },
        );
    }
    let vmp = |rows, cols_in, cols_out, size, a_size, res_size, limb_offset, hint| Vmp {
        rows,
        cols_in,
        cols_out,
        size,
        a_size,
        res_size,
        limb_offset,
        hint,
    };
    let vmps = [
        vmp(1, 1, 2, 1, 1, 1, 0, PrepareHint::Reuse),
        vmp(5, 2, 2, 6, 5, 6, 0, PrepareHint::Reuse),
        vmp(5, 2, 2, 6, 5, 6, 0, PrepareHint::OneShot),
        // A source longer than the rows, a destination narrower than the matrix, read from limb 2.
        vmp(8, 1, 2, 9, 12, 7, 2, PrepareHint::Reuse),
        // The same read, ending before the last limb of the matrix.
        vmp(8, 1, 2, 9, 12, 5, 2, PrepareHint::Reuse),
        vmp(25, 1, 2, 4, 25, 4, 0, PrepareHint::Reuse),
    ];
    for v in vmps {
        let label = format!("vmp {} n=2^{log_n} {v:?}", ring::<Rg>());
        let mut rng = Rng::new(&label);
        let inputs = (
            rng.words(n * v.rows * v.cols_in * v.cols_out * v.size, n, 46, true),
            rng.words(n * v.cols_in * v.a_size, n, 46, true),
        );
        let (oracle, oracle_label) = (oracle.clone(), label.clone());
        pool.case(
            label.clone(),
            inputs,
            |(mat, a)| vmp_case::<Gpu, Rg>(gpu, &label, &v, mat, a),
            move |(mat, a), have| {
                compare(
                    &oracle_label,
                    n,
                    &vmp_case::<Oracle, Rg>(&oracle, &oracle_label, &v, mat, a),
                    &have,
                )
            },
        );
    }
}

/// `vec_znx_dft_automorphism` by `p` of the transform of eight limbs into `size` limbs, or its
/// accumulating form on the transform of `b`, and its inverse.
fn automorphism_case<B: Side, Rg: Ring>(
    module: &Module<B>,
    label: &str,
    (p, size, add): (i64, usize, bool),
    a: &[u8],
    b: &[u8],
) -> Vec<Output>
where
    Module<B>: Ops<B, Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B>,
{
    let n = module.n();
    let mut poison = Rng::new(&format!("{label} poison"));
    let a = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(a), n, 2, 8);
    let mut a_dft = zero_dft::<B, Rg>(module, 2, 8);
    module.vec_znx_dft_apply(1, 0, &mut a_dft.to_backend_mut(), 1, &vec_znx_backend_ref::<B, Rg>(&a), 0);
    let mut res = zero_dft::<B, Rg>(module, 2, size);
    if add {
        let b = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(b), n, 1, size);
        module.vec_znx_dft_apply(1, 0, &mut res.to_backend_mut(), 0, &vec_znx_backend_ref::<B, Rg>(&b), 0);
        let plan = <Module<B> as VecZnxDftAutomorphismPlan<B, Rg>>::vec_znx_dft_automorphism_plan(module, n, p);
        let mut scratch = ScratchOwned::<B>::alloc(module.vec_znx_dft_automorphism_add_with_plan_tmp_bytes(size, 8));
        module.vec_znx_dft_automorphism_add_with_plan(
            &plan,
            &mut res.to_backend_mut(),
            0,
            &a_dft.to_backend_ref(),
            1,
            &mut scratch.arena(),
        );
    } else {
        module.vec_znx_dft_automorphism(p, &mut res.to_backend_mut(), 0, &a_dft.to_backend_ref(), 1);
    }
    inverse_outputs::<B, Rg>(module, &mut poison, "automorphism idft", &res)
}

/// The automorphisms of one ring at the degree of `gpu`: generators and their inverses, `-1`, a
/// high power of `5`, into destinations wider and narrower than the source, and accumulated.
fn automorphisms<Rg: Ring>(pool: &Pool, gpu: &Module<Gpu>, oracle: &Arc<Module<Oracle>>)
where
    Module<Gpu>: Ops<Gpu, Rg>,
    Module<Oracle>: Ops<Oracle, Rg>,
{
    let n = gpu.n();
    let log_n = n.ilog2();
    let order = Rg::CYCLOTOMIC_ORDER_FACTOR * n as i64;
    let power = (0..11).fold(1i64, |acc, _| acc * 5 % order);
    let shapes = [
        (5, 8, false),
        (-1, 8, false),
        (3, 8, false),
        (-5, 8, false),
        (power, 8, false),
        (order - 3, 6, false),
        (5, 10, false),
        (-1, 8, true),
        (power, 10, true),
    ];
    for shape in shapes {
        let label = format!(
            "automorphism {} n=2^{log_n} p={} size={} add={}",
            ring::<Rg>(),
            shape.0,
            shape.1,
            shape.2
        );
        let mut rng = Rng::new(&label);
        let inputs = (rng.words(n * 2 * 8, n, 63, true), rng.words(n * shape.1, n, 61, false));
        let (oracle, oracle_label) = (oracle.clone(), label.clone());
        pool.case(
            label.clone(),
            inputs,
            |(a, b)| automorphism_case::<Gpu, Rg>(gpu, &label, shape, a, b),
            move |(a, b), have| {
                compare(
                    &oracle_label,
                    n,
                    &automorphism_case::<Oracle, Rg>(&oracle, &oracle_label, shape, a, b),
                    &have,
                )
            },
        );
    }
}

/// The degrees of a test, from the variable `var` (comma-separated) or `default`, largest first:
/// the oracle's longest cases start first.
fn degrees(var: &str, default: &[u32]) -> Vec<u32> {
    let mut log_ns: Vec<u32> = std::env::var(var)
        .ok()
        .map(|list| list.split(',').filter_map(|log_n| log_n.trim().parse().ok()).collect())
        .unwrap_or_else(|| default.to_vec());
    log_ns.sort_unstable_by(|a, b| b.cmp(a));
    log_ns
}

/// Both rings of `each` at every degree of `log_ns`, the device module shared by the rings.
fn run(test: &str, log_ns: &[u32], each: impl Fn(&Pool, &Module<Gpu>, &Arc<Module<Oracle>>, bool)) {
    let pool = Pool::new();
    for &log_n in log_ns {
        let gpu = Module::<Gpu>::new(1 << log_n);
        let oracle = Arc::new(Module::<Oracle>::new(1 << log_n));
        each(&pool, &gpu, &oracle, false);
        each(&pool, &gpu, &oracle, true);
    }
    pool.finish(test);
}

/// Forward and inverse transforms, `vec_znx_big_normalize` and `vec_znx_idft_normalize`.
#[test]
#[ignore = "oracle parity, minutes of CPU; see the module docs"]
fn ntt_parity_transforms() {
    run(
        "ntt_parity_transforms",
        &degrees("NTT_PARITY_LOGN", &[6, 10, 12, 13, 14, 15, 16, 17]),
        |pool, gpu, oracle, ci| {
            if ci {
                transforms::<ConjugateInvariant>(pool, gpu, oracle)
            } else {
                transforms::<Standard>(pool, gpu, oracle)
            }
        },
    );
}

/// `svp_apply_dft_to_dft` and `vmp_apply_dft_to_dft`.
#[test]
#[ignore = "oracle parity, minutes of CPU; see the module docs"]
fn ntt_parity_products() {
    run(
        "ntt_parity_products",
        &degrees("NTT_PARITY_LOGN", &[12, 14, 16]),
        |pool, gpu, oracle, ci| {
            if ci {
                products::<ConjugateInvariant>(pool, gpu, oracle)
            } else {
                products::<Standard>(pool, gpu, oracle)
            }
        },
    );
}

/// `vec_znx_dft_automorphism` and its accumulating form.
#[test]
#[ignore = "oracle parity, minutes of CPU; see the module docs"]
fn ntt_parity_automorphism() {
    run(
        "ntt_parity_automorphism",
        &degrees("NTT_PARITY_LOGN", &[12, 16]),
        |pool, gpu, oracle, ci| {
            if ci {
                automorphisms::<ConjugateInvariant>(pool, gpu, oracle)
            } else {
                automorphisms::<Standard>(pool, gpu, oracle)
            }
        },
    );
}

/// Limbs of the ciphertexts of the cases at one to three key rows: keys whose digit size covers
/// the whole ciphertext, or half or a third of it, the shapes of the key switches that maximize
/// the digit size.
const ROWS_LIMBS: u32 = 24;

/// Digit sizes of one, two and three key rows over [`ROWS_LIMBS`] limbs.
const ROWS_DSIZES: [u32; 3] = [24, 12, 8];

/// Digit sizes of one and two key rows whose keys have no guard digit, only two limbs past
/// [`ROWS_LIMBS`]: a product as wide as such a key ends on limbs where the digits drop out one by
/// one (the digit masks of the product kernels), which a key with a guard digit never reaches.
/// Such a key covers no input of [`ROWS_LIMBS`] limbs for a key switch (`max_input_k`), so only
/// the product step takes it.
const ROWS_UNGUARDED_DSIZES: [u32; 2] = [24, 12];

/// A switching key of rank 1 and digit size `dsize` for ciphertexts of [`ROWS_LIMBS`] limbs at
/// [`CORE_BASE2K`]: laid out as the benchmarks lay one out, with one digit of guard, or, without
/// `guard`, with two limbs past the digits.
fn rows_key_layout(n: usize, dsize: u32, guard: bool) -> poulpy_core::layouts::GGLWELayout {
    use poulpy_core::layouts::{Base2K, Degree, Dnum, GGLWELayout, Rank, TorusPrecision, k_digit_of};
    let base2k = CORE_BASE2K as u32;
    let (dnum, k_aux) = if guard {
        poulpy_bench::core::params::switching_key_dnum_k_aux(ROWS_LIMBS * base2k, base2k, dsize)
    } else {
        (ROWS_LIMBS / dsize, 2 * base2k)
    };
    GGLWELayout {
        n: Degree(n as u32),
        base2k: Base2K(base2k),
        k_aux: TorusPrecision(k_aux),
        rank_in: Rank(1),
        rank_out: Rank(1),
        dnum: Dnum(dnum),
        k_digit: k_digit_of(base2k, dsize),
        k_offset: TorusPrecision(0),
        stride: 1,
    }
}

type Prepared<B, Rg> = poulpy_core::layouts::prepared::GGLWEPrepared<<B as Backend>::OwnedBuf, B, Rg>;

type Glwe<B, Rg> = poulpy_core::layouts::GLWE<<B as Backend>::OwnedBuf, i64, Rg>;

/// `glwe_keyswitch` of `a` by `key` into a fresh ciphertext of `res_infos`.
fn rows_keyswitch<B: Backend<ZnxWord = i64>, Rg: Ring>(
    module: &Module<B>,
    res_infos: &poulpy_core::layouts::GLWELayout,
    a: &Glwe<B, Rg>,
    key: &Prepared<B, Rg>,
    key_infos: &poulpy_core::layouts::GGLWELayout,
) -> Glwe<B, Rg>
where
    Module<B>: poulpy_core::GLWEKeyswitch<B, Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B> + poulpy_hal::api::ScratchOwnedBorrow<B>,
{
    use poulpy_core::{
        GLWEKeyswitch,
        layouts::{GLWEAlloc, prepared::GGLWEPreparedToBackendRef},
    };
    use poulpy_hal::api::ScratchOwnedBorrow;
    let mut res = module.glwe_alloc_from_infos::<_, Rg>(res_infos);
    module.glwe_keyswitch(
        &mut res,
        a,
        &key.to_backend_ref(),
        &mut ScratchOwned::<B>::alloc(module.glwe_keyswitch_tmp_bytes(res_infos, a, key_infos)).borrow(),
    );
    res
}

/// The fused product step of `sources` sources of [`ROWS_LIMBS`] limbs (coefficient words, source
/// `i` in column `i`) against `key`, into products of `res_size` limbs normalized with the body of
/// column `i` of `bodies` on column 0: `gglwe_products_idft_normalize` with the sources, and the
/// products, side by side in one allocation as its batched launch takes them; one source takes
/// `gglwe_product_idft_normalize` with the addends `addends`, of `addend_sizes` limbs, on its two
/// columns.
#[allow(clippy::too_many_arguments)]
fn rows_step<B: Side + poulpy_core::oep::GGLWEProductDigitsStridedImpl<Rg>, Rg: Ring>(
    module: &Module<B>,
    key: &Prepared<B, Rg>,
    sources: usize,
    res_size: usize,
    a: &[u8],
    bodies: &[u8],
    addends: &[u8],
    addend_sizes: [usize; 2],
) -> Vec<Output>
where
    Module<B>: Ops<B, Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B>,
{
    use poulpy_core::layouts::prepared::GGLWEPreparedToBackendRef;
    use poulpy_hal::api::ScratchArenaTakeVecZnxDft;
    let (n, a_size, base2k) = (module.n(), ROWS_LIMBS as usize, CORE_BASE2K);
    let mut poison = Rng::new(&format!("rows step {sources} {res_size} poison"));
    let coefficients = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(a), n, sources, a_size);
    let bodies = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(bodies), n, sources, a_size);
    let addend_size = addend_sizes[0].max(addend_sizes[1]);
    let addend_coefficients = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(addends), n, 2, addend_size);
    // Column `c` of the coefficients over its first `addend_sizes[c]` limbs.
    let mut addends = addend_sizes.map(|size| zero_dft::<B, Rg>(module, 1, size));
    for (col, addend) in addends.iter_mut().enumerate() {
        module.vec_znx_dft_apply(
            1,
            0,
            &mut addend.to_backend_mut(),
            0,
            &vec_znx_backend_ref::<B, Rg>(&addend_coefficients),
            col,
        );
    }
    let mut res: Vec<VecZnx<B::OwnedBuf, i64, Rg>> = (0..sources)
        .map(|_| poisoned_vec::<B, Rg>(&mut poison, n, 2, res_size))
        .collect();
    let work = B::gglwe_product_idft_normalize_tmp_bytes(module, res_size, res_size, a_size, key);
    let block = |cols, size| module.vec_znx_dft_bytes_of(n, cols, size) + 4096;
    let mut scratch = ScratchOwned::<B>::alloc(sources * (block(1, a_size) + block(2, res_size)) + work + 4096);
    let (mut a_dft, arena) = scratch.arena().take_vec_znx_dft_slice_scratch::<Rg>(n, sources, 1, a_size);
    let (res_dft, mut arena) = arena.take_vec_znx_dft_slice_scratch::<Rg>(n, sources, 2, res_size);
    for (i, a_dft) in a_dft.iter_mut().enumerate() {
        module.vec_znx_dft_apply(
            1,
            0,
            &mut a_dft.to_backend_mut(),
            0,
            &vec_znx_backend_ref::<B, Rg>(&coefficients),
            i,
        );
    }
    let a_dft: Vec<poulpy_hal::layouts::VecZnxDftBackendRef<'_, B, Rg>> =
        a_dft.iter().map(|a_dft| a_dft.to_backend_ref()).collect();
    let mut res_dft: Vec<_> = res_dft.into_iter().map(|res_dft| res_dft.into_inner()).collect();
    let body = vec_znx_backend_ref::<B, Rg>(&bodies);
    let res_k = res_size * base2k;
    {
        let mut res: Vec<VecZnxBackendMut<'_, B, Rg>> = res.iter_mut().map(|res| vec_znx_backend_mut::<B, Rg>(res)).collect();
        if sources == 1 {
            let parts = [addends[0].to_backend_ref(), addends[1].to_backend_ref()];
            B::gglwe_product_idft_normalize(
                module,
                &mut res[0],
                base2k,
                res_k,
                0,
                &mut res_dft[0],
                &a_dft[0],
                &key.to_backend_ref(),
                1,
                &[Some((&parts[0], 0)), Some((&parts[1], 0))],
                Some((&body, 0)),
                base2k,
                &mut arena,
            );
        } else {
            let body: Vec<_> = (0..sources).map(|i| Some((&body, i))).collect();
            B::gglwe_products_idft_normalize(
                module,
                &mut res,
                base2k,
                res_k,
                0,
                &mut res_dft,
                &a_dft,
                &key.to_backend_ref(),
                1,
                &[],
                &body,
                base2k,
                &mut arena,
            );
        }
    }
    res.iter()
        .enumerate()
        .map(|(i, res)| Output::small::<B>(format!("source {i} res"), res.data(), n, 2, res_size))
        .collect()
}

/// One step of [`rows_step`]: its label, sources, product limbs, inputs and addend limbs.
type RowsStep = (String, usize, usize, Vec<u8>, Vec<u8>, Vec<u8>, [usize; 2]);

/// The cases at one to three key rows of one ring at the degree of `gpu`, for every digit size of
/// [`ROWS_DSIZES`]: the key switch of a ciphertext of [`ROWS_LIMBS`] limbs into its own layout and
/// into one a limb wider, and the fused product step of one source with addends and of several
/// sources in one launch, into products two limbs wider than the source and one narrower; and for
/// the keys without a guard digit of [`ROWS_UNGUARDED_DSIZES`], the steps into products as wide as
/// the key. Each of them must take the fused product launch of its source count. The device runs
/// on this thread, the oracle on a thread per key. At `2^16`, one destination of each and one or
/// two sources only. Returns the mismatches.
fn rows_suite<Rg: Ring>(oracle: &Module<Oracle>, gpu: &Module<Gpu>) -> Vec<String>
where
    Module<Oracle>: Ops<Oracle, Rg>
        + poulpy_core::GLWEKeyswitch<Oracle, Rg>
        + poulpy_core::api::GGLWEPreparedFactory<Oracle, Rg>
        + poulpy_core::GLWEFill<Oracle, Rg>,
    Module<Gpu>: Ops<Gpu, Rg> + poulpy_core::GLWEKeyswitch<Gpu, Rg> + poulpy_core::api::GGLWEPreparedFactory<Gpu, Rg>,
    Oracle: poulpy_core::oep::GGLWEProductDigitsStridedImpl<Rg>,
{
    use poulpy_core::{
        GLWEFill,
        api::{GGLWEPreparedFactory, TransferInto},
        layouts::{Base2K, Degree, GGLWEAlloc, GGLWEInfos, GLWEAlloc, GLWELayout, LWEInfos, Rank, TorusPrecision},
        test_suite::keys::fill_by_digit,
    };
    use poulpy_hal::{api::ScratchOwnedBorrow, source::Source};
    let n = gpu.n();
    let log_n = n.ilog2();
    let a_size = ROWS_LIMBS as usize;
    let base2k = CORE_BASE2K as u32;
    let every = log_n < 16;
    let a_infos = GLWELayout {
        n: Degree(n as u32),
        base2k: Base2K(base2k),
        k: TorusPrecision(ROWS_LIMBS * base2k),
        rank: Rank(1),
    };
    let keys = ROWS_DSIZES
        .map(|dsize| (dsize, true))
        .into_iter()
        .chain(ROWS_UNGUARDED_DSIZES.map(|dsize| (dsize, false)));
    let counts: &[usize] = if every { &[1, 2, 3, 4] } else { &[1, 2] };
    let mut failures = Vec::new();
    std::thread::scope(|scope| {
        let mut pending = Vec::new();
        for (dsize, guard) in keys {
            let key_infos = rows_key_layout(n, dsize, guard);
            let widths: &[u32] = match (guard, every) {
                (true, true) => &[ROWS_LIMBS, ROWS_LIMBS + 1],
                (true, false) => &[ROWS_LIMBS],
                (false, _) => &[],
            };
            let res_layouts: Vec<GLWELayout> = widths
                .iter()
                .map(|&limbs| GLWELayout {
                    k: TorusPrecision(limbs * base2k),
                    ..a_infos
                })
                .collect();
            let mut source = Source::new([dsize as u8 | (u8::from(!guard) << 7); 32]);
            let mut coefficients = oracle.gglwe_alloc_from_infos::<_, Rg>(&key_infos);
            fill_by_digit::<Oracle, _, Rg>(oracle, &mut coefficients, 1, &mut source);
            let mut moved = gpu.gglwe_alloc_from_infos::<_, Rg>(&key_infos);
            coefficients.transfer_into(&mut moved);
            let mut key = gpu.gglwe_prepared_alloc_from_infos(&key_infos);
            gpu.gglwe_prepare(
                &mut key,
                &moved,
                &mut ScratchOwned::<Gpu>::alloc(gpu.gglwe_prepare_tmp_bytes(&key_infos)).borrow(),
            );
            let shape = format!("dsize={dsize} key_size={}", key.size());
            let mut a = oracle.glwe_alloc_from_infos::<_, Rg>(&a_infos);
            oracle.glwe_fill_from_source(&mut a, &mut source);
            let mut a_gpu = gpu.glwe_alloc_from_infos::<_, Rg>(&a_infos);
            a.transfer_into(&mut a_gpu);
            let mut steps: Vec<RowsStep> = Vec::new();
            for &sources in counts {
                let res_sizes = [(a_size + 2).min(key.size()), a_size - 1];
                for &res_size in &res_sizes[..if every { 2 } else { 1 }] {
                    let label = format!(
                        "rows step {} n=2^{log_n} {shape} sources={sources} res_size={res_size}",
                        ring::<Rg>()
                    );
                    let mut rng = Rng::new(&label);
                    let addend_sizes = [res_size, res_size.saturating_sub(5).max(1)];
                    let a = rng.words(n * sources * a_size, n, base2k, true);
                    let bodies = rng.words(n * sources * a_size, n, base2k, true);
                    let addends = rng.words(n * 2 * res_size, n, base2k, true);
                    steps.push((label, sources, res_size, a, bodies, addends, addend_sizes));
                }
            }
            let rows = key_infos.dnum().0;
            let (layouts, step_inputs) = (res_layouts.clone(), steps.clone());
            let wanted = scope.spawn(move || {
                let mut prepared = oracle.gglwe_prepared_alloc_from_infos(&key_infos);
                oracle.gglwe_prepare(
                    &mut prepared,
                    &coefficients,
                    &mut ScratchOwned::<Oracle>::alloc(oracle.gglwe_prepare_tmp_bytes(&key_infos)).borrow(),
                );
                let switched: Vec<Glwe<Oracle, Rg>> = layouts
                    .iter()
                    .map(|res_infos| rows_keyswitch::<Oracle, Rg>(oracle, res_infos, &a, &prepared, &key_infos))
                    .collect();
                let stepped: Vec<Vec<Output>> = step_inputs
                    .iter()
                    .map(|(_, sources, res_size, a, bodies, addends, addend_sizes)| {
                        rows_step::<Oracle, Rg>(oracle, &prepared, *sources, *res_size, a, bodies, addends, *addend_sizes)
                    })
                    .collect();
                (switched, stepped)
            });
            // The label of the fused product launch, by source count: a case that takes another
            // path tests the reference body in place of the kernel.
            let fused = |sources: usize| {
                let label = if sources > 1 {
                    "vmp.digit_products_inverse"
                } else {
                    "vmp.digit_product_inverse"
                };
                crate::launch_breakdown().iter().any(|kernel| kernel.label == label)
            };
            let mut switched = Vec::new();
            for res_infos in &res_layouts {
                crate::reset_launch_counters();
                let res = rows_keyswitch::<Gpu, Rg>(gpu, res_infos, &a_gpu, &key, &key_infos);
                if !fused(1) {
                    failures.push(format!(
                        "glwe_keyswitch {} n=2^{log_n} {shape} res_k={}: the device did not take the fused product",
                        ring::<Rg>(),
                        res_infos.k.0
                    ));
                }
                let mut host = oracle.glwe_alloc_from_infos::<_, Rg>(res_infos);
                res.transfer_into(&mut host);
                switched.push(host);
            }
            let mut stepped = Vec::new();
            for (label, sources, res_size, a, bodies, addends, addend_sizes) in &steps {
                crate::reset_launch_counters();
                stepped.push(rows_step::<Gpu, Rg>(
                    gpu,
                    &key,
                    *sources,
                    *res_size,
                    a,
                    bodies,
                    addends,
                    *addend_sizes,
                ));
                if !fused(*sources) {
                    failures.push(format!(
                        "{label}: the device did not take the fused launch of its source count"
                    ));
                }
            }
            pending.push((shape, rows, res_layouts, steps, switched, stepped, wanted));
        }
        for (shape, rows, res_layouts, steps, switched, stepped, wanted) in pending {
            let (want_switched, want_stepped) = match wanted.join() {
                Ok(wanted) => wanted,
                Err(panic) => {
                    failures.push(format!("rows {shape}: the oracle side panicked: {}", message(&*panic)));
                    continue;
                }
            };
            for ((res_infos, want), have) in res_layouts.iter().zip(&want_switched).zip(&switched) {
                if want != have {
                    failures.push(format!(
                        "glwe_keyswitch {} n=2^{log_n} at {rows} rows: {shape} limbs={ROWS_LIMBS} res_k={}",
                        ring::<Rg>(),
                        res_infos.k.0
                    ));
                }
            }
            for ((step, want), have) in steps.iter().zip(&want_stepped).zip(&stepped) {
                failures.extend(compare(&step.0, n, want, have));
            }
        }
    });
    failures
}

/// What a case of [`boot_suite`] runs: the key switch with its addends and the first inverse
/// launch fused, `gglwe_product_idft_normalize`, read in coefficients; or the product step
/// through an automorphism added to its destination, `gglwe_product_fused`, read through the
/// inverse transform.
#[derive(Clone, Copy, Debug)]
enum BootKind {
    Switch,
    Step,
}

/// A product shape of [`boot_suite`]: `(digit size, rows, key limbs, source limbs, result limbs,
/// addend limbs of output columns 0 and 1, kind)`.
type BootShape = (u32, u32, u32, usize, usize, [usize; 2], BootKind);

/// The product shapes of one bootstrap of the `n16_d35_k733_p20_s2c` preset (n = 2^16, base2k
/// 53, product_limbs 3) at the radix of the core cases. The relinearizations of EvalMod take
/// two addends (sources of 24 down to 17 limbs); the baby steps of the transforms none, from 3
/// and 2 limbs (S2C) and from 26 and 25 (C2S); the giant steps one addend and an automorphism.
/// The shapes fall on both sides of the bound of the key loads (`Walk::bounded`): result limbs
/// plus the digit size minus one below the key limbs, or not. The three of 17 key limbs are those
/// of the `n15_d35_k180_p18_c2s` preset: keys of many rows and one or two limbs per digit, one of
/// them with the addends no bootstrap gives it. The last four are of no bootstrap: an addend on one
/// output column only, and results as wide as the key, whose last limbs lose digits one by one.
const BOOT_CASES: [BootShape; 22] = [
    (8, 3, 33, 24, 26, [24, 24], BootKind::Switch),
    (8, 3, 33, 22, 24, [22, 22], BootKind::Switch),
    (8, 3, 33, 22, 24, [24, 19], BootKind::Switch),
    (8, 3, 33, 17, 19, [17, 17], BootKind::Switch),
    (8, 3, 33, 3, 5, [0, 0], BootKind::Switch),
    (5, 5, 31, 25, 27, [0, 0], BootKind::Switch),
    (5, 5, 31, 3, 5, [0, 0], BootKind::Switch),
    (4, 7, 33, 26, 28, [0, 0], BootKind::Switch),
    (4, 7, 33, 2, 4, [0, 0], BootKind::Switch),
    (2, 1, 5, 2, 4, [0, 0], BootKind::Switch),
    (8, 3, 33, 3, 5, [3, 0], BootKind::Step),
    (8, 3, 33, 25, 27, [25, 0], BootKind::Step),
    (5, 5, 31, 2, 4, [2, 0], BootKind::Step),
    (5, 5, 31, 26, 28, [26, 0], BootKind::Step),
    (2, 1, 5, 3, 5, [3, 0], BootKind::Step),
    (1, 15, 17, 15, 17, [0, 0], BootKind::Switch),
    (1, 15, 17, 14, 16, [14, 14], BootKind::Switch),
    (2, 7, 17, 15, 17, [15, 0], BootKind::Step),
    (8, 3, 33, 17, 19, [17, 0], BootKind::Switch),
    (8, 3, 33, 17, 19, [0, 17], BootKind::Switch),
    (8, 3, 27, 24, 27, [0, 0], BootKind::Switch),
    (8, 3, 33, 25, 33, [25, 0], BootKind::Step),
];

/// Galois element of the automorphism of the [`BootKind::Step`] cases.
const BOOT_GALOIS: i64 = 5;

/// A switching key of rank 1, `rows` digits of `dsize` limbs and `key_limbs` limbs at
/// [`CORE_BASE2K`].
fn boot_key_layout(n: usize, dsize: u32, rows: u32, key_limbs: u32) -> poulpy_core::layouts::GGLWELayout {
    use poulpy_core::layouts::{Base2K, Degree, Dnum, GGLWELayout, Rank, TorusPrecision, k_digit_of};
    let base2k = CORE_BASE2K as u32;
    GGLWELayout {
        n: Degree(n as u32),
        base2k: Base2K(base2k),
        k_aux: TorusPrecision((key_limbs - rows * dsize) * base2k),
        rank_in: Rank(1),
        rank_out: Rank(1),
        dnum: Dnum(rows),
        k_digit: k_digit_of(base2k, dsize),
        k_offset: TorusPrecision(0),
        stride: 1,
    }
}

/// The inputs of one case of [`boot_suite`]: its label, kind, source and result limbs, the
/// source, the body or prior destination, the addends and their limbs.
type BootCase = (String, BootKind, usize, usize, Vec<u8>, Vec<u8>, Vec<u8>, [usize; 2]);

/// One case of [`boot_suite`] against `key`: the source `a` of `a_size` limbs (coefficient
/// words), the addends of `addend_sizes` limbs (an absent one of zero), column `c` of `addends`.
/// A switch normalizes into `res_size` limbs with the body `extra` on column 0; a step adds the
/// product, of `res_size` limbs, to the transform of `extra`, two columns of `res_size` limbs.
#[allow(clippy::too_many_arguments)]
fn boot_case<B: Side + poulpy_core::oep::GGLWEProductDigitsStridedImpl<Rg>, Rg: Ring>(
    module: &Module<B>,
    key: &Prepared<B, Rg>,
    kind: BootKind,
    a_size: usize,
    res_size: usize,
    a: &[u8],
    extra: &[u8],
    addends: &[u8],
    addend_sizes: [usize; 2],
) -> Vec<Output>
where
    Module<B>: Ops<B, Rg>,
    ScratchOwned<B>: ScratchOwnedAlloc<B>,
{
    use poulpy_core::layouts::prepared::GGLWEPreparedToBackendRef;
    let (n, base2k) = (module.n(), CORE_BASE2K);
    let mut poison = Rng::new(&format!("boot {kind:?} {a_size} {res_size} poison"));
    let coefficients = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(a), n, 1, a_size);
    let addend_size = addend_sizes[0].max(addend_sizes[1]).max(1);
    let addend_coefficients = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(addends), n, 2, addend_size);
    let transformed = |source: &VecZnx<B::OwnedBuf, i64, Rg>, col: usize, cols: usize, size: usize| {
        let mut dft = zero_dft::<B, Rg>(module, cols, size);
        for c in 0..cols {
            module.vec_znx_dft_apply(
                1,
                0,
                &mut dft.to_backend_mut(),
                c,
                &vec_znx_backend_ref::<B, Rg>(source),
                col + c,
            );
        }
        dft
    };
    let a_dft = transformed(&coefficients, 0, 1, a_size);
    let parts: Vec<Option<_>> = (0..2)
        .map(|col| (addend_sizes[col] > 0).then(|| transformed(&addend_coefficients, col, 1, addend_sizes[col])))
        .collect();
    let views: Vec<Option<_>> = parts
        .iter()
        .map(|part| part.as_ref().map(|part| part.to_backend_ref()))
        .collect();
    let terms: Vec<Option<(&poulpy_hal::layouts::VecZnxDftBackendRef<'_, B, Rg>, usize)>> =
        views.iter().map(|view| view.as_ref().map(|view| (view, 0))).collect();
    match kind {
        BootKind::Switch => {
            let body = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(extra), n, 1, a_size);
            let mut res = poisoned_vec::<B, Rg>(&mut poison, n, 2, res_size);
            let mut res_dft = zero_dft::<B, Rg>(module, 2, res_size);
            let work = B::gglwe_product_idft_normalize_tmp_bytes(module, res_size, res_size, a_size, key);
            let mut scratch = ScratchOwned::<B>::alloc(work + 4096);
            B::gglwe_product_idft_normalize(
                module,
                &mut vec_znx_backend_mut::<B, Rg>(&mut res),
                base2k,
                res_size * base2k,
                0,
                &mut res_dft.to_backend_mut(),
                &a_dft.to_backend_ref(),
                &key.to_backend_ref(),
                1,
                &terms,
                Some((&vec_znx_backend_ref::<B, Rg>(&body), 0)),
                base2k,
                &mut scratch.arena(),
            );
            vec![Output::small::<B>("res", res.data(), n, 2, res_size)]
        }
        BootKind::Step => {
            let prior = VecZnx::<B::OwnedBuf, i64, Rg>::from_data(B::from_host_bytes(extra), n, 2, res_size);
            let mut res_dft = transformed(&prior, 0, 2, res_size);
            let work = B::gglwe_product_fused_tmp_bytes(module, res_size, res_size, a_size, key);
            let mut scratch = ScratchOwned::<B>::alloc(work + 4096);
            B::gglwe_product_fused(
                module,
                &mut res_dft.to_backend_mut(),
                res_size,
                &a_dft.to_backend_ref(),
                &key.to_backend_ref(),
                1,
                &terms,
                BOOT_GALOIS,
                true,
                &mut scratch.arena(),
            );
            inverse_outputs::<B, Rg>(module, &mut poison, "res", &res_dft)
        }
    }
}

/// The product shapes of a bootstrap ([`BOOT_CASES`]) of one ring at the degree of `gpu`: each
/// case must take the launch of the walk it tests, the fused product or the plain one through
/// an automorphism. The device runs on this thread, the oracle on a thread per key. Returns the
/// mismatches.
fn boot_suite<Rg: Ring>(oracle: &Module<Oracle>, gpu: &Module<Gpu>) -> Vec<String>
where
    Module<Oracle>: Ops<Oracle, Rg> + poulpy_core::api::GGLWEPreparedFactory<Oracle, Rg> + poulpy_core::GLWEFill<Oracle, Rg>,
    Module<Gpu>: Ops<Gpu, Rg> + poulpy_core::api::GGLWEPreparedFactory<Gpu, Rg>,
    Oracle: poulpy_core::oep::GGLWEProductDigitsStridedImpl<Rg>,
{
    use poulpy_core::{
        api::{GGLWEPreparedFactory, TransferInto},
        layouts::{GGLWEAlloc, GGLWEInfos, LWEInfos},
        test_suite::keys::fill_by_digit,
    };
    use poulpy_hal::{api::ScratchOwnedBorrow, source::Source};
    let n = gpu.n();
    let log_n = n.ilog2();
    let base2k = CORE_BASE2K as u32;
    let mut keys: Vec<(u32, u32, u32)> = Vec::new();
    for &(dsize, rows, key_limbs, ..) in &BOOT_CASES {
        if !keys.contains(&(dsize, rows, key_limbs)) {
            keys.push((dsize, rows, key_limbs));
        }
    }
    let mut failures = Vec::new();
    std::thread::scope(|scope| {
        let mut pending = Vec::new();
        for (dsize, rows, key_limbs) in keys {
            let key_infos = boot_key_layout(n, dsize, rows, key_limbs);
            let mut source = Source::new([dsize as u8 ^ (rows as u8) << 4 ^ 0x5a; 32]);
            let mut coefficients = oracle.gglwe_alloc_from_infos::<_, Rg>(&key_infos);
            fill_by_digit::<Oracle, _, Rg>(oracle, &mut coefficients, 1, &mut source);
            let mut moved = gpu.gglwe_alloc_from_infos::<_, Rg>(&key_infos);
            coefficients.transfer_into(&mut moved);
            let mut key = gpu.gglwe_prepared_alloc_from_infos(&key_infos);
            gpu.gglwe_prepare(
                &mut key,
                &moved,
                &mut ScratchOwned::<Gpu>::alloc(gpu.gglwe_prepare_tmp_bytes(&key_infos)).borrow(),
            );
            let shape = format!("dsize={dsize} rows={rows} key_size={}", key.size());
            if key.size() != key_limbs as usize || key_infos.dnum().0 != rows {
                failures.push(format!(
                    "boot {} n=2^{log_n} {shape}: not the key of {key_limbs} limbs",
                    ring::<Rg>()
                ));
                continue;
            }
            let cases: Vec<BootCase> = BOOT_CASES
                .iter()
                .filter(|case| (case.0, case.1, case.2) == (dsize, rows, key_limbs))
                .map(|&(_, _, _, a_size, res_size, addend_sizes, kind)| {
                    let label = format!(
                        "boot {kind:?} {} n=2^{log_n} {shape} a_size={a_size} res_size={res_size} addends={addend_sizes:?}",
                        ring::<Rg>()
                    );
                    let mut rng = Rng::new(&label);
                    let a = rng.words(n * a_size, n, base2k, true);
                    let extra_size = match kind {
                        BootKind::Switch => a_size,
                        BootKind::Step => 2 * res_size,
                    };
                    let extra = rng.words(n * extra_size, n, base2k, true);
                    let addends = rng.words(n * 2 * addend_sizes[0].max(addend_sizes[1]).max(1), n, base2k, true);
                    (label, kind, a_size, res_size, a, extra, addends, addend_sizes)
                })
                .collect();
            let inputs = cases.clone();
            let wanted = scope.spawn(move || {
                let mut prepared = oracle.gglwe_prepared_alloc_from_infos(&key_infos);
                oracle.gglwe_prepare(
                    &mut prepared,
                    &coefficients,
                    &mut ScratchOwned::<Oracle>::alloc(oracle.gglwe_prepare_tmp_bytes(&key_infos)).borrow(),
                );
                inputs
                    .iter()
                    .map(|(_, kind, a_size, res_size, a, extra, addends, addend_sizes)| {
                        boot_case::<Oracle, Rg>(oracle, &prepared, *kind, *a_size, *res_size, a, extra, addends, *addend_sizes)
                    })
                    .collect::<Vec<_>>()
            });
            let mut have = Vec::new();
            for (label, kind, a_size, res_size, a, extra, addends, addend_sizes) in &cases {
                crate::reset_launch_counters();
                have.push(boot_case::<Gpu, Rg>(
                    gpu,
                    &key,
                    *kind,
                    *a_size,
                    *res_size,
                    a,
                    extra,
                    addends,
                    *addend_sizes,
                ));
                let launch = match kind {
                    BootKind::Switch => "vmp.digit_product_inverse",
                    BootKind::Step => "vmp.digit_product_add",
                };
                if !crate::launch_breakdown().iter().any(|kernel| kernel.label == launch) {
                    failures.push(format!("{label}: the device did not take {launch}"));
                }
            }
            pending.push((shape, cases, have, wanted));
        }
        for (shape, cases, have, wanted) in pending {
            match wanted.join() {
                Ok(want) => {
                    for ((case, want), have) in cases.iter().zip(&want).zip(&have) {
                        failures.extend(compare(&case.0, n, want, have));
                    }
                }
                Err(panic) => failures.push(format!("boot {shape}: the oracle side panicked: {}", message(&*panic))),
            }
        }
    });
    failures
}

/// The core suites against the oracle: the key switch and the external product at digit sizes 1
/// and 3 (`NTT_PARITY_LOGN`, `2^14` and `2^16`), and the linear transformation whose baby steps
/// switch two sources with one key (`NTT_PARITY_LT_LOGN`, `2^13`): with two inverse launches, from
/// `2^13` on, those two run the batched product of `gglwe_products_idft_normalize`. The suites run
/// both backends on this thread and stop at their first mismatch.
///
/// Then the shapes of keys of one to three rows ([`ROWS_DSIZES`]): at the same degrees, the key
/// switch of a ciphertext of [`ROWS_LIMBS`] limbs, and the fused product step of one source with
/// addends and of two to four sources in one launch; the product shapes of a bootstrap
/// ([`BOOT_CASES`]); and the linear transformation with keys of digit sizes 24 and 12, wider
/// than its operands.
#[test]
#[ignore = "oracle parity, minutes of CPU; see the module docs"]
fn ntt_parity_core() {
    let start = Instant::now();
    let mut failures = Vec::new();
    let shapes = ParityShapes {
        ranks: vec![1],
        dsizes: Some(vec![1, 3]),
        unaligned_digits: false,
    };
    let wide_shapes = ParityShapes {
        ranks: vec![1],
        dsizes: Some(vec![24, 12]),
        unaligned_digits: false,
    };
    let mut call = |label: String, f: &dyn Fn()| {
        let start = Instant::now();
        if let Err(panic) = catch_unwind(AssertUnwindSafe(f)) {
            failures.push(format!("{label}: {}", message(&*panic)));
        }
        println!("PARITY_TIME {label} {:.1}s", start.elapsed().as_secs_f64());
    };
    let modules = |log_n: u32| {
        let n = 1usize << log_n;
        let params = TestParams {
            size: n,
            n,
            base2k: CORE_BASE2K,
        };
        (params, Module::<Oracle>::new(n as u64), Module::<Gpu>::new(n as u64))
    };
    for log_n in degrees("NTT_PARITY_LOGN", &[14, 16]) {
        let (params, oracle, gpu) = modules(log_n);
        call(format!("core keyswitch std n=2^{log_n}"), &|| {
            test_glwe_keyswitch_parity::<Oracle, Gpu, Standard>(&params, &shapes, &oracle, &gpu)
        });
        call(format!("core keyswitch ci n=2^{log_n}"), &|| {
            test_glwe_keyswitch_parity::<Oracle, Gpu, ConjugateInvariant>(&params, &shapes, &oracle, &gpu)
        });
        call(format!("core external_product std n=2^{log_n}"), &|| {
            test_glwe_external_product_parity::<Oracle, Gpu, Standard>(&params, &shapes, &oracle, &gpu)
        });
        call(format!("core external_product ci n=2^{log_n}"), &|| {
            test_glwe_external_product_parity::<Oracle, Gpu, ConjugateInvariant>(&params, &shapes, &oracle, &gpu)
        });
        // The suites stop at their first mismatch; these cases return every one.
        let mut rows = |label: String, f: &dyn Fn() -> Vec<String>| {
            call(label.clone(), &|| {
                let found = f();
                assert!(found.is_empty(), "{} mismatches: {}", found.len(), found.join("; "));
            })
        };
        rows(format!("core rows std n=2^{log_n}"), &|| {
            rows_suite::<Standard>(&oracle, &gpu)
        });
        rows(format!("core rows ci n=2^{log_n}"), &|| {
            rows_suite::<ConjugateInvariant>(&oracle, &gpu)
        });
        rows(format!("core boot std n=2^{log_n}"), &|| {
            boot_suite::<Standard>(&oracle, &gpu)
        });
        rows(format!("core boot ci n=2^{log_n}"), &|| {
            boot_suite::<ConjugateInvariant>(&oracle, &gpu)
        });
    }
    for log_n in degrees("NTT_PARITY_LT_LOGN", &[13]) {
        let (params, oracle, gpu) = modules(log_n);
        call(format!("core linear_transformation_powers_of_two std n=2^{log_n}"), &|| {
            test_linear_transformation_powers_of_two_parity::<Oracle, Gpu, Standard>(&params, &shapes, &oracle, &gpu)
        });
        call(format!("core linear_transformation_powers_of_two ci n=2^{log_n}"), &|| {
            test_linear_transformation_powers_of_two_parity::<Oracle, Gpu, ConjugateInvariant>(&params, &shapes, &oracle, &gpu)
        });
        call(
            format!("core linear_transformation_powers_of_two wide digits std n=2^{log_n}"),
            &|| test_linear_transformation_powers_of_two_parity::<Oracle, Gpu, Standard>(&params, &wide_shapes, &oracle, &gpu),
        );
        call(
            format!("core linear_transformation_powers_of_two wide digits ci n=2^{log_n}"),
            &|| {
                test_linear_transformation_powers_of_two_parity::<Oracle, Gpu, ConjugateInvariant>(
                    &params,
                    &wide_shapes,
                    &oracle,
                    &gpu,
                )
            },
        );
    }
    println!("PARITY_TIME ntt_parity_core wall={:.1}s", start.elapsed().as_secs_f64());
    conclude("ntt_parity_core", failures);
}
