use std::{any::TypeId, cell::Cell, marker::PhantomData, ptr::NonNull};

use poulpy_hal::{
    execution::{ScratchWorkers, SerialTaskExecutor},
    layouts::{
        Backend, CnvPVecLayoutCompatible, ConjugateInvariant, EncodedRole, MaxBase2k, Module, Ring, RoundingCarry, ScratchArena,
        Standard, SvpPPolLayoutCompatible, VecZnx, VecZnxBackendMut, VecZnxBackendRef, VecZnxBigBackendMut,
        VecZnxBigLayoutCompatible, VecZnxDftLayoutCompatible, VmpPMatLayoutCompatible, rounding_remainder_size,
        vec_znx_backend_ref, vec_znx_backend_ref_from_mut,
    },
    oep::HalVecZnxDftImpl,
    prng::PRNGId,
    sampling::{Distribution, Noise},
    source::{PrivateSeed, Source},
    wipe_bytes,
};

mod forward;
pub mod retag;
mod tapped;

pub use tapped::report_rounding;

/// The backend `B`, with the kernels the module documentation names reporting to the installed [`Tap`].
///
/// HAL calls receive a module that retains the base backend's handle. A thread-local slot lets nested
/// calls reach a borrowed tap for the duration of a run while keeping the same module and backend type
/// for different taps. A type parameter alone could identify a tap type but could not carry its borrow.
///
/// A capturing module is a view of a module of `B` ([`Module::reinterpret`]) and is never created on its own, so
/// it does not implement module creation or `synchronize`: synchronize through the module of `B`, which shares its
/// handle.
///
/// This HAL wrapper uses a serial task executor because the tap is thread-local. Kernels of `B` can still
/// parallelize their internal work. Calls made from another thread cannot see the tap. Do not schedule
/// reporting calls on a work-stealing pool or let unrelated work using this wrapper run on the installing
/// thread while capture is active. Such work can miss a report or report to the wrong tap.
pub struct Capturing<B>(PhantomData<fn() -> B>);

impl<B> PartialEq for Capturing<B> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<B> Eq for Capturing<B> {}

impl<B: Backend + 'static> Backend for Capturing<B> {
    poulpy_hal::impl_backend_from!(@storage B, SerialTaskExecutor);

    fn source(module: &Module<Self>, prng: PRNGId, seed: [u8; 32]) -> Source {
        B::source(module.reinterpret::<B>(), prng, seed)
    }

    fn from_bytes(bytes: Vec<u8>) -> Self::OwnedBuf {
        B::from_bytes(bytes)
    }

    fn size_of_znx_word() -> usize {
        B::size_of_znx_word()
    }

    fn size_of_big_word() -> usize {
        B::size_of_big_word()
    }

    fn size_of_dft_word() -> usize {
        B::size_of_dft_word()
    }

    fn scratch_aligned(len: usize) -> usize {
        B::scratch_aligned(len)
    }

    fn vec_znx_bytes_of(n: usize, cols: usize, size: usize) -> usize {
        B::vec_znx_bytes_of(n, cols, size)
    }

    fn scalar_znx_bytes_of(n: usize, cols: usize) -> usize {
        B::scalar_znx_bytes_of(n, cols)
    }

    fn mat_znx_bytes_of(n: usize, rows: usize, cols_in: usize, cols_out: usize, size: usize) -> usize {
        B::mat_znx_bytes_of(n, rows, cols_in, cols_out, size)
    }

    fn declare_encoded<Rg: Ring>(
        module: &Module<Self>,
        role: EncodedRole,
        base2k: usize,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        col: usize,
    ) {
        let module = module.reinterpret::<B>();
        B::declare_encoded(module, role, base2k, a, col);
        report::<B, Rg, _>(|tap| {
            let a = vec_znx_backend_ref_from_mut::<B, Rg>(a);
            tap.column(module, ColumnEvent::Encoded { role, base2k }, &a, col);
        });
    }
}

// SAFETY: `Capturing<B>` has the buffers, the words and every sizing of `B`, and its kernels are those of `B`: each
// container of one is the container of the other, byte for byte, for every shape on both rings.
// The orphan rule keeps this crate from implementing these traits in the other direction.
unsafe impl<B: Backend + 'static> VecZnxDftLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> VecZnxBigLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> SvpPPolLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> VmpPMatLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> CnvPVecLayoutCompatible<B> for Capturing<B> {}

impl<B: ScratchWorkers> ScratchWorkers for Capturing<B> {
    const PREPARE: usize = B::PREPARE;
    const APPLY: usize = B::APPLY;
    const VMP: usize = B::VMP;
    const IDFT: usize = B::IDFT;
}

impl<B: MaxBase2k + 'static> MaxBase2k for Capturing<B> {
    fn max_base2k<Rg: Ring>(n: usize, products: usize, failure_bits: usize, squaring: bool) -> usize {
        B::max_base2k::<Rg>(n, products, failure_bits, squaring)
    }

    fn max_base2k_squares<Rg: Ring>(n: usize, products: usize, squares: usize, failure_bits: usize) -> usize {
        B::max_base2k_squares::<Rg>(n, products, squares, failure_bits)
    }
}

/// A coefficient map between columns of polynomial rings, limb by limb: `x` is a limb of the source, of degree `n`, and
/// `y` the same limb of the destination, of degree `m`. Limbs the source lacks are zero, and those the destination lacks
/// are dropped.
///
/// The images are integers. A wire of a chain states them exactly, so a source whose image a word cannot hold satisfies
/// no such wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ColumnMap {
    /// The same ring and degree: `y = x`.
    #[default]
    Identity = 0,
    /// Change the degree within one ring, as `vec_znx_switch_ring` does: `y[i m / n] = x[i]` and zero elsewhere for
    /// `n < m`, and `y[i] = x[i n / m]` for `n > m`.
    SwitchDegree = 1,
    /// Embed the conjugate-invariant ring into the standard ring of twice the degree, as `vec_znx_ci_embed` does:
    /// `y[0] = x[0]`, `y[n] = 0`, and `y[i] = x[i]` and `y[2n - i] = -x[i]` for `0 < i < n`.
    EmbedCI = 2,
    /// Trace from the standard ring to the conjugate-invariant ring of half the degree, as `vec_znx_ci_trace` does:
    /// `y[0] = 2 x[0]` and `y[i] = x[i] - x[n - i]` for `0 < i < m`.
    RelativeTrace = 3,
}

impl ColumnMap {
    /// Whether the source and destination rings and degrees admit this map.
    pub fn applies(self, source: (u8, usize), destination: (u8, usize)) -> bool {
        let ((src, n), (dst, m)) = (source, destination);
        matches!(src, Standard::WIRE_TAG | ConjugateInvariant::WIRE_TAG)
            && matches!(dst, Standard::WIRE_TAG | ConjugateInvariant::WIRE_TAG)
            && n.is_power_of_two()
            && m.is_power_of_two()
            && match self {
                Self::Identity => source == destination,
                Self::SwitchDegree => src == dst && n != m,
                Self::EmbedCI => src == ConjugateInvariant::WIRE_TAG && dst == Standard::WIRE_TAG && n.checked_mul(2) == Some(m),
                Self::RelativeTrace => {
                    src == Standard::WIRE_TAG && dst == ConjugateInvariant::WIRE_TAG && m.checked_mul(2) == Some(n)
                }
            }
    }
}

/// A rounding of a sum on wide words, as a tap is told of it before the kernel runs: the arguments of the
/// normalization, and the limbs of its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundingShape {
    /// Degree of the operands.
    pub n: usize,
    /// Limbs of the output.
    pub res_size: usize,
    /// Radix of the output.
    pub res_base2k: usize,
    /// Precision the sum is rounded at.
    pub res_k: usize,
    /// Power of two the sum is scaled by before its rounding.
    pub res_offset: i64,
    /// Limbs of the sum.
    pub a_size: usize,
    /// Radix the sum is read at.
    pub a_base2k: usize,
    /// Whether the sum is the inverse transform of `vec_znx_idft_normalize`, rather than the operand of
    /// `vec_znx_big_normalize`: the two normalizations have their own carry queries.
    pub idft: bool,
}

impl RoundingShape {
    /// The limbs of the remainder of the rounding ([`rounding_remainder_size`]), zero when it drops no bit.
    pub fn remainder_size(&self) -> usize {
        rounding_remainder_size(self.res_k, self.res_offset, self.a_size, self.a_base2k)
    }

    /// The scratch of the normalization when it hands over a carry with a quotient of `quotient_size` limbs, with
    /// the remainder or without it: the carry query of `vec_znx_idft_normalize` or of `vec_znx_big_normalize` on
    /// `module`. A tap that takes the carry hands over an arena of that size with it. `Rg` is not inferable from the
    /// arguments, so name it with a turbofish: `carry_tmp_bytes::<B, Rg>`.
    pub fn carry_tmp_bytes<B: HalVecZnxDftImpl<Rg>, Rg: Ring>(
        &self,
        module: &Module<B>,
        quotient_size: usize,
        remainder: bool,
    ) -> usize {
        let remainder_size: usize = if remainder { self.remainder_size() } else { 0 };
        if self.idft {
            B::vec_znx_idft_normalize_carry_tmp_bytes(module, self.res_size, self.a_size, quotient_size, remainder_size)
        } else {
            B::vec_znx_big_normalize_carry_tmp_bytes(module, self.res_size, quotient_size, remainder_size)
        }
    }
}

/// What a tap takes of a rounding to come ([`Tap::witness`]), as
/// [`RoundingWitness`](poulpy_hal::layouts::RoundingWitness) names it.
pub enum TapWitness<'a, B: Backend + 'a, Rg: Ring = Standard> {
    /// The sum, into that column `(vector, column)`. The normalization runs on the scratch of its caller, which
    /// its plain query sizes.
    Sum(VecZnxBigBackendMut<'a, B, Rg>, usize),
    /// The carry, and the arena the normalization runs on in place of the scratch of its caller, of
    /// [`RoundingShape::carry_tmp_bytes`] bytes at least for ring `Rg`.
    Carry(RoundingCarry<'a, B, Rg>, ScratchArena<'a, B>),
}

/// A column at a reporting kernel boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnEvent {
    /// One private scalar column supported on {-1, 0, 1}. No seed is disclosed.
    Ternary,
    /// A column of a secret drawn from this distribution, which its [anchor](crate::layouts::AnchorLaw::Secret) states.
    /// No seed is disclosed.
    Secret(Distribution),
    /// Public mask, either returned directly or regenerated from the agreed public source.
    Uniform {
        /// Radix in bits.
        base2k: usize,
        /// Precision in bits.
        k: usize,
    },
    /// A centered binomial sample of the trace, drawn again from its seed.
    Sample {
        /// Radix in bits.
        base2k: usize,
        /// Precision in bits.
        k: usize,
        /// Centered binomial distribution parameter.
        eta: usize,
    },
    /// The result of normalizing a narrow operand, including a shift.
    Normalize(RoundingShape),
    /// The result of rounding a wide operand.
    Round(RoundingShape),
    /// The column consumed by a gadget decomposition.
    DecomposeInput {
        /// Radix in bits.
        base2k: usize,
        /// Precision in bits.
        k: usize,
    },
    /// The digits produced by a gadget decomposition.
    Digits {
        /// Radix in bits.
        base2k: usize,
        /// Precision in bits.
        k: usize,
    },
    /// A column declared by an encoder.
    Encoded {
        /// Use of the encoded polynomial.
        role: EncodedRole,
        /// Radix in bits.
        base2k: usize,
    },
    /// A canonical private column.
    Private {
        /// Radix in bits.
        base2k: usize,
        /// Precision in bits.
        k: usize,
    },
    /// An exact integer column before normalization.
    Limbs {
        /// Radix in bits.
        base2k: usize,
    },
    /// Source column of a coefficient map.
    MapInput(ColumnMap),
    /// Result column of a coefficient map.
    MapOutput(ColumnMap),
}

// A producer or callback may unwind while its temporary holds private coefficients.
struct HostWords(Vec<i64>);

impl Drop for HostWords {
    fn drop(&mut self) {
        wipe_bytes(bytemuck::cast_slice_mut(&mut self.0));
    }
}

struct Uploaded<B: Backend>(B::OwnedBuf);

impl<B: Backend> Drop for Uploaded<B> {
    fn drop(&mut self) {
        B::wipe_view(&mut B::view_mut(&mut self.0));
    }
}

/// What a computation on [`Capturing<B>`] reports, each value where `B` holds it, on the module of `B`.
///
/// The reports come in the order of the computation, each after the kernel returned.
/// A typed sampling call must select the module's generator for that sampling family. With a matching
/// tap installed, a mismatch panics before the backend draws or writes any coefficients.
pub trait Tap<B: Backend, Rg: Ring> {
    /// Optional reusable storage for public constants. The tap resets it before each run; capture does not.
    fn constants(&mut self) -> Option<&mut PublicConstants> {
        None
    }

    /// A fixed public polynomial on the host, reported once per ring and radix. The default reports it to
    /// [`Self::column`] as an encoded constant, on a copy on `B`. A tap that keeps only the schedule, or that
    /// stages the words itself, overrides it and borrows the words directly.
    fn host_constant(&mut self, module: &Module<B>, base2k: usize, words: &[i64])
    where
        B: Backend<ZnxWord = i64>,
    {
        let mut buffer = B::alloc_bytes(B::vec_znx_bytes_of(words.len(), 1, 1));
        B::copy_from_host(&mut buffer, bytemuck::cast_slice(words));
        let data = VecZnx::from_data(buffer, words.len(), 1, 1);
        self.column(
            module,
            ColumnEvent::Encoded {
                role: EncodedRole::Constant,
                base2k,
            },
            &vec_znx_backend_ref::<B, Rg>(&data),
            0,
        );
    }

    /// One limb generated on the host, word `i` of `n` given by `word`. A tap can write the words to its own
    /// storage, or skip them when it keeps only the schedule. A fixed polynomial goes to [`Self::host_constant`].
    fn host_column(&mut self, module: &Module<B>, event: ColumnEvent, n: usize, word: &dyn Fn(usize) -> i64)
    where
        B: Backend<ZnxWord = i64>,
    {
        let mut words = HostWords(vec![0; n]);
        for (i, dst) in words.0.iter_mut().enumerate() {
            *dst = word(i);
        }
        if let ColumnEvent::Encoded {
            role: EncodedRole::Constant,
            base2k,
        } = event
        {
            self.host_constant(module, base2k, &words.0);
        } else {
            let mut buffer = Uploaded::<B>(B::alloc_bytes(B::vec_znx_bytes_of(n, 1, 1)));
            B::copy_from_host(&mut buffer.0, bytemuck::cast_slice(&words.0));
            let data = VecZnx::from_data(B::view(&buffer.0), n, 1, 1);
            self.column(module, event, &data, 0);
        }
    }

    /// Observes a column in kernel order, with each successful decomposition or map reporting its input first.
    /// Noise uses [`Self::noised`] for both narrow entry points and [`Self::sampled`] for wide words.
    fn column(&mut self, module: &Module<B>, event: ColumnEvent, column: &VecZnxBackendRef<'_, B, Rg>, col: usize) {
        match event {
            ColumnEvent::Normalize(_) => self.normalized(module, column, col),
            ColumnEvent::Round(_) => self.rounded(module, column, col),
            ColumnEvent::Encoded { .. }
            | ColumnEvent::Ternary
            | ColumnEvent::Secret(_)
            | ColumnEvent::Uniform { .. }
            | ColumnEvent::MapInput(_)
            | ColumnEvent::MapOutput(_)
            | ColumnEvent::DecomposeInput { .. }
            | ColumnEvent::Sample { .. }
            | ColumnEvent::Private { .. }
            | ColumnEvent::Limbs { .. } => {}
            ColumnEvent::Digits { .. } => self.decomposed(module, column, col),
        }
    }

    /// Whether [`Self::witness`] may take a witness of the next rounding. When it is `false`, [`Self::witness`] must
    /// take nothing: a capturing rounding refuses a witness taken unannounced. A tap that takes a carry substitutes its
    /// arena for the scratch of the caller, and the rounding then checks the plain budget of its caller before it
    /// writes.
    fn witnesses(&self) -> bool {
        false
    }

    /// `vec_znx_normalize` wrote column `res_col` of `res`.
    fn normalized(&mut self, _module: &Module<B>, _res: &VecZnxBackendRef<'_, B, Rg>, _res_col: usize) {}

    /// `vec_znx_gadget_decompose` wrote column `res_col` of `res`.
    fn decomposed(&mut self, _module: &Module<B>, _res: &VecZnxBackendRef<'_, B, Rg>, _res_col: usize) {}

    /// What the tap takes of the normalization of a sum on wide words that is about to run, beside its output:
    /// the sum or the carry of its rounding, into columns of its own that the kernel of `B` writes, or nothing.
    /// A capturing rounding asks only once the call passes the shared normalization check of HAL.
    /// A successful rounding reports [`ColumnEvent::Round`] through [`Self::column`], which by default calls
    /// [`Self::rounded`]. A refusal reports [`Self::refused`] instead.
    ///
    /// A [`TapWitness::Sum`] must have exactly the operand's limb count for
    /// `vec_znx_idft_normalize`, and at least that many limbs for `vec_znx_big_normalize`, which
    /// zero-extends the copy. A [`TapWitness::Carry`] includes the arena for the carrying normalization.
    fn witness(&mut self, _module: &Module<B>, _rounding: &RoundingShape) -> Option<TapWitness<'_, B, Rg>> {
        None
    }

    /// The rounding [`Self::witness`] was last asked about was refused before it wrote, and a retry asks again.
    /// The tap forgets what it recorded for the request. A capturing rounding calls it once the refusal has unwound
    /// out of its report, so it must not panic.
    fn refused(&mut self, _module: &Module<B>, _rounding: &RoundingShape) {}

    /// A normalization of a sum on wide words wrote column `res_col` of `res`, and what [`Self::witness`] took
    /// of it. On a trace tap a direct call completes the pending [`Self::witness`] request, including a request
    /// that returned `None`. It checks the result and consumes one rounding event.
    fn rounded(&mut self, _module: &Module<B>, _res: &VecZnxBackendRef<'_, B, Rg>, _res_col: usize) {}

    /// The sample added to a narrow coefficient column, whose result is available to the observer.
    #[allow(clippy::too_many_arguments)]
    fn noised(
        &mut self,
        module: &Module<B>,
        res: &VecZnxBackendRef<'_, B, Rg>,
        _res_col: usize,
        base2k: usize,
        k: usize,
        noise: Noise,
        seed: &PrivateSeed,
    ) {
        self.sampled(module, (res.n(), res.size()), base2k, k, noise, seed);
    }

    /// The seed and shape of a sample added to a narrow or wide column.
    fn sampled(
        &mut self,
        _module: &Module<B>,
        _shape: (usize, usize),
        _base2k: usize,
        _k: usize,
        _noise: Noise,
        _seed: &PrivateSeed,
    ) {
    }
}

thread_local! {
    /// The tap of the capture in progress on this thread: the backend and ring it is of, and where the reference
    /// to it lives.
    static TAP: Cell<[Option<Installed>; 2]> = const { Cell::new([None; 2]) };
}

/// Reusable public polynomial storage. The ring is part of each entry, even when one tap observes both rings.
#[derive(Default)]
pub struct PublicConstants {
    entries: Vec<(usize, u8, Vec<i64>)>,
    live: usize,
}

impl PublicConstants {
    /// Start a new run without discarding the storage reserved on earlier runs.
    pub fn reset(&mut self) {
        self.live = 0;
    }

    fn insert<Rg: Ring>(&mut self, b: usize, words: &[i64]) -> bool {
        if self.entries[..self.live]
            .iter()
            .any(|(radix, ring, p)| *ring == Rg::WIRE_TAG && *radix == b && p == words)
        {
            return false;
        }
        if self.live == self.entries.len() {
            self.entries.push(Default::default());
        }
        let (radix, ring, p) = &mut self.entries[self.live];
        *ring = Rg::WIRE_TAG;
        *radix = b;
        if p != words {
            p.clear();
            p.extend_from_slice(words);
        }
        self.live += 1;
        true
    }
}

#[derive(Clone, Copy)]
struct Installed {
    kind: TypeId,
    tap: NonNull<()>,
    state: NonNull<PublicConstants>,
}

impl Installed {
    fn new<B: Backend + 'static, Rg: Ring>(tap: &mut *mut (dyn Tap<B, Rg> + '_), state: &mut PublicConstants) -> Self {
        Self {
            kind: TypeId::of::<(B, Rg)>(),
            tap: NonNull::from(tap).cast(),
            state: NonNull::from(state),
        }
    }
}

/// Restores the previous taps when a capture or report returns or unwinds.
struct Restore([Option<Installed>; 2]);

impl Drop for Restore {
    fn drop(&mut self) {
        TAP.set(self.0);
    }
}

/// Runs `run` with one [`Tap`] observing [`Capturing<B>`] on both [`Standard`] and [`ConjugateInvariant`].
/// Reports follow execution order on this thread. A callback suspends reports on both rings.
/// A nested [`fn@capture`] or [`capture_ring`] replaces the current tap until it returns or unwinds.
pub fn capture<B: Backend + 'static, R>(
    tap: &mut (impl Tap<B, Standard> + Tap<B, ConjugateInvariant>),
    run: impl FnOnce() -> R,
) -> R {
    let ptr = std::ptr::from_mut(tap);
    let mut standard: *mut dyn Tap<B, Standard> = ptr;
    let mut invariant: *mut dyn Tap<B, ConjugateInvariant> = ptr;
    let mut standard_state = PublicConstants::default();
    let mut invariant_state = PublicConstants::default();
    let _restore = Restore(TAP.replace([
        Some(Installed::new(&mut standard, &mut standard_state)),
        Some(Installed::new(&mut invariant, &mut invariant_state)),
    ]));
    run()
}

/// Like [`fn@capture`], but only operations on `Rg` report to `tap`.
/// Use this for a ring-specific tap or to observe just one endpoint of a cross-ring map.
pub fn capture_ring<B: Backend + 'static, Rg: Ring, R>(tap: &mut dyn Tap<B, Rg>, run: impl FnOnce() -> R) -> R {
    let mut tap = std::ptr::from_mut(tap);
    let mut state = PublicConstants::default();
    let mut taps = [None; 2];
    taps[Rg::WIRE_TAG as usize] = Some(Installed::new(&mut tap, &mut state));
    let _restore = Restore(TAP.replace(taps));
    run()
}

/// Runs `report` on the installed tap, when there is one of backend `B` and ring `Rg`, and returns what it
/// returns. The tap is taken out for the call, so what it runs is not captured.
///
/// A fused HAL operation can report the boundaries of its component kernels here, in execution order.
pub fn report<B: Backend + 'static, Rg: Ring, R>(report: impl FnOnce(&mut dyn Tap<B, Rg>) -> R) -> Option<R> {
    with_tap(|tap, _| report(tap))
}

/// Report a fixed polynomial on its first occurrence at this radix in this ring.
/// The words are borrowed only for this call. No storage is created outside capture.
pub fn report_constant<B: Backend<ZnxWord = i64> + 'static, Rg: Ring>(module: &Module<B>, base2k: usize, words: &[i64]) {
    with_tap::<B, Rg, _>(|tap, state| {
        if tap.constants().unwrap_or(state).insert::<Rg>(base2k, words) {
            tap.host_constant(module, base2k, words);
        }
    });
}

fn installed<B: Backend + 'static, Rg: Ring>() -> Option<Installed> {
    TAP.get()[Rg::WIRE_TAG as usize].filter(|tap| tap.kind == TypeId::of::<(B, Rg)>())
}

fn with_tap<B: Backend + 'static, Rg: Ring, R>(report: impl FnOnce(&mut dyn Tap<B, Rg>, &mut PublicConstants) -> R) -> Option<R> {
    let mut installed = installed::<B, Rg>()?;
    let _restore = Restore(TAP.replace([None; 2]));
    // SAFETY: the type id matches the live tap slot. Suspending both rings
    // excludes reentry even when they share a tap. Each state is a distinct
    // stack local, and Restore runs before any of these borrows can expire.
    let (tap, state) = unsafe {
        (
            &mut **installed.tap.cast::<*mut dyn Tap<B, Rg>>().as_ptr(),
            installed.state.as_mut(),
        )
    };
    Some(report(tap, state))
}

#[cfg(test)]
mod tests {
    use poulpy_hal::{
        prng::{PRNGId, refuse_prng},
        source::Source,
    };
    use std::{
        cell::Cell,
        panic::{AssertUnwindSafe, catch_unwind},
    };

    use super::{PublicConstants, Tap, capture, capture_ring, report, report_constant};
    use poulpy_hal::layouts::{Backend, ConjugateInvariant, HostBytesBackend, Module, Ring, Standard};

    #[test]
    fn test_capture_preserves_padded_layouts() {
        use poulpy_hal::layouts::{MatZnxAtBackendMut, MatZnxAtBackendRef, ZnxView, ZnxViewMut};

        #[derive(PartialEq, Eq)]
        struct Padded;
        impl Backend for Padded {
            poulpy_hal::impl_backend_from!(@storage HostBytesBackend);
            fn source(_module: &Module<Self>, prng: PRNGId, _seed: [u8; 32]) -> Source {
                refuse_prng(prng)
            }
            fn vec_znx_bytes_of(n: usize, cols: usize, size: usize) -> usize {
                HostBytesBackend::vec_znx_bytes_of(n, cols, size).next_multiple_of(256)
            }
            fn scalar_znx_bytes_of(n: usize, cols: usize) -> usize {
                Self::vec_znx_bytes_of(n, cols, 1)
            }
            fn mat_znx_bytes_of(n: usize, rows: usize, input: usize, output: usize, size: usize) -> usize {
                (rows * input * Self::vec_znx_bytes_of(n, output, size)).next_multiple_of(1024)
            }
        }

        type C = super::Capturing<Padded>;
        assert_eq!(C::scalar_znx_bytes_of(16, 1), 256);
        assert_eq!(C::mat_znx_bytes_of(16, 2, 1, 1, 1), 1024);
        let module = Module::<HostBytesBackend>::new(16);
        let mut matrix = module.reinterpret::<C>().mat_znx_alloc::<Standard>(16, 2, 1, 1, 1);
        MatZnxAtBackendMut::<Padded>::at_backend_mut(&mut matrix, 1, 0)
            .at_mut(0, 0)
            .fill(17);
        assert_eq!(MatZnxAtBackendRef::<C>::at_backend(&matrix, 1, 0).at(0, 0), [17; 16]);
    }

    #[derive(Default)]
    struct Constants {
        cache: Option<PublicConstants>,
        rings: Vec<u8>,
    }

    impl<Rg: Ring> Tap<HostBytesBackend, Rg> for Constants {
        fn constants(&mut self) -> Option<&mut PublicConstants> {
            self.cache.as_mut()
        }

        fn host_constant(&mut self, _: &Module<HostBytesBackend>, _: usize, _: &[i64]) {
            self.rings.push(Rg::WIRE_TAG);
        }
    }

    #[test]
    fn test_capture_constants_per_ring_with_reusable_cache() {
        let module = Module::<HostBytesBackend>::new(8);
        let std = || report_constant::<_, Standard>(&module, 8, &[1; 8]);
        let ci = || report_constant::<_, ConjugateInvariant>(&module, 8, &[1; 8]);
        for cache in [None, Some(PublicConstants::default())] {
            let mut tap = Constants {
                cache,
                ..Default::default()
            };
            capture::<HostBytesBackend, _>(&mut tap, || {
                std();
                std();
                ci();
                ci();
            });
            assert_eq!(tap.rings, [0, 1]);
            if let Some(cache) = &mut tap.cache {
                cache.reset();
            }
            capture::<HostBytesBackend, _>(&mut tap, || {
                ci();
                std();
                ci();
                report_constant::<_, Standard>(&module, 7, &[1; 8]);
            });
            assert_eq!(tap.rings, [0, 1, 1, 0, 0]);
        }
    }

    struct Asked(Cell<usize>);

    impl<B: Backend, Rg: Ring> Tap<B, Rg> for Asked {
        fn witnesses(&self) -> bool {
            self.0.set(self.0.get() + 1);
            true
        }
    }

    /// Asks the installed tap of the host backend on ring `Rg` whether it takes a witness.
    fn ask<Rg: Ring>() -> Option<bool> {
        report::<HostBytesBackend, Rg, _>(|tap| tap.witnesses())
    }

    #[test]
    fn test_capture_report_state_per_ring_and_scope() {
        fn count<Rg: Ring>() -> Option<usize> {
            super::with_tap::<HostBytesBackend, Rg, _>(|_, cache| {
                cache.insert::<Rg>(cache.live + 1, &[1]);
                cache.live
            })
        }

        let (mut paired, mut nested) = (Asked(Cell::new(0)), Asked(Cell::new(0)));
        capture::<HostBytesBackend, _>(&mut paired, || {
            assert_eq!(count::<Standard>(), Some(1));
            assert_eq!(count::<ConjugateInvariant>(), Some(1));
            capture_ring::<HostBytesBackend, Standard, _>(&mut nested, || {
                assert_eq!(count::<Standard>(), Some(1));
                assert_eq!(count::<ConjugateInvariant>(), None);
            });
            assert_eq!(count::<Standard>(), Some(2));
            assert_eq!(count::<ConjugateInvariant>(), Some(2));
        });
        assert_eq!(count::<Standard>(), None);
    }

    #[test]
    fn test_capture_filters_backend_and_ring() {
        let mut tap = Asked(Cell::new(0));
        assert_eq!(ask::<Standard>(), None);
        let told = capture_ring::<HostBytesBackend, Standard, _>(&mut tap, || (ask::<Standard>(), ask::<ConjugateInvariant>()));
        assert_eq!(told, (Some(true), None));
        assert_eq!(ask::<Standard>(), None);
        assert_eq!(tap.0.get(), 1);
    }

    #[test]
    fn test_capture_suppresses_reentrant_reports() {
        let mut tap = Asked(Cell::new(0));
        capture::<HostBytesBackend, _>(&mut tap, || {
            report::<HostBytesBackend, Standard, _>(|tap| {
                assert!(tap.witnesses());
                assert_eq!(ask::<Standard>(), None);
                assert_eq!(ask::<ConjugateInvariant>(), None);
            })
            .unwrap();
            assert_eq!(ask::<ConjugateInvariant>(), Some(true));
        });
        assert_eq!(tap.0.get(), 2);
    }

    #[test]
    fn test_capture_restores_outer_tap_on_return_and_unwind() {
        let (mut outer, mut inner, mut unwound) = (Asked(Cell::new(0)), Asked(Cell::new(0)), Asked(Cell::new(0)));
        capture::<HostBytesBackend, _>(&mut outer, || {
            capture::<HostBytesBackend, _>(&mut inner, || assert_eq!(ask::<Standard>(), Some(true)));
            assert_eq!(ask::<Standard>(), Some(true));
            let result = catch_unwind(AssertUnwindSafe(|| {
                capture_ring::<HostBytesBackend, Standard, _>(&mut unwound, || {
                    assert_eq!(ask::<Standard>(), Some(true));
                    panic!("unwinding out of a capture")
                })
            }));
            assert!(result.is_err());
            assert_eq!(ask::<ConjugateInvariant>(), Some(true));
            // A handler that unwinds leaves the tap installed for the capture it belongs to.
            let result = catch_unwind(AssertUnwindSafe(|| {
                super::with_tap::<HostBytesBackend, Standard, _>(|_, cache| {
                    cache.insert::<Standard>(7, &[1]);
                    assert!(ask::<Standard>().is_none());
                    panic!("unwinding out of a handler")
                })
            }));
            assert!(result.is_err());
            assert_eq!(
                super::with_tap::<HostBytesBackend, Standard, _>(|_, cache| cache.entries[0].0),
                Some(7)
            );
            assert_eq!(ask::<Standard>(), Some(true));
        });
        assert_eq!(ask::<Standard>(), None);
        assert_eq!((outer.0.get(), inner.0.get(), unwound.0.get()), (3, 1, 1));
    }
}
