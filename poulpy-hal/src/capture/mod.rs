//! A backend that runs a computation on another backend and reports what selected kernels wrote.
//!
//! [`Capturing<B>`] uses the storage, words and module handle of `B`. Its kernels and their reporting
//! compositions write the same bits as the base operations. The installed [`Tap`] receives normalizations,
//! decompositions, samples, declarations and coefficient maps in execution order. Wide roundings ask the tap
//! for an optional sum or carry destination before the kernel writes its result.
//!
//! A value inside a computation is reported where the computation holds it, with no change to the computation:
//! this is how a proof of an operation is handed its internal values while the operation runs.
//!
//! A crate above this one gives [`Capturing<B>`] the families it dispatches through. One of them that runs a
//! fused step of `B` reports for the kernels it replaces with [`report`]. It provides the witnesses
//! requested by [`Tap::witnesses`] through the fused kernel or through the individual steps.
//!
//! A capturing module is a view of a module of `B`, [`Module::reinterpret`], and scratch and prepared operands
//! are retagged in place ([`ScratchArena::into_backend`](crate::layouts::ScratchArena::into_backend),
//! [`retag`]): none is built, copied or prepared again.
//!
//! The forwarding, `forward.rs`, is generated from the extension points by `tools/gen_capture_forwarding.py`.
//! A method with a default body that the tool cannot forward keeps that default, which composes the forwarded
//! methods.

use std::{any::TypeId, cell::Cell, marker::PhantomData, ptr::NonNull};

use crate::{
    execution::ScratchWorkers,
    layouts::{
        Backend, CnvPVecLayoutCompatible, EncodedRole, MaxBase2k, Module, Ring, RoundingWitness, SvpPPolLayoutCompatible,
        VecZnxBackendMut, VecZnxBackendRef, VecZnxBigLayoutCompatible, VecZnxDftLayoutCompatible, VmpPMatLayoutCompatible,
        rounding_remainder_size,
    },
    sampling::Noise,
    source::PrivateSeed,
};

mod forward;
pub mod retag;
mod tapped;

/// The backend `B`, with the kernels the module documentation names reporting to the installed [`Tap`].
///
/// It runs what it is given in the calling thread: its task executor is serial, so every report comes from the
/// thread that installed the tap, in the order of the computation. The kernels of `B` keep their own threads.
pub struct Capturing<B>(PhantomData<fn() -> B>);

impl<B> PartialEq for Capturing<B> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<B> Eq for Capturing<B> {}

impl<B: Backend + 'static> Backend for Capturing<B> {
    crate::impl_backend_from!(@storage B, crate::execution::SerialTaskExecutor);

    fn declare_coefficient(
        module: &Module<Self>,
        dst: &mut crate::layouts::ScalarZnxBackendMut<'_, Self>,
        src: &crate::layouts::ScalarZnxBackendRef<'_, Self>,
        index: usize,
    ) {
        B::declare_coefficient(module.reinterpret(), dst, src, index);
    }

    fn declare_monomial(module: &Module<Self>, dst: &mut crate::layouts::ScalarZnxBackendMut<'_, Self>, power: usize) {
        B::declare_monomial(module.reinterpret(), dst, power);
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
            let a = crate::layouts::vec_znx_backend_ref_from_mut::<B, Rg>(a);
            tap.column(module, ColumnEvent::Encoded { role, base2k }, &a, col);
        });
    }
}

// SAFETY: `Capturing<B>` has the buffers, the words and every sizing of `B`, and its kernels are those of `B`: each
// container of one is the container of the other, byte for byte, for every shape on both rings.
unsafe impl<B: Backend + 'static> VecZnxDftLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> VecZnxDftLayoutCompatible<Capturing<B>> for B {}
unsafe impl<B: Backend + 'static> VecZnxBigLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> VecZnxBigLayoutCompatible<Capturing<B>> for B {}
unsafe impl<B: Backend + 'static> SvpPPolLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> SvpPPolLayoutCompatible<Capturing<B>> for B {}
unsafe impl<B: Backend + 'static> VmpPMatLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> VmpPMatLayoutCompatible<Capturing<B>> for B {}
unsafe impl<B: Backend + 'static> CnvPVecLayoutCompatible<B> for Capturing<B> {}
unsafe impl<B: Backend + 'static> CnvPVecLayoutCompatible<Capturing<B>> for B {}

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

/// A rounding of a sum on wide words, as a tap is told of it before the kernel runs: the arguments of the
/// normalization, and the limbs of its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundingShape {
    /// Degree of the operands.
    pub n: usize,
    /// Limbs of the output.
    pub res_size: usize,
    pub res_base2k: usize,
    pub res_k: usize,
    pub res_offset: i64,
    /// Limbs of the sum.
    pub a_size: usize,
    pub a_base2k: usize,
}

impl RoundingShape {
    /// The limbs of the remainder of the rounding ([`rounding_remainder_size`]), zero when it drops no bit.
    pub fn remainder_size(&self) -> usize {
        rounding_remainder_size(self.res_k, self.res_offset, self.a_size, self.a_base2k)
    }
}

/// A column at a reporting kernel boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnEvent {
    /// One private scalar column supported on {-1, 0, 1}. No seed is disclosed.
    Ternary,
    /// Public mask, either returned directly or regenerated from the agreed public source.
    Uniform {
        base2k: usize,
        k: usize,
    },
    Sample {
        base2k: usize,
        k: usize,
        eta: usize,
    },
    Normalize(RoundingShape),
    Round(RoundingShape),
    DecomposeInput {
        base2k: usize,
        k: usize,
    },
    Digits {
        base2k: usize,
        k: usize,
    },
    Encoded {
        role: EncodedRole,
        base2k: usize,
    },
    /// A canonical private column.
    Private {
        base2k: usize,
        k: usize,
    },
    /// An exact integer column before normalization.
    Limbs {
        base2k: usize,
    },
    MapInput(crate::layouts::ColumnMap),
    MapOutput(crate::layouts::ColumnMap),
}

/// What a computation on [`Capturing<B>`] reports, each value where `B` holds it, on the module of `B`.
///
/// The reports come in the order of the computation, each after the kernel returned.
pub trait Tap<B: Backend, Rg: Ring> {
    /// Optional reusable storage for public constants. Reset before each capture.
    fn constants(&mut self) -> Option<&mut PublicConstants> {
        None
    }

    /// A fixed polynomial produced on the host. A schedule-only consumer can
    /// validate the shape directly and avoid creating a backend copy.
    fn host_constant(&mut self, module: &Module<B>, base2k: usize, words: &[i64])
    where
        B: Backend<ZnxWord = i64>,
    {
        let data = crate::layouts::VecZnx::from_data(B::from_host_bytes(bytemuck::cast_slice(words)), words.len(), 1, 1);
        self.column(
            module,
            ColumnEvent::Encoded {
                role: EncodedRole::Constant,
                base2k,
            },
            &crate::layouts::vec_znx_backend_ref::<B, Rg>(&data),
            0,
        );
    }

    /// Reports one host-generated limb. A tap can write the words directly to
    /// its own staging storage or omit generation for a schedule-only event.
    fn host_column(&mut self, module: &Module<B>, event: ColumnEvent, n: usize, word: &dyn Fn(usize) -> i64)
    where
        B: Backend<ZnxWord = i64>,
    {
        let words: Vec<_> = (0..n).map(word).collect();
        if let ColumnEvent::Encoded {
            role: EncodedRole::Constant,
            base2k,
        } = event
        {
            self.host_constant(module, base2k, &words);
        } else {
            let data = crate::layouts::VecZnx::from_data(B::from_host_bytes(bytemuck::cast_slice(&words)), n, 1, 1);
            self.column(module, event, &crate::layouts::vec_znx_backend_ref::<B, Rg>(&data), 0);
        }
    }

    /// Observes a column in kernel order, including a lazy input before decomposition.
    /// Noise uses [`Self::noised`] for both narrow entry points and [`Self::sampled`] for wide words.
    fn column(&mut self, module: &Module<B>, event: ColumnEvent, column: &VecZnxBackendRef<'_, B, Rg>, col: usize) {
        match event {
            ColumnEvent::Normalize(_) => self.normalized(module, column, col),
            ColumnEvent::Round(_) => self.rounded(module, column, col),
            ColumnEvent::Encoded { .. }
            | ColumnEvent::Ternary
            | ColumnEvent::Uniform { .. }
            | ColumnEvent::Sample { .. }
            | ColumnEvent::MapInput(_)
            | ColumnEvent::MapOutput(_)
            | ColumnEvent::DecomposeInput { .. }
            | ColumnEvent::Private { .. }
            | ColumnEvent::Limbs { .. } => {}
            ColumnEvent::Digits { .. } => self.decomposed(module, column, col),
        }
    }

    /// Whether [`Self::witness`] takes something of a rounding to come. A fused step must supply each
    /// requested witness in order.
    fn witnesses(&self) -> bool {
        false
    }

    /// `vec_znx_normalize` wrote column `res_col` of `res`.
    fn normalized(&mut self, _module: &Module<B>, _res: &VecZnxBackendRef<'_, B, Rg>, _res_col: usize) {}

    /// `vec_znx_gadget_decompose` wrote column `res_col` of `res`.
    fn decomposed(&mut self, _module: &Module<B>, _res: &VecZnxBackendRef<'_, B, Rg>, _res_col: usize) {}

    /// What the tap takes of the normalization of a sum on wide words that is about to run, beside its output:
    /// the sum or the carry of its rounding, into columns of its own that the kernel of `B` writes, or nothing.
    /// The next [`Self::rounded`] is of that normalization.
    ///
    /// The columns are those [`RoundingWitness`] and the kernel that takes it state: a sum of the limbs of the
    /// operand for `vec_znx_idft_normalize`, and of any for `vec_znx_big_normalize`, whose operand is copied there
    /// with zero extension or truncation. A carry makes the normalization the carrying one of `B`, on the scratch
    /// its query names: the one of the plain kernel on a backend whose walk writes the carry, more on one that
    /// derives it.
    fn witness(&mut self, _rounding: &RoundingShape) -> Option<RoundingWitness<'_, B, Rg>> {
        None
    }

    /// A normalization of a sum on wide words wrote column `res_col` of `res`, and what [`Self::witness`] took
    /// of it.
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

/// Public polynomial storage reused across refills. Each capture has its own live prefix per ring.
#[derive(Default)]
pub struct PublicConstants {
    entries: Vec<(usize, Vec<i64>)>,
    live: usize,
}

impl PublicConstants {
    /// Start a new run without discarding the storage reserved on earlier runs.
    pub fn reset(&mut self) {
        self.live = 0;
    }

    fn insert(&mut self, b: usize, words: &[i64]) -> bool {
        if self.entries[..self.live].iter().any(|(radix, p)| *radix == b && p == words) {
            return false;
        }
        if self.live == self.entries.len() {
            self.entries.push(Default::default());
        }
        let (radix, p) = &mut self.entries[self.live];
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

/// Runs `run` with `tap` installed: until it returns, the kernels of [`Capturing<B>`] on ring `Rg` that the module
/// documentation names report to `tap`, on this thread. A capture inside another replaces it for its duration.
pub fn capture<B: Backend + 'static, Rg: Ring, R>(tap: &mut dyn Tap<B, Rg>, run: impl FnOnce() -> R) -> R {
    let mut tap = std::ptr::from_mut(tap);
    let mut state = PublicConstants::default();
    let mut taps = [None; 2];
    taps[Rg::WIRE_TAG as usize] = Some(Installed::new(&mut tap, &mut state));
    let _restore = Restore(TAP.replace(taps));
    run()
}

/// Install one tap for an interleaved computation. Reports on either ring
/// suspend both installations, including while a witness is borrowed.
pub fn capture_pair<B: Backend + 'static, R>(
    tap: &mut (impl Tap<B, crate::layouts::Standard> + Tap<B, crate::layouts::ConjugateInvariant>),
    run: impl FnOnce() -> R,
) -> R {
    let ptr = std::ptr::from_mut(tap);
    let mut standard: *mut dyn Tap<B, crate::layouts::Standard> = ptr;
    let mut invariant: *mut dyn Tap<B, crate::layouts::ConjugateInvariant> = ptr;
    let mut standard_state = PublicConstants::default();
    let mut invariant_state = PublicConstants::default();
    let _restore = Restore(TAP.replace([
        Some(Installed::new(&mut standard, &mut standard_state)),
        Some(Installed::new(&mut invariant, &mut invariant_state)),
    ]));
    run()
}

/// Runs `report` on the installed tap, when there is one of backend `B` and ring `Rg`, and returns what it
/// returns. The tap is taken out for the call, so what it runs is not captured.
///
/// The tapped kernels of this module report through it. So does a kernel of [`Capturing<B>`] defined above this
/// crate that runs a fused step of `B`: it reports what the kernels the step replaces would have, in their order.
pub fn report<B: Backend + 'static, Rg: Ring, R>(report: impl FnOnce(&mut dyn Tap<B, Rg>) -> R) -> Option<R> {
    with_tap(|tap, _| report(tap))
}

/// Report a fixed polynomial on its first occurrence at this radix in this ring.
/// The words are borrowed only for this call. No storage is created outside capture.
pub fn report_constant<B: Backend<ZnxWord = i64> + 'static, Rg: Ring>(module: &Module<B>, base2k: usize, words: &[i64]) {
    with_tap::<B, Rg, _>(|tap, state| {
        if tap.constants().unwrap_or(state).insert(base2k, words) {
            tap.host_constant(module, base2k, words);
        }
    });
}

fn with_tap<B: Backend + 'static, Rg: Ring, R>(report: impl FnOnce(&mut dyn Tap<B, Rg>, &mut PublicConstants) -> R) -> Option<R> {
    let mut installed = TAP.get()[Rg::WIRE_TAG as usize].filter(|tap| tap.kind == TypeId::of::<(B, Rg)>())?;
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
    use std::{
        cell::Cell,
        panic::{AssertUnwindSafe, catch_unwind},
    };

    use super::{Tap, capture, capture_pair, report};
    use crate::layouts::{Backend, ConjugateInvariant, HostBytesBackend, Ring, Standard};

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
    fn report_state_is_local_to_each_ring_and_nested_capture() {
        fn count<Rg: Ring>() -> Option<usize> {
            super::with_tap::<HostBytesBackend, Rg, _>(|_, cache| {
                cache.insert(cache.live + 1, &[1]);
                cache.live
            })
        }

        let (mut paired, mut nested) = (Asked(Cell::new(0)), Asked(Cell::new(0)));
        super::capture_pair::<HostBytesBackend, _>(&mut paired, || {
            assert_eq!(count::<Standard>(), Some(1));
            assert_eq!(count::<ConjugateInvariant>(), Some(1));
            capture::<HostBytesBackend, Standard, _>(&mut nested, || assert_eq!(count::<Standard>(), Some(1)));
            assert_eq!(count::<Standard>(), Some(2));
            assert_eq!(count::<ConjugateInvariant>(), Some(2));
        });
        assert_eq!(count::<Standard>(), None);
    }

    #[test]
    fn a_tap_is_told_while_its_capture_runs_and_of_its_own_backend_and_ring() {
        let mut tap = Asked(Cell::new(0));
        assert_eq!(ask::<Standard>(), None);
        let told = capture::<HostBytesBackend, Standard, _>(&mut tap, || (ask::<Standard>(), ask::<ConjugateInvariant>()));
        assert_eq!(told, (Some(true), None));
        assert_eq!(ask::<Standard>(), None);
        assert_eq!(tap.0.get(), 1);
    }

    #[test]
    fn a_tap_is_taken_out_while_it_is_told() {
        let mut tap = Asked(Cell::new(0));
        capture_pair::<HostBytesBackend, _>(&mut tap, || {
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
    fn a_capture_inside_another_gives_way_when_it_returns_or_unwinds() {
        let (mut outer, mut inner, mut unwound) = (Asked(Cell::new(0)), Asked(Cell::new(0)), Asked(Cell::new(0)));
        capture::<HostBytesBackend, Standard, _>(&mut outer, || {
            capture::<HostBytesBackend, Standard, _>(&mut inner, || assert_eq!(ask::<Standard>(), Some(true)));
            assert_eq!(ask::<Standard>(), Some(true));
            let result = catch_unwind(AssertUnwindSafe(|| {
                capture::<HostBytesBackend, Standard, _>(&mut unwound, || {
                    assert_eq!(ask::<Standard>(), Some(true));
                    panic!("unwinding out of a capture")
                })
            }));
            assert!(result.is_err());
            assert_eq!(ask::<Standard>(), Some(true));
            // A handler that unwinds leaves the tap installed for the capture it belongs to.
            let result = catch_unwind(AssertUnwindSafe(|| {
                super::with_tap::<HostBytesBackend, Standard, _>(|_, cache| {
                    cache.insert(7, &[1]);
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
