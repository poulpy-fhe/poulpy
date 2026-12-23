//! The tracing backend type, its module handle and its host byte storage.

use std::{
    mem,
    ptr::NonNull,
    sync::{Mutex, MutexGuard, PoisonError},
    thread,
};

use poulpy_hal::{
    AlignedBuf, alloc_aligned,
    execution::{ScratchWorkers, SerialTaskExecutor},
    layouts::{Backend, EncodedRole, Host, Module, Ring, VecZnxBackendMut, VecZnxShape, ZnxView},
    oep::HalModuleImpl,
    prng::PRNGId,
    source::Source,
    wipe_bytes,
};
use poulpy_vhe::layouts::CircuitValueLayout;

use crate::{limbs, state::State};

#[cfg(feature = "enable-ckks")]
use poulpy_hal::layouts::ModulePlanCache;

/// A backend that computes symbols: its kernels write, in the first word of every limb, what the limb is in terms
/// of the values of a circuit, and state a node at every normalization. It computes no number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tracer;

/// The run a module traces.
pub struct Handle {
    #[cfg(feature = "enable-ckks")]
    pub(crate) plans: ModulePlanCache,
    state: Mutex<State>,
}

pub(crate) fn handle(module: &Module<Tracer>) -> &Handle {
    // SAFETY: the module owns the initialized handle throughout this shared borrow.
    unsafe { &*module.ptr() }
}

/// The run `module` traces.
pub(crate) fn state(module: &Module<Tracer>) -> MutexGuard<'_, State> {
    let state = handle(module)
        .state
        .lock()
        .unwrap_or_else(|_| panic!("a traced run panicked"));
    if state.scope.is_some_and(|scope| scope.owner != thread::current().id()) {
        // A refused call must leave the owner's run usable.
        drop(state);
        panic!("only the thread running with_constants may trace on this module");
    }
    state
}

/// Restore scoped metadata even when a traced kernel poisoned the run.
pub(crate) fn restore_state(module: &Module<Tracer>) -> MutexGuard<'_, State> {
    handle(module).state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A scope saves operand indices of the current run.
fn outside_scope(state: MutexGuard<'_, State>) -> MutexGuard<'_, State> {
    if state.scope.is_some() {
        drop(state);
        panic!("a traced run cannot begin or end inside with_constants");
    }
    state
}

/// Drops the run `module` traces, one a refused kernel left half written included.
pub(crate) fn reset(module: &Module<Tracer>) {
    let mut state = outside_scope(restore_state(module));
    *state = State::new();
    handle(module).state.clear_poison();
}

/// The run `module` traced, which then traces a new one.
pub(crate) fn take(module: &Module<Tracer>) -> State {
    mem::replace(&mut *outside_scope(state(module)), State::new())
}

// SAFETY: both rings share one synchronized symbolic state. Symbolic transforms
// require no degree-specific tables.
unsafe impl HalModuleImpl for Tracer {
    fn new(n: u64) -> Module<Self> {
        let ptr = NonNull::from(Box::leak(Box::new(Handle {
            #[cfg(feature = "enable-ckks")]
            plans: Default::default(),
            state: Mutex::new(State::new()),
        })));
        // SAFETY: transfer the initialized box to the module as its sole owner.
        unsafe { Module::from_nonnull(ptr, n) }
    }
}

impl ScratchWorkers for Tracer {}

impl Backend for Tracer {
    const MIN_DEGREE: usize = 1;
    const DFT_LIMBS_CONTIGUOUS: bool = true;

    type TaskExecutor = SerialTaskExecutor;
    type DftWord = i64;
    type ZnxWord = i64;
    type BigWord = i64;
    type OwnedBuf = AlignedBuf;
    type BufRef<'a> = &'a [u8];
    type BufMut<'a> = &'a mut [u8];
    type Handle = Handle;
    type Location = Host;

    // The circuit is symbolic, but a run still draws its seeds on the host: under the portable PRNGs.
    fn source(_module: &Module<Self>, prng: PRNGId, seed: [u8; 32]) -> Source {
        poulpy_cpu_portable::source_under(prng, seed)
    }

    fn declare_encoded<Rg: Ring>(
        module: &Module<Self>,
        role: EncodedRole,
        base2k: usize,
        a: &mut VecZnxBackendMut<'_, Self, Rg>,
        col: usize,
    ) {
        let layout = CircuitValueLayout {
            n: a.n(),
            base2k,
            size: a.size(),
        };
        let mut state = state(module);
        // The column holds its digits until the symbols replace them.
        let value = state.encoded::<Rg>(role, layout, true, || {
            let limbs = || (0..a.size()).map(|j| a.at(col, j));
            let digits = !limbs().any(limbs::is_symbolic);
            digits.then(|| limbs().flatten().copied().collect())
        });
        limbs::write(&mut state, a, col, Some(value));
    }

    fn alloc_bytes(len: usize) -> AlignedBuf {
        alloc_aligned::<u8>(len)
    }
    fn from_host_bytes(bytes: &[u8]) -> AlignedBuf {
        AlignedBuf::from(bytes)
    }
    fn to_host_bytes(buf: &AlignedBuf) -> Vec<u8> {
        buf.to_vec()
    }
    fn copy_to_host(buf: &AlignedBuf, dst: &mut [u8]) {
        dst.copy_from_slice(&buf[..dst.len()]);
    }
    fn copy_from_host(buf: &mut AlignedBuf, src: &[u8]) {
        buf[..src.len()].copy_from_slice(src);
        buf[src.len()..].fill(0);
    }
    fn copy_view_to_host(buf: &&[u8], dst: &mut [u8]) {
        dst.copy_from_slice(&buf[..dst.len()]);
    }
    fn copy_host_to_view(buf: &mut &mut [u8], src: &[u8]) {
        buf[..src.len()].copy_from_slice(src);
        buf[src.len()..].fill(0);
    }
    fn wipe_view(buf: &mut &mut [u8]) {
        wipe_bytes(buf);
    }
    fn len_bytes(buf: &AlignedBuf) -> usize {
        buf.len()
    }
    fn try_check_znx_column<W>(view: &Self::BufRef<'_>, shape: VecZnxShape, col: usize) -> Result<(), &'static str> {
        shape.try_check_host_column::<W>(view, col)
    }
    fn len_bytes_ref(buf: &&[u8]) -> usize {
        buf.len()
    }
    fn len_bytes_mut(buf: &&mut [u8]) -> usize {
        buf.len()
    }
    fn view(buf: &AlignedBuf) -> &[u8] {
        buf.as_slice()
    }
    fn view_ref<'a, 'b>(buf: &'a &'b [u8]) -> &'a [u8]
    where
        Self: 'b,
    {
        buf
    }
    fn view_ref_mut<'a, 'b>(buf: &'a &'b mut [u8]) -> &'a [u8]
    where
        Self: 'b,
    {
        buf
    }
    fn view_mut_ref<'a, 'b>(buf: &'a mut &'b mut [u8]) -> &'a mut [u8]
    where
        Self: 'b,
    {
        buf
    }
    fn view_mut(buf: &mut AlignedBuf) -> &mut [u8] {
        buf.as_mut_slice()
    }
    fn region(buf: &AlignedBuf, offset: usize, len: usize) -> &[u8] {
        &buf[offset..offset + len]
    }
    fn region_mut(buf: &mut AlignedBuf, offset: usize, len: usize) -> &mut [u8] {
        buf.region_mut(offset, len)
    }
    fn region_ref<'a, 'b>(buf: &'a &'b [u8], offset: usize, len: usize) -> &'a [u8]
    where
        Self: 'b,
    {
        &buf[offset..offset + len]
    }
    fn region_ref_mut<'a, 'b>(buf: &'a &'b mut [u8], offset: usize, len: usize) -> &'a [u8]
    where
        Self: 'b,
    {
        &buf[offset..offset + len]
    }
    fn region_mut_ref<'a, 'b>(buf: &'a mut &'b mut [u8], offset: usize, len: usize) -> &'a mut [u8]
    where
        Self: 'b,
    {
        &mut buf[offset..offset + len]
    }
    unsafe fn destroy(handle: NonNull<Handle>) {
        // SAFETY: the module returns the box from `new` exactly once on drop.
        drop(unsafe { Box::from_raw(handle.as_ptr()) });
    }
}
