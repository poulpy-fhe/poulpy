//! Differential scheme tests for a caller-selected pair of backends.
//!
//! Fixtures start in the coefficient domain and are transferred identically.
//! Each backend prepares its own keys and uses its own reported scratch budget.
//! The backend under test need not expose host-readable storage. Validation
//! against any already validated backend can establish transitive parity.

pub mod bdd;
pub mod blind_rotation;
pub mod circuit_bootstrapping;
pub mod lifecycle;

use poulpy_core::{
    ComponentNoise, Distribution, TransferInto,
    layouts::{
        GGSW, GGSWAlloc, GGSWInfos, GGSWLayout, GGSWPrepared, GGSWToBackendMut, GGSWToBackendRef, GLWE, GLWEAlloc, GLWEInfos,
        GLWELayout, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, prepared::GGLWEPreparedToBackendRef,
    },
};
use poulpy_hal::{
    layouts::{Backend, CopyFromHost, CopyToHost, DataView, HostBytesBackend, HostDataMut, Module, ScratchArena, ZnxViewMut},
    source::Source,
};

/// Storage operations needed to transfer test fixtures, without host-view bounds.
pub trait ParityBackend: Backend<ZnxWord = i64, OwnedBuf: CopyFromHost + CopyToHost> {}
impl<BE: Backend<ZnxWord = i64, OwnedBuf: CopyFromHost + CopyToHost>> ParityBackend for BE {}

/// Coefficient-domain representation including precision, noise estimate and allocated tails.
#[derive(PartialEq, Eq)]
pub(crate) struct GlweSnapshot {
    layout: GLWELayout,
    capacity: usize,
    noise: Option<ComponentNoise>,
    bytes: Vec<u8>,
}
impl std::fmt::Debug for GlweSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlweSnapshot")
            .field("layout", &self.layout)
            .field("capacity", &self.capacity)
            .field("noise", &self.noise)
            .finish()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct GgswSnapshot {
    layout: GGSWLayout,
    rows: Vec<GlweSnapshot>,
}

/// Asserts evaluation outputs carry no noise tag, which equality between backends would miss.
pub(crate) fn assert_untagged<'a>(label: &str, outputs: impl IntoIterator<Item = &'a GlweSnapshot>) {
    for (i, output) in outputs.into_iter().enumerate() {
        assert!(output.noise.is_none(), "{label} output {i} kept a noise tag");
    }
}

pub(crate) fn snapshot_glwe<BE: Backend<ZnxWord = i64>, A: GLWEToBackendRef<BE>>(ct: &A) -> GlweSnapshot {
    let view = ct.to_backend_ref();
    let mut bytes = vec![0; view.n().as_usize() * (view.rank().as_usize() + 1) * view.max_size() * size_of::<i64>()];
    BE::copy_view_to_host(view.data().data(), &mut bytes);
    GlweSnapshot {
        layout: view.glwe_layout(),
        capacity: view.max_size(),
        noise: view.noise(),
        bytes,
    }
}

#[derive(PartialEq, Eq)]
pub(crate) struct PreparedBitSnapshot {
    layout: GGSWLayout,
    noise: Option<ComponentNoise>,
    bytes: Vec<u8>,
}

pub(crate) fn snapshot_prepared_bits<BE: Backend>(bits: &[GGSWPrepared<BE::OwnedBuf, BE>]) -> Vec<PreparedBitSnapshot> {
    bits.iter()
        .map(|bit| PreparedBitSnapshot {
            layout: bit.ggsw_layout(),
            noise: bit.noise(),
            bytes: BE::to_host_bytes(bit.data().data()),
        })
        .collect()
}

pub(crate) fn snapshot_ggsw<BE: Backend<ZnxWord = i64>, A: GGSWToBackendRef<BE>>(ct: &A) -> GgswSnapshot {
    let view = ct.to_backend_ref();
    let mut rows = Vec::new();
    for row in 0..view.dnum().as_usize() {
        for col in 0..=view.rank().as_usize() {
            rows.push(snapshot_glwe::<BE, _>(&view.at_view(row, col)));
        }
    }
    GgswSnapshot {
        layout: view.ggsw_layout(),
        rows,
    }
}

/// Uniform digits in `[-2^(base2k-1), 2^(base2k-1))`, as the backend mask sampler draws them.
pub fn fill_digits(digits: &mut [i64], base2k: usize, source: &mut Source) {
    let pow2k: u64 = 1 << base2k;
    for digit in digits {
        *digit = source.next_u64n(pow2k, pow2k - 1) as i64 - (pow2k >> 1) as i64;
    }
}

fn canonicalize(ct: &mut GLWE<impl HostDataMut, i64>) {
    let base = ct.base2k().as_usize();
    let live = ct.k().as_usize().div_ceil(base);
    let pad = (base - ct.k().as_usize() % base) % base;
    for col in 0..=ct.rank().as_usize() {
        if pad != 0 && live != 0 {
            for digit in ct.data_mut().at_mut(col, live - 1) {
                *digit &= !0i64 << pad;
            }
        }
        for limb in live..ct.max_size() {
            ct.data_mut().at_mut(col, limb).fill(0);
        }
    }
}

pub(crate) fn fixture_glwe<BE: ParityBackend>(module: &Module<BE>, infos: &impl GLWEInfos, seed: u8) -> GLWE<BE::OwnedBuf, i64> {
    let host = Module::<HostBytesBackend>::new(module.n() as u64);
    let mut input = host.glwe_alloc_from_infos(infos);
    fill_digits(
        input.data_mut().raw_mut(),
        infos.base2k().as_usize(),
        &mut module.source([seed; 32]),
    );
    canonicalize(&mut input);
    // A fresh estimate, so an evaluation output that keeps a stale one fails the comparison.
    let noise = ComponentNoise::from_secret_at(Distribution::TernaryProb(0.5), infos.k(), infos.rank().as_usize());
    GLWEToBackendMut::<HostBytesBackend>::set_noise(&mut input, Some(noise));
    let mut output = module.glwe_alloc_from_infos(infos);
    input.transfer_into(&mut output);
    output
}

pub(crate) fn fixture_ggsw<BE: ParityBackend>(module: &Module<BE>, infos: &impl GGSWInfos, seed: u8) -> GGSW<BE::OwnedBuf, i64> {
    let host = Module::<HostBytesBackend>::new(module.n() as u64);
    let mut input = host.ggsw_alloc_from_infos(infos);
    let mut source = module.source([seed; 32]);
    for row in 0..input.dnum().as_usize() {
        for col in 0..=input.rank().as_usize() {
            let mut glwe = input.at_mut(row, col);
            fill_digits(glwe.data_mut().raw_mut(), infos.base2k().as_usize(), &mut source);
            canonicalize(&mut glwe);
        }
    }
    // Tagged after filling, since mutable row access clears the tag.
    let noise = ComponentNoise::from_secret_at(Distribution::TernaryProb(0.5), infos.k(), infos.rank().as_usize());
    GGSWToBackendMut::<HostBytesBackend>::set_noise(&mut input, Some(noise));
    let mut output = module.ggsw_alloc_from_infos(infos);
    input.transfer_into(&mut output);
    output
}

/// Runs `call` and asserts that it panics with exactly `message`, formatted or static.
pub(crate) fn assert_panics_with<R>(message: &str, call: impl FnOnce() -> R) {
    let payload = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(_) => panic!("expected a panic with \"{message}\""),
        Err(payload) => payload,
    };
    let actual = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or_default();
    assert_eq!(actual, message);
}

/// Runs `call` one byte below its query `bytes`, expecting the panic `message`; a zero query has no shorter arena.
pub(crate) fn assert_short_scratch_panics<BE: Backend, R>(
    bytes: usize,
    message: &str,
    call: impl FnOnce(&mut ScratchArena<'_, BE>) -> R,
) {
    if let Some(short) = bytes.checked_sub(1) {
        assert_panics_with(message, || poulpy_core::test_suite::with_scratch::<BE, _>(short, call));
    }
}

/// Bytes of the backend buffer behind a prepared GGLWE.
pub(crate) fn gglwe_prepared_bytes<BE: Backend, K: GGLWEPreparedToBackendRef<BE>>(key: &K) -> usize {
    BE::len_bytes_ref(key.to_backend_ref().data().data())
}
