use std::panic::{AssertUnwindSafe, catch_unwind};

use poulpy_hal::{
    layouts::{Backend, CnvPVecL, DataView, Module, Ring, ScratchArena},
    source::Source,
};

use crate::{
    ComponentNoise,
    layouts::{Base2K, GLWE, GLWEPlaintextMeta, GLWETensor, TorusPrecision},
    test_suite::{decryption::panic_message, refuse_before_scratch},
};

/// Runs `call` on `state` and asserts it panics with exactly `message` and leaves `snapshot(state)` as it was.
pub(crate) fn assert_refusal<S, V: PartialEq>(
    message: &str,
    state: &mut S,
    snapshot: impl Fn(&S) -> V,
    call: impl FnOnce(&mut S),
) {
    let before = snapshot(state);
    let err = catch_unwind(AssertUnwindSafe(|| call(state))).expect_err("the call was accepted");
    assert_eq!(panic_message(&*err), message);
    assert!(snapshot(state) == before, "a refused call wrote into its destination");
}

/// Runs `call` on `state`, two fresh sources of `module` and exactly `bytes` of scratch poisoned with `0xA5`, and asserts it panics
/// with a message containing `message`, leaving `snapshot(state)`, both sources and every scratch byte as they were.
pub(crate) fn assert_refused_untouched<BE: Backend, S, V: PartialEq>(
    module: &Module<BE>,
    message: &str,
    bytes: usize,
    state: &mut S,
    snapshot: impl Fn(&S) -> V,
    call: impl FnOnce(&mut S, &mut Source, &mut Source, &mut ScratchArena<'_, BE>),
) {
    let before = snapshot(state);
    let (mut source_a, mut source_b) = (module.source([7u8; 32]), module.source([8u8; 32]));
    let err = refuse_before_scratch::<BE, ()>(bytes, |scratch| call(state, &mut source_a, &mut source_b, scratch))
        .expect_err("the call was accepted");
    assert!(
        panic_message(&*err).contains(message),
        "the call refused with another message"
    );
    assert!(snapshot(state) == before, "a refused call wrote into its destination");
    assert!(
        (source_a.next_u128(), source_b.next_u128())
            == (module.source([7u8; 32]).next_u128(), module.source([8u8; 32]).next_u128()),
        "a refused call drew from its sources"
    );
}

/// Data and metadata of a GLWE: everything a refused call must leave alone.
pub(crate) type GLWEState = (
    Vec<u8>,
    Option<ComponentNoise>,
    bool,
    Base2K,
    TorusPrecision,
    Option<GLWEPlaintextMeta>,
);

pub(crate) fn glwe_state<BE: Backend, Rg: Ring>(glwe: &GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>) -> GLWEState {
    (
        BE::to_host_bytes(glwe.data.data()),
        glwe.noise.clone(),
        glwe.canonical,
        glwe.base2k,
        glwe.k,
        glwe.plaintext_meta,
    )
}

pub(crate) fn glwe_tensor_state<BE: Backend, Rg: Ring>(
    tensor: &GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg>,
) -> (Vec<u8>, Base2K, TorusPrecision) {
    (BE::to_host_bytes(tensor.data.data()), tensor.base2k, tensor.k)
}

pub(crate) fn cnv_pvec_left_state<BE: Backend, Rg: Ring>(
    pvec: &CnvPVecL<BE::OwnedBuf, BE::DftWord, BE, Rg>,
) -> (Vec<u8>, usize, usize, usize) {
    (BE::to_host_bytes(pvec.data()), pvec.n(), pvec.cols(), pvec.size())
}
