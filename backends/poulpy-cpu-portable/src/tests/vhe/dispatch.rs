//! The test marker delegates storage and arithmetic to FFT64. Its larger query and call
//! log make both the tapped composition and its refusal paths observable.

use std::{
    cell::RefCell,
    panic::{AssertUnwindSafe, catch_unwind},
};

use crate::FFT64Portable as Base;
use poulpy_hal::{
    api::ScratchOwnedAlloc,
    execution::ScratchWorkers,
    layouts::{
        Backend, Module, ScratchArena, ScratchOwned, Standard, VecZnxBackendMut, VecZnxBackendRef, ZnxView, ZnxViewMut,
        vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
    oep::HalVecZnxImpl,
    sampling::Noise,
    source::{PrivateSeed, Source},
};
use poulpy_vhe::capture::{Capturing, ColumnEvent, Tap, capture_ring};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Meter;
impl ScratchWorkers for Meter {}
poulpy_hal::impl_backend_from!(Meter, Base);

type C = Capturing<Meter>;
type Out<'a> = VecZnxBackendMut<'a, Meter, Standard>;
type Input<'a> = VecZnxBackendRef<'a, Meter, Standard>;

thread_local! {
    static CALLS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
}

fn take_calls() -> Vec<&'static str> {
    CALLS.take()
}

macro_rules! delegate {
    ($name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {
        fn $name(m: &Module<Self>, $($arg: $ty),*) $(-> $ret)? {
            CALLS.with_borrow_mut(|calls| calls.push(stringify!($name)));
            <Base as HalVecZnxImpl<Standard>>::$name(m.reinterpret(), $($arg),*)
        }
    };
}

macro_rules! with_scratch {
    ($name:ident($($arg:ident: $ty:ty),*)) => {
        fn $name(m: &Module<Self>, $($arg: $ty,)* scratch: &mut ScratchArena<'_, Self>) {
            CALLS.with_borrow_mut(|calls| calls.push(stringify!($name)));
            <Base as HalVecZnxImpl<Standard>>::$name(m.reinterpret(), $($arg,)* &mut scratch.borrow().into_backend())
        }
    };
}

const EXTRA: usize = 256;

// Charge the extra bytes in the selected shift so replacing it by its derived body
// is visible both in the call log and at one byte below the family query.
macro_rules! metered_shift {
    ($name:ident, $derived:ident) => {
        fn $name(
            m: &Module<Self>,
            b: usize,
            k: usize,
            res: &mut Out<'_>,
            i: usize,
            a: &Input<'_>,
            j: usize,
            scratch: &mut ScratchArena<'_, Self>,
        ) {
            CALLS.with_borrow_mut(|calls| calls.push(stringify!($name)));
            let (_, mut rest) = scratch.borrow().split_at(EXTRA);
            poulpy_hal::oep::$derived::<Self, Standard>(m, b, k, res, i, a, j, &mut rest)
        }
    };
}

// SAFETY: all views, handles and scratch use Base's representation. Every required
// operation forwards unchanged, and each shift query covers its extra scratch.
unsafe impl HalVecZnxImpl<Standard> for Meter {
    delegate!(vec_znx_zero(r: &mut Out<'_>, i: usize));
    delegate!(vec_znx_normalize_tmp_bytes() -> usize);
    with_scratch!(vec_znx_normalize(r: &mut Out<'_>, b: usize, k: usize, offset: i64, i: usize, a: &Input<'_>, ab: usize, j: usize));
    with_scratch!(vec_znx_normalize_assign(b: usize, k: usize, offset: i64, r: &mut Out<'_>, i: usize));
    delegate!(vec_znx_gadget_decompose_tmp_bytes() -> usize);
    with_scratch!(vec_znx_gadget_decompose(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize, b: usize, k: usize));
    delegate!(vec_znx_add(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize, b: &Input<'_>, k: usize));
    delegate!(vec_znx_add_assign(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize));
    delegate!(vec_znx_sub(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize, b: &Input<'_>, k: usize));
    delegate!(vec_znx_sub_assign(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize));
    delegate!(vec_znx_sub_negate_assign(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize));
    delegate!(vec_znx_negate(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize));
    delegate!(vec_znx_negate_assign(r: &mut Out<'_>, i: usize));
    delegate!(vec_znx_automorphism(k: i64, r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize));
    delegate!(vec_znx_automorphism_assign_tmp_bytes() -> usize);
    with_scratch!(vec_znx_automorphism_assign(k: i64, r: &mut Out<'_>, i: usize));
    delegate!(vec_znx_switch_ring(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize));
    delegate!(vec_znx_copy(r: &mut Out<'_>, i: usize, a: &Input<'_>, j: usize));
    delegate!(vec_znx_fill_uniform_source(b: usize, k: usize, r: &mut Out<'_>, i: usize, source: &mut Source));
    delegate!(vec_znx_add_noise(b: usize, k: usize, r: &mut Out<'_>, i: usize, noise: Noise, seed: &PrivateSeed));

    metered_shift!(vec_znx_lsh, vec_znx_lsh_derived);
    metered_shift!(vec_znx_rsh, vec_znx_rsh_derived);

    fn vec_znx_lsh_tmp_bytes(m: &Module<Self>, size: usize) -> usize {
        <Base as HalVecZnxImpl<Standard>>::vec_znx_lsh_tmp_bytes(m.reinterpret(), size) + EXTRA
    }
    fn vec_znx_rsh_tmp_bytes(m: &Module<Self>, size: usize) -> usize {
        <Base as HalVecZnxImpl<Standard>>::vec_znx_rsh_tmp_bytes(m.reinterpret(), size) + EXTRA
    }
}

#[derive(Default)]
struct Events(Vec<usize>);
impl<B: Backend> Tap<B, Standard> for Events {
    fn column(&mut self, _: &Module<B>, _: ColumnEvent, _: &VecZnxBackendRef<'_, B>, col: usize) {
        self.0.push(col);
    }
}

/// What `call` panics with, or `None` when it returns.
fn refusal(call: impl FnOnce()) -> Option<String> {
    let err = catch_unwind(AssertUnwindSafe(call)).err()?;
    let message = err
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| err.downcast_ref::<String>().map(String::as_str));
    Some(message.expect("a refusal panics with a message").to_owned())
}

/// The calls of the marker since the last one, its queries left out.
fn calls_made() -> Vec<&'static str> {
    let mut calls = take_calls();
    calls.retain(|name| !name.ends_with("_tmp_bytes"));
    calls
}

#[test]
fn test_tapped_shifts_preserve_queries_and_refuse_as_the_base() {
    let base = Module::<Base>::new(16);
    let cm = base.reinterpret::<C>();
    let lhs = C::vec_znx_lsh_tmp_bytes(cm, 1);
    let rhs = C::vec_znx_rsh_tmp_bytes(cm, 1);
    assert_eq!(
        lhs,
        <Base as HalVecZnxImpl<Standard>>::vec_znx_lsh_tmp_bytes(&base, 1) + EXTRA
    );
    assert_eq!(
        rhs,
        <Base as HalVecZnxImpl<Standard>>::vec_znx_rsh_tmp_bytes(&base, 1) + EXTRA
    );
    let mut a = vec_znx_alloc_zeroed::<Meter, Standard>(16, 1, 1);
    a.at_mut(0, 0)[0] = 4;
    let input = vec_znx_backend_ref::<Meter, Standard>(&a);
    type Shift = fn(&Module<C>, usize, usize, &mut Out<'_>, usize, &Input<'_>, usize, &mut ScratchArena<'_, C>);
    for (shift, bytes, selected, accumulate, expected) in [
        (C::vec_znx_lsh_add as Shift, lhs, "vec_znx_lsh", "vec_znx_add_assign", 25),
        (C::vec_znx_lsh_sub, lhs, "vec_znx_lsh", "vec_znx_sub_assign", 9),
        (C::vec_znx_rsh_add, rhs, "vec_znx_rsh", "vec_znx_add_assign", 19),
        (C::vec_znx_rsh_sub, rhs, "vec_znx_rsh", "vec_znx_sub_assign", 15),
    ] {
        let path = [selected, "vec_znx_normalize", accumulate];
        for (len, col, error, count) in [
            (bytes - EXTRA - 1, 0, Some("insufficient scratch arena capacity"), 0),
            (bytes - 1, 0, Some("insufficient scratch arena capacity"), 1),
            (bytes, 1, Some("column index out of bounds"), 2),
            (bytes, 0, None, 3),
        ] {
            let mut scratch = ScratchOwned::<C>::alloc(bytes);
            let mut run = |tapped: bool| {
                let mut r = vec_znx_alloc_zeroed::<Meter, Standard>(16, 1, 1);
                r.at_mut(0, 0).fill(17);
                let mut events = Events::default();
                take_calls();
                let mut call = || {
                    shift(
                        cm,
                        8,
                        1,
                        &mut vec_znx_backend_mut::<Meter, Standard>(&mut r),
                        col,
                        &input,
                        0,
                        &mut scratch.arena().split_at(len).0,
                    )
                };
                let refused = if tapped {
                    refusal(|| capture_ring::<Meter, Standard, _>(&mut events, call))
                } else {
                    refusal(&mut call)
                };
                (refused, calls_made(), events.0, r.at(0, 0)[0])
            };
            let (untapped, untapped_calls, _, untapped_result) = run(false);
            let (refused, calls, events, result) = run(true);
            assert_eq!(refused.as_deref(), error);
            assert_eq!(untapped.as_deref(), error);
            assert_eq!(result, untapped_result);
            assert_eq!(calls, &path[..count]);
            assert_eq!(calls, untapped_calls);
            if error.is_some() {
                assert!(events.is_empty());
                assert_eq!(result, 17);
            } else {
                assert_eq!(events, [0]);
                assert_eq!(result, expected);
            }
        }
    }
}

#[test]
fn test_tapped_fill_calls_the_base_once_per_column_and_sub_preserves_order() {
    let base = Module::<Base>::new(16);
    let cm = base.reinterpret::<C>();
    let mut a = vec_znx_alloc_zeroed::<Meter, Standard>(16, 3, 1);
    let mut source = base.public_mask_source([42; 32].into());
    let mut events = Events::default();
    take_calls();
    capture_ring::<Meter, Standard, _>(&mut events, || {
        C::vec_znx_fill_uniform_source_all(cm, 8, 8, &mut a, &mut source);
    });
    assert_eq!(take_calls(), ["vec_znx_fill_uniform_source"; 3]);
    assert_eq!(events.0, [0, 1, 2]);
    a.at_mut(0, 0)[0] = 7;
    a.at_mut(1, 0)[0] = 1;
    let input = vec_znx_backend_ref::<Meter, Standard>(&a);
    let mut out = vec_znx_alloc_zeroed::<Meter, Standard>(16, 1, 1);
    C::vec_znx_sub(
        cm,
        &mut vec_znx_backend_mut::<Meter, Standard>(&mut out),
        0,
        &input,
        0,
        &input,
        1,
    );
    assert_eq!(take_calls(), ["vec_znx_sub"]);
    assert_eq!(out.at(0, 0)[0], 6);
}

// A typed draw under another PRNG than the module's, Poseidon2 on a ChaCha8 module.
#[cfg(feature = "enable-poseidon2")]
mod typed_draw {
    use poulpy_hal::{
        api::VecZnxBigAlloc,
        layouts::{DataView, VecZnxBigToBackendMut},
        oep::HalSamplingImpl,
        sampling::Distribution,
        test_suite::scalar_znx_backend_mut,
    };

    use super::*;
    use crate::Poseidon2;

    /// Counts the reports of every kind.
    #[derive(Default)]
    struct Reports(usize);

    impl<B: Backend> Tap<B, Standard> for Reports {
        fn column(&mut self, _: &Module<B>, _: ColumnEvent, _: &VecZnxBackendRef<'_, B>, _: usize) {
            self.0 += 1;
        }
        fn noised(
            &mut self,
            _: &Module<B>,
            _: &VecZnxBackendRef<'_, B>,
            _: usize,
            _: usize,
            _: usize,
            _: Noise,
            _: &PrivateSeed,
        ) {
            self.0 += 1;
        }
        fn sampled(&mut self, _: &Module<B>, _: (usize, usize), _: usize, _: usize, _: Noise, _: &PrivateSeed) {
            self.0 += 1;
        }
    }

    /// Under a tap, a typed draw `draw` into `res` refused before it draws or reports, and drawn with no tap.
    fn check_typed_draw<D>(res: &mut D, draw: impl Fn(&mut D), bytes: impl Fn(&D) -> Vec<u8>) {
        let zero = bytes(res);
        let mut tap = Reports::default();
        let refused = refusal(|| capture_ring::<Base, Standard, _>(&mut tap, || draw(res)));
        assert_eq!(refused.as_deref(), Some("typed sampling PRNG differs from the module"));
        assert_eq!(tap.0, 0);
        assert_eq!(bytes(res), zero);
        draw(res);
        assert_ne!(bytes(res), zero);
    }

    #[test]
    fn test_typed_draw_must_use_the_module_generator_while_tapped() {
        type P = Capturing<Base>;
        let m = Module::<Base>::new(16);
        let cm = m.reinterpret::<P>();
        <Base as HalSamplingImpl<Poseidon2>>::prepare_prng();
        let (noise, seed) = (Noise::CenteredBinomial { eta: 4 }, PrivateSeed::from([5; 32]));
        check_typed_draw(
            &mut vec_znx_alloc_zeroed::<Base, Standard>(16, 1, 1),
            |r| {
                <P as HalSamplingImpl<Poseidon2>>::vec_znx_add_noise(
                    cm,
                    8,
                    8,
                    &mut vec_znx_backend_mut::<Base, Standard>(r),
                    0,
                    noise,
                    &seed,
                )
            },
            |r| Base::to_host_bytes(r.data()),
        );
        check_typed_draw(
            &mut cm.vec_znx_big_alloc::<Standard>(16, 1, 1),
            |r| <P as HalSamplingImpl<Poseidon2>>::vec_znx_big_add_noise(cm, 8, 8, &mut r.to_backend_mut(), 0, noise, &seed),
            |r| Base::to_host_bytes(r.data()),
        );
        // A probabilistic ternary fill reports its column.
        check_typed_draw(
            &mut cm.scalar_znx_alloc::<Standard>(16, 1),
            |r| {
                <P as HalSamplingImpl<Poseidon2>>::scalar_znx_fill_distribution(
                    cm,
                    &mut scalar_znx_backend_mut::<P, Standard>(r),
                    0,
                    Distribution::TernaryProb(0.5),
                    &seed,
                )
            },
            |r| Base::to_host_bytes(r.data()),
        );
    }
}
