//! Recording and replay on the device, with real graphs.

use std::{
    cell::RefCell,
    panic::{AssertUnwindSafe, catch_unwind},
};

use poulpy_hal::{
    api::{
        ScratchOwnedAlloc, VecZnxAddAssign, VecZnxBigAlloc, VecZnxBigNormalizeCarryTmpBytes, VecZnxDftAlloc, VecZnxDftApply,
        VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{
        Backend, ConjugateInvariant, DataView, DataViewMut, Module, Ring, RoundingCarry, RoundingWitness, ScratchOwned, Standard,
        VecZnx, VecZnxBigToBackendMut, VecZnxDftToBackendMut, rounding_remainder_size,
    },
    test_suite::{vec_znx_backend_mut, vec_znx_backend_ref},
};

use super::Runtime;
use crate::{
    Replay,
    runtime::{Label, RuntimeDevice, Tracer, access},
};

type Gpu = crate::NTT4x30Gpu<Runtime>;
type Vector = VecZnx<<Gpu as Backend>::OwnedBuf, i64>;

const N: usize = 64;

fn vector(values: impl Fn(usize) -> i64, size: usize) -> Vector {
    let coefficients: Vec<i64> = (0..N * size).map(values).collect();
    VecZnx::from_data(Gpu::from_host_bytes(bytemuck::cast_slice(&coefficients)), N, 1, size)
}

fn read(vector: &Vector) -> Vec<i64> {
    bytemuck::pod_collect_to_vec::<u8, i64>(&Gpu::to_host_bytes(vector.data()))[..N * vector.size()].to_vec()
}

fn add_assign(module: &Module<Gpu>, res: &mut Vector, a: &Vector) {
    module.vec_znx_add_assign(
        &mut vec_znx_backend_mut::<Gpu, Standard>(res),
        0,
        &vec_znx_backend_ref::<Gpu, Standard>(a),
        0,
    );
}

/// A body of two launches on `res`, one of them through a temporary it allocates.
fn body(module: &Module<Gpu>, res: &mut Vector, a: &Vector) {
    add_assign(module, res, a);
    let mut dft = module.vec_znx_dft_alloc(N, 1, res.size());
    module.vec_znx_dft_apply(
        1,
        0,
        &mut dft.to_backend_mut(),
        0,
        &vec_znx_backend_ref::<Gpu, Standard>(res),
        0,
    );
}

#[test]
fn a_replay_redoes_the_closure() {
    let module = Module::<Gpu>::new(N as u64);
    let a = vector(|i| i as i64, 2);
    let mut res = vector(|_| 1, 2);
    {
        let mut replay = Replay::<Runtime>::record(|| body(&module, &mut res, &a));
        // The closure ran twice, once for its effect and once recorded; the replays run the graph.
        assert!(replay.is_graph());
        // The addition and the transform; the fill of the temporary is its allocation's.
        assert_eq!(replay.launches(), 2);
        let host = replay.host_events();
        assert_eq!((host.reads, host.writes, host.syncs, host.allocations), (0, 0, 0, 1));
        // The recording holds the temporary of the body.
        assert_ne!(replay.retained_bytes(), 0);
        let before = crate::launch_counters().replays;
        replay.replay();
        replay.replay();
        // Other tests may replay meanwhile.
        assert!(crate::launch_counters().replays >= before + 2);
    }
    let want: Vec<i64> = (0..2 * N).map(|i| 1 + 3 * i as i64).collect();
    assert_eq!(read(&res), want);
}

/// A zeroed buffer allocated before the recording and first used by the body:
/// both runs of the recording issue the same launches, so it records a graph
/// the check accepts, and the replays add to the zeros once each.
#[test]
fn a_fresh_operand_records_a_graph() {
    let module = Module::<Gpu>::new(N as u64);
    let a = vector(|i| i as i64, 2);
    let mut res: Vector = VecZnx::from_data(Gpu::alloc_zeroed_bytes(N * 2 * size_of::<i64>()), N, 1, 2);
    {
        let mut replay = Replay::<Runtime>::record(|| add_assign(&module, &mut res, &a));
        assert!(replay.is_graph());
        replay.check();
        replay.replay();
    }
    let want: Vec<i64> = (0..2 * N).map(|i| 3 * i as i64).collect();
    assert_eq!(read(&res), want);
}

#[test]
fn a_check_accepts_a_closure_that_repeats_itself() {
    let module = Module::<Gpu>::new(N as u64);
    let a = vector(|i| i as i64, 2);
    let mut res = vector(|_| 1, 2);
    let mut replay = Replay::<Runtime>::record(|| body(&module, &mut res, &a));
    // The temporary is another allocation at each call: it is named by its order in the body.
    replay.check();
    replay.check();
}

#[test]
#[should_panic(expected = "does not repeat its recording")]
fn a_check_catches_a_closure_that_changes() {
    let module = Module::<Gpu>::new(N as u64);
    let a = vector(|i| i as i64, 2);
    let mut res = vector(|_| 1, 2);
    let mut calls = 0;
    let mut replay = Replay::<Runtime>::record(|| {
        calls += 1;
        body(&module, &mut res, &a);
        if calls == 3 {
            // Host-side state the closure did not restore changes what it launches.
            body(&module, &mut res, &a);
        }
    });
    replay.check();
}

#[test]
fn a_closure_that_touches_the_host_is_called_at_every_replay() {
    let module = Module::<Gpu>::new(N as u64);
    let a = vector(|i| i as i64, 2);
    let res = RefCell::new(vector(|_| 1, 2));
    let mut replay = Replay::<Runtime>::record(|| {
        add_assign(&module, &mut res.borrow_mut(), &a);
        assert_eq!(read(&res.borrow()).len(), 2 * N);
    });
    assert!(!replay.is_graph());
    assert_eq!((replay.host_events().reads, replay.retained_bytes()), (1, 0));
    replay.replay();
    drop(replay);
    let want: Vec<i64> = (0..2 * N).map(|i| 1 + 2 * i as i64).collect();
    assert_eq!(read(&res.borrow()), want);
}

#[test]
fn a_replay_calls_the_closure_once_a_bound_buffer_is_dropped() {
    let module = Module::<Gpu>::new(N as u64);
    let a = RefCell::new(vector(|i| i as i64, 2));
    let res = RefCell::new(vector(|_| 1, 2));
    let mut replay = Replay::<Runtime>::record(|| body(&module, &mut res.borrow_mut(), &a.borrow()));
    replay.replay();
    assert!(replay.is_graph());
    assert_ne!(replay.retained_bytes(), 0);
    // The closure now binds another buffer: the graph would add the old one.
    *a.borrow_mut() = vector(|i| 5 * i as i64, 2);
    assert!(!replay.is_graph());
    replay.replay();
    // The recording went, with the memory it held.
    assert_eq!(replay.retained_bytes(), 0);
    replay.replay();
    drop(replay);
    let want: Vec<i64> = (0..2 * N).map(|i| 1 + (2 + 10) * i as i64).collect();
    assert_eq!(read(&res.borrow()), want);
}

/// A capture window records the launches of every thread: the launches of
/// another thread must wait for it and still take effect.
#[test]
fn another_thread_keeps_its_launches_while_a_closure_is_recorded() {
    const ROUNDS: usize = 400;
    let module = Module::<Gpu>::new(N as u64);
    let one = vector(|_| 1, 1);
    let mut other = vector(|_| 0, 1);
    let a = vector(|i| i as i64, 2);
    let mut res = vector(|_| 0, 2);
    let mut graphs = 0;
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            for _ in 0..ROUNDS {
                add_assign(&module, &mut other, &one);
            }
        });
        while !worker.is_finished() {
            let mut replay = Replay::<Runtime>::record(|| body(&module, &mut res, &a));
            replay.replay();
            graphs += replay.is_graph() as usize;
        }
    });
    assert_ne!(graphs, 0);
    assert_eq!(read(&other), vec![ROUNDS as i64; N]);
    // Each round added `a` twice: the recorded call and its replay.
    let want: Vec<i64> = (0..2 * N).map(|i| (2 * graphs * i) as i64).collect();
    assert_eq!(read(&res), want);
}

#[test]
fn a_closure_that_panics_leaves_the_device_usable() {
    let module = Module::<Gpu>::new(N as u64);
    let a = vector(|i| i as i64, 2);
    let mut res = vector(|_| 1, 2);
    let mut calls = 0;
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        Replay::<Runtime>::record(|| {
            calls += 1;
            body(&module, &mut res, &a);
            // The second call is the recorded run, inside the capture window.
            assert!(calls < 2, "the recorded run fails");
        });
    }));
    assert!(panicked.is_err());
    // Launches execute again, and reads are served.
    add_assign(&module, &mut res, &a);
    let want: Vec<i64> = (0..2 * N).map(|i| 1 + 2 * i as i64).collect();
    assert_eq!(read(&res), want);
}

/// A buffer a thread-local holds drops when its thread exits, after the parking list a later drop
/// set up on that thread is gone: it is released without parking and the thread exits cleanly.
#[test]
fn a_buffer_dropped_at_thread_exit_is_released() {
    thread_local! {
        static HELD: RefCell<Option<crate::runtime::GpuBuf<Runtime>>> = const { RefCell::new(None) };
    }
    std::thread::spawn(|| {
        HELD.with_borrow_mut(|held| *held = Some(crate::runtime::GpuBuf::<Runtime>::from_host(&[7; 64])));
        drop(crate::runtime::GpuBuf::<Runtime>::from_host(&[0; 64]));
    })
    .join()
    .expect("the thread's locals released the buffer");
}

#[test]
#[should_panic(expected = "cannot start inside another one")]
fn a_recording_does_not_nest() {
    let module = Module::<Gpu>::new(N as u64);
    let a = vector(|i| i as i64, 2);
    let res = RefCell::new(vector(|_| 1, 2));
    Replay::<Runtime>::record(|| {
        Replay::<Runtime>::record(|| add_assign(&module, &mut res.borrow_mut(), &a));
    });
}

/// Recompute the transform each time because IDFT consumes it. A sum needs
/// no temporary. A carry records one allocation and its final zero fill.
#[test]
fn test_idft_normalize_witness_storage() {
    let module = Module::<Gpu>::new(N as u64);
    check_idft_normalize_witness_storage::<Standard>(&module);
    check_idft_normalize_witness_storage::<ConjugateInvariant>(&module);
}

fn check_idft_normalize_witness_storage<R: Ring>(module: &Module<Gpu>) {
    const DIRTY: i64 = 123;
    let [src, res, q, r] = std::array::from_fn(|_| RefCell::new(module.vec_znx_alloc::<R>(N, 1, 1)));
    let sum = RefCell::new(module.vec_znx_big_alloc::<R>(N, 1, 1));
    let mut dft = module.vec_znx_dft_alloc::<R>(N, 1, 1);
    let set = |input: i64| {
        for (v, x) in [(&src, input), (&res, DIRTY), (&q, DIRTY), (&r, DIRTY)] {
            Gpu::copy_from_host(v.borrow_mut().data_mut(), &x.to_ne_bytes().repeat(N));
        }
        Gpu::copy_from_host(sum.borrow_mut().data_mut(), &i128::from(DIRTY).to_ne_bytes().repeat(N));
    };
    for carry in [false, true] {
        let mut bytes = module.vec_znx_idft_normalize_tmp_bytes(1, 1);
        if carry {
            bytes += module.vec_znx_big_normalize_carry_tmp_bytes(1, 1, rounding_remainder_size(6, 0, 1, 8));
        }
        let mut work = ScratchOwned::<Gpu>::alloc(bytes);
        Gpu::copy_from_host(&mut work.data, &vec![0xa5; bytes]);
        set(5);
        let mut body = || {
            let mut transform = dft.to_backend_mut();
            module.vec_znx_dft_apply(1, 0, &mut transform, 0, &vec_znx_backend_ref::<Gpu, R>(&src.borrow()), 0);
            let (mut q, mut r, mut sum) = (q.borrow_mut(), r.borrow_mut(), sum.borrow_mut());
            let witness = if carry {
                RoundingWitness::Carry(RoundingCarry {
                    quotient: (vec_znx_backend_mut::<Gpu, R>(&mut q), 0),
                    remainder: Some((vec_znx_backend_mut::<Gpu, R>(&mut r), 0)),
                })
            } else {
                RoundingWitness::Sum(sum.to_backend_mut(), 0)
            };
            let mut res = res.borrow_mut();
            let mut dst = vec_znx_backend_mut::<Gpu, R>(&mut res);
            let mut scratch = work.arena().split_at(bytes).0;
            module.vec_znx_idft_normalize(&mut dst, 8, 6, 0, 0, &mut transform, 0, 8, None, Some(witness), &mut scratch);
        };
        if carry {
            // Retaining the allocation keeps it off the free list until we
            // have checked all its bytes, even after the guard unwinds.
            for fail in [false, true] {
                let tracer = Tracer::start(true);
                if fail {
                    tracer.panic_after(Label::CrtToBig);
                }
                let result = catch_unwind(AssertUnwindSafe(&mut body));
                let (trace, bound) = tracer.finish();
                if fail {
                    assert_eq!(
                        result.unwrap_err().downcast_ref::<&str>(),
                        Some(&"injected failure after launch")
                    );
                } else {
                    result.unwrap();
                }
                assert_eq!(trace.launches.last().unwrap().0, Label::BufferZero);
                let mut temps = bound.into_iter().filter(|b| b.temporary);
                let temp = temps.next().expect("carry temporary");
                assert!(temps.next().is_none());
                let _access = access::shared();
                let bytes = Runtime::client().read_one(temp._handle).unwrap();
                assert_eq!(bytes.len(), temp.reserved);
                assert!(temp.reserved >= N * size_of::<i128>());
                assert!(bytes.iter().all(|&b| b == 0));
            }
        }
        let mut replay = Replay::<Runtime>::record(body);
        let host = replay.host_events();
        assert_eq!(
            (host.reads, host.writes, host.syncs, host.allocations),
            (0, 0, 0, u32::from(carry))
        );
        assert!(replay.is_graph());
        // At precision 6 each 8-bit digit rounds to a multiple of four, ties to even.
        // Each new input requires fresh output, quotient, remainder and sum values.
        for (input, quotient, output, error) in [(259, 1, 4, -1), (-258, -1, 0, -2)] {
            set(input);
            replay.replay();
            assert!(replay.is_graph());
            let (quotient, error, wide) = if carry {
                (quotient, error, DIRTY)
            } else {
                (DIRTY, DIRTY, input)
            };
            for (v, x) in [(&src, input), (&res, output), (&q, quotient), (&r, error)] {
                assert_eq!(Gpu::to_host_bytes(v.borrow().data()), x.to_ne_bytes().repeat(N));
            }
            assert_eq!(
                Gpu::to_host_bytes(sum.borrow().data()),
                i128::from(wide).to_ne_bytes().repeat(N)
            );
        }
    }
}
