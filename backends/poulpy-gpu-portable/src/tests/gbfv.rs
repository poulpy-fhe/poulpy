//! The upstream `poulpy-gbfv` suites, with `NTT4x30Portable` as the comparison backend and the
//! controlled-sampling oracle as the encryption reference: the device draws from its own
//! streams, so the reference takes its samples.

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv, backend = crate::tests::Gpu);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_encryption_parity, backend_ref = poulpy_cpu_oracle::test_suite::ControlledSamplingFFT64Oracle, backend_test = crate::tests::Gpu);

/// The calibration of the schedule presets of the parameter set of the NTT backends, which the
/// backend suite, shared with the FFT64 backends, cannot run.
#[test]
#[ignore = "calibration over five seeds at a ring of degree 2^14; run explicitly with --ignored --release"]
fn gbfv_bootstrapping_calibration_n14_ntt() {
    use poulpy_hal::layouts::Module;
    poulpy_gbfv::test_suite::test_gbfv_bootstrapping_calibration_n14_with(
        &Module::<crate::tests::Gpu>::new(1 << 14),
        &poulpy_gbfv::test_suite::GBFVN14Params::NTT,
    );
}

/// The device grid rounding ([`crate::gbfv_impl::round_to_grid_device`]) reproduces the portable
/// kernel bit for bit, over random inputs of non-canonical digits: the shapes of the
/// bootstrapping's inner product on both parameter sets of `poulpy-gbfv`, moduli from 2 to
/// `2^62 - 1`, even and odd, and output precisions from 63 bits to the output's width. A poisoned
/// output checks that every limb is written.
#[test]
fn grid_rounding_matches_the_portable_kernel() {
    use dashu_int::UBig;
    use poulpy_cpu_portable::gbfv_grid::GBFVGridPlan;
    use poulpy_hal::{
        AlignedBuf,
        layouts::{VecZnx, ZnxView, ZnxViewMut},
    };
    type Buf = crate::runtime::GpuBuf<super::Runtime>;

    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let p2: u64 = 65537 * 65537;
    // (a_base2k, a_size, res_base2k, res_size, res_k, m)
    let cases: [(usize, usize, usize, usize, usize, u64); 9] = [
        (47, 2, 47, 7, 329, p2),
        (47, 2, 47, 4, 188, p2),
        (17, 3, 17, 19, 323, p2),
        (17, 3, 17, 16, 272, 65537),
        (51, 2, 34, 10, 340, 2),
        (30, 4, 62, 2, 63, 3),
        (62, 1, 62, 3, 186, (1 << 62) - 1),
        (5, 13, 13, 8, 101, (1 << 61) + 12_345),
        (47, 2, 47, 7, 63, 1 << 40),
    ];
    let (n, cols): (usize, usize) = (256, 2);
    for (case, &(a_base2k, a_size, res_base2k, res_size, res_k, m)) in cases.iter().enumerate() {
        let host = |size: usize| -> VecZnx<AlignedBuf, i64> {
            VecZnx::from_data(
                AlignedBuf::from(vec![0u8; VecZnx::<AlignedBuf, i64>::bytes_of(n, cols, size)]),
                n,
                cols,
                size,
            )
        };
        let mut a = host(a_size);
        for col in 0..cols {
            for limb in 0..a_size {
                for x in a.at_mut(col, limb) {
                    // Full-range words in half the cases: digits far from canonical.
                    *x = if case % 2 == 0 {
                        next() as i64
                    } else {
                        (next() >> 30) as i64 - (1 << 33)
                    };
                }
            }
        }
        let mut expected = host(res_size);
        GBFVGridPlan::new(&UBig::from(m)).round_to_grid(&mut expected, res_base2k, res_k, &a, a_base2k);

        let a_device = Buf::from_host(a.data());
        let mut res_device = Buf::from_host(&vec![0xA5u8; expected.data().len()]);
        let done = {
            let a_view: VecZnx<_, i64> = VecZnx::from_data(a_device.view(), n, cols, a_size);
            let mut res_view: VecZnx<_, i64> = VecZnx::from_data(res_device.view_mut(), n, cols, res_size);
            crate::gbfv_impl::round_to_grid_device(m, &mut res_view, res_base2k, res_k, &a_view, a_base2k)
        };
        assert!(done, "case {case}: inside the device domain");
        let got: Vec<u8> = res_device.to_host();
        for col in 0..cols {
            for limb in 0..res_size {
                let start = (limb * cols + col) * n * 8;
                let got: &[i64] = bytemuck::cast_slice(&got[start..start + n * 8]);
                assert_eq!(got, expected.at(col, limb), "case {case}, column {col}, limb {limb}");
            }
        }
    }
}

/// One ring and one field bootstrapping on the parameter set of the NTT backends, recorded and
/// replayed: the recording is a graph that reads, writes and synchronizes nothing, a replay
/// issues no launch and allocates nothing, the output a replay produces decrypts, on the client,
/// to the expected slots, and the closure repeats its recording. The launch counters it reads are
/// global to the process: another test running beside it would count in its replays.
#[test]
#[ignore = "Magma's ring of degree 2^14; run explicitly with --ignored --release --test-threads=1"]
fn gbfv_bootstrap_replay() {
    use poulpy_core::layouts::GLWELayout;
    use poulpy_gbfv::{
        api::GBFVBootstrappingOps,
        layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned},
        test_suite::{GBFVBootstrappingRun, GBFVN14Params},
    };
    use poulpy_hal::{
        api::{ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow},
        layouts::{Module, ScratchOwned},
    };
    use std::cell::RefCell;
    type Gpu = crate::tests::Gpu;

    for ring in [true, false] {
        let module: Module<Gpu> = Module::<Gpu>::new(1 << 14);
        let client = Module::<poulpy_cpu_portable::NTT4x30Portable>::new(1 << 14);
        let run = GBFVBootstrappingRun::n14_with_client(&module, client, ring, false, &GBFVN14Params::NTT);
        let out_layout: GLWELayout = run.output_layout();
        let dst: RefCell<GBFVCiphertextOwned<Gpu>> = RefCell::new(module.gbfv_ciphertext_alloc_from_infos(&out_layout));
        let bytes = if ring {
            module.gbfv_ring_bootstrap_tmp_bytes(&out_layout, run.input(), run.setup(), run.sparse_k(), run.keys_layout())
        } else {
            module.gbfv_field_bootstrap_tmp_bytes(&out_layout, run.input(), run.setup(), run.sparse_k(), run.keys_layout())
        };
        let scratch: RefCell<ScratchOwned<Gpu>> = RefCell::new(ScratchOwned::<Gpu>::alloc(bytes));
        let bootstrap = || {
            let (mut dst, mut scratch) = (dst.borrow_mut(), scratch.borrow_mut());
            if ring {
                module.gbfv_ring_bootstrap(
                    run.setup(),
                    &mut *dst,
                    run.input(),
                    run.sparse_k(),
                    run.keys(),
                    run.keys_layout(),
                    &mut scratch.borrow(),
                )
            } else {
                module.gbfv_field_bootstrap(
                    run.setup(),
                    &mut *dst,
                    run.input(),
                    run.sparse_k(),
                    run.keys(),
                    run.keys_layout(),
                    &mut scratch.borrow(),
                )
            }
            .unwrap();
        };
        // Compiles the kernels and checks a plain bootstrapping.
        bootstrap();
        module.synchronize();
        let plain: f64 = run.check(&module, &dst.borrow());
        let start = std::time::Instant::now();
        bootstrap();
        module.synchronize();
        let plain_ms: f64 = start.elapsed().as_secs_f64() * 1e3;

        let mut replay = crate::Replay::<super::Runtime>::record(bootstrap);
        println!(
            "REPLAY ring={ring} launches={} graph={} host_events={:?} retained_bytes={}",
            replay.launches(),
            replay.is_graph(),
            replay.host_events(),
            replay.retained_bytes()
        );
        let mut times: Vec<f64> = Vec::new();
        for _ in 0..10 {
            crate::reset_launch_counters();
            let start = std::time::Instant::now();
            replay.replay();
            module.synchronize();
            times.push(start.elapsed().as_secs_f64() * 1e3);
            if replay.is_graph() {
                let counters = crate::launch_counters();
                assert_eq!((counters.launches, counters.allocations, counters.replays), (0, 0, 1));
            }
        }
        times.sort_by(f64::total_cmp);
        let replayed: f64 = run.check(&module, &dst.borrow());
        println!(
            "REPLAY ring={ring} plain {plain_ms:.2} ms, replayed median {:.2} ms; budget {plain:.1} b plain, {replayed:.1} b replayed",
            times[times.len() / 2]
        );
        assert!(replay.is_graph(), "ring={ring}: the bootstrapping is recorded as a graph");
        // Allocations are the closure's temporaries, which the recording keeps reserved.
        let events = replay.host_events();
        assert_eq!(
            (events.reads, events.writes, events.syncs),
            (0, 0, 0),
            "ring={ring}: device work only"
        );
        replay.check();
    }
}
