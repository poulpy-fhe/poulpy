//! The upstream `poulpy-gbfv` suites, with `NTT4x30Portable` as the comparison backend and the
//! portable controlled-sampling backend as the encryption reference: the device draws from its own
//! streams, so the reference takes its samples.

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv, backend = crate::tests::Gpu, ntt);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_encryption_parity, backend_ref = poulpy_cpu_portable::test_suite::ControlledSamplingFFT64Portable, backend_test = crate::tests::Gpu);

/// One ring and one field bootstrapping on the parameter set of the NTT backends, recorded and
/// replayed: the recording is a graph that reads, writes and synchronizes nothing and records
/// every launch of the bootstrapping, a replay issues no launch, moves no byte and allocates
/// nothing, the output a replay produces decrypts, on the client, to the expected slots with the
/// noise budget of the plain bootstrapping, and the closure repeats its recording. The launch
/// counters it reads are global to the process, so it holds [`super::FULL_SIZE`].
#[test]
#[ignore = "full-size bootstrapping at degree 2^14: a minute of setup; run in release with --test-threads=1"]
fn gbfv_bootstrap_replay() {
    let _serial = super::FULL_SIZE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    use poulpy_core::layouts::GLWELayout;
    use poulpy_gbfv::{
        api::GBFVBootstrappingOps,
        layouts::{GBFVCiphertextAlloc, GBFVCiphertextOwned},
        presets::GBFVBootstrappingPreset,
        test_suite::GBFVBootstrappingRun,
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
        let run = GBFVBootstrappingRun::n14_with_client(&module, client, ring, false, &GBFVBootstrappingPreset::N14_NTT);
        let out_layout: GLWELayout = run.output_layout();
        let dst: RefCell<GBFVCiphertextOwned<Gpu>> = RefCell::new(module.gbfv_ciphertext_alloc_from_infos(&out_layout));
        let bytes: usize = module.gbfv_bootstrap_tmp_bytes(&out_layout, run.input(), run.setup(), run.keys_layout());
        let scratch: RefCell<ScratchOwned<Gpu>> = RefCell::new(ScratchOwned::<Gpu>::alloc(bytes));
        let bootstrap = || {
            let (mut dst, mut scratch) = (dst.borrow_mut(), scratch.borrow_mut());
            module
                .gbfv_bootstrap(&mut *dst, run.input(), run.setup(), run.keys(), &mut scratch.borrow())
                .unwrap();
        };
        // Compiles the kernels and checks a plain bootstrapping.
        bootstrap();
        module.synchronize();
        let plain: f64 = run.check(&module, &dst.borrow());

        crate::reset_launch_counters();
        let mut replay = crate::Replay::<super::Runtime>::record(bootstrap);
        let recording = crate::launch_counters();
        // The trace leaves out the deferred zero fills of fresh buffers, which the counters include.
        let fills = crate::launch_breakdown()
            .iter()
            .find(|kernel| kernel.label == crate::runtime::Label::BufferFill.name())
            .map_or(0, |kernel| kernel.launches);
        println!(
            "REPLAY ring={ring} launches={} counted={} fills={} graph={} host_events={:?} retained_bytes={}",
            replay.launches(),
            recording.launches,
            fills,
            replay.is_graph(),
            replay.host_events(),
            replay.retained_bytes()
        );
        assert!(replay.is_graph(), "ring={ring}: the bootstrapping is recorded as a graph");
        assert_eq!(
            recording.launches - fills,
            2 * replay.launches() as u64,
            "ring={ring}: the recording holds every launch of the bootstrapping"
        );
        for _ in 0..3 {
            crate::reset_launch_counters();
            replay.replay();
            module.synchronize();
            // A graph replay issues no launch of its own: the counters report it as a replay.
            let counters = crate::launch_counters();
            assert_eq!(
                (counters.launches, counters.bytes, counters.allocations, counters.replays),
                (0, 0, 0, 1),
                "ring={ring}"
            );
        }
        let replayed: f64 = run.check(&module, &dst.borrow());
        assert_eq!(replayed, plain, "ring={ring}: a replay reproduces the plain bootstrapping");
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
