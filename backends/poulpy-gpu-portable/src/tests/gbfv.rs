//! The upstream `poulpy-gbfv` suites, with `NTT4x30Portable` as the comparison backend and the
//! portable controlled-sampling backend as the encryption reference: the device draws from its own
//! streams, so the reference takes its samples.

poulpy_gbfv::gbfv_backend_test_suite!(mod gbfv, backend = crate::tests::Gpu, ntt);
poulpy_gbfv::gbfv_parity_test_suite!(mod gbfv_parity, backend_ref = poulpy_cpu_portable::NTT4x30Portable, backend_test = crate::tests::Gpu);
poulpy_gbfv::gbfv_encryption_parity_test_suite!(mod gbfv_encryption_parity, backend_ref = poulpy_cpu_portable::test_suite::ControlledSamplingFFT64Portable, backend_test = crate::tests::Gpu);

use poulpy_hal::{
    AlignedBuf,
    layouts::{HostBytesBackend, Standard, VecZnx, vec_znx_alloc_zeroed},
};

/// A zeroed host container of `n` coefficients, `cols` columns and `size` limbs.
fn host_zeroed(n: usize, cols: usize, size: usize) -> VecZnx<AlignedBuf, i64> {
    vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(n, cols, size)
}

/// A xorshift64 stream of `seed`: the random words of the grid kernel tests.
fn xorshift(seed: u64) -> impl FnMut() -> u64 {
    let mut state: u64 = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }
}

/// The device grid rounding ([`crate::gbfv_impl::round_to_grid_device`]) reproduces the portable
/// kernel bit for bit, over random inputs of non-canonical digits and, in coefficient 0, a tie of
/// the first rounding: the shapes of the bootstrapping's inner product on both parameter sets of
/// `poulpy-gbfv`, moduli from 2 to `2^62 - 1`, even and odd, and output precisions from 63 bits to
/// the output's width. A poisoned output checks that every limb is written.
#[test]
fn grid_rounding_matches_the_portable_kernel() {
    use dashu_int::{IBig, UBig, ops::RemEuclid};
    use poulpy_cpu_portable::gbfv_grid::GBFVGridPlan;
    use poulpy_hal::layouts::{VecZnx, ZnxView, ZnxViewMut};
    type Buf = crate::runtime::GpuBuf<super::Runtime>;

    let mut next = xorshift(0x9E37_79B9_7F4A_7C15);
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
        let host = |size: usize| host_zeroed(n, cols, size);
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
        // A tie: `m X = 2^(W - 1)` modulo `2^W`, `X = 2^(W - 1 - s) / (m / 2^s)` modulo
        // `2^(W - s)` for `2^s` the power of two dividing `m`, the inverse by Newton's iteration.
        let s: usize = m.trailing_zeros() as usize;
        let modulus: IBig = IBig::ONE << (a_base2k * a_size - s);
        let odd: IBig = IBig::from(m >> s);
        let mut inverse: IBig = IBig::ONE;
        for _ in 0..8 {
            inverse = IBig::from((&inverse * (IBig::from(2) - &odd * &inverse)).rem_euclid(&modulus));
        }
        let tie: IBig = IBig::from(((IBig::ONE << (a_base2k * a_size - 1 - s)) * inverse).rem_euclid(&modulus));
        for col in 0..cols {
            for limb in 0..a_size {
                let digit: IBig = (&tie >> (a_base2k * (a_size - 1 - limb))) & ((IBig::ONE << a_base2k) - IBig::ONE);
                a.at_mut(col, limb)[0] = i64::try_from(digit).unwrap();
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

/// The device grid rounding through windows of its operands, a coefficient range and a strided
/// limb range, reproduces the portable kernel on dense copies of the windows and leaves the
/// output untouched outside its window; outside the kernel's domain (a modulus of 62 bits or
/// more, an output precision below 63 bits, a radix above 62, other column counts) it returns
/// `false` and writes nothing.
#[test]
fn grid_rounding_through_windows_and_outside_its_domain() {
    use dashu_int::UBig;
    use poulpy_cpu_portable::gbfv_grid::GBFVGridPlan;
    use poulpy_hal::{
        AlignedBuf,
        layouts::{VecZnx, ZnxView, ZnxViewMut},
    };
    type Buf = crate::runtime::GpuBuf<super::Runtime>;

    let host = host_zeroed;
    let mut next = xorshift(0x2545_F491_4F6C_DD1D);
    let m: u64 = 65537 * 65537;
    let (n_full, cols, n, coeff_offset) = (256usize, 2usize, 128usize, 64usize);
    let (a_base2k, a_limbs, a_offset, a_step, a_size) = (47usize, 5usize, 1usize, 2usize, 2usize);
    let (res_base2k, res_limbs, res_offset, res_size, res_k) = (47usize, 8usize, 1usize, 7usize, 329usize);

    let mut a_full = host(n_full, cols, a_limbs);
    for col in 0..cols {
        for limb in 0..a_limbs {
            for x in a_full.at_mut(col, limb) {
                *x = next() as i64;
            }
        }
    }
    let mut a_window = host(n, cols, a_size);
    for col in 0..cols {
        for limb in 0..a_size {
            let source = &a_full.at(col, a_offset + limb * a_step)[coeff_offset..coeff_offset + n];
            a_window.at_mut(col, limb).copy_from_slice(source);
        }
    }
    let mut expected = host(n, cols, res_size);
    GBFVGridPlan::new(&UBig::from(m)).round_to_grid(&mut expected, res_base2k, res_k, &a_window, a_base2k);

    let poison: i64 = i64::from_ne_bytes([0xA5; 8]);
    let a_device = Buf::from_host(a_full.data());
    let res_bytes: usize = VecZnx::<AlignedBuf, i64>::bytes_of(n_full, cols, res_limbs);
    let mut res_device = Buf::from_host(&vec![0xA5u8; res_bytes]);
    let done = {
        let a_view: VecZnx<_, i64> = VecZnx::from_data(a_device.view(), n_full, cols, a_limbs)
            .window_coeffs(coeff_offset, n)
            .window_limbs(a_offset, a_step, a_size);
        let mut res_view: VecZnx<_, i64> = VecZnx::from_data(res_device.view_mut(), n_full, cols, res_limbs)
            .window_coeffs(coeff_offset, n)
            .window_limbs(res_offset, 1, res_size);
        crate::gbfv_impl::round_to_grid_device(m, &mut res_view, res_base2k, res_k, &a_view, a_base2k)
    };
    assert!(done, "windows inside the device domain");
    let got: Vec<u8> = res_device.to_host();
    let got: &[i64] = bytemuck::cast_slice(&got);
    for col in 0..cols {
        for limb in 0..res_limbs {
            for coeff in 0..n_full {
                let word: i64 = got[(limb * cols + col) * n_full + coeff];
                let inside =
                    (res_offset..res_offset + res_size).contains(&limb) && (coeff_offset..coeff_offset + n).contains(&coeff);
                let want: i64 = if inside {
                    expected.at(col, limb - res_offset)[coeff - coeff_offset]
                } else {
                    poison
                };
                assert_eq!(
                    word, want,
                    "column {col}, limb {limb}, coefficient {coeff}, inside the window: {inside}"
                );
            }
        }
    }

    // (m, res_k, a_base2k, res_base2k, a_cols)
    let outside: [(u64, usize, usize, usize, usize); 5] = [
        (1 << 62, res_k, 47, 47, cols),
        (m, 62, 47, 47, cols),
        (m, res_k, 63, 47, cols),
        (m, res_k, 47, 63, cols),
        (m, res_k, 47, 47, 1),
    ];
    for (case, &(m, res_k, a_base2k, res_base2k, a_cols)) in outside.iter().enumerate() {
        let a_device = Buf::from_host(host(n_full, a_cols, a_size).data());
        let res_bytes: usize = VecZnx::<AlignedBuf, i64>::bytes_of(n_full, cols, res_size);
        let mut res_device = Buf::from_host(&vec![0xA5u8; res_bytes]);
        let done = {
            let a_view: VecZnx<_, i64> = VecZnx::from_data(a_device.view(), n_full, a_cols, a_size);
            let mut res_view: VecZnx<_, i64> = VecZnx::from_data(res_device.view_mut(), n_full, cols, res_size);
            crate::gbfv_impl::round_to_grid_device(m, &mut res_view, res_base2k, res_k, &a_view, a_base2k)
        };
        assert!(!done, "case {case}: outside the device domain");
        assert!(
            res_device.to_host().iter().all(|&b| b == 0xA5),
            "case {case}: wrote outside its domain"
        );
    }
}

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
