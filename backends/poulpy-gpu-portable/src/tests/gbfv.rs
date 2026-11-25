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
