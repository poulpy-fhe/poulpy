use crate::kernels::ntt4x30::{conjugate_invariant::BasisChangeTable, ntt::modq_pow_portable, primes::PrimeSetCrt4};

/// Checks real-slot products, convolution tails, and invalid size rejection.
pub fn test_conjugate_invariant_fft_arithmetic<BE>()
where
    BE: crate::kernels::fft64::reim4::Reim4BlkMatVec + crate::kernels::fft64::reim4::Reim4Convolution,
{
    use crate::kernels::fft64::reim4::*;
    let values = |n: usize, seed: usize| -> Vec<f64> {
        (0..n)
            .map(|j| (((j + seed) * 17 % 101) as f64 - 50.0) / ((j % 7) as f64 + 0.7))
            .collect()
    };
    for rows in [0, 1, 2, 3, 7, 16] {
        let a = values(8 * rows, 1);
        let b = values(16 * rows, 5);
        for cols in 0..3 {
            let mut actual = [123.0; 24];
            let mut expected = actual;
            match cols {
                0 => {
                    BE::reim4_real_mat1col_prod(rows, &mut actual, &a, &b);
                    reim4_real_vec_mat1col_product_portable(rows, &mut expected, &a, &b);
                }
                1 => {
                    BE::reim4_real_mat2cols_prod(rows, &mut actual, &a, &b);
                    reim4_real_vec_mat2cols_product_portable(rows, &mut expected, &a, &b);
                }
                _ => {
                    BE::reim4_real_mat2cols_2ndcol_prod(rows, &mut actual, &a, &b);
                    reim4_real_vec_mat2cols_2ndcol_product_portable(rows, &mut expected, &a, &b);
                }
            }
            assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }
    for a_size in [0, 1, 2, 3, 7, 14] {
        for b_size in [0, 1, 2, 5, 14] {
            let a = values(8 * a_size, 2);
            let b = values(8 * b_size, 3);
            for k in 0..a_size + b_size + 2 {
                let mut actual = [123.0; 16];
                let mut expected = [0.0; 16];
                BE::reim4_real_convolution_2coeffs(k, &mut actual, &a, a_size, &b, b_size);
                if a_size != 0 && b_size != 0 {
                    reim4_real_convolution_2coeffs_portable(k, &mut expected, &a, a_size, &b, b_size);
                }
                assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
                let mut single = [123.0; 8];
                BE::reim4_real_convolution_1coeff(k, &mut single, &a, a_size, &b, b_size);
                assert_eq!(single.map(f64::to_bits), actual.map(f64::to_bits)[..8]);
            }
        }
    }
    let oversized = usize::MAX / 8 + 1;
    assert!(
        std::panic::catch_unwind(|| BE::reim4_real_convolution_1coeff(0, &mut [0.0; 8], &[], oversized, &[0.0; 8], 1)).is_err()
    );
    assert!(
        std::panic::catch_unwind(|| BE::reim4_real_convolution_1coeff(0, &mut [0.0; 8], &[0.0; 8], 1, &[], oversized)).is_err()
    );
    assert!(std::panic::catch_unwind(|| BE::reim4_real_mat1col_prod(oversized, &mut [0.0; 8], &[], &[])).is_err());
    assert!(std::panic::catch_unwind(|| BE::reim4_real_mat2cols_prod(oversized, &mut [0.0; 16], &[], &[])).is_err());
    assert!(std::panic::catch_unwind(|| BE::reim4_real_mat2cols_2ndcol_prod(oversized, &mut [0.0; 8], &[], &[])).is_err());
}

/// The basis change of `kernels::ntt4x30::conjugate_invariant` on the q120b vector `data`, into the negacyclic basis or
/// back with `inverse`, in plain modular arithmetic: canonical, with `out[0] = a[0] mod q`.
fn basis_change_reference<P: PrimeSetCrt4>(inverse: bool, data: &mut [u64]) {
    let n = data.len() / 4;
    let e = (1i64 << (P::MAX_LOG_N - 1)) / n as i64;
    for (p, (&q, &omega)) in P::Q.iter().zip(&P::OMEGA).enumerate() {
        let alpha_inv = modq_pow_portable(omega, -e, q) as u64;
        let i = modq_pow_portable(omega, e * n as i64, q) as u64;
        let q = q as u64;
        let f: Vec<u64> = std::iter::successors(Some(1), |&x| Some(x * alpha_inv % q)).take(n).collect();
        let mul = |a: u64, b: u64| a * b % q;
        let sub = |a: u64, b: u64| (a + q - b) % q;
        let half = q.div_ceil(2);
        data[p] %= q;
        for j in 1..=n / 2 {
            let (a, b) = (data[4 * j + p] % q, data[4 * (n - j) + p] % q);
            let (x, y) = if inverse {
                let (u, v) = (mul(f[n - j], a), mul(f[j], b));
                (mul(half, sub(mul(i, u), v)), mul(half, sub(mul(i, v), u)))
            } else {
                (mul(f[j], sub(a, mul(i, b))), mul(f[n - j], sub(b, mul(i, a))))
            };
            data[4 * j + p] = x;
            data[4 * (n - j) + p] = y;
        }
    }
}

/// Compares a q120b basis change `apply(table, inverse, data)` against scalar modular arithmetic, on the table of every
/// degree of the conjugate-invariant ring in both directions, and checks it rejects a vector shorter than the degree of
/// its table.
pub fn test_conjugate_invariant_ntt_basis_change<P: PrimeSetCrt4>(apply: impl Fn(&BasisChangeTable<P>, bool, &mut [u64])) {
    for log_n in 0..P::MAX_LOG_N {
        let n = 1 << log_n;
        let table = BasisChangeTable::<P>::new(n);
        for inverse in [false, true] {
            let mut seed = 0x1234_5678_9abc_def0u64;
            let mut actual: Vec<_> = (0..4 * n)
                .map(|j| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let q = P::Q[j % 4] as u64;
                    match (j / 4) % 9 {
                        0 => 0,
                        1 => 1,
                        2 => q - 1,
                        3 => q,
                        4 => 2 * q - 1,
                        5 => u64::MAX,
                        6 => 1 << 63,
                        _ => seed,
                    }
                })
                .collect();
            for (k, value) in actual[..4].iter_mut().enumerate() {
                *value = if inverse { u64::MAX } else { P::Q[k] as u64 };
            }
            let mut expected = actual.clone();
            basis_change_reference::<P>(inverse, &mut expected);
            apply(&table, inverse, &mut actual);
            assert_eq!(actual, expected, "n={n}, inverse={inverse}, prime bits={}", P::LOG_Q);
        }
    }
    let table = BasisChangeTable::<P>::new(8);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| apply(&table, false, &mut [0; 16]))).is_err());
}

/// Multiplies through an independent degree-2n negacyclic embedding.
pub fn ambient_product(a: &[i64], b: &[i64]) -> Vec<i64> {
    let n = a.len();
    let unfold = |a: &[i64]| {
        let mut r = vec![0; 2 * n];
        r[..n].copy_from_slice(a);
        for j in 1..n {
            r[2 * n - j] = -a[j];
        }
        r
    };
    let (a, b) = (unfold(a), unfold(b));
    let mut r = vec![0; 2 * n];
    for (i, a) in a.iter().enumerate().filter(|(_, a)| **a != 0) {
        for (j, b) in b.iter().enumerate().filter(|(_, b)| **b != 0) {
            r[(i + j) % (2 * n)] += if i + j < 2 * n { a * b } else { -a * b };
        }
    }
    assert_eq!(r[n], 0);
    for j in 1..n {
        assert_eq!(r[2 * n - j], -r[j]);
    }
    r.truncate(n);
    r
}

/// Substitutes in the ambient ring and restricts back to invariant coefficients.
pub fn ambient_automorphism(a: &[i64], p: i64) -> Vec<i64> {
    let n = a.len();
    let mut r = vec![0; 2 * n];
    let p = p.rem_euclid(4 * n as i64) as usize;
    for j in 0..2 * n {
        let a = if j < n {
            a[j]
        } else if j == n {
            0
        } else {
            -a[2 * n - j]
        };
        let e = (j * p) % (4 * n);
        r[e % (2 * n)] += if e < 2 * n { a } else { -a };
    }
    r.truncate(n);
    r
}

/// Shared invariant ring correctness and cross-backend product tests.
///
/// Product parity tests compare against `reference`. An optional
/// `large_radix_reference` selects an independent backend for large-radix checks.
#[macro_export]
macro_rules! conjugate_invariant_test_suite {
    ($name:ident, $backend:ty, reference = $reference:ty) => {
        $crate::conjugate_invariant_test_suite!(
            $name,
            $backend,
            reference = $reference,
            large_radix_reference = $reference
        );
    };
    ($name:ident, $backend:ty, reference = $reference:ty, large_radix_reference = $large_radix_reference:ty) => {
        mod $name {
            use ::poulpy_hal::{api::*, layouts::*};
            type BE = $backend;
            fn module(n: u64) -> Module<BE> {
                Module::<BE>::new(n)
            }

            #[test]
            fn conjugate_invariant_ring_metadata() {
                fn check<B: Backend, Rg: Ring>(module: &Module<B>, order: i64) {
                    assert_eq!(module.cyclotomic_order::<Rg>(), order);
                    assert_eq!(module.galois_element::<Rg>(2), 25 % order);
                    let p = order - 3;
                    assert_eq!(p * module.galois_element_inv::<Rg>(p) % order, 1);
                }

                for n in [BE::MIN_DEGREE as u64, 32768] {
                    check::<BE, Standard>(&module(n), 2 * n as i64);
                    check::<BE, ConjugateInvariant>(&module(n), 4 * n as i64);
                }
            }

            #[test]
            fn conjugate_invariant_ring() {
                let module = module(32768);
                for n in [8, 32, 256, 8192, 32768].into_iter().filter(|&n| n >= BE::MIN_DEGREE) {
                    let mut a = module.vec_znx_alloc::<ConjugateInvariant>(n, 1, 2);
                    let mut b = module.scalar_znx_alloc::<ConjugateInvariant>(n, 1);
                    for j in 0..n.min(256) {
                        a.at_mut(0, 0)[j] = (j * 7 % 17) as i64 - 8;
                        a.at_mut(0, 1)[j] = (j * 13 % 23) as i64 - 11;
                        b.at_mut(0, 0)[j] = (j * 11 % 19) as i64 - 9;
                    }
                    let mut dft = module.vec_znx_dft_alloc::<ConjugateInvariant>(n, 1, 3);
                    let mut big = module.vec_znx_big_alloc::<ConjugateInvariant>(n, 1, 3);
                    let mut auto = module.vec_znx_alloc::<ConjugateInvariant>(n, 1, 3);
                    let mut auto_dft = module.vec_znx_dft_alloc::<ConjugateInvariant>(n, 1, 3);
                    let mut scratch = ScratchOwned::<BE>::alloc(
                        module
                            .vec_znx_automorphism_assign_tmp_bytes()
                            .max(module.vec_znx_big_automorphism_assign_tmp_bytes())
                            .max(module.svp_apply_dft_tmp_bytes(2))
                            .max(module.vec_znx_dft_automorphism_add_with_plan_tmp_bytes(3, 3))
                            .max(module.vec_znx_idft_apply_tmp_bytes()),
                    );
                    for p in [1, -1, 5, 17, 25, 29, -29, i64::MAX, i64::MIN + 1] {
                        module.vec_znx_automorphism(
                            1,
                            p,
                            &mut vec_znx_backend_mut::<BE, ConjugateInvariant>(&mut auto),
                            0,
                            &vec_znx_backend_ref::<BE, ConjugateInvariant>(&a),
                            0,
                        );
                        for limb in 0..2 {
                            assert_eq!(
                                auto.at(0, limb),
                                $crate::test_suite::conjugate_invariant::ambient_automorphism(a.at(0, limb), p)
                            );
                        }
                        module.vec_znx_dft_apply(
                            1,
                            1,
                            0,
                            &mut dft.to_backend_mut(),
                            0,
                            &vec_znx_backend_ref::<BE, ConjugateInvariant>(&a),
                            0,
                        );
                        module.vec_znx_dft_automorphism(1, p, &mut auto_dft.to_backend_mut(), 0, &dft.to_backend_ref(), 0);
                        module.vec_znx_idft_apply(
                            1,
                            &mut big.to_backend_mut(),
                            0,
                            &auto_dft.to_backend_ref(),
                            0,
                            &mut scratch.arena(),
                        );
                        for limb in 0..3 {
                            for j in 0..n {
                                assert_eq!(
                                    big.at(0, limb)[j] as i128,
                                    auto.at(0, limb)[j] as i128,
                                    "DFT automorphism n={n}, p={p}"
                                );
                            }
                        }
                        module.vec_znx_automorphism_assign(
                            1,
                            p,
                            &mut vec_znx_backend_mut::<BE, ConjugateInvariant>(&mut auto),
                            0,
                            &mut scratch.arena(),
                        );
                        module.vec_znx_big_automorphism_assign(1, p, &mut big.to_backend_mut(), 0, &mut scratch.arena());
                        for limb in 0..3 {
                            for j in 0..n {
                                assert_eq!(big.at(0, limb)[j] as i128, auto.at(0, limb)[j] as i128);
                            }
                        }
                        module.vec_znx_dft_apply(
                            1,
                            1,
                            0,
                            &mut auto_dft.to_backend_mut(),
                            0,
                            &vec_znx_backend_ref::<BE, ConjugateInvariant>(&a),
                            0,
                        );
                        let plan =
                            <Module<BE> as VecZnxDftAutomorphismPlan<BE, ConjugateInvariant>>::vec_znx_dft_automorphism_plan(
                                &module, n, p,
                            );
                        module.vec_znx_dft_automorphism_add_with_plan(
                            1,
                            &plan,
                            &mut auto_dft.to_backend_mut(),
                            0,
                            &dft.to_backend_ref(),
                            0,
                            &mut scratch.arena(),
                        );
                        module.vec_znx_idft_apply(
                            1,
                            &mut big.to_backend_mut(),
                            0,
                            &auto_dft.to_backend_ref(),
                            0,
                            &mut scratch.arena(),
                        );
                        for limb in 0..2 {
                            let want = $crate::test_suite::conjugate_invariant::ambient_automorphism(a.at(0, limb), p);
                            for j in 0..n {
                                assert_eq!(
                                    big.at(0, limb)[j] as i128,
                                    (a.at(0, limb)[j] + want[j]) as i128,
                                    "accumulating automorphism n={n}, p={p}"
                                );
                            }
                        }
                    }
                    let mut ppol = module.svp_ppol_alloc::<ConjugateInvariant>(n, 1, PrepareHint::Reuse);
                    module.svp_ppol_prepare(
                        1,
                        &mut ppol.to_backend_mut(),
                        0,
                        &::poulpy_hal::test_suite::scalar_znx_backend_ref::<BE, ConjugateInvariant>(&b),
                        0,
                    );
                    module.svp_apply_dft(
                        1,
                        &mut dft.to_backend_mut(),
                        0,
                        &ppol.to_backend_ref(),
                        0,
                        &vec_znx_backend_ref::<BE, ConjugateInvariant>(&a),
                        0,
                        &mut scratch.arena(),
                    );
                    module.vec_znx_idft_apply(
                        1,
                        &mut big.to_backend_mut(),
                        0,
                        &dft.to_backend_ref(),
                        0,
                        &mut scratch.arena(),
                    );
                    for limb in 0..2 {
                        let want = $crate::test_suite::conjugate_invariant::ambient_product(a.at(0, limb), b.at(0, 0));
                        for j in 0..n {
                            assert_eq!(big.at(0, limb)[j] as i128, want[j] as i128, "product n={n}");
                        }
                    }
                    assert!(big.at(0, 2).iter().all(|&v| v == 0));
                }
            }

            #[test]
            fn conjugate_invariant_embed_convolution() {
                let module = module(256);
                for n in [8, 128, 256].into_iter().filter(|&n| n >= BE::MIN_DEGREE) {
                    let params = ::poulpy_hal::test_suite::TestParams {
                        size: 256,
                        n,
                        base2k: 10,
                    };
                    ::poulpy_hal::test_suite::convolution::test_convolution_embed::<_, ConjugateInvariant>(&params, &module);
                    ::poulpy_hal::test_suite::convolution::test_convolution_embed_right_prepare::<_, ConjugateInvariant>(
                        &params, &module,
                    );
                    ::poulpy_hal::test_suite::convolution::test_convolution_galois::<_, ConjugateInvariant>(&params, &module);
                    ::poulpy_hal::test_suite::embed::test_vec_znx_embed_add_sub::<_, ConjugateInvariant>(&params, &module);
                    ::poulpy_hal::test_suite::embed::test_vec_znx_big_embed_add_sub::<_, ConjugateInvariant>(&params, &module);
                }
            }

            #[test]
            fn conjugate_invariant_products_parity() {
                let module = module(256);
                let reference = ::poulpy_hal::layouts::Module::<$reference>::new(256);
                for n in [8, 256].into_iter().filter(|&n| n >= BE::MIN_DEGREE) {
                    let params = ::poulpy_hal::test_suite::TestParams {
                        size: 256,
                        n,
                        base2k: 10,
                    };
                    ::poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft::<_, _, ConjugateInvariant>(
                        &params, &reference, &module,
                    );
                    ::poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft_assign::<_, _, ConjugateInvariant>(
                        &params, &reference, &module,
                    );
                    ::poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft::<_, _, ConjugateInvariant>(
                        &params, &reference, &module,
                    );
                    ::poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_add::<_, _, ConjugateInvariant>(
                        &params, &reference, &module,
                    );
                }
            }

            #[test]
            fn conjugate_invariant_limb_convolution() {
                let module = module(64);
                let n = 32;
                let mut a = module.vec_znx_alloc::<ConjugateInvariant>(n, 2, 2);
                for col in 0..2 {
                    for limb in 0..2 {
                        for j in 0..n {
                            a.at_mut(col, limb)[j] = ((j * 7 + col * 5 + limb * 3) % 17) as i64 - 8;
                        }
                    }
                }
                let mut left = module.cnv_pvec_left_alloc::<ConjugateInvariant>(n, 2, 2, PrepareHint::Reuse);
                let mut right = module.cnv_pvec_right_alloc::<ConjugateInvariant>(n, 2, 2, PrepareHint::Reuse);
                let mut scratch = ScratchOwned::<BE>::alloc(
                    <Module<BE> as CnvOps<BE, ConjugateInvariant>>::cnv_pvec_self_prepare_tmp_bytes(&module, 2, 2)
                        .max(
                            <Module<BE> as CnvOps<BE, ConjugateInvariant>>::cnv_pairwise_apply_dft_tmp_bytes(&module, 0, 4, 2, 2),
                        )
                        .max(module.vec_znx_idft_apply_tmp_bytes()),
                );
                module.cnv_pvec_self_prepare(
                    &mut left.to_backend_mut(),
                    &mut right.to_backend_mut(),
                    &vec_znx_backend_ref::<BE, ConjugateInvariant>(&a),
                    &mut scratch.arena(),
                );
                let mut dft = module.vec_znx_dft_alloc::<ConjugateInvariant>(n, 1, 4);
                let mut big = module.vec_znx_big_alloc::<ConjugateInvariant>(n, 1, 4);
                for second in [0, 1] {
                    let input = (0..2)
                        .map(|limb| {
                            (0..n)
                                .map(|j| a.at(0, limb)[j] + if second == 0 { 0 } else { a.at(1, limb)[j] })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    let mut want = vec![vec![0; n]; 3];
                    for i in 0..2 {
                        for j in 0..2 {
                            let product = $crate::test_suite::conjugate_invariant::ambient_product(&input[i], &input[j]);
                            for k in 0..n {
                                want[i + j][k] += product[k];
                            }
                        }
                    }
                    for offset in 0..3 {
                        module.cnv_pairwise_apply_dft(
                            offset,
                            &mut dft.to_backend_mut(),
                            0,
                            &left.to_backend_ref(),
                            &right.to_backend_ref(),
                            0,
                            second,
                            &mut scratch.arena(),
                        );
                        module.vec_znx_idft_apply(
                            1,
                            &mut big.to_backend_mut(),
                            0,
                            &dft.to_backend_ref(),
                            0,
                            &mut scratch.arena(),
                        );
                        for limb in 0..4 {
                            for j in 0..n {
                                assert_eq!(
                                    big.at(0, limb)[j] as i128,
                                    if limb + offset < 3 {
                                        want[limb + offset][j] as i128
                                    } else {
                                        0
                                    }
                                );
                            }
                        }
                    }
                }
                ::poulpy_hal::test_suite::convolution::test_convolution_by_const::<_, BE, ConjugateInvariant>(&module, 32, 12);
                ::poulpy_hal::test_suite::convolution::test_convolution_by_const_add::<_, BE, ConjugateInvariant>(
                    &module, 32, 12,
                );
            }

            #[test]
            fn conjugate_invariant_large_radix_products() {
                let module = module(8192);
                let reference = Module::<$large_radix_reference>::new(8192);
                let params = ::poulpy_hal::test_suite::TestParams {
                    size: 8192,
                    n: 8192,
                    base2k: 19,
                };
                ::poulpy_hal::test_suite::svp::test_svp_apply_dft_to_dft::<_, _, ConjugateInvariant>(
                    &params, &reference, &module,
                );
                // The shapes are swept at small degrees: here only the largest
                // accumulation of the sweep, where precision is tightest.
                let shape = ::poulpy_hal::test_suite::vmp::VmpAddShape {
                    cols_in: 2,
                    cols_out: 2,
                    size_in: 4,
                    size_out: 4,
                    mat_size: 4,
                    limb_offset: 0,
                };
                ::poulpy_hal::test_suite::vmp::test_vmp_apply_dft_to_dft_add_shape::<_, _, ConjugateInvariant>(
                    &params, &reference, &module, &shape,
                );
            }
        }
    };
}

/// Core operation parity on the conjugate-invariant ring, against the
/// explicitly selected `reference` backend. The `device_memory` form leaves out
/// the coarsened-automorphism check, which reads backend allocations as host slices.
#[macro_export]
macro_rules! conjugate_invariant_core_test_suite {
    ($name:ident, $backend:ty, reference = $reference:ty) => {
        $crate::conjugate_invariant_core_test_suite!(@suite $name, $backend, $reference, {
            #[test]
            fn conjugate_invariant_core_automorphism_coarsened() {
                let (_, module, params, _) = setup();
                ::poulpy_core::test_suite::parity::test_glwe_automorphism_coarsened::<_, Ci>(&params, &module);
            }
        });
    };
    ($name:ident, $backend:ty, reference = $reference:ty, device_memory) => {
        $crate::conjugate_invariant_core_test_suite!(@suite $name, $backend, $reference, {});
    };
    (@suite $name:ident, $backend:ty, $reference:ty, { $($host_tests:item)* }) => {
        mod $name {
            type Ci = ::poulpy_hal::layouts::ConjugateInvariant;

            /// The modules, parameters and shapes of the suite, at a degree no backend's core override gate exceeds
            /// (64 under emulation).
            fn setup() -> (
                ::poulpy_hal::layouts::Module<$reference>,
                ::poulpy_hal::layouts::Module<$backend>,
                ::poulpy_hal::test_suite::TestParams,
                ::poulpy_core::test_suite::parity::ParityShapes,
            ) {
                let n = if ::std::env::var_os("POULPY_TEST_EMULATED").is_some_and(|value| value == "1") {
                    64
                } else {
                    256
                };
                (
                    ::poulpy_hal::layouts::Module::<$reference>::new(n as u64),
                    ::poulpy_hal::layouts::Module::<$backend>::new(n as u64),
                    ::poulpy_hal::test_suite::TestParams { size: n, n, base2k: 10 },
                    ::poulpy_core::test_suite::parity::ParityShapes {
                        ranks: vec![1, 2],
                        dsizes: Some(vec![1, 2]),
                        unaligned_digits: true,
                    },
                )
            }

            #[test]
            fn conjugate_invariant_core_parity() {
                use ::poulpy_core::test_suite::parity::*;
                let (reference, module, params, shapes) = setup();
                test_glwe_keyswitch_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_glwe_keyswitch_dft_add_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_glwe_keyswitch_dft_sum_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_gglwe_product_fused_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_gglwe_products_sum_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_glwe_external_product_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_glwe_automorphism_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_glwe_trace_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
            }

            #[test]
            fn conjugate_invariant_core_parity_products() {
                use ::poulpy_core::test_suite::parity::*;
                let (reference, module, params, shapes) = setup();
                test_glwe_tensor_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_glwe_multiplication_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_tensor_relinearize_decrypt_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
                test_glwe_mul_plain_sum_parity::<_, _, Ci>(&params, &shapes, &reference, &module);
            }

            $($host_tests)*
        }
    };
}

#[cfg(all(test, feature = "enable-core"))]
mod tests {
    use poulpy_hal::layouts::ConjugateInvariant;
    #[test]
    fn conjugate_invariant_encryption() {
        let params = poulpy_hal::test_suite::TestParams {
            size: 256,
            n: 256,
            base2k: 10,
        };
        let module = poulpy_hal::layouts::Module::<crate::NTT4x30Portable>::new(256);
        poulpy_core::test_suite::noise::encryption::test_glwe_encrypt_sk::<_, ConjugateInvariant>(&params, &module);
        poulpy_core::test_suite::noise::encryption::test_glwe_encrypt_pk::<_, ConjugateInvariant>(&params, &module);
        poulpy_core::test_suite::noise::automorphism::test_glwe_automorphism::<_, ConjugateInvariant>(&params, &module);
        poulpy_core::test_suite::noise::test_glwe_trace_sum::<_, ConjugateInvariant>(&params, &module);
        poulpy_core::test_suite::noise::encryption::test_gglwe_automorphism_key_encrypt_sk::<_, ConjugateInvariant>(
            &params, &module,
        );
        poulpy_core::test_suite::noise::linear_transformation::test_glwe_hoisted_baby_rotations_match_automorphism::<
            _,
            ConjugateInvariant,
        >(&params, &module);
    }
}

#[cfg(all(test, feature = "enable-core"))]
#[test]
fn conjugate_invariant_key_composition() {
    use poulpy_core::{
        GGLWENoise, GLWEAutomorphismKeyAutomorphism, GLWEAutomorphismKeyEncryptSk,
        api::{GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory, GLWESecretSampling},
        layouts::*,
    };
    use poulpy_hal::{api::*, layouts::*};
    type BE = crate::NTT4x30Portable;
    let module = Module::<BE>::new(8);
    let infos = GLWEAutomorphismKeyLayout {
        n: 8u32.into(),
        base2k: 10u32.into(),
        dnum: 4u32.into(),
        k_aux: 30u32.into(),
        k_digit: 10u32.into(),
        rank: 1u32.into(),
    };
    let mut source_s = module.source([0; 32]);
    let mut source_e = module.source([1; 32]);
    let mut source_a = module.source([2; 32]);
    // The applied key decomposes the rows of the input key whole, their guard included.
    let applied_infos = GLWEAutomorphismKeyLayout {
        dnum: 7u32.into(),
        ..infos
    };
    let mut sk = module.glwe_secret_alloc_from_infos::<_, ConjugateInvariant>(&infos);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_s);
    let mut input = module.glwe_automorphism_key_alloc_from_infos(&infos);
    let mut applied = module.glwe_automorphism_key_alloc_from_infos(&applied_infos);
    let mut output = module.glwe_automorphism_key_alloc_from_infos(&infos);
    let mut scratch = ScratchOwned::<BE>::alloc(
        GLWEAutomorphismKeyEncryptSk::<BE, ConjugateInvariant>::glwe_automorphism_key_encrypt_sk_tmp_bytes(
            &module,
            &applied_infos,
        )
        .max(
            GLWEAutomorphismKeyPreparedFactory::<BE, ConjugateInvariant>::glwe_automorphism_key_prepare_tmp_bytes(
                &module,
                &applied_infos,
            ),
        )
        .max(GGLWENoise::<BE, ConjugateInvariant>::gglwe_noise_tmp_bytes(&module, &infos))
        .max(
            GLWEAutomorphismKeyAutomorphism::<BE, ConjugateInvariant>::glwe_automorphism_key_automorphism_tmp_bytes(
                &module,
                &infos,
                &infos,
                &applied_infos,
            ),
        ),
    );
    module.glwe_automorphism_key_encrypt_sk(&mut input, 25, &sk, &mut source_e, &mut source_a, &mut scratch.arena());
    module.glwe_automorphism_key_encrypt_sk(&mut applied, 25, &sk, &mut source_e, &mut source_a, &mut scratch.arena());
    let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(&applied_infos);
    module.glwe_automorphism_key_prepare(&mut prepared, &applied, &mut scratch.arena());
    module.glwe_automorphism_key_automorphism(
        &mut output,
        &input,
        &GLWEAutomorphismKeyPreparedToBackendRef::to_backend_ref(&prepared),
        &mut scratch.arena(),
    );
    assert_eq!(output.p(), 17);
    let expected = ambient_automorphism(sk.data().at(0, 0), 17);
    let mut transformed_sk = module.glwe_secret_alloc_from_infos(&infos);
    module.glwe_secret_fill_zero(&mut transformed_sk);
    transformed_sk.data_mut().at_mut(0, 0).copy_from_slice(&expected);
    let mut transformed_prepared = module.glwe_secret_prepared_alloc_from_infos(&infos);
    module.glwe_secret_prepare(&mut transformed_prepared, &transformed_sk);
    for row in 0..4 {
        let error = module.gglwe_noise(
            &output,
            row,
            0,
            &sk.data().to_ref(),
            &transformed_prepared,
            &mut scratch.arena(),
        );
        assert!(error.std() < 1e-6, "composed secret relation: {}", error.std());
    }
}
