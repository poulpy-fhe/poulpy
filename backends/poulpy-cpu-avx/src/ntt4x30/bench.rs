//! Non-secret test spectra. The actual key generation is intentionally out of scope here.
use super::{NTT4x30Avx as Avx, vmp};
use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_core::oep::gglwe_product_digit_output_size;
use poulpy_cpu_rayon::RayonTaskExecutor as Pool;
use poulpy_hal::{execution::TaskExecutor, layouts::*};
use std::hint::black_box;
use std::time::Instant;

pub fn components() {
    let count: usize = std::env::var("COUNT").unwrap_or("7".to_owned()).parse().unwrap();
    if std::env::var_os("CONVOLUTIONS").is_some() {
        return convolutions(count);
    }
    if std::env::var_os("TRANSFORMS").is_some() {
        println!("n,ci,limbs,block,trial,fwd_ns,inv_ns");
        transforms::<false>(65536, 30, count);
        transforms::<true>(65536, 22, count);
        transforms::<false>(131072, 25, count);
        return;
    }
    let m = Module::<Avx>::new(131072);
    let mut random = 0xfe4791e9bc36955cu64;
    let mut fill = |s: &mut [u32]| {
        for v in s {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            *v = random as u32 % 1_049_100_289;
        }
    };
    println!("n,rows,dsize,limbs,width,out,units,trial,read_ns,stock_ns,tile2_ns,tile4_ns,tile6_ns");
    let mut shapes = vec![
        (65536, 7, 4, 28, 33, 30),
        (65536, 5, 5, 25, 31, 27),
        (65536, 3, 8, 24, 33, 26),
        (65536, 3, 8, 18, 33, 20),
        (131072, 3, 8, 23, 33, 25),
        (131072, 1, 15, 15, 31, 17),
    ];
    if let Ok(path) = std::env::var("SHAPES") {
        shapes.clear();
        for line in std::fs::read_to_string(path).unwrap().lines() {
            if !line.starts_with("gglwe_product_digits_strided ") {
                continue;
            }
            let v: Vec<usize> = line.split_whitespace().skip(1).map(|p| p.parse().unwrap()).collect();
            shapes.push((v[0], v[2], v[3], v[1], v[4], v[5]));
        }
    }
    for (n, r, d, a, k, o) in shapes {
        let mut key = VmpPMatOwned::<Avx, Standard>::alloc(n, r, 1, 2, k, PrepareHint::Reuse);
        let mut src = VecZnxDftOwned::<Avx, Standard>::alloc(n, 1, a);
        let mut dst = VecZnxDftOwned::<Avx, Standard>::alloc(n, 2, o);
        let mut fast = VecZnxDftOwned::<Avx, Standard>::alloc(n, 2, o);
        fill(cast_slice_mut(key.data_mut()));
        fill(cast_slice_mut(src.data_mut()));
        let mut tmp = vec![0u64; vmp::vmp_apply_digits_strided_tmp_bytes_avx(1, a, d, r, 1, 6) / 8];
        let units: usize = (0..d)
            .map(|i| ((a + i) / d).min(r) * 2 * gglwe_product_digit_output_size(o, k, d, i, 3).min(k - i))
            .sum::<usize>()
            * n
            / 65536;
        for t in 0..=count {
            let time = Instant::now();
            let words: &[u64] = cast_slice(key.data());
            let mut checksum = [0u64; 6];
            let span = words.len().div_ceil(6);
            Pool::for_each_chunked(6, &mut checksum, 1, |sum, idx| {
                sum[0] = words[idx * span..((idx + 1) * span).min(words.len())]
                    .iter()
                    .fold(0u64, |acc, &x| acc.wrapping_add(x));
            });
            black_box(checksum);
            let read = time.elapsed().as_nanos();
            let time = Instant::now();
            vmp::vmp_apply_dft_to_dft_digits_strided_avx::<Standard, Pool>(
                &m,
                &mut dst.to_backend_mut(),
                &src.to_backend_ref(),
                d,
                3,
                &key.to_backend_ref(),
                &mut tmp,
            );
            black_box(&dst);
            let stock = time.elapsed().as_nanos();
            let mut ts = [0u128; 3];
            for slot in 0..3 {
                let time = Instant::now();
                macro_rules! test {
                    ($t:expr) => {
                        assert!(super::center::apply::<Pool, $t>(
                            n,
                            r,
                            d,
                            a,
                            k,
                            o,
                            3,
                            cast_slice(src.data()),
                            cast_slice(key.data()),
                            cast_slice_mut(fast.data_mut())
                        ))
                    };
                }
                let i = (slot + t) % 3;
                match i {
                    0 => test!(2),
                    1 => test!(4),
                    _ => test!(6),
                }
                ts[i] = time.elapsed().as_nanos();
                if t == 0 {
                    assert!(fast.data()[..] == dst.data()[..], "parity failed");
                }
                black_box(&fast);
            }
            let [x, y, z] = ts;
            println!("{n},{r},{d},{a},{k},{o},{units},{t},{read},{stock},{x},{y},{z}");
        }
        if std::env::var_os("FIRST").is_some() {
            break;
        }
    }
}

fn transforms<const CI: bool>(n: usize, limbs: usize, count: usize) {
    use super::{split, vec_znx_dft};
    use poulpy_cpu_portable::kernels::SendPtr;
    let m = Module::<Avx>::new(n as u64);
    let mut random = 0xefe9b6a9223105fcu64;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random
    };
    let mut input: Vec<i64> = (0..limbs * n).map(|_| (next() as i64) >> 12).collect();
    input[0] = i64::MAX;
    input[1] = i64::MIN;
    input[n / 2] = 0;
    let mut spec = vec![0u32; 4 * n * limbs];
    let mut result = vec![0i128; n * limbs];
    let mut tmp = vec![0u64; 4 * n * 6];
    let mut spectrum2 = spec.clone();
    let mut result2 = result.clone();
    let raw: Vec<u32> = (0..4 * limbs * n)
        .map(|i| (next() % super::arithmetic_avx::Q_VEC[i % 4]) as u32)
        .collect();
    let fwd = |dst: &mut [u32], tmp: &mut [u64], block: usize| {
        let p = SendPtr::new(dst.as_mut_ptr());
        let start = Instant::now();
        Pool::for_each_chunked(limbs, tmp, 4 * n, |t, i| unsafe {
            let s = &input[i * n..(i + 1) * n];
            let out = std::slice::from_raw_parts_mut(p.get().add(4 * n * i), 4 * n);
            if block == 0 {
                if CI {
                    vec_znx_dft::dft_limb_wide::<ConjugateInvariant>(&m, n, t, s);
                } else {
                    vec_znx_dft::dft_limb_wide::<Standard>(&m, n, t, s);
                }
                vec_znx_dft::pack_limb_q120(n, out, t)
            } else {
                match block {
                    256 => split::forward::<CI, 256>(s, t),
                    1024 => split::forward::<CI, 1024>(s, t),
                    4096 => split::forward::<CI, 4096>(s, t),
                    _ => split::forward::<CI, 65536>(s, t),
                }
                split::pack(out.as_mut_ptr(), t, n, 1);
            }
        });
        start.elapsed().as_nanos()
    };
    let inv = |dst: &mut [i128], tmp: &mut [u64], block: usize| {
        let p = SendPtr::new(dst.as_mut_ptr());
        let start = Instant::now();
        Pool::for_each_chunked(limbs, tmp, 4 * n, |t, i| unsafe {
            let s = &raw[i * 4 * n..(i + 1) * 4 * n];
            let out = std::slice::from_raw_parts_mut(p.get().add(n * i), n);
            if block == 0 {
                if CI {
                    vec_znx_dft::idft_limb::<ConjugateInvariant>(&m, n, out, s, t);
                } else {
                    vec_znx_dft::idft_limb::<Standard>(&m, n, out, s, t);
                }
            } else {
                match block {
                    256 => split::inverse::<CI, 256>(s, t),
                    1024 => split::inverse::<CI, 1024>(s, t),
                    4096 => split::inverse::<CI, 4096>(s, t),
                    _ => split::inverse::<CI, 65536>(s, t),
                }
                if block == 256 || block == 4096 {
                    split::reconstruct::<false>(t, out)
                } else {
                    split::reconstruct::<true>(t, out)
                };
            }
        });
        start.elapsed().as_nanos()
    };
    for trial in 0..=count {
        for idx in 0..5 {
            let block = [0, 256, 1024, 4096, 65536][(idx + trial) % 5];
            let ft = fwd(if block == 0 { &mut spec } else { &mut spectrum2 }, &mut tmp, block);
            let it = inv(if block == 0 { &mut result } else { &mut result2 }, &mut tmp, block);
            if trial == 0 && block != 0 {
                if let Some(i) = spec.iter().zip(&spectrum2).position(|(a, b)| a != b) {
                    panic!("forward {n} CI={CI} at {i} expected {} got {}", spec[i], spectrum2[i]);
                }
                if let Some(i) = result.iter().zip(&result2).position(|(a, b)| a != b) {
                    panic!("inverse {n} CI={CI} at {i} expected {} got {}", result[i], result2[i]);
                }
            }
            println!("{n},{CI},{limbs},{block},{trial},{ft},{it}");
        }
    }
}

fn convolutions(count: usize) {
    use super::{convolution, dot};
    use poulpy_cpu_portable::kernels::ntt4x30::vec_znx_dft::NttMetaHandle;
    use poulpy_cpu_rayon::ntt4x30::PackedNtt4x30Base;
    let n = 65536;
    let m = Module::<Avx>::new(n as u64);
    let mut random = 0xf49b5b67ac31ee59u64;
    let mut fill = |s: &mut [u32]| {
        for (j, v) in s.iter_mut().enumerate() {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            let q = super::arithmetic_avx::Q_VEC[j % 4] as u32;
            *v = match j / 4 % 127 {
                0 => q - 1,
                1 => q / 2,
                2 => q / 2 + 1,
                _ => random as u32 % q,
            };
        }
    };
    println!("kind,a,b,out,terms,units,trial,stock_ns,dot_ns");
    for &(a, b, o, offset, terms) in &[
        (28, 1, 28, 0, 4),
        (25, 1, 25, 0, 3),
        (3, 1, 3, 0, 4),
        (24, 24, 25, 22, 0),
        (22, 21, 22, 20, 0),
        (16, 16, 17, 14, 0),
    ] {
        let mut x = CnvPVecLOwned::<Avx>::alloc(n, terms.max(2), a, PrepareHint::Reuse);
        let mut y = CnvPVecROwned::<Avx>::alloc(n, terms.max(2), b, PrepareHint::Reuse);
        fill(cast_slice_mut(x.data_mut()));
        fill(cast_slice_mut(y.data_mut()));
        let mut dst = VecZnxDftOwned::<Avx>::alloc(n, 2, o);
        let mut other = VecZnxDftOwned::<Avx>::alloc(n, 2, o);
        let args: Vec<_> = (0..terms)
            .map(|i| CnvDftAccTerm {
                a: x.to_backend_ref(),
                a_col: i,
                b: y.to_backend_ref(),
                b_col: i,
                b_galois: 1,
            })
            .collect();
        fn data(z: &[u32], n: usize, width: usize, idx: usize) -> &[u32] {
            &z[4 * n * width * idx..4 * n * width * (idx + 1)]
        }
        let xx: &[u32] = cast_slice(x.data());
        let yy: &[u32] = cast_slice(y.data());
        let units = (offset..offset + o)
            .map(|k| (k + 1).min(b) - (k + 1).saturating_sub(a))
            .sum::<usize>()
            * terms.max(1);
        for pair in [false, true] {
            if pair && terms > 0 {
                continue;
            }
            let kind = if terms > 0 {
                "diag"
            } else if pair {
                "pair"
            } else {
                "dense"
            };
            for t in 0..=count {
                let mut times = [0u128; 2];
                for j in 0..2 {
                    let i = (j + t) % 2;
                    let time = Instant::now();
                    if i == 0 {
                        if terms > 0 {
                            <Avx as PackedNtt4x30Base<Standard>>::cnv_apply_dft_sum::<Avx, Pool>(
                                &m,
                                &m,
                                0,
                                &mut dst.to_backend_mut(),
                                1,
                                &args,
                                &mut [],
                            );
                        } else {
                            unsafe {
                                convolution::cnv_pairwise_apply_dft::<Avx, Pool, Standard>(
                                    &m,
                                    m.get_bbc_meta(),
                                    offset,
                                    &mut dst.to_backend_mut(),
                                    1,
                                    &x.to_backend_ref(),
                                    &y.to_backend_ref(),
                                    0,
                                    pair as usize,
                                );
                            }
                        }
                    } else if terms > 0 {
                        assert!(dot::cnv_apply_dft_sum::<Standard, Avx, Pool>(
                            0,
                            &mut other.to_backend_mut(),
                            1,
                            &args
                        ));
                    } else {
                        macro_rules! run {
                            ($pair:expr) => {
                                dot::dense::<Pool, $pair>(
                                    n,
                                    2,
                                    1,
                                    o,
                                    offset,
                                    data(xx, n, a, 0),
                                    data(xx, n, a, 1),
                                    a,
                                    data(yy, n, b, 0),
                                    data(yy, n, b, 1),
                                    b,
                                    cast_slice_mut(other.data_mut()),
                                )
                            };
                        }
                        if pair { run!(true) } else { run!(false) }
                    }
                    times[i] = time.elapsed().as_nanos();
                }
                if t == 0 {
                    assert!(dst.data()[..] == other.data()[..], "parity {kind} {a} {b}");
                }
                black_box(&other);
                let [s, f] = times;
                println!("{kind},{a},{b},{o},{terms},{units},{t},{s},{f}");
            }
        }
    }
}
