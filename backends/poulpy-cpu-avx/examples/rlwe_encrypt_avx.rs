use itertools::izip;
use poulpy_cpu_portable::layouts::SvpPPolToBackendMut;
use poulpy_cpu_portable::layouts::SvpPPolToBackendRef;
use poulpy_cpu_portable::layouts::VecZnxBigToBackendMut;
use poulpy_cpu_portable::layouts::VecZnxBigToBackendRef;
use poulpy_cpu_portable::layouts::VecZnxDftToBackendMut;
use poulpy_cpu_portable::layouts::VecZnxDftToBackendRef;
use poulpy_hal::AlignedBuf;

#[cfg(all(
    feature = "enable-avx",
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
use poulpy_cpu_avx::FFT64Avx as BackendImpl;
#[cfg(not(all(
    feature = "enable-avx",
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
)))]
use poulpy_cpu_portable::FFT64Portable as BackendImpl;

use poulpy_hal::{
    api::{
        ScalarZnxFillDistribution, ScratchOwnedAlloc, ScratchOwnedBorrow, SvpApplyDftToDftAssign, SvpPPolAlloc, SvpPPolPrepare,
        VecZnxAddNoise, VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes,
        VecZnxBigSubSmallNegateAssign, VecZnxDftAlloc, VecZnxDftApply, VecZnxFillUniformSource, VecZnxIdftApply,
        VecZnxIdftApplyTmpBytes, VecZnxNormalizeAssign,
    },
    layouts::{
        Module, PrepareHint, ScalarZnx, ScalarZnxToBackendMut, ScalarZnxToBackendRef, ScratchOwned, VecZnx, VecZnxBigOwned,
        VecZnxDftOwned, VecZnxToBackendMut, VecZnxToBackendRef,
    },
    sampling::{Distribution, Noise},
    source::Source,
};

fn main() {
    let n: usize = 16;
    let base2k: usize = 18;
    let ct_size: usize = 3;
    let msg_size: usize = 2;
    let log_scale: usize = msg_size * base2k - 5;
    let noise = Noise::ENCRYPTION;
    let module = Module::<BackendImpl>::new(n as u64);

    let mut scratch = ScratchOwned::<BackendImpl>::alloc(
        module
            .vec_znx_big_normalize_tmp_bytes()
            .max(module.vec_znx_idft_apply_tmp_bytes()),
    );

    let seed: [u8; 32] = [0; 32];
    let mut source: Source = module.source(seed);

    // s <- Z_{-1, 0, 1}[X]/(X^{N}+1)
    let mut s: ScalarZnx<AlignedBuf, i64> = module.scalar_znx_alloc(module.n(), 1);
    module.scalar_znx_fill_distribution(
        1,
        &mut <ScalarZnx<AlignedBuf, i64> as ScalarZnxToBackendMut<BackendImpl>>::to_backend_mut(&mut s),
        0,
        Distribution::TernaryProb(0.5),
        &mut source,
    );

    // Buffer to store s in the DFT domain
    let mut s_dft = module.svp_ppol_alloc(module.n(), s.cols(), PrepareHint::Reuse);

    // s_dft <- DFT(s)
    module.svp_ppol_prepare(
        1,
        &mut s_dft.to_backend_mut(),
        0,
        &<ScalarZnx<AlignedBuf, i64> as ScalarZnxToBackendRef<BackendImpl>>::to_backend_ref(&s),
        0,
    );

    // Allocates a VecZnx with two columns: ct=(0, 0)
    let mut ct: VecZnx<AlignedBuf, i64> = module.vec_znx_alloc(
        module.n(),
        2,       // Number of columns
        ct_size, // Number of small poly per column
    );

    // Fill the second column with random values: ct = (0, a)
    module.vec_znx_fill_uniform_source(
        1,
        base2k,
        base2k * ct_size,
        &mut <VecZnx<AlignedBuf, i64> as VecZnxToBackendMut<BackendImpl>>::to_backend_mut(&mut ct),
        1,
        &mut source,
    );

    let mut buf_dft: VecZnxDftOwned<BackendImpl> = module.vec_znx_dft_alloc(module.n(), 1, ct_size);

    let ct_backend = <VecZnx<AlignedBuf, i64> as VecZnxToBackendRef<BackendImpl>>::to_backend_ref(&ct);
    module.vec_znx_dft_apply(1, 1, 0, &mut buf_dft.to_backend_mut(), 0, &ct_backend, 1);

    // Applies DFT(ct[1]) * DFT(s)
    module.svp_apply_dft_to_dft_assign(
        1,                             // One column
        &mut buf_dft.to_backend_mut(), // DFT(ct[1] * s)
        0,                             // Selects the first column of res
        &s_dft.to_backend_ref(),       // DFT(s)
        0,                             // Selects the first column of s_dft
        0,                             // The step between columns of s_dft
    );

    // BIG(ct[1] * s) <- IDFT(DFT(ct[1] * s)) (not normalized)
    let mut buf_big: VecZnxBigOwned<BackendImpl> = module.vec_znx_big_alloc(module.n(), 1, ct_size);
    module.vec_znx_idft_apply(
        1,
        &mut buf_big.to_backend_mut(),
        0,
        &buf_dft.to_backend_ref(),
        0,
        &mut scratch.borrow(),
    );

    // Creates a plaintext: VecZnx with 1 column
    let mut m = module.vec_znx_alloc(
        module.n(),
        1,        // Number of columns
        msg_size, // Number of small polynomials
    );
    let mut want: Vec<i64> = vec![0; n];
    want.iter_mut().for_each(|x| *x = source.next_u64n(16, 15) as i64);
    m.encode_vec_i64(base2k, 0, log_scale, &want);
    module.vec_znx_normalize_assign(
        1,
        base2k,
        msg_size * base2k,
        0,
        &mut <VecZnx<AlignedBuf, i64> as VecZnxToBackendMut<BackendImpl>>::to_backend_mut(&mut m),
        0,
        &mut scratch.borrow(),
    );

    // m - BIG(ct[1] * s)
    module.vec_znx_big_sub_small_negate_assign(
        1, // One column
        &mut buf_big.to_backend_mut(),
        0, // Selects the first column of the receiver
        &<VecZnx<AlignedBuf, i64> as VecZnxToBackendRef<BackendImpl>>::to_backend_ref(&m),
        0, // Selects the first column of the message
    );

    // Normalizes back to VecZnx
    // ct[0] <- m - BIG(c1 * s)
    module.vec_znx_big_normalize(
        1,
        &mut <VecZnx<AlignedBuf, i64> as VecZnxToBackendMut<BackendImpl>>::to_backend_mut(&mut ct),
        base2k,
        ct_size * base2k,
        0,
        0,
        &buf_big.to_backend_ref(),
        base2k,
        0,
        &mut [],
        &mut scratch.borrow(),
    );

    // Add noise to ct[0]
    // ct[0] <- ct[0] + e
    module.vec_znx_add_noise(
        1,
        base2k,
        base2k * ct_size,
        &mut <VecZnx<AlignedBuf, i64> as VecZnxToBackendMut<BackendImpl>>::to_backend_mut(&mut ct),
        0,
        noise,
        &mut source,
    );

    // Final ciphertext: ct = (-a * s + m + e, a)

    // Decryption

    // DFT(ct[1] * s)
    let ct_backend = <VecZnx<AlignedBuf, i64> as VecZnxToBackendRef<BackendImpl>>::to_backend_ref(&ct);
    module.vec_znx_dft_apply(1, 1, 0, &mut buf_dft.to_backend_mut(), 0, &ct_backend, 1);
    module.svp_apply_dft_to_dft_assign(1, &mut buf_dft.to_backend_mut(), 0, &s_dft.to_backend_ref(), 0, 0);

    // BIG(c1 * s) = IDFT(DFT(c1 * s))
    module.vec_znx_idft_apply(
        1,
        &mut buf_big.to_backend_mut(),
        0,
        &buf_dft.to_backend_ref(),
        0,
        &mut scratch.borrow(),
    );

    // BIG(c1 * s) + ct[0]
    module.vec_znx_big_add_small_assign(
        1,
        &mut buf_big.to_backend_mut(),
        0,
        &<VecZnx<AlignedBuf, i64> as VecZnxToBackendRef<BackendImpl>>::to_backend_ref(&ct),
        0,
    );

    // m + e <- BIG(ct[1] * s + ct[0])
    let mut res = module.vec_znx_alloc(module.n(), 1, ct_size);
    module.vec_znx_big_normalize(
        1,
        &mut <VecZnx<AlignedBuf, i64> as VecZnxToBackendMut<BackendImpl>>::to_backend_mut(&mut res),
        base2k,
        ct_size * base2k,
        0,
        0,
        &buf_big.to_backend_ref(),
        base2k,
        0,
        &mut [],
        &mut scratch.borrow(),
    );

    // have = m * 2^{log_scale} + e
    let mut have: Vec<i64> = vec![i64::default(); n];
    res.decode_vec_i64(base2k, 0, ct_size * base2k, &mut have);
    let scale: f64 = (1 << (res.size() * base2k - log_scale)) as f64;
    izip!(want.iter(), have.iter()).enumerate().for_each(|(i, (a, b))| {
        println!("{}: {} {}", i, a, (*b as f64) / scale);
    });
}
