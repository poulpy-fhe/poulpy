//! Checks of the fused NTT4x30 kernels of the SIMD backends, against the portable NTT and against the arithmetic their
//! bounds state.
use poulpy_core::oep::GGLWEProductDigitsStridedImpl;
use poulpy_hal::{
    api::{ModuleN, ScratchOwnedAlloc, VecZnxDftAlloc, VmpPMatAlloc},
    layouts::{
        Backend, ConjugateInvariant, HostDataMut, HostDataRef, MAX_RING_DEGREE, Module, PrepareHint, Ring, ScratchOwned,
        Standard, VecZnxDftOwned, VecZnxDftToBackendMut, VecZnxDftToBackendRef, VmpPMatOwned, VmpPMatToBackendRef, ZnxView,
        ZnxViewMut,
    },
};

use crate::{
    NTT4x30Portable,
    kernels::ntt4x30::{
        NttDFTExecute, NttFromZnx64, NttToZnx128,
        fused::{FOLD, FusedKernels, INVERSE, Q_VEC, SplitTables, forward_ring, idft_limb, mul_bound, twiddle},
        ntt::{NttTable, NttTableInv},
        primes::Primes30,
        vec_znx_dft::{NttPlan, NttPlanNew},
    },
};

fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn random(count: usize) -> impl Iterator<Item = u64> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    (0..count).map(move |_| {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    })
}

fn split_transform<K: FusedKernels, R: Ring>()
where
    NTT4x30Portable: NttDFTExecute<NttTable<Primes30, R>> + NttDFTExecute<NttTableInv<Primes30, R>>,
    NttPlan<Primes30, R>: NttPlanNew,
{
    let mut state = 0x2545_f491_4f6c_dd1d;
    // One table set serves every degree, as a module of the largest degree does.
    let tables = SplitTables::new(8, MAX_RING_DEGREE as usize);
    for log_n in 3..=MAX_RING_DEGREE.trailing_zeros() {
        let n = 1usize << log_n;
        let plan = NttPlan::<Primes30, R>::new(n);
        let (forward, inverse) = (plan.ntt(), plan.intt());
        let mut src: Vec<i64> = (0..n).map(|_| next(&mut state) as i64).collect();
        src[0] = i64::MIN;
        src[n - 1] = i64::MAX;
        let reference = |src: &[i64]| {
            let mut full = vec![0i64; n];
            let gap = n / src.len();
            for (i, &v) in src.iter().enumerate() {
                full[i * gap] = v;
            }
            let mut want = vec![0u64; 4 * n];
            NTT4x30Portable::ntt_from_znx64(&mut want, &full);
            NTT4x30Portable::ntt_dft_execute(forward, &mut want);
            for (i, w) in want.iter_mut().enumerate() {
                *w %= Q_VEC[i % 4];
            }
            want
        };
        let mut have = vec![0u64; 4 * n];
        for gap in [1usize, 2, 4, 16].into_iter().filter(|&gap| gap <= n) {
            let small = &src[..n / gap];
            let want = reference(small);
            forward_ring::<K, R>(&tables, n, small, &mut have);
            for (i, (&h, &w)) in have.iter().zip(&want).enumerate() {
                assert_eq!(
                    (h as i64).rem_euclid(Q_VEC[i % 4] as i64) as u64,
                    w,
                    "forward n={n} gap={gap} at {i}"
                );
            }
        }
        let mut residues = reference(&src);
        let mut packed = vec![0u32; 4 * n];
        // SAFETY: `packed` holds 4 * n words, written at stride one.
        unsafe { K::pack(packed.as_mut_ptr(), &residues, n, 1) };
        let mut have_inv = vec![0i128; n];
        idft_limb::<K, R>(&tables, n, &mut have_inv, &packed, &mut have);
        NTT4x30Portable::ntt_dft_execute(inverse, &mut residues);
        let mut want_inv = vec![0i128; n];
        NTT4x30Portable::ntt_to_znx128(&mut want_inv, n, &residues);
        assert!(have_inv == want_inv, "inverse n={n}");
    }
}

/// The split transform of `K` against the portable NTT at every degree it takes, on both rings: the forward residues,
/// the forward of an embedded input, and the coefficients the inverse reconstructs.
pub fn test_fused_split_transform<K: FusedKernels>() {
    split_transform::<K, Standard>();
    split_transform::<K, ConjugateInvariant>();
}

/// The lane identities the bounds of [`fused`](crate::kernels::ntt4x30::fused) rest on, at the ends of their input
/// ranges: `canonical(v)` the residues of any u64 `v`, `fold(x)` of any i64 `x` within [`FOLD`], and `mul(x, w)` of `x`
/// up to its signed-lane limit by the [`twiddle`] words `w` within [`mul_bound`], each per prime.
pub fn test_fused_bounds(
    canonical: impl Fn(u64) -> [u64; 4],
    fold: impl Fn(i64) -> [u64; 4],
    mul: impl Fn(i64, [u64; 4]) -> [u64; 4],
) {
    let mut words = vec![0, 1, u32::MAX as u64, 1 << 32, (1 << 63) - 1, 1 << 63, u64::MAX - 1, u64::MAX];
    for &q in &Q_VEC {
        let top = u64::MAX - u64::MAX % q;
        words.extend([q - 1, q, 2 * q - 1, 2 * q, top - 1, top, u64::MAX - q]);
    }
    words.extend(random(1 << 16));
    for &v in &words {
        let got = canonical(v);
        for (p, &q) in Q_VEC.iter().enumerate() {
            assert_eq!(got[p], v % q, "canonical({v}) mod {q}");
        }
    }

    let mut xs = vec![
        i64::MIN,
        i64::MIN + 1,
        -(1 << 32),
        -1,
        0,
        1,
        u32::MAX as i64,
        1 << 32,
        i64::MAX - 1,
        i64::MAX,
    ];
    xs.extend(random(1 << 16).map(|v| v as i64));
    for &x in &xs {
        let got = fold(x);
        for (p, &q) in Q_VEC.iter().enumerate() {
            let g = got[p] as i64;
            assert!(g.unsigned_abs() <= FOLD, "fold({x}) = {g}");
            assert_eq!((g as i128 - x as i128).rem_euclid(q as i128), 0, "fold({x}) mod {q}");
        }
    }

    // Per prime, the r with r * 2^32 = (q - 1) / 2 + k mod q: roots whose high word is at an end of the centred range.
    let q_half = |k: u64| {
        Q_VEC.map(|q| {
            let pow = |mut b: u64, mut e: u64| {
                let mut r = 1u64;
                while e > 0 {
                    if e & 1 == 1 {
                        r = r * b % q;
                    }
                    b = b * b % q;
                    e >>= 1;
                }
                r
            };
            (q / 2 + k) * pow((1 << 32) % q, q - 2) % q
        })
    };
    let limit = i64::MAX - (1 << 31);
    let inv = 4 * INVERSE as i64;
    let mut xs = vec![-limit, -inv, -(1 << 31), -1, 0, 1, (1 << 31) - 1, 1 << 31, inv, limit];
    xs.extend(random(1 << 12).map(|v| (v % limit as u64) as i64 * if v & 1 == 0 { 1 } else { -1 }));
    let roots: Vec<[u64; 4]> = [Q_VEC.map(|_| 1), Q_VEC.map(|q| q / 2), Q_VEC.map(|q| q - 1)]
        .into_iter()
        .chain([Q_VEC.map(|q| q / 2 + 1), Q_VEC.map(|q| q - 2), q_half(0), q_half(1)])
        .chain(random(64).map(|v| Q_VEC.map(|q| (v >> 3) % q)))
        .collect();
    for r in &roots {
        let w = std::array::from_fn(|p| twiddle(r[p], Q_VEC[p]));
        for &x in &xs {
            let got = mul(x, w);
            for (p, &q) in Q_VEC.iter().enumerate() {
                let g = got[p] as i64;
                assert!(g.unsigned_abs() <= mul_bound(x.unsigned_abs()), "mul({x}, {}) = {g}", r[p]);
                let want = x as i128 * r[p] as i128;
                assert_eq!((g as i128 - want).rem_euclid(q as i128), 0, "mul({x}, {}) mod {q}", r[p]);
            }
        }
    }
}

/// The fused gadget product of `BE` refuses, before any write and with the message of
/// [`check_gadget_product`](crate::kernels::ntt4x30::fused::check_gadget_product), a destination or an input whose
/// columns or degree differ from the key's.
pub fn test_fused_gadget_product_rejects_shape_mismatch<BE>(module: &Module<BE>)
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Standard>,
    Module<BE>: ModuleN + VecZnxDftAlloc<BE> + VmpPMatAlloc<BE>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let n = module.n();
    let (rows, size, dsize) = (2, 4, 2);
    let pmat: VmpPMatOwned<BE, Standard> = module.vmp_pmat_alloc(n, rows, 1, 2, size, PrepareHint::Reuse);
    // (res degree, res columns, a degree, a columns), each with one field off the key's shape.
    let shapes = [(n, 3, n, 1), (n, 2, n, 2), (n, 2, n / 2, 1), (n / 2, 2, n, 1)];
    for (res_n, res_cols, a_n, a_cols) in shapes.into_iter().filter(|s| s.0.min(s.2) >= BE::MIN_DEGREE) {
        let mut res: VecZnxDftOwned<BE, Standard> = module.vec_znx_dft_alloc(res_n, res_cols, size);
        let a: VecZnxDftOwned<BE, Standard> = module.vec_znx_dft_alloc(a_n, a_cols, size);
        for (i, w) in bytemuck::cast_slice_mut::<_, u8>(res.to_backend_mut().raw_mut())
            .iter_mut()
            .enumerate()
        {
            *w = i as u8 ^ 0x55;
        }
        let before = bytemuck::cast_slice::<_, u8>(res.to_backend_ref().raw()).to_vec();
        let bytes = BE::gglwe_product_digits_strided_tmp_bytes(module, size, a_cols, size, dsize, rows, 1, 2, size);
        let mut scratch = ScratchOwned::<BE>::alloc(bytes);
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            BE::gglwe_product_digits_strided(
                module,
                &mut res.to_backend_mut(),
                &a.to_backend_ref(),
                dsize,
                0,
                &pmat.to_backend_ref(),
                &mut scratch.arena(),
            )
        }));
        let payload = refused.expect_err("a shape off the key's was accepted");
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        let shape = format!("res {res_n}x{res_cols}, a {a_n}x{a_cols}");
        assert_eq!(
            message, "gadget product: a and res must have the degree of pmat, and its input and output columns",
            "{shape}"
        );
        assert!(
            bytemuck::cast_slice::<_, u8>(res.to_backend_ref().raw()) == before,
            "{shape}: res written before the refusal"
        );
    }
}
