//! Checks of the fused NTT4x30 kernels of the SIMD backends, against the portable NTT and against the arithmetic their
//! bounds state.
use std::panic::{AssertUnwindSafe, catch_unwind};

use bytemuck::{cast_slice, cast_slice_mut};
use poulpy_core::{
    api::GGLWEPreparedFactory,
    layouts::{BackendGGLWE, BackendGGLWEPrepared, Base2K, Dnum, GGLWEAlloc, GGLWEPreparedToBackendRef, Rank, TorusPrecision},
    oep::GGLWEProductDigitsStridedImpl,
};
use poulpy_hal::{
    api::{ModuleN, ScratchOwnedAlloc, VecZnxDftAlloc, VmpPMatAlloc},
    execution::SerialTaskExecutor,
    layouts::{
        Backend, ConjugateInvariant, CrtWord, HostDataMut, HostDataRef, MAX_RING_DEGREE, Module, PrepareHint, Ring, ScratchOwned,
        Standard, VecZnxDftOwned, VecZnxDftToBackendMut, VecZnxDftToBackendRef, VmpPMatOwned, VmpPMatToBackendRef, ZnxView,
        ZnxViewMut,
    },
};

use crate::{
    NTT4x30Portable,
    kernels::ntt4x30::{
        NttDFTExecute, NttFromZnx64, NttToZnx128,
        fused::{
            FOLD, Fold, FusedKernels, GadgetTerm, INVERSE, MAX_GADGET_TERMS, Q_VEC, SplitTables, forward_ring, gadget_products,
            gadget_products_tmp_bytes, idft_limb, mul_bound, twiddle,
        },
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

fn split_transform<K: FusedKernels, R: Ring>(max_degree: usize)
where
    NTT4x30Portable: NttDFTExecute<NttTable<Primes30, R>> + NttDFTExecute<NttTableInv<Primes30, R>>,
    NttPlan<Primes30, R>: NttPlanNew,
{
    let mut state = 0x2545_f491_4f6c_dd1d;
    // One table set serves every degree, as a module of the largest degree does.
    let tables = SplitTables::new(8, max_degree);
    for log_n in 3..=max_degree.trailing_zeros() {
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

/// The split transform of `K` against the portable NTT at every degree from 8 to `max_degree`, a power of two up to
/// [`MAX_RING_DEGREE`], on both rings: the forward residues, the forward of an embedded input, and the coefficients the
/// inverse reconstructs.
pub fn test_fused_split_transform<K: FusedKernels>(max_degree: usize) {
    assert!(
        max_degree.is_power_of_two() && (8..=MAX_RING_DEGREE as usize).contains(&max_degree),
        "split transform: degrees from 8 to 2^17"
    );
    split_transform::<K, Standard>(max_degree);
    split_transform::<K, ConjugateInvariant>(max_degree);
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

/// The panic message of `run`, which must panic.
fn panic_message(run: impl FnOnce(), what: &str) -> String {
    let payload = catch_unwind(AssertUnwindSafe(run)).expect_err(what);
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default()
}

/// The message of `BE`'s gadget product refusing `a` and `dsize` against `pmat`, after checking that the refusal left
/// a poisoned `res` unchanged.
fn gadget_product_refusal<BE>(
    module: &Module<BE>,
    res: &mut VecZnxDftOwned<BE, Standard>,
    a: &VecZnxDftOwned<BE, Standard>,
    dsize: usize,
    pmat: &VmpPMatOwned<BE, Standard>,
    what: &str,
) -> String
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Standard>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    for (i, w) in cast_slice_mut::<_, u8>(res.to_backend_mut().raw_mut()).iter_mut().enumerate() {
        *w = i as u8 ^ 0x55;
    }
    let before = cast_slice::<_, u8>(res.to_backend_ref().raw()).to_vec();
    let bytes = BE::gglwe_product_digits_strided_tmp_bytes(
        module,
        res.size(),
        a.cols(),
        a.size(),
        dsize,
        pmat.rows(),
        pmat.cols_in(),
        pmat.cols_out(),
        pmat.size(),
    );
    let mut scratch = ScratchOwned::<BE>::alloc(bytes);
    let message = panic_message(
        || {
            BE::gglwe_product_digits_strided(
                module,
                &mut res.to_backend_mut(),
                &a.to_backend_ref(),
                dsize,
                0,
                &pmat.to_backend_ref(),
                &mut scratch.arena(),
            )
        },
        what,
    );
    assert!(
        cast_slice::<_, u8>(res.to_backend_ref().raw()) == before,
        "{what}: res written before the refusal"
    );
    message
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
        let shape = format!("res {res_n}x{res_cols}, a {a_n}x{a_cols}");
        assert_eq!(
            gadget_product_refusal(module, &mut res, &a, dsize, &pmat, &shape),
            "gadget product: a and res must have the degree of pmat, and its input and output columns",
            "{shape}"
        );
    }
}

/// The fused gadget product of `BE` refuses `dsize == 0` before any write, with the panic of the reference's
/// `assert_ne!(dsize, 0)`.
pub fn test_fused_gadget_product_rejects_zero_dsize<BE>(module: &Module<BE>)
where
    BE: Backend + GGLWEProductDigitsStridedImpl<Standard>,
    Module<BE>: ModuleN + VecZnxDftAlloc<BE> + VmpPMatAlloc<BE>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, rows, size) = (module.n(), 2, 4);
    let pmat: VmpPMatOwned<BE, Standard> = module.vmp_pmat_alloc(n, rows, 1, 2, size, PrepareHint::Reuse);
    let mut res: VecZnxDftOwned<BE, Standard> = module.vec_znx_dft_alloc(n, 2, size);
    let a: VecZnxDftOwned<BE, Standard> = module.vec_znx_dft_alloc(n, 1, size);
    let dsize = 0usize;
    let want = panic_message(|| assert_ne!(dsize, 0), "assert_ne!(0, 0) passed");
    assert_eq!(
        gadget_product_refusal(module, &mut res, &a, dsize, &pmat, "dsize == 0 was accepted"),
        want
    );
}

/// A wider term in a later pass needs more worker space. Even a one-word shortfall must leave the entire
/// destination untouched. The two passes share one digit table.
pub fn test_fused_gadget_products_scratch<BE>(module: &Module<BE>)
where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64> + FusedKernels,
    Module<BE>: ModuleN + VecZnxDftAlloc<BE> + VmpPMatAlloc<BE>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, dsize, wide_size) = (module.n(), 2, 33);
    let matrix: VmpPMatOwned<BE, Standard> = module.vmp_pmat_alloc(n, 17, 1, 2, 36, PrepareHint::Reuse);
    let narrow = module.vec_znx_dft_alloc(n, 1, 1);
    let wide = module.vec_znx_dft_alloc(n, 1, wide_size);
    let mut res = module.vec_znx_dft_alloc(n, 2, 4);
    let (key, a, b) = (matrix.to_backend_ref(), narrow.to_backend_ref(), wide.to_backend_ref());
    let term = |i| (if i == MAX_GADGET_TERMS { &b } else { &a }, dsize, 3, &key);
    let count = MAX_GADGET_TERMS + 1;
    let words = gadget_products_tmp_bytes(wide_size, MAX_GADGET_TERMS * dsize, 1) / size_of::<u64>();
    let mut tmp = vec![u64::MAX; words];
    cast_slice_mut::<_, u8>(res.to_backend_mut().raw_mut()).fill(0x55);
    let before = cast_slice::<_, u8>(res.to_backend_ref().raw()).to_vec();
    let empty = panic_message(
        || gadget_products::<BE, SerialTaskExecutor, Standard, BE>(&mut res.to_backend_mut(), 4, 0, term, &Fold::NONE, &mut tmp),
        "accepted an empty input list",
    );
    assert_eq!(empty, "gadget product: no inputs");
    assert!(cast_slice::<_, u8>(res.to_backend_ref().raw()) == before);
    let message = panic_message(
        || {
            gadget_products::<BE, SerialTaskExecutor, Standard, BE>(
                &mut res.to_backend_mut(),
                4,
                count,
                term,
                &Fold::NONE,
                &mut tmp[..words - 1],
            )
        },
        "accepted a short final worker",
    );
    assert_eq!(message, "gadget product: scratch below its query");
    assert!(
        cast_slice::<_, u8>(res.to_backend_ref().raw()) == before,
        "the first pass wrote res"
    );
    gadget_products::<BE, SerialTaskExecutor, Standard, BE>(&mut res.to_backend_mut(), 4, count, term, &Fold::NONE, &mut tmp);
    assert!(cast_slice::<_, u8>(res.to_backend_ref().raw()).iter().all(|&b| b == 0));
}

fn zero_key<BE: Backend>(module: &Module<BE>, dnum: Dnum, k_digit: TorusPrecision) -> BackendGGLWEPrepared<BE>
where
    Module<BE>: GGLWEPreparedFactory<BE, Standard>,
{
    let coeffs: BackendGGLWE<BE> = module.gglwe_alloc(Base2K(30), dnum, k_digit, k_digit, Rank(1), Rank(1));
    let mut key = module.gglwe_prepared_alloc_from_infos(&coeffs);
    let prepare = module.gglwe_prepare_tmp_bytes(&coeffs);
    module.gglwe_prepare(&mut key, &coeffs, &mut ScratchOwned::<BE>::alloc(prepare).arena());
    key
}

/// The largest pass's digit table exceeds the fallback budget on this narrow output. One byte below the
/// selected query must fail before any write, even though a loop over single products would fit.
pub fn test_fused_gglwe_products_sum_scratch<BE>(module: &Module<BE>)
where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64> + GGLWEProductDigitsStridedImpl<Standard>,
    Module<BE>: ModuleN + VecZnxDftAlloc<BE> + GGLWEPreparedFactory<BE, Standard>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let key = zero_key(module, Dnum(1), TorusPrecision(32 * 30));
    let key = key.to_backend_ref();
    let a = module.vec_znx_dft_alloc(module.n(), 1, 1);
    let a = a.to_backend_ref();
    let mut res = module.vec_znx_dft_alloc(module.n(), 2, 1);
    cast_slice_mut::<_, u8>(res.to_backend_mut().raw_mut()).fill(0x55);
    let before = cast_slice::<_, u8>(res.to_backend_ref().raw()).to_vec();
    let bytes = BE::gglwe_products_sum_tmp_bytes(module, 1, 1, 1, &key);
    assert!(bytes > BE::gglwe_product_fused_tmp_bytes(module, 1, 1, 1, &key));
    let mut store = ScratchOwned::<BE>::alloc(bytes);
    store.arena().take_region(bytes).0.as_mut().fill(0x5a);
    let mut run = |res: &mut VecZnxDftOwned<BE, Standard>, len| {
        let (mut scratch, _) = store.arena().split_at(len);
        BE::gglwe_products_sum(
            module,
            &mut res.to_backend_mut(),
            1,
            &[&a; MAX_GADGET_TERMS],
            &[&key; MAX_GADGET_TERMS],
            1,
            false,
            &mut scratch,
        );
    };
    let message = panic_message(|| run(&mut res, bytes - 1), "accepted the smaller fallback budget");
    assert_eq!(message, "gglwe_products_sum: scratch below its query");
    assert!(cast_slice::<_, u8>(res.to_backend_ref().raw()) == before);
    run(&mut res, bytes);
    assert!(cast_slice::<_, u8>(res.to_backend_ref().raw()).iter().all(|&b| b == 0));
}

/// With one worker per thread and enough tasks, the 32-term pass uses exactly one 16-limb buffer per worker.
/// A zero operand distinguishes every written byte from the poisoned scratch.
pub fn test_fused_gglwe_products_sum_workers<BE>(module: &Module<BE>, threads: usize)
where
    BE: Backend<DftWord = CrtWord<Primes30, u32>, ZnxWord = i64> + GGLWEProductDigitsStridedImpl<Standard>,
    Module<BE>: ModuleN + VecZnxDftAlloc<BE> + GGLWEPreparedFactory<BE, Standard>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let (n, a_size, product_size) = (module.n(), 16, 18);
    let key = zero_key(module, Dnum(8), TorusPrecision(60));
    let key = key.to_backend_ref();
    let a = module.vec_znx_dft_alloc(n, 1, a_size);
    let mut res = module.vec_znx_dft_alloc(n, 2, product_size);
    cast_slice_mut::<_, u8>(res.to_backend_mut().raw_mut()).fill(0x55);
    let bytes = BE::gglwe_products_sum_tmp_bytes(module, product_size, product_size, a_size, &key);
    let mut store = ScratchOwned::<BE>::alloc(bytes);
    let (mut scratch, _) = store.arena().split_at(bytes);
    scratch.borrow().take_region(bytes).0.as_mut().fill(0x5a);
    BE::gglwe_products_sum(
        module,
        &mut res.to_backend_mut(),
        product_size,
        &[&a.to_backend_ref(); MAX_GADGET_TERMS],
        &[&key; MAX_GADGET_TERMS],
        1,
        false,
        &mut scratch,
    );
    assert!(cast_slice::<_, u8>(res.to_backend_ref().raw()).iter().all(|&b| b == 0));
    let (after, _) = scratch.take_region(bytes);
    let table = MAX_GADGET_TERMS * 2 * 2 * size_of::<u64>();
    let used = threads * a_size * 16 * size_of::<u64>();
    let (workers, unused) = after.as_ref()[table..].split_at(used);
    assert!(
        workers.iter().all(|&b| b == 0),
        "worker regions were skipped or spaced too far apart"
    );
    assert!(unused.iter().all(|&b| b == 0x5a), "wrote past the last worker");
}

/// The safe kernels of `K` refuse, before any write and with the messages of the checks of
/// [`fused`](crate::kernels::ntt4x30::fused), arguments past the memory they are given: a plan of a smaller degree,
/// a rank-one key shorter than its digits, a digit reaching past the key's columns and a dense result past the
/// product.
pub fn test_fused_kernels_reject_out_of_bounds_shapes<K: FusedKernels>() {
    let tables = SplitTables::new(8, 16);
    let plan = tables.plan(8);
    let transform = "split transform: the plan holds no tables of this degree";
    let mut tmp = vec![0u64; 64];
    let message = panic_message(|| K::forward::<false>(&plan, 16, &[0; 16], &mut tmp), "forward past its plan");
    assert_eq!(message, transform);
    let message = panic_message(|| K::inverse::<true>(&plan, &[0; 64], &mut tmp), "inverse past its plan");
    assert_eq!(message, transform);

    // Each case poisons the output and checks that the refusal left it unchanged.
    let refuses = |out: &mut [u32], run: &dyn Fn(&mut [u32]), want: &str| {
        out.iter_mut().enumerate().for_each(|(i, w)| *w = i as u32 ^ 0x5555);
        let before = out.to_vec();
        assert_eq!(panic_message(|| run(out), want), want);
        assert!(out == before, "{want}: output written before the refusal");
    };
    // Sixteen digits against a key of one limb.
    let (src, key) = (vec![0u32; 4 * 64 * 16], vec![0u32; 512]);
    refuses(
        &mut [0u32; 512],
        &|out| {
            K::gadget_rank_one::<SerialTaskExecutor>(64, 1, 16, 16, 1, 1, &src, &key, out, &Fold::NONE);
        },
        "gadget product: the operands do not hold the rank-one kernel's shape",
    );
    // One digit reaching two output limbs of a key of one limb.
    let (src, key) = (vec![0u32; 32], vec![0u64; 16]);
    refuses(
        &mut [0u32; 64],
        &|out| {
            let term = GadgetTerm {
                src: &src,
                a_cols: 1,
                a_size: 1,
                dsize: 1,
                digits: &[2, 1],
                key: &key,
                rows: 1,
                cols_in: 1,
                cols_out: 1,
                key_size: 1,
            };
            K::gadget_general::<SerialTaskExecutor>(8, out, 1, 2, &[term], &mut [0; 16], &Fold::NONE)
        },
        "gadget product: the operands do not hold the general kernel's shape",
    );
    // Two limbs from offset 1 of a product of two limbs.
    let (a, b) = (vec![0u32; 32], vec![0u32; 64]);
    refuses(
        &mut [0u32; 64],
        &|out| K::dense::<SerialTaskExecutor, false>(8, 1, 0, 2, 1, &a, &a, 1, &b, &b, 2, out),
        "convolution: the operands do not hold the dense kernel's shape",
    );
}
