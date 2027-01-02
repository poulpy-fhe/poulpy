//! Embedded operands: a degree-`n` operand, `n` a power-of-two divisor of
//! the module degree `N`, stands for its ring embedding `switch_ring_{n->N}`.
//! Every embedding slot must give the result the embedded dense operand
//! gives, bit for bit in the coefficient domain and after normalization in the
//! big domain.

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::test_suite::{PoisonedArena, poisoned_arena};
use crate::{
    api::{
        ModuleN, VecZnxAdd, VecZnxAddAssign, VecZnxBigAdd, VecZnxBigAddAssign, VecZnxBigAddSmall, VecZnxBigAddSmallAssign,
        VecZnxBigAlloc, VecZnxBigFromSmall, VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxBigSub, VecZnxBigSubAssign,
        VecZnxBigSubNegateAssign, VecZnxBigSubSmallA, VecZnxBigSubSmallAssign, VecZnxBigSubSmallB, VecZnxBigSubSmallNegateAssign,
        VecZnxFillUniformSourceAll, VecZnxLshAdd, VecZnxLshSub, VecZnxLshTmpBytes, VecZnxRshAdd, VecZnxRshSub, VecZnxRshTmpBytes,
        VecZnxSub, VecZnxSubAssign, VecZnxSubNegateAssign, VecZnxSwitchRing,
    },
    layouts::{
        DataView, Module, Ring, VecZnx, VecZnxBackendMut, VecZnxBackendRef, VecZnxBig, VecZnxBigBackendMut, VecZnxBigBackendRef,
        VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef, VecZnxOwned, ZnxViewMut,
    },
    source::Source,
    test_suite::{TestBackend, TestParams, download_vec_znx, upload_vec_znx, vec_znx_backend_mut, vec_znx_backend_ref},
};

/// The embedded degrees exercised under a module of degree `n`: `n/2` down to
/// `floor`, every degree for the coefficient domain, from `MIN_DEGREE` for big operands.
fn embedded_degrees(n: usize, floor: usize) -> Vec<usize> {
    (1..=n.ilog2()).map(|g| n >> g).filter(|&d| d >= floor).collect()
}

/// The (a_size, b_size, res_size) triples: overlap, longer operand, shorter destination.
const SIZES: [(usize, usize, usize); 3] = [(2, 3, 4), (3, 2, 2), (1, 4, 3)];

/// Asserts that `call` refuses a window of another width than the result in an embedding slot, through
/// [`check_embedded_operand`](crate::layouts::check_embedded_operand), or through
/// [`assert_dense`](crate::layouts::assert_dense) on a backend that embeds a dense copy of the operand.
#[track_caller]
fn assert_window_refused(what: &str, call: impl FnOnce()) {
    let Err(panic) = catch_unwind(AssertUnwindSafe(call)) else {
        panic!("{what} accepted a window of another width than the result");
    };
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    assert!(
        message == "operand degree does not embed into the result degree"
            || message.ends_with(": windowed views are not supported here"),
        "{what} refused a window of another width with {message:?}"
    );
}

/// `switch_ring_{a.n() -> n}(a)` on the backend; a copy when `a` is dense.
fn embed<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    n: usize,
    a: &VecZnx<BE::OwnedBuf, i64, Rg>,
) -> VecZnx<BE::OwnedBuf, i64, Rg>
where
    Module<BE>: ModuleN + VecZnxSwitchRing<BE, Rg>,
{
    let mut res = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(n, a.cols(), a.size()));
    for col in 0..a.cols() {
        module.vec_znx_switch_ring(
            1,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            col,
            &vec_znx_backend_ref::<BE, Rg>(a),
            col,
        );
    }
    res
}

/// Runs `op(res, a, b)` once with the embedded dense operands and once with the
/// operands as given, and asserts the two results equal.
fn check_binary<BE: TestBackend<Rg>, Rg: Ring, F>(
    module: &Module<BE>,
    n: usize,
    what: &str,
    res_size: usize,
    a: &VecZnx<BE::OwnedBuf, i64, Rg>,
    b: &VecZnx<BE::OwnedBuf, i64, Rg>,
    op: F,
) where
    Module<BE>: ModuleN + VecZnxSwitchRing<BE, Rg>,
    F: Fn(&mut VecZnxBackendMut<'_, BE, Rg>, usize, &VecZnxBackendRef<'_, BE, Rg>, usize, &VecZnxBackendRef<'_, BE, Rg>, usize),
{
    let cols = a.cols();
    let (a_dense, b_dense) = (embed(module, n, a), embed(module, n, b));
    let mut want = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(n, cols, res_size));
    let mut have = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(n, cols, res_size));
    for col in 0..cols {
        op(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut want),
            col,
            &vec_znx_backend_ref::<BE, Rg>(&a_dense),
            col,
            &vec_znx_backend_ref::<BE, Rg>(&b_dense),
            col,
        );
        op(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
            col,
            &vec_znx_backend_ref::<BE, Rg>(a),
            col,
            &vec_znx_backend_ref::<BE, Rg>(b),
            col,
        );
    }
    assert_eq!(
        download_vec_znx::<BE, Rg>(&want),
        download_vec_znx::<BE, Rg>(&have),
        "{what}: a.n()={} b.n()={} sizes=({}, {}, {res_size})",
        a.n(),
        b.n(),
        a.size(),
        b.size()
    );
}

/// In-place forms: `res` (degree `n`, random) receives `a` once embedded and
/// once as given; the two destinations must agree.
#[allow(clippy::too_many_arguments)]
fn check_assign<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    n: usize,
    what: &str,
    res_size: usize,
    a: &VecZnx<BE::OwnedBuf, i64, Rg>,
    base2k: usize,
    source: &mut Source,
    op: impl Fn(&mut VecZnxBackendMut<'_, BE, Rg>, usize, &VecZnxBackendRef<'_, BE, Rg>, usize),
) where
    Module<BE>: ModuleN + VecZnxSwitchRing<BE, Rg>,
{
    let cols = a.cols();
    let mut seed = module.vec_znx_alloc(n, cols, res_size);
    module.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut seed, source);
    let a_dense = embed(module, n, a);
    let mut want = embed(module, n, &seed);
    let mut have = embed(module, n, &seed);
    for col in 0..cols {
        op(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut want),
            col,
            &vec_znx_backend_ref::<BE, Rg>(&a_dense),
            col,
        );
        op(
            &mut vec_znx_backend_mut::<BE, Rg>(&mut have),
            col,
            &vec_znx_backend_ref::<BE, Rg>(a),
            col,
        );
    }
    assert_eq!(
        download_vec_znx::<BE, Rg>(&want),
        download_vec_znx::<BE, Rg>(&have),
        "{what}: a.n()={} a.size()={} res_size={res_size}",
        a.n(),
        a.size()
    );
}

/// `vec_znx_add`, `sub`, their in-place forms and the shift-add family with a
/// degree-`n` operand in each embedding slot equal the same operation on
/// the embedded operand, also into a result window whose width is a multiple of `n` but not a power of two. Each
/// slot refuses a window of another width than the result before any write.
pub fn test_vec_znx_embed_add_sub<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: ModuleN
        + VecZnxSwitchRing<BE, Rg>
        + VecZnxAdd<BE, Rg>
        + VecZnxAddAssign<BE, Rg>
        + VecZnxSub<BE, Rg>
        + VecZnxSubAssign<BE, Rg>
        + VecZnxSubNegateAssign<BE, Rg>
        + VecZnxRshAdd<BE, Rg>
        + VecZnxLshAdd<BE, Rg>
        + VecZnxRshSub<BE, Rg>
        + VecZnxLshSub<BE, Rg>
        + VecZnxRshTmpBytes
        + VecZnxLshTmpBytes,
{
    let n = params.n;
    let base2k = params.base2k;
    let cols = 2;
    let mut source = module.source([7u8; 32]);
    for embed_n in embedded_degrees(n, 1) {
        for (a_size, b_size, res_size) in SIZES {
            for (a_n, b_n) in [(embed_n, n), (n, embed_n), (embed_n, embed_n), (embed_n, embed_n / 2)] {
                if b_n == 0 {
                    continue;
                }
                let mut a = module.vec_znx_alloc(a_n, cols, a_size);
                module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
                let mut b = module.vec_znx_alloc(b_n, cols, b_size);
                module.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b, &mut source);
                check_binary(module, n, "vec_znx_add", res_size, &a, &b, |r, rc, x, xc, y, yc| {
                    module.vec_znx_add(1, r, rc, x, xc, y, yc)
                });
                check_binary(module, n, "vec_znx_sub", res_size, &a, &b, |r, rc, x, xc, y, yc| {
                    module.vec_znx_sub(1, r, rc, x, xc, y, yc)
                });
            }
            let mut a = module.vec_znx_alloc(embed_n, cols, a_size);
            module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
            check_assign(
                module,
                n,
                "vec_znx_add_assign",
                res_size,
                &a,
                base2k,
                &mut source,
                |r, rc, x, xc| module.vec_znx_add_assign(1, r, rc, x, xc),
            );
            check_assign(
                module,
                n,
                "vec_znx_sub_assign",
                res_size,
                &a,
                base2k,
                &mut source,
                |r, rc, x, xc| module.vec_znx_sub_assign(1, r, rc, x, xc),
            );
            check_assign(
                module,
                n,
                "vec_znx_sub_negate_assign",
                res_size,
                &a,
                base2k,
                &mut source,
                |r, rc, x, xc| module.vec_znx_sub_negate_assign(1, r, rc, x, xc),
            );

            // The shift family: the default body's temporary takes a's degree.
            let rsh_arena = || poisoned_arena::<BE>(module.vec_znx_rsh_tmp_bytes(res_size));
            let lsh_arena = || poisoned_arena::<BE>(module.vec_znx_lsh_tmp_bytes(res_size));
            for k in [0usize, 3, base2k, base2k + 5] {
                let mut a = module.vec_znx_alloc(embed_n, cols, a_size);
                module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
                check_assign(
                    module,
                    n,
                    "vec_znx_rsh_add",
                    res_size,
                    &a,
                    base2k,
                    &mut source,
                    |r, rc, x, xc| module.vec_znx_rsh_add(1, base2k, k, r, rc, x, xc, &mut rsh_arena().arena()),
                );
                check_assign(
                    module,
                    n,
                    "vec_znx_lsh_add",
                    res_size,
                    &a,
                    base2k,
                    &mut source,
                    |r, rc, x, xc| module.vec_znx_lsh_add(1, base2k, k, r, rc, x, xc, &mut lsh_arena().arena()),
                );
                check_assign(
                    module,
                    n,
                    "vec_znx_rsh_sub",
                    res_size,
                    &a,
                    base2k,
                    &mut source,
                    |r, rc, x, xc| module.vec_znx_rsh_sub(1, base2k, k, r, rc, x, xc, &mut rsh_arena().arena()),
                );
                check_assign(
                    module,
                    n,
                    "vec_znx_lsh_sub",
                    res_size,
                    &a,
                    base2k,
                    &mut source,
                    |r, rc, x, xc| module.vec_znx_lsh_sub(1, base2k, k, r, rc, x, xc, &mut lsh_arena().arena()),
                );
            }
        }
    }

    // A dense source can divide a result window with a non-power-of-two gap.
    // Use different impulses in the two embedding slots and check the guard coefficients too.
    if n >= 16 {
        let mut input = VecZnxOwned::<i64, Rg>::alloc(4, 2, 1);
        input.at_mut(0, 0)[1] = 1;
        input.at_mut(1, 0)[2] = 3;
        let operands = upload_vec_znx::<BE, Rg>(&input);
        let a = vec_znx_backend_ref::<BE, Rg>(&operands);
        for gap in [2, 3] {
            let mut want = VecZnxOwned::<i64, Rg>::alloc(16, 1, 1);
            want.at_mut(0, 0).fill(17);
            let mut have = upload_vec_znx::<BE, Rg>(&want);
            module.vec_znx_sub(
                1,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut have).window_coeffs(2, 4 * gap),
                0,
                &a,
                0,
                &a,
                1,
            );
            let expected = &mut want.at_mut(0, 0)[2..2 + 4 * gap];
            expected.fill(0);
            expected[gap] = 1;
            expected[2 * gap] = -3;
            assert_eq!(download_vec_znx::<BE, Rg>(&have), want, "window embedding gap {gap}");
        }
        let mut aligned = VecZnxOwned::<i64, Rg>::alloc(16, 1, 1);
        aligned.at_mut(0, 0)[1..13].fill(5);
        let window = upload_vec_znx::<BE, Rg>(&aligned);
        let dense = vec_znx_backend_ref::<BE, Rg>(&operands);
        let b = vec_znx_backend_ref::<BE, Rg>(&window).window_coeffs(1, 12);
        for (x, y, subtract, background, delta) in [
            (&dense, &b, false, 5, 1),
            (&b, &dense, false, 5, 1),
            (&dense, &b, true, -5, 1),
            (&b, &dense, true, 5, -1),
        ] {
            let mut want = VecZnxOwned::<i64, Rg>::alloc(16, 1, 1);
            want.at_mut(0, 0).fill(17);
            let mut have = upload_vec_znx::<BE, Rg>(&want);
            {
                let mut dst = vec_znx_backend_mut::<BE, Rg>(&mut have).window_coeffs(2, 12);
                if subtract {
                    module.vec_znx_sub(1, &mut dst, 0, x, 0, y, 0);
                } else {
                    module.vec_znx_add(1, &mut dst, 0, x, 0, y, 0);
                }
            }
            want.at_mut(0, 0)[2..14].fill(background);
            want.at_mut(0, 0)[5] += delta;
            assert_eq!(download_vec_znx::<BE, Rg>(&have), want);
        }
        assert_eq!(download_vec_znx::<BE, Rg>(&window), aligned);

        // The in-place forms take the same dense operand into a result window.
        type Assign<'m, BE, Rg> = &'m dyn Fn(&mut VecZnxBackendMut<'_, BE, Rg>, &VecZnxBackendRef<'_, BE, Rg>);
        let assigns: [(&str, Assign<'_, BE, Rg>, i64, i64); 3] = [
            ("vec_znx_add_assign", &|r, x| module.vec_znx_add_assign(1, r, 0, x, 0), 17, 1),
            ("vec_znx_sub_assign", &|r, x| module.vec_znx_sub_assign(1, r, 0, x, 0), 17, -1),
            (
                "vec_znx_sub_negate_assign",
                &|r, x| module.vec_znx_sub_negate_assign(1, r, 0, x, 0),
                -17,
                1,
            ),
        ];
        for gap in [2, 3] {
            for (what, op, background, delta) in assigns {
                let mut want = VecZnxOwned::<i64, Rg>::alloc(16, 1, 1);
                want.at_mut(0, 0).fill(17);
                let mut have = upload_vec_znx::<BE, Rg>(&want);
                op(&mut vec_znx_backend_mut::<BE, Rg>(&mut have).window_coeffs(2, 4 * gap), &a);
                want.at_mut(0, 0)[2..2 + 4 * gap].fill(background);
                want.at_mut(0, 0)[2 + gap] += delta;
                assert_eq!(
                    download_vec_znx::<BE, Rg>(&have),
                    want,
                    "{what} into a window, embedding gap {gap}"
                );
            }
        }
        assert_eq!(download_vec_znx::<BE, Rg>(&operands), input);
    }

    // A window of another width than the result is no polynomial of its own degree: every embedding slot
    // refuses it before any write.
    let mut column = module.vec_znx_alloc(n, cols, 1);
    module.vec_znx_fill_uniform_source_all(base2k, base2k, &mut column, &mut source);
    let dense = vec_znx_backend_ref::<BE, Rg>(&column);
    let narrow = vec_znx_backend_ref::<BE, Rg>(&column).window_coeffs(0, n / 2);
    let rsh_arena = || poisoned_arena::<BE>(module.vec_znx_rsh_tmp_bytes(1));
    let lsh_arena = || poisoned_arena::<BE>(module.vec_znx_lsh_tmp_bytes(1));
    type Slot<'m, BE, Rg> = &'m dyn Fn(&mut VecZnxBackendMut<'_, BE, Rg>);
    let slots: [(&str, Slot<'_, BE, Rg>); 11] = [
        ("vec_znx_add a", &|r| module.vec_znx_add(1, r, 0, &narrow, 0, &dense, 0)),
        ("vec_znx_add b", &|r| module.vec_znx_add(1, r, 0, &dense, 0, &narrow, 0)),
        ("vec_znx_sub a", &|r| module.vec_znx_sub(1, r, 0, &narrow, 0, &dense, 0)),
        ("vec_znx_sub b", &|r| module.vec_znx_sub(1, r, 0, &dense, 0, &narrow, 0)),
        ("vec_znx_add_assign", &|r| module.vec_znx_add_assign(1, r, 0, &narrow, 0)),
        ("vec_znx_sub_assign", &|r| module.vec_znx_sub_assign(1, r, 0, &narrow, 0)),
        ("vec_znx_sub_negate_assign", &|r| {
            module.vec_znx_sub_negate_assign(1, r, 0, &narrow, 0)
        }),
        ("vec_znx_rsh_add", &|r| {
            module.vec_znx_rsh_add(1, base2k, 1, r, 0, &narrow, 0, &mut rsh_arena().arena())
        }),
        ("vec_znx_lsh_add", &|r| {
            module.vec_znx_lsh_add(1, base2k, 1, r, 0, &narrow, 0, &mut lsh_arena().arena())
        }),
        ("vec_znx_rsh_sub", &|r| {
            module.vec_znx_rsh_sub(1, base2k, 1, r, 0, &narrow, 0, &mut rsh_arena().arena())
        }),
        ("vec_znx_lsh_sub", &|r| {
            module.vec_znx_lsh_sub(1, base2k, 1, r, 0, &narrow, 0, &mut lsh_arena().arena())
        }),
    ];
    for (what, op) in slots {
        let mut res = module.vec_znx_alloc(n, cols, 1);
        module.vec_znx_fill_uniform_source_all(base2k, base2k, &mut res, &mut source);
        let before = download_vec_znx::<BE, Rg>(&res);
        assert_window_refused(what, || op(&mut vec_znx_backend_mut::<BE, Rg>(&mut res)));
        assert_eq!(
            download_vec_znx::<BE, Rg>(&res),
            before,
            "{what} wrote before refusing a window"
        );
    }

    // A degree above the destination's is not an embedding and is rejected.
    let mut too_big = module.vec_znx_alloc(n << 1, cols, 1);
    module.vec_znx_fill_uniform_source_all(base2k, base2k, &mut too_big, &mut source);
    let mut res = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(n, cols, 1));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module.vec_znx_add_assign(
            1,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
            0,
            &vec_znx_backend_ref::<BE, Rg>(&too_big),
            0,
        );
    }))
    .is_err();
    assert!(panicked, "vec_znx_add_assign accepted an operand of degree 2N");
}

/// A degree-`a.n()` `VecZnxBig` holding `a`, through `vec_znx_big_from_small`
/// at that degree.
fn big_at_own_degree<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    a: &VecZnx<BE::OwnedBuf, i64, Rg>,
) -> VecZnxBigOwned<BE, Rg>
where
    Module<BE>: VecZnxBigFromSmall<BE, Rg>,
{
    let mut big: VecZnxBigOwned<BE, Rg> = VecZnxBig::alloc(a.n(), a.cols(), a.size());
    for col in 0..a.cols() {
        module.vec_znx_big_from_small(1, &mut big.to_backend_mut(), col, &vec_znx_backend_ref::<BE, Rg>(a), col);
    }
    big
}

/// The embedded operand as a degree-`n` `VecZnxBig`.
fn big_embedded<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    n: usize,
    a: &VecZnx<BE::OwnedBuf, i64, Rg>,
) -> VecZnxBigOwned<BE, Rg>
where
    Module<BE>: ModuleN + VecZnxSwitchRing<BE, Rg> + VecZnxBigAlloc<BE> + VecZnxBigFromSmall<BE, Rg>,
{
    let dense = embed(module, n, a);
    let mut big: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(n, a.cols(), a.size());
    for col in 0..a.cols() {
        module.vec_znx_big_from_small(1, &mut big.to_backend_mut(), col, &vec_znx_backend_ref::<BE, Rg>(&dense), col);
    }
    big
}

fn normalized<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    big: &VecZnxBigOwned<BE, Rg>,
    scratch: &mut PoisonedArena<BE>,
) -> VecZnxOwned<i64, Rg>
where
    Module<BE>: ModuleN + VecZnxBigNormalize<BE, Rg>,
{
    let size = big.size();
    let mut out = upload_vec_znx::<BE, Rg>(&VecZnx::alloc(big.n(), big.cols(), size));
    for col in 0..big.cols() {
        module.vec_znx_big_normalize(
            1,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut out),
            base2k,
            size * base2k,
            0,
            col,
            &big.to_backend_ref(),
            base2k,
            col,
            &mut [],
            &mut scratch.arena(),
        );
    }
    download_vec_znx::<BE, Rg>(&out)
}

type BigBin<'m, BE, Rg> = &'m dyn Fn(
    &mut VecZnxBigBackendMut<'_, BE, Rg>,
    usize,
    &VecZnxBigBackendRef<'_, BE, Rg>,
    usize,
    &VecZnxBigBackendRef<'_, BE, Rg>,
    usize,
);
type BigAssign<'m, BE, Rg> = &'m dyn Fn(&mut VecZnxBigBackendMut<'_, BE, Rg>, usize, &VecZnxBigBackendRef<'_, BE, Rg>, usize);
type SmallAssign<'m, BE, Rg> = &'m dyn Fn(&mut VecZnxBigBackendMut<'_, BE, Rg>, usize, &VecZnxBackendRef<'_, BE, Rg>, usize);
type SmallBin<'m, BE, Rg> =
    &'m dyn Fn(&mut VecZnxBigBackendMut<'_, BE, Rg>, &VecZnxBigBackendRef<'_, BE, Rg>, &VecZnxBackendRef<'_, BE, Rg>, usize);

/// The `VecZnxBig` add and sub families with a degree-`n` operand in each
/// embedding slot, Big or small, equal the same operation on the embedded
/// operand after normalization, also into a result window whose width is a multiple of `n` but not a power of two.
/// Each slot refuses a window of another width than the result before any write.
pub fn test_vec_znx_big_embed_add_sub<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: ModuleN
        + VecZnxSwitchRing<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigAdd<BE, Rg>
        + VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigAddSmall<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigSub<BE, Rg>
        + VecZnxBigSubAssign<BE, Rg>
        + VecZnxBigSubNegateAssign<BE, Rg>
        + VecZnxBigSubSmallA<BE, Rg>
        + VecZnxBigSubSmallAssign<BE, Rg>
        + VecZnxBigSubSmallB<BE, Rg>
        + VecZnxBigSubSmallNegateAssign<BE, Rg>,
{
    let n = params.n;
    let base2k = params.base2k;
    let cols = 2;
    let mut source = module.source([9u8; 32]);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.vec_znx_big_normalize_tmp_bytes());

    let big_bin: [(&str, BigBin<'_, BE, Rg>); 2] = [
        ("vec_znx_big_add", &|r, rc, x, xc, y, yc| {
            module.vec_znx_big_add(1, r, rc, x, xc, y, yc)
        }),
        ("vec_znx_big_sub", &|r, rc, x, xc, y, yc| {
            module.vec_znx_big_sub(1, r, rc, x, xc, y, yc)
        }),
    ];
    // A dense impulse beside a window of the result width, with a gap of three.
    let d = BE::MIN_DEGREE.max(4);
    if n >= 4 * d {
        let mut impulse = VecZnxOwned::<i64, Rg>::alloc(d, 1, 1);
        impulse.at_mut(0, 0)[1] = 1;
        let mut aligned = VecZnxOwned::<i64, Rg>::alloc(4 * d, 1, 1);
        aligned.at_mut(0, 0)[1..1 + 3 * d].fill(5);
        let a = big_at_own_degree(module, &upload_vec_znx::<BE, Rg>(&impulse));
        let b = big_at_own_degree(module, &upload_vec_znx::<BE, Rg>(&aligned));
        let dense = a.to_backend_ref();
        let window = b.to_backend_ref().window_coeffs(1, 3 * d);
        for ((what, op), sign) in big_bin.iter().zip([1, -1]) {
            for (x, y, background, delta) in [(&dense, &window, 5 * sign, 1), (&window, &dense, 5, sign)] {
                let mut want = VecZnxOwned::<i64, Rg>::alloc(4 * d, 1, 1);
                want.at_mut(0, 0).fill(17);
                let mut have = big_at_own_degree(module, &upload_vec_znx::<BE, Rg>(&want));
                op(&mut have.to_backend_mut().window_coeffs(2, 3 * d), 0, x, 0, y, 0);
                want.at_mut(0, 0)[2..2 + 3 * d].fill(background);
                want.at_mut(0, 0)[5] += delta;
                assert_eq!(normalized(module, 8, &have, &mut scratch), want, "{what} into a window");
            }
        }
        assert_eq!(normalized(module, 8, &a, &mut scratch), impulse);
        assert_eq!(normalized(module, 8, &b, &mut scratch), aligned);

        // The in-place forms take the same dense operand, Big or small, into a result window.
        let small = upload_vec_znx::<BE, Rg>(&impulse);
        let small = vec_znx_backend_ref::<BE, Rg>(&small);
        type Assign<'m, BE, Rg> = &'m dyn Fn(&mut VecZnxBigBackendMut<'_, BE, Rg>);
        let assigns: [(&str, Assign<'_, BE, Rg>, i64, i64); 7] = [
            (
                "vec_znx_big_add_assign",
                &|r| module.vec_znx_big_add_assign(1, r, 0, &dense, 0),
                17,
                1,
            ),
            (
                "vec_znx_big_sub_assign",
                &|r| module.vec_znx_big_sub_assign(1, r, 0, &dense, 0),
                17,
                -1,
            ),
            (
                "vec_znx_big_sub_negate_assign",
                &|r| module.vec_znx_big_sub_negate_assign(1, r, 0, &dense, 0),
                -17,
                1,
            ),
            (
                "vec_znx_big_add_small_assign",
                &|r| module.vec_znx_big_add_small_assign(1, r, 0, &small, 0),
                17,
                1,
            ),
            (
                "vec_znx_big_sub_small_assign",
                &|r| module.vec_znx_big_sub_small_assign(1, r, 0, &small, 0),
                17,
                -1,
            ),
            (
                "vec_znx_big_sub_small_negate_assign",
                &|r| module.vec_znx_big_sub_small_negate_assign(1, r, 0, &small, 0),
                -17,
                1,
            ),
            (
                "vec_znx_big_from_small",
                &|r| module.vec_znx_big_from_small(1, r, 0, &small, 0),
                0,
                1,
            ),
        ];
        for (what, op, background, delta) in assigns {
            let mut want = VecZnxOwned::<i64, Rg>::alloc(4 * d, 1, 1);
            want.at_mut(0, 0).fill(17);
            let mut have = big_at_own_degree(module, &upload_vec_znx::<BE, Rg>(&want));
            op(&mut have.to_backend_mut().window_coeffs(2, 3 * d));
            want.at_mut(0, 0)[2..2 + 3 * d].fill(background);
            want.at_mut(0, 0)[5] += delta;
            assert_eq!(normalized(module, 8, &have, &mut scratch), want, "{what} into a window");
        }
    }

    // A window of another width than the result is no polynomial of its own degree: every embedding slot,
    // Big or small, refuses it before any write.
    if n / 2 >= BE::MIN_DEGREE {
        let mut column = module.vec_znx_alloc(n, cols, 1);
        module.vec_znx_fill_uniform_source_all(base2k, base2k, &mut column, &mut source);
        let column_big = big_at_own_degree(module, &column);
        let (dense, dense_big) = (vec_znx_backend_ref::<BE, Rg>(&column), column_big.to_backend_ref());
        let narrow = vec_znx_backend_ref::<BE, Rg>(&column).window_coeffs(0, n / 2);
        let narrow_big = column_big.to_backend_ref().window_coeffs(0, n / 2);
        type Slot<'m, BE, Rg> = &'m dyn Fn(&mut VecZnxBigBackendMut<'_, BE, Rg>);
        let slots: [(&str, Slot<'_, BE, Rg>); 17] = [
            ("vec_znx_big_add a", &|r| {
                module.vec_znx_big_add(1, r, 0, &narrow_big, 0, &dense_big, 0)
            }),
            ("vec_znx_big_add b", &|r| {
                module.vec_znx_big_add(1, r, 0, &dense_big, 0, &narrow_big, 0)
            }),
            ("vec_znx_big_sub a", &|r| {
                module.vec_znx_big_sub(1, r, 0, &narrow_big, 0, &dense_big, 0)
            }),
            ("vec_znx_big_sub b", &|r| {
                module.vec_znx_big_sub(1, r, 0, &dense_big, 0, &narrow_big, 0)
            }),
            ("vec_znx_big_add_assign", &|r| {
                module.vec_znx_big_add_assign(1, r, 0, &narrow_big, 0)
            }),
            ("vec_znx_big_sub_assign", &|r| {
                module.vec_znx_big_sub_assign(1, r, 0, &narrow_big, 0)
            }),
            ("vec_znx_big_sub_negate_assign", &|r| {
                module.vec_znx_big_sub_negate_assign(1, r, 0, &narrow_big, 0)
            }),
            ("vec_znx_big_add_small a", &|r| {
                module.vec_znx_big_add_small(1, r, 0, &narrow_big, 0, &dense, 0)
            }),
            ("vec_znx_big_add_small b", &|r| {
                module.vec_znx_big_add_small(1, r, 0, &dense_big, 0, &narrow, 0)
            }),
            ("vec_znx_big_sub_small_a a", &|r| {
                module.vec_znx_big_sub_small_a(1, r, 0, &narrow, 0, &dense_big, 0)
            }),
            ("vec_znx_big_sub_small_a b", &|r| {
                module.vec_znx_big_sub_small_a(1, r, 0, &dense, 0, &narrow_big, 0)
            }),
            ("vec_znx_big_sub_small_b a", &|r| {
                module.vec_znx_big_sub_small_b(1, r, 0, &narrow_big, 0, &dense, 0)
            }),
            ("vec_znx_big_sub_small_b b", &|r| {
                module.vec_znx_big_sub_small_b(1, r, 0, &dense_big, 0, &narrow, 0)
            }),
            ("vec_znx_big_add_small_assign", &|r| {
                module.vec_znx_big_add_small_assign(1, r, 0, &narrow, 0)
            }),
            ("vec_znx_big_sub_small_assign", &|r| {
                module.vec_znx_big_sub_small_assign(1, r, 0, &narrow, 0)
            }),
            ("vec_znx_big_sub_small_negate_assign", &|r| {
                module.vec_znx_big_sub_small_negate_assign(1, r, 0, &narrow, 0)
            }),
            ("vec_znx_big_from_small", &|r| {
                module.vec_znx_big_from_small(1, r, 0, &narrow, 0)
            }),
        ];
        for (what, op) in slots {
            let mut digits = module.vec_znx_alloc(n, cols, 1);
            module.vec_znx_fill_uniform_source_all(base2k, base2k, &mut digits, &mut source);
            let mut res = big_at_own_degree(module, &digits);
            let before = BE::to_host_bytes(DataView::data(&res));
            assert_window_refused(what, || op(&mut res.to_backend_mut()));
            assert!(
                BE::to_host_bytes(DataView::data(&res)) == before,
                "{what} wrote before refusing a window"
            );
        }
    }
    let big_assign: [(&str, BigAssign<'_, BE, Rg>); 3] = [
        ("vec_znx_big_add_assign", &|r, rc, x, xc| {
            module.vec_znx_big_add_assign(1, r, rc, x, xc)
        }),
        ("vec_znx_big_sub_assign", &|r, rc, x, xc| {
            module.vec_znx_big_sub_assign(1, r, rc, x, xc)
        }),
        ("vec_znx_big_sub_negate_assign", &|r, rc, x, xc| {
            module.vec_znx_big_sub_negate_assign(1, r, rc, x, xc)
        }),
    ];
    let small_assign: [(&str, SmallAssign<'_, BE, Rg>); 3] = [
        ("vec_znx_big_add_small_assign", &|r, rc, x, xc| {
            module.vec_znx_big_add_small_assign(1, r, rc, x, xc)
        }),
        ("vec_znx_big_sub_small_assign", &|r, rc, x, xc| {
            module.vec_znx_big_sub_small_assign(1, r, rc, x, xc)
        }),
        ("vec_znx_big_sub_small_negate_assign", &|r, rc, x, xc| {
            module.vec_znx_big_sub_small_negate_assign(1, r, rc, x, xc)
        }),
    ];
    let small_bin: [(&str, SmallBin<'_, BE, Rg>); 3] = [
        ("vec_znx_big_add_small", &|r, big, small, col| {
            module.vec_znx_big_add_small(1, r, col, big, col, small, col)
        }),
        ("vec_znx_big_sub_small_a", &|r, big, small, col| {
            module.vec_znx_big_sub_small_a(1, r, col, small, col, big, col)
        }),
        ("vec_znx_big_sub_small_b", &|r, big, small, col| {
            module.vec_znx_big_sub_small_b(1, r, col, big, col, small, col)
        }),
    ];

    for embed_n in embedded_degrees(n, BE::MIN_DEGREE) {
        for (a_size, b_size, res_size) in SIZES {
            for (a_n, b_n) in [(embed_n, n), (n, embed_n)] {
                let mut a = module.vec_znx_alloc(a_n, cols, a_size);
                module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
                let mut b = module.vec_znx_alloc(b_n, cols, b_size);
                module.vec_znx_fill_uniform_source_all(base2k, b_size * base2k, &mut b, &mut source);
                let (a_dense, b_dense) = (big_embedded(module, n, &a), big_embedded(module, n, &b));
                let (a_own, b_own) = (big_at_own_degree(module, &a), big_at_own_degree(module, &b));
                let b_small_dense = embed(module, n, &b);

                for (what, op) in big_bin.iter() {
                    let mut want: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(params.n, cols, res_size);
                    let mut have: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(params.n, cols, res_size);
                    for col in 0..cols {
                        op(
                            &mut want.to_backend_mut(),
                            col,
                            &a_dense.to_backend_ref(),
                            col,
                            &b_dense.to_backend_ref(),
                            col,
                        );
                        op(
                            &mut have.to_backend_mut(),
                            col,
                            &a_own.to_backend_ref(),
                            col,
                            &b_own.to_backend_ref(),
                            col,
                        );
                    }
                    assert_eq!(
                        normalized(module, base2k, &want, &mut scratch),
                        normalized(module, base2k, &have, &mut scratch),
                        "{what}: a.n()={a_n} b.n()={b_n} sizes=({a_size}, {b_size}, {res_size})"
                    );
                }

                // Big with a small operand: the Big `a` and the small `b`.
                for (what, op) in small_bin.iter() {
                    let mut want: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(params.n, cols, res_size);
                    let mut have: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(params.n, cols, res_size);
                    for col in 0..cols {
                        op(
                            &mut want.to_backend_mut(),
                            &a_dense.to_backend_ref(),
                            &vec_znx_backend_ref::<BE, Rg>(&b_small_dense),
                            col,
                        );
                        op(
                            &mut have.to_backend_mut(),
                            &a_own.to_backend_ref(),
                            &vec_znx_backend_ref::<BE, Rg>(&b),
                            col,
                        );
                    }
                    assert_eq!(
                        normalized(module, base2k, &want, &mut scratch),
                        normalized(module, base2k, &have, &mut scratch),
                        "{what}: a.n()={a_n} b.n()={b_n} sizes=({a_size}, {b_size}, {res_size})"
                    );
                }
            }

            // In-place forms: the destination is a random degree-N Big, the operand is embedded.
            let mut a = module.vec_znx_alloc(embed_n, cols, a_size);
            module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
            let mut seed = module.vec_znx_alloc(n, cols, res_size);
            module.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut seed, &mut source);
            let a_dense = big_embedded(module, n, &a);
            let a_own = big_at_own_degree(module, &a);
            for (what, op) in big_assign.iter() {
                let mut want = big_embedded(module, n, &seed);
                let mut have = big_embedded(module, n, &seed);
                for col in 0..cols {
                    op(&mut want.to_backend_mut(), col, &a_dense.to_backend_ref(), col);
                    op(&mut have.to_backend_mut(), col, &a_own.to_backend_ref(), col);
                }
                assert_eq!(
                    normalized(module, base2k, &want, &mut scratch),
                    normalized(module, base2k, &have, &mut scratch),
                    "{what}: a.n()={embed_n} sizes=({a_size}, {res_size})"
                );
            }
            let a_small_dense = embed(module, n, &a);

            // The basis promotion is an embedding slot too: the degree-n
            // operand and its embedding promote to the same Big.
            let mut want: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(params.n, cols, res_size);
            let mut have: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(params.n, cols, res_size);
            for col in 0..cols {
                module.vec_znx_big_from_small(
                    1,
                    &mut want.to_backend_mut(),
                    col,
                    &vec_znx_backend_ref::<BE, Rg>(&a_small_dense),
                    col,
                );
                module.vec_znx_big_from_small(1, &mut have.to_backend_mut(), col, &vec_znx_backend_ref::<BE, Rg>(&a), col);
            }
            assert_eq!(
                normalized(module, base2k, &want, &mut scratch),
                normalized(module, base2k, &have, &mut scratch),
                "vec_znx_big_from_small: a.n()={embed_n} sizes=({a_size}, {res_size})"
            );
            for (what, op) in small_assign.iter() {
                let mut want = big_embedded(module, n, &seed);
                let mut have = big_embedded(module, n, &seed);
                for col in 0..cols {
                    op(
                        &mut want.to_backend_mut(),
                        col,
                        &vec_znx_backend_ref::<BE, Rg>(&a_small_dense),
                        col,
                    );
                    op(&mut have.to_backend_mut(), col, &vec_znx_backend_ref::<BE, Rg>(&a), col);
                }
                assert_eq!(
                    normalized(module, base2k, &want, &mut scratch),
                    normalized(module, base2k, &have, &mut scratch),
                    "{what}: a.n()={embed_n} sizes=({a_size}, {res_size})"
                );
            }
        }
    }

    // A small operand below the floor, down to degree 1, beside a Big at the floor: the small embedding slot.
    let floor = BE::MIN_DEGREE.min(n);
    for small_n in embedded_degrees(n, 1).into_iter().filter(|&d| d < BE::MIN_DEGREE) {
        for (big_size, small_size, res_size) in SIZES {
            let mut big = module.vec_znx_alloc(floor, cols, big_size);
            module.vec_znx_fill_uniform_source_all(base2k, big_size * base2k, &mut big, &mut source);
            let mut small = module.vec_znx_alloc(small_n, cols, small_size);
            module.vec_znx_fill_uniform_source_all(base2k, small_size * base2k, &mut small, &mut source);
            let (big_dense, big_own) = (big_embedded(module, n, &big), big_at_own_degree(module, &big));
            let small_dense = embed(module, n, &small);
            let label = |what: &str| format!("{what}: small.n()={small_n} sizes=({big_size}, {small_size}, {res_size})");
            for (what, op) in small_bin.iter() {
                let mut dirty = || {
                    let mut digits = module.vec_znx_alloc(n, cols, res_size);
                    module.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut digits, &mut source);
                    big_embedded(module, n, &digits)
                };
                let (mut want, mut have) = (dirty(), dirty());
                for col in 0..cols {
                    op(
                        &mut want.to_backend_mut(),
                        &big_dense.to_backend_ref(),
                        &vec_znx_backend_ref::<BE, Rg>(&small_dense),
                        col,
                    );
                    op(
                        &mut have.to_backend_mut(),
                        &big_own.to_backend_ref(),
                        &vec_znx_backend_ref::<BE, Rg>(&small),
                        col,
                    );
                }
                assert_eq!(
                    normalized(module, base2k, &want, &mut scratch),
                    normalized(module, base2k, &have, &mut scratch),
                    "{}",
                    label(what)
                );
            }
            for (what, op) in small_assign.iter() {
                let mut want = big_embedded(module, n, &big);
                let mut have = big_embedded(module, n, &big);
                for col in 0..cols {
                    op(
                        &mut want.to_backend_mut(),
                        col,
                        &vec_znx_backend_ref::<BE, Rg>(&small_dense),
                        col,
                    );
                    op(&mut have.to_backend_mut(), col, &vec_znx_backend_ref::<BE, Rg>(&small), col);
                }
                assert_eq!(
                    normalized(module, base2k, &want, &mut scratch),
                    normalized(module, base2k, &have, &mut scratch),
                    "{}",
                    label(what)
                );
            }
        }
    }
}
