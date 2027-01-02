//! Every operation on several columns against the same operation on one column at a time.
//!
//! Each test runs an operation on a range of columns, then on every column of that range alone, on equal destinations, and
//! compares whole destinations, the columns outside the range included. The arenas hold what the query of the operation
//! reports and no more. The witnesses of a rounding are compared with its destination. A range past the last column of an
//! operand must be refused before the destination is written. DFT-domain results are compared after their inverse transform.

use crate::{
    api::{
        CnvOps, CnvPVecAlloc, ScalarZnxAutomorphism, ScalarZnxCIEmbed, ScalarZnxFillDistribution, SvpApplyDft,
        SvpApplyDftTmpBytes, SvpApplyDftToDft, SvpApplyDftToDftAssign, SvpPPolAlloc, SvpPPolCopy, SvpPPolPrepare, VecZnxAdd,
        VecZnxAddAssign, VecZnxAddNoise, VecZnxAddScalarAssign, VecZnxAutomorphism, VecZnxAutomorphismAssign,
        VecZnxAutomorphismAssignTmpBytes, VecZnxBigAdd, VecZnxBigAddAssign, VecZnxBigAddNoise, VecZnxBigAddSmall,
        VecZnxBigAddSmallAssign, VecZnxBigAlloc, VecZnxBigAutomorphism, VecZnxBigAutomorphismAssign,
        VecZnxBigAutomorphismAssignTmpBytes, VecZnxBigFromSmall, VecZnxBigInnerSum, VecZnxBigNegate, VecZnxBigNegateAssign,
        VecZnxBigNormalize, VecZnxBigNormalizeCarryTmpBytes, VecZnxBigNormalizeTmpBytes, VecZnxBigScalarProduct, VecZnxBigSub,
        VecZnxBigSubAssign, VecZnxBigSubNegateAssign, VecZnxBigSubSmallA, VecZnxBigSubSmallAssign, VecZnxBigSubSmallB,
        VecZnxBigSubSmallNegateAssign, VecZnxCIEmbed, VecZnxCITrace, VecZnxCopy, VecZnxDftAdd, VecZnxDftAddAssign,
        VecZnxDftAlloc, VecZnxDftApply, VecZnxDftAutomorphism, VecZnxDftAutomorphismAddWithPlanTmpBytes,
        VecZnxDftAutomorphismPlan, VecZnxDftCopy, VecZnxDftSub, VecZnxDftSubAssign, VecZnxDftSubNegateAssign, VecZnxDftZero,
        VecZnxFillUniformSource, VecZnxFillUniformSourceAll, VecZnxGadgetDecompose, VecZnxGadgetDecomposeTmpBytes,
        VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VecZnxIdftNormalize, VecZnxIdftNormalizeCarryTmpBytes,
        VecZnxIdftNormalizeTmpBytes, VecZnxLsh, VecZnxLshAdd, VecZnxLshAssign, VecZnxLshSub, VecZnxLshTmpBytes,
        VecZnxMulXpMinusOne, VecZnxMulXpMinusOneAssign, VecZnxMulXpMinusOneAssignTmpBytes, VecZnxNegate, VecZnxNegateAssign,
        VecZnxNormalize, VecZnxNormalizeAssign, VecZnxNormalizeTmpBytes, VecZnxRotate, VecZnxRotateAssign,
        VecZnxRotateAssignTmpBytes, VecZnxRsh, VecZnxRshAdd, VecZnxRshAssign, VecZnxRshSub, VecZnxRshTmpBytes, VecZnxSub,
        VecZnxSubAssign, VecZnxSubNegateAssign, VecZnxSwitchRing, VecZnxZero,
    },
    layouts::{
        Backend, CnvDftAccTerm, CnvPVecLToBackendMut, CnvPVecLToBackendRef, CnvPVecRToBackendMut, CnvPVecRToBackendRef,
        ConjugateInvariant, DataView, Module, PrepareHint, Ring, RoundingCarry, RoundingWitness, ScalarZnx,
        ScalarZnxAsVecZnxBackendMut, ScratchArena, ScratchOwned, Standard, SvpPPolOwned, SvpPPolToBackendMut,
        SvpPPolToBackendRef, VecZnx, VecZnxBackendMut, VecZnxBig, VecZnxBigOwned, VecZnxBigToBackendMut, VecZnxBigToBackendRef,
        VecZnxDftOwned, VecZnxDftToBackendMut, VecZnxDftToBackendRef, VecZnxShape, rounding_remainder_size, vec_znx_backend_mut,
        vec_znx_backend_ref,
    },
    oep::{HalCnvImpl, HalScalarZnxCIImpl, HalScalarZnxImpl, HalSvpImpl, HalVecZnxBigImpl, HalVecZnxCIImpl, HalVecZnxDftImpl},
    sampling::{Distribution, Noise},
    source::Source,
    test_suite::{
        PoisonedArena, TestBackend, TestParams, assert_refused, poisoned_arena, scalar_znx_backend_mut, scalar_znx_backend_ref,
    },
};

/// Columns of every operand.
const COLS: usize = 4;

/// Column ranges `(cols, res_col, a_col)`, empty ones included.
const RANGES: [(usize, usize, usize); 6] = [(4, 0, 0), (3, 1, 0), (2, 0, 2), (1, 3, 1), (0, 0, 0), (0, COLS, COLS)];

/// Columns of the destination of an operation over pairs of columns: the pairs `i <= j` of [`COLS`] columns, and one more.
const PAIR_COLS: usize = COLS * (COLS + 1) / 2 + 1;

/// Limbs `(res_size, a_size)`: equal, `res` shorter, `res` longer.
const SIZES: [(usize, usize); 3] = [(3, 3), (2, 4), (4, 2)];

/// The columns an operation goes through.
struct Form {
    /// Columns between two destinations: 0 for a sum.
    res_step: usize,
    /// Whether it reads the columns of a second operand.
    reads_a: bool,
}

const EACH: Form = Form {
    res_step: 1,
    reads_a: true,
};
const ASSIGN: Form = Form {
    res_step: 1,
    reads_a: false,
};
const SUM: Form = Form {
    res_step: 0,
    reads_a: true,
};

/// Compares `op(res, cols, res_col, a_col)` with `op` on each of its columns alone, on destinations `fresh` makes equal and
/// `host` reads back.
#[track_caller]
fn compare<T>(
    name: &str,
    form: Form,
    fresh: impl Fn() -> T,
    host: impl Fn(&T) -> Vec<u8>,
    op: impl Fn(&mut T, usize, usize, usize),
) {
    compare_calls(name, form, fresh, host, &op, |res, res_col, a_col| op(res, 1, res_col, a_col))
}

/// [`compare`] of `columns(res, cols, res_col, a_col)` with other calls, `single(res, res_col, a_col)` for each column.
#[track_caller]
fn compare_calls<T>(
    name: &str,
    form: Form,
    fresh: impl Fn() -> T,
    host: impl Fn(&T) -> Vec<u8>,
    columns: impl Fn(&mut T, usize, usize, usize),
    single: impl Fn(&mut T, usize, usize),
) {
    for (cols, res_col, a_col) in RANGES {
        let (mut have, mut want) = (fresh(), fresh());
        columns(&mut have, cols, res_col, a_col);
        for col in 0..cols {
            single(&mut want, res_col + col * form.res_step, a_col + col);
        }
        assert!(
            host(&want) == host(&have),
            "{name}: {cols} columns from ({res_col}, {a_col}) differ from one call per column"
        );
    }
    let mut past = vec![if form.res_step == 0 { (1, COLS, 0) } else { (2, COLS - 1, 0) }];
    if form.reads_a {
        past.push((2, 0, COLS - 1));
    }
    for (cols, res_col, a_col) in past {
        let mut res = fresh();
        assert_refused("column out of range", || columns(&mut res, cols, res_col, a_col));
        assert!(
            host(&fresh()) == host(&res),
            "{name}: wrote before refusing {cols} columns from ({res_col}, {a_col})"
        );
    }
}

type Small<BE, Rg> = VecZnx<<BE as Backend>::OwnedBuf, i64, Rg>;

/// [`COLS`] columns of uniform digits, the same at every call with equal arguments.
fn small<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, n: usize, size: usize, base2k: usize, seed: u8) -> Small<BE, Rg> {
    let mut source: Source = module.source([seed; 32]);
    let mut res = module.vec_znx_alloc(n, COLS, size);
    module.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut res, &mut source);
    res
}

/// The columns of [`small`] as big coefficients.
fn big<BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl, Rg: Ring>(
    module: &Module<BE>,
    n: usize,
    size: usize,
    base2k: usize,
    seed: u8,
) -> VecZnxBigOwned<BE, Rg>
where
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxBigFromSmall<BE, Rg>,
{
    big_columns::<BE, Rg>(module, n, COLS, size, base2k, seed)
}

/// `cols` columns of big coefficients, those of [`small`] repeated.
fn big_columns<BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl, Rg: Ring>(
    module: &Module<BE>,
    n: usize,
    cols: usize,
    size: usize,
    base2k: usize,
    seed: u8,
) -> VecZnxBigOwned<BE, Rg>
where
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxBigFromSmall<BE, Rg>,
{
    let a = small::<BE, Rg>(module, n, size, base2k, seed);
    let a = vec_znx_backend_ref::<BE, Rg>(&a);
    let mut res = module.vec_znx_big_alloc(n, cols, size);
    for col in 0..cols {
        module.vec_znx_big_from_small(1, &mut res.to_backend_mut(), col, &a, col % COLS);
    }
    res
}

/// The transforms of the columns of [`small`].
fn dft<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    n: usize,
    size: usize,
    base2k: usize,
    seed: u8,
) -> VecZnxDftOwned<BE, Rg>
where
    Module<BE>: VecZnxDftAlloc<BE> + VecZnxDftApply<BE, Rg>,
{
    dft_columns::<BE, Rg>(module, n, COLS, size, base2k, seed)
}

/// `cols` transforms, those of the columns of [`small`] repeated.
fn dft_columns<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    n: usize,
    cols: usize,
    size: usize,
    base2k: usize,
    seed: u8,
) -> VecZnxDftOwned<BE, Rg>
where
    Module<BE>: VecZnxDftAlloc<BE> + VecZnxDftApply<BE, Rg>,
{
    let a = small::<BE, Rg>(module, n, size, base2k, seed);
    let a = vec_znx_backend_ref::<BE, Rg>(&a);
    let mut res = module.vec_znx_dft_alloc(n, cols, size);
    for col in 0..cols {
        module.vec_znx_dft_apply(1, 1, 0, &mut res.to_backend_mut(), col, &a, col % COLS);
    }
    res
}

/// Compares `columns(res, cols, res_col, a_col)`, an operation over the pairs of `cols` columns from `a_col`, with the calls
/// `single(res, res_col, i, j)` it stands for: `i < j` in row order, and `i = j` when `diagonal`.
#[track_caller]
fn compare_pairs<T>(
    name: &str,
    diagonal: bool,
    fresh: impl Fn() -> T,
    host: impl Fn(&T) -> Vec<u8>,
    columns: impl Fn(&mut T, usize, usize, usize),
    single: impl Fn(&mut T, usize, usize, usize),
) {
    let pairs = |cols: usize, a_col: usize| {
        (a_col..a_col + cols).flat_map(move |i| (i + !diagonal as usize..a_col + cols).map(move |j| (i, j)))
    };
    for (cols, res_col, a_col) in [(4, 0, 0), (4, 1, 0), (3, 2, 1), (2, 5, 2), (1, 3, 1), (0, PAIR_COLS, COLS)] {
        let (mut have, mut want) = (fresh(), fresh());
        columns(&mut have, cols, res_col, a_col);
        for (c, (i, j)) in pairs(cols, a_col).enumerate() {
            single(&mut want, res_col + c, i, j);
        }
        assert!(
            host(&want) == host(&have),
            "{name}: the pairs of {cols} columns from ({res_col}, {a_col}) differ from one call per pair"
        );
    }
    for (cols, res_col, a_col) in [(COLS, PAIR_COLS + 1 - pairs(COLS, 0).count(), 0), (2, 0, COLS - 1)] {
        let mut res = fresh();
        assert_refused("column out of range", || columns(&mut res, cols, res_col, a_col));
        assert!(
            host(&fresh()) == host(&res),
            "{name}: wrote before refusing the pairs of {cols} columns from ({res_col}, {a_col})"
        );
    }
}

/// A buffer of `bytes` bytes, each `0xA5`.
fn marked<BE: Backend>(bytes: usize) -> ScratchOwned<BE> {
    ScratchOwned {
        data: BE::from_host_bytes(&vec![0xA5; bytes]),
        _phantom: std::marker::PhantomData,
    }
}

/// What the roundings of a test of several columns hand over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kept {
    Sums,
    /// The carries, without their remainders.
    Quotients,
    Carries,
    /// The sum of the first column, and the carries of the others.
    Mixed,
}

/// Limbs of a sum, of a quotient and of a remainder.
type WitnessSizes = [usize; 3];

/// Bytes of an arena for the witnesses of [`COLS`] columns, a gap included.
fn witnesses_bytes<BE: Backend>(n: usize, sizes: WitnessSizes) -> usize {
    let [sum, quotient, remainder] = sizes;
    let each = BE::scratch_aligned(BE::vec_znx_big_bytes_of(n, 1, sum))
        + BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, quotient))
        + BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, remainder));
    COLS * each + BE::SCRATCH_ALIGN
}

/// One witness per column, on vectors of its own that follow each other in `arena`. With `gap`, the third lies farther from
/// the second than the second from the first.
fn witnesses<BE: Backend, Rg: Ring>(
    mut arena: ScratchArena<'_, BE>,
    cols: usize,
    n: usize,
    sizes: WitnessSizes,
    kept: Kept,
    gap: bool,
) -> Vec<RoundingWitness<'_, BE, Rg>> {
    fn vector<BE: Backend, Rg: Ring>(
        arena: ScratchArena<'_, BE>,
        n: usize,
        size: usize,
    ) -> ((VecZnxBackendMut<'_, BE, Rg>, usize), ScratchArena<'_, BE>) {
        let (region, arena) = arena.take_region(BE::vec_znx_bytes_of(n, 1, size));
        ((VecZnx::from_data(region, n, 1, size), 0), arena)
    }

    let [sum, quotient, remainder] = sizes;
    let mut witnesses = Vec::new();
    for col in 0..cols {
        if gap && col == 2 {
            arena = arena.take_region(BE::SCRATCH_ALIGN).1;
        }
        if kept == Kept::Sums || (kept == Kept::Mixed && col == 0) {
            let (region, rest) = arena.take_region(BE::vec_znx_big_bytes_of(n, 1, sum));
            witnesses.push(RoundingWitness::Sum(VecZnxBig::from_data(region, n, 1, sum), 0));
            arena = rest;
        } else {
            let (quotient, rest) = vector::<BE, Rg>(arena, n, quotient);
            arena = rest;
            let mut carry = RoundingCarry {
                quotient,
                remainder: None,
            };
            if kept != Kept::Quotients {
                let (remainder, rest) = vector::<BE, Rg>(arena, n, remainder);
                arena = rest;
                carry.remainder = Some(remainder);
            }
            witnesses.push(RoundingWitness::Carry(carry));
        }
    }
    witnesses
}

/// Compares `columns(res, cols, res_col, a_col, witnesses)` with `single(res, c, res_col + c, a_col + c, witness)` on each of
/// its columns: the destinations `fresh` makes equal, and all that the witnesses hold. Then refuses a witness too few, and a
/// last witness with a quotient without a limb, before anything is written.
#[track_caller]
fn compare_witnessed<BE: TestBackend<Rg>, Rg: Ring>(
    name: &str,
    n: usize,
    sizes: WitnessSizes,
    fresh: impl Fn() -> Small<BE, Rg>,
    columns: impl Fn(&mut Small<BE, Rg>, usize, usize, usize, &mut [RoundingWitness<'_, BE, Rg>]),
    single: impl Fn(&mut Small<BE, Rg>, usize, usize, usize, RoundingWitness<'_, BE, Rg>),
) {
    let bytes = witnesses_bytes::<BE>(n, sizes);
    let buffer = || marked::<BE>(bytes);
    let host = |res: &Small<BE, Rg>, buffer: &ScratchOwned<BE>| (BE::to_host_bytes(res.data()), BE::to_host_bytes(&buffer.data));
    for kept in [Kept::Sums, Kept::Quotients, Kept::Carries, Kept::Mixed] {
        for gap in [false, true] {
            for (cols, res_col, a_col) in RANGES {
                let (mut have, mut want) = ((fresh(), buffer()), (fresh(), buffer()));
                let mut taken = witnesses::<BE, Rg>(have.1.arena(), cols, n, sizes, kept, gap);
                columns(&mut have.0, cols, res_col, a_col, &mut taken);
                drop(taken);
                let taken = witnesses::<BE, Rg>(want.1.arena(), cols, n, sizes, kept, gap);
                for (c, witness) in taken.into_iter().enumerate() {
                    single(&mut want.0, c, res_col + c, a_col + c, witness);
                }
                assert!(
                    host(&want.0, &want.1) == host(&have.0, &have.1),
                    "{name}: {cols} columns from ({res_col}, {a_col}) with {kept:?}, gap={gap}, differ from one call per column"
                );
            }
        }
    }
    for (reason, count, quotient) in [("takes one witness per column", 2, 1), ("the quotient has no limb", 3, 0)] {
        let mut have = (fresh(), buffer());
        let mut taken = witnesses::<BE, Rg>(have.1.arena(), 3, n, sizes, Kept::Carries, false);
        taken.truncate(count);
        if quotient == 0
            && let Some(RoundingWitness::Carry(mut carry)) = taken.pop()
        {
            carry.quotient.0 = carry.quotient.0.with_shape(VecZnxShape::new(n, 1, 0));
            taken.push(RoundingWitness::Carry(carry));
        }
        let before = BE::to_host_bytes(have.0.data());
        assert_refused(reason, || columns(&mut have.0, 3, 0, 0, &mut taken));
        drop(taken);
        assert!(
            (before, vec![0xA5; bytes]) == host(&have.0, &have.1),
            "{name}: wrote before refusing its witnesses"
        );
    }
}

/// The coefficients of every column of `a`.
fn dft_host<BE: TestBackend<Rg>, Rg: Ring>(module: &Module<BE>, a: &VecZnxDftOwned<BE, Rg>) -> Vec<u8>
where
    Module<BE>: VecZnxBigAlloc<BE> + VecZnxIdftApply<BE, Rg> + VecZnxIdftApplyTmpBytes,
{
    let mut scratch: PoisonedArena<BE> = poisoned_arena(module.vec_znx_idft_apply_tmp_bytes());
    let mut res: VecZnxBigOwned<BE, Rg> = module.vec_znx_big_alloc(a.n(), a.cols(), a.size());
    for col in 0..a.cols() {
        module.vec_znx_idft_apply(
            1,
            &mut res.to_backend_mut(),
            col,
            &a.to_backend_ref(),
            col,
            &mut scratch.borrow(),
        );
    }
    BE::to_host_bytes(DataView::data(&res))
}

/// The operations on small vectors.
pub fn test_vec_znx_columns<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxZero<BE, Rg>
        + VecZnxCopy<BE, Rg>
        + VecZnxAdd<BE, Rg>
        + VecZnxAddAssign<BE, Rg>
        + VecZnxSub<BE, Rg>
        + VecZnxSubAssign<BE, Rg>
        + VecZnxSubNegateAssign<BE, Rg>
        + VecZnxNegate<BE, Rg>
        + VecZnxNegateAssign<BE, Rg>
        + VecZnxAddScalarAssign<BE, Rg>
        + VecZnxLsh<BE, Rg>
        + VecZnxLshAdd<BE, Rg>
        + VecZnxLshSub<BE, Rg>
        + VecZnxLshAssign<BE, Rg>
        + VecZnxLshTmpBytes
        + VecZnxRshAdd<BE, Rg>
        + VecZnxRshSub<BE, Rg>
        + VecZnxRshAssign<BE, Rg>
        + VecZnxNormalize<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalizeTmpBytes
        + VecZnxRsh<BE, Rg>
        + VecZnxRshTmpBytes
        + VecZnxGadgetDecompose<BE, Rg>
        + VecZnxGadgetDecomposeTmpBytes
        + VecZnxAutomorphism<BE, Rg>
        + VecZnxAutomorphismAssign<BE, Rg>
        + VecZnxAutomorphismAssignTmpBytes
        + VecZnxSwitchRing<BE, Rg>,
{
    let (n, base2k) = (params.n, params.base2k);
    let host = |a: &Small<BE, Rg>| BE::to_host_bytes(a.data());

    for (res_size, a_size) in SIZES {
        let fresh = || small::<BE, Rg>(module, n, res_size, base2k, 1);
        let a = small::<BE, Rg>(module, n, a_size, base2k, 2);
        let a = vec_znx_backend_ref::<BE, Rg>(&a);

        compare("vec_znx_zero", ASSIGN, fresh, host, |res, cols, res_col, _| {
            module.vec_znx_zero(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col)
        });
        compare("vec_znx_copy", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_copy(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &a, a_col)
        });
        compare("vec_znx_add_assign", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_add_assign(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &a, a_col)
        });

        // The first operand is read from `res_col`, the second from `a_col`.
        let b = small::<BE, Rg>(module, n, a_size, base2k, 3);
        let b = vec_znx_backend_ref::<BE, Rg>(&b);
        compare("vec_znx_add", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_add(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &b, res_col, &a, a_col)
        });
        compare("vec_znx_sub", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_sub(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &b, res_col, &a, a_col)
        });
        compare("vec_znx_sub_assign", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_sub_assign(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &a, a_col)
        });
        compare("vec_znx_sub_negate_assign", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_sub_negate_assign(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &a, a_col)
        });
        compare("vec_znx_negate", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_negate(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &a, a_col)
        });
        compare("vec_znx_negate_assign", ASSIGN, fresh, host, |res, cols, res_col, _| {
            module.vec_znx_negate_assign(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col)
        });
        let one = scalar::<BE, Rg>(module, n, base2k, 5);
        let one = scalar_znx_backend_ref::<BE, Rg>(&one);
        compare("vec_znx_add_scalar_assign", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_add_scalar_assign(
                cols,
                &mut vec_znx_backend_mut::<BE, Rg>(res),
                res_col,
                res_size - 1,
                &one,
                a_col,
            )
        });

        // Destinations of their own: in one allocation, evenly spaced or not, in several ones, and of several sizes.
        for (count, a_col) in [(0usize, 0usize), (1, 3), (2, 1), (COLS, 0)] {
            for apart in [0, BE::SCRATCH_ALIGN] {
                for sizes in [[res_size; COLS], [res_size, res_size, 1, res_size]] {
                    let bytes = |size: usize| BE::vec_znx_bytes_of(n, 1, size);
                    let arena_bytes =
                        sizes.map(|size| BE::scratch_aligned(bytes(size))).iter().sum::<usize>() + BE::SCRATCH_ALIGN;
                    let [have, want] = [true, false].map(|together| {
                        let (mut first, mut second) = (marked::<BE>(arena_bytes), marked::<BE>(arena_bytes));
                        let (mut rest, mut other) = (first.arena(), Some(second.arena()));
                        let mut res: Vec<VecZnxBackendMut<'_, BE, Rg>> = Vec::new();
                        for (c, &size) in sizes[..count].iter().enumerate() {
                            if c == 2 {
                                rest = match apart {
                                    0 => rest,
                                    // Farther in the same buffer, or in another one.
                                    _ if res_size == a_size => rest.take_region(apart).1,
                                    _ => other.take().expect("one change of buffer"),
                                };
                            }
                            let (region, tail) = rest.take_region(bytes(size));
                            rest = tail;
                            res.push(VecZnx::from_data(region, n, 1, size));
                        }
                        if together {
                            module.vec_znx_copy_columns_to(&mut res, &a, a_col);
                        } else {
                            for (c, res) in res.iter_mut().enumerate() {
                                module.vec_znx_copy(1, res, 0, &a, a_col + c);
                            }
                        }
                        drop(res);
                        [first, second].map(|buffer| BE::to_host_bytes(&buffer.data))
                    });
                    assert!(
                        have == want,
                        "vec_znx_copy: {count} columns from {a_col} to vectors of sizes {sizes:?}, {apart} bytes apart"
                    );
                }
            }
        }
        let mut buffer = marked::<BE>(2 * BE::scratch_aligned(BE::vec_znx_bytes_of(n, 1, res_size)));
        let (region, rest) = buffer.arena().take_region(BE::vec_znx_bytes_of(n, 1, res_size));
        let first = VecZnx::from_data(region, n, 1, res_size);
        let (region, _) = rest.take_region(BE::vec_znx_bytes_of(n, 1, res_size));
        let mut res = [first, VecZnx::from_data(region, n, 1, res_size)];
        assert_refused("operand column out of range", || {
            module.vec_znx_copy_columns_to(&mut res, &a, COLS - 1)
        });
        drop(res);
        assert!(
            BE::to_host_bytes(&buffer.data).iter().all(|&byte| byte == 0xA5),
            "vec_znx_copy: wrote before refusing its columns"
        );

        // Equal radices, a radix change, and both directions of the offset.
        for (res_base2k, res_offset) in [(base2k, 0i64), (base2k, 7), (base2k - 1, 0), (base2k - 1, -5)] {
            let res_k = res_size * res_base2k - 1;
            let scratch = || poisoned_arena::<BE>(module.vec_znx_normalize_tmp_bytes());
            compare("vec_znx_normalize", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_normalize(
                    cols,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &a,
                    base2k,
                    a_col,
                    &mut scratch().borrow(),
                )
            });
            // In place, a shift moves down and keeps the whole precision.
            let offset = -res_offset.abs();
            let k = if offset == 0 { res_k } else { res_size * res_base2k };
            compare("vec_znx_normalize_assign", ASSIGN, fresh, host, |res, cols, res_col, _| {
                module.vec_znx_normalize_assign(
                    cols,
                    res_base2k,
                    k,
                    offset,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &mut scratch().borrow(),
                )
            });
        }

        for shift in [0usize, 3, base2k + 2] {
            let scratch = || poisoned_arena::<BE>(module.vec_znx_lsh_tmp_bytes(res_size));
            compare("vec_znx_lsh", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_lsh(
                    cols,
                    base2k,
                    shift,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &a,
                    a_col,
                    &mut scratch().borrow(),
                )
            });
            compare("vec_znx_lsh_add", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_lsh_add(
                    cols,
                    base2k,
                    shift,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &a,
                    a_col,
                    &mut scratch().borrow(),
                )
            });
            compare("vec_znx_lsh_sub", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_lsh_sub(
                    cols,
                    base2k,
                    shift,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &a,
                    a_col,
                    &mut scratch().borrow(),
                )
            });
            compare("vec_znx_lsh_assign", ASSIGN, fresh, host, |res, cols, res_col, _| {
                module.vec_znx_lsh_assign(
                    cols,
                    base2k,
                    shift,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &mut scratch().borrow(),
                )
            });
            let scratch = || poisoned_arena::<BE>(module.vec_znx_rsh_tmp_bytes(res_size));
            compare("vec_znx_rsh", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_rsh(
                    cols,
                    base2k,
                    shift,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &a,
                    a_col,
                    &mut scratch().borrow(),
                )
            });
            compare("vec_znx_rsh_add", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_rsh_add(
                    cols,
                    base2k,
                    shift,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &a,
                    a_col,
                    &mut scratch().borrow(),
                )
            });
            compare("vec_znx_rsh_sub", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_rsh_sub(
                    cols,
                    base2k,
                    shift,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &a,
                    a_col,
                    &mut scratch().borrow(),
                )
            });
            compare("vec_znx_rsh_assign", ASSIGN, fresh, host, |res, cols, res_col, _| {
                module.vec_znx_rsh_assign(
                    cols,
                    base2k,
                    shift,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &mut scratch().borrow(),
                )
            });
        }

        // Digits of one limb, whole and not.
        for k_digit in [base2k, base2k - 3] {
            let scratch = || poisoned_arena::<BE>(module.vec_znx_gadget_decompose_tmp_bytes());
            compare("vec_znx_gadget_decompose", EACH, fresh, host, |res, cols, res_col, a_col| {
                let (mut res, mut scratch) = (vec_znx_backend_mut::<BE, Rg>(res), scratch());
                module.vec_znx_gadget_decompose(cols, &mut res, res_col, &a, a_col, base2k, k_digit, &mut scratch.borrow())
            });
        }

        for p in [1i64, 5, -3] {
            compare("vec_znx_automorphism", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_automorphism(cols, p, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &a, a_col)
            });
            let scratch = || poisoned_arena::<BE>(module.vec_znx_automorphism_assign_tmp_bytes());
            compare("vec_znx_automorphism_assign", ASSIGN, fresh, host, |res, cols, res_col, _| {
                module.vec_znx_automorphism_assign(
                    cols,
                    p,
                    &mut vec_znx_backend_mut::<BE, Rg>(res),
                    res_col,
                    &mut scratch().borrow(),
                )
            });
        }

        // To a larger ring, to an equal one, and to a smaller one.
        for (res_n, a_n) in [(n, n / 2), (n, n), (n / 2, n)] {
            let a = small::<BE, Rg>(module, a_n, a_size, base2k, 3);
            let a = vec_znx_backend_ref::<BE, Rg>(&a);
            compare(
                "vec_znx_switch_ring",
                EACH,
                || small::<BE, Rg>(module, res_n, res_size, base2k, 4),
                host,
                |res, cols, res_col, a_col| {
                    module.vec_znx_switch_ring(cols, &mut vec_znx_backend_mut::<BE, Rg>(res), res_col, &a, a_col)
                },
            );
        }
    }
}

/// The maps between the conjugate-invariant and the standard ring.
pub fn test_ci_embed_columns<BE: TestBackend<ConjugateInvariant> + HalVecZnxCIImpl + HalScalarZnxCIImpl>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxCIEmbed<BE> + VecZnxCITrace<BE> + ScalarZnxCIEmbed<BE>,
{
    let (n, base2k) = (params.n.max(2 * BE::MIN_DEGREE), params.base2k);
    for (res_size, a_size) in SIZES {
        let a = small::<BE, ConjugateInvariant>(module, n / 2, a_size, base2k, 2);
        let a = vec_znx_backend_ref::<BE, ConjugateInvariant>(&a);
        compare(
            "vec_znx_ci_embed",
            EACH,
            || small::<BE, Standard>(module, n, res_size, base2k, 1),
            |res| BE::to_host_bytes(res.data()),
            |res, cols, res_col, a_col| {
                module.vec_znx_ci_embed(cols, &mut vec_znx_backend_mut::<BE, Standard>(res), res_col, &a, a_col)
            },
        );
        let a = small::<BE, Standard>(module, n, a_size, base2k, 3);
        let a = vec_znx_backend_ref::<BE, Standard>(&a);
        compare(
            "vec_znx_ci_trace",
            EACH,
            || small::<BE, ConjugateInvariant>(module, n / 2, res_size, base2k, 1),
            |res| BE::to_host_bytes(res.data()),
            |res, cols, res_col, a_col| {
                module.vec_znx_ci_trace(
                    cols,
                    &mut vec_znx_backend_mut::<BE, ConjugateInvariant>(res),
                    res_col,
                    &a,
                    a_col,
                )
            },
        );
    }

    let a = scalar::<BE, ConjugateInvariant>(module, n / 2, base2k, 2);
    let a = scalar_znx_backend_ref::<BE, ConjugateInvariant>(&a);
    compare(
        "scalar_znx_ci_embed",
        EACH,
        || scalar::<BE, Standard>(module, n, base2k, 1),
        |res| BE::to_host_bytes(&res.data),
        |res, cols, res_col, a_col| {
            module.scalar_znx_ci_embed(cols, &mut scalar_znx_backend_mut::<BE, Standard>(res), res_col, &a, a_col)
        },
    );
}

/// The products by monomials.
pub fn test_vec_znx_monomial_columns<BE: TestBackend>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxRotate<BE>
        + VecZnxRotateAssign<BE>
        + VecZnxRotateAssignTmpBytes
        + VecZnxMulXpMinusOne<BE>
        + VecZnxMulXpMinusOneAssign<BE>
        + VecZnxMulXpMinusOneAssignTmpBytes,
{
    let (n, base2k) = (params.n, params.base2k);
    let host = |a: &Small<BE, Standard>| BE::to_host_bytes(a.data());
    for (res_size, a_size) in SIZES {
        let fresh = || small::<BE, Standard>(module, n, res_size, base2k, 1);
        let a = small::<BE, Standard>(module, n, a_size, base2k, 2);
        let a = vec_znx_backend_ref::<BE, Standard>(&a);
        for p in [0i64, 5, -3, n as i64 + 1] {
            compare("vec_znx_rotate", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_rotate(cols, p, &mut vec_znx_backend_mut::<BE, Standard>(res), res_col, &a, a_col)
            });
            let scratch = || poisoned_arena::<BE>(module.vec_znx_rotate_assign_tmp_bytes());
            compare("vec_znx_rotate_assign", ASSIGN, fresh, host, |res, cols, res_col, _| {
                module.vec_znx_rotate_assign(
                    cols,
                    p,
                    &mut vec_znx_backend_mut::<BE, Standard>(res),
                    res_col,
                    &mut scratch().borrow(),
                )
            });
            compare("vec_znx_mul_xp_minus_one", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_mul_xp_minus_one(cols, p, &mut vec_znx_backend_mut::<BE, Standard>(res), res_col, &a, a_col)
            });
            let scratch = || poisoned_arena::<BE>(module.vec_znx_mul_xp_minus_one_assign_tmp_bytes(res_size));
            compare(
                "vec_znx_mul_xp_minus_one_assign",
                ASSIGN,
                fresh,
                host,
                |res, cols, res_col, _| {
                    module.vec_znx_mul_xp_minus_one_assign(
                        cols,
                        p,
                        &mut vec_znx_backend_mut::<BE, Standard>(res),
                        res_col,
                        &mut scratch().borrow(),
                    )
                },
            );
        }
    }
}

/// [`COLS`] uniform scalars, the same at every call with equal arguments.
fn scalar<BE: TestBackend<Rg>, Rg: Ring>(
    module: &Module<BE>,
    n: usize,
    base2k: usize,
    seed: u8,
) -> ScalarZnx<BE::OwnedBuf, i64, Rg> {
    let mut source: Source = module.source([seed; 32]);
    let mut res = module.scalar_znx_alloc::<Rg>(n, COLS);
    for col in 0..COLS {
        let mut res = ScalarZnxAsVecZnxBackendMut::<BE, Rg>::as_vec_znx_backend_mut(&mut res);
        crate::api::VecZnxFillUniformSource::<BE, Rg>::vec_znx_fill_uniform_source(
            module,
            1,
            base2k,
            base2k,
            &mut res,
            col,
            &mut source,
        );
    }
    res
}

/// The automorphism of scalars.
pub fn test_scalar_znx_columns<BE: TestBackend<Rg> + HalScalarZnxImpl<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: ScalarZnxAutomorphism<BE, Rg>,
{
    let a = scalar::<BE, Rg>(module, params.n, params.base2k, 2);
    let a = scalar_znx_backend_ref::<BE, Rg>(&a);
    for p in [1i64, 5, -3] {
        compare(
            "scalar_znx_automorphism",
            EACH,
            || scalar::<BE, Rg>(module, params.n, params.base2k, 1),
            |res| BE::to_host_bytes(&res.data),
            |res, cols, res_col, a_col| {
                module.scalar_znx_automorphism(cols, p, &mut scalar_znx_backend_mut::<BE, Rg>(res), res_col, &a, a_col)
            },
        );
    }
}

/// The operations on big coefficients.
pub fn test_vec_znx_big_columns<BE: TestBackend<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxBigAdd<BE, Rg>
        + VecZnxBigAddAssign<BE, Rg>
        + VecZnxBigSub<BE, Rg>
        + VecZnxBigSubAssign<BE, Rg>
        + VecZnxBigSubNegateAssign<BE, Rg>
        + VecZnxBigNegate<BE, Rg>
        + VecZnxBigNegateAssign<BE, Rg>
        + VecZnxBigSubSmallB<BE, Rg>
        + VecZnxBigAutomorphism<BE, Rg>
        + VecZnxBigInnerSum<BE, Rg>
        + VecZnxBigScalarProduct<BE, Rg>
        + VecZnxBigAddSmall<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigSubSmallA<BE, Rg>
        + VecZnxBigSubSmallAssign<BE, Rg>
        + VecZnxBigSubSmallNegateAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigNormalizeTmpBytes
        + VecZnxBigNormalizeCarryTmpBytes
        + VecZnxBigAutomorphismAssign<BE, Rg>
        + VecZnxBigAutomorphismAssignTmpBytes,
{
    let (n, base2k) = (params.n, params.base2k);
    let host = |a: &VecZnxBigOwned<BE, Rg>| BE::to_host_bytes(DataView::data(a));

    for (res_size, a_size) in SIZES {
        let fresh = || big::<BE, Rg>(module, n, res_size, base2k, 1);
        let a_big = big::<BE, Rg>(module, n, a_size, base2k, 2);
        let a_big = a_big.to_backend_ref();
        let a = small::<BE, Rg>(module, n, a_size, base2k, 3);
        let a = vec_znx_backend_ref::<BE, Rg>(&a);

        compare("vec_znx_big_add_assign", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_add_assign(cols, &mut res.to_backend_mut(), res_col, &a_big, a_col)
        });
        compare_calls(
            "vec_znx_big_sum_columns_add_assign",
            SUM,
            fresh,
            host,
            |res, cols, res_col, a_col| {
                module.vec_znx_big_sum_columns_add_assign(cols, &mut res.to_backend_mut(), res_col, &a_big, a_col)
            },
            |res, res_col, a_col| module.vec_znx_big_add_assign(1, &mut res.to_backend_mut(), res_col, &a_big, a_col),
        );

        let b_big = big::<BE, Rg>(module, n, a_size, base2k, 4);
        let b_big = b_big.to_backend_ref();
        compare("vec_znx_big_from_small", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_from_small(cols, &mut res.to_backend_mut(), res_col, &a, a_col)
        });
        compare("vec_znx_big_sub_assign", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_sub_assign(cols, &mut res.to_backend_mut(), res_col, &a_big, a_col)
        });
        compare(
            "vec_znx_big_sub_negate_assign",
            EACH,
            fresh,
            host,
            |res, cols, res_col, a_col| {
                module.vec_znx_big_sub_negate_assign(cols, &mut res.to_backend_mut(), res_col, &a_big, a_col)
            },
        );
        compare("vec_znx_big_negate", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_negate(cols, &mut res.to_backend_mut(), res_col, &a_big, a_col)
        });
        compare("vec_znx_big_negate_assign", ASSIGN, fresh, host, |res, cols, res_col, _| {
            module.vec_znx_big_negate_assign(cols, &mut res.to_backend_mut(), res_col)
        });
        if res_size <= a_size {
            compare("vec_znx_big_inner_sum", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_big_inner_sum(cols, &mut res.to_backend_mut(), res_col, 1, &a_big, a_col)
            });
            let weights = scalar::<BE, Rg>(module, n, base2k, 5);
            let weights = scalar_znx_backend_ref::<BE, Rg>(&weights);
            compare(
                "vec_znx_big_scalar_product",
                EACH,
                fresh,
                host,
                |res, cols, res_col, a_col| {
                    module.vec_znx_big_scalar_product(cols, &mut res.to_backend_mut(), res_col, &a, a_col, &weights, res_col)
                },
            );
        }

        // The first operand is read from `res_col`, the second from `a_col`.
        compare("vec_znx_big_add", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_add(cols, &mut res.to_backend_mut(), res_col, &b_big, res_col, &a_big, a_col)
        });
        compare("vec_znx_big_sub", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_sub(cols, &mut res.to_backend_mut(), res_col, &b_big, res_col, &a_big, a_col)
        });
        compare("vec_znx_big_sub_small_b", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_sub_small_b(cols, &mut res.to_backend_mut(), res_col, &a_big, res_col, &a, a_col)
        });
        compare("vec_znx_big_add_small", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_add_small(cols, &mut res.to_backend_mut(), res_col, &a_big, res_col, &a, a_col)
        });
        compare("vec_znx_big_sub_small_a", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_big_sub_small_a(cols, &mut res.to_backend_mut(), res_col, &a, res_col, &a_big, a_col)
        });
        compare(
            "vec_znx_big_add_small_assign",
            EACH,
            fresh,
            host,
            |res, cols, res_col, a_col| module.vec_znx_big_add_small_assign(cols, &mut res.to_backend_mut(), res_col, &a, a_col),
        );
        compare(
            "vec_znx_big_sub_small_assign",
            EACH,
            fresh,
            host,
            |res, cols, res_col, a_col| module.vec_znx_big_sub_small_assign(cols, &mut res.to_backend_mut(), res_col, &a, a_col),
        );
        compare(
            "vec_znx_big_sub_small_negate_assign",
            EACH,
            fresh,
            host,
            |res, cols, res_col, a_col| {
                module.vec_znx_big_sub_small_negate_assign(cols, &mut res.to_backend_mut(), res_col, &a, a_col)
            },
        );

        for p in [1i64, 5, -3] {
            compare("vec_znx_big_automorphism", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_big_automorphism(cols, p, &mut res.to_backend_mut(), res_col, &a_big, a_col)
            });
            let scratch = || poisoned_arena::<BE>(module.vec_znx_big_automorphism_assign_tmp_bytes());
            compare(
                "vec_znx_big_automorphism_assign",
                ASSIGN,
                fresh,
                host,
                |res, cols, res_col, _| {
                    let (mut res, mut scratch) = (res.to_backend_mut(), scratch());
                    module.vec_znx_big_automorphism_assign(cols, p, &mut res, res_col, &mut scratch.borrow())
                },
            );
        }

        for (res_base2k, res_offset) in [(base2k, 0i64), (base2k, 7), (base2k - 1, -5)] {
            let scratch = || poisoned_arena::<BE>(module.vec_znx_big_normalize_tmp_bytes());
            compare(
                "vec_znx_big_normalize",
                EACH,
                || small::<BE, Rg>(module, n, res_size, base2k, 4),
                |res| BE::to_host_bytes(res.data()),
                |res, cols, res_col, a_col| {
                    module.vec_znx_big_normalize(
                        cols,
                        &mut vec_znx_backend_mut::<BE, Rg>(res),
                        res_base2k,
                        res_size * res_base2k - 1,
                        res_offset,
                        res_col,
                        &a_big,
                        base2k,
                        a_col,
                        &mut [],
                        &mut scratch().borrow(),
                    )
                },
            );
        }

        for (res_base2k, res_offset) in [(base2k, 0i64), (base2k - 1, -5)] {
            let res_k = res_size * res_base2k - 1;
            let dropped = rounding_remainder_size(res_k, res_offset, a_size, base2k);
            let bytes = module
                .vec_znx_big_normalize_carry_tmp_bytes(res_size, 2, dropped)
                .max(module.vec_znx_big_normalize_tmp_bytes());
            let scratch = || poisoned_arena::<BE>(bytes);
            compare_witnessed::<BE, Rg>(
                "vec_znx_big_normalize",
                n,
                [a_size + 1, 2, dropped],
                || small::<BE, Rg>(module, n, res_size, base2k, 4),
                |res, cols, res_col, a_col, taken| {
                    module.vec_znx_big_normalize(
                        cols,
                        &mut vec_znx_backend_mut::<BE, Rg>(res),
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        &a_big,
                        base2k,
                        a_col,
                        taken,
                        &mut scratch().borrow(),
                    )
                },
                |res, _, res_col, a_col, taken| {
                    module.vec_znx_big_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(res),
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        &a_big,
                        base2k,
                        a_col,
                        &mut [taken],
                        &mut scratch().borrow(),
                    )
                },
            );
        }
    }
}

/// The operations on transforms.
pub fn test_vec_znx_dft_columns<
    BE: TestBackend<Rg> + HalVecZnxDftImpl<Rg> + HalVecZnxDftImpl + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl,
    Rg: Ring,
>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxIdftNormalize<BE, Rg>
        + VecZnxIdftNormalizeTmpBytes
        + VecZnxIdftNormalizeCarryTmpBytes
        + VecZnxDftAdd<BE, Rg>
        + VecZnxDftAddAssign<BE, Rg>
        + VecZnxDftSub<BE, Rg>
        + VecZnxDftSubAssign<BE, Rg>
        + VecZnxDftSubNegateAssign<BE, Rg>
        + VecZnxDftCopy<BE, Rg>
        + VecZnxDftZero<BE, Rg>
        + VecZnxDftAutomorphism<BE, Rg>
        + VecZnxDftAutomorphismPlan<BE, Rg, Plan = <BE as HalVecZnxDftImpl<Rg>>::AutomorphismPlan>
        + VecZnxDftAutomorphismAddWithPlanTmpBytes,
{
    let (n, base2k) = (params.n, params.base2k);
    let host = |a: &VecZnxDftOwned<BE, Rg>| dft_host::<BE, Rg>(module, a);

    for (res_size, a_size) in SIZES {
        let fresh = || dft::<BE, Rg>(module, n, res_size, base2k, 1);
        let a_dft = dft::<BE, Rg>(module, n, a_size, base2k, 2);
        let a_dft = a_dft.to_backend_ref();
        let a = small::<BE, Rg>(module, n, a_size, base2k, 3);
        let a = vec_znx_backend_ref::<BE, Rg>(&a);

        for (step, offset) in [(1usize, 0usize), (2, 1)] {
            compare("vec_znx_dft_apply", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_dft_apply(cols, step, offset, &mut res.to_backend_mut(), res_col, &a, a_col)
            });
            compare("vec_znx_dft_copy", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_dft_copy(cols, step, offset, &mut res.to_backend_mut(), res_col, &a_dft, a_col)
            });
        }
        // Forwards, backwards, by twos, and out of any order.
        for (res_col, a_col, order) in [
            (0usize, 0usize, &[1usize, 0][..]),
            (1, 0, &[2, 1, 0]),
            (0, 1, &[0, 2]),
            (0, 0, &[3, 2, 1, 0]),
            (0, 0, &[2, 0, 1, 3]),
            (1, 2, &[1]),
            (COLS, COLS, &[]),
        ] {
            for (step, offset) in [(1usize, 0usize), (2, 1)] {
                let (mut have, mut want) = (fresh(), fresh());
                module.vec_znx_dft_apply_columns_ordered(step, offset, &mut have.to_backend_mut(), res_col, &a, a_col, order);
                for (c, &rank) in order.iter().enumerate() {
                    module.vec_znx_dft_apply(1, step, offset, &mut want.to_backend_mut(), res_col + c, &a, a_col + rank);
                }
                assert!(
                    host(&want) == host(&have),
                    "vec_znx_dft_apply: the columns {order:?} from ({res_col}, {a_col}) differ from one call per column"
                );
            }
        }
        for (res_col, a_col, order) in [
            (COLS - 1, 0usize, &[1usize, 0][..]),
            (0, COLS - 1, &[1, 0]),
            (0, 1, &[usize::MAX]),
        ] {
            let mut res = fresh();
            assert_refused("operand column out of range", || {
                module.vec_znx_dft_apply_columns_ordered(1, 0, &mut res.to_backend_mut(), res_col, &a, a_col, order)
            });
            assert!(
                host(&fresh()) == host(&res),
                "vec_znx_dft_apply: wrote before refusing the columns {order:?}"
            );
        }

        compare(
            "vec_znx_idft_apply",
            EACH,
            || big::<BE, Rg>(module, n, res_size, base2k, 1),
            |res| BE::to_host_bytes(DataView::data(res)),
            |res, cols, res_col, a_col| {
                let mut scratch: PoisonedArena<BE> = poisoned_arena(module.vec_znx_idft_apply_tmp_bytes());
                module.vec_znx_idft_apply(cols, &mut res.to_backend_mut(), res_col, &a_dft, a_col, &mut scratch.borrow())
            },
        );
        compare("vec_znx_dft_add_assign", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_dft_add_assign(cols, &mut res.to_backend_mut(), res_col, &a_dft, a_col)
        });
        compare("vec_znx_dft_sub_assign", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_dft_sub_assign(cols, &mut res.to_backend_mut(), res_col, &a_dft, a_col)
        });
        compare_calls(
            "vec_znx_dft_sum_columns_sub_assign",
            SUM,
            fresh,
            host,
            |res, cols, res_col, a_col| {
                module.vec_znx_dft_sum_columns_sub_assign(cols, &mut res.to_backend_mut(), res_col, &a_dft, a_col)
            },
            |res, res_col, a_col| module.vec_znx_dft_sub_assign(1, &mut res.to_backend_mut(), res_col, &a_dft, a_col),
        );
        compare_pairs(
            "vec_znx_dft_sub_pairs_assign",
            false,
            || dft_columns::<BE, Rg>(module, n, PAIR_COLS, res_size, base2k, 1),
            host,
            |res, cols, res_col, a_col| {
                module.vec_znx_dft_sub_pairs_assign(cols, &mut res.to_backend_mut(), res_col, &a_dft, a_col)
            },
            |res, res_col, i, j| {
                module.vec_znx_dft_sub_assign(1, &mut res.to_backend_mut(), res_col, &a_dft, i);
                module.vec_znx_dft_sub_assign(1, &mut res.to_backend_mut(), res_col, &a_dft, j);
            },
        );
        compare(
            "vec_znx_dft_sub_negate_assign",
            EACH,
            fresh,
            host,
            |res, cols, res_col, a_col| {
                module.vec_znx_dft_sub_negate_assign(cols, &mut res.to_backend_mut(), res_col, &a_dft, a_col)
            },
        );
        // The first operand is read from `res_col`, the second from `a_col`.
        let b_dft = dft::<BE, Rg>(module, n, a_size, base2k, 4);
        let b_dft = b_dft.to_backend_ref();
        compare("vec_znx_dft_add", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_dft_add(cols, &mut res.to_backend_mut(), res_col, &b_dft, res_col, &a_dft, a_col)
        });
        compare("vec_znx_dft_sub", EACH, fresh, host, |res, cols, res_col, a_col| {
            module.vec_znx_dft_sub(cols, &mut res.to_backend_mut(), res_col, &b_dft, res_col, &a_dft, a_col)
        });
        for p in [1i64, 5, -3] {
            compare("vec_znx_dft_automorphism", EACH, fresh, host, |res, cols, res_col, a_col| {
                module.vec_znx_dft_automorphism(cols, p, &mut res.to_backend_mut(), res_col, &a_dft, a_col)
            });
        }
        compare("vec_znx_dft_zero", ASSIGN, fresh, host, |res, cols, res_col, _| {
            module.vec_znx_dft_zero(cols, &mut res.to_backend_mut(), res_col)
        });

        for p in [1i64, 5, -3] {
            let plan = module.vec_znx_dft_automorphism_plan(n, p);
            compare(
                "vec_znx_dft_automorphism_with_plan",
                EACH,
                fresh,
                host,
                |res, cols, res_col, a_col| {
                    let mut res = res.to_backend_mut();
                    module.vec_znx_dft_automorphism_with_plan(cols, &plan, &mut res, res_col, &a_dft, a_col)
                },
            );
            let scratch = || poisoned_arena::<BE>(module.vec_znx_dft_automorphism_add_with_plan_tmp_bytes(res_size, a_size));
            compare(
                "vec_znx_dft_automorphism_add_with_plan",
                EACH,
                fresh,
                host,
                |res, cols, res_col, a_col| {
                    module.vec_znx_dft_automorphism_add_with_plan(
                        cols,
                        &plan,
                        &mut res.to_backend_mut(),
                        res_col,
                        &a_dft,
                        a_col,
                        &mut scratch().borrow(),
                    )
                },
            );
        }

        for (joined, res_base2k, res_offset) in [(0usize, base2k, 0i64), (1, base2k, 7), (3, base2k - 1, -5)] {
            let res_k = res_size * res_base2k - 1;
            let dropped = rounding_remainder_size(res_k, res_offset, a_size, base2k);
            let bytes = module
                .vec_znx_idft_normalize_carry_tmp_bytes(res_size, a_size, 2, dropped)
                .max(module.vec_znx_idft_normalize_tmp_bytes(res_size, a_size));
            let scratch = || poisoned_arena::<BE>(bytes);
            let operand = || dft::<BE, Rg>(module, n, a_size, base2k, 2);
            compare_witnessed::<BE, Rg>(
                "vec_znx_idft_normalize",
                n,
                [a_size, 2, dropped],
                || small::<BE, Rg>(module, n, res_size, base2k, 4),
                |res, cols, res_col, a_col, taken| {
                    let joined = joined.min(cols);
                    module.vec_znx_idft_normalize(
                        cols,
                        &mut vec_znx_backend_mut::<BE, Rg>(res),
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        &mut operand().to_backend_mut(),
                        a_col,
                        base2k,
                        (joined > 0).then_some((&a, 1..1 + joined)),
                        taken,
                        &mut scratch().borrow(),
                    )
                },
                |res, c, res_col, a_col, taken| {
                    module.vec_znx_idft_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(res),
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col,
                        &mut operand().to_backend_mut(),
                        a_col,
                        base2k,
                        (c < joined).then_some((&a, 1 + c..2 + c)),
                        &mut [taken],
                        &mut scratch().borrow(),
                    )
                },
            );
        }

        // `joined` columns of the addend, from its column 1, join the first ones of a range.
        for (joined, res_base2k, res_offset) in [(0usize, base2k, 0i64), (1, base2k, 7), (3, base2k - 1, -5)] {
            let scratch = || poisoned_arena::<BE>(module.vec_znx_idft_normalize_tmp_bytes(res_size, a_size));
            let res_k = res_size * res_base2k - 1;
            for (cols, res_col, a_col) in RANGES {
                let joined = joined.min(cols);
                let mut results = [(); 2].map(|_| small::<BE, Rg>(module, n, res_size, base2k, 4));
                let mut operands = [(); 2].map(|_| dft::<BE, Rg>(module, n, a_size, base2k, 2));
                module.vec_znx_idft_normalize(
                    cols,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut results[0]),
                    res_base2k,
                    res_k,
                    res_offset,
                    res_col,
                    &mut operands[0].to_backend_mut(),
                    a_col,
                    base2k,
                    (joined > 0).then_some((&a, 1..1 + joined)),
                    &mut [],
                    &mut scratch().borrow(),
                );
                for col in 0..cols {
                    module.vec_znx_idft_normalize(
                        1,
                        &mut vec_znx_backend_mut::<BE, Rg>(&mut results[1]),
                        res_base2k,
                        res_k,
                        res_offset,
                        res_col + col,
                        &mut operands[1].to_backend_mut(),
                        a_col + col,
                        base2k,
                        (col < joined).then_some((&a, 1 + col..2 + col)),
                        &mut [],
                        &mut scratch().borrow(),
                    );
                }
                let [have, want] = results.map(|res| BE::to_host_bytes(res.data()));
                assert!(
                    want == have,
                    "vec_znx_idft_normalize: {cols} columns from ({res_col}, {a_col}), {joined} joined, differ from one \
                     call per column"
                );
            }
        }

        // The products of every pair, the first ones of a tensor product or windows of wider operands.
        for (kept, res_base2k, res_offset) in [
            (None, base2k, 0i64),
            (None, base2k - 1, 7),
            (Some(Kept::Sums), base2k, 0),
            (Some(Kept::Quotients), base2k, 0),
            (Some(Kept::Carries), base2k - 1, 7),
            (Some(Kept::Mixed), base2k, -5),
        ] {
            let res_k = res_size * res_base2k - 1;
            let dropped = (a_size * base2k).saturating_sub(res_size * res_base2k).div_ceil(base2k) + 2;
            let sizes = [a_size, 2, dropped];
            let scratch = || {
                let carry = module.vec_znx_idft_normalize_carry_tmp_bytes(res_size, a_size, 2, dropped);
                poisoned_arena::<BE>(module.vec_znx_idft_normalize_tmp_bytes(res_size, a_size).max(carry))
            };
            for (cols, res_col, diag_col, cross_col) in
                [(0usize, 0, 0, 0), (1, 1, 2, 0), (2, 0, 0, 0), (2, 3, 1, 2), (3, 0, 0, 0)]
            {
                let count = cols * (cols + 1) / 2;
                let bytes = witnesses_bytes::<BE>(n, sizes) * count.max(1);
                let [have, want] = [true, false].map(|together| {
                    let mut res = module.vec_znx_alloc(n, PAIR_COLS, res_size);
                    module.vec_znx_fill_uniform_source_all(base2k, res_size * base2k, &mut res, &mut module.source([4; 32]));
                    let mut diag = dft::<BE, Rg>(module, n, a_size, base2k, 2);
                    let mut cross = dft::<BE, Rg>(module, n, a_size, base2k, 3);
                    let mut held = marked::<BE>(bytes);
                    {
                        let mut taken = match kept {
                            Some(kept) => witnesses::<BE, Rg>(held.arena(), count, n, sizes, kept, false),
                            None => Vec::new(),
                        };
                        if together {
                            module.vec_znx_idft_normalize_pairs(
                                cols,
                                &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                                res_base2k,
                                res_k,
                                res_offset,
                                res_col,
                                &mut diag.to_backend_mut(),
                                diag_col,
                                &mut cross.to_backend_mut(),
                                cross_col,
                                base2k,
                                &mut taken,
                                &mut scratch().borrow(),
                            );
                        } else {
                            let mut taken = taken.into_iter();
                            let (mut c, mut crossed) = (0, 0);
                            for i in 0..cols {
                                for j in i..cols {
                                    let (a, a_col) = if i == j {
                                        (&mut diag, diag_col + i)
                                    } else {
                                        crossed += 1;
                                        (&mut cross, cross_col + crossed - 1)
                                    };
                                    module.vec_znx_idft_normalize(
                                        1,
                                        &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                                        res_base2k,
                                        res_k,
                                        res_offset,
                                        res_col + c,
                                        &mut a.to_backend_mut(),
                                        a_col,
                                        base2k,
                                        None,
                                        taken.next().as_mut_slice(),
                                        &mut scratch().borrow(),
                                    );
                                    c += 1;
                                }
                            }
                        }
                    }
                    (BE::to_host_bytes(res.data()), BE::to_host_bytes(&held.data))
                });
                assert!(
                    want == have,
                    "vec_znx_idft_normalize_pairs: {cols} columns into {res_col} from ({diag_col}, {cross_col}) with {kept:?} \
                     differ from one call per pair"
                );
            }
        }
        for (reason, cols, res_col, diag_col, cross_col, taken) in [
            ("column out of range", 2, COLS - 2, 0, 0, 0),
            ("column out of range", 2, 0, COLS - 1, 0, 0),
            ("column out of range", 2, 0, 0, COLS, 0),
            ("takes one witness per column", 2, 0, 0, 0, 2),
        ] {
            let sizes = [a_size, 2, 1];
            let mut res = small::<BE, Rg>(module, n, res_size, base2k, 4);
            let before = BE::to_host_bytes(res.data());
            let [mut diag, mut cross] = [2, 3].map(|seed| dft::<BE, Rg>(module, n, a_size, base2k, seed));
            let mut held = marked::<BE>(witnesses_bytes::<BE>(n, sizes));
            assert_refused(reason, || {
                module.vec_znx_idft_normalize_pairs(
                    cols,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                    base2k,
                    res_size * base2k,
                    0,
                    res_col,
                    &mut diag.to_backend_mut(),
                    diag_col,
                    &mut cross.to_backend_mut(),
                    cross_col,
                    base2k,
                    &mut witnesses::<BE, Rg>(held.arena(), taken, n, sizes, Kept::Sums, false),
                    &mut poisoned_arena::<BE>(module.vec_znx_idft_normalize_tmp_bytes(res_size, a_size)).borrow(),
                )
            });
            assert!(
                before == BE::to_host_bytes(res.data()),
                "vec_znx_idft_normalize_pairs: wrote before refusing {cols} columns from ({res_col}, {diag_col}, {cross_col})"
            );
        }

        // Columns out of range, and an addend with more columns than the range or past its own last one.
        let none = 0..0;
        for (reason, cols, res_col, a_col, joined) in [
            ("operand column out of range", 2, COLS - 1, 0, none.clone()),
            ("operand column out of range", 2, 0, COLS - 1, none),
            ("addend column out of range", 1, 0, 0, 0..2),
            ("addend column out of range", 2, 0, 0, COLS - 1..COLS + 1),
        ] {
            let mut res = small::<BE, Rg>(module, n, res_size, base2k, 4);
            let before = BE::to_host_bytes(res.data());
            let mut operand = dft::<BE, Rg>(module, n, a_size, base2k, 2);
            assert_refused(reason, || {
                module.vec_znx_idft_normalize(
                    cols,
                    &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                    base2k,
                    res_size * base2k,
                    0,
                    res_col,
                    &mut operand.to_backend_mut(),
                    a_col,
                    base2k,
                    (!joined.is_empty()).then_some((&a, joined.clone())),
                    &mut [],
                    &mut poisoned_arena::<BE>(module.vec_znx_idft_normalize_tmp_bytes(res_size, a_size)).borrow(),
                )
            });
            assert!(
                before == BE::to_host_bytes(res.data()),
                "vec_znx_idft_normalize: wrote before refusing {cols} columns from ({res_col}, {a_col})"
            );
        }
    }
}

/// The draws, over more columns than a launch takes seeds: the values, and the seeds they consume.
pub fn test_sampling_columns<BE: TestBackend<Rg> + HalScalarZnxImpl<Rg> + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: VecZnxFillUniformSource<BE, Rg>
        + ScalarZnxFillDistribution<BE, Rg>
        + VecZnxAddNoise<BE, Rg>
        + VecZnxBigAddNoise<BE, Rg>
        + VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>,
{
    const DRAWN: usize = 7;
    let (n, base2k, size) = (params.n, params.base2k, 3usize);

    /// Compares `op(res, cols, res_col, source)` with `op` on each of its columns alone.
    #[track_caller]
    fn compare_draws<T>(
        name: &str,
        refusal: &str,
        source: impl Fn() -> Source,
        fresh: impl Fn() -> T,
        host: impl Fn(&T) -> Vec<u8>,
        op: impl Fn(&mut T, usize, usize, &mut Source),
    ) {
        for (cols, res_col) in [(DRAWN, 0), (5, 1), (4, 2), (2, 5), (1, 3), (0, DRAWN)] {
            let (mut have, mut want) = (fresh(), fresh());
            let (mut source_have, mut source_want) = (source(), source());
            op(&mut have, cols, res_col, &mut source_have);
            for col in res_col..res_col + cols {
                op(&mut want, 1, col, &mut source_want);
            }
            assert!(
                host(&want) == host(&have),
                "{name}: {cols} columns from {res_col} differ from one call per column"
            );
            assert!(
                source_want.new_private_seed().as_bytes() == source_have.new_private_seed().as_bytes(),
                "{name}: {cols} columns consume other seeds than one call per column"
            );
        }
        let (mut res, mut used) = (fresh(), source());
        assert_refused(refusal, || op(&mut res, 2, DRAWN - 1, &mut used));
        assert!(
            host(&fresh()) == host(&res) && source().new_private_seed().as_bytes() == used.new_private_seed().as_bytes(),
            "{name}: wrote or drew before refusing a column out of range"
        );
    }

    let source = || module.source([11; 32]);
    for k in [size * base2k, 2 * base2k - 3] {
        compare_draws(
            "vec_znx_fill_uniform_source",
            "uniform fill column exceeds destination allocation",
            source,
            || module.vec_znx_alloc::<Rg>(n, DRAWN, size),
            |res| BE::to_host_bytes(res.data()),
            |res, cols, res_col, source| {
                let mut res = vec_znx_backend_mut::<BE, Rg>(res);
                module.vec_znx_fill_uniform_source(cols, base2k, k, &mut res, res_col, source)
            },
        );
        for noise in [
            Noise::ENCRYPTION,
            Noise::Uniform { bits: 2 * base2k - 7 },
            Noise::Gaussian { sigma: 3.2 },
            Noise::Gaussian { sigma: 100.0 },
        ] {
            compare_draws(
                "vec_znx_add_noise",
                "noise column exceeds destination allocation",
                source,
                || module.vec_znx_alloc::<Rg>(n, DRAWN, size),
                |res| BE::to_host_bytes(res.data()),
                |res, cols, res_col, source| {
                    module.vec_znx_add_noise(
                        cols,
                        base2k,
                        k,
                        &mut vec_znx_backend_mut::<BE, Rg>(res),
                        res_col,
                        noise,
                        source,
                    )
                },
            );
            compare_draws(
                "vec_znx_big_add_noise",
                "noise column exceeds destination allocation",
                source,
                || big_columns::<BE, Rg>(module, n, DRAWN, size, base2k, 1),
                |res| BE::to_host_bytes(DataView::data(res)),
                |res, cols, res_col, source| {
                    module.vec_znx_big_add_noise(cols, base2k, k, &mut res.to_backend_mut(), res_col, noise, source)
                },
            );
        }
    }
    for dist in [
        Distribution::TernaryFixed(n / 3),
        Distribution::BinaryFixed(n / 3),
        Distribution::TernaryProb(0.5),
        Distribution::BinaryProb(0.25),
        Distribution::BinaryBlock(n.min(8)),
        Distribution::ZERO,
    ] {
        compare_draws(
            "scalar_znx_fill_distribution",
            "scalar_znx_fill_distribution: column out of range",
            source,
            || module.scalar_znx_alloc::<Rg>(n, DRAWN),
            |res| BE::to_host_bytes(res.data()),
            |res, cols, res_col, source| {
                let mut res = scalar_znx_backend_mut::<BE, Rg>(res);
                module.scalar_znx_fill_distribution(cols, &mut res, res_col, dist, source)
            },
        );
    }
}

/// The products by a scalar, its preparation and its copy.
pub fn test_svp_columns<BE: TestBackend<Rg> + HalSvpImpl<Rg> + HalSvpImpl, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: VecZnxBigAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + SvpPPolAlloc<BE>
        + SvpPPolPrepare<BE, Rg>
        + SvpPPolCopy<BE, Rg>
        + SvpApplyDft<BE, Rg>
        + SvpApplyDftTmpBytes
        + SvpApplyDftToDft<BE, Rg>
        + SvpApplyDftToDftAssign<BE, Rg>,
{
    let (n, base2k) = (params.n, params.base2k);
    let size = 2;
    let prepared = |seed: u8| {
        let a = scalar::<BE, Rg>(module, n, base2k, seed);
        let mut res: SvpPPolOwned<BE, Rg> = module.svp_ppol_alloc(n, COLS, PrepareHint::Reuse);
        for col in 0..COLS {
            module.svp_ppol_prepare(1, &mut res.to_backend_mut(), col, &scalar_znx_backend_ref::<BE, Rg>(&a), col);
        }
        res
    };
    // A prepared scalar is read through its product with a fixed vector.
    let b = dft::<BE, Rg>(module, n, size, base2k, 2);
    let product = |a: &SvpPPolOwned<BE, Rg>| {
        let mut res = module.vec_znx_dft_alloc(n, COLS, size);
        for col in 0..COLS {
            module.svp_apply_dft_to_dft(
                1,
                &mut res.to_backend_mut(),
                col,
                &a.to_backend_ref(),
                col,
                0,
                &b.to_backend_ref(),
                col,
            );
        }
        dft_host::<BE, Rg>(module, &res)
    };

    let a = scalar::<BE, Rg>(module, n, base2k, 3);
    let a = scalar_znx_backend_ref::<BE, Rg>(&a);
    compare(
        "svp_ppol_prepare",
        EACH,
        || prepared(1),
        product,
        |res, cols, res_col, a_col| module.svp_ppol_prepare(cols, &mut res.to_backend_mut(), res_col, &a, a_col),
    );

    let a = prepared(3);
    let a = a.to_backend_ref();
    compare(
        "svp_ppol_copy",
        EACH,
        || prepared(1),
        product,
        |res, cols, res_col, a_col| module.svp_ppol_copy(cols, &mut res.to_backend_mut(), res_col, &a, a_col),
    );

    for (res_size, b_size) in SIZES {
        let fresh = || dft::<BE, Rg>(module, n, res_size, base2k, 1);
        let host = |a: &VecZnxDftOwned<BE, Rg>| dft_host::<BE, Rg>(module, a);
        let b = dft::<BE, Rg>(module, n, b_size, base2k, 2);
        let b = b.to_backend_ref();
        compare_pairs(
            "svp_apply_dft_to_dft_pairs",
            true,
            || dft_columns::<BE, Rg>(module, n, PAIR_COLS, res_size, base2k, 1),
            host,
            |res, cols, res_col, col| {
                module.svp_apply_dft_to_dft_pairs(cols, &mut res.to_backend_mut(), res_col, &a, col, &b, col)
            },
            |res, res_col, i, j| module.svp_apply_dft_to_dft(1, &mut res.to_backend_mut(), res_col, &a, j, 0, &b, i),
        );
        let b_small = small::<BE, Rg>(module, n, b_size, base2k, 2);
        let b_small = vec_znx_backend_ref::<BE, Rg>(&b_small);
        let scratch = || poisoned_arena::<BE>(module.svp_apply_dft_tmp_bytes(b_size));
        compare("svp_apply_dft", EACH, fresh, host, |res, cols, res_col, b_col| {
            module.svp_apply_dft(
                cols,
                &mut res.to_backend_mut(),
                res_col,
                &a,
                res_col,
                &b_small,
                b_col,
                &mut scratch().borrow(),
            )
        });
        // One scalar per column, read from `res_col`, then the scalar of column 1 for every column.
        for step in [1usize, 0] {
            let scalar = |res_col: usize| if step == 1 { res_col } else { 1 };
            compare("svp_apply_dft_to_dft", EACH, fresh, host, |res, cols, res_col, b_col| {
                let mut res = res.to_backend_mut();
                module.svp_apply_dft_to_dft(cols, &mut res, res_col, &a, scalar(res_col), step, &b, b_col)
            });
            compare(
                "svp_apply_dft_to_dft_assign",
                if step == 1 { EACH } else { ASSIGN },
                fresh,
                host,
                |res, cols, res_col, a_col| {
                    let a_col = if step == 1 { a_col } else { 1 };
                    module.svp_apply_dft_to_dft_assign(cols, &mut res.to_backend_mut(), res_col, &a, a_col, step)
                },
            );
        }
    }
}

/// The convolutions.
pub fn test_convolution_columns<
    BE: TestBackend<Rg> + HalCnvImpl<Rg> + HalCnvImpl + HalVecZnxBigImpl<Rg> + HalVecZnxBigImpl,
    Rg: Ring,
>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: CnvOps<BE, Rg>
        + CnvPVecAlloc<BE>
        + VecZnxBigAlloc<BE>
        + VecZnxBigFromSmall<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes,
{
    // The digits the convolution suites use: products of wider ones leave the FFT64 domain.
    let (n, base2k) = (params.n, params.base2k.min(17));
    let (a_size, b_size) = (3usize, 2usize);

    let a_small = small::<BE, Rg>(module, n, a_size, base2k, 2);
    let a_small = vec_znx_backend_ref::<BE, Rg>(&a_small);
    let b_small = small::<BE, Rg>(module, n, b_size, base2k, 3);
    let b_small = vec_znx_backend_ref::<BE, Rg>(&b_small);
    let constant = small::<BE, Rg>(module, 1, b_size, base2k, 4);
    let constant = vec_znx_backend_ref::<BE, Rg>(&constant);

    let mut a = module.cnv_pvec_left_alloc(n, COLS, a_size, PrepareHint::Reuse);
    let mut b = module.cnv_pvec_right_alloc(n, COLS, b_size, PrepareHint::Reuse);
    let mut scratch: PoisonedArena<BE> = poisoned_arena(
        module
            .cnv_pvec_left_prepare_tmp_bytes(a_size, a_size)
            .max(module.cnv_pvec_right_prepare_tmp_bytes(b_size, b_size)),
    );
    module.cnv_pvec_left_prepare(&mut a.to_backend_mut(), &a_small, &mut scratch.borrow());
    module.cnv_pvec_right_prepare(&mut b.to_backend_mut(), &b_small, &mut scratch.borrow());
    let (left, right) = (a, b);
    let (a, b) = (left.to_backend_ref(), right.to_backend_ref());

    for (res_size, offset) in [(a_size + b_size, 0usize), (a_size + b_size, 1), (2, 1)] {
        for add in [false, true] {
            let scratch = || {
                poisoned_arena::<BE>(if add {
                    module.cnv_by_const_apply_add_tmp_bytes(offset, res_size, a_size, b_size)
                } else {
                    module.cnv_by_const_apply_tmp_bytes(offset, res_size, a_size, b_size)
                })
            };
            compare(
                if add { "cnv_by_const_apply_add" } else { "cnv_by_const_apply" },
                EACH,
                || big::<BE, Rg>(module, n, res_size, base2k, 1),
                |res| BE::to_host_bytes(DataView::data(res)),
                |res, cols, res_col, a_col| {
                    let (mut res, mut scratch) = (res.to_backend_mut(), scratch());
                    let scratch = &mut scratch.borrow();
                    if add {
                        module.cnv_by_const_apply_add(cols, offset, &mut res, res_col, &a_small, a_col, &constant, 1, scratch)
                    } else {
                        module.cnv_by_const_apply(cols, offset, &mut res, res_col, &a_small, a_col, &constant, 1, scratch)
                    }
                },
            );
        }

        let fresh = || dft::<BE, Rg>(module, n, res_size, base2k, 1);
        let host = |a: &VecZnxDftOwned<BE, Rg>| dft_host::<BE, Rg>(module, a);
        for (step, galois) in [(1usize, 1i64), (1, 5), (0, 1), (0, -3)] {
            // One right operand per column, read from `res_col`, or that of column 1 for every column.
            let b_first = |res_col: usize| if step == 1 { res_col } else { 1 };
            for add in [false, true] {
                let scratch = || {
                    poisoned_arena::<BE>(if add {
                        module.cnv_apply_dft_add_tmp_bytes(offset, res_size, a_size, b_size)
                    } else {
                        module.cnv_apply_dft_tmp_bytes(offset, res_size, a_size, b_size)
                    })
                };
                compare(
                    if add { "cnv_apply_dft_add" } else { "cnv_apply_dft" },
                    EACH,
                    fresh,
                    host,
                    |res, cols, res_col, a_col| {
                        let (mut res, mut scratch, b_col) = (res.to_backend_mut(), scratch(), b_first(res_col));
                        let scratch = &mut scratch.borrow();
                        if add {
                            module.cnv_apply_dft_add(cols, offset, &mut res, res_col, &a, a_col, &b, b_col, step, galois, scratch)
                        } else {
                            module.cnv_apply_dft(cols, offset, &mut res, res_col, &a, a_col, &b, b_col, step, galois, scratch)
                        }
                    },
                );
            }
        }

        let scratch = || poisoned_arena::<BE>(module.cnv_pairwise_apply_dft_tmp_bytes(offset, res_size, a_size, b_size));
        compare_pairs(
            "cnv_pairwise_apply_dft_pairs",
            false,
            || dft_columns::<BE, Rg>(module, n, PAIR_COLS, res_size, base2k, 1),
            host,
            |res, cols, res_col, col| {
                let (mut res, mut scratch) = (res.to_backend_mut(), scratch());
                module.cnv_pairwise_apply_dft_pairs(cols, offset, &mut res, res_col, &a, &b, col, &mut scratch.borrow())
            },
            |res, res_col, i, j| {
                let (mut res, mut scratch) = (res.to_backend_mut(), scratch());
                module.cnv_pairwise_apply_dft(offset, &mut res, res_col, &a, &b, i, j, &mut scratch.borrow())
            },
        );

        // The terms read their left columns from `a_col`, each against a right column of its own.
        let terms = |a_col: usize| {
            [(0usize, 1i64), (3, 5), (1, 1)].map(|(b_col, b_galois)| CnvDftAccTerm {
                a: left.to_backend_ref(),
                a_col,
                b: right.to_backend_ref(),
                b_col,
                b_galois,
            })
        };
        let scratch = || poisoned_arena::<BE>(module.cnv_apply_dft_sum_tmp_bytes(offset, res_size, a_size, b_size));
        for count in 1..=3 {
            compare("cnv_apply_dft_sum", EACH, fresh, host, |res, cols, res_col, a_col| {
                let (mut res, mut scratch, mut terms) = (res.to_backend_mut(), scratch(), terms(a_col));
                let terms = &mut terms[..count];
                module.cnv_apply_dft_sum(cols, offset, &mut res, res_col, terms, &mut scratch.borrow());
                assert!(
                    terms.iter().all(|term| term.a_col == a_col),
                    "cnv_apply_dft_sum: the terms are not restored"
                );
            });
        }
    }
}
