//! Refusal checks shared by the reference bodies, the derived defaults and
//! backend overrides, so that every implementation refuses the same inputs.

use crate::layouts::BabyStepOperand;
use poulpy_hal::api::ModuleN;
use poulpy_hal::layouts::{
    Backend, CnvPVecLToBackendRef, CnvPVecRToBackendRef, DataView, Module, Ring, ScratchArena, VecZnxBackendMut,
    VecZnxBackendRef, VecZnxDftBackendMut, VecZnxDftBackendRef,
};

use crate::{
    Distribution,
    api::{GLWELeftOperand, GLWELeftOperandRef},
    gadget::cnv_offset_to_plaintext_shift,
    layouts::{
        Degree, GGLWEInfos, GGLWELayout, GLWEDiagonalProd, GLWEInfos, GLWELayout, GLWEPlaintextLayout, GLWEToBackendRef,
        IntPolyInfos, LWEInfos, LinearTransformation, LinearTransformationBabySteps, TorusPrecision, operand_degree,
        prepared::GGLWEPreparedBackendRef,
    },
};

/// Check the destination shared by GLWE encryption and each entry of a public key
/// before taking a mutable view of either owner.
pub(crate) fn assert_glwe_encryption_layout<BE: Backend>(
    module_n: usize,
    res: &impl GLWEInfos,
    pt_n: Option<Degree>,
    sk: &impl GLWEInfos,
) {
    assert!(res.rank() == sk.rank(), "the ciphertext rank differs from the secret's rank");
    let n = operand_degree(module_n, &[res.n(), sk.n(), pt_n.unwrap_or(res.n())]);
    poulpy_hal::layouts::check_degree::<BE>(module_n, n);
    assert!(
        poulpy_hal::sampling::valid_uniform_precision(res.base2k().as_usize(), res.k().as_usize()),
        "GLWE encryption requires base2k in 1..=62 and positive precision"
    );
    assert!(res.size() <= res.max_size(), "ciphertext precision exceeds storage");
}

/// Checks that the secret an encryption reads has been sampled, before the encryption draws or carves.
///
/// # Panics
///
/// On the `NONE` distribution.
pub(crate) fn assert_secret_set(dist: &Distribution) {
    assert!(
        *dist != Distribution::NONE,
        "glwe secret distribution is NONE (have you prepared the key?)"
    );
}

/// Checks that `key` has no row offset: `op` adds its input back at the input's
/// own place, which only an offset-free key's product matches.
///
/// # Panics
///
/// On a key with a row offset.
pub fn assert_no_row_offset<K: GGLWEInfos>(op: &str, key: &K) {
    assert_eq!(
        key.k_offset().0,
        0,
        "{op}: keys with a row offset are only taken by glwe_keyswitch and glwe_keyswitch_dft"
    );
}

/// Checks that `key` decomposes an input of precision `k` exactly: `k` is at
/// most its [`max_input_k`](crate::layouts::GGLWELayout::max_input_k). A wider
/// input is narrowed by the caller first.
///
/// # Panics
///
/// Unless `key` decomposes an input of precision `k` exactly.
pub fn assert_key_covers<K: GGLWEInfos>(op: &str, k: TorusPrecision, key: &K) {
    assert!(
        k <= key.gglwe_layout().max_input_k(),
        "{op}: the input is wider than the key's max_input_k"
    );
}

/// Asserts the operands of a key switch in the transform domain: `a` of the key's input rank and radix, `res` of its
/// output columns, one degree, and a key that covers `a`'s precision.
pub(crate) fn check_keyswitch_dft_operands<BE, M, A, Rg: Ring>(
    module: &M,
    res: &VecZnxDftBackendMut<'_, BE, Rg>,
    a: &A,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
) where
    BE: Backend,
    M: ModuleN,
    A: GLWEInfos,
{
    assert_eq!(a.rank(), key.rank_in(), "glwe_keyswitch_dft: a.rank() != key.rank_in()");
    assert_eq!(
        res.cols(),
        (key.rank_out() + 1).as_usize(),
        "glwe_keyswitch_dft: res.cols() != key.rank_out() + 1"
    );
    assert_eq!(a.base2k(), key.base2k(), "glwe_keyswitch_dft: a is not at the key radix");
    operand_degree(module.n(), &[res.n().into(), a.n(), key.n()]);
    assert_key_covers("glwe_keyswitch_dft", a.k(), key);
}

/// Check the common layouts and coverage before consulting the selected workspace query.
pub(crate) fn assert_glwe_keyswitch_dft_sum<BE: Backend, A: GLWEInfos, Rg: Ring>(
    module: &Module<BE>,
    res: &VecZnxDftBackendMut<'_, BE, Rg>,
    a: &[&A],
    keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
    scratch: &ScratchArena<'_, BE>,
    query: impl Fn(&Module<BE>, usize, &A, &GGLWELayout) -> usize,
) {
    assert!(!a.is_empty(), "glwe_keyswitch_dft_sum: no inputs");
    assert!(
        a.len() == keys.len(),
        "glwe_keyswitch_dft_sum: inputs and keys differ in length"
    );
    let layout = a[0].glwe_layout();
    let key_layout = keys[0].gglwe_layout();
    for (&input, &key) in a.iter().zip(keys) {
        check_keyswitch_dft_operands(module, res, input, key);
        assert!(
            input.glwe_layout() == layout,
            "glwe_keyswitch_dft_sum: different input layouts"
        );
        assert!(
            key.gglwe_layout() == key_layout,
            "glwe_keyswitch_dft_sum: different key layouts"
        );
    }
    // Equal logical layouts may have different capacities. Keep every limb for normalization,
    // including pending carries, and cover any capacity-dependent single-switch workspace.
    let mut need = query(module, res.size(), a[0], &key_layout);
    for &input in &a[1..] {
        if input.max_size() != a[0].max_size() {
            need = need.max(query(module, res.size(), input, &key_layout));
        }
    }
    assert!(scratch.available() >= need, "glwe_keyswitch_dft_sum: scratch below its query");
}

/// Checks a fused product and its scratch before the product is formed.
///
/// # Panics
///
/// As [`assert_gglwe_product`], and on scratch below `query`.
pub fn assert_gglwe_product_fused<BE: Backend, Rg: Ring>(
    res: &VecZnxDftBackendMut<'_, BE, Rg>,
    product_size: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    addends: &[Option<(&VecZnxDftBackendRef<'_, BE, Rg>, usize)>],
    scratch: &ScratchArena<'_, BE>,
    query: impl FnOnce() -> usize,
) {
    assert_gglwe_product("gglwe_product_fused", res, product_size, a, key, addends);
    assert!(scratch.available() >= query(), "gglwe_product_fused: scratch below its query");
}

/// Checks every operand and the supplied scratch budget of
/// [`GGLWEProductDigitsStridedImpl::gglwe_products_sum`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_products_sum).
/// Pass the query of the body that receives `scratch`.
///
/// # Panics
///
/// Panics on empty or unequal lists, an invalid product, inconsistent input sizes or key layouts,
/// or scratch below `query`.
pub fn assert_gglwe_products_sum<BE: Backend, Rg: Ring>(
    module: &Module<BE>,
    res: &VecZnxDftBackendMut<'_, BE, Rg>,
    product_size: usize,
    a: &[&VecZnxDftBackendRef<'_, BE, Rg>],
    keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
    scratch: &ScratchArena<'_, BE>,
    query: impl FnOnce(&Module<BE>, usize, usize, usize, &GGLWELayout) -> usize,
) {
    assert!(!a.is_empty(), "gglwe_products_sum: no terms");
    assert!(a.len() == keys.len(), "gglwe_products_sum: inputs and keys differ in length");
    let layout = keys[0].gglwe_layout();
    for (&input, &key) in a.iter().zip(keys) {
        assert_gglwe_product("gglwe_products_sum", res, product_size, input, key, &[]);
        assert!(input.size() == a[0].size(), "gglwe_products_sum: different input sizes");
        assert!(key.gglwe_layout() == layout, "gglwe_products_sum: different key layouts");
    }
    let need = query(module, res.size(), product_size, a[0].size(), &layout);
    assert!(scratch.available() >= need, "gglwe_products_sum: scratch below its query");
}

/// The checks of [`glwe_linear_transformation_eval_into_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_linear_transformation_eval_into_reference), run before it reads a key or writes `res`.
pub fn assert_linear_transformation_into<BE, P, L: BabyStepOperand<BE, Rg>, Rg: Ring>(
    lhs: &LinearTransformationBabySteps<BE, Rg, L>,
    rhs: &LinearTransformation<P>,
) where
    BE: Backend,
    P: GLWEDiagonalProd<BE, Rg>,
{
    assert_linear_transformation_giant_steps(&[lhs], &[rhs]);
}

/// The checks of [`glwe_linear_transformation_eval_sum_into_reference`](crate::reference::linear_transformation::GLWELinearTransformationReference::glwe_linear_transformation_eval_sum_into_reference), run before it reads a key or writes `res`.
pub fn assert_linear_transformation_sum<BE, P, L: BabyStepOperand<BE, Rg>, Rg: Ring>(
    babies: &[&LinearTransformationBabySteps<BE, Rg, L>],
    lts: &[&LinearTransformation<P>],
) where
    BE: Backend,
    P: GLWEDiagonalProd<BE, Rg>,
{
    assert_eq!(
        babies.len(),
        lts.len(),
        "linear transformation sum: babies and lts differ in length"
    );
    let (&lhs, &rhs) = (babies.first().expect("linear transformation sum has no terms"), &lts[0]);
    // First, so that a later term's cache holds the baby steps its schedule reads before its layout is read.
    assert_linear_transformation_giant_steps(babies, lts);
    let diagonals = |lt: &LinearTransformation<P>| {
        lt.first_diagonal_plaintext()
            .map(|d| (d.glwe_layout(), d.max_size(), GLWEDiagonalProd::log_scale(d)))
    };
    for (t, (&l, &r)) in babies.iter().zip(lts).enumerate().skip(1) {
        assert!(
            r.giant_steps
                .iter()
                .map(|gs| gs.galois)
                .eq(rhs.giant_steps.iter().map(|gs| gs.galois)),
            "summed linear transformation {t} does not share the first one's giant schedule"
        );
        assert!(
            diagonals(r) == diagonals(rhs),
            "summed linear transformation {t} does not share the first one's diagonal layout, width and scale"
        );
        assert!(
            (l.size(), l.cols()) == (lhs.size(), lhs.cols()),
            "summed linear transformation {t} does not share the first one's source layout"
        );
    }
}

/// Checks the giant steps of every term. Only the first diagonal of a giant step is checked for width: every diagonal
/// of a transform shares one width, scale and prepared degree, its degree raised to `MIN_DEGREE`, as the encoder
/// produces them. Reads no cache layout, so an empty cache
/// fails on its first missing baby step.
///
/// # Panics
///
/// Unless the first term has a giant step, and every giant step of every term has a diagonal as wide as its
/// transform's first diagonal, diagonals of the first one's degree at the floor `BE::MIN_DEGREE`, and reads only baby
/// steps its term's cache holds.
fn assert_linear_transformation_giant_steps<BE, P, L: BabyStepOperand<BE, Rg>, Rg: Ring>(
    babies: &[&LinearTransformationBabySteps<BE, Rg, L>],
    lts: &[&LinearTransformation<P>],
) where
    BE: Backend,
    P: LWEInfos,
{
    assert!(
        !lts[0].giant_steps.is_empty(),
        "linear transformation has no non-empty giant steps"
    );
    let prepared_degree = |n: Degree| n.as_usize().max(BE::MIN_DEGREE);
    for (t, (&lhs, &lt)) in babies.iter().zip(lts).enumerate() {
        let width = lt.first_diagonal_plaintext().map(|d| d.max_size());
        let degree = lt.first_diagonal_plaintext().map(|d| prepared_degree(d.n()));
        for (g, gs) in lt.giant_steps.iter().enumerate() {
            let first = gs
                .diagonals
                .first()
                .unwrap_or_else(|| panic!("giant step {g} of linear transformation {t} has no diagonals"));
            assert!(
                Some(first.plaintext.max_size()) == width,
                "giant step {g} of linear transformation {t} is not as wide as the first diagonal"
            );
            for d in &gs.diagonals {
                assert!(
                    lhs.contains_baby_galois(d.baby_galois),
                    "missing prepared baby step of Galois element {} of linear transformation {t}",
                    d.baby_galois
                );
                assert!(
                    Some(prepared_degree(d.plaintext.n())) == degree,
                    "giant step {g} of linear transformation {t} has a diagonal of another prepared degree"
                );
            }
        }
    }
}

/// Checks a gadget product `op` takes into the first `product_size` limbs of `res`, from `a` by
/// `key`, with `addends` on its first columns, as
/// [`GGLWEProductDigitsStridedImpl::gglwe_product_fused`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_product_fused)
/// takes it.
///
/// # Panics
///
/// On more addends than output columns, a product wider than `res`, operands or addends of
/// another degree, operand columns other than the key's or an inaccessible addend column.
pub fn assert_gglwe_product<BE: Backend, Rg: Ring>(
    op: &str,
    res: &VecZnxDftBackendMut<'_, BE, Rg>,
    product_size: usize,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    addends: &[Option<(&VecZnxDftBackendRef<'_, BE, Rg>, usize)>],
) {
    assert!(addends.len() <= res.cols(), "{op}: more addends than output columns");
    assert!(product_size <= res.size(), "{op}: product wider than its destination");
    assert!(
        a.n() == res.n() && key.n().as_usize() == res.n(),
        "{op}: operands of different degrees"
    );
    assert!(
        a.cols() == key.rank_in().as_usize() && res.cols() == key.rank_out().as_usize() + 1,
        "{op}: operand columns differ from the key's"
    );
    for (addend, col) in addends.iter().flatten() {
        assert!(
            addend.n() == res.n() && *col < addend.cols(),
            "{op}: an addend of another degree or column"
        );
        // The inverse may write the product into caller storage before adding these columns.
        if addend.size() != 0 {
            assert!(
                BE::len_bytes_ref(addend.data()) >= BE::vec_znx_dft_bytes_of(addend.n(), addend.cols(), addend.size()),
                "{op}: addend exceeds the backing buffer"
            );
        }
    }
}

/// Checks a gadget product `op` takes into `res_dft`, then inverse transforms and normalizes
/// into `res` with `body` on column 0, as
/// [`GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize)
/// takes it: the checks of [`assert_gglwe_product`] on the product, then the destination and
/// the body.
///
/// # Panics
///
/// As [`assert_gglwe_product`], and on a destination of another degree or with fewer columns
/// than the product, or a body of another degree or with an inaccessible column.
pub fn assert_gglwe_product_idft_normalize<BE: Backend, Rg: Ring>(
    op: &str,
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_dft: &VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    addends: &[Option<(&VecZnxDftBackendRef<'_, BE, Rg>, usize)>],
    body: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
) {
    assert_gglwe_product(op, res_dft, res_dft.size(), a, key, addends);
    assert!(
        res.n() == res_dft.n() && res.cols() >= res_dft.cols(),
        "{op}: the destination differs from the product in degree or columns"
    );
    if let Some((body, col)) = body {
        assert!(
            body.n() == res.n() && col < body.cols(),
            "{op}: a body of another degree or column"
        );
        BE::check_znx_column::<BE::ZnxWord>(body.data(), body.shape(), col);
    }
}

/// The refusals of
/// [`GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize_automorphism`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_product_idft_normalize_automorphism),
/// which its default body and every override run first.
///
/// # Panics
///
/// As [`assert_gglwe_product_idft_normalize`], and on an even `p`.
pub fn assert_gglwe_product_idft_normalize_automorphism<BE: Backend, Rg: Ring>(
    p: i64,
    res: &VecZnxBackendMut<'_, BE, Rg>,
    res_dft: &VecZnxDftBackendMut<'_, BE, Rg>,
    a: &VecZnxDftBackendRef<'_, BE, Rg>,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    body: Option<(&VecZnxBackendRef<'_, BE, Rg>, usize)>,
) {
    const OP: &str = "gglwe_product_idft_normalize_automorphism";
    assert_gglwe_product_idft_normalize(OP, res, res_dft, a, key, &[], body);
    assert!(p & 1 == 1, "{OP}: p must be odd");
}

/// Checks a key switch `op` takes of the first `source_size` limbs of the transform-domain
/// `source` into `res` over `output_size` limbs, as
/// [`GGLWEProductDigitsStridedImpl::gglwe_products_from_dft`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_products_from_dft)
/// takes each source.
///
/// # Panics
///
/// On a source of another degree or column count than `res`, more limbs than it holds, a
/// base2k other than the key's, a product wider than `res`, columns other than the key's or a
/// key with a row offset.
pub fn assert_gglwe_product_from_dft<BE: Backend, Rg: Ring>(
    op: &str,
    res: &VecZnxDftBackendMut<'_, BE, Rg>,
    source: &VecZnxDftBackendMut<'_, BE, Rg>,
    source_size: usize,
    source_base2k: usize,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    output_size: usize,
) {
    assert!(
        source.cols() == res.cols() && source.n() == res.n(),
        "{op}: a source differs from its destination in degree or columns"
    );
    assert!(source_size <= source.size(), "{op}: more source limbs than it holds");
    assert!(
        source_base2k == key.base2k().as_usize(),
        "{op}: the source's base2k differs from the key's"
    );
    assert!(
        output_size.min(key.size()) <= res.size(),
        "{op}: product wider than its destination"
    );
    assert!(
        key.n().as_usize() == res.n()
            && key.rank_in().as_usize() + 1 == res.cols()
            && key.rank_out().as_usize() + 1 == res.cols(),
        "{op}: operand columns differ from the key's"
    );
    assert_no_row_offset(op, key);
}

/// The refusals of
/// [`GGLWEProductDigitsStridedImpl::gglwe_gadget_operands_from_dft`](crate::oep::GGLWEProductDigitsStridedImpl::gglwe_gadget_operands_from_dft)
/// but the one of its scratch, which its default body and every override run first.
///
/// # Panics
///
/// On slices of different lengths, a source base2k other than the key's, or an operand of another degree than its
/// source, other columns than its mask or fewer limbs than the key reads.
pub fn assert_gglwe_gadget_operands_from_dft<BE: Backend, K: GGLWEInfos, Rg: Ring>(
    res: &[VecZnxDftBackendMut<'_, BE, Rg>],
    a: &[VecZnxDftBackendMut<'_, BE, Rg>],
    a_base2k: usize,
    key_infos: &K,
    output_size: usize,
) {
    const OP: &str = "gglwe_gadget_operands_from_dft";
    assert!(res.len() == a.len(), "{OP}: items of different lengths");
    assert!(
        a_base2k == key_infos.base2k().as_usize(),
        "{OP}: the sources' base2k differs from the key's"
    );
    for (res, a) in res.iter().zip(a) {
        assert!(
            res.n() == a.n() && res.cols() + 1 == a.cols(),
            "{OP}: an operand differs from its source in degree or columns"
        );
        assert!(
            res.size() >= crate::gadget::gglwe_gadget_dft_operand_size(key_infos, a.size(), output_size),
            "{OP}: operand narrower than the digits"
        );
    }
}

/// The refusals of [`GLWEMulPlain::glwe_mul_plain_sum`](crate::api::GLWEMulPlain::glwe_mul_plain_sum), which the
/// reference and every override run first.
///
/// # Panics
///
/// If the slices are empty or of different lengths, or, naming the term, for a plaintext of another degree or radix
/// or encoded past its allocation, a prepared left operand meeting a constant, or a left operand of
/// another degree, rank, columns or radix.
pub fn assert_glwe_mul_plain_sum<BE, R, A, B, Rg: Ring>(module: &Module<BE>, res: &R, a: &[&A], b: &[&B], offsets: &[usize])
where
    BE: Backend,
    R: GLWEInfos,
    A: GLWELeftOperandRef<BE, Rg>,
    B: IntPolyInfos + GLWEInfos,
{
    let (n, base2k) = (operand_degree(module.n(), &[res.n()]), res.base2k());
    assert!(
        !a.is_empty() && a.len() == b.len() && a.len() == offsets.len(),
        "glwe_mul_plain_sum: empty slices or slices of different lengths"
    );
    for (t, (a, b)) in a.iter().zip(b).enumerate() {
        let b_n = b.n().as_usize();
        assert!(
            b_n.is_power_of_two() && n.is_multiple_of(b_n) && b.base2k() == base2k,
            "glwe_mul_plain_sum: term {t}: a plaintext of another degree or radix"
        );
        assert!(
            b.encoded_k() <= b.max_k(),
            "glwe_mul_plain_sum: term {t}: a plaintext encoded past its allocation"
        );
        match a.to_left_operand() {
            GLWELeftOperand::Ciphertext(a) => assert!(
                a.n() == res.n() && a.rank() == res.rank() && a.base2k() == base2k,
                "glwe_mul_plain_sum: term {t}: a ciphertext of another degree, rank or radix"
            ),
            GLWELeftOperand::Prepared(a) => {
                assert!(
                    b_n != 1,
                    "glwe_mul_plain_sum: term {t}: a prepared left operand meets a constant"
                );
                assert!(
                    a.n() == n && a.cols() == res.rank().as_usize() + 1,
                    "glwe_mul_plain_sum: term {t}: a prepared left operand of another degree or columns"
                );
            }
        }
    }
}

/// The refusals of [`GLWEMulMonomialSum::glwe_mul_monomial_sum`](crate::api::GLWEMulMonomialSum::glwe_mul_monomial_sum),
/// which its default body and every override run first.
///
/// # Panics
///
/// If the slices differ in length, the term count is outside `1..=MAX_MONOMIAL_SUM_TERMS`, a coefficient has degree
/// other than 1, or [`assert_glwe_mul_plain_sum`] refuses a term.
pub fn assert_glwe_mul_monomial_sum<BE, R, A, B>(module: &Module<BE>, res: &R, a: &A, exponents: &[usize], b: &[&B])
where
    BE: Backend,
    R: GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
    B: IntPolyInfos + GLWEInfos,
{
    assert!(
        !b.is_empty() && exponents.len() == b.len(),
        "glwe_mul_monomial_sum: empty slices or slices of different lengths"
    );
    assert!(
        b.len() <= crate::MAX_MONOMIAL_SUM_TERMS,
        "glwe_mul_monomial_sum: too many terms"
    );
    for (t, b) in b.iter().enumerate() {
        assert!(
            b.n().as_usize() == 1,
            "glwe_mul_monomial_sum: coefficient {t} is no plaintext of degree 1"
        );
        assert_glwe_mul_plain_sum::<BE, _, _, _, poulpy_hal::layouts::Standard>(module, res, &[a], &[*b], &[0]);
    }
}

/// The refusals of [`GLWEMulPreparedPlainSum`](crate::api::GLWEMulPreparedPlainSum), `op` naming the operation, for a
/// result of degree `n` and `cols` columns, which the reference and every override run first.
///
/// # Panics
///
/// If `a` is empty or `b` or `galois` is not as long, for an even Galois element, or for an `a[t]` or a `b[t]` of
/// another shape than the call states.
#[allow(clippy::too_many_arguments)]
pub fn assert_glwe_mul_prepared_plain_sum<BE, AP, BP, Rg: Ring>(
    op: &str,
    n: usize,
    cols: usize,
    a: &[&AP],
    a_size: usize,
    b: &[&BP],
    b_size: usize,
    galois: &[i64],
) where
    BE: Backend,
    AP: CnvPVecLToBackendRef<BE, Rg>,
    BP: CnvPVecRToBackendRef<BE, Rg>,
{
    assert!(
        !a.is_empty() && b.len() == a.len() && galois.len() == a.len(),
        "{op}: a must be non-empty, and b and galois as long"
    );
    assert!(galois.iter().all(|&g| g & 1 == 1), "{op}: every Galois element must be odd");
    assert!(
        a.iter()
            .map(|ap| ap.to_backend_ref())
            .all(|ap| (ap.n(), ap.cols(), ap.size()) == (n, cols, a_size)),
        "{op}: every a[t] must be of the degree of res, with rank + 1 columns of a_size limbs"
    );
    assert!(
        b.iter().map(|bp| bp.to_backend_ref()).all(|bp| {
            bp.cols() == 1
                && bp.size() == b_size
                && bp.n().is_power_of_two()
                && bp.n() >= BE::MIN_DEGREE
                && n.is_multiple_of(bp.n())
        }),
        "{op}: every b[t] must be one column of b_size limbs, of a degree dividing that of res"
    );
}

/// The sizing of a [`GLWEMulPlain::glwe_mul_plain_sum`](crate::api::GLWEMulPlain::glwe_mul_plain_sum) call that
/// [`assert_glwe_mul_plain_sum`] accepts: the left operand of largest `k` and the plaintext of largest degree and `k`,
/// at the limbs the sum reads, which its query takes, and the limbs of its accumulator.
pub fn glwe_mul_plain_sum_layouts<BE, R, A, B, Rg: Ring>(
    res: &R,
    a: &[&A],
    b: &[&B],
    offsets: &[usize],
) -> (GLWELayout, GLWEPlaintextLayout, usize)
where
    BE: Backend,
    R: GLWEInfos,
    A: GLWELeftOperandRef<BE, Rg>,
    B: IntPolyInfos + GLWEInfos,
{
    let base2k = res.base2k();
    let (mut a_size, mut b_n_max, mut b_size, mut acc_size) = (0, 1, 0, res.size());
    for ((a, b), &offset) in a.iter().zip(b).zip(offsets) {
        let size = match a.to_left_operand() {
            GLWELeftOperand::Ciphertext(a) => a.size(),
            GLWELeftOperand::Prepared(a) => a.size(),
        };
        let limbs = b.encoded_k().as_usize().div_ceil(base2k.as_usize());
        let (shift, cnv_offset) = cnv_offset_to_plaintext_shift(offset, base2k.as_usize());
        acc_size = acc_size.max((size + limbs + usize::from(shift != 0) - 1).saturating_sub(cnv_offset));
        (a_size, b_n_max, b_size) = (a_size.max(size), b_n_max.max(b.n().as_usize()), b_size.max(limbs));
    }
    let k = |size: usize| TorusPrecision::from(size * base2k.as_usize());
    (
        GLWELayout {
            n: res.n(),
            base2k,
            k: k(a_size),
            rank: res.rank(),
        },
        GLWEPlaintextLayout {
            n: b_n_max.into(),
            base2k,
            k: k(b_size),
        },
        acc_size,
    )
}
