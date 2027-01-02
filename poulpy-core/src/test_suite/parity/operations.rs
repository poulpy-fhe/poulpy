//! Keyless GLWE operation parity.
//!
//! These take no prepared key, so each test is fill, upload, run on both,
//! compare.

use poulpy_hal::{
    api::{
        CnvOps, CnvPVecAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAutomorphism, VecZnxDftAlloc, VecZnxIdftNormalize,
        VecZnxIdftNormalizeTmpBytes,
    },
    layouts::{
        Backend, CnvPVecLToBackendRef, CnvPVecRToBackendRef, ConjugateInvariant, HostDataMut, Module, Ring, ScratchOwned,
        Standard, VecZnxDftToBackendMut, ZnxView, ZnxViewMut,
    },
    source::Source,
    test_suite::{TestParams, vec_znx_backend_mut, vec_znx_backend_ref},
};

use crate::{
    GGSWRotate, GLWEAdd, GLWEBytesOf, GLWECIEmbed, GLWECITrace, GLWECopy, GLWEFill, GLWEMulMonomialSum, GLWEMulPlain,
    GLWEMulPreparedPlainSum, GLWEMulXpMinusOne, GLWENegate, GLWENormalize, GLWEPreparedTensoring, GLWERotate, GLWEShift, GLWESub,
    GLWESwitchDegree, GLWETensoring, GLWEZero,
    api::TransferInto,
    gadget::cnv_offset_to_limb_offset,
    glwe_left_operand_prepare, glwe_left_operand_prepare_tmp_bytes, glwe_right_operand_prepare,
    glwe_right_operand_prepare_tmp_bytes,
    layouts::{
        Base2K, Degree, GGSWAlloc, GGSWAtViewMut, GLWEAlloc, GLWEInfos, GLWELayout, GLWEPlaintextAlloc, GLWEPlaintextLayout,
        GLWETensorAlloc, GLWEToBackendMut, LWEInfos, ModuleCoreAlloc, Rank, SetK, TorusPrecision,
    },
    test_suite::{
        assert_refuses_before_scratch,
        decryption::panic_message,
        parity::{ParityBackend, ParityShapes, poisoned_scratch, ref_glwe, unnormalized_twin, wide_twin},
        prepare_hints,
        refusal::glwe_state,
    },
};

/// Layouts swept by the keyless operation tests.
fn layouts(n: u32, base2k: usize, shapes: &ParityShapes) -> Vec<GLWELayout> {
    let mut out = Vec::new();
    for &rank in &shapes.ranks {
        let rank = rank as u32;
        for k in [1usize, base2k - 1, base2k, base2k + 1, 2 * base2k, 5 * base2k - 1] {
            out.push(GLWELayout {
                n: Degree(n),
                base2k: Base2K(base2k as u32),
                k: TorusPrecision(k as u32),
                rank: Rank(rank),
            });
        }
    }
    out
}

/// An operand of [`compare_operands`]: `spare` limbs are allocated past its precision, zero under the canonical flag.
/// Without the flag every limb holds arbitrary digits. A precision of zero gives an operand without a limb.
#[derive(Clone, Copy, Debug)]
struct Operand {
    infos: GLWELayout,
    spare: usize,
    canonical: bool,
}

impl Operand {
    fn exact(infos: GLWELayout) -> Self {
        Self {
            infos,
            spare: 0,
            canonical: true,
        }
    }

    /// A zero ciphertext in the allocation of the operand, at its precision.
    fn alloc<BE, Rg: Ring>(&self, module: &Module<BE>) -> crate::layouts::BackendGLWE<BE, Rg>
    where
        BE: ParityBackend<Rg>,
    {
        let base2k = self.infos.base2k.as_usize();
        let mut glwe = module.glwe_alloc_from_infos(&GLWELayout {
            k: ((self.infos.size() + self.spare) * base2k).into(),
            ..self.infos
        });
        glwe.set_k(self.infos.k);
        glwe
    }

    fn fill<BE, Rg: Ring>(&self, module: &Module<BE>, source: &mut Source) -> crate::layouts::BackendGLWE<BE, Rg>
    where
        BE: ParityBackend<Rg>,
        BE::OwnedBuf: HostDataMut,
    {
        let mut glwe = self.alloc(module);
        if self.infos.k.as_usize() == 0 {
            return glwe;
        }
        let live = ref_glwe(module, &self.infos, source);
        for col in 0..glwe.data.cols() {
            for limb in 0..live.size() {
                glwe.data.at_mut(col, limb).copy_from_slice(live.data.at(col, limb));
            }
        }
        if !self.canonical {
            let full = GLWELayout {
                k: (glwe.data.size() * self.infos.base2k.as_usize()).into(),
                ..self.infos
            };
            glwe.data = ref_glwe(module, &full, source).data;
            glwe.data.raw_mut().iter_mut().for_each(|digit| *digit *= 3);
        }
        glwe.set_canonical(self.canonical);
        glwe.noise = live.noise.clone();
        glwe
    }
}

/// Runs `op` on both backends over uniform inputs and compares the results: over the swept layouts, then over
/// allocations past the precision, canonical and flag-clear.
///
/// `op` receives `(module, res, a, b, scratch)`; tests that need only one
/// operand ignore `b`.
#[allow(clippy::too_many_arguments)]
fn compare<BR, BT, FR, FT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    label: &str,
    seed: u8,
    tmp_bytes: (usize, usize),
    op_ref: FR,
    op_test: FT,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: ModuleCoreAlloc<OwnedBuf = BR::OwnedBuf, ZnxWord = i64>,
    Module<BT>: ModuleCoreAlloc<OwnedBuf = BT::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
    FR: Fn(
        &Module<BR>,
        &mut crate::layouts::BackendGLWE<BR, Rg>,
        &crate::layouts::BackendGLWE<BR, Rg>,
        &crate::layouts::BackendGLWE<BR, Rg>,
        &mut crate::test_suite::PoisonedScratch<BR>,
    ),
    FT: Fn(
        &Module<BT>,
        &mut crate::layouts::BackendGLWE<BT, Rg>,
        &crate::layouts::BackendGLWE<BT, Rg>,
        &crate::layouts::BackendGLWE<BT, Rg>,
        &mut crate::test_suite::PoisonedScratch<BT>,
    ),
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());

    let mut source = module_ref.source([seed; 32]);
    let layouts = layouts(params.n as u32, params.base2k, shapes);
    let mut run = |res, a| {
        compare_operands(
            module_ref,
            module_test,
            label,
            &mut source,
            tmp_bytes,
            [res, a, a],
            &op_ref,
            &op_test,
        )
    };

    for &a in &layouts {
        for &res in layouts.iter().filter(|res| res.rank == a.rank) {
            run(Operand::exact(res), Operand::exact(a));
            if a.k.as_usize() >= 2 * params.base2k && res.k.as_usize() >= 2 * params.base2k {
                for canonical in [true, false] {
                    let wide = |infos, spare| Operand { infos, spare, canonical };
                    run(wide(res, 2), wide(a, 1));
                }
            }
        }
    }
}

/// Runs `op` on both backends on the operands `[res, a, b]`, and compares the results and the read-only operands.
#[allow(clippy::too_many_arguments)]
fn compare_operands<BR, BT, FR, FT, Rg: Ring>(
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    label: &str,
    source: &mut Source,
    tmp_bytes: (usize, usize),
    operands: [Operand; 3],
    op_ref: FR,
    op_test: FT,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: ModuleCoreAlloc<OwnedBuf = BR::OwnedBuf, ZnxWord = i64>,
    Module<BT>: ModuleCoreAlloc<OwnedBuf = BT::OwnedBuf, ZnxWord = i64>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
    FR: Fn(
        &Module<BR>,
        &mut crate::layouts::BackendGLWE<BR, Rg>,
        &crate::layouts::BackendGLWE<BR, Rg>,
        &crate::layouts::BackendGLWE<BR, Rg>,
        &mut crate::test_suite::PoisonedScratch<BR>,
    ),
    FT: Fn(
        &Module<BT>,
        &mut crate::layouts::BackendGLWE<BT, Rg>,
        &crate::layouts::BackendGLWE<BT, Rg>,
        &crate::layouts::BackendGLWE<BT, Rg>,
        &mut crate::test_suite::PoisonedScratch<BT>,
    ),
{
    let [mut res_ref, mut a_ref, b_ref] = operands.map(|operand| operand.fill(module_ref, source));
    if label.starts_with("glwe_normalize") {
        for glwe in [&mut res_ref, &mut a_ref] {
            glwe.data.raw_mut().iter_mut().for_each(|digit| *digit *= 3);
        }
    }
    let [mut res_test, mut a_test, mut b_test] = operands.map(|operand| operand.alloc(module_test));
    res_ref.transfer_into(&mut res_test);
    a_ref.transfer_into(&mut a_test);
    b_ref.transfer_into(&mut b_test);

    let mut scratch_ref = poisoned_scratch::<BR>(tmp_bytes.0);
    let mut scratch_test = poisoned_scratch::<BT>(tmp_bytes.1);

    op_ref(module_ref, &mut res_ref, &a_ref, &b_ref, &mut scratch_ref);
    op_test(module_test, &mut res_test, &a_test, &b_test, &mut scratch_test);

    let [res, a, b] = operands;
    if label == "glwe_copy" {
        let expected = if res.infos.k >= a.infos.k { a_ref.noise() } else { None };
        let expected = expected.map(|noise| noise.with_rank(res.infos.rank.as_usize()));
        assert_eq!(res_ref.noise(), expected);
        assert_eq!(res_test.noise(), expected);
        // Copies keep the tag; every other operation must clear it.
        res_ref.noise = None;
        res_test.noise = None;
    }
    let mut have = res.alloc(module_ref);
    res_test.transfer_into(&mut have);
    assert_glwe_eq!(res_ref, have, "{label}: {operands:?}");
    for (operand, want, test) in [(a, &a_ref, &a_test), (b, &b_ref, &b_test)] {
        let mut have = operand.alloc(module_ref);
        test.transfer_into(&mut have);
        assert_eq!(want, &have, "{label} wrote to a source: {operands:?}");
    }
}

/// The operations between a ciphertext and an operand of a lower rank, a plaintext first, or without a limb, agree with
/// the selected comparison backend: the operand joins the columns and the limbs it has.
pub fn test_glwe_lower_rank_operand_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEAdd<BR, Rg> + GLWESub<BR, Rg> + GLWECopy<BR, Rg> + GLWEShift<BR, Rg>,
    Module<BT>: GLWEAdd<BT, Rg> + GLWESub<BT, Rg> + GLWECopy<BT, Rg> + GLWEShift<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    let base2k = params.base2k;
    let mut source = module_ref.source([83; 32]);
    macro_rules! check {
        ($label:literal, $operands:expr, |$m:ident, $res:ident, $a:ident, $b:tt, $s:tt| $op:expr) => {
            compare_operands(
                module_ref,
                module_test,
                $label,
                &mut source,
                (0, 0),
                $operands,
                |$m, $res, $a, $b, _| {
                    let $s = |bytes| poisoned_scratch::<BR>(bytes);
                    $op
                },
                |$m, $res, $a, $b, _| {
                    let $s = |bytes| poisoned_scratch::<BT>(bytes);
                    $op
                },
            )
        };
    }
    for &rank in &shapes.ranks {
        let operand = |rank: usize, k: usize| {
            Operand::exact(GLWELayout {
                n: params.n.into(),
                base2k: base2k.into(),
                k: k.into(),
                rank: rank.into(),
            })
        };
        let res = operand(rank, 3 * base2k - 1);
        let ct = operand(rank, 2 * base2k);
        for low in 0..rank {
            for k in [0, base2k - 1, 4 * base2k + 1] {
                let low_operand = operand(low, k);
                check!("glwe_add_assign", [res, low_operand, ct], |m, r, a, _, _| m
                    .glwe_add_assign(r, a));
                for shift in [3, base2k + 1] {
                    check!("glwe_lsh_add", [res, low_operand, ct], |m, r, a, _, s| {
                        m.glwe_lsh_add(r, a, shift, &mut s(m.glwe_shift_tmp_bytes(r.max_size())).borrow())
                    });
                    check!("glwe_lsh_sub", [res, low_operand, ct], |m, r, a, _, s| {
                        m.glwe_lsh_sub(r, a, shift, &mut s(m.glwe_shift_tmp_bytes(r.max_size())).borrow())
                    });
                }
                if low == 0 {
                    check!("glwe_add_into", [res, low_operand, ct], |m, r, a, b, _| m
                        .glwe_add_into(r, a, b));
                    check!("glwe_add_into", [res, low_operand, ct], |m, r, a, b, _| m
                        .glwe_add_into(r, b, a));
                    check!("glwe_sub", [res, low_operand, ct], |m, r, a, b, _| m.glwe_sub(r, a, b));
                    check!("glwe_sub", [res, low_operand, ct], |m, r, a, b, _| m.glwe_sub(r, b, a));
                    check!("glwe_sub_assign", [res, low_operand, ct], |m, r, a, _, _| m
                        .glwe_sub_assign(r, a));
                    check!("glwe_copy", [res, low_operand, ct], |m, r, a, _, s| {
                        m.glwe_copy(r, a, &mut s(m.glwe_copy_tmp_bytes(r, a)).borrow())
                    });
                }
            }
        }
        // A ciphertext without a limb.
        let none = operand(rank, 0);
        check!("glwe_add_into", [res, none, ct], |m, r, a, b, _| m.glwe_add_into(r, a, b));
        check!("glwe_sub", [res, none, ct], |m, r, a, b, _| m.glwe_sub(r, a, b));
        check!("glwe_sub_assign", [res, none, ct], |m, r, a, _, _| m.glwe_sub_assign(r, a));
        check!("glwe_copy", [res, none, ct], |m, r, a, _, s| {
            m.glwe_copy(r, a, &mut s(m.glwe_copy_tmp_bytes(r, a)).borrow())
        });
        check!("glwe_lsh", [res, none, ct], |m, r, a, _, s| {
            m.glwe_lsh(r, a, 3, &mut s(m.glwe_shift_tmp_bytes(r.max_size())).borrow())
        });
    }
}

/// Both backends refuse, in the same words and with the destination untouched, operands of another degree, radix or rank
/// and, each at its own query, a scratch one byte short.
pub fn test_glwe_operation_refusals_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    _shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>:
        GLWEAdd<BR, Rg> + GLWESub<BR, Rg> + GLWENegate<BR, Rg> + GLWECopy<BR, Rg> + GLWEShift<BR, Rg> + GLWENormalize<BR, Rg>,
    Module<BT>:
        GLWEAdd<BT, Rg> + GLWESub<BT, Rg> + GLWENegate<BT, Rg> + GLWECopy<BT, Rg> + GLWEShift<BT, Rg> + GLWENormalize<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    let base2k = params.base2k;
    let mut source = module_ref.source([97; 32]);
    let base = GLWELayout {
        n: params.n.into(),
        base2k: base2k.into(),
        k: (3 * base2k - 1).into(),
        rank: Rank(1),
    };
    let degree = GLWELayout {
        n: (params.n / 2).into(),
        ..base
    };
    let radix = GLWELayout {
        base2k: (base2k - 1).into(),
        k: (3 * (base2k - 1)).into(),
        ..base
    };
    let rank = GLWELayout { rank: Rank(2), ..base };

    // `short` takes a byte from the scratch of an operation that has a query.
    macro_rules! refuse {
        ($a:expr, $short:expr, $query:expr, |$m:ident, $r:ident, $o:ident, $s:ident| $op:expr) => {{
            let mut messages = Vec::new();
            macro_rules! side {
                ($BE:ty, $module:expr, $res:expr, $source:expr) => {{
                    let (module, mut res, a) = ($module, $res, $source);
                    let query: usize = $query(
                        module.glwe_shift_tmp_bytes(res.max_size()),
                        module.glwe_normalize_tmp_bytes(),
                    );
                    if !$short || query != 0 {
                        let before = glwe_state::<$BE, Rg>(&res).0;
                        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let mut scratch = poisoned_scratch::<$BE>(query - $short as usize);
                            let ($m, $r, $o, $s) = (module, &mut res, &a, &mut scratch.borrow());
                            $op
                        }))
                        .expect_err(concat!("accepted: ", stringify!($op)));
                        assert!(
                            before == glwe_state::<$BE, Rg>(&res).0,
                            "a refused call wrote into its destination: {}",
                            stringify!($op)
                        );
                        messages.push(panic_message(&*refused).to_owned());
                    }
                }};
            }
            let a_operand = Operand::exact($a);
            let res_ref = Operand::exact(base).fill::<BR, Rg>(module_ref, &mut source);
            let a_ref = a_operand.fill::<BR, Rg>(module_ref, &mut source);
            let mut res_test = Operand::exact(base).alloc::<BT, Rg>(module_test);
            let mut a_test = a_operand.alloc::<BT, Rg>(module_test);
            res_ref.transfer_into(&mut res_test);
            a_ref.transfer_into(&mut a_test);
            side!(BR, module_ref, res_ref, a_ref);
            side!(BT, module_test, res_test, a_test);
            if !$short {
                assert_eq!(messages[0], messages[1], "{}", stringify!($op));
            }
        }};
    }
    let shift = |shift: usize, _: usize| shift;
    let normalize = |_: usize, normalize: usize| normalize;
    for a in [degree, radix, rank] {
        refuse!(a, false, normalize, |m, r, a, _s| m.glwe_add_into(r, a, a));
        refuse!(a, false, normalize, |m, r, a, _s| m.glwe_add_assign(r, a));
        refuse!(a, false, normalize, |m, r, a, _s| m.glwe_sub(r, a, a));
        refuse!(a, false, normalize, |m, r, a, _s| m.glwe_sub_assign(r, a));
        refuse!(a, false, shift, |m, r, a, s| m.glwe_lsh(r, a, 3, s));
        refuse!(a, false, shift, |m, r, a, s| m.glwe_lsh_add(r, a, 3, s));
        refuse!(a, false, shift, |m, r, a, s| m.glwe_lsh_sub(r, a, 3, s));
    }
    for a in [degree, rank] {
        refuse!(a, false, normalize, |m, r, a, _s| m.glwe_negate(r, a));
        refuse!(a, false, normalize, |m, r, a, s| m.glwe_copy(r, a, s));
        refuse!(a, false, normalize, |m, r, a, s| m.glwe_normalize(r, a, s));
    }
    refuse!(base, true, shift, |m, r, a, s| m.glwe_lsh(r, a, 3, s));
    refuse!(base, true, shift, |m, r, a, s| m.glwe_lsh_add(r, a, 3, s));
    refuse!(base, true, shift, |m, r, a, s| m.glwe_lsh_sub(r, a, 3, s));
    refuse!(base, true, shift, |m, r, _a, s| m.glwe_lsh_assign(r, 3, s));
    refuse!(base, true, shift, |m, r, _a, s| m.glwe_rsh_assign(3, r, s));
    refuse!(base, true, normalize, |m, r, a, s| m.glwe_normalize(r, a, s));
    refuse!(base, true, normalize, |m, r, _a, s| m.glwe_normalize_assign(r, s));
}

/// The maps between the two rings and the degree switch agree with the selected comparison backend, each on exactly its
/// query, over sources below, at and past the limbs of the destination, allocated past their precision.
pub fn test_glwe_ci_conversion_parity<BR, BT>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend + ParityBackend<ConjugateInvariant>,
    BT: ParityBackend + ParityBackend<ConjugateInvariant>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWECIEmbed<BR> + GLWECITrace<BR> + GLWESwitchDegree<BR>,
    Module<BT>: GLWECIEmbed<BT> + GLWECITrace<BT> + GLWESwitchDegree<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    let (n, base2k) = (params.n, params.base2k);
    let mut source = module_ref.source([89; 32]);
    macro_rules! check {
        ($label:literal, $res:expr, $res_ring:ty, $a:expr, $a_ring:ty, |$m:ident, $r:ident, $o:ident, $s:tt| $op:expr) => {{
            let (res, a): (Operand, Operand) = ($res, $a);
            let mut res_ref: crate::layouts::BackendGLWE<BR, $res_ring> = res.fill(module_ref, &mut source);
            let a_ref: crate::layouts::BackendGLWE<BR, $a_ring> = a.fill(module_ref, &mut source);
            let mut res_test: crate::layouts::BackendGLWE<BT, $res_ring> = res.alloc(module_test);
            let mut a_test: crate::layouts::BackendGLWE<BT, $a_ring> = a.alloc(module_test);
            res_ref.transfer_into(&mut res_test);
            a_ref.transfer_into(&mut a_test);
            {
                let ($m, $r, $o) = (module_ref, &mut res_ref, &a_ref);
                let $s = |bytes| poisoned_scratch::<BR>(bytes);
                $op
            }
            {
                let ($m, $r, $o) = (module_test, &mut res_test, &a_test);
                let $s = |bytes| poisoned_scratch::<BT>(bytes);
                $op
            }
            let mut have: crate::layouts::BackendGLWE<BR, $res_ring> = res.alloc(module_ref);
            res_test.transfer_into(&mut have);
            assert_glwe_eq!(res_ref, have, "{}: {res:?} from {a:?}", $label);
            let mut have: crate::layouts::BackendGLWE<BR, $a_ring> = a.alloc(module_ref);
            a_test.transfer_into(&mut have);
            assert_eq!(a_ref, have, "{} wrote to its source: {res:?} from {a:?}", $label);
        }};
    }
    for rank in std::iter::once(0).chain(shapes.ranks.iter().copied()) {
        for (res_k, a_k) in [
            (3 * base2k - 1, 2 * base2k),
            (2 * base2k, 3 * base2k - 1),
            (base2k + 1, base2k + 1),
        ] {
            for (spare, canonical) in [(0, true), (1, true), (1, false)] {
                let operand = |n: usize, k: usize, base2k: usize, spare: usize| Operand {
                    infos: GLWELayout {
                        n: n.into(),
                        base2k: base2k.into(),
                        k: k.into(),
                        rank: rank.into(),
                    },
                    spare,
                    canonical,
                };
                check!(
                    "glwe_ci_embed",
                    operand(n, res_k, base2k, 2 * spare),
                    Standard,
                    operand(n / 2, a_k, base2k, spare),
                    ConjugateInvariant,
                    |m, r, a, _| m.glwe_ci_embed(r, a)
                );
                for res_base2k in [base2k, base2k - 1] {
                    check!(
                        "glwe_ci_trace",
                        operand(n / 2, res_k, res_base2k, 2 * spare),
                        ConjugateInvariant,
                        operand(n, a_k, base2k, spare),
                        Standard,
                        |m, r, a, s| m.glwe_ci_trace(r, a, &mut s(m.glwe_ci_trace_tmp_bytes(r, a)).borrow())
                    );
                }
                macro_rules! refuses_short {
                    ($BE:ty, $module:expr) => {{
                        let a = operand(n, a_k, base2k, spare).alloc::<$BE, Standard>($module);
                        let mut res = operand(n / 2, res_k, base2k, spare).alloc::<$BE, ConjugateInvariant>($module);
                        let bytes = $module.glwe_ci_trace_tmp_bytes(&res, &a) - 1;
                        assert_refuses_before_scratch::<$BE>(bytes, "glwe_ci_trace_tmp_bytes", |s| {
                            $module.glwe_ci_trace(&mut res, &a, s)
                        });
                    }};
                }
                refuses_short!(BR, module_ref);
                refuses_short!(BT, module_test);
                for (res_n, a_n) in [(n, n / 2), (n / 4, n), (n, n)] {
                    check!(
                        "glwe_switch_degree",
                        operand(res_n, res_k, base2k, 2 * spare),
                        Standard,
                        operand(a_n, a_k, base2k, spare),
                        Standard,
                        |m, r, a, _| m.glwe_switch_degree(r, a)
                    );
                }
            }
        }
    }
}

/// `glwe_add_into` agrees with the selected comparison backend.
pub fn test_glwe_add_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEAdd<BR, Rg>,
    Module<BT>: GLWEAdd<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_add_into",
        3,
        (0, 0),
        |m, res, a, b, _| m.glwe_add_into(res, a, b),
        |m, res, a, b, _| m.glwe_add_into(res, a, b),
    );
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_add_assign",
        13,
        (0, 0),
        |m, res, a, _, _| m.glwe_add_assign(res, a),
        |m, res, a, _, _| m.glwe_add_assign(res, a),
    );
}

/// `glwe_sub` agrees with the selected comparison backend.
pub fn test_glwe_sub_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWESub<BR, Rg>,
    Module<BT>: GLWESub<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_sub",
        5,
        (0, 0),
        |m, res, a, b, _| m.glwe_sub(res, a, b),
        |m, res, a, b, _| m.glwe_sub(res, a, b),
    );
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_sub_assign",
        13,
        (0, 0),
        |m, res, a, _, _| m.glwe_sub_assign(res, a),
        |m, res, a, _, _| m.glwe_sub_assign(res, a),
    );

    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_sub_negate_assign",
        13,
        (0, 0),
        |m, res, a, _, _| m.glwe_sub_negate_assign(res, a),
        |m, res, a, _, _| m.glwe_sub_negate_assign(res, a),
    );
    // A rank-zero plaintext contributes to the body only, while a - ciphertext
    // negates every mask column and every destination limb beyond the plaintext.
    let mut source = module_ref.source([71; 32]);
    for &rank in &shapes.ranks {
        for plaintext_k in [params.base2k - 1, 3 * params.base2k + 1] {
            let res_infos = GLWELayout {
                n: (params.n as u32).into(),
                base2k: (params.base2k as u32).into(),
                k: (2 * params.base2k as u32 + 1).into(),
                rank: (rank as u32).into(),
            };
            let pt_infos = GLWELayout {
                rank: Rank(0),
                k: (plaintext_k as u32).into(),
                ..res_infos
            };
            let pt_ref = ref_glwe(module_ref, &pt_infos, &mut source);
            let mut res_ref = ref_glwe(module_ref, &res_infos, &mut source);
            let mut expected = module_ref.glwe_alloc_from_infos(&res_infos);
            for col in 0..expected.data.cols() {
                for limb in 0..expected.data.size() {
                    let old = res_ref.data.at(col, limb);
                    let pt = if col == 0 && limb < pt_ref.data.size() {
                        Some(pt_ref.data.at(0, limb))
                    } else {
                        None
                    };
                    for (i, value) in expected.data.at_mut(col, limb).iter_mut().enumerate() {
                        *value = pt.map_or(0, |coefficients| coefficients[i]) - old[i];
                    }
                }
            }
            let mut pt_test = module_test.glwe_alloc_from_infos(&pt_infos);
            pt_ref.transfer_into(&mut pt_test);
            let mut res_test = module_test.glwe_alloc_from_infos(&res_infos);
            res_ref.transfer_into(&mut res_test);
            module_ref.glwe_sub_negate_assign(&mut res_ref, &pt_ref);
            module_test.glwe_sub_negate_assign(&mut res_test, &pt_test);
            let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
            res_test.transfer_into(&mut have);
            assert_eq!(res_ref, expected, "plaintext minus GLWE: reference mask sign and limb tails");
            assert_eq!(have, expected, "plaintext minus GLWE: backend mask sign and limb tails");
        }
    }
}

/// `glwe_negate` agrees with the selected comparison backend.
pub fn test_glwe_negate_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWENegate<BR, Rg>,
    Module<BT>: GLWENegate<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_negate",
        9,
        (0, 0),
        |m, res, a, _, _| m.glwe_negate(res, a),
        |m, res, a, _, _| m.glwe_negate(res, a),
    );
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_negate_assign",
        13,
        (0, 0),
        |m, res, _, _, _| m.glwe_negate_assign(res),
        |m, res, _, _, _| m.glwe_negate_assign(res),
    );
}

/// `glwe_normalize` agrees with the selected comparison backend.
///
/// The one keyless operation that carries limb-carry logic, so the one most
/// worth comparing byte-for-byte.
pub fn test_glwe_normalize_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWENormalize<BR, Rg>,
    Module<BT>: GLWENormalize<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    let tmp = (module_ref.glwe_normalize_tmp_bytes(), module_test.glwe_normalize_tmp_bytes());
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_normalize",
        17,
        tmp,
        |m, res, a, _, s| m.glwe_normalize(res, a, &mut s.borrow()),
        |m, res, a, _, s| m.glwe_normalize(res, a, &mut s.borrow()),
    );
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_normalize_assign",
        13,
        tmp,
        |m, res, _, _, s| m.glwe_normalize_assign(res, &mut s.borrow()),
        |m, res, _, _, s| m.glwe_normalize_assign(res, &mut s.borrow()),
    );
}

/// `glwe_rotate` agrees with the selected comparison backend.
pub fn test_glwe_rotate_parity<BR, BT>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend,
    BT: ParityBackend,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWERotate<BR>,
    Module<BT>: GLWERotate<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    for k in [-5i64, 1, 7] {
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_rotate",
            29,
            (0, 0),
            move |m, res, a, _, _| m.glwe_rotate(k, res, a),
            move |m, res, a, _, _| m.glwe_rotate(k, res, a),
        );
    }
    for k in [-5i64, 0, 1, params.n as i64, 2 * params.n as i64 + 7] {
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_rotate_assign",
            29,
            (module_ref.glwe_rotate_tmp_bytes(), module_test.glwe_rotate_tmp_bytes()),
            move |m, res, _, _, s| m.glwe_rotate_assign(k, res, &mut s.borrow()),
            move |m, res, _, _, s| m.glwe_rotate_assign(k, res, &mut s.borrow()),
        );
    }
}

/// `glwe_mul_monomial_sum` agrees across backends and with the sum of rotations it stands for, each side on exactly its
/// query, poisoned, into flag-clear destinations holding other bits: over one to eight terms, at offsets below, at and
/// above a limb, at exponents of zero, below and above the degree and past twice the degree, the test side reading
/// flag-clear twins and canonical copies of the ciphertext and flag-clear copies of the coefficients.
pub fn test_glwe_mul_monomial_sum_parity<BR, BT>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend,
    BT: ParityBackend,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEMulMonomialSum<BR> + GLWEMulPlain<BR> + GLWERotate<BR>,
    Module<BT>: GLWEMulMonomialSum<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    let (n, base2k) = (params.n, params.base2k);
    let mut source = module_ref.source([71; 32]);
    const MAX: usize = crate::MAX_MONOMIAL_SUM_TERMS;
    let exponents = [0, 5, n + 3, 2 * n - 1, 2 * n, 3 * n + 1, n, 1];
    // A narrower operand, equal precisions, and a narrower result on a partial limb.
    let widths = [
        (base2k + 1, 2 * base2k + 3),
        (3 * base2k - 1, 3 * base2k - 1),
        (2 * base2k + 3, base2k - 1),
    ];
    for (&rank, (a_k, res_k)) in shapes.ranks.iter().flat_map(|rank| widths.iter().map(move |&w| (rank, w))) {
        let infos = |k: usize| GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let (a_infos, res_infos) = (infos(a_k), infos(res_k));
        let b_infos = GLWEPlaintextLayout {
            n: 1usize.into(),
            base2k: base2k.into(),
            k: (2 * base2k).into(),
        };
        let a = ref_glwe(module_ref, &a_infos, &mut source);
        let mut a_copy = module_test.glwe_alloc_from_infos(&a_infos);
        a.transfer_into(&mut a_copy);
        let mut a_twin = module_test.glwe_alloc_from_infos(&a_infos);
        unnormalized_twin::<BR, BT, _>(&a, &mut a_twin);
        let b: Vec<_> = (exponents.iter())
            .map(|_| {
                let mut b = module_ref.glwe_plaintext_alloc_from_infos(&b_infos);
                module_ref.glwe_fill_from_source(&mut b, &mut source);
                b
            })
            .collect();
        let copies = |canonical: bool| -> Vec<_> {
            (b.iter())
                .map(|b| {
                    let mut copy = module_test.glwe_plaintext_alloc_from_infos(&b_infos);
                    b.transfer_into(&mut copy);
                    GLWEToBackendMut::<BT>::set_canonical(&mut copy, canonical);
                    copy
                })
                .collect()
        };
        let (b_copy, b_clear) = (copies(true), copies(false));
        if rank == shapes.ranks[0] && (a_k, res_k) == widths[0] {
            let start = ref_glwe(module_ref, &res_infos, &mut source);
            let mut out = module_test.glwe_alloc_from_infos(&res_infos);
            start.transfer_into(&mut out);
            let bytes = module_test.glwe_mul_monomial_sum_tmp_bytes(&res_infos, &a_infos, &b_infos, MAX);
            let polynomial = module_test.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout { n: n.into(), ..b_infos });
            let constant = &b_copy[0];
            for (powers, coefficients, reason) in [
                (&[][..], &[][..], "empty slices"),
                (&[0, 1], &[constant], "different lengths"),
                (&[0, 1], &[constant, &polynomial], "coefficient 1 is no plaintext of degree 1"),
                (&[0; MAX + 1], &[constant; MAX + 1], "too many terms"),
            ] {
                crate::test_suite::assert_refuses_before_scratch::<BT>(bytes, reason, |scratch| {
                    module_test.glwe_mul_monomial_sum(0, &mut out, &a_copy, powers, coefficients, scratch);
                });
                let mut after = module_ref.glwe_alloc_from_infos(&res_infos);
                out.transfer_into(&mut after);
                assert_eq!(start, after, "changed the output before rejecting {reason}");
            }
            for terms in [0, MAX + 1] {
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        module_test.glwe_mul_monomial_sum_tmp_bytes(&res_infos, &a_infos, &b_infos, terms)
                    }))
                    .is_err(),
                    "query accepted {terms} terms"
                );
            }
        }
        for (terms, cnv_offset) in [
            (1, 0),
            (2, base2k),
            (3, 0),
            (3, base2k - 1),
            (4, 2 * base2k + 1),
            (6, base2k + 1),
            (MAX, 0),
        ] {
            let msg = format!("rank={rank} a_k={a_k} res_k={res_k} terms={terms} cnv_offset={cnv_offset}");
            let mut start = ref_glwe(module_ref, &res_infos, &mut source);
            start.set_canonical(false);
            let exponents = &exponents[..terms];
            let b: Vec<_> = b[..terms].iter().collect();

            // The definition: the sum of the rotations by the coefficients.
            let rotations: Vec<_> = (exponents.iter())
                .map(|&exponent| {
                    let mut rotated = module_ref.glwe_alloc_from_infos(&a_infos);
                    module_ref.glwe_rotate(exponent as i64, &mut rotated, &a);
                    rotated
                })
                .collect();
            let mut want = module_ref.glwe_alloc_from_infos(&res_infos);
            let bytes = module_ref.glwe_mul_plain_sum_tmp_bytes(&res_infos, &a_infos, &b_infos);
            module_ref.glwe_mul_plain_sum(
                &mut want,
                &rotations.iter().collect::<Vec<_>>(),
                &b,
                &vec![cnv_offset; terms],
                &mut poisoned_scratch::<BR>(bytes).borrow(),
            );

            let mut out_ref = module_ref.glwe_alloc_from_infos(&res_infos);
            start.transfer_into(&mut out_ref);
            let bytes = module_ref.glwe_mul_monomial_sum_tmp_bytes(&res_infos, &a_infos, &b_infos, terms);
            module_ref.glwe_mul_monomial_sum(
                cnv_offset,
                &mut out_ref,
                &a,
                exponents,
                &b,
                &mut poisoned_scratch::<BR>(bytes).borrow(),
            );
            assert_glwe_eq!(want, out_ref, "reference, {msg}");

            let bytes = module_test.glwe_mul_monomial_sum_tmp_bytes(&res_infos, &a_infos, &b_infos, terms);
            for (form, a, b) in [
                ("canonical", &a_copy, &b_copy),
                ("flag-clear ciphertext", &a_twin, &b_copy),
                ("flag-clear coefficients", &a_copy, &b_clear),
            ] {
                let mut out_test = module_test.glwe_alloc_from_infos(&res_infos);
                start.transfer_into(&mut out_test);
                module_test.glwe_mul_monomial_sum(
                    cnv_offset,
                    &mut out_test,
                    a,
                    exponents,
                    &b[..terms].iter().collect::<Vec<_>>(),
                    &mut poisoned_scratch::<BT>(bytes).borrow(),
                );
                let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                out_test.transfer_into(&mut have);
                assert_glwe_eq!(want, have, "{form}, {msg}");
            }
        }
    }
}

/// Checks tensor apply and square across ranks against the selected comparison backend,
/// into a result holding the whole product and one as wide as the operands,
/// including specializations selected by rank and ring degree.
pub fn test_glwe_tensor_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWETensoring<BR, Rg>
        + GLWEPreparedTensoring<BR, Rg>
        + ModuleCoreAlloc<OwnedBuf = BR::OwnedBuf, ZnxWord = i64>
        + CnvPVecAlloc<BR>
        + CnvOps<BR, Rg>
        + GLWENormalize<BR, Rg>
        + GLWEBytesOf<BR>,
    Module<BT>: GLWETensoring<BT, Rg>
        + GLWEPreparedTensoring<BT, Rg>
        + ModuleCoreAlloc<OwnedBuf = BT::OwnedBuf, ZnxWord = i64>
        + CnvPVecAlloc<BT>
        + CnvOps<BT, Rg>
        + GLWENormalize<BT, Rg>
        + GLWEBytesOf<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());
    let n = params.n as u32;
    let base2k = params.base2k;
    let mut source = module_ref.source([29u8; 32]);

    for a_infos in layouts(n, base2k, shapes).into_iter().flat_map(|infos| {
        [
            infos,
            GLWELayout {
                k: TorusPrecision(infos.k.0.saturating_sub(1).max(1)),
                ..infos
            },
        ]
    }) {
        // A result holding the whole product, and one as wide as the operands, whose convolution window drops limbs.
        for res_k in [2 * a_infos.k.0, a_infos.k.0] {
            test_glwe_tensor_parity_case(
                &a_infos,
                TorusPrecision(res_k),
                &[0, base2k - 1, base2k, a_infos.k.0 as usize],
                true,
                module_ref,
                module_test,
                &mut source,
            );
        }
    }
}

/// Checks tensor multiplication and squaring for one caller-selected layout and
/// convolution offsets. Each operation uses exactly its queried, poisoned scratch
/// and compares canonical coefficients and metadata against the selected backend.
///
/// Backend registrations can use focused cases at expensive ring degrees while
/// retaining the full parameter sweep at smaller degrees, which alone also runs
/// unnormalized operands.
pub fn test_glwe_tensor_parity_for_layout<BR, BT, Rg: Ring>(
    layout: &GLWELayout,
    offsets: &[usize],
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWETensoring<BR, Rg>
        + GLWEPreparedTensoring<BR, Rg>
        + ModuleCoreAlloc<OwnedBuf = BR::OwnedBuf, ZnxWord = i64>
        + CnvPVecAlloc<BR>
        + CnvOps<BR, Rg>
        + GLWENormalize<BR, Rg>
        + GLWEBytesOf<BR>,
    Module<BT>: GLWETensoring<BT, Rg>
        + GLWEPreparedTensoring<BT, Rg>
        + ModuleCoreAlloc<OwnedBuf = BT::OwnedBuf, ZnxWord = i64>
        + CnvPVecAlloc<BT>
        + CnvOps<BT, Rg>
        + GLWENormalize<BT, Rg>
        + GLWEBytesOf<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(!offsets.is_empty(), "tensor parity requires at least one offset");
    test_glwe_tensor_parity_case(
        layout,
        TorusPrecision(2 * layout.k.0),
        offsets,
        false,
        module_ref,
        module_test,
        &mut module_ref.source([29u8; 32]),
    );
}

fn test_glwe_tensor_parity_case<BR, BT, Rg: Ring>(
    a_infos: &GLWELayout,
    res_k: TorusPrecision,
    offsets: &[usize],
    with_twins: bool,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    source: &mut Source,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWETensoring<BR, Rg>
        + GLWEPreparedTensoring<BR, Rg>
        + ModuleCoreAlloc<OwnedBuf = BR::OwnedBuf, ZnxWord = i64>
        + CnvPVecAlloc<BR>
        + CnvOps<BR, Rg>
        + GLWENormalize<BR, Rg>
        + GLWEBytesOf<BR>,
    Module<BT>: GLWETensoring<BT, Rg>
        + GLWEPreparedTensoring<BT, Rg>
        + ModuleCoreAlloc<OwnedBuf = BT::OwnedBuf, ZnxWord = i64>
        + CnvPVecAlloc<BT>
        + CnvOps<BT, Rg>
        + GLWENormalize<BT, Rg>
        + GLWEBytesOf<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(a_infos.n.as_usize() <= module_ref.n() && a_infos.n.as_usize() <= module_test.n());
    let res_infos = GLWELayout {
        n: a_infos.n,
        base2k: a_infos.base2k,
        k: res_k,
        rank: a_infos.rank,
    };

    let a_ref = ref_glwe(module_ref, a_infos, source);
    let b_ref = ref_glwe(module_ref, a_infos, source);
    let mut a_test = module_test.glwe_alloc_from_infos(a_infos);
    a_ref.transfer_into(&mut a_test);
    let mut b_test = module_test.glwe_alloc_from_infos(a_infos);
    b_ref.transfer_into(&mut b_test);

    let mut out_ref = module_ref.glwe_tensor_alloc_from_infos(&res_infos);
    let mut out_test = module_test.glwe_tensor_alloc_from_infos(&res_infos);
    // Operands are normalized before the convolution, so one offset covers the twins.
    let twins = with_twins.then(|| {
        let mut twin_a = module_test.glwe_alloc_from_infos(a_infos);
        let mut twin_b = module_test.glwe_alloc_from_infos(a_infos);
        unnormalized_twin::<BR, BT, Rg>(&a_ref, &mut twin_a);
        unnormalized_twin::<BR, BT, Rg>(&b_ref, &mut twin_b);
        (twin_a, twin_b)
    });
    let n = a_infos.n.as_usize();
    let cols = a_infos.rank.as_usize() + 1;
    let b_size = a_infos.k.as_usize().div_ceil(a_infos.base2k.as_usize());
    // The hints swap with the parity of `k`, which the layout sweep varies.
    let (a_hint, b_hint) = crate::test_suite::prepare_hints(a_infos.k.as_usize());
    let mut b_prep_ref = module_ref.cnv_pvec_right_alloc(n, cols, b_size, b_hint);
    let mut b_prep_test = module_test.cnv_pvec_right_alloc(n, cols, b_size, b_hint);
    let mut a_prep_ref = module_ref.cnv_pvec_left_alloc(n, cols, b_size, a_hint);
    let mut a_prep_test = module_test.cnv_pvec_left_alloc(n, cols, b_size, a_hint);
    // Each preparation on exactly its own budget.
    glwe_right_operand_prepare(
        module_ref,
        &mut b_prep_ref,
        &b_ref,
        a_infos.k.as_usize(),
        &mut poisoned_scratch::<BR>(glwe_right_operand_prepare_tmp_bytes(module_ref, b_size, a_infos)).borrow(),
    );
    glwe_right_operand_prepare(
        module_test,
        &mut b_prep_test,
        &b_test,
        a_infos.k.as_usize(),
        &mut poisoned_scratch::<BT>(glwe_right_operand_prepare_tmp_bytes(module_test, b_size, a_infos)).borrow(),
    );
    glwe_left_operand_prepare(
        module_ref,
        &mut a_prep_ref,
        &a_ref,
        a_infos.k.as_usize(),
        &mut poisoned_scratch::<BR>(glwe_left_operand_prepare_tmp_bytes(module_ref, b_size, a_infos)).borrow(),
    );
    // The test side prepares its left operand from the unnormalized twin, when there is one.
    glwe_left_operand_prepare(
        module_test,
        &mut a_prep_test,
        twins.as_ref().map_or(&a_test, |(twin_a, _)| twin_a),
        a_infos.k.as_usize(),
        &mut poisoned_scratch::<BT>(glwe_left_operand_prepare_tmp_bytes(module_test, b_size, a_infos)).borrow(),
    );
    for (i, &cnv_offset) in offsets.iter().enumerate() {
        let twins = twins.as_ref().filter(|_| i == 0);
        let mut scratch_ref = poisoned_scratch::<BR>(module_ref.glwe_tensor_apply_tmp_bytes(&out_ref, &a_ref, &b_ref));
        let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_tensor_apply_tmp_bytes(&out_test, &a_test, &b_test));
        module_ref.glwe_tensor_apply(cnv_offset, &mut out_ref, &a_ref, &b_ref, &mut scratch_ref.borrow());
        module_test.glwe_tensor_apply(cnv_offset, &mut out_test, &a_test, &b_test, &mut scratch_test.borrow());
        let mut have = module_ref.glwe_tensor_alloc_from_infos(&res_infos);
        out_test.transfer_into(&mut have);
        assert_eq!(
            out_ref, have,
            "glwe_tensor_apply: k={:?} rank={:?} offset={cnv_offset}",
            a_infos.k, a_infos.rank
        );
        if let Some((twin_a, twin_b)) = twins {
            let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_tensor_apply_tmp_bytes(&out_test, &a_test, &b_test));
            module_test.glwe_tensor_apply(cnv_offset, &mut out_test, twin_a, twin_b, &mut scratch_test.borrow());
            out_test.transfer_into(&mut have);
            assert_eq!(
                out_ref, have,
                "glwe_tensor_apply, unnormalized operands: k={:?} rank={:?} offset={cnv_offset}",
                a_infos.k, a_infos.rank
            );
        }

        // The prepared product follows the ordinary product's rounding exactly.
        let mut prepared_ref = module_ref.glwe_tensor_alloc_from_infos(&res_infos);
        let mut scratch_ref =
            poisoned_scratch::<BR>(module_ref.glwe_tensor_apply_prepared_right_tmp_bytes(&out_ref, &a_ref, a_ref.size(), b_size));
        let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_tensor_apply_prepared_right_tmp_bytes(
            &out_test,
            &a_test,
            a_test.size(),
            b_size,
        ));
        module_ref.glwe_tensor_apply_prepared_right(
            cnv_offset,
            &mut prepared_ref,
            &a_ref,
            &b_prep_ref,
            b_size,
            &mut scratch_ref.borrow(),
        );
        module_test.glwe_tensor_apply_prepared_right(
            cnv_offset,
            &mut out_test,
            &a_test,
            &b_prep_test,
            b_size,
            &mut scratch_test.borrow(),
        );
        assert_eq!(
            prepared_ref, out_ref,
            "glwe_tensor_apply_prepared_right versus glwe_tensor_apply: k={:?} rank={:?} offset={cnv_offset}",
            a_infos.k, a_infos.rank
        );
        out_test.transfer_into(&mut have);
        assert_eq!(
            prepared_ref, have,
            "glwe_tensor_apply_prepared_right: k={:?} rank={:?} offset={cnv_offset}",
            a_infos.k, a_infos.rank
        );

        // So does the product of two prepared operands, into fresh outputs.
        let mut both_ref = module_ref.glwe_tensor_alloc_from_infos(&res_infos);
        let mut both_test = module_test.glwe_tensor_alloc_from_infos(&res_infos);
        let mut scratch_ref =
            poisoned_scratch::<BR>(module_ref.glwe_tensor_apply_prepared_tmp_bytes(&out_ref, b_size, b_size, a_infos.base2k));
        let mut scratch_test =
            poisoned_scratch::<BT>(module_test.glwe_tensor_apply_prepared_tmp_bytes(&out_test, b_size, b_size, a_infos.base2k));
        module_ref.glwe_tensor_apply_prepared(
            cnv_offset,
            &mut both_ref,
            &a_prep_ref,
            b_size,
            &b_prep_ref,
            b_size,
            a_infos.base2k,
            &mut scratch_ref.borrow(),
        );
        module_test.glwe_tensor_apply_prepared(
            cnv_offset,
            &mut both_test,
            &a_prep_test,
            b_size,
            &b_prep_test,
            b_size,
            a_infos.base2k,
            &mut scratch_test.borrow(),
        );
        assert_eq!(
            both_ref, out_ref,
            "glwe_tensor_apply_prepared versus glwe_tensor_apply: k={:?} rank={:?} offset={cnv_offset}",
            a_infos.k, a_infos.rank
        );
        both_test.transfer_into(&mut have);
        assert_eq!(
            both_ref, have,
            "glwe_tensor_apply_prepared: k={:?} rank={:?} offset={cnv_offset}",
            a_infos.k, a_infos.rank
        );

        let mut scratch_ref = poisoned_scratch::<BR>(module_ref.glwe_tensor_square_apply_tmp_bytes(&out_ref, &a_ref));
        let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_tensor_square_apply_tmp_bytes(&out_test, &a_test));
        module_ref.glwe_tensor_square_apply(cnv_offset, &mut out_ref, &a_ref, &mut scratch_ref.borrow());
        module_test.glwe_tensor_square_apply(cnv_offset, &mut out_test, &a_test, &mut scratch_test.borrow());
        let mut have = module_ref.glwe_tensor_alloc_from_infos(&res_infos);
        out_test.transfer_into(&mut have);
        assert_eq!(
            out_ref, have,
            "glwe_tensor_square_apply: k={:?} rank={:?} offset={cnv_offset}",
            a_infos.k, a_infos.rank
        );
        if let Some((twin_a, _)) = twins {
            let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_tensor_square_apply_tmp_bytes(&out_test, &a_test));
            module_test.glwe_tensor_square_apply(cnv_offset, &mut out_test, twin_a, &mut scratch_test.borrow());
            out_test.transfer_into(&mut have);
            assert_eq!(
                out_ref, have,
                "glwe_tensor_square_apply, unnormalized operand: k={:?} rank={:?} offset={cnv_offset}",
                a_infos.k, a_infos.rank
            );
        }
    }
}

/// Zeroing and copying retain destination layout metadata, including partial limbs.
pub fn test_glwe_copy_zero_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWECopy<BR, Rg> + GLWEZero<BR, Rg>,
    Module<BT>: GLWECopy<BT, Rg> + GLWEZero<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_zero",
        41,
        (0, 0),
        |m, res, _, _, _| m.glwe_zero(res),
        |m, res, _, _, _| m.glwe_zero(res),
    );
    compare(
        params,
        shapes,
        module_ref,
        module_test,
        "glwe_copy",
        43,
        (0, 0),
        |m, res, a, _, _| m.glwe_copy(res, a, &mut poisoned_scratch::<BR>(m.glwe_copy_tmp_bytes(res, a)).borrow()),
        |m, res, a, _, _| m.glwe_copy(res, a, &mut poisoned_scratch::<BT>(m.glwe_copy_tmp_bytes(res, a)).borrow()),
    );
}

/// Integer extraction from a plaintext and from a ciphertext's body, narrowed below their allocation, across
/// destination radices and widths and precisions below, at and past the source's, into destinations holding other
/// content.
pub fn test_glwe_extract_int_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWECopy<BR, Rg> + GLWEFill<BR, Rg>,
    Module<BT>: GLWECopy<BT, Rg> + GLWEFill<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());
    let (n, base2k) = (params.n, params.base2k);
    let mut source = module_ref.source([71; 32]);
    for rank in std::iter::once(0).chain(shapes.ranks.iter().copied()) {
        for src_k in [base2k - 1, 2 * base2k + 1] {
            // Allocated one limb wider than its `k`: the extraction reads its live limbs only.
            let infos = GLWELayout {
                n: n.into(),
                base2k: base2k.into(),
                k: (src_k + base2k).into(),
                rank: rank.into(),
            };
            let mut a_ref = ref_glwe(module_ref, &infos, &mut source);
            let mut a_test = module_test.glwe_alloc_from_infos(&infos);
            a_ref.transfer_into(&mut a_test);
            a_ref.set_k(src_k.into());
            a_test.set_k(src_k.into());
            for res_base2k in [base2k - 1, base2k] {
                for res_k in [base2k + 1, 2 * base2k] {
                    let res_infos = GLWEPlaintextLayout {
                        n: n.into(),
                        base2k: res_base2k.into(),
                        k: res_k.into(),
                    };
                    for a_k in [src_k - 1, src_k, src_k + base2k] {
                        let mut out_ref = module_ref.glwe_plaintext_alloc_from_infos(&res_infos);
                        module_ref.glwe_fill_from_source(&mut out_ref, &mut source);
                        let mut out_test = module_test.glwe_plaintext_alloc_from_infos(&res_infos);
                        out_ref.transfer_into(&mut out_test);
                        module_ref.glwe_extract_int(
                            &mut out_ref,
                            &a_ref,
                            a_k.into(),
                            &mut poisoned_scratch::<BR>(module_ref.glwe_extract_int_tmp_bytes()).borrow(),
                        );
                        module_test.glwe_extract_int(
                            &mut out_test,
                            &a_test,
                            a_k.into(),
                            &mut poisoned_scratch::<BT>(module_test.glwe_extract_int_tmp_bytes()).borrow(),
                        );
                        let mut have = module_ref.glwe_plaintext_alloc_from_infos(&res_infos);
                        out_test.transfer_into(&mut have);
                        assert_eq!(
                            out_ref.data, have.data,
                            "glwe_extract_int: rank={rank} src_k={src_k} res_base2k={res_base2k} res_k={res_k} a_k={a_k}"
                        );
                    }
                }
            }
        }
    }
}

/// Shift variants, including precision boundaries and shifts past the operand.
pub fn test_glwe_shift_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEShift<BR, Rg>,
    Module<BT>: GLWEShift<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    for k in [0, 1, params.base2k - 1, params.base2k, 5 * params.base2k + 1] {
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_rsh_assign",
            47,
            (0, 0),
            move |m, res, _, _, _| {
                let mut s = poisoned_scratch::<BR>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_rsh_assign(k, res, &mut s.borrow());
            },
            move |m, res, _, _, _| {
                let mut s = poisoned_scratch::<BT>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_rsh_assign(k, res, &mut s.borrow());
            },
        );
    }
    for k in [0, 1, params.base2k - 1, params.base2k, 5 * params.base2k + 1] {
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_lsh_assign",
            47,
            (0, 0),
            move |m, res, _, _, _| {
                let mut s = poisoned_scratch::<BR>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_lsh_assign(res, k, &mut s.borrow());
            },
            move |m, res, _, _, _| {
                let mut s = poisoned_scratch::<BT>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_lsh_assign(res, k, &mut s.borrow());
            },
        );
    }
    for k in [0, 1, params.base2k - 1, params.base2k, 5 * params.base2k + 1] {
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_lsh",
            47,
            (0, 0),
            move |m, res, a, _, _| {
                let mut s = poisoned_scratch::<BR>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_lsh(res, a, k, &mut s.borrow());
            },
            move |m, res, a, _, _| {
                let mut s = poisoned_scratch::<BT>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_lsh(res, a, k, &mut s.borrow());
            },
        );
    }
    for k in [0, 1, params.base2k - 1, params.base2k, 5 * params.base2k + 1] {
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_lsh_add",
            47,
            (0, 0),
            move |m, res, a, _, _| {
                let mut s = poisoned_scratch::<BR>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_lsh_add(res, a, k, &mut s.borrow());
            },
            move |m, res, a, _, _| {
                let mut s = poisoned_scratch::<BT>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_lsh_add(res, a, k, &mut s.borrow());
            },
        );
    }
    for k in [0, 1, params.base2k - 1, params.base2k, 5 * params.base2k + 1] {
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_lsh_sub",
            47,
            (0, 0),
            move |m, res, a, _, _| {
                let mut s = poisoned_scratch::<BR>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_lsh_sub(res, a, k, &mut s.borrow());
            },
            move |m, res, a, _, _| {
                let mut s = poisoned_scratch::<BT>(m.glwe_shift_tmp_bytes(res.max_size()));
                m.glwe_lsh_sub(res, a, k, &mut s.borrow());
            },
        );
    }
}

/// Monomial-product variants, including whole-ring boundaries and destinations of another radix.
pub fn test_glwe_mul_xp_minus_one_parity<BR, BT>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend,
    BT: ParityBackend,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEMulXpMinusOne<BR>,
    Module<BT>: GLWEMulXpMinusOne<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    for k in [-5i64, 0, 1, params.n as i64, 2 * params.n as i64] {
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_mul_xp_minus_one",
            53,
            (0, 0),
            move |m, res, a, _, _| m.glwe_mul_xp_minus_one(k, res, a),
            move |m, res, a, _, _| m.glwe_mul_xp_minus_one(k, res, a),
        );
        compare(
            params,
            shapes,
            module_ref,
            module_test,
            "glwe_mul_xp_minus_one_assign",
            53,
            (0, 0),
            move |m, res, _, _, _| {
                let mut s = poisoned_scratch::<BR>(m.glwe_mul_xp_minus_one_assign_tmp_bytes(res.max_size()));
                m.glwe_mul_xp_minus_one_assign(k, res, &mut s.borrow());
            },
            move |m, res, _, _, _| {
                let mut s = poisoned_scratch::<BT>(m.glwe_mul_xp_minus_one_assign_tmp_bytes(res.max_size()));
                m.glwe_mul_xp_minus_one_assign(k, res, &mut s.borrow());
            },
        );
    }
    // Multiplication by X^p - 1 is raw-limb arithmetic, even when the two
    // layouts label those limbs with different radices. Destination metadata
    // and extension/truncation are checked against a direct polynomial oracle.
    let mut source = module_ref.source([73; 32]);
    let n = params.n;
    for &rank in &shapes.ranks {
        let a_infos = GLWELayout {
            n: (n as u32).into(),
            base2k: (params.base2k as u32).into(),
            k: (2 * params.base2k as u32 + 1).into(),
            rank: (rank as u32).into(),
        };
        let a_ref = ref_glwe(module_ref, &a_infos, &mut source);
        let mut a_test = module_test.glwe_alloc_from_infos(&a_infos);
        a_ref.transfer_into(&mut a_test);
        for res_limbs in [1, 4] {
            let radix = params.base2k - 1;
            let res_infos = GLWELayout {
                base2k: (radix as u32).into(),
                k: ((res_limbs * radix) as u32).into(),
                ..a_infos
            };
            for power in [-5_i64, 0, n as i64 + 1] {
                let mut expected = module_ref.glwe_alloc_from_infos(&res_infos);
                for col in 0..expected.data.cols() {
                    for limb in 0..expected.data.size() {
                        let out = expected.data.at_mut(col, limb);
                        out.fill(0);
                        if limb < a_ref.data.size() {
                            for (i, &value) in a_ref.data.at(col, limb).iter().enumerate() {
                                let j = (i as i64 + power).rem_euclid(2 * n as i64) as usize;
                                out[j % n] += if j < n { value } else { -value };
                                out[i] -= value;
                            }
                        }
                    }
                }
                let mut res_ref = ref_glwe(module_ref, &res_infos, &mut source);
                let mut res_test = module_test.glwe_alloc_from_infos(&res_infos);
                res_ref.transfer_into(&mut res_test);
                module_ref.glwe_mul_xp_minus_one(power, &mut res_ref, &a_ref);
                module_test.glwe_mul_xp_minus_one(power, &mut res_test, &a_test);
                assert_eq!(res_ref.base2k(), res_infos.base2k);
                assert_eq!(res_test.base2k(), res_infos.base2k);
                assert_eq!(res_ref.k(), res_infos.k);
                assert_eq!(res_test.k(), res_infos.k);
                let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                res_test.transfer_into(&mut have);
                assert_eq!(res_ref, expected, "raw X^p - 1: reference radix and limb tails");
                assert_eq!(have, expected, "raw X^p - 1: backend radix and limb tails");
            }
        }
    }
}

/// Plaintext and scalar products, and the summed product of prepared operands, compare canonical ciphertexts at
/// conversion boundaries.
pub fn test_glwe_multiplication_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEMulPlain<BR, Rg>
        + GLWEMulPreparedPlainSum<BR, Rg>
        + GLWEAdd<BR, Rg>
        + CnvPVecAlloc<BR>
        + CnvOps<BR, Rg>
        + GLWENormalize<BR, Rg>
        + GLWEBytesOf<BR>
        + VecZnxAutomorphism<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxIdftNormalize<BR, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    Module<BT>: GLWEMulPlain<BT, Rg>
        + GLWEMulPreparedPlainSum<BT, Rg>
        + CnvPVecAlloc<BT>
        + CnvOps<BT, Rg>
        + GLWENormalize<BT, Rg>
        + GLWEBytesOf<BT>
        + VecZnxDftAlloc<BT>
        + VecZnxIdftNormalize<BT, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    let mut source = module_ref.source([59; 32]);
    for &rank in &shapes.ranks {
        for k in [params.base2k, 3 * params.base2k - 1] {
            let infos = GLWELayout {
                n: (params.n as u32).into(),
                base2k: (params.base2k as u32).into(),
                k: (k as u32).into(),
                rank: (rank as u32).into(),
            };
            let a_ref = ref_glwe(module_ref, &infos, &mut source);
            let mut a_test = module_test.glwe_alloc_from_infos(&infos);
            a_ref.transfer_into(&mut a_test);
            let mut plain_ref = module_ref.glwe_plaintext_alloc_from_infos(&infos);
            module_ref.glwe_fill_from_source(&mut plain_ref, &mut source);
            let mut plain_test = module_test.glwe_plaintext_alloc_from_infos(&infos);
            plain_ref.transfer_into(&mut plain_test);
            // A constant, which takes the scalar circuit.
            let const_infos = GLWEPlaintextLayout {
                n: Degree(1),
                base2k: infos.base2k,
                k: infos.k,
            };
            let mut const_ref = module_ref.glwe_plaintext_alloc_from_infos(&const_infos);
            module_ref.glwe_fill_from_source(&mut const_ref, &mut source);
            let mut const_test = module_test.glwe_plaintext_alloc_from_infos(&const_infos);
            const_ref.transfer_into(&mut const_test);
            for offset in [0, params.base2k - 1, params.base2k] {
                for variant in 0..4 {
                    let (b_ref, b_test) = if variant < 2 {
                        (&plain_ref, &plain_test)
                    } else {
                        (&const_ref, &const_test)
                    };
                    let mut out_ref = ref_glwe(module_ref, &infos, &mut source);
                    let mut out_test = module_test.glwe_alloc_from_infos(&infos);
                    if variant % 2 == 1 {
                        a_ref.transfer_into(&mut out_ref);
                    }
                    out_ref.transfer_into(&mut out_test);
                    let mut sr = poisoned_scratch::<BR>(module_ref.glwe_mul_plain_tmp_bytes(&out_ref, &a_ref, b_ref));
                    let mut st = poisoned_scratch::<BT>(module_test.glwe_mul_plain_tmp_bytes(&out_test, &a_test, b_test));
                    if variant % 2 == 0 {
                        module_ref.glwe_mul_plain(offset, &mut out_ref, &a_ref, b_ref, &mut sr.borrow());
                        module_test.glwe_mul_plain(offset, &mut out_test, &a_test, b_test, &mut st.borrow());
                    } else {
                        module_ref.glwe_mul_plain_assign(offset, &mut out_ref, b_ref, &mut sr.borrow());
                        module_test.glwe_mul_plain_assign(offset, &mut out_test, b_test, &mut st.borrow());
                    }
                    let mut have = module_ref.glwe_alloc_from_infos(&infos);
                    out_test.transfer_into(&mut have);
                    assert_glwe_eq!(
                        out_ref,
                        have,
                        "multiplication variant={variant} rank={rank} k={k} offset={offset}"
                    );

                    let mut twin = module_test.glwe_alloc_from_infos(&infos);
                    unnormalized_twin::<BR, BT, Rg>(&a_ref, &mut twin);
                    let mut st = poisoned_scratch::<BT>(module_test.glwe_mul_plain_tmp_bytes(&out_test, &a_test, b_test));
                    if variant % 2 == 0 {
                        module_test.glwe_mul_plain(offset, &mut out_test, &twin, b_test, &mut st.borrow());
                        out_test.transfer_into(&mut have);
                    } else {
                        module_test.glwe_mul_plain_assign(offset, &mut twin, b_test, &mut st.borrow());
                        twin.transfer_into(&mut have);
                    }
                    assert_glwe_eq!(
                        out_ref,
                        have,
                        "multiplication variant={variant}, unnormalized operand: rank={rank} k={k} offset={offset}"
                    );
                }
            }
            test_glwe_mul_prepared_plain_sum_case(params, &infos, module_ref, module_test, &mut source);
        }
    }
}

/// `glwe_mul_plain` and `glwe_mul_plain_assign` by a plaintext of every power-of-two degree below the tested backend's
/// floor, which each side embeds at its own, degree 1 taking the scalar circuit instead, agree across backends, each side
/// on exactly its query.
pub fn test_glwe_mul_plain_plaintext_degree_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEMulPlain<BR, Rg>,
    Module<BT>: GLWEMulPlain<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());
    let mut source = module_ref.source([61; 32]);
    let b = params.base2k;
    // Operand and result precisions apart: one bit, a limb less one, one and one more, and a partial limb.
    let widths = [(1, 2 * b + 3), (b - 1, b + 1), (b, b), (b + 1, b - 1), (2 * b + 3, 1)];
    for &rank in &shapes.ranks {
        for (a_k, res_k) in widths {
            let infos = GLWELayout {
                n: (params.n as u32).into(),
                base2k: (b as u32).into(),
                k: (a_k as u32).into(),
                rank: (rank as u32).into(),
            };
            let res_infos = GLWELayout {
                k: (res_k as u32).into(),
                ..infos
            };
            degree_parity_at(&infos, &res_infos, module_ref, module_test, &mut source);
        }
    }
}

/// [`test_glwe_mul_plain_plaintext_degree_parity`] for an operand of `infos` into a result of `res_infos`, at the offsets
/// that reach no limb offset, one, and one past the operand, with and without a sub-limb shift.
fn degree_parity_at<BR, BT, Rg: Ring>(
    infos: &GLWELayout,
    res_infos: &GLWELayout,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    source: &mut Source,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEMulPlain<BR, Rg>,
    Module<BT>: GLWEMulPlain<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    let (rank, b, a_k) = (infos.rank.as_usize(), infos.base2k.as_usize(), infos.k.as_usize());
    {
        let a_ref = ref_glwe(module_ref, infos, source);
        let mut a_test = module_test.glwe_alloc_from_infos(infos);
        a_ref.transfer_into(&mut a_test);
        for b_n in (0..BT::MIN_DEGREE.ilog2()).map(|log| 1u32 << log) {
            let plain_infos = GLWELayout {
                n: b_n.into(),
                k: (2 * b).into(),
                ..*infos
            };
            let mut plain_ref = module_ref.glwe_plaintext_alloc_from_infos(&plain_infos);
            module_ref.glwe_fill_from_source(&mut plain_ref, source);
            let mut plain_test = module_test.glwe_plaintext_alloc_from_infos(&plain_infos);
            plain_ref.transfer_into(&mut plain_test);
            for offset in [0, 1, b - 1, b, b + 1, a_k + 1] {
                for assign in [false, true] {
                    // The assign form multiplies the operand in place, at its width.
                    let out_infos = if assign { infos } else { res_infos };
                    let mut out_ref = ref_glwe(module_ref, out_infos, source);
                    if assign {
                        a_ref.transfer_into(&mut out_ref);
                    }
                    let mut out_test = module_test.glwe_alloc_from_infos(out_infos);
                    out_ref.transfer_into(&mut out_test);
                    let mut sr = poisoned_scratch::<BR>(module_ref.glwe_mul_plain_tmp_bytes(&out_ref, &a_ref, &plain_ref));
                    let mut st = poisoned_scratch::<BT>(module_test.glwe_mul_plain_tmp_bytes(&out_test, &a_test, &plain_test));
                    if assign {
                        module_ref.glwe_mul_plain_assign(offset, &mut out_ref, &plain_ref, &mut sr.borrow());
                        module_test.glwe_mul_plain_assign(offset, &mut out_test, &plain_test, &mut st.borrow());
                    } else {
                        module_ref.glwe_mul_plain(offset, &mut out_ref, &a_ref, &plain_ref, &mut sr.borrow());
                        module_test.glwe_mul_plain(offset, &mut out_test, &a_test, &plain_test, &mut st.borrow());
                    }
                    let mut have = module_ref.glwe_alloc_from_infos(out_infos);
                    out_test.transfer_into(&mut have);
                    assert_glwe_eq!(
                        out_ref,
                        have,
                        "b.n()={b_n} assign={assign} rank={rank} offset={offset} a.k={a_k} res.k={}",
                        out_infos.k.as_usize()
                    );
                }
            }
        }
    }
}

/// `glwe_mul_plain_sum` agrees across backends, each side on exactly its query, poisoned, into flag-clear destinations
/// holding other bits: on both routes and mixed (constants, plaintexts of degree `n / 2`, and both alternating in one
/// call, its query taken at degree `n / 2`), over one term and over more terms
/// than a fused path takes, at mixed offsets with and without a sub-limb shift, operand and result precisions apart and
/// plaintexts of two precisions, the test side reading flag-clear twins,
/// canonical copies and wide twins of the ciphertexts, and on the transform route over left operands each side
/// prepares, under hints swapped from one term to the next and across the backends.
pub fn test_glwe_mul_plain_sum_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEMulPlain<BR, Rg> + CnvPVecAlloc<BR> + CnvOps<BR, Rg> + GLWENormalize<BR, Rg>,
    Module<BT>: GLWEMulPlain<BT, Rg> + CnvPVecAlloc<BT> + CnvOps<BT, Rg> + GLWENormalize<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());
    let (n, base2k) = (params.n, params.base2k);
    let mut source = module_ref.source([67; 32]);
    let offsets = [0, 1, base2k - 1, base2k, base2k + 1, 2 * base2k + 1];
    // Operand and result precisions: equal, a narrower operand, and a narrower result on a partial limb.
    let widths = [
        (3 * base2k - 1, 3 * base2k - 1),
        (base2k + 1, 2 * base2k + 3),
        (2 * base2k + 3, base2k - 1),
    ];
    for (&rank, (a_k, res_k)) in shapes.ranks.iter().flat_map(|rank| widths.iter().map(move |&w| (rank, w))) {
        let infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: a_k.into(),
            rank: rank.into(),
        };
        let res_infos = GLWELayout {
            k: res_k.into(),
            ..infos
        };
        let a_ref: Vec<_> = (0..offsets.len())
            .map(|_| ref_glwe(module_ref, &infos, &mut source))
            .collect();
        let a_twin: Vec<_> = a_ref
            .iter()
            .map(|a| {
                let mut twin = module_test.glwe_alloc_from_infos(&infos);
                unnormalized_twin::<BR, BT, Rg>(a, &mut twin);
                twin
            })
            .collect();
        let a_copy: Vec<_> = a_ref
            .iter()
            .map(|a| {
                let mut copy = module_test.glwe_alloc_from_infos(&infos);
                a.transfer_into(&mut copy);
                copy
            })
            .collect();
        let wide_infos = GLWELayout {
            k: (infos.k.as_usize() + base2k).into(),
            ..infos
        };
        let a_wide: Vec<_> = a_ref
            .iter()
            .map(|a| {
                let mut wide = module_test.glwe_alloc_from_infos(&wide_infos);
                module_test.glwe_fill_from_source(&mut wide, &mut source);
                wide_twin::<BR, BT, Rg>(a, &mut wide);
                wide
            })
            .collect();
        for degrees in [&[1][..], &[n / 2], &[1, n / 2]] {
            let b_n = degrees[0];
            // Plaintexts of two precisions, the widest first.
            let plain_k = |t: usize| [2 * base2k, base2k + 1][t % 2];
            let plain_infos = |b_n: usize, k: usize| GLWEPlaintextLayout {
                n: b_n.into(),
                base2k: base2k.into(),
                k: k.into(),
            };
            let b_ref: Vec<_> = (0..offsets.len())
                .map(|t| {
                    let mut pt = module_ref.glwe_plaintext_alloc_from_infos(&plain_infos(degrees[t % degrees.len()], plain_k(t)));
                    module_ref.glwe_fill_from_source(&mut pt, &mut source);
                    pt
                })
                .collect();
            let b_test: Vec<_> = b_ref
                .iter()
                .map(|pt| {
                    let mut twin = module_test.glwe_plaintext_alloc_from_infos(pt);
                    pt.transfer_into(&mut twin);
                    twin
                })
                .collect();
            let plain_infos = plain_infos(degrees.iter().copied().max().expect("one degree"), plain_k(0));
            let bytes_ref = module_ref.glwe_mul_plain_sum_tmp_bytes(&res_infos, &infos, &plain_infos);
            let bytes_test = module_test.glwe_mul_plain_sum_tmp_bytes(&res_infos, &infos, &plain_infos);
            for terms in [1, offsets.len()] {
                let mut start = ref_glwe(module_ref, &res_infos, &mut source);
                start.set_canonical(false);
                let mut out_ref = module_ref.glwe_alloc_from_infos(&res_infos);
                start.transfer_into(&mut out_ref);
                let (ar, br): (Vec<_>, Vec<_>) = (a_ref[..terms].iter().collect(), b_ref[..terms].iter().collect());
                let bt: Vec<_> = b_test[..terms].iter().collect();
                module_ref.glwe_mul_plain_sum(
                    &mut out_ref,
                    &ar,
                    &br,
                    &offsets[..terms],
                    &mut poisoned_scratch::<BR>(bytes_ref).borrow(),
                );
                for (form, a_test) in [("flag-clear", &a_twin), ("canonical", &a_copy), ("wide", &a_wide)] {
                    let mut out_test = module_test.glwe_alloc_from_infos(&res_infos);
                    start.transfer_into(&mut out_test);
                    let at: Vec<_> = a_test[..terms].iter().collect();
                    module_test.glwe_mul_plain_sum(
                        &mut out_test,
                        &at,
                        &bt,
                        &offsets[..terms],
                        &mut poisoned_scratch::<BT>(bytes_test).borrow(),
                    );
                    let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                    out_test.transfer_into(&mut have);
                    assert_glwe_eq!(
                        out_ref,
                        have,
                        "{form}: degrees={degrees:?} terms={terms} rank={rank} a.k={a_k} res.k={res_k}"
                    );
                }
                if b_n > 1 {
                    // Left operands each side prepares, under hints swapped from one term to the next and across
                    // the backends.
                    let prepare_ref = |(i, a)| {
                        let mut left = module_ref.cnv_pvec_left_alloc(n, rank + 1, infos.size(), prepare_hints(i).0);
                        let bytes = glwe_left_operand_prepare_tmp_bytes(module_ref, infos.size(), &infos);
                        glwe_left_operand_prepare(
                            module_ref,
                            &mut left,
                            a,
                            infos.k.as_usize(),
                            &mut poisoned_scratch::<BR>(bytes).borrow(),
                        );
                        left
                    };
                    let prepare_test = |(i, a)| {
                        let mut left = module_test.cnv_pvec_left_alloc(n, rank + 1, infos.size(), prepare_hints(i).1);
                        let bytes = glwe_left_operand_prepare_tmp_bytes(module_test, infos.size(), &infos);
                        glwe_left_operand_prepare(
                            module_test,
                            &mut left,
                            a,
                            infos.k.as_usize(),
                            &mut poisoned_scratch::<BT>(bytes).borrow(),
                        );
                        left
                    };
                    let left_ref: Vec<_> = a_ref[..terms].iter().enumerate().map(prepare_ref).collect();
                    let left_test: Vec<_> = a_twin[..terms].iter().enumerate().map(prepare_test).collect();
                    let mut out_ref = ref_glwe(module_ref, &res_infos, &mut source);
                    out_ref.set_canonical(false);
                    let mut out_test = module_test.glwe_alloc_from_infos(&res_infos);
                    out_ref.transfer_into(&mut out_test);
                    let (lr, lt): (Vec<_>, Vec<_>) = (left_ref.iter().collect(), left_test.iter().collect());
                    module_ref.glwe_mul_plain_sum(
                        &mut out_ref,
                        &lr,
                        &br,
                        &offsets[..terms],
                        &mut poisoned_scratch::<BR>(bytes_ref).borrow(),
                    );
                    module_test.glwe_mul_plain_sum(
                        &mut out_test,
                        &lt,
                        &bt,
                        &offsets[..terms],
                        &mut poisoned_scratch::<BT>(bytes_test).borrow(),
                    );
                    let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                    out_test.transfer_into(&mut have);
                    assert_glwe_eq!(out_ref, have, "prepared: terms={terms} rank={rank} a.k={a_k} res.k={res_k}");
                }
            }
        }
    }
}

/// The summed product of prepared ciphertexts by prepared plaintexts read through Galois elements, each call on exactly
/// its scratch: one term through `1` is `glwe_mul_plain` of the two sources and one through `5` is `glwe_mul_plain` of
/// the ciphertext by the plaintext's automorphism, bit for bit; three terms through `1`, `5` and `-1` agree across
/// backends, the two sides preparing under swapped hints, the test side from unnormalized twins, and equal on each
/// backend the DFT forms, the first term then the other two added, finished per column, the reference side on the
/// accumulator the sum spans and the test side on one limb more; an even element panics before `res` changes.
fn test_glwe_mul_prepared_plain_sum_case<BR, BT, Rg: Ring>(
    params: &TestParams,
    infos: &GLWELayout,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    source: &mut Source,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEMulPlain<BR, Rg>
        + GLWEMulPreparedPlainSum<BR, Rg>
        + GLWEAdd<BR, Rg>
        + CnvPVecAlloc<BR>
        + CnvOps<BR, Rg>
        + GLWENormalize<BR, Rg>
        + GLWEBytesOf<BR>
        + VecZnxAutomorphism<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxIdftNormalize<BR, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    Module<BT>: GLWEMulPreparedPlainSum<BT, Rg>
        + CnvPVecAlloc<BT>
        + CnvOps<BT, Rg>
        + GLWENormalize<BT, Rg>
        + GLWEBytesOf<BT>
        + VecZnxDftAlloc<BT>
        + VecZnxIdftNormalize<BT, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    const GALOIS: [i64; 3] = [1, 5, -1];
    let (n, k, rank, base2k) = (infos.n.as_usize(), infos.k.as_usize(), infos.rank, infos.base2k);
    let (cols, size) = (rank.as_usize() + 1, k.div_ceil(base2k.as_usize()));
    let (hint, other) = crate::test_suite::prepare_hints(k);
    let (mut cts, mut plains) = (Vec::new(), Vec::new());
    let (mut a_ref, mut a_test, mut b_ref, mut b_test) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in GALOIS {
        let ct = ref_glwe(module_ref, infos, source);
        let mut twin = module_test.glwe_alloc_from_infos(infos);
        unnormalized_twin::<BR, BT, Rg>(&ct, &mut twin);
        let mut plain = module_ref.glwe_plaintext_alloc_from_infos(infos);
        module_ref.glwe_fill_from_source(&mut plain, source);
        let mut plain_test = module_test.glwe_plaintext_alloc_from_infos(infos);
        plain.transfer_into(&mut plain_test);

        let mut left_ref = module_ref.cnv_pvec_left_alloc(n, cols, size, hint);
        let mut left_test = module_test.cnv_pvec_left_alloc(n, cols, size, other);
        let mut right_ref = module_ref.cnv_pvec_right_alloc(n, 1, size, other);
        let mut right_test = module_test.cnv_pvec_right_alloc(n, 1, size, hint);
        let bytes = glwe_left_operand_prepare_tmp_bytes(module_ref, size, infos);
        glwe_left_operand_prepare(module_ref, &mut left_ref, &ct, k, &mut poisoned_scratch::<BR>(bytes).borrow());
        let bytes = glwe_left_operand_prepare_tmp_bytes(module_test, size, infos);
        glwe_left_operand_prepare(
            module_test,
            &mut left_test,
            &twin,
            k,
            &mut poisoned_scratch::<BT>(bytes).borrow(),
        );
        let bytes = glwe_right_operand_prepare_tmp_bytes(module_ref, size, &plain);
        glwe_right_operand_prepare(
            module_ref,
            &mut right_ref,
            &plain,
            k,
            &mut poisoned_scratch::<BR>(bytes).borrow(),
        );
        let bytes = glwe_right_operand_prepare_tmp_bytes(module_test, size, &plain_test);
        glwe_right_operand_prepare(
            module_test,
            &mut right_test,
            &plain_test,
            k,
            &mut poisoned_scratch::<BT>(bytes).borrow(),
        );

        cts.push(ct);
        plains.push(plain);
        a_ref.push(left_ref);
        a_test.push(left_test);
        b_ref.push(right_ref);
        b_test.push(right_test);
    }
    let mut rotated = module_ref.glwe_plaintext_alloc_from_infos(infos);
    module_ref.vec_znx_automorphism(
        1,
        5,
        &mut vec_znx_backend_mut::<BR, Rg>(&mut rotated.data),
        0,
        &vec_znx_backend_ref::<BR, Rg>(&plains[0].data),
        0,
    );
    let (a_refs, b_refs): (Vec<&_>, Vec<&_>) = (a_ref.iter().collect(), b_ref.iter().collect());
    let (a_tests, b_tests): (Vec<&_>, Vec<&_>) = (a_test.iter().collect(), b_test.iter().collect());

    for offset in [0, params.base2k - 1, params.base2k] {
        for (g, plain) in [(1, &plains[0]), (5, &rotated)] {
            let mut want = module_ref.glwe_alloc_from_infos(infos);
            let mut have = module_ref.glwe_alloc_from_infos(infos);
            let bytes = module_ref.glwe_mul_plain_tmp_bytes(&want, &cts[0], plain);
            module_ref.glwe_mul_plain(offset, &mut want, &cts[0], plain, &mut poisoned_scratch::<BR>(bytes).borrow());
            let bytes = module_ref.glwe_mul_prepared_plain_sum_tmp_bytes(&have, size, size);
            module_ref.glwe_mul_prepared_plain_sum(
                offset,
                &mut have,
                &a_refs[..1],
                size,
                &b_refs[..1],
                size,
                &[g],
                base2k,
                &mut poisoned_scratch::<BR>(bytes).borrow(),
            );
            assert_glwe_eq!(
                want,
                have,
                "glwe_mul_prepared_plain_sum versus glwe_mul_plain: g={g} k={k} rank={rank:?} offset={offset}"
            );
        }

        let mut res_ref = ref_glwe(module_ref, infos, source);
        let mut res_test = module_test.glwe_alloc_from_infos(infos);
        res_ref.transfer_into(&mut res_test);
        let bytes = module_ref.glwe_mul_prepared_plain_sum_tmp_bytes(&res_ref, size, size);
        module_ref.glwe_mul_prepared_plain_sum(
            offset,
            &mut res_ref,
            &a_refs,
            size,
            &b_refs,
            size,
            &GALOIS,
            base2k,
            &mut poisoned_scratch::<BR>(bytes).borrow(),
        );
        let bytes = module_test.glwe_mul_prepared_plain_sum_tmp_bytes(&res_test, size, size);
        module_test.glwe_mul_prepared_plain_sum(
            offset,
            &mut res_test,
            &a_tests,
            size,
            &b_tests,
            size,
            &GALOIS,
            base2k,
            &mut poisoned_scratch::<BT>(bytes).borrow(),
        );
        let mut have = module_ref.glwe_alloc_from_infos(infos);
        res_test.transfer_into(&mut have);
        assert_glwe_eq!(
            res_ref,
            have,
            "glwe_mul_prepared_plain_sum, three terms: k={k} rank={rank:?} offset={offset}"
        );

        let (cnv_offset_hi, _) = cnv_offset_to_limb_offset(offset, base2k.as_usize());
        let mut dft_ref = ref_glwe(module_ref, infos, source);
        let mut dft_test = module_test.glwe_alloc_from_infos(infos);
        dft_ref.transfer_into(&mut dft_test);
        plain_sum_dft(
            module_ref,
            offset,
            &mut dft_ref,
            &a_refs,
            &b_refs,
            size,
            2 * size - cnv_offset_hi,
            base2k,
        );
        plain_sum_dft(
            module_test,
            offset,
            &mut dft_test,
            &a_tests,
            &b_tests,
            size,
            2 * size - cnv_offset_hi + 1,
            base2k,
        );
        assert_glwe_eq!(
            res_ref,
            dft_ref,
            "glwe_mul_prepared_plain_sum_dft versus glwe_mul_prepared_plain_sum: k={k} rank={rank:?} offset={offset}"
        );
        dft_test.transfer_into(&mut have);
        assert_glwe_eq!(
            res_ref,
            have,
            "glwe_mul_prepared_plain_sum_dft, three terms: k={k} rank={rank:?} offset={offset}"
        );
    }

    // The accumulate form, at offsets whose fraction of a limb is negative (below one limb), zero and positive: into a
    // zero `res` it is the sum itself, bit for bit; from any `res` it is the sum rounded losslessly, one limb wider than
    // its product, plus `res`, rounded once at `res.k()`; and both backends agree.
    for offset in [0, params.base2k - 1, params.base2k, params.base2k + 3, 2 * params.base2k + 1] {
        let mut sum = module_ref.glwe_alloc_from_infos(infos);
        let bytes = module_ref.glwe_mul_prepared_plain_sum_tmp_bytes(&sum, size, size);
        module_ref.glwe_mul_prepared_plain_sum(
            offset,
            &mut sum,
            &a_refs,
            size,
            &b_refs,
            size,
            &GALOIS,
            base2k,
            &mut poisoned_scratch::<BR>(bytes).borrow(),
        );
        let mut from_zero = module_ref.glwe_alloc_from_infos(infos);
        let bytes = module_ref.glwe_mul_prepared_plain_sum_add_tmp_bytes(&from_zero, size, size);
        module_ref.glwe_mul_prepared_plain_sum_add(
            offset,
            &mut from_zero,
            &a_refs,
            size,
            &b_refs,
            size,
            &GALOIS,
            base2k,
            &mut poisoned_scratch::<BR>(bytes).borrow(),
        );
        assert_glwe_eq!(
            sum,
            from_zero,
            "glwe_mul_prepared_plain_sum_add into zero versus the sum: k={k} rank={rank:?} offset={offset}"
        );

        for lazy in [false, true] {
            let fresh = ref_glwe(module_ref, infos, source);
            let mut acc_ref = module_ref.glwe_alloc_from_infos(infos);
            let mut acc_test = module_test.glwe_alloc_from_infos(infos);
            if lazy {
                unnormalized_twin::<BR, BR, Rg>(&fresh, &mut acc_ref);
                unnormalized_twin::<BR, BT, Rg>(&fresh, &mut acc_test);
            } else {
                fresh.transfer_into(&mut acc_ref);
                fresh.transfer_into(&mut acc_test);
            }
            let mut composed = module_ref.glwe_alloc_from_infos(infos);
            {
                let wide = GLWELayout {
                    k: TorusPrecision(((2 * size + 1) * base2k.as_usize()) as u32),
                    ..*infos
                };
                let mut lossless = module_ref.glwe_alloc_from_infos(&wide);
                let bytes = module_ref.glwe_mul_prepared_plain_sum_tmp_bytes(&lossless, size, size);
                module_ref.glwe_mul_prepared_plain_sum(
                    offset,
                    &mut lossless,
                    &a_refs,
                    size,
                    &b_refs,
                    size,
                    &GALOIS,
                    base2k,
                    &mut poisoned_scratch::<BR>(bytes).borrow(),
                );
                module_ref.glwe_add_assign(&mut lossless, &acc_ref);
                let bytes = module_ref.glwe_normalize_tmp_bytes();
                module_ref.glwe_normalize(&mut composed, &lossless, &mut poisoned_scratch::<BR>(bytes).borrow());
            }
            let bytes = module_ref.glwe_mul_prepared_plain_sum_add_tmp_bytes(&acc_ref, size, size);
            module_ref.glwe_mul_prepared_plain_sum_add(
                offset,
                &mut acc_ref,
                &a_refs,
                size,
                &b_refs,
                size,
                &GALOIS,
                base2k,
                &mut poisoned_scratch::<BR>(bytes).borrow(),
            );
            let bytes = module_test.glwe_mul_prepared_plain_sum_add_tmp_bytes(&acc_test, size, size);
            module_test.glwe_mul_prepared_plain_sum_add(
                offset,
                &mut acc_test,
                &a_tests,
                size,
                &b_tests,
                size,
                &GALOIS,
                base2k,
                &mut poisoned_scratch::<BT>(bytes).borrow(),
            );
            assert_glwe_eq!(
                composed,
                acc_ref,
                "glwe_mul_prepared_plain_sum_add versus the lossless sum plus res: k={k} rank={rank:?} offset={offset} lazy={lazy}"
            );
            let mut have = module_ref.glwe_alloc_from_infos(infos);
            acc_test.transfer_into(&mut have);
            assert_glwe_eq!(
                acc_ref,
                have,
                "glwe_mul_prepared_plain_sum_add, three terms: k={k} rank={rank:?} offset={offset} lazy={lazy}"
            );
        }
    }

    let mut res = ref_glwe(module_ref, infos, source);
    let mut before = module_ref.glwe_alloc_from_infos(infos);
    res.transfer_into(&mut before);
    let bytes = module_ref.glwe_mul_prepared_plain_sum_tmp_bytes(&res, size, size);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        module_ref.glwe_mul_prepared_plain_sum(
            0,
            &mut res,
            &a_refs,
            size,
            &b_refs,
            size,
            &[1, 4, 5],
            base2k,
            &mut poisoned_scratch::<BR>(bytes).borrow(),
        )
    }))
    .is_err();
    assert!(panicked, "glwe_mul_prepared_plain_sum accepted an even Galois element");
    assert_eq!(
        res, before,
        "glwe_mul_prepared_plain_sum changed res before rejecting an even Galois element"
    );
}

/// `res` = the three-term sum by [`GLWEMulPreparedPlainSum::glwe_mul_prepared_plain_sum_dft`] of the first term,
/// [`GLWEMulPreparedPlainSum::glwe_mul_prepared_plain_sum_dft_add`] of the other two, into an accumulator of `acc_size`
/// limbs, then one `vec_znx_idft_normalize` per column, each call on exactly its scratch.
#[allow(clippy::too_many_arguments)]
fn plain_sum_dft<BE, R, AP, BP, Rg: Ring>(
    module: &Module<BE>,
    cnv_offset: usize,
    res: &mut R,
    a: &[&AP],
    b: &[&BP],
    size: usize,
    acc_size: usize,
    base2k: Base2K,
) where
    BE: Backend,
    Module<BE>: GLWEMulPreparedPlainSum<BE, Rg> + VecZnxDftAlloc<BE> + VecZnxIdftNormalize<BE, Rg> + VecZnxIdftNormalizeTmpBytes,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
    AP: CnvPVecLToBackendRef<BE, Rg>,
    BP: CnvPVecRToBackendRef<BE, Rg>,
{
    const GALOIS: [i64; 3] = [1, 5, -1];
    let (_, cnv_offset_lo) = cnv_offset_to_limb_offset(cnv_offset, base2k.as_usize());
    let cols = res.rank().as_usize() + 1;
    let mut acc = module.vec_znx_dft_alloc(res.n().as_usize(), cols, acc_size);
    let bytes = module.glwe_mul_prepared_plain_sum_dft_tmp_bytes(acc_size, size, size);
    module.glwe_mul_prepared_plain_sum_dft(
        cnv_offset,
        &mut acc.to_backend_mut(),
        &a[..1],
        size,
        &b[..1],
        size,
        &GALOIS[..1],
        base2k,
        &mut poisoned_scratch::<BE>(bytes).borrow(),
    );
    let bytes = module.glwe_mul_prepared_plain_sum_dft_add_tmp_bytes(acc_size, size, size);
    module.glwe_mul_prepared_plain_sum_dft_add(
        cnv_offset,
        &mut acc.to_backend_mut(),
        &a[1..],
        size,
        &b[1..],
        size,
        &GALOIS[1..],
        base2k,
        &mut poisoned_scratch::<BE>(bytes).borrow(),
    );
    let (res_base2k, res_k) = (res.base2k().as_usize(), res.k().as_usize());
    let mut scratch = poisoned_scratch::<BE>(module.vec_znx_idft_normalize_tmp_bytes(res.size(), acc.size()));
    for col in 0..cols {
        module.vec_znx_idft_normalize(
            1,
            &mut res.to_backend_mut().data,
            res_base2k,
            res_k,
            cnv_offset_lo,
            col,
            &mut acc.to_backend_mut(),
            col,
            base2k.as_usize(),
            None,
            &mut [],
            &mut scratch.borrow(),
        );
    }
    res.set_canonical(true);
}

/// GGSW rotation visits every row, including the in-place mutation variant.
pub fn test_ggsw_rotate_parity<BR, BT>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend,
    BT: ParityBackend,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GGSWRotate<BR>,
    Module<BT>: GGSWRotate<BT>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    let mut source = module_ref.source([61; 32]);
    for &rank in &shapes.ranks {
        let infos = crate::layouts::GGSWLayout {
            n: (params.n as u32).into(),
            base2k: (params.base2k as u32).into(),
            dnum: 3u32.into(),
            k_digit: crate::layouts::k_digit_of(params.base2k, 2usize),
            k_aux: (2 * params.base2k as u32 + 1).into(),
            rank: (rank as u32).into(),
        };
        let mut a_ref = module_ref.ggsw_alloc_from_infos(&infos);
        for row in 0..infos.dnum.as_usize() {
            for col in 0..rank + 1 {
                module_ref.glwe_fill_from_source(&mut a_ref.at_view_mut(row, col), &mut source);
            }
        }
        let mut a_test = module_test.ggsw_alloc_from_infos(&infos);
        a_ref.transfer_into(&mut a_test);
        for k in [-5i64, 0, 1, params.n as i64, 2 * params.n as i64 + 1] {
            let mut out_ref = module_ref.ggsw_alloc_from_infos(&infos);
            let mut out_test = module_test.ggsw_alloc_from_infos(&infos);
            module_ref.ggsw_rotate(k, &mut out_ref, &a_ref);
            module_test.ggsw_rotate(k, &mut out_test, &a_test);
            let mut have = module_ref.ggsw_alloc_from_infos(&infos);
            out_test.transfer_into(&mut have);
            assert_eval_eq!(out_ref, have, "ggsw_rotate rank={rank} k={k}");
            a_ref.transfer_into(&mut out_ref);
            a_ref.transfer_into(&mut out_test);
            module_ref.ggsw_rotate_assign(
                k,
                &mut out_ref,
                &mut poisoned_scratch::<BR>(module_ref.ggsw_rotate_tmp_bytes()).borrow(),
            );
            module_test.ggsw_rotate_assign(
                k,
                &mut out_test,
                &mut poisoned_scratch::<BT>(module_test.ggsw_rotate_tmp_bytes()).borrow(),
            );
            out_test.transfer_into(&mut have);
            assert_eval_eq!(out_ref, have, "ggsw_rotate_assign rank={rank} k={k}");
        }
    }
}
