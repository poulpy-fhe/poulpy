//! Exact arithmetic parity on canonical coefficients, independent of encryption.
use super::{
    helpers::*,
    keys::{key_layout, prepared_automorphism_key},
};
use crate::{
    CKKSCompositionError, CKKSError, CKKSInfos, CKKSLayout, GLWEPlaintextMeta, Scale, SetCKKSInfos, SlotLayout, SlotsKind,
    api::{CKKSDotProductOps, CKKSModuleInfos},
    oep::*,
    test_suite::{CKKSTestParams, helpers::QueryLog},
};
use poulpy_core::{
    CoreError, GLWEAdd, GLWEFill,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWETensorKeyPreparedFactory},
    layouts::*,
    oep::GLWENormalizeImpl,
};
use poulpy_hal::{
    api::VecZnxDftAlloc,
    layouts::{Backend, Module, PrepareHint, Ring, Standard, VecZnxDftToBackendMut},
};
use std::collections::HashMap;

pub trait ArithmeticParityBackend<Rg: Ring>:
    Backend<ZnxWord = i64>
    + CKKSAddImpl<Rg>
    + CKKSSubImpl<Rg>
    + CKKSCopyImpl<Rg>
    + CKKSNegImpl<Rg>
    + CKKSPow2Impl<Rg>
    + GLWENormalizeImpl<Rg>
{
}
impl<BE, Rg: Ring> ArithmeticParityBackend<Rg> for BE where
    BE: Backend<ZnxWord = i64>
        + CKKSAddImpl<Rg>
        + CKKSSubImpl<Rg>
        + CKKSCopyImpl<Rg>
        + CKKSNegImpl<Rg>
        + CKKSPow2Impl<Rg>
        + GLWENormalizeImpl<Rg>
{
}

/// A CKKS layout at the parameter set's degree and radix.
pub fn layout(params: CKKSTestParams, rank: usize, k: usize, delta: usize, sparse: usize, slots: SlotsKind) -> CKKSLayout {
    CKKSLayout {
        glwe_layout: GLWELayout {
            n: params.n.into(),
            base2k: params.base2k.into(),
            k: k.into(),
            rank: rank.into(),
        },
        meta: GLWEPlaintextMeta {
            scale: Scale::Log(delta),
            slots,
            log_sparsity: sparse,
            slot_layout: SlotLayout::Full,
        },
    }
}

fn arithmetic<BE: ArithmeticParityBackend<Rg>, Rg: Ring>(
    params: CKKSTestParams,
    floor: usize,
    module: &Module<BE>,
) -> Vec<(&'static str, Snapshot)>
where
    Module<BE>: GLWEFill<BE, Rg>,
{
    let b = params.base2k;
    let mut results = Vec::new();
    {
        let rank = params.rank;
        for (sparse, slots) in [(0, SlotsKind::Complex), (2, SlotsKind::Real)] {
            for delta_difference in [0, 3] {
                let la = layout(params, rank, 3 * b + 5, b - 1, sparse, slots);
                let lb = layout(
                    params,
                    rank,
                    3 * b + 1,
                    b - 1 + delta_difference,
                    if delta_difference == 0 { sparse } else { 0 },
                    if delta_difference == 0 { slots } else { SlotsKind::Complex },
                );
                let a = fixture_ciphertext(module, &la, 31);
                let rhs = fixture_ciphertext(module, &lb, 32);
                let before_a = snapshot::<BE, _, Rg>(&a);
                let before_b = snapshot::<BE, _, Rg>(&rhs);
                // `ckks_double_into` is the lazy `a + a` at the source's width and
                // `ckks_mul_pow2_into` by one bit below it, equal once normalized.
                for (width, lazy) in [(3 * b + 5, true), (2 * b + 3, false)] {
                    let dst = layout(params, rank, width, b - 1, 0, SlotsKind::Complex);
                    let mut doubled = fixture_ciphertext(module, &dst, 31);
                    let mut shifted = fixture_ciphertext(module, &dst, 31);
                    let bytes = BE::ckks_double_tmp_bytes(module, doubled.max_size());
                    with_scratch::<BE, _>(bytes, |scratch| BE::ckks_double_into(module, &mut doubled, &a, scratch)).unwrap();
                    let raw = snapshot::<BE, _, Rg>(&doubled);
                    assert_eq!(raw.canonical, !lazy, "double_into k={width}");
                    results.push(("ckks_double_into", raw));
                    with_scratch::<BE, _>(BE::glwe_normalize_tmp_bytes(module), |scratch| {
                        BE::glwe_normalize_assign(module, &mut doubled, scratch)
                    });
                    with_scratch::<BE, _>(bytes, |scratch| BE::ckks_mul_pow2_into(module, 1, &mut shifted, &a, scratch)).unwrap();
                    assert_eq!(
                        snapshot::<BE, _, Rg>(&doubled).digits,
                        snapshot::<BE, _, Rg>(&shifted).digits,
                        "double_into k={width} differs from mul_pow2 by one bit"
                    );
                }
                // Plaintexts at the ring's degree, a quarter of it, and below the floor of either backend down to 1.
                let below_floor = (0..floor.ilog2().max(1)).map(|log| (2 * b + 3, 1usize << log));
                for (width, pt_n) in [(2 * b + 3, params.n), (4 * b + 1, params.n), (2 * b + 3, params.n / 4)]
                    .into_iter()
                    .chain(below_floor)
                {
                    let out_layout = layout(params, rank, width, b - 1, 0, SlotsKind::Complex);
                    let mut pt_layout = layout(params, 0, b + 3, b - 1, sparse, slots);
                    pt_layout.glwe_layout.n = pt_n.into();
                    let pt = fixture_plaintext(module, &pt_layout, 33);
                    let before_pt = snapshot::<BE, _, Rg>(&pt);
                    macro_rules! run {
                ($method:ident, $query:ident, $initial:expr, [$($arg:expr),*]) => {
                    run!($method, $query, $initial, []; [$($arg),*])
                };
                ($method:ident, $query:ident, $initial:expr, [$($lead:expr),*]; [$($arg:expr),*]) => {{
                    let mut out = fixture_ciphertext(module, &$initial, 31);
                    let bytes = BE::$query(module, out.max_size());
                    with_scratch::<BE,_>(bytes, |scratch| BE::$method(module, $($lead,)* &mut out, $($arg,)* scratch)).unwrap();
                    results.push((stringify!($method), snapshot::<BE,_, Rg>(&out)));
                }};
            }
                    run!(ckks_add_into, ckks_add_tmp_bytes, out_layout, [&a, &rhs]);
                    run!(ckks_add_assign, ckks_add_tmp_bytes, la, [&rhs]);
                    run!(ckks_add_one_assign, ckks_add_one_tmp_bytes, la, []);
                    run!(ckks_add_into, ckks_add_tmp_bytes, out_layout, [&a, &pt]);
                    run!(ckks_add_assign, ckks_add_tmp_bytes, la, [&pt]);
                    run!(ckks_sub_into, ckks_sub_tmp_bytes, out_layout, [&a, &rhs]);
                    run!(ckks_sub_assign, ckks_sub_tmp_bytes, la, [&rhs]);
                    run!(ckks_sub_one_assign, ckks_sub_one_tmp_bytes, la, []);
                    run!(ckks_sub_into, ckks_sub_tmp_bytes, out_layout, [&a, &pt]);
                    run!(ckks_sub_assign, ckks_sub_tmp_bytes, la, [&pt]);
                    {
                        let mut out = fixture_ciphertext(module, &out_layout, 31);
                        let bytes = BE::ckks_copy_tmp_bytes(module, &out, &a);
                        with_scratch::<BE, _>(bytes, |scratch| BE::ckks_copy(module, &mut out, &a, scratch)).unwrap();
                        results.push(("ckks_copy", snapshot::<BE, _, Rg>(&out)));
                    }
                    run!(ckks_neg_into, ckks_neg_tmp_bytes, out_layout, [&a]);
                    run!(ckks_double_into, ckks_double_tmp_bytes, out_layout, [&a]);
                    let mut neg = fixture_ciphertext(module, &la, 31);
                    BE::ckks_neg_assign(module, &mut neg).unwrap();
                    results.push(("neg_assign", snapshot::<BE, _, Rg>(&neg)));
                    for bits in [0, 1, b + 1] {
                        run!(ckks_mul_pow2_into, ckks_mul_pow2_tmp_bytes, out_layout, [bits]; [&a]);
                        run!(ckks_mul_pow2_assign, ckks_mul_pow2_tmp_bytes, la, [bits]; []);
                        run!(ckks_div_pow2_into, ckks_div_pow2_tmp_bytes, out_layout, [bits]; [&a]);
                        let mut div = fixture_ciphertext(module, &la, 31);
                        BE::ckks_div_pow2_assign(module, bits, &mut div).unwrap();
                        results.push(("div_pow2_assign", snapshot::<BE, _, Rg>(&div)));
                    }
                    assert_eq!(before_a, snapshot::<BE, _, Rg>(&a), "arithmetic changed source a");
                    assert_eq!(before_b, snapshot::<BE, _, Rg>(&rhs), "arithmetic changed source b");
                    assert_eq!(before_pt, snapshot::<BE, _, Rg>(&pt), "arithmetic changed plaintext");
                }
                // A metadata-only budget failure must not change the destination.
                let mut out = fixture_ciphertext(module, &la, 31);
                let before = snapshot::<BE, _, Rg>(&out);
                let bits = out.log_budget() + 1;
                assert!(BE::ckks_div_pow2_assign(module, bits, &mut out).is_err());
                assert_eq!(before, snapshot::<BE, _, Rg>(&out));
            }
        }
    }
    // All these reference contracts reject a result too narrow for its scale
    // before mutating coefficient storage or semantic metadata.
    let source_layout = layout(params, 1, 3 * b + 5, 2 * b + 1, 0, SlotsKind::Complex);
    let source = fixture_ciphertext(module, &source_layout, 71);
    let narrow = layout(params, 1, 1, 0, 0, SlotsKind::Real);
    macro_rules! rejects {
        ($method:ident, [$($arg:expr),*]) => {
            rejects!($method, []; [$($arg),*])
        };
        ($method:ident, [$($lead:expr),*]; [$($arg:expr),*]) => {{
            let mut out = fixture_ciphertext(module, &narrow, 72);
            let unchanged = snapshot::<BE,_, Rg>(&out);
            assert!(with_scratch::<BE,_>(0,|scratch|BE::$method(module,$($lead,)*&mut out,$($arg,)*scratch)).is_err(), stringify!($method));
            assert_eq!(unchanged,snapshot::<BE,_, Rg>(&out), "failed {} mutated its destination", stringify!($method));
        }};
    }
    rejects!(ckks_add_into, [&source, &source]);
    rejects!(ckks_sub_into, [&source, &source]);
    {
        let mut out = fixture_ciphertext(module, &narrow, 72);
        let unchanged = snapshot::<BE, _, Rg>(&out);
        assert!(with_scratch::<BE, _>(0, |scratch| BE::ckks_copy(module, &mut out, &source, scratch)).is_err());
        assert_eq!(unchanged, snapshot::<BE, _, Rg>(&out), "failed copy mutated its destination");
    }
    rejects!(ckks_neg_into, [&source]);
    rejects!(ckks_mul_pow2_into, [0]; [&source]);
    rejects!(ckks_div_pow2_into, [0]; [&source]);
    results
}

/// All add/sub carry variants, copy, negation and powers of two, with unequal
/// widths, rank, sparsity and slot metadata.
pub fn test_arithmetic_parity<BR: ArithmeticParityBackend<Rg>, BT: ArithmeticParityBackend<Rg>, F, Rg: Ring>(
    params: CKKSTestParams,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    Module<BR>: GLWEFill<BR, Rg>,
    Module<BT>: GLWEFill<BT, Rg>,
{
    let _scalar = std::marker::PhantomData::<F>;
    let floor = BR::MIN_DEGREE.max(BT::MIN_DEGREE);
    let want = arithmetic(params, floor, module_ref);
    assert_untagged(
        "arithmetic",
        want.iter()
            .filter(|(label, _)| !label.contains("copy"))
            .map(|(_, output)| output),
    );
    assert_eq!(want, arithmetic(params, floor, module_test));
}

fn imaginary<BE: Backend<ZnxWord = i64> + CKKSImagImpl>(
    params: CKKSTestParams,
    module: &Module<BE>,
) -> Vec<(&'static str, Snapshot)>
where
    Module<BE>: GLWEFill<BE>,
{
    let b = params.base2k;
    let rank = params.rank;
    let mut results = Vec::new();
    for (sparse, slots) in [(0, SlotsKind::Complex), (2, SlotsKind::Real)] {
        let la = layout(params, rank, 3 * b + 5, b - 1, sparse, slots);
        let a = fixture_ciphertext(module, &la, 31);
        let before = snapshot::<BE, _, Standard>(&a);
        for width in [2 * b + 3, 4 * b + 1] {
            let out_layout = layout(params, rank, width, b - 1, 0, SlotsKind::Complex);
            macro_rules! run {
                ($method:ident, $query:ident, $initial:expr, [$($arg:expr),*]) => {{
                    let mut out = fixture_ciphertext(module, &$initial, 31);
                    let bytes = BE::$query(module, out.max_size());
                    with_scratch::<BE, _>(bytes, |scratch| BE::$method(module, &mut out, $($arg,)* scratch)).unwrap();
                    results.push((stringify!($method), snapshot::<BE, _, Standard>(&out)));
                }};
            }
            run!(ckks_mul_i_into, ckks_mul_i_tmp_bytes, out_layout, [&a]);
            run!(ckks_mul_i_assign, ckks_mul_i_tmp_bytes, la, []);
            run!(ckks_div_i_into, ckks_div_i_tmp_bytes, out_layout, [&a]);
            run!(ckks_div_i_assign, ckks_div_i_tmp_bytes, la, []);
        }
        assert_eq!(
            before,
            snapshot::<BE, _, Standard>(&a),
            "imaginary-unit multiplication changed its source"
        );
    }
    // Both reject a result too narrow for its scale before mutating it.
    let source = fixture_ciphertext(module, &layout(params, 1, 3 * b + 5, 2 * b + 1, 0, SlotsKind::Complex), 71);
    let narrow = layout(params, 1, 1, 0, 0, SlotsKind::Real);
    macro_rules! rejects {
        ($method:ident) => {{
            let mut out = fixture_ciphertext(module, &narrow, 72);
            let unchanged = snapshot::<BE, _, Standard>(&out);
            assert!(
                with_scratch::<BE, _>(0, |scratch| BE::$method(module, &mut out, &source, scratch)).is_err(),
                stringify!($method)
            );
            assert_eq!(
                unchanged,
                snapshot::<BE, _, Standard>(&out),
                "failed {} mutated its destination",
                stringify!($method)
            );
        }};
    }
    rejects!(ckks_mul_i_into);
    rejects!(ckks_div_i_into);
    results
}

/// Multiplication and division by the imaginary unit, standard ring only.
pub fn test_imag_parity<BR, BT, F>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSImagImpl,
    BT: Backend<ZnxWord = i64> + CKKSImagImpl,
    Module<BR>: GLWEFill<BR>,
    Module<BT>: GLWEFill<BT>,
{
    let _scalar = std::marker::PhantomData::<F>;
    let want = imaginary(params, module_ref);
    assert_untagged(
        "imaginary",
        want.iter()
            .filter(|(label, _)| !label.contains("copy"))
            .map(|(_, output)| output),
    );
    assert_eq!(want, imaginary(params, module_test));
}

fn products<BE, Rg: Ring>(params: CKKSTestParams, floor: usize, module: &Module<BE>) -> Vec<(&'static str, Snapshot)>
where
    BE: Backend<ZnxWord = i64> + CKKSMulImpl<Rg>,
    Module<BE>: GLWETensorKeyPreparedFactory<BE, Rg>
        + GLWEFill<BE, Rg>
        + GLWEAdd<BE, Rg>
        + CKKSDotProductOps<BE, Rg>
        + VecZnxDftAlloc<BE>,
{
    use super::keys::{key_layout, prepared_tensor_key};
    let b = params.base2k;
    let mut results = Vec::new();
    {
        let rank = params.rank;
        for (dsize, lazy) in [(1, false), (2, true)] {
            let la = layout(params, rank, 4 * b + 5, b - 1, 2, SlotsKind::Real);
            let lb = layout(params, rank, 4 * b + 1, b + 1, 0, SlotsKind::Complex);
            let a = fixture_operand(module, &la, 51, lazy);
            let rhs = fixture_operand(module, &lb, 52, lazy);
            let before_a = snapshot::<BE, _, Rg>(&a);
            let before_b = snapshot::<BE, _, Rg>(&rhs);
            let key_infos = key_layout(params.n, b, 4 * b + 5, dsize, rank * (rank + 1) / 2, rank);
            let key = prepared_tensor_key(module, &key_infos, 53);
            let left = with_scratch::<BE, _>(BE::ckks_left_operand_prepare_tmp_bytes(module, &a), |scratch| {
                BE::ckks_left_operand_prepare_alloc(module, &a, PrepareHint::Reuse, scratch)
            })
            .unwrap();
            let right = with_scratch::<BE, _>(BE::ckks_right_operand_prepare_tmp_bytes(module, &rhs), |scratch| {
                BE::ckks_right_operand_prepare_alloc(module, &rhs, PrepareHint::OneShot, scratch)
            })
            .unwrap();
            for width in [2 * b + 3, 5 * b + 1] {
                let lr = layout(params, rank, width, b - 1, 0, SlotsKind::Complex);
                let mut out = fixture_ciphertext(module, &lr, 99);
                let bytes = BE::ckks_mul_tmp_bytes(module, &out, &a, &rhs, &key);
                with_scratch::<BE, _>(bytes, |scratch| BE::ckks_mul_into(module, &mut out, &a, &rhs, &key, scratch)).unwrap();
                results.push(("mul_into", snapshot::<BE, _, Rg>(&out)));
                let mut out = fixture_ciphertext(module, &lr, 99);
                let bytes = BE::ckks_square_tmp_bytes(module, &out, &a, &key);
                with_scratch::<BE, _>(bytes, |scratch| BE::ckks_square_into(module, &mut out, &a, &key, scratch)).unwrap();
                results.push(("square_into", snapshot::<BE, _, Rg>(&out)));
                // Sides of other widths and scales than each other, prepared from the operands, lazy or not.
                for pairs in [1, 2] {
                    let mut want = fixture_ciphertext(module, &lr, 99);
                    let bytes = module.ckks_dot_product_tmp_bytes(pairs, &want, &a, &rhs, &key);
                    with_scratch::<BE, _>(bytes, |scratch| {
                        module.ckks_dot_product(&mut want, &vec![&a; pairs], &vec![&rhs; pairs], &key, scratch)
                    })
                    .unwrap();
                    let mut have = fixture_ciphertext(module, &lr, 99);
                    let bytes = module.ckks_dot_product_prepared_tmp_bytes(pairs, &have, &left, &right, &key);
                    with_scratch::<BE, _>(bytes, |scratch| {
                        module.ckks_dot_product_prepared(&mut have, &vec![&left; pairs], &vec![&right; pairs], &key, scratch)
                    })
                    .unwrap();
                    let want = snapshot::<BE, _, Rg>(&want);
                    assert_eq!(snapshot::<BE, _, Rg>(&have), want, "prepared dot product of {pairs} pairs");
                    results.push(("dot_product_prepared", want));
                }
            }
            let mut assigned = fixture_operand(module, &la, 51, lazy);
            let bytes = BE::ckks_mul_tmp_bytes(module, &assigned, &assigned, &rhs, &key);
            with_scratch::<BE, _>(bytes, |scratch| {
                BE::ckks_mul_assign(module, &mut assigned, &rhs, &key, scratch)
            })
            .unwrap();
            let ordinary = snapshot::<BE, _, Rg>(&assigned);
            let prepared = with_scratch::<BE, _>(BE::ckks_right_operand_prepare_tmp_bytes(module, &rhs), |scratch| {
                BE::ckks_right_operand_prepare_alloc(module, &rhs, PrepareHint::OneShot, scratch)
            })
            .unwrap();
            let mut assigned = fixture_operand(module, &la, 51, lazy);
            with_scratch::<BE, _>(bytes, |scratch| {
                BE::ckks_mul_prepared_assign(module, &mut assigned, &prepared, &key, scratch)
            })
            .unwrap();
            assert_eq!(
                ordinary,
                snapshot::<BE, _, Rg>(&assigned),
                "prepared multiplication differs from ordinary multiplication"
            );
            results.push(("mul_assign", ordinary));
            results.push(("mul_prepared_assign", snapshot::<BE, _, Rg>(&assigned)));
            let mut assigned = fixture_operand(module, &la, 51, lazy);
            let bytes = BE::ckks_square_tmp_bytes(module, &assigned, &assigned, &key);
            with_scratch::<BE, _>(bytes, |scratch| BE::ckks_square_assign(module, &mut assigned, &key, scratch)).unwrap();
            results.push(("square_assign", snapshot::<BE, _, Rg>(&assigned)));
            // The floor of either backend, so that both sides run the same rows, and a constant of degree 1.
            for pt_n in [params.n, params.n / 4]
                .into_iter()
                .chain((0..floor.ilog2().max(1)).map(|log| 1 << log))
            {
                let mut lp = layout(params, 0, b + 3, b - 1, 2, SlotsKind::Real);
                lp.glwe_layout.n = pt_n.into();
                let pt = fixture_plaintext(module, &lp, 54);
                let before_pt = snapshot::<BE, _, Rg>(&pt);
                let lr = layout(params, rank, 2 * b + 3, b - 1, 0, SlotsKind::Complex);
                let mut product = fixture_ciphertext(module, &lr, 99);
                let bytes = BE::ckks_mul_pt_tmp_bytes(module, &product, &a, &pt);
                with_scratch::<BE, _>(bytes, |scratch| BE::ckks_mul_pt_into(module, &mut product, &a, &pt, scratch)).unwrap();
                results.push(("mul_pt_into", snapshot::<BE, _, Rg>(&product)));
                let mut out = fixture_operand(module, &la, 51, lazy);
                let bytes = BE::ckks_mul_pt_tmp_bytes(module, &out, &out, &pt);
                with_scratch::<BE, _>(bytes, |scratch| BE::ckks_mul_pt_assign(module, &mut out, &pt, scratch)).unwrap();
                results.push(("mul_pt_assign", snapshot::<BE, _, Rg>(&out)));
                // The plaintext dot product over sources a limb of budget apart, lazy or canonical as `a`.
                let la_short = layout(params, rank, 3 * b + 5, b - 1, 2, SlotsKind::Real);
                let a_short = fixture_operand(module, &la_short, 56, lazy);
                let mut dot = fixture_ciphertext(module, &lr, 99);
                let bytes = module.ckks_dot_product_pt_tmp_bytes(&dot, &a, &pt);
                with_scratch::<BE, _>(bytes, |scratch| {
                    module.ckks_dot_product_pt(&mut dot, &[&a, &a_short], &[&pt, &pt], scratch)
                })
                .unwrap();
                results.push(("dot_product_pt", snapshot::<BE, _, Rg>(&dot)));
                // The DFT forms of the summed product by prepared plaintexts, one term then one added, finished, are
                // the summed product of both terms.
                let right_pt = with_scratch::<BE, _>(BE::ckks_right_operand_prepare_tmp_bytes(module, &pt), |scratch| {
                    BE::ckks_right_operand_prepare_alloc(module, &pt, PrepareHint::OneShot, scratch)
                })
                .unwrap();
                let mut one = fixture_ciphertext(module, &lr, 99);
                with_scratch::<BE, _>(
                    module.ckks_dot_product_prepared_pt_tmp_bytes(&one, &left, &right_pt),
                    |scratch| module.ckks_dot_product_prepared_pt(&mut one, &[&left], &[&right_pt], &[1], scratch),
                )
                .unwrap();
                assert_eq!(
                    snapshot::<BE, _, Rg>(&one),
                    snapshot::<BE, _, Rg>(&product),
                    "one prepared term through 1 is the plaintext product, plaintext degree {pt_n}"
                );
                let galois = [1, module.ckks_galois_element::<Rg>(1)];
                let mut want = fixture_ciphertext(module, &lr, 99);
                with_scratch::<BE, _>(
                    module.ckks_dot_product_prepared_pt_tmp_bytes(&want, &left, &right_pt),
                    |scratch| {
                        module.ckks_dot_product_prepared_pt(&mut want, &[&left, &left], &[&right_pt, &right_pt], &galois, scratch)
                    },
                )
                .unwrap();
                let mut have = fixture_ciphertext(module, &lr, 99);
                let mut acc = module.vec_znx_dft_alloc(params.n, rank + 1, left.size() + right_pt.size());
                with_scratch::<BE, _>(
                    module.ckks_dot_product_prepared_pt_dft_tmp_bytes(&have, &left, &right_pt),
                    |scratch| {
                        module.ckks_dot_product_prepared_pt_dft(
                            &mut acc.to_backend_mut(),
                            &have,
                            &[&left],
                            &[&right_pt],
                            &galois[..1],
                            scratch,
                        )
                    },
                )
                .unwrap();
                with_scratch::<BE, _>(
                    module.ckks_dot_product_prepared_pt_dft_add_tmp_bytes(&have, &left, &right_pt),
                    |scratch| {
                        module.ckks_dot_product_prepared_pt_dft_add(
                            &mut acc.to_backend_mut(),
                            &have,
                            &[&left],
                            &[&right_pt],
                            &galois[1..],
                            scratch,
                        )
                    },
                )
                .unwrap();
                with_scratch::<BE, _>(
                    module.ckks_dot_product_prepared_pt_from_dft_tmp_bytes(&have, &left, &right_pt),
                    |scratch| {
                        module.ckks_dot_product_prepared_pt_from_dft(
                            &mut have,
                            &mut acc.to_backend_mut(),
                            &left,
                            &right_pt,
                            scratch,
                        )
                    },
                )
                .unwrap();
                let want = snapshot::<BE, _, Rg>(&want);
                assert_eq!(
                    snapshot::<BE, _, Rg>(&have),
                    want,
                    "DFT forms of the prepared dot product by plaintexts"
                );
                results.push(("dot_product_prepared_pt", want));
                // The summed product added into a ciphertext at its frame, `lazy` or not, by these plaintexts and by
                // plaintexts narrower than a limb, whose product's offset falls below one.
                let mut ln = lp;
                ln.glwe_layout.k = (b - 1).into();
                ln.meta.scale = Scale::Log(b - 3);
                let narrow = fixture_plaintext(module, &ln, 55);
                let narrow = with_scratch::<BE, _>(BE::ckks_right_operand_prepare_tmp_bytes(module, &narrow), |scratch| {
                    BE::ckks_right_operand_prepare_alloc(module, &narrow, PrepareHint::OneShot, scratch)
                })
                .unwrap();
                for (seed, right) in [(97, &right_pt), (96, &narrow)] {
                    let mut frame = fixture_ciphertext(module, &lr, 99);
                    with_scratch::<BE, _>(
                        module.ckks_dot_product_prepared_pt_tmp_bytes(&frame, &left, right),
                        |scratch| {
                            module.ckks_dot_product_prepared_pt(&mut frame, &[&left, &left], &[right, right], &galois, scratch)
                        },
                    )
                    .unwrap();
                    let mut sum = fixture_operand(module, &lr, seed, lazy);
                    sum.set_meta(frame.meta());
                    with_scratch::<BE, _>(
                        module.ckks_dot_product_prepared_pt_add_tmp_bytes(&sum, &left, right),
                        |scratch| {
                            module.ckks_dot_product_prepared_pt_add(&mut sum, &[&left, &left], &[right, right], &galois, scratch)
                        },
                    )
                    .unwrap();
                    results.push(("dot_product_prepared_pt_add", snapshot::<BE, _, Rg>(&sum)));
                }
                assert_eq!(before_pt, snapshot::<BE, _, Rg>(&pt));
            }
            assert_eq!(before_a, snapshot::<BE, _, Rg>(&a));
            assert_eq!(before_b, snapshot::<BE, _, Rg>(&rhs));
            let mut bad_layout = la;
            bad_layout.glwe_layout.base2k = (b - 1).into();
            let mut out = fixture_ciphertext(module, &bad_layout, 99);
            let before = snapshot::<BE, _, Rg>(&out);
            // Prepared-object shape validation happens before any scratch use.
            assert!(
                with_scratch::<BE, _>(0, |scratch| BE::ckks_mul_prepared_assign(
                    module, &mut out, &prepared, &key, scratch
                ))
                .is_err()
            );
            assert_eq!(before, snapshot::<BE, _, Rg>(&out));
        }
    }
    results
}

/// Ciphertext, square, prepared, vector and scalar multiplication, `ckks_dot_product_pt` over sources a limb of budget
/// apart, the prepared dot product, which equals `ckks_dot_product` of its operands' sources, the prepared dot product
/// by plaintexts, which equals its DFT forms and, one term through 1, the vector product, at plaintext degrees down to 1,
/// and its sum added into a ciphertext, by plaintexts of a limb and more and of less.
pub fn test_multiplication_parity<BR, BT, F, Rg: Ring>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSMulImpl<Rg>,
    BT: Backend<ZnxWord = i64> + CKKSMulImpl<Rg>,
    Module<BR>: GLWETensorKeyPreparedFactory<BR, Rg>
        + GLWEFill<BR, Rg>
        + GLWEAdd<BR, Rg>
        + CKKSDotProductOps<BR, Rg>
        + VecZnxDftAlloc<BR>,
    Module<BT>: GLWETensorKeyPreparedFactory<BT, Rg>
        + GLWEFill<BT, Rg>
        + GLWEAdd<BT, Rg>
        + CKKSDotProductOps<BT, Rg>
        + VecZnxDftAlloc<BT>,
{
    let _scalar = std::marker::PhantomData::<F>;
    let floor = BR::MIN_DEGREE.max(BT::MIN_DEGREE);
    let want = products(params, floor, module_ref);
    assert_untagged(
        "products",
        want.iter()
            .filter(|(label, _)| !label.contains("copy"))
            .map(|(_, output)| output),
    );
    assert_eq!(want, products(params, floor, module_test));
}

/// Prepared, ordinary and square products at caller-selected large-ring layouts.
pub fn test_prepared_multiplication_parity<BR, BT, F>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSMulImpl<Standard>,
    BT: Backend<ZnxWord = i64> + CKKSMulImpl<Standard>,
    Module<BR>: GLWETensorKeyPreparedFactory<BR, Standard> + GLWEFill<BR, Standard> + GLWEAdd<BR, Standard>,
    Module<BT>: GLWETensorKeyPreparedFactory<BT, Standard> + GLWEFill<BT, Standard> + GLWEAdd<BT, Standard>,
{
    fn products<BE>(params: CKKSTestParams, module: &Module<BE>) -> Vec<Snapshot>
    where
        BE: Backend<ZnxWord = i64> + CKKSMulImpl<Standard>,
        Module<BE>: GLWETensorKeyPreparedFactory<BE, Standard> + GLWEFill<BE, Standard> + GLWEAdd<BE, Standard>,
    {
        use super::keys::{key_layout, prepared_tensor_key};
        let base = params.base2k;
        let infos = layout(params, 1, 17 * base - 3, base - 1, 0, SlotsKind::Complex);
        let key_infos = key_layout(params.n, base, infos.k().as_usize(), 4, 1, 1);
        let key = prepared_tensor_key(module, &key_infos, 83);
        let mut results = Vec::new();
        for lazy in [false, true] {
            let a = fixture_operand(module, &infos, 81, lazy);
            let before = snapshot::<BE, _, Standard>(&a);
            let prepared = with_scratch::<BE, _>(BE::ckks_right_operand_prepare_tmp_bytes(module, &a), |scratch| {
                BE::ckks_right_operand_prepare_alloc(module, &a, PrepareHint::Reuse, scratch)
            })
            .unwrap();
            let mul_bytes = BE::ckks_mul_tmp_bytes(module, &a, &a, &a, &key);
            let mut ordinary = fixture_operand(module, &infos, 81, lazy);
            with_scratch::<BE, _>(mul_bytes, |scratch| {
                BE::ckks_mul_assign(module, &mut ordinary, &a, &key, scratch)
            })
            .unwrap();
            let expected = snapshot::<BE, _, Standard>(&ordinary);
            for _ in 0..2 {
                let mut dst = fixture_operand(module, &infos, 81, lazy);
                with_scratch::<BE, _>(mul_bytes, |scratch| {
                    BE::ckks_mul_prepared_assign(module, &mut dst, &prepared, &key, scratch)
                })
                .unwrap();
                assert_eq!(
                    expected,
                    snapshot::<BE, _, Standard>(&dst),
                    "prepared versus ordinary multiplication"
                );
            }
            let mut square = fixture_operand(module, &infos, 81, lazy);
            with_scratch::<BE, _>(BE::ckks_square_tmp_bytes(module, &a, &a, &key), |scratch| {
                BE::ckks_square_assign(module, &mut square, &key, scratch)
            })
            .unwrap();
            assert_eq!(
                expected,
                snapshot::<BE, _, Standard>(&square),
                "square versus ordinary multiplication"
            );
            assert_eq!(before, snapshot::<BE, _, Standard>(&a), "operand modified");
            results.push(expected);
        }
        results
    }
    let _scalar = std::marker::PhantomData::<F>;
    let want = products(params, module_ref);
    assert_untagged("prepared products", &want);
    assert_eq!(want, products(params, module_test));
}

fn rotations<BE, Rg: Ring>(params: CKKSTestParams, module: &Module<BE>) -> Vec<(&'static str, Snapshot)>
where
    BE: Backend<ZnxWord = i64> + CKKSRotateImpl<Rg>,
    Module<BE>: GLWEAutomorphismKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg> + GLWEAdd<BE, Rg>,
{
    let b = params.base2k;
    let rank = params.rank;
    // One slot needs the key of `ckks_galois_element(1) = 5`; a full turn is the identity copy.
    let shifts = [1, module.ckks_max_slots::<Rg>() as i64];
    let mut results = Vec::new();
    for (dsize, lazy) in [(1, false), (2, true)] {
        let la = layout(params, rank, 3 * b + 5, b - 1, 2, SlotsKind::Complex);
        let input = fixture_operand(module, &la, 61, lazy);
        let before = snapshot::<BE, _, Rg>(&input);
        let key_infos = key_layout(params.n, b, 3 * b + 5, dsize, rank, rank);
        let key = prepared_automorphism_key(module, &key_infos, 5, 62);
        for width in [2 * b + 3, 4 * b + 1] {
            let lr = layout(params, rank, width, b - 1, 0, SlotsKind::Real);
            let mut out = fixture_ciphertext(module, &lr, 99);
            let bytes = BE::ckks_rotate_with_key_tmp_bytes(module, &input, &key);
            with_scratch::<BE, _>(bytes, |scratch| {
                BE::ckks_rotate_with_key_into(
                    module,
                    &mut out,
                    &input,
                    &GLWEAutomorphismKeyPreparedToBackendRef::<BE, Rg>::to_backend_ref(&key),
                    scratch,
                )
            })
            .unwrap();
            results.push(("rotate_with_key_into", snapshot::<BE, _, Rg>(&out)));
            for k in shifts {
                let mut out = fixture_ciphertext(module, &lr, 99);
                let bytes = BE::ckks_rotate_tmp_bytes(module, &input, &key);
                with_scratch::<BE, _>(bytes, |scratch| {
                    BE::ckks_rotate_into(module, k, &mut out, &input, &key, scratch)
                })
                .unwrap();
                results.push(("rotate_into", snapshot::<BE, _, Rg>(&out)));
            }
        }
        let mut out = fixture_operand(module, &la, 61, lazy);
        let bytes = BE::ckks_rotate_with_key_tmp_bytes(module, &out, &key);
        with_scratch::<BE, _>(bytes, |scratch| {
            BE::ckks_rotate_with_key_assign(
                module,
                &mut out,
                &GLWEAutomorphismKeyPreparedToBackendRef::<BE, Rg>::to_backend_ref(&key),
                scratch,
            )
        })
        .unwrap();
        results.push(("rotate_with_key_assign", snapshot::<BE, _, Rg>(&out)));
        for k in shifts {
            let mut out = fixture_operand(module, &la, 61, lazy);
            let bytes = BE::ckks_rotate_tmp_bytes(module, &out, &key);
            with_scratch::<BE, _>(bytes, |scratch| BE::ckks_rotate_assign(module, k, &mut out, &key, scratch)).unwrap();
            results.push(("rotate_assign", snapshot::<BE, _, Rg>(&out)));
        }
        assert_eq!(before, snapshot::<BE, _, Rg>(&input));
    }
    binary_rotations::<BE, Rg>(params, module, &mut results);
    mixed_radix_rotations::<BE, Rg>(params, module, &mut results);
    results
}

fn binary_rotations<BE, Rg: Ring>(params: CKKSTestParams, module: &Module<BE>, results: &mut Vec<(&'static str, Snapshot)>)
where
    BE: Backend<ZnxWord = i64> + CKKSRotateImpl<Rg>,
    Module<BE>: GLWEAutomorphismKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg> + GLWEAdd<BE, Rg>,
{
    let (b, rank) = (params.base2k, params.rank);
    let la = layout(params, rank, 3 * b + 5, b - 1, 2, SlotsKind::Complex);
    let input = fixture_operand::<BE, Rg>(module, &la, 61, true);
    let before = snapshot::<BE, _, Rg>(&input);
    let infos = key_layout(params.n, b, la.k().as_usize(), 1, rank, rank);
    let gal = |step| module.ckks_galois_element::<Rg>(step);
    let make_key = |step| prepared_automorphism_key::<BE, Rg>(module, &infos, gal(step), 63u8.wrapping_add(step as u8));
    let mut keys = HashMap::from([(gal(1), make_key(1))]);
    let bytes = BE::ckks_rotate_tmp_bytes(module, &la, &infos);
    let mut out = fixture_operand::<BE, Rg>(module, &la, 61, true);
    let err = with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_assign(module, 3, &mut out, &keys, s)).unwrap_err();
    assert!(matches!(
        err.composition(),
        Some(CKKSCompositionError::MissingAutomorphismKey {
            op: "ckks_rotate_assign",
            rotation: 3,
            k,
            source: CoreError::MissingAutomorphismKey { p },
        }) if *p == gal(3) && *k == u32::from(la.k())
    ));
    assert_eq!(snapshot::<BE, _, Rg>(&out), before);

    let narrow = key_layout(params.n, b, 2 * b, 1, rank, rank);
    keys.insert(gal(2), prepared_automorphism_key(module, &narrow, gal(2), 64));
    let err = with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_into(module, 3, &mut out, &input, &keys, s)).unwrap_err();
    assert!(matches!(
        err.composition(),
        Some(CKKSCompositionError::AutomorphismKeyTooNarrow {
            op: "ckks_rotate_into",
            rotation: 2,
            k,
            max_input_k,
            source: CoreError::GGLWEKeyTooNarrow {
                op: "get_automorphism_key",
                k: source_k,
                max_input_k: source_max,
            },
        }) if *k == u32::from(la.k()) && *max_input_k == u32::from(narrow.max_input_k())
            && k == source_k && max_input_k == source_max
    ));
    assert_eq!(snapshot::<BE, _, Rg>(&out), before);

    let wrong_rank = key_layout(params.n, b, la.k().as_usize(), 1, rank + 1, rank + 1);
    keys.insert(gal(2), prepared_automorphism_key(module, &wrong_rank, gal(2), 64));
    let err = with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_assign(module, 3, &mut out, &keys, s)).unwrap_err();
    assert!(matches!(
        err.composition(),
        Some(CKKSCompositionError::InvalidOperand {
            op: "ckks_rotate_assign",
            ..
        })
    ));
    assert_eq!(snapshot::<BE, _, Rg>(&out), before);

    keys.insert(gal(2), make_key(2));
    let needed = BE::ckks_rotate_with_key_tmp_bytes(module, &la, &infos);
    if needed > 0 {
        let err = with_scratch::<BE, _>(needed - 1, |s| BE::ckks_rotate_assign(module, 3, &mut out, &keys, s)).unwrap_err();
        assert!(matches!(err, CKKSError::Internal(_)));
        assert_eq!(snapshot::<BE, _, Rg>(&out), before);
    }
    let slots = module.ckks_max_slots::<Rg>() as i64;
    let mut expected = fixture_operand::<BE, Rg>(module, &la, 61, true);
    for step in [1, 2] {
        with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_assign(module, step, &mut expected, &keys, s)).unwrap();
    }
    let log = QueryLog::new(&keys);
    with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_assign(module, i64::MIN + 3, &mut out, &log, s)).unwrap();
    assert_eq!(log.take(), [3, 1, 2].map(|step| (gal(step), la.k())));
    assert_eq!(snapshot::<BE, _, Rg>(&out), snapshot::<BE, _, Rg>(&expected));
    results.push(("binary_assign", snapshot::<BE, _, Rg>(&out)));

    for bit in 2..slots.ilog2() {
        let step = 1 << bit;
        keys.insert(gal(step), make_key(step));
    }
    for shift in [-1, -3] {
        let mut expected = fixture_operand::<BE, Rg>(module, &la, 61, true);
        for bit in 0..slots.ilog2() {
            let step = 1 << bit;
            if (slots + shift) & step != 0 {
                with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_assign(module, step, &mut expected, &keys, s)).unwrap();
            }
        }
        with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_into(module, shift, &mut out, &input, &keys, s)).unwrap();
        assert_eq!(snapshot::<BE, _, Rg>(&out), snapshot::<BE, _, Rg>(&expected));
        results.push(("binary_backward", snapshot::<BE, _, Rg>(&out)));
    }

    // Both shifts have a valid alternative decomposition. A malformed answer must still fail.
    for (shift, bad_step) in [(3, 3), (-3, -1)] {
        let before = snapshot::<BE, _, Rg>(&out);
        keys.insert(gal(bad_step), make_key(5));
        let log = QueryLog::new(&keys);
        let err = with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_assign(module, shift, &mut out, &log, s)).unwrap_err();
        assert!(
            matches!(err.composition(), Some(CKKSCompositionError::MissingAutomorphismKey {
            op: "ckks_rotate_assign", rotation, source: CoreError::GGLWEKeyUse { .. }, ..
        }) if *rotation == bad_step)
        );
        let mut queries = vec![(gal(shift), la.k())];
        if shift != bad_step {
            queries.push((gal(bad_step), la.k()));
        }
        assert_eq!(log.take(), queries);
        assert_eq!(snapshot::<BE, _, Rg>(&out), before);
        keys.remove(&gal(bad_step));
    }

    let mut expected = fixture_operand::<BE, Rg>(module, &la, 61, true);
    for step in [-1, -2] {
        keys.insert(gal(step), make_key(step));
        with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_assign(module, step, &mut expected, &keys, s)).unwrap();
    }
    let log = QueryLog::new(&keys);
    with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_into(module, -3, &mut out, &input, &log, s)).unwrap();
    assert_eq!(log.take(), [-3, -1, -2].map(|step| (gal(step), la.k())));
    assert_eq!(snapshot::<BE, _, Rg>(&out), snapshot::<BE, _, Rg>(&expected));
    results.push(("binary_negative", snapshot::<BE, _, Rg>(&out)));

    keys.insert(gal(3), prepared_automorphism_key(module, &narrow, gal(3), 65));
    let err = with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_into(module, 3, &mut out, &input, &keys, s)).unwrap_err();
    assert!(matches!(
        err.composition(),
        Some(CKKSCompositionError::AutomorphismKeyTooNarrow {
            op: "ckks_rotate_into",
            rotation: 3,
            ..
        })
    ));
    assert_eq!(snapshot::<BE, _, Rg>(&out), snapshot::<BE, _, Rg>(&expected));

    keys.insert(gal(3), make_key(3));
    let log = QueryLog::new(&keys);
    with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_into(module, slots + 3, &mut out, &input, &log, s)).unwrap();
    assert_eq!(log.take(), [(gal(3), la.k())]);
    assert_eq!(snapshot::<BE, _, Rg>(&input), before);
}

fn mixed_radix_rotations<BE, Rg: Ring>(params: CKKSTestParams, module: &Module<BE>, results: &mut Vec<(&'static str, Snapshot)>)
where
    BE: Backend<ZnxWord = i64> + CKKSRotateImpl<Rg>,
    Module<BE>: GLWEAutomorphismKeyPreparedFactory<BE, Rg> + GLWEFill<BE, Rg>,
{
    let mut src = layout(params, params.rank, 80, 30, 2, SlotsKind::Complex);
    src.glwe_layout.base2k = 8usize.into();
    let mut dst = src;
    dst.glwe_layout.base2k = 16usize.into();
    dst.meta.scale = Scale::Log(26);
    let infos = key_layout(params.n, 16, 80, 1, params.rank, params.rank);
    let keys = [1, 2].map(|step| {
        let p = module.ckks_galois_element::<Rg>(step);
        (p, prepared_automorphism_key::<BE, Rg>(module, &infos, p, 60 + step as u8))
    });
    let keys = HashMap::from(keys);
    let mut out = fixture_ciphertext::<BE, Rg>(module, &dst, 51);
    let before = snapshot::<BE, _, Rg>(&out);
    let input = fixture_ciphertext::<BE, Rg>(module, &src, 52);
    let input_before = snapshot::<BE, _, Rg>(&input);
    let bytes = BE::ckks_rotate_into_tmp_bytes(module, &dst, &src, &infos);
    let mut wide = src;
    wide.glwe_layout.k = 96usize.into();
    let wider = fixture_ciphertext::<BE, Rg>(module, &wide, 53);
    let wide_before = snapshot::<BE, _, Rg>(&wider);
    let wide_bytes = BE::ckks_rotate_tmp_bytes(module, &wide, &infos).max(bytes);
    let mut other = src;
    other.glwe_layout.rank = (params.rank + 1).into();
    let wrong_rank = fixture_ciphertext::<BE, Rg>(module, &other, 55);
    let wrong_before = snapshot::<BE, _, Rg>(&wrong_rank);
    let err = with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_into(module, 3, &mut out, &wrong_rank, &keys, s)).unwrap_err();
    assert!(matches!(
        err.composition(),
        Some(CKKSCompositionError::InvalidOperand {
            op: "ckks_rotate_into",
            ..
        })
    ));
    assert_eq!(snapshot::<BE, _, Rg>(&out), before);
    assert_eq!(snapshot::<BE, _, Rg>(&wrong_rank), wrong_before);
    for shift in [1, 3] {
        let err = with_scratch::<BE, _>(wide_bytes, |s| {
            BE::ckks_rotate_into(module, shift, &mut out, &wider, &keys, s)
        })
        .unwrap_err();
        assert!(matches!(
            err.composition(),
            Some(CKKSCompositionError::InvalidOperand {
                op: "ckks_rotate_into",
                ..
            })
        ));
        assert_eq!(snapshot::<BE, _, Rg>(&out), before);
        assert_eq!(snapshot::<BE, _, Rg>(&wider), wide_before);
        if bytes > 0 {
            let err = with_scratch::<BE, _>(bytes - 1, |s| BE::ckks_rotate_into(module, shift, &mut out, &input, &keys, s))
                .unwrap_err();
            assert!(matches!(err, CKKSError::Internal(_)));
            assert_eq!(snapshot::<BE, _, Rg>(&out), before);
            assert_eq!(snapshot::<BE, _, Rg>(&input), input_before);
        }
    }
    with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_into(module, 3, &mut out, &input, &keys, s)).unwrap();
    let mut expected = fixture_ciphertext::<BE, Rg>(module, &dst, 54);
    with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_into(module, 1, &mut expected, &input, &keys, s)).unwrap();
    with_scratch::<BE, _>(bytes, |s| BE::ckks_rotate_assign(module, 2, &mut expected, &keys, s)).unwrap();
    assert_eq!(snapshot::<BE, _, Rg>(&input), input_before);
    assert_eq!(snapshot::<BE, _, Rg>(&out), snapshot::<BE, _, Rg>(&expected));
    results.push(("binary_mixed_radix", snapshot::<BE, _, Rg>(&out)));
}

/// Keyed rotation and rotation by a slot shift, including the identity copy.
pub fn test_rotate_parity<BR, BT, F, Rg: Ring>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSRotateImpl<Rg>,
    BT: Backend<ZnxWord = i64> + CKKSRotateImpl<Rg>,
    Module<BR>: GLWEAutomorphismKeyPreparedFactory<BR, Rg> + GLWEFill<BR, Rg> + GLWEAdd<BR, Rg>,
    Module<BT>: GLWEAutomorphismKeyPreparedFactory<BT, Rg> + GLWEFill<BT, Rg> + GLWEAdd<BT, Rg>,
{
    let _scalar = std::marker::PhantomData::<F>;
    let want = rotations(params, module_ref);
    assert_untagged(
        "rotations",
        want.iter()
            .filter(|(label, _)| !label.contains("copy"))
            .map(|(_, output)| output),
    );
    assert_eq!(want, rotations(params, module_test));
}

fn conjugations<BE>(params: CKKSTestParams, module: &Module<BE>) -> Vec<(&'static str, Snapshot)>
where
    BE: Backend<ZnxWord = i64> + CKKSConjugateImpl,
    Module<BE>: GLWEAutomorphismKeyPreparedFactory<BE> + GLWEFill<BE> + GLWEAdd<BE>,
{
    let b = params.base2k;
    let rank = params.rank;
    let mut results = Vec::new();
    for (dsize, lazy) in [(1, false), (2, true)] {
        let la = layout(params, rank, 3 * b + 5, b - 1, 2, SlotsKind::Complex);
        let input = fixture_operand(module, &la, 61, lazy);
        let before = snapshot::<BE, _, Standard>(&input);
        let key_infos = key_layout(params.n, b, 3 * b + 5, dsize, rank, rank);
        let key = prepared_automorphism_key(module, &key_infos, -1, 62);
        for width in [2 * b + 3, 4 * b + 1] {
            let lr = layout(params, rank, width, b - 1, 0, SlotsKind::Real);
            let mut out = fixture_ciphertext(module, &lr, 99);
            let bytes = BE::ckks_conjugate_tmp_bytes(module, &input, &key);
            with_scratch::<BE, _>(bytes, |scratch| {
                BE::ckks_conjugate_with_key_into(
                    module,
                    &mut out,
                    &input,
                    &GLWEAutomorphismKeyPreparedToBackendRef::<BE>::to_backend_ref(&key),
                    scratch,
                )
            })
            .unwrap();
            results.push(("conjugate_with_key_into", snapshot::<BE, _, Standard>(&out)));
        }
        let mut out = fixture_operand(module, &la, 61, lazy);
        let bytes = BE::ckks_conjugate_tmp_bytes(module, &out, &key);
        with_scratch::<BE, _>(bytes, |scratch| {
            BE::ckks_conjugate_with_key_assign(
                module,
                &mut out,
                &GLWEAutomorphismKeyPreparedToBackendRef::<BE>::to_backend_ref(&key),
                scratch,
            )
        })
        .unwrap();
        results.push(("conjugate_with_key_assign", snapshot::<BE, _, Standard>(&out)));
        assert_eq!(before, snapshot::<BE, _, Standard>(&input));
    }
    results
}

/// Conjugation, standard ring only.
pub fn test_conjugate_parity<BR, BT, F>(params: CKKSTestParams, module_ref: &Module<BR>, module_test: &Module<BT>)
where
    BR: Backend<ZnxWord = i64> + CKKSConjugateImpl,
    BT: Backend<ZnxWord = i64> + CKKSConjugateImpl,
    Module<BR>: GLWEAutomorphismKeyPreparedFactory<BR> + GLWEFill<BR> + GLWEAdd<BR>,
    Module<BT>: GLWEAutomorphismKeyPreparedFactory<BT> + GLWEFill<BT> + GLWEAdd<BT>,
{
    let _scalar = std::marker::PhantomData::<F>;
    let want = conjugations(params, module_ref);
    assert_untagged(
        "conjugations",
        want.iter()
            .filter(|(label, _)| !label.contains("copy"))
            .map(|(_, output)| output),
    );
    assert_eq!(want, conjugations(params, module_test));
}
