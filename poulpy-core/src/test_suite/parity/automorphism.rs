//! Automorphism parity: the key-switch digit loop composed with a Galois map.

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{HostDataMut, Module, Ring, ScratchOwned},
    source::Source,
    test_suite::TestParams,
};

use crate::layouts::prepared::GLWEAutomorphismKeyPreparedToBackendRef;
use crate::{
    GLWEAutomorphism, GLWEFill,
    api::{GLWEAutomorphismKeyPreparedFactory, TransferInto},
    layouts::{
        BackendGLWEAutomorphismKey, Base2K, Degree, Dnum, GLWEAlloc, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout,
        GLWELayout, GLWEToBackendMut, Rank, SetK, TorusPrecision,
    },
    test_suite::{
        keys::fill_by_digit,
        parity::{ParityBackend, ParityShapes, poisoned_scratch, ref_glwe, set_boundary_digits, unnormalized_twin, wide_twin},
    },
};

/// Allocates an automorphism key on the reference module, filled with noise.
fn ref_key<BR, Rg: Ring>(
    module_ref: &Module<BR>,
    infos: &GLWEAutomorphismKeyLayout,
    p: i64,
    source: &mut Source,
) -> BackendGLWEAutomorphismKey<BR, Rg>
where
    BR: ParityBackend<Rg>,
{
    let mut key = module_ref.glwe_automorphism_key_alloc_from_infos(infos);
    fill_by_digit(module_ref, &mut key, 1, source);
    key.p = p;
    key
}

/// `glwe_automorphism` agrees with the selected comparison backend byte-for-byte.
pub fn test_glwe_automorphism_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEAutomorphism<BR, Rg> + GLWEAutomorphismKeyPreparedFactory<BR, Rg>,
    Module<BT>: GLWEAutomorphism<BT, Rg> + GLWEFill<BT, Rg> + GLWEAutomorphismKeyPreparedFactory<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());

    let n = params.n as u32;
    let base2k = params.base2k;
    let k = 4 * base2k + 1;
    let mut source = module_ref.source([31u8; 32]);

    for &rank in &shapes.ranks {
        for k_digit in shapes.k_digits(k, base2k, rank) {
            for p in [-1i64, 5] {
                let a_infos = GLWELayout {
                    n: Degree(n),
                    base2k: Base2K(base2k as u32),
                    k: TorusPrecision(k as u32),
                    rank: Rank(rank as u32),
                };
                let res_infos = GLWELayout {
                    n: Degree(n),
                    base2k: Base2K(base2k as u32),
                    k: TorusPrecision((k + k_digit) as u32),
                    rank: Rank(rank as u32),
                };
                // Covers `res`, which the assign variants switch.
                let key_infos = GLWEAutomorphismKeyLayout {
                    n: Degree(n),
                    base2k: Base2K(base2k as u32),
                    dnum: Dnum((k + k_digit).div_ceil(k_digit) as u32),
                    k_digit: TorusPrecision(k_digit as u32),
                    k_aux: TorusPrecision(k_digit as u32),
                    rank: Rank(rank as u32),
                };

                let a_ref = ref_glwe(module_ref, &a_infos, &mut source);
                let key_ref_coeffs = ref_key(module_ref, &key_infos, p, &mut source);

                let mut a_test = module_test.glwe_alloc_from_infos(&a_infos);
                a_ref.transfer_into(&mut a_test);
                let mut key_test_coeffs = module_test.glwe_automorphism_key_alloc_from_infos(&key_infos);
                key_ref_coeffs.transfer_into(&mut key_test_coeffs);

                let mut res_ref = module_ref.glwe_alloc_from_infos(&res_infos);
                let mut res_test = module_test.glwe_alloc_from_infos(&res_infos);

                let mut scratch_ref = poisoned_scratch::<BR>(module_ref.glwe_automorphism_key_prepare_tmp_bytes(&key_infos));
                let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_automorphism_key_prepare_tmp_bytes(&key_infos));

                let mut key_ref = module_ref.glwe_automorphism_key_prepared_alloc_from_infos(&key_infos);
                module_ref.glwe_automorphism_key_prepare(&mut key_ref, &key_ref_coeffs, &mut scratch_ref.borrow());
                let mut key_test = module_test.glwe_automorphism_key_prepared_alloc_from_infos(&key_infos);
                module_test.glwe_automorphism_key_prepare(&mut key_test, &key_test_coeffs, &mut scratch_test.borrow());

                // Every variant starts with the same independently uploaded accumulator.
                let initial = ref_glwe(module_ref, &res_infos, &mut source);
                macro_rules! check {
                    ($method:ident, $assign:tt) => {{
                        initial.transfer_into(&mut res_ref);
                        initial.transfer_into(&mut res_test);
                        let input_infos = if $assign { &res_infos } else { &a_infos };
                        let mut scratch_ref = poisoned_scratch::<BR>(module_ref.glwe_automorphism_tmp_bytes(&res_infos, input_infos, &key_infos));
                        let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_automorphism_tmp_bytes(&res_infos, input_infos, &key_infos));
                        check!(@call module_ref, res_ref, a_ref, key_ref, scratch_ref, $method, $assign);
                        check!(@call module_test, res_test, a_test, key_test, scratch_test, $method, $assign);
                        let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                        res_test.transfer_into(&mut have);
                        assert_glwe_eq!(res_ref, have, "{}: rank={rank} k_digit={k_digit} p={p}", stringify!($method));

                        let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_automorphism_tmp_bytes(&res_infos, input_infos, &key_infos));
                        let mut twin_a = module_test.glwe_alloc_from_infos(&a_infos);
                        if $assign {
                            unnormalized_twin::<BR, BT, Rg>(&initial, &mut res_test);
                        } else {
                            initial.transfer_into(&mut res_test);
                            unnormalized_twin::<BR, BT, Rg>(&a_ref, &mut twin_a);
                        }
                        check!(@call module_test, res_test, twin_a, key_test, scratch_test, $method, $assign);
                        res_test.transfer_into(&mut have);
                        assert_glwe_eq!(res_ref, have, "{}, unnormalized operand: rank={rank} k_digit={k_digit} p={p}", stringify!($method));

                        // An operand of more limbs than its precision: those past it are not read.
                        if !$assign {
                            let wide_infos = GLWELayout { k: TorusPrecision((k + 2 * base2k) as u32), ..a_infos };
                            let mut wide_a = module_test.glwe_alloc_from_infos(&wide_infos);
                            module_test.glwe_fill_from_source(&mut wide_a, &mut source);
                            wide_twin::<BR, BT, Rg>(&a_ref, &mut wide_a);
                            initial.transfer_into(&mut res_test);
                            let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_automorphism_tmp_bytes(&res_infos, input_infos, &key_infos));
                            check!(@call module_test, res_test, wide_a, key_test, scratch_test, $method, $assign);
                            res_test.transfer_into(&mut have);
                            assert_glwe_eq!(res_ref, have, "{}, wide operand: rank={rank} k_digit={k_digit} p={p}", stringify!($method));
                        } else {
                            let wide_infos = GLWELayout { k: TorusPrecision((k + k_digit + 2 * base2k) as u32), ..res_infos };
                            // A destination wider than its precision: canonical with zeros past it, then narrowed, flag clear, with digits there.
                            for narrowed in [false, true] {
                                let mut wide_ref = module_ref.glwe_alloc_from_infos(&wide_infos);
                                if narrowed {
                                    module_ref.glwe_fill_from_source(&mut wide_ref, &mut source);
                                }
                                wide_twin::<BR, BR, Rg>(&initial, &mut wide_ref);
                                GLWEToBackendMut::<BR, Rg>::set_canonical(&mut wide_ref, !narrowed);
                                let mut wide_test = module_test.glwe_alloc_from_infos(&wide_infos);
                                wide_test.set_k(res_infos.k);
                                wide_ref.transfer_into(&mut wide_test);
                                let mut scratch_ref = poisoned_scratch::<BR>(module_ref.glwe_automorphism_tmp_bytes(&wide_ref, &wide_ref, &key_infos));
                                let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_automorphism_tmp_bytes(&wide_test, &wide_test, &key_infos));
                                check!(@call module_ref, wide_ref, a_ref, key_ref, scratch_ref, $method, $assign);
                                check!(@call module_test, wide_test, a_test, key_test, scratch_test, $method, $assign);
                                let mut have = module_ref.glwe_alloc_from_infos(&wide_infos);
                                have.set_k(res_infos.k);
                                wide_test.transfer_into(&mut have);
                                assert_glwe_eq!(wide_ref, have, "{}, wide operand, narrowed={narrowed}: rank={rank} k_digit={k_digit} p={p}", stringify!($method));
                            }
                        }

                        // Digits no normalization gives, under the canonical flag.
                        let mut edge_a = module_ref.glwe_alloc_from_infos(&a_infos);
                        a_ref.transfer_into(&mut edge_a);
                        set_boundary_digits::<BR, Rg>(&mut edge_a);
                        edge_a.transfer_into(&mut twin_a);
                        initial.transfer_into(&mut res_ref);
                        if $assign {
                            set_boundary_digits::<BR, Rg>(&mut res_ref);
                        }
                        res_ref.transfer_into(&mut res_test);
                        let mut scratch_ref = poisoned_scratch::<BR>(module_ref.glwe_automorphism_tmp_bytes(&res_infos, input_infos, &key_infos));
                        let mut scratch_test = poisoned_scratch::<BT>(module_test.glwe_automorphism_tmp_bytes(&res_infos, input_infos, &key_infos));
                        check!(@call module_ref, res_ref, edge_a, key_ref, scratch_ref, $method, $assign);
                        check!(@call module_test, res_test, twin_a, key_test, scratch_test, $method, $assign);
                        res_test.transfer_into(&mut have);
                        assert_glwe_eq!(res_ref, have, "{}, boundary digits: rank={rank} k_digit={k_digit} p={p}", stringify!($method));
                    }};
                    (@call $module:ident, $res:ident, $a:ident, $key:ident, $scratch:ident, $method:ident, false) => {
                        $module.$method(&mut $res, &$a, &$key.to_backend_ref(), &mut $scratch.borrow());
                    };
                    (@call $module:ident, $res:ident, $a:ident, $key:ident, $scratch:ident, $method:ident, true) => {
                        $module.$method(&mut $res, &$key.to_backend_ref(), &mut $scratch.borrow());
                    };
                }
                check!(glwe_automorphism, false);
                check!(glwe_automorphism_add, false);
                check!(glwe_automorphism_sub, false);
                check!(glwe_automorphism_sub_negate, false);
                check!(glwe_automorphism_assign, true);
                check!(glwe_automorphism_add_assign, true);
                check!(glwe_automorphism_sub_assign, true);
                check!(glwe_automorphism_sub_negate_assign, true);
            }
        }
    }
}
