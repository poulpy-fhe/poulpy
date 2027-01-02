//! External-product parity: the other consumer of the gadget digit loop.

use super::poisoned_scratch;
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxDftAlloc, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes},
    layouts::{HostDataMut, Module, Ring, ScratchOwned, VecZnx, VecZnxDftToBackendMut, VecZnxToBackendMut},
    test_suite::TestParams,
};

use crate::layouts::prepared::GGSWPreparedToBackendRef;
use crate::{
    GLWEExternalProduct, GLWEExternalProductDft, GLWEFill,
    api::{GGSWPreparedFactory, TransferInto},
    layouts::{Base2K, Degree, Dnum, GGSWAlloc, GGSWAtViewMut, GGSWLayout, GLWEAlloc, GLWELayout, Rank, TorusPrecision},
    test_suite::parity::{ParityBackend, ParityShapes, ref_glwe, unnormalized_twin, wide_twin},
};

/// `glwe_external_product` agrees with the selected comparison backend byte-for-byte.
pub fn test_glwe_external_product_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEExternalProduct<BR, Rg>
        + GGSWPreparedFactory<BR, Rg>
        + GLWEExternalProductDft<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxIdftNormalize<BR, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    Module<BT>: GLWEExternalProduct<BT, Rg>
        + GGSWPreparedFactory<BT, Rg>
        + GLWEExternalProductDft<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxIdftNormalize<BT, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());

    let n = params.n as u32;
    let base2k = params.base2k;
    let k = 4 * base2k + 1;
    let mut source = module_ref.source([41u8; 32]);

    for a_base2k in [base2k, base2k - 1] {
        for &rank in &shapes.ranks {
            for k_digit in shapes.k_digits(k, base2k, rank) {
                let a_infos = GLWELayout {
                    n: Degree(n),
                    base2k: Base2K(a_base2k as u32),
                    k: TorusPrecision(k as u32),
                    rank: Rank(rank as u32),
                };
                let res_infos = GLWELayout {
                    n: Degree(n),
                    base2k: Base2K(base2k as u32),
                    k: TorusPrecision((k + k_digit) as u32),
                    rank: Rank(rank as u32),
                };
                let ggsw_infos = GGSWLayout {
                    n: Degree(n),
                    base2k: Base2K(base2k as u32),
                    dnum: Dnum(k.div_ceil(k_digit) as u32),
                    k_digit: TorusPrecision(k_digit as u32),
                    k_aux: TorusPrecision(k_digit as u32),
                    rank: Rank(rank as u32),
                };

                let a_ref = ref_glwe(module_ref, &a_infos, &mut source);
                let mut ggsw_ref_coeffs = module_ref.ggsw_alloc_from_infos(&ggsw_infos);
                for row in 0..ggsw_infos.dnum.as_usize() {
                    for col in 0..rank + 1 {
                        module_ref.glwe_fill_from_source(&mut ggsw_ref_coeffs.at_view_mut(row, col), &mut source);
                    }
                }

                let mut a_test = module_test.glwe_alloc_from_infos(&a_infos);
                a_ref.transfer_into(&mut a_test);
                let mut ggsw_test_coeffs = module_test.ggsw_alloc_from_infos(&ggsw_infos);
                ggsw_ref_coeffs.transfer_into(&mut ggsw_test_coeffs);

                let mut res_ref = ref_glwe(module_ref, &res_infos, &mut source);
                let mut res_test = module_test.glwe_alloc_from_infos(&res_infos);
                res_ref.transfer_into(&mut res_test);

                let mut scratch_ref = poisoned_scratch::<BR>(module_ref.ggsw_prepare_tmp_bytes(&ggsw_infos));
                let mut scratch_test = poisoned_scratch::<BT>(module_test.ggsw_prepare_tmp_bytes(&ggsw_infos));

                let mut ggsw_ref = module_ref.ggsw_prepared_alloc_from_infos(&ggsw_infos);
                module_ref.ggsw_prepare(&mut ggsw_ref, &ggsw_ref_coeffs, &mut scratch_ref.borrow());
                let mut ggsw_test = module_test.ggsw_prepared_alloc_from_infos(&ggsw_infos);
                module_test.ggsw_prepare(&mut ggsw_test, &ggsw_test_coeffs, &mut scratch_test.borrow());

                let mut scratch_ref =
                    poisoned_scratch::<BR>(module_ref.glwe_external_product_tmp_bytes(&res_infos, &a_infos, &ggsw_infos));
                let mut scratch_test =
                    poisoned_scratch::<BT>(module_test.glwe_external_product_tmp_bytes(&res_infos, &a_infos, &ggsw_infos));

                module_ref.glwe_external_product(&mut res_ref, &a_ref, &ggsw_ref.to_backend_ref(), &mut scratch_ref.borrow());
                module_test.glwe_external_product(
                    &mut res_test,
                    &a_test,
                    &ggsw_test.to_backend_ref(),
                    &mut scratch_test.borrow(),
                );

                let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                res_test.transfer_into(&mut have);
                assert_glwe_eq!(
                    res_ref,
                    have,
                    "glwe_external_product: rank={rank} k_digit={k_digit} k={k} a_base2k={a_base2k}"
                );

                let mut twin_test = module_test.glwe_alloc_from_infos(&a_infos);
                unnormalized_twin::<BR, BT, Rg>(&a_ref, &mut twin_test);
                module_test.glwe_external_product(
                    &mut res_test,
                    &twin_test,
                    &ggsw_test.to_backend_ref(),
                    &mut poisoned_scratch::<BT>(module_test.glwe_external_product_tmp_bytes(&res_infos, &a_infos, &ggsw_infos))
                        .borrow(),
                );
                res_test.transfer_into(&mut have);
                assert_glwe_eq!(
                    res_ref,
                    have,
                    "glwe_external_product, unnormalized operand: rank={rank} k_digit={k_digit} k={k} a_base2k={a_base2k}"
                );

                // A buffer wider than its precision, sized from that precision,
                // gives the same product: the limbs past `k` are not read.
                let wide_infos = GLWELayout {
                    k: TorusPrecision((k + 2 * a_base2k) as u32),
                    ..a_infos
                };
                let mut wide_test = module_test.glwe_alloc_from_infos(&wide_infos);
                module_test.glwe_fill_from_source(&mut wide_test, &mut source);
                wide_twin::<BR, BT, Rg>(&a_ref, &mut wide_test);
                module_test.glwe_external_product(
                    &mut res_test,
                    &wide_test,
                    &ggsw_test.to_backend_ref(),
                    &mut poisoned_scratch::<BT>(module_test.glwe_external_product_tmp_bytes(&res_infos, &a_infos, &ggsw_infos))
                        .borrow(),
                );
                res_test.transfer_into(&mut have);
                assert_glwe_eq!(
                    res_ref,
                    have,
                    "glwe_external_product, operand wider than its precision: rank={rank} k_digit={k_digit} k={k} a_base2k={a_base2k}"
                );

                // Observe the internal DFT contract through canonical integer output,
                // never through backend-specific transform bytes. It reads the
                // operand at the GGSW's radix.
                if a_base2k == base2k {
                    macro_rules! internal {
                ($be:ty, $module:ident, $a:ident, $key:ident) => {{
                    let size=crate::reference::external_product::glwe::glwe_external_product_output_size::<$be,_,_,_>(&res_infos,&a_infos,&ggsw_infos);
                    let mut dft=$module.vec_znx_dft_alloc(n as usize,rank+1,size);
                    let bytes=<$be as poulpy_hal::layouts::Backend>::len_bytes(&dft.data);
                    <$be as poulpy_hal::layouts::Backend>::copy_from_host(&mut dft.data,&vec![0x55;bytes]);
                    $module.glwe_external_product_dft(&mut dft.to_backend_mut(),&$a,&$key.to_backend_ref(),&mut poisoned_scratch::<$be>($module.glwe_external_product_dft_tmp_bytes(&res_infos,&a_infos,&ggsw_infos)).borrow());
                    let mut normalized=$module.glwe_alloc_from_infos(&res_infos);
                    for col in 0..rank+1 {
                        let tmp=$module.vec_znx_idft_normalize_tmp_bytes(normalized.data.size(),size);
                        $module.vec_znx_idft_normalize(
                            1,
                            &mut <VecZnx<<$be as poulpy_hal::layouts::Backend>::OwnedBuf,
                            i64,
                            Rg> as VecZnxToBackendMut<$be, Rg>>::to_backend_mut(&mut normalized.data),
                            base2k,
                            res_infos.k.as_usize(),
                            0,
                            col,
                            &mut dft.to_backend_mut(),
                            col,
                            base2k,
                            None,
                            &mut [],
                            &mut poisoned_scratch::<$be>(tmp).borrow(),
                        );
                    }
                    normalized
                }};
            }
                    let internal_ref = internal!(BR, module_ref, a_ref, ggsw_ref);
                    let internal_test = internal!(BT, module_test, a_test, ggsw_test);
                    internal_test.transfer_into(&mut have);
                    assert_glwe_eq!(internal_ref, have, "external product DFT canonical parity");
                    let internal_twin = internal!(BT, module_test, twin_test, ggsw_test);
                    internal_twin.transfer_into(&mut have);
                    assert_glwe_eq!(internal_ref, have, "external product DFT, unnormalized operand");
                    assert_eq!(internal_ref, res_ref, "external product DFT disagrees with public operation");
                }

                // The assign query is measured independently at the operand's own width.
                let mut assigned_ref = module_ref.glwe_alloc_from_infos(&a_infos);
                let mut assigned_test = module_test.glwe_alloc_from_infos(&a_infos);
                a_ref.transfer_into(&mut assigned_ref);
                a_ref.transfer_into(&mut assigned_test);
                let mut scratch_ref =
                    poisoned_scratch::<BR>(module_ref.glwe_external_product_tmp_bytes(&a_infos, &a_infos, &ggsw_infos));
                let mut scratch_test =
                    poisoned_scratch::<BT>(module_test.glwe_external_product_tmp_bytes(&a_infos, &a_infos, &ggsw_infos));
                module_ref.glwe_external_product_assign(&mut assigned_ref, &ggsw_ref.to_backend_ref(), &mut scratch_ref.borrow());
                module_test.glwe_external_product_assign(
                    &mut assigned_test,
                    &ggsw_test.to_backend_ref(),
                    &mut scratch_test.borrow(),
                );
                let mut have = module_ref.glwe_alloc_from_infos(&a_infos);
                assigned_test.transfer_into(&mut have);
                assert_glwe_eq!(
                    assigned_ref,
                    have,
                    "glwe_external_product_assign: rank={rank} k_digit={k_digit} a_base2k={a_base2k}"
                );
                module_test.glwe_external_product_assign(
                    &mut twin_test,
                    &ggsw_test.to_backend_ref(),
                    &mut poisoned_scratch::<BT>(module_test.glwe_external_product_tmp_bytes(&a_infos, &a_infos, &ggsw_infos))
                        .borrow(),
                );
                twin_test.transfer_into(&mut have);
                assert_glwe_eq!(
                    assigned_ref,
                    have,
                    "glwe_external_product_assign, unnormalized operand: rank={rank} k_digit={k_digit} a_base2k={a_base2k}"
                );
            }
        }
    }
    // An input of precision 0 holds no limb: every digit width multiplies it
    // as the whole-limb path does.
    for k_digit in shapes.k_digits(k, base2k, 1) {
        let a_infos = GLWELayout {
            n: Degree(n),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision(0),
            rank: Rank(1),
        };
        let res_infos = GLWELayout {
            k: TorusPrecision((k + k_digit) as u32),
            ..a_infos
        };
        let ggsw_infos = GGSWLayout {
            n: Degree(n),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(k.div_ceil(k_digit) as u32),
            k_digit: TorusPrecision(k_digit as u32),
            k_aux: TorusPrecision(k_digit as u32),
            rank: Rank(1),
        };
        let a_ref = module_ref.glwe_alloc_from_infos(&a_infos);
        let mut a_test = module_test.glwe_alloc_from_infos(&a_infos);
        a_ref.transfer_into(&mut a_test);
        let mut ggsw_ref_coeffs = module_ref.ggsw_alloc_from_infos(&ggsw_infos);
        for row in 0..ggsw_infos.dnum.as_usize() {
            for col in 0..2 {
                module_ref.glwe_fill_from_source(&mut ggsw_ref_coeffs.at_view_mut(row, col), &mut source);
            }
        }
        let mut ggsw_test_coeffs = module_test.ggsw_alloc_from_infos(&ggsw_infos);
        ggsw_ref_coeffs.transfer_into(&mut ggsw_test_coeffs);
        let mut ggsw_ref = module_ref.ggsw_prepared_alloc_from_infos(&ggsw_infos);
        module_ref.ggsw_prepare(
            &mut ggsw_ref,
            &ggsw_ref_coeffs,
            &mut poisoned_scratch::<BR>(module_ref.ggsw_prepare_tmp_bytes(&ggsw_infos)).borrow(),
        );
        let mut ggsw_test = module_test.ggsw_prepared_alloc_from_infos(&ggsw_infos);
        module_test.ggsw_prepare(
            &mut ggsw_test,
            &ggsw_test_coeffs,
            &mut poisoned_scratch::<BT>(module_test.ggsw_prepare_tmp_bytes(&ggsw_infos)).borrow(),
        );
        let mut res_ref = ref_glwe(module_ref, &res_infos, &mut source);
        let mut res_test = module_test.glwe_alloc_from_infos(&res_infos);
        res_ref.transfer_into(&mut res_test);
        module_ref.glwe_external_product(
            &mut res_ref,
            &a_ref,
            &ggsw_ref.to_backend_ref(),
            &mut poisoned_scratch::<BR>(module_ref.glwe_external_product_tmp_bytes(&res_infos, &a_infos, &ggsw_infos)).borrow(),
        );
        module_test.glwe_external_product(
            &mut res_test,
            &a_test,
            &ggsw_test.to_backend_ref(),
            &mut poisoned_scratch::<BT>(module_test.glwe_external_product_tmp_bytes(&res_infos, &a_infos, &ggsw_infos)).borrow(),
        );
        let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
        res_test.transfer_into(&mut have);
        assert_glwe_eq!(
            res_ref,
            have,
            "glwe_external_product, input of precision 0: k_digit={k_digit}"
        );
    }
}
