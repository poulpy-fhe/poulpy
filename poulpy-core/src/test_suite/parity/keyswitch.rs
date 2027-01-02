//! Key-switch parity: the gadget digit loop, compared across backends.

use super::poisoned_scratch;
use crate::layouts::prepared::GGLWEPreparedToBackendRef;
use poulpy_hal::AlignedBuf;
use poulpy_hal::{
    api::{
        ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAlloc, VecZnxDftAlloc, VecZnxDftApply, VecZnxDftBytesOf, VecZnxDftCopy,
        VecZnxDftZero, VecZnxFillUniformSource, VecZnxFillUniformSourceAll, VecZnxIdftNormalize, VecZnxIdftNormalizeTmpBytes,
        VmpApplyDftToDft, VmpApplyDftToDftAdd, VmpApplyDftToDftAddTmpBytes, VmpApplyDftToDftTmpBytes, VmpPMatAlloc,
        VmpPMatPrepare, VmpPMatPrepareTmpBytes,
    },
    layouts::{
        Backend, DataView, HostDataMut, HostDataRef, MatZnx, MatZnxAtBackendMut, MatZnxToBackendRef, Module, PrepareHint, Ring,
        ScratchArena, ScratchOwned, VecZnx, VecZnxDftBackendMut, VecZnxDftBackendRef, VecZnxDftOwned, VecZnxDftToBackendMut,
        VecZnxDftToBackendRef, VecZnxToBackendMut, VecZnxToBackendRef, VmpPMat, VmpPMatToBackendMut, VmpPMatToBackendRef,
    },
    source::Source,
    test_suite::{TestParams, download_mat_znx, download_vec_znx, upload_mat_znx, upload_vec_znx},
};

use crate::{
    GGLWEKeyswitch, GLWEFill, GLWEKeyswitch, GLWENormalize,
    api::{GGLWEPreparedFactory, TransferInto},
    layouts::{
        BackendGLWE, Base2K, Degree, Dnum, Dsize, GGLWEAlloc, GGLWEInfos, GGLWELayout, GGLWEPrepared, GGLWEPreparedBackendRef,
        GLWEAlloc, GLWEInfos, GLWELayout, GLWEToBackendRef, LWEInfos, Rank, TorusPrecision, gadget_product_limbs, key_size,
    },
    oep::GGLWEProductDigitsStridedImpl,
    reference::keyswitching::{GGLWEProductDigitsStridedReference, GGLWEProductReference},
    test_suite::{
        assert_refuses_before_scratch,
        noise::assert_refuses_uncovered_input,
        parity::{
            DigitParityModule, ParityBackend, ParityShapes, ref_gglwe, ref_glwe, set_boundary_digits, unnormalized_twin,
            wide_twin,
        },
    },
};

/// Checks a backend's interleaved-digit product against the Core definition.
pub fn test_gglwe_product_digits_strided<BE, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    BE: poulpy_hal::test_suite::TestBackend<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    BE::OwnedBuf: HostDataMut,
    Module<BE>: VecZnxAlloc<BE>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VecZnxDftBytesOf
        + VecZnxDftCopy<BE, Rg>
        + VecZnxDftZero<BE, Rg>
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftAdd<BE, Rg>
        + VmpApplyDftToDftTmpBytes
        + VmpApplyDftToDftAddTmpBytes
        + VmpPMatAlloc<BE>
        + VmpPMatPrepare<BE, Rg>
        + VmpPMatPrepareTmpBytes
        + GGLWEProductDigitsStridedReference<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
{
    let mut source = module.source([2u8; 32]);
    let mut check = |dsize: usize,
                     (cols_in, cols_out): (usize, usize),
                     rows: usize,
                     a_size: usize,
                     (key_size, res_size): (usize, usize),
                     product_limbs: usize,
                     sparse: bool| {
        let default_tmp = module.gglwe_product_digits_strided_tmp_bytes_reference(
            res_size, cols_in, a_size, dsize, rows, cols_in, cols_out, key_size,
        );
        let backend_tmp = BE::gglwe_product_digits_strided_tmp_bytes(
            module, res_size, cols_in, a_size, dsize, rows, cols_in, cols_out, key_size,
        );
        let mut scratch = poisoned_scratch::<BE>(module.vmp_pmat_prepare_tmp_bytes(rows, cols_in, cols_out, key_size));

        let mut a = module.vec_znx_alloc(module.n(), cols_in, a_size);
        module.vec_znx_fill_uniform_source_all(base2k, a_size * base2k, &mut a, &mut source);
        let mut a_dft = module.vec_znx_dft_alloc(module.n(), cols_in, a_size);
        for col in 0..cols_in {
            let a = <VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendRef<BE, Rg>>::to_backend_ref(&a);
            module.vec_znx_dft_apply(1, 1, 0, &mut a_dft.to_backend_mut(), col, &a, col);
        }
        if sparse && a_size > 1 {
            let mut a_dft = a_dft.to_backend_mut();
            let mut prefix = a_dft.with_limb_range_mut(0, a_size - 1);
            for col in 0..cols_in {
                module.vec_znx_dft_zero(1, &mut prefix, col);
            }
        }

        let mut mat = module.mat_znx_alloc(module.n(), rows, cols_in, cols_out, key_size);
        for row in 0..rows {
            for col in 0..cols_in {
                let mut view = MatZnxAtBackendMut::<BE, Rg>::at_backend_mut(&mut mat, row, col);
                for out in 0..cols_out {
                    module.vec_znx_fill_uniform_source(1, base2k, key_size * base2k, &mut view, out, &mut source);
                }
            }
        }
        let mut pmat = module.vmp_pmat_alloc(module.n(), rows, cols_in, cols_out, key_size, PrepareHint::Reuse);
        let mat = <MatZnx<BE::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BE, Rg>>::to_backend_ref(&mat);
        module.vmp_pmat_prepare(&mut pmat.to_backend_mut(), &mat, &mut scratch.borrow());

        let mut want = module.vec_znx_dft_alloc(module.n(), cols_out, res_size);
        let sentinel = vec![1u8; BE::len_bytes(&want.data)];
        BE::copy_from_host(&mut want.data, &sentinel);
        let mut scratch = poisoned_scratch::<BE>(default_tmp);
        module.gglwe_product_digits_strided_reference(
            &mut want.to_backend_mut(),
            &a_dft.to_backend_ref(),
            dsize,
            product_limbs,
            &pmat.to_backend_ref(),
            &mut scratch.borrow(),
        );

        let mut have = module.vec_znx_dft_alloc(module.n(), cols_out, res_size);
        BE::copy_from_host(&mut have.data, &sentinel);
        let mut scratch = poisoned_scratch::<BE>(backend_tmp);
        BE::gglwe_product_digits_strided(
            module,
            &mut have.to_backend_mut(),
            &a_dft.to_backend_ref(),
            dsize,
            product_limbs,
            &pmat.to_backend_ref(),
            &mut scratch.borrow(),
        );

        let want = BE::to_host_bytes(&want.data);
        let have = BE::to_host_bytes(&have.data);
        assert_ne!(want, sentinel, "reference VMP did not overwrite the destination");
        assert_eq!(
            have, want,
            "strided VMP mismatch for dsize={dsize}, cols {cols_in}->{cols_out}, rows={rows}, a_size={a_size}, \
             key_size={key_size}, res_size={res_size}, product_limbs={product_limbs}, sparse={sparse}"
        );
    };

    let cases: [(usize, usize, usize, usize); 12] = [
        (2, 1, 2, 4),
        (2, 2, 1, 5),
        (2, 1, 2, 24),
        (3, 1, 2, 39),
        (4, 1, 2, 48),
        (5, 1, 2, 60),
        (6, 1, 2, 72),
        (7, 1, 2, 84),
        (3, 1, 1, 7),
        (3, 2, 2, 2),
        (2, 1, 1, 1),
        (3, 2, 1, 8),
    ];
    for (dsize, cols_in, cols_out, a_size) in cases {
        let rows = a_size.div_ceil(dsize);
        let product_terms = module.n().saturating_mul(rows).saturating_mul(dsize).saturating_mul(cols_in);
        let product_limbs = gadget_product_limbs(Base2K(base2k as u32), product_terms);
        for sparse in [false, true] {
            check(
                dsize,
                (cols_in, cols_out),
                rows,
                a_size,
                (a_size, a_size),
                product_limbs,
                sparse,
            );
        }
    }

    // Shapes on both sides of the gates an override may take: keys of one input and two output columns with one to
    // seven rows and up to 16 digits, which a fused rank-one kernel may serve, and keys of any other shape; keys
    // longer than the output and than 33 limbs; inputs shorter or longer than the key's digits; every spill width.
    let mut state = 0x6a09_e667_f3bc_c909u64;
    let mut below = |bound: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % bound as u64) as usize
    };
    for case in 0..96 {
        let rank_one = case % 2 == 0;
        let (cols_in, cols_out, rows, dsize) = if rank_one {
            let rows = 1 + below(7);
            (1, 2, rows, 1 + below((32 / rows).min(16)))
        } else {
            (1 + below(3), 1 + below(3), 1 + below(12), 1 + below(20))
        };
        let key_size = if rank_one { dsize + below(41 - dsize) } else { 1 + below(40) };
        let a_size = 1 + below((rows * dsize + 2).min(40));
        let res_size = 1 + below(key_size);
        let product_limbs = below(dsize + 1);
        check(
            dsize,
            (cols_in, cols_out),
            rows,
            a_size,
            (key_size, res_size),
            product_limbs,
            false,
        );
    }
    // Rank-one outputs of 33 and 34 limbs, on both sides of the most outputs a fused rank-one kernel may hold.
    for res_size in [33, 34] {
        check(8, (1, 2), 2, 16, (40, res_size), 8, false);
    }
}

/// Key layout for a `rank_in -> rank_out` switch covering `k` bits of input.
fn key_layout(n: u32, base2k: usize, k: usize, dsize: usize, rank_in: usize, rank_out: usize) -> GGLWELayout {
    key_layout_bits(n, base2k, k, dsize * base2k, rank_in, rank_out)
}

/// [`key_layout`] with digits of `k_digit` bits, on or off a limb boundary.
fn key_layout_bits(n: u32, base2k: usize, k: usize, k_digit: usize, rank_in: usize, rank_out: usize) -> GGLWELayout {
    key_layout_offset(n, base2k, k, k_digit, 0, rank_in, rank_out)
}

/// [`key_layout_bits`] with rows `k_offset` bits lower.
fn key_layout_offset(
    n: u32,
    base2k: usize,
    k: usize,
    k_digit: usize,
    k_offset: usize,
    rank_in: usize,
    rank_out: usize,
) -> GGLWELayout {
    GGLWELayout {
        n: Degree(n),
        base2k: Base2K(base2k as u32),
        dnum: Dnum(k.div_ceil(k_digit) as u32),
        k_digit: TorusPrecision(k_digit as u32),
        k_offset: TorusPrecision(k_offset as u32),
        k_aux: TorusPrecision(k_digit as u32),
        rank_in: Rank(rank_in as u32),
        rank_out: Rank(rank_out as u32),
        stride: 1,
    }
}

/// `a0`'s product in a fresh accumulator of `acc_size` limbs, `a1`'s added to it, then one inverse transform per column
/// into a GLWE of `res_infos`, each call on exactly its query at `a_infos`.
fn keyswitch_dft_add_driver<BE, A0, A1, Rg: Ring>(
    module: &Module<BE>,
    res_infos: &GLWELayout,
    a_infos: &GLWELayout,
    a0: &A0,
    a1: &A1,
    key: &GGLWEPrepared<BE::OwnedBuf, BE, Rg>,
) -> BackendGLWE<BE, Rg>
where
    BE: ParityBackend<Rg>,
    Module<BE>: GLWEKeyswitch<BE, Rg> + VecZnxDftAlloc<BE> + VecZnxIdftNormalize<BE, Rg> + VecZnxIdftNormalizeTmpBytes,
    A0: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    A1: GLWEToBackendRef<BE, Rg> + GLWEInfos,
    GGLWEPrepared<BE::OwnedBuf, BE, Rg>: GGLWEPreparedToBackendRef<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let (n, cols, acc_size) = (res_infos.n.as_usize(), res_infos.rank.as_usize() + 1, res_infos.size());
    let key = key.to_backend_ref();
    let mut acc = module.vec_znx_dft_alloc(n, cols, acc_size);
    module.glwe_keyswitch_dft(
        &mut acc.to_backend_mut(),
        a0,
        &key,
        &mut poisoned_scratch::<BE>(module.glwe_keyswitch_dft_tmp_bytes(acc_size, a_infos, &key)).borrow(),
    );
    module.glwe_keyswitch_dft_add(
        &mut acc.to_backend_mut(),
        a1,
        &key,
        &mut poisoned_scratch::<BE>(module.glwe_keyswitch_dft_add_tmp_bytes(acc_size, a_infos, &key)).borrow(),
    );
    let mut res: BackendGLWE<BE, Rg> = module.glwe_alloc_from_infos(res_infos);
    let (base2k, res_k) = (res_infos.base2k.as_usize(), res_infos.k.as_usize());
    let tmp_bytes = module.vec_znx_idft_normalize_tmp_bytes(acc_size, acc_size);
    for col in 0..cols {
        module.vec_znx_idft_normalize(
            1,
            &mut <VecZnx<BE::OwnedBuf, i64, Rg> as VecZnxToBackendMut<BE, Rg>>::to_backend_mut(&mut res.data),
            base2k,
            res_k,
            0,
            col,
            &mut acc.to_backend_mut(),
            col,
            base2k,
            None,
            &mut [],
            &mut poisoned_scratch::<BE>(tmp_bytes).arena(),
        );
    }
    res
}

/// `glwe_keyswitch_dft_add` on an accumulator of `glwe_keyswitch_dft`, at every key layout, compared after the inverse
/// transform, on a canonical, a flag-clear and a wide input, and its refusal of an input past the key.
pub fn test_glwe_keyswitch_dft_add_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEKeyswitch<BR, Rg>
        + GGLWEPreparedFactory<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxIdftNormalize<BR, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    Module<BT>: GLWEKeyswitch<BT, Rg>
        + GGLWEPreparedFactory<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxIdftNormalize<BT, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());

    let n = params.n as u32;
    let base2k = params.base2k;
    let k_in = 4 * base2k + 1;
    let mut source = module_ref.source([8u8; 32]);

    for k_offset in [0, base2k + 3] {
        for &rank_in in &shapes.ranks {
            for &rank_out in &shapes.ranks {
                for k_digit in shapes.k_digits(k_in, base2k, rank_in.max(rank_out)) {
                    let a_infos = GLWELayout {
                        n: Degree(n),
                        base2k: Base2K(base2k as u32),
                        k: TorusPrecision(k_in as u32),
                        rank: Rank(rank_in as u32),
                    };
                    let res_k = if k_offset == 0 {
                        k_in + k_digit
                    } else {
                        k_offset + k_in.div_ceil(k_digit) * k_digit
                    };
                    let res_infos = GLWELayout {
                        n: Degree(n),
                        base2k: Base2K(base2k as u32),
                        k: TorusPrecision(res_k as u32),
                        rank: Rank(rank_out as u32),
                    };
                    let key_infos = key_layout_offset(n, base2k, k_in, k_digit, k_offset, rank_in, rank_out);

                    let a0_ref = ref_glwe(module_ref, &a_infos, &mut source);
                    let a1_ref = ref_glwe(module_ref, &a_infos, &mut source);
                    let key_ref_coeffs = ref_gglwe(module_ref, &key_infos, &mut source);
                    let mut a0_test = module_test.glwe_alloc_from_infos(&a_infos);
                    a0_ref.transfer_into(&mut a0_test);
                    let mut a1_test = module_test.glwe_alloc_from_infos(&a_infos);
                    a1_ref.transfer_into(&mut a1_test);
                    let mut key_test_coeffs = module_test.gglwe_alloc_from_infos(&key_infos);
                    key_ref_coeffs.transfer_into(&mut key_test_coeffs);

                    let mut key_ref = module_ref.gglwe_prepared_alloc_from_infos(&key_infos);
                    module_ref.gglwe_prepare(
                        &mut key_ref,
                        &key_ref_coeffs,
                        &mut poisoned_scratch::<BR>(module_ref.gglwe_prepare_tmp_bytes(&key_infos)).borrow(),
                    );
                    let mut key_test = module_test.gglwe_prepared_alloc_from_infos(&key_infos);
                    module_test.gglwe_prepare(
                        &mut key_test,
                        &key_test_coeffs,
                        &mut poisoned_scratch::<BT>(module_test.gglwe_prepare_tmp_bytes(&key_infos)).borrow(),
                    );

                    let want = keyswitch_dft_add_driver(module_ref, &res_infos, &a_infos, &a0_ref, &a1_ref, &key_ref);
                    let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                    keyswitch_dft_add_driver(module_test, &res_infos, &a_infos, &a0_test, &a1_test, &key_test)
                        .transfer_into(&mut have);
                    assert_glwe_eq!(
                        want,
                        have,
                        "glwe_keyswitch_dft_add: rank_in={rank_in} rank_out={rank_out} k_digit={k_digit} k_offset={k_offset}"
                    );

                    unnormalized_twin::<BR, BT, Rg>(&a1_ref, &mut a1_test);
                    keyswitch_dft_add_driver(module_test, &res_infos, &a_infos, &a0_test, &a1_test, &key_test)
                        .transfer_into(&mut have);
                    assert_glwe_eq!(
                        want,
                        have,
                        "glwe_keyswitch_dft_add, unnormalized operand: rank_in={rank_in} rank_out={rank_out} \
                         k_digit={k_digit} k_offset={k_offset}"
                    );

                    let mut wide_test = module_test.glwe_alloc_from_infos(&GLWELayout {
                        k: TorusPrecision((k_in + 2 * base2k) as u32),
                        ..a_infos
                    });
                    module_test.glwe_fill_from_source(&mut wide_test, &mut source);
                    wide_twin::<BR, BT, Rg>(&a1_ref, &mut wide_test);
                    keyswitch_dft_add_driver(module_test, &res_infos, &a_infos, &a0_test, &wide_test, &key_test)
                        .transfer_into(&mut have);
                    assert_glwe_eq!(
                        want,
                        have,
                        "glwe_keyswitch_dft_add, operand wider than its precision: rank_in={rank_in} rank_out={rank_out} \
                         k_digit={k_digit} k_offset={k_offset}"
                    );

                    let past_key = module_test.glwe_alloc_from_infos(&GLWELayout {
                        k: TorusPrecision(key_infos.max_input_k().0 + 1),
                        ..a_infos
                    });
                    let key = key_test.to_backend_ref();
                    let acc_size = res_infos.size();
                    let mut acc = module_test.vec_znx_dft_alloc(n as usize, rank_out + 1, acc_size);
                    module_test.glwe_keyswitch_dft(
                        &mut acc.to_backend_mut(),
                        &a0_test,
                        &key,
                        &mut poisoned_scratch::<BT>(module_test.glwe_keyswitch_dft_tmp_bytes(acc_size, &a_infos, &key)).borrow(),
                    );
                    let before = BT::to_host_bytes(&acc.data);
                    assert_refuses_uncovered_input("glwe_keyswitch_dft_add took an input one bit past its key", || {
                        module_test.glwe_keyswitch_dft_add(
                            &mut acc.to_backend_mut(),
                            &past_key,
                            &key,
                            &mut poisoned_scratch::<BT>(0).borrow(),
                        )
                    });
                    assert!(BT::to_host_bytes(&acc.data) == before, "a refused call wrote the accumulator");
                }
            }
        }
    }
}

/// `glwe_keyswitch` agrees with the selected comparison backend byte-for-byte.
///
/// Sweeps `dsize` and both ranks, so every branch of the digit loop is compared:
/// the `dsize == 1` short circuit, the `di == 0` overwriting pass, and the
/// narrowed accumulating passes above it.
pub fn test_glwe_keyswitch_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEKeyswitch<BR, Rg> + GLWENormalize<BR, Rg> + GGLWEPreparedFactory<BR, Rg>,
    Module<BT>: GLWEKeyswitch<BT, Rg> + GGLWEPreparedFactory<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());

    let n = params.n as u32;
    let base2k = params.base2k;
    let k_in = 4 * base2k + 1;
    let mut source = module_ref.source([7u8; 32]);

    // Offset-free keys, and keys whose rows sit an unaligned offset lower.
    for (k_offset, a_base2k) in [(0, base2k), (0, base2k - 1), (base2k + 3, base2k), (base2k + 3, base2k - 1)] {
        for &rank_in in &shapes.ranks {
            for &rank_out in &shapes.ranks {
                for k_digit in shapes.k_digits(k_in, base2k, rank_in.max(rank_out)) {
                    let a_infos = GLWELayout {
                        n: Degree(n),
                        base2k: Base2K(a_base2k as u32),
                        k: TorusPrecision(k_in as u32),
                        rank: Rank(rank_in as u32),
                    };
                    // An offset key's output reaches only as far as its rows.
                    let res_k = if k_offset == 0 {
                        k_in + k_digit
                    } else {
                        k_offset + k_in.div_ceil(k_digit) * k_digit
                    };
                    let res_infos = GLWELayout {
                        n: Degree(n),
                        base2k: Base2K(base2k as u32),
                        k: TorusPrecision(res_k as u32),
                        rank: Rank(rank_out as u32),
                    };
                    let key_infos = key_layout_offset(n, base2k, k_in, k_digit, k_offset, rank_in, rank_out);

                    let mut a_ref = ref_glwe(module_ref, &a_infos, &mut source);
                    a_ref.noise = Some(crate::ComponentNoise::from_secret(
                        crate::Distribution::TernaryProb(0.5),
                        rank_in,
                    ));
                    let mut key_ref_coeffs = ref_gglwe(module_ref, &key_infos, &mut source);
                    key_ref_coeffs.noise = Some(crate::ComponentNoise::from_secret(
                        crate::Distribution::TernaryProb(1.0),
                        rank_out,
                    ));

                    let mut a_test = module_test.glwe_alloc_from_infos(&a_infos);
                    a_ref.transfer_into(&mut a_test);
                    let mut key_test_coeffs = module_test.gglwe_alloc_from_infos(&key_infos);
                    key_ref_coeffs.transfer_into(&mut key_test_coeffs);

                    let mut res_ref = ref_glwe(module_ref, &res_infos, &mut source);
                    let mut res_test = module_test.glwe_alloc_from_infos(&res_infos);
                    res_ref.transfer_into(&mut res_test);

                    let mut scratch_ref = poisoned_scratch::<BR>(module_ref.gglwe_prepare_tmp_bytes(&key_infos));
                    let mut scratch_test = poisoned_scratch::<BT>(module_test.gglwe_prepare_tmp_bytes(&key_infos));

                    let mut key_ref = module_ref.gglwe_prepared_alloc_from_infos(&key_infos);
                    module_ref.gglwe_prepare(&mut key_ref, &key_ref_coeffs, &mut scratch_ref.borrow());
                    let mut key_test = module_test.gglwe_prepared_alloc_from_infos(&key_infos);
                    module_test.gglwe_prepare(&mut key_test, &key_test_coeffs, &mut scratch_test.borrow());

                    let mut scratch_ref =
                        poisoned_scratch::<BR>(module_ref.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos));
                    let mut scratch_test =
                        poisoned_scratch::<BT>(module_test.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos));

                    module_ref.glwe_keyswitch(&mut res_ref, &a_ref, &key_ref.to_backend_ref(), &mut scratch_ref.borrow());
                    module_test.glwe_keyswitch(&mut res_test, &a_test, &key_test.to_backend_ref(), &mut scratch_test.borrow());

                    assert_eq!(res_ref.noise(), None);
                    assert_eq!(res_test.noise(), None);
                    assert_ne!(res_ref.noise(), a_ref.noise());
                    let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                    res_test.transfer_into(&mut have);
                    assert_glwe_eq!(
                        res_ref,
                        have,
                        "glwe_keyswitch: rank_in={rank_in} rank_out={rank_out} k_digit={k_digit} k_offset={k_offset} k_in={k_in} a_base2k={a_base2k}"
                    );

                    unnormalized_twin::<BR, BT, Rg>(&a_ref, &mut a_test);
                    module_test.glwe_keyswitch(
                        &mut res_test,
                        &a_test,
                        &key_test.to_backend_ref(),
                        &mut poisoned_scratch::<BT>(module_test.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos))
                            .borrow(),
                    );
                    res_test.transfer_into(&mut have);
                    assert_glwe_eq!(
                        res_ref,
                        have,
                        "glwe_keyswitch, unnormalized operand: rank_in={rank_in} rank_out={rank_out} k_digit={k_digit} k_in={k_in} \
                     a_base2k={a_base2k}"
                    );

                    // A buffer wider than its precision, sized from that precision,
                    // gives the same switch: the limbs past `k_in` are not read.
                    let wide_infos = GLWELayout {
                        k: TorusPrecision((k_in + 2 * a_base2k) as u32),
                        ..a_infos
                    };
                    let mut wide_test = module_test.glwe_alloc_from_infos(&wide_infos);
                    module_test.glwe_fill_from_source(&mut wide_test, &mut source);
                    wide_twin::<BR, BT, Rg>(&a_ref, &mut wide_test);
                    module_test.glwe_keyswitch(
                        &mut res_test,
                        &wide_test,
                        &key_test.to_backend_ref(),
                        &mut poisoned_scratch::<BT>(module_test.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos))
                            .borrow(),
                    );
                    res_test.transfer_into(&mut have);
                    assert_glwe_eq!(
                        res_ref,
                        have,
                        "glwe_keyswitch, operand wider than its precision: rank_in={rank_in} rank_out={rank_out} k_digit={k_digit} \
                     k_in={k_in} a_base2k={a_base2k}"
                    );

                    // Digits no normalization gives, under the canonical flag. An input at another radix gives the
                    // switch of its normalized digits, unless an offset lowers it: its digits are then read as they are.
                    set_boundary_digits::<BR, Rg>(&mut a_ref);
                    a_ref.transfer_into(&mut a_test);
                    let switch_ref = |a: &BackendGLWE<BR, Rg>, res: &mut BackendGLWE<BR, Rg>| {
                        let bytes = module_ref.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos);
                        module_ref.glwe_keyswitch(res, a, &key_ref.to_backend_ref(), &mut poisoned_scratch::<BR>(bytes).borrow());
                    };
                    switch_ref(&a_ref, &mut res_ref);
                    module_test.glwe_keyswitch(
                        &mut res_test,
                        &a_test,
                        &key_test.to_backend_ref(),
                        &mut poisoned_scratch::<BT>(module_test.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos))
                            .borrow(),
                    );
                    res_test.transfer_into(&mut have);
                    let case = format!(
                        "rank_in={rank_in} rank_out={rank_out} k_digit={k_digit} k_offset={k_offset} k_in={k_in} a_base2k={a_base2k}"
                    );
                    assert_glwe_eq!(res_ref, have, "glwe_keyswitch, boundary digits: {case}");
                    if k_offset == 0 && a_base2k != base2k {
                        let mut a_norm = module_ref.glwe_alloc_from_infos(&a_infos);
                        let bytes = module_ref.glwe_normalize_tmp_bytes();
                        module_ref.glwe_normalize(&mut a_norm, &a_ref, &mut poisoned_scratch::<BR>(bytes).borrow());
                        switch_ref(&a_norm, &mut have);
                        assert_glwe_eq!(res_ref, have, "glwe_keyswitch, boundary digits normalized first: {case}");
                    }
                }
            }
        }
    }
    // An input of precision 0 holds no limb: every digit width switches it as
    // the whole-limb path does, to the key's body alone.
    for k_digit in shapes.k_digits(k_in, base2k, 1) {
        let a_infos = GLWELayout {
            n: Degree(n),
            base2k: Base2K(base2k as u32),
            k: TorusPrecision(0),
            rank: Rank(1),
        };
        let res_infos = GLWELayout {
            k: TorusPrecision((k_in + k_digit) as u32),
            ..a_infos
        };
        let key_infos = key_layout_bits(n, base2k, k_in, k_digit, 1, 1);
        let a_ref = module_ref.glwe_alloc_from_infos(&a_infos);
        let mut a_test = module_test.glwe_alloc_from_infos(&a_infos);
        a_ref.transfer_into(&mut a_test);
        let key_ref_coeffs = ref_gglwe(module_ref, &key_infos, &mut source);
        let mut key_test_coeffs = module_test.gglwe_alloc_from_infos(&key_infos);
        key_ref_coeffs.transfer_into(&mut key_test_coeffs);
        let mut key_ref = module_ref.gglwe_prepared_alloc_from_infos(&key_infos);
        module_ref.gglwe_prepare(
            &mut key_ref,
            &key_ref_coeffs,
            &mut poisoned_scratch::<BR>(module_ref.gglwe_prepare_tmp_bytes(&key_infos)).borrow(),
        );
        let mut key_test = module_test.gglwe_prepared_alloc_from_infos(&key_infos);
        module_test.gglwe_prepare(
            &mut key_test,
            &key_test_coeffs,
            &mut poisoned_scratch::<BT>(module_test.gglwe_prepare_tmp_bytes(&key_infos)).borrow(),
        );
        let mut res_ref = ref_glwe(module_ref, &res_infos, &mut source);
        let mut res_test = module_test.glwe_alloc_from_infos(&res_infos);
        res_ref.transfer_into(&mut res_test);
        module_ref.glwe_keyswitch(
            &mut res_ref,
            &a_ref,
            &key_ref.to_backend_ref(),
            &mut poisoned_scratch::<BR>(module_ref.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos)).borrow(),
        );
        module_test.glwe_keyswitch(
            &mut res_test,
            &a_test,
            &key_test.to_backend_ref(),
            &mut poisoned_scratch::<BT>(module_test.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos)).borrow(),
        );
        let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
        res_test.transfer_into(&mut have);
        assert_glwe_eq!(res_ref, have, "glwe_keyswitch, input of precision 0: k_digit={k_digit}");
    }
}

/// `glwe_keyswitch_assign` agrees with the selected comparison backend byte-for-byte.
pub fn test_glwe_keyswitch_assign_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEKeyswitch<BR, Rg> + GGLWEPreparedFactory<BR, Rg>,
    Module<BT>: GLWEKeyswitch<BT, Rg> + GGLWEPreparedFactory<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());

    let n = params.n as u32;
    let base2k = params.base2k;
    let k = 4 * base2k + 1;
    let mut source = module_ref.source([11u8; 32]);

    for res_base2k in [base2k, base2k - 1] {
        for &rank in &shapes.ranks {
            for k_digit in shapes.k_digits(k, base2k, rank) {
                let res_infos = GLWELayout {
                    n: Degree(n),
                    base2k: Base2K(res_base2k as u32),
                    k: TorusPrecision(k as u32),
                    rank: Rank(rank as u32),
                };
                let key_infos = key_layout_bits(n, base2k, k, k_digit, rank, rank);

                let mut res_ref = ref_glwe(module_ref, &res_infos, &mut source);
                let key_ref_coeffs = ref_gglwe(module_ref, &key_infos, &mut source);

                let mut res_test = module_test.glwe_alloc_from_infos(&res_infos);
                res_ref.transfer_into(&mut res_test);
                let mut key_test_coeffs = module_test.gglwe_alloc_from_infos(&key_infos);
                key_ref_coeffs.transfer_into(&mut key_test_coeffs);

                let mut scratch_ref = poisoned_scratch::<BR>(module_ref.gglwe_prepare_tmp_bytes(&key_infos));
                let mut scratch_test = poisoned_scratch::<BT>(module_test.gglwe_prepare_tmp_bytes(&key_infos));

                let mut key_ref = module_ref.gglwe_prepared_alloc_from_infos(&key_infos);
                module_ref.gglwe_prepare(&mut key_ref, &key_ref_coeffs, &mut scratch_ref.borrow());
                let mut key_test = module_test.gglwe_prepared_alloc_from_infos(&key_infos);
                module_test.gglwe_prepare(&mut key_test, &key_test_coeffs, &mut scratch_test.borrow());

                let mut scratch_ref =
                    poisoned_scratch::<BR>(module_ref.glwe_keyswitch_tmp_bytes(&res_infos, &res_infos, &key_infos));
                let mut scratch_test =
                    poisoned_scratch::<BT>(module_test.glwe_keyswitch_tmp_bytes(&res_infos, &res_infos, &key_infos));

                let mut twin_test = module_test.glwe_alloc_from_infos(&res_infos);
                unnormalized_twin::<BR, BT, Rg>(&res_ref, &mut twin_test);

                module_ref.glwe_keyswitch_assign(&mut res_ref, &key_ref.to_backend_ref(), &mut scratch_ref.borrow());
                module_test.glwe_keyswitch_assign(&mut res_test, &key_test.to_backend_ref(), &mut scratch_test.borrow());

                let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                res_test.transfer_into(&mut have);
                assert_glwe_eq!(
                    res_ref,
                    have,
                    "glwe_keyswitch_assign: rank={rank} k_digit={k_digit} k={k} res_base2k={res_base2k}"
                );

                module_test.glwe_keyswitch_assign(
                    &mut twin_test,
                    &key_test.to_backend_ref(),
                    &mut poisoned_scratch::<BT>(module_test.glwe_keyswitch_tmp_bytes(&res_infos, &res_infos, &key_infos))
                        .borrow(),
                );
                twin_test.transfer_into(&mut have);
                assert_glwe_eq!(
                    res_ref,
                    have,
                    "glwe_keyswitch_assign, unnormalized operand: rank={rank} k_digit={k_digit} k={k} res_base2k={res_base2k}"
                );
            }
        }
    }
}

/// `gglwe_keyswitch` agrees with the selected comparison backend byte-for-byte.
pub fn test_gglwe_keyswitch_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GGLWEKeyswitch<BR, Rg> + GGLWEPreparedFactory<BR, Rg>,
    Module<BT>: GGLWEKeyswitch<BT, Rg> + GGLWEPreparedFactory<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());

    let n = params.n as u32;
    let base2k = params.base2k;
    let k = 4 * base2k + 1;
    let mut source = module_ref.source([23u8; 32]);

    for &rank in &shapes.ranks {
        for k_digit in shapes.k_digits(k, base2k, rank) {
            let a_infos = key_layout(n, base2k, k, 1, rank, rank);
            let res_infos = key_layout(n, base2k, k, 1, rank, rank);
            // Decomposes the rows it switches whole, their guard included.
            let key_infos = key_layout_bits(n, base2k, a_infos.k().as_usize(), k_digit, rank, rank);

            let a_ref = ref_gglwe(module_ref, &a_infos, &mut source);
            let key_ref_coeffs = ref_gglwe(module_ref, &key_infos, &mut source);

            let mut a_test = module_test.gglwe_alloc_from_infos(&a_infos);
            a_ref.transfer_into(&mut a_test);
            let mut key_test_coeffs = module_test.gglwe_alloc_from_infos(&key_infos);
            key_ref_coeffs.transfer_into(&mut key_test_coeffs);

            let mut res_ref = ref_gglwe(module_ref, &res_infos, &mut source);
            let mut res_test = module_test.gglwe_alloc_from_infos(&res_infos);
            res_ref.transfer_into(&mut res_test);

            let mut scratch_ref = poisoned_scratch::<BR>(module_ref.gglwe_prepare_tmp_bytes(&key_infos));
            let mut scratch_test = poisoned_scratch::<BT>(module_test.gglwe_prepare_tmp_bytes(&key_infos));

            let mut key_ref = module_ref.gglwe_prepared_alloc_from_infos(&key_infos);
            module_ref.gglwe_prepare(&mut key_ref, &key_ref_coeffs, &mut scratch_ref.borrow());
            let mut key_test = module_test.gglwe_prepared_alloc_from_infos(&key_infos);
            module_test.gglwe_prepare(&mut key_test, &key_test_coeffs, &mut scratch_test.borrow());

            let mut scratch_ref = poisoned_scratch::<BR>(module_ref.gglwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos));
            let mut scratch_test =
                poisoned_scratch::<BT>(module_test.gglwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &key_infos));

            module_ref.gglwe_keyswitch(&mut res_ref, &a_ref, &key_ref.to_backend_ref(), &mut scratch_ref.borrow());
            module_test.gglwe_keyswitch(&mut res_test, &a_test, &key_test.to_backend_ref(), &mut scratch_test.borrow());

            let mut have = module_ref.gglwe_alloc_from_infos(&res_infos);
            res_test.transfer_into(&mut have);
            assert_eval_eq!(res_ref, have, "gglwe_keyswitch: rank={rank} k_digit={k_digit} k={k}");

            // The assign query is measured independently at the operand's own width.
            let mut assigned_ref = module_ref.gglwe_alloc_from_infos(&a_infos);
            let mut assigned_test = module_test.gglwe_alloc_from_infos(&a_infos);
            a_ref.transfer_into(&mut assigned_ref);
            a_ref.transfer_into(&mut assigned_test);
            let mut scratch_ref = poisoned_scratch::<BR>(module_ref.gglwe_keyswitch_tmp_bytes(&a_infos, &a_infos, &key_infos));
            let mut scratch_test = poisoned_scratch::<BT>(module_test.gglwe_keyswitch_tmp_bytes(&a_infos, &a_infos, &key_infos));
            module_ref.gglwe_keyswitch_assign(&mut assigned_ref, &key_ref.to_backend_ref(), &mut scratch_ref.borrow());
            module_test.gglwe_keyswitch_assign(&mut assigned_test, &key_test.to_backend_ref(), &mut scratch_test.borrow());
            let mut have = module_ref.gglwe_alloc_from_infos(&a_infos);
            assigned_test.transfer_into(&mut have);
            assert_eval_eq!(assigned_ref, have, "gglwe_keyswitch_assign: rank={rank} k_digit={k_digit}");
        }
    }
}

/// The product over a coarsened view equals the product over a key built from
/// exactly the rows it selects.
///
/// This is the coarsening oracle: it pins the row map `(i + 1) * stride - 1`
/// and the derived `dnum`/`k_aux`, and that no skipped row is ever read.
pub fn test_gglwe_product_dft_selected<BE, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    BE: poulpy_hal::test_suite::TestBackend<Rg, ZnxWord = i64>,
    Module<BE>: GGLWEProductReference<BE, Rg>
        + VecZnxDftAlloc<BE>
        + VecZnxDftApply<BE, Rg>
        + VmpPMatAlloc<BE>
        + VmpPMatPrepare<BE, Rg>
        + VmpPMatPrepareTmpBytes,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE>,
{
    let mut source = module.source([3u8; 32]);
    let n: u32 = module.n() as u32;
    // (stored dsize, stored dnum, coarsening factor, input limbs).
    let cases: [(u32, u32, u32, usize); 9] = [
        (1, 8, 1, 4),
        (1, 8, 2, 4),
        (1, 12, 3, 4),
        (1, 12, 4, 6),
        (2, 8, 2, 5),
        (2, 6, 3, 6),
        (4, 4, 1, 8),
        (4, 4, 2, 8),
        (8, 8, 2, 12),
    ];

    for (dsize, dnum, s, input_size) in cases {
        let parent = GGLWELayout {
            n: Degree(n),
            base2k: Base2K(base2k as u32),
            dnum: Dnum(dnum),
            k_digit: crate::layouts::k_digit_of(Base2K(base2k as u32), Dsize(dsize)),
            k_offset: TorusPrecision(0),
            k_aux: TorusPrecision(dsize * base2k as u32 + n.ilog2()),
            rank_in: Rank(1),
            rank_out: Rank(1),
            stride: 1,
        };
        let effective = TorusPrecision(dsize * s * base2k as u32);
        let coarse: GGLWELayout = parent.at_k_digit(effective).unwrap();
        let (stride, sel_dnum, sel_k_aux) = (s as usize, coarse.dnum, coarse.k_aux);
        let (cols_in, cols_out) = (parent.rank_in.as_usize(), (parent.rank_out + 1).as_usize());
        let (rows, size) = (parent.dnum.as_usize(), parent.max_size());
        let sel_rows = sel_dnum.as_usize();
        // Coarsening moves rows into the guard, so the two spans agree.
        assert_eq!(key_size(parent.base2k, sel_dnum, effective, sel_k_aux), size);

        let mut prep = ScratchOwned::<BE>::alloc(module.vmp_pmat_prepare_tmp_bytes(rows, cols_in, cols_out, size));

        let mut a = module.vec_znx_alloc(module.n(), cols_in, input_size);
        module.vec_znx_fill_uniform_source_all(base2k, input_size * base2k, &mut a, &mut source);
        let mut a_dft = module.vec_znx_dft_alloc(module.n(), cols_in, input_size);
        for col in 0..cols_in {
            let a = <VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> as VecZnxToBackendRef<BE, Rg>>::to_backend_ref(&a);
            module.vec_znx_dft_apply(1, 1, 0, &mut a_dft.to_backend_mut(), col, &a, col);
        }

        let mut sampled = module.mat_znx_alloc(module.n(), rows, cols_in, cols_out, size);
        for row in 0..rows {
            for col in 0..cols_in {
                let mut view = MatZnxAtBackendMut::<BE, Rg>::at_backend_mut(&mut sampled, row, col);
                for out in 0..cols_out {
                    module.vec_znx_fill_uniform_source(1, base2k, size * base2k, &mut view, out, &mut source);
                }
            }
        }
        let mut mat = download_mat_znx::<BE, Rg>(&sampled);

        let selected: Vec<usize> = (0..sel_rows).map(|i| (i + 1) * s as usize - 1).collect();
        let row_len: usize = n as usize * cols_out * size;
        // Poison every skipped row: reading any of it changes the result.
        let poison = |mat: &mut MatZnx<AlignedBuf, i64, Rg>, with: i64| {
            for row in 0..rows {
                for c in 0..cols_in {
                    if !selected.contains(&row) {
                        let at = (row * cols_in + c) * row_len;
                        mat.raw_mut()[at..at + row_len].fill(with);
                    }
                }
            }
        };
        poison(&mut mat, i64::MIN + 1);

        // Oracle: a key holding exactly the selected rows, used natively. It is built
        // on the host and uploaded, so the backend's buffers need not be host-resident.
        let mut sel = download_mat_znx::<BE, Rg>(&module.mat_znx_alloc(module.n(), sel_rows, cols_in, cols_out, size));
        for (i, &src_row) in selected.iter().enumerate() {
            for c in 0..cols_in {
                let (src, dst) = ((src_row * cols_in + c) * row_len, (i * cols_in + c) * row_len);
                let row = mat.raw()[src..src + row_len].to_vec();
                sel.raw_mut()[dst..dst + row_len].copy_from_slice(&row);
            }
        }

        let prepare = |m: &MatZnx<AlignedBuf, i64, Rg>, rows: usize, scratch: &mut ScratchOwned<BE>| {
            let mut pmat = module.vmp_pmat_alloc(module.n(), rows, cols_in, cols_out, size, PrepareHint::Reuse);
            module.vmp_pmat_prepare(
                &mut pmat.to_backend_mut(),
                &<MatZnx<BE::OwnedBuf, i64, Rg> as MatZnxToBackendRef<BE, Rg>>::to_backend_ref(&upload_mat_znx::<BE, Rg>(m)),
                &mut scratch.borrow(),
            );
            pmat
        };
        let parent_pmat = prepare(&mat, rows, &mut prep);
        let sel_pmat = prepare(&sel, sel_rows, &mut prep);

        // Both keys are read at the effective decomposition; only the stride
        // and the matrix behind them differ.
        fn key_of<'a, BE: Backend, Rg: Ring>(
            pmat: &'a VmpPMat<BE::OwnedBuf, BE::DftWord, BE, Rg>,
            layout: &GGLWELayout,
            stride: usize,
        ) -> GGLWEPreparedBackendRef<'a, BE, Rg>
        where
            VmpPMat<BE::OwnedBuf, BE::DftWord, BE, Rg>: VmpPMatToBackendRef<BE, Rg>,
        {
            GGLWEPrepared {
                noise: None,
                data: pmat.to_backend_ref(),
                base2k: layout.base2k,
                k_digit: layout.k_digit,
                k_offset: layout.k_offset,
                k_aux: layout.k_aux,
                dnum: layout.dnum,
                stride,
            }
        }
        let effective_layout = GGLWELayout {
            dnum: sel_dnum,
            k_digit: effective,
            k_offset: TorusPrecision(0),
            k_aux: sel_k_aux,
            stride,
            ..parent
        };

        let product = |key: &GGLWEPreparedBackendRef<'_, BE, Rg>, scratch: &mut ScratchOwned<BE>| {
            let mut res = module.vec_znx_dft_alloc(module.n(), cols_out, size);
            module.gglwe_product_dft_reference(
                &mut res.to_backend_mut(),
                &a_dft.to_backend_ref(),
                key,
                1,
                &mut scratch.borrow(),
            );
            BE::to_host_bytes(&res.data)
        };

        let mut scratch = ScratchOwned::<BE>::alloc(
            module
                .gglwe_product_dft_tmp_bytes_reference(size, input_size, &key_of(&parent_pmat, &effective_layout, stride))
                .max(module.gglwe_product_dft_tmp_bytes_reference(size, input_size, &key_of(&sel_pmat, &effective_layout, 1))),
        );
        let want = product(&key_of(&sel_pmat, &effective_layout, 1), &mut scratch);
        let have = product(&key_of(&parent_pmat, &effective_layout, stride), &mut scratch);
        assert_eq!(
            have, want,
            "selected product mismatch for dsize={dsize} dnum={dnum} s={s} input_size={input_size}"
        );

        // Whatever the view reads, it is not the skipped rows: refilling them
        // with something else must not move the output.
        let mut refilled = mat.clone();
        poison(&mut refilled, 0);
        let refilled_pmat = prepare(&refilled, rows, &mut prep);
        assert_eq!(
            product(&key_of(&refilled_pmat, &effective_layout, stride), &mut scratch),
            have,
            "skipped rows changed the output for dsize={dsize} dnum={dnum} s={s} input_size={input_size}"
        );
    }
}

/// Independently prepares the same key on the two backends.
#[allow(clippy::type_complexity)]
fn prepared_pair<BR, BT, Rg: Ring>(
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
    key_infos: &GGLWELayout,
    source: &mut Source,
) -> (GGLWEPrepared<BR::OwnedBuf, BR, Rg>, GGLWEPrepared<BT::OwnedBuf, BT, Rg>)
where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    Module<BR>: GGLWEPreparedFactory<BR, Rg>,
    Module<BT>: GGLWEPreparedFactory<BT, Rg>,
{
    let key_ref_coeffs = ref_gglwe(module_ref, key_infos, source);
    let mut key_test_coeffs = module_test.gglwe_alloc_from_infos(key_infos);
    key_ref_coeffs.transfer_into(&mut key_test_coeffs);
    let mut key_ref = module_ref.gglwe_prepared_alloc_from_infos(key_infos);
    module_ref.gglwe_prepare(
        &mut key_ref,
        &key_ref_coeffs,
        &mut poisoned_scratch::<BR>(module_ref.gglwe_prepare_tmp_bytes(key_infos)).borrow(),
    );
    let mut key_test = module_test.gglwe_prepared_alloc_from_infos(key_infos);
    module_test.gglwe_prepare(
        &mut key_test,
        &key_test_coeffs,
        &mut poisoned_scratch::<BT>(module_test.gglwe_prepare_tmp_bytes(key_infos)).borrow(),
    );
    (key_ref, key_test)
}

fn fixture_dft<BE, Rg: Ring>(module: &Module<BE>, v: &VecZnx<AlignedBuf, i64, Rg>) -> VecZnxDftOwned<BE, Rg>
where
    BE: ParityBackend<Rg>,
    Module<BE>: VecZnxDftAlloc<BE> + VecZnxDftApply<BE, Rg>,
{
    let host = upload_vec_znx::<BE, Rg>(v);
    let mut out = module.vec_znx_dft_alloc(v.n(), v.cols(), v.size());
    for col in 0..v.cols() {
        module.vec_znx_dft_apply(
            1,
            1,
            0,
            &mut out.to_backend_mut(),
            col,
            &<VecZnx<BE::OwnedBuf, i64, Rg> as VecZnxToBackendRef<BE, Rg>>::to_backend_ref(&host),
            col,
        );
    }
    out
}

fn observe_dft<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    mut res_dft: VecZnxDftOwned<BE, Rg>,
) -> VecZnx<AlignedBuf, i64, Rg>
where
    BE: ParityBackend<Rg>,
    Module<BE>: VecZnxAlloc<BE> + VecZnxIdftNormalize<BE, Rg> + VecZnxIdftNormalizeTmpBytes,
{
    let (n, res_cols, res_size) = (res_dft.n(), res_dft.cols(), res_dft.size());
    let mut output = module.vec_znx_alloc(n, res_cols, res_size);
    for col in 0..res_cols {
        module.vec_znx_idft_normalize(
            1,
            &mut <VecZnx<BE::OwnedBuf, i64, Rg> as VecZnxToBackendMut<BE, Rg>>::to_backend_mut(&mut output),
            base2k,
            res_size * base2k,
            0,
            col,
            &mut res_dft.to_backend_mut(),
            col,
            base2k,
            None,
            &mut [],
            &mut poisoned_scratch::<BE>(module.vec_znx_idft_normalize_tmp_bytes(res_size, res_size)).borrow(),
        );
    }
    download_vec_znx::<BE, Rg>(&output)
}

/// A rejected sum must leave its accumulator and its whole scratch arena untouched.
fn assert_sum_refusal<BE: Backend, Rg: Ring>(
    res: &mut VecZnxDftOwned<BE, Rg>,
    bytes: usize,
    message: &str,
    call: impl FnOnce(&mut VecZnxDftBackendMut<'_, BE, Rg>, &mut ScratchArena<'_, BE>),
) {
    let before = BE::to_host_bytes(&res.data);
    assert_refuses_before_scratch::<BE>(bytes, message, |scratch| call(&mut res.to_backend_mut(), scratch));
    assert!(BE::to_host_bytes(&res.data) == before, "a refused sum wrote the accumulator");
}

/// One `gglwe_product_fused` without automorphism on `module`, its vector operands transformed from `a`, `res` and the
/// addends, `res` poisoned instead without `accumulate`; the result inverted and normalized column by column.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn product_fused_driver<BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    key: &GGLWEPreparedBackendRef<'_, BE, Rg>,
    a: &VecZnx<AlignedBuf, i64, Rg>,
    res: &VecZnx<AlignedBuf, i64, Rg>,
    addends: &[Option<(&VecZnx<AlignedBuf, i64, Rg>, usize)>],
    product_size: usize,
    term_count: usize,
    accumulate: bool,
) -> VecZnx<AlignedBuf, i64, Rg>
where
    BE: ParityBackend<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: DigitParityModule<BE, Rg>,
{
    let dft = |v: &VecZnx<AlignedBuf, i64, Rg>| fixture_dft(module, v);
    let res_size = res.size();
    let a_dft = dft(a);
    let mut res_dft = dft(res);
    if !accumulate {
        let bytes = BE::len_bytes(&res_dft.data);
        BE::copy_from_host(&mut res_dft.data, &vec![0x55; bytes]);
    }
    let addend_dfts: Vec<_> = addends.iter().map(|x| x.map(|(v, col)| (dft(v), col))).collect();
    let snapshot = || {
        let mut bytes = vec![BE::to_host_bytes(&a_dft.data)];
        bytes.extend(addend_dfts.iter().flatten().map(|(x, _)| BE::to_host_bytes(&x.data)));
        bytes
    };
    let before = snapshot();
    let addend_refs: Vec<_> = addend_dfts
        .iter()
        .map(|x| x.as_ref().map(|(v, col)| (v.to_backend_ref(), *col)))
        .collect();
    let addends: Vec<_> = addend_refs.iter().map(|x| x.as_ref().map(|(v, col)| (v, *col))).collect();
    let tmp = BE::gglwe_product_fused_tmp_bytes(module, res_size, product_size, a.size(), key);
    BE::gglwe_product_fused(
        module,
        &mut res_dft.to_backend_mut(),
        product_size,
        &a_dft.to_backend_ref(),
        key,
        term_count,
        &addends,
        None,
        accumulate,
        &mut poisoned_scratch::<BE>(tmp).borrow(),
    );
    assert!(snapshot() == before, "gglwe_product_fused modified a read-only vector");
    observe_dft(module, base2k, res_dft)
}

/// `gglwe_product_fused` without automorphism at every key layout, and at four rows of four limbs per digit, compared
/// after the inverse transform: a product over all limbs of the destination and over fewer, overwriting and
/// accumulating, without addends and with addends longer and shorter than the product, for one and three accumulated
/// terms.
pub fn test_gglwe_product_fused_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    BT: ParityBackend<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BR>: DigitParityModule<BR, Rg> + GGLWEPreparedFactory<BR, Rg>,
    Module<BT>: DigitParityModule<BT, Rg> + GGLWEPreparedFactory<BT, Rg>,
    ScratchOwned<BR>: ScratchOwnedAlloc<BR> + ScratchOwnedBorrow<BR>,
    ScratchOwned<BT>: ScratchOwnedAlloc<BT> + ScratchOwnedBorrow<BT>,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());
    let (n, base2k) = (params.n, params.base2k);
    let k_in = 4 * base2k + 1;
    let mut source = module_ref.source([11u8; 32]);
    let mut layouts = Vec::new();
    for &rank_in in &shapes.ranks {
        for &rank_out in &shapes.ranks {
            for k_digit in shapes.k_digits(k_in, base2k, rank_in.max(rank_out)) {
                layouts.push(key_layout_offset(n as u32, base2k, k_in, k_digit, 0, rank_in, rank_out));
            }
        }
    }
    if shapes.ranks.contains(&1) && shapes.dsizes(16 * base2k, base2k).contains(&4) {
        layouts.push(key_layout_offset(n as u32, base2k, 16 * base2k, 4 * base2k, 0, 1, 1));
    }
    for key_infos in layouts {
        let (rank_in, rank_out) = (key_infos.rank_in().as_usize(), key_infos.rank_out().as_usize());
        let (key_ref, key_test) = prepared_pair(module_ref, module_test, &key_infos, &mut source);
        let snapshot = || {
            (
                BR::to_host_bytes(key_ref.data().data()),
                BT::to_host_bytes(key_test.data().data()),
            )
        };
        let before = snapshot();
        let (key_ref, key_test) = (key_ref.to_backend_ref(), key_test.to_backend_ref());

        let mut random = |cols: usize, size: usize| {
            let mut v = module_ref.vec_znx_alloc(n, cols, size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut v, &mut source);
            download_vec_znx::<BR, Rg>(&v)
        };
        let res_size = key_infos.size();
        let a = random(rank_in, key_infos.dnum().as_usize() * key_infos.dsize().as_usize());
        let res = random(rank_out + 1, res_size);
        let (long, short) = (random(2, res_size + 1), random(1, 2));
        let mut addend_sets = vec![vec![], vec![Some((&long, 1))], vec![None, Some((&short, 0))]];
        // Five output columns let the AVX backends exercise both sides of their four-addend limit.
        let extra;
        if rank_out >= 4 {
            extra = random(5, res_size);
            for count in [4, 5] {
                addend_sets.push((0..count).map(|col| Some((&extra, col))).collect());
            }
        }
        for product_size in [res_size, res_size - 1].into_iter().filter(|&size| size > 0) {
            for term_count in [1, 3] {
                for accumulate in [false, true] {
                    for addends in &addend_sets {
                        let want = product_fused_driver(
                            module_ref,
                            base2k,
                            &key_ref,
                            &a,
                            &res,
                            addends,
                            product_size,
                            term_count,
                            accumulate,
                        );
                        let have = product_fused_driver(
                            module_test,
                            base2k,
                            &key_test,
                            &a,
                            &res,
                            addends,
                            product_size,
                            term_count,
                            accumulate,
                        );
                        assert_eq!(
                            want,
                            have,
                            "gglwe_product_fused: rank_in={rank_in} rank_out={rank_out} dsize={} rows={} \
                             product_size={product_size} term_count={term_count} accumulate={accumulate} addends={}",
                            key_infos.dsize().as_usize(),
                            key_infos.dnum().as_usize(),
                            addends.len()
                        );
                    }
                }
            }
        }
        assert!(snapshot() == before, "gglwe_product_fused modified a prepared key");
    }
}

/// A product one limb shorter than the destination, through the sum step or the defining sequence of fused products.
fn product_sum_driver<BE, Rg: Ring>(
    module: &Module<BE>,
    a: &[VecZnx<AlignedBuf, i64, Rg>],
    keys: &[GGLWEPrepared<BE::OwnedBuf, BE, Rg>],
    initial: &VecZnx<AlignedBuf, i64, Rg>,
    accumulate: bool,
    composed: bool,
) -> VecZnx<AlignedBuf, i64, Rg>
where
    BE: ParityBackend<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BE>: DigitParityModule<BE, Rg> + GGLWEPreparedFactory<BE, Rg>,
{
    let mut res = fixture_dft(module, initial);
    let (size, product_size, a_size) = (res.size(), res.size() - 1, a[0].size());
    let (narrow, other);
    let inputs: Vec<_> = a.iter().map(|x| fixture_dft(module, x)).collect();
    let snapshot = || {
        inputs
            .iter()
            .map(|x| BE::to_host_bytes(&x.data))
            .chain(keys.iter().map(|key| BE::to_host_bytes(key.data().data())))
            .collect::<Vec<_>>()
    };
    let before = snapshot();
    let inputs: Vec<_> = inputs.iter().map(|x| x.to_backend_ref()).collect();
    let keys: Vec<_> = keys.iter().map(|k| k.to_backend_ref()).collect();
    let (base2k, count) = (keys[0].base2k().as_usize(), a.len());
    if composed {
        for (i, (x, key)) in inputs.iter().zip(&keys).enumerate() {
            let bytes = BE::gglwe_product_fused_tmp_bytes(module, size, product_size, a_size, key);
            BE::gglwe_product_fused(
                module,
                &mut res.to_backend_mut(),
                product_size,
                x,
                key,
                count,
                &[],
                None,
                accumulate || i != 0,
                &mut poisoned_scratch::<BE>(bytes).borrow(),
            );
        }
    } else {
        let bytes = BE::gglwe_products_sum_tmp_bytes(module, size, product_size, a_size, &keys[0]);
        let inputs: Vec<_> = inputs.iter().collect();
        let keys: Vec<_> = keys.iter().collect();
        let mut reject =
            |message: &str, bytes, a: &[&VecZnxDftBackendRef<'_, BE, Rg>], k: &[&GGLWEPreparedBackendRef<'_, BE, Rg>]| {
                assert_sum_refusal(&mut res, bytes, message, |dst, scratch| {
                    BE::gglwe_products_sum(module, dst, product_size, a, k, count, accumulate, scratch)
                });
            };
        if let Some(short) = bytes.checked_sub(1) {
            reject("gglwe_products_sum: scratch below its query", short, &inputs, &keys);
        }
        if !accumulate {
            reject("gglwe_products_sum: no terms", bytes, &[], &[]);
            reject(
                "gglwe_products_sum: inputs and keys differ in length",
                bytes,
                &inputs,
                &keys[1..],
            );
            narrow = module.vec_znx_dft_alloc(initial.n(), inputs[0].cols(), a_size - 1);
            reject(
                "gglwe_products_sum: different input sizes",
                bytes,
                &[inputs[0], &narrow.to_backend_ref()],
                &keys[..2],
            );
            let mut layout = keys[0].gglwe_layout();
            layout.k_aux.0 += 1;
            other = module.gglwe_prepared_alloc_from_infos(&layout);
            reject(
                "gglwe_products_sum: different key layouts",
                bytes,
                &inputs[..2],
                &[keys[0], &other.to_backend_ref()],
            );
        }
        BE::gglwe_products_sum(
            module,
            &mut res.to_backend_mut(),
            product_size,
            &inputs,
            &keys,
            count,
            accumulate,
            &mut poisoned_scratch::<BE>(bytes).borrow(),
        );
    }
    assert!(snapshot() == before, "a product step modified an input or a key");
    observe_dft(module, base2k, res)
}

/// Checks the sum step on a nonzero accumulator, including its trailing limb in both modes. The 33-term case
/// uses 18 products per term and 72 output positions to cross the reduction, output tile and term boundaries.
pub fn test_gglwe_products_sum_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    BT: ParityBackend<Rg> + GGLWEProductDigitsStridedImpl<Rg>,
    Module<BR>: DigitParityModule<BR, Rg> + GGLWEPreparedFactory<BR, Rg>,
    Module<BT>: DigitParityModule<BT, Rg> + GGLWEPreparedFactory<BT, Rg>,
{
    let n = params.n.min(64.max(BR::MIN_DEGREE).max(BT::MIN_DEGREE));
    let base2k = params.base2k.min(30);
    let mut source = module_ref.source([13; 32]);
    for (dsize, limbs, count) in [(1, 2, 3), (2, 2, 65), (2, 18, 33)] {
        if !shapes.ranks.contains(&1) || !shapes.dsizes(limbs * base2k, base2k).contains(&dsize) {
            continue;
        }
        let mut layout = key_layout(n as u32, base2k, limbs * base2k, dsize, 1, 1);
        layout.k_aux = TorusPrecision((limbs * base2k) as u32);
        let (keys_ref, keys_test): (Vec<_>, Vec<_>) = (0..count)
            .map(|_| prepared_pair(module_ref, module_test, &layout, &mut source))
            .unzip();
        let mut random = |cols: usize, size: usize| {
            let mut v = module_ref.vec_znx_alloc(n, cols, size);
            module_ref.vec_znx_fill_uniform_source_all(base2k, size * base2k, &mut v, &mut source);
            download_vec_znx::<BR, Rg>(&v)
        };
        let inputs: Vec<_> = (0..count).map(|_| random(1, limbs)).collect();
        let initial = random(2, layout.size() + 1);
        for accumulate in [false, true] {
            let want = product_sum_driver(module_ref, &inputs, &keys_ref, &initial, accumulate, true);
            let have = product_sum_driver(module_test, &inputs, &keys_test, &initial, accumulate, false);
            assert_eq!(
                want, have,
                "gglwe_products_sum: dsize={dsize} limbs={limbs} count={count} accumulate={accumulate}"
            );
        }
    }
}

/// Compares the public sum to the sequence of switches on its own budget. A prior switch supplies the initial
/// accumulator when adding, and a poison pattern detects accidental reads when overwriting.
fn keyswitch_dft_sum_driver<BE, Rg: Ring>(
    module: &Module<BE>,
    res_infos: &GLWELayout,
    a: &[&BackendGLWE<BE, Rg>],
    keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>],
    accumulate: bool,
    composed: bool,
) -> BackendGLWE<BE, Rg>
where
    BE: ParityBackend<Rg>,
    Module<BE>: GLWEKeyswitch<BE, Rg> + VecZnxDftAlloc<BE> + VecZnxIdftNormalize<BE, Rg> + VecZnxIdftNormalizeTmpBytes,
{
    let (n, cols, size) = (res_infos.n.as_usize(), res_infos.rank.as_usize() + 1, res_infos.size());
    let mut acc = module.vec_znx_dft_alloc(n, cols, size);
    let overwrite = |acc: &mut VecZnxDftOwned<BE, Rg>| {
        let bytes = module.glwe_keyswitch_dft_tmp_bytes(size, a[0], keys[0]);
        module.glwe_keyswitch_dft(
            &mut acc.to_backend_mut(),
            a[0],
            keys[0],
            &mut poisoned_scratch::<BE>(bytes).borrow(),
        );
    };
    if accumulate || composed {
        overwrite(&mut acc);
    } else {
        let bytes = BE::len_bytes(&acc.data);
        BE::copy_from_host(&mut acc.data, &vec![0x55; bytes]);
    }
    if composed {
        for (&x, &key) in a.iter().zip(keys).skip(usize::from(!accumulate)) {
            let bytes = module.glwe_keyswitch_dft_add_tmp_bytes(size, x, key);
            module.glwe_keyswitch_dft_add(&mut acc.to_backend_mut(), x, key, &mut poisoned_scratch::<BE>(bytes).borrow());
        }
    } else {
        let bytes = a
            .iter()
            .map(|&x| module.glwe_keyswitch_dft_sum_tmp_bytes(size, x, keys[0]))
            .max()
            .unwrap();
        let mut scratch = poisoned_scratch::<BE>(bytes);
        if accumulate {
            module.glwe_keyswitch_dft_sum_add(&mut acc.to_backend_mut(), a, keys, &mut scratch.borrow());
        } else {
            module.glwe_keyswitch_dft_sum(&mut acc.to_backend_mut(), a, keys, &mut scratch.borrow());
        }
    }
    let mut res: BackendGLWE<BE, Rg> = module.glwe_alloc_from_infos(res_infos);
    let (base2k, res_k) = (res_infos.base2k.as_usize(), res_infos.k.as_usize());
    let tmp_bytes = module.vec_znx_idft_normalize_tmp_bytes(size, size);
    for col in 0..cols {
        module.vec_znx_idft_normalize(
            1,
            &mut <VecZnx<BE::OwnedBuf, i64, Rg> as VecZnxToBackendMut<BE, Rg>>::to_backend_mut(&mut res.data),
            base2k,
            res_k,
            0,
            col,
            &mut acc.to_backend_mut(),
            col,
            base2k,
            None,
            &mut [],
            &mut poisoned_scratch::<BE>(tmp_bytes).arena(),
        );
    }
    res
}

/// A strided view and a dense key cover the same input but need different operand and product scratch.
fn keyswitch_dft_sum_refusals<BE, Rg: Ring>(module: &Module<BE>, n: usize, base2k: usize)
where
    BE: ParityBackend<Rg>,
    Module<BE>: GLWEKeyswitch<BE, Rg> + GGLWEPreparedFactory<BE, Rg> + VecZnxDftAlloc<BE>,
{
    let layout = GLWELayout {
        n: Degree(n as u32),
        base2k: Base2K(base2k as u32),
        k: TorusPrecision((4 * base2k) as u32),
        rank: Rank(1),
    };
    let mut stored = key_layout(n as u32, base2k, layout.k.as_usize(), 1, 1, 1);
    stored.k_aux = TorusPrecision((3 * base2k) as u32);
    let mut dense = stored;
    dense.k_digit.0 += 1;
    dense.k_aux.0 -= 4;
    let key_a = module.gglwe_prepared_alloc_from_infos(&stored);
    let key_b = module.gglwe_prepared_alloc_from_infos(&dense);
    let ka = key_a.with_k_digit(TorusPrecision((2 * base2k) as u32)).unwrap();
    let kb = key_b.to_backend_ref();
    let mut source = module.source([14; 32]);
    let x = ref_glwe(module, &layout, &mut source);
    let y = ref_glwe(module, &layout, &mut source);
    let narrow = module.glwe_alloc_from_infos(&GLWELayout {
        k: TorusPrecision(layout.k.0 - 1),
        ..layout
    });
    let past = module.glwe_alloc_from_infos(&GLWELayout {
        k: TorusPrecision(layout.k.0 + 1),
        ..layout
    });
    let mut res = module.vec_znx_dft_alloc(n, 2, stored.size());
    let len = BE::len_bytes(&res.data);
    BE::copy_from_host(&mut res.data, &vec![0x55; len]);
    let query = |key: &GGLWEPreparedBackendRef<'_, BE, Rg>| module.glwe_keyswitch_dft_sum_tmp_bytes(stored.size(), &layout, key);
    let bytes = query(&ka).max(query(&kb));
    let mut reject = |message: &str, a: &[&BackendGLWE<BE, Rg>], keys: &[&GGLWEPreparedBackendRef<'_, BE, Rg>]| {
        assert_sum_refusal(&mut res, bytes, message, |dst, scratch| {
            module.glwe_keyswitch_dft_sum(dst, a, keys, scratch)
        });
    };
    reject("glwe_keyswitch_dft_sum: no inputs", &[], &[]);
    reject("glwe_keyswitch_dft_sum: inputs and keys differ in length", &[&x, &y], &[&ka]);
    reject("glwe_keyswitch_dft_sum: different key layouts", &[&x, &y], &[&ka, &kb]);
    reject("glwe_keyswitch_dft_sum: different key layouts", &[&x, &y], &[&kb, &ka]);
    reject("glwe_keyswitch_dft_sum: different input layouts", &[&x, &narrow], &[&ka, &ka]);
    reject("glwe_keyswitch_dft_sum: different input layouts", &[&narrow, &x], &[&ka, &ka]);
    reject("the input is wider than the key's max_input_k", &[&x, &past], &[&ka, &ka]);
    for key in [&ka, &kb] {
        let bytes = query(key);
        if let Some(short) = bytes.checked_sub(1) {
            assert_sum_refusal(
                &mut res,
                short,
                "glwe_keyswitch_dft_sum: scratch below its query",
                |dst, scratch| module.glwe_keyswitch_dft_sum(dst, &[&x, &y], &[key, key], scratch),
            );
        }
        module.glwe_keyswitch_dft_sum(
            &mut res.to_backend_mut(),
            &[&x, &y],
            &[key, key],
            &mut poisoned_scratch::<BE>(bytes).borrow(),
        );
    }
}

/// Compares one and three switches at every key layout and a sum crossing the batch boundary against the
/// composition. Includes a lazy operand, an operand allocated wider than its precision, and refusal checks.
pub fn test_glwe_keyswitch_dft_sum_parity<BR, BT, Rg: Ring>(
    params: &TestParams,
    shapes: &ParityShapes,
    module_ref: &Module<BR>,
    module_test: &Module<BT>,
) where
    BR: ParityBackend<Rg>,
    BT: ParityBackend<Rg>,
    BR::OwnedBuf: HostDataMut,
    Module<BR>: GLWEKeyswitch<BR, Rg>
        + GGLWEPreparedFactory<BR, Rg>
        + VecZnxDftAlloc<BR>
        + VecZnxIdftNormalize<BR, Rg>
        + VecZnxIdftNormalizeTmpBytes,
    Module<BT>: GLWEKeyswitch<BT, Rg>
        + GGLWEPreparedFactory<BT, Rg>
        + VecZnxDftAlloc<BT>
        + VecZnxIdftNormalize<BT, Rg>
        + VecZnxIdftNormalizeTmpBytes,
{
    assert!(params.n <= module_ref.n() && params.n <= module_test.n());
    let n = params.n as u32;
    let base2k = params.base2k;
    let precisions = [4 * base2k + 1, 0, base2k - 1, base2k, base2k + 1];
    let mut source = module_ref.source([12u8; 32]);
    let mut long_sum = true;
    if shapes.ranks.contains(&1) {
        keyswitch_dft_sum_refusals::<BT, Rg>(module_test, params.n, base2k);
    }
    for k_offset in [0, base2k + 3] {
        for &rank_in in &shapes.ranks {
            for &rank_out in &shapes.ranks {
                // A zero-precision operand still switches against a nonempty key.
                let widths = precisions.into_iter().flat_map(|k| {
                    shapes
                        .k_digits(k.max(1), base2k, rank_in.max(rank_out))
                        .into_iter()
                        .map(move |digit| (k, digit))
                });
                for (k_in, k_digit) in widths {
                    let a_infos = GLWELayout {
                        n: Degree(n),
                        base2k: Base2K(base2k as u32),
                        k: TorusPrecision(k_in as u32),
                        rank: Rank(rank_in as u32),
                    };
                    let res_k = if k_offset == 0 {
                        k_in + k_digit
                    } else {
                        k_offset + k_in.div_ceil(k_digit) * k_digit
                    };
                    let res_infos = GLWELayout {
                        n: Degree(n),
                        base2k: Base2K(base2k as u32),
                        k: TorusPrecision(res_k as u32),
                        rank: Rank(rank_out as u32),
                    };
                    let key_infos = key_layout_offset(n, base2k, k_in.max(1), k_digit, k_offset, rank_in, rank_out);
                    let long = long_sum && key_infos.dsize().as_usize() >= 2;
                    long_sum &= !long;
                    let counts: &[usize] = if long { &[1, 3, 33] } else { &[1, 3] };
                    let mut inputs_ref = Vec::new();
                    let mut inputs_test = Vec::new();
                    let mut keys_ref = Vec::new();
                    let mut keys_test = Vec::new();
                    for t in 0..*counts.last().unwrap() {
                        let a_ref = if k_in == 0 {
                            // The unique zero-precision input has no limbs to sample.
                            module_ref.glwe_alloc_from_infos(&a_infos)
                        } else {
                            ref_glwe(module_ref, &a_infos, &mut source)
                        };
                        let mut a_test = module_test.glwe_alloc_from_infos(&a_infos);
                        match t {
                            1 => unnormalized_twin::<BR, BT, Rg>(&a_ref, &mut a_test),
                            2 => {
                                a_test = module_test.glwe_alloc_from_infos(&GLWELayout {
                                    k: TorusPrecision((k_in + 2 * base2k) as u32),
                                    ..a_infos
                                });
                                module_test.glwe_fill_from_source(&mut a_test, &mut source);
                                wide_twin::<BR, BT, Rg>(&a_ref, &mut a_test);
                            }
                            _ => a_ref.transfer_into(&mut a_test),
                        }
                        let (key_ref, key_test) = prepared_pair(module_ref, module_test, &key_infos, &mut source);
                        inputs_ref.push(a_ref);
                        inputs_test.push(a_test);
                        keys_ref.push(key_ref);
                        keys_test.push(key_test);
                    }
                    let snapshot = || {
                        inputs_test
                            .iter()
                            .map(|x| BT::to_host_bytes(x.data.data()))
                            .chain(keys_test.iter().map(|key| BT::to_host_bytes(key.data().data())))
                            .collect::<Vec<_>>()
                    };
                    let before = snapshot();
                    let keys_ref: Vec<_> = keys_ref.iter().map(|key| key.to_backend_ref()).collect();
                    let keys_test: Vec<_> = keys_test.iter().map(|key| key.to_backend_ref()).collect();
                    let keys_ref: Vec<_> = keys_ref.iter().collect();
                    let keys_test: Vec<_> = keys_test.iter().collect();
                    let inputs_ref: Vec<_> = inputs_ref.iter().collect();
                    let inputs_test: Vec<_> = inputs_test.iter().collect();
                    for &count in counts {
                        for accumulate in [false, true] {
                            let shape = format!(
                                "k={k_in} rank_in={rank_in} rank_out={rank_out} k_digit={k_digit} k_offset={k_offset} count={count} accumulate={accumulate}"
                            );
                            let want = keyswitch_dft_sum_driver(
                                module_ref,
                                &res_infos,
                                &inputs_ref[..count],
                                &keys_ref[..count],
                                accumulate,
                                true,
                            );
                            let have_ref = keyswitch_dft_sum_driver(
                                module_ref,
                                &res_infos,
                                &inputs_ref[..count],
                                &keys_ref[..count],
                                accumulate,
                                false,
                            );
                            assert_glwe_eq!(want, have_ref, "glwe_keyswitch_dft_sum on the reference backend: {shape}");
                            let mut have = module_ref.glwe_alloc_from_infos(&res_infos);
                            keyswitch_dft_sum_driver(
                                module_test,
                                &res_infos,
                                &inputs_test[..count],
                                &keys_test[..count],
                                accumulate,
                                false,
                            )
                            .transfer_into(&mut have);
                            assert_glwe_eq!(want, have, "glwe_keyswitch_dft_sum: {shape}");
                        }
                    }
                    assert!(snapshot() == before, "glwe_keyswitch_dft_sum modified an input or a key");
                }
            }
        }
    }
}
