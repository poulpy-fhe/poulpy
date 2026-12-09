use dashu_int::{IBig, ops::RemEuclid};
use poulpy_hal::{
    api::{
        CnvOps, CnvPVecAlloc, ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxFillUniformSource, VecZnxNormalize,
        VecZnxNormalizeAssign, VecZnxSwitchRing,
    },
    layouts::{
        Backend, HostDataMut, HostDataRef, Module, PrepareHint, Ring, ScratchOwned, Standard, VecZnx, ZnxView, ZnxViewMut,
    },
    source::Source,
    test_suite::convolution::bivariate_convolution_naive,
    test_suite::{TestParams, vec_znx_backend_mut, vec_znx_backend_ref},
};
use std::f64::consts::{LN_2, SQRT_2};

use crate::api::{GLWESecretSampling, TransferInto};
use crate::test_suite::noise::{TestBackend, assert_refuses_uncovered_input, glwe_decrypt_checked, scratch_host_arena};
use crate::test_suite::poisoned_scratch;
use crate::test_suite::refusal::{assert_refusal, cnv_pvec_left_state, glwe_state, glwe_tensor_state};
use crate::{
    GLWEAdd, GLWECopy, GLWEDecrypt, GLWEEncryptSk, GLWEFill, GLWEMulPlain, GLWEMulRelinearizeSum, GLWENormalize,
    GLWEPreparedTensoring, GLWESub, GLWETensorDecrypt, GLWETensorKeyEncryptSk, GLWETensoring, Noise,
    api::{
        GLWESecretPreparedFactory, GLWESecretTensorFromGLWESecret, GLWESecretTensorPreparedFactory, GLWETensorKeyPreparedFactory,
    },
    glwe_left_operand_prepare, glwe_left_operand_prepare_tmp_bytes, glwe_right_operand_prepare,
    glwe_right_operand_prepare_tmp_bytes,
    layouts::{
        Base2K, Degree, Dnum, Dsize, GGLWEInfos, GLWE, GLWEAlloc, GLWEBackendRef, GLWEInfos, GLWELayout, GLWEPlaintext,
        GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecret, GLWESecretAlloc, GLWESecretTensor, GLWESecretTensorAlloc,
        GLWESecretTensorPrepared, GLWETensor, GLWETensorAlloc, GLWETensorKey, GLWETensorKeyAlloc, GLWETensorKeyLayout,
        GLWETensorKeyPrepared, GLWEToBackendRef, IntPolyInfos, LWEInfos, Rank, TorusPrecision, k_digit_of,
        prepared::GLWESecretPrepared,
    },
    log2_std_noise_glwe_tensor, log2_std_noise_glwe_tensor_relinearized,
};

use crate::gadget::{
    cnv_offset_to_limb_offset, cnv_product_terms, normalize_input_limb_bound_guarded, normalize_input_limb_bound_with_offset,
    prod_dft_size,
};
use crate::reference::{
    noise::{TENSOR_NOISE_MARGIN, var_noise_glwe_mul_relinearize},
    operations::ONE_PASS_VARIANCE_SLACK,
};

pub(crate) fn assert_canonical<Rg: Ring>(a: &VecZnx<impl HostDataRef, i64, Rg>, base2k: usize, k: usize) {
    let active_size = k.div_ceil(base2k);
    let half = 1i128 << (base2k - 1);
    for col in 0..a.cols() {
        for limb in 0..active_size {
            assert!(a.at(col, limb).iter().all(|&digit| (-half..half).contains(&(digit as i128))));
        }
        for limb in active_size..a.size() {
            assert!(a.at(col, limb).iter().all(|&digit| digit == 0));
        }
        let padding = (base2k - k % base2k) % base2k;
        if active_size != 0 && padding != 0 {
            let mask = (1u64 << padding) - 1;
            assert!(a.at(col, active_size - 1).iter().all(|&digit| digit as u64 & mask == 0));
        }
    }
}

/// On standard-ring operands: the tensoring noise models it is bounded by take the standard ring's product weight.
pub fn test_glwe_tensoring<BE: crate::test_suite::noise::TestBackend>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWETensoring<BE, Standard>
        + GLWEMulRelinearizeSum<BE, Standard>
        + GLWEPreparedTensoring<BE, Standard>
        + CnvPVecAlloc<BE>
        + CnvOps<BE, Standard>
        + GLWENormalize<BE, Standard>
        + GLWEAdd<BE, Standard>
        + GLWEEncryptSk<BE, Standard>
        + GLWEDecrypt<BE, Standard>
        + GLWETensorDecrypt<BE, Standard>
        + GLWESecretPreparedFactory<BE, Standard>
        + GLWESub<BE, Standard>
        + VecZnxNormalizeAssign<BE, Standard>
        + GLWESecretTensorFromGLWESecret<BE, Standard>
        + VecZnxNormalize<BE, Standard>
        + GLWETensorKeyEncryptSk<BE, Standard>
        + GLWETensorKeyPreparedFactory<BE, Standard>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let in_base2k: usize = base2k - 1;
    let out_base2k: usize = base2k - 2;
    let tsk_base2k: usize = base2k;
    let k: usize = 8 * base2k + 1;

    for rank in 1_usize..=3 {
        let n: usize = module.n();

        let glwe_in_infos = GLWELayout {
            n: n.into(),
            base2k: in_base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };

        let glwe_out_infos: GLWELayout = GLWELayout {
            n: n.into(),
            base2k: out_base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };

        let tsk_infos = GLWETensorKeyLayout {
            n: n.into(),
            base2k: tsk_base2k.into(),
            dnum: k.div_ceil(tsk_base2k).into(),
            k_aux: (tsk_base2k + module.log_n()).into(),
            rank: rank.into(),
            k_digit: crate::layouts::k_digit_of(tsk_base2k, Dsize(1)),
        };

        let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_alloc_from_infos(&glwe_in_infos);
        let mut b: GLWE<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_alloc_from_infos(&glwe_in_infos);
        let mut res_tensor: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Standard> =
            module.glwe_tensor_alloc_from_infos(&glwe_out_infos);
        let mut res_relin: GLWE<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_alloc_from_infos(&glwe_out_infos);
        let mut pt_in: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Standard> =
            module.glwe_plaintext_alloc_from_infos(&glwe_in_infos);
        let mut pt_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Standard> =
            module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Standard> =
            module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        let mut pt_tmp: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Standard> =
            module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            (module)
                .glwe_encrypt_sk_tmp_bytes(&glwe_in_infos)
                .max((module).glwe_decrypt_tmp_bytes(&glwe_out_infos))
                .max(module.glwe_tensor_decrypt_tmp_bytes(&glwe_out_infos))
                .max(module.glwe_secret_tensor_from_glwe_secret_tmp_bytes(rank.into()))
                .max(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_infos))
                .max(module.glwe_tensor_key_prepare_tmp_bytes(&tsk_infos)),
        );
        let apply_bytes = module.glwe_tensor_apply_tmp_bytes(&res_tensor, &a, &b);
        let apply_prepared_bytes = module.glwe_tensor_apply_prepared_tmp_bytes(
            &res_tensor,
            k.div_ceil(in_base2k),
            k.div_ceil(in_base2k),
            in_base2k.into(),
        );
        let relinearize_bytes = module.glwe_tensor_relinearize_tmp_bytes(&res_relin, &res_tensor, &tsk_infos);

        // Distinct seeds: with a shared one the secret, the mask and the error
        // are all drawn from the same byte stream, correlating `s` with `a` and
        // `e` and making the measured tensoring noise unrepresentative.
        let mut source_xs: Source = Source::new([0u8; 32]);
        let mut source_xe: Source = Source::new([1u8; 32]);
        let mut source_xa: Source = Source::new([2u8; 32]);

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_secret_alloc(rank.into());
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

        let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Standard> = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut sk_dft, &sk);

        let mut sk_tensor: GLWESecretTensor<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_secret_tensor_alloc(rank.into());
        module.glwe_secret_tensor_from_glwe_secret(
            &mut sk_tensor,
            &sk,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );

        let mut sk_tensor_prep: GLWESecretTensorPrepared<BE::OwnedBuf, BE, Standard> =
            module.glwe_secret_tensor_prepared_alloc(rank.into());
        module.glwe_secret_tensor_prepare(&mut sk_tensor_prep, &sk_tensor);

        let mut tsk: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_tensor_key_alloc_from_infos(&tsk_infos);
        module.glwe_tensor_key_encrypt_sk(
            &mut tsk,
            &sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );

        let mut tsk_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Standard> =
            module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_infos);
        module.glwe_tensor_key_prepare(&mut tsk_prep, &tsk, &mut scratch.borrow());

        let scale: usize = 2 * in_base2k;

        let mut data = vec![0i64; n];
        for i in data.iter_mut() {
            *i = (source_xa.next_i64() & 7) - 4;
        }

        pt_in.encode_vec_i64(&data, TorusPrecision(scale as u32));

        // Tensoring rescales by `2^cnv_offset` (it drops that many low bits of
        // the product), so `res_offset` shifts the noise one bit at a time.
        // `var_xs = 0.5` is `E[s^2]` of the ternary-prob-0.5 secret above.
        let noise_k = glwe_in_infos.k().as_usize();
        let noise_want = |res_offset: usize| -> f64 {
            log2_std_noise_glwe_tensor(
                n as f64,
                rank as f64,
                0.5,
                crate::DEFAULT_SIGMA_XE,
                noise_k,
                crate::DEFAULT_SIGMA_XE,
                noise_k,
                scale + res_offset,
                k,
                out_base2k,
            )
        };
        let noise_want_relinearized = |res_offset: usize| -> f64 {
            log2_std_noise_glwe_tensor_relinearized(
                n as f64,
                rank as f64,
                0.5,
                crate::DEFAULT_SIGMA_XE,
                noise_k,
                crate::DEFAULT_SIGMA_XE,
                noise_k,
                scale + res_offset,
                k,
                out_base2k,
                k,
                out_base2k,
            )
        };

        let mut pt_want_base2k_in: VecZnx<BE::OwnedBuf, BE::ZnxWord, Standard> =
            module.vec_znx_alloc(module.n(), 1, pt_in.size());
        bivariate_convolution_naive::<_, BE, Standard>(
            module,
            in_base2k,
            2,
            &mut pt_want_base2k_in,
            0,
            pt_in.data(),
            0,
            pt_in.data(),
            0,
            &mut scratch.borrow(),
        );

        module.glwe_encrypt_sk(
            &mut a,
            &pt_in,
            &sk_dft,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        module.glwe_encrypt_sk(
            &mut b,
            &pt_in,
            &sk_dft,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );

        // The same product of operands prepared once, under either hint.
        let size: usize = k.div_ceil(in_base2k);
        let mut a_prep = module.cnv_pvec_left_alloc(n, rank + 1, size, PrepareHint::OneShot);
        glwe_left_operand_prepare(
            module,
            &mut a_prep,
            &a,
            k,
            &mut poisoned_scratch::<BE>(glwe_left_operand_prepare_tmp_bytes(module, k.div_ceil(in_base2k), &a)).borrow(),
        );
        let mut b_prep = module.cnv_pvec_right_alloc(n, rank + 1, size, PrepareHint::Reuse);
        glwe_right_operand_prepare(
            module,
            &mut b_prep,
            &b,
            k,
            &mut poisoned_scratch::<BE>(glwe_right_operand_prepare_tmp_bytes(module, k.div_ceil(in_base2k), &b)).borrow(),
        );
        let mut res_prepared: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Standard> =
            module.glwe_tensor_alloc_from_infos(&glwe_out_infos);

        for res_offset in 0..scale {
            module.glwe_tensor_apply(
                scale + res_offset,
                &mut res_tensor,
                &a,
                &b,
                &mut poisoned_scratch::<BE>(apply_bytes).borrow(),
            );
            assert_canonical(res_tensor.data(), out_base2k, k);
            module.glwe_tensor_apply_prepared(
                scale + res_offset,
                &mut res_prepared,
                &a_prep,
                size,
                &b_prep,
                size,
                in_base2k.into(),
                &mut poisoned_scratch::<BE>(apply_prepared_bytes).borrow(),
            );
            assert!(
                res_prepared.data() == res_tensor.data(),
                "prepared tensor product, rank {rank}, offset {res_offset}: not the product"
            );

            module.glwe_tensor_decrypt(&res_tensor, &mut pt_have, &sk_dft, &sk_tensor_prep, &mut scratch.borrow());
            module.vec_znx_normalize(
                &mut vec_znx_backend_mut::<BE, Standard>(&mut pt_want.data),
                out_base2k,
                k,
                res_offset as i64,
                0,
                &vec_znx_backend_ref::<BE, Standard>(&pt_want_base2k_in),
                in_base2k,
                0,
                &mut scratch.borrow(),
            );

            module.glwe_sub(&mut pt_tmp, &pt_have, &pt_want);
            module.vec_znx_normalize_assign(
                pt_tmp.base2k().as_usize(),
                pt_tmp.data.size() * pt_tmp.base2k().as_usize(),
                0,
                &mut vec_znx_backend_mut::<BE, Standard>(&mut pt_tmp.data),
                0,
                &mut scratch.borrow(),
            );

            let noise_have: f64 = pt_tmp.stats().std().log2();

            assert!(
                noise_have - noise_want(res_offset) <= TENSOR_NOISE_MARGIN,
                "{} > {}",
                noise_have,
                noise_want(res_offset)
            );

            module.glwe_tensor_relinearize(
                &mut res_relin,
                &res_tensor,
                &tsk_prep,
                &mut poisoned_scratch::<BE>(relinearize_bytes).borrow(),
            );
            glwe_decrypt_checked(module, &res_relin, &mut pt_have, &sk_dft, &mut scratch.borrow());

            module.glwe_sub(&mut pt_tmp, &pt_have, &pt_want);
            module.vec_znx_normalize_assign(
                pt_tmp.base2k().as_usize(),
                pt_tmp.data.size() * pt_tmp.base2k().as_usize(),
                0,
                &mut vec_znx_backend_mut::<BE, Standard>(&mut pt_tmp.data),
                0,
                &mut scratch.borrow(),
            );

            let noise_have: f64 = pt_tmp.stats().std().log2();
            assert!(
                noise_have - noise_want_relinearized(res_offset) <= TENSOR_NOISE_MARGIN,
                "{} > {}",
                noise_have,
                noise_want_relinearized(res_offset)
            );
        }

        let wide: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Standard> = module.glwe_tensor_alloc_from_infos(&GLWELayout {
            k: TorusPrecision(tsk_infos.gglwe_layout().max_input_k().0 + 1),
            ..glwe_out_infos
        });
        assert_refuses_uncovered_input("glwe_tensor_relinearize took a tensor one bit past its key", || {
            module.glwe_tensor_relinearize(
                &mut res_relin,
                &wide,
                &tsk_prep,
                &mut poisoned_scratch::<BE>(relinearize_bytes).borrow(),
            )
        });
    }

    one_pass_product_noise(params, module);
    one_pass_product_key_coverage(params, module);
}

/// The one-pass product against the two-step path when the tensor key covers exactly the operands' limbs.
///
/// At an offset `k` of remainder `lo`, `d2` spans one limb more than the operands, beyond such a key's gadget. Squares
/// and products of small messages, at widths of every remainder class tested, into results narrower and wider than the
/// operands and against keys of dsize 1 and 2, are held to the noise model of each path. Where the model rejects the
/// one-pass path, and against a key without noise metadata, such products are the two-step product bit for bit.
fn one_pass_product_key_coverage<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWETensoring<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESub<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + GLWETensorKeyEncryptSk<BE, Rg>
        + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let key_k: usize = 8 * base2k;
    let n: usize = module.n();

    let key_infos = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: key_k.into(),
        rank: 1u32.into(),
    };
    let tsk_infos = |dsize: usize| GLWETensorKeyLayout {
        n: n.into(),
        base2k: base2k.into(),
        dnum: key_k.div_ceil(dsize * base2k).into(),
        k_aux: (dsize * base2k + module.log_n()).into(),
        rank: 1u32.into(),
        k_digit: crate::layouts::k_digit_of(base2k, Dsize(dsize as u32)),
    };
    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        [1, 2]
            .iter()
            .map(|&dsize| {
                let tsk = tsk_infos(dsize);
                module
                    .glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk)
                    .max(module.glwe_tensor_key_prepare_tmp_bytes(&tsk))
            })
            .fold(0, usize::max)
            .max(module.glwe_encrypt_sk_tmp_bytes(&key_infos))
            .max(module.glwe_decrypt_tmp_bytes(&key_infos)),
    );

    let mut source_xs: Source = Source::new([6u8; 32]);
    let mut source_xe: Source = Source::new([7u8; 32]);
    let mut source_xa: Source = Source::new([8u8; 32]);

    let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(1u32.into());
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
    let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
    module.glwe_secret_prepare(&mut sk_dft, &sk);

    let mut data = vec![0i64; n];
    for i in data.iter_mut() {
        *i = (source_xa.next_i64() & 7) - 4;
    }
    let mean_square = data.iter().map(|x| (x * x) as f64).sum::<f64>() / n as f64;
    // The negacyclic square of the messages.
    let mut square = vec![0i64; n];
    for (i, &x) in data.iter().enumerate() {
        for (j, &y) in data.iter().enumerate() {
            if i + j < n {
                square[i + j] += x * y;
            } else {
                square[i + j - n] -= x * y;
            }
        }
    }

    for dsize in [1, 2] {
        let tsk_infos = tsk_infos(dsize);
        let mut tsk: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_key_alloc_from_infos(&tsk_infos);
        module.glwe_tensor_key_encrypt_sk(
            &mut tsk,
            &sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );
        let mut tsk_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_infos);
        module.glwe_tensor_key_prepare(&mut tsk_prep, &tsk, &mut scratch.borrow());
        // A key without noise metadata, which the one-pass model rejects.
        let mut outside: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_infos);
        module.glwe_tensor_key_prepare(&mut outside, &tsk, &mut scratch.borrow());
        outside.0.noise = None;

        let key_noise = tsk_prep.noise().unwrap();
        let var_xs = key_noise.secret_distribution().coefficient_second_moment(n).unwrap();
        let var_key_err_body = key_noise.body().variance_at(tsk_prep.k());
        let var_key_err_mask: f64 = key_noise.masks().iter().map(|mask| mask.variance_at(tsk_prep.k())).sum();
        let cover = tsk_infos.dnum.as_usize() * tsk_infos.k_digit.as_usize();

        for lo in [0, 1, base2k / 2, base2k - 2, base2k - 1] {
            let k = if lo == 0 { key_k } else { key_k - base2k + lo };
            // `d2` as the convolution leaves it: one limb past the tensor at a remainder.
            let d2_k = (k.div_ceil(base2k) + usize::from(lo != 0)) * base2k;
            let infos = GLWELayout {
                k: k.into(),
                ..key_infos
            };
            let mut pt_in: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&infos);
            let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&GLWELayout {
                k: (k + base2k / 2).into(),
                ..infos
            });

            // A result at the operands' width, one a limb narrower as a rescaled product is, and one half a limb wider
            // as a shaped product is, whose tensor is resolved at its width as far as the key decomposes.
            for res_k in [k, k - base2k, k + base2k / 2] {
                let tensor_k = k.max(res_k.min(tsk_infos.gglwe_layout().max_input_k().as_usize()));
                let mut tensor: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&GLWELayout {
                    k: tensor_k.into(),
                    ..infos
                });
                let res_infos = GLWELayout {
                    k: res_k.into(),
                    ..infos
                };
                let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&res_infos);
                let mut pt_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> =
                    module.glwe_plaintext_alloc_from_infos(&res_infos);
                // The messages sit `r` bits above the offset `k`, and their square `r` bits under it, a few bits
                // above the result's last bit.
                let r = k.saturating_sub(res_k) / 2 + 4;
                let cnv_offset = k;
                pt_in.encode_vec_i64(&data, TorusPrecision((k - r) as u32));
                pt_want.encode_vec_i64(&square, TorusPrecision((k - 2 * r) as u32));
                let mut want = vec![0i128; n];
                pt_want.decode_vec_i128(&mut want, TorusPrecision(res_k as u32));
                let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
                let mut b: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
                for ct in [&mut a, &mut b] {
                    module.glwe_encrypt_sk(
                        ct,
                        &pt_in,
                        &sk_dft,
                        Noise::ENCRYPTION,
                        &mut source_xe,
                        &mut source_xa,
                        &mut scratch.borrow(),
                    );
                }
                // The largest error, in units of the result's last bit, and log2 of its standard deviation.
                // The largest error, the log2 of its deviation, and the standard error of that log2 by the error's own
                // fourth moment, since a product's error has heavier tails than a Gaussian.
                let mut error = |res: &GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>, scratch: &mut ScratchOwned<BE>| -> (u128, f64, f64) {
                    glwe_decrypt_checked(module, res, &mut pt_have, &sk_dft, &mut scratch.borrow());
                    let mut have = vec![0i128; n];
                    pt_have.decode_vec_i128(&mut have, TorusPrecision(res_k as u32));
                    let diff: Vec<i128> = have.iter().zip(&want).map(|(h, w)| h - w).collect();
                    let var = diff.iter().map(|d| (*d as f64).powi(2)).sum::<f64>() / n as f64;
                    let kurtosis = diff.iter().map(|d| ((*d as f64).powi(2) / var).powi(2)).sum::<f64>() / n as f64;
                    (
                        diff.iter().map(|d| d.unsigned_abs()).max().unwrap_or(0),
                        0.5 * var.log2() - res_k as f64,
                        ((kurtosis - 1.0) / (4.0 * n as f64)).sqrt() / LN_2,
                    )
                };
                // The model, with the operands' errors met by the messages, `e_a * m_b + e_b * m_a` lifted by `2^k`,
                // and with them floored as the product does, at zero once the lift passes the operands' width.
                let model = |var_operands: f64| {
                    crate::reference::noise::var_noise_glwe_mul_relinearize::<_, Rg>(
                        &tsk_prep,
                        var_xs,
                        var_key_err_body,
                        var_key_err_mask,
                        var_operands,
                        lo,
                        tensor_k,
                        res_k > k && tensor_k >= k,
                        d2_k,
                        cnv_offset - lo + d2_k >= 2 * k,
                        res_k,
                    )
                };
                let var_msg = n as f64 * crate::DEFAULT_SIGMA_XE.powi(2) * mean_square * (-2.0 * (k - r) as f64).exp2();
                let (floor_one_pass, floor_two_step) = model(0.0);
                let early = lo == 0 || (d2_k <= cover && res_k <= k);
                let one_pass_kept = early || floor_one_pass <= floor_two_step * (1.0 + ONE_PASS_VARIANCE_SLACK);
                let mut have: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&res_infos);
                for square in [true, false] {
                    let role = if square { "square" } else { "product" };
                    let (var_one_pass, var_two_step) = model(if square { 4.0 } else { 2.0 } * var_msg);
                    if square {
                        let bytes = module.glwe_tensor_square_apply_tmp_bytes(&tensor, &a);
                        module.glwe_tensor_square_apply(cnv_offset, &mut tensor, &a, &mut poisoned_scratch::<BE>(bytes).borrow());
                    } else {
                        let bytes = module.glwe_tensor_apply_tmp_bytes(&tensor, &a, &b);
                        module.glwe_tensor_apply(cnv_offset, &mut tensor, &a, &b, &mut poisoned_scratch::<BE>(bytes).borrow());
                    }
                    let bytes = module.glwe_tensor_relinearize_tmp_bytes(&res, &tensor, &tsk_infos);
                    module.glwe_tensor_relinearize(&mut res, &tensor, &tsk_prep, &mut poisoned_scratch::<BE>(bytes).borrow());
                    let (two_step_max, two_step, two_step_error) = error(&res, &mut scratch);
                    assert!(
                        two_step_max < 1 << (20 + res_k.saturating_sub(k))
                            && two_step <= 0.5 * var_two_step.log2() + TENSOR_NOISE_MARGIN,
                        "two-step {role}, dsize {dsize}, k {k}, res_k {res_k}: error {two_step_max}, log2 std {two_step} \
                         against {}",
                        0.5 * var_two_step.log2()
                    );
                    let one_pass_bytes = module.glwe_mul_relinearize_tmp_bytes(
                        &res_infos,
                        infos.size(),
                        infos.size(),
                        TorusPrecision(k as u32),
                        &tsk_infos,
                    );
                    let one_pass_with = |key: &GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg>, have: &mut GLWE<_, _, Rg>| {
                        let mut owned = poisoned_scratch::<BE>(one_pass_bytes);
                        let scratch = &mut owned.borrow();
                        if square {
                            module.glwe_square_relinearize(cnv_offset, have, res_k.into(), &a, key, scratch);
                        } else {
                            module.glwe_mul_relinearize(cnv_offset, have, res_k.into(), &a, &b, key, scratch);
                        }
                        assert_canonical(have.data(), base2k, res_k);
                    };
                    one_pass_with(&tsk_prep, &mut have);
                    let same = have.data().raw() == res.data().raw();
                    one_pass_with(&outside, &mut have);
                    assert!(
                        early || have.data().raw() == res.data().raw(),
                        "one-pass {role} against a key without noise metadata, dsize {dsize}, k {k}, res_k {res_k}"
                    );
                    one_pass_with(&tsk_prep, &mut have);
                    if one_pass_kept {
                        let (_, one_pass, one_pass_error) = error(&have, &mut scratch);
                        assert!(
                            one_pass <= 0.5 * var_one_pass.log2() + TENSOR_NOISE_MARGIN,
                            "one-pass {role}, dsize {dsize}, k {k}, res_k {res_k}: log2 std {one_pass} against {}",
                            0.5 * var_one_pass.log2()
                        );
                        // The gate's slack, and four standard errors of the difference of the two measured deviations,
                        // taken as independent: the two paths round apart.
                        let slack = 0.5 * (1.0 + ONE_PASS_VARIANCE_SLACK).log2() + 4.0 * one_pass_error.hypot(two_step_error);
                        assert!(
                            one_pass <= two_step + slack,
                            "one-pass {role}, dsize {dsize}, k {k}, res_k {res_k}: log2 std {one_pass} against the \
                             two-step {two_step}"
                        );
                    } else {
                        assert!(
                            same,
                            "one-pass {role}, dsize {dsize}, k {k}, res_k {res_k}: not the two-step product"
                        );
                    }
                }
            }
        }
    }
}

/// Noise of the one-pass product and relinearization, held to the bound of the two-step path.
///
/// Rank 1 with one radix for the operands, the result and the tensor key, which the one-pass path requires.
/// Covers the operand roles: a product, a squaring, a product whose left operand is the destination, and a sum of
/// three products over operands of two plaintexts, held to three times the bound on exactly its scratch. One pair,
/// alone or beside a pair of zeros, is the product bit for bit, and pairs prepared once give the sum bit for bit.
fn one_pass_product_noise<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWETensoring<BE, Rg>
        + GLWEMulRelinearizeSum<BE, Rg>
        + GLWEPreparedTensoring<BE, Rg>
        + CnvPVecAlloc<BE>
        + CnvOps<BE, Rg>
        + GLWENormalize<BE, Rg>
        + GLWEAdd<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESub<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalize<BE, Rg>
        + GLWETensorKeyEncryptSk<BE, Rg>
        + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k: usize = 8 * base2k + 1;
    let n: usize = module.n();
    let size = k.div_ceil(base2k);

    let glwe_infos = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: k.into(),
        rank: 1u32.into(),
    };
    let tsk_infos = GLWETensorKeyLayout {
        n: n.into(),
        base2k: base2k.into(),
        dnum: k.div_ceil(base2k).into(),
        k_aux: (base2k + module.log_n()).into(),
        rank: 1u32.into(),
        k_digit: crate::layouts::k_digit_of(base2k, Dsize(1)),
    };
    // A result wider than the operands grows the key-switch output, up to the auxiliary limbs of a key of dsize 4.
    let wide_infos = GLWELayout {
        k: (k + 4 * base2k).into(),
        ..glwe_infos
    };
    let wide_tsk_infos = GLWETensorKeyLayout {
        dnum: k.div_ceil(4 * base2k).into(),
        k_aux: (4 * base2k + module.log_n()).into(),
        k_digit: crate::layouts::k_digit_of(base2k, 4u32),
        ..tsk_infos
    };

    let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
    let mut b: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
    let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
    let mut pt_in: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
    let mut pt_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
    let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
    let mut pt_tmp: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);

    let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
        module
            .glwe_encrypt_sk_tmp_bytes(&glwe_infos)
            .max(module.glwe_decrypt_tmp_bytes(&glwe_infos))
            .max(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_infos))
            .max(module.glwe_tensor_key_prepare_tmp_bytes(&tsk_infos))
            .max(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&wide_tsk_infos))
            .max(module.glwe_tensor_key_prepare_tmp_bytes(&wide_tsk_infos)),
    );
    let mul_bytes = module.glwe_mul_relinearize_tmp_bytes(&glwe_infos, size, size, TorusPrecision(k as u32), &tsk_infos);

    let mut source_xs: Source = Source::new([3u8; 32]);
    let mut source_xe: Source = Source::new([4u8; 32]);
    let mut source_xa: Source = Source::new([5u8; 32]);

    let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(1u32.into());
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
    let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
    module.glwe_secret_prepare(&mut sk_dft, &sk);

    let mut tsk: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_key_alloc_from_infos(&tsk_infos);
    module.glwe_tensor_key_encrypt_sk(
        &mut tsk,
        &sk,
        Noise::ENCRYPTION,
        &mut source_xe,
        &mut source_xa,
        &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
    );
    let mut tsk_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_infos);
    module.glwe_tensor_key_prepare(&mut tsk_prep, &tsk, &mut scratch.borrow());
    let mut wide_tsk: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_key_alloc_from_infos(&wide_tsk_infos);
    module.glwe_tensor_key_encrypt_sk(
        &mut wide_tsk,
        &sk,
        Noise::ENCRYPTION,
        &mut source_xe,
        &mut source_xa,
        &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
    );
    let mut wide_tsk_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> =
        module.glwe_tensor_key_prepared_alloc_from_infos(&wide_tsk_infos);
    module.glwe_tensor_key_prepare(&mut wide_tsk_prep, &wide_tsk, &mut scratch.borrow());

    let scale: usize = 2 * base2k;
    let mut data = vec![0i64; n];
    for i in data.iter_mut() {
        *i = (source_xa.next_i64() & 7) - 4;
    }
    pt_in.encode_vec_i64(&data, TorusPrecision(scale as u32));

    let noise_want = |res_offset: usize| -> f64 {
        log2_std_noise_glwe_tensor_relinearized(
            n as f64,
            1.0,
            0.5,
            crate::DEFAULT_SIGMA_XE,
            k,
            crate::DEFAULT_SIGMA_XE,
            k,
            scale + res_offset,
            k,
            base2k,
            k,
            base2k,
        )
    };

    let mut pt_square: VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.vec_znx_alloc(module.n(), 1, pt_in.size());
    bivariate_convolution_naive::<_, BE, Rg>(
        module,
        base2k,
        2,
        &mut pt_square,
        0,
        pt_in.data(),
        0,
        pt_in.data(),
        0,
        &mut scratch.borrow(),
    );

    // Both operands encrypt the same plaintext, so every single product has the same expected value.
    for ct in [&mut a, &mut b] {
        module.glwe_encrypt_sk(
            ct,
            &pt_in,
            &sk_dft,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
    }

    // `c` encrypts another plaintext, so that a sum whose later pairs multiplied other operands would decrypt to
    // another value: `a * b + b * c + c * a` decrypts to `pt_in * (pt_in + 2 * pt_c)`.
    let data_c: Vec<i64> = (0..n).map(|_| (source_xa.next_i64() & 7) - 4).collect();
    let mut pt_c: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
    pt_c.encode_vec_i64(&data_c, TorusPrecision(scale as u32));
    let mut c: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
    module.glwe_encrypt_sk(
        &mut c,
        &pt_c,
        &sk_dft,
        Noise::ENCRYPTION,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );
    let data_mix: Vec<i64> = data.iter().zip(&data_c).map(|(x, y)| x + 2 * y).collect();
    let mut pt_mix: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);
    pt_mix.encode_vec_i64(&data_mix, TorusPrecision(scale as u32));
    let mut pt_sum: VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> = module.vec_znx_alloc(module.n(), 1, pt_in.size());
    bivariate_convolution_naive::<_, BE, Rg>(
        module,
        base2k,
        2,
        &mut pt_sum,
        0,
        pt_in.data(),
        0,
        pt_mix.data(),
        0,
        &mut scratch.borrow(),
    );

    // The sums run on exactly their scratch, whatever the number of pairs.
    let sum_bytes = module.glwe_mul_relinearize_sum_tmp_bytes(&glwe_infos, size, size, TorusPrecision(k as u32), &tsk_infos);
    let zero: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);

    // The same pairs prepared once, under both hints on each side, `s = a + c` among them: its canonical flag is
    // clear and its digits carry, so both forms normalize it first.
    let mut s: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
    module.glwe_add_into(&mut s, &a, &c);
    assert!(!s.is_canonical());
    let (mixed_a, mixed_b) = ([&a, &s, &c], [&b, &c, &s]);
    let prepared: Vec<_> = mixed_a
        .iter()
        .zip(&mixed_b)
        .enumerate()
        .map(|(i, (l, r))| {
            let (l_hint, r_hint) = crate::test_suite::prepare_hints(i);
            let mut l_prep = module.cnv_pvec_left_alloc(n, 2, size, l_hint);
            glwe_left_operand_prepare(
                module,
                &mut l_prep,
                *l,
                k,
                &mut poisoned_scratch::<BE>(glwe_left_operand_prepare_tmp_bytes(module, size, &glwe_infos)).borrow(),
            );
            let mut r_prep = module.cnv_pvec_right_alloc(n, 2, size, r_hint);
            glwe_right_operand_prepare(
                module,
                &mut r_prep,
                *r,
                k,
                &mut poisoned_scratch::<BE>(glwe_right_operand_prepare_tmp_bytes(module, size, &glwe_infos)).borrow(),
            );
            (l_prep, r_prep)
        })
        .collect();
    let (prepared_a, prepared_b): (Vec<_>, Vec<_>) = prepared.iter().map(|(l, r)| (l, r)).unzip();
    let prepared_sum_bytes =
        module.glwe_mul_prepared_relinearize_sum_tmp_bytes(&glwe_infos, size, size, TorusPrecision(k as u32), &tsk_infos);

    let res_k = TorusPrecision(k as u32);
    for res_offset in [0, 1, base2k - 1] {
        let mut want: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
        module.glwe_mul_relinearize_sum(
            scale + res_offset,
            &mut want,
            res_k,
            &mixed_a,
            &mixed_b,
            &tsk_prep,
            &mut poisoned_scratch::<BE>(sum_bytes).borrow(),
        );
        let mut have: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
        module.glwe_mul_prepared_relinearize_sum(
            scale + res_offset,
            &mut have,
            res_k,
            prepared_a.iter().copied(),
            size,
            glwe_infos.k,
            prepared_b.iter().copied(),
            size,
            glwe_infos.k,
            &tsk_prep,
            &mut poisoned_scratch::<BE>(prepared_sum_bytes).borrow(),
        );
        assert!(
            have.data() == want.data() && have.is_canonical(),
            "one-pass sum of prepared pairs, offset {res_offset}: not the sum"
        );

        for role in ["product", "square", "left is the destination", "sum of three products"] {
            let sum_role = role == "sum of three products";
            module.vec_znx_normalize(
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_want.data),
                base2k,
                k,
                res_offset as i64,
                0,
                &vec_znx_backend_ref::<BE, Rg>(if sum_role { &pt_sum } else { &pt_square }),
                base2k,
                0,
                &mut scratch.borrow(),
            );
            let cnv_offset = scale + res_offset;
            if role == "left is the destination" {
                module.glwe_copy(
                    &mut res,
                    &a,
                    &mut poisoned_scratch::<BE>(module.glwe_copy_tmp_bytes(&glwe_infos, &glwe_infos)).borrow(),
                );
            }
            match role {
                "square" => module.glwe_square_relinearize(
                    cnv_offset,
                    &mut res,
                    res_k,
                    &a,
                    &tsk_prep,
                    &mut poisoned_scratch::<BE>(mul_bytes).borrow(),
                ),
                "left is the destination" => module.glwe_mul_relinearize_assign(
                    cnv_offset,
                    &mut res,
                    res_k,
                    &b,
                    &tsk_prep,
                    &mut poisoned_scratch::<BE>(mul_bytes).borrow(),
                ),
                "sum of three products" => module.glwe_mul_relinearize_sum(
                    cnv_offset,
                    &mut res,
                    res_k,
                    &[&a, &b, &c],
                    &[&b, &c, &a],
                    &tsk_prep,
                    &mut poisoned_scratch::<BE>(sum_bytes).borrow(),
                ),
                _ => {
                    module.glwe_mul_relinearize(
                        cnv_offset,
                        &mut res,
                        res_k,
                        &a,
                        &b,
                        &tsk_prep,
                        &mut poisoned_scratch::<BE>(mul_bytes).borrow(),
                    );
                    let (sum_a, sum_b) = ([&a, &zero], [&b, &zero]);
                    for len in 1..=2 {
                        // A fresh result each time, so that a sum which left it unwritten fails.
                        let mut sum: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
                        module.glwe_mul_relinearize_sum(
                            cnv_offset,
                            &mut sum,
                            res_k,
                            &sum_a[..len],
                            &sum_b[..len],
                            &tsk_prep,
                            &mut poisoned_scratch::<BE>(sum_bytes).borrow(),
                        );
                        assert!(
                            sum.data() == res.data(),
                            "one-pass sum of {len} pairs, offset {res_offset}: not the product"
                        );
                    }
                }
            }
            assert_canonical(res.data(), base2k, k);
            glwe_decrypt_checked(module, &res, &mut pt_have, &sk_dft, &mut scratch.borrow());

            module.glwe_sub(&mut pt_tmp, &pt_have, &pt_want);
            module.vec_znx_normalize_assign(
                base2k,
                pt_tmp.data.size() * base2k,
                0,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_tmp.data),
                0,
                &mut scratch.borrow(),
            );
            let noise_have: f64 = pt_tmp.stats().std().log2();
            // A sum of three products is held to three times the bound of one.
            let noise_bound = noise_want(res_offset) + if sum_role { 3f64.log2() } else { 0.0 };
            assert!(
                noise_have - noise_bound <= TENSOR_NOISE_MARGIN,
                "one-pass {role}, offset {res_offset}: {noise_have} > {noise_bound}"
            );
        }
    }

    let mut wide: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&wide_infos);
    let wide_bytes = module.glwe_mul_relinearize_tmp_bytes(&wide_infos, size, size, TorusPrecision(k as u32), &wide_tsk_infos);
    module.glwe_mul_relinearize(
        scale,
        &mut wide,
        wide_infos.k,
        &a,
        &b,
        &wide_tsk_prep,
        &mut poisoned_scratch::<BE>(wide_bytes).borrow(),
    );
    assert_canonical(wide.data(), base2k, wide_infos.k.as_usize());
}

/// A sum needs a pair.
pub fn test_glwe_mul_relinearize_sum_rejects_no_pairs<BE: Backend, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: GLWEMulRelinearizeSum<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    rejected_sum(params, module, SumCase::NoPairs, "one-pass product sum has no pairs");
}

/// Every pair of a sum shares the first one's layouts, checked before `res` is written.
pub fn test_glwe_mul_relinearize_sum_rejects_mismatched_layouts<BE: Backend, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: GLWEMulRelinearizeSum<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    rejected_sum(
        params,
        module,
        SumCase::NarrowPair,
        "summed product 1 does not share the first pair's layouts",
    );
}

/// A sum takes as many right operands as left ones, checked before `res` is written.
pub fn test_glwe_mul_relinearize_sum_rejects_unequal_lengths<BE: Backend, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: GLWEMulRelinearizeSum<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    rejected_sum(
        params,
        module,
        SumCase::UnequalLengths,
        "assertion `left == right` failed: one-pass product sum: a and b differ in length\n  left: 2\n right: 1",
    );
}

enum SumCase {
    NoPairs,
    /// A second pair whose left operand is one limb narrower than the first's.
    NarrowPair,
    /// Two left operands and one right one.
    UnequalLengths,
}

/// Runs a sum without scratch and with an unfilled key.
fn rejected_sum<BE: Backend, Rg: Ring>(params: &TestParams, module: &Module<BE>, case: SumCase, message: &str)
where
    Module<BE>: GLWEMulRelinearizeSum<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k = params.base2k;
    let infos = GLWELayout {
        n: module.n().into(),
        base2k: base2k.into(),
        k: (2 * base2k).into(),
        rank: 1u32.into(),
    };
    let tsk: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> =
        module.glwe_tensor_key_prepared_alloc_from_infos(&GLWETensorKeyLayout {
            n: infos.n,
            base2k: infos.base2k,
            dnum: Dnum(2),
            k_aux: (base2k + 1).into(),
            rank: infos.rank,
            k_digit: base2k.into(),
        });
    let a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
    let narrow: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&GLWELayout {
        k: base2k.into(),
        ..infos
    });
    let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
    let (left, right) = match case {
        SumCase::NoPairs => (vec![], vec![]),
        SumCase::NarrowPair => (vec![&a, &narrow], vec![&a, &a]),
        SumCase::UnequalLengths => (vec![&a, &a], vec![&a]),
    };
    assert_refusal(message, &mut res, glwe_state::<BE, Rg>, |res| {
        module.glwe_mul_relinearize_sum(
            base2k,
            res,
            infos.k,
            &left,
            &right,
            &tsk,
            &mut poisoned_scratch::<BE>(0).borrow(),
        );
    });
}

/// A sum of prepared pairs needs a pair.
pub fn test_glwe_mul_prepared_relinearize_sum_rejects_no_pairs<BE: Backend, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    Module<BE>: GLWEPreparedTensoring<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    rejected_prepared_sum(params, module, PreparedSumCase::NoPairs, "one-pass product sum has no pairs");
}

/// Every prepared pair of a sum is of the degree of `res`, of rank 1 and of the given sizes, checked before anything
/// else.
pub fn test_glwe_mul_prepared_relinearize_sum_rejects_mismatched_pairs<BE: Backend, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: GLWEPreparedTensoring<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    rejected_prepared_sum(
        params,
        module,
        PreparedSumCase::NarrowPair,
        "prepared pair 1 does not match res's degree, rank 1 and the given sizes",
    );
}

/// The given sizes of a prepared sum are the limb counts of the given widths, checked before anything else.
pub fn test_glwe_mul_prepared_relinearize_sum_rejects_size_of_another_width<BE: Backend, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: GLWEPreparedTensoring<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    rejected_prepared_sum(
        params,
        module,
        PreparedSumCase::WiderLeftWidth,
        "prepared sizes are not ceil(a_k / base2k) and ceil(b_k / base2k)",
    );
}

/// A prepared sum takes as many right operands as left ones, checked before anything else.
pub fn test_glwe_mul_prepared_relinearize_sum_rejects_unequal_lengths<BE: Backend, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: GLWEPreparedTensoring<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    rejected_prepared_sum(
        params,
        module,
        PreparedSumCase::UnequalLengths,
        "assertion `left == right` failed: one-pass product sum: a and b differ in length\n  left: 2\n right: 1",
    );
}

enum PreparedSumCase {
    NoPairs,
    /// A second pair whose left operand is one limb narrower than the given size.
    NarrowPair,
    /// One pair, its left width one limb wider than the given size.
    WiderLeftWidth,
    /// Two left operands and one right one.
    UnequalLengths,
}

/// Runs a sum of prepared pairs without scratch and with an unfilled key.
fn rejected_prepared_sum<BE: Backend, Rg: Ring>(params: &TestParams, module: &Module<BE>, case: PreparedSumCase, message: &str)
where
    Module<BE>: GLWEPreparedTensoring<BE, Rg> + GLWETensorKeyPreparedFactory<BE, Rg> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k = params.base2k;
    let n = module.n();
    let infos = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: (2 * base2k).into(),
        rank: 1u32.into(),
    };
    let tsk: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> =
        module.glwe_tensor_key_prepared_alloc_from_infos(&GLWETensorKeyLayout {
            n: infos.n,
            base2k: infos.base2k,
            dnum: Dnum(2),
            k_aux: (base2k + 1).into(),
            rank: infos.rank,
            k_digit: base2k.into(),
        });
    let a = module.cnv_pvec_left_alloc(n, 2, 2, PrepareHint::Reuse);
    let narrow = module.cnv_pvec_left_alloc(n, 2, 1, PrepareHint::Reuse);
    let b = module.cnv_pvec_right_alloc(n, 2, 2, PrepareHint::Reuse);
    let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
    let (left, right, a_k) = match case {
        PreparedSumCase::NoPairs => (vec![], vec![], infos.k),
        PreparedSumCase::NarrowPair => (vec![&a, &narrow], vec![&b, &b], infos.k),
        PreparedSumCase::WiderLeftWidth => (vec![&a], vec![&b], (3 * base2k).into()),
        PreparedSumCase::UnequalLengths => (vec![&a, &a], vec![&b], infos.k),
    };
    assert_refusal(message, &mut res, glwe_state::<BE, Rg>, |res| {
        module.glwe_mul_prepared_relinearize_sum(
            base2k,
            res,
            infos.k,
            left.iter().copied(),
            2,
            a_k,
            right.iter().copied(),
            2,
            infos.k,
            &tsk,
            &mut poisoned_scratch::<BE>(0).borrow(),
        );
    });
}

/// The prepared operands of a tensor product are of the degree and rank of `res` and of the given sizes, checked
/// before the scratch: the product runs without scratch on a right operand one limb narrower than the given size.
pub fn test_glwe_tensor_apply_prepared_rejects_mismatched_operands<BE: Backend, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: GLWEPreparedTensoring<BE, Rg> + CnvPVecAlloc<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k = params.base2k;
    let n = module.n();
    let infos = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: (2 * base2k).into(),
        rank: 1u32.into(),
    };
    let a = module.cnv_pvec_left_alloc(n, 2, 2, PrepareHint::Reuse);
    let narrow = module.cnv_pvec_right_alloc(n, 2, 1, PrepareHint::Reuse);
    let mut res: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&infos);
    assert_refusal(
        "prepared operands do not match res's degree and rank and the given sizes",
        &mut res,
        glwe_tensor_state::<BE, Rg>,
        |res| {
            module.glwe_tensor_apply_prepared(
                base2k,
                res,
                &a,
                2,
                &narrow,
                2,
                infos.base2k,
                &mut poisoned_scratch::<BE>(0).borrow(),
            );
        },
    );
}

/// A prepared operand holds its ciphertext at the given width, checked before the scratch: the left operand is
/// prepared without scratch into one limb more than `ceil(k / base2k)`.
pub fn test_glwe_left_operand_prepare_rejects_size_of_another_width<BE: Backend, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    Module<BE>: CnvPVecAlloc<BE> + CnvOps<BE, Rg> + GLWENormalize<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k = params.base2k;
    let n = module.n();
    let infos = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: (2 * base2k).into(),
        rank: 1u32.into(),
    };
    let a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&infos);
    let mut a_prep = module.cnv_pvec_left_alloc(n, 2, 3, PrepareHint::Reuse);
    assert_refusal(
        "assertion `left == right` failed: prepared operand size != ceil(a_k / base2k)\n  left: 3\n right: 2",
        &mut a_prep,
        cnv_pvec_left_state::<BE, Rg>,
        |a_prep| {
            glwe_left_operand_prepare(
                module,
                a_prep,
                &a,
                infos.k.as_usize(),
                &mut poisoned_scratch::<BE>(0).borrow(),
            );
        },
    );
}

pub fn test_glwe_tensor_square<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWETensoring<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESub<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + GLWESecretTensorFromGLWESecret<BE, Rg>
        + VecZnxNormalize<BE, Rg>
        + GLWETensorKeyEncryptSk<BE, Rg>
        + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let in_base2k: usize = base2k - 1;
    let out_base2k: usize = base2k - 2;
    let tsk_base2k: usize = base2k;
    let k: usize = 8 * base2k + 1;

    for rank in 1_usize..=3 {
        let n: usize = module.n();

        let glwe_in_infos: GLWELayout = GLWELayout {
            n: n.into(),
            base2k: in_base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };

        let glwe_out_infos: GLWELayout = GLWELayout {
            n: n.into(),
            base2k: out_base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };

        let tsk_infos: GLWETensorKeyLayout = GLWETensorKeyLayout {
            n: n.into(),
            base2k: tsk_base2k.into(),
            dnum: k.div_ceil(tsk_base2k).into(),
            k_aux: (tsk_base2k + module.log_n()).into(),
            rank: rank.into(),
            k_digit: crate::layouts::k_digit_of(tsk_base2k, Dsize(1)),
        };

        let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_in_infos);
        let mut res_square: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&glwe_out_infos);
        let mut res_tensor: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&glwe_out_infos);
        let mut res_relin_square: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_out_infos);
        let mut res_relin_tensor: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_out_infos);
        let mut pt_in: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_in_infos);
        let mut pt_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        let mut pt_tmp: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            (module)
                .glwe_encrypt_sk_tmp_bytes(&glwe_in_infos)
                .max((module).glwe_decrypt_tmp_bytes(&glwe_out_infos))
                .max(module.glwe_secret_tensor_from_glwe_secret_tmp_bytes(rank.into()))
                .max(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_infos))
                .max(module.glwe_tensor_key_prepare_tmp_bytes(&tsk_infos)),
        );
        let square_bytes = module.glwe_tensor_square_apply_tmp_bytes(&res_square, &a);
        let apply_bytes = module.glwe_tensor_apply_tmp_bytes(&res_tensor, &a, &a);
        let relin_square_bytes = module.glwe_tensor_relinearize_tmp_bytes(&res_relin_square, &res_square, &tsk_infos);
        let relin_tensor_bytes = module.glwe_tensor_relinearize_tmp_bytes(&res_relin_tensor, &res_tensor, &tsk_infos);

        // Distinct seeds: with a shared one the secret, the mask and the error
        // are all drawn from the same byte stream, correlating `s` with `a` and
        // `e` and making the measured tensoring noise unrepresentative.
        let mut source_xs: Source = Source::new([0u8; 32]);
        let mut source_xe: Source = Source::new([1u8; 32]);
        let mut source_xa: Source = Source::new([2u8; 32]);

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank.into());
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

        let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut sk_dft, &sk);
        let mut tsk: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_key_alloc_from_infos(&tsk_infos);
        module.glwe_tensor_key_encrypt_sk(
            &mut tsk,
            &sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );

        let mut tsk_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_infos);
        module.glwe_tensor_key_prepare(&mut tsk_prep, &tsk, &mut scratch.borrow());

        let scale: usize = 2 * in_base2k;

        let mut data = vec![0i64; n];
        for i in data.iter_mut() {
            *i = (source_xa.next_i64() & 7) - 4;
        }
        pt_in.encode_vec_i64(&data, TorusPrecision(scale as u32));
        module.glwe_encrypt_sk(
            &mut a,
            &pt_in,
            &sk_dft,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );

        for res_offset in 0..scale {
            module.glwe_tensor_square_apply(
                scale + res_offset,
                &mut res_square,
                &a,
                &mut poisoned_scratch::<BE>(square_bytes).borrow(),
            );
            module.glwe_tensor_apply(
                scale + res_offset,
                &mut res_tensor,
                &a,
                &a,
                &mut poisoned_scratch::<BE>(apply_bytes).borrow(),
            );
            assert_canonical(res_square.data(), out_base2k, k);
            assert_canonical(res_tensor.data(), out_base2k, k);

            module.glwe_tensor_relinearize(
                &mut res_relin_square,
                &res_square,
                &tsk_prep,
                &mut poisoned_scratch::<BE>(relin_square_bytes).borrow(),
            );
            module.glwe_tensor_relinearize(
                &mut res_relin_tensor,
                &res_tensor,
                &tsk_prep,
                &mut poisoned_scratch::<BE>(relin_tensor_bytes).borrow(),
            );

            // Decrypt one side to ensure the square path remains functionally valid.
            glwe_decrypt_checked(module, &res_relin_square, &mut pt_have, &sk_dft, &mut scratch.borrow());
            glwe_decrypt_checked(module, &res_relin_tensor, &mut pt_want, &sk_dft, &mut scratch.borrow());
            module.glwe_sub(&mut pt_tmp, &pt_have, &pt_want);
            module.vec_znx_normalize_assign(
                pt_tmp.base2k().as_usize(),
                pt_tmp.data.size() * pt_tmp.base2k().as_usize(),
                0,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_tmp.data),
                0,
                &mut scratch.borrow(),
            );
            let noise_have: f64 = pt_tmp.stats().std().log2();
            assert!(noise_have <= -20.0, "{} > -20", noise_have);
        }
    }
}

pub fn test_glwe_mul_plain<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESub<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + VecZnxNormalize<BE, Rg>
        + GLWEMulPlain<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let in_base2k: usize = base2k;
    let out_base2k: usize = base2k - 1;
    let k: usize = 8 * base2k + 1;

    for rank in 1_usize..=3 {
        let n: usize = module.n();

        let glwe_in_infos = GLWELayout {
            n: n.into(),
            base2k: in_base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };

        let glwe_out_infos: GLWELayout = GLWELayout {
            n: n.into(),
            base2k: out_base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };

        let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_in_infos);
        let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_out_infos);
        let mut pt_a: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_in_infos);
        let mut pt_b: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> =
            module.glwe_plaintext_alloc(in_base2k.into(), (2 * in_base2k).into());
        let mut pt_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);
        let mut pt_tmp: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_out_infos);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            (module)
                .glwe_encrypt_sk_tmp_bytes(&glwe_in_infos)
                .max((module).glwe_decrypt_tmp_bytes(&glwe_out_infos)),
        );

        // Distinct seeds: with a shared one the secret, the mask and the error
        // are all drawn from the same byte stream, correlating `s` with `a` and
        // `e` and making the measured tensoring noise unrepresentative.
        let mut source_xs: Source = Source::new([0u8; 32]);
        let mut source_xe: Source = Source::new([1u8; 32]);
        let mut source_xa: Source = Source::new([2u8; 32]);

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank.into());
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

        let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut sk_dft, &sk);

        let scale: usize = 2 * in_base2k;

        let (b_size, a_size) = (pt_b.size(), pt_a.size());
        module.vec_znx_fill_uniform_source(
            17,
            b_size * 17,
            &mut vec_znx_backend_mut::<BE, Rg>(pt_b.data_mut()),
            0,
            &mut source_xa,
        );
        module.vec_znx_fill_uniform_source(
            17,
            a_size * 17,
            &mut vec_znx_backend_mut::<BE, Rg>(pt_a.data_mut()),
            0,
            &mut source_xa,
        );

        let mut pt_want_base2k_in: VecZnx<BE::OwnedBuf, BE::ZnxWord, Rg> =
            module.vec_znx_alloc(module.n(), 1, pt_a.size() + pt_b.size());
        bivariate_convolution_naive(
            module,
            in_base2k,
            2,
            &mut pt_want_base2k_in,
            0,
            pt_a.data(),
            0,
            pt_b.data(),
            0,
            &mut scratch.borrow(),
        );

        module.glwe_encrypt_sk(
            &mut a,
            &pt_a,
            &sk_dft,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );

        let mul_bytes = module.glwe_mul_plain_tmp_bytes(&res, &a, &pt_b);

        for res_offset in 0..scale {
            module.glwe_mul_plain(
                scale + res_offset,
                &mut res,
                &a,
                &pt_b,
                &mut poisoned_scratch::<BE>(mul_bytes).borrow(),
            );

            glwe_decrypt_checked(module, &res, &mut pt_have, &sk_dft, &mut scratch.borrow());
            module.vec_znx_normalize(
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_want.data),
                out_base2k,
                k,
                res_offset as i64,
                0,
                &vec_znx_backend_ref::<BE, Rg>(&pt_want_base2k_in),
                in_base2k,
                0,
                &mut scratch.borrow(),
            );

            module.glwe_sub(&mut pt_tmp, &pt_have, &pt_want);
            module.vec_znx_normalize_assign(
                pt_tmp.base2k().as_usize(),
                pt_tmp.data.size() * pt_tmp.base2k().as_usize(),
                0,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_tmp.data),
                0,
                &mut scratch.borrow(),
            );

            let noise_have: f64 = pt_tmp.stats().std().log2();
            let noise_want = -((k - scale - res_offset - module.log_n()) as f64 - ((rank - 1) as f64) / SQRT_2);

            assert!(noise_have - noise_want <= 0.5, "{} > {}", noise_have, noise_want);
        }
    }
}

/// `glwe_mul_plain`, `glwe_mul_plain_assign` and `glwe_mul_plain_sum`, of a
/// ciphertext and of the left operand prepared from it, with a plaintext of degree
/// `n/2` and `n/4` at or above the backend floor, and of every power-of-two degree
/// below it, are bit-identical to the same product with the plaintext embedded at
/// the module degree by `switch_ring`, on exactly their query, and refuse one byte
/// below it; a `glwe_mul_plain_sum` of a plaintext of each degree and one of degree `n` equals the same sum with both
/// at `n`, on exactly its query.
pub fn test_glwe_mul_plain_plaintext_degree<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWEMulPlain<BE, Rg>
        + VecZnxSwitchRing<BE, Rg>
        + GLWEFill<BE, Rg>
        + CnvPVecAlloc<BE>
        + CnvOps<BE, Rg>
        + GLWENormalize<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let n: usize = params.n;
    let base2k: usize = params.base2k;
    let k: usize = 4 * base2k;
    let mut source: Source = Source::new([3u8; 32]);
    for rank in 1_usize..=2 {
        let layout: GLWELayout = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&layout);
        module.glwe_fill_from_source(&mut a, &mut source);
        // Degree 1, a constant, takes the scalar circuit on every backend.
        let below_floor = (0..BE::MIN_DEGREE.ilog2().max(1)).map(|log| 1 << log);
        for b_n in [n / 2, n / 4].into_iter().filter(|&d| d >= BE::MIN_DEGREE).chain(below_floor) {
            let mut pt_small: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                    n: b_n.into(),
                    base2k: base2k.into(),
                    k: (2 * base2k).into(),
                });
            module.glwe_fill_from_source(&mut pt_small, &mut source);
            let mut pt_dense: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                    n: n.into(),
                    base2k: base2k.into(),
                    k: (2 * base2k).into(),
                });
            module.vec_znx_switch_ring(
                &mut vec_znx_backend_mut::<BE, Rg>(pt_dense.data_mut()),
                0,
                &vec_znx_backend_ref::<BE, Rg>(pt_small.data()),
                0,
            );
            for cnv_offset in [0usize, base2k - 1, base2k, base2k + 1, 2 * base2k + 1] {
                let mut res_small: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&layout);
                let mut res_dense: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&layout);
                module.glwe_fill_from_source(&mut res_small, &mut source);
                module.glwe_fill_from_source(&mut res_dense, &mut source);
                let small_bytes = module.glwe_mul_plain_tmp_bytes(&res_small, &a, &pt_small);
                let dense_bytes = module.glwe_mul_plain_tmp_bytes(&res_dense, &a, &pt_dense);
                module.glwe_mul_plain(
                    cnv_offset,
                    &mut res_small,
                    &a,
                    &pt_small,
                    &mut poisoned_scratch::<BE>(small_bytes).borrow(),
                );
                module.glwe_mul_plain(
                    cnv_offset,
                    &mut res_dense,
                    &a,
                    &pt_dense,
                    &mut poisoned_scratch::<BE>(dense_bytes).borrow(),
                );
                assert!(
                    glwe_state::<BE, Rg>(&res_small) == glwe_state::<BE, Rg>(&res_dense),
                    "glwe_mul_plain: b.n()={b_n} cnv_offset={cnv_offset} rank={rank}"
                );
                assert_refusal(
                    "glwe_mul_plain: scratch below its query",
                    &mut res_small,
                    glwe_state::<BE, Rg>,
                    |res| {
                        module.glwe_mul_plain(
                            cnv_offset,
                            res,
                            &a,
                            &pt_small,
                            &mut poisoned_scratch::<BE>(small_bytes - 1).borrow(),
                        )
                    },
                );

                let mut assign_small: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&layout);
                let mut assign_dense: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&layout);
                a.transfer_into(&mut assign_small);
                a.transfer_into(&mut assign_dense);
                // The assign form multiplies `res` in place, so its budget is the product one taken at `res` for both
                // ciphertext operands.
                let small_bytes = module.glwe_mul_plain_tmp_bytes(&assign_small, &assign_small, &pt_small);
                let dense_bytes = module.glwe_mul_plain_tmp_bytes(&assign_dense, &assign_dense, &pt_dense);
                module.glwe_mul_plain_assign(
                    cnv_offset,
                    &mut assign_small,
                    &pt_small,
                    &mut poisoned_scratch::<BE>(small_bytes).borrow(),
                );
                module.glwe_mul_plain_assign(
                    cnv_offset,
                    &mut assign_dense,
                    &pt_dense,
                    &mut poisoned_scratch::<BE>(dense_bytes).borrow(),
                );
                assert!(
                    glwe_state::<BE, Rg>(&assign_small) == glwe_state::<BE, Rg>(&assign_dense),
                    "glwe_mul_plain_assign: b.n()={b_n} cnv_offset={cnv_offset} rank={rank}"
                );
                assert_refusal(
                    "glwe_mul_plain_assign: scratch below its query",
                    &mut assign_small,
                    glwe_state::<BE, Rg>,
                    |res| {
                        module.glwe_mul_plain_assign(
                            cnv_offset,
                            res,
                            &pt_small,
                            &mut poisoned_scratch::<BE>(small_bytes - 1).borrow(),
                        )
                    },
                );
            }

            let mut a_prep = module.cnv_pvec_left_alloc(n, rank + 1, a.size(), PrepareHint::OneShot);
            let prep_bytes = glwe_left_operand_prepare_tmp_bytes(module, a.size(), &a);
            glwe_left_operand_prepare(module, &mut a_prep, &a, k, &mut poisoned_scratch::<BE>(prep_bytes).borrow());
            // `base2k` shifts no plaintext, `base2k - 1` shifts each by one bit.
            for offset in [base2k, base2k - 1] {
                let dot =
                    |res: &mut GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>, pt: &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg>, less| {
                        let bytes = module.glwe_mul_plain_sum_tmp_bytes(res, &a, pt) - less;
                        module.glwe_mul_plain_sum(res, &[&a], &[pt], &[offset], &mut poisoned_scratch::<BE>(bytes).borrow())
                    };
                // Destinations holding other bits than the result, so a call that writes nothing fails.
                let mut small: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&layout);
                let mut dense: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&layout);
                module.glwe_fill_from_source(&mut small, &mut source);
                module.glwe_fill_from_source(&mut dense, &mut source);
                dot(&mut small, &pt_small, 0);
                dot(&mut dense, &pt_dense, 0);
                assert!(
                    glwe_state::<BE, Rg>(&small) == glwe_state::<BE, Rg>(&dense),
                    "glwe_mul_plain_sum: b.n()={b_n} offset={offset} rank={rank}"
                );
                if b_n > 1 {
                    module.glwe_fill_from_source(&mut dense, &mut source);
                    let bytes = module.glwe_mul_plain_sum_tmp_bytes(&dense, &a, &pt_small);
                    module.glwe_mul_plain_sum(
                        &mut dense,
                        &[&a_prep],
                        &[&pt_small],
                        &[offset],
                        &mut poisoned_scratch::<BE>(bytes).borrow(),
                    );
                    assert!(
                        glwe_state::<BE, Rg>(&small) == glwe_state::<BE, Rg>(&dense),
                        "glwe_mul_plain_sum prepared: b.n()={b_n} offset={offset} rank={rank}"
                    );
                }
                assert_refusal(
                    "glwe_mul_plain_sum: scratch below its query",
                    &mut small,
                    glwe_state::<BE, Rg>,
                    |res| dot(res, &pt_small, 1),
                );
                // The query of a mixed call takes its plaintext of largest degree.
                let mixed = |res: &mut GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>,
                             b: [&GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg>; 2],
                             less| {
                    let bytes = module.glwe_mul_plain_sum_tmp_bytes(res, &a, &pt_dense) - less;
                    module.glwe_mul_plain_sum(res, &[&a, &a], &b, &[offset; 2], &mut poisoned_scratch::<BE>(bytes).borrow())
                };
                module.glwe_fill_from_source(&mut small, &mut source);
                module.glwe_fill_from_source(&mut dense, &mut source);
                mixed(&mut small, [&pt_small, &pt_dense], 0);
                mixed(&mut dense, [&pt_dense, &pt_dense], 0);
                assert!(
                    glwe_state::<BE, Rg>(&small) == glwe_state::<BE, Rg>(&dense),
                    "glwe_mul_plain_sum mixed: b.n()={b_n} offset={offset} rank={rank}"
                );
                assert_refusal(
                    "glwe_mul_plain_sum: scratch below its query",
                    &mut small,
                    glwe_state::<BE, Rg>,
                    |res| mixed(res, [&pt_small, &pt_dense], 1),
                );
            }
        }
    }
}

/// A plaintext reporting an `encoded_k` one bit past its allocation.
struct EncodedPastAllocation<'p, P>(&'p P);

impl<P: LWEInfos> LWEInfos for EncodedPastAllocation<'_, P> {
    fn n(&self) -> Degree {
        self.0.n()
    }

    fn k(&self) -> TorusPrecision {
        self.0.k()
    }

    fn base2k(&self) -> Base2K {
        self.0.base2k()
    }

    fn max_size(&self) -> usize {
        self.0.max_size()
    }
}

impl<P: GLWEInfos> GLWEInfos for EncodedPastAllocation<'_, P> {
    fn rank(&self) -> Rank {
        self.0.rank()
    }
}

impl<P: LWEInfos> IntPolyInfos for EncodedPastAllocation<'_, P> {
    fn encoded_k(&self) -> TorusPrecision {
        TorusPrecision(self.0.max_k().as_u32() + 1)
    }
}

impl<BE: Backend, Rg: Ring, P: GLWEToBackendRef<BE, Rg>> GLWEToBackendRef<BE, Rg> for EncodedPastAllocation<'_, P> {
    fn to_backend_ref(&self) -> GLWEBackendRef<'_, BE, Rg> {
        self.0.to_backend_ref()
    }
}

/// `glwe_mul_plain_sum` against `glwe_mul_plain`, each call on exactly its query, poisoned, into flag-clear
/// destinations holding other bits, data and metadata compared: on both routes and mixed (constants, plaintexts of
/// degree `n / 2`, and both in one call, its query taken at the plaintext of largest degree), for ciphertext left
/// operands canonical, flag-clear and allocated wider than their `k`, and ones prepared under each hint on the
/// transform route, at offsets 1,
/// `base2k - 1`, `base2k`, `base2k + 1` and `2 base2k + 1`, one term beside a zero term is the product of the term;
/// three distinct terms into a result wide enough to hold their products whole equal the normalized sum of their
/// products; one byte below the query and every operand refusal panic, `res` unchanged.
pub fn test_glwe_mul_plain_sum<BE, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE: crate::test_suite::noise::TestBackend<Rg>,
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>:
        GLWEMulPlain<BE, Rg> + GLWEFill<BE, Rg> + GLWEAdd<BE, Rg> + GLWENormalize<BE, Rg> + CnvPVecAlloc<BE> + CnvOps<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    type Ct<BE, Rg> = GLWE<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord, Rg>;
    type Pt<BE, Rg> = GLWEPlaintext<<BE as Backend>::OwnedBuf, <BE as Backend>::ZnxWord, Rg>;
    type Call<'c, BE, Rg> = &'c dyn Fn(&mut Ct<BE, Rg>, &mut ScratchOwned<BE>);
    let (n, base2k) = (params.n, params.base2k);
    // A partial limb, so a wide twin keeps limbs past its `k`.
    let a_k = 3 * base2k - 2;
    let mut source = Source::new([47u8; 32]);
    for rank in 1_usize..=2 {
        let infos = |k: usize| GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        let fresh = |k: usize, source: &mut Source| {
            let mut ct: Ct<BE, Rg> = module.glwe_alloc_from_infos(&infos(k));
            module.glwe_fill_from_source(&mut ct, source);
            ct
        };
        let a = [fresh(a_k, &mut source), fresh(a_k, &mut source), fresh(a_k, &mut source)];
        let mut lazy: Ct<BE, Rg> = module.glwe_alloc_from_infos(&infos(a_k));
        crate::test_suite::parity::unnormalized_twin::<BE, BE, Rg>(&a[0], &mut lazy);
        let mut wide = fresh(a_k + 2 * base2k, &mut source);
        crate::test_suite::parity::wide_twin::<BE, BE, Rg>(&a[0], &mut wide);
        let zero: Ct<BE, Rg> = module.glwe_alloc_from_infos(&infos(a_k));
        let prep_bytes = glwe_left_operand_prepare_tmp_bytes(module, a[0].size(), &a[0]);
        let prepared = [PrepareHint::OneShot, PrepareHint::Reuse].map(|hint| {
            let mut prepared = module.cnv_pvec_left_alloc(n, rank + 1, a[0].size(), hint);
            glwe_left_operand_prepare(
                module,
                &mut prepared,
                &a[0],
                a_k,
                &mut poisoned_scratch::<BE>(prep_bytes).borrow(),
            );
            prepared
        });
        for degrees in [[1; 3], [n / 2; 3], [1, n / 2, 1]] {
            let b_n = degrees[0];
            let plain = |b_n: usize, source: &mut Source| {
                let mut pt: Pt<BE, Rg> = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                    n: b_n.into(),
                    base2k: base2k.into(),
                    k: (2 * base2k).into(),
                });
                module.glwe_fill_from_source(&mut pt, source);
                pt
            };
            let b = degrees.map(|b_n| plain(b_n, &mut source));
            let widest = b.iter().max_by_key(|pt| pt.n()).expect("three plaintexts");
            for offset in [0, 1, base2k - 1, base2k, base2k + 1, 2 * base2k + 1] {
                let product = |k: usize, a: &Ct<BE, Rg>, b: &Pt<BE, Rg>, source: &mut Source| {
                    let mut res = fresh(k, source);
                    let bytes = module.glwe_mul_plain_tmp_bytes(&res, a, b);
                    module.glwe_mul_plain(offset, &mut res, a, b, &mut poisoned_scratch::<BE>(bytes).borrow());
                    res
                };
                // One term beside a zero term, for every left operand form, is the product of the canonical term.
                let want = product(a_k, &a[0], &b[0], &mut source);
                let mut res = fresh(a_k, &mut source);
                let bytes = module.glwe_mul_plain_sum_tmp_bytes(&res, &wide, widest);
                for (form, left) in [("canonical", &a[0]), ("flag-clear", &lazy), ("wide", &wide)] {
                    module.glwe_fill_from_source(&mut res, &mut source);
                    res.set_canonical(false);
                    module.glwe_mul_plain_sum(
                        &mut res,
                        &[left, &zero],
                        &[&b[0], &b[1]],
                        &[offset, offset],
                        &mut poisoned_scratch::<BE>(bytes).borrow(),
                    );
                    assert!(
                        glwe_state::<BE, Rg>(&res) == glwe_state::<BE, Rg>(&want),
                        "{form} term beside zero: degrees={degrees:?} offset={offset} rank={rank}"
                    );
                }
                if b_n > 1 {
                    for (hint, prepared) in prepared.iter().enumerate() {
                        module.glwe_fill_from_source(&mut res, &mut source);
                        res.set_canonical(false);
                        module.glwe_mul_plain_sum(
                            &mut res,
                            &[prepared],
                            &[&b[0]],
                            &[offset],
                            &mut poisoned_scratch::<BE>(bytes).borrow(),
                        );
                        assert!(
                            glwe_state::<BE, Rg>(&res) == glwe_state::<BE, Rg>(&want),
                            "prepared term: hint={hint} b.n()={b_n} offset={offset} rank={rank}"
                        );
                    }
                }
                // Distinct terms into a result holding their products whole: the normalized sum of the products.
                let whole = a_k + 2 * base2k + 2 * base2k;
                let mut sum = product(whole, &a[0], &b[0], &mut source);
                for t in 1..3 {
                    let term = product(whole, &a[t], &b[t], &mut source);
                    module.glwe_add_assign(&mut sum, &term);
                }
                let mut want = fresh(whole, &mut source);
                module.glwe_normalize(
                    &mut want,
                    &sum,
                    &mut poisoned_scratch::<BE>(module.glwe_normalize_tmp_bytes()).borrow(),
                );
                let mut res = fresh(whole, &mut source);
                res.set_canonical(false);
                let bytes = module.glwe_mul_plain_sum_tmp_bytes(&res, &a[0], widest);
                let terms = || ([&a[0], &a[1], &a[2]], [&b[0], &b[1], &b[2]], [offset; 3]);
                let (left, right, offsets) = terms();
                module.glwe_mul_plain_sum(&mut res, &left, &right, &offsets, &mut poisoned_scratch::<BE>(bytes).borrow());
                assert!(
                    glwe_state::<BE, Rg>(&res) == glwe_state::<BE, Rg>(&want),
                    "three terms: degrees={degrees:?} offset={offset} rank={rank}"
                );
                assert_refusal(
                    "glwe_mul_plain_sum: scratch below its query",
                    &mut res,
                    glwe_state::<BE, Rg>,
                    |res| {
                        let (left, right, offsets) = terms();
                        module.glwe_mul_plain_sum(res, &left, &right, &offsets, &mut poisoned_scratch::<BE>(bytes - 1).borrow())
                    },
                );
            }
            if degrees[1] != b_n {
                continue;
            }
            // Every operand refusal, on a zero-byte arena.
            let mut res = fresh(a_k, &mut source);
            let refused = |message: &str, res: &mut Ct<BE, Rg>, call: Call<'_, BE, Rg>| {
                assert_refusal(message, res, glwe_state::<BE, Rg>, |res| {
                    call(res, &mut poisoned_scratch::<BE>(0))
                });
            };
            let other_radix: Pt<BE, Rg> = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                n: b_n.into(),
                base2k: (base2k - 1).into(),
                k: (2 * base2k).into(),
            });
            let other_rank: Ct<BE, Rg> = module.glwe_alloc_from_infos(&GLWELayout {
                rank: (3 - rank).into(),
                ..infos(a_k)
            });
            let lists = "glwe_mul_plain_sum: empty slices or slices of different lengths";
            let no: [&Ct<BE, Rg>; 0] = [];
            refused(lists, &mut res, &|res, s| {
                module.glwe_mul_plain_sum(res, &no, &[] as &[&Pt<BE, Rg>], &[], &mut s.borrow())
            });
            refused(lists, &mut res, &|res, s| {
                module.glwe_mul_plain_sum(res, &[&a[0]], &[&b[0], &b[1]], &[1], &mut s.borrow())
            });
            refused(
                "glwe_mul_plain_sum: term 1: a plaintext of another degree or radix",
                &mut res,
                &|res, s| module.glwe_mul_plain_sum(res, &[&a[0], &a[1]], &[&b[0], &other_radix], &[1, 1], &mut s.borrow()),
            );
            refused(
                "glwe_mul_plain_sum: term 0: a plaintext encoded past its allocation",
                &mut res,
                &|res, s| module.glwe_mul_plain_sum(res, &[&a[0]], &[&EncodedPastAllocation(&b[0])], &[1], &mut s.borrow()),
            );
            refused(
                "glwe_mul_plain_sum: term 1: a ciphertext of another degree, rank or radix",
                &mut res,
                &|res, s| module.glwe_mul_plain_sum(res, &[&a[0], &other_rank], &[&b[0], &b[1]], &[1, 1], &mut s.borrow()),
            );
            if b_n == 1 {
                refused(
                    "glwe_mul_plain_sum: term 0: a prepared left operand meets a constant",
                    &mut res,
                    &|res, s| module.glwe_mul_plain_sum(res, &[&prepared[0]], &[&b[0]], &[1], &mut s.borrow()),
                );
            } else {
                let mut res_other: Ct<BE, Rg> = module.glwe_alloc_from_infos(&GLWELayout {
                    rank: (3 - rank).into(),
                    ..infos(a_k)
                });
                refused(
                    "glwe_mul_plain_sum: term 0: a prepared left operand of another degree or columns",
                    &mut res_other,
                    &|res, s| module.glwe_mul_plain_sum(res, &[&prepared[0]], &[&b[0]], &[1], &mut s.borrow()),
                );
            }
        }
    }
}

/// **Cross-radix relinearization: the bound and the operand width agree.**
///
/// The tensor operand is stored at one `base2k` and the key at another, with a
/// precision that is not a whole number of key limbs. The operand fed to the
/// product then carries `ceil(a.k() / key_base2k)` limbs, which is what the
/// bound resolves; deriving it from the operand's *storage* width instead gives
/// a different limb count and the product rejects it outright.
///
/// The check is the width identity plus completion: under the defect the
/// product is handed one limb too many and rejects the call outright.
///
/// The relinearization runs on exactly the scratch its query returns, at rank 1
/// and 2, also with a key at a quarter of the operand's radix: the call converts
/// the operand to the key's radix a second time while it holds the key-switched
/// sum, which the query must count.
pub fn test_glwe_tensor_relinearize_cross_radix<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWETensoring<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESub<BE, Rg>
        + VecZnxNormalizeAssign<BE, Rg>
        + GLWESecretTensorFromGLWESecret<BE, Rg>
        + VecZnxNormalize<BE, Rg>
        + GLWETensorKeyEncryptSk<BE, Rg>
        + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let n: usize = module.n();

    // Keep both radices inside the envelope selected by the caller. A fixed
    // radix could exceed the accumulator range before exercising this regression.
    let hi: usize = params.base2k;
    let lo: usize = hi.checked_sub(1).expect("cross-radix test requires base2k >= 2");

    // (operand radix, key radix, operand precision), chosen so that the storage
    // width and the exact precision round to different key-limb counts.
    let radixes = [(hi, lo), (lo, hi), (hi, (hi / 4).max(1))];
    for (rank, (a_base2k, key_base2k)) in [1usize, 2].into_iter().flat_map(|rank| radixes.map(|radix| (rank, radix))) {
        let k: usize = a_base2k
            .checked_mul(4)
            .and_then(|v| v.checked_add(1))
            .expect("cross-radix test precision overflows usize");
        let glwe_infos = GLWELayout {
            n: n.into(),
            base2k: a_base2k.into(),
            k: k.into(),
            rank: rank.into(),
        };
        assert_ne!(
            (glwe_infos.size() * a_base2k).div_ceil(key_base2k),
            k.div_ceil(key_base2k),
            "the case must separate the storage width from the exact precision"
        );

        let key_infos = |base2k: usize| GLWETensorKeyLayout {
            n: n.into(),
            base2k: base2k.into(),
            dnum: Dnum(k.div_ceil(base2k) as u32),
            k_aux: (base2k + module.log_n()).into(),
            rank: rank.into(),
            k_digit: crate::layouts::k_digit_of(base2k, Dsize(1)),
        };
        let cross_infos = key_infos(key_base2k);

        let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
        let mut res_tensor: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&glwe_infos);
        let mut res_cross: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&glwe_infos);
        let mut pt_in: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);

        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .glwe_encrypt_sk_tmp_bytes(&glwe_infos)
                .max(module.glwe_decrypt_tmp_bytes(&glwe_infos))
                .max(module.glwe_tensor_apply_tmp_bytes(&res_tensor, &a, &a))
                .max(module.glwe_secret_tensor_from_glwe_secret_tmp_bytes(rank.into()))
                .max(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&cross_infos))
                .max(module.glwe_tensor_key_prepare_tmp_bytes(&cross_infos)),
        );

        let mut source_xs: Source = Source::new([0u8; 32]);
        let mut source_xe: Source = Source::new([1u8; 32]);
        let mut source_xa: Source = Source::new([2u8; 32]);

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank.into());
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut sk_dft, &sk);

        let scale: usize = 2 * a_base2k;
        let mut data = vec![0i64; n];
        for i in data.iter_mut() {
            *i = (source_xa.next_i64() & 3) - 2;
        }
        pt_in.encode_vec_i64(&data, TorusPrecision(scale as u32));
        module.glwe_encrypt_sk(
            &mut a,
            &pt_in,
            &sk_dft,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        module.glwe_tensor_apply(scale, &mut res_tensor, &a, &a, &mut scratch.borrow());
        assert_canonical(res_tensor.data(), a_base2k, k);

        let mut tsk: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_key_alloc_from_infos(&cross_infos);
        module.glwe_tensor_key_encrypt_sk(
            &mut tsk,
            &sk,
            Noise::ENCRYPTION,
            &mut source_xe,
            &mut source_xa,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );
        let mut tsk_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_tensor_key_prepared_alloc_from_infos(&cross_infos);
        module.glwe_tensor_key_prepare(&mut tsk_prep, &tsk, &mut scratch.borrow());
        // Reaching the end is the regression: deriving the operand width from
        // the storage precision hands the product a limb count its bound does
        // not accept, and it rejects the call before doing any work; a query
        // short of what the call takes runs out of this exact scratch.
        let exact = module.glwe_tensor_relinearize_tmp_bytes(&res_cross, &res_tensor, &cross_infos);
        module.glwe_tensor_relinearize(
            &mut res_cross,
            &res_tensor,
            &tsk_prep,
            &mut poisoned_scratch::<BE>(exact).borrow(),
        );
    }
}

/// Units of `2^-k` a column of a tensor of `k` bits in `limb_bits` bits of limbs may lie from its exact product: half a
/// unit of `2^-limb_bits` for its one rounding from the convolution window, half a unit more where the tensor is
/// rounded again at a `k` under its limbs, and the carry of the limbs below the window, under `2^-10` of a unit at the
/// sizes tested.
fn tensor_column_ulps(k: usize, limb_bits: usize) -> f64 {
    let at_k = if k < limb_bits { 0.5 } else { 0.0 };
    at_k + 0.5 * (k as f64 - limb_bits as f64).exp2() + (-10f64).exp2()
}

/// A digit of no canonical tensor, which every product into `narrow` overwrites.
const TENSOR_POISON: i64 = 0x5A5A_5A5A_5A5A_5A5A;

/// The coefficients of column `col` of `a`, each read as one integer of `a.size() * base2k` bits.
fn column_integers<Rg: Ring>(a: &VecZnx<impl HostDataRef, i64, Rg>, col: usize, base2k: usize) -> Vec<IBig> {
    let mut coeffs = vec![IBig::ZERO; a.n()];
    for limb in 0..a.size() {
        for (c, &digit) in coeffs.iter_mut().zip(a.at(col, limb)) {
            *c = (std::mem::take(c) << base2k) + IBig::from(digit);
        }
    }
    coeffs
}

/// The errors of the torus values `have`, integers of `have_bits` bits, against `want`, integers of `want_bits` bits,
/// at least as many, in units of `2^-k`.
fn torus_errors(have: &[IBig], have_bits: usize, want: &[IBig], want_bits: usize, k: usize) -> Vec<f64> {
    let modulus = IBig::ONE << want_bits;
    let half = IBig::ONE << (want_bits - 1);
    let unit = (k as f64 - want_bits as f64).exp2();
    have.iter()
        .zip(want)
        .map(|(h, w)| {
            let d = ((h.clone() << (want_bits - have_bits)) - w + &half).rem_euclid(&modulus);
            (IBig::from(d) - &half).to_f64().value() * unit
        })
        .collect()
}

/// Tensor products into a tensor narrower than the product, which the convolution window truncates, against the same
/// product into a tensor holding it whole, rounded at the narrow tensor's `k` on the host: every column of the
/// two-step product, of the square and of the prepared product, the cross columns included, lies within its one
/// rounding from the convolution window and its rounding at `k`, at limb
/// offsets whole and not and below one limb, at operand widths whole limbs and not, at two radices and across radices,
/// at ranks 1 and 2. The products relinearized at rank 1 and offsets of a limb or more, one-pass where it keeps the
/// two-step noise and through the tensor otherwise, decrypt to the whole product's phase within the model of the
/// relinearized product without operand error.
pub fn test_glwe_tensor_window_rounding<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWETensoring<BE, Rg>
        + GLWEPreparedTensoring<BE, Rg>
        + CnvPVecAlloc<BE>
        + CnvOps<BE, Rg>
        + GLWEEncryptSk<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWETensorDecrypt<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWESecretTensorFromGLWESecret<BE, Rg>
        + GLWESecretTensorPreparedFactory<BE, Rg>
        + GLWETensorKeyEncryptSk<BE, Rg>
        + GLWETensorKeyPreparedFactory<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let n: usize = module.n();
    let base2k: usize = params.base2k;
    for (ab_base2k, res_base2k) in [(base2k, base2k), (base2k - 5, base2k - 5), (base2k - 1, base2k - 2)] {
        for rank in 1_usize..=2 {
            for k in [6 * ab_base2k, 6 * ab_base2k - 5] {
                let size: usize = k.div_ceil(ab_base2k);
                let ab_infos = GLWELayout {
                    n: n.into(),
                    base2k: ab_base2k.into(),
                    k: k.into(),
                    rank: rank.into(),
                };
                let res_infos = GLWELayout {
                    base2k: res_base2k.into(),
                    ..ab_infos
                };
                // Every bit of the product, at any offset.
                let wide_infos = GLWELayout {
                    k: (2 * size * ab_base2k + res_base2k).into(),
                    ..res_infos
                };
                let tsk_infos = GLWETensorKeyLayout {
                    n: n.into(),
                    base2k: res_base2k.into(),
                    dnum: k.div_ceil(res_base2k).into(),
                    k_aux: (res_base2k + module.log_n()).into(),
                    rank: rank.into(),
                    k_digit: k_digit_of(res_base2k, Dsize(1)),
                };
                let relinearized = rank == 1 && ab_base2k == res_base2k;

                let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                    module
                        .glwe_encrypt_sk_tmp_bytes(&ab_infos)
                        .max(module.glwe_decrypt_tmp_bytes(&res_infos))
                        .max(module.glwe_tensor_decrypt_tmp_bytes(&wide_infos))
                        .max(module.glwe_secret_tensor_from_glwe_secret_tmp_bytes(rank.into()))
                        .max(module.glwe_tensor_key_encrypt_sk_tmp_bytes(&tsk_infos))
                        .max(module.glwe_tensor_key_prepare_tmp_bytes(&tsk_infos)),
                );
                let mut source_xs: Source = Source::new([6u8; 32]);
                let mut source_xe: Source = Source::new([7u8; 32]);
                let mut source_xa: Source = Source::new([8u8; 32]);

                let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc(rank.into());
                module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
                let mut sk_dft: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
                module.glwe_secret_prepare(&mut sk_dft, &sk);
                let mut sk_tensor: GLWESecretTensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_tensor_alloc(rank.into());
                module.glwe_secret_tensor_from_glwe_secret(&mut sk_tensor, &sk, &mut scratch_host_arena(&mut scratch));
                let mut sk_tensor_prep: GLWESecretTensorPrepared<BE::OwnedBuf, BE, Rg> =
                    module.glwe_secret_tensor_prepared_alloc(rank.into());
                module.glwe_secret_tensor_prepare(&mut sk_tensor_prep, &sk_tensor);
                let mut tsk: GLWETensorKey<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_key_alloc_from_infos(&tsk_infos);
                module.glwe_tensor_key_encrypt_sk(
                    &mut tsk,
                    &sk,
                    Noise::ENCRYPTION,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch_host_arena(&mut scratch),
                );
                let mut tsk_prep: GLWETensorKeyPrepared<BE::OwnedBuf, BE, Rg> =
                    module.glwe_tensor_key_prepared_alloc_from_infos(&tsk_infos);
                module.glwe_tensor_key_prepare(&mut tsk_prep, &tsk, &mut scratch.borrow());

                // Uniform masks: every limb of every column of the product is live.
                let pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&ab_infos);
                let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ab_infos);
                let mut b: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ab_infos);
                module.glwe_encrypt_sk(
                    &mut a,
                    &pt,
                    &sk_dft,
                    Noise::ENCRYPTION,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch.borrow(),
                );
                module.glwe_encrypt_sk(
                    &mut b,
                    &pt,
                    &sk_dft,
                    Noise::ENCRYPTION,
                    &mut source_xe,
                    &mut source_xa,
                    &mut scratch.borrow(),
                );
                let mut a_prep = module.cnv_pvec_left_alloc(n, rank + 1, size, PrepareHint::OneShot);
                glwe_left_operand_prepare(
                    module,
                    &mut a_prep,
                    &a,
                    k,
                    &mut poisoned_scratch::<BE>(glwe_left_operand_prepare_tmp_bytes(module, size, &a)).borrow(),
                );
                let mut b_prep = module.cnv_pvec_right_alloc(n, rank + 1, size, PrepareHint::Reuse);
                glwe_right_operand_prepare(
                    module,
                    &mut b_prep,
                    &b,
                    k,
                    &mut poisoned_scratch::<BE>(glwe_right_operand_prepare_tmp_bytes(module, size, &b)).borrow(),
                );

                let mut narrow: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&res_infos);
                let mut wide: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&wide_infos);
                let mut wide_square: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&wide_infos);
                let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&res_infos);
                let mut pt_have: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> =
                    module.glwe_plaintext_alloc_from_infos(&res_infos);
                let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> =
                    module.glwe_plaintext_alloc_from_infos(&wide_infos);
                let narrow_bits = narrow.size() * res_base2k;
                let apply_bytes = module.glwe_tensor_apply_tmp_bytes(&narrow, &a, &b);
                let prepared_bytes = module.glwe_tensor_apply_prepared_tmp_bytes(&narrow, size, size, ab_base2k.into());
                let square_bytes = module.glwe_tensor_square_apply_tmp_bytes(&narrow, &a);
                let wide_apply_bytes = module.glwe_tensor_apply_tmp_bytes(&wide, &a, &b);
                let wide_square_bytes = module.glwe_tensor_square_apply_tmp_bytes(&wide_square, &a);
                let wide_bits = wide.size() * res_base2k;

                for cnv_offset in [ab_base2k / 2, ab_base2k, ab_base2k + 3, 2 * ab_base2k - 1, 2 * ab_base2k] {
                    let case = format!("base2k {ab_base2k} -> {res_base2k}, rank {rank}, k {k}, offset {cnv_offset}");
                    module.glwe_tensor_apply(
                        cnv_offset,
                        &mut wide,
                        &a,
                        &b,
                        &mut poisoned_scratch::<BE>(wide_apply_bytes).borrow(),
                    );
                    module.glwe_tensor_square_apply(
                        cnv_offset,
                        &mut wide_square,
                        &a,
                        &mut poisoned_scratch::<BE>(wide_square_bytes).borrow(),
                    );

                    let check_columns = |have: &GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg>,
                                         want: &GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg>,
                                         path: &str| {
                        assert_canonical(have.data(), res_base2k, k);
                        for col in 0..have.data().cols() {
                            let errors = torus_errors(
                                &column_integers(have.data(), col, res_base2k),
                                narrow_bits,
                                &column_integers(want.data(), col, res_base2k),
                                wide_bits,
                                k,
                            );
                            let max = errors.iter().fold(0f64, |m, e| m.max(e.abs()));
                            assert!(
                                max <= tensor_column_ulps(k, narrow_bits),
                                "{path}, {case}, column {col}: {max} units of 2^-k from the whole product"
                            );
                        }
                    };

                    narrow.data_mut().raw_mut().fill(TENSOR_POISON);
                    module.glwe_tensor_apply(
                        cnv_offset,
                        &mut narrow,
                        &a,
                        &b,
                        &mut poisoned_scratch::<BE>(apply_bytes).borrow(),
                    );
                    check_columns(&narrow, &wide, "tensor product");
                    narrow.data_mut().raw_mut().fill(TENSOR_POISON);
                    module.glwe_tensor_apply_prepared(
                        cnv_offset,
                        &mut narrow,
                        &a_prep,
                        size,
                        &b_prep,
                        size,
                        ab_base2k.into(),
                        &mut poisoned_scratch::<BE>(prepared_bytes).borrow(),
                    );
                    check_columns(&narrow, &wide, "prepared tensor product");
                    narrow.data_mut().raw_mut().fill(TENSOR_POISON);
                    module.glwe_tensor_square_apply(
                        cnv_offset,
                        &mut narrow,
                        &a,
                        &mut poisoned_scratch::<BE>(square_bytes).borrow(),
                    );
                    check_columns(&narrow, &wide_square, "tensor square");

                    if !relinearized || cnv_offset < res_base2k {
                        continue;
                    }
                    // The model of the relinearized product, without operand error: the roundings and the key's.
                    let noise = tsk.noise().expect("a freshly encrypted tensor key records its noise");
                    let var_xs = noise.secret_distribution().coefficient_second_moment(n).unwrap();
                    let var_key_err_body = noise.body().variance_at(tsk.k());
                    let var_key_err_mask: f64 = noise.masks().iter().map(|mask| mask.variance_at(tsk.k())).sum();
                    let (cnv_offset_hi, cnv_offset_lo) = cnv_offset_to_limb_offset(cnv_offset, res_base2k);
                    let d2_size = normalize_input_limb_bound_with_offset(
                        prod_dft_size(size, size, cnv_offset_hi),
                        size,
                        res_base2k,
                        res_base2k,
                        cnv_offset_lo,
                    );
                    let (one_pass, two_step) = var_noise_glwe_mul_relinearize::<_, Rg>(
                        &tsk,
                        var_xs,
                        var_key_err_body,
                        var_key_err_mask,
                        0.0,
                        cnv_offset % res_base2k,
                        k,
                        false,
                        d2_size * res_base2k,
                        cnv_offset - cnv_offset % res_base2k + d2_size * res_base2k >= 2 * k,
                        k,
                    );
                    let noise_bound = 0.5 * one_pass.max(two_step).log2() + TENSOR_NOISE_MARGIN;
                    let mul_bytes =
                        module.glwe_mul_relinearize_tmp_bytes(&res_infos, size, size, TorusPrecision(k as u32), &tsk_infos);
                    for (path, want) in [("relinearized product", &wide), ("relinearized square", &wide_square)] {
                        if path == "relinearized square" {
                            module.glwe_square_relinearize(
                                cnv_offset,
                                &mut res,
                                TorusPrecision(k as u32),
                                &a,
                                &tsk_prep,
                                &mut poisoned_scratch::<BE>(mul_bytes).borrow(),
                            );
                        } else {
                            module.glwe_mul_relinearize(
                                cnv_offset,
                                &mut res,
                                TorusPrecision(k as u32),
                                &a,
                                &b,
                                &tsk_prep,
                                &mut poisoned_scratch::<BE>(mul_bytes).borrow(),
                            );
                        }
                        glwe_decrypt_checked(module, &res, &mut pt_have, &sk_dft, &mut scratch.borrow());
                        module.glwe_tensor_decrypt(want, &mut pt_want, &sk_dft, &sk_tensor_prep, &mut scratch.borrow());
                        let errors = torus_errors(
                            &column_integers(pt_have.data(), 0, res_base2k),
                            pt_have.size() * res_base2k,
                            &column_integers(pt_want.data(), 0, res_base2k),
                            pt_want.size() * res_base2k,
                            k,
                        );
                        let rms = (errors.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();
                        let noise_have = rms.log2() - k as f64;
                        assert!(
                            noise_have <= noise_bound,
                            "{path}, {case}: {noise_have} > {noise_bound} against the whole product"
                        );
                    }
                }
            }
        }
    }
}

/// A product whose convolution window lands on a midpoint of the result's last bit, with a tail below the window.
///
/// The limbs below the window are never computed, and the window is rounded with ties to even: the result is the
/// rounding of the window, which differs from the correct rounding of the whole product where the tail breaks the tie
/// against the even neighbour, and lies within half a unit of `2^-k` plus the tail of the whole product. Rank 1 with
/// zero masks, `b = 2^-base2k` and `cnv_offset = base2k`, so that the product's body is `a`'s body: a result of two
/// limbs, then a third limb of `-2^(base2k - 1)`, a tie, and a last limb of `-1`, `1` or `0` that the window drops.
/// The other columns are zero.
pub fn test_glwe_tensor_window_midpoint<BE: TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: HostDataMut,
    for<'a> BE::BufRef<'a>: HostDataRef,
    for<'a> BE::BufMut<'a>: HostDataMut,
    Module<BE>: GLWETensoring<BE, Rg> + GLWEPreparedTensoring<BE, Rg> + CnvPVecAlloc<BE> + CnvOps<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let n: usize = module.n();
    let base2k: usize = params.base2k;
    let res_size: usize = 2;
    let cnv_offset: usize = base2k;
    let window = |size: usize| {
        normalize_input_limb_bound_guarded(
            prod_dft_size(size, size, 1),
            res_size,
            base2k,
            base2k,
            0,
            cnv_product_terms::<Rg>(n, size, size),
        )
    };
    // Operands whose last limb lies past the window, with a limb to spare.
    let size: usize = (res_size + 2..64)
        .find(|&size| size >= window(size) + 2)
        .expect("a window narrower than the product");
    let k: usize = size * base2k;
    let ab_infos = GLWELayout {
        n: n.into(),
        base2k: base2k.into(),
        k: k.into(),
        rank: Rank(1),
    };
    let res_infos = GLWELayout {
        k: (res_size * base2k).into(),
        ..ab_infos
    };

    let half: i64 = 1 << (base2k - 1);
    let mut a: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ab_infos);
    let mut b: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ab_infos);
    b.data_mut().at_mut(0, 0)[0] = 1;
    // Per coefficient: the window's rounding, ties to even, and the correct rounding of the whole product.
    let mut window_want: Vec<IBig> = Vec::with_capacity(n);
    let mut exact_want: Vec<IBig> = Vec::with_capacity(n);
    for j in 0..n {
        let case = j % 5;
        let high = (j % 97) as i64 - 48;
        let last = 2 * ((j / 5) % 7) as i64 - 6 + i64::from(case == 2 || case == 3);
        let tail: i64 = [-1, 1, -1, 1, 0][case];
        let data = a.data_mut();
        data.at_mut(0, 0)[j] = high;
        data.at_mut(0, 1)[j] = last;
        data.at_mut(0, res_size)[j] = -half;
        data.at_mut(0, size - 1)[j] = tail;
        // `m - 1/2 + tail * 2^-((size - res_size) * base2k)` units of the result's last bit.
        let m = (IBig::from(high) << base2k) + IBig::from(last);
        let even = if last % 2 == 0 { m.clone() } else { m.clone() - 1 };
        exact_want.push(match tail {
            -1 => m.clone() - 1,
            1 => m.clone(),
            _ => even.clone(),
        });
        window_want.push(even);
    }
    assert!(
        window_want.iter().zip(&exact_want).any(|(w, e)| w != e),
        "no tie the tail breaks against the even neighbour"
    );
    let whole = column_integers(a.data(), 0, base2k);
    let res_bits = res_size * base2k;
    let modulus = IBig::ONE << res_bits;
    let wrap = |x: IBig| -> IBig {
        let x: IBig = x + (IBig::ONE << (res_bits - 1));
        IBig::from(x.rem_euclid(&modulus)) - (IBig::ONE << (res_bits - 1))
    };

    let mut a_prep = module.cnv_pvec_left_alloc(n, 2, size, PrepareHint::OneShot);
    glwe_left_operand_prepare(
        module,
        &mut a_prep,
        &a,
        k,
        &mut poisoned_scratch::<BE>(glwe_left_operand_prepare_tmp_bytes(module, size, &a)).borrow(),
    );
    let mut b_prep = module.cnv_pvec_right_alloc(n, 2, size, PrepareHint::Reuse);
    glwe_right_operand_prepare(
        module,
        &mut b_prep,
        &b,
        k,
        &mut poisoned_scratch::<BE>(glwe_right_operand_prepare_tmp_bytes(module, size, &b)).borrow(),
    );
    let mut res: GLWETensor<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_tensor_alloc_from_infos(&res_infos);
    let apply_bytes = module.glwe_tensor_apply_tmp_bytes(&res, &a, &b);
    let prepared_bytes = module.glwe_tensor_apply_prepared_tmp_bytes(&res, size, size, base2k.into());

    for path in ["tensor product", "prepared tensor product"] {
        res.data_mut().raw_mut().fill(TENSOR_POISON);
        if path == "tensor product" {
            module.glwe_tensor_apply(
                cnv_offset,
                &mut res,
                &a,
                &b,
                &mut poisoned_scratch::<BE>(apply_bytes).borrow(),
            );
        } else {
            module.glwe_tensor_apply_prepared(
                cnv_offset,
                &mut res,
                &a_prep,
                size,
                &b_prep,
                size,
                base2k.into(),
                &mut poisoned_scratch::<BE>(prepared_bytes).borrow(),
            );
        }
        assert_canonical(res.data(), base2k, res_bits);
        let have = column_integers(res.data(), 0, base2k);
        for (j, h) in have.iter().enumerate() {
            assert_eq!(
                wrap(h.clone() - &window_want[j]),
                IBig::ZERO,
                "{path}, base2k {base2k}, coefficient {j}: {h}, not the window's rounding {}",
                window_want[j]
            );
            // Within half a unit of the result's last bit and the tail, one unit of the operands' last bit.
            let excess: IBig = (h.clone() << (k - res_bits)) - &whole[j] + (IBig::ONE << (k - 1));
            let excess: IBig = IBig::from(excess.rem_euclid(&(IBig::ONE << k))) - (IBig::ONE << (k - 1));
            let bound: IBig = (IBig::ONE << (k - res_bits)) + 2;
            let twice: IBig = IBig::from(2) * &excess;
            assert!(
                -bound.clone() <= twice && twice <= bound,
                "{path}, base2k {base2k}, coefficient {j}: {excess} units of 2^-{k} from the whole product"
            );
        }
        for col in 1..res.data().cols() {
            assert!(
                (0..res_size).all(|limb| res.data().at(col, limb).iter().all(|&digit| digit == 0)),
                "{path}, base2k {base2k}: column {col} of a product of zero masks"
            );
        }
    }
}
