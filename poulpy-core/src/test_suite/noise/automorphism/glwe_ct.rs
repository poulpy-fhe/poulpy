use std::collections::HashMap;

use poulpy_hal::{
    api::{
        ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxAutomorphismAssign, VecZnxAutomorphismAssignTmpBytes,
        VecZnxFillUniformSource,
    },
    layouts::{Module, Ring, ScratchOwned, ZnxView, ZnxViewMut},
    source::Source,
    test_suite::TestParams,
    test_suite::vec_znx_backend_mut,
};

use crate::api::GLWESecretSampling;
use crate::layouts::prepared::GLWEAutomorphismKeyPreparedToBackendRef;
use crate::test_suite::noise::{assert_refuses_uncovered_input, glwe_noise_checked};
use crate::test_suite::poisoned_scratch;
use crate::{
    CoreError, GLWEAdd, GLWEAutomorphism, GLWEAutomorphismKeyEncryptSk, GLWEDecrypt, GLWEEncryptSk, GLWENegate, GLWENoise,
    GLWENormalize,
    api::{GLWEAutomorphismKeyPreparedFactory, GLWESecretPreparedFactory},
    encryption::DEFAULT_SIGMA_XE,
    layouts::{
        GGLWEInfos, GLWE, GLWEAlloc, GLWEAutomorphismKey, GLWEAutomorphismKeyAlloc, GLWEAutomorphismKeyLayout, GLWELayout,
        GLWEPlaintext, GLWEPlaintextAlloc, GLWESecret, GLWESecretAlloc, GLWEToBackendMut, GetAutomorphismKey, LWEInfos,
        TorusPrecision,
        prepared::{GLWEAutomorphismKeyPrepared, GLWESecretPrepared},
    },
    noise::GGLWENoiseModel,
};

pub fn test_glwe_automorphism<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(params: &TestParams, module: &Module<BE>)
where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWEAutomorphism<BE, Rg>
        + GLWEAutomorphismKeyEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyPreparedFactory<BE, Rg>
        + GLWENoise<BE, Rg>
        + VecZnxAutomorphismAssign<BE, Rg>
        + GLWENormalize<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let in_base2k: usize = base2k - 1;
    let key_base2k: usize = base2k;
    let out_base2k: usize = base2k - 2;
    let k_in: usize = 4 * in_base2k + 1;
    let max_dsize: usize = k_in.div_ceil(key_base2k);
    let p: i64 = -5;
    for rank in 1_usize..3 {
        for dsize in 1..max_dsize + 1 {
            let k_out: usize = k_in + key_base2k * dsize; // Better capture noise.

            let n: usize = module.n();
            let dnum: usize = k_in.div_ceil(key_base2k * dsize);

            let ct_in_infos = GLWELayout {
                n: n.into(),
                base2k: in_base2k.into(),
                k: k_in.into(),
                rank: rank.into(),
            };

            let ct_out_infos: GLWELayout = GLWELayout {
                n: n.into(),
                base2k: out_base2k.into(),
                k: k_out.into(),
                rank: rank.into(),
            };

            let autokey_infos = GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: key_base2k.into(),
                dnum: dnum.into(),
                k_aux: (dsize * key_base2k + module.log_n()).into(),
                rank: rank.into(),
                k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
            };

            let mut autokey: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.glwe_automorphism_key_alloc_from_infos(&autokey_infos);
            let mut ct_in: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ct_in_infos);
            let mut ct_out: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ct_out_infos);
            let mut pt_in: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&ct_in_infos);
            let mut pt_out: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&ct_out_infos);

            let mut source_xs: Source = module.source([0u8; 32]);
            let mut source_xe: Source = module.source([0u8; 32]);
            let mut source_xa: Source = module.source([0u8; 32]);

            module.vec_znx_fill_uniform_source(
                1,
                in_base2k,
                pt_in.k().as_usize(),
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_in.data),
                0,
                &mut source_xa,
            );

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                (module).glwe_automorphism_key_encrypt_sk_tmp_bytes(&autokey)
                    | (module).glwe_decrypt_tmp_bytes(&ct_out)
                    | (module).glwe_encrypt_sk_tmp_bytes(&ct_in)
                    | module.glwe_automorphism_key_prepare_tmp_bytes(&autokey_infos)
                    | module.glwe_noise_tmp_bytes(&ct_out),
            );

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&ct_out);
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

            let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
            module.glwe_secret_prepare(&mut sk_prepared, &sk);

            module.glwe_automorphism_key_encrypt_sk(
                &mut autokey,
                p,
                &sk,
                &mut source_xe,
                &mut source_xa,
                &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
            );

            module.glwe_encrypt_sk(
                &mut ct_in,
                &pt_in,
                &sk_prepared,
                &mut source_xe,
                &mut source_xa,
                &mut scratch.borrow(),
            );

            let mut autokey_prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg> =
                module.glwe_automorphism_key_prepared_alloc_from_infos(&autokey_infos);
            module.glwe_automorphism_key_prepare(&mut autokey_prepared, &autokey, &mut scratch.borrow());

            let automorphism_bytes = module.glwe_automorphism_tmp_bytes(&ct_out, &ct_in, &autokey);
            module.glwe_automorphism(
                &mut ct_out,
                &ct_in,
                &autokey_prepared.to_backend_ref(),
                &mut poisoned_scratch::<BE>(automorphism_bytes).borrow(),
            );

            let max_noise: f64 = autokey_infos.log2_std_noise_keyswitch(
                &ct_out_infos,
                &ct_in_infos,
                0.5,
                0.5,
                DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                0f64,
            );

            module.glwe_normalize(&mut pt_out, &pt_in, &mut scratch.borrow());
            module.vec_znx_automorphism_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_out.data),
                0,
                &mut scratch.borrow(),
            );

            assert!(
                glwe_noise_checked(module, &ct_out, &pt_out, &sk_prepared, &mut scratch.borrow())
                    .std()
                    .log2()
                    <= max_noise + 1.0
            );

            let wide: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&GLWELayout {
                k: TorusPrecision(autokey_infos.gglwe_layout().max_input_k().0 + 1),
                ..ct_in_infos
            });
            assert_refuses_uncovered_input("glwe_automorphism took an input one bit past its key", || {
                module.glwe_automorphism(&mut ct_out, &wide, &autokey_prepared.to_backend_ref(), &mut scratch.borrow())
            });
        }
    }
}

/// The six accumulating automorphisms decrypt to `phi(m) + m`, `phi(m) - m` or `m - phi(m)`, for `m` the phase of the
/// operand, within the noise of one key switch: at the radix of the key and at another, on a fresh ciphertext and on its
/// negation, whose digits include `+2^(base2k - 1)`.
pub fn test_glwe_automorphism_accumulate<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWEAutomorphism<BE, Rg>
        + GLWEAutomorphismKeyEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyPreparedFactory<BE, Rg>
        + GLWENoise<BE, Rg>
        + GLWENegate<BE, Rg>
        + VecZnxAutomorphismAssign<BE, Rg>
        + GLWENormalize<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let key_base2k: usize = params.base2k;
    let n: usize = module.n();
    for (rank, dsize, in_base2k, p) in itertools::iproduct!(1_usize..3, 1_usize..3, [key_base2k, key_base2k - 1], [-5i64, 5]) {
        let k_in: usize = 3 * in_base2k + 1;
        let in_infos = GLWELayout {
            n: n.into(),
            base2k: in_base2k.into(),
            k: k_in.into(),
            rank: rank.into(),
        };
        let out_infos = GLWELayout {
            k: (k_in + key_base2k * dsize).into(),
            ..in_infos
        };
        let key_infos = GLWEAutomorphismKeyLayout {
            n: n.into(),
            base2k: key_base2k.into(),
            dnum: k_in.div_ceil(key_base2k * dsize).into(),
            k_aux: (dsize * key_base2k + module.log_n()).into(),
            rank: rank.into(),
            k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
        };

        let mut source_xs: Source = module.source([1u8; 32]);
        let mut source_xe: Source = module.source([2u8; 32]);
        let mut source_xa: Source = module.source([3u8; 32]);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            module
                .glwe_automorphism_key_encrypt_sk_tmp_bytes(&key_infos)
                .max(module.glwe_automorphism_key_prepare_tmp_bytes(&key_infos))
                .max(module.glwe_encrypt_sk_tmp_bytes(&in_infos))
                .max(module.glwe_decrypt_tmp_bytes(&in_infos))
                .max(module.vec_znx_automorphism_assign_tmp_bytes())
                .max(module.glwe_normalize_tmp_bytes())
                .max(module.glwe_noise_tmp_bytes(&out_infos)),
        );

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&in_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut sk_prepared, &sk);

        let mut key: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
            module.glwe_automorphism_key_alloc_from_infos(&key_infos);
        module.glwe_automorphism_key_encrypt_sk(
            &mut key,
            p,
            &sk,
            &mut source_xe,
            &mut source_xa,
            &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
        );
        let mut key_prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg> =
            module.glwe_automorphism_key_prepared_alloc_from_infos(&key_infos);
        module.glwe_automorphism_key_prepare(&mut key_prepared, &key, &mut scratch.borrow());
        let key_ref = &key_prepared.to_backend_ref();

        let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&in_infos);
        module.vec_znx_fill_uniform_source(
            1,
            in_base2k,
            k_in,
            &mut vec_znx_backend_mut::<BE, Rg>(&mut pt.data),
            0,
            &mut source_xa,
        );
        let mut fresh: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&in_infos);
        module.glwe_encrypt_sk(
            &mut fresh,
            &pt,
            &sk_prepared,
            &mut source_xe,
            &mut source_xa,
            &mut scratch.borrow(),
        );
        let mut negated: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&in_infos);
        module.glwe_negate(&mut negated, &fresh);
        let half = 1i64 << (in_base2k - 1);
        assert!(
            negated.is_canonical() && (0..negated.data.size()).any(|limb| negated.data.at(1, limb).contains(&half)),
            "the negation holds no digit 2^(base2k - 1)"
        );

        for (input, a) in [("fresh", &fresh), ("negated", &negated)] {
            // The phase of `a`, exact at its precision, and its automorphism.
            module.glwe_decrypt(a, &mut pt, &sk_prepared, &mut scratch.borrow());
            let mut pt_phi: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&in_infos);
            for limb in 0..pt.data.size() {
                pt_phi.data.at_mut(0, limb).copy_from_slice(pt.data.at(0, limb));
            }
            module.vec_znx_automorphism_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_phi.data),
                0,
                &mut scratch.borrow(),
            );

            // The result decrypts to `sign_a * m + sign_phi * phi(m)`.
            macro_rules! check {
                ($method:ident, $assign:tt, $sign_a:expr, $sign_phi:expr) => {{
                    let res_infos = if $assign { in_infos } else { out_infos };
                    let mut res: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&res_infos);
                    let bytes = module.glwe_automorphism_tmp_bytes(&res_infos, &in_infos, &key_infos);
                    check!(@call $method, $assign, res, bytes);

                    let mut sum: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&in_infos);
                    for limb in 0..sum.data.size() {
                        let terms = pt.data.at(0, limb).iter().zip(pt_phi.data.at(0, limb));
                        let digits = sum.data.at_mut(0, limb).iter_mut().zip(terms);
                        digits.for_each(|(x, (m, phi))| *x = $sign_a * m + $sign_phi * phi);
                    }
                    let mut want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&res_infos);
                    module.glwe_normalize(&mut want, &sum, &mut scratch.borrow());

                    let var_key = DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE;
                    let var_switch = key_infos.var_noise_keyswitch(&res_infos, &in_infos, 0.5, 0.5, 0.0, var_key, var_key);
                    // The final rounding of each column, that of the mask folded by the secret.
                    let var_round = (1.0 + (rank * n) as f64 * 0.5) / 12.0 * (-2.0 * res_infos.k.as_usize() as f64).exp2();
                    let noise_max = 0.5 * (var_switch + var_round).log2() + 1.0;
                    let noise_have = glwe_noise_checked(module, &res, &want, &sk_prepared, &mut scratch.borrow())
                        .std()
                        .log2();
                    assert!(
                        noise_have <= noise_max,
                        "{} of a {input} ciphertext: rank={rank} dsize={dsize} in_base2k={in_base2k} p={p}: noise_have {noise_have} > noise_max {noise_max}",
                        stringify!($method)
                    );
                }};
                (@call $method:ident, false, $res:ident, $bytes:ident) => {
                    module.$method(&mut $res, a, key_ref, &mut poisoned_scratch::<BE>($bytes).borrow())
                };
                (@call $method:ident, true, $res:ident, $bytes:ident) => {
                    for col in 0..rank + 1 {
                        for limb in 0..a.data.size() {
                            $res.data.at_mut(col, limb).copy_from_slice(a.data.at(col, limb));
                        }
                    }
                    GLWEToBackendMut::<BE, Rg>::set_canonical(&mut $res, a.is_canonical());
                    module.$method(&mut $res, key_ref, &mut poisoned_scratch::<BE>($bytes).borrow())
                };
            }
            check!(glwe_automorphism_add, false, 1, 1);
            check!(glwe_automorphism_sub, false, -1, 1);
            check!(glwe_automorphism_sub_negate, false, 1, -1);
            check!(glwe_automorphism_add_assign, true, 1, 1);
            check!(glwe_automorphism_sub_assign, true, -1, 1);
            check!(glwe_automorphism_sub_negate_assign, true, 1, -1);
        }
    }
}

/// `glwe_automorphism_many` writes, output by output, the bits `glwe_automorphism` writes for the same input and key:
/// keys at the input's radix in two digit layouts, whose decompositions are shared, and a key at another radix, on an
/// input that is canonical and on the flag-clear sum of two ciphertexts.
pub fn test_glwe_automorphism_many<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + GLWEAutomorphism<BE, Rg>
        + GLWEAutomorphismKeyEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyPreparedFactory<BE, Rg>
        + GLWEAdd<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let k_in: usize = 4 * base2k + 1;
    let n: usize = module.n();
    // Galois element, key radix and digit width: two whole-limb layouts sharing one decomposition, one off the limbs,
    // and one at another radix.
    let shapes: [(i64, usize, usize); 4] = [
        (5, base2k, base2k),
        (25, base2k, 2 * base2k),
        (-5, base2k, base2k + 3),
        (125, base2k - 1, base2k - 1),
    ];
    for rank in 1_usize..3 {
        let ct_in_infos = GLWELayout {
            n: n.into(),
            base2k: base2k.into(),
            k: k_in.into(),
            rank: rank.into(),
        };
        let ct_out_infos = GLWELayout {
            n: n.into(),
            base2k: (base2k - 1).into(),
            k: (k_in + base2k).into(),
            rank: rank.into(),
        };
        let key_layouts: Vec<GLWEAutomorphismKeyLayout> = shapes
            .iter()
            .map(|&(_, key_base2k, k_digit)| GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: key_base2k.into(),
                dnum: k_in.div_ceil(k_digit).into(),
                k_aux: (k_digit + module.log_n()).into(),
                rank: rank.into(),
                k_digit: k_digit.into(),
            })
            .collect();

        let mut source_xs: Source = module.source([1u8; 32]);
        let mut source_xe: Source = module.source([2u8; 32]);
        let mut source_xa: Source = module.source([3u8; 32]);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
            key_layouts
                .iter()
                .map(|layout| {
                    module.glwe_automorphism_key_encrypt_sk_tmp_bytes(layout)
                        | module.glwe_automorphism_key_prepare_tmp_bytes(layout)
                })
                .fold(module.glwe_encrypt_sk_tmp_bytes(&ct_in_infos), |a, b| a | b),
        );

        let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&ct_in_infos);
        module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);
        let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
        module.glwe_secret_prepare(&mut sk_prepared, &sk);

        let keys: Vec<GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg>> = shapes
            .iter()
            .zip(&key_layouts)
            .map(|(&(p, _, _), layout)| {
                let mut key: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                    module.glwe_automorphism_key_alloc_from_infos(layout);
                module.glwe_automorphism_key_encrypt_sk(
                    &mut key,
                    p,
                    &sk,
                    &mut source_xe,
                    &mut source_xa,
                    &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
                );
                let mut prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg> =
                    module.glwe_automorphism_key_prepared_alloc_from_infos(layout);
                module.glwe_automorphism_key_prepare(&mut prepared, &key, &mut scratch.borrow());
                prepared
            })
            .collect();
        let key_views: Vec<_> = keys.iter().map(|key| key.to_backend_ref()).collect();
        let rotations = HashMap::from([(5, &key_views[0]), (25, &key_views[1])]);
        let direct = HashMap::from([(5, &key_views[0]), (25, &key_views[1]), (125, &key_views[3])]);
        let resolve =
            |p, keys| GetAutomorphismKey::<BE, Rg>::rotation_keys(keys, p, n.into(), k_in.into(), base2k.into()).unwrap();
        assert!(resolve(1, &rotations).is_empty());
        let chain = resolve(125, &rotations);
        assert_eq!(chain.iter().map(|key| key.p).collect::<Vec<_>>(), [5, 25]);
        let key = resolve(125, &direct);
        assert_eq!(key.len(), 1);
        assert_eq!(key[0].p, 125);

        let max_input_k: u32 = key_views[1].gglwe_layout().max_input_k().into();
        let k = max_input_k + 1;
        assert_eq!(
            rotations.rotation_keys(125, n.into(), k_in.into(), k.into()).err(),
            Some(CoreError::RotationKeyLookup {
                step: Some(2),
                k,
                source: Box::new(CoreError::GGLWEKeyTooNarrow {
                    op: "get_automorphism_key",
                    k,
                    max_input_k,
                }),
            })
        );
        let missing = HashMap::from([(5, &key_views[0])]);
        assert_eq!(
            missing.rotation_keys(125, n.into(), k_in.into(), k.into()).err(),
            Some(CoreError::RotationKeyLookup {
                step: None,
                k: k_in as u32,
                source: Box::new(CoreError::MissingAutomorphismKey { p: 125 }),
            })
        );

        let key_refs: Vec<_> = key_views.iter().collect();

        let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&ct_in_infos);
        let mut cts: Vec<GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>> = Vec::new();
        for _ in 0..2 {
            module.vec_znx_fill_uniform_source(
                1,
                base2k,
                k_in,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt.data),
                0,
                &mut source_xa,
            );
            let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ct_in_infos);
            module.glwe_encrypt_sk(
                &mut ct,
                &pt,
                &sk_prepared,
                &mut source_xe,
                &mut source_xa,
                &mut scratch.borrow(),
            );
            cts.push(ct);
        }
        let mut sum: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ct_in_infos);
        module.glwe_add_into(&mut sum, &cts[0], &cts[1]);
        assert!(!sum.is_canonical(), "the sum of two ciphertexts is expected flag-clear");

        for a in [&cts[0], &sum] {
            let want: Vec<GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>> = key_refs
                .iter()
                .map(|key| {
                    let mut want: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ct_out_infos);
                    let bytes = module.glwe_automorphism_tmp_bytes(&want, a, *key);
                    module.glwe_automorphism(&mut want, a, key, &mut poisoned_scratch::<BE>(bytes).borrow());
                    want
                })
                .collect();
            let mut got: Vec<GLWE<BE::OwnedBuf, BE::ZnxWord, Rg>> = (0..key_refs.len())
                .map(|_| module.glwe_alloc_from_infos(&ct_out_infos))
                .collect();
            let bytes = key_layouts
                .iter()
                .map(|layout| module.glwe_automorphism_many_tmp_bytes(&ct_out_infos, a, layout))
                .max()
                .unwrap();
            let mut got_refs: Vec<_> = got.iter_mut().collect();
            module.glwe_automorphism_many(&mut got_refs, a, &key_refs, &mut poisoned_scratch::<BE>(bytes).borrow());
            for (t, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(
                    got == want,
                    "rank {rank}, key {t}: glwe_automorphism_many differs from glwe_automorphism"
                );
            }

            let mut short: Vec<_> = got.iter_mut().take(1).collect();
            let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                module.glwe_automorphism_many(&mut short, a, &key_refs, &mut scratch.borrow())
            }))
            .expect_err("glwe_automorphism_many took fewer outputs than keys");
            let message = crate::test_suite::decryption::panic_message(&*err);
            assert!(
                message.contains("res and keys differ in length"),
                "glwe_automorphism_many panicked with {message:?}"
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn test_glwe_automorphism_assign<BE: crate::test_suite::noise::TestBackend<Rg>, Rg: Ring>(
    params: &TestParams,
    module: &Module<BE>,
) where
    BE::OwnedBuf: poulpy_hal::layouts::HostDataMut,
    for<'a> BE::BufRef<'a>: poulpy_hal::layouts::HostDataRef,
    for<'a> BE::BufMut<'a>: poulpy_hal::layouts::HostDataMut,
    Module<BE>: GLWEEncryptSk<BE, Rg>
        + GLWESecretPreparedFactory<BE, Rg>
        + VecZnxFillUniformSource<BE, Rg>
        + GLWEDecrypt<BE, Rg>
        + GLWEAutomorphism<BE, Rg>
        + GLWEAutomorphismKeyEncryptSk<BE, Rg>
        + GLWEAutomorphismKeyPreparedFactory<BE, Rg>
        + GLWENoise<BE, Rg>
        + VecZnxAutomorphismAssign<BE, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let base2k: usize = params.base2k;
    let out_base2k: usize = base2k - 1;
    let key_base2k: usize = base2k;
    let k_out: usize = 4 * out_base2k + 1;
    let max_dsize: usize = k_out.div_ceil(key_base2k);

    let p: i64 = -5;
    for rank in 1_usize..3 {
        for dsize in 1..max_dsize + 1 {
            let n: usize = module.n();
            let dnum: usize = k_out.div_ceil(key_base2k * dsize);

            let ct_out_infos = GLWELayout {
                n: n.into(),
                base2k: out_base2k.into(),
                k: k_out.into(),
                rank: rank.into(),
            };

            let autokey_infos = GLWEAutomorphismKeyLayout {
                n: n.into(),
                base2k: key_base2k.into(),
                dnum: dnum.into(),
                k_aux: (dsize * key_base2k + module.log_n()).into(),
                rank: rank.into(),
                k_digit: crate::layouts::k_digit_of(key_base2k, dsize),
            };

            let mut autokey: GLWEAutomorphismKey<BE::OwnedBuf, BE::ZnxWord, Rg> =
                module.glwe_automorphism_key_alloc_from_infos(&autokey_infos);
            let mut ct: GLWE<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_alloc_from_infos(&ct_out_infos);
            let mut pt_want: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_plaintext_alloc_from_infos(&ct_out_infos);

            let mut source_xs: Source = module.source([0u8; 32]);
            let mut source_xe: Source = module.source([0u8; 32]);
            let mut source_xa: Source = module.source([0u8; 32]);

            module.vec_znx_fill_uniform_source(
                1,
                out_base2k,
                pt_want.k().as_usize(),
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_want.data),
                0,
                &mut source_xa,
            );

            let mut scratch: ScratchOwned<BE> = ScratchOwned::alloc(
                (module).glwe_automorphism_key_encrypt_sk_tmp_bytes(&autokey)
                    | (module).glwe_decrypt_tmp_bytes(&ct)
                    | (module).glwe_encrypt_sk_tmp_bytes(&ct)
                    | module.glwe_automorphism_key_prepare_tmp_bytes(&autokey)
                    | module.glwe_noise_tmp_bytes(&ct),
            );

            let mut sk: GLWESecret<BE::OwnedBuf, BE::ZnxWord, Rg> = module.glwe_secret_alloc_from_infos(&ct);
            module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

            let mut sk_prepared: GLWESecretPrepared<BE::OwnedBuf, BE, Rg> = module.glwe_secret_prepared_alloc_from_infos(&sk);
            module.glwe_secret_prepare(&mut sk_prepared, &sk);

            module.glwe_automorphism_key_encrypt_sk(
                &mut autokey,
                p,
                &sk,
                &mut source_xe,
                &mut source_xa,
                &mut crate::test_suite::noise::scratch_host_arena(&mut scratch),
            );

            module.glwe_encrypt_sk(
                &mut ct,
                &pt_want,
                &sk_prepared,
                &mut source_xe,
                &mut source_xa,
                &mut scratch.borrow(),
            );

            let mut autokey_prepared: GLWEAutomorphismKeyPrepared<BE::OwnedBuf, BE, Rg> =
                module.glwe_automorphism_key_prepared_alloc_from_infos(&autokey);
            module.glwe_automorphism_key_prepare(&mut autokey_prepared, &autokey, &mut scratch.borrow());

            let automorphism_bytes = module.glwe_automorphism_tmp_bytes(&ct, &ct, &autokey);
            module.glwe_automorphism_assign(
                &mut ct,
                &autokey_prepared.to_backend_ref(),
                &mut poisoned_scratch::<BE>(automorphism_bytes).borrow(),
            );

            let max_noise: f64 = autokey_infos.log2_std_noise_keyswitch(
                &ct_out_infos,
                &ct_out_infos,
                0.5,
                0.5,
                DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                DEFAULT_SIGMA_XE * DEFAULT_SIGMA_XE,
                0f64,
            );

            module.vec_znx_automorphism_assign(
                1,
                p,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut pt_want.data),
                0,
                &mut scratch.borrow(),
            );

            assert!(
                glwe_noise_checked(module, &ct, &pt_want, &sk_prepared, &mut scratch.borrow())
                    .std()
                    .log2()
                    <= max_noise + 1.0
            )
        }
    }
}
