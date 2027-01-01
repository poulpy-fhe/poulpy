use poulpy_hal::AlignedBuf;
use poulpy_hal::api::ModuleSource;
use poulpy_hal::{
    api::{ModuleN, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{Backend, HostDataMut, HostDataRef, ScratchOwned, ZnxView, ZnxViewMut},
    source::Source,
};

use crate::{
    api::{
        BlindRotationExecute, BlindRotationKeyEncryptSk, BlindRotationKeyPreparedFactory, BlindRotationModSwitch,
        LookupTableFactory,
    },
    bootstrapping::BlindRotationAlgo,
    layouts::{
        BlindRotationKey, BlindRotationKeyLayout, BlindRotationKeyPrepared, LookUpTableLayout, LookUpTableRotationDirection,
        LookupTable,
    },
    test_suite::parity::{assert_short_scratch_panics, snapshot_glwe},
};

use poulpy_core::api::{GLWESecretSampling, LWESecretSampling};
use poulpy_core::layouts::GGSWAlloc;
use poulpy_core::test_suite::noise::glwe_decrypt_checked;
use poulpy_core::test_suite::with_scratch;
use poulpy_core::{
    Distribution, GLWEDecrypt, GetDistributionMut, LWEEncryptSk,
    api::{GGSWPreparedFactory, GLWESecretPreparedFactory},
    layouts::{
        GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWESecret, GLWESecretAlloc, LWE, LWEAlloc, LWEInfos,
        LWELayout, LWEPlaintext, LWEPlaintextAlloc, LWESecret, LWESecretAlloc, ModuleCoreAlloc, prepared::GLWESecretPrepared,
    },
};

pub fn test_blind_rotation<BRA: BlindRotationAlgo, M, BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    module: &M,
    n_lwe: usize,
    block_size: usize,
    extension_factor: usize,
) -> GLWE<AlignedBuf, i64>
where
    M: GGSWAlloc
        + ModuleN
        + ModuleSource
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEAlloc
        + GLWEPlaintextAlloc
        + GLWESecretAlloc
        + LWEAlloc
        + LWEPlaintextAlloc
        + LWESecretAlloc
        + BlindRotationKeyEncryptSk<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + GGSWPreparedFactory<BE>
        + BlindRotationExecute<BRA, BE>
        + BlindRotationModSwitch<BE>
        + LookupTableFactory<BE::OwnedBuf, BE::ZnxWord>
        + GLWESecretPreparedFactory<BE>
        + GLWEDecrypt<BE>
        + LWEEncryptSk<BE>
        + GLWESecretSampling<BE>
        + LWESecretSampling<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufMut<'a>: HostDataMut + AsMut<[u8]> + AsRef<[u8]> + Sync,
    for<'a> BE::OwnedBuf: HostDataRef,
    for<'a> BE::BufRef<'a>: HostDataRef,
{
    let n_glwe: usize = module.n();
    let base2k: usize = 19;
    let k_lwe: usize = 24;
    let rows_brk: usize = 2; // Ensures first limb is noise-free.
    let k_lut: usize = base2k;
    let k_res: usize = 2 * base2k;
    let rank: usize = 1;

    let log_message_modulus: usize = 4;

    let message_modulus: usize = 1 << log_message_modulus;

    let mut source_xs: Source = module.source([2u8; 32]);
    let mut source_xe: Source = module.source([2u8; 32]);
    let mut source_xa: Source = module.source([1u8; 32]);

    let brk_infos = BlindRotationKeyLayout {
        n_glwe: n_glwe.into(),
        n_lwe: n_lwe.into(),
        base2k: base2k.into(),
        dnum: rows_brk.into(),
        k_aux: (base2k + n_glwe.ilog2() as usize).into(),
        rank: rank.into(),
    };

    let glwe_infos = GLWELayout {
        n: n_glwe.into(),
        base2k: base2k.into(),
        k: k_res.into(),
        rank: rank.into(),
    };

    let lwe_infos = LWELayout {
        n: n_lwe.into(),
        k: k_lwe.into(),
        base2k: base2k.into(),
    };

    // Setup: key encryption and preparation, the input encryption and the decryption check.
    let mut scratch: ScratchOwned<BE> = ScratchOwned::<BE>::alloc(
        BlindRotationKey::encrypt_sk_tmp_bytes(module, &brk_infos)
            .max(BlindRotationKeyPrepared::<BE::OwnedBuf, BRA, BE>::prepare_tmp_bytes(
                module, &brk_infos,
            ))
            .max(module.lwe_encrypt_sk_tmp_bytes(&lwe_infos))
            .max(module.glwe_decrypt_tmp_bytes(&glwe_infos)),
    );

    let mut sk_glwe: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc_from_infos(&glwe_infos);
    module.glwe_secret_fill_ternary_prob(&mut sk_glwe, 0.5, &mut source_xs);
    let mut sk_glwe_dft: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc_from_infos(&glwe_infos);
    module.glwe_secret_prepare(&mut sk_glwe_dft, &sk_glwe);

    let mut sk_lwe: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(n_lwe.into());
    module.lwe_secret_fill_binary_block(&mut sk_lwe, block_size, &mut source_xs);

    let mut brk: BlindRotationKey<BE::OwnedBuf, BRA, BE::ZnxWord> =
        BlindRotationKey::<AlignedBuf, BRA, i64>::alloc(module, &brk_infos);

    module.blind_rotation_key_encrypt_sk(
        &mut brk,
        &sk_lwe,
        &sk_glwe_dft,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    let mut lwe: LWE<AlignedBuf, i64> = module.lwe_alloc_from_infos(&lwe_infos);

    let mut pt_lwe: LWEPlaintext<AlignedBuf, i64> = module.lwe_plaintext_alloc_from_infos(&lwe_infos);

    let x: i64 = 15 % (message_modulus as i64);

    pt_lwe.encode_i64(x, (log_message_modulus + 1).into());

    module.lwe_encrypt_sk(
        &mut lwe,
        &pt_lwe,
        &sk_lwe,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    let f = |x: i64| -> i64 { 2 * x + 1 };

    let mut f_vec: Vec<i64> = vec![0i64; message_modulus];
    f_vec.iter_mut().enumerate().for_each(|(i, x)| *x = f(i as i64));

    let lut_infos = LookUpTableLayout {
        n: module.n().into(),
        extension_factor,
        k: k_lut.into(),
        base2k: base2k.into(),
    };

    let mut lut: LookupTable<BE::OwnedBuf, BE::ZnxWord> = LookupTable::alloc(module, &lut_infos);
    lut.set(module, log_message_modulus + 1, &f_vec);

    let mut res: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&glwe_infos);

    let mut brk_prepared: BlindRotationKeyPrepared<BE::OwnedBuf, BRA, BE> = BlindRotationKeyPrepared::alloc(module, &brk);
    brk_prepared.prepare(module, &brk, &mut scratch.borrow());

    let execute_bytes =
        BlindRotationKeyPrepared::execute_tmp_bytes(module, block_size, extension_factor, &glwe_infos, &brk_infos);
    let before = snapshot_glwe::<BE, _>(&res);
    assert_short_scratch_panics::<BE, _>(execute_bytes, "blind_rotation_execute: insufficient scratch", |s| {
        brk_prepared.execute(module, &mut res, &lwe, &lut, s)
    });
    assert_eq!(before, snapshot_glwe::<BE, _>(&res));
    with_scratch::<BE, _>(execute_bytes, |s| brk_prepared.execute(module, &mut res, &lwe, &lut, s));

    let mut pt_have: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&glwe_infos);

    glwe_decrypt_checked(module, &res, &mut pt_have, &sk_glwe_dft, &mut scratch.borrow());

    let mut lwe_2n: Vec<i64> = vec![0i64; (lwe.n() + 1).into()]; // TODO: from scratch space

    module.blind_rotation_mod_switch(2 * lut.domain_size(), lut.rotation_direction(), &mut lwe_2n, &lwe);

    let pt_want: i64 =
        (lwe_2n[0] + lwe_2n[1..].iter().zip(sk_lwe.raw()).map(|(x, y)| x * y).sum::<i64>()) & (2 * lut.domain_size() - 1) as i64;

    lut.rotate(module, pt_want);

    // First limb should be exactly equal (test are parameterized such that the noise does not reach
    // the first limb)
    assert_eq!(pt_have.data().at(0, 0), lut.data[0].data().at(0, 0));

    // Verify that it effectively compute f(x)
    let mut have: i64 = pt_have.decode_coeff_i64((log_message_modulus + 1).into(), 0);

    // Get positive representative and assert equality
    have = (have + message_modulus as i64) % (message_modulus as i64);

    assert_eq!(have, f(x) % (message_modulus as i64));

    res
}

/// Rotate a dense interleaved polynomial in `Z[X]/(X^(n * extension_factor) + 1)`.
pub fn test_blind_rotation_extended_digits<BRA: BlindRotationAlgo, M, BE: Backend<OwnedBuf = AlignedBuf, ZnxWord = i64>>(
    module: &M,
) where
    M: ModuleSource
        + GGSWAlloc
        + ModuleN
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEAlloc
        + GLWEPlaintextAlloc
        + GLWESecretAlloc
        + LWEAlloc
        + LWESecretAlloc
        + BlindRotationKeyEncryptSk<BRA, BE>
        + BlindRotationKeyPreparedFactory<BRA, BE>
        + GGSWPreparedFactory<BE>
        + BlindRotationExecute<BRA, BE>
        + LookupTableFactory<BE::OwnedBuf, BE::ZnxWord>
        + GLWESecretPreparedFactory<BE>
        + GLWEDecrypt<BE>
        + GLWESecretSampling<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    BE::OwnedBuf: HostDataRef + HostDataMut,
    for<'a> BE::BufMut<'a>: HostDataMut + AsMut<[u8]> + AsRef<[u8]> + Sync,
    for<'a> BE::OwnedBuf: HostDataRef,
    for<'a> BE::BufRef<'a>: HostDataRef,
{
    let n_glwe: usize = module.n();
    let base2k: usize = 19;
    let n_lwe: usize = 4;
    let block_size = 2;
    let rows_brk: usize = 2; // Ensures first limb is noise-free.
    let k_lut: usize = base2k;
    let k_res: usize = 2 * base2k;
    let rank: usize = 1;

    let mut source_xs: Source = module.source([2u8; 32]);
    let mut source_xe: Source = module.source([3u8; 32]);
    let mut source_xa: Source = module.source([1u8; 32]);

    let brk_infos = BlindRotationKeyLayout {
        n_glwe: n_glwe.into(),
        n_lwe: n_lwe.into(),
        base2k: base2k.into(),
        dnum: rows_brk.into(),
        k_aux: (base2k + n_glwe.ilog2() as usize).into(),
        rank: rank.into(),
    };

    let glwe_infos = GLWELayout {
        n: n_glwe.into(),
        base2k: base2k.into(),
        k: k_res.into(),
        rank: rank.into(),
    };

    let lwe_infos = LWELayout {
        n: n_lwe.into(),
        k: base2k.into(),
        base2k: base2k.into(),
    };

    let mut scratch: ScratchOwned<BE> = ScratchOwned::<BE>::alloc(
        BlindRotationKey::encrypt_sk_tmp_bytes(module, &brk_infos)
            .max(BlindRotationKeyPrepared::<BE::OwnedBuf, BRA, BE>::prepare_tmp_bytes(
                module, &brk_infos,
            ))
            .max(module.glwe_decrypt_tmp_bytes(&glwe_infos)),
    );

    let mut sk_glwe: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc_from_infos(&glwe_infos);
    module.glwe_secret_fill_ternary_prob(&mut sk_glwe, 0.5, &mut source_xs);
    let mut sk_glwe_dft: GLWESecretPrepared<BE::OwnedBuf, BE> = module.glwe_secret_prepared_alloc_from_infos(&glwe_infos);
    module.glwe_secret_prepare(&mut sk_glwe_dft, &sk_glwe);

    let mut sk_lwe: LWESecret<AlignedBuf, i64> = module.lwe_secret_alloc(n_lwe.into());
    *sk_lwe.dist_mut() = Distribution::BinaryBlock(block_size);
    sk_lwe.data_mut().at_mut(0, 0).copy_from_slice(&[1, 0, 0, 1]);

    let mut brk: BlindRotationKey<BE::OwnedBuf, BRA, BE::ZnxWord> =
        BlindRotationKey::<AlignedBuf, BRA, i64>::alloc(module, &brk_infos);

    module.blind_rotation_key_encrypt_sk(
        &mut brk,
        &sk_lwe,
        &sk_glwe_dft,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    let mut prepared: BlindRotationKeyPrepared<_, BRA, BE> = BlindRotationKeyPrepared::alloc(module, &brk);
    prepared.prepare(module, &brk, &mut scratch.borrow());
    let mut lwe = module.lwe_alloc_from_infos(&lwe_infos);
    let mut res = module.glwe_alloc_from_infos(&glwe_infos);
    let mut pt = module.glwe_plaintext_alloc_from_infos(&glwe_infos);

    for extension_factor in [2, 4] {
        let domain = n_glwe * extension_factor;
        let mut lut = LookupTable::alloc(
            module,
            &LookUpTableLayout {
                n: n_glwe.into(),
                extension_factor,
                k: k_lut.into(),
                base2k: base2k.into(),
            },
        );
        lut.set_rotation_direction(LookUpTableRotationDirection::Right);
        let interleaved: Vec<_> = (1..=domain as i64).collect();
        for (i, &x) in interleaved.iter().enumerate() {
            lut.data[i % extension_factor].data_mut().at_mut(0, 0)[i / extension_factor] = x;
        }
        let bytes = BlindRotationKeyPrepared::execute_tmp_bytes(module, block_size, extension_factor, &glwe_infos, &brk_infos);
        let encode = |digit: usize| {
            let centered = ((digit + domain) % (2 * domain)) as i64 - domain as i64;
            centered << (base2k - (2 * domain).ilog2() as usize)
        };
        // Each block selects exactly one entry. The second brings each residue
        // class of the first rotation to the polynomial returned by execution.
        for digit in 0..2 * domain {
            for shift in 0..extension_factor {
                let mask = lwe.mask_mut().at_mut(0, 0);
                mask.copy_from_slice(&[encode(digit), 0, 0, encode(shift)]);
                with_scratch::<BE, _>(bytes, |s| prepared.execute(module, &mut res, &lwe, &lut, s));
                glwe_decrypt_checked(module, &res, &mut pt, &sk_glwe_dft, &mut scratch.borrow());
                let mut rotated = vec![0; domain];
                for (i, &x) in interleaved.iter().enumerate() {
                    let j = (i + digit + shift) % (2 * domain);
                    rotated[j % domain] = if j < domain { x } else { -x };
                }
                let expected: Vec<_> = rotated.into_iter().step_by(extension_factor).collect();
                assert_eq!(
                    pt.data().at(0, 0),
                    expected,
                    "extension {extension_factor}, digit {digit}, shift {shift}"
                );
            }
        }
    }
}
