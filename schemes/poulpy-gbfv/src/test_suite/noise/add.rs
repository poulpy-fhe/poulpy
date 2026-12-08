//! Ciphertext and plaintext addition and their refusals.

use dashu_int::IBig;
use poulpy_core::{
    layouts::{Base2K, GLWELayout, GLWEToBackendRef, IntPolyInfos, LWEInfos, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::Module;

use crate::{
    api::{GBFVAddOps, GBFVPlaintextModulusPreparedFactory},
    layouts::{
        GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextOwned, GBFVPlaintextScaled, GBFVPlaintextScaledAlloc, GBFVPlaintextScaledBytesOf,
    },
    oep::{GBFVAddImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        BASE2K, Host, HostCiphertext, HostPlaintext, TestLayouts, TestModuli,
        add::AddTestOps,
        encoding::{EncodingTestOps, binomial_modulus},
        encryption::{
            CT_BASE2K, CT_K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, RANK_RADIX,
            assert_decrypts_to_at, decrypt,
        },
        mul::MulTestOps,
    },
};

/// Addition encrypts the sum of the messages modulo `t`, for every test modulus and unreduced
/// messages: `gbfv_add` into a dirtied destination of the operands' precision, where the limbs add
/// as they are; then, into destinations of a lower precision, both forms from the unnormalized sum,
/// which they normalize. `gbfv_add_assign` gives the bits and metadata of `gbfv_add` into a
/// destination of its layout. Every result records `t` and no noise estimate. Every case runs at
/// rank 1 on 17-bit and 13-bit digits and at rank 2 on 13-bit digits.
pub fn test_gbfv_add<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0A);
    let n: usize = module.n();
    for (rank, base2k) in RANK_RADIX {
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            TestLayouts::ct_in(n, base2k, rank, CT_K),
            TestLayouts::ct_in(n, base2k, rank, 5 * CT_BASE2K),
        );
        let sk = module.secret(&layout, 1);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            let (m_a, m_b): (Vec<IBig>, Vec<IBig>) = (
                Host::pseudo_random(n, index as u64, 52),
                Host::pseudo_random(n, 100 + index as u64, 52),
            );
            let (pt_a, pt_b) = (module.plaintext_holding(&m_a, base2k), module.plaintext_holding(&m_b, base2k));
            let pt_k: TorusPrecision = pt_a.encoded_k().max(pt_b.encoded_k());
            let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt_k);
            let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &narrow, pt_k);
            let encrypted = |pt: &GBFVPlaintextOwned<BE>, sources: &mut EncryptionSources| {
                let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module.encrypt(&mut ct, pt, &prepared, &sk, sources);
                ct
            };
            let (ct_a, ct_b) = (encrypted(&pt_a, &mut sources), encrypted(&pt_b, &mut sources));
            let check =
                |ct: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
                    let context: String = format!("rank={rank}, base2k={base2k}, t={:?}, {form}", ptxt_mod.ptxt_mod());
                    assert_eq!(
                        ct.ptxt_mod().map(|t| &**t),
                        Some(ptxt_mod),
                        "{context}: the sum must record t"
                    );
                    assert!(ct.noise().is_none(), "{context}: the sum keeps no noise estimate");
                    assert_decrypts_to_at(
                        ptxt_mod,
                        &decrypt(module, ct, prepared, &sk, base2k),
                        &ptxt_mod.flatten(message).unwrap(),
                        base2k,
                        &context,
                    );
                };

            let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut res, 0x5A);
            module.add_into(&mut res, &ct_a, &ct_b).unwrap();
            check(&res, &prepared, &Host::sum(&m_a, &m_b), "into");

            let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct_a);
            module.add_assign(&mut acc, &ct_b).unwrap();
            assert!(
                CiphertextState::of::<BE>(&acc) == CiphertextState::of::<BE>(&res),
                "rank={rank}, base2k={base2k}, t={:?}: the sum in place differs from the sum into a destination",
                ptxt_mod.ptxt_mod()
            );

            // `res` is unnormalized and has more limbs than the narrow destinations.
            assert!(!GLWEToBackendRef::<BE>::is_canonical(&res));
            let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            HostCiphertext::dirty::<BE>(&mut res_narrow, 0xA5);
            module.add_into(&mut res_narrow, &res, &ct_a).unwrap();
            check(
                &res_narrow,
                &prepared_narrow,
                &Host::sum(&Host::sum(&m_a, &m_b), &m_a),
                "into a narrower destination",
            );

            let mut acc_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            module.encrypt(&mut acc_narrow, &pt_b, &prepared_narrow, &sk, &mut sources);
            let mut into_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
            HostCiphertext::dirty::<BE>(&mut into_narrow, 0x5A);
            module.add_into(&mut into_narrow, &acc_narrow, &res).unwrap();
            module.add_assign(&mut acc_narrow, &res).unwrap();
            check(
                &acc_narrow,
                &prepared_narrow,
                &Host::sum(&Host::sum(&m_a, &m_b), &m_b),
                "assign into a narrower destination",
            );
            assert!(
                CiphertextState::of::<BE>(&acc_narrow) == CiphertextState::of::<BE>(&into_narrow),
                "rank={rank}, base2k={base2k}, t={:?}: the narrow sum in place differs from the sum into a destination",
                ptxt_mod.ptxt_mod()
            );
        }
    }
}

/// Addition refuses, before writing, operands under different plaintext moduli or without
/// one, a destination of another rank, digit width or degree than the operands, and an arena
/// below its query.
pub fn test_gbfv_add_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0B);
    let n: usize = module.n();
    let layout: GLWELayout = TestLayouts::ct(n, 1);
    let sk = module.secret(&layout, 1);
    let encrypted = |ptxt_mod: &GBFVPlaintextModulus, sources: &mut EncryptionSources| {
        let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), CT_BASE2K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, &prepared, &sk, sources);
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&binomial_modulus(), &mut sources);
    let other: GBFVCiphertextOwned<BE> = encrypted(&GBFVPlaintextModulus::new(&[-7]).unwrap(), &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    // Every refusal placed before the scratch check runs on an empty arena.
    let add = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, b: &GBFVCiphertextOwned<BE>| {
        with_scratch::<BE, _>(0, |scratch| module.gbfv_add(dst, a, b, scratch))
    };
    let add_assign = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>| {
        with_scratch::<BE, _>(0, |scratch| module.gbfv_add_assign(dst, a, scratch))
    };

    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add: operands record different plaintext moduli",
        |dst| add(dst, &ct, &other),
    );
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_add: an operand records no plaintext modulus", |dst| {
        add(dst, &fresh, &ct)
    });
    // `dirty` records `X + 7`, another plaintext modulus than `ct`'s.
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_assign: operands record different plaintext moduli",
        |dst| add_assign(dst, &ct),
    );
    let mut fresh_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    CiphertextState::assert_refused::<BE>(
        &mut fresh_dst,
        true,
        "gbfv_add_assign: an operand records no plaintext modulus",
        |dst| add_assign(dst, &ct),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(n, 2));
    CiphertextState::assert_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_add: first operand and destination ranks differ",
        |dst| add(dst, &ct, &ct),
    );
    let mut base2k16: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&GLWELayout {
        base2k: Base2K(16),
        ..layout
    });
    CiphertextState::assert_refused::<BE>(
        &mut base2k16,
        false,
        "gbfv_add: first operand and destination base2k differ",
        |dst| add(dst, &ct, &ct),
    );
    let mut half: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(n / 2, 1));
    CiphertextState::assert_refused::<BE>(
        &mut half,
        false,
        "gbfv_add: first operand and destination degrees differ or exceed the module degree",
        |dst| add(dst, &ct, &ct),
    );
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_add: scratch below its query", |dst| {
        with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(&*dst) - 1, |scratch| {
            module.gbfv_add(dst, &ct, &ct, scratch)
        })
    });
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&binomial_modulus(), &mut sources);
    CiphertextState::assert_refused::<BE>(&mut acc, true, "gbfv_add_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(&*dst) - 1, |scratch| {
            module.gbfv_add_assign(dst, &ct, scratch)
        })
    });
    let t = ct.ptxt_mod().unwrap().clone();
    HostCiphertext::assert_matches_below_floor(module, 5 * CT_BASE2K, 5 * CT_BASE2K, &t, "gbfv_add", |dst, a| {
        module.add_into(dst, a, a)
    });
}

/// The byte count of a scaled plaintext is what its allocation holds, at both digit widths and
/// two precisions.
pub fn test_gbfv_plaintext_scaled_bytes_of_from_infos<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    for base2k in BASE2K {
        for k in [3 * base2k, 8 * base2k - 5] {
            let layout: GLWELayout = GLWELayout {
                base2k: base2k.into(),
                k: k.into(),
                ..TestLayouts::ct(module.n(), 1)
            };
            let infos = ptxt_mod.prepared_layout(&layout, TorusPrecision(64));
            let scaled: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(&infos);
            let view = GLWEToBackendRef::<BE>::to_backend_ref(&scaled);
            assert_eq!(
                module.gbfv_plaintext_scaled_bytes_of_from_infos(&infos),
                BE::len_bytes_ref(view.data().data()),
                "base2k={base2k}, k={k}"
            );
        }
    }
}

/// Adding a plaintext, scaled once beforehand, encrypts the sum of the messages modulo `t`, for
/// every test modulus, an unreduced plaintext at the ciphertext degree, one of a quarter of it and
/// ones of degrees 4 and 1, below the backend's minimum degree: `gbfv_add_pt` into a dirtied
/// destination of the ciphertext's precision, and into a destination of a lower precision from an
/// unnormalized sum, which it normalizes; `gbfv_add_pt_assign` gives the bits and metadata of
/// `gbfv_add_pt` into a destination of its layout. Every result records `t` and no noise estimate.
/// Every case runs at rank 1 on 17-bit and 13-bit digits and at rank 2 on 13-bit digits.
pub fn test_gbfv_add_pt<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0C);
    let n: usize = module.n();
    for (rank, base2k) in RANK_RADIX {
        let (layout, narrow): (GLWELayout, GLWELayout) = (
            TestLayouts::ct_in(n, base2k, rank, CT_K),
            TestLayouts::ct_in(n, base2k, rank, 5 * CT_BASE2K),
        );
        let sk = module.secret(&layout, 1);
        for (index, ptxt_mod) in TestModuli::encryption().iter().enumerate() {
            for pt_n in [n, n / 4, 4, 1] {
                let (m_a, m_b): (Vec<IBig>, Vec<IBig>) = (
                    Host::pseudo_random(n, index as u64, 52),
                    Host::pseudo_random(pt_n, 200 + index as u64, 52),
                );
                let (pt_a, pt_b) = (module.plaintext_holding(&m_a, base2k), module.plaintext_holding(&m_b, base2k));
                let pt_k: TorusPrecision = pt_a.encoded_k().max(pt_b.encoded_k());
                let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &layout, pt_k);
                let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(ptxt_mod, &narrow, pt_k);
                let pt_b_scaled: GBFVPlaintextScaled<BE> = module.scale_plaintext(&pt_b, &prepared);
                let pt_b_scaled_narrow: GBFVPlaintextScaled<BE> = module.scale_plaintext(&pt_b, &prepared_narrow);
                let mut ct_a: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module.encrypt(&mut ct_a, &pt_a, &prepared, &sk, &mut sources);
                let m_ab: Vec<IBig> = Host::sum(&m_a, &Host::embedded(&m_b, n));
                let check =
                    |ct: &GBFVCiphertextOwned<BE>, prepared: &GBFVPlaintextModulusPrepared<BE>, message: &[IBig], form: &str| {
                        let context: String = format!(
                            "rank={rank}, base2k={base2k}, t={:?}, pt_n={pt_n}, {form}",
                            ptxt_mod.ptxt_mod()
                        );
                        assert_eq!(
                            ct.ptxt_mod().map(|t| &**t),
                            Some(ptxt_mod),
                            "{context}: the sum must record t"
                        );
                        assert!(ct.noise().is_none(), "{context}: the sum keeps no noise estimate");
                        assert_decrypts_to_at(
                            ptxt_mod,
                            &decrypt(module, ct, prepared, &sk, base2k),
                            &ptxt_mod.flatten(message).unwrap(),
                            base2k,
                            &context,
                        );
                    };

                let mut res: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                HostCiphertext::dirty::<BE>(&mut res, 0x5A);
                module.add_pt_into(&mut res, &ct_a, &pt_b_scaled).unwrap();
                check(&res, &prepared, &m_ab, "into");

                let mut acc: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct_a);
                module.add_pt_assign(&mut acc, &pt_b_scaled).unwrap();
                assert!(
                    CiphertextState::of::<BE>(&acc) == CiphertextState::of::<BE>(&res),
                    "rank={rank}, base2k={base2k}, t={:?}, pt_n={pt_n}: the sum in place differs from the sum into a destination",
                    ptxt_mod.ptxt_mod()
                );

                // `twice` is unnormalized and has more limbs than the narrow destination.
                let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
                module.add_into(&mut twice, &ct_a, &ct_a).unwrap();
                assert!(!GLWEToBackendRef::<BE>::is_canonical(&twice));
                let mut res_narrow: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
                HostCiphertext::dirty::<BE>(&mut res_narrow, 0xA5);
                module.add_pt_into(&mut res_narrow, &twice, &pt_b_scaled_narrow).unwrap();
                check(
                    &res_narrow,
                    &prepared_narrow,
                    &Host::sum(&m_ab, &m_a),
                    "into a narrower destination",
                );
            }
        }
    }
}

/// Scaling a plaintext refuses, leaving a destination already scaled unchanged: a plaintext
/// modulus not prepared, a plaintext wider than it is prepared for or of another digit width than
/// its ciphertext layout, a scaled plaintext allocated for another layout, and an arena below its
/// query.
/// Adding a plaintext refuses, before writing: a ciphertext without a plaintext modulus or
/// under another one than the plaintext is scaled by, a plaintext not scaled or scaled for
/// another layout than the destination's, a destination of another rank than the ciphertext,
/// and an arena below its query; in place, a ciphertext without a plaintext modulus or under
/// another one, a plaintext scaled for another layout, and an arena below its query.
pub fn test_gbfv_add_pt_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVAddImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    let mut sources: EncryptionSources = EncryptionSources::new(0x0D);
    let n: usize = module.n();
    let (layout, narrow): (GLWELayout, GLWELayout) = (TestLayouts::ct(n, 1), TestLayouts::ct_at(n, 1, 5 * CT_BASE2K));
    let sk = module.secret(&layout, 1);
    let ptxt_mod: GBFVPlaintextModulus = binomial_modulus();
    let seven: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-7]).unwrap();
    let pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), CT_BASE2K);
    let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &layout, pt.encoded_k());
    let prepared_seven: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&seven, &layout, pt.encoded_k());
    let prepared_narrow: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(&ptxt_mod, &narrow, pt.encoded_k());

    // Scaling.
    let scale_bytes: usize = module.gbfv_plaintext_scale_tmp_bytes(&pt, &prepared);
    let assert_scale_refused = |res: &mut GBFVPlaintextScaled<BE>,
                                pt: &GBFVPlaintextOwned<BE>,
                                ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
                                bytes: usize,
                                message: &str| {
        let before = HostPlaintext::scaled_state::<BE>(res);
        let err = with_scratch::<BE, _>(bytes, |scratch| module.gbfv_plaintext_scale(res, pt, ptxt_mod, scratch)).unwrap_err();
        assert_eq!(err.to_string(), message);
        assert!(
            HostPlaintext::scaled_state::<BE>(res) == before,
            "{message}: a refused scaling wrote the destination"
        );
    };
    // The destinations already hold a scaled plaintext, which a refusal keeps.
    let other: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 3, 20), CT_BASE2K);
    let mut res: GBFVPlaintextScaled<BE> = module.scale_plaintext(&other, &prepared);
    let unprepared: GBFVPlaintextModulusPrepared<BE> =
        module.gbfv_plaintext_modulus_prepared_alloc_from_infos(&ptxt_mod.prepared_layout(&layout, pt.encoded_k()));
    assert_scale_refused(
        &mut res,
        &pt,
        &unprepared,
        0,
        "gbfv_plaintext_scale: plaintext modulus not prepared",
    );
    let wide_pt: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 2, 52), CT_BASE2K);
    assert_scale_refused(
        &mut res,
        &wide_pt,
        &prepared,
        0,
        "gbfv_plaintext_scale: plaintext wider than the plaintext modulus is prepared for",
    );
    let pt50: GBFVPlaintextOwned<BE> = module.plaintext_holding(&Host::pseudo_random(n, 1, 20), BASE2K[1]);
    assert_scale_refused(
        &mut res,
        &pt50,
        &prepared,
        0,
        "gbfv_plaintext_scale: plaintext and ciphertext base2k differ",
    );
    let mut res_narrow: GBFVPlaintextScaled<BE> = module.scale_plaintext(&other, &prepared_narrow);
    assert_scale_refused(
        &mut res_narrow,
        &pt,
        &prepared,
        0,
        "gbfv_plaintext_scale: scaled plaintext allocated for another layout than the plaintext modulus serves",
    );
    assert_scale_refused(
        &mut res,
        &pt,
        &prepared,
        scale_bytes - 1,
        "gbfv_plaintext_scale: scratch below its query",
    );

    // Addition.
    let pt_scaled: GBFVPlaintextScaled<BE> = module.scale_plaintext(&pt, &prepared);
    let encrypted = |prepared: &GBFVPlaintextModulusPrepared<BE>, sources: &mut EncryptionSources| {
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, prepared, &sk, sources);
        ct
    };
    let ct: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let ct_seven: GBFVCiphertextOwned<BE> = encrypted(&prepared_seven, &mut sources);
    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let into = |dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, pt: &GBFVPlaintextScaled<BE>, bytes: usize| {
        with_scratch::<BE, _>(bytes, |scratch| module.gbfv_add_pt(dst, a, pt, scratch))
    };
    let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);

    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_pt: the ciphertext records no plaintext modulus",
        |dst| into(dst, &fresh, &pt_scaled, 0),
    );
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_pt: the ciphertext records another plaintext modulus than the plaintext is scaled by",
        |dst| into(dst, &ct_seven, &pt_scaled, 0),
    );
    let pt_unscaled: GBFVPlaintextScaled<BE> = module.gbfv_plaintext_scaled_alloc_from_infos(&prepared);
    CiphertextState::assert_refused::<BE>(&mut dst, false, "gbfv_add_pt: plaintext not scaled", |dst| {
        into(dst, &ct, &pt_unscaled, 0)
    });
    let pt_scaled_narrow: GBFVPlaintextScaled<BE> = module.scale_plaintext(&pt, &prepared_narrow);
    CiphertextState::assert_refused::<BE>(
        &mut dst,
        false,
        "gbfv_add_pt: plaintext scaled for another ciphertext layout than the destination's",
        |dst| into(dst, &ct, &pt_scaled_narrow, 0),
    );
    let mut rank2: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(n, 2));
    CiphertextState::assert_refused::<BE>(
        &mut rank2,
        false,
        "gbfv_add_pt: ciphertext operand and destination ranks differ",
        |dst| into(dst, &ct, &pt_scaled, 0),
    );
    let mut narrow_dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&narrow);
    let mut twice: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    module.add_into(&mut twice, &ct, &ct).unwrap();
    let narrow_bytes: usize = module.gbfv_add_tmp_bytes(&narrow);
    CiphertextState::assert_refused::<BE>(&mut narrow_dst, false, "gbfv_add_pt: scratch below its query", |dst| {
        into(dst, &twice, &pt_scaled_narrow, narrow_bytes - 1)
    });
    let mut acc: GBFVCiphertextOwned<BE> = encrypted(&prepared, &mut sources);
    let pt_scaled_seven: GBFVPlaintextScaled<BE> = module.scale_plaintext(&pt, &prepared_seven);
    CiphertextState::assert_refused::<BE>(
        &mut acc,
        true,
        "gbfv_add_pt_assign: the ciphertext records another plaintext modulus than the plaintext is scaled by",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_add_pt_assign(dst, &pt_scaled_seven, scratch)),
    );
    CiphertextState::assert_refused::<BE>(
        &mut acc,
        true,
        "gbfv_add_pt_assign: plaintext scaled for another ciphertext layout than the destination's",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_add_pt_assign(dst, &pt_scaled_narrow, scratch)),
    );
    CiphertextState::assert_refused::<BE>(&mut acc, true, "gbfv_add_pt_assign: scratch below its query", |dst| {
        with_scratch::<BE, _>(module.gbfv_add_tmp_bytes(&layout) - 1, |scratch| {
            module.gbfv_add_pt_assign(dst, &pt_scaled, scratch)
        })
    });
    // Digits without a plaintext modulus, which a refusal keeps.
    let mut unrecorded: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    HostCiphertext::upload_digits::<BE>(&mut unrecorded, &HostCiphertext::digits::<BE>(&ct));
    CiphertextState::assert_refused::<BE>(
        &mut unrecorded,
        true,
        "gbfv_add_pt_assign: the ciphertext records no plaintext modulus",
        |dst| with_scratch::<BE, _>(0, |scratch| module.gbfv_add_pt_assign(dst, &pt_scaled, scratch)),
    );
}
