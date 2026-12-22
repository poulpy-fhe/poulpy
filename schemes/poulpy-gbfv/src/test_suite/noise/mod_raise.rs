//! The mod raise of bootstrapping, on the contexts and keys of a small parameter set, and its
//! refusals.

use dashu_int::{
    IBig, UBig,
    ops::{BitTest, DivEuclid, RemEuclid, UnsignedAbs},
};
use poulpy_core::{
    api::GLWESwitchingKeyPreparedFactory,
    layouts::{Base2K, Degree, Dnum, GLWELayout, GLWESwitchingKeyLayout, IntPolyInfos, LWEInfos, Rank, TorusPrecision},
};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVBootstrappingOps,
    bootstrapping::polynomial::LutSymmetry,
    layouts::{
        GBFVBootstrappingModulus, GBFVBootstrappingVariant, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos,
        GBFVPlaintextModulus, SetGBFVInfos, layout_at,
    },
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl},
    presets::GBFVBootstrappingPreset,
    test_suite::helpers::{
        Host, HostCiphertext,
        bootstrapping::{FIELD_LUT, GBFVBootstrappingTestModule, TestBootstrapping},
        encryption::{CiphertextState, EncryptionSources, EncryptionTestOps, decrypt},
        mul::MulTestOps,
    },
};

/// The parameter set of the mod raise tests: one slot, so the fewest keys, and `p = 2^16 + 1`.
const PRESET: &GBFVBootstrappingPreset = &GBFVBootstrappingPreset::INSECURE_N9_ONE_SLOT;

/// A fresh encryption of the coefficients `message` under the BFV modulus `p` of `boot`, of the
/// layout `layout`, from the sources of `seed`, and the coefficients it encrypts.
fn encrypt_under_p<BE>(
    module: &Module<BE>,
    boot: &TestBootstrapping<BE>,
    layout: &GLWELayout,
    message: &[IBig],
    seed: u8,
) -> (GBFVCiphertextOwned<BE>, Vec<IBig>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    encrypt_under(module, boot, boot.moduli().p(), layout, message, seed)
}

/// A fresh encryption of the coefficients `message` under the plaintext modulus `p` (any of the
/// moduli of `boot`), of the layout `layout`, from the sources of `seed`, and the coefficients it
/// encrypts.
fn encrypt_under<BE>(
    module: &Module<BE>,
    boot: &TestBootstrapping<BE>,
    p: &GBFVPlaintextModulus,
    layout: &GLWELayout,
    message: &[IBig],
    seed: u8,
) -> (GBFVCiphertextOwned<BE>, Vec<IBig>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let (pt, flat) = module.flattened_plaintext_at(p, message, layout.base2k.as_usize());
    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(layout);
    module.encrypt(
        &mut ct,
        &pt,
        &module.prepare_ptxt_mod(p, layout, pt.encoded_k()),
        boot.sk(),
        &mut EncryptionSources::new(module, seed),
    );
    (ct, flat)
}

/// The mod raise of a ciphertext of `m` under the BFV modulus `p` of a context, with the context's
/// encapsulation keys, decrypts under `p^2` to `p m + e'` on a ring context and under `p` to
/// `m + e'` on a field context, `|e'| <= h / 2 + 2` for the sparse secret of `h` non-zero
/// coefficients: the rounding errors times the sparse secret, the error of the switches being
/// negligible. At `p = 2^16 + 1`, an input at the context's precision, wider than the sparse
/// precision, and one at it; the result records the mod raise's modulus and no noise estimate.
pub fn test_gbfv_mod_raise<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let n: usize = module.n();
    for variant in [
        GBFVBootstrappingVariant::Ring { stc_first: false },
        Host::field_variant(LutSymmetry::None, &FIELD_LUT),
    ] {
        let boot: TestBootstrapping<BE> = TestBootstrapping::new(module, PRESET, variant.clone(), 0x91);
        let bound: UBig = UBig::from(boot.context.plan().sparse_hamming_weight / 2 + 2);
        let layout: GLWELayout = boot.layout;
        let p: IBig = IBig::from(boot.p());
        let modulus: &GBFVPlaintextModulus = boot.prepared.mod_raise().modulus();
        let m: IBig = IBig::from(modulus.characteristic().clone());
        let scale: IBig = if boot.ring() { p.clone() } else { IBig::ONE };
        assert_eq!(m, &scale * &p, "{variant:?}: the mod raise's modulus");
        let message: Vec<IBig> = Host::pseudo_random(n, 89, 52);
        // An input wider than the sparse precision is narrowed before its switch, one at it is not.
        for a_layout in [layout, layout_at(&layout, boot.context.plan().sparse_k)] {
            let case: String = format!("{variant:?}, M={m}, k={}", a_layout.k.as_usize());
            let (ct, flat) = encrypt_under_p(module, &boot, &a_layout, &message, 0x92);
            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
            HostCiphertext::dirty::<BE>(&mut dst, 0x5A);
            boot.mod_raise(module, &mut dst, &ct, None).unwrap();
            assert!(
                dst.ptxt_mod_id() == Some(modulus.id()),
                "{case}: must record the mod raise's modulus"
            );
            assert!(dst.noise().is_none(), "{case}: no noise estimate");
            let prepared = module.prepare_ptxt_mod(modulus, &layout, TorusPrecision((m.bit_len() + 2) as u32));
            let decrypted: Vec<IBig> = decrypt(module, &dst, &prepared, boot.sk(), layout.base2k.as_usize());
            for (i, (got, want)) in decrypted.iter().zip(&flat).enumerate() {
                let error: IBig = IBig::from((got - &scale * want + (&m >> 1)).rem_euclid(&m)) - (&m >> 1);
                assert!((&error).unsigned_abs() <= bound, "{case}: coefficient {i} off by {error}");
            }
        }
    }
}

/// The mod raise of a lifted field context, to `M = p`, of a ciphertext of `x` under `p^2` decrypts
/// under `p` to `x / p + e'`: the message divided by `p`, its fractional part joining the error, so
/// `|e'| <= h / 2 + 3` for the sparse secret of `h` non-zero coefficients. At `p = 2^16 + 1`, an
/// input at the context's precision and one at the sparse precision; the result records `p` and no
/// noise estimate.
pub fn test_gbfv_mod_raise_lifted<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    let n: usize = module.n();
    let boot: TestBootstrapping<BE> = TestBootstrapping::new(
        module,
        PRESET,
        Host::lifted_field_variant(LutSymmetry::None, &FIELD_LUT),
        0x95,
    );
    let bound: UBig = UBig::from(boot.context.plan().sparse_hamming_weight / 2 + 3);
    let layout: GLWELayout = boot.layout;
    let p: IBig = IBig::from(boot.p());
    let modulus: &GBFVPlaintextModulus = boot.prepared.mod_raise().modulus();
    assert_eq!(modulus, boot.moduli().p(), "the mod raise of a field context is to p");
    let message: Vec<IBig> = Host::pseudo_random(n, 97, 52);
    for a_layout in [layout, layout_at(&layout, boot.context.plan().sparse_k)] {
        let case: String = format!("p^2 -> p, k={}", a_layout.k.as_usize());
        let (ct, flat) = encrypt_under(module, &boot, boot.moduli().p_square(), &a_layout, &message, 0x96);
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        HostCiphertext::dirty::<BE>(&mut dst, 0x5B);
        boot.mod_raise(module, &mut dst, &ct, None).unwrap();
        assert!(dst.ptxt_mod_id() == Some(modulus.id()), "{case}: must record p");
        assert!(dst.noise().is_none(), "{case}: no noise estimate");
        let prepared = module.prepare_ptxt_mod(modulus, &layout, TorusPrecision((p.bit_len() + 2) as u32));
        let decrypted: Vec<IBig> = decrypt(module, &dst, &prepared, boot.sk(), layout.base2k.as_usize());
        let half: IBig = &p >> 1;
        for (i, (got, x)) in decrypted.iter().zip(&flat).enumerate() {
            // `x / p` rounded, against which the fractional part counts at most 1/2.
            let want: IBig = (x + &half).div_euclid(&p);
            let error: IBig = IBig::from((got - &want + &half).rem_euclid(&p)) - &half;
            assert!((&error).unsigned_abs() <= bound, "{case}: coefficient {i} off by {error}");
        }
    }
}

/// `gbfv_mod_raise` refuses, before writing the destination, a ciphertext that does not record the
/// modulus the context raises from, none or any other of its moduli: `p` for ring and field
/// bootstrapping, `p^2` lifted. On a ring context it also refuses a destination of another rank
/// than the ciphertext, a ciphertext of another `base2k` than the context, a destination more
/// precise than the context, a dense-to-sparse key that does not cover the sparse ciphertext and a
/// sparse-to-dense key that does not cover the destination, either key of another degree,
/// `base2k` or rank, a destination below the backend's minimum degree and an arena below the
/// query.
pub fn test_gbfv_mod_raise_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl,
    Module<BE>: GBFVBootstrappingTestModule<BE>,
{
    const OP: &str = "gbfv_mod_raise";
    let n: usize = module.n();
    let mut boot: TestBootstrapping<BE> =
        TestBootstrapping::new(module, PRESET, GBFVBootstrappingVariant::Ring { stc_first: false }, 0x93);
    let layout: GLWELayout = boot.layout;
    let (ct, _) = encrypt_under_p(module, &boot, &layout, &Host::pseudo_random(n, 3, 52), 0x94);

    let refused =
        |boot: &TestBootstrapping<BE>, dst_layout: &GLWELayout, a: &GBFVCiphertextOwned<BE>, bytes: usize, message: &str| {
            let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(dst_layout);
            HostCiphertext::dirty::<BE>(&mut dst, 0x3C);
            let before = CiphertextState::of::<BE>(&dst);
            let Err(err) = boot.mod_raise(module, &mut dst, a, Some(bytes)) else {
                panic!("{message}: the mod raise accepted invalid operands");
            };
            assert_eq!(err.to_string(), format!("{OP}: {message}"));
            assert!(
                CiphertextState::of::<BE>(&dst) == before,
                "{message}: a refused call wrote the destination"
            );
        };

    let fresh: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
    let source: &str =
        "the ciphertext does not record the modulus the context raises from, p (p^2 for lifted field bootstrapping)";
    refused(&boot, &layout, &fresh, 0, source);
    let refuses_all_but = |boot: &TestBootstrapping<BE>, taken: GBFVBootstrappingModulus| {
        for other in GBFVBootstrappingModulus::ALL.into_iter().filter(|which| *which != taken) {
            let mut relabeled: GBFVCiphertextOwned<BE> = module.copy_ciphertext(&ct);
            relabeled.set_ptxt_mod_id(boot.moduli().get(other).id());
            refused(boot, &layout, &relabeled, 0, source);
        }
    };
    refuses_all_but(&boot, GBFVBootstrappingModulus::P);
    for (variant, taken) in [
        (
            Host::field_variant(LutSymmetry::None, &FIELD_LUT),
            GBFVBootstrappingModulus::P,
        ),
        (
            Host::lifted_field_variant(LutSymmetry::None, &FIELD_LUT),
            GBFVBootstrappingModulus::PSquare,
        ),
    ] {
        refuses_all_but(&TestBootstrapping::new(module, PRESET, variant, 0x93), taken);
    }
    refused(
        &boot,
        &GLWELayout { rank: Rank(2), ..layout },
        &ct,
        0,
        "ciphertext operand and destination ranks differ",
    );
    let other_base2k: GLWELayout = GLWELayout {
        base2k: Base2K(layout.base2k.as_u32() - 1),
        ..layout
    };
    let mut narrow_digits: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&other_base2k);
    narrow_digits.set_ptxt_mod_id(boot.moduli().p().id());
    refused(
        &boot,
        &other_base2k,
        &narrow_digits,
        0,
        "the ciphertext's base2k is not the mod raise's",
    );
    refused(
        &boot,
        &layout_at(&layout, TorusPrecision(layout.k.as_u32() + 1)),
        &ct,
        0,
        "the destination's precision exceeds the mod raise's",
    );

    // An encapsulation key of one digit does not cover its input, and keys of another degree,
    // digit width or rank are refused, in either position.
    let alloc = |layout: &GLWESwitchingKeyLayout| module.glwe_switching_key_prepared_alloc_from_infos(layout);
    let variants = |key: GLWESwitchingKeyLayout, narrow: &'static str| -> [(GLWESwitchingKeyLayout, &'static str); 4] {
        [
            (GLWESwitchingKeyLayout { dnum: Dnum(1), ..key }, narrow),
            (
                GLWESwitchingKeyLayout {
                    n: Degree(key.n.as_u32() / 2),
                    ..key
                },
                "switching key and ciphertext degrees differ",
            ),
            (
                GLWESwitchingKeyLayout {
                    base2k: Base2K(key.base2k.as_u32() + 1),
                    ..key
                },
                "switching key and ciphertext base2k differ",
            ),
            (
                GLWESwitchingKeyLayout {
                    rank_in: Rank(2),
                    rank_out: Rank(2),
                    ..key
                },
                "switching key and ciphertext ranks differ",
            ),
        ]
    };
    for (other, message) in variants(
        boot.keys_layout.dense_to_sparse,
        "the dense-to-sparse key does not cover the sparse ciphertext",
    ) {
        let full = std::mem::replace(&mut boot.keys.as_mut().unwrap().dense_to_sparse, alloc(&other));
        refused(&boot, &layout, &ct, 0, message);
        boot.keys.as_mut().unwrap().dense_to_sparse = full;
    }
    for (other, message) in variants(
        boot.keys_layout.sparse_to_dense,
        "the sparse-to-dense key does not cover the destination",
    ) {
        let full = std::mem::replace(&mut boot.keys.as_mut().unwrap().sparse_to_dense, alloc(&other));
        refused(&boot, &layout, &ct, 0, message);
        boot.keys.as_mut().unwrap().sparse_to_dense = full;
    }

    let bytes: usize = module.gbfv_mod_raise_tmp_bytes(&layout, &ct, &boot.prepared, &boot.keys_layout);
    refused(&boot, &layout, &ct, bytes - 1, "scratch below its query");
    if BE::MIN_DEGREE > 1 {
        let below: GLWELayout = GLWELayout {
            n: Degree((BE::MIN_DEGREE / 2) as u32),
            ..layout
        };
        let mut small: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&below);
        small.set_ptxt_mod_id(boot.moduli().p().id());
        refused(
            &boot,
            &below,
            &small,
            0,
            "the destination degree is below the backend's minimum degree",
        );
    }
}
