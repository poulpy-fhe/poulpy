//! The bootstrapping moduli and the switch of a ciphertext between them.

use std::sync::Arc;

use dashu_int::{IBig, UBig};
use poulpy_core::layouts::{GLWELayout, GLWEToBackendRef, IntPolyInfos, LWEInfos};
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{
        GBFVBatchEncoder, GBFVBootstrappingModuli, GBFVBootstrappingModulus, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVInfos,
        GBFVPlaintextModulus, SetGBFVInfos,
    },
    oep::{GBFVEncodingImpl, GBFVEncryptionImpl},
    test_suite::helpers::{
        Host, HostCiphertext, TestLayouts,
        encoding::binomial_modulus,
        encryption::{
            CT_BASE2K, CT_K, CiphertextState, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule, assert_decrypts_to,
            decrypt,
        },
    },
};

/// The bootstrapping moduli `t`, `t^2`, `p` and `p^2` share the encoder of `t`: its root is
/// that of the encoder built from `t` alone, and each modulus has the expected characteristic
/// and is supported by it. Exponents below `2`, and the parameters the encoder refuses, are
/// refused.
pub fn test_gbfv_bootstrapping_moduli<BE: GBFVEncodingImpl>(module: &Module<BE>) {
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus");
    let dense: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).expect("valid plaintext modulus");
    for (t, e, log_n) in [
        (binomial_modulus(), 2, 9),
        (binomial_modulus(), 3, 9),
        (wide, 3, 6),
        (dense, 2, 3),
    ] {
        let context: String = format!("t={:?}, e={e}, log_n={log_n}", t.ptxt_mod());
        let moduli: GBFVBootstrappingModuli<BE> = GBFVBootstrappingModuli::new(module, &t, e, log_n).unwrap();
        let alone: GBFVBatchEncoder<BE> = GBFVBatchEncoder::new(module, &t, e, log_n).unwrap();
        let encoder: &GBFVBatchEncoder<BE> = moduli.encoder();
        assert_eq!(encoder.root_of_unity(), alone.root_of_unity(), "{context}: root");
        assert_eq!(encoder.modulus(), alone.modulus(), "{context}: p^e");
        assert_eq!(encoder.log_n(), log_n, "{context}: degree");

        let p: UBig = t.characteristic().clone();
        assert_eq!(**moduli.t(), t, "{context}: t");
        assert_eq!(**moduli.t_square(), t.square().unwrap(), "{context}: t^2");
        let expected: [(&GBFVPlaintextModulus, UBig); 4] = [
            (moduli.t(), p.clone()),
            (moduli.t_square(), p.pow(2)),
            (moduli.p(), p.clone()),
            (moduli.p_square(), p.pow(2)),
        ];
        for (modulus, characteristic) in expected {
            assert_eq!(*modulus.characteristic(), characteristic, "{context}: characteristic");
            assert!(encoder.supports(modulus), "{context}: {:?} not supported", modulus.ptxt_mod());
        }
        assert_eq!(moduli.p().ptxt_mod(), &[IBig::from(p.clone())], "{context}: p");
        assert_eq!(moduli.p_square().ptxt_mod(), &[IBig::from(p.pow(2))], "{context}: p^2");
    }

    let refused = |t: &GBFVPlaintextModulus, e: usize, log_n: usize| -> String {
        GBFVBootstrappingModuli::<BE>::new(module, t, e, log_n)
            .expect_err("refused")
            .to_string()
    };
    assert_eq!(
        refused(&binomial_modulus(), 1, 9),
        "bootstrapping moduli: the hensel lifting exponent must be at least 2"
    );
    // `7` is not 1 modulo 4.
    assert_eq!(
        refused(&GBFVPlaintextModulus::new(&[7]).unwrap(), 2, 1),
        "batch encoder: characteristic must be 1 modulo 2n"
    );
    // `3 - 2X - 2X^3` has characteristic 17 but norm `17^2`: not a prime of degree one.
    assert_eq!(
        refused(&GBFVPlaintextModulus::new(&[3, -2, 0, -2]).unwrap(), 2, 2),
        "batch encoder: norm of the plaintext modulus must equal its characteristic"
    );
    assert!(GBFVBootstrappingModuli::<BE>::new(module, &binomial_modulus(), 2, module.log_n() + 1).is_err());
}

/// `GBFVBootstrappingModuli::switch_ptxt_mod` reinterprets a ciphertext of `m` under `t` as one of
/// `(M / t) m` under each target `M`: `beta m` under `p`, `beta = p / t` the numerator of
/// `1 / t`, `t m` under `t^2` and `p beta m` under `p^2`, for the binomial `X^32 - 2`, a dense `t`
/// and an integer `t` whose square exceeds a word. The data and the canonical flag are
/// unchanged, the noise estimate of the encryption is cleared, the ciphertext records the
/// instance of `moduli`, a chain of switches equals the direct one, and switching back to `t`
/// decrypts to `m` again.
pub fn test_gbfv_switch_ptxt_mod<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    use GBFVBootstrappingModulus::{P, PSquare, T, TSquare};
    let mut sources: EncryptionSources = EncryptionSources::new(0x61);
    let n: usize = module.n();
    let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus");
    let dense: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).expect("valid plaintext modulus");
    let cases = [
        (binomial_modulus(), 2, 9, CT_K),
        (dense, 2, 3, CT_K),
        (wide, 3, 6, 12 * CT_BASE2K),
    ];
    for (index, (t, e, log_n, k)) in cases.into_iter().enumerate() {
        let moduli: GBFVBootstrappingModuli<BE> = GBFVBootstrappingModuli::new(module, &t, e, log_n).unwrap();
        let layout: GLWELayout = TestLayouts::ct_at(n, 1, k);
        let sk = module.secret(&layout, 1);
        let (pt, flat) = module.flattened_plaintext(&t, &Host::pseudo_random(n, index as u64, 52));
        let prepared = |which: GBFVBootstrappingModulus| module.prepare_ptxt_mod(moduli.get(which), &layout, pt.encoded_k());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, &prepared(T), &sk, &mut sources);
        assert!(ct.noise().is_some(), "encryption stamps a noise estimate");
        let before = (HostCiphertext::digits::<BE>(&ct), GLWEToBackendRef::<BE>::is_canonical(&ct));

        // `M / t` for each target `M`.
        let p: IBig = IBig::from(t.characteristic().clone());
        let beta: Vec<IBig> = t.numerator().to_vec();
        let ratio = |which: GBFVBootstrappingModulus| -> Vec<IBig> {
            match which {
                T => vec![IBig::ONE],
                P => beta.clone(),
                TSquare => t.ptxt_mod().to_vec(),
                PSquare => beta.iter().map(|c| c * &p).collect(),
            }
        };
        let check = |ct: &GBFVCiphertextOwned<BE>, which: GBFVBootstrappingModulus, context: &str| {
            let target: &GBFVPlaintextModulus = moduli.get(which);
            assert!(
                ct.ptxt_mod().is_some_and(|recorded| Arc::ptr_eq(recorded, moduli.get(which))),
                "{context}: must record the instance of the target"
            );
            assert!(
                (HostCiphertext::digits::<BE>(ct), GLWEToBackendRef::<BE>::is_canonical(ct)) == before,
                "{context}: the switch changed the data or the canonical flag"
            );
            assert!(ct.noise().is_none(), "{context}: the switch keeps no noise estimate");
            let message: Vec<IBig> = Host::negacyclic_product(&flat, &Host::embedded(&ratio(which), n));
            let expected: Vec<IBig> = target.flatten(&message).unwrap();
            let decrypted: Vec<IBig> = decrypt(module, ct, &prepared(which), &sk, CT_BASE2K);
            assert_decrypts_to(target, &decrypted, &expected, context);
        };

        let context: String = format!("t={:?}", t.ptxt_mod());
        for target in [P, TSquare, PSquare, T] {
            moduli.switch_ptxt_mod(&mut ct, target).unwrap();
            check(&ct, target, &format!("{context}: t -> {target:?}"));
            moduli.switch_ptxt_mod(&mut ct, T).unwrap();
            check(&ct, T, &format!("{context}: {target:?} -> t"));
        }
        for path in [[P, PSquare], [TSquare, P], [PSquare, TSquare]] {
            for &target in &path {
                moduli.switch_ptxt_mod(&mut ct, target).unwrap();
            }
            check(&ct, path[1], &format!("{context}: t -> {path:?}"));
        }
    }
}

/// `GBFVBootstrappingModuli::switch_ptxt_mod` refuses, leaving the ciphertext unchanged, a
/// ciphertext that records no plaintext modulus and one that records a modulus outside the
/// bootstrapping moduli, even the `t` of other moduli.
pub fn test_gbfv_switch_ptxt_mod_rejects_invalid_operands<BE>(module: &Module<BE>)
where
    BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVEncodingImpl,
    Module<BE>: GBFVEncryptionTestModule<BE>,
{
    const OP: &str = "plaintext modulus switch";
    let n: usize = module.n();
    let moduli: GBFVBootstrappingModuli<BE> = GBFVBootstrappingModuli::new(module, &binomial_modulus(), 2, 9).unwrap();
    let refused = |ct: &mut GBFVCiphertextOwned<BE>, message: &str| {
        let before = CiphertextState::of::<BE>(ct);
        let err = moduli.switch_ptxt_mod(ct, GBFVBootstrappingModulus::P).unwrap_err();
        assert_eq!(err.to_string(), format!("{OP}: {message}"));
        assert!(
            CiphertextState::of::<BE>(ct) == before,
            "{message}: a refused call wrote the ciphertext"
        );
    };

    let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&TestLayouts::ct(n, 1));
    refused(&mut ct, "the ciphertext records no plaintext modulus");
    HostCiphertext::dirty::<BE>(&mut ct, 0x3C);
    refused(&mut ct, "the ciphertext records none of the bootstrapping moduli");
    let other: GBFVBootstrappingModuli<BE> =
        GBFVBootstrappingModuli::new(module, &GBFVPlaintextModulus::new(&[-2, -1, -1, 1]).unwrap(), 2, 3).unwrap();
    ct.set_ptxt_mod(other.t().clone());
    refused(&mut ct, "the ciphertext records none of the bootstrapping moduli");
}
