//! Polynomial evaluation fixtures: the digit removal cases, their host model, and the preparation and
//! evaluation on exactly their query.

use anyhow::Result;
use dashu_int::{IBig, UBig, ops::UnsignedAbs};
use poulpy_core::{
    layouts::{GLWELayout, GLWESecretPrepared, GLWETensorKeyPrepared, IntPolyInfos, Parity},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::{GBFVEncodingHostOps, GBFVPolynomialEvaluationOps, GBFVPolynomialPreparedFactory},
    bootstrapping::polynomial::lowest_digit_removal_polynomial,
    layouts::{
        GBFVBatchEncoder, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextModulusPreparedInfos, GBFVPlaintextOwned, GBFVPolynomialPrepared,
    },
    oep::{GBFVAddImpl, GBFVEncodingImpl, GBFVEncryptionImpl, GBFVMulImpl, GBFVPolynomialEvaluationImpl},
    test_suite::helpers::{
        Host, TestLayouts, TestModuli,
        encoding::{EncodingTestOps, magma_modulus},
        encryption::{CT_BASE2K, EncryptionSources, EncryptionTestOps, GBFVEncryptionTestModule},
    },
};

/// The characteristic `p = 2^16 + 1` of the digit removal tests, whose slots hold values
/// modulo `p^2`.
pub(crate) const DIGIT_P: u64 = 65_537;

/// The noise bound of the digit removal tests: the polynomial has degree at most `4B + 1 = 9`.
const DIGIT_B: usize = 2;

/// Ciphertext precision of the polynomial tests: 24 limbs of 17 bits, for depth 4 under
/// `t = p^2`.
pub(crate) const POLY_K: usize = 24 * CT_BASE2K;

impl TestModuli {
    /// The plaintext moduli of the digit removal tests: `(t0, t = t0^2, sparsity)`, `t0` of norm
    /// `p = 2^16 + 1` and `t` of characteristic `p^2`, whose slots the encoder of `t0` with Hensel
    /// exponent 2 reaches modulo `p^2`. BFV: `t0 = p`, `t = p^2`. GBFV: `t0 = X^32 - 2`, the Magma
    /// modulus, and `t = X^64 - 4 X^32 + 4`.
    pub(crate) fn digit_removal() -> [(&'static str, GBFVPlaintextModulus, GBFVPlaintextModulus); 2] {
        let p: i64 = DIGIT_P as i64;
        let mut squared: Vec<i64> = vec![0; 512];
        squared[0] = 4;
        squared[32] = -4;
        squared[64] = 1;
        [
            (
                "BFV, t = p^2",
                GBFVPlaintextModulus::new(&[p]).unwrap(),
                GBFVPlaintextModulus::new(&[p * p]).unwrap(),
            ),
            (
                "GBFV, t = (X^32 - 2)^2",
                magma_modulus(),
                GBFVPlaintextModulus::new(&squared).unwrap(),
            ),
        ]
    }
}

impl Host {
    /// The coefficients of `f`, in `[0, q)`, as their centered representatives modulo `q`.
    pub(crate) fn centered(f: &[UBig], q: &UBig) -> Vec<IBig> {
        f.iter()
            .map(|c| {
                if c << 1 > *q {
                    IBig::from(c.clone()) - IBig::from(q.clone())
                } else {
                    IBig::from(c.clone())
                }
            })
            .collect()
    }
}

/// Polynomial preparation and evaluation of the tests, each on exactly its query.
pub(crate) trait PolynomialEvaluationTestOps<BE: Backend> {
    /// `el f` precomputed through `ptxt_mod`, `el = 1` when absent, in an arena of exactly its
    /// query.
    fn prepare_polynomial(
        &self,
        coeffs: &[IBig],
        el: Option<&GBFVPlaintextOwned<BE>>,
        parity: Parity,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> Result<GBFVPolynomialPrepared<BE>>
    where
        BE: GBFVMulImpl + GBFVAddImpl,
        BE: GBFVPolynomialEvaluationImpl,
        Module<BE>: GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>;

    /// Computes `dst = f(x)`, in an arena of exactly its query.
    fn evaluate_polynomial(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        x: &GBFVCiphertextOwned<BE>,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl + GBFVAddImpl,
        BE: GBFVPolynomialEvaluationImpl,
        Module<BE>: GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>;
}

impl<BE: Backend> PolynomialEvaluationTestOps<BE> for Module<BE> {
    fn prepare_polynomial(
        &self,
        coeffs: &[IBig],
        el: Option<&GBFVPlaintextOwned<BE>>,
        parity: Parity,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> Result<GBFVPolynomialPrepared<BE>>
    where
        BE: GBFVMulImpl + GBFVAddImpl,
        BE: GBFVPolynomialEvaluationImpl,
        Module<BE>: GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
    {
        let mut prepared: GBFVPolynomialPrepared<BE> = self.gbfv_polynomial_prepared_alloc_from_infos(coeffs, parity, ptxt_mod);
        with_scratch::<BE, _>(self.gbfv_polynomial_prepare_host_tmp_bytes(ptxt_mod), |scratch| {
            self.gbfv_polynomial_prepare_host(&mut prepared, coeffs, el, ptxt_mod, scratch)
        })?;
        Ok(prepared)
    }

    fn evaluate_polynomial(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        x: &GBFVCiphertextOwned<BE>,
        poly: &GBFVPolynomialPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        tsk: &GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    ) -> Result<()>
    where
        BE: GBFVMulImpl + GBFVAddImpl,
        BE: GBFVPolynomialEvaluationImpl,
        Module<BE>: GBFVPolynomialEvaluationOps<BE> + GBFVPolynomialPreparedFactory<BE>,
    {
        with_scratch::<BE, _>(
            self.gbfv_polynomial_eval_tmp_bytes(&*dst, x, poly, ptxt_mod, tsk),
            |scratch| self.gbfv_polynomial_eval(dst, x, poly, ptxt_mod, tsk, scratch),
        )
    }
}

/// A digit removal case: the encoder of `t0` with Hensel exponent 2, slots `p m + e` with
/// `|e| <= B`, encrypted under `t`, the plaintext modulus prepared, a secret and a tensor key
/// covering the products, and the digit removal polynomial precomputed odd.
pub(crate) struct DigitRemovalCase<BE: GBFVEncodingImpl> {
    pub(crate) encoder: GBFVBatchEncoder<BE>,
    pub(crate) sparsity: usize,
    pub(crate) messages: Vec<u64>,
    pub(crate) prepared: GBFVPlaintextModulusPrepared<BE>,
    pub(crate) sk: GLWESecretPrepared<BE::OwnedBuf, BE>,
    pub(crate) tsk: GLWETensorKeyPrepared<BE::OwnedBuf, BE>,
    pub(crate) ct: GBFVCiphertextOwned<BE>,
    pub(crate) f: Vec<IBig>,
    /// A ring element of random slots modulo `p^2`, to compose with `f`.
    pub(crate) el: GBFVPlaintextOwned<BE>,
    pub(crate) el_slots: Vec<UBig>,
}

impl<BE: GBFVEncodingImpl> DigitRemovalCase<BE> {
    /// The case of `seed` for `t0` and `t`, encrypted from `sources`.
    pub(crate) fn new(
        module: &Module<BE>,
        t0: &GBFVPlaintextModulus,
        t: &GBFVPlaintextModulus,
        seed: u64,
        sources: &mut EncryptionSources,
    ) -> Self
    where
        BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let (plain, pt) = DigitRemovalPlain::new(module, t0, t, seed);
        let layout: GLWELayout = TestLayouts::ct_at(512, 1, POLY_K);
        let sk = module.secret(&layout, 1);
        let tsk = module.tensor_key(&layout, 1, POLY_K + plain.prepared.t_k().as_usize());
        let mut ct: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&layout);
        module.encrypt(&mut ct, &pt, &plain.prepared, &sk, sources);
        let DigitRemovalPlain {
            encoder,
            sparsity,
            messages,
            prepared,
            f,
            el,
            el_slots,
        } = plain;
        DigitRemovalCase {
            encoder,
            sparsity,
            messages,
            prepared,
            sk,
            tsk,
            ct,
            f,
            el,
            el_slots,
        }
    }
}

/// The part of a [`DigitRemovalCase`] that needs no secret, and the plaintext it encrypts.
pub(crate) struct DigitRemovalPlain<BE: GBFVEncodingImpl> {
    pub(crate) encoder: GBFVBatchEncoder<BE>,
    pub(crate) sparsity: usize,
    pub(crate) messages: Vec<u64>,
    pub(crate) prepared: GBFVPlaintextModulusPrepared<BE>,
    pub(crate) f: Vec<IBig>,
    pub(crate) el: GBFVPlaintextOwned<BE>,
    pub(crate) el_slots: Vec<UBig>,
}

impl<BE: GBFVEncodingImpl> DigitRemovalPlain<BE> {
    /// The plaintexts, `t` prepared and the polynomial of a [`DigitRemovalCase`] of `seed`, built
    /// on `module` from host values, with the plaintext its ciphertext encrypts.
    pub(crate) fn new(
        module: &Module<BE>,
        t0: &GBFVPlaintextModulus,
        t: &GBFVPlaintextModulus,
        seed: u64,
    ) -> (Self, GBFVPlaintextOwned<BE>)
    where
        BE: GBFVEncodingImpl<ZnxWord = i64> + GBFVEncryptionImpl + GBFVAddImpl + GBFVMulImpl,
        Module<BE>: GBFVEncryptionTestModule<BE>,
    {
        let p: UBig = UBig::from(DIGIT_P);
        let q: UBig = &p * &p;
        assert_eq!(*t.characteristic(), q, "t has characteristic p^2");
        let encoder: GBFVBatchEncoder<BE> = GBFVBatchEncoder::new(module, t0, 2, 9).unwrap();
        assert_eq!(*encoder.modulus(), q, "the encoder reaches the slots modulo p^2");
        let sparsity: usize = t0.n();
        let slots: usize = 512 / sparsity;
        let messages: Vec<u64> = Host::pseudo_random(slots, seed, 16)
            .into_iter()
            .map(|m| u64::try_from(m.unsigned_abs() % UBig::from(DIGIT_P)).unwrap())
            .collect();
        let errors: Vec<IBig> = Host::pseudo_random(slots, seed + 1, 8)
            .into_iter()
            .map(|e| IBig::from(i64::try_from(e.unsigned_abs() % UBig::from(2 * DIGIT_B + 1)).unwrap()) - DIGIT_B as i64)
            .collect();
        let values: Vec<IBig> = messages
            .iter()
            .zip(&errors)
            .map(|(&m, e)| IBig::from(DIGIT_P) * IBig::from(m) + e)
            .collect();
        let mut pt: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, 512, CT_BASE2K);
        with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(512, &encoder), |scratch| {
            module.gbfv_encode_slots_host(&mut pt, &values, sparsity, &encoder, scratch)
        })
        .unwrap();
        let layout: GLWELayout = TestLayouts::ct_at(512, 1, POLY_K);
        let prepared: GBFVPlaintextModulusPrepared<BE> = module.prepare_ptxt_mod(t, &layout, pt.encoded_k());
        let f: Vec<IBig> = Host::centered(&lowest_digit_removal_polynomial(&p, DIGIT_B).unwrap(), &q);
        let el_values: Vec<IBig> = Host::pseudo_random(slots, seed + 2, 40);
        let el_slots: Vec<UBig> = Host::reduced(&el_values, &q);
        let mut el: GBFVPlaintextOwned<BE> = module.plaintext(&encoder, 512, CT_BASE2K);
        with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(512, &encoder), |scratch| {
            module.gbfv_encode_slots_host(&mut el, &el_values, sparsity, &encoder, scratch)
        })
        .unwrap();
        let plain = DigitRemovalPlain {
            encoder,
            sparsity,
            messages,
            prepared,
            f,
            el,
            el_slots,
        };
        (plain, pt)
    }
}
