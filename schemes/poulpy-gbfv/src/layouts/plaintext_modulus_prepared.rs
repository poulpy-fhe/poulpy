//! The plaintext modulus prepared for the encryption of a ciphertext layout.

use std::sync::Arc;

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, RemEuclid},
};
use poulpy_core::layouts::{
    Base2K, Degree, GLWEInfos, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendMut, TorusPrecision,
};
use poulpy_hal::layouts::{Backend, Module};

use super::{GBFVPlaintextModulus, coeffs::upload_coeffs};

/// Guard bits of the inverse of `t` on the torus, beyond the ciphertext precision and the
/// growth of its product with a flattened plaintext.
const GUARD_BITS: usize = 10;

/// The plaintext modulus `t` and its inverse on the torus, prepared for the encryption of
/// ciphertexts of one layout `(n, base2k, k)`.
///
/// With `1/t = v / c`, the inverse is the torus polynomial `tau = frac(v / c)`, each
/// coefficient rounded to `K' = k + bits(n |t|_1) + 10` bits and embedded at degree `n`:
/// a plaintext `m` encrypts as `m tau mod 1` rounded to `k` bits. Dropping the integer parts
/// of `v / c` changes `m v / c` by an integer polynomial, nothing modulo 1. A flattened `m`
/// has `|m_i| <= |t|_1 / 2`, so the rounding of `tau` moves each coefficient of `m tau` by
/// less than `2^-(k + 10)`, far below the encryption noise. The characteristic `c` enters
/// only this precomputation, so it can have any size.
pub struct GBFVPlaintextModulusPrepared<BE: Backend> {
    ptxt_mod: Arc<GBFVPlaintextModulus>,
    tau: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
    n: Degree,
    base2k: Base2K,
    k: TorusPrecision,
}

impl<BE: Backend<ZnxWord = i64>> GBFVPlaintextModulusPrepared<BE> {
    /// Prepares `ptxt_mod` for the encryption of ciphertexts of the layout of `ct_infos`, on
    /// the backend of `module`.
    ///
    /// Errors when `t` does not live in the ring of degree `ct_infos.n()`.
    pub fn new<A: GLWEInfos>(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus, ct_infos: &A) -> Result<Self> {
        let (n, base2k, k): (usize, usize, usize) =
            (ct_infos.n().as_usize(), ct_infos.base2k().as_usize(), ct_infos.k().as_usize());
        ensure!(
            ptxt_mod.n() <= n,
            "gbfv encryption: plaintext modulus must live in the ciphertext ring"
        );
        let norm_1: UBig = ptxt_mod.ptxt_mod().iter().map(|&c| UBig::from(c.unsigned_abs())).sum();
        let tau_k: usize = k + (UBig::from(n) * norm_1).bit_len() + GUARD_BITS;
        let size: usize = tau_k.div_ceil(base2k);
        let pad: usize = size * base2k - tau_k;

        // `round(2^K' frac(v_i / c))`, from the residue of `v_i` modulo `c`, above the padding.
        let c: IBig = IBig::from(ptxt_mod.characteristic().clone());
        let twice_c: IBig = &c << 1;
        let stride: usize = n / ptxt_mod.n();
        let mut values: Vec<IBig> = vec![IBig::ZERO; n];
        for (index, v) in ptxt_mod.numerator().iter().enumerate() {
            let residue: IBig = IBig::from(v.rem_euclid(&c));
            let rounded: IBig = ((residue << (tau_k + 1)) + &c) / &twice_c;
            values[index * stride] = rounded << pad;
        }
        let mut tau: GLWEPlaintext<BE::OwnedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
            n: n.into(),
            base2k: base2k.into(),
            k: tau_k.into(),
        });
        upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut tau), &values);
        Ok(Self {
            ptxt_mod: Arc::new(ptxt_mod.clone()),
            tau,
            n: n.into(),
            base2k: base2k.into(),
            k: k.into(),
        })
    }
}

impl<BE: Backend> GBFVPlaintextModulusPrepared<BE> {
    /// The plaintext modulus.
    pub fn ptxt_mod(&self) -> &Arc<GBFVPlaintextModulus> {
        &self.ptxt_mod
    }

    /// The inverse of `t` on the torus, at the degree and `base2k` of the ciphertext layout.
    pub fn tau(&self) -> &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> {
        &self.tau
    }

    /// The torus plaintext an encryption scales the message into: the ciphertext layout
    /// without its mask.
    pub fn scaled_layout(&self) -> GLWEPlaintextLayout {
        GLWEPlaintextLayout {
            n: self.n,
            base2k: self.base2k,
            k: self.k,
        }
    }

    /// Whether the ciphertext layout of `ct_infos` is the one this modulus is prepared for.
    pub fn serves<A: GLWEInfos>(&self, ct_infos: &A) -> bool {
        ct_infos.n() == self.n && ct_infos.base2k() == self.base2k && ct_infos.k() == self.k
    }
}
