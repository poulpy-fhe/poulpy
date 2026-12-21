//! The raise of a plaintext modulus `t` to a multiple `t_sq = u t`, which divides a ciphertext
//! by `u`, with the constants the division multiplies by.

use std::fmt;

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, Gcd, UnsignedAbs},
};
use poulpy_core::layouts::{
    Base2K, Degree, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendMut, LWEInfos,
    TorusPrecision,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    layouts::{
        GBFVPlaintextModulus, GBFVPlaintextModulusId,
        coeffs::{balanced_width, upload_coeffs_host},
    },
    numerics::negacyclic_mul,
};

/// The raise of the plaintext modulus `t` to a multiple `t_sq = u t`, such as a generator of
/// `(t^2)`, for ciphertexts of one `base2k` written at a precision of at most `k`: the
/// constants `v` and `C = round(2^K / d)`, `1 / u = v / d` with `v` a ring element and `d` a
/// positive integer with no common factor, `K = k + bits(|v|_1) + 2`, as integer plaintexts
/// uploaded once, `v` at the degree of `t` and `t_sq` and `C` of degree 1.
///
/// [`GBFVRaisePtxtModOps::gbfv_raise_ptxt_mod`](crate::api::GBFVRaisePtxtModOps::gbfv_raise_ptxt_mod)
/// divides a ciphertext under `t` by `u` with two products by them and records `t_sq`: a
/// ciphertext of `m` becomes one of `m + t r` under `t_sq`, `r` a ring element, which decrypts
/// to `m` modulo `t`.
pub struct GBFVRaisePtxtModPrepared<BE: Backend> {
    t: GBFVPlaintextModulusId,
    t_square: GBFVPlaintextModulus,
    k: TorusPrecision,
    multiplier: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
    scale: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
    scale_k: usize,
}

impl<BE: Backend> fmt::Debug for GBFVRaisePtxtModPrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVRaisePtxtModPrepared")
            .field("t_square", &self.t_square.ptxt_mod())
            .field("base2k", &self.multiplier.base2k())
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVRaisePtxtModPrepared<BE> {
    /// The raise of the plaintext modulus `t` to `t_square`, for ciphertexts of `base2k` written
    /// at a precision of at most `k`. Its two constants are computed on the host and uploaded
    /// once.
    ///
    /// Errors when `t_square` is not a multiple of `t`, `t` and `t_square` lie in a ring of a
    /// higher degree than the module's, or `base2k` or `k` is zero.
    pub fn new_host(
        module: &Module<BE>,
        t: &GBFVPlaintextModulus,
        t_square: &GBFVPlaintextModulus,
        base2k: Base2K,
        k: TorusPrecision,
    ) -> Result<Self> {
        ensure!(
            t.ideal_contains(t_square.ptxt_mod()),
            "raise ptxt mod: t_sq must be a multiple of t"
        );
        let degree: usize = t.n().max(t_square.n());
        ensure!(
            degree <= module.n(),
            "raise ptxt mod: t and t_sq lie in a ring above the module degree"
        );
        ensure!(
            base2k.as_usize() > 0 && k.as_usize() > 0,
            "raise ptxt mod: base2k and the precision must be positive"
        );
        // `1 / u = t / t_sq = t numerator(t_sq) / characteristic(t_sq)`, reduced by the content.
        let numerator: Vec<IBig> = negacyclic_mul(t.ptxt_mod(), t_square.numerator());
        let content: UBig = numerator
            .iter()
            .fold(t_square.characteristic().clone(), |g, c| g.gcd(c.unsigned_abs()));
        let content_signed: IBig = IBig::from(content.clone());
        let v: Vec<IBig> = numerator.iter().map(|c| c / &content_signed).collect();
        let d: UBig = t_square.characteristic() / &content;
        let norm: UBig = v.iter().map(|c| c.unsigned_abs()).sum();
        let scale_k: usize = k.as_usize() + norm.bit_len() + 2;
        let c: UBig = ((UBig::ONE << scale_k) + (&d >> 1)) / &d;
        let constant = |values: &[IBig], width: usize| {
            let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                n: Degree(values.len() as u32),
                base2k,
                k: TorusPrecision(width.next_multiple_of(base2k.as_usize()) as u32),
            });
            upload_coeffs_host::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt), values);
            pt
        };
        // `v` is held at a width above both `|v|_1` and `d`: the product of a ciphertext by it
        // then does not wrap, and the offset of the product by `C` is not negative.
        let multiplier_bits: usize = norm.bit_len().max(d.bit_len());
        Ok(Self {
            t: t.id(),
            t_square: t_square.clone(),
            k,
            multiplier: constant(&v, balanced_width(multiplier_bits)),
            scale: constant(&[IBig::from(c.clone())], balanced_width(c.bit_len())),
            scale_k,
        })
    }
}

impl<BE: Backend> GBFVRaisePtxtModPrepared<BE> {
    /// The identifier of the plaintext modulus `t` of the ciphertexts the raise accepts.
    pub(crate) fn t(&self) -> GBFVPlaintextModulusId {
        self.t
    }

    /// The plaintext modulus `t_sq` the raise records.
    pub fn t_square(&self) -> &GBFVPlaintextModulus {
        &self.t_square
    }

    /// The `base2k` of the ciphertexts the raise divides.
    pub fn base2k(&self) -> Base2K {
        self.multiplier.base2k()
    }

    /// The largest precision the raise writes.
    pub fn k(&self) -> TorusPrecision {
        self.k
    }

    /// The constant `v`.
    pub(crate) fn multiplier(&self) -> &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> {
        &self.multiplier
    }

    /// The constant `round(2^K / d)`.
    pub(crate) fn scale(&self) -> &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> {
        &self.scale
    }

    /// The layout of the product of `a` by `v`, held at the width `w_v` of `v` above the
    /// precision of `a`, so that it is exact: `a v / 2^w_v`.
    pub(crate) fn multiplied_layout<A: GLWEInfos>(&self, a_infos: &A) -> GLWELayout {
        GLWELayout {
            n: a_infos.n(),
            base2k: self.multiplier.base2k(),
            k: a_infos.k() + self.multiplier.max_k(),
            rank: a_infos.rank(),
        }
    }

    /// The offset of the product by `round(2^K / d)`, which multiplies it by `2^-K` with the
    /// `2^w_v` the product by `v` is held at.
    pub(crate) fn scale_offset(&self) -> usize {
        self.scale.max_k().as_usize() + self.multiplier.max_k().as_usize() - self.scale_k
    }
}

#[cfg(test)]
mod tests {
    use poulpy_core::layouts::GLWEToBackendRef;
    use poulpy_hal::layouts::HostBytesBackend;

    use super::*;
    use crate::layouts::coeffs::download_coeffs_host;

    type BE = HostBytesBackend;

    fn coeffs(pt: &GLWEPlaintext<<BE as Backend>::OwnedBuf, i64>) -> Vec<IBig> {
        download_coeffs_host::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(pt)).0
    }

    fn ints(coeffs: &[i64]) -> Vec<IBig> {
        coeffs.iter().map(|&c| IBig::from(c)).collect()
    }

    /// For `t = Y + 2` in `Z[Y]/(Y^2 + 1)`, of characteristic 5, and `t_sq = t^2 = 4 Y + 3`,
    /// `1 / u = 1 / t = (2 - Y) / 5`: `v` and `C` read back, and `v t_sq = d t`.
    #[test]
    fn constants_hold_the_inverse_of_the_factor() {
        let module: Module<BE> = Module::new(16);
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[2, 1]).unwrap();
        let t_square: GBFVPlaintextModulus = t.square().unwrap();
        let raise: GBFVRaisePtxtModPrepared<BE> =
            GBFVRaisePtxtModPrepared::new_host(&module, &t, &t_square, 13usize.into(), 40usize.into()).unwrap();
        let v: Vec<IBig> = coeffs(raise.multiplier());
        assert_eq!(v, ints(&[2, -1]));
        let d: IBig = IBig::from(5);
        assert_eq!(
            negacyclic_mul(&v, t_square.ptxt_mod()),
            t.ptxt_mod().iter().map(|c| c * &d).collect::<Vec<IBig>>()
        );
        let c: UBig = ((UBig::ONE << raise.scale_k) + UBig::from(2u8)) / UBig::from(5u8);
        assert_eq!(coeffs(raise.scale()), vec![IBig::from(c)]);
    }

    /// The raise refuses a `t_sq` that `t` does not divide, a ring above the module degree, and a
    /// zero precision.
    #[test]
    fn refuses_invalid_moduli() {
        let module: Module<BE> = Module::new(4);
        let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[2, 1, 0, 0]).unwrap();
        let raise = |t_square: &GBFVPlaintextModulus, k: usize| {
            GBFVRaisePtxtModPrepared::<BE>::new_host(&module, &t, t_square, 13usize.into(), k.into())
        };
        assert!(raise(&t.square().unwrap(), 40).is_ok());
        assert_eq!(
            raise(&GBFVPlaintextModulus::new(&[3, 1, 0, 0]).unwrap(), 40)
                .unwrap_err()
                .to_string(),
            "raise ptxt mod: t_sq must be a multiple of t"
        );
        let wide: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[2, 1, 0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(
            GBFVRaisePtxtModPrepared::<BE>::new_host(&module, &wide, &wide.square().unwrap(), 13usize.into(), 40usize.into())
                .unwrap_err()
                .to_string(),
            "raise ptxt mod: t and t_sq lie in a ring above the module degree"
        );
        assert_eq!(
            raise(&t.square().unwrap(), 0).unwrap_err().to_string(),
            "raise ptxt mod: base2k and the precision must be positive"
        );
    }
}
