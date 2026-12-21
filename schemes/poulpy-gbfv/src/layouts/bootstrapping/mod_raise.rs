//! The mod raise to an integer plaintext modulus `M`, which rounds a ciphertext to the grid
//! `(1 / M) Z`, with the constants its rounding multiplies by.

use std::fmt;

use anyhow::{Result, ensure};
use dashu_int::{
    IBig, UBig,
    ops::{BitTest, PowerOfTwo, SquareRoot},
};
use poulpy_core::layouts::{
    Base2K, Degree, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendMut, LWEInfos,
    TorusPrecision,
};
use poulpy_hal::layouts::{Backend, Module};

use crate::layouts::{
    GBFVPlaintextModulus, GBFVPlaintextModulusId,
    coeffs::{balanced_width, upload_coeffs_host},
};

/// The mod raise to an integer plaintext modulus `M`, such as the BFV modulus `p` or `p^2` of
/// bootstrapping, of ciphertexts under the integer `sqrt(M)`, `M` or `M^2`, for ciphertexts of
/// one `base2k` rounded to a precision of at most `k`: the
/// constants `M` and `C = round(2^K / M)`, `K = k + 2 bits(M) + 2`, as integer plaintexts of
/// degree 1 on the backend, each on the whole digits of the balanced width of its value,
/// uploaded once.
///
/// The mod up of [`GBFVModUpImpl`](crate::oep::GBFVModUpImpl) rounds every coefficient of a
/// ciphertext to the grid `(1 / M) Z` with two products by them, a modulus switch to `M` and a
/// scaling back, and records `M` as the plaintext modulus of the result;
/// [`GBFVBootstrappingOps::gbfv_mod_raise`](crate::api::GBFVBootstrappingOps::gbfv_mod_raise),
/// the mod raise of bootstrapping, runs that mod up between the two switches of the
/// sparse-secret encapsulation.
pub struct GBFVModRaisePrepared<BE: Backend> {
    modulus: GBFVPlaintextModulus,
    /// The identifiers of the integer plaintext moduli `c` and `-c`, `c` one of `sqrt(M)` (when
    /// an integer), `M` and `M^2`, of the ciphertexts the mod raise accepts.
    sources: Vec<GBFVPlaintextModulusId>,
    k: TorusPrecision,
    switch: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
    scale: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
    scale_k: usize,
}

impl<BE: Backend> fmt::Debug for GBFVModRaisePrepared<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVModRaisePrepared")
            .field("modulus", self.modulus.characteristic())
            .field("base2k", &self.switch.base2k())
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVModRaisePrepared<BE> {
    /// The mod raise to the integer plaintext modulus `modulus`, `M` its characteristic, for
    /// ciphertexts of `base2k` rounded to a precision of at most `k`. Its two constants are
    /// computed on the host and uploaded once.
    ///
    /// Errors when `modulus` is not an integer, its characteristic `M` is even but not a power
    /// of two, for which `round(2^K / M)` may tie and the rounding to the grid `(1 / M) Z` is
    /// not exact, or `base2k` or `k` is zero.
    pub fn new_host(module: &Module<BE>, modulus: &GBFVPlaintextModulus, base2k: Base2K, k: TorusPrecision) -> Result<Self> {
        ensure!(modulus.n() == 1, "mod raise: the modulus must be an integer");
        let m: &UBig = modulus.characteristic();
        ensure!(
            m.bit(0) || m.is_power_of_two(),
            "mod raise: the modulus must be odd or a power of two"
        );
        ensure!(
            base2k.as_usize() > 0 && k.as_usize() > 0,
            "mod raise: base2k and the precision must be positive"
        );
        let bits: usize = m.bit_len();
        let scale_k: usize = k.as_usize() + 2 * bits + 2;
        // `round(2^K / M)` has no tie: `M` is odd, or a power of two that divides `2^K`.
        let c: UBig = ((UBig::ONE << scale_k) + (m >> 1)) / m;
        let constant = |value: &UBig| {
            let width: usize = balanced_width(value.bit_len()).next_multiple_of(base2k.as_usize());
            let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                n: Degree(1),
                base2k,
                k: TorusPrecision(width as u32),
            });
            upload_coeffs_host::<BE>(
                &mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt),
                &[IBig::from(value.clone())],
            );
            pt
        };
        // The rounding to `(1 / M) Z` keeps the phase, whatever the modulus `c` it was read under:
        // a message `x` under `c` becomes `(M / c) x` under `M`, `p x` from `p` to `p^2`, `x` from
        // `M` and `x / p`, with its fractional part as noise, from `p^2` to `p`.
        let root: UBig = m.sqrt();
        let sources: Vec<GBFVPlaintextModulusId> = [(&root * &root == *m).then_some(root), Some(m.clone()), Some(m * m)]
            .into_iter()
            .flatten()
            .flat_map(|p| {
                let p: IBig = IBig::from(p);
                [
                    GBFVPlaintextModulusId::of(std::slice::from_ref(&p)),
                    GBFVPlaintextModulusId::of(&[-p]),
                ]
            })
            .collect();
        Ok(Self {
            modulus: modulus.clone(),
            sources,
            k,
            switch: constant(m),
            scale: constant(&c),
            scale_k,
        })
    }
}

impl<BE: Backend> GBFVModRaisePrepared<BE> {
    /// The plaintext modulus `M`.
    pub fn modulus(&self) -> &GBFVPlaintextModulus {
        &self.modulus
    }

    /// Whether `id` identifies an integer plaintext modulus `c`, `c^2 = M`, `c = M` or
    /// `c = M^2` (up to sign), of a ciphertext the mod raise accepts.
    pub(crate) fn raises_from(&self, id: GBFVPlaintextModulusId) -> bool {
        self.sources.contains(&id)
    }

    /// The `base2k` of the ciphertexts the mod raise rounds.
    pub fn base2k(&self) -> Base2K {
        self.switch.base2k()
    }

    /// The largest precision the mod raise rounds to.
    pub fn k(&self) -> TorusPrecision {
        self.k
    }

    /// The constant `M`.
    pub(crate) fn switch(&self) -> &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> {
        &self.switch
    }

    /// The constant `round(2^K / M)`.
    pub(crate) fn scale(&self) -> &GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> {
        &self.scale
    }

    /// The layout of `a` on the mod raise's `base2k` at the width of `M`, holding
    /// `rnd(M x) / 2^w_M`.
    pub(crate) fn switched_layout<A: GLWEInfos>(&self, a_infos: &A) -> GLWELayout {
        GLWELayout {
            n: a_infos.n(),
            base2k: self.switch.base2k(),
            k: self.switch.max_k(),
            rank: a_infos.rank(),
        }
    }

    /// The offset of the product by `round(2^K / M)`, which multiplies it by `2^-K` with the
    /// `2^w_M` the switched ciphertext is held at.
    pub(crate) fn scale_offset(&self) -> usize {
        self.scale.max_k().as_usize() + self.switch.max_k().as_usize() - self.scale_k
    }
}

#[cfg(test)]
mod tests {
    use poulpy_core::layouts::GLWEToBackendRef;
    use poulpy_hal::layouts::HostBytesBackend;

    use super::*;
    use crate::layouts::coeffs::download_coeffs_host;

    type BE = HostBytesBackend;

    fn integer(pt: &GLWEPlaintext<<BE as Backend>::OwnedBuf, i64>) -> IBig {
        download_coeffs_host::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(pt)).0[0].clone()
    }

    /// At `base2k = 13` and `k = 44`, `C = round(2^80 / 65537)` is `2^64 - 2^48 + ...`:
    /// `bits(C) + 1` is five whole digits, whose balanced form tops out below `C`. Both constants
    /// read back.
    #[test]
    fn constants_hold_their_values_in_balanced_digits() {
        let module: Module<BE> = Module::new(8);
        let modulus: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[65_537]).unwrap();
        for (base2k, k) in [(13usize, 44usize), (17, 60), (2, 30)] {
            let mod_raise: GBFVModRaisePrepared<BE> =
                GBFVModRaisePrepared::new_host(&module, &modulus, base2k.into(), k.into()).unwrap();
            let m: UBig = UBig::from(65_537u32);
            let c: UBig = ((UBig::ONE << mod_raise.scale_k) + (&m >> 1)) / &m;
            assert_eq!(integer(mod_raise.switch()), IBig::from(m), "base2k={base2k}, k={k}: M wraps");
            assert_eq!(integer(mod_raise.scale()), IBig::from(c), "base2k={base2k}, k={k}: C wraps");
        }
    }

    /// The mod raise takes an odd `M` and a power of two, and refuses an even `M` that is not one,
    /// and a non-integer modulus.
    #[test]
    fn refuses_an_even_modulus_not_a_power_of_two() {
        let module: Module<BE> = Module::new(8);
        let mod_raise = |coeffs: &[i64]| {
            GBFVModRaisePrepared::<BE>::new_host(
                &module,
                &GBFVPlaintextModulus::new(coeffs).unwrap(),
                17usize.into(),
                40usize.into(),
            )
        };
        for m in [3, 65_537, 2, 1 << 20] {
            assert!(mod_raise(&[m]).is_ok(), "M={m}");
        }
        for m in [6, 12, 65_538] {
            assert_eq!(
                mod_raise(&[m]).unwrap_err().to_string(),
                "mod raise: the modulus must be odd or a power of two",
                "M={m}"
            );
        }
        assert_eq!(
            mod_raise(&[-2, 1]).unwrap_err().to_string(),
            "mod raise: the modulus must be an integer"
        );
    }
}
