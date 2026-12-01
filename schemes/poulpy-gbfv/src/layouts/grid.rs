//! The grid `(1 / M) Z` of an integer plaintext modulus `M`, with the constants its rounding
//! multiplies by.

use std::{fmt, sync::Arc};

use anyhow::{Result, ensure};
use dashu_int::{IBig, UBig, ops::BitTest};
use poulpy_core::layouts::{
    Base2K, Degree, GLWEInfos, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWEToBackendMut, LWEInfos,
    TorusPrecision,
};
use poulpy_hal::layouts::{Backend, Module};

use super::{GBFVPlaintextModulus, coeffs::upload_coeffs};

/// The grid `(1 / M) Z` of an integer plaintext modulus `M`, such as the BFV modulus `p` or
/// `p^2` of bootstrapping, for ciphertexts of one `base2k` rounded to a precision of at most
/// `k`: the constants `M` and `C = round(2^K / M)`, `K = k + 2 bits(M) + 2`, as integer
/// plaintexts of degree 1 on the backend, each on whole digits one bit wider than its value,
/// uploaded once.
///
/// [`GBFVGridOps::gbfv_round_to_grid`](crate::api::GBFVGridOps::gbfv_round_to_grid) rounds
/// every coefficient of a ciphertext to the grid with two products by them, and records `M` as
/// the plaintext modulus of the result, which therefore shares the instance given here.
pub struct GBFVGrid<BE: Backend> {
    modulus: Arc<GBFVPlaintextModulus>,
    k: TorusPrecision,
    switch: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
    scale: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord>,
    scale_k: usize,
}

impl<BE: Backend> fmt::Debug for GBFVGrid<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVGrid")
            .field("modulus", self.modulus.characteristic())
            .field("base2k", &self.switch.base2k())
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

impl<BE: Backend<ZnxWord = i64>> GBFVGrid<BE> {
    /// The grid of the integer plaintext modulus `modulus`, `M` its characteristic, for
    /// ciphertexts of `base2k` rounded to a precision of at most `k`.
    ///
    /// Errors when `modulus` is not an integer, or `base2k` or `k` is zero.
    pub fn new(module: &Module<BE>, modulus: &Arc<GBFVPlaintextModulus>, base2k: Base2K, k: TorusPrecision) -> Result<Self> {
        ensure!(modulus.n() == 1, "grid: the modulus must be an integer");
        ensure!(
            base2k.as_usize() > 0 && k.as_usize() > 0,
            "grid: base2k and the precision must be positive"
        );
        let m: &UBig = modulus.characteristic();
        let bits: usize = m.bit_len();
        let scale_k: usize = k.as_usize() + 2 * bits + 2;
        // `round(2^K / M)`, no tie: `M` is odd, or a power of two that divides `2^K`.
        let c: UBig = ((UBig::ONE << scale_k) + (m >> 1)) / m;
        let constant = |value: &UBig| {
            let width: usize = (value.bit_len() + 1).next_multiple_of(base2k.as_usize());
            let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&GLWEPlaintextLayout {
                n: Degree(1),
                base2k,
                k: TorusPrecision(width as u32),
            });
            upload_coeffs::<BE>(
                &mut GLWEToBackendMut::<BE>::to_backend_mut(&mut pt),
                &[IBig::from(value.clone())],
            );
            pt
        };
        Ok(Self {
            modulus: modulus.clone(),
            k,
            switch: constant(m),
            scale: constant(&c),
            scale_k,
        })
    }
}

impl<BE: Backend> GBFVGrid<BE> {
    /// The plaintext modulus `M`.
    pub fn modulus(&self) -> &Arc<GBFVPlaintextModulus> {
        &self.modulus
    }

    /// The `base2k` of the ciphertexts the grid rounds.
    pub fn base2k(&self) -> Base2K {
        self.switch.base2k()
    }

    /// The largest precision the grid rounds to.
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

    /// The layout of `a` on the grid's `base2k` at the width of `M`, holding `rnd(M x) / 2^w_M`.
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
