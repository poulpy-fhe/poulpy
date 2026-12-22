//! The four plaintext moduli of GBFV bootstrapping and their shared batch encoder.

use std::fmt;

use anyhow::{Result, anyhow, ensure};
use poulpy_core::layouts::GLWEToBackendMut;
use poulpy_hal::layouts::Module;

use crate::{
    layouts::{GBFVBatchEncoder, GBFVPlaintextModulus, GBFVPlaintextModulusId, SetGBFVInfos},
    oep::GBFVEncodingImpl,
};

/// One of the four plaintext moduli of [`GBFVBootstrappingModuli`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GBFVBootstrappingModulus {
    /// The GBFV modulus `t`.
    T,
    /// A generator of the square `(t^2)` of the ideal of `t`: `t^2` itself, or the generator
    /// the user gave ([`GBFVBootstrappingModuli::with_t_square`]).
    TSquare,
    /// The BFV modulus `p`, the characteristic of `t`.
    P,
    /// Its square `p^2`.
    PSquare,
}

impl GBFVBootstrappingModulus {
    /// The four moduli, in the order `t`, `t_sq`, `p`, `p^2`.
    pub const ALL: [Self; 4] = [Self::T, Self::TSquare, Self::P, Self::PSquare];
}

/// The plaintext moduli bootstrapping switches between, with the one batch encoder they share:
/// the GBFV modulus `t`, a generator `t_sq` of the ideal `(t^2)`, and the BFV moduli `p` and
/// `p^2`, `p` the prime characteristic of `t`. Ring bootstrapping uses all four, field
/// bootstrapping `t` and `p`.
///
/// `t_sq` is `t^2` ([`Self::new`]) or a generator the user gives ([`Self::with_t_square`]),
/// typically a short one: any generator `u t^2`, `u` a unit, defines the same plaintext ring
/// and slots, while the noise of the operations under it grows with its size. Everything
/// built from the moduli reads `t_sq` from them.
///
/// The encoder is built from `t`, so its root of unity is a root of `t`, and the other three
/// moduli vanish at that root modulo their characteristic (`p`, `p^2`, `p` and `p^2`), so their
/// slots line up and all four encode with [`Self::encoder`] (see
/// [`GBFVBatchEncoder::supports`]).
///
/// A ciphertext under one of them records its identifier, which [`Self::find`] maps back to it.
pub struct GBFVBootstrappingModuli<BE: GBFVEncodingImpl> {
    encoder: GBFVBatchEncoder<BE>,
    t: GBFVPlaintextModulus,
    t_square: GBFVPlaintextModulus,
    p: GBFVPlaintextModulus,
    p_square: GBFVPlaintextModulus,
}

impl<BE: GBFVEncodingImpl> fmt::Debug for GBFVBootstrappingModuli<BE> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GBFVBootstrappingModuli")
            .field("t", &self.t.ptxt_mod())
            .field("p", self.encoder.characteristic())
            .field("max_hensel_exponent", &self.encoder.max_hensel_exponent())
            .field("log_n", &self.encoder.log_n())
            .finish_non_exhaustive()
    }
}

impl<BE: GBFVEncodingImpl> GBFVBootstrappingModuli<BE> {
    /// Builds the batch encoder of `ptxt_mod` with the maximum Hensel lifting exponent
    /// `max_hensel_exponent` and the maximum ring degree `n = 2^log_n`, as
    /// [`GBFVBatchEncoder::new`] does, and derives `t_sq = t^2`
    /// ([`GBFVPlaintextModulus::square`]), `p` and `p^2`
    /// ([`GBFVBatchEncoder::characteristic_modulus`]).
    ///
    /// # Errors
    ///
    /// When `max_hensel_exponent` is below `2`, which the moduli of characteristic `p^2` need,
    /// and when [`GBFVBatchEncoder::new`] refuses the parameters.
    pub fn new(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus, max_hensel_exponent: usize, log_n: usize) -> Result<Self> {
        Self::build(module, ptxt_mod, None, max_hensel_exponent, log_n)
    }

    /// [`Self::new`] with the generator `t_square` of the ideal `(t^2)` in place of `t^2`, for
    /// instance a short one, found offline, which keeps the noise of the operations under it
    /// smaller. It lives in any subring of degree at most `n`, not necessarily that of `t`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], and when `t_square` does not generate the ideal `(t^2)` (it has another
    /// characteristic, or one of `t_square` and `t^2` lies outside the ideal of the other) or
    /// lives in a ring of degree above `n`,
    /// so that the encoder does not support it.
    pub fn with_t_square(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        t_square: &GBFVPlaintextModulus,
        max_hensel_exponent: usize,
        log_n: usize,
    ) -> Result<Self> {
        Self::build(module, ptxt_mod, Some(t_square), max_hensel_exponent, log_n)
    }

    fn build(
        module: &Module<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        t_square: Option<&GBFVPlaintextModulus>,
        max_hensel_exponent: usize,
        log_n: usize,
    ) -> Result<Self> {
        ensure!(
            max_hensel_exponent >= 2,
            "bootstrapping moduli: the hensel lifting exponent must be at least 2"
        );
        // One encoder, built from `t`, serves all four moduli, so that they keep reusing the same
        // root of unity and their slots line up. The root is determined deterministically, but
        // from the modulus the encoder is built from: a separate encoder per modulus is not
        // guaranteed to pick the same root (one built from `p`, at which every root vanishes,
        // would take `w_0` itself instead of the root of `t`).
        let encoder: GBFVBatchEncoder<BE> = GBFVBatchEncoder::new(module, ptxt_mod, max_hensel_exponent, log_n)?;
        let square: GBFVPlaintextModulus = ptxt_mod.square()?;
        let t_square: GBFVPlaintextModulus = match t_square {
            None => square,
            Some(t_square) => {
                ensure!(
                    t_square.generates_same_ideal(&square),
                    "bootstrapping moduli: t_square must generate the ideal of t^2"
                );
                ensure!(
                    encoder.supports(t_square),
                    "bootstrapping moduli: t_square must live in the ring of the encoder"
                );
                t_square.clone()
            }
        };
        let p: GBFVPlaintextModulus = encoder.characteristic_modulus(1)?;
        let p_square: GBFVPlaintextModulus = encoder.characteristic_modulus(2)?;
        debug_assert!(
            [ptxt_mod, &t_square, &p, &p_square].iter().all(|m| encoder.supports(m)),
            "the derived moduli share the encoder of t"
        );
        Ok(Self {
            encoder,
            t: ptxt_mod.clone(),
            t_square,
            p,
            p_square,
        })
    }

    /// The batch encoder of `t`, shared by the four moduli.
    pub fn encoder(&self) -> &GBFVBatchEncoder<BE> {
        &self.encoder
    }

    /// The GBFV plaintext modulus `t`.
    pub fn t(&self) -> &GBFVPlaintextModulus {
        &self.t
    }

    /// The generator `t_sq` of the ideal `(t^2)`, of characteristic `p^2`: `t^2` or the one
    /// given to [`Self::with_t_square`].
    pub fn t_square(&self) -> &GBFVPlaintextModulus {
        &self.t_square
    }

    /// The BFV plaintext modulus `p`, the characteristic of `t`.
    pub fn p(&self) -> &GBFVPlaintextModulus {
        &self.p
    }

    /// The BFV plaintext modulus `p^2`.
    pub fn p_square(&self) -> &GBFVPlaintextModulus {
        &self.p_square
    }

    /// The modulus `which`.
    pub fn get(&self, which: GBFVBootstrappingModulus) -> &GBFVPlaintextModulus {
        match which {
            GBFVBootstrappingModulus::T => &self.t,
            GBFVBootstrappingModulus::TSquare => &self.t_square,
            GBFVBootstrappingModulus::P => &self.p,
            GBFVBootstrappingModulus::PSquare => &self.p_square,
        }
    }

    /// The one of the four moduli of identifier `id`, if any: the modulus a ciphertext under
    /// one of them records.
    pub fn find(&self, id: GBFVPlaintextModulusId) -> Option<&GBFVPlaintextModulus> {
        GBFVBootstrappingModulus::ALL
            .iter()
            .map(|&which| self.get(which))
            .find(|t| t.id() == id)
    }

    /// Switches `res` to the modulus `target`.
    ///
    /// The switch reinterprets the ciphertext under another of the four moduli: its phase, data
    /// and canonical flag are unchanged, it records the identifier of `target` and, as
    /// an evaluation output, no noise estimate. A ciphertext of `m / M` under the modulus `M` is
    /// then one of `(M' / M) m / M'` under the target `M'`: from `t` to `p` the message becomes
    /// `beta m`, `beta = p / t` a ring element, and from `p` back to `t` a message `beta m`
    /// becomes `m`. The message stays exact only when `(M' / M) m` is a ring element; the switch
    /// checks neither that nor the noise budget, which is relative to `1 / M'` afterwards.
    ///
    /// The moduli share one batch encoder, so the switch keeps the slots aligned. No backend
    /// data is read or written, so the switch takes no module and no scratch.
    ///
    /// # Errors
    ///
    /// Before writing, when the ciphertext records no plaintext modulus, or one that is none of
    /// the four moduli.
    pub fn switch_ptxt_mod<D>(&self, res: &mut D, target: GBFVBootstrappingModulus) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + SetGBFVInfos,
    {
        const OP: &str = "plaintext modulus switch";
        let recorded = res
            .ptxt_mod_id()
            .ok_or_else(|| anyhow!("{OP}: the ciphertext records no plaintext modulus"))?;
        ensure!(
            self.find(recorded).is_some(),
            "{OP}: the ciphertext records none of the bootstrapping moduli"
        );
        res.set_ptxt_mod_id(self.get(target).id());
        res.set_noise(None);
        Ok(())
    }
}
