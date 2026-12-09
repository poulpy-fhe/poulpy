//! The four plaintext moduli of GBFV bootstrapping and their shared batch encoder.

use std::{fmt, sync::Arc};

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
    /// Its square `t^2`.
    TSquare,
    /// The BFV modulus `p`, the characteristic of `t`.
    P,
    /// Its square `p^2`.
    PSquare,
}

impl GBFVBootstrappingModulus {
    /// The four moduli, in the order `t`, `t^2`, `p`, `p^2`.
    pub const ALL: [Self; 4] = [Self::T, Self::TSquare, Self::P, Self::PSquare];
}

/// The plaintext moduli bootstrapping switches between, with the one batch encoder they share:
/// the GBFV modulus `t`, its square `t^2`, and the BFV moduli `p` and `p^2`, `p` the prime
/// characteristic of `t`. Ring bootstrapping uses all four, field bootstrapping `t` and `p`.
///
/// The encoder is built from `t`, so its root of unity is a root of `t`, and the other three
/// moduli are derived from `t` and the encoder: each vanishes at that root modulo its
/// characteristic (`p`, `p^2`, `p` and `p^2`), so their slots line up and all four encode with
/// [`Self::encoder`] (see [`GBFVBatchEncoder::supports`]).
///
/// A ciphertext under one of them records its identifier, which [`Self::find`] maps back to it.
pub struct GBFVBootstrappingModuli<BE: GBFVEncodingImpl> {
    encoder: GBFVBatchEncoder<BE>,
    t: Arc<GBFVPlaintextModulus>,
    t_square: Arc<GBFVPlaintextModulus>,
    p: Arc<GBFVPlaintextModulus>,
    p_square: Arc<GBFVPlaintextModulus>,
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
    /// [`GBFVBatchEncoder::new`] does, and derives `t^2`
    /// ([`GBFVPlaintextModulus::square`]), `p` and `p^2`
    /// ([`GBFVBatchEncoder::characteristic_modulus`]).
    ///
    /// # Errors
    ///
    /// When `max_hensel_exponent` is below `2`, which the moduli of characteristic `p^2` need,
    /// and when [`GBFVBatchEncoder::new`] refuses the parameters.
    pub fn new(module: &Module<BE>, ptxt_mod: &GBFVPlaintextModulus, max_hensel_exponent: usize, log_n: usize) -> Result<Self> {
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
        let t_square: GBFVPlaintextModulus = ptxt_mod.square()?;
        let p: GBFVPlaintextModulus = encoder.characteristic_modulus(1)?;
        let p_square: GBFVPlaintextModulus = encoder.characteristic_modulus(2)?;
        debug_assert!(
            [ptxt_mod, &t_square, &p, &p_square].iter().all(|m| encoder.supports(m)),
            "the derived moduli share the encoder of t"
        );
        Ok(Self {
            encoder,
            t: Arc::new(ptxt_mod.clone()),
            t_square: Arc::new(t_square),
            p: Arc::new(p),
            p_square: Arc::new(p_square),
        })
    }

    /// The batch encoder of `t`, shared by the four moduli.
    pub fn encoder(&self) -> &GBFVBatchEncoder<BE> {
        &self.encoder
    }

    /// The GBFV plaintext modulus `t`.
    pub fn t(&self) -> &Arc<GBFVPlaintextModulus> {
        &self.t
    }

    /// The square `t^2`, of characteristic `p^2`.
    pub fn t_square(&self) -> &Arc<GBFVPlaintextModulus> {
        &self.t_square
    }

    /// The BFV plaintext modulus `p`, the characteristic of `t`.
    pub fn p(&self) -> &Arc<GBFVPlaintextModulus> {
        &self.p
    }

    /// The BFV plaintext modulus `p^2`.
    pub fn p_square(&self) -> &Arc<GBFVPlaintextModulus> {
        &self.p_square
    }

    /// The modulus `which`.
    pub fn get(&self, which: GBFVBootstrappingModulus) -> &Arc<GBFVPlaintextModulus> {
        match which {
            GBFVBootstrappingModulus::T => &self.t,
            GBFVBootstrappingModulus::TSquare => &self.t_square,
            GBFVBootstrappingModulus::P => &self.p,
            GBFVBootstrappingModulus::PSquare => &self.p_square,
        }
    }

    /// The one of the four moduli of identifier `id`, if any: the modulus a ciphertext under
    /// one of them records.
    pub fn find(&self, id: GBFVPlaintextModulusId) -> Option<&Arc<GBFVPlaintextModulus>> {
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
