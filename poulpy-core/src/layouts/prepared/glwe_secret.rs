use poulpy_hal::layouts::SvpPPolToBackendMut;
use poulpy_hal::layouts::SvpPPolToBackendRef;
use poulpy_hal::layouts::{Backend, Data, DataView, Ring, Standard, SvpPPol, SvpPPolLayoutCompatible, ZnxInfos};

use crate::{
    GetDistribution, GetDistributionMut,
    dist::Distribution,
    layouts::{Base2K, Degree, GLWEInfos, LWEInfos, Rank},
};

/// DFT-domain (prepared) variant of [`GLWESecret`](crate::layouts::GLWESecret).
///
/// Stores the GLWE secret key with polynomials in the frequency domain
/// for fast multiplication during encryption and decryption. Tied to a
/// specific backend via `B: Backend`.
pub struct GLWESecretPrepared<D: Data, B: Backend, Rg: Ring = Standard> {
    pub(crate) data: SvpPPol<D, B::DftWord, B, Rg>,
    /// Distribution the base secret was sampled from, carried over from the
    /// coefficient-domain secret. Preparation is a change of representation,
    /// so the tag applies unchanged. See [`Distribution`].
    pub(crate) dist: Distribution,
}

pub type GLWESecretPreparedBackendRef<'a, B, Rg = Standard> = GLWESecretPrepared<<B as Backend>::BufRef<'a>, B, Rg>;
pub type GLWESecretPreparedBackendMut<'a, B, Rg = Standard> = GLWESecretPrepared<<B as Backend>::BufMut<'a>, B, Rg>;

impl<D: Data, BE: Backend, Rg: Ring> GetDistribution for GLWESecretPrepared<D, BE, Rg> {
    fn dist(&self) -> &Distribution {
        &self.dist
    }
}

impl<D: Data, BE: Backend, Rg: Ring> GetDistributionMut for GLWESecretPrepared<D, BE, Rg> {
    fn dist_mut(&mut self) -> &mut Distribution {
        &mut self.dist
    }
}

impl<D: Data, B: Backend, Rg: Ring> LWEInfos for GLWESecretPrepared<D, B, Rg> {
    fn base2k(&self) -> Base2K {
        Base2K(0)
    }

    fn n(&self) -> Degree {
        Degree(self.data.n() as u32)
    }

    fn max_size(&self) -> usize {
        self.data.size()
    }
    fn k(&self) -> crate::layouts::TorusPrecision {
        unimplemented!("this method is not defined on secrets")
    }
}

impl<D: Data, B: Backend, Rg: Ring> GLWEInfos for GLWESecretPrepared<D, B, Rg> {
    fn rank(&self) -> Rank {
        Rank(self.data.cols() as u32)
    }
}

impl<D: Data, B: Backend, Rg: Ring> GLWESecretPrepared<D, B, Rg> {
    pub fn n(&self) -> Degree {
        Degree(self.data.n() as u32)
    }

    pub fn rank(&self) -> Rank {
        Rank(self.data.cols() as u32)
    }

    /// Returns a shared reference to the underlying [`SvpPPol`].
    pub fn data(&self) -> &SvpPPol<D, B::DftWord, B, Rg> {
        &self.data
    }
}

impl<'a, B: Backend + 'a, Rg: Ring> GLWESecretPreparedBackendRef<'a, B, Rg> {
    /// Borrow another backend's prepared secret without copying or preparing it again.
    /// The receiving backend declares scalar polynomial layout compatibility with the source.
    pub fn from_backend_ref<Other>(secret: &'a GLWESecretPreparedBackendRef<'_, Other, Rg>) -> Self
    where
        B: SvpPPolLayoutCompatible<Other> + Backend<DftWord = Other::DftWord, BufRef<'a> = Other::BufRef<'a>>,
        Other: Backend + 'a,
    {
        let data = &secret.data;
        Self {
            data: SvpPPol::from_data(Other::view_ref(data.data()), data.n(), data.cols(), data.hint()),
            dist: secret.dist,
        }
    }
}

pub trait GLWESecretPreparedToBackendRef<B: Backend, Rg: Ring = Standard> {
    fn to_backend_ref(&self) -> GLWESecretPreparedBackendRef<'_, B, Rg>;
}

impl<B: Backend, Rg: Ring> GLWESecretPreparedToBackendRef<B, Rg> for GLWESecretPrepared<B::OwnedBuf, B, Rg> {
    fn to_backend_ref(&self) -> GLWESecretPreparedBackendRef<'_, B, Rg> {
        GLWESecretPrepared {
            dist: self.dist,
            data: self.data.to_backend_ref(),
        }
    }
}

pub trait GLWESecretPreparedToBackendMut<B: Backend, Rg: Ring = Standard> {
    fn to_backend_mut(&mut self) -> GLWESecretPreparedBackendMut<'_, B, Rg>;
}

impl<B: Backend, Rg: Ring> GLWESecretPreparedToBackendMut<B, Rg> for GLWESecretPrepared<B::OwnedBuf, B, Rg> {
    fn to_backend_mut(&mut self) -> GLWESecretPreparedBackendMut<'_, B, Rg> {
        GLWESecretPrepared {
            dist: self.dist,
            data: self.data.to_backend_mut(),
        }
    }
}
