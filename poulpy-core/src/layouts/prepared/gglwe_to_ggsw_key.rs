use poulpy_hal::layouts::{Backend, Data, Ring, Standard};

use crate::layouts::prepared::{GGLWEPreparedToBackendMut, GGLWEPreparedToBackendRef};
use crate::layouts::{Base2K, Degree, Dnum, GGLWEInfos, GGLWELayout, GGLWEPrepared, GLWEInfos, LWEInfos, Rank, TorusPrecision};

/// [`GLWETensorKey`](crate::layouts::GLWETensorKey) prepared for
/// [`GGSWExpandRows`](crate::api::GGSWExpandRows): one [`GGLWEPrepared`] per
/// rank element, whose input column `j` of key `i` encrypts `s[i]*s[j]`.
///
/// Each key has `rank_in == rank_out`, so expanding a GGSW column is one
/// vector-matrix product. Tied to a specific backend via `BE: Backend`.
pub struct GGLWEToGGSWKeyPrepared<D: Data, BE: Backend, Rg: Ring = Standard> {
    pub(crate) keys: Vec<GGLWEPrepared<D, BE, Rg>>,
}

/// Layout of one key of a [`GGLWEToGGSWKeyPrepared`] built from the tensor key layout `infos`.
pub(crate) fn gglwe_to_ggsw_key_entry_layout<A: GGLWEInfos>(infos: &A) -> GGLWELayout {
    GGLWELayout {
        n: infos.n(),
        base2k: infos.base2k(),
        dnum: infos.dnum(),
        k_aux: infos.k_aux(),
        rank_in: infos.rank_out(),
        rank_out: infos.rank_out(),
        k_digit: infos.k_digit(),
        k_offset: infos.k_offset(),
        stride: 1,
    }
}

/// Provides LWE-level parameter accessors, delegating to the first key element.
impl<D: Data, BE: Backend, Rg: Ring> LWEInfos for GGLWEToGGSWKeyPrepared<D, BE, Rg> {
    fn noise(&self) -> Option<crate::ComponentNoise> {
        crate::layouts::common_noise(self.keys.iter().map(crate::layouts::LWEInfos::noise))
    }

    fn n(&self) -> Degree {
        self.keys[0].n()
    }

    fn base2k(&self) -> Base2K {
        self.keys[0].base2k()
    }

    fn max_size(&self) -> usize {
        self.keys[0].max_size()
    }

    fn k(&self) -> TorusPrecision {
        self.keys[0].k()
    }
}

/// Provides the GLWE rank, derived from the output rank.
impl<D: Data, BE: Backend, Rg: Ring> GLWEInfos for GGLWEToGGSWKeyPrepared<D, BE, Rg> {
    fn rank(&self) -> Rank {
        self.keys[0].rank_out()
    }
}

/// Provides GGLWE-specific parameter accessors. Note that `rank_in == rank_out` for this type.
impl<D: Data, BE: Backend, Rg: Ring> GGLWEInfos for GGLWEToGGSWKeyPrepared<D, BE, Rg> {
    fn k_aux(&self) -> TorusPrecision {
        self.keys[0].k_aux()
    }

    fn rank_in(&self) -> Rank {
        self.rank_out()
    }

    fn rank_out(&self) -> Rank {
        self.keys[0].rank_out()
    }

    fn k_digit(&self) -> TorusPrecision {
        self.keys[0].k_digit()
    }

    fn k_offset(&self) -> TorusPrecision {
        self.keys[0].k_offset()
    }

    fn dnum(&self) -> Dnum {
        self.keys[0].dnum()
    }

    fn stride(&self) -> usize {
        self.keys[0].stride()
    }
}

impl<D: Data, BE: Backend, Rg: Ring> GGLWEToGGSWKeyPrepared<D, BE, Rg> {
    /// Returns a mutable reference to the `i`-th prepared GGLWE key element.
    ///
    /// The `i`-th element corresponds to `GGLWEPrepared_s([s[i]*s[0], s[i]*s[1], ..., s[i]*s[rank-1]])`.
    ///
    /// # Panics
    ///
    /// If `i >= rank`.
    pub fn at_mut(&mut self, i: usize) -> &mut GGLWEPrepared<D, BE, Rg> {
        assert!((i as u32) < self.rank());
        &mut self.keys[i]
    }
}

impl<D: Data, BE: Backend, Rg: Ring> GGLWEToGGSWKeyPrepared<D, BE, Rg> {
    /// Returns a reference to the `i`-th prepared GGLWE key element.
    ///
    /// The `i`-th element corresponds to `GGLWEPrepared_s([s[i]*s[0], s[i]*s[1], ..., s[i]*s[rank-1]])`.
    ///
    /// # Panics
    ///
    /// If `i >= rank`.
    pub fn at(&self, i: usize) -> &GGLWEPrepared<D, BE, Rg> {
        assert!((i as u32) < self.rank());
        &self.keys[i]
    }
}

pub type GGLWEToGGSWKeyPreparedBackendRef<'a, B, Rg = Standard> = GGLWEToGGSWKeyPrepared<<B as Backend>::BufRef<'a>, B, Rg>;
pub type GGLWEToGGSWKeyPreparedBackendMut<'a, B, Rg = Standard> = GGLWEToGGSWKeyPrepared<<B as Backend>::BufMut<'a>, B, Rg>;

pub trait GGLWEToGGSWKeyPreparedToBackendRef<B: Backend, Rg: Ring = Standard> {
    fn to_backend_ref(&self) -> GGLWEToGGSWKeyPreparedBackendRef<'_, B, Rg>;
}

impl<D: Data, B: Backend, Rg: Ring> GGLWEToGGSWKeyPreparedToBackendRef<B, Rg> for GGLWEToGGSWKeyPrepared<D, B, Rg>
where
    GGLWEPrepared<D, B, Rg>: GGLWEPreparedToBackendRef<B, Rg>,
{
    fn to_backend_ref(&self) -> GGLWEToGGSWKeyPreparedBackendRef<'_, B, Rg> {
        GGLWEToGGSWKeyPrepared {
            keys: self.keys.iter().map(|c| c.to_backend_ref()).collect(),
        }
    }
}

pub trait GGLWEToGGSWKeyPreparedToBackendMut<B: Backend, Rg: Ring = Standard> {
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>);
    /// Borrows coefficients mutably and clears the owner's component noise metadata.
    fn to_backend_mut(&mut self) -> GGLWEToGGSWKeyPreparedBackendMut<'_, B, Rg>;
}

impl<D: Data, B: Backend, Rg: Ring> GGLWEToGGSWKeyPreparedToBackendMut<B, Rg> for GGLWEToGGSWKeyPrepared<D, B, Rg>
where
    GGLWEPrepared<D, B, Rg>: GGLWEPreparedToBackendMut<B, Rg>,
{
    fn set_noise(&mut self, metadata: Option<crate::ComponentNoise>) {
        for key in &mut self.keys {
            key.set_noise(metadata.clone());
        }
    }

    fn to_backend_mut(&mut self) -> GGLWEToGGSWKeyPreparedBackendMut<'_, B, Rg> {
        GGLWEToGGSWKeyPrepared {
            keys: self.keys.iter_mut().map(|c| c.to_backend_mut()).collect(),
        }
    }
}
