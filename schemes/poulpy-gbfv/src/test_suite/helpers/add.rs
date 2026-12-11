//! Additions and plaintext scaling, each on exactly its query.

use anyhow::Result;
use dashu_int::IBig;
use poulpy_core::{layouts::GLWEToBackendRef, test_suite::with_scratch};
use poulpy_hal::layouts::{Backend, Module};

use crate::{
    api::GBFVAddOps,
    layouts::{
        GBFVCiphertextOwned, GBFVInfos, GBFVPlaintextModulusId, GBFVPlaintextModulusPrepared, GBFVPlaintextOwned,
        GBFVPlaintextScaled, GBFVPlaintextScaledAlloc,
    },
    oep::GBFVAddImpl,
    test_suite::helpers::{Host, HostCiphertext, HostPlaintext, encryption::CiphertextState},
};

/// Additions and plaintext scaling of the tests, each on exactly its query.
pub(crate) trait AddTestOps<BE: Backend> {
    /// Computes `dst = a + b`, in an arena of exactly its query.
    fn add_into(&self, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, b: &GBFVCiphertextOwned<BE>) -> Result<()>
    where
        BE: GBFVAddImpl<ZnxWord = i64>;

    /// `pt` scaled through `ptxt_mod`, in an arena of exactly its query.
    fn scale_plaintext(
        &self,
        pt: &GBFVPlaintextOwned<BE>,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
    ) -> GBFVPlaintextScaled<BE>
    where
        BE: GBFVAddImpl,
        Module<BE>: GBFVPlaintextScaledAlloc<BE> + GBFVAddOps<BE>;

    /// Computes `dst = a + pt`, in an arena of exactly its query.
    fn add_pt_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        pt: &GBFVPlaintextScaled<BE>,
    ) -> Result<()>
    where
        BE: GBFVAddImpl;

    /// Computes `dst += a`, in an arena of exactly its query.
    fn add_assign(&self, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>) -> Result<()>
    where
        BE: GBFVAddImpl;

    /// Computes `dst += pt`, in an arena of exactly its query.
    fn add_pt_assign(&self, dst: &mut GBFVCiphertextOwned<BE>, pt: &GBFVPlaintextScaled<BE>) -> Result<()>
    where
        BE: GBFVAddImpl;
}

impl<BE: Backend> AddTestOps<BE> for Module<BE> {
    fn add_into(&self, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>, b: &GBFVCiphertextOwned<BE>) -> Result<()>
    where
        BE: GBFVAddImpl<ZnxWord = i64>,
    {
        CiphertextState::unchanged::<BE, _>(&[a, b], || {
            with_scratch::<BE, _>(self.gbfv_add_tmp_bytes(&*dst), |scratch| self.gbfv_add(dst, a, b, scratch))
        })
    }

    fn scale_plaintext(&self, pt: &GBFVPlaintextOwned<BE>, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> GBFVPlaintextScaled<BE>
    where
        BE: GBFVAddImpl,
        Module<BE>: GBFVPlaintextScaledAlloc<BE> + GBFVAddOps<BE>,
    {
        let mut res: GBFVPlaintextScaled<BE> = self.gbfv_plaintext_scaled_alloc_from_infos(ptxt_mod);
        let pt_before: Vec<IBig> = HostPlaintext::download::<BE>(pt);
        with_scratch::<BE, _>(self.gbfv_scale_pt_tmp_bytes(pt, ptxt_mod), |scratch| {
            self.gbfv_scale_pt(&mut res, pt, ptxt_mod, scratch)
        })
        .unwrap();
        assert!(
            HostPlaintext::download::<BE>(pt) == pt_before,
            "the scaling changed its plaintext"
        );
        assert_eq!(
            res.ptxt_mod_id(),
            ptxt_mod.ptxt_mod().map(|t| t.id()),
            "the scaled plaintext records t"
        );
        res
    }

    fn add_pt_into(
        &self,
        dst: &mut GBFVCiphertextOwned<BE>,
        a: &GBFVCiphertextOwned<BE>,
        pt: &GBFVPlaintextScaled<BE>,
    ) -> Result<()>
    where
        BE: GBFVAddImpl,
    {
        let pt_before = HostPlaintext::scaled_state::<BE>(pt);
        let res: Result<()> = CiphertextState::unchanged::<BE, _>(&[a], || {
            with_scratch::<BE, _>(self.gbfv_add_tmp_bytes(&*dst), |scratch| {
                self.gbfv_add_pt(dst, a, pt, scratch)
            })
        });
        assert!(
            HostPlaintext::scaled_state::<BE>(pt) == pt_before,
            "the addition changed its plaintext"
        );
        res
    }

    fn add_assign(&self, dst: &mut GBFVCiphertextOwned<BE>, a: &GBFVCiphertextOwned<BE>) -> Result<()>
    where
        BE: GBFVAddImpl,
    {
        CiphertextState::unchanged::<BE, _>(&[a], || {
            with_scratch::<BE, _>(self.gbfv_add_tmp_bytes(&*dst), |scratch| {
                self.gbfv_add_assign(dst, a, scratch)
            })
        })
    }

    fn add_pt_assign(&self, dst: &mut GBFVCiphertextOwned<BE>, pt: &GBFVPlaintextScaled<BE>) -> Result<()>
    where
        BE: GBFVAddImpl,
    {
        let pt_before = HostPlaintext::scaled_state::<BE>(pt);
        let res: Result<()> = with_scratch::<BE, _>(self.gbfv_add_tmp_bytes(&*dst), |scratch| {
            self.gbfv_add_pt_assign(dst, pt, scratch)
        });
        assert!(
            HostPlaintext::scaled_state::<BE>(pt) == pt_before,
            "the addition changed its plaintext"
        );
        res
    }
}

impl HostPlaintext {
    /// The digits and the recorded `t` of a scaled plaintext.
    pub(crate) fn scaled_state<BE: Backend<ZnxWord = i64>>(
        pt: &GBFVPlaintextScaled<BE>,
    ) -> (Vec<u8>, Option<GBFVPlaintextModulusId>) {
        let view = GLWEToBackendRef::<BE>::to_backend_ref(pt);
        let mut bytes: Vec<u8> = vec![0; BE::len_bytes_ref(view.data().data())];
        BE::copy_view_to_host(view.data().data(), &mut bytes);
        (bytes, pt.ptxt_mod_id())
    }
}

impl Host {
    /// `a + b`, coefficient-wise.
    pub(crate) fn sum(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }
}

impl CiphertextState {
    /// Asserts that `run` on `dst`, dirtied first unless `keep` is set, is refused with `message`
    /// and leaves the data and metadata of `dst` unchanged.
    pub(crate) fn assert_refused<BE>(
        dst: &mut GBFVCiphertextOwned<BE>,
        keep: bool,
        message: &str,
        run: impl FnOnce(&mut GBFVCiphertextOwned<BE>) -> Result<()>,
    ) where
        BE: Backend<ZnxWord = i64>,
    {
        if !keep {
            HostCiphertext::dirty::<BE>(dst, 0x3C);
        }
        let before = CiphertextState::of::<BE>(dst);
        assert_eq!(run(dst).unwrap_err().to_string(), message);
        assert!(
            CiphertextState::of::<BE>(dst) == before,
            "{message}: a refused call wrote dst"
        );
    }
}
