use anyhow::Result;
use poulpy_core::{
    GLWEDecrypt, GLWEEncryptSk,
    api::GLWEPlaintextBytesOf,
    layouts::{GLWEInfos, GLWESecretPreparedToBackendRef, GLWEToBackendMut, GLWEToBackendRef},
};
use poulpy_hal::{
    layouts::{Module, ScratchArena},
    source::Source,
};

use crate::{
    api::{GBFVDecryptOps, GBFVEncryptOps},
    layouts::{GBFVInfos, GBFVPlaintextModulusPrepared, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, SetGBFVInfos},
    oep::GBFVEncryptionImpl,
};

impl<BE: GBFVEncryptionImpl> GBFVEncryptOps<BE> for Module<BE>
where
    Module<BE>: GLWEEncryptSk<BE> + GLWEPlaintextBytesOf<BE>,
{
    fn gbfv_encrypt_sk_tmp_bytes<A>(&self, ct_infos: &A, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        A: GLWEInfos,
    {
        BE::gbfv_encrypt_sk_tmp_bytes(self, ct_infos, ptxt_mod)
    }

    #[allow(clippy::too_many_arguments)]
    fn gbfv_encrypt_sk<C, P, S>(
        &self,
        ct: &mut C,
        pt: &P,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        C: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
        P: GBFVPlaintextToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        BE::gbfv_encrypt_sk(self, ct, pt, ptxt_mod, sk, source_xe, source_xa, scratch)
    }
}

impl<BE: GBFVEncryptionImpl> GBFVDecryptOps<BE> for Module<BE>
where
    Module<BE>: GLWEDecrypt<BE> + GLWEPlaintextBytesOf<BE>,
{
    fn gbfv_decrypt_tmp_bytes<A>(&self, ct_infos: &A, ptxt_mod: &GBFVPlaintextModulusPrepared<BE>) -> usize
    where
        A: GLWEInfos,
    {
        BE::gbfv_decrypt_tmp_bytes(self, ct_infos, ptxt_mod)
    }

    fn gbfv_decrypt<P, C, S>(
        &self,
        pt: &mut P,
        ct: &C,
        ptxt_mod: &GBFVPlaintextModulusPrepared<BE>,
        sk: &S,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: GBFVPlaintextToBackendMut<BE>,
        C: GLWEToBackendRef<BE> + GLWEInfos + GBFVInfos,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        BE::gbfv_decrypt(self, pt, ct, ptxt_mod, sk, scratch)
    }
}
