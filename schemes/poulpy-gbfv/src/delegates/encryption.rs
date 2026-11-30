use anyhow::Result;
use poulpy_core::{
    GLWEPlaintextBytesOf,
    layouts::{GLWEInfos, GLWEPlaintextAlloc, GLWESecretPreparedToBackendRef, ModuleCoreAlloc},
};
use poulpy_hal::{
    api::{CnvPVecAlloc, CnvPVecBytesOf},
    layouts::{Module, ScratchArena},
    source::Source,
};

use crate::{
    api::{GBFVDecryptOps, GBFVEncryptOps, GBFVPlaintextModulusPreparedFactory},
    layouts::{
        GBFVCiphertextToBackendMut, GBFVCiphertextToBackendRef, GBFVPlaintextModulus, GBFVPlaintextModulusPrepared,
        GBFVPlaintextModulusPreparedInfos, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef,
    },
    oep::GBFVEncryptionImpl,
};

impl<BE: GBFVEncryptionImpl> GBFVEncryptOps<BE> for Module<BE> {
    fn gbfv_encrypt_sk_tmp_bytes<C, P, M>(&self, ct_infos: &C, pt_infos: &P, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        P: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_encrypt_sk_tmp_bytes(self, ct_infos, pt_infos, ptxt_mod_infos)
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
        C: GBFVCiphertextToBackendMut<BE>,
        P: GBFVPlaintextToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        BE::gbfv_encrypt_sk(self, ct, pt, ptxt_mod, sk, source_xe, source_xa, scratch)
    }
}

impl<BE: GBFVEncryptionImpl> GBFVDecryptOps<BE> for Module<BE> {
    fn gbfv_decrypt_tmp_bytes<C, M>(&self, ct_infos: &C, ptxt_mod_infos: &M) -> usize
    where
        C: GLWEInfos,
        M: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_decrypt_tmp_bytes(self, ct_infos, ptxt_mod_infos)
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
        C: GBFVCiphertextToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        BE::gbfv_decrypt(self, pt, ct, ptxt_mod, sk, scratch)
    }
}

impl<BE: GBFVEncryptionImpl> GBFVPlaintextModulusPreparedFactory<BE> for Module<BE>
where
    Module<BE>: CnvPVecAlloc<BE>
        + CnvPVecBytesOf
        + GLWEPlaintextBytesOf<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GLWEPlaintextAlloc,
{
    fn gbfv_plaintext_modulus_prepare_host_tmp_bytes<A>(&self, infos: &A) -> usize
    where
        A: GBFVPlaintextModulusPreparedInfos,
    {
        BE::gbfv_plaintext_modulus_prepare_host_tmp_bytes(self, infos)
    }

    fn gbfv_plaintext_modulus_prepare_host(
        &self,
        res: &mut GBFVPlaintextModulusPrepared<BE>,
        ptxt_mod: &GBFVPlaintextModulus,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()> {
        BE::gbfv_plaintext_modulus_prepare_host(self, res, ptxt_mod, scratch)
    }
}
