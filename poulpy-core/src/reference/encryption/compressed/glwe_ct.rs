#![allow(clippy::too_many_arguments)]

use poulpy_hal::{
    api::VecZnxCopy,
    layouts::{Backend, Module, Ring, ScratchArena, Standard},
    source::{PublicSeed, Source},
};

use crate::layouts::operand_degree;
use crate::{
    GLWEBytesOf, ScratchArenaTakeGLWE,
    encryption::{GLWEEncryptSk, glwe::glwe_encrypt_sk_checks},
    layouts::{
        GLWEBackendRef, GLWECompressedSeedMut, GLWEInfos, GLWEToBackendRef, GLWEViewRef, LWEInfos,
        compressed::GLWECompressedToBackendMut, prepared::GLWESecretPreparedToBackendRef,
    },
};

/// Reference bodies of [`crate::GLWECompressedEncryptSk`] selected by
/// [`impl_encryption_reference_full!`](crate::impl_encryption_reference_full).
pub trait GLWECompressedEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos;

    /// Reference query for [`crate::GLWECompressedEncryptSk::glwe_compressed_encrypt_sk_with_plaintext_tmp_bytes`].
    fn glwe_compressed_encrypt_sk_with_plaintext_tmp_bytes_reference<R: GLWEInfos, P: LWEInfos>(
        &self,
        infos: &R,
        pt: &P,
    ) -> usize;

    fn glwe_compressed_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;

    fn glwe_compressed_encrypt_zero_sk_reference<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

fn compressed_bytes<BE: Backend>(module: &Module<BE>, infos: &impl GLWEInfos, encrypt: usize) -> usize {
    operand_degree(module.n(), &[infos.n()]);
    BE::scratch_aligned(module.glwe_bytes_of_from_infos(infos))
        .checked_add(encrypt)
        .expect("compressed encryption scratch overflow")
}

impl<BE: Backend, Rg: Ring> GLWECompressedEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: GLWEEncryptSk<BE, Rg> + VecZnxCopy<BE, Rg>,
{
    fn glwe_compressed_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos,
    {
        compressed_bytes(self, infos, self.glwe_encrypt_sk_tmp_bytes(&infos.glwe_layout()))
    }

    fn glwe_compressed_encrypt_sk_with_plaintext_tmp_bytes_reference<R: GLWEInfos, P: LWEInfos>(
        &self,
        infos: &R,
        pt: &P,
    ) -> usize {
        compressed_bytes(
            self,
            infos,
            self.glwe_encrypt_sk_with_plaintext_tmp_bytes(&infos.glwe_layout(), pt),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn glwe_compressed_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        encrypt_compressed(self, res, Some(pt.to_backend_ref()), sk, seed_xa, source_xe, scratch);
    }

    fn glwe_compressed_encrypt_zero_sk_reference<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        seed_xa: PublicSeed,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        encrypt_compressed(self, res, None, sk, seed_xa, source_xe, scratch);
    }
}

fn encrypt_compressed<BE: Backend, Rg: Ring, R, S>(
    module: &Module<BE>,
    res: &mut R,
    pt: Option<GLWEBackendRef<'_, BE, Rg>>,
    sk: &S,
    seed_xa: PublicSeed,
    source_xe: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    R: GLWECompressedToBackendMut<BE, Rg> + GLWECompressedSeedMut,
    S: GLWESecretPreparedToBackendRef<BE, Rg>,
    Module<BE>: GLWECompressedEncryptSkReference<BE, Rg> + GLWEEncryptSk<BE, Rg> + VecZnxCopy<BE, Rg>,
{
    let (layout, tmp_bytes) = {
        let res = res.to_backend_ref();
        glwe_encrypt_sk_checks::<BE, Rg>(module.n(), &res, pt.as_ref(), sk);
        let bytes = match &pt {
            Some(pt) => module.glwe_compressed_encrypt_sk_with_plaintext_tmp_bytes_reference(&res, pt),
            None => module.glwe_compressed_encrypt_sk_tmp_bytes_reference(&res),
        };
        (res.glwe_layout(), bytes)
    };
    assert!(
        scratch.available() >= tmp_bytes,
        "scratch.available() < GLWECompressedEncryptSk::glwe_compressed_encrypt_sk_tmp_bytes"
    );
    let mut source_xa = module.public_mask_source(seed_xa);
    let (mut storage, mut work) = scratch
        .borrow()
        .split_at(BE::scratch_aligned(module.glwe_bytes_of_from_infos(&layout)));
    let metadata = storage.with_wipe(storage.available(), |storage| {
        let (mut full_ct, _) = storage.borrow().take_glwe_scratch(&layout);
        if let Some(pt) = pt {
            module.glwe_encrypt_sk(
                &mut full_ct,
                &GLWEViewRef::from_inner(pt),
                sk,
                source_xe,
                &mut source_xa,
                &mut work,
            );
        } else {
            module.glwe_encrypt_zero_sk(&mut full_ct, sk, source_xe, &mut source_xa, &mut work);
        }
        module.vec_znx_copy(1, &mut res.to_backend_mut().data, 0, &full_ct.to_backend_ref().data, 0);
        full_ct.noise.take()
    });
    *res.seed_mut() = seed_xa;
    res.set_noise(metadata);
}
