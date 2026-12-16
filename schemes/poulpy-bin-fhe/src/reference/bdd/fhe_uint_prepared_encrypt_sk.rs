use crate::bdd_arithmetic::*;
use poulpy_core::{layouts::*, *};
use poulpy_hal::{api::*, layouts::*, source::Source};

/// Declare the plaintext digits of one public word, least significant first.
/// The callback consumes each scalar before the next digit reuses its storage.
/// During verification regenerate that digit's masks inside the callback.
pub fn for_each_word_bit<T: UnsignedInteger + ToBits, BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    base2k: Base2K,
    value: T,
    mut consume: impl FnMut(usize, &ScalarZnx<BE::OwnedBuf, i64>),
) {
    let mut pt = vec![0u8; module.n() * size_of::<i64>()];
    let mut pt_backend = module.scalar_znx_alloc(module.n(), 1);

    for i in 0..T::BITS as usize {
        pt[..size_of::<i64>()].copy_from_slice(&(value.bit(i) as i64).to_ne_bytes());
        BE::copy_from_host(&mut pt_backend.data, &pt);
        BE::declare_encoded(
            module,
            EncodedRole::Plaintext,
            base2k.as_usize(),
            &mut ScalarZnxAsVecZnxBackendMut::<BE>::as_vec_znx_backend_mut(&mut pt_backend),
            0,
        );
        consume(i, &pt_backend);
    }
}

/// Workspace reused by bit encryption and preparation; temporary ciphertexts are owned allocations.
pub fn fhe_uint_prepared_encrypt_sk_tmp_bytes_reference<BE: Backend, A: GGSWInfos>(module: &Module<BE>, infos: &A) -> usize
where
    Module<BE>: GGSWEncryptSk<BE> + GGSWPreparedFactory<BE>,
{
    module
        .ggsw_encrypt_sk_tmp_bytes(infos)
        .max(module.ggsw_prepare_tmp_bytes(infos))
}
#[allow(clippy::too_many_arguments)]
/// Independently callable canonical implementation of [`FheUintPreparedEncryptSk::fhe_uint_prepared_encrypt_sk`].
pub fn fhe_uint_prepared_encrypt_sk_reference<T: UnsignedInteger + ToBits, BE: Backend<ZnxWord = i64>, S>(
    module: &Module<BE>,
    res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
    value: T,
    sk: &S,
    source_xe: &mut Source,
    source_xa: &mut Source,
    scratch: &mut ScratchArena<'_, BE>,
) where
    S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    Module<BE>: Sized
        + ModuleN
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GGSWAlloc,
{
    assert!(
        module.n().is_multiple_of(T::BITS as usize),
        "the module degree is not a multiple of the integer width"
    );
    assert!(
        res.n() == module.n() as u32,
        "the ciphertext degree differs from the module degree"
    );
    assert!(
        sk.n() == module.n() as u32,
        "the secret degree differs from the module degree"
    );
    assert!(
        scratch.available() >= fhe_uint_prepared_encrypt_sk_tmp_bytes_reference(module, &*res),
        "fhe_uint_prepared_encrypt_sk: insufficient scratch"
    );

    let mut tmp_ggsw: GGSW<BE::OwnedBuf, BE::ZnxWord> = module.ggsw_alloc_from_infos(res);
    let mut scratch_1 = scratch.borrow();
    for_each_word_bit(module, res.base2k(), value, |i, pt_backend| {
        let mut scratch_bit = scratch_1.borrow();
        module.ggsw_encrypt_sk(&mut tmp_ggsw, pt_backend, sk, source_xe, source_xa, &mut scratch_bit);
        module.ggsw_prepare(&mut res.bits[i], &tmp_ggsw, &mut scratch_bit);
    });

    scratch.wipe(fhe_uint_prepared_encrypt_sk_tmp_bytes_reference(module, &*res));
}

/// Reference bodies of the [`FheUintPreparedEncryptSkImpl`](crate::oep::FheUintPreparedEncryptSkImpl) methods, which
/// [`impl_fhe_uint_prepared_encrypt_sk_reference_full!`](crate::impl_fhe_uint_prepared_encrypt_sk_reference_full)
/// forwards to.
pub trait FheUintPreparedEncryptSkReference<T: UnsignedInteger + ToBits, BE: Backend> {
    fn fhe_uint_prepared_encrypt_sk_tmp_bytes_reference<A: GGSWInfos>(&self, infos: &A) -> usize;

    fn fhe_uint_prepared_encrypt_sk_reference<S>(
        &self,
        res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
        value: T,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos;
}

impl<T: UnsignedInteger + ToBits, BE: Backend<ZnxWord = i64>> FheUintPreparedEncryptSkReference<T, BE> for Module<BE>
where
    Module<BE>: ModuleN
        + GGSWEncryptSk<BE>
        + GGSWPreparedFactory<BE>
        + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
        + GGSWAlloc,
{
    fn fhe_uint_prepared_encrypt_sk_tmp_bytes_reference<A: GGSWInfos>(&self, infos: &A) -> usize {
        fhe_uint_prepared_encrypt_sk_tmp_bytes_reference(self, infos)
    }

    fn fhe_uint_prepared_encrypt_sk_reference<S>(
        &self,
        res: &mut FheUintPrepared<BE::OwnedBuf, T, BE>,
        value: T,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
    {
        fhe_uint_prepared_encrypt_sk_reference(self, res, value, sk, source_xe, source_xa, scratch)
    }
}
