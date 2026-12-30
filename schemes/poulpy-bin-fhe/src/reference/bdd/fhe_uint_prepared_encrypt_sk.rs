use crate::{
    encoding::{ToBits, UnsignedInteger},
    layouts::{FheUintPrepared, validation::check_word_encryption},
};
use poulpy_core::{layouts::*, *};
use poulpy_hal::{api::*, layouts::*, source::Source};

/// Visit the plaintext digits of a public word, least significant first.
/// This standalone replay helper allocates one backend scalar and reuses it
/// for every digit. With `capture`, each digit is declared before the callback
/// runs. Regenerate that digit's masks inside the callback.
pub fn for_each_word_bit<T: UnsignedInteger + ToBits, BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    base2k: Base2K,
    value: T,
    consume: impl FnMut(usize, &ScalarZnx<BE::OwnedBuf, i64>),
) {
    let mut pt = module.scalar_znx_alloc(module.n(), 1);
    for_each_word_bit_host(module, base2k, value, &mut pt, consume);
}

fn for_each_word_bit_host<T: UnsignedInteger + ToBits, BE: Backend<ZnxWord = i64>, P: ScalarZnxToBackendMut<BE>>(
    _module: &Module<BE>,
    _base2k: Base2K,
    value: T,
    pt: &mut P,
    mut consume: impl FnMut(usize, &P),
) {
    for i in 0..T::BITS as usize {
        {
            let mut digit = pt.to_backend_mut();
            // The transfer zeroes the tail, even when the scalar comes from dirty scratch.
            BE::copy_host_to_view(&mut digit.data, &(value.bit(i) as i64).to_ne_bytes());
            #[cfg(feature = "capture")]
            BE::declare_encoded(
                _module,
                EncodedRole::Plaintext,
                _base2k.as_usize(),
                &mut scalar_znx_as_vec_znx_backend_mut_from_mut::<BE, _>(&mut digit),
                0,
            );
        }
        consume(i, pt);
    }
}

/// One scalar and one GGSW coexist with the larger of encryption and preparation scratch.
pub fn fhe_uint_prepared_encrypt_sk_tmp_bytes_reference<BE: Backend, A: GGSWInfos>(module: &Module<BE>, infos: &A) -> usize
where
    Module<BE>: GGSWEncryptSk<BE> + GGSWPreparedFactory<BE>,
{
    let nested = module
        .ggsw_encrypt_sk_tmp_bytes(infos)
        .max(module.ggsw_prepare_tmp_bytes(infos));
    BE::scratch_aligned(BE::scalar_znx_bytes_of(module.n(), 1))
        .checked_add(BE::scratch_aligned(module.ggsw_bytes_of_from_infos(infos)))
        .and_then(|bytes| bytes.checked_add(nested))
        .expect("FheUint prepared encryption scratch size overflows usize")
}

#[allow(clippy::too_many_arguments)]
/// [`crate::api::FheUintPreparedEncryptSk::fhe_uint_prepared_encrypt_sk`] as selected by
/// [`impl_fhe_uint_prepared_encrypt_sk_reference_full!`](crate::impl_fhe_uint_prepared_encrypt_sk_reference_full).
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
    Module<BE>: GGSWEncryptSk<BE> + GGSWPreparedFactory<BE>,
{
    check_word_encryption::<T>(module.n(), res, &sk.to_backend_ref());
    let bytes = fhe_uint_prepared_encrypt_sk_tmp_bytes_reference(module, &*res);
    assert!(
        scratch.available() >= bytes,
        "fhe_uint_prepared_encrypt_sk: insufficient scratch"
    );

    scratch.with_wipe(bytes, |work| {
        let (mut pt, rest) = work.borrow().take_scalar_znx_scratch(module.n(), 1);
        let (mut ggsw, mut rest) = rest.take_ggsw_scratch(&*res);
        let mut ggsw = ggsw.to_backend_mut();
        for_each_word_bit_host(module, res.base2k(), value, &mut pt, |i, digit| {
            module.ggsw_encrypt_sk(&mut ggsw, digit, sk, source_xe, source_xa, &mut rest.borrow());
            module.ggsw_prepare(&mut res.bits[i], &ggsw, &mut rest.borrow());
        });
    });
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
    Module<BE>: GGSWEncryptSk<BE> + GGSWPreparedFactory<BE>,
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
