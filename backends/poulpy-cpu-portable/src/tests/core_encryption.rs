//! Compressed encryption must use the selected ordinary operation and its scratch query.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use poulpy_core::{
    api::{GLWEBytesOf, GLWECompressedEncryptSk, GLWESecretPreparedFactory, GLWESecretSampling},
    layouts::*,
    oep::EncryptionImpl,
    reference::encryption::GLWEEncryptSkReference,
    test_suite::{assert_refuses_before_scratch, assert_wipes_scratch},
};
use poulpy_hal::{
    layouts::{Backend, ConjugateInvariant as Rg, Module, ScratchArena},
    source::Source,
};

use crate::hal_impl::delegating_backend::DelegatingFFT64Portable as Probe;

poulpy_core::impl_secret_reference_full!(Probe, Rg);

static ZERO: AtomicUsize = AtomicUsize::new(0);
static MESSAGE: AtomicUsize = AtomicUsize::new(0);
const EXTRA: usize = Probe::SCRATCH_ALIGN;

// The extra prefix makes the selected queries distinguishable from the reference queries.
unsafe impl EncryptionImpl<Rg> for Probe {
    poulpy_core::impl_encryption_reference_full!(@other Probe, Rg);

    fn glwe_encrypt_sk_tmp_bytes<A: GLWEInfos>(module: &Module<Self>, infos: &A) -> usize {
        EXTRA + GLWEEncryptSkReference::<Self, Rg>::glwe_encrypt_sk_tmp_bytes_reference(module, infos)
    }

    fn glwe_encrypt_sk_with_plaintext_tmp_bytes<R: GLWEInfos, P: LWEInfos>(module: &Module<Self>, res: &R, pt: &P) -> usize {
        EXTRA + GLWEEncryptSkReference::<Self, Rg>::glwe_encrypt_sk_with_plaintext_tmp_bytes_reference(module, res, pt)
    }

    fn glwe_encrypt_sk<R, P, S>(
        module: &Module<Self>,
        res: &mut R,
        pt: &P,
        sk: &S,
        xe: &mut Source,
        xa: &mut Source,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg>,
        P: GLWEToBackendRef<Self, Rg>,
        S: GLWESecretPreparedToBackendRef<Self, Rg>,
    {
        MESSAGE.fetch_add(1, Relaxed);
        let (mut prefix, mut work) = scratch.borrow().split_at(EXTRA);
        module.glwe_encrypt_sk_reference(res, pt, sk, xe, xa, &mut work);
        prefix.wipe(EXTRA);
    }

    fn glwe_encrypt_sk_with_mask<R, P, S>(
        module: &Module<Self>,
        res: &mut R,
        pt: &P,
        sk: &S,
        xe: &mut Source,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg>,
        P: GLWEToBackendRef<Self, Rg>,
        S: GLWESecretPreparedToBackendRef<Self, Rg>,
    {
        let (mut prefix, mut work) = scratch.borrow().split_at(EXTRA);
        module.glwe_encrypt_sk_with_mask_reference(res, pt, sk, xe, &mut work);
        prefix.wipe(EXTRA);
    }

    fn glwe_encrypt_zero_sk<R, S>(
        module: &Module<Self>,
        res: &mut R,
        sk: &S,
        xe: &mut Source,
        xa: &mut Source,
        scratch: &mut ScratchArena<'_, Self>,
    ) where
        R: GLWEToBackendMut<Self, Rg>,
        S: GLWESecretPreparedToBackendRef<Self, Rg>,
    {
        ZERO.fetch_add(1, Relaxed);
        let (mut prefix, mut work) = scratch.borrow().split_at(EXTRA);
        module.glwe_encrypt_zero_sk_reference(res, sk, xe, xa, &mut work);
        prefix.wipe(EXTRA);
    }
}

#[test]
fn test_glwe_compressed_encrypt_sk_dispatch() {
    let module = Module::<Probe>::new(64);
    let mut secret = module.glwe_secret_alloc::<Rg>(Rank(1));
    module.glwe_secret_fill_ternary_prob(&mut secret, 0.5, &mut module.source([1; 32]));
    let mut sk = GLWESecretPreparedFactory::<Probe, Rg>::glwe_secret_prepared_alloc(&module, Rank(1));
    module.glwe_secret_prepare(&mut sk, &secret);
    let pt = module.glwe_plaintext_alloc::<Rg>(Base2K(12), TorusPrecision(48));
    let mut ct = module.glwe_compressed_alloc::<Rg>(Base2K(12), TorusPrecision(12), Rank(1));
    let storage = Probe::scratch_aligned(module.glwe_bytes_of_from_infos(&ct));
    for zero in [true, false] {
        let (bytes, inner) = if zero {
            (
                GLWECompressedEncryptSk::<Probe, Rg>::glwe_compressed_encrypt_sk_tmp_bytes(&module, &ct),
                <Probe as EncryptionImpl<Rg>>::glwe_encrypt_sk_tmp_bytes(&module, &ct),
            )
        } else {
            (
                GLWECompressedEncryptSk::<Probe, Rg>::glwe_compressed_encrypt_sk_with_plaintext_tmp_bytes(&module, &ct, &pt),
                <Probe as EncryptionImpl<Rg>>::glwe_encrypt_sk_with_plaintext_tmp_bytes(&module, &ct, &pt),
            )
        };
        assert_eq!(bytes, storage + inner);
        let mut xe = module.source([2; 32]);
        let call = |res: &mut _, xe: &mut Source, scratch: &mut ScratchArena<'_, Probe>| {
            if zero {
                module.glwe_compressed_encrypt_zero_sk(res, &sk, [3; 32].into(), xe, scratch);
            } else {
                module.glwe_compressed_encrypt_sk(res, &pt, &sk, [3; 32].into(), xe, scratch);
            }
        };
        let before = ct.clone();
        assert_refuses_before_scratch::<Probe>(bytes - 1, "scratch.available() < GLWECompressedEncryptSk", |s| {
            call(&mut ct, &mut xe, s)
        });
        assert!(ct == before);
        assert_eq!(xe.next_u128(), module.source([2; 32]).next_u128());
        assert_eq!((ZERO.load(Relaxed), MESSAGE.load(Relaxed)), (0, 0));
        assert_wipes_scratch::<Probe>(bytes, |s| call(&mut ct, &mut xe, s));
        assert_eq!(
            (ZERO.swap(0, Relaxed), MESSAGE.swap(0, Relaxed)),
            (usize::from(zero), usize::from(!zero))
        );
    }
}
