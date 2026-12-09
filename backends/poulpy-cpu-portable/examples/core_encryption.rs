use poulpy_core::api::GLWESecretSampling;
use poulpy_core::{
    DEFAULT_SIGMA_XE, GLWEDecrypt, GLWEEncryptSk, GLWESub, Noise,
    api::GLWESecretPreparedFactory,
    layouts::{
        Base2K, Degree, GLWE, GLWEAlloc, GLWELayout, GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecret,
        GLWESecretAlloc, LWEInfos, Rank, TorusPrecision, prepared::GLWESecretPrepared,
    },
};
use poulpy_cpu_portable::FFT64Portable as BackendImpl;
use poulpy_hal::AlignedBuf;
use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxFillUniformSource},
    layouts::{Backend, Module, ScratchOwned, Standard, VecZnxToBackendMut},
    source::Source,
};

fn main() {
    let log_n: usize = 10;
    let n: Degree = Degree(1 << log_n);
    let base2k: Base2K = Base2K(14);
    let k_xe: TorusPrecision = TorusPrecision(27);
    let k_pt: TorusPrecision = TorusPrecision(base2k.into());
    let rank: Rank = Rank(1);

    let module: Module<BackendImpl> = Module::<BackendImpl>::new(n.0 as u64);

    let glwe_ct_infos = GLWELayout {
        n,
        base2k,
        k: k_xe,
        rank,
    };

    let glwe_pt_infos: GLWEPlaintextLayout = GLWEPlaintextLayout { n, base2k, k: k_pt };

    let mut ct: GLWE<AlignedBuf, i64> = module.glwe_alloc_from_infos(&glwe_ct_infos);
    let mut pt_want: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&glwe_pt_infos);
    let mut pt_have: GLWEPlaintext<AlignedBuf, i64> = module.glwe_plaintext_alloc_from_infos(&glwe_pt_infos);

    let mut source_xs: Source = Source::new([0u8; 32]);
    let mut source_xe: Source = Source::new([1u8; 32]);
    let mut source_xa: Source = Source::new([2u8; 32]);

    let mut scratch: ScratchOwned<BackendImpl> = ScratchOwned::alloc(
        <Module<BackendImpl> as GLWEEncryptSk<BackendImpl, Standard>>::glwe_encrypt_sk_tmp_bytes(&module, &glwe_ct_infos)
            | <Module<BackendImpl> as GLWEDecrypt<BackendImpl, Standard>>::glwe_decrypt_tmp_bytes(&module, &glwe_ct_infos),
    );

    let mut sk: GLWESecret<AlignedBuf, i64> = module.glwe_secret_alloc_from_infos(&glwe_ct_infos);
    module.glwe_secret_fill_ternary_prob(&mut sk, 0.5, &mut source_xs);

    let mut sk_prepared: GLWESecretPrepared<<BackendImpl as Backend>::OwnedBuf, BackendImpl> =
        module.glwe_secret_prepared_alloc(rank);
    module.glwe_secret_prepare(&mut sk_prepared, &sk);

    module.vec_znx_fill_uniform_source(
        base2k.into(),
        pt_want.k().as_usize(),
        &mut <poulpy_hal::layouts::VecZnx<AlignedBuf, i64> as VecZnxToBackendMut<BackendImpl>>::to_backend_mut(
            pt_want.data_mut(),
        ),
        0,
        &mut source_xa,
    );

    module.glwe_encrypt_sk(
        &mut ct,
        &pt_want,
        &sk_prepared,
        Noise::ENCRYPTION,
        &mut source_xe,
        &mut source_xa,
        &mut scratch.borrow(),
    );

    module.glwe_decrypt(&ct, &mut pt_have, &sk_prepared, &mut scratch.borrow());

    module.glwe_sub_assign(&mut pt_want, &pt_have);

    let noise_have: f64 = pt_want.data().stats(base2k.into(), 0).std() * (k_xe.as_u32() as f64).exp2();
    let noise_want: f64 = DEFAULT_SIGMA_XE;

    assert!(noise_have <= noise_want + 0.2);
}
