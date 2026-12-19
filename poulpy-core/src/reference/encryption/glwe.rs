use poulpy_hal::{
    api::{
        ModuleN, ScalarZnxFillDistribution, ScratchArenaTakeScalarZnx, ScratchArenaTakeVecZnxBig, ScratchArenaTakeVecZnxDft,
        SvpApplyDftToDft, SvpApplyDftToDftAssign, VecZnxBigAddNoise, VecZnxBigAddSmallAssign, VecZnxBigBytesOf,
        VecZnxBigNormalize, VecZnxBigNormalizeTmpBytes, VecZnxDftApply, VecZnxDftBytesOf, VecZnxDftSubAssign, VecZnxDftZero,
        VecZnxFillUniformSource, VecZnxIdftApply, VecZnxIdftApplyTmpBytes, VecZnxZero, VmpApplyDftToDft,
        VmpApplyDftToDftTmpBytes,
    },
    layouts::{
        Backend, Module, Ring, ScalarZnxToBackendMut, ScratchArena, Standard, VecZnx, VecZnxBigToBackendMut,
        VecZnxBigToBackendRef, VecZnxDftBackendRef, VecZnxDftToBackendMut, VecZnxDftToBackendRef,
        scalar_znx_as_vec_znx_backend_ref_from_mut, vec_znx_backend_ref_from_mut,
    },
    source::Source,
};

use crate::layouts::operand_degree;
use crate::{
    GLWEFill, GetDistribution, Noise,
    dist::Distribution,
    gadget::precision_limbs,
    layouts::{
        Base2K, Degree, GLWEBackendRef, GLWEInfos, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, TorusPrecision,
        prepared::{GLWEPublicKeyPreparedToBackendRef, GLWESecretPreparedToBackendRef},
    },
};

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GLWEFillReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_fill_mask_from_source_reference<R>(&self, res: &mut R, source_xa: &mut Source)
    where
        R: GLWEToBackendMut<BE, Rg>;

    fn glwe_fill_from_source_reference<R>(&self, res: &mut R, source: &mut Source)
    where
        R: GLWEToBackendMut<BE, Rg>;
}

impl<BE: Backend, Rg: Ring> GLWEFillReference<BE, Rg> for Module<BE>
where
    Self: VecZnxFillUniformSource<BE, Rg>,
{
    fn glwe_fill_mask_from_source_reference<R>(&self, res: &mut R, source_xa: &mut Source)
    where
        R: GLWEToBackendMut<BE, Rg>,
    {
        let mut res = res.to_backend_mut();
        let (base2k, k) = (res.base2k().as_usize(), res.k().as_usize());
        for col in 1..res.data.cols() {
            self.vec_znx_fill_uniform_source(base2k, k, &mut res.data, col, source_xa);
        }
    }

    fn glwe_fill_from_source_reference<R>(&self, res: &mut R, source: &mut Source)
    where
        R: GLWEToBackendMut<BE, Rg>,
    {
        res.set_canonical(true);
        let mut res = res.to_backend_mut();
        let (base2k, k) = (res.base2k().as_usize(), res.k().as_usize());
        for col in 0..res.data.cols() {
            self.vec_znx_fill_uniform_source(base2k, k, &mut res.data, col, source);
        }
    }
}

/// Reference bodies of [`crate::GLWEEncryptSk`] selected by
/// [`impl_encryption_reference_full!`](crate::impl_encryption_reference_full).
pub trait GLWEEncryptSkReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos;

    /// Reference query for [`crate::GLWEEncryptSk::glwe_encrypt_sk_with_plaintext_tmp_bytes`].
    fn glwe_encrypt_sk_with_plaintext_tmp_bytes_reference<R: GLWEInfos, P: LWEInfos>(&self, infos: &R, pt: &P) -> usize;

    fn glwe_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;

    fn glwe_encrypt_zero_sk_reference<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;

    fn glwe_encrypt_sk_with_mask_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

/// Check an ordinary or compressed encryption before taking a mutable view, which clears metadata.
pub(super) fn glwe_encrypt_sk_checks<BE: Backend, Rg: Ring>(
    module_n: usize,
    res: &impl GLWEInfos,
    pt: Option<&GLWEBackendRef<'_, BE, Rg>>,
    sk: &impl GLWESecretPreparedToBackendRef<BE, Rg>,
) {
    let sk = sk.to_backend_ref();
    crate::layouts::assert_glwe_encryption_layout::<BE>(module_n, res, pt.map(LWEInfos::n), &sk);
    if let Some(pt) = pt {
        assert!(
            pt.base2k() == res.base2k(),
            "the plaintext base2k differs from the ciphertext's base2k"
        );
        assert!(pt.size() <= pt.max_size(), "plaintext precision exceeds storage");
    }
    crate::layouts::assert_secret_set(&sk.dist);
}

impl<BE: Backend, Rg: Ring> GLWEEncryptSkReference<BE, Rg> for Module<BE>
where
    Self: Sized
        + ModuleN
        + VecZnxBigNormalizeTmpBytes
        + VecZnxIdftApplyTmpBytes
        + VecZnxDftBytesOf
        + GLWEFill<BE, Rg>
        + GLWEEncryptSkInternal<BE, Rg>,
{
    fn glwe_encrypt_sk_tmp_bytes_reference<A>(&self, infos: &A) -> usize
    where
        A: GLWEInfos,
    {
        self.glwe_encrypt_sk_with_plaintext_tmp_bytes_reference(infos, infos)
    }

    fn glwe_encrypt_sk_with_plaintext_tmp_bytes_reference<R: GLWEInfos, P: LWEInfos>(&self, infos: &R, pt: &P) -> usize {
        let size: usize = infos.size();
        let n: usize = operand_degree(self.n(), &[infos.n()]);

        let dft = BE::scratch_aligned(self.vec_znx_dft_bytes_of(n, 1, size));
        let big = BE::scratch_aligned(self.vec_znx_big_bytes_of(n, 1, size.max(pt.size())));
        let finish = big
            .checked_add(
                self.vec_znx_idft_apply_tmp_bytes()
                    .max(self.vec_znx_big_normalize_tmp_bytes()),
            )
            .expect("GLWE encryption scratch overflow");
        dft.checked_add(dft.max(finish)).expect("GLWE encryption scratch overflow")
    }

    #[allow(clippy::too_many_arguments)]
    fn glwe_encrypt_sk_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        encrypt_sk(self, res, Some(pt.to_backend_ref()), sk, source_xe, Some(source_xa), scratch);
    }

    fn glwe_encrypt_zero_sk_reference<R, S>(
        &self,
        res: &mut R,
        sk: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        encrypt_sk(self, res, None, sk, source_xe, Some(source_xa), scratch);
    }

    fn glwe_encrypt_sk_with_mask_reference<R, P, S>(
        &self,
        res: &mut R,
        pt: &P,
        sk: &S,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        P: GLWEToBackendRef<BE, Rg>,
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        encrypt_sk(self, res, Some(pt.to_backend_ref()), sk, source_xe, None, scratch);
    }
}

fn encrypt_sk<BE: Backend, Rg: Ring, R, S>(
    module: &Module<BE>,
    res: &mut R,
    pt: Option<GLWEBackendRef<'_, BE, Rg>>,
    sk: &S,
    source_xe: &mut Source,
    source_xa: Option<&mut Source>,
    scratch: &mut ScratchArena<'_, BE>,
) where
    R: GLWEToBackendMut<BE, Rg>,
    S: GLWESecretPreparedToBackendRef<BE, Rg>,
    Module<BE>: GLWEEncryptSkReference<BE, Rg> + GLWEEncryptSkInternal<BE, Rg> + GLWEFill<BE, Rg>,
{
    let (metadata, tmp_bytes) = {
        let res = res.to_backend_ref();
        glwe_encrypt_sk_checks::<BE, Rg>(module.n(), &res, pt.as_ref(), sk);
        let metadata = crate::component_noise::fresh_sk_noise(sk.to_backend_ref().dist, &res);
        let bytes = match &pt {
            Some(pt) => module.glwe_encrypt_sk_with_plaintext_tmp_bytes_reference(&res, pt),
            None => module.glwe_encrypt_sk_tmp_bytes_reference(&res),
        };
        (metadata, bytes)
    };
    assert!(
        scratch.available() >= tmp_bytes,
        "scratch.available() < GLWE::encrypt_sk_tmp_bytes"
    );
    {
        let mut res = &mut res.to_backend_mut();
        if let Some(source) = source_xa {
            module.glwe_fill_mask_from_source(&mut res, source);
        }
        module.glwe_encrypt_sk_internal(
            res.base2k().into(),
            res.k().as_usize(),
            &mut res.data,
            GLWEEncryptSkPlaintext::Body(pt),
            sk,
            source_xe,
            scratch,
        );
    }
    scratch.wipe(tmp_bytes);
    res.set_noise(metadata);
    res.set_canonical(true);
}

/// Portable implementation using HAL operations.
///
/// Backend implementations may call this helper without changing their override selection.
pub trait GLWEEncryptPkReference<BE: Backend, Rg: Ring = Standard> {
    fn glwe_encrypt_pk_tmp_bytes_reference<R, K>(&self, res_infos: &R, pk_infos: &K) -> usize
    where
        R: GLWEInfos,
        K: GLWEInfos;

    #[allow(clippy::too_many_arguments)]
    fn glwe_encrypt_pk_sampled_at_reference<R, P, K>(
        &self,
        res: &mut R,
        pt: Option<(&P, usize)>,
        body_noise: bool,
        pk: &K,
        k_sample: TorusPrecision,
        source_xu: &mut Source,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos;
}

impl<BE: Backend, Rg: Ring> GLWEEncryptPkReference<BE, Rg> for Module<BE>
where
    Self: GLWEEncryptPkInternal<BE, Rg>
        + VecZnxDftBytesOf
        + VmpApplyDftToDftTmpBytes
        + VecZnxBigBytesOf
        + VecZnxBigNormalizeTmpBytes
        + VecZnxIdftApplyTmpBytes,
{
    fn glwe_encrypt_pk_tmp_bytes_reference<R, K>(&self, res_infos: &R, pk_infos: &K) -> usize
    where
        R: GLWEInfos,
        K: GLWEInfos,
    {
        let size: usize = res_infos.size().max(pk_infos.size());
        let rank: usize = pk_infos.rank().into();
        let n: usize = operand_degree(self.n(), &[res_infos.n(), pk_infos.n()]);
        let lvl_0: usize = BE::scalar_znx_bytes_of(n, rank);
        let lvl_1: usize = self.vec_znx_dft_bytes_of(n, rank, 1);
        let lvl_2: usize = self.vec_znx_dft_bytes_of(n, rank + 1, size);
        let vmp: usize = self.vmp_apply_dft_to_dft_tmp_bytes(size, 1, 1, rank, rank + 1, size);
        let lvl_3: usize = BE::vec_znx_bytes_of(n, 1, vmp.div_ceil(BE::vec_znx_bytes_of(n, 1, 1))).max(
            self.vec_znx_big_bytes_of(n, 1, size)
                + self
                    .vec_znx_idft_apply_tmp_bytes()
                    .max(self.vec_znx_big_normalize_tmp_bytes()),
        );

        lvl_0 + lvl_1 + lvl_2 + lvl_3
    }

    #[allow(clippy::too_many_arguments)]
    fn glwe_encrypt_pk_sampled_at_reference<R, P, K>(
        &self,
        res: &mut R,
        pt: Option<(&P, usize)>,
        body_noise: bool,
        pk: &K,
        k_sample: TorusPrecision,
        source_xu: &mut Source,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg> + GLWEInfos,
        P: GLWEToBackendRef<BE, Rg> + GLWEInfos,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos,
    {
        if let Some((_, col)) = pt {
            assert!(col <= res.rank().as_usize(), "invalid column: exceeds the output rank");
        }
        assert!(
            scratch.available() >= self.glwe_encrypt_pk_tmp_bytes_reference(res, pk),
            "insufficient scratch for GLWE public-key encryption"
        );
        self.glwe_encrypt_pk_internal(
            res,
            pt.map(|(pt, col)| (pt.to_backend_ref(), col)),
            body_noise,
            pk,
            k_sample,
            source_xu,
            source_xe,
            scratch,
        );
        scratch.wipe(self.glwe_encrypt_pk_tmp_bytes_reference(res, pk));
    }
}

/// Refuses, before any write, what encrypting `res`, with a plaintext of the given radix and degree, under `pk` with
/// errors drawn at `k_sample` refuses, and returns the law of the ephemerals.
pub(crate) fn glwe_encrypt_pk_checks<BE: Backend, Rg: Ring, R, K>(
    module_n: usize,
    res: &R,
    pt: Option<(Base2K, Degree)>,
    pk: &K,
    k_sample: TorusPrecision,
) -> Distribution
where
    R: GLWEInfos,
    K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos,
{
    assert!(
        res.base2k() == pk.base2k(),
        "the ciphertext base2k differs from the public key's base2k"
    );
    assert!(
        res.rank() == pk.rank(),
        "the ciphertext rank differs from the public key's rank"
    );
    assert!(pk.k() >= res.k(), "invalid public key: less precise than the output");
    assert!(
        res.k() <= k_sample && k_sample <= pk.k(),
        "invalid k_sample: outside the output and key precisions"
    );
    if let Some((pt_base2k, pt_n)) = pt {
        assert!(
            pt_base2k == pk.base2k(),
            "the plaintext base2k differs from the public key's base2k"
        );
        operand_degree(module_n, &[pt_n, pk.n()]);
    }

    let pk = <K as GLWEPublicKeyPreparedToBackendRef<BE, Rg>>::to_backend_ref(pk);
    assert!(
        pk.data.cols_out() == pk.data.cols_in() + 1,
        "invalid public key: entry count differs from its rank"
    );
    operand_degree(module_n, &[res.n(), pk.n()]);

    // One ephemeral per entry, drawn like the secret: a single one leaves the masks rank-1 in u.
    public_key_ephemeral_law(pk.dist())
}

/// Law of the ephemerals a public-key encryption draws under a key of secret law `dist`.
///
/// # Panics
///
/// On an unset, encapsulated or zero law.
pub fn public_key_ephemeral_law(dist: &Distribution) -> Distribution {
    match dist {
        Distribution::NONE => panic!(
            "invalid public key: SecretDistribution::NONE, ensure it has been correctly intialized through \
         Self::generate"
        ),
        Distribution::ENCAPSULATED(_) => panic!("invalid public key: secret is tagged for encapsulation"),
        // A zero ephemeral leaves the ciphertext as the message plus fresh noise.
        Distribution::ZERO | Distribution::TernaryFixed(0) | Distribution::BinaryFixed(0) => {
            panic!("invalid public key: zero ephemeral distribution")
        }
        Distribution::TernaryProb(p) | Distribution::BinaryProb(p) if p.is_nan() || *p <= 0.0 => {
            panic!("invalid public key: zero ephemeral distribution")
        }
        dist => *dist,
    }
}

pub(crate) trait GLWEEncryptPkInternal<BE: Backend, Rg: Ring> {
    #[allow(clippy::too_many_arguments)]
    fn glwe_encrypt_pk_internal<R, K>(
        &self,
        res: &mut R,
        pt: Option<(GLWEBackendRef<'_, BE, Rg>, usize)>,
        body_noise: bool,
        pk: &K,
        k_sample: TorusPrecision,
        source_xu: &mut Source,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos;
}

impl<BE: Backend, Rg: Ring> GLWEEncryptPkInternal<BE, Rg> for Module<BE>
where
    Self: VecZnxDftApply<BE, Rg>
        + VmpApplyDftToDft<BE, Rg>
        + VmpApplyDftToDftTmpBytes
        + VecZnxDftZero<BE, Rg>
        + VecZnxZero<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxIdftApplyTmpBytes
        + VecZnxBigAddNoise<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + ModuleN
        + ScalarZnxFillDistribution<BE, Rg>,
{
    #[allow(clippy::too_many_arguments)]
    fn glwe_encrypt_pk_internal<R, K>(
        &self,
        res: &mut R,
        pt: Option<(GLWEBackendRef<'_, BE, Rg>, usize)>,
        body_noise: bool,
        pk: &K,
        k_sample: TorusPrecision,
        source_xu: &mut Source,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE, Rg>,
        K: GLWEPublicKeyPreparedToBackendRef<BE, Rg> + GLWEInfos,
    {
        {
            let res_ref = res.to_backend_ref();
            let dist: Distribution = glwe_encrypt_pk_checks(
                self.n(),
                &res_ref,
                pt.as_ref().map(|(pt, _)| (pt.base2k(), pt.n())),
                pk,
                k_sample,
            );

            let pk = <K as GLWEPublicKeyPreparedToBackendRef<BE, Rg>>::to_backend_ref(pk);
            let n: usize = res_ref.n().as_usize();
            let base2k: usize = pk.base2k().into();
            let work_size: usize = k_sample.as_usize().div_ceil(base2k);
            // Plaintexts may be more precise than the selected key prefix. Keep
            // their previously supported tail before the final normalization;
            // IDFT zero-extends the narrower product into this wider accumulator.
            let big_size = work_size.max(pt.as_ref().map_or(0, |(pt, _)| pt.size().min(pk.size())));
            let res_k: usize = res_ref.k().as_usize();
            let rank: usize = pk.data.cols_in();

            drop(res_ref);
            let res = &mut res.to_backend_mut();
            let scratch = scratch.borrow();
            let (mut u, scratch_1) = scratch.take_scalar_znx_scratch(n, rank);
            let (mut u_dft, scratch_1) = scratch_1.take_vec_znx_dft_scratch(n, rank, 1);
            for l in 0..rank {
                self.scalar_znx_fill_distribution(&mut u.to_backend_mut(), l, dist, &source_xu.new_private_seed());
                self.vec_znx_dft_apply(
                    1,
                    0,
                    &mut u_dft.to_backend_mut(),
                    l,
                    &scalar_znx_as_vec_znx_backend_ref_from_mut::<BE, Rg>(&u),
                    l,
                );
            }

            let (mut res_dft, mut scratch_1) = scratch_1.take_vec_znx_dft_scratch(n, rank + 1, work_size);
            self.vmp_apply_dft_to_dft(
                &mut res_dft.to_backend_mut(),
                &u_dft.to_backend_ref(),
                &pk.data,
                0,
                &mut scratch_1.borrow(),
            );

            {
                let (mut ci_big, mut scratch_2) = scratch_1.borrow().take_vec_znx_big_scratch(n, 1, big_size);
                for i in 0..rank + 1 {
                    self.vec_znx_idft_apply(&mut ci_big.to_backend_mut(), 0, &res_dft.to_backend_ref(), i, &mut scratch_2);
                    if i > 0 || body_noise {
                        // The product keeps only leading whole limbs of the key. Add
                        // fresh error at the selected grid, then normalize once.
                        self.vec_znx_big_add_noise(
                            base2k,
                            k_sample.as_usize(),
                            &mut ci_big,
                            0,
                            Noise::ENCRYPTION,
                            &source_xe.new_private_seed(),
                        );
                    }

                    if let Some((pt, col)) = &pt
                        && *col == i
                    {
                        self.vec_znx_big_add_small_assign(&mut ci_big.to_backend_mut(), 0, &pt.data, 0);
                    }

                    self.vec_znx_big_normalize(
                        &mut res.data,
                        base2k,
                        res_k,
                        0,
                        i,
                        &ci_big.to_backend_ref(),
                        base2k,
                        0,
                        None,
                        &mut scratch_2,
                    );
                }
            }
        }
        res.set_canonical(true);
    }
}

pub(crate) trait GLWEEncryptSkInternal<BE: Backend, Rg: Ring> {
    #[allow(clippy::too_many_arguments)]
    fn glwe_encrypt_sk_internal<'pt, S>(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnx<BE::BufMut<'_>, BE::ZnxWord, Rg>,
        pt: GLWEEncryptSkPlaintext<'pt, BE, Rg>,
        sk: &S,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretPreparedToBackendRef<BE, Rg>;
}

pub(crate) enum GLWEEncryptSkPlaintext<'a, BE: Backend + 'a, Rg: Ring> {
    Body(Option<GLWEBackendRef<'a, BE, Rg>>),
    Mask(GLWEBackendRef<'a, BE, Rg>),
    MaskDft(VecZnxDftBackendRef<'a, BE, Rg>, usize),
}

impl<BE: Backend, Rg: Ring> GLWEEncryptSkInternal<BE, Rg> for Module<BE>
where
    Self: VecZnxDftApply<BE, Rg>
        + VecZnxDftZero<BE, Rg>
        + VecZnxDftSubAssign<BE, Rg>
        + SvpApplyDftToDft<BE, Rg>
        + SvpApplyDftToDftAssign<BE, Rg>
        + VecZnxIdftApply<BE, Rg>
        + VecZnxBigAddNoise<BE, Rg>
        + VecZnxBigAddSmallAssign<BE, Rg>
        + VecZnxBigNormalize<BE, Rg>,
{
    fn glwe_encrypt_sk_internal<'pt, S>(
        &self,
        base2k: usize,
        k: usize,
        res: &mut VecZnx<BE::BufMut<'_>, BE::ZnxWord, Rg>,
        pt: GLWEEncryptSkPlaintext<'pt, BE, Rg>,
        sk: &S,
        source_xe: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        S: GLWESecretPreparedToBackendRef<BE, Rg>,
    {
        let sk = sk.to_backend_ref();

        crate::layouts::assert_secret_set(&sk.dist);
        assert!(
            res.cols() == sk.rank().as_usize() + 1,
            "GLWE encryption expects a full ciphertext with pre-sampled mask columns"
        );

        // Match the query's live limbs even when the destination has spare capacity.
        // The DFT reads just this prefix and normalization zeros the remaining body limbs.
        let size = k.div_ceil(base2k);
        let n = res.n();
        let (mut sum, mut work) = scratch.borrow().take_vec_znx_dft_scratch(n, 1, size);
        // A GGSW mask entry starts with m * s_i. At rank one the accumulator
        // itself can hold the only use of the row plaintext's transform.
        let body_pt = match pt {
            GLWEEncryptSkPlaintext::Mask(pt) => {
                self.vec_znx_dft_apply(1, 0, &mut sum, 0, &pt.data, 0);
                self.svp_apply_dft_to_dft_assign(&mut sum, 0, &sk.data, 0);
                None
            }
            GLWEEncryptSkPlaintext::MaskDft(pt, i) => {
                self.svp_apply_dft_to_dft(&mut sum, 0, &sk.data, i, &pt, 0);
                None
            }
            GLWEEncryptSkPlaintext::Body(pt) => {
                self.vec_znx_dft_zero(&mut sum, 0);
                pt
            }
        };
        {
            let masks = vec_znx_backend_ref_from_mut::<BE, Rg>(res);
            let (mut product, _) = work.borrow().take_vec_znx_dft_scratch(n, 1, size);
            for i in 1..res.cols() {
                self.vec_znx_dft_apply(1, 0, &mut product, 0, &masks, i);
                self.svp_apply_dft_to_dft_assign(&mut product, 0, &sk.data, i - 1);
                self.vec_znx_dft_sub_assign(&mut sum, 0, &product.to_backend_ref(), 0);
            }
        }

        // IDFT zero-extends the product. A low plaintext limb can break a tie
        // at the result precision, so retain it through the only rounding.
        let body_size = body_pt.as_ref().map_or(size, |pt| size.max(pt.size()));
        let (mut body, mut tmp) = work.take_vec_znx_big_scratch(n, 1, body_size);
        self.vec_znx_idft_apply(&mut body, 0, &sum.to_backend_ref(), 0, &mut tmp);
        self.vec_znx_big_add_noise(base2k, k, &mut body, 0, Noise::ENCRYPTION, &source_xe.new_private_seed());
        if let Some(pt) = body_pt
            && let Some(live) = precision_limbs::<BE, Rg>(&pt.data, pt.base2k(), pt.k())
        {
            self.vec_znx_big_add_small_assign(&mut body, 0, &live, 0);
        }
        self.vec_znx_big_normalize(res, base2k, k, 0, 0, &body.to_backend_ref(), base2k, 0, None, &mut tmp);
    }
}
