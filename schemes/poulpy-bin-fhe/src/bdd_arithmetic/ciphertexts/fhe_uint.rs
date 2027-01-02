use super::fhe_uint_prepared::packing_unit_host;
use poulpy_core::GetDistribution;
use poulpy_core::layouts::prepared::GGLWEPreparedBackendRef;
use poulpy_core::{
    Distribution, GLWEAdd, GLWECopy, GLWEDecrypt, GLWEEncryptSk, GLWEKeyswitch, GLWENoise, GLWEPack, GLWERotate, GLWESub,
    GLWETrace, LWEFromGLWE, ScratchArenaTakeGLWE, ScratchArenaTakeGLWEPlaintext, TransferInto,
    layouts::{
        Base2K, Degree, GGLWEInfos, GGSWInfos, GLWE, GLWEAlloc, GLWEBackendRef, GLWEInfos, GLWELayout, GLWENarrowedLayout,
        GLWEPlaintext, GLWEPlaintextAlloc, GLWEPlaintextLayout, GLWESecretPreparedToBackendRef, GLWEToBackendMut,
        GLWEToBackendRef, GetAutomorphismKey, LWEInfos, LWEToBackendMut, ModuleCoreAlloc, Rank, SetK, TorusPrecision,
    },
};
#[cfg(feature = "capture")]
use poulpy_hal::layouts::EncodedRole;
use poulpy_hal::layouts::ZnxWord;
use poulpy_hal::layouts::{VecZnxBackendMut, ZnxView, ZnxViewMut, vec_znx_backend_mut};
use poulpy_hal::{
    alloc_aligned,
    api::{ModuleLogN, ModuleN, VecZnxAddAssign},
    layouts::{
        Backend, CopyFromHost, CopyToHost, Data, HostBackend, HostDataMut, HostDataRef, Module, ScratchArena, Standard, Stats,
        VecZnx, vec_znx_backend_ref,
    },
    source::Source,
    wipe_bytes,
};
use std::{borrow::Borrow, marker::PhantomData, ops::Range};

use crate::bdd_arithmetic::{FheUintPrepared, FromBits, GLWECmux, GetGGSWBit, ToBits, UnsignedInteger};
use crate::check_mask_precision;
use poulpy_core::layouts::prepared::GGSWPreparedToBackendRef;
use poulpy_core::{GLWEBytesOf, GLWEPlaintextBytesOf};

/// A packed GLWE ciphertext encrypting the bits of a [`UnsignedInteger`].
///
/// All `T::BITS` bits of the plaintext integer are stored in the coefficient
/// slots of a single GLWE polynomial using the interleaved layout defined by
/// [`UnsignedInteger::bit_index`].  This layout allows individual bits or
/// whole bytes to be extracted via a single rotate-and-trace operation.
///
/// ## Lifecycle
///
/// 1. Allocate with [`FheUint::alloc`] or [`FheUint::alloc_from_infos`].
/// 2. Encrypt with [`FheUint::encrypt_sk`].
/// 3. Call `FheUintPrepared::prepare` to convert
///    each bit into a GGSW ciphertext ready for CMux-based circuit evaluation.
/// 4. After BDD evaluation, fresh result bits are packed back into a new
///    `FheUint` with [`FheUint::pack`].
///
/// ## Thread Safety
///
/// `FheUint<&[u8], T>` is `Sync`; shared references can be passed to multiple
/// evaluation threads simultaneously.
pub struct FheUint<D: Data, T: UnsignedInteger, W: ZnxWord> {
    pub(crate) bits: GLWE<D, W>,
    pub(crate) _phantom: PhantomData<T>,
}

impl<D: Data, T: UnsignedInteger, W: ZnxWord> FheUint<D, T, W> {
    pub fn alloc_from_infos<M, A>(module: &M, infos: &A) -> Self
    where
        M: GLWEAlloc + ModuleCoreAlloc<OwnedBuf = D, ZnxWord = W> + ModuleN,
        A: GLWEInfos,
    {
        #[cfg(debug_assertions)]
        {
            assert_eq!(module.n(), infos.n().as_usize());
        }

        Self::alloc(module, infos.base2k(), infos.k(), infos.rank())
    }

    pub fn alloc<M>(module: &M, base2k: Base2K, k: TorusPrecision, rank: Rank) -> Self
    where
        M: ModuleCoreAlloc<OwnedBuf = D, ZnxWord = W> + GLWEAlloc + ModuleN,
    {
        Self {
            bits: module.glwe_alloc(base2k, k, rank),
            _phantom: PhantomData,
        }
    }
}

impl<D1, D2, T, W> TransferInto<FheUint<D2, T, W>> for FheUint<D1, T, W>
where
    D1: Data + CopyToHost,
    D2: Data + CopyFromHost,
    T: UnsignedInteger,
    W: ZnxWord,
{
    fn transfer_into(&self, dst: &mut FheUint<D2, T, W>) {
        self.bits.transfer_into(&mut dst.bits);
    }
}

impl<D: Data, T: UnsignedInteger, W: ZnxWord> LWEInfos for FheUint<D, T, W> {
    fn noise(&self) -> Option<poulpy_core::ComponentNoise> {
        self.bits.noise()
    }

    fn base2k(&self) -> poulpy_core::layouts::Base2K {
        self.bits.base2k()
    }

    fn max_size(&self) -> usize {
        self.bits.max_size()
    }

    fn n(&self) -> poulpy_core::layouts::Degree {
        self.bits.n()
    }

    fn k(&self) -> TorusPrecision {
        self.bits.k()
    }
}

impl<D: Data, T: UnsignedInteger, W: ZnxWord> GLWEInfos for FheUint<D, T, W> {
    fn rank(&self) -> poulpy_core::layouts::Rank {
        self.bits.rank()
    }
}

/// Encode the public word used by packed encryption, with two bits of precision.
/// Use this encoding to reconstruct the interleaved polynomial from a public input.
/// The module degree must be a multiple of the word width. The digits are computed on the host and uploaded once.
pub fn encode_word_host<BE, T>(module: &Module<BE>, base2k: Base2K, word: T) -> GLWEPlaintext<BE::OwnedBuf, i64>
where
    BE: Backend<ZnxWord = i64>,
    T: UnsignedInteger + ToBits,
{
    assert!(module.n().is_multiple_of(T::BITS as usize), "invalid packed word degree");
    let mut pt = module.glwe_plaintext_alloc(base2k, TorusPrecision(2));
    write_word_host(module, base2k, word, &mut vec_znx_backend_mut::<BE, _>(pt.data_mut()));
    pt
}

fn write_word_host<BE: Backend<ZnxWord = i64>, T: UnsignedInteger + ToBits>(
    module: &Module<BE>,
    base2k: Base2K,
    word: T,
    dst: &mut VecZnxBackendMut<'_, BE>,
) {
    let n = module.n();
    let unit = packing_unit_host(base2k);
    let bytes = VecZnx::<&[u8], i64>::bytes_of(n, 1, dst.size());
    let mut digits = WipeOnDrop(alloc_aligned::<u8>(bytes));
    let mut poly = VecZnx::<_, i64>::from_data(&mut digits.0[..bytes], n, 1, dst.size());
    let log_gap = module.log_n() - T::LOG_BITS as usize;
    for i in 0..T::BITS as usize {
        let bit = word.bit(i) as i64;
        for limb in 0..unit.size() {
            poly.at_mut(0, limb)[T::bit_index(i) << log_gap] = bit * unit.at(0, limb)[0];
        }
    }
    BE::copy_host_to_view(dst.data_mut(), &digits.0[..bytes]);
    #[cfg(feature = "capture")]
    BE::declare_encoded(module, EncodedRole::Plaintext, base2k.as_usize(), dst, 0);
}

// Packed and prepared encryption must reject invalid secrets before declaring any plaintext.
pub(crate) fn check_word_encryption<T: UnsignedInteger>(n: usize, res: &impl GLWEInfos, sk: &(impl GLWEInfos + GetDistribution)) {
    assert!(
        n.is_multiple_of(T::BITS as usize),
        "the module degree is not a multiple of the integer width"
    );
    assert!(
        res.n().as_usize() == n,
        "the ciphertext degree differs from the module degree"
    );
    assert!(sk.n().as_usize() == n, "the secret degree differs from the module degree");
    assert!(res.rank() == sk.rank(), "the ciphertext rank differs from the secret's rank");
    check_mask_precision(res);
    assert!(
        *sk.dist() != Distribution::NONE,
        "glwe secret distribution is NONE (have you prepared the key?)"
    );
}

impl<D: Data, T: UnsignedInteger + ToBits> FheUint<D, T, i64> {
    #[allow(clippy::too_many_arguments)]
    pub fn encrypt_sk<S, M, BE>(
        &mut self,
        module: &M,
        data: T,
        sk_glwe: &S,
        source_xe: &mut Source,
        source_xa: &mut Source,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend<ZnxWord = i64>,
        GLWE<D, i64>: GLWEToBackendMut<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        M: Borrow<Module<BE>>
            + GLWEBytesOf<BE>
            + ModuleLogN
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWEPlaintextAlloc
            + GLWEPlaintextBytesOf<BE>
            + GLWEEncryptSk<BE>,
    {
        check_word_encryption::<T>(module.n(), self, &sk_glwe.to_backend_ref());
        let bytes = self.encrypt_sk_tmp_bytes(module);
        assert!(scratch.available() >= bytes, "encrypt_sk: insufficient scratch");

        let layout = GLWEPlaintextLayout {
            n: self.n(),
            base2k: self.base2k(),
            k: 2usize.into(),
        };
        scratch.with_wipe(bytes, |scratch| {
            let (mut pt, mut work) = scratch.borrow().take_glwe_plaintext_scratch::<_, Standard>(&layout);
            write_word_host(module.borrow(), layout.base2k, data, pt.data_mut());
            module.glwe_encrypt_sk(&mut self.bits, &pt, sk_glwe, source_xe, source_xa, &mut work);
        });
    }

    pub fn encrypt_sk_tmp_bytes<M, BE: Backend>(&self, module: &M) -> usize
    where
        M: GLWEBytesOf<BE> + GLWEPlaintextBytesOf<BE> + ModuleLogN + GLWEEncryptSk<BE>,
    {
        let pt_infos = GLWEPlaintextLayout {
            n: self.n(),
            base2k: self.base2k(),
            k: 2_usize.into(),
        };
        BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&pt_infos))
            .checked_add(module.glwe_encrypt_sk_with_plaintext_tmp_bytes(self, &pt_infos))
            .expect("encryption scratch size overflow")
    }
}

/// Clears host staging on return and on unwind, including in a caller-provided bit decoder.
struct WipeOnDrop<B: AsMut<[u8]>>(B);

impl<B: AsMut<[u8]>> Drop for WipeOnDrop<B> {
    fn drop(&mut self) {
        wipe_bytes(self.0.as_mut());
    }
}

impl<D: Data, T: UnsignedInteger + FromBits> FheUint<D, T, i64> {
    pub fn noise_stats<S, M, BE>(&self, module: &M, want: u32, sk: &S, scratch: &mut ScratchArena<'_, BE>) -> Stats
    where
        BE: Backend<OwnedBuf: HostDataMut + HostDataRef, ZnxWord = i64> + HostBackend,
        Self: GLWEToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        M: GLWEBytesOf<BE>
            + ModuleLogN
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWEPlaintextAlloc
            + GLWEDecrypt<BE>
            + GLWENoise<BE>,
        for<'a> BE::BufRef<'a>: HostDataRef,
        for<'a> BE::BufMut<'a>: HostDataMut,
    {
        assert!(
            module.n().is_multiple_of(T::BITS as usize),
            "the module degree is not a multiple of the integer width"
        );
        assert!(
            self.n() == module.n() as u32,
            "the ciphertext degree differs from the module degree"
        );
        assert!(
            sk.n() == module.n() as u32,
            "the secret degree differs from the module degree"
        );

        let pt_infos = GLWEPlaintextLayout {
            n: self.n(),
            base2k: self.base2k(),
            k: 2_usize.into(),
        };
        let mut pt: GLWEPlaintext<BE::OwnedBuf, BE::ZnxWord> = module.glwe_plaintext_alloc_from_infos(&pt_infos);
        let mut data_bits = vec![0i64; module.n()];
        let log_gap: usize = module.log_n() - T::LOG_BITS as usize;
        for i in 0..T::BITS as usize {
            data_bits[T::bit_index(i) << log_gap] = want.bit(i) as i64
        }
        pt.encode_vec_i64(&data_bits, TorusPrecision(2));
        let mut scratch_1 = scratch.borrow();
        module.glwe_noise(self, &pt, sk, &mut scratch_1)
    }

    pub fn decrypt<S, M, BE>(&self, module: &M, sk_glwe: &S, scratch: &mut ScratchArena<'_, BE>) -> T
    where
        BE: Backend<ZnxWord = i64>,
        Self: GLWEToBackendRef<BE>,
        S: GLWESecretPreparedToBackendRef<BE> + GLWEInfos,
        M: GLWEBytesOf<BE>
            + ModuleLogN
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWEPlaintextAlloc
            + GLWEPlaintextBytesOf<BE>
            + GLWEDecrypt<BE>,
    {
        Self::decrypt_word(module, self, sk_glwe, scratch)
    }

    pub(super) fn decrypt_word<M, BE, R, S>(module: &M, word: &R, sk_glwe: &S, scratch: &mut ScratchArena<'_, BE>) -> T
    where
        BE: Backend<ZnxWord = i64>,
        R: GLWEInfos + GLWEToBackendRef<BE>,
        S: GLWEInfos + GLWESecretPreparedToBackendRef<BE>,
        M: ModuleLogN + GLWEPlaintextBytesOf<BE> + GLWEDecrypt<BE>,
    {
        assert!(
            module.n().is_multiple_of(T::BITS as usize),
            "the module degree is not a multiple of the integer width"
        );
        assert!(
            word.n() == module.n() as u32,
            "the ciphertext degree differs from the module degree"
        );
        assert!(
            sk_glwe.n() == module.n() as u32,
            "the secret degree differs from the module degree"
        );
        assert!(
            word.rank() == sk_glwe.rank(),
            "the ciphertext rank differs from the secret's rank"
        );
        let bytes = Self::word_decrypt_tmp_bytes(module, word);
        assert!(scratch.available() >= bytes, "decrypt: insufficient scratch");

        let pt_infos = GLWEPlaintextLayout {
            n: word.n(),
            base2k: word.base2k(),
            k: 2_usize.into(),
        };

        scratch.with_wipe(bytes, |scratch| {
            let (mut pt, mut work) = scratch.borrow().take_glwe_plaintext_scratch::<_, Standard>(&pt_infos);
            module.glwe_decrypt(word, &mut pt, sk_glwe, &mut work);

            let data = pt.data();
            let len = VecZnx::<&[u8], i64>::bytes_of(data.n(), 1, data.size());
            let mut host = WipeOnDrop(alloc_aligned::<u8>(len));
            BE::copy_view_to_host(&BE::view_ref_mut(data.data()), &mut host.0[..len]);
            let digits = VecZnx::from_shape(&host.0[..len], data.shape());
            Self::decode_bits_host(&digits, pt.base2k())
        })
    }

    /// Reassembles the interleaved bits of [`encode_word_host`] from a checked plaintext.
    /// The caller must ensure the selected coefficients encode bits.
    ///
    /// # Panics
    ///
    /// If the plaintext precision differs from two or the degree is not a multiple of the word width.
    pub fn decode_plaintext_host<P: HostDataRef>(pt: &GLWEPlaintext<P, i64>) -> T {
        assert!(
            pt.k().as_usize() == 2 && pt.n().as_usize().is_multiple_of(T::BITS as usize),
            "invalid packed word"
        );
        Self::decode_bits_host(pt.data(), pt.base2k())
    }

    fn decode_bits_host<P: HostDataRef>(data: &VecZnx<P, i64>, base2k: Base2K) -> T {
        let log_gap = data.n().ilog2() - T::LOG_BITS;
        let mut bits = WipeOnDrop(vec![0u8; T::BITS as usize]);
        for (i, bit) in bits.0.iter_mut().enumerate() {
            *bit = data.decode_coeff_i64(base2k.into(), 0, 2, T::bit_index(i) << log_gap) as u8;
        }
        T::from_bits(&bits.0)
    }

    pub fn decrypt_tmp_bytes<M, BE: Backend>(&self, module: &M) -> usize
    where
        M: GLWEBytesOf<BE> + GLWEPlaintextBytesOf<BE> + ModuleLogN + GLWEDecrypt<BE>,
    {
        Self::word_decrypt_tmp_bytes(module, self)
    }

    pub(super) fn word_decrypt_tmp_bytes<M, BE: Backend>(module: &M, word: &impl GLWEInfos) -> usize
    where
        M: GLWEPlaintextBytesOf<BE> + GLWEDecrypt<BE>,
    {
        let pt_infos = GLWEPlaintextLayout {
            n: word.n(),
            base2k: word.base2k(),
            k: 2_usize.into(),
        };
        BE::scratch_aligned(module.glwe_plaintext_bytes_of_from_infos(&pt_infos))
            .checked_add(module.glwe_decrypt_tmp_bytes(word))
            .expect("decryption scratch size overflow")
    }
}

impl<D: Data, T: UnsignedInteger> FheUint<D, T, i64> {
    /// Packs `Vec<GLWE(bit[i])>` into [`FheUint`].
    pub fn pack<G, M, H, BE>(&mut self, module: &M, mut bits: Vec<G>, keys: &H, scratch: &mut ScratchArena<'_, BE>)
    where
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        G: GLWEToBackendMut<BE> + GLWEInfos,
        M: GLWEBytesOf<BE> + ModuleLogN + GLWEPack<BE> + GLWECopy<BE>,
        H: GetAutomorphismKey<BE>,
        GLWE<D, BE::ZnxWord>: GLWEToBackendMut<BE>,
    {
        Self::pack_bits(module, &mut self.bits, &mut bits, keys, scratch);
    }

    fn pack_bits<BE: Backend<ZnxWord = i64>, G, R, H>(
        module: &(impl ModuleLogN + GLWEPack<BE>),
        res: &mut R,
        bits: &mut [G],
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        R: GLWEToBackendMut<BE> + GLWEInfos,
        G: GLWEToBackendMut<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>,
    {
        let log_gap = module.log_n() - T::LOG_BITS as usize;
        let cts = bits
            .iter_mut()
            .take(T::BITS as usize)
            .enumerate()
            .map(|(i, bit)| (T::bit_index(i) << log_gap, bit))
            .collect();
        module.glwe_pack(res, cts, log_gap, keys, scratch);
    }

    /// Scratch bytes of [`FheUint::splice_u16`] for operands `a` and `b` into `res`: its two byte splices run one after the other.
    ///
    /// # Panics
    ///
    /// If `keys` lacks a key the trace reads.
    pub fn splice_u16_tmp_bytes<R, A, B, H, M, BE>(module: &M, res_infos: &R, a_infos: &A, b_infos: &B, keys: &H) -> usize
    where
        BE: Backend,
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWEBytesOf<BE> + GLWECopy<BE> + GLWERotate<BE> + GLWETrace<BE>,
    {
        // The second splice reads the first's result, which has the layout of res, beside it.
        BE::scratch_aligned(module.glwe_bytes_of_from_infos(res_infos))
            + Self::splice_u8_tmp_bytes(module, res_infos, a_infos, b_infos, keys)
                .max(Self::splice_u8_tmp_bytes(module, res_infos, res_infos, b_infos, keys))
    }

    /// Scratch bytes of [`FheUint::splice_u8`] for operands `a` and `b` into `res`: the copy of `a`, the byte zeroing and the isolation of `b`'s byte run one after the other.
    ///
    /// # Panics
    ///
    /// If `keys` lacks a key the trace reads.
    pub fn splice_u8_tmp_bytes<R, A, B, H, M, BE>(module: &M, res_infos: &R, a_infos: &A, b_infos: &B, keys: &H) -> usize
    where
        BE: Backend,
        R: GLWEInfos,
        A: GLWEInfos,
        B: GLWEInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWEBytesOf<BE> + GLWECopy<BE> + GLWERotate<BE> + GLWETrace<BE>,
    {
        module
            .glwe_copy_tmp_bytes(res_infos, a_infos)
            .max(Self::zero_byte_tmp_bytes(module, res_infos, keys))
            .max(
                BE::scratch_aligned(module.glwe_bytes_of_from_infos(b_infos))
                    + trace_assign_tmp_bytes(module, byte_levels::<T>(b_infos), b_infos, keys)
                        .max(module.glwe_rotate_tmp_bytes()),
            )
    }

    #[allow(clippy::too_many_arguments)]
    // Self <- ((a.rotate_right(dst<<4) & 0xFFFF_0000) | (b.rotate_right(src<<4) & 0x0000_FFFF)).rotate_left(dst<<4);
    pub fn splice_u16<A, B, H, M, BE>(
        &mut self,
        module: &M,
        dst: usize,
        src: usize,
        a: &A,
        b: &B,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        Self: GLWEToBackendMut<BE>,
        A: GLWEToBackendRef<BE> + GLWEInfos,
        B: GLWEToBackendRef<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWEBytesOf<BE>
            + ModuleLogN
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWERotate<BE>
            + GLWETrace<BE>
            + GLWESub<BE>
            + GLWEAdd<BE>
            + GLWECopy<BE>,
        for<'a> ScratchArena<'a, BE>: ScratchArenaTakeFheUint<'a, T, BE>,
    {
        assert!(dst < (T::BITS >> 4) as usize);
        assert!(src < (T::BITS >> 4) as usize);
        assert!(
            scratch.available() >= Self::splice_u16_tmp_bytes(module, self, a, b, keys),
            "splice_u16: insufficient scratch"
        );

        let (mut tmp, mut scratch_1) = scratch.borrow().take_glwe_scratch(self);
        splice_u8_into::<T, _, _, _, _, _, _>(&mut tmp, module, dst << 1, src << 1, a, b, keys, &mut scratch_1);
        self.splice_u8(module, (dst << 1) + 1, (src << 1) + 1, &tmp, b, keys, &mut scratch_1);
    }

    #[allow(clippy::too_many_arguments)]
    // Self <- ((a.rotate_right(dst<<3) & 0xFFFF_FF00) | (b.rotate_right(src<<3) & 0x0000_00FF)).rotate_left(dst<<3);
    pub fn splice_u8<A, B, H, M, BE>(
        &mut self,
        module: &M,
        dst: usize,
        src: usize,
        a: &A,
        b: &B,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        Self: GLWEToBackendMut<BE>,
        A: GLWEToBackendRef<BE> + GLWEInfos,
        B: GLWEToBackendRef<BE> + GLWEInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWEBytesOf<BE>
            + ModuleLogN
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWERotate<BE>
            + GLWETrace<BE>
            + GLWESub<BE>
            + GLWEAdd<BE>
            + GLWECopy<BE>,
        for<'a> ScratchArena<'a, BE>: ScratchArenaTakeFheUint<'a, T, BE>,
    {
        assert!(dst < (T::BITS >> 3) as usize);
        assert!(src < (T::BITS >> 3) as usize);
        assert!(
            scratch.available() >= Self::splice_u8_tmp_bytes(module, self, a, b, keys),
            "splice_u8: insufficient scratch"
        );

        splice_u8_into::<T, _, _, _, _, _, _>(self, module, dst, src, a, b, keys, scratch);
    }
}

/// The levels a byte isolation traces.
fn byte_levels<T: UnsignedInteger>(infos: &impl GLWEInfos) -> Range<usize> {
    (T::LOG_BITS - T::LOG_BYTES) as usize..infos.log_n()
}

/// [`FheUint::splice_u8`] into any destination of the layout of an `FheUint` of `T`.
#[allow(clippy::too_many_arguments)]
fn splice_u8_into<T, R, A, B, H, M, BE>(
    res: &mut R,
    module: &M,
    dst: usize,
    src: usize,
    a: &A,
    b: &B,
    keys: &H,
    scratch: &mut ScratchArena<'_, BE>,
) where
    T: UnsignedInteger,
    BE: Backend<ZnxWord = i64>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    A: GLWEToBackendRef<BE> + GLWEInfos,
    B: GLWEToBackendRef<BE> + GLWEInfos,
    H: GetAutomorphismKey<BE>,
    M: GLWEBytesOf<BE> + ModuleLogN + GLWERotate<BE> + GLWETrace<BE> + GLWESub<BE> + GLWEAdd<BE> + GLWECopy<BE>,
{
    // 1) Zero the byte receiver
    let log_gap: usize = module.log_n() - T::LOG_BITS as usize;
    let trace_start = (T::LOG_BITS - T::LOG_BYTES) as usize;
    let rot: i64 = (T::bit_index(dst << 3) << log_gap) as i64;

    module.glwe_copy(res, a, scratch);

    zero_byte_into::<T, _, _, _, _>(res, module, dst, keys, scratch);

    // Isolate the byte to transfer from a
    let (mut tmp_fhe_uint_byte, mut scratch_1) = scratch.borrow().take_glwe_scratch(b);

    // Move a[byte_a] into a[dst]
    module.glwe_rotate(-((T::bit_index(src << 3) << log_gap) as i64), &mut tmp_fhe_uint_byte, b);

    // Zeroes all other bytes
    let log_n = tmp_fhe_uint_byte.log_n();
    module.glwe_trace_assign(&mut tmp_fhe_uint_byte, trace_start..log_n, false, true, keys, &mut scratch_1);

    // Moves back self[0] to self[byte_tg]
    module.glwe_rotate_assign(rot, &mut tmp_fhe_uint_byte, &mut scratch_1);

    // Add self[0] += a[0]
    module.glwe_add_assign(res, &tmp_fhe_uint_byte);
}

/// [`FheUint::zero_byte`] on any destination of the layout of an `FheUint` of `T`.
fn zero_byte_into<T, R, M, H, BE>(res: &mut R, module: &M, byte: usize, keys: &H, scratch: &mut ScratchArena<'_, BE>)
where
    T: UnsignedInteger,
    BE: Backend<ZnxWord = i64>,
    R: GLWEToBackendMut<BE> + GLWEInfos,
    H: GetAutomorphismKey<BE>,
    M: GLWEBytesOf<BE> + ModuleLogN + GLWERotate<BE> + GLWETrace<BE> + GLWESub<BE>,
{
    let log_gap: usize = module.log_n() - T::LOG_BITS as usize;
    let trace_start = (T::LOG_BITS - T::LOG_BYTES) as usize;
    let rot: i64 = (T::bit_index(byte << 3) << log_gap) as i64;

    // Move a to self and align byte
    module.glwe_rotate_assign(-rot, res, scratch);

    {
        // Stores this byte (everything else zeroed) into tmp_trace
        let (mut tmp_trace, mut scratch_1) = scratch.borrow().take_glwe_scratch(&*res);
        let log_n = tmp_trace.log_n();
        module.glwe_trace(&mut tmp_trace, trace_start..log_n, false, true, &*res, keys, &mut scratch_1);

        // Subtracts to self to zero it
        module.glwe_sub_assign(res, &tmp_trace);
    }

    // Move a to self and align byte
    module.glwe_rotate_assign(rot, res, scratch);
}

/// Scratch bytes of tracing `a_infos` over `levels` into `res_infos`, sized from the key of the first rotation as the trace reads it.
fn trace_tmp_bytes<M, R, A, H, BE>(module: &M, levels: Range<usize>, res_infos: &R, a_infos: &A, keys: &H) -> usize
where
    BE: Backend,
    R: GLWEInfos,
    A: GLWEInfos,
    H: GetAutomorphismKey<BE>,
    M: GLWECopy<BE> + GLWETrace<BE>,
{
    let Some(&first) = module.glwe_trace_galois_elements(res_infos.n(), levels, false).first() else {
        return module.glwe_copy_tmp_bytes(res_infos, a_infos);
    };
    let atk = keys
        .get_automorphism_key(first, res_infos.k().max(a_infos.k()))
        .unwrap_or_else(|e| panic!("trace rotation {first}: {e}"));
    module.glwe_trace_tmp_bytes(res_infos, a_infos, &atk)
}

/// Scratch bytes of tracing `res_infos` in place over `levels`, sized from the key of the first rotation as the trace reads it.
fn trace_assign_tmp_bytes<M, R, H, BE>(module: &M, levels: Range<usize>, res_infos: &R, keys: &H) -> usize
where
    BE: Backend,
    R: GLWEInfos,
    H: GetAutomorphismKey<BE>,
    M: GLWETrace<BE>,
{
    let Some(&first) = module.glwe_trace_galois_elements(res_infos.n(), levels, false).first() else {
        return 0;
    };
    let atk = keys
        .get_automorphism_key(first, res_infos.k())
        .unwrap_or_else(|e| panic!("trace rotation {first}: {e}"));
    module.glwe_trace_assign_tmp_bytes(res_infos, &atk)
}

impl<BE: Backend, D: Data, T: UnsignedInteger> GLWEToBackendRef<BE> for FheUint<D, T, BE::ZnxWord>
where
    GLWE<D, BE::ZnxWord>: GLWEToBackendRef<BE>,
{
    fn to_backend_ref(&self) -> GLWE<<BE as Backend>::BufRef<'_>, <BE as Backend>::ZnxWord> {
        self.bits.to_backend_ref()
    }
}

impl<BE: Backend, D: Data, T: UnsignedInteger> GLWEToBackendMut<BE> for FheUint<D, T, BE::ZnxWord>
where
    GLWE<D, BE::ZnxWord>: GLWEToBackendMut<BE>,
{
    fn to_backend_mut(&mut self) -> GLWE<<BE as Backend>::BufMut<'_>, <BE as Backend>::ZnxWord> {
        self.bits.to_backend_mut()
    }

    fn set_canonical(&mut self, canonical: bool) {
        self.bits.set_canonical(canonical)
    }

    fn set_noise(&mut self, metadata: Option<poulpy_core::ComponentNoise>) {
        GLWEToBackendMut::<BE>::set_noise(&mut self.bits, metadata);
    }

    fn set_statement(&mut self, statement: Option<poulpy_core::layouts::Statement>) {
        GLWEToBackendMut::<BE>::set_statement(&mut self.bits, statement);
    }
}

#[doc(hidden)]
pub trait ScratchArenaTakeFheUint<'a, T: UnsignedInteger, BE: Backend>
where
    Self: ScratchArenaTakeGLWE<'a, BE>,
{
    /// Carves a temporary [`FheUint`] from the scratch arena.
    ///
    /// Returns the temporary and the remaining scratch space.
    #[allow(dead_code)]
    fn take_fhe_uint_scratch<A>(self, infos: &A) -> (FheUint<BE::BufMut<'a>, T, BE::ZnxWord>, Self)
    where
        A: GLWEInfos,
    {
        let (glwe, scratch) = self.take_glwe_scratch(infos);
        (
            FheUint {
                bits: glwe.into_inner(),
                _phantom: PhantomData,
            },
            scratch,
        )
    }
}

impl<'a, T: UnsignedInteger, BE: Backend> ScratchArenaTakeFheUint<'a, T, BE> for ScratchArena<'a, BE> where
    Self: ScratchArenaTakeGLWE<'a, BE>
{
}

/// The `k` a switch reads: each switch takes its input at the precision its key decomposes exactly, the bits below being dropped by narrowing, not by the key.
fn max_input_k(key: &impl GGLWEInfos) -> TorusPrecision {
    key.gglwe_layout().max_input_k()
}

/// The precision `a` is narrowed to before [`FheUint::get_bit_lwe`] switches it, by the first key it meets.
fn extraction_input_k<K: GGLWEInfos>(a: &impl GLWEInfos, ks_glwe: Option<&K>, ks_lwe: &impl GGLWEInfos) -> TorusPrecision {
    a.k().min(ks_glwe.map_or(max_input_k(ks_lwe), max_input_k))
}

/// Scratch bytes of [`FheUint::get_bit_lwe`], whatever the integer type.
pub(crate) fn get_bit_lwe_tmp_bytes<R, A, K, L, M, BE>(
    module: &M,
    res_infos: &R,
    a_infos: &A,
    ks_glwe: Option<&K>,
    ks_lwe: &L,
) -> usize
where
    BE: Backend,
    R: LWEInfos,
    A: GLWEInfos,
    K: GGLWEInfos,
    L: GGLWEInfos,
    M: GLWEBytesOf<BE> + GLWEKeyswitch<BE> + LWEFromGLWE<BE>,
{
    let a = GLWENarrowedLayout::new(a_infos, extraction_input_k(a_infos, ks_glwe, ks_lwe));
    match ks_glwe {
        Some(ks_glwe) => {
            let switched = GLWELayout {
                n: a.n(),
                base2k: ks_glwe.base2k(),
                k: ks_glwe.k().min(max_input_k(ks_lwe)),
                rank: ks_glwe.rank_out(),
            };
            BE::scratch_aligned(module.glwe_bytes_of_from_infos(&switched))
                + module
                    .glwe_keyswitch_tmp_bytes(&switched, &a, ks_glwe)
                    .max(module.lwe_from_glwe_tmp_bytes(res_infos, &switched, ks_lwe))
        }
        None => module.lwe_from_glwe_tmp_bytes(res_infos, &a, ks_lwe),
    }
}

impl<D: Data, T: UnsignedInteger, W: ZnxWord> FheUint<D, T, W> {
    /// Scratch bytes of [`FheUint::get_bit_lwe`] from `a` into `res`: the key switch of the narrowed input to the layout of `ks_glwe`, when given, then the extraction at the precision of `ks_lwe`, one after the other.
    pub fn get_bit_lwe_tmp_bytes<R, A, K, L, M, BE>(
        module: &M,
        res_infos: &R,
        a_infos: &A,
        ks_glwe: Option<&K>,
        ks_lwe: &L,
    ) -> usize
    where
        BE: Backend,
        R: LWEInfos,
        A: GLWEInfos,
        K: GGLWEInfos,
        L: GGLWEInfos,
        M: GLWEBytesOf<BE> + GLWEKeyswitch<BE> + LWEFromGLWE<BE>,
    {
        get_bit_lwe_tmp_bytes(module, res_infos, a_infos, ks_glwe, ks_lwe)
    }

    pub fn get_bit_lwe<R, M, BE>(
        &self,
        module: &M,
        bit: usize,
        res: &mut R,
        ks_glwe: Option<&GGLWEPreparedBackendRef<'_, BE>>,
        ks_lwe: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        R: LWEToBackendMut<BE> + LWEInfos,
        Self: GLWEToBackendRef<BE>,
        M: GLWEBytesOf<BE>
            + ModuleLogN
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + LWEFromGLWE<BE>
            + GLWEKeyswitch<BE>,
    {
        assert!(
            scratch.available() >= Self::get_bit_lwe_tmp_bytes(module, res, self, ks_glwe, ks_lwe),
            "get_bit_lwe: insufficient scratch"
        );
        let idx = Self::bit_lwe_index(module, bit);
        self.with_extraction_input(module, ks_glwe, ks_lwe, scratch, |a, scratch| {
            module.lwe_from_glwe(res, &a, idx, ks_lwe, scratch)
        });
    }

    /// Validates a preparation range and the dimension extracted from each selected bit.
    pub fn prepare_bit_end(&self, start: usize, count: usize, n_lwe: Degree) -> usize {
        let end = start.checked_add(count).expect("FheUint bit range overflow");
        assert!(end <= T::BITS as usize);
        assert!(
            count == 0 || n_lwe <= self.n(),
            "fhe_uint_prepare: more LWE coefficients than the integer has"
        );
        end
    }

    /// The coefficient of the integer that [`FheUint::get_bit_lwe`] extracts for `bit`.
    pub fn bit_lwe_index<M: ModuleLogN>(module: &M, bit: usize) -> usize {
        T::bit_index(bit) << (module.log_n() - T::LOG_BITS as usize)
    }

    /// The integer under the key of the LWE ciphertexts of [`FheUint::get_bit_lwe`], into `res`, of rank 1 and of their
    /// radix and precision: the LWE ciphertext of a bit is the sample extract of `res` rotated by minus
    /// [`FheUint::bit_lwe_index`]. An override that extracts several bits switches once. Takes the scratch of
    /// [`FheUint::get_bit_lwe`].
    pub fn switch_to_lwe_key<R, M, BE>(
        &self,
        module: &M,
        res: &mut R,
        ks_glwe: Option<&GGLWEPreparedBackendRef<'_, BE>>,
        ks_lwe: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        R: GLWEToBackendMut<BE> + GLWEInfos,
        Self: GLWEToBackendRef<BE>,
        M: GLWEBytesOf<BE> + LWEFromGLWE<BE> + GLWEKeyswitch<BE>,
    {
        assert!(
            scratch.available() >= Self::get_bit_lwe_tmp_bytes(module, res, self, ks_glwe, ks_lwe),
            "switch_to_lwe_key: insufficient scratch"
        );
        self.with_extraction_input(module, ks_glwe, ks_lwe, scratch, |a, scratch| {
            module.glwe_keyswitch(res, &a, ks_lwe, scratch)
        });
    }

    /// Runs `switch`, the switch by `ks_lwe`, on its input: the narrowed integer, switched by `ks_glwe` when given.
    fn with_extraction_input<M, BE>(
        &self,
        module: &M,
        ks_glwe: Option<&GGLWEPreparedBackendRef<'_, BE>>,
        ks_lwe: &GGLWEPreparedBackendRef<'_, BE>,
        scratch: &mut ScratchArena<'_, BE>,
        switch: impl FnOnce(&GLWEBackendRef<'_, BE>, &mut ScratchArena<'_, BE>),
    ) where
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        Self: GLWEToBackendRef<BE>,
        M: GLWEBytesOf<BE> + GLWEKeyswitch<BE>,
    {
        let mut a = GLWEToBackendRef::<BE>::to_backend_ref(self);
        a.set_k(extraction_input_k(self, ks_glwe, ks_lwe));
        // The keyswitch reads a lazy sum as is, which its margin tolerates.
        a.set_canonical(true);
        if let Some(ks_glwe) = ks_glwe {
            let switched = GLWELayout {
                n: self.n(),
                base2k: ks_glwe.base2k(),
                k: ks_glwe.k().min(max_input_k(ks_lwe)),
                rank: ks_glwe.rank_out(),
            };
            let (mut res_tmp, mut scratch_1) = scratch.borrow().take_glwe_scratch(&switched);
            module.glwe_keyswitch(&mut res_tmp, &&a, ks_glwe, &mut scratch_1);
            switch(&GLWEToBackendRef::<BE>::to_backend_ref(&res_tmp), &mut scratch_1);
        } else {
            switch(&a, scratch);
        }
    }

    /// Scratch bytes of [`FheUint::get_bit_glwe`] into `res`: the trace of `res`.
    ///
    /// # Panics
    ///
    /// If `keys` lacks a key the trace reads.
    pub fn get_bit_glwe_tmp_bytes<R, M, H, BE>(module: &M, res_infos: &R, keys: &H) -> usize
    where
        BE: Backend,
        R: GLWEInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWETrace<BE>,
    {
        trace_assign_tmp_bytes(module, 0..res_infos.log_n(), res_infos, keys)
    }

    pub fn get_bit_glwe<R, M, H, BE>(&self, module: &M, bit: usize, res: &mut R, keys: &H, scratch: &mut ScratchArena<'_, BE>)
    where
        BE: Backend,
        R: GLWEToBackendMut<BE> + GLWEInfos,
        Self: GLWEToBackendRef<BE>,
        M: GLWEBytesOf<BE> + ModuleLogN + GLWERotate<BE> + GLWETrace<BE>,
        H: GetAutomorphismKey<BE>,
    {
        assert!(
            scratch.available() >= Self::get_bit_glwe_tmp_bytes(module, res, keys),
            "get_bit_glwe: insufficient scratch"
        );
        let log_gap: usize = module.log_n() - T::LOG_BITS as usize;
        let rot = (T::bit_index(bit) << log_gap) as i64;
        module.glwe_rotate(-rot, res, self);
        let log_n = res.log_n();
        module.glwe_trace_assign(res, 0..log_n, false, true, keys, scratch);
    }

    /// Scratch bytes of [`FheUint::get_byte`] into `res`: the trace of `res` over the byte levels.
    ///
    /// # Panics
    ///
    /// If `keys` lacks a key the trace reads.
    pub fn get_byte_tmp_bytes<R, M, H, BE>(module: &M, res_infos: &R, keys: &H) -> usize
    where
        BE: Backend,
        R: GLWEInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWETrace<BE>,
    {
        trace_assign_tmp_bytes(module, byte_levels::<T>(res_infos), res_infos, keys)
    }

    pub fn get_byte<R, M, H, BE>(&self, module: &M, byte: usize, res: &mut R, keys: &H, scratch: &mut ScratchArena<'_, BE>)
    where
        BE: Backend,
        R: GLWEToBackendMut<BE> + GLWEInfos,
        Self: GLWEToBackendRef<BE>,
        M: GLWEBytesOf<BE> + ModuleLogN + GLWERotate<BE> + GLWETrace<BE>,
        H: GetAutomorphismKey<BE>,
    {
        assert!(
            scratch.available() >= Self::get_byte_tmp_bytes(module, res, keys),
            "get_byte: insufficient scratch"
        );
        let log_gap: usize = module.log_n() - T::LOG_BITS as usize;
        let trace_start = (T::LOG_BITS - T::LOG_BYTES) as usize;
        let rot = (T::bit_index(byte << 3) << log_gap) as i64;
        module.glwe_rotate(-rot, res, self);
        let log_n = res.log_n();
        module.glwe_trace_assign(res, trace_start..log_n, false, true, keys, scratch);
    }
}

impl<D: Data + Sync, T: UnsignedInteger> FheUint<D, T, i64> {
    /// Scratch bytes of [`FheUint::from_fhe_uint_prepared`] into `res` from bits laid out as `bit_infos`: the bit selections, then the packing, one after the other.
    ///
    /// # Panics
    ///
    /// If the selector layout differs in degree, rank or radix, or a packing key is missing or incompatible.
    pub fn from_fhe_uint_prepared_tmp_bytes<R, A, H, M, BE>(module: &M, res_infos: &R, bit_infos: &A, keys: &H) -> usize
    where
        BE: Backend,
        R: GLWEInfos,
        A: GGSWInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWEBytesOf<BE> + GLWECmux<BE> + GLWEPack<BE>,
    {
        // CMux reads the selected constant's limbs at the prepared bits' radix.
        assert!(
            res_infos.n() == bit_infos.n(),
            "prepared bit degree differs from the output degree"
        );
        assert!(
            res_infos.rank() == bit_infos.rank(),
            "prepared bit rank differs from the output rank"
        );
        assert!(
            res_infos.base2k() == bit_infos.base2k(),
            "prepared bit radix differs from the output radix"
        );
        let mut bytes = module.glwe_cmux_tmp_bytes(res_infos, res_infos, bit_infos);
        for p in module.glwe_pack_galois_elements(res_infos.n()) {
            let atk = keys
                .get_automorphism_key(p, res_infos.k())
                .unwrap_or_else(|e| panic!("packing rotation {p}: {e}"));
            assert!(
                atk.rank_in() == res_infos.rank() && atk.rank_out() == res_infos.rank(),
                "packing key rank differs from the output rank"
            );
            bytes = bytes.max(module.glwe_pack_tmp_bytes(res_infos, res_infos, &atk));
        }
        BE::scratch_aligned(module.glwe_bytes_of_from_infos(res_infos))
            .checked_mul(T::BITS as usize + 2)
            .and_then(|temps| temps.checked_add(bytes))
            .expect("packing scratch size overflow")
    }

    /// Converts the prepared bits into one packed word. With `capture`, declares the public constant one.
    ///
    /// # Panics
    ///
    /// Rejects incompatible degrees, ranks or radices, missing packing keys and short scratch
    /// before declaring the constant or writing the output.
    pub fn from_fhe_uint_prepared<M, H, BE>(
        &mut self,
        module: &M,
        other: &FheUintPrepared<BE::OwnedBuf, T, BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        M: Borrow<Module<BE>> + ModuleLogN + GLWEBytesOf<BE> + GLWECmux<BE> + GLWEPack<BE>,
        Module<BE>: VecZnxAddAssign<BE>,
        GLWE<D, BE::ZnxWord>: GLWEToBackendMut<BE>,
        H: GetAutomorphismKey<BE>,
    {
        Self::pack_prepared_into(module, &mut self.bits, other, keys, scratch)
    }

    pub(super) fn pack_prepared_into<M, H, BE, R>(
        module: &M,
        res: &mut R,
        other: &FheUintPrepared<BE::OwnedBuf, T, BE>,
        keys: &H,
        scratch: &mut ScratchArena<'_, BE>,
    ) where
        BE: Backend<ZnxWord = i64>,
        M: Borrow<Module<BE>> + ModuleLogN + GLWEBytesOf<BE> + GLWECmux<BE> + GLWEPack<BE>,
        Module<BE>: VecZnxAddAssign<BE>,
        R: GLWEInfos + GLWEToBackendMut<BE>,
        H: GetAutomorphismKey<BE>,
    {
        assert!(
            res.n().as_usize() == module.n() && module.n().is_multiple_of(T::BITS as usize),
            "invalid packed word degree"
        );
        assert!(
            scratch.available() >= Self::from_fhe_uint_prepared_tmp_bytes(module, res, other, keys),
            "from_fhe_uint_prepared: insufficient scratch"
        );
        let (mut zero, rest) = scratch.borrow().take_glwe_scratch::<_, Standard>(res);
        let (mut one, rest) = rest.take_glwe_scratch::<_, Standard>(res);
        BE::wipe_view(zero.to_backend_mut().data_mut().data_mut());
        BE::wipe_view(one.to_backend_mut().data_mut().data_mut());
        module.borrow().vec_znx_add_assign(
            1,
            one.to_backend_mut().data_mut(),
            0,
            &vec_znx_backend_ref::<BE, Standard>(&other.packing_unit),
            0,
        );
        zero.set_canonical(true);
        one.set_canonical(true);

        #[cfg(feature = "capture")]
        BE::declare_encoded(
            module.borrow(),
            EncodedRole::Constant,
            res.base2k().as_usize(),
            one.to_backend_mut().data_mut(),
            0,
        );

        let (mut out_bits, mut work) = rest.take_glwe_slice_scratch::<_, Standard>(T::BITS as usize, res);
        for (i, bit) in out_bits.iter_mut().enumerate() {
            module.glwe_cmux(bit, &one, &zero, &other.get_bit(i).to_backend_ref(), &mut work);
        }
        Self::pack_bits(module, res, &mut out_bits, keys, &mut work);
    }
}

impl<D: Data, T: UnsignedInteger> FheUint<D, T, i64> {
    /// Scratch bytes of [`FheUint::zero_byte`] on `res`: the rotations and the trace of `res`.
    ///
    /// # Panics
    ///
    /// If `keys` lacks a key the trace reads.
    pub fn zero_byte_tmp_bytes<R, M, H, BE>(module: &M, res_infos: &R, keys: &H) -> usize
    where
        BE: Backend,
        R: GLWEInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWEBytesOf<BE> + GLWECopy<BE> + GLWERotate<BE> + GLWETrace<BE>,
    {
        module.glwe_rotate_tmp_bytes().max(
            BE::scratch_aligned(module.glwe_bytes_of_from_infos(res_infos))
                + trace_tmp_bytes(module, byte_levels::<T>(res_infos), res_infos, res_infos, keys),
        )
    }

    pub fn zero_byte<M, H, BE>(&mut self, module: &M, byte: usize, keys: &H, scratch: &mut ScratchArena<'_, BE>)
    where
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        Self: GLWEToBackendMut<BE>,
        H: GetAutomorphismKey<BE>,
        M: GLWEBytesOf<BE>
            + ModuleLogN
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWERotate<BE>
            + GLWETrace<BE>
            + GLWESub<BE>
            + GLWEAdd<BE>
            + GLWECopy<BE>,
        for<'a> ScratchArena<'a, BE>: ScratchArenaTakeFheUint<'a, T, BE>,
    {
        assert!(
            scratch.available() >= Self::zero_byte_tmp_bytes(module, self, keys),
            "zero_byte: insufficient scratch"
        );
        zero_byte_into::<T, _, _, _, _>(self, module, byte, keys, scratch);
    }

    /// Scratch bytes of [`FheUint::sext`] on `res`: the trace of the sign bit, then the byte splices and the copies, one after the other.
    ///
    /// # Panics
    ///
    /// If `keys` lacks a key the trace reads.
    pub fn sext_tmp_bytes<R, H, M, BE>(module: &M, res_infos: &R, keys: &H) -> usize
    where
        BE: Backend,
        R: GLWEInfos,
        H: GetAutomorphismKey<BE>,
        M: GLWEBytesOf<BE> + GLWECopy<BE> + GLWERotate<BE> + GLWETrace<BE>,
    {
        // The sign run is held throughout, a rotation beside it while it spreads, then the splice and the copy.
        let glwe = BE::scratch_aligned(module.glwe_bytes_of_from_infos(res_infos));
        glwe + trace_assign_tmp_bytes(module, 0..res_infos.log_n(), res_infos, keys)
            .max(glwe)
            .max(
                2 * glwe
                    + module
                        .glwe_copy_tmp_bytes(res_infos, res_infos)
                        .max(Self::splice_u8_tmp_bytes(module, res_infos, res_infos, res_infos, keys)),
            )
    }

    pub fn sext<M, H, BE>(&mut self, module: &M, byte: usize, keys: &H, scratch: &mut ScratchArena<'_, BE>)
    where
        Self: GLWEToBackendRef<BE>,
        Self: GLWEToBackendMut<BE>,
        H: GetAutomorphismKey<BE>,
        BE: Backend<OwnedBuf = D, ZnxWord = i64>,
        M: GLWEBytesOf<BE>
            + ModuleLogN
            + ModuleCoreAlloc<OwnedBuf = BE::OwnedBuf, ZnxWord = BE::ZnxWord>
            + GLWERotate<BE>
            + GLWETrace<BE>
            + GLWEAdd<BE>
            + GLWESub<BE>
            + GLWECopy<BE>,
        for<'a> ScratchArena<'a, BE>: ScratchArenaTakeFheUint<'a, T, BE>,
    {
        assert!(byte < (1 << T::LOG_BYTES));
        assert!(
            scratch.available() >= Self::sext_tmp_bytes(module, self, keys),
            "sext: insufficient scratch"
        );

        let log_gap: usize = module.log_n() - T::LOG_BITS as usize;
        let rot: i64 = (T::bit_index((byte << 3) + 7) << log_gap) as i64;

        let (mut sext, mut scratch_1) = scratch.borrow().take_glwe_scratch(self);

        // Extract MSB
        module.glwe_rotate(-rot, &mut sext, self);
        let log_n = sext.log_n();
        module.glwe_trace_assign(&mut sext, 0..log_n, false, true, keys, &mut scratch_1);

        // Replicates MSB in byte
        let (mut tmp, scratch_2) = scratch_1.take_glwe_scratch(self);
        for i in 0..3 {
            module.glwe_rotate(((1 << T::LOG_BYTES) << log_gap) << i, &mut tmp, &sext);
            module.glwe_add_assign(&mut sext, &tmp);
        }

        // Splice sext
        let (mut current, mut scratch_2) = scratch_2.take_glwe_scratch(self);
        module.glwe_copy(&mut current, self, &mut scratch_2);
        for i in (byte + 1)..(1 << T::LOG_BYTES) as usize {
            splice_u8_into::<T, _, _, _, _, _, _>(&mut tmp, module, i, 0, &current, &sext, keys, &mut scratch_2);
            module.glwe_copy(&mut current, &tmp, &mut scratch_2);
        }
        module.glwe_copy(self, &current, &mut scratch_2);
        self.set_noise(None);
    }
}
