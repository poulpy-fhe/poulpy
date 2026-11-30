//! Encoding fixtures: the test encoders and the Magma modulus, host plaintexts and residues, and slot embedding and
//! retrieval on exactly their query.

use anyhow::Result;
use dashu_int::{
    IBig, UBig,
    fast_div::ConstDivisor,
    ops::{BitTest, UnsignedAbs},
};
use poulpy_core::{
    layouts::{Base2K, Degree, GLWEToBackendMut, GLWEToBackendRef, LWEInfos, TorusPrecision},
    test_suite::with_scratch,
};
use poulpy_hal::layouts::{Backend, Module, ScratchArena, ZnxView};

use crate::{
    api::GBFVEncodingHostOps,
    layouts::{
        GBFVBatchEncoder, GBFVPlaintextAlloc, GBFVPlaintextModulus, GBFVPlaintextOwned, GBFVResidues, GBFVResiduesInfos,
        GBFVResiduesToBackendMut, GBFVResiduesToBackendRef, GBFVResiduesViewMut, ScratchArenaTakeGBFVResidues,
        coeffs::{download_coeffs, upload_coeffs},
    },
    numerics::reduce,
    oep::GBFVEncodingImpl,
    test_suite::helpers::BASE2K,
};

/// `X^32 - 2` at degree 512, as in the Magma reference parameters, of characteristic `2^16 + 1`.
pub(crate) fn magma_modulus() -> GBFVPlaintextModulus {
    let mut coeffs: Vec<i64> = vec![0; 512];
    coeffs[0] = -2;
    coeffs[32] = 1;
    GBFVPlaintextModulus::new(&coeffs).expect("valid plaintext modulus")
}

/// `w^k mod m`.
pub(crate) fn pow_mod(w: &UBig, k: &UBig, m: &UBig) -> UBig {
    ConstDivisor::new(m.clone()).reduce(w.clone()).pow(k).residue()
}

/// The encoder of the Magma modulus with `e = 3` and `n = 512`.
pub(crate) fn magma_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    GBFVBatchEncoder::new(module, &magma_modulus(), 3, 9).expect("valid encoder parameters")
}

/// The encoder of `t = 29 * 2^57 + 1` with `e = 3` and `n = 64`: `p^e` has 186 bits.
pub(crate) fn wide_encoder<BE: GBFVEncodingImpl>(module: &Module<BE>) -> GBFVBatchEncoder<BE> {
    let t: GBFVPlaintextModulus = GBFVPlaintextModulus::new(&[4_179_340_454_199_820_289]).expect("valid plaintext modulus");
    GBFVBatchEncoder::new(module, &t, 3, 6).expect("valid encoder parameters")
}

/// Deterministic signed values of at least `bits + 8` bits, in whole 32-bit words above
/// that.
pub(crate) fn pseudo_random(len: usize, seed: u64, bits: usize) -> Vec<IBig> {
    let mut state: u64 = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 32
    };
    (0..len)
        .map(|_| {
            let magnitude: UBig = (0..bits.div_ceil(32) + 1).fold(UBig::ZERO, |acc, _| (acc << 32) + UBig::from(next()));
            let value: IBig = IBig::from(magnitude >> (32 - 8));
            if next() % 2 == 0 { value } else { -value }
        })
        .collect()
}

pub(crate) fn reduced(values: &[IBig], q: &UBig) -> Vec<UBig> {
    values.iter().map(|v| reduce(v, q)).collect()
}

/// The value of `poly`, of degree `n`, at the root of slot exponent `e`.
pub(crate) fn evaluate<BE: GBFVEncodingImpl>(encoder: &GBFVBatchEncoder<BE>, poly: &[UBig], e: usize) -> UBig {
    let q: &UBig = encoder.modulus();
    let root: UBig = pow_mod(encoder.root_of_unity(), &UBig::from(encoder.n() / poly.len()), q);
    let x: UBig = pow_mod(&root, &UBig::from(e), q);
    poly.iter().rev().fold(UBig::ZERO, |acc, c| (acc * &x + c) % q)
}

/// A plaintext of degree `n` at the width of `encoder`.
pub(crate) fn plaintext<BE: GBFVEncodingImpl>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    n: usize,
    base2k: usize,
) -> GBFVPlaintextOwned<BE> {
    module.gbfv_plaintext_alloc(Degree(n as u32), Base2K(base2k as u32), encoder.plaintext_min_k())
}

/// The digits of `pt`, limb by limb.
pub(crate) fn digits<BE: Backend<ZnxWord = i64>>(pt: &GBFVPlaintextOwned<BE>) -> Vec<Vec<i64>> {
    let host = pt.to_host_owned::<BE>();
    (0..pt.max_size()).map(|limb| host.data().at(0, limb).to_vec()).collect()
}

/// The coefficients of `pt`, as signed integers.
pub(crate) fn download_host_plaintext<BE: Backend<ZnxWord = i64>>(pt: &GBFVPlaintextOwned<BE>) -> Vec<IBig> {
    download_coeffs::<BE>(&GLWEToBackendRef::<BE>::to_backend_ref(pt)).0
}

/// Overwrites the coefficients of `pt`.
pub(crate) fn upload_host_plaintext<BE: Backend<ZnxWord = i64>>(pt: &mut GBFVPlaintextOwned<BE>, values: &[IBig]) {
    upload_coeffs::<BE>(&mut GLWEToBackendMut::<BE>::to_backend_mut(pt), values);
}

/// A plaintext at `base2k` holding `values` exactly.
pub(crate) fn plaintext_holding<BE: Backend<ZnxWord = i64>>(
    module: &Module<BE>,
    values: &[IBig],
    base2k: usize,
) -> GBFVPlaintextOwned<BE> {
    let bits: usize = values.iter().map(|c| c.clone().unsigned_abs().bit_len()).max().unwrap_or(0);
    let mut pt: GBFVPlaintextOwned<BE> = module.gbfv_plaintext_alloc(
        Degree(values.len() as u32),
        Base2K(base2k as u32),
        TorusPrecision(bits as u32 + 2),
    );
    upload_host_plaintext::<BE>(&mut pt, values);
    pt
}

/// Embeds `slots` into a fresh plaintext at `base2k` and returns its coefficients.
pub(crate) fn embed<BE>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    slots: &[IBig],
    sparsity: usize,
    base2k: usize,
) -> Result<Vec<UBig>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
{
    let n: usize = slots.len() * sparsity;
    let mut res: GBFVPlaintextOwned<BE> = plaintext(module, encoder, n.max(1), base2k);
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(n.max(1), encoder), |scratch| {
        module.gbfv_encode_slots_host(&mut res, slots, sparsity, encoder, scratch)
    })?;
    Ok(download_host_plaintext::<BE>(&res)
        .into_iter()
        .map(|c| UBig::try_from(c).expect("an embedded coefficient is non-negative"))
        .collect())
}

/// Retrieves the slots of `poly`, through a plaintext wide enough to hold it exactly.
pub(crate) fn retrieve<BE>(
    module: &Module<BE>,
    encoder: &GBFVBatchEncoder<BE>,
    poly: &[IBig],
    sparsity: usize,
) -> Result<Vec<UBig>>
where
    BE: GBFVEncodingImpl<ZnxWord = i64>,
{
    let a: GBFVPlaintextOwned<BE> = plaintext_holding(module, poly, BASE2K[0]);
    let mut res: Vec<UBig> = vec![UBig::ZERO; poly.len().checked_div(sparsity).unwrap_or(0)];
    with_scratch::<BE, _>(module.gbfv_encoding_host_tmp_bytes(poly.len(), encoder), |scratch| {
        module.gbfv_decode_slots_host(&mut res, &a, sparsity, encoder, scratch)
    })?;
    Ok(res)
}

/// Runs `run` on residues holding `values`, carved from an arena that leaves exactly
/// `extra` bytes.
pub(crate) fn with_residues<BE, T>(
    limbs: usize,
    values: &[UBig],
    extra: usize,
    run: impl FnOnce(&mut GBFVResiduesViewMut<'_, BE>, &mut ScratchArena<'_, BE>) -> T,
) -> T
where
    BE: Backend,
{
    let n: usize = values.len();
    let bytes: usize = GBFVResidues::<BE::OwnedBuf>::bytes_of(n, limbs);
    let mut stage: Vec<u8> = vec![0; bytes];
    for (index, value) in values.iter().enumerate() {
        GBFVResidues::<BE::OwnedBuf>::write_residue(&mut stage, index, limbs, value);
    }
    with_scratch::<BE, _>(BE::scratch_aligned(bytes) + extra, |arena| {
        let (mut a, mut rest) = arena.borrow().take_gbfv_residues_scratch(n, limbs);
        BE::copy_host_to_view(GBFVResiduesToBackendMut::<BE>::to_backend_mut(&mut a).data_mut(), &stage);
        run(&mut a, &mut rest)
    })
}

/// The values of `a`.
pub(crate) fn download_host_residues<BE: Backend>(a: &GBFVResiduesViewMut<'_, BE>) -> Vec<UBig> {
    let mut stage: Vec<u8> = vec![0; GBFVResidues::<BE::OwnedBuf>::bytes_of(a.n(), a.limbs())];
    BE::copy_view_to_host(GBFVResiduesToBackendRef::<BE>::to_backend_ref(a).data(), &mut stage);
    (0..a.n())
        .map(|index| GBFVResidues::<BE::OwnedBuf>::read_residue(&stage, index, a.limbs()))
        .collect()
}
