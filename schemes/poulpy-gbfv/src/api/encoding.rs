//! Public GBFV encoding operations.
//!
//! The two primitive operations take backend operands. Host values are convenience
//! ingress and egress only, staged through the caller's backend arena, so a device backend
//! can run the transforms without a host round trip.

use anyhow::Result;
use dashu_int::{IBig, UBig};
use poulpy_hal::layouts::ScratchArena;

use crate::{
    layouts::{
        GBFVBatchEncoder, GBFVPlaintextToBackendMut, GBFVPlaintextToBackendRef, GBFVResidues, GBFVResiduesToBackendMut,
        GBFVResiduesToBackendRef, ScratchArenaTakeGBFVResidues,
        validation::{check_encoder_degree, check_scratch, check_slot_count, check_sparsity_divides, embedded_degree},
    },
    numerics::reduce,
    oep::GBFVEncodingImpl,
};

/// Backend-resident GBFV encoding operations.
///
/// Every operand is a backend layout, so device code can use this trait without exposing
/// host slices or introducing an implicit transfer. Host ingress and egress live in
/// [`GBFVEncodingHostOps`].
pub trait GBFVEncodingOps<BE: GBFVEncodingImpl> {
    /// Standard-arena bytes of [`Self::gbfv_encode_slots`] and
    /// [`Self::gbfv_decode_slots`] at degree `n`.
    fn gbfv_encoding_tmp_bytes(&self, n: usize, encoder: &GBFVBatchEncoder<BE>) -> usize;

    /// Encodes the slot values `a`, each in `[0, q)`, into the polynomial `res` that takes
    /// them at the roots of `X^n + 1`, in the slot order documented on
    /// [`GBFVBatchEncoder`]. The result is not reduced modulo the plaintext modulus.
    ///
    /// `a` lying in `[0, q)` is a precondition: generic code cannot read device bytes.
    ///
    /// # Errors
    ///
    /// Before writing, so that `res` is left untouched, when the degree of `a` is not a power of
    /// two at most the encoder's degree or exceeds the module degree, `res` has another degree
    /// than `a` or is narrower than [`GBFVBatchEncoder::plaintext_min_k`], `a` has another width
    /// than the encoder's residues, or `scratch` is below [`Self::gbfv_encoding_tmp_bytes`].
    fn gbfv_encode_slots<R, A>(
        &self,
        res: &mut R,
        a: &A,
        encoder: &GBFVBatchEncoder<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVPlaintextToBackendMut<BE>,
        A: GBFVResiduesToBackendRef<BE>;

    /// Decodes the plaintext `a`, its coefficients read as signed integers and reduced
    /// modulo `q`, into its slot values `res`.
    ///
    /// # Errors
    ///
    /// Before writing, so that `res` is left untouched, when the degree of `res` is not a power
    /// of two at most the encoder's degree or exceeds the module degree, `a` has another degree
    /// than `res`, `res` has another width than the encoder's residues, or `scratch` is below
    /// [`Self::gbfv_encoding_tmp_bytes`].
    fn gbfv_decode_slots<R, A>(
        &self,
        res: &mut R,
        a: &A,
        encoder: &GBFVBatchEncoder<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVResiduesToBackendMut<BE>,
        A: GBFVPlaintextToBackendRef<BE>;
}

/// Host-value adapters over [`GBFVEncodingOps`].
///
/// These make the host and backend transfer boundary explicit: embedding uploads the
/// slots once, and retrieving downloads them once.
pub trait GBFVEncodingHostOps<BE: GBFVEncodingImpl>: GBFVEncodingOps<BE> {
    /// Standard-arena bytes of [`Self::gbfv_encode_slots_host`] and
    /// [`Self::gbfv_decode_slots_host`] at degree `n`.
    fn gbfv_encoding_host_tmp_bytes(&self, n: usize, encoder: &GBFVBatchEncoder<BE>) -> usize {
        BE::scratch_aligned(GBFVResidues::<BE::OwnedBuf>::bytes_of(n, encoder.limbs()))
            .checked_add(self.gbfv_encoding_tmp_bytes(n, encoder))
            .expect("batch encoder: scratch size overflows usize")
    }

    /// Encodes `slots` modulo `p^e` into `res`, of degree `n' = slots.len() * sparsity`.
    ///
    /// Value `k` of `slots` goes to slot position `k * sparsity` and the other positions
    /// are zero. The plaintext modulus plays no part: the result is not reduced modulo
    /// `t`. Its coefficients lie in `[0, p^e)`.
    ///
    /// # Errors
    ///
    /// Before writing, so that `res` is left untouched, when `sparsity` is zero, `n'` is not a
    /// power of two at most `n`, exceeds the module degree or does not equal the degree of
    /// `res`, `res` is narrower than [`GBFVBatchEncoder::plaintext_min_k`], or `scratch` is below
    /// [`Self::gbfv_encoding_host_tmp_bytes`].
    fn gbfv_encode_slots_host<R>(
        &self,
        res: &mut R,
        slots: &[IBig],
        sparsity: usize,
        encoder: &GBFVBatchEncoder<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        R: GBFVPlaintextToBackendMut<BE>,
    {
        let n: usize = embedded_degree(slots.len(), sparsity)?;
        // The query below is only defined on a degree the encoder serves. `res` is
        // checked by `gbfv_encode_slots`, before it writes anything.
        check_encoder_degree(encoder, n)?;
        check_scratch(
            "batch encoder",
            self.gbfv_encoding_host_tmp_bytes(n, encoder),
            scratch.available(),
        )?;
        let limbs: usize = encoder.limbs();
        let mut stage: Vec<u8> = vec![0; GBFVResidues::<BE::OwnedBuf>::bytes_of(n, limbs)];
        for (k, slot) in slots.iter().enumerate() {
            GBFVResidues::<BE::OwnedBuf>::write_residue(&mut stage, k * sparsity, limbs, &reduce(slot, encoder.modulus()));
        }
        scratch.scope(|arena| {
            let (mut a, mut rest) = arena.take_gbfv_residues_scratch(n, limbs);
            BE::copy_host_to_view(GBFVResiduesToBackendMut::<BE>::to_backend_mut(&mut a).data_mut(), &stage);
            self.gbfv_encode_slots(res, &a, encoder, &mut rest)
        })
    }

    /// Retrieves into `res` the slots modulo `p^e` of `a`, of degree `n'`: the values at
    /// positions `0, sparsity, 2 sparsity, ...` in the order of
    /// [`Self::gbfv_encode_slots_host`], in `[0, p^e)`. The plaintext modulus plays no
    /// part, and the coefficients of `a` may be signed and unreduced.
    ///
    /// # Errors
    ///
    /// Before writing, so that `res` is left untouched, when `n'` is not a power of two at most
    /// `n` or exceeds the module degree, `sparsity` is zero or does not divide `n'`, `res` does
    /// not hold `n' / sparsity` values, or `scratch` is below
    /// [`Self::gbfv_encoding_host_tmp_bytes`].
    fn gbfv_decode_slots_host<A>(
        &self,
        res: &mut [UBig],
        a: &A,
        sparsity: usize,
        encoder: &GBFVBatchEncoder<BE>,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        A: GBFVPlaintextToBackendRef<BE>,
    {
        let n: usize = a.n().as_usize();
        // As in embedding, the query below is only defined on a degree the encoder serves.
        check_encoder_degree(encoder, n)?;
        check_sparsity_divides(n, sparsity)?;
        check_slot_count(res.len(), n, sparsity)?;
        check_scratch(
            "batch encoder",
            self.gbfv_encoding_host_tmp_bytes(n, encoder),
            scratch.available(),
        )?;
        let limbs: usize = encoder.limbs();
        let mut stage: Vec<u8> = vec![0; GBFVResidues::<BE::OwnedBuf>::bytes_of(n, limbs)];
        scratch.scope(|arena| -> Result<()> {
            let (mut slots, mut rest) = arena.take_gbfv_residues_scratch(n, limbs);
            self.gbfv_decode_slots(&mut slots, a, encoder, &mut rest)?;
            BE::copy_view_to_host(GBFVResiduesToBackendRef::<BE>::to_backend_ref(&slots).data(), &mut stage);
            Ok(())
        })?;
        for (k, value) in res.iter_mut().enumerate() {
            *value = GBFVResidues::<BE::OwnedBuf>::read_residue(&stage, k * sparsity, limbs);
        }
        Ok(())
    }
}
