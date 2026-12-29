//! Public CKKS encoding operations.
//!
//! The four primitive operations use a backend-resident scalar buffer. Host
//! slices are convenience ingress/egress only and are staged through the
//! caller's backend arena. This lets a device backend compose its
//! native FFT and plaintext codec without a device-to-host round-trip.

use crate::oep::validate_coefficients;
use crate::{CKKSResult as Result, ckks_ensure, ckks_ensure_operand};
use bytemuck::Pod;
use num_traits::FloatConst;
use poulpy_core::layouts::{IntPolyInfos, SlotsKind};
#[cfg(feature = "capture")]
use poulpy_hal::layouts::EncodedRole;
use poulpy_hal::{
    api::{ModuleN, ModuleSource},
    layouts::{Backend, Ring, ScratchArena, Standard},
};

use crate::{
    CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, GLWEPlaintextInfos, SetCKKSInfos, SlotLayout,
    encoding::checked::{ckks_encode_slots_checked_host_into, ckks_encode_slots_checked_host_tmp_bytes},
    layouts::{
        CKKSEncodingBufferToBackendMut, CKKSEncodingBufferToBackendRef, CKKSScalar, ScratchArenaTakeCKKSEncodingBuffer,
        copy_encoding_buffer_into_host, copy_encoding_buffer_into_reim_host, copy_host_into_encoding_buffer,
        copy_reim_host_into_encoding_buffer, download_from_encoding_buffer, slot_coeff_count, upload_into_encoding_buffer,
    },
    shaping::{conjugate_invariant, masked_constant},
};

/// Scalar types accepted by CKKS encoding operations.
///
/// `Pod` is required because host/device transfers preserve the scalar's byte
/// representation. Backends still opt into each precision independently by
/// implementing [`CKKSEncodingImpl`](crate::oep::CKKSEncodingImpl).
pub trait CKKSEncodingScalar: CKKSScalar + FloatConst + Pod + Send + Sync + 'static {}

impl<T> CKKSEncodingScalar for T where T: CKKSScalar + FloatConst + Pod + Send + Sync + 'static {}

/// Backend-resident CKKS encoding operations at scalar precision `F`, on ring `Rg`.
///
/// On the conjugate-invariant ring, a plaintext of degree `N` packs up to `N` real slots. Encoding discards
/// imaginary inputs; decoding returns zero imaginary parts. Slot transforms
/// use `2m` scalars for `m` slots, with the independent invariant coefficients
/// in the first `m` entries. Every encoding fills its plaintext: `n`
/// coefficients for a plaintext of degree `n`, or all its
/// [`ckks_slots_of_degree`](crate::CKKSModuleInfos::ckks_slots_of_degree) slots.
///
/// Every scalar operand is a backend buffer. Host ingress and egress live in
/// [`CKKSEncodingHostOps`], so device code can use this trait without exposing
/// Rust slices or introducing an implicit transfer.
///
/// The scalar is a trait parameter so the methods stay free of backend bounds:
/// the delegating impl on `Module<BE>` requires the
/// [`CKKSEncodingImpl<F, Rg>`](crate::oep::CKKSEncodingImpl) seam at the impl
/// level, and a backend overrides that seam independently of any bounds the
/// reference implementation carries.
pub trait CKKSEncodingOps<BE: Backend, F: CKKSEncodingScalar, Rg: Ring = Standard> {
    /// Bytes for `len` encoding scalars and the workspace used by this backend.
    fn ckks_encoding_buffer_tmp_bytes(&self, len: usize) -> usize {
        crate::layouts::CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len)
    }

    /// Degree limit for preflighting host staging. A forwarding wrapper
    /// should return its module's limit. The default checks the shape here
    /// and leaves the capacity check to the wrapped backend.
    fn ckks_encoding_max_degree(&self) -> usize {
        usize::MAX
    }

    /// Destructively encodes a planar backend slot buffer `[re | im]` into a
    /// plaintext by composing the slot→coefficient transform and coefficient
    /// mapping. On success `slots` holds the transformed buffer. A refusal
    /// leaves both operands unchanged. Direct encodes may retain one buffer
    /// of the same size for reuse. Host adapters use their staging arena.
    fn ckks_encode_slots_into<P, C>(&self, pt: &mut P, slots: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>;

    #[cfg(feature = "capture")]
    /// Encodes and declares the column exactly once on success. A wrapper
    /// that only forwards ordinary encodes supports `Plaintext`. Override
    /// this method to forward `Constant` without mislabeling the column.
    /// A wrapper without that support rejects `Constant` before any write.
    fn ckks_encode_slots_with_role<P, C>(&self, pt: &mut P, slots: &mut C, role: EncodedRole) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>,
    {
        ckks_ensure_operand!(
            "ckks_encode_slots_with_role",
            role == EncodedRole::Plaintext,
            "this encoder does not support constant declarations"
        );
        self.ckks_encode_slots_into(pt, slots)
            .map_err(|e| e.at_operand_call("ckks_encode_slots_into", "ckks_encode_slots_with_role"))
    }

    /// Decodes a plaintext into a planar backend slot buffer `[re | im]` by
    /// composing coefficient mapping and the coefficient→slot transform.
    fn ckks_decode_slots_into<P, C>(&self, pt: &P, slots: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>;

    /// Quantizes backend-resident polynomial coefficients without an IFFT.
    fn ckks_encode_coeffs_into<P, C>(&self, pt: &mut P, coeffs: &C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendRef<BE, F>;

    #[cfg(feature = "capture")]
    /// Encodes and declares the column exactly once on success. A wrapper
    /// that only forwards ordinary encodes supports `Plaintext`. Override
    /// this method to forward `Constant` without mislabeling the column.
    /// A wrapper without that support rejects `Constant` before any write.
    fn ckks_encode_coeffs_with_role<P, C>(&self, pt: &mut P, coeffs: &C, role: EncodedRole) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendRef<BE, F>,
    {
        ckks_ensure_operand!(
            "ckks_encode_coeffs_with_role",
            role == EncodedRole::Plaintext,
            "this encoder does not support constant declarations"
        );
        self.ckks_encode_coeffs_into(pt, coeffs)
            .map_err(|e| e.at_operand_call("ckks_encode_coeffs_into", "ckks_encode_coeffs_with_role"))
    }

    /// Dequantizes a plaintext into backend-resident polynomial coefficients.
    fn ckks_decode_coeffs_into<P, C>(&self, pt: &P, coeffs: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>;

    /// In-place planar slots → polynomial coefficients.
    fn ckks_encoding_buffer_slots_to_coeffs_assign<C>(&self, values: &mut C) -> Result<()>
    where
        C: CKKSEncodingBufferToBackendMut<BE, F>;

    /// In-place polynomial coefficients → planar slots.
    fn ckks_encoding_buffer_coeffs_to_slots_assign<C>(&self, values: &mut C) -> Result<()>
    where
        C: CKKSEncodingBufferToBackendMut<BE, F>;
}

/// Host-slice adapters over [`CKKSEncodingOps`].
///
/// These methods make the host/backend transfer boundary explicit. They stage
/// through the caller's backend arena and delegate all transforms and
/// plaintext mapping to the backend-resident operations above.
pub trait CKKSEncodingHostOps<BE: Backend, F: CKKSEncodingScalar, Rg: Ring = Standard>: CKKSEncodingOps<BE, F, Rg> {
    /// Standard-arena bytes required by a host-slice encode/decode adapter.
    fn ckks_encoding_host_tmp_bytes(&self, slots: usize) -> usize {
        let len = slots.checked_mul(2).expect("CKKS slot count overflow");
        self.ckks_encoding_buffer_tmp_bytes(len)
    }

    /// Encodes host complex slots through one backend-native arena buffer.
    ///
    /// For a [`SlotLayout::Replicated`] plaintext, `re` and `im` hold the batch
    /// of `2^log_k` values, repeated on the data slots of the plaintext.
    /// Scratch covers every plaintext slot.
    fn ckks_encode_slots_host_into<P>(&self, pt: &mut P, re: &[F], im: &[F], scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        self.ckks_encode_slots_host_with_role(pt, re, im, EncodingRole::PLAINTEXT, scratch)
    }

    /// Encodes host complex slots through one backend-native arena buffer,
    /// every slot as given whatever the layout.
    fn ckks_encode_all_slots_host_into<P>(&self, pt: &mut P, re: &[F], im: &[F], scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        self.ckks_encode_all_slots_host_with_role(pt, re, im, EncodingRole::PLAINTEXT, scratch)
    }

    /// Standard-arena bytes for [`Self::ckks_encode_slots_checked_host_into`] at `slots` slots.
    ///
    /// # Panics
    ///
    /// Panics if the two scratch buffers or their combined size overflow `usize`.
    fn ckks_encode_slots_checked_host_tmp_bytes(&self, slots: usize) -> usize {
        ckks_encode_slots_checked_host_tmp_bytes::<BE>(self.ckks_encoding_host_tmp_bytes(slots))
    }

    /// Encodes all slots of a [`SlotLayout::Full`] plaintext. Each decoded component differs from its
    /// input by at most `sqrt(R·ln(4n)/2) / Δ` in scalar `F`. For degree `n`, `R = n/2` on the standard
    /// ring and `R = 2n - 1` on the conjugate-invariant ring, which discards imaginary inputs.
    /// The scalar must resolve the requested accuracy, since transform error counts against the bound.
    ///
    /// Checks the dequantized coefficients in scratch before committing. A passing nearest rounding
    /// gives the exact bytes of [`Self::ckks_encode_all_slots_host_into`]. On a miss, retries use rows
    /// 1 through 64 of [`rounding_thresholds_host`](poulpy_hal::source::rounding_thresholds_host).
    /// Each coefficient in order rounds up if its scaled fractional part exceeds the next threshold
    /// converted to `F`. A retry outside the available limbs is skipped. These fixed rows give the same
    /// result on every backend and can all miss. Repeating the call repeats the same candidates.
    /// The one-half success bound from Hoeffding's inequality applies only to independent unbiased
    /// rounding with exact arithmetic and sufficient coefficient capacity.
    ///
    /// Preserves metadata except for narrowing the slot kind to the ring. Checking uses the coefficient
    /// integers directly, so `k` may exceed the 127-bit limit of the separate host decoder. The plaintext
    /// must store whole limbs of 1 to 63 bits. Coefficients and their balanced-digit carries must fit
    /// the signed codec word (`i64` below 64 bits of both `k` and `log_delta`, otherwise `i128`).
    /// Size scratch with [`Self::ckks_encode_slots_checked_host_tmp_bytes`].
    ///
    /// # Errors
    ///
    /// Leaves `pt` unchanged on error. Returns [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand)
    /// for an unsupported degree, rank or layout, wrong slot counts, `log_delta > 127`, a non-finite or
    /// unrepresentable coefficient, or exhaustion of the retries. A nearest coefficient outside the limbs
    /// returns [`PlaintextCoefficientOverflow`](crate::CKKSCompositionError::PlaintextCoefficientOverflow).
    /// A short arena returns `CKKSError::Internal`. Transform and coefficient codec errors propagate.
    fn ckks_encode_slots_checked_host_into<P>(
        &self,
        pt: &mut P,
        re: &[F],
        im: &[F],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        Self: ModuleN + ModuleSource,
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        ckks_encode_slots_checked_host_into(self, pt, re, im, scratch)
    }

    /// Decodes a plaintext to host complex slots through one backend-native
    /// arena buffer.
    ///
    /// For a [`SlotLayout::Replicated`] plaintext, `re` and `im` receive the
    /// batch of `2^log_k` values, averaged across all replica data slots.
    /// Scratch covers every plaintext slot.
    fn ckks_decode_slots_host_into<P>(&self, pt: &P, re: &mut [F], im: &mut [F], scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
    {
        if let SlotLayout::Replicated(layout) = pt.slot_layout() {
            ckks_ensure_operand!(
                "ckks_decode_slots_host_into",
                re.len() == 1 << layout.log_k() && im.len() == re.len(),
                "a replicated layout decodes {} values, got {} and {}",
                1usize << layout.log_k(),
                re.len(),
                im.len()
            );
            let plaintext_slots = crate::slots_of_degree::<Rg>(pt.n().as_usize());
            ckks_ensure_operand!(
                "ckks_decode_slots_host_into",
                (1usize << layout.log_k()) << layout.log_r() <= plaintext_slots,
                "{} values of period {} need more than the {plaintext_slots} slots of the plaintext",
                1usize << layout.log_k(),
                1usize << layout.log_r(),
            );
            let (period, slots) = (1usize << layout.log_r(), plaintext_slots);
            let required = self.ckks_encoding_buffer_tmp_bytes(2 * slots);
            ckks_ensure!(
                scratch.available() >= required,
                "CKKS decoding needs {required} scratch bytes, but only {} are available",
                scratch.available()
            );
            return scratch.scope(|arena| -> Result<()> {
                let (mut values, _) = arena.take_ckks_encoding_buffer_with_workspace::<F>(2 * slots, required);
                self.ckks_decode_slots_into(pt, &mut values)?;
                let replicas = slots / (re.len() * period);
                let weight = F::one() / F::from_usize(replicas).expect("replica count fits the encoding scalar");
                download_from_encoding_buffer::<BE, F, _>(&values, |t, v| {
                    let (part, s) = if t < slots { (&mut *re, t) } else { (&mut *im, t - slots) };
                    if s.is_multiple_of(period) {
                        let data = s / period;
                        let index = data % part.len();
                        let value = v * weight;
                        part[index] = if data < part.len() { value } else { part[index] + value };
                    }
                });
                Ok(())
            });
        }
        self.ckks_decode_all_slots_host_into(pt, re, im, scratch)
    }

    /// Decodes a plaintext to host complex slots through one backend-native
    /// arena buffer, every slot whatever the layout.
    fn ckks_decode_all_slots_host_into<P>(
        &self,
        pt: &P,
        re: &mut [F],
        im: &mut [F],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
    {
        ckks_ensure_operand!(
            "ckks_decode_slots_host_into",
            re.len() == im.len(),
            "real and imaginary slot counts differ"
        );
        ckks_ensure_operand!(
            "ckks_decode_slots_host_into",
            !re.is_empty() && re.len().is_power_of_two(),
            "slot count must be a non-zero power of two, got {}",
            re.len()
        );
        let len = re
            .len()
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("CKKS slot count overflows usize"))?;
        let required = self.ckks_encoding_buffer_tmp_bytes(len);
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS decoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_with_workspace::<F>(len, required);
            self.ckks_decode_slots_into(pt, &mut values)?;
            copy_encoding_buffer_into_reim_host::<BE, F, _>(&values, re, im).map_err(Into::into)
        })
    }

    /// Encodes the constant `(re + i·im)·π_S` of the slot layout of `pt`: `re + i·im` on every data slot and zero on
    /// the guards. `π_S`, one on the data class, lies in `R[Y]`, `Y = X^(N/(2R))`, with coefficients `cos(π·j/(2R))/R`,
    /// and `i·π_S = Y^R·π_S`, so the constant has `2R` coefficients, quantized with shaped rounding. The full layout is
    /// `R = 1`, where `π_S = 1` and the constant is `re` and `im` at `Y^0` and `Y^1`, rounded plainly. The mask is
    /// invariant, so the conjugate-invariant ring, where `Y = X^(N/R)`, holds the real constant by its first `R`
    /// coefficients and drops `im`, as its slot encoder does.
    ///
    /// Stamps the slot kind of the constant, `Real` for a zero `im` and on the conjugate-invariant ring, `Complex`
    /// otherwise, and keeps the rest of the metadata of `pt`.
    ///
    /// Scratch: [`CKKSEncodingOps::ckks_encoding_buffer_tmp_bytes`] of the degree of `pt`.
    ///
    /// # Errors
    ///
    /// Before any write to `pt`: [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for a `pt` of a degree
    /// that is not a multiple of the period of the constant (`2R`, `R` on the conjugate-invariant ring, 1 for a real
    /// constant of the full layout), and
    /// `CKKSError::Internal` for an arena below the scratch above. Then those of
    /// [`CKKSEncodingOps::ckks_encode_coeffs_into`].
    fn ckks_encode_masked_constant_host_into<P>(&self, pt: &mut P, re: F, im: F, scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        self.ckks_encode_masked_constant_host_with_role(pt, re, im, EncodingRole::PLAINTEXT, scratch)
    }

    /// Quantizes host polynomial coefficients without applying an IFFT.
    fn ckks_encode_coeffs_host_into<P>(&self, pt: &mut P, coeffs: &[F], scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        validate_coefficients(
            "ckks_encode_coeffs_host_into",
            self.ckks_encoding_max_degree(),
            pt,
            coeffs.len(),
        )?;
        let required = self.ckks_encoding_buffer_tmp_bytes(coeffs.len());
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS coefficient encoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_with_workspace::<F>(coeffs.len(), required);
            copy_host_into_encoding_buffer::<BE, F, _>(&mut values, coeffs)?;
            self.ckks_encode_coeffs_into(pt, &values)
                .map_err(|e| e.at_operand_call("ckks_encode_coeffs_into", "ckks_encode_coeffs_host_into"))
        })
    }

    /// Dequantizes polynomial coefficients to a host slice without an FFT.
    fn ckks_decode_coeffs_host_into<P>(&self, pt: &P, coeffs: &mut [F], scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
    {
        let required = crate::layouts::CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(coeffs.len());
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS coefficient decoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(coeffs.len());
            self.ckks_decode_coeffs_into(pt, &mut values)?;
            copy_encoding_buffer_into_host::<BE, F, _>(&values, coeffs).map_err(Into::into)
        })
    }
}

impl<BE, F, T, Rg: Ring> CKKSEncodingHostOps<BE, F, Rg> for T
where
    BE: Backend,
    F: CKKSEncodingScalar,
    T: CKKSEncodingOps<BE, F, Rg>,
{
}

// Carry the declaration through private setup helpers. Without capture the
// role is zero-sized and the same helpers use the ordinary encoding API.
#[derive(Clone, Copy)]
pub(crate) struct EncodingRole(#[cfg(feature = "capture")] EncodedRole);

impl EncodingRole {
    pub(crate) const CONSTANT: Self = Self(
        #[cfg(feature = "capture")]
        EncodedRole::Constant,
    );
    pub(crate) const PLAINTEXT: Self = Self(
        #[cfg(feature = "capture")]
        EncodedRole::Plaintext,
    );
}

/// Host staging with the declaration role chosen by scheme setup.
pub(crate) trait EncodingHostRole<BE: Backend, F: CKKSEncodingScalar, Rg: Ring>: CKKSEncodingOps<BE, F, Rg> {
    fn ckks_encode_slots_host_with_role<P>(
        &self,
        pt: &mut P,
        re: &[F],
        im: &[F],
        _role: EncodingRole,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        if let SlotLayout::Replicated(layout) = pt.slot_layout() {
            ckks_ensure_operand!(
                "ckks_encode_slots_host_into",
                re.len() == 1 << layout.log_k() && im.len() == re.len(),
                "a replicated layout encodes {} values, got {} and {}",
                1usize << layout.log_k(),
                re.len(),
                im.len()
            );
            validate_coefficients(
                "ckks_encode_slots_host_into",
                self.ckks_encoding_max_degree(),
                pt,
                pt.n().as_usize(),
            )?;
            let plaintext_slots = crate::slots_of_degree::<Rg>(pt.n().as_usize());
            ckks_ensure_operand!(
                "ckks_encode_slots_host_into",
                (1usize << layout.log_k()) << layout.log_r() <= plaintext_slots,
                "{} values of period {} need more than the {plaintext_slots} slots of the plaintext",
                1usize << layout.log_k(),
                1usize << layout.log_r(),
            );
            let (period, slots) = (1usize << layout.log_r(), plaintext_slots);
            let required = self.ckks_encoding_buffer_tmp_bytes(2 * slots);
            ckks_ensure!(
                scratch.available() >= required,
                "CKKS encoding needs {required} scratch bytes, but only {} are available",
                scratch.available()
            );
            return scratch.scope(|arena| -> Result<()> {
                let (mut values, _) = arena.take_ckks_encoding_buffer_with_workspace::<F>(2 * slots, required);
                values.disposable();
                upload_into_encoding_buffer::<BE, F, _>(&mut values, |t| {
                    let (part, s) = if t < slots { (re, t) } else { (im, t - slots) };
                    if s.is_multiple_of(period) {
                        part[(s / period) % part.len()]
                    } else {
                        F::zero()
                    }
                });
                #[cfg(feature = "capture")]
                let (op, result) = (
                    "ckks_encode_slots_with_role",
                    self.ckks_encode_slots_with_role(pt, &mut values, _role.0),
                );
                #[cfg(not(feature = "capture"))]
                let (op, result) = ("ckks_encode_slots_into", self.ckks_encode_slots_into(pt, &mut values));
                result.map_err(|e| e.at_operand_call(op, "ckks_encode_slots_host_into"))
            });
        }
        self.ckks_encode_all_slots_host_with_role(pt, re, im, _role, scratch)
            .map_err(|e| e.at_operand_call("ckks_encode_all_slots_host_into", "ckks_encode_slots_host_into"))
    }

    fn ckks_encode_all_slots_host_with_role<P>(
        &self,
        pt: &mut P,
        re: &[F],
        im: &[F],
        _role: EncodingRole,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        ckks_ensure_operand!(
            "ckks_encode_all_slots_host_into",
            re.len() == im.len(),
            "real and imaginary slot counts differ"
        );
        ckks_ensure_operand!(
            "ckks_encode_all_slots_host_into",
            !re.is_empty() && re.len().is_power_of_two(),
            "slot count must be a non-zero power of two, got {}",
            re.len()
        );
        let len = re
            .len()
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("CKKS slot count overflows usize"))?;
        validate_coefficients(
            "ckks_encode_all_slots_host_into",
            self.ckks_encoding_max_degree(),
            pt,
            slot_coeff_count::<Rg>(len),
        )?;
        let required = self.ckks_encoding_buffer_tmp_bytes(len);
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS encoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_with_workspace::<F>(len, required);
            values.disposable();
            copy_reim_host_into_encoding_buffer::<BE, F, _>(&mut values, re, im)?;
            #[cfg(feature = "capture")]
            let (op, result) = (
                "ckks_encode_slots_with_role",
                self.ckks_encode_slots_with_role(pt, &mut values, _role.0),
            );
            #[cfg(not(feature = "capture"))]
            let (op, result) = ("ckks_encode_slots_into", self.ckks_encode_slots_into(pt, &mut values));
            result.map_err(|e| e.at_operand_call(op, "ckks_encode_all_slots_host_into"))
        })
    }

    fn ckks_encode_masked_constant_host_with_role<P>(
        &self,
        pt: &mut P,
        re: F,
        im: F,
        _role: EncodingRole,
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        let n = pt.n().as_usize();
        validate_coefficients(
            "ckks_encode_masked_constant_host_into",
            self.ckks_encoding_max_degree(),
            pt,
            n,
        )?;
        let coeff = masked_constant::<F, Rg>("ckks_encode_masked_constant_host_into", pt.slot_layout(), n, re, im)?;
        let required = self.ckks_encoding_buffer_tmp_bytes(n);
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS coefficient encoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_with_workspace::<F>(n, required);
            upload_into_encoding_buffer::<BE, F, _>(&mut values, coeff);
            #[cfg(feature = "capture")]
            let (op, result) = (
                "ckks_encode_coeffs_with_role",
                self.ckks_encode_coeffs_with_role(pt, &values, _role.0),
            );
            #[cfg(not(feature = "capture"))]
            let (op, result) = ("ckks_encode_coeffs_into", self.ckks_encode_coeffs_into(pt, &values));
            result.map_err(|e| e.at_operand_call(op, "ckks_encode_masked_constant_host_into"))
        })?;
        // Only a successful encode replaces the previous plaintext's slot kind.
        pt.set_slots(if conjugate_invariant::<Rg>() || im == F::zero() {
            SlotsKind::Real
        } else {
            SlotsKind::Complex
        });
        Ok(())
    }
}

impl<BE: Backend, F: CKKSEncodingScalar, Rg: Ring, M: CKKSEncodingOps<BE, F, Rg> + ?Sized> EncodingHostRole<BE, F, Rg> for M {}
