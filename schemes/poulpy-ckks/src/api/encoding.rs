//! Public CKKS encoding operations.
//!
//! The four primitive operations use a backend-resident scalar buffer. Host
//! slices are convenience ingress/egress only and are staged through the
//! caller's backend arena. This lets a device backend compose its
//! native FFT and plaintext codec without a device-to-host round-trip.

use crate::{CKKSResult as Result, ckks_ensure, ckks_ensure_operand, fewest_limbs};
use anyhow::Context;
use bytemuck::Pod;
use num_traits::FloatConst;
use poulpy_core::layouts::{Base2K, IntPolyInfos, SlotsKind, TorusPrecision};
use poulpy_hal::layouts::{Backend, Ring, ScratchArena, Standard};

use crate::{
    CKKSPlaintextToBackendMut, CKKSPlaintextToBackendRef, GLWEPlaintextInfos, SetCKKSInfos, SlotLayout,
    layouts::{
        CKKSEncodingBuffer, CKKSEncodingBufferToBackendMut, CKKSEncodingBufferToBackendRef, CKKSScalar,
        ScratchArenaTakeCKKSEncodingBuffer, copy_encoding_buffer_into_host, copy_encoding_buffer_into_reim_host,
        copy_host_into_encoding_buffer, copy_reim_host_into_encoding_buffer, download_from_encoding_buffer,
        upload_into_encoding_buffer,
    },
    shaping::masked_constant,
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
    /// Destructively encodes a planar backend slot buffer `[re | im]` into a
    /// plaintext by composing the slot→coefficient transform and coefficient
    /// mapping.
    fn ckks_encode_slots_into<P, C>(&self, pt: &mut P, slots: &mut C) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
        C: CKKSEncodingBufferToBackendMut<BE, F>;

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
        CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len)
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
        if let SlotLayout::Replicated(layout) = pt.slot_layout() {
            ckks_ensure_operand!(
                "ckks_encode_slots_host_into",
                re.len() == 1 << layout.log_k() && im.len() == re.len(),
                "a replicated layout encodes {} values, got {} and {}",
                1usize << layout.log_k(),
                re.len(),
                im.len()
            );
            let plaintext_slots = crate::slots_of_degree::<Rg>(pt.n().as_usize());
            ckks_ensure_operand!(
                "ckks_encode_slots_host_into",
                (1usize << layout.log_k()) << layout.log_r() <= plaintext_slots,
                "{} values of period {} need more than the {plaintext_slots} slots of the plaintext",
                1usize << layout.log_k(),
                1usize << layout.log_r(),
            );
            let (period, slots) = (1usize << layout.log_r(), plaintext_slots);
            let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(2 * slots);
            ckks_ensure!(
                scratch.available() >= required,
                "CKKS encoding needs {required} scratch bytes, but only {} are available",
                scratch.available()
            );
            return scratch.scope(|arena| -> Result<()> {
                let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(2 * slots);
                upload_into_encoding_buffer::<BE, F, _>(&mut values, |t| {
                    let (part, s) = if t < slots { (re, t) } else { (im, t - slots) };
                    if s.is_multiple_of(period) {
                        part[(s / period) % part.len()]
                    } else {
                        F::zero()
                    }
                });
                self.ckks_encode_slots_into(pt, &mut values)
            });
        }
        self.ckks_encode_all_slots_host_into(pt, re, im, scratch)
    }

    /// Encodes host complex slots through one backend-native arena buffer,
    /// every slot as given whatever the layout.
    fn ckks_encode_all_slots_host_into<P>(&self, pt: &mut P, re: &[F], im: &[F], scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        ckks_ensure_operand!(
            "ckks_encode_slots_host_into",
            re.len() == im.len(),
            "real and imaginary slot counts differ"
        );
        ckks_ensure_operand!(
            "ckks_encode_slots_host_into",
            !re.is_empty() && re.len().is_power_of_two(),
            "slot count must be a non-zero power of two, got {}",
            re.len()
        );
        let len = re
            .len()
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("CKKS slot count overflows usize"))?;
        let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len);
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS encoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(len);
            copy_reim_host_into_encoding_buffer::<BE, F, _>(&mut values, re, im)?;
            self.ckks_encode_slots_into(pt, &mut values)
        })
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
            let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(2 * slots);
            ckks_ensure!(
                scratch.available() >= required,
                "CKKS decoding needs {required} scratch bytes, but only {} are available",
                scratch.available()
            );
            return scratch.scope(|arena| -> Result<()> {
                let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(2 * slots);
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
        let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len);
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS decoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(len);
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
    /// Scratch: [`CKKSEncodingBuffer::bytes_of`] of the degree of `pt`.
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
        let n = pt.n().as_usize();
        let coeff = masked_constant::<F, Rg>("ckks_encode_masked_constant_host_into", pt.slot_layout(), n, re, im)?;
        let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(n);
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS coefficient encoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        // The coefficient encoder narrows the kind to the ring's.
        pt.set_slots(if im == F::zero() {
            SlotsKind::Real
        } else {
            SlotsKind::Complex
        });
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(n);
            upload_into_encoding_buffer::<BE, F, _>(&mut values, coeff);
            self.ckks_encode_coeffs_into(pt, &values)
        })
    }

    /// The `k` of the fewest limbs of `2^base2k` that hold the coefficients the slots `re + i·im` quantize to at scale
    /// `2^log_delta`, on the full slot layout: the least `k` a plaintext of these slots is allocated at, whatever its
    /// scale. A plaintext holds integers: slots of small modulus, or spread over a large degree, give coefficients
    /// far below `2^log_delta`, and one allocated at this `k` multiplies and adds as one allocated above its scale,
    /// on fewer limbs. It costs the slot transform of an encoding.
    ///
    /// Scratch: [`Self::ckks_encoding_host_tmp_bytes`] of the slot count.
    ///
    /// # Errors
    ///
    /// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for parts of different lengths, a slot count
    /// that is not a non-zero power of two, or a radix outside `1..=63`; then an error for an arena below the
    /// scratch above or a coefficient not representable at the scale.
    fn ckks_slots_host_fewest_k(
        &self,
        base2k: Base2K,
        log_delta: usize,
        re: &[F],
        im: &[F],
        scratch: &mut ScratchArena<'_, BE>,
    ) -> Result<TorusPrecision> {
        const OP: &str = "ckks_slots_host_fewest_k";
        ckks_ensure_operand!(OP, re.len() == im.len(), "real and imaginary slot counts differ");
        ckks_ensure_operand!(
            OP,
            !re.is_empty() && re.len().is_power_of_two(),
            "slot count must be a non-zero power of two, got {}",
            re.len()
        );
        ensure_radix(OP, base2k)?;
        fewest_k(
            base2k,
            log_delta,
            widest_slot_coefficient::<BE, F, Rg, _>(self, re, im, scratch)?,
        )
    }

    /// The `k` of the fewest limbs of `2^base2k` that hold the integers `coeffs` quantize to at scale `2^log_delta`,
    /// on the full slot layout: [`Self::ckks_slots_host_fewest_k`] of polynomial coefficients.
    ///
    /// # Errors
    ///
    /// [`InvalidOperand`](crate::CKKSCompositionError::InvalidOperand) for a radix outside `1..=63`, then an error
    /// for a coefficient not representable at the scale.
    fn ckks_coeffs_host_fewest_k(&self, base2k: Base2K, log_delta: usize, coeffs: &[F]) -> Result<TorusPrecision> {
        ensure_radix("ckks_coeffs_host_fewest_k", base2k)?;
        fewest_k(
            base2k,
            log_delta,
            coeffs.iter().fold(F::zero(), |widest, v| widest.max(v.abs())),
        )
    }

    /// Quantizes host polynomial coefficients without applying an IFFT.
    fn ckks_encode_coeffs_host_into<P>(&self, pt: &mut P, coeffs: &[F], scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
    {
        let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(coeffs.len());
        ckks_ensure!(
            scratch.available() >= required,
            "CKKS coefficient encoding needs {required} scratch bytes, but only {} are available",
            scratch.available()
        );
        scratch.scope(|arena| -> Result<()> {
            let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(coeffs.len());
            copy_host_into_encoding_buffer::<BE, F, _>(&mut values, coeffs)?;
            self.ckks_encode_coeffs_into(pt, &values)
        })
    }

    /// Dequantizes polynomial coefficients to a host slice without an FFT.
    fn ckks_decode_coeffs_host_into<P>(&self, pt: &P, coeffs: &mut [F], scratch: &mut ScratchArena<'_, BE>) -> Result<()>
    where
        P: CKKSPlaintextToBackendRef<BE, Rg> + IntPolyInfos,
    {
        let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(coeffs.len());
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

/// `InvalidOperand` for `op` unless `base2k` is a radix an encoder quantizes to.
pub(crate) fn ensure_radix(op: &'static str, base2k: Base2K) -> Result<()> {
    ckks_ensure_operand!(
        op,
        (1..=63).contains(&base2k.as_usize()),
        "base2k must be in [1, 63], got {base2k}"
    );
    Ok(())
}

/// The largest magnitude among the coefficients of the slots `re + i·im`, parts of one length, a power of two.
/// `scratch` holds [`CKKSEncodingBuffer::bytes_of`] of twice that length.
pub(crate) fn widest_slot_coefficient<BE, F, Rg, M>(
    module: &M,
    re: &[F],
    im: &[F],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<F>
where
    BE: Backend,
    F: CKKSEncodingScalar,
    Rg: Ring,
    M: CKKSEncodingOps<BE, F, Rg> + ?Sized,
{
    let len = re
        .len()
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("CKKS slot count overflows usize"))?;
    let required = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len);
    ckks_ensure!(
        scratch.available() >= required,
        "CKKS encoding needs {required} scratch bytes, but only {} are available",
        scratch.available()
    );
    // The transformed buffer leads with the coefficients of the plaintext of these slots.
    let coefficients = re.len() * 4 / Rg::CYCLOTOMIC_ORDER_FACTOR as usize;
    let mut widest = F::zero();
    scratch.scope(|arena| -> Result<()> {
        let (mut values, _) = arena.take_ckks_encoding_buffer_scratch::<F>(len);
        copy_reim_host_into_encoding_buffer::<BE, F, _>(&mut values, re, im)?;
        module.ckks_encoding_buffer_slots_to_coeffs_assign(&mut values)?;
        download_from_encoding_buffer::<BE, F, _>(&values, |i, v| {
            if i < coefficients {
                widest = widest.max(v.abs());
            }
        });
        Ok(())
    })?;
    Ok(widest)
}

/// The integer a coefficient of magnitude `widest` quantizes to at scale `2^log_delta`.
pub(crate) fn quantized_magnitude<F: CKKSScalar>(log_delta: usize, widest: F) -> Result<i128> {
    // Quantization is odd and monotone: the widest coefficient is the one of the largest magnitude.
    Ok(widest
        .ckks_quantize(log_delta)
        .context("a coefficient is not representable at its scale")?)
}

/// The `k` of the fewest limbs of `2^base2k` that hold a coefficient of magnitude `widest` quantized at `2^log_delta`.
fn fewest_k<F: CKKSScalar>(base2k: Base2K, log_delta: usize, widest: F) -> Result<TorusPrecision> {
    let base2k = base2k.as_usize();
    Ok(((fewest_limbs(quantized_magnitude(log_delta, widest)?, base2k) * base2k) as u32).into())
}
