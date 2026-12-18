//! A component of the slot error from coefficient rounding is `Σ_j t_j·e_j / Δ`. For independent,
//! unbiased errors in intervals of width one, Hoeffding gives a two-sided tail of at most `1/(2M)`
//! at `sqrt(R·ln(4M)/2) / Δ`, where `R = Σ_j t_j²`. A union bound over the `M` components gives
//! a failure probability of at most one half in this ideal model. Fixed thresholds, finite precision
//! and coefficient capacity require checking each actual candidate.

use poulpy_core::layouts::IntPolyInfos;
use poulpy_hal::{
    api::ModuleN,
    layouts::{Backend, Ring, ScratchArena},
    source::rounding_thresholds_host,
};

use crate::{
    CKKSCompositionError, CKKSError, CKKSPlaintextToBackendMut, CKKSResult as Result, GLWEPlaintextInfos, SetCKKSInfos,
    SlotLayout,
    api::{CKKSEncodingOps, CKKSEncodingScalar},
    ckks_ensure, ckks_ensure_operand, invalid_operand,
    layouts::{
        CKKSEncodingBuffer, CKKSEncodingBufferToBackendMut, CKKSEncodingBufferViewMut, ScratchArenaTakeCKKSEncodingBuffer,
        copy_reim_host_into_encoding_buffer, download_from_encoding_buffer, encoding_buffer_prefix, map_encoding_buffer_host,
        plaintext::{MAX_DECODE_BITS, use_i64_codec},
        validation::{ensure_coefficients_fit, validate_slot_encoding, validate_storage_capacity},
    },
    slots_of_degree,
};

const OP: &str = "ckks_encode_slots_checked_host_into";
const RETRIES: u64 = 64;

/// Bytes of the two encoding buffers of [`ckks_encode_slots_checked_host_into`].
pub(crate) fn ckks_encode_slots_checked_host_tmp_bytes<BE: Backend, F>(slots: usize) -> usize {
    let len = slots.checked_mul(2).expect("CKKS slot count overflow");
    let bytes = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len);
    BE::scratch_aligned(bytes)
        .checked_add(bytes)
        .expect("CKKS checked encoding size overflow")
}

/// Body of [`CKKSEncodingHostOps::ckks_encode_slots_checked_host_into`](crate::api::CKKSEncodingHostOps::ckks_encode_slots_checked_host_into).
pub(crate) fn ckks_encode_slots_checked_host_into<BE, F, Rg, M, P>(
    module: &M,
    pt: &mut P,
    re: &[F],
    im: &[F],
    scratch: &mut ScratchArena<'_, BE>,
) -> Result<()>
where
    BE: Backend,
    F: CKKSEncodingScalar,
    Rg: Ring,
    M: CKKSEncodingOps<BE, F, Rg> + ModuleN + ?Sized,
    P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
{
    let n = pt.n().as_usize();
    let slots = slots_of_degree::<Rg>(n);
    ckks_ensure_operand!(
        OP,
        re.len() == slots && im.len() == slots,
        "a plaintext of degree {n} encodes {slots} slots, got {} and {}",
        re.len(),
        im.len()
    );
    ckks_ensure_operand!(
        OP,
        pt.slot_layout() == SlotLayout::Full,
        "checked encoding takes the full slot layout"
    );
    validate_slot_encoding::<Rg>(OP, module.n(), pt, 2 * slots)?;
    validate_storage_capacity("plaintext", pt).map_err(|err| invalid_operand(OP, err))?;
    let base2k = pt.base2k().as_usize();
    let encoded_k = pt.encoded_k().as_usize();
    ckks_ensure_operand!(
        OP,
        encoded_k > 0 && encoded_k.is_multiple_of(base2k) && encoded_k / base2k <= pt.max_size(),
        "checked encoding requires whole limbs within the plaintext allocation"
    );
    let log_delta = pt.log_delta();
    ckks_ensure_operand!(
        OP,
        log_delta <= MAX_DECODE_BITS,
        "checked encoding requires log_delta <= {MAX_DECODE_BITS}"
    );
    let required = ckks_encode_slots_checked_host_tmp_bytes::<BE, F>(slots);
    ckks_ensure!(
        scratch.available() >= required,
        "CKKS checked encoding needs {required} scratch bytes, but only {} are available",
        scratch.available()
    );

    // There are n components on either ring. The invariant embedding doubles the nonconstant cosine weights.
    let rows = if slots == n { 2 * slots - 1 } else { slots };
    let scalar = |x: usize| F::from_usize(x).expect("a slot count fits the encoding scalar");
    let ln_4n = scalar(n.ilog2() as usize + 2) * F::LN_2();
    let unit = F::ckks_dequantize(1, log_delta);
    let bound = (scalar(rows) * ln_4n / scalar(2)).ckks_sqrt() * unit;
    let narrow = use_i64_codec(log_delta, pt.log_budget());
    // The codec subtracts the low balanced digit before shifting the carry in the same signed word.
    // The largest half-digit below the word limit would wrap that subtraction. One-bit digits are -1 or 0.
    let max_word = if narrow { i128::from(i64::MAX) } else { i128::MAX };
    let max_positive = if base2k == 1 { 0 } else { max_word - (1i128 << (base2k - 1)) };

    scratch.scope(|arena| -> Result<()> {
        let (mut coeffs, arena) = arena.take_ckks_encoding_buffer_scratch::<F>(2 * slots);
        let (mut work, _) = arena.take_ckks_encoding_buffer_scratch::<F>(2 * slots);
        copy_reim_host_into_encoding_buffer::<BE, F, _>(&mut coeffs, re, im)?;
        module.ckks_encoding_buffer_slots_to_coeffs_assign(&mut coeffs)?;
        let mut coeffs = coeffs.to_backend_mut();
        let coeffs = encoding_buffer_prefix(&mut coeffs, n);

        // A fitting integer survives the full-layout limb codec exactly. Check its dequantized value
        // before writing pt, even when the allocation itself is wider than the decoder's integer.
        let round = |work: &mut CKKSEncodingBufferViewMut<'_, BE, F>, retry: u64| -> Result<()> {
            let mut thresholds = (retry != 0).then(|| rounding_thresholds_host(retry));
            let (mut low, mut high) = (0i128, 0i128);
            map_encoding_buffer_host::<BE, F, _, _>(&coeffs, work, |x| {
                let x = if let Some(next) = &mut thresholds {
                    let scaled = x / unit;
                    let floor = scaled.floor();
                    let up = F::from_f64(next()).expect("a threshold fits the encoding scalar") < scaled - floor;
                    if up { (floor + F::one()) * unit } else { floor * unit }
                } else {
                    x
                };
                let q = if narrow {
                    x.ckks_quantize_i64(log_delta).map(i128::from)
                } else {
                    x.ckks_quantize(log_delta)
                }?;
                low = low.min(q);
                high = high.max(q);
                Some(F::ckks_dequantize(q, log_delta))
            })
            .ok_or_else(|| invalid_operand(OP, "coefficient is not representable at the plaintext scale"))?;
            ensure_coefficients_fit(OP, base2k, encoded_k, [low, high])?;
            ckks_ensure_operand!(OP, high <= max_positive, "coefficient exceeds the signed digit codec range");
            Ok(())
        };

        for retry in 0..=RETRIES {
            match round(&mut work, retry) {
                Err(CKKSError::Composition(
                    CKKSCompositionError::PlaintextCoefficientOverflow { .. } | CKKSCompositionError::InvalidOperand { .. },
                )) if retry != 0 => continue,
                other => other?,
            }
            module.ckks_encoding_buffer_coeffs_to_slots_assign(&mut work)?;
            let mut within = true;
            download_from_encoding_buffer::<BE, F, _>(&encoding_buffer_prefix(&mut work.to_backend_mut(), n), |t, v| {
                let x = if t < slots { re[t] } else { im[t - slots] };
                within &= (v - x).abs() <= bound;
            });
            if within {
                if retry == 0 {
                    return module.ckks_encode_coeffs_into(pt, &coeffs);
                }
                // The transform consumed the trial. Replay its public thresholds to avoid a third buffer.
                round(&mut work, retry)?;
                return module.ckks_encode_coeffs_into(pt, &encoding_buffer_prefix(&mut work.to_backend_mut(), n));
            }
        }
        Err(invalid_operand(
            OP,
            format!("no representable rounding meets the slot error bound after {RETRIES} retries"),
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::ckks_encode_slots_checked_host_tmp_bytes;
    use poulpy_hal::layouts::HostBytesBackend;

    #[test]
    #[should_panic(expected = "CKKS checked encoding size overflow")]
    fn checked_encoding_size_rejects_two_buffers_that_overflow_together() {
        ckks_encode_slots_checked_host_tmp_bytes::<HostBytesBackend, f64>(1usize << (usize::BITS - 5));
    }
}
