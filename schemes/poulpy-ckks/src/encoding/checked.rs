//! Slot encoding with a bound on the error of every slot.
//!
//! Rounding each coefficient to nearest bounds no slot on its own: for some inputs the rounding errors add up on one
//! slot. A change of one slot that moves every coefficient by less than half a unit, for instance, rounds away. The
//! checked encoder decodes what it wrote and compares every slot with its input. On a miss it rounds again, each
//! coefficient up with probability its fractional part.
//!
//! The bound is Hoeffding's for that rounding. A slot component errs by `Σ_j t_j·e_j / Δ`, the `e_j` independent, of
//! mean zero and each in an interval of width one, with `R = Σ_j t_j²` equal to `m` on the `m` complex slots of the
//! standard ring and to `2m - 1` on the `m` real slots of the conjugate-invariant ring. One of the `M` components
//! exceeds `sqrt(R·ln(4M)/2) / Δ` with probability at most one half, so each draw passes with probability at least
//! one half whatever the input.

use poulpy_core::layouts::IntPolyInfos;
use poulpy_hal::{
    api::ModuleSource,
    layouts::{Backend, Ring, ScratchArena},
    prng::PRNGId,
};

use crate::{
    CKKSCompositionError, CKKSError, CKKSPlaintextToBackendMut, CKKSResult as Result, GLWEPlaintextInfos, SetCKKSInfos,
    SlotLayout,
    api::{CKKSEncodingOps, CKKSEncodingScalar},
    ckks_ensure, ckks_ensure_operand,
    layouts::{
        CKKSEncodingBuffer, CKKSEncodingBufferToBackendMut, ScratchArenaTakeCKKSEncodingBuffer,
        copy_reim_host_into_encoding_buffer, download_from_encoding_buffer, encoding_buffer_prefix, map_encoding_buffer,
    },
};

const OP: &str = "ckks_encode_slots_checked_host_into";

/// Draws after the nearest rounding; each misses with probability at most one half.
const DRAWS: u64 = 64;

/// Bytes of the two encoding buffers of [`ckks_encode_slots_checked_host_into`].
pub(crate) fn ckks_encode_slots_checked_host_tmp_bytes<BE: Backend, F>(slots: usize) -> usize {
    let len = slots.checked_mul(2).expect("CKKS slot count overflow");
    let bytes = CKKSEncodingBuffer::<BE::OwnedBuf, F>::bytes_of(len);
    BE::scratch_aligned(bytes) + bytes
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
    M: CKKSEncodingOps<BE, F, Rg> + ModuleSource + ?Sized,
    P: CKKSPlaintextToBackendMut<BE, Rg> + IntPolyInfos + SetCKKSInfos,
{
    let n = pt.n().as_usize();
    let slots = crate::slots_of_degree::<Rg>(n);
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
    let required = ckks_encode_slots_checked_host_tmp_bytes::<BE, F>(slots);
    ckks_ensure!(
        scratch.available() >= required,
        "CKKS checked encoding needs {required} scratch bytes, but only {} are available",
        scratch.available()
    );

    // The conjugate-invariant ring holds one real slot per coefficient.
    let real = slots == n;
    let (rows, components) = if real { (2 * slots - 1, slots) } else { (slots, 2 * slots) };
    // `M` is a power of two, so `ln(4M)` is `log2(4M)·ln 2`; the bound picks the draw, so it is the same on every target.
    let scalar = |x: usize| F::from_usize(x).expect("a slot count fits the encoding scalar");
    let ln_4m = scalar((4 * components).trailing_zeros() as usize) * F::LN_2();
    let unit = F::ckks_dequantize(1, pt.log_delta());
    let bound = (scalar(rows) * ln_4m / scalar(2)).ckks_sqrt() * unit;

    scratch.scope(|arena| -> Result<()> {
        let (mut coeffs, arena) = arena.take_ckks_encoding_buffer_scratch::<F>(2 * slots);
        let (mut work, _) = arena.take_ckks_encoding_buffer_scratch::<F>(2 * slots);
        copy_reim_host_into_encoding_buffer::<BE, F, _>(&mut coeffs, re, im)?;
        module.ckks_encoding_buffer_slots_to_coeffs_assign(&mut coeffs)?;
        for draw in 0..=DRAWS {
            if draw == 0 {
                module.ckks_encode_coeffs_into(pt, &encoding_buffer_prefix(&mut coeffs.to_backend_mut(), n))?;
            } else {
                let mut seed = [0u8; 32];
                seed[..8].copy_from_slice(&draw.to_le_bytes());
                let mut source = module.source_under(PRNGId::ChaCha8, seed);
                map_encoding_buffer::<BE, F, _, _>(&coeffs, &mut work, n, |x| {
                    let scaled = x / unit;
                    let floor = scaled.floor();
                    let up = F::from_f64(source.next_f64(0.0, 1.0)).expect("a draw fits the encoding scalar") < scaled - floor;
                    if up { (floor + F::one()) * unit } else { floor * unit }
                });
                module.ckks_encode_coeffs_into(pt, &encoding_buffer_prefix(&mut work.to_backend_mut(), n))?;
            }
            module.ckks_decode_coeffs_into(pt, &mut encoding_buffer_prefix(&mut work.to_backend_mut(), n))?;
            module.ckks_encoding_buffer_coeffs_to_slots_assign(&mut work)?;
            let mut within = true;
            download_from_encoding_buffer::<BE, F, _>(&work, |t, v| {
                let x = match (t < slots, real) {
                    (true, _) => re[t],
                    (false, false) => im[t - slots],
                    (false, true) => return,
                };
                within &= (v - x).abs() <= bound;
            });
            if within {
                return Ok(());
            }
        }
        Err(CKKSError::Composition(CKKSCompositionError::InvalidOperand {
            op: OP,
            reason: format!(
                "no rounding at scale 2^{} keeps every slot within {:e} after {DRAWS} draws",
                pt.log_delta(),
                bound.to_f64().unwrap_or(f64::NAN)
            ),
        }))
    })
}
