//! Cleartext SHIP selector masks (Lemma 1 / Eq. (5) of the SHIP paper).

use crate::api::CKKSShipScalar;
use crate::layouts::ShipPlan;

/// The four pre-rotated slot masks `m'^(k) = Rot_{-j}(m^(k))`, in `pi_k`
/// order: `pi1 = w1(a)`, `pi2 = w1(-a)`, `pi3 = w2(a)`, `pi4 = w2(-a)`.
/// `Rot_r` follows the paper: `out[i] = in[(i - r) mod m]`.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn ship_pre_rotated_masks(j: usize, s_j: i64, m: usize) -> [Vec<f64>; 4] {
    let mask = pre_rotated_mask(j, s_j, m);
    std::array::from_fn(|band| (0..m).map(|i| mask(i)[band]).collect())
}

fn pre_rotated_mask(j: usize, s_j: i64, m: usize) -> impl Fn(usize) -> [f64; 4] + Copy {
    debug_assert!(j < 2 * m && (s_j == 1 || s_j == -1));
    let (j_eff, swap) = if j < m { (j, false) } else { (j - m, true) };
    let pos = ((1 + s_j) / 2) as f64;
    let neg = ((1 - s_j) / 2) as f64;
    move |i| {
        // Pre-rotation: m'[i] = m[(i + j) mod m].
        let mj = if (i + j_eff) % m >= j_eff { 1.0 } else { 0.0 };
        if swap {
            [neg * (1.0 - mj), pos * (1.0 - mj), neg * mj, pos * mj]
        } else {
            [pos * mj, neg * mj, neg * (1.0 - mj), pos * (1.0 - mj)]
        }
    }
}

/// Second-half masks (Lemma 4): `omega_2(a~_j) = omega_1(a~'_j)` with `a~'_j`
/// of rotation index `j + N/2` and sign `-s_j` for `j < N/2` (`X^{N/2}`-shift
/// with wraparound sign), index `j - N/2` and sign `s_j` otherwise.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn ship_pre_rotated_masks_omega2(j: usize, s_j: i64, m: usize) -> [Vec<f64>; 4] {
    let (j, sign) = omega2_index(j, s_j, m);
    ship_pre_rotated_masks(j, sign, m)
}

fn omega2_index(j: usize, s_j: i64, m: usize) -> (usize, i64) {
    if j < m { (j + m, -s_j) } else { (j - m, s_j) }
}

/// The `4*theta` encrypted-selector slot vectors of one support slot,
/// candidate-major (`1_{c = u mod theta} x Rot_{p + c}(mask)`), the secret
/// part and the public rotation `p` both folded in; the column/mux hybrid of
/// SHIP §4.4 in the low-digit-column variant used by the paper's own
/// implementation (end of §4.4). All imaginary parts are zero.
pub(crate) fn ship_mask_slot_vectors<F: CKKSShipScalar>(
    plan: &ShipPlan,
    slot: usize,
    j: usize,
    s_j: i64,
    u: usize,
    omega2: bool,
) -> impl Iterator<Item = impl Fn(usize) -> F> {
    let m = plan.half_n();
    let theta = plan.theta();
    let p = plan.mask_rotation(slot);
    let u0 = u % theta;
    let (j, sign) = if omega2 { omega2_index(j, s_j, m) } else { (j, s_j) };
    let mask = pre_rotated_mask(j, sign, m);
    // Generate each planar [re | im] directly into the caller's encoding buffer.
    (0..4 * theta).map(move |index| {
        let (c, band) = (index / 4, index % 4);
        let rotation = (p + c) % m;
        move |i| {
            if i < m && c == u0 {
                F::from_f64(mask((i + m - rotation) % m)[band]).expect("band values are exact")
            } else {
                F::zero()
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_partition_unity() {
        let m = 16;
        for (j, s_j) in [(3usize, 1i64), (3, -1), (19, 1), (19, -1), (0, 1)] {
            let masks = ship_pre_rotated_masks(j, s_j, m);
            for i in 0..m {
                let total: f64 = masks.iter().map(|w| w[i]).sum();
                assert_eq!(total, 1.0, "j={j} s_j={s_j} i={i}");
            }
        }
    }

    #[test]
    fn selector_rotation_spans_two_turns() {
        let plan = ShipPlan::new(4, 6, 24, 12, 4, 7, 4, 15).unwrap();
        // Slot 1 has rotation 5. The last candidate adds 14, across two turns of 8.
        let mut masks = ship_mask_slot_vectors::<f64>(&plan, 1, 11, 1, 14, false);
        assert_eq!(masks.nth(4 * 14 + 1).unwrap()(0), 1.0);
    }

    #[test]
    fn omega2_wraps_half_turn() {
        let m = 16;
        assert_eq!(ship_pre_rotated_masks_omega2(3, 1, m), ship_pre_rotated_masks(19, -1, m));
        assert_eq!(ship_pre_rotated_masks_omega2(19, 1, m), ship_pre_rotated_masks(3, 1, m));
    }
}
