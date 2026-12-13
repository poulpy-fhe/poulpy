//! Widths of the first `CoeffsToSlots` factor applied on the modulus raise, shared by the
//! presets, the key layouts and the reference raise.

use crate::{CoeffsMeta, layouts::BootstrappingPlan};

/// Fewest bits the raise keeps below the raised precision while it applies
/// the factor: the bits a division by a diagonal's scale leaves below the
/// raised ciphertext's last one, rounded once with the sum of the terms.
pub const FIRST_FACTOR_GUARD_BITS: usize = 16;

/// Limbs a raise to `k_large` bits works at, and the bits its working width
/// keeps below them. The first-factor keys' rows end at that width.
pub fn first_factor_work(base2k: usize, k_large: usize) -> (usize, usize) {
    let work = (k_large + FIRST_FACTOR_GUARD_BITS).div_ceil(base2k);
    (work, work * base2k - k_large)
}

/// Bits of one term before grouping or a second pass, for a raise into
/// `k_large` bits of a ciphertext that fills `raised` bits once lifted: those,
/// the guard of the working width below them, and above them the growth of a
/// product by a diagonal of `diagonal_growth` bits over `2^log_n` terms.
pub fn first_factor_small_bits(base2k: usize, log_n: usize, k_large: usize, raised: usize, diagonal_growth: usize) -> usize {
    let (_, guard) = first_factor_work(base2k, k_large);
    raised + guard + product_growth(log_n, diagonal_growth)
}

// Each output coefficient sums at most N products. Allow two more bits for sign and rounding.
fn product_growth(log_n: usize, diagonal_growth: usize) -> usize {
    log_n + diagonal_growth + 2
}

/// The first pass sums 2^log_group_size terms. In a split raise its normalized output
/// is prepared at the same width, so the second product starts with all that growth.
/// The switching pass adds at most a pair of terms. The lift and guard are counted once.
pub(crate) fn first_factor_raise_bits(
    base2k: usize,
    log_n: usize,
    k_large: usize,
    raised: usize,
    diagonal_growth: usize,
    log_group_size: usize,
    split: bool,
) -> usize {
    let first = first_factor_small_bits(base2k, log_n, k_large, raised, diagonal_growth) + log_group_size;
    if split {
        first + product_growth(log_n, diagonal_growth) + 1
    } else {
        first
    }
}

impl BootstrappingPlan {
    pub(crate) fn first_factor_raise_bits(&self, base2k: usize, log_n: usize, k_large: usize, log_modulus: usize) -> usize {
        let growth = first_factor_diagonal_growth(base2k, &self.coeffs_to_slots().first_factor_coeffs_meta());
        first_factor_raise_bits(
            base2k,
            log_n,
            k_large,
            self.raised_window(log_modulus),
            growth,
            self.log_group_size(),
            self.splits_first_factor(),
        )
    }
}

/// Bits a product by a diagonal of a transform of `meta`, encoded at radix
/// `base2k`, adds once divided by its scale: the diagonals are allocated to
/// whole limbs.
pub fn first_factor_diagonal_growth(base2k: usize, meta: &CoeffsMeta) -> usize {
    meta.k.as_usize().div_ceil(base2k) * base2k - meta.log_delta()
}
