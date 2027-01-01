pub use poulpy_hal::sampling::Distribution;

/// Read-only access to the [`Distribution`] associated with a secret key.
pub trait GetDistribution {
    /// Returns the distribution the *base* secret was sampled from.
    ///
    /// See [`Distribution`] for what this tag does and does not describe;
    /// in particular it is not re-derived for secrets obtained as products
    /// of other secrets.
    fn dist(&self) -> &Distribution;
}

/// Mutable access to the [`Distribution`] associated with a secret key.
pub trait GetDistributionMut {
    /// Returns a mutable reference to the base-secret distribution tag.
    ///
    /// Only sampling routines and the transforms that propagate the tag
    /// should write through this; see [`Distribution`].
    fn dist_mut(&mut self) -> &mut Distribution;
}

impl<T: GetDistribution + ?Sized> GetDistribution for &T {
    fn dist(&self) -> &Distribution {
        (*self).dist()
    }
}

impl<T: GetDistribution + ?Sized> GetDistribution for &mut T {
    fn dist(&self) -> &Distribution {
        (**self).dist()
    }
}

impl<T: GetDistributionMut + ?Sized> GetDistributionMut for &mut T {
    fn dist_mut(&mut self) -> &mut Distribution {
        (**self).dist_mut()
    }
}

/// Whole-polynomial failure bits for a sparse rounding carry reaching absolute distance
/// `radius` from its center. The body rounds to nearest, the `weight` mask remainders
/// are independent centered uniforms, and all other displacement (including grid error)
/// is at most 1/64 unit per coefficient. Zero means the bound is unavailable.
///
/// For `2 * radius >= weight`, either tail lies in a corner simplex of side at most
/// 33/64. Its volume is at most `(33/64)^weight / weight!`. Up to weight 32 the
/// numerator is below `4 * 2^-weight`. Charge both tails and all `2^log_n` coefficients.
pub fn sparse_rounding_failure_bits(log_n: usize, weight: usize, radius: usize) -> usize {
    if radius > weight.div_ceil(2) {
        return usize::MAX;
    }
    if weight > 32 || radius < weight.div_ceil(2) {
        return 0;
    }
    let factorial = (1..=weight as u128).product::<u128>();
    (weight + factorial.ilog2() as usize).saturating_sub(log_n.saturating_add(3))
}

#[cfg(test)]
mod rounding_tests {
    use super::sparse_rounding_failure_bits;

    #[test]
    fn corner_tail_counts_both_signs_and_every_coefficient() {
        assert_eq!(sparse_rounding_failure_bits(16, 32, 16), 130);
        assert_eq!(sparse_rounding_failure_bits(14, 32, 16), 132);
        assert_eq!(sparse_rounding_failure_bits(14, 32, 15), 0);
        assert_eq!(sparse_rounding_failure_bits(16, 33, 17), 0);
        assert_eq!(sparse_rounding_failure_bits(16, 32, 17), usize::MAX);
    }
}
