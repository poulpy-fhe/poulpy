use crate::blind_rotation::LookupTable;
use poulpy_hal::layouts::{Data, ZnxWord};

/// Public helpers for constructing and rotating a [`LookupTable`].
///
/// Module calls dispatch through [`LookupTableFactoryImpl`](crate::oep::LookupTableFactoryImpl),
/// allowing the backend to select LUT encoding and rotation implementations.
/// [`LookupTable::set`] is a convenience wrapper around this trait.
pub trait LookupTableFactory<D: Data, W: ZnxWord> {
    /// Encode the function `f` into `res`, scaling by the appropriate power of
    /// the decomposition base so that the most significant limb carries the
    /// message.
    ///
    /// `k` is the message-bit count (e.g., 1 for a binary-valued LUT).
    /// For radix width `b = res.base2k` in `1..=62`, `k` must lie in `1..=b * res.size()`.
    /// Each sample, shifted left by `ceil(k / b) * b - k`, must be in `[-2^62, 2^62]`.
    /// Normalization rounds to `res.k` bits, including when `k` exceeds that precision.
    /// Each sample occupies the same number of coefficients. The length of `f`
    /// must be nonzero, at most the module degree and divide `res.domain_size()`
    /// exactly. Each polynomial must store exactly `ceil(res.k / res.base2k)` limbs.
    ///
    /// # Panics
    ///
    /// Rejects an invalid radix, message precision, sample count, polynomial
    /// layout or module degree before changing `res` or declaring a column.
    fn lookup_table_set(&self, k: usize, res: &mut LookupTable<D, W>, f: &[i64]);

    /// Rotate the lookup table in-place by `k` positions in the ring
    /// `Z[X] / (X^{domain_size} + 1)`.
    ///
    /// # Panics
    ///
    /// Rejects a radix width outside `1..=62`, zero precision or a polynomial with the
    /// wrong layout or degree before rotating any column.
    fn lookup_table_rotate_assign(&self, k: i64, res: &mut LookupTable<D, W>);
}
