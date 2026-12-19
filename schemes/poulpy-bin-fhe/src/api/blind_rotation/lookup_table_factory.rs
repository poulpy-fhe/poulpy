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
    /// Each sample occupies the same number of coefficients. The length of `f`
    /// must be nonzero, at most the module degree and divide `res.domain_size()`
    /// exactly. Each polynomial must store exactly `ceil(res.k / res.base2k)` limbs.
    ///
    /// # Panics
    ///
    /// Rejects an invalid sample count or a polynomial with the wrong layout or
    /// module degree before changing `res` or declaring a column.
    fn lookup_table_set(&self, k: usize, res: &mut LookupTable<D, W>, f: &[i64]);

    /// Rotate the lookup table in-place by `k` positions in the ring
    /// `Z[X] / (X^{domain_size} + 1)`.
    fn lookup_table_rotate_assign(&self, k: i64, res: &mut LookupTable<D, W>);
}
