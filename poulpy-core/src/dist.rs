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
