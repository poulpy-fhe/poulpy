use crate::layouts::{Backend, MatZnx, Ring, ScalarZnx, VecZnx};

/// Instantiates a [`Module`](crate::layouts::Module).
///
/// ```text
/// op         Module::<BE>::new(n)
/// class      support
/// mutation   none
/// domain     n: a power of two, the ring degree N
/// ensures    returns the backend's module for R_N and every R_n, n a power of two with 1 <= n <= N, on both rings: the coefficient-domain layouts at every such degree, the transform tables of each n with MIN_DEGREE <= n <= N, all built before it returns
/// test       none
/// ```
pub trait ModuleNew<B: Backend> {
    /// Returns the module of ring degree `n`, serving both rings.
    fn new(n: u64) -> Self;
}

/// Waits for the deferred work of a [`Module`](crate::layouts::Module).
///
/// ```text
/// op         synchronize()
/// class      support
/// mutation   none
/// domain     -
/// ensures    every operation previously submitted through this module has completed
/// fallback   default body: no-op, for backends that complete each call before returning
/// override   required for a backend that defers execution
/// test       none
/// ```
pub trait ModuleSynchronize<B: Backend> {
    /// Returns once every operation previously submitted through this module has completed.
    ///
    /// Results are already observable without it, since transfers to the host
    /// wait for the storage they read. Call it to bound a timed region.
    fn synchronize(&self);
}

/// A [`Source`](crate::source::Source) under the default source PRNG or under a named one, drawn by its backend's
/// implementation: [`Module::source`](crate::layouts::Module::source) and
/// [`Module::source_under`](crate::layouts::Module::source_under), for code generic over the module type.
///
/// The backend parity suite checks the words against an independent implementation.
/// Neither method changes the module's coefficient sampling generators.
///
/// ```text
/// op         source(seed)
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns stream zero of seed under module.prng(), or calls refuse_prng on a storage-only backend
/// override   required: Backend::source, the backend's own implementation of each PRNG it samples under
/// test       none
/// ```
///
/// ```text
/// op         source_under(prng, seed)
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns stream zero of seed under prng, whatever module.prng(), the same words on every backend that implements it; a backend that does not implement prng refuses it with refuse_prng
/// override   required: Backend::source
/// test       none
/// ```
pub trait ModuleSource {
    /// A source of stream zero of `seed` under the module's default source PRNG.
    ///
    /// # Panics
    ///
    /// If this backend does not open sources.
    fn source(&self, seed: [u8; 32]) -> crate::source::Source;

    /// A source of stream zero of `seed` under `prng`.
    ///
    /// # Panics
    ///
    /// If the backend does not support `prng`.
    fn source_under(&self, prng: crate::prng::PRNGId, seed: [u8; 32]) -> crate::source::Source;
}

/// Queries the ring degree `N` of a [`Module`](crate::layouts::Module).
///
/// ```text
/// op         n()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the largest ring degree N the module serves
/// test       none
/// ```
pub trait ModuleN {
    /// Returns the ring degree `N` the module was built for.
    fn n(&self) -> usize;
}

/// Queries `log2(N)` of a [`Module`](crate::layouts::Module).
///
/// ```text
/// op         log_n()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns log2(N)
/// test       none
/// ```
pub trait ModuleLogN
where
    Self: ModuleN,
{
    /// Returns `log2(N)`.
    fn log_n(&self) -> usize {
        (u64::BITS - (self.n() as u64 - 1).leading_zeros()) as usize
    }
}

/// Allocates a [`ScalarZnx`](crate::layouts::ScalarZnx).
///
/// ```text
/// op         scalar_znx_alloc(n, cols)
/// class      support
/// mutation   none
/// domain     n: a power of two, 1 <= n <= the module's degree; cols >= 1
/// ensures    returns an owned degree-n ScalarZnx of `cols` columns in the backend's memory; its contents are unspecified
/// test       none
/// ```
pub trait ScalarZnxAlloc<B: Backend>: ModuleN {
    /// Returns an owned degree-`n` [`ScalarZnx`](crate::layouts::ScalarZnx) of `cols` columns.
    fn scalar_znx_alloc<Rg: Ring>(&self, n: usize, cols: usize) -> ScalarZnx<B::OwnedBuf, B::ZnxWord, Rg>;
}

/// Allocates a [`VecZnx`](crate::layouts::VecZnx).
///
/// ```text
/// op         vec_znx_alloc(n, cols, size)
/// class      support
/// mutation   none
/// domain     n: a power of two, 1 <= n <= the module's degree; cols >= 1, size >= 1
/// ensures    returns an owned degree-n VecZnx of `cols` columns and `size` limbs in the backend's memory; its contents are unspecified
/// test       none
/// ```
pub trait VecZnxAlloc<B: Backend>: ModuleN {
    /// Returns an owned degree-`n` [`VecZnx`](crate::layouts::VecZnx) of `cols` columns and `size` limbs.
    fn vec_znx_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize) -> VecZnx<B::OwnedBuf, B::ZnxWord, Rg>;
}

/// Allocates a [`MatZnx`](crate::layouts::MatZnx).
///
/// ```text
/// op         mat_znx_alloc(n, rows, cols_in, cols_out, size)
/// class      support
/// mutation   none
/// domain     n: a power of two, 1 <= n <= the module's degree; every other dimension >= 1
/// ensures    returns an owned degree-n MatZnx of those dimensions in the backend's memory; its contents are unspecified
/// test       none
/// ```
pub trait MatZnxAlloc<B: Backend>: ModuleN {
    /// Returns an owned degree-`n` [`MatZnx`](crate::layouts::MatZnx) of the given dimensions.
    fn mat_znx_alloc<Rg: Ring>(
        &self,
        n: usize,
        rows: usize,
        cols_in: usize,
        cols_out: usize,
        size: usize,
    ) -> MatZnx<B::OwnedBuf, B::ZnxWord, Rg>;
}
