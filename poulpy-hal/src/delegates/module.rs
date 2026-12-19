use crate::{
    api::{MatZnxAlloc, ModuleN, ModuleNew, ModuleSource, ModuleSynchronize, ScalarZnxAlloc, VecZnxAlloc},
    layouts::{Backend, MatZnx, Module, Ring, ScalarZnx, VecZnx},
    oep::HalModuleImpl,
};

impl<B> ModuleNew<B> for Module<B>
where
    B: Backend + HalModuleImpl,
{
    fn new(n: u64) -> Self {
        B::new(n)
    }
}

impl<B> ModuleSynchronize<B> for Module<B>
where
    B: Backend + HalModuleImpl,
{
    fn synchronize(&self) {
        B::synchronize(self)
    }
}

impl<B: Backend> ModuleSource for Module<B> {
    fn source(&self, seed: [u8; 32]) -> crate::source::Source {
        Module::<B>::source(self, seed)
    }

    fn source_under(&self, prng: crate::prng::PRNGId, seed: [u8; 32]) -> crate::source::Source {
        Module::<B>::source_under(self, prng, seed)
    }
}

impl<B> ModuleN for Module<B>
where
    B: Backend,
{
    fn n(&self) -> usize {
        self.n()
    }
}

impl<B: Backend> ScalarZnxAlloc<B> for Module<B> {
    fn scalar_znx_alloc<Rg: Ring>(&self, n: usize, cols: usize) -> ScalarZnx<B::OwnedBuf, B::ZnxWord, Rg> {
        Module::<B>::scalar_znx_alloc(self, n, cols)
    }
}

impl<B: Backend> VecZnxAlloc<B> for Module<B> {
    fn vec_znx_alloc<Rg: Ring>(&self, n: usize, cols: usize, size: usize) -> VecZnx<B::OwnedBuf, B::ZnxWord, Rg> {
        Module::<B>::vec_znx_alloc(self, n, cols, size)
    }
}

impl<B: Backend> MatZnxAlloc<B> for Module<B> {
    fn mat_znx_alloc<Rg: Ring>(
        &self,
        n: usize,
        rows: usize,
        cols_in: usize,
        cols_out: usize,
        size: usize,
    ) -> MatZnx<B::OwnedBuf, B::ZnxWord, Rg> {
        Module::<B>::mat_znx_alloc(self, n, rows, cols_in, cols_out, size)
    }
}
