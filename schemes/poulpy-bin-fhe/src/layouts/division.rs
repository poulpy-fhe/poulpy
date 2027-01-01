use crate::{
    api::CircuitBootstrappingExecute,
    bootstrapping::BlindRotationAlgo,
    circuits::division::Division,
    encoding::UnsignedInteger,
    layouts::{
        BDDKeyPrepared, CircuitBootstrappingPlan, FheUint, FheUintPrepared, FheUintPreparedFactory,
        validation::{check_extraction_key, check_staged_word},
    },
};
use poulpy_core::layouts::{GGSWInfos, GGSWLayout, GLWEInfos, GLWELayout};
use poulpy_hal::layouts::{Backend, Module};
use std::marker::PhantomData;

/// Execution metadata for the division scratch queries.
#[derive(Clone, Copy)]
pub struct FheUintDivisionPlanLayout<T: UnsignedInteger, const SIGNED: bool> {
    word: PhantomData<T>,
    pub(crate) packed: GLWELayout,
    pub(crate) selector: GGSWLayout,
    pub(crate) registers: usize,
    pub(crate) batch_sizes: u128,
    pub(crate) block_size: usize,
}

/// Reusable radix-eight quotient circuit, bootstrap table and intermediate words.
/// Set `SIGNED` to true for two's-complement division. Each concurrent call needs its own plan.
pub struct FheUintDivisionPlan<T: UnsignedInteger, BE: Backend, const SIGNED: bool> {
    pub(crate) circuit: Division,
    pub(crate) bootstrap: CircuitBootstrappingPlan<BE::OwnedBuf>,
    pub(crate) packed: FheUint<BE::OwnedBuf, T, i64>,
    pub(crate) words: Vec<FheUintPrepared<BE::OwnedBuf, T, BE>>,
}

impl<T: UnsignedInteger, BE: Backend<ZnxWord = i64>, const SIGNED: bool> FheUintDivisionPlan<T, BE, SIGNED> {
    /// Builds a plan for a packed result and two prepared operands of the same selector layout.
    ///
    /// # Panics
    /// The word width, degree, rank, radix, selector precision and bootstrap layout must agree.
    pub fn new<BRA: BlindRotationAlgo>(
        module: &Module<BE>,
        packed: &impl GLWEInfos,
        selector: &impl GGSWInfos,
        key: &BDDKeyPrepared<BE::OwnedBuf, BRA, BE>,
    ) -> Self
    where
        Module<BE>: CircuitBootstrappingExecute<BRA, BE> + FheUintPreparedFactory<T, BE>,
    {
        assert!(matches!(T::BITS, 8 | 16 | 32 | 64 | 128), "unsupported division width");
        check_staged_word::<T>(module.n(), packed, selector);
        check_extraction_key(packed, key);
        let bootstrap = key.parts().0.prepare_to_constant(module, 1, 1, selector);
        let packed = FheUint::<_, T, i64>::alloc_from_infos(module, packed);
        packed.prepare_bit_end(0, T::BITS as usize, bootstrap.key_layout().brk_layout.n_lwe);
        let circuit = Division::new(T::BITS as usize, SIGNED);
        let words = (0..circuit.words)
            .map(|_| FheUintPrepared::alloc_from_infos(module, selector))
            .collect();
        Self {
            circuit,
            bootstrap,
            words,
            packed,
        }
    }

    #[cfg(feature = "capture")]
    /// Declares the bootstrap table when the division plan was prepared outside the capture.
    ///
    /// # Panics
    /// As [`CircuitBootstrappingPlan::declare`], before declaring any column.
    pub fn declare(&mut self, module: &Module<BE>) {
        self.bootstrap.declare(module);
    }

    /// Returns the public dimensions used to size a division.
    pub fn layout(&self) -> FheUintDivisionPlanLayout<T, SIGNED> {
        FheUintDivisionPlanLayout {
            word: PhantomData,
            packed: self.packed.glwe_layout(),
            selector: self.bootstrap.layout().output_layout,
            registers: self.circuit.registers,
            batch_sizes: self.circuit.batch_sizes,
            block_size: self.bootstrap.block_size(),
        }
    }
}
