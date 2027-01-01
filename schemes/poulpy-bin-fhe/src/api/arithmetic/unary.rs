use crate::{
    api::BDDCircuitExecute1WTo1W,
    circuits,
    encoding::UnsignedInteger,
    layouts::{FheUint, FheUintPrepared},
};
use poulpy_core::layouts::{GGSWInfos, GLWEInfos, GLWEToBackendMut, GetAutomorphismKey};
use poulpy_hal::layouts::{Backend, ScratchArena};

macro_rules! define_bdd_1w_to_1w_trait {
    ($(#[$meta:meta])* $vis:vis $trait_name:ident, $method_name:ident) => {
        paste::paste! {
            $(#[$meta])*
            ///
            /// Writes a canonical packed result with no noise estimate. The input is unchanged.
            ///
            /// # Panics
            /// See [`BDDCircuitExecute1WTo1W`] for degree and scratch checks.
            $vis trait $trait_name<T: UnsignedInteger, BE: Backend> {

                /// Evaluates the circuit with one worker.
                fn $method_name<M, H>(
                    &mut self,
                    module: &M,
                    a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                    key: &H,
                    scratch: &mut ScratchArena<'_, BE>,
                ) where
                    M: BDDCircuitExecute1WTo1W<BE>,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                    Self: GLWEToBackendMut<BE>;

                /// Evaluates the circuit with at most `threads` workers.
                fn [<$method_name _multi_thread>]<M, H>(
                    &mut self,
                    module: &M,
                    threads: usize,
                    a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                    key: &H,
                    scratch: &mut ScratchArena<'_, BE>,
                ) where
                    M: BDDCircuitExecute1WTo1W<BE>,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                    Self: GLWEToBackendMut<BE>;

                /// Scratch for serial evaluation, including repacking.
                fn [<$method_name _tmp_bytes>]<M, R, A, H>(&self, module: &M, res_infos: &R, a_infos: &A, key: &H) -> usize
                where
                    M: BDDCircuitExecute1WTo1W<BE>,
                    R: GLWEInfos,
                    A: GGSWInfos,
                    H: GetAutomorphismKey<BE>;

                /// Scratch for parallel evaluation, including repacking.
                fn [<$method_name _multi_thread_tmp_bytes>]<M, R, A, H>(&self, module: &M, threads: usize, res_infos: &R, a_infos: &A, key: &H) -> usize
                where
                    M: BDDCircuitExecute1WTo1W<BE>,
                    R: GLWEInfos,
                    A: GGSWInfos,
                    H: GetAutomorphismKey<BE>;
            }
        }
        impl_bdd_widths!(impl_bdd_1w_to_1w_trait, $trait_name, $method_name);
    };
}

macro_rules! impl_bdd_1w_to_1w_trait {
    ($trait_name:ident, $method_name:ident, $ty:ty, $output_circuits:path) => {
        paste::paste! {
            impl<BE: Backend<ZnxWord = i64>> $trait_name<$ty, BE> for FheUint<BE::OwnedBuf, $ty, BE::ZnxWord> {

                fn $method_name<M, H>(
                    &mut self,
                    module: &M,
                    a: &FheUintPrepared<BE::OwnedBuf, $ty, BE>,
                    key: &H,
                    scratch: &mut ScratchArena<'_, BE>,
                ) where
                    M: BDDCircuitExecute1WTo1W<BE>,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                {
                    module.bdd_circuit_execute_1w_to_1w(self, a, &$output_circuits, key, scratch)
                }

                fn [<$method_name _multi_thread>]<M, H>(
                    &mut self,
                    module: &M,
                    threads: usize,
                    a: &FheUintPrepared<BE::OwnedBuf, $ty, BE>,
                    key: &H,
                    scratch: &mut ScratchArena<'_, BE>,
                ) where
                    M: BDDCircuitExecute1WTo1W<BE>,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                {
                    module.bdd_circuit_execute_1w_to_1w_multi_thread(threads, self, a, &$output_circuits, key, scratch)
                }

                fn [<$method_name _tmp_bytes>]<M, R, A, H>(&self, module: &M, res_infos: &R, a_infos: &A, key: &H) -> usize
                where
                    M: BDDCircuitExecute1WTo1W<BE>,
                    R: GLWEInfos,
                    A: GGSWInfos,
                    H: GetAutomorphismKey<BE>,
                {
                    module.bdd_circuit_execute_1w_to_1w_tmp_bytes::<_, $ty, _, _, _>(
                        res_infos, a_infos, &$output_circuits, key,
                    )
                }

                fn [<$method_name _multi_thread_tmp_bytes>]<M, R, A, H>(&self, module: &M, threads: usize, res_infos: &R, a_infos: &A, key: &H) -> usize
                where
                    M: BDDCircuitExecute1WTo1W<BE>,
                    R: GLWEInfos,
                    A: GGSWInfos,
                    H: GetAutomorphismKey<BE>,
                {
                    module.bdd_circuit_execute_1w_to_1w_multi_thread_tmp_bytes::<_, $ty, _, _, _>(
                        threads, res_infos, a_infos, &$output_circuits, key,
                    )
                }
            }
        }
    };
}
define_bdd_1w_to_1w_trait!(
    /// Homomorphic identity function (`out = a`).
    ///
    /// Evaluates the identity circuit on the prepared bits of `a` and packs them into a [`FheUint`].
    pub FheUintIdentity, identity);
define_bdd_1w_to_1w_trait!(
    /// Complements every bit of `a`.
    pub FheUintNot, not);
define_bdd_1w_to_1w_trait!(
    /// Computes the wrapping two’s complement negation of `a`.
    pub FheUintNeg, neg);
