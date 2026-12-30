use crate::{
    api::BDDCircuitExecute2WTo1W,
    circuits,
    encoding::UnsignedInteger,
    layouts::{FheUint, FheUintPrepared},
};
use poulpy_core::{
    GLWEBytesOf,
    layouts::{GGSWInfos, GLWEInfos, GLWEToBackendMut, GetAutomorphismKey},
};
use poulpy_hal::layouts::{Backend, ScratchArena};

macro_rules! define_bdd_2w_to_1w_trait {
    ($(#[$meta:meta])* $vis:vis $trait_name:ident, $method_name:ident) => {
        paste::paste! {
            $(#[$meta])*
            ///
            /// Pass both input layouts to the scratch query as described by [`BDDCircuitExecute2WTo1W`].
            $vis trait $trait_name<T: UnsignedInteger, BE: Backend> {

                /// Evaluates the circuit with one worker.
                fn $method_name<M, H>(
                    &mut self,
                    module: &M,
                    a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                    b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                    key: &H,
                    scratch: &mut ScratchArena<'_, BE>,
                ) where
                    M: GLWEBytesOf<BE> + BDDCircuitExecute2WTo1W<BE>,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                    Self: GLWEToBackendMut<BE>;

                /// Evaluates the circuit with at most `threads` workers.
                fn [<$method_name _multi_thread>]<M, H>(
                    &mut self,
                    module: &M,
                    threads: usize,
                    a: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                    b: &FheUintPrepared<BE::OwnedBuf, T, BE>,
                    key: &H,
                    scratch: &mut ScratchArena<'_, BE>,
                ) where
                    M: GLWEBytesOf<BE> + BDDCircuitExecute2WTo1W<BE>,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                    Self: GLWEToBackendMut<BE>;

                fn [<$method_name _tmp_bytes>]<M, R, A, B, H>(
                    &self,
                    module: &M,
                    res_infos: &R,
                    a_infos: &A,
                    b_infos: &B,
                    key: &H,
                ) -> usize
                where
                    M: GLWEBytesOf<BE> + BDDCircuitExecute2WTo1W<BE>,
                    R: GLWEInfos,
                    A: GGSWInfos,
                    B: GGSWInfos,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>;

                fn [<$method_name _multi_thread_tmp_bytes>]<M, R, A, B, H>(
                    &self,
                    module: &M,
                    threads: usize,
                    res_infos: &R,
                    a_infos: &A,
                    b_infos: &B,
                    key: &H,
                ) -> usize
                where
                    M: GLWEBytesOf<BE> + BDDCircuitExecute2WTo1W<BE>,
                    R: GLWEInfos,
                    A: GGSWInfos,
                    B: GGSWInfos,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>;
            }
        }
        impl_bdd_widths!(impl_bdd_2w_to_1w_trait, $trait_name, $method_name);
    };
}

macro_rules! bdd_2w_to_1w_circuit {
    ($circuit:path, sll) => {
        &circuits::ShiftCircuit::new(&$circuit, circuits::ShiftKind::LogicalLeft)
    };
    ($circuit:path, srl) => {
        &circuits::ShiftCircuit::new(&$circuit, circuits::ShiftKind::LogicalRight)
    };
    ($circuit:path, sra) => {
        &circuits::ShiftCircuit::new(&$circuit, circuits::ShiftKind::ArithmeticRight)
    };
    ($circuit:path, $operation:ident) => {
        &$circuit
    };
}

macro_rules! impl_bdd_2w_to_1w_trait {
    ($trait_name:ident, $method_name:ident, $ty:ty, $output_circuits:path) => {
        paste::paste! {
            impl<BE: Backend<ZnxWord = i64>> $trait_name<$ty, BE> for FheUint<BE::OwnedBuf, $ty, BE::ZnxWord> {

                fn $method_name<M, H>(
                    &mut self,
                    module: &M,
                    a: &FheUintPrepared<BE::OwnedBuf, $ty, BE>,
                    b: &FheUintPrepared<BE::OwnedBuf, $ty, BE>,
                    key: &H,
                    scratch: &mut ScratchArena<'_, BE>,
                ) where
                    M: GLWEBytesOf<BE> + BDDCircuitExecute2WTo1W<BE>,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                {
                    module.bdd_circuit_execute_2w_to_1w(self, a, b, bdd_2w_to_1w_circuit!($output_circuits, $method_name), key, scratch)
                }

                fn [<$method_name _multi_thread>]<M, H>(
                    &mut self,
                    module: &M,
                    threads: usize,
                    a: &FheUintPrepared<BE::OwnedBuf, $ty, BE>,
                    b: &FheUintPrepared<BE::OwnedBuf, $ty, BE>,
                    key: &H,
                    scratch: &mut ScratchArena<'_, BE>,
                ) where
                    M: GLWEBytesOf<BE> + BDDCircuitExecute2WTo1W<BE>,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                {
                    module.bdd_circuit_execute_2w_to_1w_multi_thread(threads, self, a, b, bdd_2w_to_1w_circuit!($output_circuits, $method_name), key, scratch)
                }

                fn [<$method_name _tmp_bytes>]<M, R, A, B, H>(
                    &self,
                    module: &M,
                    res_infos: &R,
                    a_infos: &A,
                    b_infos: &B,
                    key: &H,
                ) -> usize
                where
                    M: GLWEBytesOf<BE> + BDDCircuitExecute2WTo1W<BE>,
                    R: GLWEInfos,
                    A: GGSWInfos,
                    B: GGSWInfos,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                {
                    module.bdd_circuit_execute_2w_to_1w_tmp_bytes::<_, $ty, _, _, _, _>(
                        res_infos,
                        a_infos,
                        b_infos,
                        bdd_2w_to_1w_circuit!($output_circuits, $method_name),
                        key,
                    )
                }

                fn [<$method_name _multi_thread_tmp_bytes>]<M, R, A, B, H>(
                    &self,
                    module: &M,
                    threads: usize,
                    res_infos: &R,
                    a_infos: &A,
                    b_infos: &B,
                    key: &H,
                ) -> usize
                where
                    M: GLWEBytesOf<BE> + BDDCircuitExecute2WTo1W<BE>,
                    R: GLWEInfos,
                    A: GGSWInfos,
                    B: GGSWInfos,
                    H: GetAutomorphismKey<BE>,
                    BE: Backend<ZnxWord = i64>,
                {
                    module.bdd_circuit_execute_2w_to_1w_multi_thread_tmp_bytes::<_, $ty, _, _, _, _>(
                        threads,
                        res_infos,
                        a_infos,
                        b_infos,
                        bdd_2w_to_1w_circuit!($output_circuits, $method_name),
                        key,
                    )
                }
            }
        }
    };
}

define_bdd_2w_to_1w_trait!(
    /// Wrapping addition (`out = a + b`).
    pub FheUintAdd, add);
define_bdd_2w_to_1w_trait!(
    /// Wrapping subtraction (`out = a - b`).
    pub FheUintSub, sub);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic logical left shift (`out = a << b`).
    /// Only the low `log2(T::BITS)` bits of `b` select the shift.
    pub FheUintSll, sll);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic arithmetic right shift (`out = a >> b`, sign-extending).
    /// Only the low `log2(T::BITS)` bits of `b` select the shift.
    pub FheUintSra, sra);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic logical right shift (`out = a >> b`, zero-extending).
    /// Only the low `log2(T::BITS)` bits of `b` select the shift.
    pub FheUintSrl, srl);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic signed less-than comparison (`out = (a as signed) < (b as signed)`).
    ///
    /// The result is `1` when
    /// the signed interpretation of `a` is strictly less than that of `b`,
    /// and `0` otherwise.
    pub FheUintSlt, slt);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic unsigned less-than comparison (`out = a < b`).
    ///
    /// The result is `1` when the unsigned value of `a` is strictly less than
    /// that of `b`, and `0` otherwise.
    pub FheUintSltu, sltu);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic bitwise OR (`out = a | b`).
    pub FheUintOr, or);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic bitwise AND (`out = a & b`).
    pub FheUintAnd, and);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic bitwise XOR (`out = a ^ b`).
    pub FheUintXor, xor);
