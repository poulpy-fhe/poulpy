pub use crate::api::BDDCircuitExecute2WTo1W;

use poulpy_core::layouts::{GGSWInfos, GLWEInfos, GLWEToBackendMut, GetAutomorphismKey};
use poulpy_hal::layouts::{Backend, ScratchArena};

use crate::bdd_arithmetic::{FheUint, FheUintPrepared, UnsignedInteger, circuits};
use poulpy_core::GLWEBytesOf;

macro_rules! define_bdd_2w_to_1w_trait {
    ($(#[$meta:meta])* $vis:vis $trait_name:ident, $method_name:ident) => {
        paste::paste! {
            $(#[$meta])*
            ///
            /// Pass both input layouts to the scratch query as described by [`BDDCircuitExecute2WTo1W`].
            $vis trait $trait_name<T: UnsignedInteger, BE: Backend> {

                /// Single-threaded version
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

                /// Multithreaded version – same vis, method_name + "_multi_thread"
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
    };
}

macro_rules! impl_bdd_2w_to_1w_trait {
    ($trait_name:ident, $method_name:ident, $ty:ty, $circuit_ty:ty, $output_circuits:path) => {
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
                    module.bdd_circuit_execute_2w_to_1w(self, a, b, &$output_circuits, key, scratch)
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
                    module.bdd_circuit_execute_2w_to_1w_multi_thread(threads, self, a, b, &$output_circuits, key, scratch)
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
                        &$output_circuits,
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
                        &$output_circuits,
                        key,
                    )
                }
            }
        }
    };
}

define_bdd_2w_to_1w_trait!(
    /// Homomorphic addition (`out = a + b`).
    pub FheUintAdd, add);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic subtraction (`out = a - b`).
    pub FheUintSub, sub);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic logical left shift (`out = a << b`).
    pub FheUintSll, sll);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic arithmetic right shift (`out = a >> b`, sign-extending).
    pub FheUintSra, sra);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic logical right shift (`out = a >> b`, zero-extending).
    pub FheUintSrl, srl);
define_bdd_2w_to_1w_trait!(
    /// Homomorphic signed less-than comparison (`out = (a as signed) < (b as signed)`).
    ///
    /// The result is `1` (all-bits-set in the packed-GLWE encoding) when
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

impl_bdd_2w_to_1w_trait!(
    FheUintAdd,
    add,
    u32,
    circuits::u32::add_codegen::AnyBitCircuit,
    circuits::u32::add_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintSub,
    sub,
    u32,
    circuits::u32::sub_codegen::AnyBitCircuit,
    circuits::u32::sub_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintSll,
    sll,
    u32,
    circuits::u32::sll_codegen::AnyBitCircuit,
    circuits::u32::sll_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintSra,
    sra,
    u32,
    circuits::u32::sra_codegen::AnyBitCircuit,
    circuits::u32::sra_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintSrl,
    srl,
    u32,
    circuits::u32::srl_codegen::AnyBitCircuit,
    circuits::u32::srl_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintSlt,
    slt,
    u32,
    circuits::u32::slt_codegen::AnyBitCircuit,
    circuits::u32::slt_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintSltu,
    sltu,
    u32,
    circuits::u32::sltu_codegen::AnyBitCircuit,
    circuits::u32::sltu_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintAnd,
    and,
    u32,
    circuits::u32::and_codegen::AnyBitCircuit,
    circuits::u32::and_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintOr,
    or,
    u32,
    circuits::u32::or_codegen::AnyBitCircuit,
    circuits::u32::or_codegen::OUTPUT_CIRCUITS
);

impl_bdd_2w_to_1w_trait!(
    FheUintXor,
    xor,
    u32,
    circuits::u32::xor_codegen::AnyBitCircuit,
    circuits::u32::xor_codegen::OUTPUT_CIRCUITS
);
