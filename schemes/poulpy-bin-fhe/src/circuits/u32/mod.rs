use super::{Circuit, Output, Permutation, Table, decode, node_count, patterns, permute, shift_inputs};

mod add_codegen;
mod and_codegen;
mod identity_codegen;
mod or_codegen;
mod sll_codegen;
mod slt_codegen;
mod sltu_codegen;
mod sra_codegen;
mod srl_codegen;
mod sub_codegen;
mod xor_codegen;

pub(crate) use add_codegen::OUTPUT_CIRCUITS as ADD;
pub(crate) use and_codegen::OUTPUT_CIRCUITS as AND;
pub(crate) use identity_codegen::OUTPUT_CIRCUITS as IDENTITY;
pub(crate) use or_codegen::OUTPUT_CIRCUITS as OR;
pub(crate) use sll_codegen::OUTPUT_CIRCUITS as SLL;
pub(crate) use slt_codegen::OUTPUT_CIRCUITS as SLT;
pub(crate) use sltu_codegen::OUTPUT_CIRCUITS as SLTU;
pub(crate) use sra_codegen::OUTPUT_CIRCUITS as SRA;
pub(crate) use srl_codegen::OUTPUT_CIRCUITS as SRL;
pub(crate) use sub_codegen::OUTPUT_CIRCUITS as SUB;
pub(crate) use xor_codegen::OUTPUT_CIRCUITS as XOR;

const W: usize = 32;
// The 32-bit shifts use the opposite selector order from rotations.
const SEED: &[u8] = include_bytes!("rotr.bin");
table!(ROTATION, shift_inputs(W), 1, node_count(SEED), decode(SEED, W));
common!(ROTATION);
