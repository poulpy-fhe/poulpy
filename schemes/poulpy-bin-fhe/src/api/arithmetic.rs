//! Integer circuits on prepared inputs and conditional selection between packed words.

macro_rules! impl_bdd_widths {
    ($implementation:ident, $trait_name:ident, $op:ident) => {
        impl_bdd_widths!($implementation, $trait_name, $op; u8, u16, u32, u64, u128);
    };
    ($implementation:ident, $trait_name:ident, $op:ident; $($ty:ident),+) => {
        paste::paste! {
            $($implementation!($trait_name, $op, $ty, circuits::$ty::[<$op _codegen>]::OUTPUT_CIRCUITS);)+
        }
    };
}

mod binary;
mod select;
mod staged;
mod unary;

pub use binary::*;
pub use select::*;
pub use staged::*;
pub use unary::*;
