//! The host setup of bootstrapping: its constants, the factorized SlotToCoeff and CoeffToSlot
//! maps, the digit removal and lookup table polynomials, and the calibration of the precision
//! schedule.

mod calibration;
pub mod constants;
pub mod eval_map;
pub mod polynomial;

pub use calibration::{GBFVBootstrappingCalibration, GBFVCalibratedLevels};
