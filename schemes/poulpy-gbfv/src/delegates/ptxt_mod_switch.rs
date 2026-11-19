use anyhow::Result;
use poulpy_core::layouts::{GLWEInfos, GLWEToBackendMut};
use poulpy_hal::layouts::Module;

use crate::{
    api::GBFVPtxtModSwitchOps,
    layouts::{GBFVBootstrappingModuli, GBFVBootstrappingModulus, SetGBFVInfos},
    oep::GBFVPtxtModSwitchImpl,
};

impl<BE: GBFVPtxtModSwitchImpl> GBFVPtxtModSwitchOps<BE> for Module<BE> {
    fn gbfv_switch_ptxt_mod_assign<D>(
        &self,
        dst: &mut D,
        moduli: &GBFVBootstrappingModuli<BE>,
        target: GBFVBootstrappingModulus,
    ) -> Result<()>
    where
        D: GLWEToBackendMut<BE> + GLWEInfos + SetGBFVInfos,
    {
        BE::gbfv_switch_ptxt_mod_assign(self, dst, moduli, target)
    }
}
