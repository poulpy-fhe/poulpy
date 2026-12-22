//! The maps of the wires of a chain, in the arithmetic of `poulpy-cpu-oracle`.

use poulpy_hal::{
    api::{VecZnxCIEmbed, VecZnxCITrace, VecZnxSwitchRing},
    layouts::{
        ConjugateInvariant, Module, Ring, Standard, VecZnxBackendMut, VecZnxBackendRef, VecZnxOwned, ZnxView,
        vec_znx_alloc_zeroed, vec_znx_backend_mut, vec_znx_backend_ref,
    },
};
use poulpy_vhe::{
    capture::ColumnMap,
    error::{Result, VHEError},
    layouts::CircuitValueLayout,
};

use crate::eval::{Arith, Column, named};

/// The image of `source`, a column of the ring of tag `ring`, under `map`, at the layout `to`, as [`ColumnMap`]
/// defines it. The kernels of `poulpy-hal` compute it on words that wrap, so a source whose image a word
/// cannot hold is [`VHEError::Rejected`] before it reaches them.
pub(super) fn mapped(
    module: &Module<Arith>,
    source: &Column,
    ring: u8,
    map: ColumnMap,
    to: CircuitValueLayout,
) -> Result<Column> {
    if !representable(source, map, to) {
        return Err(VHEError::Rejected);
    }
    Ok(match map {
        ColumnMap::Identity => source.clone(),
        ColumnMap::SwitchDegree if ring == Standard::WIRE_TAG => {
            image::<Standard, Standard>(source, to, |res, a| module.vec_znx_switch_ring(res, 0, a, 0))
        }
        ColumnMap::SwitchDegree => {
            image::<ConjugateInvariant, ConjugateInvariant>(source, to, |res, a| module.vec_znx_switch_ring(res, 0, a, 0))
        }
        ColumnMap::EmbedCI => image::<ConjugateInvariant, Standard>(source, to, |res, a| module.vec_znx_ci_embed(res, 0, a, 0)),
        ColumnMap::RelativeTrace => {
            image::<Standard, ConjugateInvariant>(source, to, |res, a| module.vec_znx_ci_trace(res, 0, a, 0))
        }
    })
}

/// Whether a word holds each coefficient of the image.
fn representable(source: &Column, map: ColumnMap, to: CircuitValueLayout) -> bool {
    (0..to.size.min(source.size())).all(|j| {
        let x = source.at(0, j);
        match map {
            ColumnMap::Identity | ColumnMap::SwitchDegree => true,
            ColumnMap::EmbedCI => !x[1..].contains(&i64::MIN),
            ColumnMap::RelativeTrace => {
                x[0].checked_mul(2).is_some() && (1..to.n).all(|i| x[i].checked_sub(x[x.len() - i]).is_some())
            }
        }
    })
}

fn image<From: Ring, To: Ring>(
    source: &Column,
    to: CircuitValueLayout,
    map: impl FnOnce(&mut VecZnxBackendMut<'_, Arith, To>, &VecZnxBackendRef<'_, Arith, From>),
) -> Column {
    let source: VecZnxOwned<i64, From> = named(source.clone());
    let mut res = vec_znx_alloc_zeroed::<Arith, To>(to.n, 1, to.size);
    map(
        &mut vec_znx_backend_mut::<Arith, To>(&mut res),
        &vec_znx_backend_ref::<Arith, From>(&source),
    );
    named(res)
}

#[cfg(test)]
mod tests {
    use poulpy_hal::layouts::ZnxViewMut;

    use super::*;

    const RINGS: [u8; 2] = [Standard::WIRE_TAG, ConjugateInvariant::WIRE_TAG];

    /// A column of the words of `limbs`, and its image under `map` from the ring of tag `ring` at degree `n` and `size` limbs.
    fn of(limbs: &[&[i64]], ring: u8, map: ColumnMap, (n, size): (usize, usize)) -> Result<Vec<Vec<i64>>> {
        let mut source = vec_znx_alloc_zeroed::<Arith, Standard>(limbs[0].len(), 1, limbs.len());
        for (j, limb) in limbs.iter().enumerate() {
            source.at_mut(0, j).copy_from_slice(limb);
        }
        let module = Module::<Arith>::new(16);
        let res = mapped(&module, &source, ring, map, CircuitValueLayout { n, size, base2k: 8 })?;
        Ok((0..size).map(|j| res.at(0, j).to_vec()).collect())
    }

    /// Each map is the one [`ColumnMap`] states, on words past the digits of the radix, limb by limb: a longer image ends
    /// in zero limbs, and a shorter one drops the last limbs of its source.
    #[test]
    fn test_mapped_images() {
        let ramp = |n: usize| (0..n).map(|i| 1000 + i as i64).collect::<Vec<_>>();
        let (short, long) = (ramp(8), ramp(16));
        for ring in RINGS {
            assert_eq!(of(&[&short], ring, ColumnMap::Identity, (8, 1)), Ok(vec![short.clone()]));
            let mut up = vec![0; 16];
            (0..8).for_each(|i| up[2 * i] = short[i]);
            assert_eq!(
                of(&[&short], ring, ColumnMap::SwitchDegree, (16, 2)),
                Ok(vec![up, vec![0; 16]])
            );
            let down = (0..8).map(|i| long[2 * i]).collect();
            assert_eq!(of(&[&long, &long], ring, ColumnMap::SwitchDegree, (8, 1)), Ok(vec![down]));
        }
        let embedded = |i: usize| match i {
            0..8 => short[i],
            8 => 0,
            _ => -short[16 - i],
        };
        let embedded = (0..16).map(embedded).collect();
        assert_eq!(of(&[&short], RINGS[1], ColumnMap::EmbedCI, (16, 1)), Ok(vec![embedded]));
        let trace = |i: usize| if i == 0 { 2 * long[0] } else { long[i] - long[16 - i] };
        let trace = (0..8).map(trace).collect();
        assert_eq!(of(&[&long], RINGS[0], ColumnMap::RelativeTrace, (8, 1)), Ok(vec![trace]));
    }

    #[test]
    fn test_mapped_overflow() {
        let word = |n: usize, at: &[(usize, i64)]| {
            let mut limb = vec![0; n];
            at.iter().for_each(|&(i, x)| limb[i] = x);
            limb
        };
        let embed = |i| of(&[&word(8, &[(i, i64::MIN)])], RINGS[1], ColumnMap::EmbedCI, (16, 1));
        assert!(embed(0).is_ok());
        assert_eq!(embed(1), Err(VHEError::Rejected));
        let trace = |at: &[(usize, i64)]| of(&[&word(16, at)], RINGS[0], ColumnMap::RelativeTrace, (8, 1));
        assert!(trace(&[(1, i64::MAX)]).is_ok());
        assert_eq!(trace(&[(0, i64::MAX)]), Err(VHEError::Rejected));
        assert_eq!(trace(&[(1, i64::MAX), (15, -1)]), Err(VHEError::Rejected));
        // A limb the image drops is not read.
        let zero = vec![0; 16];
        let past = word(16, &[(0, i64::MAX)]);
        assert!(of(&[&zero, &past], RINGS[0], ColumnMap::RelativeTrace, (8, 1)).is_ok());
    }
}
