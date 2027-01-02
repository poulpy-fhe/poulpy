use crate::{
    kernels::{noise::add_noise_portable, znx::znx_fill_uniform_words_portable},
    layouts::{Backend, HostDataMut, Module, Ring, VecZnxBackendMut, ZnxViewMut},
    source::Source,
};
use poulpy_hal::{prng::PRNG, sampling::Noise, source::PrivateSeed};
use rand::Rng;

/// Overwrites column `res_col` of `res` with digits of precision `k` at radix `base2k` drawn from `source`, and zeroes
/// its limbs past `k`.
///
/// The caller has passed the arguments through [`check_fill_uniform`](poulpy_hal::sampling::check_fill_uniform).
pub fn vec_znx_fill_uniform_portable<'r, BE, Rg: Ring>(
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'r, BE, Rg>,
    res_col: usize,
    source: &mut Source,
) where
    BE: Backend<ZnxWord = i64>,
    BE::BufMut<'r>: HostDataMut,
{
    vec_znx_fill_uniform_words_portable(base2k, k, res, res_col, || source.next_u64());
}

/// Shares the digit loop between a caller-owned source and a concrete stream on the stack.
pub(crate) fn vec_znx_fill_uniform_words_portable(
    base2k: usize,
    k: usize,
    res: &mut impl ZnxViewMut<Scalar = i64>,
    res_col: usize,
    mut next: impl FnMut() -> u64,
) {
    let size = k.div_ceil(base2k);

    for j in 0..size {
        znx_fill_uniform_words_portable(base2k, res.at_mut(res_col, j), &mut next)
    }

    let rem = k % base2k;
    if rem != 0 {
        let mask = (!0i64) << (base2k - rem);
        res.at_mut(res_col, size - 1).iter_mut().for_each(|value| *value &= mask);
    }

    for j in size..res.size() {
        res.at_mut(res_col, j).fill(0);
    }
}

/// Refuses through [`Noise::check_add`] before any write, then adds the draw of [`add_noise_portable`].
pub fn vec_znx_add_noise_portable<'r, P: PRNG, BE, Rg: Ring>(
    module: &Module<BE>,
    base2k: usize,
    k: usize,
    res: &mut VecZnxBackendMut<'r, BE, Rg>,
    res_col: usize,
    noise: Noise,
    seed: &PrivateSeed,
) where
    BE: Backend<ZnxWord = i64>,
    BE::BufMut<'r>: HostDataMut,
{
    noise.check_add(module.n(), 1, base2k, k, res, res_col);
    add_noise_portable::<P, _>(base2k, k, res, res_col, noise, seed);
}
