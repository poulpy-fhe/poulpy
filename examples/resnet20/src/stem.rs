//! The first convolution, on an image the client encrypts in the coefficients: no SlotsToCoeffs runs before it, so no
//! factor tells the channels apart, and two rotations do. A rotation by a quarter of the slots is `X -> X^(1 ± n/2)`:
//! it multiplies the coefficients of index `r` modulo 4 by `(±J)^r`, `J = X^(n/2)`, and two of them are `X -> -X`. The
//! image holds a channel in the classes 0, 1 and 2, so the image and its two rotations give each class back, and the
//! convolution is three plaintext products.

use anyhow::{Result, anyhow, bail, ensure};
use poulpy_ckks::{
    CKKSModuleInfos, GLWEPlaintextMeta, Scale, SetCKKSInfos,
    api::{CKKSAddOps, CKKSEncodingHostOps, CKKSMulOps, CKKSRotateOps},
    layouts::CKKSPlaintextAlloc,
};
use poulpy_core::layouts::{GGLWEInfos, GetAutomorphismKey};
use poulpy_hal::layouts::{Module, ScratchArena, Standard};

use crate::{Ct, Params, Pt, ServerBackend, kernel::kernel_polynomials, model::Window, params::LOG_DELTA_W};

/// The classes of the coefficient indexes the rotations tell apart.
const CLASSES: usize = 4;

/// `p·X^(n/2)`.
fn times_j(p: &[f64]) -> Vec<f64> {
    let (low, high) = p.split_at(p.len() / 2);
    high.iter().map(|c| -c).chain(low.iter().copied()).collect()
}

/// The polynomials `[c, c_q, c_h]` with `c·x + c_q·q(x) + c_h·h(x) = k0·x_0 + k1·x_1 + k2·x_2` on every `x = x_0 + x_1 +
/// x_2`, `x_r` its coefficients of index `r` modulo 4: `q` multiplies `x_r` by `(sign·J)^r` and `h`, which is `q` twice,
/// by `(-1)^r`.
fn terms(k0: &[f64], k1: &[f64], k2: &[f64], sign: f64) -> [Vec<f64>; 3] {
    // `x_1 = (x - h)/2`, and `q` is `x_0 - x_2` once `sign·J·x_1` is taken off it.
    let even: Vec<f64> = k0.iter().zip(k2).map(|(a, b)| (a + b) / 4.0).collect();
    let odd: Vec<f64> = k0.iter().zip(k2).map(|(a, b)| (a - b) / 4.0).collect();
    let cross = times_j(&odd);
    let mix = |s: f64| -> Vec<f64> { (0..k0.len()).map(|i| even[i] + s * (k1[i] / 2.0 - sign * cross[i])).collect() };
    [mix(1.0), odd.iter().map(|c| 2.0 * c).collect(), mix(-1.0)]
}

/// The convolution of the image, evaluated on the image and on its rotations by a quarter and by half of the slots.
pub(crate) struct StemConv {
    /// The polynomials of the image and of the two rotations, in the order [`Self::apply`] reads them.
    terms: [Pt; 3],
    /// A quarter of the slots.
    quarter: i64,
}

impl StemConv {
    /// The convolution of window `window` from the image to the first stage, at scale `2^LOG_DELTA_W`: it consumes that
    /// many bits. `weights` is `[out][in][kernel][kernel]`, row-major.
    pub(crate) fn new(
        module: &Module<ServerBackend>,
        params: &Params,
        weights: &[f64],
        window: Window,
        scratch: &mut ScratchArena<'_, ServerBackend>,
    ) -> Result<Self> {
        let layouts = params.layouts();
        let kernels = kernel_polynomials(&layouts.image, &layouts.stages[0], weights, window, CLASSES)?;
        let [k0, k1, k2, k3] =
            <[Vec<f64>; CLASSES]>::try_from(kernels).map_err(|_| anyhow!("the image must tell four classes of indexes apart"))?;
        ensure!(
            k3.iter().all(|&c| c == 0.0),
            "the image must leave the indexes of class 3 empty"
        );
        let n = module.n() as i64;
        let quarter = n / 8;
        let sign = match module.ckks_galois_element::<Standard>(quarter).rem_euclid(2 * n) {
            g if g == 1 + n / 2 => 1.0,
            g if g == 1 + 3 * n / 2 => -1.0,
            g => bail!("a rotation by a quarter of the slots is X -> X^(1 ± n/2), not X -> X^{g}"),
        };
        let mut encode = |coeffs: Vec<f64>| -> Result<Pt> {
            // The sign and the integer bits of the largest coefficient, above the scale.
            let max = coeffs.iter().fold(1.0f64, |m, c| m.max(c.abs()));
            let k = LOG_DELTA_W + 1 + max.log2().ceil() as usize;
            let mut pt = module.ckks_plaintext_alloc(module.n().into(), params.preset().base2k().into(), k.into());
            pt.set_meta(GLWEPlaintextMeta {
                scale: Scale::Log(LOG_DELTA_W),
                ..params.activation_meta()
            });
            module.ckks_encode_coeffs_host_into(&mut pt, &coeffs, scratch)?;
            Ok(pt)
        };
        let [c, c_q, c_h] = terms(&k0, &k1, &k2, sign);
        Ok(Self {
            terms: [encode(c)?, encode(c_q)?, encode(c_h)?],
            quarter,
        })
    }

    /// Scratch of [`Self::apply`] into `res` on `image`, with a rotation key of layout `key`.
    pub(crate) fn apply_tmp_bytes<K>(&self, module: &Module<ServerBackend>, res: &Ct, image: &Ct, key: &K) -> usize
    where
        K: GGLWEInfos,
    {
        let rotate = <Module<ServerBackend> as CKKSRotateOps<ServerBackend>>::ckks_rotate_tmp_bytes(module, image, key);
        self.terms
            .iter()
            .map(|term| <Module<ServerBackend> as CKKSMulOps<ServerBackend>>::ckks_mul_pt_tmp_bytes(module, res, image, term))
            .fold(rotate, usize::max)
    }

    /// `res = conv(image)`, with the `k` of `image` at least `LOG_DELTA_W` above that of `res`, and `image` left rotated
    /// by half its slots. `term`, at the `k` of `res`, holds a product on its way to the sum.
    pub(crate) fn apply<H>(
        &self,
        module: &Module<ServerBackend>,
        res: &mut Ct,
        term: &mut Ct,
        image: &mut Ct,
        keys: &H,
        scratch: &mut ScratchArena<'_, ServerBackend>,
    ) -> Result<()>
    where
        H: GetAutomorphismKey<ServerBackend>,
    {
        let [c, rotated @ ..] = &self.terms;
        module.ckks_mul_pt_into(res, &*image, c, scratch)?;
        for c in rotated {
            module.ckks_rotate_assign(self.quarter, image, keys, scratch)?;
            module.ckks_mul_pt_into(term, &*image, c, scratch)?;
            module.ckks_add_assign(res, &*term, scratch)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use poulpy_hal::source::Source;

    use super::{CLASSES, terms};
    use crate::{
        kernel::kernel_polynomials,
        model::{Window, conv2d},
        params::Layouts,
    };

    const N: usize = 1 << 15;

    fn integers(len: usize, source: &mut Source) -> Vec<f64> {
        (0..len).map(|_| source.next_f64(-20.0, 20.0).floor()).collect()
    }

    /// `a·b` modulo `X^N + 1`, on sparse operands.
    fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
        let nonzero = |p: &[f64]| -> Vec<(usize, f64)> { p.iter().copied().enumerate().filter(|&(_, c)| c != 0.0).collect() };
        let (a, b) = (nonzero(a), nonzero(b));
        let mut res = vec![0.0; N];
        for &(i, x) in &a {
            for &(j, y) in &b {
                let (d, sign) = if i + j < N { (i + j, 1.0) } else { (i + j - N, -1.0) };
                res[d] += sign * x * y;
            }
        }
        res
    }

    /// `p(X^g)` modulo `X^N + 1`.
    fn automorphism(p: &[f64], g: usize) -> Vec<f64> {
        let mut res = vec![0.0; N];
        for (i, &x) in p.iter().enumerate() {
            let e = i * g % (2 * N);
            let (e, sign) = if e < N { (e, 1.0) } else { (e - N, -1.0) };
            res[e] += sign * x;
        }
        res
    }

    /// The three terms, on the image and on its two rotations, sum to the convolution, for both quarter rotations.
    #[test]
    fn the_terms_convolve_the_image() {
        let layouts = Layouts::new(N).unwrap();
        let (input, output) = (&layouts.image, &layouts.stages[0]);
        let window = Window {
            kernel: 3,
            stride: 1,
            padding: 1,
        };
        let mut source = Source::from_prng::<poulpy_cpu_portable::ChaCha8>([7; 32]);
        let tensor = integers(input.len(), &mut source);
        // Multiples of 4, so that every division of `terms` is exact.
        let weights: Vec<f64> = integers(output.channels() * input.channels() * 9, &mut source)
            .iter()
            .map(|w| 4.0 * w)
            .collect();
        let kernels = kernel_polynomials(input, output, &weights, window, CLASSES).unwrap();
        let x = input.pack(&tensor).unwrap();
        let want = conv2d(&tensor, &weights, input.height(), input.width(), input.row_stride(), window);

        for (g, sign) in [(1 + N / 2, 1.0), (1 + 3 * N / 2, -1.0)] {
            let [c, c_q, c_h] = terms(&kernels[0], &kernels[1], &kernels[2], sign);
            let q = automorphism(&x, g);
            let h = automorphism(&q, g);
            let res: Vec<f64> = (mul(&c, &x).iter().zip(mul(&c_q, &q)).zip(mul(&c_h, &h)))
                .map(|((a, b), c)| a + b + c)
                .collect();
            assert_eq!(output.unpack(&res).unwrap(), want);
        }
    }
}
