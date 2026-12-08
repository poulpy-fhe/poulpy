//! Noise-variance estimation for parameter selection.
//!
//! This module provides closed-form noise formulas for the core
//! homomorphic operations (external product, key-switching, etc.).
//! These functions are intended for parameter-set design and
//! noise-budget analysis, not for runtime use.
//!
//! Most helper functions are `pub(crate)`.
//!
//! Notation, shared by every formula below:
//!
//! ```text
//! n      ring degree
//! B      gadget digit width in bits, k_digit
//! d      digits consumed, min(dnum, ceil(k_in/B))
//! k      key precision, dnum*B + k_aux
//! k_in   operand precision
//! s      secret, Var(s_j) = var_xs per coefficient
//! ```
//!
//! Variances are torus variances. Errors of a ciphertext of precision `k` are
//! stated at coefficient scale, i.e. carry a factor `2^{-2k}`. Two facts are
//! used throughout: a product of independent degree-`n` polynomials satisfies
//! `Var((xy)_i) = n*Var(x)*Var(y)`, and independent contributions add.

pub(crate) mod gglwe;
pub(crate) mod ggsw;
pub(crate) mod glwe;

pub use crate::api::GGLWENoise;

use poulpy_hal::layouts::Ring;

use crate::layouts::{
    GGLWEInfos, GGLWELayout, GGSWInfos, GLWEInfos, GLWELayout, LWEInfos, TorusPrecision, prepared::gglwe_to_ggsw_key_entry_layout,
};

/// Noise model of a gadget key, blanket-implemented for every [`GGLWEInfos`].
///
/// `k_aux` makes the key's torus precision a property of its layout
/// (`k() = dnum * k_digit + k_aux`, see [`crate::layouts::key_k`]), so
/// the operations below take only the operands they are applied to and the
/// error variances, which are no property of a layout; everything else is read
/// off the key.
///
/// `var_xs_in` is the variance of the secret the operand is encrypted under,
/// `var_xs_out` the one of the secret the key is encrypted under.
pub(crate) trait GGLWENoiseModel: GGLWEInfos {
    /// `B = k_digit`.
    fn digit_bits(&self) -> usize {
        self.k_digit().as_usize()
    }

    /// `d = min(dnum, ceil(k_in / B))`.
    ///
    /// The decomposition consumes whole digits until the operand's precision is
    /// exhausted, and stops at the key's last row.
    fn digits<A: LWEInfos + ?Sized>(&self, input: &A) -> f64 {
        input.k().as_usize().div_ceil(self.digit_bits()).min(self.dnum().as_usize()) as f64
    }

    /// `Var(a_i) = 2^{2B} / 12`.
    ///
    /// A digit is signed with `|a_i| <= 2^{B-1}`, uniform over the `P = 2^B`
    /// two's-complement values of `[-2^{B-1}, 2^{B-1})`, and a discrete uniform
    /// over `P` values has variance `(P^2-1)/12`, taken here at `P^2/12`.
    fn var_digit(&self) -> f64 {
        let base: f64 = (self.digit_bits() as f64).exp2();
        base * base / 12f64
    }

    /// `Var(r) = 2^{-2dB} / 12` if `dB < k_in`, else `0`.
    ///
    /// Writing `a = sum_{i<d} a_i * 2^{-(i+1)B} + r`, the digits reproduce `a`
    /// down to `2^{-dB}` and leave `r` uniform of width `2^{-dB}`, hence the
    /// same `width^2/12`. Once `dB >= k_in` the operand holds no bits below the
    /// cover, so `r = 0`. What a dropped component then costs depends on what it
    /// would have been multiplied by, so each operation weights `Var(r)` itself.
    fn var_residue<A: LWEInfos + ?Sized>(&self, input: &A) -> f64 {
        let cover: usize = self.digits(input) as usize * self.digit_bits();
        if cover >= input.k().as_usize() {
            0f64
        } else {
            (-2.0 * cover as f64).exp2() / 12f64
        }
    }

    /// `Var = rank_in * n * d * Var(a_i) * (Var(e_body) + var_xs_out * Var(e_mask)) * 2^{-2k}`,
    /// the key's own error as one gadget product injects it.
    ///
    /// Each of the `rank_in` decomposed components is spent on `d` independent
    /// digits, each meeting one key row through a ring product (hence `n`). A row
    /// carries `e_body + s_out * e_mask` as decryption sees it, so its mask-side
    /// error is weighted by the secret the **key** is encrypted under.
    fn var_key_error<A: LWEInfos + ?Sized>(
        &self,
        input: &A,
        var_xs_out: f64,
        var_key_err_body: f64,
        var_key_err_mask: f64,
    ) -> f64 {
        (self.rank_in().as_usize() as f64)
            * (self.n().as_usize() as f64)
            * self.digits(input)
            * self.var_digit()
            * (var_key_err_body + var_xs_out * var_key_err_mask)
            * var_scale(self)
    }

    /// `Var = Var(e_in) * 2^{-2k_in} + Var_key + rank_in * n * var_xs_in * Var(r) + Var(round)`.
    ///
    /// A key-switch rewrites `sum_j a_j * s_in,j` and leaves the body untouched,
    /// so the operand's phase error carries over unchanged. Past the key error
    /// of [`Self::var_key_error`], every mask the gadget truncates loses
    /// `r_j * s_in,j` from the phase, a ring product against the **source**
    /// secret. Canonicalization adds at most half an output ulp per component.
    #[allow(clippy::too_many_arguments)]
    fn var_noise_keyswitch<R: GLWEInfos, A: GLWEInfos>(
        &self,
        res: &R,
        input: &A,
        var_xs_in: f64,
        var_xs_out: f64,
        var_in_err: f64,
        var_key_err_body: f64,
        var_key_err_mask: f64,
    ) -> f64 {
        var_in_err * var_scale(input)
            + self.var_key_error(input, var_xs_out, var_key_err_body, var_key_err_mask)
            + (self.rank_in().as_usize() as f64) * (self.n().as_usize() as f64) * var_xs_in * self.var_residue(input)
            + var_canonicalization(
                res.k().as_usize(),
                res.base2k().as_usize(),
                res.n().as_usize(),
                res.rank().as_usize(),
                var_xs_out,
            )
    }

    /// `log2 sqrt(Var)` of [`Self::var_noise_keyswitch`].
    #[allow(clippy::too_many_arguments)]
    fn log2_std_noise_keyswitch<R: GLWEInfos, A: GLWEInfos>(
        &self,
        res: &R,
        input: &A,
        var_xs_in: f64,
        var_xs_out: f64,
        var_in_err: f64,
        var_key_err_body: f64,
        var_key_err_mask: f64,
    ) -> f64 {
        log2_std(self.var_noise_keyswitch(
            res,
            input,
            var_xs_in,
            var_xs_out,
            var_in_err,
            var_key_err_body,
            var_key_err_mask,
        ))
    }

    /// `log2 sqrt(Var)` of the `col`-th column of a GGSW key-switched (or
    /// automorphed) from `input` into `res` with `self`, then expanded with
    /// `tsk`:
    ///
    /// ```text
    /// col = 0: Var_ks
    /// col > 0: n * var_xs_out * Var_ks + Var_key(tsk) + rank * n^2 * var_xs_out^2 * Var(r_tsk)
    /// ```
    ///
    /// Column `0` is the key-switch of the row. Column `col` is rebuilt as
    /// `sum_j a_j * tsk_j` with the row's body re-inserted, undecomposed, in
    /// slot `col`, so decryption multiplies the whole row phase by `s_out,col`:
    /// one ring product over `Var_ks`, and the tensor key's own error enters
    /// unscaled next to it. Only the `rank` masks meet the gadget, and a residue
    /// there is lost against `s_j * s_col`, of variance `n * var_xs_out^2`. The
    /// operand of that second product is the key-switched row, hence `res`.
    /// This branch runs up to ~0.2 bits under the measurement, the square
    /// `s_col^2` carrying a mean a variance model ignores.
    #[allow(clippy::too_many_arguments)]
    fn log2_std_noise_ggsw_keyswitch<T: GGLWEInfos, A: GLWEInfos, B: GLWEInfos>(
        &self,
        tsk: &T,
        col: usize,
        input: &A,
        res: &B,
        var_xs_in: f64,
        var_xs_out: f64,
        var_in_err: f64,
        var_key_err_body: f64,
        var_key_err_mask: f64,
    ) -> f64 {
        let noise: f64 = self.var_noise_keyswitch(
            res,
            input,
            var_xs_in,
            var_xs_out,
            var_in_err,
            var_key_err_body,
            var_key_err_mask,
        );

        if col == 0 {
            return log2_std(noise);
        }

        // `tsk` may be the tensor key layout or the prepared key: each column meets one key of the prepared form.
        let tsk: &GGLWELayout = &gglwe_to_ggsw_key_entry_layout(tsk);
        let n: f64 = tsk.n().as_usize() as f64;
        let rank: f64 = tsk.rank_out().as_usize() as f64;
        // sum_j Var(s_j * s_col) over the rank masks: (rank-1) off-diagonal at
        // n*var_xs^2, and the j = col square at twice that.
        let var_s_x_s_col: f64 = (rank + 1.0) * n * var_xs_out * var_xs_out;

        log2_std(
            n * var_xs_out * noise
                + tsk.var_key_error(res, var_xs_out, var_key_err_body, var_key_err_mask)
                + n * var_s_x_s_col * tsk.var_residue(res)
                + var_canonicalization(
                    res.k().as_usize(),
                    res.base2k().as_usize(),
                    res.n().as_usize(),
                    res.rank().as_usize(),
                    var_xs_out,
                ),
        )
    }
}

impl<T: GGLWEInfos + ?Sized> GGLWENoiseModel for T {}

/// Noise model of a GGSW, blanket-implemented for every [`GGSWInfos`].
pub(crate) trait GGSWNoiseModel: GGSWInfos {
    /// The GGSW seen as a gadget key: an external product decomposes all
    /// `rank + 1` components of the GLWE operand, so the equivalent key has
    /// `rank_in = rank + 1`.
    fn as_gadget_key(&self) -> GGLWELayout {
        GGLWELayout {
            n: self.n(),
            base2k: self.base2k(),
            dnum: self.dnum(),
            k_aux: self.k_aux(),
            k_digit: self.k_digit(),
            k_offset: TorusPrecision(0),
            rank_in: self.rank() + 1,
            rank_out: self.rank(),
            stride: 1,
        }
    }

    /// `log2 sqrt(Var)` of a GLWE (x) GGSW external product, the GGSW encrypting
    /// a message of variance `var_msg`:
    ///
    /// ```text
    /// fold = 1 + rank * n * var_xs
    /// Var  = Var_key + n * var_msg * fold * Var(r)
    ///                + n * var_msg * (Var(e_body) + rank * n * var_xs * Var(e_mask)) * 2^{-2k_in}
    ///                + Var(round)
    /// ```
    ///
    /// The product is `(ct - r) * m` for `r` the residues the gadget drops, so
    /// the phase misses `m * (r_body - sum_j r_j * s_j)`: a dropped component
    /// rides the message through a ring product, the masks folding once more
    /// against the secret, which is the `fold` factor. A zero message therefore
    /// costs nothing. The operand's own error travels the same route, hence the
    /// identical weighting.
    #[allow(clippy::too_many_arguments)]
    fn log2_std_noise_external_product<R: GLWEInfos, A: GLWEInfos>(
        &self,
        res: &R,
        input: &A,
        var_xs: f64,
        var_msg: f64,
        var_in_err_body: f64,
        var_in_err_mask: f64,
        var_key_err_body: f64,
        var_key_err_mask: f64,
    ) -> f64 {
        let key: GGLWELayout = self.as_gadget_key();
        let n: f64 = self.n().as_usize() as f64;
        let rank: f64 = self.rank().as_usize() as f64;
        let fold: f64 = 1.0 + rank * n * var_xs;

        let mut noise: f64 = key.var_key_error(input, var_xs, var_key_err_body, var_key_err_mask);
        noise += n * var_msg * fold * key.var_residue(input);
        noise += n * var_msg * (var_in_err_body + rank * n * var_xs * var_in_err_mask) * var_scale(input);
        noise += var_canonicalization(
            res.k().as_usize(),
            res.base2k().as_usize(),
            res.n().as_usize(),
            res.rank().as_usize(),
            var_xs,
        );
        log2_std(noise)
    }
}

impl<T: GGSWInfos + ?Sized> GGSWNoiseModel for T {}

/// `2^{-2k}`, the torus scale the operand's error sits at.
fn var_scale<A: LWEInfos + ?Sized>(operand: &A) -> f64 {
    (-2.0 * operand.k().as_usize() as f64).exp2()
}

fn var_canonicalization(k: usize, base2k: usize, n: usize, rank: usize, var_xs: f64) -> f64 {
    var_canonicalization_with_fold(k, base2k, 1.0 + rank as f64 * n as f64 * var_xs)
}

fn var_canonicalization_with_fold(k: usize, base2k: usize, fold: f64) -> f64 {
    if k.is_multiple_of(base2k) {
        0.0
    } else {
        fold * (-2.0 * k as f64).exp2() / 4.0
    }
}

/// Rounding of a value normalized at `k` from a wider one, folded by `fold`: uniform over an ulp at every width.
fn var_rounding(k: usize, fold: f64) -> f64 {
    fold * (-2.0 * k as f64).exp2() / 12.0
}

/// `log2 sqrt(Var)`, clamped to the largest representable noise
/// (`[-2^{-1}, 2^{-1}]`).
fn log2_std(var: f64) -> f64 {
    var.sqrt().log2().min(-1.0)
}

/// `Var(<s (x) s, e>) / Var(e) = 1 + rank * n * var_xs + (rank(rank+3)/2) * n * (n * var_xs^2)`.
///
/// The tensor key of a rank-`r` secret holds one constant component, `r` linear
/// ones `s_i`, and the quadratic products (see
/// [`Distribution`](crate::dist::Distribution)): `r` diagonal `s_i^2`, whose
/// coefficients pair `s_a s_b` twice and so reach `2 * n * var_xs^2`, and
/// `r(r-1)/2` off-diagonal `s_i s_j` at `n * var_xs^2`. Each component meets an
/// independent error through a ring product, contributing `n * Var(component)`.
/// Collecting the quadratic ones gives `2r + r(r-1)/2 = r(r+3)/2` times
/// `n * var_xs^2`.
pub(crate) fn var_tensor_key(n: f64, rank: f64, var_xs: f64) -> f64 {
    let var_si_x_sj: f64 = n * var_xs * var_xs;
    1.0 + rank * n * var_xs + 0.5 * rank * (rank + 3.0) * n * var_si_x_sj
}

/// `Var = (Var(e_a) + Var(e_b)) * var_tensor_key * 2^{2*cnv_offset}
///       + Var(round_tensor)`, the decryption error of a GLWE tensor product at
/// the output scale.
///
/// Each tensor component carries both operands' errors, and decryption folds
/// the components against `s (x) s`, which amplifies by [`var_tensor_key`]. The
/// product is rescaled by `cnv_offset` dropped low bits, lifting everything
/// below it by `2^{cnv_offset}`.
///
/// The tensor-output canonical round is folded against `s (x) s` and vanishes
/// when the output precision is limb-aligned. The rounding of the product at
/// the tensor's last limb, which the guard limbs of its convolution window keep
/// within an ulp, is left out: under the operands' term at any `cnv_offset`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn var_noise_glwe_tensor(
    n: f64,
    rank: f64,
    var_xs: f64,
    var_e_a: f64,
    var_e_b: f64,
    cnv_offset: usize,
    k_out: usize,
    base2k_out: usize,
) -> f64 {
    var_noise_glwe_tensor_operands(n, rank, var_xs, var_e_a, var_e_b, cnv_offset)
        + var_canonicalization_with_fold(k_out, base2k_out, var_tensor_key(n, rank, var_xs))
}

/// `(Var(e_a) + Var(e_b)) * var_tensor_key * 2^{2*cnv_offset}`, the operands' errors in a tensor product at the
/// output scale, without its rounding.
pub(crate) fn var_noise_glwe_tensor_operands(
    n: f64,
    rank: f64,
    var_xs: f64,
    var_e_a: f64,
    var_e_b: f64,
    cnv_offset: usize,
) -> f64 {
    (var_e_a + var_e_b) * var_tensor_key(n, rank, var_xs) * ((2 * cnv_offset) as f64).exp2()
}

/// Slack, in bits of standard deviation, between a measured or alternative noise and the model it is held to.
///
/// Realised noise varies with the secret draw: a factor of four above the model's standard deviation, two bits on
/// the log2 scale.
pub(crate) const TENSOR_NOISE_MARGIN: f64 = 2.0;

/// `Var_key + w * (2 * w * var_xs^2) * Var(r)`, what relinearizing `d2`, the `s^2` column of a rank-1 tensor of
/// precision `d2_k`, adds: the key error of [`GGLWENoiseModel::var_key_error`], and the residue the gadget drops
/// below its cover, lost against `s^2`, whose coefficients have variance `2 * w * var_xs^2`. `w` is the ring's product
/// weight, `Rg::product_moments(n).weight`, in place of the negacyclic `n` of the key error too.
pub(crate) fn var_noise_relinearize_d2<K: GGLWEInfos, Rg: Ring>(
    tsk: &K,
    d2_k: usize,
    var_xs: f64,
    var_key_err_body: f64,
    var_key_err_mask: f64,
) -> f64 {
    let d2 = GLWELayout {
        n: tsk.n(),
        base2k: tsk.base2k(),
        k: TorusPrecision(d2_k as u32),
        rank: tsk.rank_out(),
    };
    let n: f64 = tsk.n().as_usize() as f64;
    let w: f64 = Rg::product_moments(tsk.n().as_usize()).weight;
    w / n * tsk.var_key_error(&d2, var_xs, var_key_err_body, var_key_err_mask)
        + w * (2.0 * w * var_xs * var_xs) * tsk.var_residue(&d2)
}

/// `(one_pass, two_step)` variances of a rank-1 product relinearized against `tsk` at `res_k`:
///
/// ```text
/// shared   = var_operands + (1 + n * var_xs) * Var(round_res)
/// two_step = shared + var_tensor_key * Var(round_tensor) + Var_relin(tensor_k)
/// one_pass = shared + 2^{2*lo} * (Var(round_d2) + Var_relin(d2_k))
/// ```
///
/// The two-step path normalizes the tensor at `tensor_k` before relinearizing `d2`, without rounding when
/// `tensor_exact`, a tensor holding the product whole. The one-pass path relinearizes `d2` as the convolution leaves
/// it, `d2_k` bits wide and `lo = cnv_offset mod base2k` bits under the result, which lifts its relinearization by
/// `2^lo`. Rounding `d2` to its `d2_k` bits loses an ulp of it against `s^2`, whose coefficients have variance
/// `2 * w * var_xs^2`, under the same lift, without rounding when `d2_exact`, a `d2` holding the product whole.
/// `var_operands` is the operands' term of [`var_noise_glwe_tensor_operands`], or what the caller knows of the
/// product's own noise. Ring products weigh `Rg::product_moments(n).weight` in place of `n`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn var_noise_glwe_mul_relinearize<K: GGLWEInfos, Rg: Ring>(
    tsk: &K,
    var_xs: f64,
    var_key_err_body: f64,
    var_key_err_mask: f64,
    var_operands: f64,
    lo: usize,
    tensor_k: usize,
    tensor_exact: bool,
    d2_k: usize,
    d2_exact: bool,
    res_k: usize,
) -> (f64, f64) {
    let w: f64 = Rg::product_moments(tsk.n().as_usize()).weight;
    let shared: f64 = var_operands + var_rounding(res_k, 1.0 + w * var_xs);
    let round_tensor = if tensor_exact {
        0.0
    } else {
        var_rounding(tensor_k, var_tensor_key(w, 1.0, var_xs))
    };
    let two_step: f64 =
        shared + round_tensor + var_noise_relinearize_d2::<_, Rg>(tsk, tensor_k, var_xs, var_key_err_body, var_key_err_mask);
    let round_d2: f64 = if d2_exact {
        0.0
    } else {
        var_rounding(d2_k, w * (2.0 * w * var_xs * var_xs))
    };
    let one_pass: f64 = shared
        + ((2 * lo) as f64).exp2()
            * (round_d2 + var_noise_relinearize_d2::<_, Rg>(tsk, d2_k, var_xs, var_key_err_body, var_key_err_mask));
    (one_pass, two_step)
}

/// Tensor-product noise plus the canonical round after relinearization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn log2_std_noise_glwe_tensor_relinearized(
    n: f64,
    rank: f64,
    var_xs: f64,
    sigma_a: f64,
    k_a: usize,
    sigma_b: f64,
    k_b: usize,
    cnv_offset: usize,
    tensor_k: usize,
    tensor_base2k: usize,
    res_k: usize,
    res_base2k: usize,
) -> f64 {
    let var_e = |sigma: f64, k: usize| {
        let s = sigma * (-(k as f64)).exp2();
        s * s
    };
    let var = var_noise_glwe_tensor(
        n,
        rank,
        var_xs,
        var_e(sigma_a, k_a),
        var_e(sigma_b, k_b),
        cnv_offset,
        tensor_k,
        tensor_base2k,
    ) + var_canonicalization_with_fold(res_k, res_base2k, 1.0 + rank * n * var_xs);
    log2_std(var)
}

/// `log2 sqrt(Var)` of [`var_noise_glwe_tensor`].
///
/// `sigma_a` / `sigma_b` are the operands' error standard deviations relative
/// to their torus precision `k_a` / `k_b`: an error placed at `k` with standard
/// deviation `sigma` has torus variance `(sigma * 2^{-k})^2`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn log2_std_noise_glwe_tensor(
    n: f64,
    rank: f64,
    var_xs: f64,
    sigma_a: f64,
    k_a: usize,
    sigma_b: f64,
    k_b: usize,
    cnv_offset: usize,
    k_out: usize,
    base2k_out: usize,
) -> f64 {
    let var_e = |sigma: f64, k: usize| {
        let s: f64 = sigma * (-(k as f64)).exp2();
        s * s
    };
    var_noise_glwe_tensor(
        n,
        rank,
        var_xs,
        var_e(sigma_a, k_a),
        var_e(sigma_b, k_b),
        cnv_offset,
        k_out,
        base2k_out,
    )
    .sqrt()
    .log2()
    .min(-1.0)
}

#[cfg(test)]
mod tests {
    use super::{var_canonicalization_with_fold, var_noise_glwe_tensor, var_tensor_key};

    #[test]
    fn canonical_rounding_terms_match_the_half_ulp_bound() {
        let (n, rank, var_xs) = (256.0, 2.0, 0.5);
        let tensor_fold = var_tensor_key(n, rank, var_xs);
        assert_eq!(var_canonicalization_with_fold(120, 30, tensor_fold), 0.0);
        assert_eq!(
            var_noise_glwe_tensor(n, rank, var_xs, 0.0, 0.0, 0, 121, 30),
            tensor_fold * (-242.0f64).exp2() / 4.0
        );
    }
}
