use crate::{
    layouts::{Backend, ConjugateInvariant, Ring, ScalarZnxBackendMut, ScalarZnxBackendRef, Standard},
    sampling::Distribution,
    source::{PrivateSeed, Source},
};

/// Substitution `X -> X^k` on a column of a scalar vector.
///
/// ```text
/// op         scalar_znx_automorphism(k, res, res_col, a, a_col)
/// class      derived
/// mutation   out-of-place
/// definition res[res_col] = sigma_k(a[a_col,0]) in R_N; the other columns of res are untouched
/// domain     res, a: ScalarZnx of degree N; k odd
/// ensures    res[res_col] is the image of a[a_col] under X -> X^k; the other columns are untouched
/// fallback   default body: vec_znx_automorphism(k, res, res_col, a, a_col) with res and a read as one-limb VecZnx
/// override   allowed, scratch-free
/// test       test_scalar_znx_automorphism, test_scalar_znx_automorphism_derived
/// ```
pub trait ScalarZnxAutomorphism<B: Backend, Rg: Ring = Standard> {
    /// Writes the image of `a[a_col]` under `X -> X^k` into `res[res_col]`.
    fn scalar_znx_automorphism(
        &self,
        k: i64,
        res: &mut ScalarZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );

    /// Writes the automorphism `X -> X^k` of `cols` consecutive columns of `a` into `res`.
    ///
    /// ```text
    /// op         scalar_znx_automorphism_columns(cols, k, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition scalar_znx_automorphism(k, res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for scalar_znx_automorphism at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_automorphism_columns with res and a read as one-limb VecZnx
    /// override   allowed, bit-exact
    /// test       test_scalar_znx_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn scalar_znx_automorphism_columns(
        &self,
        cols: usize,
        k: i64,
        res: &mut ScalarZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, B, Rg>,
        a_col: usize,
    );
}

/// Embedding of a conjugate-invariant scalar column into the standard ring of twice its degree.
///
/// ```text
/// op         scalar_znx_ci_embed(res, res_col, a, a_col)
/// class      derived
/// mutation   out-of-place
/// definition res[res_col] = a[a_col,0] + sum_{0<i<N} a[a_col,i] (X^i + X^-i) in Z[X]/(X^2N + 1); the other columns of res are untouched
/// domain     module of degree at least 2N; res: ScalarZnx of degree 2N; a: ScalarZnx of degree N
/// ensures    res[res_col] is the image of a[a_col] in the standard ring
/// fallback   default body: vec_znx_ci_embed(res, res_col, a, a_col) with res and a read as one-limb VecZnx
/// override   allowed, scratch-free
/// test       test_scalar_znx_ci_embed, test_scalar_znx_ci_embed_derived
/// ```
pub trait ScalarZnxCIEmbed<B: Backend> {
    /// Writes the embedded `a[a_col]` into `res[res_col]`.
    fn scalar_znx_ci_embed(
        &self,
        res: &mut ScalarZnxBackendMut<'_, B>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, B, ConjugateInvariant>,
        a_col: usize,
    );

    /// Embeds `cols` consecutive conjugate-invariant columns of `a` in the standard ring of twice their degree.
    ///
    /// ```text
    /// op         scalar_znx_ci_embed_columns(cols, res, res_col, a, a_col)
    /// class      derived
    /// mutation   out-of-place
    /// definition scalar_znx_ci_embed(res, res_col + c, a, a_col + c) for c = 0, 1, ..., cols - 1
    /// domain     as for scalar_znx_ci_embed at every c; res_col + c < res.cols(), a_col + c < a.cols()
    /// ensures    cols = 0 changes nothing
    /// fallback   default body: vec_znx_ci_embed_columns with res and a read as one-limb VecZnx
    /// override   allowed, bit-exact
    /// test       test_ci_embed_columns
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn scalar_znx_ci_embed_columns(
        &self,
        cols: usize,
        res: &mut ScalarZnxBackendMut<'_, B>,
        res_col: usize,
        a: &ScalarZnxBackendRef<'_, B, ConjugateInvariant>,
        a_col: usize,
    );
}

/// Filling of a column with a secret drawn from a seed.
///
/// ```text
/// op         scalar_znx_fill_distribution(res, res_col, dist, seed)
/// class      basis
/// mutation   out-of-place
/// definition for 0 <= i < res.n(), res[res_col,0,i] = secret(dist, seed, res.n())[i]; the other columns of res are untouched
/// domain     res: a ScalarZnx of any degree, which the module degree does not bound; res_col < res.cols(); dist: TernaryFixed(h) or BinaryFixed(h) with h <= res.n(), TernaryProb(p) or BinaryProb(p) with p in [0, 1], BinaryBlock(b) with b >= 1 dividing res.n(), or ZERO; seed: 32 bytes
/// ensures    res[res_col] holds the secret that dist, seed, res.n() and the module's secret PRNG fix; nothing else enters the draw
/// test       test_scalar_znx_fill_distribution, test_scalar_znx_fill_distribution_refusals, test_scalar_znx_fill_distribution_matches_reference
/// ```
pub trait ScalarZnxFillDistribution<B: Backend, Rg: Ring = Standard> {
    /// Writes the secret that `dist` and `seed` fix into `res[res_col]`.
    fn scalar_znx_fill_distribution(
        &self,
        res: &mut ScalarZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        dist: Distribution,
        seed: &PrivateSeed,
    );

    /// Writes independent secrets of the law `dist` into `cols` consecutive columns of `res`, their seeds drawn from `source`.
    ///
    /// ```text
    /// op         scalar_znx_fill_distribution_columns(cols, res, res_col, dist, source)
    /// class      derived
    /// mutation   out-of-place
    /// definition scalar_znx_fill_distribution(res, res_col + c, dist, source.new_private_seed()) for c = 0, 1, ..., cols - 1, in that order
    /// domain     as for scalar_znx_fill_distribution at every c; res_col + c < res.cols()
    /// ensures    source advances by the 32 bytes of cols seeds, column res_col first; cols = 0 changes nothing
    /// fallback   default body: scalar_znx_fill_distribution on each column in increasing order
    /// override   allowed, drawing the same values
    /// test       test_sampling_columns
    /// ```
    fn scalar_znx_fill_distribution_columns(
        &self,
        cols: usize,
        res: &mut ScalarZnxBackendMut<'_, B, Rg>,
        res_col: usize,
        dist: Distribution,
        source: &mut Source,
    );
}
