use dashu_int::IBig;

/// The degree of a precomputed negacyclic transform table over `Z/q`.
///
/// ```text
/// op         ZqN::n()
/// class      support
/// mutation   none
/// domain     -
/// ensures    returns the positive power-of-two transform degree n
/// test       test_zq_ntt
/// ```
pub trait ZqN {
    /// Returns the transform degree `n`.
    fn n(&self) -> usize;
}

/// The forward negacyclic number-theoretic transform of a precomputed table over `Z/q`.
pub trait ZqNTT<W>: ZqN {
    /// Applies the forward negacyclic transform in place.
    ///
    /// ```text
    /// op         ZqNTT::zq_ntt(data)
    /// class      basis
    /// mutation   in-place
    /// definition data[r] = sum_{0 <= t < n} old(data)[t] * psi^((2 rev_n(r) + 1) t) mod q for every 0 <= r < n
    /// domain     data: n residues in [0, q)
    /// ensures    every element of data is written in [0, q); the result is the evaluation of old(data) at the n roots of X^n + 1 in bit-reversed order
    /// test       test_zq_ntt, test_zq_ntt_rejects_wrong_length
    /// ```
    fn zq_ntt(&self, data: &mut [W]);
}

/// The normalized inverse negacyclic number-theoretic transform of a precomputed table over `Z/q`.
pub trait ZqINTT<W>: ZqN {
    /// Applies the inverse negacyclic transform in place.
    ///
    /// ```text
    /// op         ZqINTT::zq_intt(data)
    /// class      basis
    /// mutation   in-place
    /// definition data[t] = n^(-1) * sum_{0 <= r < n} old(data)[r] * psi^(-(2 rev_n(r) + 1) t) mod q for every 0 <= t < n
    /// domain     data: n residues in [0, q)
    /// ensures    every element of data is written in [0, q); zq_intt after zq_ntt returns the original residues exactly
    /// test       test_zq_ntt, test_zq_ntt_rejects_wrong_length
    /// ```
    fn zq_intt(&self, data: &mut [W]);
}

/// Constructs a precomputed negacyclic transform table over `Z/q`.
///
/// ```text
/// op         ZqNew::new(n, q, psi)
/// class      support
/// mutation   none
/// domain     n: a positive power of two; q: odd and greater than one; psi: psi^n = -1 mod q
/// ensures    returns a table of degree n for q and psi; panics outside the domain
/// test       test_zq_new_rejects
/// ```
pub trait ZqNew<W>: ZqNTT<W> + ZqINTT<W> + Sized {
    /// Returns a table of degree `n` modulo `q` for the root `psi`.
    fn new(n: usize, q: &W, psi: &W) -> Self;
}

/// Modular addition on residues of a precomputed modulus `q`.
///
/// ```text
/// op         ZqAdd::zq_add(a, b)
/// class      basis
/// mutation   none
/// definition a + b mod q
/// domain     a, b: residues in [0, q)
/// ensures    returns the residue of a + b in [0, q)
/// test       test_zq_arithmetic, test_zq_arithmetic_parity
/// ```
pub trait ZqAdd<W> {
    /// Returns `a + b mod q`.
    fn zq_add(&self, a: &W, b: &W) -> W;
}

/// Modular subtraction on residues of a precomputed modulus `q`.
///
/// ```text
/// op         ZqSub::zq_sub(a, b)
/// class      basis
/// mutation   none
/// definition a - b mod q
/// domain     a, b: residues in [0, q)
/// ensures    returns the residue of a - b in [0, q)
/// test       test_zq_arithmetic, test_zq_arithmetic_parity
/// ```
pub trait ZqSub<W> {
    /// Returns `a - b mod q`.
    fn zq_sub(&self, a: &W, b: &W) -> W;
}

/// Modular negation on residues of a precomputed modulus `q`.
///
/// ```text
/// op         ZqNeg::zq_neg(a)
/// class      basis
/// mutation   none
/// definition -a mod q
/// domain     a: a residue in [0, q)
/// ensures    returns the residue of -a in [0, q)
/// test       test_zq_arithmetic, test_zq_arithmetic_parity
/// ```
pub trait ZqNeg<W> {
    /// Returns `-a mod q`.
    fn zq_neg(&self, a: &W) -> W;
}

/// Modular multiplication on residues of a precomputed modulus `q`.
///
/// ```text
/// op         ZqMul::zq_mul(a, b)
/// class      basis
/// mutation   none
/// definition a b mod q
/// domain     a, b: residues in [0, q)
/// ensures    returns the residue of a b in [0, q)
/// test       test_zq_arithmetic, test_zq_arithmetic_parity
/// ```
pub trait ZqMul<W> {
    /// Returns `a b mod q`.
    fn zq_mul(&self, a: &W, b: &W) -> W;
}

/// The residue of a signed integer modulo a precomputed modulus `q`.
///
/// ```text
/// op         ZqFromIBig::zq_from_ibig(value)
/// class      basis
/// mutation   none
/// definition value mod q
/// domain     value: any integer
/// ensures    returns the residue of value in [0, q)
/// test       test_zq_arithmetic, test_zq_arithmetic_parity
/// ```
pub trait ZqFromIBig<W> {
    /// Returns `value mod q`.
    fn zq_from_ibig(&self, value: &IBig) -> W;
}

/// The centered integer of a residue of a precomputed modulus `q`.
///
/// ```text
/// op         ZqToIBig::zq_to_ibig(a)
/// class      basis
/// mutation   none
/// definition the integer congruent to a modulo q in (-q/2, q/2]
/// domain     a: a residue in [0, q)
/// ensures    returns that integer; zq_from_ibig of it returns a
/// test       test_zq_arithmetic, test_zq_arithmetic_parity
/// ```
pub trait ZqToIBig<W> {
    /// Returns the representative of `a` in `(-q/2, q/2]`.
    fn zq_to_ibig(&self, a: &W) -> IBig;
}

/// Constructs a precomputed modulus over `Z/q` for the modular arithmetic of its residues.
///
/// ```text
/// op         ZqModulusNew::new(q)
/// class      support
/// mutation   none
/// domain     q: odd and greater than one
/// ensures    returns the modulus q; panics outside the domain
/// test       test_zq_modulus_new_rejects
/// ```
pub trait ZqModulusNew<W>: ZqAdd<W> + ZqSub<W> + ZqNeg<W> + ZqMul<W> + ZqFromIBig<W> + ZqToIBig<W> + Sized {
    /// Returns the modulus `q`.
    fn new(q: &W) -> Self;
}
