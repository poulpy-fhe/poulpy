//! Safe, user-facing trait definitions for polynomial arithmetic operations.
//!
//! The structured contracts below use the mathematical vocabulary defined here.
//! A trait may have separate blocks for operations with different contracts.
//!
//! # Contract blocks
//!
//! A block is fenced as `text`, with one line per key:
//!
//! ```text
//! op         vec_znx_add(res, res_col, a, a_col, b, b_col)
//! class      basis
//! mutation   out-of-place
//! definition res[res_col,j] = a[a_col,j] + b[b_col,j]; other columns of res are unchanged
//! domain     res, a, b: VecZnx or windows of one, of the same degree
//! ensures    every limb of the selected output column is defined
//! test       test_vec_znx_add_matches_reference
//! ```
//!
//! `op`, `class`, `mutation`, `domain`, `ensures` and `test` are always
//! present, `definition` on every class but `support`; `requires`,
//! `fallback`, `override` and `embed` appear where applicable.
//!
//! - `class` is `basis` (an independently defined operation), `variant`
//!   (an operation with a different storage or mutation contract), `derived`
//!   (an operation with an overridable default), or `support` (allocation,
//!   dimensions, scratch sizes, or plans, with no arithmetic).
//! - Every `basis`, `variant` and `derived` block has exactly one `definition`
//!   line; a `support` block has none.
//! - A basis definition is a formula specifying the entire visible result;
//!   variants and derived operations may instead compose named HAL operations
//!   with all arguments, including destination columns and scratch.
//! - A definition states unchanged coefficients, limbs and columns explicitly;
//!   it does not rely on `ensures` or surrounding prose to complete its meaning.
//! - `fallback` names the inherited implementation and `override` states
//!   whether it may be replaced, including any paired scratch-size operation.
//! - `test` names public functions of [`test_suite`](crate::test_suite) that
//!   check the operation; only support blocks may use `none`.
//!
//! # Value model
//!
//! The ring parameter `Rg` of each operand ([`Standard`](crate::layouts::Standard)
//! by default, or [`ConjugateInvariant`](crate::layouts::ConjugateInvariant))
//! selects the polynomial ring and its coefficient basis; one module serves both
//! rings. On the standard ring, `R_n = Z[X]/(X^n + 1)` with the monomial basis. On the
//! conjugate-invariant ring, `R_n` is the fixed subring of `Z[X]/(X^(2n)+1)`
//! with basis `1, X^j + X^(-j)` for `1 <= j < n`. Automorphisms `sigma_p` substitute
//! `X -> X^p` in that basis; monomial multiplication requires the standard ring.
//! The operands of a call share one ring, except in the maps between the two
//! rings, and a prepared object, key or DFT automorphism plan carries the ring
//! that produced it as its ring parameter.
//! A module is built at a
//! degree `N` and serves every power-of-two degree `n <= N` on the
//! coefficient-domain layouts ([`VecZnx`](crate::layouts::VecZnx),
//! [`ScalarZnx`](crate::layouts::ScalarZnx), [`MatZnx`](crate::layouts::MatZnx)),
//! and from `MIN_DEGREE`, the backend's floor, on the others; in a contract
//! `N` denotes the degree of the call, the degree its operands share, which
//! the kernel reads from them and which is at most the module's.
//! A selected column `a[c]` with `a.size()` limbs and radix width `b` denotes
//! the coefficient-wise dyadic value
//!
//! ```text
//! [[a[c]]]_b = sum_{0 <= j < a.size()} a[c,j] * 2^(-b * (j + 1)).
//! ```
//!
//! The radix width is a call parameter, not a property of the object.
//! [`VecZnx`](crate::layouts::VecZnx) and
//! [`VecZnxBig`](crate::layouts::VecZnxBig) share this value model.
//! On coefficient windows, polynomial notation denotes the visible vector of
//! coefficients; ring operations require the degree specified by their domain.
//! [`VecZnxDft`](crate::layouts::VecZnxDft) is opaque and is observed through
//! `idft`; prepared operands are observed as the polynomials they read as.
//!
//! # Notation
//!
//! - `a[c,j]` is limb `j` of column `c`, a polynomial of degree less than
//!   `a.n()`, and `a[c,j,i]` is its coefficient of `X^i`.
//! - `a[c]` is a whole vector column; for a scalar or prepared scalar it is
//!   the polynomial in that column, also written `a[c,0]`.
//! - `v[j]` selects a limb of a column and `p[i]` selects coefficient `i`
//!   of a polynomial `p`.
//! - `mat[r,c,d,j]` is the polynomial at row `r`, input column `c`, output
//!   column `d` and limb `j` of a matrix, with coefficient selection by a
//!   further index `i`.
//! - A prepared scalar, vector or matrix uses the same indexing as its source
//!   and reads as the logical polynomial its preparation selected, regardless
//!   of how it is stored.
//! - `idft(a)[c,j]` is the coefficient-domain polynomial denoted by transformed
//!   limb `j` of column `c`, and `idft(a)[c,j,i]` selects its coefficient.
//! - `old(a)` denotes the entire object `a` immediately before the call;
//!   unmodified input objects retain that value throughout a definition.
//! - An unbound `j` on a definition line means every integer
//!   `0 <= j < destination.size()`, where the destination is `res` or the
//!   in-place operand; a call parameter named `j` instead keeps its argument
//!   meaning, and the output limb index must then be bound explicitly.
//! - All indices are integers, every other index is bound on its definition
//!   line, and a sum over an empty index set is zero.
//! - Input limbs outside `0 <= j < a.size()` read as zero, and an input
//!   column outside `0 <= c < a.cols()` reads as zero only where a definition
//!   explicitly uses column alignment or zero extension.
//! - `X^e` in `R_n`, for any integer `e`, means
//!   `(-1)^floor(e/n) * X^(e mod n)`, with `0 <= e mod n < n`.
//! - `tau_p(q)` is substitution `q(X^p)` in `R_n`, for odd `p`.
//! - `plan.p` is the odd exponent supplied when an automorphism plan was made.
//! - `rnd(x,k)` rounds coefficient-wise to precision `k`, to the nearest
//!   multiple of `2^-k`, with ties to the even multiple.
//! - `canon(v,b,k,L)` is the unique column of `L` limbs canonical at radix
//!   width `b` and precision `k` whose value is congruent coefficient-wise
//!   to `rnd(v,k)` modulo 1, for `0 <= k <= L*b`.
//! - `live(k,b) = ceil(k/b)` is the number of potentially nonzero limbs at
//!   precision `k`, and `pad(k,b) = (-k) mod b` is the low-bit padding count.
//! - `stream(seed,c)` is the byte stream for the 32-byte `seed` and index
//!   `c`, numbered from zero. The module's [`SamplingPrngs`](crate::prng::SamplingPrngs)
//!   selects `secret` for distributions and `noise` for both widths of noise.
//! - `w32(S,t)` and `w64(S,t)` are the little-endian integers of bytes
//!   `4t..4t+3` and `8t..8t+7` of the stream `S`, so that
//!   `w64(S,t) = w32(S,2t) + 2^32 * w32(S,2t+1)`.
//! - `bit(S,t)` is bit `t mod 64` of `w64(S, floor(t/64))`, bit 0 the least
//!   significant.
//! - `draw(s,t,b)` is the low `b` bits of the `t`-th 64-bit word drawn from
//!   the stream `s`, numbered from zero, as an unsigned integer.
//! - `reseed(source)` draws exactly 32 bytes from `source` and opens stream
//!   zero under [`Module::uniform_prng`](crate::layouts::Module::uniform_prng).
//!   This is the module's `uniform` generator for ordinary and named sources.
//!   A [`public_mask_source`](crate::layouts::Module::public_mask_source)
//!   fixes both the seed stream and its expansion to ChaCha8.
//! - `secret(dist,seed,n)` and `noise(noise,seed,n)` are the `n` integers
//!   `# Sampling laws` defines.
//! - `addend_limb(None,j) = 0`, while `addend_limb(Some((a,c)),j) = a[c,j]`
//!   denotes a limb of an optional selected-column addend.
//! - `rounding_remainder_size(k,o,L,b)` is the limb count, at radix width `b`,
//!   of the bits a rounding at precision `k` drops from a sum of `L` limbs
//!   scaled by `2^o`, as
//!   [`rounding_remainder_size`](crate::layouts::rounding_remainder_size)
//!   defines it.
//! - `terms[t]` is term `t` of a convolution list, with fields `a`, `a_col`,
//!   `b` and `b_col` naming its prepared operands and selected columns, and
//!   `b_galois`, the Galois element read on `b`.
//! - `wrap(x)` is the signed residue of `x` modulo `2^w` in
//!   `[-2^(w-1), 2^(w-1))`, where `w` is the destination's big coefficient
//!   width; it applies coefficient-wise to polynomials.
//! - For a raw complex transform, `m` is the table length returned by `m()`,
//!   `I` is the imaginary unit,
//!   `pi` is the circle constant, and `z(data,t) = data[t] + I*data[m+t]`.
//! - `rev_m(r)` reverses the `log2(m)` bits of `r`, with `rev_1(0) = 0`.
//! - `omega(m,r) = exp(2*pi*I*(rev_m(r) + 1/4)/m)` is evaluation root `r`
//!   of the raw complex transform.
//! - For a transform over `Z/q`, `n` is the table degree returned by `n()`, and
//!   `q` and `psi` are the odd modulus and the root, with `psi^n = -1 mod q`,
//!   the table was built for.
//! - For the arithmetic over `Z/q`, `q` is the odd modulus the precomputed
//!   modulus was built for, a residue is an integer in `[0, q)`, and
//!   `x mod q` is the residue congruent to the integer `x`.
//!
//! # Canonical form
//!
//! A column is canonical at radix width `b` and precision `k` when every
//! coefficient of every limb lies in `[-2^(b-1), 2^(b-1))`, all limbs from
//! `live(k,b)` onward are zero, and, when `k > 0`, the low `pad(k,b)` bits
//! of limb `live(k,b)-1` are zero.
//! At precision zero the whole column is zero.
//! Normalization chooses the unique canonical column congruent modulo 1 to
//! the value rounded by `rnd`; centered digits do not imply that the value
//! itself belongs to `[-1/2, 1/2)`.
//!
//! # Limb rule
//!
//! Definitions apply to every visible limb of the named output column.
//! Missing input limbs read as zero; shorter outputs truncate limbwise
//! operations, while normalization rounds to its explicit precision.
//! Any preserved coefficient or limb window is stated on the definition line.
//!
//! # Columns
//!
//! Every operand column is named explicitly, including all column indices
//! in matrix and multi-column operations; preserved columns are stated in
//! the definition.
//!
//! An operation that takes `cols` acts on that many consecutive columns in
//! one call, and its contract states one of them: column `0 <= c < cols` of
//! the call is the definition with `c` added to every column index it names,
//! or `c` times the step where the operand takes one (`a_step`, `b_step`;
//! step 0 reads the same column each time). The preserved columns are those
//! outside the range, and the scratch requirement does not depend on `cols`.
//! Every column is checked before the first write, and `cols = 0` changes
//! nothing. A list `witnesses` holds the witness of each column in turn, or is
//! empty, and a `source` gives the seed of each column in increasing order.
//! A definition that names `cols` states the whole call.
//!
//! # Mutation classes
//!
//! - Out-of-place operations write a distinct destination from input objects.
//! - In-place operations read the pre-call value denoted by `old`.
//! - Accumulating operations add their contribution to `old(res)`.
//! - Support operations have mutation `none`.
//!
//! In a composition, reading the destination as an input to the same named
//! call refers to its value immediately before that call.
//!
//! # Exactness
//!
//! Every operation yields exactly the result its definition states, under
//! the bounds its domain states. An integer formula without `wrap` requires
//! each stored intermediate and output coefficient to fit its coefficient
//! type; normalization additionally has its stated input bounds, while the
//! dyadic values inside `canon` and `rnd` are not restricted by a machine
//! coefficient width. A formula using `wrap` specifies arithmetic modulo the
//! destination big coefficient width, which may differ between
//! implementations. A backend whose transform is floating point rounds back
//! to the integers the definition states, within the bounds it documents, so
//! a DFT-domain result does not depend on the backend; DFT definitions are
//! stated through `idft` and constrain neither representation equality nor
//! accumulation order. The raw complex transform of `ReimFFT` and `ReimIFFT` is
//! the one floating-point operation: its definition is an ideal complex formula and
//! its result carries floating arithmetic error.
//!
//! # Degree
//!
//! A computing operation takes no degree argument: its operands share one
//! degree `N`, read from `res` (or the in-place operand), and every kernel
//! asserts at entry that the module serves it, except the coefficient-wise
//! reductions and products (see below) and the secret fill
//! `scalar_znx_fill_distribution`, whose `res` takes any degree. An
//! allocation, `*_bytes_of`, scratch take or plan has no polynomial operand
//! and takes the degree `n` as its first argument. The `*_tmp_bytes` are
//! sized at the module's degree, an upper bound for a call at a smaller one.
//!
//! # Degree embedding
//!
//! Every operation is defined on `R_N`, `N` the degree of the call. A
//! degree-`n` object in an embedding slot, `n` a power-of-two divisor of
//! `N`, denotes its image `p(X^(N/n))` in `R_N`, and a formula on such an
//! operand uses that image; storing it at degree `n` is a representation
//! choice the contracts never mention. Only the operand slots a contract's `embed`
//! line names accept a degree other than `N`; `res` and every other
//! operand share `N`. Only a dense operand takes such a degree: a window in an
//! embedding slot has the width of `res`. The coefficient-domain `add`
//! and `sub` families and `vec_znx_big_from_small` accept the slot, so the
//! derived small-operand forms inherit it. The shift-add and shift-sub forms
//! of `VecZnx` accept it in `a`. In the convolution only the right operand
//! takes embedding slots: `cnv_pvec_right_prepare` accepts it in `a`, at any
//! power-of-two divisor of the degree of `res` down to 1, and prepares the
//! image at that degree, and the degree-`N` apply forms accept a prepared
//! right operand of degree `n`, read through the backend's slot
//! correspondence, while the left and self prepares, the left operand and the
//! result take the degree `N` of the call. The convolution applies reject an
//! embedded degree below `MIN_DEGREE`; the right prepare and the
//! coefficient-domain add and sub families accept any power-of-two divisor.
//! The by-constant convolution's `b` is no
//! embedding slot: it is a constant, of degree 1 whatever `N`, a scalar on
//! every coefficient of `a`. `switch_ring` states both directions of the
//! coefficient map explicitly.
//!
//! Coefficient-wise reductions and products act on visible coefficient
//! vectors rather than `R_N`; their contracts specify all degree relations.
//!
//! # Preconditions
//!
//! The `domain` and `requires` lines give the shape and parameter
//! preconditions, and every named column lies below its operand's column
//! count; the backend kernels check them with `assert!` in every
//! build, and the delegate layer is pure forwarding and never asserts.
//! Numeric input bounds and representability are caller obligations and
//! are not checked by scanning input coefficients.
//!
//! # Scratch
//!
//! A `scratch` argument must offer at least the matching `*_tmp_bytes`;
//! its contents are unspecified afterwards.
//!
//! # Sampling laws
//!
//! A secret or noise operation draws a column of degree `n` from the streams
//! of its 32-byte seed. The column is cut into chunks of 256 coefficients:
//! coefficient `i` lies in chunk `floor(i/256)`, at position `r = i mod 256`,
//! in batch `b = floor(r/64)` at place `e = r mod 64`, and
//! `S = stream(seed, floor(i/256))` is the stream of its chunk. A column of
//! degree below 256 is one chunk. A law of fixed size reads fixed words of `S`.
//! A law of variable size draws the coefficients of a chunk in increasing
//! order, each one reading on from where the previous one stopped, in 32-bit
//! words.
//!
//! `below(L)`, for `L >= 1`, is 0 and reads nothing when `L = 1`. Otherwise,
//! with `w` the bit length of `L - 1`, it reads `ceil(w/32)` 32-bit words,
//! least significant first, keeps the low `w` bits, and returns that integer
//! if it is below `L`, else reads again.
//!
//! A Gaussian law takes `sigma` at its exact binary value, and the discrete
//! Gaussian of `sigma` gives the integer `z` a weight proportional to
//! `exp(-z^2/(2*sigma^2))`.
//!
//! `noise_limbs(law,seed,n,b,k)` places the draws at precision `k` in `live(k,b)` limbs.
//! For a centered binomial with `eta * 2^pad(k,b) <= 2^61`, limb `live(k,b)-1` holds
//! `noise(law,seed,n) * 2^pad(k,b)` and the others are zero. At `b <= 62` this leaves room
//! for a balanced destination digit within the normalization input bound of `2^62`.
//! For wider draws and other laws the limbs are `canon(noise(law,seed,n) * 2^-k,b,k,live(k,b))`.
//!
//! `noise(noise,seed,n)[i]` is the integer `z` the law of `noise` gives
//! coefficient `i`:
//!
//! - **Centered binomial, `eta` in `1..=32`.** Fixed size, the `2*eta` bits
//!   of `S` from bit `2*eta*r`. `z` is the number of `t < eta` with
//!   `bit(S, 2*eta*r + t) = 1`, minus the number of `t < eta` with
//!   `bit(S, 2*eta*r + eta + t) = 1`.
//! - **Uniform, `bits`.** Fixed size. With `m = ceil(bits/64)`, `v` is the sum
//!   over `t < m` of `w64(S, r*m + t) * 2^(64t)`, reduced to its low `bits`
//!   bits. `z = v - 2^bits` if bit `bits - 1` of `v` is set, else `z = v`.
//! - **Gaussian of `sigma`, `B = floor(6*sigma) <= 64`.** Fixed size.
//!   `T[j] = floor(2^128 * P(|Z| <= j))` for `0 <= j < B`, `Z` the discrete
//!   Gaussian of `sigma` conditioned on `|Z| <= B`.
//!   `u = w64(S, 129b + e) * 2^64 + w64(S, 129b + 64 + e)`, and `mag` is the
//!   number of `j` with `u >= T[j]`. `z = -mag` if bit `e` of
//!   `w64(S, 129b + 128)` is set, else `z = mag`.
//! - **Gaussian of `sigma`, `B = floor(6*sigma) > 64`.** Variable size: the
//!   words read, and so the running time, depend on the value drawn.
//!   `sigma = num/den` exactly, in lowest terms, `t = floor(sigma) + 1` and
//!   `D = 2 * num^2 * den^2 * t^2`. `exp_unit(a,d)`, for `0 <= a <= d`, starts
//!   at `j = 1`, adds one to `j` while `below(d*j) < a`, and returns whether
//!   `j` is odd; `exp_one() = exp_unit(1,1)`. Until a draw is accepted:
//!   1. draw `u = below(t)` until `exp_unit(u,t)` holds;
//!   2. count `v`, the consecutive `exp_one()` successes;
//!   3. read one 32-bit word, whose low bit is the sign;
//!   4. `y = u + t*v`; reject if `y > B`, or if the sign is set and `y = 0`;
//!   5. `x = (y*t*den^2 - num^2)^2`; for each of `floor(x/D)` units, reject at
//!      the first `exp_one()` failure, then reject if `exp_unit(x mod D, D)`
//!      fails;
//!   6. `z = -y` if the sign is set, else `z = y`.
//!
//! `secret(dist,seed,n)[i]` is coefficient `i` of the secret the law of
//! `dist` gives, with `tau = floor(p * 2^64)` when `p < 1`:
//!
//! - **`BinaryProb(p)`.** Fixed size. The coefficient is 1 if `p = 1` or
//!   `w64(S, r) < tau`, else 0.
//! - **`TernaryProb(p)`.** Fixed size. The coefficient is nonzero if `p = 1`
//!   or `w64(S, 65b + e) < tau`. A nonzero coefficient is -1 if bit `e` of
//!   `w64(S, 65b + 64)` is set, else 1.
//! - **`BinaryFixed(h)`, `TernaryFixed(h)`.** The law reads `stream(seed, 0)`
//!   for the whole column, in 32-bit words from its first, whatever `n`. The
//!   column starts at zero. For `j` from `n - h` to `n - 1`: `pos = below(j+1)`;
//!   if coefficient `pos` is nonzero, `pos = j`; the binary law sets it to 1,
//!   the ternary law reads one 32-bit word and sets it to -1 if its low bit is
//!   set, else to 1.
//! - **`BinaryBlock(beta)`, `beta` dividing `n`.** Block `a` holds coefficients
//!   `a*beta .. a*beta + beta - 1` and reads the stream of the chunk that holds
//!   its first coefficient. The blocks of one chunk are drawn in increasing
//!   order, each one after the previous one. `idx = below(beta + 1)`;
//!   coefficient `a*beta + idx` is 1 when `idx < beta`, and the others are 0.
//! - **`ZERO`.** Every coefficient is 0, and nothing is read.
//!
//! For a fixed PRNG, seed, law and degree, every backend that supports the
//! PRNG gives the same values. The integer of a coefficient depends on
//! those and on the coefficient index only. The scan of a cumulative table
//! reads every threshold, whatever `u`.

mod convolution;
mod mat_znx;
mod module;
mod reim;
mod scalar_znx;
mod scratch;
mod svp_ppol;
mod vec_znx;
mod vec_znx_big;
mod vec_znx_dft;
mod vmp_pmat;
mod zq;

pub use convolution::*;
pub use mat_znx::*;
pub use module::*;
pub use reim::*;
pub use scalar_znx::*;
pub use scratch::*;
pub use svp_ppol::*;
pub use vec_znx::*;
pub use vec_znx_big::*;
pub use vec_znx_dft::*;
pub use vmp_pmat::*;
pub use zq::*;
