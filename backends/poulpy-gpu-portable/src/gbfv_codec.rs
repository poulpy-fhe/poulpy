//! GBFV encoding and decoding on the device: the number-theoretic transform modulo the plaintext modulus, and the digits
//! of its coefficients.
//!
//! The results are those of `GBFVEncodingPlans` of `poulpy-cpu-portable`, whose tables the transforms read. A residue
//! modulo `q < 2^256` takes `2 L` words of 32 bits for the `L` words of 64 bits of `q`, in Montgomery form for the
//! radix `2^(64 L)` where a table says so.

use cubecl::prelude::*;
use dashu_int::{IBig, UBig, ops::BitTest};
use poulpy_cpu_portable::kernels::zq::{ZqINTTTable, ZqNTTTable};
use poulpy_gbfv::layouts::{GBFVResidues, write_balanced_column_host};
use poulpy_hal::{
    GALOIS_GENERATOR_ROTATION,
    layouts::{HostBytesBackend, Standard, ZnxView, vec_znx_alloc_zeroed},
};

use crate::{
    hal_impl::assert_holds,
    runtime::{Binding, GpuBuf, GpuRuntime, Label, launch, read_at, write_at},
    znx::Column,
};

/// The widest modulus served, in 64-bit words, that of the CPU backends.
const MAX_LIMBS: usize = 4;

/// Montgomery residues of powers from 2^0 through the full-word radix 2^64.
const POWERS: usize = u64::BITS as usize + 1;

/// The `w` words of residue `at` of `src`.
#[cube]
fn load(src: &[u32], base: u32, at: u32, #[comptime] w: usize) -> Array<u32> {
    let mut x = Array::<u32>::new(w);
    let first = (base + at * comptime!(w as u32)) as usize;
    #[unroll]
    for i in 0..w {
        x[i] = src[first + i];
    }
    x
}

#[cube]
fn load_mut(src: &mut [u32], base: u32, at: u32, #[comptime] w: usize) -> Array<u32> {
    let mut x = Array::<u32>::new(w);
    let first = (base + at * comptime!(w as u32)) as usize;
    #[unroll]
    for i in 0..w {
        x[i] = src[first + i];
    }
    x
}

#[cube]
fn store(dst: &mut [u32], base: u32, at: u32, x: &Array<u32>, #[comptime] w: usize) {
    let first = (base + at * comptime!(w as u32)) as usize;
    #[unroll]
    for i in 0..w {
        dst[first + i] = x[i];
    }
}

/// `x + 2^(32 w) top` minus `q` when it is at least `q`, for a value below `2 q`.
#[cube]
fn reduce_once(x: &Array<u32>, top: u32, q: &Array<u32>, #[comptime] w: usize) -> Array<u32> {
    let mut less = Array::<u32>::new(w);
    let mut borrow = 0u32;
    #[unroll]
    for i in 0..w {
        let d = u64::cast_from(x[i]) - u64::cast_from(q[i]) - u64::cast_from(borrow);
        less[i] = u32::cast_from(d);
        borrow = u32::cast_from(d >> 63u64);
    }
    let keep = top < borrow;
    #[unroll]
    for i in 0..w {
        less[i] = select(keep, x[i], less[i]);
    }
    less
}

/// `a + b mod q` for residues.
#[cube]
fn add_mod(a: &Array<u32>, b: &Array<u32>, q: &Array<u32>, #[comptime] w: usize) -> Array<u32> {
    let mut sum = Array::<u32>::new(w);
    let mut carry = 0u64;
    #[unroll]
    for i in 0..w {
        let s = u64::cast_from(a[i]) + u64::cast_from(b[i]) + carry;
        sum[i] = u32::cast_from(s);
        carry = s >> 32u64;
    }
    reduce_once(&sum, u32::cast_from(carry), q, w)
}

/// `a - b mod q` for residues.
#[cube]
fn sub_mod(a: &Array<u32>, b: &Array<u32>, q: &Array<u32>, #[comptime] w: usize) -> Array<u32> {
    let mut diff = Array::<u32>::new(w);
    let mut borrow = 0u64;
    #[unroll]
    for i in 0..w {
        let d = u64::cast_from(a[i]) - u64::cast_from(b[i]) - borrow;
        diff[i] = u32::cast_from(d);
        borrow = d >> 63u64;
    }
    let mask = 0u32 - u32::cast_from(borrow);
    let mut carry = 0u64;
    #[unroll]
    for i in 0..w {
        let s = u64::cast_from(diff[i]) + u64::cast_from(q[i] & mask) + carry;
        diff[i] = u32::cast_from(s);
        carry = s >> 32u64;
    }
    diff
}

/// `a b 2^(-32 w) mod q` for a residue `a` and any `b` of `w` words, with `inv = -q^(-1) mod 2^32`. The running sum
/// stays below `2 q`.
#[cube]
fn mont_mul(a: &Array<u32>, b: &Array<u32>, q: &Array<u32>, inv: u32, #[comptime] w: usize) -> Array<u32> {
    let mut t = Array::<u32>::new(w);
    #[unroll]
    for i in 0..w {
        t[i] = 0u32;
    }
    let mut top = 0u32;
    #[unroll]
    for i in 0..w {
        let word = u64::cast_from(b[i]);
        let mut carry = 0u64;
        #[unroll]
        for j in 0..w {
            let s = u64::cast_from(t[j]) + u64::cast_from(a[j]) * word + carry;
            t[j] = u32::cast_from(s);
            carry = s >> 32u64;
        }
        let high = u64::cast_from(top) + carry;
        let m = u64::cast_from(t[0] * inv);
        carry = (u64::cast_from(t[0]) + m * u64::cast_from(q[0])) >> 32u64;
        #[unroll]
        for j in 1..w {
            let s = u64::cast_from(t[j]) + m * u64::cast_from(q[j]) + carry;
            t[j - 1] = u32::cast_from(s);
            carry = s >> 32u64;
        }
        let s = high + carry;
        t[w - 1] = u32::cast_from(s);
        top = u32::cast_from(s >> 32u64);
    }
    reduce_once(&t, top, q, w)
}

/// The transform index of slot `pos = 2 i + j`: `bitrev((e - 1) / 2)` for `e = (-1)^j 5^i mod 2n`.
#[cube]
fn slot_index(pos: u32, log_n: u32, generator: u32) -> u32 {
    let mut power = 1u32;
    let mut square = generator;
    let mut left = pos >> 1u32;
    while left != 0u32 {
        if left & 1u32 != 0u32 {
            power *= square;
        }
        square *= square;
        left >>= 1u32;
    }
    let exponent = select(pos & 1u32 == 1u32, 0u32 - power, power) & ((2u32 << log_n) - 1u32);
    // Shifting by 32, at degree one, is not defined.
    ((exponent >> 1u32).reverse_bits() >> 1u32) >> (31u32 - log_n)
}

/// The residues in slot order to transform order, or back with `gather`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn permute_kernel(
    dst: &mut [u32],
    src: &[u32],
    log_n: u32,
    dst_base: u32,
    src_base: u32,
    generator: u32,
    #[comptime] gather: bool,
    #[comptime] w: usize,
) {
    let pos = ABSOLUTE_POS as u32;
    if pos < 1u32 << log_n {
        let index = slot_index(pos, log_n, generator);
        let (to, from) = if comptime!(gather) { (pos, index) } else { (index, pos) };
        let x = load(src, src_base, from, w);
        store(dst, dst_base, to, &x, w);
    }
}

/// The butterflies of one stage, `2^log_t` between the two values of each. With `last`, those that end the inverse
/// transform, which scale by the inverse of the degree.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn stage_kernel(
    data: &mut [u32],
    table: &[u32],
    half: u32,
    log_t: u32,
    data_base: u32,
    q_base: u32,
    twiddle_base: u32,
    scale_base: u32,
    inv: u32,
    #[comptime] inverse: bool,
    #[comptime] last: bool,
    #[comptime] w: usize,
) {
    let unit = ABSOLUTE_POS as u32;
    if unit < half {
        let block = unit >> log_t;
        let a = unit + (block << log_t);
        let b = a + (1u32 << log_t);
        let q = load(table, q_base, 0u32, w);
        let u = load_mut(data, data_base, a, w);
        let v = load_mut(data, data_base, b, w);
        if comptime!(inverse) {
            let sum = add_mod(&u, &v, &q, w);
            let diff = sub_mod(&u, &v, &q, w);
            if comptime!(last) {
                let n_inv = load(table, scale_base, 0u32, w);
                let twiddle = load(table, scale_base, 1u32, w);
                let sum = mont_mul(&n_inv, &sum, &q, inv, w);
                store(data, data_base, a, &sum, w);
                let diff = mont_mul(&twiddle, &diff, &q, inv, w);
                store(data, data_base, b, &diff, w);
            } else {
                let twiddle = load(table, twiddle_base, (half >> log_t) + block, w);
                store(data, data_base, a, &sum, w);
                let diff = mont_mul(&twiddle, &diff, &q, inv, w);
                store(data, data_base, b, &diff, w);
            }
        } else {
            let twiddle = load(table, twiddle_base, (half >> log_t) + block, w);
            let v = mont_mul(&twiddle, &v, &q, inv, w);
            let sum = add_mod(&u, &v, &q, w);
            store(data, data_base, a, &sum, w);
            let diff = sub_mod(&u, &v, &q, w);
            store(data, data_base, b, &diff, w);
        }
    }
}

/// The balanced digits modulo `2^(base2k size)` of the integers `src`, of `limbs` words each.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn write_kernel(
    dst: &mut [u64],
    src: &[u64],
    n: u32,
    dst_base: u32,
    dst_stride: u32,
    size: u32,
    src_base: u32,
    base2k: u32,
    #[comptime] limbs: u32,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let first = src_base + i * limbs;
        let bits = u64::cast_from(base2k);
        let mut carry = 0u64;
        for from_last in 0..size {
            let position = from_last * base2k;
            let word = position >> 6u32;
            let shift = position & 63u32;
            let mut digit = 0u64;
            if word < limbs {
                digit = src[(first + word) as usize] >> u64::cast_from(shift);
                if shift != 0u32 && word + 1u32 < limbs {
                    digit |= src[(first + word + 1u32) as usize] << u64::cast_from(64u32 - shift);
                }
            }
            if bits == 64u64 {
                let sum = digit + carry;
                carry = u64::cast_from(sum < digit) | (sum >> 63u64);
                digit = sum;
            } else {
                digit = (digit & ((1u64 << bits) - 1u64)) + carry;
                carry = (digit + (1u64 << (bits - 1u64))) >> bits;
                digit -= carry << bits;
            }
            dst[(dst_base + (size - 1u32 - from_last) * dst_stride + i) as usize] = digit;
        }
    }
}

/// The residues of the integers whose limbs are those of `src`, of any digits, by Horner's rule.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn read_kernel(
    dst: &mut [u32],
    src: &[u64],
    table: &[u32],
    n: u32,
    dst_base: u32,
    src_base: u32,
    src_stride: u32,
    size: u32,
    base2k: u32,
    q_base: u32,
    inv: u32,
    #[comptime] w: usize,
    #[comptime] wide_radix: bool,
) {
    let i = ABSOLUTE_POS as u32;
    if i < n {
        let q = load(table, q_base, 0u32, w);
        let one = load(table, q_base, 1u32, w);
        let radix = if comptime!(wide_radix) {
            let mut r = load(table, q_base, 1u32, w);
            let mut factor = load(table, q_base, 2u32, w);
            let mut exponent = base2k;
            while exponent != 0u32 {
                if exponent & 1u32 != 0u32 {
                    r = mont_mul(&r, &factor, &q, inv, w);
                }
                exponent >>= 1u32;
                factor = mont_mul(&factor, &factor, &q, inv, w);
            }
            r
        } else {
            load(table, q_base, 1u32 + base2k, w)
        };
        let mut value = Array::<u32>::new(w);
        let mut digit = Array::<u32>::new(w);
        #[unroll]
        for j in 0..w {
            value[j] = 0u32;
            digit[j] = 0u32;
        }
        for limb in 0..size {
            let word = src[(src_base + limb * src_stride + i) as usize];
            let negative = word >> 63u64 == 1u64;
            let magnitude = select(negative, 0u64 - word, word);
            digit[0] = u32::cast_from(magnitude);
            digit[1] = u32::cast_from(magnitude >> 32u64);
            let shifted = mont_mul(&radix, &value, &q, inv, w);
            let residue = mont_mul(&one, &digit, &q, inv, w);
            let plus = add_mod(&shifted, &residue, &q, w);
            let minus = sub_mod(&shifted, &residue, &q, w);
            #[unroll]
            for j in 0..w {
                value[j] = select(negative, minus[j], plus[j]);
            }
        }
        store(dst, dst_base, i, &value, w);
    }
}

/// The transforms of every degree up to an encoder's, in device storage.
///
/// The table holds, in residues, `q` and `2^k` for `k <= 64`, then for each degree `n` the inverse of `n`, its product by
/// the last inverse twiddle, the `n` forward twiddles and the `n` inverse ones. All but `q` are in Montgomery form.
pub struct GBFVDevicePlans<RT: GpuRuntime> {
    table: GpuBuf<RT>,
    /// First residue of each degree.
    degrees: Vec<usize>,
    limbs: usize,
    modulus_bits: usize,
    /// `-q^(-1) mod 2^32`.
    inv: u32,
}

/// The words of the table of [`GBFVDevicePlans`], with the first residue of each degree and `-q^(-1) mod 2^64`.
fn table<const L: usize>(q: &UBig, roots: &[UBig]) -> (Vec<u64>, Vec<usize>, u64) {
    let words = |value: &UBig| {
        let mut words = [0u64; L];
        words[..value.as_words().len()].copy_from_slice(value.as_words());
        words
    };
    let modulus = words(q);
    let mut table = vec![modulus];
    table.extend((0..POWERS).map(|k| words(&((UBig::ONE << (64 * L + k)) % q))));
    let mut inv = 0;
    let degrees = roots
        .iter()
        .enumerate()
        .map(|(log_n, root)| {
            let (n, root) = (1 << log_n, words(root));
            let forward = ZqNTTTable::new(n, &modulus, &root);
            let inverse = ZqINTTTable::new(n, &modulus, &root);
            inv = forward.q_neg_inv();
            let first = table.len();
            table.extend([*inverse.n_inv(), *inverse.last()]);
            table.extend_from_slice(forward.twiddles());
            table.extend_from_slice(inverse.twiddles());
            first
        })
        .collect();
    (table.into_flattened(), degrees, inv)
}

impl<RT: GpuRuntime> GBFVDevicePlans<RT> {
    /// Builds the plans for the modulus `q` and `roots[d]`, the root of degree `2^d`.
    pub(crate) fn new(q: &UBig, roots: &[UBig]) -> Self {
        let limbs = GBFVResidues::<&[u8]>::residue_limbs(q);
        let (table, degrees, inv) = match limbs {
            1 => table::<1>(q, roots),
            2 => table::<2>(q, roots),
            3 => table::<3>(q, roots),
            4 => table::<4>(q, roots),
            limbs => panic!("a modulus of {limbs} words, the encoding serves 1 to {MAX_LIMBS}"),
        };
        Self {
            table: GpuBuf::from_host(bytemuck::cast_slice(&table)),
            degrees,
            limbs,
            modulus_bits: q.bit_len(),
            inv: inv as u32,
        }
    }

    /// Bytes of `n` residues, the workspace of [`Self::encode`] and [`Self::decode`].
    pub(crate) fn bytes(&self, n: usize) -> usize {
        GBFVResidues::<&[u8]>::bytes_of(n, self.limbs)
    }

    /// `log2` of the degree `n`, one of the plans', whose residues and workspace are `views`.
    fn check(&self, n: usize, base2k: usize, views: [&Binding; 2]) -> u32 {
        assert!(
            n.is_power_of_two() && (n.ilog2() as usize) < self.degrees.len(),
            "gbfv encoding: degree outside the plans"
        );
        assert!(base2k > 0, "gbfv encoding: radix must be positive");
        for view in views {
            assert_holds::<u64>(view, n * self.limbs);
            assert_holds::<u32>(view, n * self.limbs * 2);
        }
        n.ilog2()
    }

    fn permute(&self, dst: &Binding, src: &Binding, log_n: u32, gather: bool) {
        launch!(
            RT, Label::GbfvSlots, 2 * self.bytes(1 << log_n), permute_kernel, (1 << log_n, RT::GROUP, RT::GROUP);
            [*dst => u32, *src => u32];
            [log_n, dst.base::<u32>(), src.base::<u32>(), GALOIS_GENERATOR_ROTATION as u32];
            [gather, 2 * self.limbs]
        );
    }

    /// The transform of the residues `data`, of degree `2^log_n`, in place.
    fn transform(&self, data: &Binding, log_n: u32, inverse: bool) {
        if log_n == 0 {
            // The identity.
            return;
        }
        let table = self.table.view().binding().expect("encoding table storage");
        assert_holds::<u32>(&table, self.table.view().len() / size_of::<u32>());
        let words = 2 * self.limbs;
        let half = 1usize << (log_n - 1);
        let at = |residue: usize| table.base::<u32>() + (residue * words) as u32;
        let scales = self.degrees[log_n as usize];
        let twiddles = scales + 2 + if inverse { 2 * half } else { 0 };
        for stage in 0..log_n {
            let log_t = if inverse { stage } else { log_n - 1 - stage };
            let last = inverse && stage == log_n - 1;
            launch!(
                RT, Label::GbfvStage, self.bytes(4 * half + (half >> log_t)), stage_kernel, (half, RT::GROUP, RT::GROUP);
                [*data => u32, table => u32];
                [half as u32, log_t, data.base::<u32>(), at(0), at(twiddles), at(scales), self.inv];
                [inverse, last, words]
            );
        }
    }

    /// The digits, in every limb of `res`, of the coefficients of the polynomial whose slots are the residues `a`.
    pub(crate) fn encode(&self, res: &Column, base2k: usize, a: &Binding, work: &Binding) {
        let log_n = self.check(res.n, base2k, [a, work]);
        self.permute(work, a, log_n, false);
        self.transform(work, log_n, true);
        // A wide balanced digit may or may not fit i64. Use the same checked
        // conversion as the portable codec before touching the destination.
        let base2k = if self.modulus_bits <= 63 { base2k.min(64) } else { base2k };
        if base2k >= POWERS {
            let mut words = vec![0u64; res.n * self.limbs];
            read_at::<RT>(work, work.offset, bytemuck::cast_slice_mut(&mut words));
            let mut values: Vec<IBig> = words
                .chunks_exact(self.limbs)
                .map(|w| IBig::from(UBig::from_words(w)))
                .collect();
            let mut digits = vec_znx_alloc_zeroed::<HostBytesBackend, Standard>(res.n, 1, res.size);
            write_balanced_column_host(&mut digits, base2k, &mut values);
            for limb in 0..res.size {
                let at = res.base as usize + limb * res.stride as usize;
                write_at::<RT>(&res.binding, at * size_of::<i64>(), bytemuck::cast_slice(digits.at(0, limb)));
            }
            return;
        }
        launch!(
            RT, Label::GbfvWrite, self.bytes(res.n) + 8 * res.n * res.size, write_kernel, (res.n, RT::GROUP, RT::GROUP);
            [res.binding => u64, *work => u64];
            [res.n as u32, res.base, res.stride, res.size as u32, work.base::<u64>(), base2k as u32];
            [self.limbs as u32]
        );
    }

    /// The slots of the polynomial `a`, whose digits need not be canonical.
    pub(crate) fn decode(&self, res: &Binding, a: &Column, base2k: usize, work: &Binding) {
        let log_n = self.check(a.n, base2k, [res, work]);
        let table = self.table.view().binding().expect("encoding table storage");
        launch!(
            RT, Label::GbfvRead, self.bytes(a.n) + 8 * a.n * a.size, read_kernel, (a.n, RT::GROUP, RT::GROUP);
            [*work => u32, a.binding => u64, table => u32];
            [
                a.n as u32, work.base::<u32>(), a.base, a.stride, a.size as u32, base2k as u32, table.base::<u32>(),
                self.inv,
            ];
            [2 * self.limbs, base2k >= POWERS]
        );
        self.transform(work, log_n, false);
        self.permute(res, work, log_n, true);
    }
}
