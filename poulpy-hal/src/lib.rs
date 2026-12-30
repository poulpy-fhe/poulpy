//! # poulpy-hal
//!
//! A trait-based Hardware Abstraction Layer (HAL) for lattice-based polynomial
//! arithmetic over the cyclotomic ring `Z[X]/(X^N + 1)` and its conjugate-invariant subring.
//!
//! This crate provides backend-agnostic data layouts and a trait-based API for
//! polynomial operations commonly used in lattice-based cryptography (LWE/Module-LWE
//! ciphertexts, key-switching matrices, external products, etc.). It is designed
//! so that cryptographic schemes can be written once against the [`api`] traits and
//! then executed on any backend (CPU with AVX2/AVX-512, GPU, FPGA, ...) that
//! implements the [`oep`] (Open Extension Point) traits.
//!
//! ## Core Concepts
//!
//! **Ring:** Polynomials have `N` coefficients, `N` a power of two (the *ring
//! degree*), in `Z[X]/(X^N + 1)` or in the conjugate-invariant subring of
//! `Z[X]/(X^(2N) + 1)`, as selected by the ring parameter of each operand ([`layouts::Ring`]).
//! A [`layouts::Module`] encapsulates `N` together with
//! an optional backend-specific handle (e.g. precomputed FFT twiddle factors).
//!
//! **Limbed representation (base-2^k):** Large coefficients are decomposed into
//! a vector of `size` limbs, each carrying at most `base2k` bits. This is the
//! *bivariate* view `Z[X, Y]` with `Y = 2^{-k}`, central to gadget
//! decomposition and normalization.
//!
//! **Layout types** ([`layouts`]):
//! - [`layouts::ScalarZnx`] -- single polynomial of integer coefficients (word type `W`, default `i64`).
//! - [`layouts::VecZnx`] -- vector of `cols` polynomials, each with `size` limbs.
//! - [`layouts::MatZnx`] -- matrix of polynomials (`rows x cols_in`, each entry a [`layouts::VecZnx`] of `cols_out` polynomials).
//! - [`layouts::VecZnxBig`] -- vector of polynomials with large-coefficient accumulator words (keyed by the backend's declared [`layouts::BigWord`]).
//! - [`layouts::VecZnxDft`] -- vector of polynomials in DFT/NTT domain (keyed by the backend's declared [`layouts::DftWord`]).
//! - [`layouts::SvpPPol`] -- prepared scalar polynomial for scalar-vector products.
//! - [`layouts::VmpPMat`] -- prepared matrix for vector-matrix products.
//! - [`layouts::CnvPVecL`], [`layouts::CnvPVecR`] -- prepared left/right operands for bivariate convolution.
//! - [`layouts::ScratchArena`], [`layouts::ScratchOwned`] -- aligned scratch memory for temporary workspace.
//!
//! All layout types are generic over a data container `D` (owned [`AlignedBuf`], borrowed
//! `&[u8]` / `&mut [u8]`), enabling zero-copy views and arena-style allocation via
//! [`layouts::ScratchArena`], over a word type `W` naming the byte-layout
//! convention of their coefficient domain (see [`layouts::ZnxWord`],
//! [`layouts::BigWord`], [`layouts::DftWord`]); the polynomial layouts are also
//! generic over the ring `Rg` of their polynomials ([`layouts::Ring`]).
//!
//! ## Architecture
//!
//! The crate is organized into a four-layer stack:
//!
//! 1. **[`api`]** -- Safe, user-facing trait definitions (e.g. [`api::VecZnxAdd`],
//!    [`api::VmpApplyDftToDft`]). Scheme authors program against these.
//! 2. **[`oep`]** -- Unsafe extension-point layer of per-family backend traits.
//!    Basis methods are required; derived operations carry default bodies
//!    (the free functions of [`oep::derived`]) a backend may override one
//!    method at a time. The module docs give the implementation order.
//! 3. **[`delegates`]** -- Blanket `impl` glue that connects each [`api`] trait to
//!    the corresponding backend family method on [`layouts::Module`].
//! 4. **Backends** live in their own crates: `poulpy-cpu-portable` is the portable default
//!    backend, and `poulpy-cpu-oracle` is the correctness oracle of the cross-backend tests.
//!
//! ## Testing and Benchmarking
//!
//! The [`test_suite`] module provides fully generic, backend-parametric test
//! functions. Backend crates instantiate these via the
//! [`backend_test_suite!`](crate::backend_test_suite) and
//! [`cross_backend_test_suite!`](crate::cross_backend_test_suite) macros to
//! validate correctness against the reference implementation in
//! [`poulpy-cpu-portable`](https://docs.rs/poulpy-cpu-portable).
//!
//! Analogous Criterion-based benchmark harnesses live in the separate
//! [`poulpy-bench`](https://docs.rs/poulpy-bench) crate.
//!
//! ## Safety Contract
//!
//! All [`oep`] extension points are `unsafe` to implement. Implementors must uphold the
//! contract documented in [`doc::backend_safety`], covering memory domains,
//! alignment, rings, scratch lifetime, synchronization, aliasing, and the numerical
//! contract.
//!
//! ## Non-Goals
//!
//! - This crate does **not** provide a complete cryptographic scheme. It is a
//!   low-level arithmetic layer consumed by higher-level crates such as
//!   `poulpy-core` and `poulpy-bin-fhe`.
//! - It does **not** perform constant-time enforcement. Side-channel resistance
//!   is the responsibility of the backend and the caller.
//!
//! ## Compatibility
//!
//! - Requires **nightly** Rust (uses `trait_alias`).
//! - All memory allocations are aligned to [`DEFAULTALIGN`] (64 bytes).
//! - Types matching the API of **spqlios-arithmetic**.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, improper_ctypes)]
#![deny(rustdoc::broken_intra_doc_links)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![feature(trait_alias)]

#[cfg(all(target_os = "linux", not(miri)))]
use std::ops::Range;
use std::sync::atomic::{Ordering, compiler_fence};

/// Safe, user-facing trait definitions for polynomial arithmetic operations.
///
/// Scheme authors program against these traits; the actual computation is
/// dispatched to a backend via the [`oep`] extension points.
pub mod api;

mod aligned;
pub use aligned::{AlignedBuf, AlignedVec};

/// Criterion-based benchmark harnesses, generic over any backend.
/// Blanket implementations connecting [`api`] traits to [`oep`] traits on
/// [`layouts::Module`].
///
/// This module contains no user-facing logic; it exists solely to wire
/// the safe API layer to the unsafe backend implementations.
pub mod delegates;

/// Backend-selected task execution policies.
pub mod execution;

/// Backend-agnostic data layout types for polynomials, vectors, matrices,
/// and prepared (DFT-domain) representations.
///
/// All types are generic over a data container `D` (`AlignedBuf`, `&[u8]`,
/// `&mut [u8]`) enabling owned, borrowed, and scratch-backed usage.
pub mod layouts;

/// Open Extension Points: the `unsafe` backend extension layer of per-family
/// backend traits.
///
/// Backend crates implement only the families they own and may delegate to
/// helper defaults provided by a backend crate (for example `poulpy-cpu-portable`). See
/// [`doc::backend_safety`] for the safety contract.
pub mod oep;

/// Deterministic pseudorandom number generation based on ChaCha8.
pub mod source;

/// Families of byte streams that the sampling laws read.
pub mod prng;

/// Probability distributions of secrets and of added noise.
pub mod sampling;

/// Fully generic, backend-parametric test functions.
///
/// Backend crates instantiate these via the [`backend_test_suite!`] and
/// [`cross_backend_test_suite!`] macros.
pub mod test_suite;

/// Embedded safety contract documentation for backend implementors.
pub mod doc {
    /// Safety contract that all [`crate::oep`] trait implementations must uphold.
    ///
    /// Covers memory domains, alignment, rings, scratch lifetime, synchronization,
    /// aliasing, and the numerical contract.
    #[doc = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/docs/backend_safety_contract.md"))]
    pub mod backend_safety {
        pub const _PLACEHOLDER: () = ();
    }
}

/// Generator of the rotation subgroup of the Galois group `(Z/2NZ)*` of the cyclotomic ring
/// `Z[X]/(X^N + 1)`, `N >= 4`: the cyclic subgroup `<5>` of order `N/2`, whose
/// automorphisms are `X -> X^{5^k}`.
///
/// The group is the direct product of two distinct subgroups, `<5>` and the conjugation
/// subgroup `<-1>` that [`GALOIS_GENERATOR_CONJUGATION`] generates: they share only the
/// identity, so every element is `(-1)^c 5^k` for one `c` and one `k`.
pub const GALOIS_GENERATOR_ROTATION: u64 = 5;

/// Generator of the conjugation subgroup of the Galois group: the subgroup `<-1>` of order
/// two, whose automorphism is `X -> X^-1`.
///
/// It is distinct from the rotation subgroup `<5>` that [`GALOIS_GENERATOR_ROTATION`]
/// generates, and the two generate the group together.
pub const GALOIS_GENERATOR_CONJUGATION: i64 = -1;

/// Default memory alignment in bytes for all allocated buffers.
///
/// Set to 64 bytes to match the cache-line size of modern x86 processors
/// and the widest vector alignment a backend's loads require.
pub const DEFAULTALIGN: usize = 64;

fn is_aligned_custom<T>(ptr: *const T, align: usize) -> bool {
    (ptr as usize).is_multiple_of(align)
}

/// `rev_m(r)` of the [`api`] notation: the `log2(m)` low bits of `r` reversed, for `m` a
/// power of two and `r < m`.
pub fn bit_reverse(r: usize, m: usize) -> usize {
    debug_assert!(
        m.is_power_of_two() && r < m,
        "bit_reverse: r must be below the power of two m"
    );
    if m == 1 {
        0
    } else {
        r.reverse_bits() >> (usize::BITS - m.ilog2())
    }
}

/// Returns `true` if `ptr` is aligned to [`DEFAULTALIGN`] bytes.
pub fn is_aligned<T>(ptr: *const T) -> bool {
    is_aligned_custom(ptr, DEFAULTALIGN)
}

/// Reinterprets a `&[T]` as a `&[V]`.
///
/// # Safety (via assertions)
/// - `V` must not be zero-sized.
/// - The pointer must be aligned for `V`.
/// - The total byte length must be a multiple of `size_of::<V>()`.
pub fn cast<T, V>(data: &[T]) -> &[V] {
    assert!(size_of::<V>() > 0, "cast: target type V must not be zero-sized");
    let byte_len: usize = std::mem::size_of_val(data);
    assert!(
        byte_len.is_multiple_of(size_of::<V>()),
        "cast: byte length {} is not a multiple of target size {}",
        byte_len,
        size_of::<V>()
    );
    let ptr: *const V = data.as_ptr() as *const V;
    assert!(
        ptr.align_offset(align_of::<V>()) == 0,
        "cast: pointer {:p} is not aligned to {} bytes",
        ptr,
        align_of::<V>()
    );
    let len: usize = byte_len / size_of::<V>();
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

/// Reinterprets a `&mut [T]` as a `&mut [V]`.
///
/// # Safety (via assertions)
/// - `V` must not be zero-sized.
/// - The pointer must be aligned for `V`.
/// - The total byte length must be a multiple of `size_of::<V>()`.
pub fn cast_mut<T, V>(data: &mut [T]) -> &mut [V] {
    assert!(size_of::<V>() > 0, "cast_mut: target type V must not be zero-sized");
    let byte_len: usize = std::mem::size_of_val(data);
    assert!(
        byte_len.is_multiple_of(size_of::<V>()),
        "cast_mut: byte length {} is not a multiple of target size {}",
        byte_len,
        size_of::<V>()
    );
    let ptr: *mut V = data.as_mut_ptr() as *mut V;
    assert!(
        ptr.align_offset(align_of::<V>()) == 0,
        "cast_mut: pointer {:p} is not aligned to {} bytes",
        ptr,
        align_of::<V>()
    );
    let len: usize = byte_len / size_of::<V>();
    unsafe { std::slice::from_raw_parts_mut(ptr, len) }
}

/// Minimum allocation size for which the aligned allocator advises
/// transparent huge pages. Overridable via `POULPY_HUGEPAGE_MIN_BYTES`.
const HUGEPAGE_ADVISE_THRESHOLD: usize = 2 * 1024 * 1024;

#[cfg(all(target_os = "linux", not(miri)))]
fn hugepage_min_bytes() -> usize {
    use once_cell::sync::Lazy;
    static THRESH: Lazy<usize> = Lazy::new(|| {
        std::env::var("POULPY_HUGEPAGE_MIN_BYTES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(HUGEPAGE_ADVISE_THRESHOLD)
    });
    *THRESH
}

/// Addresses of the pages that the `size` bytes at `addr` touch.
#[cfg(all(target_os = "linux", not(miri)))]
fn touched_pages(addr: usize, size: usize, page_size: usize) -> Range<usize> {
    addr - addr % page_size..(addr + size).next_multiple_of(page_size)
}

/// `madvise(MADV_HUGEPAGE)` on the pages of a freshly-allocated range. The call
/// refuses an address inside a page, and glibc returns one for a large
/// allocation, because it puts a header at the start of the mapping. The range
/// is extended to the pages it touches: advice on a part of a mapping splits it,
/// and Linux limits the mappings of a process. Skipped if the size is below the
/// threshold. Failure is silently ignored — advisory only.
#[cfg(all(target_os = "linux", not(miri)))]
fn advise_hugepage(ptr: *mut u8, size: usize) {
    if size < hugepage_min_bytes() {
        return;
    }
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size <= 0 {
        return;
    }
    let pages = touched_pages(ptr.addr(), size, page_size as usize);
    // SAFETY: each page holds a byte of the allocation, so it is mapped, and the
    // advice does not change its contents.
    let _ = unsafe { libc::madvise(ptr.with_addr(pages.start).cast(), pages.len(), libc::MADV_HUGEPAGE) };
}

#[cfg(not(all(target_os = "linux", not(miri))))]
#[inline(always)]
fn advise_hugepage(_ptr: *mut u8, _size: usize) {}

/// Allocates zero-initialized storage of `size` elements of `T` with a custom
/// alignment.
///
/// `align` must be a power of two and `size * size_of::<T>()` a multiple of
/// it. Large allocations are advised for transparent huge pages on Linux
/// before the zero-fill. The buffer frees itself with this same layout.
///
/// # Panics
///
/// - If `T` is zero-sized.
/// - If `align` is not a power of two.
/// - If `align` is below the alignment of `T`.
/// - If `size * size_of::<T>()` is not a multiple of `align`.
pub fn alloc_aligned_custom<T: Copy + bytemuck::Zeroable>(size: usize, align: usize) -> AlignedVec<T> {
    AlignedVec::zeroed(size, align)
}

/// Allocates zero-initialized storage of `T` aligned to [`DEFAULTALIGN`] bytes.
///
/// The allocation is padded so that the total byte size is a multiple of
/// [`DEFAULTALIGN`], so the returned length can exceed `size`. This is the
/// primary allocation entry point for all layout types in the crate.
///
/// # Panics
///
/// Panics if `T` is zero-sized.
pub fn alloc_aligned<T: Copy + bytemuck::Zeroable>(size: usize) -> AlignedVec<T> {
    alloc_aligned_custom::<T>(
        (size * size_of::<T>()).next_multiple_of(DEFAULTALIGN) / size_of::<T>(),
        DEFAULTALIGN,
    )
}

/// Zeroes host bytes with volatile stores, which dead-store elimination keeps.
///
/// The fence keeps later memory accesses after the erasure. Other copies of
/// the bytes, such as a transfer's staging buffer, are not erased.
pub fn wipe_bytes(bytes: &mut [u8]) {
    // Word stores: volatile byte stores run several times slower than a fill.
    // SAFETY: every bit pattern is a valid `u64`.
    let (head, words, tail) = unsafe { bytes.align_to_mut::<u64>() };
    for byte in head.iter_mut().chain(tail.iter_mut()) {
        // SAFETY: `byte` is an exclusive reference to a live byte.
        unsafe { std::ptr::write_volatile(byte, 0) };
    }
    for word in words {
        // SAFETY: `word` is an exclusive reference to a live, aligned word.
        unsafe { std::ptr::write_volatile(word, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    #[cfg(all(target_os = "linux", not(miri)))]
    use super::touched_pages;
    use super::{bit_reverse, wipe_bytes};

    #[test]
    fn bit_reverse_reverses_the_low_bits() {
        assert_eq!(bit_reverse(0, 1), 0);
        assert_eq!(bit_reverse(1, 2), 1);
        assert_eq!(bit_reverse(0b001, 8), 0b100);
        assert_eq!(bit_reverse(0b0011, 16), 0b1100);
    }

    /// Fixed addresses, because some allocators only return page boundaries.
    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn touched_pages_covers_unaligned_buffers() {
        const PAGE: usize = 4096;
        let start = 8 * PAGE;
        // The buffer starts on a page boundary, and ends on one or not.
        assert_eq!(touched_pages(start, 2 * PAGE, PAGE), start..start + 2 * PAGE);
        assert_eq!(touched_pages(start, 2 * PAGE - 64, PAGE), start..start + 2 * PAGE);
        // It starts inside a page, and ends on a boundary or not.
        assert_eq!(touched_pages(start + 64, 2 * PAGE - 64, PAGE), start..start + 2 * PAGE);
        assert_eq!(touched_pages(start + 64, 2 * PAGE, PAGE), start..start + 3 * PAGE);
        // It lies inside one page.
        assert_eq!(touched_pages(start + 64, 64, PAGE), start..start + PAGE);
    }

    #[test]
    fn wipe_bytes_zeroes_an_unaligned_slice() {
        let mut bytes = [0xA5u8; 67];
        wipe_bytes(&mut bytes[3..61]);
        assert!(bytes[3..61].iter().all(|&b| b == 0), "a wiped byte is set");
        assert!(
            bytes[..3].iter().chain(&bytes[61..]).all(|&b| b == 0xA5),
            "a byte outside the slice changed"
        );
    }
}
