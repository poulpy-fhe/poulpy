# 🐙 Poulpy-HAL

**Poulpy-HAL** is a Rust crate that provides backend-agnostic layouts and trait-based low-level lattice arithmetic. This allows developers to implement lattice-based schemes generically, with the ability to plug in optimized backends (e.g. CPU, GPU, FPGA) at runtime.

The important design point is that the public API is centered on **backend-native borrows** rather than host byte slices. Shared crates should be written against `*ToBackendRef` / `*ToBackendMut` and the corresponding `...BackendRef` / `...BackendMut` view types. This remains true even for host backends: generic HAL-facing code should still go through `ToBackendRef` / `ToBackendMut`, not `to_ref()` / `to_mut()`. Host-view helpers are only escape hatches for explicitly host-side tasks.

## Crate Organization

### **poulpy-hal/layouts**

This module defines backend-agnostic layouts. There are two main categories: user-facing types and backend types. User-facing types, such as `vec_znx`, serve as both inputs and outputs of computations, while backend types, such as `svp_ppol` (a.k.a. scalar vector product prepared polynomial), are pre-processed, write-only types stored in a backend-specific representation for optimized evaluation. For example, in the FFT64 AVX2 CPU implementation, an `svp_ppol` (the prepared form of `scalar_znx`) is stored in the DFT domain with an AVX-optimized data ordering.

This module also provides helpers over these types, as well as serialization for the front-end types `scalar_znx`, `vec_znx` and `mat_znx`. Each stream opens with its ring's tag (`Ring::WIRE_TAG`, one byte), then its little-endian `u64` shape fields and byte length, then the coefficients; a reader refuses a stream of another ring with `InvalidData` before its coefficients.

#### Backend Model

Each backend defines:

- `OwnedBuf`: the backend-owned storage type
- `BufRef<'a>` / `BufMut<'a>`: backend-native shared and mutable borrows

This means a layout like `VecZnx<BE::OwnedBuf>` is the owned form, while:

- `VecZnxBackendRef<'a, BE>` is the shared backend-native borrow
- `VecZnxBackendMut<'a, BE>` is the mutable backend-native borrow

The generic adapter traits follow the same pattern:

- `VecZnxToBackendRef<BE>`
- `VecZnxToBackendMut<BE>`
- `VecZnxDftToBackendRef<BE>`
- `VecZnxDftToBackendMut<BE>`
- `SvpPPolToBackendRef<BE>`
- `SvpPPolToBackendMut<BE>`
- `VmpPMatToBackendRef<BE>`
- `VmpPMatToBackendMut<BE>`
- etc...

Host-visible code should construct `HostBytesBackend` views directly through backend-native `*ToBackendRef/*ToBackendMut` impls. Generic HAL compute code should still be written against backend views, not raw host slices.

#### Core Layouts

- `Module` owns the backend handle, transform tables and the PRNG choices for source streams and coefficient sampling.
- `ScalarZnx`: front-end scalar polynomial layout, mainly used for secrets and small plaintexts. Generic code typically consumes it through `ScalarZnxToBackendRef<BE>` / `ScalarZnxToBackendMut<BE>`.
- `VecZnx`: front-end vector-of-polynomials layout used for LWE/GLWE plaintexts and ciphertexts. Precision is represented by limbs in base `2^k`. Generic execution uses `VecZnxBackendRef` / `VecZnxBackendMut` via `VecZnxToBackendRef<BE>` / `VecZnxToBackendMut<BE>`.
- `MatZnx`: front-end matrix-of-polynomials layout, used for GGLWE and GGSW-style objects. Generic backends consume it through `MatZnxToBackendRef<BE>` / `MatZnxToBackendMut<BE>`.
- `VecZnxDft`: backend-specific prepared-domain representation of `VecZnx`. Its storage layout is backend-defined. The `with_limb_range_mut` helper can narrow a view only when the backend opts into `Backend::DFT_LIMBS_CONTIGUOUS`: each complete limb must occupy a contiguous byte region of equal size, with equal-sized column blocks in column order. Generic host `zero_at` also requires this capability. CPU backends satisfy the contract. Other layouts retain whole-object views and backend-defined operations. Unsupported narrowing or indexed zeroing panics before touching storage; core reference gadget-product and external-product bodies that narrow views reject incompatible backend instantiations at compile time.
- `VecZnxBig`: backend-specific big-coefficient representation, typically used after multiplication or convolution and later normalized back into `VecZnx`.
- `SvpPPol`: backend-specific prepared form of `ScalarZnx` for scalar-vector products.
- `VmpPMat`: backend-specific prepared form of `MatZnx` for vector-matrix products.
- `ScratchArena`: backend-native scratch view over a `ScratchOwned` buffer, used to carve typed temporary storage during execution.

---------

### **poulpy-hal/api**

This module provides the user-facing traits-based API of the hardware acceleration layer. These are the traits used to implement **`poulpy-core`**, **`poulpy-ckks`**, **`poulpy-bin-fhe`**, and any other crate built on Poulpy. These currently include the `module` instantiation, arithmetic over `vec_znx`, `vec_znx_big`, `vec_znx_dft`, `svp_ppol`, `vmp_pmat` and scratch space management.

At this layer, APIs are expected to be backend-generic. In practice that means:

- inputs and outputs are described via `*ToBackendRef` / `*ToBackendMut`
- prepared-domain objects (`VecZnxDft`, `SvpPPol`, `VmpPMat`, convolution prepared types) are treated as opaque backend-owned storage
- host-visible byte access is only required for explicitly host-side operations such as serialization, encoding, stats, or test/reference paths


---------

### **poulpy-hal/oep**

This module provides open extension points that can be implemented to provide a concrete backend to any crate built on **`poulpy-hal/api`** and **`poulpy-hal/layouts`**, including **`poulpy-core`**, **`poulpy-ckks`**, **`poulpy-bin-fhe`**, or any external project. The required methods define the backend implementation surface. HAL supplies backend-generic compositions in [`oep::derived`](./src/oep/derived.rs) as default bodies for operations that can be expressed using those methods and the supplied scratch. Backends may override these bodies with optimized kernels. Mutation variants whose signatures cannot provide the temporary storage needed by a composition remain required methods; each such exception is documented on its OEP method.

The `poulpy-cpu-portable` crate separately provides portable CPU kernels and host-storage helpers in `hal_defaults`. CPU backends can reuse these helpers while selecting their own low-level kernels; device backends implement the required methods for their native storage and inherit HAL's compatible derived compositions.


---------

### **poulpy-hal/delegates**

This module provides a link between the open extension points and public API, forwarding trait calls on `Module<BE>` to the matching per-family OEP trait implemented by `BE` (for example `HalVecZnxImpl`, `HalVmpImpl`, or `HalCnvImpl`).


---------

### **Rounding witnesses**

Pass `None` before scratch to normalize without requesting a witness. A witnessed call checks operand and witness shapes, rounding parameters, scratch and the storage of the selected columns before writing or consuming the transform. Backends put custom alignment and address checks in `Backend::try_check_znx_column`. `Backend::check_znx_column` panics with the same diagnostic. A storage adapter can forward both methods to its base backend. Host backends with ordinary word layouts can use `VecZnxShape::try_check_host_column`.

- `RoundingWitness::Sum` uses the ordinary scratch query. Wide normalization requires at least `a.size()` limbs, copies the full logical input column and zeroes any extra limbs. IDFT normalization writes the inverse plus the optional addend into a dense column of the input limb count.
- `RoundingWitness::Carry` takes a quotient and an optional remainder. Use `vec_znx_big_normalize_carry_tmp_bytes` with the result and quotient sizes and the full `rounding_remainder_size`, or zero if omitting the remainder. For a fused IDFT, use `vec_znx_idft_normalize_carry_tmp_bytes`, which also takes the source limb count. The carry source radix must be in `1..=62`.

---------

### **Public encoder declarations**

Enable `capture` on `poulpy-ckks` or `poulpy-bin-fhe` to have that scheme report each public column after encoding and before its first use. Both features enable `poulpy-hal/capture`. Enabling only the HAL feature exposes the hook without enabling calls in either scheme.

A tracing backend can implement `Backend::declare_encoded` to distinguish a fixed `EncodedRole::Constant` from a per-input `EncodedRole::Plaintext`. The default method does nothing. `impl_backend_from!` forwards declarations to the underlying backend.

---------

### **poulpy-hal/prng** and **poulpy-hal/sampling**

A `Source` draws seed bytes. A sampler expands a seed into coefficients. HAL names the generators with `PRNGId`, and the backend implements their streams. `STREAM_CHUNK` counts the coefficients served by one full chunk.

| Choice | Applies to |
|---|---|
| `module.prng()` | The default stream opened by `module.source(seed)` |
| `module.sampling_prngs().uniform` | Fresh uniform coefficients, including mask columns |
| `module.sampling_prngs().noise` | Narrow and wide noise draws, including flooding |
| `module.sampling_prngs().secret` | Distribution draws for long-lived and ephemeral secrets |

`PRNGId::Poseidon2` identifies width-12 Poseidon2 over the Goldilocks field. The CPU backends and oracle provide it with the optional `enable-poseidon2` feature. By default they use ChaCha8 and omit Plonky3. The portable backend and oracle share Plonky3's permutation and constants. Parity checks cover stream construction and sampling. The GPU currently has device kernels only for ChaCha8.

`Module::new(n)` uses ChaCha8 throughout. `Module::with_prng::<P>(n)` selects one generator for all four choices. Use `with_sampling_prngs` to keep the default ChaCha8 source, or `with_prngs(n, source_id, sampling)` to select the source independently. For example, a backend supporting both generators can draw private coefficients under Poseidon2 while preserving the default seed stream and uniform masks.

```rust,ignore
use poulpy_hal::prng::{PRNGId, SamplingPrngs};

let sampling = SamplingPrngs {
    uniform: PRNGId::ChaCha8,
    noise: PRNGId::Poseidon2,
    secret: PRNGId::Poseidon2,
};
let module = Module::<B>::with_sampling_prngs(n, sampling);
```

`module.source_under(id, seed)` selects the stream of seeds only. `ModuleSource` provides both source constructors on generic modules. `Source::branch` keeps the parent generator. Each PRNG erases its state on drop.

For reproducible masks stored as untagged public seeds, `module.public_mask_source(seed)` fixes both the seed stream and the expansion of each column to ChaCha8. This binding follows the source across modules and branches.

Backends that support runtime selection implement `HalSamplingPrngs` to prepare each distinct generator once before creating the module. Unsupported IDs are refused with `prng::refuse_prng`. The independent backend checks each sampling family against its own streams.

---------

### Pipeline Example

```mermaid
flowchart TD
    A[VecZnx] -->|DFT|B[VecZnxDft]-->E
    C[ScalarZnx] -->|prepare|D[SvpPPol]-->E
    E{SvpApply}-->VecZnxDft-->|IDFT|VecZnxBig-->|Normalize|VecZnx
```

### E2E Dispatch Example

User-facing backend-native call:

```rust,ignore
use poulpy_hal::{
    api::VecZnxAdd,
    layouts::{Module, VecZnxBackendMut, VecZnxBackendRef},
};
use poulpy_cpu_avx::FFT64Avx;

let module = Module::<FFT64Avx>::new(1 << 12);
module.vec_znx_add(2, &mut res, 0, &a, 0, &b, 0); // columns 0 and 1
```

Delegate in `poulpy-hal`, generic over the operands' ring `Rg` (`Standard` or `ConjugateInvariant`):

```rust
impl<BE, Rg: Ring> VecZnxAdd<BE, Rg> for Module<BE>
where
    BE: Backend<ZnxWord = i64> + HalVecZnxImpl<Rg>,
{
    fn vec_znx_add(
        &self,
        cols: usize,
        res: &mut VecZnxBackendMut<'_, BE, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'_, BE, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'_, BE, Rg>,
        b_col: usize,
    ) {
        BE::vec_znx_add(self, cols, res, res_col, a, a_col, b, b_col)
    }
}
```

Backend implementation, once over both rings (the CPU helper macros bind required methods to CPU kernels for the ring they are given and leave HAL compositions inherited where appropriate):

```rust
unsafe impl<Rg: Ring> HalVecZnxImpl<Rg> for FFT64Avx
where
    Self: ZnxAutomorphism<Rg>,
{
    poulpy_cpu_portable::hal_impl_vec_znx_without_normalize!(Rg);
    poulpy_cpu_portable::hal_impl_vec_znx_normalize!(Rg);
}
```

The macros check every column of a call, then run the CPU helper on each (excerpt from `HalVecZnxDefault` of `poulpy-cpu-portable`):

```rust
pub trait HalVecZnxDefault<Rg: Ring = Standard>: Backend<ZnxWord = i64>
where
    Self::OwnedBuf: HostDataMut,
{
    fn vec_znx_add_default<'a>(
        _module: &Module<Self>,
        res: &mut VecZnxBackendMut<'_, Self, Rg>,
        res_col: usize,
        a: &VecZnxBackendRef<'a, Self, Rg>,
        a_col: usize,
        b: &VecZnxBackendRef<'a, Self, Rg>,
        b_col: usize,
    ) where
        Self: ZnxAdd + ZnxCopy + ZnxZero,
        for<'x> Self::BufMut<'x>: HostDataMut,
        for<'x> Self::BufRef<'x>: PartialEq + Eq + Sized + Default + AsRef<[u8]> + Sync,
    {
        vec_znx_add_portable::<Self, Rg>(res, res_col, a, a_col, b, b_col);
    }
}
```

The CPU helper uses host-storage traits because it implements CPU arithmetic. The public API and HAL's `oep::derived` compositions operate through backend-native views.

### Host Views vs Backend Views

As a rule of thumb:

- use `*ToBackendRef` / `*ToBackendMut` in public HAL-facing compute APIs, including when the backend itself is host-resident
- treat `to_ref()` / `to_mut()` as host-view escape hatches, not as the normal API for generic backend code

Examples of legitimate host-side use:

- serialization and deserialization
- encoding / decoding helpers
- reference arithmetic that directly manipulates `&[i64]`
- tests that compare host materialized values

Interfacing a device backend with the host should happen through backend transfer hooks such as `from_host_bytes`, `to_host_bytes`, `copy_from_host`, and `copy_to_host`, or through higher-level `upload_*` / `download_*` APIs built on top of them.

Examples of backend-native use:

- `VecZnx -> VecZnxDft`
- `ScalarZnx -> SvpPPol`
- `MatZnx -> VmpPMat`
- pointwise ops in prepared domains
- backend scratch allocation and subview carving

### Backend Interoperability

Backends are also expected to define how values move between host memory and backend-owned storage.

At the raw buffer level, every backend implements:

- `Backend::from_host_bytes`
- `Backend::to_host_bytes`
- `Backend::copy_from_host`
- `Backend::copy_to_host`

These are the fundamental upload/download hooks used to move layout storage across the host/backend boundary. For example:

```rust
use poulpy_gpu_portable::NTT4x30Cuda;
use poulpy_hal::layouts::Backend;

let gpu_buf = NTT4x30Cuda::from_host_bytes(host_bytes);
let roundtrip = NTT4x30Cuda::to_host_bytes(&gpu_buf);
```

For cross-backend buffer transfer, `poulpy-hal` provides the buffer traits `CopyToHost` / `CopyFromHost` and the free function built on them:

```rust
pub fn transfer_buf_into<S: CopyToHost + ?Sized, D: CopyFromHost + ?Sized>(src: &S, dst: &mut D);
```

They are implemented by the buffer, not the backend, so no backend pair is ever named. One copy whenever either side is host-visible; only device to device stages through the host.

At the structured layout level, `poulpy-core::api::TransferInto` moves typed values such as `GLWE`, `LWE`, `GGLWE`, `GGSW` and prepared keys into a destination the caller has already allocated: `src.transfer_into(&mut dst)`. It checks the full shape, not just the byte count.

In practice:

- use `from_host_bytes` / `to_host_bytes` when you need a low-level buffer bridge
- implement `CopyToHost` / `CopyFromHost` on a new buffer type to make it transferable
- use `TransferInto` in higher-level code that moves full typed objects between backends

## Tests

A fully generic cross-backend test suite is available in [`src/test_suite`](./src/test_suite).
