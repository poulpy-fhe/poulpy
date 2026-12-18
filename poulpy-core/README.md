# 🐙 Poulpy-Core

**Poulpy-Core** is a Rust crate built on **`poulpy-hal`**, providing scheme- and backend-agnostic Module-LWE-based homomorphic encryption building blocks.

## Getting Started

`poulpy-core` exposes its public API as soon as the crate is imported. Backend
crates own the feature flags that wire concrete implementations into that API.

```sh
cargo test -p poulpy-core
```

The backend conformance tests are instantiated and run by the crates that
provide the implementations.

`poulpy-core` is backend-agnostic. Backend crates provide the `BE` used by
`poulpy_hal::layouts::Module<BE>` and select reference implementations or derived defaults
one operation family at a time. The public traits live in `poulpy_core::api`.

## Crate organization

```text
public API → delegates → backend *Impl
                            ├─ reference → HAL operations
                            └─ derived   → other core operations
```

| Module | Role |
|--------|------|
| `api` | Safe public operations on ciphertexts, plaintexts and keys. |
| `delegates` | Dispatches public operations through the backend's `*Impl` traits. |
| `oep` | Defines backend hooks, derived defaults and explicit opt-in macros. |
| `reference` | Reusable algorithms built from HAL operations. |
| `test_suite` | Shared parity and scheme/noise tests instantiated by backend crates. |

Core follows HAL's distinction between reference and derived implementations.
`GLWERotateReference` rotates each ciphertext polynomial through HAL.
GGSW rotation is derived from GLWE rotation on each row, so it uses the backend's
selected GLWE rotation.

Backends implement `*Impl` traits directly. Family macros can supply the
reference methods; derived methods already have default bodies. Derived helpers
are crate-private and are selected through those defaults. Reusing a
reference helper does not automatically select it for public dispatch. A backend
can replace one method and forward its companions to the reference helper.
See the [OEP rustdoc](src/oep/mod.rs) and [backend guide](docs/core-contracts.md).

Backend-specific fusion and representations belong in backend crates. Some
reference digit-product/external-product bodies require
`Backend::DFT_LIMBS_CONTIGUOUS`; their compile-time guards identify the operation
to override when an alternate layout cannot provide partial limb views. Generic
execution transfers logical inputs and outputs through the HAL; host-only noise
diagnostics remain separate.

Parity compares caller-selected backends on the same logical inputs. A validated
backend can bootstrap another for the same operations and parameter ranges.
Each backend prepares its own keys and allocates its own
advertised scratch budget; tests compare integer results and metadata, never
opaque prepared bytes. Secrets and noise are drawn by the sampling operations of
`poulpy-hal`, whose laws fix the values a seed gives, and its sampling suite
tests them. Encryption composition parity compares the pair directly, on the
same seeds.

## Layouts

This crate defines three categories of layouts for `LWE`, `GLWE`, `GGLWE`, and `GGSW` objects (and their derivatives), all instantiated using **`poulpy-hal`** layouts. Each serves a distinct purpose:

* **Unprepared** → Front-end, serializable layouts. These are backend-agnostic and act as inputs/outputs of computations (e.g., `GLWEAutomorphismKey`).
* **Compressed** → Compact serializable variants of the unprepared layouts. They are not usable for computation but significantly reduce storage size (e.g., `GLWEAutomorphismKeyCompressed`).
* **Prepared** → Backend-optimized, opaque layouts prepared for backend-specific computation. These store preprocessed data for efficient execution on a specific backend (e.g., `GLWEAutomorphismKeyPrepared`).

Host-resident **unprepared** and **compressed** layouts provide `WriterTo` and `ReaderFrom` implementations where their data supports host access, allowing serialization with `Write` and `Read`. A stream carries its ring, and a reader of the other ring refuses it:

```rust
pub trait WriterTo {
    fn write_to<W: Write>(&self, writer: &mut W) -> Result<()>;
}

pub trait ReaderFrom {
    fn read_from<R: Read>(&mut self, reader: &mut R) -> Result<()>;
}
```

### Example Workflow

```mermaid
flowchart TD
    A[GLWEAutomorphismKeyCompressed]-->|decompress|B[GLWEAutomorphismKey]-->|prepare|C[GLWEAutomorphismKeyPrepared]
```

Use the module factories to allocate unprepared and prepared objects. Given a
compressed automorphism key and `module: &Module<BE>`:

```rust,ignore
let mut key = module.glwe_automorphism_key_alloc_from_infos(&compressed);
module.glwe_automorphism_key_decompress(&mut key, &compressed);
let mut prepared = module.glwe_automorphism_key_prepared_alloc_from_infos(&key);
let mut scratch = ScratchOwned::<BE>::alloc(
    module.glwe_automorphism_key_prepare_tmp_bytes(&key),
);
module.glwe_automorphism_key_prepare(&mut prepared, &key, &mut scratch.borrow());
```

The decompression and preparation traits come from `poulpy_core::api`, the
unprepared allocation traits from `poulpy_core::layouts`, and scratch allocation
and borrowing traits from `poulpy_hal::api`.

### Rings

Every ciphertext, key, plaintext and secret layout takes its ring as its last type parameter, `Rg: Ring = Standard`
(`GLWE<D, W, Rg>`, `GLWEPrepared<D, BE, Rg>`), except the keys only standard-only and cross-ring operations
produce and consume (the LWE switching key, the keys between LWE and GLWE, the conjugate-invariant keys), which
are standard-ring keys without a ring parameter. `Standard` is `Z[X]/(X^n + 1)`;
`ConjugateInvariant` is the ring of `n` coefficients fixed by `X -> X^-1` in
`Z[X]/(X^(2n) + 1)`, of cyclotomic order `4n`. One module serves both rings and an
operation takes operands of one ring. A type or trait path that leaves the ring out names
`Standard`; a call taking the ring as a method generic (allocation, carving) names it, on either
ring, unless the type of its result fixes it. The ring enters a call as follows, shown on the
conjugate-invariant ring with `module: Module<BE>`:

| Call | Ring | Example |
|------|------|---------|
| Operations | the trait's (`GLWEAdd<BE, Rg>`), inferred from the operands | `module.glwe_add_into(&mut res, &a, &b)` |
| Unprepared allocation and scratch carving | the last method generic | `module.glwe_alloc::<ConjugateInvariant>(base2k, k, rank)`, `module.glwe_alloc_from_infos::<_, ConjugateInvariant>(&infos)`, `scratch.borrow().take_glwe_scratch::<_, ConjugateInvariant>(&infos)` |
| Prepared factories | the trait's (`GLWEPreparedFactory<BE, Rg>`) | `<Module<BE> as GLWEPreparedFactory<BE, ConjugateInvariant>>::glwe_prepared_alloc_from_infos(&module, &infos)` |
| Queries of ringed traits (`*_tmp_bytes`, `*_galois_elements`) | the trait's | `<Module<BE> as GLWEEncryptSk<BE, ConjugateInvariant>>::glwe_encrypt_sk_tmp_bytes(&module, &infos)` |

Generic code bounding `Module<BE>` by one ring's trait (`Module<BE>: GLWEEncryptSk<BE, Rg>`)
calls these queries and factories as methods. On a concrete module both rings' impls
apply, so the call names the trait as above, or a typed destination fixes the ring of
a factory (`let ct: GLWEPrepared<_, BE, ConjugateInvariant> = module.glwe_prepared_alloc_from_infos(&infos);`).
Byte counts of unprepared layouts (`GLWEBytesOf`) take no ring.

---

## Encryption & Decryption

* **Encryption** → Secret-key encryption for LWE, GLWE, GGLWE, GGSW and the
  evaluation/switching keys exposed by `poulpy_core::api`; public-key encryption
  for GLWE. Compressed encryption is exposed for GLWE, GGLWE, GGSW and
  automorphism/switching/tensor keys. Other compressed layouts, including
  `LWECompressed`, provide decompression without a matching public
  compressed-encryption operation.
* **Decryption** → Available for `LWE`, `GLWE`, LWE matrices and GLWE tensors.
  `GGLWE` and `GGSW` objects contain GLWE entries that can be decrypted individually.
* **Scratch** → Encryption, key generation, decryption and noise measurement
  erase the scratch they were given before returning (`ScratchArena::wipe`
  over their own `_tmp_bytes`, through `Backend::wipe_view`), so no
  secret-derived temporary outlives the call.

```rust
let mut atk = module.glwe_automorphism_key_alloc_from_infos(&key_layout);
module.glwe_automorphism_key_encrypt_sk(&mut atk, ...);
module.glwe_decrypt(&atk.at(row, 0), ...);
```
## Keyswitching, Automorphism & External Product

Keyswitching, automorphisms and external products are supported for all ciphertext types where they are well-defined.
This includes subtypes such as `GLWEAutomorphismKey`.

For example:

```rust
module.glwe_external_product(...);
module.ggsw_automorphism(...);
```

---

## Additional Features

* Ciphertexts: `LWE` and `GLWE`
* `GLWE` ring packing
* `GLWE` trace
* Noise analysis for `GLWE`, `GGLWE`, `GGSW`
* Basic operations over `GLWE` ciphertexts and plaintexts
* The sealed `oep::ReferenceCompositions` marker selects reference families under their individual lower bounds.
Only `Capturing<B>` implements it with the `capture` feature.
Ordinary backends keep their explicit macros and overrides.
* Operations on the capturing backend of `poulpy-vhe`, behind the `capture` feature: every operation of the crate runs on `Capturing<BE>` as it runs on `BE`, on the operands of `BE`, and reports its normalizations and its samplings to a tap
* Proofs of the operations of the crate with `poulpy-vhe`, behind the `vhe` feature, which turns `capture` on: what a prover and a verifier need of a `GLWE` and of a `GGLWE` evaluation key, by role, and the circuits of the secret-key `GLWE` encryption and of the `GLWE` key switch, written by hand

---

## Tests

Shared backend conformance suites are available in [`src/test_suite`](./src/test_suite).
Concrete backend crates instantiate the noise suite through
`core_backend_test_suite!` and deterministic parity through
`core_parity_test_suite!`. Encryption parity uses
`core_encryption_parity_test_suite!`. Both parity macros accept explicit
`backend_ref` and `backend_test` types, and `core_parity_test_suite!` runs on
the conjugate-invariant ring with `ring = ::poulpy_hal::layouts::ConjugateInvariant`.
The [backend guide](docs/core-contracts.md) describes the implementation and
testing requirements.

Useful commands:

```sh
cargo test -p poulpy-core
```
