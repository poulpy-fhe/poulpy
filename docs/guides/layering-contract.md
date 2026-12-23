# Layering contract

The arithmetic libraries (poulpy-hal, poulpy-core, poulpy-ckks, poulpy-bin-fhe,
poulpy-gbfv, poulpy-mhe and poulpy-blas) and poulpy-vhe share a dispatch model.
This file describes the shared model. Each crate's contracts doc lists its families and
its own rules, and links here.

## Layers

The table describes arithmetic operations. Proof operations use the handles described below.

| Layer | What it is |
|---|---|
| API trait | The public operation, implemented on `Module<BE>` (`GLWERotate`). |
| Delegate | The blanket `impl Api<BE> for Module<BE>`. It forwards every call, unchanged, to the backend's OEP method and checks nothing. |
| OEP family | An `unsafe` trait the backend implements (`GLWERotateImpl`); OEP means open extension point. Its methods take `module: &Module<Self>`, then the API method's parameters. |
| Reference | A public `<ApiTrait>Reference<BE[, Rg]>` trait, blanket-implemented on `Module<BE>`, whose `<op>_reference` methods define the result by composing lower-layer operations through their public APIs. |
| Derived default | The default body of an OEP method that composes operations of the same layer. It calls one `<op>_derived` function, which reaches its constituents through the backend's selected implementations: `#[doc(hidden)] pub` in poulpy-hal and poulpy-vhe, so that an override can fall back to it, and crate-private elsewhere, except a body a counting probe forwards to, `#[doc(hidden)] pub` with its `<op>_tmp_bytes_derived` query when it has one and re-exported from `oep`. |

A call runs `api -> delegate -> oep`. For composed arithmetic operations, reference and derived bodies
define the result. An OEP method forwards to the reference, inherits its derived
default, or is an override that reproduces one of them.

The API, delegate, OEP and layout modules name the `reference` module only in
opt-in macro bodies and rustdoc links. A helper that code outside `reference`
also calls (a check, a size, a placement) lives outside it, refusal checks in
`layouts/validation.rs` (`layouts/validate.rs` in poulpy-blas), and
`reference` imports it.

`poulpy-vhe` uses `Prover<P>` and `Verifier<P>` handles with `P: ProverBackend`.
An OEP method takes the receiving handle followed by the API arguments. Only operations
that use an arithmetic backend take `&Module<BE>` as the first argument after the handle.
Constructors, arena allocation and opening transfer have no handle receiver.
The [VHE operation map](../../poulpy-vhe/docs/vhe-contracts.md#operation-map) pairs the API
with each OEP family. Commitment and session feeding select an implementation per
arithmetic backend and ring. Derivation defaults to the selected feeds.
Whole-chain replay composes both rings' derivations and feeds in block order.
Verification selects one implementation per arithmetic backend and reads each
block's ring from the chain in the verifier's bindings.
Optional whole-chain proving selects one implementation per arithmetic backend. It can
compose session opening, replay and completion or use the backend's own schedule.
The API contracts define the basis operations and each proof backend
defines its own proof representation. The transparent `poulpy-vhe-oracle` evaluates the
statements directly for use in correctness tests.

The sealed `poulpy_core::oep::ReferenceCompositions` marker selects reference compositions
on the capturing wrapper. Declare the prerequisites and the reference bodies once per family
so that the explicit backend registration and the marker implementation use the same algorithms
and scratch queries. The wrapper can still delegate individual kernels to the base backend.

poulpy-hal has no reference layer. The contract blocks of `poulpy_hal::api`
define its basis operations, poulpy-cpu-portable implements them and the
independent poulpy-cpu-oracle checks them. Its derived bodies are
`#[doc(hidden)] pub` functions of `poulpy_hal::oep::derived`, so that a
backend override can fall back to them.

## Selecting an implementation

A backend implements every OEP family it serves, choosing exactly one of these
per family and ring:

- **The family's opt-in macro.** It implements every required method by
  forwarding it to the reference, and inherits every derived default:

  ```rust,ignore
  poulpy_core::impl_glwe_rotate_reference_full!(MyBackend);
  ```

  A family whose methods all have default bodies has
  `impl_<family>_derived_full!`, an empty `unsafe impl`. Each crate with reference families has one
  umbrella, `impl_<crate>_reference_full!`, that expands to its family macros;
  those of poulpy-core and poulpy-ckks cover the families serving both rings
  that their docs list, the backend adding the rest (the scalar-generic CKKS
  families) and the standard-only and cross-ring ones; poulpy-gbfv's forwards
  every family to its reference, polynomial evaluation and bootstrapping
  included, but its encoding hooks, which the backend implements beside it.
- **A hand-written `unsafe impl` of the family.** It implements basis operations
  directly and can keep or override derived defaults. In a family with a reference,
  it forwards the remaining required methods and their queries to that reference.

A macro and a hand-written implementation of the same family and ring exclude
each other, so a backend that replaces one family lists the macros of the other
families instead of the umbrella. Trait bounds and imports never select an
implementation of a backend. The capturing wrapper is the one exception: the
marker above selects its reference families.

A family serving both rings takes the ring last on its API, reference and OEP
traits (`GLWEKeyswitch<BE, Rg>`, `GLWEKeyswitchReference<BE, Rg>`,
`GLWEKeyswitchImpl<Rg>`) and is selected per ring: its macro, umbrellas
included, implements both rings from `($be)` and one from `($be, $ring)`. A
standard-only or cross-ring family has no ring to select, and its macro takes
only `($be)`, except the CKKS fold, whose input may be of either ring: it takes
that ring as its parameter, and its macro implements both input rings from
`($be)` and one from `($be, $ring)`, while its planning family
(`CKKSFoldLayoutImpl`) takes no ring.
The reference of one ring calls the families of that ring, so a backend
overriding a family serving both rings writes its `unsafe impl` for both rings,
generic over the ring (`unsafe impl<Rg: Ring> GLWEKeyswitchImpl<Rg>`) or for
one ring beside the macro's arm for the other:

```rust,ignore
unsafe impl poulpy_core::oep::GLWEKeyswitchImpl<Standard> for MyBackend {
    // The override and the forwarded required methods.
}
poulpy_core::impl_glwe_keyswitch_reference_full!(MyBackend, ConjugateInvariant);
```

An umbrella holding that family is replaced ring by ring: the untouched ring
keeps the umbrella's `($be, $ring)` arm, which already selects the family
there, and the overridden ring lists the umbrella's other family macros at
`($be, $ring)`.

Derived defaults call their constituents through the selected
implementations. An override of a constituent therefore reaches every
composition built on it, and an override of a derived method replaces that
method alone.

## What an override reproduces

The reference or derived body defines the result: values and rounding,
metadata and the canonical flag, input mutation, the refusals and their order,
and the order of random draws. An override reproduces it bit for bit. It
chooses only its kernels, its prepared representation and its scratch size.
An override that needs a different amount of scratch also overrides the
matching `_tmp_bytes` query, which reports at least what the body takes, and
its tests run it on exactly that budget.

Every override has a registered bit-exact parity test against the oracle or
against a backend already attested for those operations. Prepared and
transformed storage stays opaque: tests prepare each backend's objects
independently and compare the outputs of the operations that read them.

## Names in each crate

poulpy-core is the model above poulpy-hal: OEP methods share the API method's
name, references are traits, derived bodies are crate-private (probe targets aside), and each opt-in
macro is named after its OEP family (`GLWEAddImpl`:
`impl_glwe_add_reference_full!`). The crates name their layers as follows.

| Crate | OEP methods | Reference | Derived bodies | Opt-in macros |
|---|---|---|---|---|
| poulpy-hal | the API name | none | `#[doc(hidden)] pub fn <op>_derived` in `oep::derived` | `hal_impl_*!` in poulpy-cpu-portable |
| poulpy-vhe | the API name for backend operations, `vhe_opening_transfer` behind `TransferInto` | none | `oep` re-exports overridable defaults. Whole-chain replay and its query are crate-private compositions. | proof backends implement the OEP families directly |
| poulpy-core | the API name | `<Trait>Reference<BE[, Rg]>` | `pub(crate) fn <op>_derived` (`#[doc(hidden)] pub` for a probe target) | `impl_<family>_reference_full!`, `impl_<family>_derived_full!`, `impl_core_reference_full!` |
| poulpy-ckks | the API name; hooks: keyed `ckks_{rotate,conjugate}_with_key_*`, encoding `ckks_{quantize,dequantize}_coeffs_into`, `ckks_encoding_buffer_{slots_to_coeffs,coeffs_to_slots}_assign_with_plan`, `ckks_encoding_plan_cache` and `ckks_encoding_plans_create`, ModUp `ckks_encapsulated_mod_up` and `ckks_mod_up_first_factor`, PaCo `ckks_slot_product_assign`, SHIP `ckks_ship_mux_rotate` | `CKKS<Family>Reference<BE[, Rg]>` | `pub(crate) fn <op>_derived` (`#[doc(hidden)] pub` for a probe target) | `impl_<family>_reference_full!`, `impl_<family>_derived_full!`, `impl_ckks_reference_full!` (both-ring families) |
| poulpy-bin-fhe | the API name | `<Trait>Reference<BE>` | `pub(crate) fn <op>_derived` | `impl_<family>_reference_full!`, `impl_<family>_derived_full!`, group umbrellas `impl_<group>_reference_full!`, `impl_bin_fhe_reference_full!` |
| poulpy-gbfv | the API name; hooks without a reference, defined by their contract blocks: encoding `gbfv_encoding_plans_create`, `gbfv_encoding_with_plan_tmp_bytes`, `gbfv_{encode,decode}_slots_with_plan` | `GBFV<Family>Reference<BE>` | `pub(crate) fn <op>_derived` | `impl_<family>_reference_full!`, `impl_gbfv_reference_full!` |
| poulpy-mhe | the API name | `MHE<Thing>ProtocolReference<BE>`, `MHE<Pat>Reference<BE>` | `pub(crate) fn <op>_derived` | `impl_<family>_reference_full!`, `impl_mhe_reference_full!` |
| poulpy-blas | the API name; hooks `blas_<hook>` | `BlasMat<Family>Reference<BE, Rg>`, `BlasJklsReference<BE, Rg>`, `BlasEncodingReference<BE, Rg>` | `pub(crate) fn blas_<op>_derived` | `impl_<family>_reference_full!`, `impl_blas_reference_full!` |
