# Implementing GBFV operations

Public GBFV calls follow the [layering contract](../../../docs/guides/layering-contract.md):
`Module<BE>` implements the API traits of `poulpy_gbfv::api` for every backend that implements
the matching `*Impl` trait of `poulpy_gbfv::oep`. The crate selects no backend: each backend
crate wires its own types.

This file holds the rules every GBFV family shares. What one operation computes, its metadata
and its errors are on its API method; what one OEP family asks of an implementation is in its
trait's `# Safety`.

## Families

| OEP family | Body | Opt-in |
|---|---|---|
| `GBFVEncryptionImpl` | `reference/encryption.rs` (`GBFVEncryptionReference`) | `impl_gbfv_encryption_reference_full!` |
| `GBFVAddImpl` | `reference/add.rs` (`GBFVAddReference`) | `impl_gbfv_add_reference_full!` |
| `GBFVMulImpl` | `reference/mul.rs` (`GBFVMulReference`) | `impl_gbfv_mul_reference_full!` |
| `GBFVAutomorphismImpl` | `reference/automorphism.rs` (`GBFVAutomorphismReference`) | `impl_gbfv_automorphism_reference_full!` |
| `GBFVModSwitchImpl` | `reference/mod_switch.rs` (`GBFVModSwitchReference`) | `impl_gbfv_mod_switch_reference_full!` |
| `GBFVRaisePtxtModImpl` | `reference/raise_ptxt_mod.rs` (`GBFVRaisePtxtModReference`) | `impl_gbfv_raise_ptxt_mod_reference_full!` |
| `GBFVScaledTraceImpl` | `reference/scaled_trace.rs` (`GBFVScaledTraceReference`) | `impl_gbfv_scaled_trace_reference_full!` |
| `GBFVLinearTransformationImpl` | `reference/linear_transformation.rs` (`GBFVLinearTransformationReference`) | `impl_gbfv_linear_transformation_reference_full!` |
| `GBFVPolynomialEvaluationImpl` | `reference/polynomial_evaluation.rs` (`GBFVPolynomialEvaluationReference`) | `impl_gbfv_polynomial_evaluation_reference_full!` |
| `GBFVBootstrappingImpl` | `reference/bootstrapping/mod.rs` (`GBFVBootstrappingReference`); its mod raise, `reference/bootstrapping/mod_raise.rs` (`GBFVModRaiseReference`) | `impl_gbfv_bootstrapping_reference_full!` |
| `GBFVModUpImpl`, the seam of the mod raise, with no public operation | `reference/bootstrapping/mod_up.rs` (`GBFVModUpReference`) | `impl_gbfv_mod_up_reference_full!` |
| `GBFVEncodingImpl` | the contract blocks of its hooks; the API operations are derived defaults, `oep/derived/encoding.rs` | none |

`impl_gbfv_reference_full!` selects every family but the encoding, which the backend implements
beside it.

## Operands

- **Standard ring.** Every GBFV operand is on the standard ring: the families take no ring
  parameter, and a backend implements each once per type.
- **Ring elements in their subring.** A plaintext modulus, a plaintext or a constant of degree
  `n` stands for its embedding `X -> X^(N/n)` into the ring of degree `N` of the ciphertext it
  meets, as degree-`n` operands do in poulpy-hal.
- **`t` recorded on ciphertexts.** A ciphertext records its plaintext modulus
  (`GBFVInfos::ptxt_mod`), which encryption sets and a fresh allocation leaves unset. An
  operation refuses a ciphertext operand that records none, and operands, prepared plaintext
  moduli or scaled plaintexts that disagree on it (compared by value), before any write; its
  output records, after the last write, the modulus of its input, or the one its doc names
  (the mod raise and its mod up: the modulus of their mod raise; `switch_ptxt_mod`: its target). A
  refused call leaves the record of every operand unchanged.
- **Encoding stays free of `t`.** Encoding writes integer polynomials modulo `p^e` and reads
  them back with any signed coefficients; only the operations that fix a plaintext modulus
  (encryption, decryption, plaintext arithmetic) and the preparation of a multiplier, which
  flattens encoded constants modulo the defining modulus of their map, reduce modulo a
  plaintext modulus.

## Residues

Slot values cross between host and backend as `GBFVResidues`: residue `i` is `limbs`
little-endian 64-bit words, `limbs = ceil(bits(q) / 64)` for the encoder's modulus `q`. The
transfer hooks move this format byte for byte, and the host adapters
(`GBFVEncodingHostOps`) stage slots through it with one transfer each way. The layout holds
a modulus of any width; a backend may serve only moduli below a width it documents, panicking
when its plans are built for a wider one. Every in-tree backend serves `q < 2^256`, four words.

## Hooks

The encoding (`gbfv_encode_slots_with_plan`, `gbfv_decode_slots_with_plan`) is a pair of hooks
without a reference body: their contract blocks define the result, which every backend reaches
bit for bit, as a poulpy-hal basis operation.

- **Device ready.** A hook takes backend operands in the fixed formats (`GBFVResidues`, the
  digits of a GLWE) and only its plan constructor (`gbfv_encoding_plans_create`) takes host
  values. A plan is opaque, built once per encoder.
- **Private working format.** A hook picks its working format and its scratch use, which its
  `_with_plan_tmp_bytes` query covers, and writes nothing outside `res` and `scratch`.
- **Validated operands.** The API operations, derived defaults, validate operands before they
  call a hook; a hook relies on that validation, and its contract's `domain` lists the value
  preconditions no generic code can check, as caller obligations.
- **Compositions reach the selected hook.** The host adapters, the linear transformation
  encoding and bootstrapping call the hooks through the backend's selected implementation, so an
  override reaches every operation built on it.

## Errors

Every operation taking caller input returns `anyhow::Result`, refusing before any write;
sizing, allocation, carving and plan construction panic.
