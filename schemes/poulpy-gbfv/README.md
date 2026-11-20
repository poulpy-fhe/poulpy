# poulpy-gbfv

`poulpy-gbfv` is the Poulpy crate implementing the GBFV (generalized BFV)
scheme, whose plaintext modulus is a ring element `t(X)` rather than an integer.

The crate currently exposes:

- `GBFVPlaintextModulus`: the element `t` in the smallest subring holding it,
  together with its inverse `numerator / characteristic` in lowest terms;
- `GBFVBatchEncoder<BE>`: the root of unity modulo `p^e` shared by the plaintext
  moduli over one prime `p`, and the backend's plans for every degree;
- `GBFVBootstrappingModuli<BE>`: the moduli `t`, `t^2`, `p` and `p^2` that bootstrapping
  switches between, with the one batch encoder of `t` they share;
- `GBFVBootstrappingSetup<BE>`: the precomputed material of ring or field bootstrapping
  without the keys (the SlotToCoeff and CoeffToSlot stages with their constants folded in,
  the polynomial of the digit extraction, the Galois elements of the keys), and
  `GBFVBootstrappingSetupPrepared<BE>`, the same uploaded for one ciphertext layout;
- `GBFVPlaintext`: an integer polynomial over core's `GLWEPlaintext`, in canonical
  digits, which encoding writes modulo `p^e` without reducing it modulo `t`;
- `GBFVResidues`: slot values in a fixed format, in backend storage;
- `GBFVEncodingOps`, the encoding operations on backend operands, and
  `GBFVEncodingHostOps`, their host-value adapters;
- `GBFVEncodingImpl`: the extension point a backend implements. Its working format
  stays private to its hooks;
- `GBFVCiphertext`: a GLWE ciphertext that records its plaintext modulus, and
  `GBFVPlaintextModulusPrepared`, the context of one ciphertext layout: the inverse of `t`
  on the torus and `t` as an integer polynomial, allocated and prepared on the module
  through `GBFVPlaintextModulusPreparedFactory`;
- `GBFVEncryptOps` and `GBFVDecryptOps`: secret-key encryption of a plaintext modulo
  `t`, the core encryption of the plaintext times the inverse of `t`, with no reduction
  modulo `t` needed, and decryption, which scales by `t` and rounds, giving a
  representative of the message modulo `t`, both on the backend, through the extension
  point `GBFVEncryptionImpl` and its reference implementation in `reference`;
- `GBFVAddOps`: addition of two ciphertexts under the same plaintext modulus, and of a
  plaintext to a ciphertext, scaled once on the backend by the inverse of `t` as encryption
  scales it into a `GBFVPlaintextScaled`, through the extension point `GBFVAddImpl` and its
  reference implementation in `reference`;
- `GBFVMulOps`: multiplication of a ciphertext by a plaintext, an integer polynomial,
  reduced modulo `t` once on the backend into a `GBFVPlaintextPrepared` (scaled by the
  inverse of `t` as encryption does, then by `t` and rounded as decryption does, the last
  step also on its own for a scaled plaintext), through
  the extension point `GBFVMulImpl` and its reference implementation in `reference`, and of
  two ciphertexts, `t` times their tensor reduced modulo 1 and relinearized with a core
  tensor key, also by a ciphertext prepared once with `t` in it (`GBFVCiphertextPrepared`),
  and squaring;
- `GBFVAutomorphismOps`: the automorphisms `X -> X^galois` that fix the plaintext modulus,
  `galois = 1` modulo the index of its cyclotomic field, with a core automorphism key, through
  the extension point `GBFVAutomorphismImpl` and its reference implementation in `reference`;
- `GBFVNoiseHostOps`: the remaining noise budget of a ciphertext, a host
  diagnostic computed as Magma's `NoiseBudget`;
- `GBFVPolynomialOps`: homomorphic evaluation of polynomials with integer coefficients,
  precomputed offline with each coefficient flattened modulo `t` (`GBFVPolynomialPrepared`),
  through the core BSGS engine with GBFV operations, through the extension point
  `GBFVPolynomialImpl`, whose default bodies compose the GBFV operations;
- `polynomial`: bootstrapping polynomials precomputed on the host: the lowest digit removal
  polynomial modulo `p^2` (ring bootstrapping) and the lookup table polynomial modulo `p`
  (field bootstrapping);
- `bootstrapping_constants`: the constants of bootstrapping on the host: `beta = p / t`, its
  square and the multipliers folded into the linear maps and polynomials;
- `eval_map`: sparse matrices over `Z / p^e`, Magma's factorized SlotToCoeff and
  CoeffToSlot maps, in the natural slot order, and the defining moduli of their stages, on
  the host;
- `GBFVLinearMapHostOps`: precomputation of slot-matrix linear maps (`GBFVLinearMap`), with
  an optional folding constant and defining modulus, on Magma's baby-step giant-step schedule;
- `GBFVLinearMapOps`: homomorphic evaluation of the precomputed linear maps
  (`GBFVLinearMapPrepared`) with core's BSGS evaluator, through the extension point
  `GBFVLinearMapImpl` and its reference implementation in `reference`;
- `GBFVGridOps`: the rounding of a ciphertext to the grid `(1 / M) Z` of an integer modulus
  (`GBFVGrid`), the core of the inner product of bootstrapping, through the backend hook of
  `GBFVGridImpl`;
- `GBFVInnerProductOps`: the inner product of bootstrapping, the rounding to the grid of `p`
  or `p^2` inside the sparse-secret encapsulation, through the extension point
  `GBFVInnerProductImpl`, whose default bodies compose the key switch and the grid rounding;
- `GBFVScaledTraceOps`: the scaled trace onto a subring, Magma's `RevScaledTrace`, the
  division interleaved with the trace, through the extension point `GBFVScaledTraceImpl` and
  its reference implementation in `reference`;
- `GBFVKeyswitchOps`: key switches of a ciphertext with one switching key, such as the
  sparse-secret encapsulation keys generated by `poulpy-ckks`, through the extension point
  `GBFVKeyswitchImpl` and its reference implementation in `reference`;
- `GBFVPtxtModSwitchOps`: the switch of a ciphertext between the bootstrapping moduli
  (`GBFVBootstrappingModulus`), which only changes the plaintext modulus it records, through
  the extension point `GBFVPtxtModSwitchImpl` and its reference implementation in `reference`;
- `test_suite`, behind the `test-utils` feature: the encoding, encryption,
  decryption, addition, multiplication, automorphism, key switch, grid rounding, inner product, scaled trace, polynomial, linear map and plaintext modulus switch tests, generic over the backend, registered with
  `gbfv_backend_test_suite!`, `gbfv_parity_test_suite!` and
  `gbfv_encryption_parity_test_suite!`.

Keys (secret, public, relinearization and automorphism keys) are generated with
`poulpy-core`, exactly as for CKKS, and the sparse-secret encapsulation keys of
bootstrapping with `poulpy-ckks` (`EncapsulationKeysLayout::generate_keys`).

Fallible operations return `anyhow::Result`.
