# Poulpy-GPU-Portable

**Poulpy-GPU-Portable** provides GPU backends for Poulpy on [CubeCL](https://github.com/tracel-ai/cubecl): the NTT4x30 arithmetic of the CPU backends, bit-identical to `NTT4x30Portable`, on CUDA (`NTT4x30Cuda`), HIP (`NTT4x30Hip`) and wgpu (`NTT4x30Wgpu`: Metal, Vulkan, WebGPU).

It implements the extension traits of [`poulpy-hal`](https://github.com/poulpy-fhe/poulpy/tree/main/poulpy-hal) and, with `enable-core`, `enable-ckks`, `enable-blas`, `enable-gbfv`, `enable-bin-fhe` and `enable-mhe`, of [`poulpy-core`](https://github.com/poulpy-fhe/poulpy/tree/main/poulpy-core), [`poulpy-ckks`](https://github.com/poulpy-fhe/poulpy/tree/main/schemes/poulpy-ckks), [`poulpy-blas`](https://github.com/poulpy-fhe/poulpy/tree/main/libs/poulpy-blas), [`poulpy-gbfv`](https://github.com/poulpy-fhe/poulpy/tree/main/schemes/poulpy-gbfv), [`poulpy-bin-fhe`](https://github.com/poulpy-fhe/poulpy/tree/main/schemes/poulpy-bin-fhe) and [`poulpy-mhe`](https://github.com/poulpy-fhe/poulpy/tree/main/poulpy-mhe).

| Feature | Backend type | Requirement |
|---|---|---|
| `enable-cuda` | `NTT4x30Cuda` | CUDA toolkit |
| `enable-hip` | `NTT4x30Hip` | ROCm/HIP toolkit |
| `enable-metal`, `enable-vulkan`, `enable-wgpu` | `NTT4x30Wgpu` | a Metal, Vulkan or WebGPU device |
| `enable-core`, `enable-ckks`, `enable-blas`, `enable-gbfv`, `enable-bin-fhe`, `enable-mhe` | the scheme layers, on every backend type | none |

Normalization at radices above 62 bits uses host staging.
CKKS encoding and decoding of `f32`, `f64` and `Quad` run on the device with integer arithmetic, on every runtime, and return the bytes of the CPU backends.
Host adapters and SHIP selectors carve transform, shaping and range-check storage from the queried arena.
Direct calls on standalone device buffers reuse workspaces sized for the module's maximum degree.
Each pending encode holds its workspace until completion or cancellation. The plan retains the buffers for reuse.
The host fallback wipes its scalar and limb staging buffers on success, error and unwind.
The bounded PaCo and SHIP coefficient encodings run on the device for `f64`.
For `Quad` they download the public coefficient residues once and upload their portable sines and cosines once.
Packing, transforms and quantization run on the device.
The SHIP scratch query includes its phase table and batch of slot transforms. The PaCo query includes its block and slot transforms.
GBFV batching uses device transforms for plaintext moduli below `2^256`.
Encoding with a digit width above 64 and a modulus wider than 63 bits stages the balanced-digit conversion through the portable codec to check that each digit fits in an `i64`.
The first encoding or decoding at a slot count uploads its twiddles, and the first encoding on a slot layout its shaping table.
An encoding reads one word back from the device, the verdict of its range check, before it writes the plaintext. A refused encoding is repeated on the host, which names the value.
The standalone transforms also read a range verdict and use the portable transform when an intermediate can overflow. A slot decode skips this read when the plaintext scale and integer width bound the transform.
The host only receives the decoded slots, and averages those of a replicated plaintext.
Secrets and noise are drawn on the device by the sampling laws of `poulpy-hal`, and uniform masks as the contract of `vec_znx_fill_uniform_source` fixes them, so a seed gives the same values as on the CPU backends.
Scheme operations are the reference bodies of `poulpy-core`, `poulpy-ckks`, `poulpy-blas`, `poulpy-gbfv`, `poulpy-bin-fhe` and `poulpy-mhe`. The backend implements their step hooks with fused launches.
The gadget product adds, rotates and accumulates as it stores, or runs the first launch of its inverse transform. Products of several sources against one key share a launch that reads the key once. Most launches take every column of the ciphertext, and that of a gadget ciphertext copy takes every output column of an entry. The launch that normalizes an automorphism added to its operand also applies the automorphism and the addition. A square reads one prepared operand. Each launch writes a batch of giant-step products of a linear transformation, and the gadget operands of the batch share their launches. The normalization of a baby step applies its rotation.
For sums of products by constants (`glwe_mul_plain_sum` by plaintexts of degree 1, or of degree 2 over the standard ring), the kernel adds the terms as it normalizes each column. Long columns take multiple launches.
`glwe_mul_monomial_sum` multiplies a ciphertext by a sum of up to eight monomials.
For up to four terms, the same kernel can apply the rotations as it normalizes the sum.
A blind rotation under a block-binary key multiplies the accumulator by the keys and monomials of a block in one launch. A block of more than eight coefficients or a result of more than eight limbs over its columns takes multiple launches. The rotation reads the switched mask on the host. The preparation of an integer under such a key, with trace and tensor keys of one-limb digits, runs every step on up to 32 bits at once: one key switch before the extractions, then the rotations, the traces and the row expansion. Its scratch holds the ciphertexts of 32 bits whatever the integer.
The GPU backend can generate the CKKS bootstrapping keys and prepare them without moving them through the host.
SHIP key generation also keeps the dense secret and the keys on the device. The host writes the slots of each selector mask and the sparse secret, and reads one word per mask.
The kernels of the client run on a device without 64-bit integers, such as a WebGPU one, on pairs of 32-bit words and with the same bytes: the CKKS bootstrapping keys, and the encoding, encryption, decryption and decoding of the three schemes. Most kernels of the evaluation need 64-bit integers.
The binary-FHE client generates and prepares its keys, encrypts and decrypts on the device. The host uploads each encrypted word or bit, the seeds of the blind-rotation key, and one polynomial to prepare the keys, and reads each decrypted word.
A party of a multiparty protocol generates its shares on the device, also without 64-bit integers. The host only writes a small table before the first Gaussian flood of each `sigma` on a module. The finalization of a collective GGSW key needs 64-bit integers.
A Gaussian flood of bound above 64 is drawn in sequence within each chunk of 256 coefficients, so it runs one thread per chunk. A uniform flood runs one thread per coefficient.
A CPU backend such as `NTT4x30Portable` can also generate the keys and encrypt, and the GPU backend compiles the bootstrapping context, prepares the keys and bootstraps.

```bash
cargo test --release -p poulpy-gpu-portable --features enable-metal,enable-ckks,enable-blas,enable-gbfv,enable-bin-fhe,enable-mhe
cargo bench -p poulpy-gpu-portable --bench bootstrapping --features enable-metal,enable-ckks
cargo bench -p poulpy-gpu-portable --bench gbfv_bootstrapping --features enable-metal,enable-gbfv
```

### WebGPU browser tests

Use `Wgpu::initialize().await` before creating a module. The CKKS client awaits `ckks_encode_slots` or `ckks_encode_coeffs` and `ckks_decode_slots`, then reads the result with `buffer.data.download().await`.

From the workspace root with Chrome and ChromeDriver on the path, run the tests on SwiftShader with the same settings as CI.

```bash
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.129 --bin wasm-bindgen-test-runner
CHROMEDRIVER="$(command -v chromedriver)" \
WASM_BINDGEN_TEST_WEBDRIVER_JSON="$PWD/backends/poulpy-gpu-portable/tests/webdriver.json" \
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
cargo test --locked --target wasm32-unknown-unknown -p poulpy-gpu-portable \
  --features enable-wgpu,enable-ckks,enable-blas,enable-gbfv,enable-bin-fhe,enable-mhe --tests
```

### Vulkan client checks

Run the client tests in the debug profile to exercise overflow checks during kernel compilation. The release run includes the full-degree parity cases.

```bash
cargo test --locked -p poulpy-gpu-portable --features enable-vulkan,enable-ckks,enable-bin-fhe,enable-gbfv --lib -- \
  operations_match_the_cpu_bit_for_bit cosine_and_sine_match_libm dequantization_matches_the_host_codec \
  codec_uses_the_queried_arena client_stays_on_the_device coefficient_range_matches_portable \
  wide_radix_balances_across_words uploads_erase_their_host_copy encoding_stays_on_the_device \
  decoding_stays_on_the_device stay_on_the_device host_fallback_wipes_stages_on_success_and_refusal \
  match_portable_with_one_phase_transfer paco_encoding fhe_uint_prepare \
  blind_rotation_refuses_short_fused_scratch_before_writing --test-threads=1
cargo test --release --locked -p poulpy-gpu-portable --features enable-vulkan,enable-ckks,enable-bin-fhe,enable-gbfv --lib -- \
  paco_encoding ship_encoding slot_encoding --include-ignored --test-threads=1
```

The `standard` binary measures CKKS slot decoding and complex SHIP coefficient encoding on the selected device.

```bash
cargo bench --locked -p poulpy-gpu-portable --features enable-vulkan,enable-ckks --bench standard -- \
  'ckks_decode_slots_into/.*n=32768|ckks_ship_coeff_encodings/' --sample-size 20 --warm-up-time 1 --measurement-time 3 --noplot
```

### WebGPU client checks

With `enable-wgpu` alone among the runtimes, `POULPY_TEST_BROWSER=1` runs the tests on a device with the features and default limits of a browser. Add `cubecl/exclusive-memory-only` to the features to bind the buffers as in a browser. Only the tests whose kernels need no 64-bit integers pass there, such as `client_stays_on_the_device`, `bootstrapping_keys_stay_on_the_device` and `shares_stay_on_the_device`. Name them on the command line: a kernel the device refuses can also fail the tests that run after it.

See `docs/guides/backends.md` for the runtimes, graph replay and the module's tuning.
