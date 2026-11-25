//! GBFV bootstrapping at the `N = 2^14` parameter sets of `poulpy-gbfv` ([`GBFVN14Params`]).
//!
//! Ring and field bootstrapping, each without a schedule and on the schedule preset of the set,
//! and each step they are built from, on the input the bootstrapping computes for it
//! ([`GBFVBootstrappingRun::step_input`]): the SlotToCoeff and CoeffToSlot stages
//! (`gbfv_linear_map_apply_into`), the inner product with its grid rounding
//! (`gbfv_inner_product`), the scaled trace (`gbfv_scaled_trace_assign`) and the polynomial
//! (`gbfv_polynomial_evaluate`). The precision and plaintext-modulus switches between the steps
//! are not timed. A point builds the setup, the keys of a seeded secret and an encryption once,
//! on the benchmarked backend ([`OnBackend`]) or, with the secret, keys and encryption on a client
//! backend and only the work on the benchmarked one timed ([`WithClient`]), and a bootstrapping is
//! verified before it is timed.

use std::{cell::RefCell, marker::PhantomData, rc::Rc};

use criterion::{Bencher, BenchmarkId, Criterion, measurement::Measurement, measurement::WallTime};
use poulpy_core::layouts::{Degree, GGLWEPreparedToBackendRef, GLWELayout};
use poulpy_gbfv::{
    api::{
        GBFVBootstrappingOps, GBFVInnerProductOps, GBFVLinearMapHostOps, GBFVLinearMapOps, GBFVMulOps, GBFVPolynomialOps,
        GBFVScaledTraceOps,
    },
    layouts::{GBFVBootstrappingKeys, GBFVCiphertextAlloc, GBFVCiphertextOwned, GBFVLinearMapPrepared},
    oep::{GBFVBootstrappingImpl, GBFVEncryptionImpl, GBFVPolynomialImpl},
    test_suite::{GBFVBootstrappingRun, GBFVBootstrappingStep, GBFVEncryptionTestModule, GBFVN14Params},
};
use poulpy_hal::{
    api::{ModuleNew, ModuleSynchronize, ScratchOwnedAlloc, ScratchOwnedBorrow},
    layouts::{HostStaged, Module, ScratchOwned},
};

use crate::{
    BenchOp, backend_name, bench_ops,
    schemes::params::{GbfvBootstrappingBenchParams, default_bench_params_gbfv_bootstrapping},
    timed,
};

/// The degree of the `N = 2^14` parameters.
const N: usize = 1 << 14;

/// A parameter set of the GBFV bootstrapping targets, as a marker type: a target runs the points
/// of [`default_bench_params_gbfv_bootstrapping`] on `SET`.
pub trait GBFVBenchSet: 'static {
    /// The parameter set.
    const SET: GBFVN14Params;
}

/// [`GBFVN14Params::MAGMA`], which every backend takes.
pub struct GBFVMagmaSet;

impl GBFVBenchSet for GBFVMagmaSet {
    const SET: GBFVN14Params = GBFVN14Params::MAGMA;
}

/// [`GBFVN14Params::NTT`], for the NTT backends.
pub struct GBFVNttSet;

impl GBFVBenchSet for GBFVNttSet {
    const SET: GBFVN14Params = GBFVN14Params::NTT;
}

/// The backend a GBFV bootstrapping runner asks for.
pub trait GBFVBenchBackend: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl + 'static {}

impl<BE> GBFVBenchBackend for BE where BE: GBFVEncryptionImpl<ZnxWord = i64> + GBFVBootstrappingImpl + GBFVPolynomialImpl + 'static
{}

/// The module a GBFV bootstrapping runner asks for.
pub trait GBFVBenchModule<BE: GBFVBenchBackend>:
    ModuleNew<BE>
    + ModuleSynchronize<BE>
    + GBFVCiphertextAlloc<BE>
    + GBFVEncryptionTestModule<BE>
    + GBFVLinearMapHostOps<BE>
    + GBFVLinearMapOps<BE>
    + GBFVPolynomialOps<BE>
    + GBFVMulOps<BE>
    + GBFVBootstrappingOps<BE>
    + GBFVInnerProductOps<BE>
    + GBFVScaledTraceOps<BE>
{
}

impl<BE: GBFVBenchBackend, M> GBFVBenchModule<BE> for M where
    M: ModuleNew<BE>
        + ModuleSynchronize<BE>
        + GBFVCiphertextAlloc<BE>
        + GBFVEncryptionTestModule<BE>
        + GBFVLinearMapHostOps<BE>
        + GBFVLinearMapOps<BE>
        + GBFVPolynomialOps<BE>
        + GBFVMulOps<BE>
        + GBFVBootstrappingOps<BE>
        + GBFVInnerProductOps<BE>
        + GBFVScaledTraceOps<BE>
{
}

/// How a point builds its [`GBFVBootstrappingRun`]: on the evaluated backend alone
/// ([`OnBackend`]), or with a client backend that holds the secret ([`WithClient`]).
pub trait GBFVRunBuilder<BE: GBFVBenchBackend>: 'static {
    /// The run of the point `params` for `module`.
    fn build(module: &Module<BE>, params: &GbfvBootstrappingBenchParams) -> GBFVBootstrappingRun<BE>;
}

/// The evaluated backend generates the keys, encrypts and decrypts:
/// [`GBFVBootstrappingRun::n14_with_params`].
pub struct OnBackend;

impl<BE: GBFVBenchBackend> GBFVRunBuilder<BE> for OnBackend
where
    Module<BE>: GBFVBenchModule<BE>,
{
    fn build(module: &Module<BE>, params: &GbfvBootstrappingBenchParams) -> GBFVBootstrappingRun<BE> {
        GBFVBootstrappingRun::n14_with_params(module, params.ring, params.scheduled, &params.set)
    }
}

/// The client backend `BC` samples the secret, generates the keys, encrypts and decrypts, and
/// the evaluated backend receives the keys and the input:
/// [`GBFVBootstrappingRun::n14_with_client`].
pub struct WithClient<BC>(PhantomData<fn() -> BC>);

impl<BE: GBFVBenchBackend, BC: GBFVBenchBackend> GBFVRunBuilder<BE> for WithClient<BC>
where
    Module<BE>: GBFVBenchModule<BE>,
    Module<BC>: GBFVBenchModule<BC>,
    BE: HostStaged,
    BC: HostStaged,
{
    fn build(module: &Module<BE>, params: &GbfvBootstrappingBenchParams) -> GBFVBootstrappingRun<BE> {
        GBFVBootstrappingRun::n14_with_client(
            module,
            Module::<BC>::new(N as u64),
            params.ring,
            params.scheduled,
            &params.set,
        )
    }
}

/// `gbfv_ring_bootstrap` of the point, its result verified before it is timed: needs a point
/// of ring bootstrapping without a step.
pub fn runner_gbfv_ring_bootstrap<BE, B, M>(bencher: &mut Bencher<'_, M>, params: &GbfvBootstrappingBenchParams)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    M: Measurement,
{
    bootstrap::<BE, B, M>(bencher, params, "gbfv_ring_bootstrap");
}

/// `gbfv_field_bootstrap` of the point, its result verified before it is timed: needs a point
/// of field bootstrapping without a step.
pub fn runner_gbfv_field_bootstrap<BE, B, M>(bencher: &mut Bencher<'_, M>, params: &GbfvBootstrappingBenchParams)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    M: Measurement,
{
    bootstrap::<BE, B, M>(bencher, params, "gbfv_field_bootstrap");
}

fn bootstrap<BE, B, M>(bencher: &mut Bencher<'_, M>, params: &GbfvBootstrappingBenchParams, op: &'static str)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    M: Measurement,
{
    let params: GbfvBootstrappingBenchParams = *params;
    timed::<BE, M, _>(bencher, op, &params, move || {
        let module: Module<BE> = Module::<BE>::new(N as u64);
        let run: GBFVBootstrappingRun<BE> = B::build(&module, &params);
        let (mut dst, mut scratch) = bootstrap_buffers(&module, &run, params.ring);
        // The first call is verified before any is timed.
        bootstrap_once(&module, &run, &mut dst, &mut scratch, params.ring);
        let budget: f64 = run.check(&module, &dst);
        println!(
            "PRECISION backend={} op={op} params={params} noise_budget={budget:.1}b",
            backend_name::<BE>()
        );
        Box::new(move || {
            bootstrap_once(&module, &run, &mut dst, &mut scratch, params.ring);
            module.synchronize();
        })
    });
}

/// The output and the scratch arena of a ring or field bootstrapping of `run`.
fn bootstrap_buffers<BE>(
    module: &Module<BE>,
    run: &GBFVBootstrappingRun<BE>,
    ring: bool,
) -> (GBFVCiphertextOwned<BE>, ScratchOwned<BE>)
where
    BE: GBFVBenchBackend,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let out_layout: GLWELayout = run.output_layout();
    let dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
    let bytes: usize = if ring {
        module.gbfv_ring_bootstrap_tmp_bytes(&out_layout, run.input(), run.setup(), run.sparse_k(), run.keys_layout())
    } else {
        module.gbfv_field_bootstrap_tmp_bytes(&out_layout, run.input(), run.setup(), run.sparse_k(), run.keys_layout())
    };
    (dst, ScratchOwned::<BE>::alloc(bytes))
}

/// One bootstrapping of `run`'s input into `dst`.
fn bootstrap_once<BE>(
    module: &Module<BE>,
    run: &GBFVBootstrappingRun<BE>,
    dst: &mut GBFVCiphertextOwned<BE>,
    scratch: &mut ScratchOwned<BE>,
    ring: bool,
) where
    BE: GBFVBenchBackend,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let scratch = &mut scratch.borrow();
    if ring {
        module.gbfv_ring_bootstrap(
            run.setup(),
            dst,
            run.input(),
            run.sparse_k(),
            run.keys(),
            run.keys_layout(),
            scratch,
        )
    } else {
        module.gbfv_field_bootstrap(
            run.setup(),
            dst,
            run.input(),
            run.sparse_k(),
            run.keys(),
            run.keys_layout(),
            scratch,
        )
    }
    .unwrap();
}

/// The module, the bootstrapping, the input of the point's step and the layout of its output.
fn step_point<BE, B>(
    params: &GbfvBootstrappingBenchParams,
) -> (
    Module<BE>,
    GBFVBootstrappingRun<BE>,
    GBFVCiphertextOwned<BE>,
    GLWELayout,
    GBFVBootstrappingStep,
)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
{
    let step: GBFVBootstrappingStep = params.step.expect("a step runner takes a point with a step");
    let module: Module<BE> = Module::<BE>::new(N as u64);
    let run: GBFVBootstrappingRun<BE> = B::build(&module, params);
    let (input, out_layout) = run.step_input(&module, step);
    (module, run, input, out_layout, step)
}

/// The map of the SlotToCoeff or CoeffToSlot stage `step` of `run`.
fn linear_map<BE>(run: &GBFVBootstrappingRun<BE>, step: GBFVBootstrappingStep) -> &GBFVLinearMapPrepared<BE>
where
    BE: GBFVBenchBackend,
    Module<BE>: GBFVBenchModule<BE>,
{
    match step {
        GBFVBootstrappingStep::SlotToCoeff(i) => &run.setup().stc_maps()[i],
        GBFVBootstrappingStep::CoeffToSlot(i) => &run.setup().cts_maps()[i],
        _ => panic!("{step} is not a linear map"),
    }
}

/// `gbfv_linear_map_apply_into` of the point's SlotToCoeff or CoeffToSlot stage, on the input
/// the bootstrapping computes for it: needs a point with such a step.
pub fn runner_gbfv_linear_map_apply_into<BE, B, M>(bencher: &mut Bencher<'_, M>, params: &GbfvBootstrappingBenchParams)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    M: Measurement,
{
    timed::<BE, M, _>(bencher, "gbfv_linear_map_apply_into", params, || {
        let (module, run, input, out_layout, step) = step_point::<BE, B>(params);
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
        let bytes: usize = run
            .keys_layout()
            .automorphism_key_layouts()
            .map(|key| module.gbfv_linear_map_apply_tmp_bytes(&out_layout, &input, linear_map(&run, step), key))
            .max()
            .unwrap_or(0);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::<BE>::alloc(bytes);
        let mut call = move || {
            module
                .gbfv_linear_map_apply_into(&mut dst, &input, linear_map(&run, step), run.keys(), &mut scratch.borrow())
                .unwrap();
            module.synchronize();
        };
        call();
        Box::new(call)
    });
}

/// `gbfv_inner_product` of the point, on the input the bootstrapping computes for it: needs a
/// point whose step is the inner product.
pub fn runner_gbfv_inner_product<BE, B, M>(bencher: &mut Bencher<'_, M>, params: &GbfvBootstrappingBenchParams)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    M: Measurement,
{
    timed::<BE, M, _>(bencher, "gbfv_inner_product", params, || {
        let (module, run, input, out_layout, _) = step_point::<BE, B>(params);
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
        let bytes: usize = {
            let (dense_to_sparse, sparse_to_dense) = run.keys().encapsulation_keys();
            module.gbfv_inner_product_tmp_bytes(
                &out_layout,
                &input,
                run.setup().grid(),
                run.sparse_k(),
                dense_to_sparse,
                sparse_to_dense,
            )
        };
        let mut scratch: ScratchOwned<BE> = ScratchOwned::<BE>::alloc(bytes);
        let mut call = move || {
            let (dense_to_sparse, sparse_to_dense) = run.keys().encapsulation_keys();
            module
                .gbfv_inner_product(
                    run.setup().grid(),
                    &mut dst,
                    &input,
                    run.sparse_k(),
                    &dense_to_sparse.to_backend_ref(),
                    &sparse_to_dense.to_backend_ref(),
                    &mut scratch.borrow(),
                )
                .unwrap();
            module.synchronize();
        };
        call();
        Box::new(call)
    });
}

/// `gbfv_scaled_trace_assign` of the point, in place on the input the bootstrapping computes for
/// it and then on its own output: needs a point whose step is the scaled trace.
pub fn runner_gbfv_scaled_trace_assign<BE, B, M>(bencher: &mut Bencher<'_, M>, params: &GbfvBootstrappingBenchParams)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    M: Measurement,
{
    timed::<BE, M, _>(bencher, "gbfv_scaled_trace_assign", params, || {
        let (module, run, mut input, _, _) = step_point::<BE, B>(params);
        let bytes: usize = run
            .keys_layout()
            .automorphism_key_layouts()
            .map(|key| module.gbfv_scaled_trace_tmp_bytes(&input, &input, key))
            .max()
            .unwrap_or(0);
        let mut scratch: ScratchOwned<BE> = ScratchOwned::<BE>::alloc(bytes);
        let subring_n: Degree = Degree(run.setup().nb_slots() as u32);
        Box::new(move || {
            module
                .gbfv_scaled_trace_assign(subring_n, &mut input, run.keys(), &mut scratch.borrow())
                .unwrap();
            module.synchronize();
        })
    });
}

/// `gbfv_polynomial_evaluate` of the point's digit-extraction polynomial, on the input the
/// bootstrapping computes for it: needs a point whose step is the polynomial.
pub fn runner_gbfv_polynomial_evaluate<BE, B, M>(bencher: &mut Bencher<'_, M>, params: &GbfvBootstrappingBenchParams)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    M: Measurement,
{
    timed::<BE, M, _>(bencher, "gbfv_polynomial_evaluate", params, || {
        let (module, run, input, out_layout, _) = step_point::<BE, B>(params);
        let mut dst: GBFVCiphertextOwned<BE> = module.gbfv_ciphertext_alloc_from_infos(&out_layout);
        let bytes: usize = module.gbfv_polynomial_evaluate_tmp_bytes(
            &out_layout,
            &input,
            run.setup().polynomial_ptxt_mod(),
            run.keys().tensor_key(),
        );
        let mut scratch: ScratchOwned<BE> = ScratchOwned::<BE>::alloc(bytes);
        let mut call = move || {
            let setup = run.setup();
            module
                .gbfv_polynomial_evaluate(
                    &mut dst,
                    &input,
                    setup.polynomial(),
                    setup.polynomial_ptxt_mod(),
                    run.keys().tensor_key(),
                    &mut scratch.borrow(),
                )
                .unwrap();
            module.synchronize();
        };
        call();
        Box::new(call)
    });
}

/// The bootstrapping operations: ring and field bootstrapping.
pub fn gbfv_bootstrap_ops<BE, M: Measurement>() -> [BenchOp<M, GbfvBootstrappingBenchParams>; 2]
where
    BE: GBFVBenchBackend,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bootstrap_ops::<BE, OnBackend, M>()
}

/// [`gbfv_bootstrap_ops`], the runs built by `B`.
fn bootstrap_ops<BE, B, M: Measurement>() -> [BenchOp<M, GbfvBootstrappingBenchParams>; 2]
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "gbfv",
            name: "gbfv_ring_bootstrap",
            runner: runner_gbfv_ring_bootstrap::<BE, B, M>,
        },
        BenchOp {
            layer: "gbfv",
            name: "gbfv_field_bootstrap",
            runner: runner_gbfv_field_bootstrap::<BE, B, M>,
        },
    ]
}

/// The operations of the bootstrapping's steps.
pub fn gbfv_bootstrapping_step_ops<BE, M: Measurement>() -> [BenchOp<M, GbfvBootstrappingBenchParams>; 4]
where
    BE: GBFVBenchBackend,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    step_ops::<BE, OnBackend, M>()
}

/// [`gbfv_bootstrapping_step_ops`], the runs built by `B`.
fn step_ops<BE, B, M: Measurement>() -> [BenchOp<M, GbfvBootstrappingBenchParams>; 4]
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    [
        BenchOp {
            layer: "gbfv",
            name: "gbfv_linear_map_apply_into",
            runner: runner_gbfv_linear_map_apply_into::<BE, B, M>,
        },
        BenchOp {
            layer: "gbfv",
            name: "gbfv_inner_product",
            runner: runner_gbfv_inner_product::<BE, B, M>,
        },
        BenchOp {
            layer: "gbfv",
            name: "gbfv_scaled_trace_assign",
            runner: runner_gbfv_scaled_trace_assign::<BE, B, M>,
        },
        BenchOp {
            layer: "gbfv",
            name: "gbfv_polynomial_evaluate",
            runner: runner_gbfv_polynomial_evaluate::<BE, B, M>,
        },
    ]
}

/// The operation that times a point: its variant's bootstrapping without a step, else its step's
/// operation.
fn op_of(params: &GbfvBootstrappingBenchParams) -> &'static str {
    use GBFVBootstrappingStep::*;
    match params.step {
        None if params.ring => "gbfv_ring_bootstrap",
        None => "gbfv_field_bootstrap",
        Some(SlotToCoeff(_) | CoeffToSlot(_)) => "gbfv_linear_map_apply_into",
        Some(InnerProduct) => "gbfv_inner_product",
        Some(ScaledTrace) => "gbfv_scaled_trace_assign",
        Some(Polynomial) => "gbfv_polynomial_evaluate",
        Some(StcMultiplier | CtsMultiplier) => "gbfv_mul_pt_assign",
    }
}

/// The GBFV bootstrapping benchmarks on `BE`, on the parameter set `S` ([`GBFVMagmaSet`], or
/// [`GBFVNttSet`] on an NTT backend): each operation of [`gbfv_bootstrap_ops`] and
/// [`gbfv_bootstrapping_step_ops`] over the points of [`default_bench_params_gbfv_bootstrapping`]
/// on `S` it times.
pub fn bench_gbfv_bootstrapping<BE, S>(c: &mut Criterion<WallTime>)
where
    BE: GBFVBenchBackend,
    S: GBFVBenchSet,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    bench_with::<BE, OnBackend>(c, S::SET);
}

/// [`bench_gbfv_bootstrapping`] for an evaluated backend `BE` whose secret, keys and encryptions
/// come from the client backend `BC`, which also decrypts the checked results
/// ([`GBFVBootstrappingRun::n14_with_client`]): only the work on `BE` is timed, and `BE` never
/// holds the secret.
pub fn bench_gbfv_bootstrapping_with_client<BE, BC, S>(c: &mut Criterion<WallTime>)
where
    S: GBFVBenchSet,
    BE: GBFVBenchBackend,
    BC: GBFVBenchBackend,
    Module<BE>: GBFVBenchModule<BE>,
    Module<BC>: GBFVBenchModule<BC>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    BE: HostStaged,
    BC: HostStaged,
{
    bench_with::<BE, WithClient<BC>>(c, S::SET);
}

fn bench_with<BE, B>(c: &mut Criterion<WallTime>, set: GBFVN14Params)
where
    BE: GBFVBenchBackend,
    B: GBFVRunBuilder<BE>,
    Module<BE>: GBFVBenchModule<BE>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    let sweep: Vec<GbfvBootstrappingBenchParams> = default_bench_params_gbfv_bootstrapping()
        .into_iter()
        .filter(|params| params.set == set)
        .collect();
    let bootstrap = bootstrap_ops::<BE, B, WallTime>();
    let steps = step_ops::<BE, B, WallTime>();
    for op in bootstrap.iter().chain(&steps) {
        let points = sweep.iter().copied().filter(|params| op_of(params) == op.name);
        bench_ops(PhantomData::<BE>, [op], points, c);
    }
}

/// The state of a point of [`bench_gbfv_bootstrapping_replayed_with_client`]: what its recorded
/// bootstrapping binds, shared by the recorded closure and the timing loop.
struct ReplayedPoint<BE: GBFVBenchBackend> {
    module: Module<BE>,
    run: GBFVBootstrappingRun<BE>,
    dst: GBFVCiphertextOwned<BE>,
    scratch: ScratchOwned<BE>,
    ring: bool,
}

/// A point and the rerun of its recorded bootstrapping.
type ReplayedState<BE> = (Rc<RefCell<ReplayedPoint<BE>>>, Box<dyn FnMut()>);

/// [`bench_gbfv_bootstrapping_with_client`]'s ring and field bootstrapping, without and on the
/// schedule preset of the set `S`, timing replays of a bootstrapping recorded once, as an application
/// that repeats a bootstrapping on the same buffers runs it: `record` receives the backend name,
/// the point's id and its queued bootstrapping once, and returns what reruns it. A first rerun is
/// checked, decrypted on the client, then every iteration is a rerun, synchronized. The group is
/// `<backend>/gbfv/gbfv_bootstrap_replayed`, its ids those of the points.
pub fn bench_gbfv_bootstrapping_replayed_with_client<BE, BC, S>(
    c: &mut Criterion<WallTime>,
    record: impl Fn(&str, &str, Box<dyn FnMut()>) -> Box<dyn FnMut()>,
) where
    BE: GBFVBenchBackend,
    BC: GBFVBenchBackend,
    S: GBFVBenchSet,
    Module<BE>: GBFVBenchModule<BE>,
    Module<BC>: GBFVBenchModule<BC>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
    BE: HostStaged,
    BC: HostStaged,
{
    let backend: String = backend_name::<BE>();
    let mut group = c.benchmark_group(format!("{backend}/gbfv/gbfv_bootstrap_replayed"));
    group.sample_size(10);
    let points = default_bench_params_gbfv_bootstrapping()
        .into_iter()
        .filter(|params| params.set == S::SET && params.step.is_none());
    for params in points {
        let id: String = params.to_string();
        let mut state: Option<ReplayedState<BE>> = None;
        group.bench_function(BenchmarkId::from_parameter(&id), |bencher| {
            let (point, replay) = state.get_or_insert_with(|| {
                let module: Module<BE> = Module::<BE>::new(N as u64);
                let run: GBFVBootstrappingRun<BE> = WithClient::<BC>::build(&module, &params);
                let (dst, scratch) = bootstrap_buffers(&module, &run, params.ring);
                let point = Rc::new(RefCell::new(ReplayedPoint {
                    module,
                    run,
                    dst,
                    scratch,
                    ring: params.ring,
                }));
                let body = point.clone();
                let mut replay: Box<dyn FnMut()> = record(
                    &backend,
                    &id,
                    Box::new(move || {
                        let point = &mut *body.borrow_mut();
                        bootstrap_once(&point.module, &point.run, &mut point.dst, &mut point.scratch, point.ring);
                    }),
                );
                // The first rerun is verified before any is timed.
                replay();
                {
                    let point = point.borrow();
                    point.module.synchronize();
                    let budget: f64 = point.run.check(&point.module, &point.dst);
                    println!("PRECISION backend={backend} op=gbfv_bootstrap_replayed params={id} noise_budget={budget:.1}b");
                }
                (point, replay)
            });
            bencher.iter(|| {
                replay();
                point.borrow().module.synchronize();
            });
        });
    }
    group.finish();
}
