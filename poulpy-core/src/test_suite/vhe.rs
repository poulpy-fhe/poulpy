//! Tests of the traces a run of an operation of the crate leaves for its proof.

use poulpy_hal::{
    api::{ScratchOwnedAlloc, ScratchOwnedBorrow, VecZnxBigAlloc},
    layouts::{
        Module, Ring, RoundingCarry, ScratchOwned, VecZnxBackendRef, vec_znx_alloc_zeroed, vec_znx_backend_mut,
        vec_znx_backend_ref,
    },
    oep::HalVecZnxBigImpl,
};
use poulpy_vhe::capture::Capturing;
use poulpy_vhe::{
    capture::trace_run,
    layouts::{Circuit, CircuitValueLayout, Rounding, Trace},
};

use crate::{
    GLWEFill, GLWEKeyswitch,
    api::GGLWEPreparedFactory,
    capture::{CaptureBase, Captured, captured_key},
    layouts::{GGLWELayout, GLWEAlloc, LWEInfos},
    test_suite::capture::{Column, Ct, bytes, cases, layouts, operands},
    vhe::glwe_keyswitch_circuit,
};

/// The bytes of column `col` of `a`, on the host.
fn column<BE: CaptureBase<Rg>, Rg: Ring>(module: &Module<BE>, a: &VecZnxBackendRef<'_, BE, Rg>, col: usize) -> Vec<u8> {
    let mut res: Column<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(a.n(), 1, a.size());
    BE::vec_znx_copy(module, &mut vec_znx_backend_mut::<BE, Rg>(&mut res), 0, a, col);
    bytes::<BE, Rg>(&res)
}

/// A key switch that leaves a trace, on the capturing backend of `BE` under the tap of `poulpy-vhe`, over the key
/// switches of [`test_glwe_keyswitch_captured`](crate::test_suite::capture::test_glwe_keyswitch_captured), each
/// on the circuit written for it, one rounding per column of its output.
///
/// Whatever the trace keeps, the run takes the scratch `glwe_keyswitch` asks for on the capturing backend and
/// writes the ciphertext the key switch of `BE` writes. A trace of sums holds, per column of the output, a sum
/// that normalizes to it. A trace of carries holds the carry `vec_znx_big_normalize` writes of that sum, at
/// the layouts the circuit gives, on a backend whose normalization writes it and on one that derives it. A trace
/// of values keeps nothing of a key switch, whose products write its output.
///
/// The operands are filled through the backend, so a device backend runs the suite.
pub fn test_glwe_keyswitch_traced<BE, Rg: Ring>(module: &Module<BE>, base2k: usize)
where
    BE: CaptureBase<Rg>,
    Module<BE>: GLWEKeyswitch<BE, Rg> + GGLWEPreparedFactory<BE, Rg> + GLWEFill<BE, Rg> + VecZnxBigAlloc<BE>,
    Module<Capturing<BE>>: GLWEKeyswitch<Capturing<BE>, Rg>,
    ScratchOwned<BE>: ScratchOwnedAlloc<BE> + ScratchOwnedBorrow<BE>,
{
    for case in cases(base2k) {
        let (a_infos, res_infos, key_infos, read) = layouts(module.n(), module.log_n(), base2k, &case);
        let view_infos: GGLWELayout = key_infos.at_k_digit(read).unwrap();
        let (a, key_prepared) = operands::<BE, Rg>(module, &a_infos, &key_infos);
        let view = key_prepared.with_k_digit(read).unwrap();
        let cols: usize = case.ranks[1] + 1;

        let mut plain: Ct<BE, Rg> = module.glwe_alloc_from_infos(&res_infos);
        let mut scratch: ScratchOwned<BE> =
            ScratchOwned::alloc(module.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &view_infos));
        module.glwe_keyswitch(&mut plain, &a, &view, &mut scratch.borrow());

        // One rounding per column of the output, each of a product, in order.
        let circuit: Circuit<Rg> = glwe_keyswitch_circuit(&res_infos, &a_infos, &key_infos, read, false);
        let products: Vec<usize> = circuit.products();
        assert_eq!(products.len(), cols);
        let rounds: Vec<Option<usize>> = (0..cols).map(Some).collect();
        let traces: [Trace<BE, Rg>; 3] = [Rounding::Sum, Rounding::Carry, Rounding::Values].map(|kept| {
            let mut trace: Trace<BE, Rg> = Trace::alloc(module, &circuit, kept);
            let mut res: Ct<BE, Rg> = module.glwe_alloc_from_infos(&res_infos);
            trace_run(module, &mut trace, &rounds, |captured| {
                let mut scratch: ScratchOwned<BE> =
                    ScratchOwned::alloc(captured.glwe_keyswitch_tmp_bytes(&res_infos, &a_infos, &view_infos));
                captured.glwe_keyswitch(
                    &mut Captured::new(&mut res),
                    &Captured::new(&a),
                    &captured_key(&view),
                    &mut scratch.borrow().into_backend::<Capturing<BE>>(),
                );
            });
            assert!(
                bytes::<BE, Rg>(res.data()) == bytes::<BE, Rg>(plain.data()),
                "a traced key switch is not the key switch, in a trace that keeps {kept:?}"
            );
            trace
        });
        let [summed, carried, valued] = &traces;
        assert!(summed.carry(0).is_none() && carried.sum(0).is_none());
        assert!(valued.sum(0).is_none() && (0..cols).all(|col| valued.carry(col).is_none() && valued.output(col).is_none()));

        let output = vec_znx_backend_ref::<BE, Rg>(plain.data());
        let (res_base2k, res_k, sum_base2k): (usize, usize, usize) =
            (res_infos.base2k().into(), res_infos.k().into(), key_infos.base2k.into());
        for (col, &node) in products.iter().enumerate() {
            let sums = summed.sum(col).expect("a trace that keeps sums has them");
            let layout = |layout: Option<CircuitValueLayout>| layout.map(|layout| (layout.n, layout.size));
            let (quotient, remainder) = (layout(circuit.quotient(node)), layout(circuit.remainder(node)));
            let (n, quotient_size) = quotient.expect("a node with a product has a quotient");
            let remainder_size: usize = remainder.map_or(0, |(_, size)| size);
            let mut scratch: ScratchOwned<BE> =
                ScratchOwned::alloc(<BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_tmp_bytes(module).max(
                    <BE as HalVecZnxBigImpl<Rg>>::vec_znx_big_normalize_carry_tmp_bytes(
                        module,
                        plain.data().size(),
                        quotient_size,
                        remainder_size,
                    ),
                ));

            // The sum of the column normalizes to it.
            let mut rounded: Column<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, plain.data().size());
            BE::vec_znx_big_normalize(
                module,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut rounded),
                res_base2k,
                res_k,
                0,
                0,
                &sums,
                sum_base2k,
                0,
                None,
                &mut scratch.borrow(),
            );
            assert!(
                bytes::<BE, Rg>(&rounded) == column(module, &output, col),
                "column {col}: the sum a trace keeps is not the one the key switch rounds"
            );

            // The carry of the column is the one of that sum.
            let mut res: Column<BE, Rg> = vec_znx_alloc_zeroed::<BE, Rg>(n, 1, plain.data().size());
            let mut carry: [Column<BE, Rg>; 2] = [
                vec_znx_alloc_zeroed::<BE, Rg>(n, 1, quotient_size),
                vec_znx_alloc_zeroed::<BE, Rg>(n, 1, remainder_size.max(1)),
            ];
            let [quotient, kept] = &mut carry;
            BE::vec_znx_big_normalize(
                module,
                &mut vec_znx_backend_mut::<BE, Rg>(&mut res),
                res_base2k,
                res_k,
                0,
                0,
                &sums,
                sum_base2k,
                0,
                Some(poulpy_hal::layouts::RoundingWitness::Carry(RoundingCarry {
                    quotient: (vec_znx_backend_mut::<BE, Rg>(quotient), 0),
                    remainder: (remainder_size != 0).then(|| (vec_znx_backend_mut::<BE, Rg>(kept), 0)),
                })),
                &mut scratch.borrow(),
            );
            let (traced_quotient, traced_remainder) = carried.carry(col).expect("a trace that keeps carries has them");
            assert!(
                (traced_quotient.n(), traced_quotient.size()) == (n, quotient_size)
                    && traced_remainder.as_ref().map_or(0, |remainder| remainder.size()) == remainder_size,
                "column {col}: the carry a trace keeps is not at the layouts of its circuit"
            );
            assert!(
                column(module, &traced_quotient, 0) == bytes::<BE, Rg>(&carry[0]),
                "column {col}: the quotient a trace keeps is not the one of its sum"
            );
            if let Some(traced_remainder) = traced_remainder {
                assert!(
                    column(module, &traced_remainder, 0) == bytes::<BE, Rg>(&carry[1]),
                    "column {col}: the remainder a trace keeps is not the one of its sum"
                );
            }
        }
    }
}
