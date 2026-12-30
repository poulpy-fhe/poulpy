use super::{GetBitCircuitInfo, Node};

#[derive(Clone, Copy)]
pub enum ShiftKind {
    LogicalLeft,
    LogicalRight,
    ArithmeticRight,
    RotateLeft,
    RotateRight,
}

pub(crate) struct ShiftCircuit<'a, C> {
    circuit: &'a C,
    kind: ShiftKind,
}

impl<'a, C> ShiftCircuit<'a, C> {
    pub(crate) fn new(circuit: &'a C, kind: ShiftKind) -> Self {
        Self { circuit, kind }
    }
}

impl<C: GetBitCircuitInfo> GetBitCircuitInfo for ShiftCircuit<'_, C> {
    fn input_size(&self) -> usize {
        self.circuit.input_size()
    }

    fn output_size(&self) -> usize {
        self.circuit.output_size()
    }

    fn get_circuit(&self, bit: usize) -> (&[Node], usize) {
        self.circuit.get_circuit(bit)
    }

    fn shared_shift(&self) -> Option<ShiftKind> {
        Some(self.kind)
    }
}
