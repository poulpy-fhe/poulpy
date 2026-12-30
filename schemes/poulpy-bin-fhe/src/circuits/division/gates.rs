/// Backend operations for staged circuits. Selectors are immutable encrypted bits.
/// Values are consumed in least-significant-bit order. Arithmetic is exact on messages.
pub trait Gates {
    type Bit: Clone;
    type Selector: Clone;
    fn constant(&self, value: bool) -> Self::Bit;
    fn mux(&self, selector: &Self::Selector, yes: &Self::Bit, no: &Self::Bit) -> Self::Bit;
    fn sub(&self, x: &Self::Bit, y: &Self::Bit) -> Self::Bit;
}
