/// End each run of traces at the widest spacing that fits the unary carry.
pub(crate) fn column_gaps(width: usize, degree: usize) -> [usize; 128] {
    let mut gaps = [1; 128];
    let mut end = width - 1;
    while end > 1 {
        let traces = (degree / (2 * end)).ilog2() as usize;
        let start = end.saturating_sub(traces).max(1);
        for (i, gap) in gaps[start..=end].iter_mut().enumerate() {
            *gap = 1 << i;
        }
        end = start - 1;
    }
    gaps
}
