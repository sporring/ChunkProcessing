// Historical dense controls use the same butterfly as the library.
include!("radix4.rs");

impl Lanes {
    pub fn table_bytes(&self) -> usize {
        self.roots.capacity() * size_of::<[C; 3]>()
    }

    pub fn transform<const INVERSE: bool, const B: usize>(
        &self,
        data: &mut [C],
        width: usize,
        values: &mut [Four],
    ) {
        let n = self.n;
        assert_eq!(data.len(), width * n);
        let values = &mut values[..n * B];
        let bits = n.leading_zeros() + 1;
        let scale = 1. / n as f32;
        for start in (0..width - width % (4 * B)).step_by(4 * B) {
            for (i, row) in data.chunks_exact(width).enumerate() {
                let g = &row[start..start + 4 * B];
                for lane in 0..B {
                    let g = &g[4 * lane..];
                    values[lane * n + i] = Four {
                        re: std::array::from_fn(|j| g[j].re),
                        im: std::array::from_fn(|j| g[j].im),
                    };
                }
            }
            for group in values.chunks_exact_mut(n) {
                self.execute::<INVERSE>(group);
            }
            for (i, row) in data.chunks_exact_mut(width).enumerate() {
                let pos = i.reverse_bits() >> bits;
                let dst = &mut row[start..start + 4 * B];
                for lane in 0..B {
                    let v = values[lane * n + pos];
                    for j in 0..4 {
                        let c = C::new(v.re[j], v.im[j]);
                        dst[lane * 4 + j] = if INVERSE { c * scale } else { c };
                    }
                }
            }
        }
    }
}
