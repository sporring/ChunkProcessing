//! Dense binary rows. Width is always in pixels, including packed storage.
use crate::{
    intensity::{self, Logic, Relation},
    region::Result,
    Comparison, ImageError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rows {
    width: usize,
    count: usize,
}
impl Rows {
    fn new(width: usize, len: usize, packed: bool) -> Result<Self> {
        if width == 0 || len == 0 {
            return Err(ImageError::Extent);
        }
        let pitch = if packed { width.div_ceil(64) } else { width };
        let count = len / pitch;
        if count * pitch != len {
            return Err(ImageError::Buffer);
        }
        count.checked_mul(width).ok_or(ImageError::Overflow)?;
        Ok(Self { width, count })
    }
    fn check(self, other: Self) -> Result<()> {
        if self == other {
            Ok(())
        } else {
            Err(ImageError::Layout)
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Input<'a> {
    Bytes(&'a [u8]),
    Words(&'a [u64]),
}
#[derive(Debug)]
enum Output<'a> {
    Bytes(&'a mut [u8]),
    Words(&'a mut [u64]),
}

/// Borrow a binary image as whole rows. Byte truth means nonzero.
/// Packed rows start each group of 64 pixels at the least significant bit.
///
/// ```
/// use chunkprocessing::{BinaryView, BinaryViewMut};
/// let mut words = [0];
/// let mask = BinaryView::bytes(&[2,0,255], 3).unwrap();
/// mask.copy_into(BinaryViewMut::packed(&mut words, 3).unwrap()).unwrap();
/// assert_eq!(words, [5]);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct BinaryView<'a> {
    rows: Rows,
    data: Input<'a>,
}
/// Exclusive whole rows. Operations overwrite all active bits and clear padding.
#[derive(Debug)]
pub struct BinaryViewMut<'a> {
    rows: Rows,
    data: Output<'a>,
}

impl<'a> BinaryView<'a> {
    /// Interpret any nonzero byte as true, including NumPy Boolean storage.
    ///
    /// # Arguments
    ///
    /// * `data` — One byte per pixel in complete rows. Any nonzero value is foreground.
    /// * `width` — Number of logical pixels per row before padding.
    pub fn bytes(data: &'a [u8], width: usize) -> Result<Self> {
        Ok(Self {
            rows: Rows::new(width, data.len(), false)?,
            data: Input::Bytes(data),
        })
    }
    /// Admit a byte mask only if every value is zero or one.
    ///
    /// # Arguments
    ///
    /// * `data` — One byte per pixel in complete rows, with values restricted to 0 and 1.
    /// * `width` — Number of logical pixels per row before padding.
    pub fn canonical(data: &'a [u8], width: usize) -> Result<Self> {
        let view = Self::bytes(data, width)?;
        if data.iter().any(|&v| v > 1) {
            return Err(ImageError::Layout);
        }
        Ok(view)
    }
    /// Borrow native words and check the unused high bits of each final word.
    ///
    /// # Arguments
    ///
    /// * `data` — Native words, ceil(width/64) per row. Low bits hold the first pixels.
    /// * `width` — Number of logical pixels per row before padding.
    pub fn packed(data: &'a [u64], width: usize) -> Result<Self> {
        let rows = Rows::new(width, data.len(), true)?;
        let tail = width % 64;
        if tail != 0
            && data.chunks_exact(width.div_ceil(64)).any(|r| {
                #[cfg(test)]
                padding_tests::INSPECTIONS.update(|n| n + 1);
                r[r.len() - 1] >> tail != 0
            })
        {
            return Err(ImageError::Layout);
        }
        Ok(Self {
            rows,
            data: Input::Words(data),
        })
    }
    /// Number of true pixels. No physical voxel scaling.
    pub fn count(self) -> u64 {
        match self.data {
            Input::Bytes(v) => {
                cpu_kernel!(with_avx2, true, v.iter().map(|&x| u64::from(x != 0)).sum())
            }
            Input::Words(v) => {
                // CPU tuning: LLVM lowers the same reduction to byte shuffles
                // and sums on AVX2. Keep short masks on the POPCNT path.
                #[inline(always)]
                fn count(words: &[u64]) -> u64 {
                    words.iter().map(|x| u64::from(x.count_ones())).sum()
                }
                #[cfg(all(target_arch = "x86_64", feature = "x86-packed-count"))]
                if v.len() >= 16 {
                    return cpu_kernel!(with_avx2_or_popcnt, true, count(v));
                }
                cpu_kernel!(with_popcnt, true, count(v))
            }
        }
    }
    /// Convert or copy to matching logical rows. Byte output is canonical.
    ///
    /// # Arguments
    ///
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn copy_into(self, dst: BinaryViewMut<'_>) -> Result<()> {
        self.rows.check(dst.rows)?;
        match (self.data, dst.data) {
            (Input::Bytes(a), Output::Bytes(d)) => {
                for (x, y) in a.iter().zip(d) {
                    *y = u8::from(*x != 0);
                }
            }
            (Input::Words(a), Output::Words(d)) => d.copy_from_slice(a),
            (Input::Bytes(a), Output::Words(d)) => {
                encode(a, self.rows.width, d, |x| u8::from(x != 0))
            }
            (Input::Words(a), Output::Bytes(d)) => unpack_into(a, self.rows.width, d),
        }
        Ok(())
    }
    /// Write the logical complement in the same representation.
    ///
    /// # Arguments
    ///
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn not_into(self, dst: BinaryViewMut<'_>) -> Result<()> {
        self.rows.check(dst.rows)?;
        match (self.data, dst.data) {
            (Input::Bytes(a), Output::Bytes(d)) => intensity::not_into(a, d)?,
            (Input::Words(a), Output::Words(d)) => {
                for (x, y) in a.iter().zip(d.iter_mut()) {
                    *y = !*x;
                }
                clear_tail(d, self.rows.width);
            }
            _ => return Err(ImageError::Layout),
        }
        Ok(())
    }
    /// Apply Boolean logic. All three views must use the same representation.
    ///
    /// # Arguments
    ///
    /// * `op` — Operation to apply in operand order.
    /// * `rhs` — Right operand with matching logical rows and representation.
    /// * `dst` — Writable view of the target shape, with one result per output position.
    pub fn logic_into(self, op: Logic, rhs: Self, dst: BinaryViewMut<'_>) -> Result<()> {
        self.rows.check(rhs.rows)?;
        self.rows.check(dst.rows)?;
        match (self.data, rhs.data, dst.data) {
            (Input::Bytes(a), Input::Bytes(b), Output::Bytes(d)) => {
                for ((&x, &y), out) in a.iter().zip(b).zip(d) {
                    let (x, y) = (x != 0, y != 0);
                    *out = u8::from(match op {
                        Logic::And => x & y,
                        Logic::Or => x | y,
                        Logic::Xor => x ^ y,
                        Logic::Difference => x & !y,
                    });
                }
            }
            (Input::Words(a), Input::Words(b), Output::Words(d)) => {
                for ((&x, &y), out) in a.iter().zip(b).zip(d) {
                    *out = match op {
                        Logic::And => x & y,
                        Logic::Or => x | y,
                        Logic::Xor => x ^ y,
                        Logic::Difference => x & !y,
                    };
                }
            }
            _ => return Err(ImageError::Layout),
        }
        Ok(())
    }
}

impl<'a> BinaryViewMut<'a> {
    /// Borrow an exact active span of writable bytes.
    ///
    /// # Arguments
    ///
    /// * `data` — One writable byte per pixel in complete rows. Outputs are always 0 or 1.
    /// * `width` — Number of logical pixels per row before padding.
    pub fn bytes(data: &'a mut [u8], width: usize) -> Result<Self> {
        Ok(Self {
            rows: Rows::new(width, data.len(), false)?,
            data: Output::Bytes(data),
        })
    }
    /// Borrow an exact active span of writable words. Initial padding is ignored.
    ///
    /// # Arguments
    ///
    /// * `data` — Native words, ceil(width/64) per row. Low bits hold the first pixels.
    /// * `width` — Number of logical pixels per row before padding.
    pub fn packed(data: &'a mut [u64], width: usize) -> Result<Self> {
        Ok(Self {
            rows: Rows::new(width, data.len(), true)?,
            data: Output::Words(data),
        })
    }
    /// Write threshold results directly into bytes or via a 1 KiB packed encoder.
    ///
    /// # Arguments
    ///
    /// * `src` — Active input samples in logical order, excluding unused capacity.
    /// * `level` — Threshold in source units. The comparison determines the result at equality.
    /// * `op` — Choose strict or inclusive comparison at the threshold.
    pub fn threshold_into<T: Copy + PartialOrd>(
        self,
        src: &[T],
        level: T,
        op: Comparison,
    ) -> Result<()> {
        self.produce(src.len(), |i, d| {
            intensity::threshold::run(&src[i..i + d.len()], level, op, d).expect("matched block")
        })
    }
    /// Compare equally sized arrays in source precision.
    ///
    /// # Arguments
    ///
    /// * `a` — First operand in sample order.
    /// * `b` — Second operand in sample order.
    /// * `op` — Operation to apply in operand order.
    pub fn compare_into<T: PartialOrd>(self, a: &[T], b: &[T], op: Relation) -> Result<()> {
        if a.len() != b.len() {
            return Err(ImageError::Buffer);
        }
        self.produce(a.len(), |i, d| {
            intensity::compare_into(&a[i..i + d.len()], &b[i..i + d.len()], op, d)
                .expect("matched block")
        })
    }
    fn produce(self, n: usize, mut fill: impl FnMut(usize, &mut [u8])) -> Result<()> {
        if n != self.rows.count * self.rows.width {
            return Err(ImageError::Buffer);
        }
        match self.data {
            Output::Bytes(d) => fill(0, d),
            Output::Words(d) => {
                // CPU tuning: separate vectorizable comparisons from packing.
                // A fixed block bounds scratch regardless of row length.
                const BLOCK: usize = 1024;
                let mut buffer = [0; BLOCK];
                let w = self.rows.width;
                let mut offset = 0;
                for row in d.chunks_exact_mut(w.div_ceil(64)) {
                    for (i, out) in row.chunks_mut(BLOCK / 64).enumerate() {
                        let len = (w - i * BLOCK).min(BLOCK);
                        fill(offset, &mut buffer[..len]);
                        encode(&buffer[..len], len, out, |x| x);
                        offset += len;
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn clear_tail(d: &mut [u64], width: usize) {
    let tail = width % 64;
    if tail != 0 {
        for row in d.chunks_exact_mut(width.div_ceil(64)) {
            row[row.len() - 1] &= (1u64 << tail) - 1;
        }
    }
}
// CPU tuning: gather the low bit of each byte with a multiply.
#[inline]
fn encode<T: Copy>(a: &[T], w: usize, dst: &mut [u64], bit: impl Fn(T) -> u8 + Copy) {
    let pitch = w.div_ceil(64);
    for (row, d) in a.chunks_exact(w).zip(dst.chunks_exact_mut(pitch)) {
        let (blocks, tail) = row.as_chunks::<64>();
        for (src, out) in blocks.iter().zip(d.iter_mut()) {
            let mut word = 0;
            for (i, &eight) in src.as_chunks::<8>().0.iter().enumerate() {
                let b =
                    u64::from_le_bytes(eight.map(bit)).wrapping_mul(0x0102_0408_1020_4080) >> 56;
                word |= b << (8 * i);
            }
            *out = word;
        }
        if !tail.is_empty() {
            d[blocks.len()] = tail
                .iter()
                .enumerate()
                .fold(0, |v, (j, &x)| v | (u64::from(bit(x)) << j));
        }
    }
}

fn unpack_into(src: &[u64], w: usize, dst: &mut [u8]) {
    for (s, row) in src
        .chunks_exact(w.div_ceil(64))
        .zip(dst.chunks_exact_mut(w))
    {
        let (blocks, tail) = row.as_chunks_mut::<64>();
        for (&word, dst) in s.iter().zip(blocks.iter_mut()) {
            for (i, out) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let bits = ((word >> (4 * i)) & 15) as u32;
                *out = ((bits * 0x20_4081) & 0x0101_0101).to_le_bytes();
            }
        }
        if !tail.is_empty() {
            let word = s[blocks.len()];
            for (i, d) in tail.iter_mut().enumerate() {
                *d = ((word >> i) & 1) as u8;
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/packed_padding.rs"]
mod padding_tests;
