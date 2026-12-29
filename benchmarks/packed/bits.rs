//! Test-only packed kernels. The only callers are the benchmark and its tests.
use chunkprocessing::BinaryOp;

// The complete groups use the same byte multiplication as operators/packed.rs.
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

pub fn pack_into(src: &[u8], w: usize, dst: &mut [u64]) {
    encode(src, w, dst, |x| x);
}

pub fn threshold_into(src: &[u16], level: u16, w: usize, dst: &mut [u64]) {
    encode(src, w, dst, |x| u8::from(x >= level));
}

pub const BLOCK: usize = 1024;

pub fn threshold_blocked_into(src: &[u16], level: u16, w: usize, dst: &mut [u64]) {
    let mut buffer = [0; BLOCK];
    for (row, words) in src
        .chunks_exact(w)
        .zip(dst.chunks_exact_mut(w.div_ceil(64)))
    {
        for (samples, out) in row.chunks(BLOCK).zip(words.chunks_mut(BLOCK / 64)) {
            let mask = &mut buffer[..samples.len()];
            chunkprocessing::threshold_into(
                chunkprocessing::View::new(
                    samples,
                    chunkprocessing::Shape::new([samples.len() as u64]).unwrap(),
                )
                .unwrap(),
                level,
                chunkprocessing::Comparison::GreaterOrEqual,
                chunkprocessing::ViewMut::new(
                    mask,
                    chunkprocessing::Shape::new([samples.len() as u64]).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
            pack_into(mask, samples.len(), out);
        }
    }
}

pub fn unpack_into(src: &[u64], w: usize, dst: &mut [u8]) {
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

#[derive(Clone, Copy, Debug)]
pub struct Line {
    xyz: [isize; 3],
    len: isize,
}

// Mirror the four selected rows of morphology/ball.rs (Gorpho parameters,
// see THIRD_PARTY_NOTICES.md). The public BallPass keeps these private.
// Tests compare each line with the real production plan.
pub fn lines(r: u32) -> Vec<Line> {
    let [axis, face, body] = match r {
        1 => [2, 0, 0],
        2 => [4, 0, 0],
        3 => [3, 0, 2],
        5 => [3, 2, 2],
        _ => unreachable!(),
    };
    let mut result = vec![];
    for (len, directions) in [
        (axis, &[[1, 0, 0], [0, -1, 0], [0, 0, 1]][..]),
        (
            face,
            &[
                [1, 1, 0],
                [-1, 1, 0],
                [-1, 0, -1],
                [1, 0, -1],
                [0, 1, 1],
                [0, -1, 1],
            ],
        ),
        (body, &[[-1, -1, -1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]]),
    ] {
        if len > 0 {
            result.extend(directions.iter().map(|&xyz| Line { xyz, len }));
        }
    }
    result
}

impl Line {
    pub fn apply(
        self,
        op: BinaryOp,
        [depth, h, w]: [usize; 3],
        z: usize,
        first: usize,
        planes: &[&[u64]],
        dst: &mut [u64],
    ) {
        let [dx, dy, dz] = if op == BinaryOp::Erode {
            self.xyz.map(|x| -x)
        } else {
            self.xyz
        };
        let pitch = w.div_ceil(64);
        let center = planes[z - first];
        let erode = op == BinaryOp::Erode;
        if erode && dz != 0 && planes.len() < self.len as usize {
            dst.fill(0);
            return;
        }
        // Every line has t=0 and t=1. Read the center in the first
        // combination. Subsequent offsets update the same destination.
        for t in (1..=self.len / 2).chain(-((self.len - 1) / 2)..0) {
            let zz = z.wrapping_add_signed(t * dz);
            if zz >= depth {
                if t == 1 {
                    dst.copy_from_slice(center);
                }
                continue;
            }
            let source = planes[zz - first];
            let dy = dy * t;
            let top = (-dy).max(0) as usize;
            let bottom = dy.max(0) as usize;
            let n = h.saturating_sub(top + bottom) * pitch;
            let first_row = top.min(h) * pitch;
            let border = |a: &[u64], out: &mut [u64]| {
                if erode {
                    out.fill(0);
                } else if t == 1 {
                    out.copy_from_slice(a);
                }
            };
            border(&center[..first_row], &mut dst[..first_row]);
            let end = first_row + n;
            border(&center[end..], &mut dst[end..]);
            if n == 0 {
                continue;
            }
            let b = &source[bottom * pitch..bottom * pitch + n];
            let d = &mut dst[first_row..end];
            let a = &center[first_row..end];
            let shift = t * dx;
            match (t == 1, erode) {
                (true, true) => merge::<true, true>(a, b, shift, pitch, d),
                (true, false) => merge::<true, false>(a, b, shift, pitch, d),
                (false, true) => merge::<false, true>(a, b, shift, pitch, d),
                (false, false) => merge::<false, false>(a, b, shift, pitch, d),
            }
        }
        if !w.is_multiple_of(64) {
            let mask = (1u64 << (w % 64)) - 1;
            for row in dst.chunks_exact_mut(pitch) {
                row[pitch - 1] &= mask;
            }
        }
    }
}

#[inline]
fn merge<const FIRST: bool, const ERODE: bool>(
    a: &[u64],
    b: &[u64],
    shift: isize,
    pitch: usize,
    dst: &mut [u64],
) {
    let combine = |out: &mut u64, x: u64, y: u64| {
        let v = if FIRST { x } else { *out };
        *out = if ERODE { v & y } else { v | y };
    };
    if shift == 0 {
        for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            combine(d, x, y);
        }
        return;
    }
    let k = shift.unsigned_abs();
    let last = pitch - 1;
    for ((d, x), y) in dst
        .chunks_exact_mut(pitch)
        .zip(a.chunks_exact(pitch))
        .zip(b.chunks_exact(pitch))
    {
        if shift > 0 {
            for i in 0..last {
                combine(&mut d[i], x[i], (y[i] >> k) | (y[i + 1] << (64 - k)));
            }
            combine(&mut d[last], x[last], y[last] >> k);
        } else {
            combine(&mut d[0], x[0], y[0] << k);
            for i in 1..pitch {
                combine(&mut d[i], x[i], (y[i] << k) | (y[i - 1] >> (64 - k)));
            }
        }
    }
}
