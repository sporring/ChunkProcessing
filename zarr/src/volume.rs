//! Dense transfers use the same per-key codec, size checks and replacement policy.
use super::{Access, Result, ZarrArray};
use std::ops::Range;

const MAX_RANK: usize = 5;

#[derive(Clone, Copy, Default)]
struct Axis {
    extent: usize,
    volume_stride: usize,
    chunk_stride: usize,
}

// Visit contiguous runs of active pixels. Recursion is bounded by the metadata
// rank. Collapse the full common suffix (including singleton axes) into one copy.
fn runs(
    axes: &[Axis],
    volume: usize,
    chunk: usize,
    copy: &mut impl FnMut(Range<usize>, Range<usize>),
) {
    let (axis, rest) = axes.split_first().unwrap();
    if rest.is_empty() {
        let n = axis.extent * axis.chunk_stride;
        copy(volume..volume + n, chunk..chunk + n);
    } else {
        for i in 0..axis.extent {
            runs(
                rest,
                volume + i * axis.volume_stride,
                chunk + i * axis.chunk_stride,
                copy,
            );
        }
    }
}

enum Transfer<'a> {
    Read(&'a mut [u8]),
    Write(&'a [u8], bool),
}

impl ZarrArray {
    /// Read a whole logical array into native C-order bytes. Discard on error.
    pub fn read_into(&self, dst: &mut [u8]) -> Result<()> {
        self.transfer(dst.len(), Transfer::Read(dst))
    }

    /// Replace the logical array from native C-order bytes. If requested, leave
    /// absent fill-only keys absent. Earlier replacements survive a later error.
    pub fn write(&self, src: &[u8], skip_fill: bool) -> Result<()> {
        if self.access == Access::ReadOnly {
            return Err("read-only array".into());
        }
        self.transfer(src.len(), Transfer::Write(src, skip_fill))
    }

    fn transfer(&self, len: usize, mut op: Transfer<'_>) -> Result<()> {
        let rank = self.shape().len();
        let mut axes = [Axis::default(); MAX_RANK];
        let mut volume = self.fill().len();
        let mut chunk = volume;
        let mut last = rank - 1;
        for i in (0..rank).rev() {
            axes[i].volume_stride = volume;
            axes[i].chunk_stride = chunk;
            volume = volume
                .checked_mul(usize::try_from(self.shape()[i])?)
                .ok_or("volume byte count overflow")?;
            // The product of nominal chunk dimensions was checked at open.
            chunk *= self.chunks[i] as usize;
            if i == last && i > 0 && self.shape()[i] == self.chunks[i] {
                last -= 1;
            }
        }
        if len != volume {
            return Err("wrong logical volume byte length".into());
        }
        let packed = self.chunks[..last].iter().all(|&n| n == 1);
        let mut scratch = Vec::new();
        let mut encoded = Vec::new();
        let mut indices = [0; MAX_RANK];
        let key = &mut indices[..rank];
        loop {
            let mut start = 0;
            let mut full = true;
            for i in 0..=last {
                let origin = key[i] * self.chunks[i];
                let extent = self.chunks[i].min(self.shape()[i] - origin);
                full &= extent == self.chunks[i];
                start += origin as usize * axes[i].volume_stride;
                axes[i].extent = extent as usize;
            }
            if packed && full {
                let range = start..start + self.bytes;
                match &mut op {
                    Transfer::Read(dst) => {
                        self.read_chunk_with_buffer(key, &mut dst[range], &mut encoded)?
                    }
                    Transfer::Write(src, sparse) => self.store(key, &src[range], *sparse)?,
                }
            } else {
                if scratch.is_empty() {
                    scratch.try_reserve_exact(self.bytes)?;
                    scratch.resize(self.bytes, 0);
                }
                match &mut op {
                    Transfer::Read(dst) => {
                        self.read_chunk_with_buffer(key, &mut scratch, &mut encoded)?;
                        runs(&axes[..=last], start, 0, &mut |v, c| {
                            dst[v].copy_from_slice(&scratch[c]);
                        });
                    }
                    Transfer::Write(src, sparse) => {
                        if !full {
                            self.fill_block(&mut scratch);
                        }
                        runs(&axes[..=last], start, 0, &mut |v, c| {
                            scratch[c].copy_from_slice(&src[v]);
                        });
                        self.store(key, &scratch, *sparse)?;
                    }
                }
            }
            for i in (0..=last).rev() {
                key[i] += 1;
                if key[i] < self.shape()[i].div_ceil(self.chunks[i]) {
                    break;
                }
                if i == 0 {
                    return Ok(());
                }
                key[i] = 0;
            }
        }
    }

    fn store(&self, key: &[u64], data: &[u8], skip_fill: bool) -> Result<()> {
        if skip_fill
            && data
                .chunks_exact(self.fill().len())
                .all(|v| v == self.fill())
            && !self.path(key, data.len())?.try_exists()?
        {
            return Ok(());
        }
        self.write_chunk(key, data)
    }
}
