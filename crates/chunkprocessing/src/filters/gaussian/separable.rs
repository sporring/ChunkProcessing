//! Schedule the active Gaussian axes on borrowed rows and full XY planes.
use super::{
    add_scaled, configured::Kernel, reflect_blocks, reflect_columns, reflect_x, zero_columns,
    zero_row, zero_x, Gaussian, PassOrder, Pixel,
};
use crate::{filters::convolution::rolling, region::Result, Boundary, Region, ViewMut, Window};

impl Gaussian {
    pub(super) fn run<T: Pixel>(
        &self,
        src: Window<T, 3>,
        required: Region<3>,
        work: &mut [T],
        mut dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let [depth, h, w] = src.shape().extents();
        let output = dst.region();
        let [kz, ky, kx] = &self.weights;
        let rz = (kz.len() / 2) as u64;
        if self.is_identity() {
            return src.map_runs(dst, |s, d| d.copy_from_slice(s));
        }
        if work.is_empty() {
            let axis = self.weights.iter().position(|k| !k.is_empty()).unwrap();
            for z in output.start[0]..output.end[0] {
                self.source_plane(&src, axis, z, &mut dst);
            }
            return Ok(());
        }

        // Two or three active passes. Only XYZ needs a rolling Z window.
        let width = w as usize;
        let area = h as usize * width;
        let first = match self.options.order {
            PassOrder::Xyz => {
                if kx.is_empty() {
                    1
                } else {
                    2
                }
            }
            PassOrder::Zyx => {
                if kz.is_empty() {
                    1
                } else {
                    0
                }
            }
        };
        let first_plane = |z, plane: &mut [T]| -> Result<()> {
            let mut view = ViewMut::new(plane, [1, h, w])?.at([z, 0, 0])?;
            self.source_plane(&src, first, z, &mut view);
            Ok(())
        };
        if self.options.order == PassOrder::Zyx {
            let (tmp, buffer) = work.split_at_mut(area);
            for z in output.start[0]..output.end[0] {
                first_plane(z, tmp)?;
                let mut last = &tmp[..];
                if !kz.is_empty() && !ky.is_empty() {
                    for y in 0..h {
                        let j = y as usize * width;
                        let row = if kx.is_empty() {
                            dst.row_mut([z, y, 0])
                        } else {
                            &mut buffer[j..j + width]
                        };
                        self.columns(ky, y, h, row, |sy| &tmp[sy as usize * width..]);
                    }
                    last = buffer;
                }
                if !kx.is_empty() {
                    for (y, row) in last.chunks_exact(width).enumerate() {
                        self.x_pass(kx, row, dst.row_mut([z, y as u64, 0]));
                    }
                }
            }
            return Ok(());
        }

        let xy = !kx.is_empty() && !ky.is_empty();
        let (tmp, buffer) = work.split_at_mut(if xy { area } else { 0 });
        let y_pass = |tmp: &[T], y, row: &mut [T]| {
            self.columns(ky, y, h, row, |sy| &tmp[sy as usize * width..]);
        };
        if kz.is_empty() {
            for z in output.start[0]..output.end[0] {
                first_plane(z, tmp)?;
                for y in 0..h {
                    y_pass(tmp, y, dst.row_mut([z, y, 0]));
                }
            }
            return Ok(());
        }
        rolling::rolling_z(
            output,
            required,
            rz,
            buffer,
            |next, plane| {
                if xy {
                    first_plane(next, tmp)?;
                    for (y, row) in plane.chunks_exact_mut(width).enumerate() {
                        y_pass(tmp, y as u64, row);
                    }
                    Ok(())
                } else {
                    first_plane(next, plane)
                }
            },
            |z, buffer, slots| {
                for y in 0..h {
                    self.columns(kz, z, depth, dst.row_mut([z, y, 0]), |sz| {
                        &buffer[(sz % slots) as usize * area + y as usize * width..]
                    });
                }
            },
        )
    }

    #[inline]
    fn columns<'a, T: Pixel + 'a>(
        &self,
        k: &[f64],
        center: u64,
        len: u64,
        out: &mut [T],
        row: impl Fn(u64) -> &'a [T],
    ) {
        match self.options.kernel() {
            Kernel::Direct => zero_columns(k, center, len, out, row),
            Kernel::Paired => reflect_columns(k, center, len, out, |i, x| &row(i)[x..]),
            Kernel::Configured => self.configured(k, Some((center, len)), out, |i, x| &row(i)[x..]),
        }
    }

    #[inline]
    fn x_pass<T: Pixel>(&self, k: &[f64], row: &[T], out: &mut [T]) {
        match self.options.kernel() {
            Kernel::Direct => zero_x(k, row, out),
            Kernel::Paired => reflect_x(k, row, out),
            Kernel::Configured => self.configured(k, None, out, |_, x| &row[x..]),
        }
    }

    // CPU tuning (docs/CPU.md): retain only references to complete XY owners
    // for the first pass. Handle pitched rows without packing a plane.
    fn source_plane<T: Pixel>(
        &self,
        src: &Window<T, 3>,
        axis: usize,
        z: u64,
        dst: &mut ViewMut<T, 3>,
    ) {
        const INLINE_PLANES: usize = 9;
        let shape = src.shape().extents();
        let k = &self.weights[axis];
        let r = if axis == 0 { (k.len() / 2) as u64 } else { 0 };
        let start = z.saturating_sub(r);
        let end = (z + 1).saturating_add(r).min(shape[0]);
        let first = src.view_at([start, 0, 0]);
        // A slab or a regular grid has the same transverse cuts at every Z.
        if first.region().end()[1..] != shape[1..] || end - start > INLINE_PLANES as u64 {
            for y in 0..shape[1] {
                let p = [z, y, 0];
                self.source_row(src, axis, p, dst.row_mut(p));
            }
            return;
        }
        let mut owners = [first; INLINE_PLANES];
        for (slot, i) in owners[1..].iter_mut().zip(start + 1..end) {
            *slot = src.view_at([i, 0, 0]);
        }
        for y in 0..shape[1] {
            let out = dst.row_mut([z, y, 0]);
            let row = |i| {
                if axis == 0 {
                    owners[(i - start) as usize].row([i, y, 0])
                } else {
                    first.row([z, i, 0])
                }
            };
            let center = if axis == 0 { z } else { y };
            if axis == 2 {
                self.x_pass(k, row(y), out);
            } else {
                self.columns(k, center, shape[axis], out, row);
            }
        }
    }

    // Read the first active axis from the original owners, including when
    // a skipped pass would previously have produced a contiguous XY plane.
    fn source_row<T: Pixel>(&self, src: &Window<T, 3>, axis: usize, p: [u64; 3], row: &mut [T]) {
        let k = &self.weights[axis];
        let len = src.shape().extents()[axis];
        match (self.options.kernel(), axis) {
            (Kernel::Configured, _) => {
                self.configured(k, (axis != 2).then_some((p[axis], len)), row, |i, x| {
                    let mut q = p;
                    q[axis] = i;
                    q[2] = x as u64;
                    src.span(q)
                })
            }
            (Kernel::Direct, 2) => zero_row(k, row, |delta, weight, x, acc| {
                src.visit_shifted([p[0], p[1], x as u64], delta, acc, add_scaled(weight));
            }),
            (Kernel::Direct, _) => zero_row(k, row, |delta, weight, x, acc| {
                if let Some(i) = Boundary::Zero.map(i128::from(p[axis]) + delta, len) {
                    let mut q = p;
                    q[axis] = i;
                    q[2] = x as u64;
                    src.visit_shifted(q, 0, acc, add_scaled(weight));
                }
            }),
            (Kernel::Paired, 2) => {
                let span = src.span(p);
                if span.len() == row.len() {
                    reflect_x(k, span, row);
                } else {
                    // Resolve one owner per forward or backward run. A
                    // physical reflection can turn inside a single block.
                    reflect_blocks(k, row, |delta, x| {
                        let phase = (x as i128 + delta).rem_euclid(2 * i128::from(len));
                        if phase < i128::from(len) {
                            (src.span([p[0], p[1], phase as u64]), false)
                        } else {
                            let end = (2 * i128::from(len) - 1 - phase) as u64;
                            let view = src.view_at([p[0], p[1], end]);
                            let start = view.region().origin()[2];
                            let values = view.row([p[0], p[1], start]);
                            (&values[..=(end - start) as usize], true)
                        }
                    });
                }
            }
            (Kernel::Paired, _) => reflect_columns(k, p[axis], len, row, |i, x| {
                let mut q = p;
                q[axis] = i;
                q[2] = x as u64;
                src.span(q)
            }),
        }
    }
}
