//! Schedule the active Gaussian axes on borrowed rows and full XY planes.
use super::{
    configured::Kernel,
    gaussian::{
        add_scaled, reflect_blocks, reflect_columns, reflect_x, zero_columns, zero_row, zero_x,
    },
    Gaussian, PassOrder,
};
use crate::{
    convolution::rolling, region::Result, Boundary, Region, Scalar as Pixel, ViewMut, Window,
};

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
        let first = match self.numerics.order {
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
        let plane_shape = crate::Shape::new([1, h, w])?;
        let first_plane = |z, plane: &mut [T]| -> Result<()> {
            let mut view = ViewMut::new(plane, plane_shape)?.at([z, 0, 0])?;
            self.source_plane(&src, first, z, &mut view);
            Ok(())
        };
        if self.numerics.order == PassOrder::Zyx {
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
                        self.columns(1, ky, y, h, row, |sy| &tmp[sy as usize * width..]);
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
            self.columns(1, ky, y, h, row, |sy| &tmp[sy as usize * width..]);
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
        let prepare = |next, plane: &mut [T]| {
            if xy {
                first_plane(next, tmp)?;
                for (y, row) in plane.chunks_exact_mut(width).enumerate() {
                    y_pass(tmp, y as u64, row);
                }
                Ok(())
            } else {
                first_plane(next, plane)
            }
        };
        // At a periodic seam physical Z modulo the number of slots can
        // alias two live planes. Index the ring by consecutive taps instead.
        if self.boundaries[0].wraps(output.start[0], output.end[0], rz, depth) {
            return rolling::periodic_z(
                output,
                depth,
                rz,
                buffer,
                prepare,
                |z, buffer, slots, head, center| {
                    for y in 0..h {
                        self.columns(0, kz, center, slots as u64, dst.row_mut([z, y, 0]), |i| {
                            let slot = (head + i as usize) % slots;
                            &buffer[slot * area + y as usize * width..]
                        });
                    }
                },
            );
        }
        rolling::rolling_z(output, required, rz, buffer, prepare, |z, buffer, slots| {
            for y in 0..h {
                self.columns(0, kz, z, depth, dst.row_mut([z, y, 0]), |sz| {
                    &buffer[(sz % slots) as usize * area + y as usize * width..]
                });
            }
        })
    }

    #[inline]
    fn columns<'a, T: Pixel + 'a>(
        &self,
        axis: usize,
        k: &[f64],
        center: u64,
        len: u64,
        out: &mut [T],
        row: impl Fn(u64) -> &'a [T],
    ) {
        let boundary = self.boundaries[axis];
        match self.numerics.kernel(boundary) {
            Kernel::Direct => zero_columns(k, center, len, out, row),
            Kernel::Paired => reflect_columns(k, center, len, out, |i, x| &row(i)[x..]),
            Kernel::Configured => {
                let r = (k.len() / 2) as u64;
                // CPU tuning: only the fringe depends on the physical boundary.
                let interior = center >= r && r < len - center;
                if self.numerics.periodic_direct(boundary) {
                    if interior {
                        return zero_columns(k, center, len, out, row);
                    }
                    // Present consecutive taps to the existing Float32 loop.
                    // Map one physical row per tap, even for wide supports.
                    zero_columns(k, r, k.len() as u64, out, |i| {
                        row(Boundary::<f64>::Periodic
                            .map(center as i128 + i as i128 - r as i128, len)
                            .unwrap())
                    })
                } else if self.numerics.paired_arithmetic() && interior {
                    super::reflect_forward(
                        k,
                        out,
                        |x| &row(center)[x..],
                        |d, x| (&row(center - d as u64)[x..], &row(center + d as u64)[x..]),
                    );
                } else if self.numerics.paired_arithmetic()
                    && boundary == Boundary::Periodic
                    && r <= len
                {
                    super::smoothing::periodic_columns(
                        k,
                        center as usize,
                        len as usize,
                        out,
                        |i, x| &row(i as u64)[x..],
                    )
                } else {
                    self.configured(k, boundary, Some((center, len)), out, |i, x| &row(i)[x..])
                }
            }
        }
    }

    #[inline]
    fn x_pass<T: Pixel>(&self, k: &[f64], row: &[T], out: &mut [T]) {
        let boundary = self.boundaries[2];
        match self.numerics.kernel(boundary) {
            Kernel::Direct => zero_x(k, row, out),
            Kernel::Paired => reflect_x(k, row, out),
            Kernel::Configured if self.numerics.paired_arithmetic() => {
                super::smoothing::smooth_x(k, boundary, boundary.fill(), row, out)
            }
            Kernel::Configured if self.numerics.periodic_direct(boundary) => {
                // CPU tuning: consume each shifted block in contiguous runs.
                // Only an edge crossing requires a modular coordinate.
                zero_row(k, out, |delta, w, x, mut acc| {
                    let mut i = Boundary::<f64>::Periodic
                        .map(x as i128 + delta, row.len() as u64)
                        .unwrap() as usize;
                    while !acc.is_empty() {
                        let n = acc.len().min(row.len() - i);
                        add_scaled(w)(&row[i..], &mut acc[..n]);
                        acc = &mut acc[n..];
                        i = 0;
                    }
                })
            }
            Kernel::Configured => self.configured(k, boundary, None, out, |_, x| &row[x..]),
        }
    }

    // CPU tuning (notes/CPU.md): retain only references to complete XY owners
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
        if self.boundaries[0].wraps(z, z + 1, r, shape[0]) && src.whole_rows() {
            for y in 0..shape[1] {
                self.columns(0, k, z, shape[0], dst.row_mut([z, y, 0]), |i| {
                    src.span([i, y, 0])
                });
            }
            return;
        }
        let first = src.view_at([start, 0, 0]);
        // A slab or a regular grid has the same transverse cuts at every Z.
        if first.region().end()[1..] != shape[1..]
            || end - start > INLINE_PLANES as u64
            || self.boundaries[0].wraps(z, z + 1, r, shape[0])
        {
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
                self.columns(axis, k, center, shape[axis], out, row);
            }
        }
    }

    // Read the first active axis from the original owners, including when
    // a skipped pass would previously have produced a contiguous XY plane.
    fn source_row<T: Pixel>(&self, src: &Window<T, 3>, axis: usize, p: [u64; 3], row: &mut [T]) {
        let k = &self.weights[axis];
        let len = src.shape().extents()[axis];
        let boundary = self.boundaries[axis];
        match (self.numerics.kernel(boundary), axis) {
            (Kernel::Configured, _) => self.configured(
                k,
                boundary,
                (axis != 2).then_some((p[axis], len)),
                row,
                |i, x| {
                    let mut q = p;
                    q[axis] = i;
                    q[2] = x as u64;
                    src.span(q)
                },
            ),
            (Kernel::Direct, 2) => zero_row(k, row, |delta, weight, x, acc| {
                src.visit_shifted([p[0], p[1], x as u64], delta, acc, add_scaled(weight));
            }),
            (Kernel::Direct, _) => zero_row(k, row, |delta, weight, x, acc| {
                if let Some(i) = Boundary::Constant(0.).map(i128::from(p[axis]) + delta, len) {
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
