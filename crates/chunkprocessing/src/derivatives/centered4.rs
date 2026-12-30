//! Shared ZYX smoothing for the five-point first derivative.
//! Plane index 0 denotes physical Z = -2. Interior planes start at 2.
use crate::Scalar;
use crate::{
    convolution::smoothing::{columns, smooth_x},
    Boundary,
};

/// Smooth an exterior row or plane. With nearest extension, the center and outward tap always
/// reference the edge. Only the inward tap can reach a different sample.
/// This also handles singletons and Gaussian support wider than the axis.
fn outside<T: Scalar>(k: &[f64], edge: Boundary, src: &[T], face: usize, out: &mut [T]) {
    let stride = out.len();
    let last = src.len() / stride - 1;
    let distance = [2, 1, 1, 2][face];
    if edge != Boundary::Nearest {
        let center = if face < 2 {
            -(distance as i64)
        } else {
            (last + distance) as i64
        };
        let radius = k.len() / 2;
        for (j, v) in out.iter_mut().enumerate() {
            let at = |d| {
                edge.offset(0, center + d, last + 1)
                    .map_or_else(|| edge.fill(), |q| src[q * stride + j].into())
            };
            let mut sum = k[radius].mul_add(at(0), 0.);
            for (i, &wt) in k[..radius].iter().enumerate() {
                let d = (radius - i) as i64;
                sum = wt.mul_add(at(-d) + at(d), sum);
            }
            *v = T::truncate(sum);
        }
        return;
    }
    let span = |inset: usize| {
        let q = inset.min(last);
        let start = if face < 2 { q } else { last - q } * stride;
        &src[start..start + stride]
    };
    let r = k.len() / 2;
    let edge = span(0);
    // CPU numerics: preserve the fused center then symmetric-pair order.
    for (block, chunk) in out.chunks_mut(64).enumerate() {
        let start = block * 64;
        let edge = &edge[start..start + chunk.len()];
        let mut acc = [0.; 64];
        let sums = &mut acc[..chunk.len()];
        for (sum, &v) in sums.iter_mut().zip(edge) {
            *sum = k[r].mul_add(v.into(), 0.);
        }
        for (i, &wt) in k[..r].iter().enumerate() {
            let inward = &span((r - i).saturating_sub(distance))[start..];
            for ((sum, &a), &b) in sums.iter_mut().zip(edge).zip(inward) {
                *sum = wt.mul_add(a.into() + b.into(), *sum);
            }
        }
        for (v, &sum) in chunk.iter_mut().zip(sums.iter()) {
            *v = T::truncate(sum);
        }
    }
}

/// Produce one smoothed plane. Only physical Z centers need exterior X/Y
/// samples. The stencil never visits exterior corners or diagonal neighbors.
pub(super) fn plane<T: Scalar>(
    [d, h, w]: [usize; 3],
    (k, edge): (&[f64], Boundary),
    src: &[T],
    p: usize,
    tmp: &mut [T],
    ring: &mut [T],
    faces: &mut [T],
) {
    let area = h * w;
    let (a, b) = tmp.split_at_mut(area);
    let dst = &mut ring[p % 5 * area..][..area];
    let physical = (2..d + 2).contains(&p);
    if physical {
        columns(k, edge, edge.fill(), src, p - 2, a);
    } else {
        outside(k, edge, src, if p < 2 { p } else { p - d }, a);
    }
    for (y, row) in b.chunks_exact_mut(w).enumerate() {
        columns(k, edge, edge.fill(), a, y, row);
    }
    for (line, row) in b.chunks_exact(w).zip(dst.chunks_exact_mut(w)) {
        smooth_x(k, edge, edge.fill(), line, row);
    }
    if !physical {
        return;
    }
    let (ys, xs) = faces.split_at_mut(4 * w);
    // Reuse the Y pass buffer once the four exterior X samples for every
    // physical row are complete. No extra image or copied center needed.
    for (line, edges) in b.chunks_exact(w).zip(xs.as_chunks_mut::<4>().0) {
        for (face, value) in edges.iter_mut().enumerate() {
            outside(k, edge, line, face, std::slice::from_mut(value));
        }
    }
    for (face, row) in ys.chunks_exact_mut(w).enumerate() {
        outside(k, edge, a, face, &mut b[..w]);
        smooth_x(k, edge, edge.fill(), &b[..w], row);
    }
}

#[inline]
fn stencil<T: Scalar>(a: T, b: T, c: T, d: T) -> T {
    // CPU numerics: subtract pairs in f64 before the single typed store.
    T::truncate((8. * (c.into() - b.into()) - (d.into() - a.into())) / 12.)
}

// CPU tuning: resolve plane and row boundaries once per contiguous span.
fn spans<T: Scalar>([a, b, c, d]: [&[T]; 4], dst: &mut [T]) {
    for (i, v) in dst.iter_mut().enumerate() {
        *v = stencil(a[i], b[i], c[i], d[i]);
    }
}

pub(super) fn partial<T: Scalar>(
    [_, h, w]: [usize; 3],
    z: usize,
    axis: usize,
    ring: &[T],
    faces: &[T],
    dst: &mut [T],
) {
    let area = h * w;
    let plane = |p: usize| &ring[p % 5 * area..][..area];
    if axis == 0 {
        spans([z, z + 1, z + 3, z + 4].map(plane), dst);
        return;
    }
    let center = plane(z + 2);
    let (ys, xs) = faces.split_at(4 * w);
    let row = |p: usize| match p {
        0 | 1 => &ys[p * w..][..w],
        _ if p >= h + 2 => &ys[(p - h) * w..][..w],
        _ => &center[(p - 2) * w..][..w],
    };
    for (y, out) in dst.chunks_exact_mut(w).enumerate() {
        if axis == 1 {
            spans([y, y + 1, y + 3, y + 4].map(row), out);
            continue;
        }
        let line = &center[y * w..][..w];
        let edges = &xs[y * 4..][..4];
        let at = |p: usize| match p {
            0 | 1 => edges[p],
            _ if p >= w + 2 => edges[p - w],
            _ => line[p - 2],
        };
        let left = w.min(2);
        let right = w.saturating_sub(2).max(left);
        for x in (0..left).chain(right..w) {
            out[x] = stencil(at(x), at(x + 1), at(x + 3), at(x + 4));
        }
        if w > 4 {
            spans(
                [line, &line[1..], &line[3..], &line[4..]],
                &mut out[2..w - 2],
            );
        }
    }
}
