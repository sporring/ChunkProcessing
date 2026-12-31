//! Locate extrema, trace zero crossings and intersect curves and surfaces.
//!
//! [crate::View::extrema] locates simultaneous gradient zeros at subpixel resolution.
//! [crate::View::fast_extrema] and [crate::View::scale_extrema] select strict grid samples.
//! Use the corresponding `_into` methods for caller-owned output.
//! Free functions take peer inputs such as two planes or two lists of segments.
//!
//! [crate::View::zero_lines] and [crate::View::zero_surface] use the same linear interpolation.
//! Measured surfaces end at the image boundary. Add [crate::View::surface_caps] for
//! display. Intersection iterators operate on borrowed primitive batches.
//!
//! Use [Length] and [SurfaceArea] for borrowed batches of segments and
//! triangles. Individual primitives, curves and meshes have inherent methods.
//!
//! Import [Draw] to paint directly into a positioned plane or volume.
//! A detector's output batch can be drawn immediately. Use [ZOrder] only
//! when planning a sweep through an existing list.

mod caps;
mod contour;
mod draw;
pub use draw::Draw;
mod extrema;
mod intersection;
mod measures;
pub use measures::{Length, SurfaceArea};
mod stationary;
mod surface;
mod z_order;
pub use z_order::{ZOrder, ZSpan};

pub use caps::{surface_caps_plane_into, SurfaceFace};
pub use contour::zero_lines_rows_into;
pub use extrema::{fast_extrema_plane_into, scale_extrema_plane_into};
pub use intersection::{
    intersect_curves, intersect_line_surface, intersect_line_surface_into, intersect_line_triangle,
    intersect_lines, intersect_lines_into, intersect_surfaces, intersect_surfaces_into,
    intersect_triangles, IntersectionBatch,
};
pub use stationary::{CriticalKind, CriticalPoint, CriticalPoint2, ExtremaBatch};
pub use surface::{
    marching_tetrahedra_padded_plane_into, marching_tetrahedra_plane_into, zero_surface_plane_into,
    MeshBatch,
};

use crate::{region::Result, ImageError};

// Start at the inside endpoint for bitwise agreement on shared edges.
// Only the explicit padded algorithm retains the reference midpoint rule.
fn fraction<const PAD: bool>(a: f64, b: f64, iso: f64) -> f64 {
    let delta = b - a;
    if PAD && delta.abs() < 1e-12 {
        0.5
    } else if delta.is_infinite() {
        (iso * 0.5 - a * 0.5) / (b * 0.5 - a * 0.5)
    } else {
        (iso - a) / delta
    }
    .clamp(0., 1.)
}

fn append<T>(out: &mut Vec<T>, item: T) -> Result<()> {
    out.try_reserve(1).map_err(|_| ImageError::Workspace)?;
    out.push(item);
    Ok(())
}

fn writer<T>(dst: &mut [T]) -> impl FnMut(T) -> Result<()> + '_ {
    let mut slots = dst.iter_mut();
    move |value| {
        *slots.next().ok_or(ImageError::Buffer)? = value;
        Ok(())
    }
}

fn validate_batch(first: usize, count: usize, capacity: usize, minimum: usize) -> Result<()> {
    if capacity < minimum {
        return Err(ImageError::Buffer);
    }
    if first != 0 && first >= count {
        return Err(ImageError::Bounds);
    }
    Ok(())
}
