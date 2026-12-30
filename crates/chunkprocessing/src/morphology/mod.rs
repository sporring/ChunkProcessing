//! Morphology, connected components, object edits and distance transforms.
//!
//! Use [Ball] for radial neighborhoods, [Rectangle] for axis-aligned boxes
//! and [Neighborhood] for explicit offsets. [Boundary] shares the boundary rules
//! of [crate::convolution::Gaussian]. For radius-one extrema use [minimum_into] and [maximum_into].
//!
//! [label_into], [remove_small_objects] and [fill_holes] take a complete image. For a streamed scan,
//! start with [label_plane_into] and [merge_label_faces]. [edt_into] computes
//! distance to background. [signed_distance_slab_into] needs only a bounded halo.
use crate::median::MedianSample;
use crate::{region::Result, Boundary, ImageError, RankOutput, Scalar, Shape, View, ViewMut};

pub use ball::{Ball, BallPass, BinaryDifference, BinaryFilter, BinaryOp};
pub use distance::{
    distance_input_range, distance_scratch_for, edt_into, edt_with_workspace_into,
    signed_distance_into, signed_distance_planes_into, signed_distance_slab_into,
    signed_distance_windowed_into, signed_distance_with_workspace_into, DistancePlanes,
    DistanceWorkspace,
};
pub use extrema::{
    extrema_output_into, extrema_output_windowed_into, maximum_into, maximum_windowed_into,
    minimum_into, minimum_windowed_into,
};
pub use labeling::{
    bounding_boxes_into, connected_components_into, connected_components_windowed_into,
    connected_components_with_workspace_into, fill_holes, fill_holes_windowed_into,
    fill_holes_with_workspace_into, label_into, label_windowed_into, label_with_workspace_into,
    label_workspace_len, remove_small_objects, remove_small_objects_windowed_into,
    remove_small_objects_with_workspace_into, Label,
};
pub use labeling_slabs::{
    compact_labels, label_plane_into, merge_label_faces, remap_labels, slab_parent_len, LabelScan,
};
pub use neighborhood::Neighborhood;
pub use propagate::Propagate;
pub use rectangle::Rectangle;

/// Rank or morphological operation on a dense array.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    /// Select the middle vote, using the upper middle for even counts.
    Median,
    /// Select the least sample in the footprint.
    Minimum,
    /// Select the greatest sample in the footprint.
    Maximum,
    /// Take the maximum using reflected footprint offsets.
    Dilation,
    /// Erode then dilate.
    Opening,
    /// Dilate then erode.
    Closing,
    /// Subtract the opening from the input.
    WhiteTophat,
    /// Subtract the input from the closing.
    BlackTophat,
}

/// Scalar ordering, differences and height conversion for grayscale morphology.
pub trait GreySample: Scalar + MedianSample {
    /// Subtract under this type's morphology arithmetic.
    fn difference(self, other: Self) -> Self;
    /// Whether the type supports top-hat differences.
    const TOPHAT: bool = true;
    /// Check whether a structural height is supported.
    fn valid_height(value: f64) -> bool {
        value.is_finite()
    }
    /// Convert the result of a non-flat pass to the sample type.
    fn structured_store(value: f64) -> Self {
        Self::truncate(value)
    }

    /// Convert a constant boundary value to the sample type. Integer and mask constants must be
    /// exact.
    fn constant(value: f64) -> Option<Self> {
        let v = Self::truncate(value);
        (value.is_finite() && v.into() == value).then_some(v)
    }
}

macro_rules! samples {
    ($($t:ty),*) => {$(
        impl GreySample for $t {
            fn valid_height(value:f64)->bool{value.fract()==0. && value.abs()<=4294967296.}
            fn structured_store(value:f64)->Self {value as i64 as Self}
            fn difference(self, other:Self) -> Self { self.wrapping_sub(other) }
        }
    )*};
}
samples!(u8, i8, u16, i16, u32, i32);
impl GreySample for f32 {
    fn constant(value: f64) -> Option<Self> {
        let v = value as f32;
        v.is_finite().then_some(v)
    }
    fn difference(self, b: Self) -> Self {
        self - b
    }
}
impl GreySample for f64 {
    fn difference(self, b: Self) -> Self {
        self - b
    }
}

use Operation::*;

// A footprint is independent of the operation. Both representations
// expose the same shortcuts and route through their own numerical kernel.
macro_rules! footprint_methods {
    ($generic:tt $($name:ident => $op:ident, $description:literal),+ $(,)?) => {$(
    footprint_methods!(@one $generic $name => $op, $description);
    )+};
    (@one [$($generic:tt)*] $name:ident => $op:ident, $description:literal) => {
        #[doc = $description]
        ///
        #[doc = concat!("For pooled storage use [Self::apply_with_workspace] with [Operation::", stringify!($op), "].")]
        ///
        /// # Arguments
        ///
        /// * `src` — Complete image in ZYX order.
        /// * `dst` — Writable image with the same shape as `src`.
        #[inline]
        pub fn $name $($generic)* (&self, src: View<T,D>, dst: ViewMut<T,D>) -> crate::region::Result<()> {
            self.apply(src, Operation::$op, dst)
        }
    };
}

macro_rules! flat_methods {
    ($($generic:tt)*) => {
        /// Filter the whole image, reserving only the scratch required by this operation.
        /// Multipass filters may need up to one temporary volume.
        ///
        /// # Arguments
        ///
        /// * `src` — Complete image in ZYX order.
        /// * `op` — Rank or morphological operation.
        /// * `dst` — Writable image with the same shape as `src`.
        #[inline]
        pub fn apply $($generic)* (&self, src: View<T,D>, op: Operation, mut dst: ViewMut<T,D>) -> crate::region::Result<()> {
            dense_pair(src, &mut dst)?;
            let mut work = crate::types::filled(self.required_workspace(op, src.shape())?, T::default())?;
            self.apply_with_workspace(src, op, &mut work, dst)
        }

        footprint_methods! { [$($generic)*]
            minimum => Minimum, "Replace each sample with the lowest value in its neighborhood.",
            maximum => Maximum, "Replace each sample with the highest value in its neighborhood.",
            erode => Minimum, "Shrink bright regions by taking the minimum over the structuring element.",
            dilate => Dilation, "Expand bright regions by taking the maximum over the reflected structuring element.",
            open => Opening, "Remove small bright features by eroding the image and then dilating it.",
            close => Closing, "Fill small dark gaps by dilating the image and then eroding it.",
            white_tophat => WhiteTophat, "Isolate small bright features by subtracting the opening from the input.",
            black_tophat => BlackTophat, "Isolate small dark features by subtracting the input from the closing.",
        }
    };
}

mod ball;
mod distance;
mod extrema;
mod labeling;
mod labeling_slabs;
mod neighborhood;
mod propagate;
mod rectangle;
mod structured;

// Keep metadata separate from typed pixel scratch. 128 entries cover
// a 5³ footprint and use at most 2 KiB of local storage on 64-bit targets.
// CPU tuning: inline the storage choice so the compiler sees the kernel's
// slice lengths and captures together. Measured on Apple Silicon.
#[inline(always)]
fn with_metadata<T: Copy>(len: usize, initial: T, run: impl FnOnce(&mut [T])) -> Result<()> {
    const LOCAL: usize = 128;
    let mut local;
    let mut heap;
    let table = if len <= LOCAL {
        local = [initial; LOCAL];
        &mut local[..len]
    } else {
        heap = crate::types::filled(len, initial)?;
        &mut heap[..]
    };
    run(table);
    Ok(())
}

fn dense_pair<'a, 'b, T, U, const D: usize>(
    src: View<'a, T, D>,
    dst: &'b mut ViewMut<U, D>,
) -> Result<(&'a [T], &'b mut [U])> {
    if src.shape() != dst.shape() {
        return Err(ImageError::Layout);
    }
    Ok((
        src.packed(src.region()).ok_or(ImageError::Layout)?,
        dst.packed_mut(dst.region()).ok_or(ImageError::Layout)?,
    ))
}

fn combine<T: Scalar>(
    boundary: Boundary<T>,
    plane: Option<&[T]>,
    out: &mut [T],
    w: usize,
    dy: i64,
    dx: i64,
    max: bool,
) {
    let merge = |a: T, b: T| {
        if max {
            a.max_sample(b)
        } else {
            a.min_sample(b)
        }
    };
    let start = (-dx).max(0) as usize;
    let end = w.saturating_sub(dx.max(0) as usize);
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        let Some(source) = plane.and_then(|p| {
            boundary
                .offset(y, dy, p.len() / w)
                .map(|q| &p[q * w..(q + 1) * w])
        }) else {
            for v in row {
                *v = merge(*v, boundary.fill());
            }
            continue;
        };
        // CPU tuning: contiguous X spans keep the boundary rule outside the interior loop.
        let border = |x: usize, v: &mut T| {
            *v = merge(
                *v,
                boundary
                    .offset(x, dx, w)
                    .map_or(boundary.fill(), |q| source[q]),
            );
        };
        for (x, v) in row[..start.min(w)].iter_mut().enumerate() {
            border(x, v);
        }
        if start < end {
            let first = (start as i64 + dx) as usize;
            for (v, &s) in row[start..end].iter_mut().zip(&source[first..]) {
                *v = merge(*v, s);
            }
        }
        for (i, v) in row[end..].iter_mut().enumerate() {
            border(end + i, v);
        }
    }
}
