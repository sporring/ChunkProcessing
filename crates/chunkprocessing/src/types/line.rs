/// A finite straight segment including both endpoints.
/// Use [crate::Point2] in a plane or [crate::Point3] in space.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Line<P> {
    /// First endpoint.
    pub a: P,
    /// Second endpoint.
    pub b: P,
}

/// A piecewise linear curve that may have several disconnected parts.
/// Each segment carries its own endpoints so batches can be appended directly.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Curve<P> {
    /// Segments in emission order. Adjacent entries need not share an endpoint.
    pub segments: Vec<Line<P>>,
}
