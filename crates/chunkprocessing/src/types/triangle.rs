use super::Point3;

/// An ordered triangle with three Cartesian vertices.
/// Surface extraction uses Float64 voxel coordinates. Use [Triangle::surface_area]
/// with XYZ spacing to measure a face in physical units.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Triangle<T> {
    /// First vertex of the oriented face.
    pub a: Point3<T>,
    /// Second vertex in winding order.
    pub b: Point3<T>,
    /// Third vertex in winding order.
    pub c: Point3<T>,
}

/// A surface represented by explicit triangular faces in Cartesian space.
/// Each face carries its own vertices. The mesh needs no global vertex index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SurfaceMesh<T> {
    /// Triangles in emission order, suitable for [SurfaceMesh::surface_area].
    pub triangles: Vec<Triangle<T>>,
}
