/// A position in three dimensions with named Cartesian coordinates.
///
/// Use `Point3<usize>` for voxel locations or `Point3<f64>` for continuous
/// coordinates. [Self::xyz] and [Self::zyx] only change the component order.
/// Both preserve the type, units and origin.
///
/// ```
/// use chunkprocessing::types::Point3;
///
/// let point = Point3 { x: 3, y: 2, z: 1 };
/// assert_eq!(point.xyz(), [3, 2, 1]); // true
/// assert_eq!(point.zyx(), [1, 2, 3]); // true
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Point3<T> {
    /// Position along X, the column axis.
    pub x: T,
    /// Position along Y, the row axis.
    pub y: T,
    /// Position along Z, the plane axis.
    pub z: T,
}

impl<T> Point3<T> {
    /// Return the coordinates in Cartesian order `[x, y, z]` for geometric calculations.
    #[inline]
    pub fn xyz(self) -> [T; 3] {
        [self.x, self.y, self.z]
    }

    /// Return the coordinates in array order `[z, y, x]` for indexing a volume.
    #[inline]
    pub fn zyx(self) -> [T; 3] {
        [self.z, self.y, self.x]
    }
}

/// A position in a plane, with named Cartesian coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Point2<T> {
    /// Position along X, the column axis.
    pub x: T,
    /// Position along Y, the row axis.
    pub y: T,
}

impl<T> Point2<T> {
    /// Return the coordinates in Cartesian order for geometric calculations.
    pub fn xy(self) -> [T; 2] {
        [self.x, self.y]
    }

    /// Return the coordinates in row and column order for array indexing.
    pub fn yx(self) -> [T; 2] {
        [self.y, self.x]
    }
}

impl<T> From<[T; 2]> for Point2<T> {
    fn from([x, y]: [T; 2]) -> Self {
        Self { x, y }
    }
}

impl<T> From<[T; 3]> for Point3<T> {
    fn from([x, y, z]: [T; 3]) -> Self {
        Self { x, y, z }
    }
}

impl<T> From<Point2<T>> for [T; 2] {
    fn from(point: Point2<T>) -> Self {
        point.xy()
    }
}

impl<T> From<Point3<T>> for [T; 3] {
    fn from(point: Point3<T>) -> Self {
        point.xyz()
    }
}
