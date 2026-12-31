//! Rank-sensitive region operations. A leading row range takes the place
//! of the Z range. The numerical kernels receive true YX descriptors.
use super::*;
use chunkprocessing::{
    geometry::{CriticalKind, CriticalPoint2, ExtremaBatch},
    Matrix2, Point2, Point3, Scalar, SymmetricMatrix2, Vector2,
};

#[repr(C)]
struct Record2 {
    position: Point2<f64>,
    eigenvalues: [f64; 2],
    kind: u64,
}
impl From<CriticalPoint2> for Record2 {
    fn from(p: CriticalPoint2) -> Self {
        Self {
            position: p.position,
            eigenvalues: p.eigenvalues,
            kind: p.kind as u64,
        }
    }
}
fn progress(batch: ExtremaBatch) -> u64 {
    batch.next_cell.map_or(u64::MAX, |n| n as u64)
}

impl RegionCall {
    pub(super) unsafe fn affine2(&self) -> R<u64> {
        let [a, b, x, c, d, y, ..] = self.real;
        let map = chunkprocessing::Affine2::from_rows([[a, b, x], [c, d, y]]);
        checked(map.inverse())?;
        let options = resampling::Options {
            interpolation: Interpolation::Linear,
            exterior: resampling::Exterior::Constant,
            fill: f32::from_bits(self.arg[0] as u32) as f64,
        };
        // SAFETY: disjoint, aligned Float32 arrays, checked within borrow_rank.
        unsafe {
            self.borrow_rank::<f32, 2>(|src| {
                let Source::Dense(v) = src else {
                    return Err(INVALID);
                };
                let [dst] = self.targets::<f32, 1, 2>()?;
                checked(resampling::resample_into(v, map.into(), options, dst))?;
                Ok(0)
            })
        }
    }

    pub(super) unsafe fn spatial2(&self) -> R<u64> {
        if self.op == op::TENSOR_LENGTH2 {
            let domain = Self::dimensions::<2>(self.shape)?;
            let out = checked(Region::new(
                [self.z, 0],
                Self::dimensions::<2>(self.output)?,
            ))?;
            if self.output[2] != self.shape[2] || out.end()[0] > self.shape[0] {
                return Err(INVALID);
            }
            return Ok(checked(self.tensor()?.required_workspace(domain, out))? as u64);
        }
        if self.shape != self.output {
            return Err(INVALID);
        }
        // SAFETY: borrow_rank checks every range and each writable slot is used once.
        unsafe {
            self.borrow_rank::<f32, 2>(|src| {
                let window = match src {
                    Source::Dense(v) => checked(Window::singleton(v.shape(), v))?,
                    Source::Slabs(w) => w,
                };
                checked(match self.op {
                    op::SOBEL2 => derivatives::sobel_windowed_into(window, {
                        let [dst] = self.targets::<f32, 1, 2>()?;
                        dst
                    }),
                    op::GRADIENT2 => derivatives::gradient_windowed_into(
                        window,
                        self.derivative_boundary()?,
                        Vector2(self.targets::<f32, 2, 2>()?),
                    ),
                    op::HESSIAN2 => derivatives::hessian_windowed_into(
                        window,
                        self.derivative_boundary()?,
                        SymmetricMatrix2::from_array(self.targets::<f32, 3, 2>()?),
                    ),
                    op::LAPLACIAN2 => {
                        derivatives::laplacian_windowed_into(window, self.derivative_boundary()?, {
                            let [dst] = self.targets::<f32, 1, 2>()?;
                            dst
                        })
                    }
                    op::TENSOR2 => self.tensor()?.apply_windowed(
                        window,
                        self.work[0].write()?,
                        SymmetricMatrix2::from_array(self.targets::<f32, 3, 2>()?),
                    ),
                    _ => return Err(INVALID),
                })?;
                Ok(0)
            })
        }
    }

    pub(super) unsafe fn edt<const D: usize>(&self) -> R<u64> {
        self.global()?;
        // SAFETY: rank, storage and all output ranges checked before typed access.
        unsafe {
            self.borrow_rank::<u8, D>(|src| {
                let Source::Dense(src) = src else {
                    return Err(INVALID);
                };
                let [dst] = self.targets::<f64, 1, D>()?;
                checked(morphology::edt_with_workspace_into(
                    src,
                    self.work[0].write()?,
                    dst,
                ))?;
                Ok(0)
            })
        }
    }

    pub(super) unsafe fn box_filter<T: Scalar, const D: usize>(&self) -> R<u64> {
        self.global()?;
        let [z, y, x] = self.arg;
        let filter = checked(if D == 2 {
            chunkprocessing::convolution::Box::new([size(y)?, size(x)?])
        } else {
            chunkprocessing::convolution::Box::new([size(z)?, size(y)?, size(x)?])
        })?
        .boundary(self.edge()?);
        // SAFETY: the source and both distinct output slots are checked by borrow.
        unsafe {
            self.borrow_rank::<T, D>(|src| {
                let Source::Dense(src) = src else {
                    return Err(INVALID);
                };
                let [dst] = self.targets::<T, 1, D>()?;
                checked(filter.convolve_with_workspace(src, self.work[0].write()?, dst))?;
                Ok(0)
            })
        }
    }

    pub(super) unsafe fn stationary2<T: Scalar>(&self) -> R<u64> {
        self.global()?;
        // SAFETY: checked, disjoint destinations. Record2 accepts arbitrary kind bits.
        unsafe {
            self.borrow_rank::<T, 2>(|src| {
                let Source::Dense(src) = src else {
                    return Err(INVALID);
                };
                if self.op == op::HESSIAN_AT2 {
                    let p = Point2 {
                        x: self.real[0],
                        y: self.real[1],
                    };
                    checked(
                        src.hessian_at_into(
                            p,
                            self.dst[0]
                                .write::<f64>()?
                                .try_into()
                                .map_err(|_| INVALID)?,
                        ),
                    )?;
                    return Ok(0);
                }
                let [next] = self.dst[1].write::<u64>()? else {
                    return Err(INVALID);
                };
                let batch =
                    checked(src.extrema_into(size(self.arg[0])?, self.dst[0].write::<Record2>()?))?;
                let n = batch.written;
                *next = progress(batch);
                Ok(n as u64)
            })
        }
    }

    // Fields have up to three independent read-only inputs. These calls
    // have no owner table, so the metadata slot supplies the third field.
    pub(super) unsafe fn fields(&self) -> R<u64> {
        self.global()?;
        if self.count != 0 {
            return Err(INVALID);
        }
        let writes = [self.dst[0].span()?, self.dst[1].span()?];
        disjoint(&writes)?;
        for w in &writes {
            separate(&range(self, 1)?, w)?;
        }
        let n = checked(Shape::new(self.shape).and_then(|s| s.elements()))?;
        let read_field = |loan: Buffer| -> R<&[f32]> {
            if loan.len::<f32>()? != n {
                return Err(INVALID);
            }
            for w in &writes {
                separate(&loan.span()?, w)?;
            }
            // SAFETY: nonempty, live, aligned and disjoint from all writes.
            Ok(unsafe { slice::from_raw_parts(loan.data.cast(), n) })
        };
        let a = read_field(self.src)?;
        let b = (self.weights.bytes != 0)
            .then(|| read_field(self.weights))
            .transpose()?;
        let c = (self.metadata.bytes != 0)
            .then(|| read_field(self.metadata))
            .transpose()?;
        // SAFETY: all writable ranges were checked against one another, the
        // request and the three inputs. Each selected slot is lent once.
        unsafe {
            if matches!(self.op, op::FAST2..=op::SCALE3) {
                let [next] = self.dst[1].write::<u64>()? else {
                    return Err(INVALID);
                };
                let kind = match self.arg[1] {
                    0 => CriticalKind::Unknown,
                    1 => CriticalKind::Maximum,
                    2 => CriticalKind::Minimum,
                    _ => return Err(INVALID),
                };
                let t = self.real[0];
                let first = size(self.arg[0])?;
                macro_rules! detect {
                    ($rank:literal,$point:ty,$fast:expr) => {{
                        let shape = Self::dimensions::<$rank>(self.shape)?;
                        let image = |data| checked(View::new(data, shape));
                        let v = image(a)?;
                        let dst = self.dst[0].write::<$point>()?;
                        checked(if self.op == $fast {
                            v.fast_extrema_into(kind, t, first, dst)
                        } else {
                            v.scale_extrema_into(
                                b.map(image).transpose()?,
                                c.map(image).transpose()?,
                                t,
                                first,
                                dst,
                            )
                        })?
                    }};
                }
                let batch = if self.op <= op::SCALE2 {
                    detect!(2, Point2<usize>, op::FAST2)
                } else {
                    detect!(3, Point3<usize>, op::FAST3)
                };
                let written = batch.written;
                *next = progress(batch);
                return Ok(written as u64);
            }
            let b = b.ok_or(INVALID)?;
            let v = Vector2([a, b]);
            let dst = self.dst[0].write::<f32>()?;
            let [x, y, z, w, ..] = self.real.map(|v| v as f32);
            checked(match self.op {
                op::MAGNITUDE2 => v.magnitude_into(dst),
                op::SQUARED2 => v.squared_magnitude_into(dst),
                op::DOT2 => v.dot_into(Vector2([x, y]), dst),
                op::PROJECT2 => v.project_into(
                    Matrix2([[x, y], [z, w]]),
                    Vector2([dst, self.dst[1].write()?]),
                ),
                op::HARRIS2 | op::FORSTNER2 => {
                    let m = SymmetricMatrix2::from_array([a, b, c.ok_or(INVALID)?]);
                    if self.op == op::HARRIS2 {
                        derivatives::harris_response2_into(m, x, dst)
                    } else {
                        derivatives::forstner_response2_into(m, dst)
                    }
                }
                _ => return Err(INVALID),
            })?;
        }
        Ok(0)
    }
}

impl RegionCall {
    pub(super) unsafe fn boxes2(&self) -> R<u64> {
        self.global()?;
        // SAFETY: all three coordinate and validity ranges are checked by borrow_rank.
        unsafe {
            self.borrow_rank::<u32, 2>(|src| {
                let Source::Dense(src) = src else {
                    return Err(INVALID);
                };
                checked(morphology::bounding_boxes_into(
                    src,
                    self.dst[0].write()?,
                    self.dst[1].write()?,
                    self.dst[2].write()?,
                ))?;
                Ok(0)
            })
        }
    }

    pub(super) unsafe fn partial2<T: derivatives::OperatorSample>(&self) -> R<u64> {
        self.global()?;
        let [a, b, _] = self.arg;
        let filter = checked(derivatives::GaussianPartial::new(
            [self.real[2], self.real[3]],
            [
                u8::try_from(a).map_err(|_| INVALID)?,
                u8::try_from(b).map_err(|_| INVALID)?,
            ],
        ))?
        .boundary(self.edge()?);
        // SAFETY: typed scalar dispatch and non-overlapping validated loans.
        unsafe {
            self.borrow_rank::<T, 2>(|src| {
                let Source::Dense(src) = src else {
                    return Err(INVALID);
                };
                let [dst] = self.targets::<T, 1, 2>()?;
                checked(filter.convolve_with_workspace(src, self.work[0].write::<T>()?, dst))?;
                Ok(0)
            })
        }
    }

    pub(super) unsafe fn morphology2<T: morphology::GreySample>(&self) -> R<u64> {
        self.global()?;
        let [operation, parameter, query] = self.arg;
        let op = crate::volume::array_operation(u8::try_from(operation).map_err(|_| INVALID)?)?;
        let shape = Self::dimensions::<2>(self.shape)?;
        checked(shape.elements())?;
        let fill = T::constant(self.real[1]).ok_or(INVALID)?;
        let edge = crate::volume::median_boundary(parameter, fill);
        // SAFETY: filter data is immutable and checked against every write by
        // borrow_rank. Query-only requests borrow no pixel or scratch storage.
        unsafe {
            macro_rules! apply {
                ($filter:expr) => {{
                    let filter = $filter;
                    if query == 1 {
                        return Ok(checked(filter.required_workspace(op, shape))? as u64);
                    }
                    if query != 0 {
                        return Err(INVALID);
                    }
                    self.borrow_rank::<T, 2>(|src| {
                        let Source::Dense(src) = src else {
                            return Err(INVALID);
                        };
                        let [dst] = self.targets::<T, 1, 2>()?;
                        checked(filter.apply_with_workspace(src, op, self.work[0].write()?, dst))?;
                        Ok(0)
                    })
                }};
            }
            match self.op {
                op::DISK => {
                    let disk = checked(morphology::Ball::new(
                        u32::try_from(parameter).map_err(|_| INVALID)?,
                    ))?;
                    apply!(if self.real[0] == 1. {
                        disk.approximate()
                    } else {
                        disk
                    })
                }
                op::RECTANGLE2 | op::NEIGHBORHOOD2 => {
                    let n = self.weights.len::<[i32; 2]>()?;
                    self.weights.span()?;
                    if n == 0 {
                        return Err(INVALID);
                    }
                    let offsets = slice::from_raw_parts(self.weights.data.cast::<[i32; 2]>(), n);
                    if self.op == op::RECTANGLE2 {
                        let [size, anchor] = offsets else {
                            return Err(INVALID);
                        };
                        apply!(morphology::Rectangle {
                            size: size.map(|x| x as usize),
                            anchor: anchor.map(|x| x as usize),
                            boundary: edge?
                        })
                    } else {
                        apply!(morphology::Neighborhood {
                            offsets,
                            boundary: edge?
                        })
                    }
                }
                _ => Err(INVALID),
            }
        }
    }
}
