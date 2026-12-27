use super::*;
use crate::{BinaryFilter, BinaryOp};

fn filter(op: Operation) -> Result<BinaryFilter> {
    Ok(match op {
        Median => return Err(ImageError::Kernel),
        Minimum | Maximum => BinaryFilter::Erode,
        Dilation => BinaryFilter::Dilate,
        Opening | WhiteTophat => BinaryFilter::Open,
        Closing | BlackTophat => BinaryFilter::Close,
    })
}

impl Ball {
    flat_methods!(<T:GreySample>);

    /// Typed scratch elements for a flat ball operation. Multiple passes
    /// alternate between the destination and one borrowed work volume.
    pub fn workspace_len(&self, op: Operation, shape: Shape<3>) -> Result<usize> {
        let n = shape.elements()?;
        Ok(if self.passes(filter(op)?).nth(1).is_some() {
            n
        } else {
            0
        })
    }

    /// Filter a dense volume with zero exterior at every pass. Maximum
    /// uses the erosion offsets, dilation their reflection.
    pub fn apply<T: GreySample>(
        &self,
        src: View<T, 3>,
        op: Operation,
        work: &mut [T],
        mut dst: ViewMut<T, 3>,
    ) -> Result<()> {
        let shape = src.shape();
        let (src, dst) = dense_pair(src, &mut dst)?;
        if !T::TOPHAT && matches!(op, WhiteTophat | BlackTophat) {
            return Err(ImageError::Kernel);
        }
        let work = work
            .get_mut(..self.workspace_len(op, shape)?)
            .ok_or(ImageError::Workspace)?;
        let [_, h, w] = dimensions(shape)?;
        let area = h * w;
        self.run(filter(op)?, src, work, dst, |(kind, pass), a, b| {
            for (z, out) in b.chunks_exact_mut(area).enumerate() {
                pass.extrema(
                    kind,
                    kind == BinaryOp::Dilate || op == Maximum,
                    z,
                    w,
                    |q| a.get(q.checked_mul(area)?..)?.get(..area),
                    out,
                );
            }
            Ok(())
        })?;
        if matches!(op, WhiteTophat | BlackTophat) {
            for (v, &s) in dst.iter_mut().zip(src) {
                *v = if op == WhiteTophat {
                    s.difference(*v)
                } else {
                    v.difference(s)
                };
            }
        }
        Ok(())
    }
}
