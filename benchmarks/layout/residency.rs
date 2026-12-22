use chunkprocessing::{convolve_into, ImageView, ImageViewMut, Shape, Window};
const W: usize = 256;
const A: usize = W * W;
fn fill(z: usize, plane: &mut [f32]) {
    for (i, p) in plane.iter_mut().enumerate() {
        *p = (z + i / W + i % W) as f32;
    }
}
fn moments(i: usize, n: usize) -> (usize, usize) {
    let a = i.saturating_sub(1);
    let b = (i + 1).min(n - 1);
    let m = b + 1 - a;
    (m, (a + b) * m / 2)
}
fn verify(z: usize, d: usize, plane: &[f32]) {
    let (nz, sz) = moments(z, d);
    for (i, &v) in plane.iter().enumerate() {
        let (ny, sy) = moments(i / W, W);
        let (nx, sx) = moments(i % W, W);
        assert_eq!(v, (sz * ny * nx + sy * nz * nx + sx * ny * nz) as f32);
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let d: usize = args[2].parse().unwrap();
    let dims = [d as u64, W as u64, W as u64];
    let shape = Shape::new(dims).unwrap();
    let kernel = ImageView::new(&[1.; 27], [3; 3]).unwrap();
    if args[1] == "volume" {
        let mut src = vec![0.; A * d];
        for (z, p) in src.chunks_exact_mut(A).enumerate() {
            fill(z, p);
        }
        let mut dst = vec![0.; A * d];
        convolve_into(
            Window::whole(&src, dims).unwrap(),
            kernel,
            ImageViewMut::new(&mut dst, dims).unwrap(),
        )
        .unwrap();
        for (z, p) in dst.chunks_exact(A).enumerate() {
            verify(z, d, p);
        }
    } else {
        assert_eq!(args[1], "stream");
        let mut ring = std::array::from_fn::<_, 3, _>(|_| vec![0.; A]);
        let mut dst = vec![0.; A];
        let slice = [1, W as u64, W as u64];
        fill(0, &mut ring[0]);
        for z in 0..d {
            if z + 1 < d {
                fill(z + 1, &mut ring[(z + 1) % 3]);
            }
            let start = z.saturating_sub(1);
            let end = (z + 2).min(d);
            let mut views = [ImageView::new(&ring[start % 3], slice).unwrap(); 3];
            for k in start..end {
                views[k - start] = ImageView::new(&ring[k % 3], slice)
                    .unwrap()
                    .at([k as u64, 0, 0])
                    .unwrap();
            }
            convolve_into(
                Window::slabs(shape, 0, &views[..end - start]).unwrap(),
                kernel,
                ImageViewMut::new(&mut dst, slice)
                    .unwrap()
                    .at([z as u64, 0, 0])
                    .unwrap(),
            )
            .unwrap();
            verify(z, d, &dst);
        }
    }
}
