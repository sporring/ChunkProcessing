//! One live stream per process. Send the entire byte result to the parent.
use super::{bits, Stream};
use chunkprocessing::BinaryFilter::*;
use std::io::Write;

pub fn measure(name: &str, route: &str) {
    let (filter, r) = match name {
        "Dilate" => (Dilate, 1),
        "Open" => (Open, 3),
        "Close" => (Close, 5),
        _ => unreachable!(),
    };
    const W: usize = 1024;
    let shape = [32, W, W];
    let mut sink = std::io::stdout().lock();
    let mut out = vec![vec![0; W * W]];
    let fill = |z: usize, plane: &mut [u8]| {
        for (i, d) in plane.iter_mut().enumerate() {
            *d = u8::from(((i % W + z) / 31 + (i / W + z) / 27 + z / 13).is_multiple_of(2));
        }
    };
    match route {
        "bytes" => Stream::<u8>::new(shape, filter, r, false)
            .run(&[], fill, &mut out, |_, a| sink.write_all(a).unwrap()),
        "convert" => {
            let mut last = vec![vec![0; W * W / 64]];
            let mut src = vec![0; W * W];
            Stream::<u64>::new(shape, filter, r, false).run(
                &[],
                |z, bits| {
                    fill(z, &mut src);
                    bits::pack_into(&src, W, bits);
                },
                &mut last,
                |_, bits| {
                    bits::unpack_into(bits, W, &mut out[0]);
                    sink.write_all(&out[0]).unwrap();
                },
            );
        }
        _ => unreachable!(),
    }
}
