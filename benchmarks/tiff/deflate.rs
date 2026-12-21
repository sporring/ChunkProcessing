#[cfg(test)]
mod tests {
    #[test]
    fn invalid_streams() {
        let bytes = vec![42u8; 65536];
        let mut z = flate2::Decompress::new(true);
        let stream =
            tiff_writer::compress::compress(&bytes, tiff_core::Compression::Deflate, 0).unwrap();
        let mut out = vec![0; bytes.len()];
        assert!(super::decode(&mut z, &stream, &mut out));
        assert_eq!(out, bytes);
        assert!(!super::decode(&mut z, &stream, &mut out[1..]));
        assert!(!super::decode(
            &mut z,
            &stream[..stream.len() - 1],
            &mut out
        ));
        let mut bad = stream.clone();
        bad.push(0);
        assert!(!super::decode(&mut z, &bad, &mut out));
        let mut bad = stream.clone();
        *bad.last_mut().unwrap() ^= 1;
        assert!(!super::decode(&mut z, &bad, &mut out));
        assert!(super::decode(&mut z, &stream, &mut out));
    }
}
use flate2::{Compress, Decompress, FlushCompress, FlushDecompress, Status};
use std::hint::black_box;
use std::time::Instant;
use tiff_core::Compression;

fn decode(z: &mut Decompress, src: &[u8], dst: &mut [u8]) -> bool {
    z.reset(true);
    matches!(
        z.decompress(src, dst, FlushDecompress::Finish),
        Ok(Status::StreamEnd)
    ) && z.total_in() == src.len() as u64
        && z.total_out() == dst.len() as u64
}
fn encode(z: &mut Compress, src: &[u8], dst: &mut [u8]) -> usize {
    z.reset();
    assert_eq!(
        z.compress(src, dst, FlushCompress::Finish).unwrap(),
        Status::StreamEnd
    );
    assert_eq!(z.total_in(), src.len() as u64);
    z.total_out() as usize
}
fn measure(name: &str, bytes: usize, mut f: impl FnMut() -> usize) {
    let mut ms = [0.; 5];
    let mut size = 0;
    for v in &mut ms {
        let t = Instant::now();
        size = black_box(f());
        *v = t.elapsed().as_secs_f64() * 1000.;
    }
    ms[2..].sort_by(f64::total_cmp);
    println!(
        "{name},{size},{:.3},{:.3},{:.3},{:.2}",
        ms[0],
        ms[1],
        ms[3],
        bytes as f64 / 1048.576 / ms[3]
    );
}
fn main() {
    let block = std::env::args().nth(1).unwrap().parse::<usize>().unwrap();
    let data = std::fs::read("samples").unwrap();
    let raw: Vec<_> = data.chunks_exact(block).collect();
    let stream = std::fs::read("streams").unwrap();
    let mut p = stream.as_slice();
    let mut source = Vec::new();
    while !p.is_empty() {
        let n = u32::from_le_bytes(p[..4].try_into().unwrap()) as usize;
        source.push(&p[4..4 + n]);
        p = &p[4 + n..];
    }
    assert_eq!(source.len(), raw.len());
    let mut decoded = vec![0; block];
    let mut decoder = Decompress::new(true);
    for (src, expected) in source.iter().zip(&raw) {
        assert_eq!(
            &tiff_reader::filters::decompress(8, src, 0, None, block).unwrap(),
            expected
        );
        assert!(decode(&mut decoder, src, &mut decoded));
        assert_eq!(&decoded, expected);
    }
    let input_size = source.iter().map(|s| s.len()).sum();
    measure("reader,6", data.len(), || {
        for src in &source {
            black_box(tiff_reader::filters::decompress(8, src, 0, None, block).unwrap());
        }
        input_size
    });
    measure("reuse-read,6", data.len(), || {
        for src in &source {
            assert!(decode(&mut decoder, src, black_box(&mut decoded)));
        }
        input_size
    });
    for level in [1, 2, 3, 6] {
        let mut writer = Compress::new(flate2::Compression::new(level), true);
        let mut dst = vec![0; block * 2];
        let fork = |s: &[u8]| {
            tiff_writer::compress::compress_with_level(s, Compression::Deflate, Some(level), 0)
                .unwrap()
        };
        let mut verify = Vec::new();
        for s in &raw {
            let n = encode(&mut writer, s, &mut dst);
            for encoded in [fork(s).as_slice(), &dst[..n]] {
                verify.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
                verify.extend_from_slice(encoded);
            }
        }
        std::fs::write(format!("check-{level}"), verify).unwrap();
        measure(&format!("writer,{level}"), data.len(), || {
            raw.iter().map(|s| black_box(fork(s)).len()).sum()
        });
        measure(&format!("reuse-write,{level}"), data.len(), || {
            raw.iter()
                .map(|s| encode(&mut writer, s, black_box(&mut dst)))
                .sum()
        });
    }
}
