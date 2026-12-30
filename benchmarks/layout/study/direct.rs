//! Single-worker resident comparisons. All fixture I/O and checks are untimed.
use chunkprocessing::{
    fft::{self, Complex32, Plan},
    median, morphology, Comparison, Shape, View, ViewMut,
};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn read<T>(path: &Path, n: usize, decode: fn([u8; 4]) -> T) -> Result<Vec<T>> {
    let mut input = BufReader::with_capacity(1 << 18, File::open(path)?);
    assert_eq!(input.get_ref().metadata()?.len(), 4 * n as u64);
    let mut data = Vec::with_capacity(n);
    let mut buf = [0; 65536];
    while data.len() < n {
        let bytes = ((n - data.len()) * 4).min(buf.len());
        input.read_exact(&mut buf[..bytes])?;
        data.extend(buf[..bytes].as_chunks::<4>().0.iter().copied().map(decode));
    }
    Ok(data)
}

fn resident(folder: &Path, n: usize, prepared: bool) -> Result<()> {
    let spatial = Shape::new([n as u64; 3])?;
    let packed = Shape::new([n as u64, n as u64, (n / 2 + 1) as u64])?;
    let input = read(
        &folder.join("input"),
        spatial.elements()?,
        f32::from_le_bytes,
    )?;
    let mut output = vec![0f32; input.len()];
    let mut spectrum = vec![Complex32::default(); packed.elements()?];
    let mut control = if prepared {
        let p = Plan::real(spatial)?;
        let scratch = vec![Complex32::default(); p.forward_work_len().max(p.inverse_work_len())];
        Some((
            p,
            vec![0f32; n],
            scratch,
            vec![Complex32::default(); spectrum.len()],
        ))
    } else {
        None
    };
    for i in 0..4 {
        let start = Instant::now();
        if let Some((plan, row, work, _)) = &mut control {
            plan.forward_real_into(&input, row, work, &mut spectrum)?;
        } else {
            fft::forward_real_into(
                View::new(&input, spatial)?,
                ViewMut::new(&mut spectrum, packed)?,
            )?;
        }
        let mid = Instant::now();
        if let Some((plan, _, work, tmp)) = &mut control {
            plan.inverse_real_into(&spectrum, tmp, work, &mut output)?;
        } else {
            fft::inverse_real_into(
                View::new(&spectrum, packed)?,
                ViewMut::new(&mut output, spatial)?,
            )?;
        }
        let end = Instant::now();
        let (mut diff, mut norm) = (0., 0.);
        for (&a, &b) in input.iter().zip(&output) {
            let a = f64::from(a);
            diff += (a - f64::from(b)).powi(2);
            norm += a * a;
        }
        let error = (diff / norm).sqrt();
        println!(
            "pair {i} {} {} {error}",
            (mid - start).as_nanos() as f64 / 1e6,
            (end - mid).as_nanos() as f64 / 1e6
        );
        assert!(error < 2e-5);
    }
    let mut f = BufWriter::with_capacity(1 << 18, File::create(folder.join("output"))?);
    for v in spectrum {
        f.write_all(&v.re.to_le_bytes())?;
        f.write_all(&v.im.to_le_bytes())?;
    }
    f.flush()?;
    Ok(())
}

fn calls(folder: &Path, case: &str) -> Result<()> {
    let shape = Shape::new([32, 128, 128])?;
    let n = shape.elements()?;
    for (name, level) in [("ramp", 127f32), ("uniform", 0.125)] {
        let file = |suffix: &str| folder.join(format!("{name}.{suffix}"));
        let src = read(&file("raw"), n, f32::from_le_bytes)?;
        if case == "median" {
            let expected = read(&file("ref"), n, u32::from_le_bytes)?;
            let mut work = [0.; 125];
            let mut dst = vec![0f32; n];
            for i in 0..7 {
                dst.fill(f32::NAN);
                let start = Instant::now();
                median::median_with_workspace_into(
                    View::new(&src, shape)?,
                    2,
                    &mut work,
                    ViewMut::new(&mut dst, shape)?,
                )?;
                let ns = start.elapsed().as_nanos();
                assert!(dst.iter().map(|x| x.to_bits()).eq(expected.iter().copied()));
                println!("median {name} {i} {ns}");
            }
            continue;
        }
        assert_eq!(case, "masks");
        let mask = std::fs::read(file("mask"))?;
        let expected = read(&file("labels"), n, u32::from_le_bytes)?;
        let components = *expected.iter().max().unwrap() as usize;
        let mut dst = vec![0; n];
        let mut labels = vec![0u32; n];
        let mut parents = vec![0; morphology::label_workspace_len(shape)?];
        for i in 0..7 {
            for (p, &x) in dst.iter_mut().zip(&mask) {
                *p = 1 - x;
            }
            let start = Instant::now();
            View::new(&src, shape)?.compare_into(
                level,
                Comparison::Greater,
                ViewMut::new(&mut dst, shape)?,
            )?;
            let ns = start.elapsed().as_nanos();
            assert!(dst == mask);
            println!("threshold {name} {i} {ns}");
        }
        for i in 0..7 {
            labels.fill(u32::MAX);
            let start = Instant::now();
            let count = morphology::label_with_workspace_into(
                View::new(&mask, shape)?,
                1,
                &mut parents,
                ViewMut::new(&mut labels, shape)?,
            )?;
            let ns = start.elapsed().as_nanos();
            assert!(count == components && labels == expected);
            println!("labels {name} {i} {ns}");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    match args[1].as_str() {
        "rust" | "prepared" => {
            resident(Path::new(&args[3]), args[2].parse()?, args[1] == "prepared")
        }
        group => calls(Path::new(&args[2]), group),
    }
}
