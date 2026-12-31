//! Direct 2D calls, separate from the Python and .NET adapters.
use chunkprocessing::{
    fft::{self, Complex32, Plan},
    median,
    morphology::{self, Operation},
    Ball, Comparison, Shape, View, ViewMut,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
mod layouts;

struct Count;
#[global_allocator]
static HEAP: Count = Count;
static REQUESTS: AtomicUsize = AtomicUsize::new(0);
// SAFETY: forward the same pointers and layouts unchanged to the system allocator.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        REQUESTS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
fn read<T, const B: usize>(count: usize, decode: fn([u8; B]) -> T) -> Vec<T> {
    let mut f = BufReader::new(File::open("input").unwrap());
    assert_eq!(f.get_ref().metadata().unwrap().len() as usize, count * B);
    (0..count)
        .map(|_| {
            let mut b = [0; B];
            f.read_exact(&mut b).unwrap();
            decode(b)
        })
        .collect()
}
fn write<T: Copy, const B: usize>(path: &str, a: &[T], encode: fn(T) -> [u8; B]) {
    let mut f = BufWriter::new(File::create(path).unwrap());
    for x in a {
        f.write_all(&encode(*x)).unwrap()
    }
    f.flush().unwrap()
}
fn measure(visits: usize, mut call: impl FnMut()) {
    let mut log = File::create("times").unwrap();
    let mut alloc = File::create("allocations").unwrap();
    for _ in 0..visits {
        let start = REQUESTS.load(Relaxed);
        let t = Instant::now();
        call();
        let dt = t.elapsed();
        let requests = REQUESTS.load(Relaxed) - start;
        writeln!(log, "{}", dt.as_nanos()).unwrap();
        writeln!(alloc, "{requests}").unwrap();
    }
}
fn transform(n: usize, s: Shape<2>, prepared: bool) {
    let a = read(n * n, f32::from_le_bytes);
    let mut b = vec![0f32; n * n];
    let packed = Shape::new([n as u64, (n / 2 + 1) as u64]).unwrap();
    let mut spectrum = vec![Complex32::default(); n * (n / 2 + 1)];
    let mut plan = prepared.then(|| {
        let p = Plan::real(s).unwrap();
        let work = vec![Complex32::default(); p.forward_work_len().max(p.inverse_work_len())];
        (
            p,
            vec![0f32; n],
            work,
            vec![Complex32::default(); spectrum.len()],
        )
    });
    let mut log = File::create("times").unwrap();
    let mut alloc = File::create("allocations").unwrap();
    for i in 1..=4 {
        let before = REQUESTS.load(Relaxed);
        let t = Instant::now();
        if let Some((p, row, work, _)) = &mut plan {
            p.forward_real_into(&a, row, work, &mut spectrum).unwrap()
        } else {
            fft::forward_real_into(
                View::new(&a, s).unwrap(),
                ViewMut::new(&mut spectrum, packed).unwrap(),
            )
            .unwrap()
        }
        let mid = Instant::now();
        if let Some((p, _, work, tmp)) = &mut plan {
            p.inverse_real_into(&spectrum, tmp, work, &mut b).unwrap()
        } else {
            fft::inverse_real_into(
                View::new(&spectrum, packed).unwrap(),
                ViewMut::new(&mut b, s).unwrap(),
            )
            .unwrap()
        }
        let end = Instant::now();
        let requests = REQUESTS.load(Relaxed) - before;
        writeln!(log, "{} {}", (mid - t).as_nanos(), (end - mid).as_nanos()).unwrap();
        writeln!(alloc, "{requests}").unwrap();
        write(&format!("back{i}"), &b, f32::to_le_bytes);
    }
    write("output", &spectrum, |z| {
        let mut b = [0; 8];
        b[..4].copy_from_slice(&z.re.to_le_bytes());
        b[4..].copy_from_slice(&z.im.to_le_bytes());
        b
    });
}
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let op = &args[0];
    let n: usize = args[1].parse().unwrap();
    let count = n * n;
    let s = Shape::new([n as u64; 2]).unwrap();
    if op == "traversal" {
        layouts::traversal(n);
    } else if op == "layouts" {
        layouts::resident(n);
    } else if op == "sweep" {
        let q = args[3].parse().unwrap();
        if q <= 32 {
            layouts::sweep::<34>(n, &args[2], q)
        } else {
            layouts::sweep::<1024>(n, &args[2], q)
        }
    } else if op.starts_with("fft") {
        transform(n, s, op == "fft-prepared")
    } else if op.starts_with("labels") {
        let a = fs::read("input").unwrap();
        let mut dst = vec![0u32; count];
        let mut parents = vec![0u32; morphology::label_workspace_len(s).unwrap()];
        measure(7, || {
            morphology::label_with_workspace_into(
                View::new(&a, s).unwrap(),
                1,
                &mut parents,
                ViewMut::new(&mut dst, s).unwrap(),
            )
            .unwrap();
        });
        write("output", &dst, u32::to_le_bytes);
    } else if op == "disk" {
        let a = fs::read("input").unwrap();
        let mut dst = vec![0u8; count];
        let ball = Ball::new(1).unwrap();
        let mut work = vec![0; ball.required_workspace(Operation::Dilation, s).unwrap()];
        measure(10, || {
            ball.apply_with_workspace(
                View::new(&a, s).unwrap(),
                Operation::Dilation,
                &mut work,
                ViewMut::new(&mut dst, s).unwrap(),
            )
            .unwrap()
        });
        fs::write("output", dst).unwrap()
    } else if op.starts_with("u16") {
        let a = read(count, u16::from_le_bytes);
        let mut dst = vec![0u8; count];
        measure(10, || {
            View::new(&a, s)
                .unwrap()
                .compare_into(
                    128,
                    Comparison::GreaterOrEqual,
                    ViewMut::new(&mut dst, s).unwrap(),
                )
                .unwrap()
        });
        fs::write("output", dst).unwrap()
    } else {
        let a = read(count, f32::from_le_bytes);
        if op.starts_with("threshold") {
            let level = if op.ends_with("ramp") { 127. } else { 0.125 };
            let mut dst = vec![0u8; count];
            measure(7, || {
                View::new(&a, s)
                    .unwrap()
                    .compare_into(
                        level,
                        Comparison::Greater,
                        ViewMut::new(&mut dst, s).unwrap(),
                    )
                    .unwrap()
            });
            fs::write("output", dst).unwrap()
        } else {
            let mut dst = vec![0f32; count];
            if op == "conv" {
                let mut k = [1. / 32.; 9];
                k[4] = 6. / 32.;
                let kernel = View::new(&k, Shape::new([3, 3]).unwrap()).unwrap();
                measure(10, || {
                    chunkprocessing::convolve_into(
                        View::new(&a, s).unwrap(),
                        kernel,
                        ViewMut::new(&mut dst, s).unwrap(),
                    )
                    .unwrap()
                });
            } else {
                assert!(op.starts_with("median"));
                let mut work = [0.; 25];
                measure(7, || {
                    median::median_with_workspace_into(
                        View::new(&a, s).unwrap(),
                        2,
                        &mut work,
                        ViewMut::new(&mut dst, s).unwrap(),
                    )
                    .unwrap()
                });
            }
            write("output", &dst, f32::to_le_bytes)
        }
    }
    // Let the parent inspect this live process after all timed work and checks.
    #[cfg(windows)]
    if args.last().is_some_and(|s| s == "--wait-for-rss") {
        println!("ready-for-rss");
        std::io::stdout().flush().unwrap();
        std::io::stdin().read_line(&mut String::new()).unwrap();
    }
}
