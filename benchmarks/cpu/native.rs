//! Single-worker native probe. Only the driver is linked by rustc.
//! Resolve the production exports in four separate cdylibs at run time.
mod inputs;

use std::{env, ffi::c_void, path::Path, time::Instant};

#[repr(C)]
struct Plane<T> {
    data: *const T,
    len: u64,
    z: u64,
}

type Version = unsafe extern "C" fn() -> u32;
type Count = unsafe extern "C" fn(*const u64, u64, u64, *mut u64) -> i32;
type Dense = unsafe extern "C" fn(u64, u64, u64, *const u16, u64, *mut u16, u64) -> i32;
type Maximum =
    unsafe extern "C" fn(u64, u64, u64, u64, *const Plane<u16>, u64, *mut u16, u64) -> i32;
type Axis = unsafe extern "C" fn(
    u64,
    u64,
    u64,
    u64,
    *const Plane<f32>,
    u64,
    i32,
    *const f32,
    u64,
    *mut f32,
    u64,
) -> i32;

struct Library {
    #[cfg(windows)]
    image_base: usize,
    count: Count,
    dense: Dense,
    maximum: Maximum,
    axis: Axis,
}

#[cfg(unix)]
fn open(path: &Path) -> impl Fn(&std::ffi::CStr) -> *mut c_void {
    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        fn dlopen(name: *const std::ffi::c_char, flags: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
    }
    use std::os::unix::ffi::OsStrExt;
    let name = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: NUL-terminated absolute paths. Keep each library loaded until exit.
    let handle = unsafe { dlopen(name.as_ptr(), 2) }; // RTLD_NOW
    assert!(!handle.is_null(), "cannot load {}", path.display());
    move |symbol| unsafe { dlsym(handle, symbol.as_ptr()) }
}

#[cfg(windows)]
fn open(path: &Path) -> (usize, impl Fn(&std::ffi::CStr) -> *mut c_void) {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const std::ffi::c_char) -> *mut c_void;
    }
    let name: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: UTF-16 terminated path and distinct DLL names. Handles live until exit.
    let handle = unsafe { LoadLibraryW(name.as_ptr()) };
    assert!(
        !handle.is_null(),
        "cannot load {}: {}",
        path.display(),
        std::io::Error::last_os_error()
    );
    (handle as usize, move |symbol| unsafe {
        GetProcAddress(handle, symbol.as_ptr())
    })
}

fn load(path: &Path) -> Library {
    assert!(path.is_absolute());
    #[cfg(windows)]
    let (image_base, lookup) = open(path);
    #[cfg(unix)]
    let lookup = open(path);
    macro_rules! export {
        ($name:expr, $ty:ty) => {{
            let p = lookup($name);
            assert!(!p.is_null(), "missing {:?}", $name);
            // SAFETY: types above match the private ABI in chunkprocessing-ffi.
            unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
        }};
    }
    let abi = export!(c"cp_v1_abi", Version);
    let revision = export!(c"cp_v1_api_revision", Version);
    // SAFETY: the two version exports take no arguments.
    unsafe {
        assert_eq!(abi(), 3);
        assert_eq!(revision(), 5);
    }
    Library {
        #[cfg(windows)]
        image_base,
        count: export!(c"cp_v1_packed_count", Count),
        dense: export!(c"cp_v1_maximum_volume_u16", Dense),
        maximum: export!(c"cp_v1_maximum_u16", Maximum),
        axis: export!(c"cp_v1_convolve_axis_f32", Axis),
    }
}

struct Run {
    libs: [Library; 4],
    launch: usize,
    samples: usize,
}

fn address<T>(v: &[T]) -> usize {
    v.as_ptr() as usize % 4096
}

impl Run {
    fn measure<T: Copy + Eq + std::fmt::Debug + Into<u64>>(
        &self,
        case: &str,
        [h, w, offset]: [usize; 3],
        inputs: String,
        expected: &[T],
        poison: T,
        call: impl Fn(&Library, *mut T) -> i32,
    ) {
        let start = 16 + offset;
        let mut storage = vec![poison; start + expected.len() + 1];
        let mut calls = 1;
        for visit in 0..self.samples + 2 {
            let phase = ["first", "warmup", "sample"][visit.min(2)];
            let mut longest = 0;
            for (position, step) in [0, 1, 3, 2].into_iter().enumerate() {
                let profile = (self.launch - 1 + visit + step) % 4;
                let lib = &self.libs[profile];
                storage.fill(poison);
                let dst = &mut storage[start..start + expected.len()];
                let timer = Instant::now();
                for _ in 0..calls {
                    assert_eq!(call(lib, dst.as_mut_ptr()), 0, "{case} profile {profile}");
                }
                let elapsed = timer.elapsed().as_nanos().max(1);
                longest = longest.max(elapsed);
                if let Some(i) = dst.iter().zip(expected).position(|(a, b)| a != b) {
                    panic!(
                        "{case} profile {profile} index {i}: {:?} expected {:?}",
                        dst[i], expected[i]
                    );
                }
                let hash = dst
                    .iter()
                    .fold(0u64, |v, &x| v.rotate_left(9).wrapping_add(x.into()));
                let output = address(dst);
                assert!(storage[..start].iter().all(|&x| x == poison));
                assert_eq!(storage.last(), Some(&poison));
                println!("{case},{h},{w},{offset},{profile},{visit},{position},{phase},{elapsed},{calls},{hash:016x},{inputs}:{output}");
            }
            if visit == 1 {
                calls = (2_000_000 / longest).clamp(1, 100_000);
            }
        }
    }

    fn masks(&self, h: usize, w: usize) {
        let pixels = inputs::data(h * w);
        let expected = pixels.iter().filter(|&&v| v >= 32768).count() as u64;
        for offset in 0..2 {
            let mut words = vec![u64::MAX; offset];
            for row in pixels.chunks_exact(w) {
                words.extend(row.chunks(64).map(|p| {
                    p.iter()
                        .enumerate()
                        .fold(0u64, |a, (i, &v)| a | (u64::from(v >= 32768) << i))
                }));
            }
            let src = &words[offset..];
            self.measure(
                "packed_count",
                [h, w, offset],
                address(src).to_string(),
                &[expected],
                u64::MAX,
                // SAFETY: exact valid packed rows, one exclusive result word.
                |lib, dst| unsafe { (lib.count)(src.as_ptr(), src.len() as u64, w as u64, dst) },
            );
        }
    }

    fn spatial(&self, h: usize, w: usize, axis_only: bool) {
        let area = h * w;
        let input = inputs::data(5 * area);
        let center = 2 * area..3 * area;
        let floats: Vec<_> = input[center.clone()]
            .iter()
            .map(|&x| f32::from(x) / 71. - 300.)
            .collect();
        if axis_only {
            for offset in 0..2 {
                self.axis([h, w, offset], &floats);
            }
            return;
        }
        let maxima: Vec<_> = (0..input.len())
            .map(|i| {
                let (z, y, x) = (i / area, i / w % h, i % w);
                let mut value = 0;
                for k in z.saturating_sub(1)..=(z + 1).min(4) {
                    for j in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                        let row = k * area + j * w;
                        for l in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                            value = value.max(input[row + l]);
                        }
                    }
                }
                value
            })
            .collect();
        let (height, width, n) = (h as u64, w as u64, area as u64);
        for offset in 0..2 {
            let dims = [h, w, offset];
            let mut dense = vec![0; offset];
            dense.extend_from_slice(&input);
            let src = &dense[offset..];
            self.measure(
                "maximum_dense",
                dims,
                address(src).to_string(),
                &maxima,
                0,
                // SAFETY: disjoint dense source and destination of 5*n samples.
                |lib, dst| unsafe {
                    (lib.dense)(5, height, width, src.as_ptr(), 5 * n, dst, 5 * n)
                },
            );
            let owners: Vec<_> = input[area..4 * area]
                .chunks_exact(area)
                .map(|p| {
                    let mut v = vec![0; offset];
                    v.extend_from_slice(p);
                    v
                })
                .collect();
            let planes: Vec<_> = owners
                .iter()
                .enumerate()
                .map(|(i, p)| Plane {
                    data: p[offset..].as_ptr(),
                    len: n,
                    z: 1 + i as u64,
                })
                .collect();
            let addresses = owners
                .iter()
                .map(|p| address(&p[offset..]).to_string())
                .collect::<Vec<_>>()
                .join(":");
            self.measure(
                "maximum_plane",
                dims,
                addresses,
                &maxima[center.clone()],
                0,
                // SAFETY: owners keep each independent plane alive through the call.
                |lib, dst| unsafe {
                    (lib.maximum)(5, height, width, 2, planes.as_ptr(), 3, dst, n)
                },
            );
            self.axis(dims, &floats);
        }
    }

    fn axis(&self, dims: [usize; 3], floats: &[f32]) {
        let [h, w, offset] = dims;
        let area = h * w;
        let (height, width, n) = (h as u64, w as u64, area as u64);
        let mut a = vec![0.; offset];
        a.extend_from_slice(floats);
        let plane = Plane {
            data: a[offset..].as_ptr(),
            len: n,
            z: 2,
        };
        let taps = [0.1f32, -0.23, 0.07, 0.31, 0.43];
        for (case, taps) in [("axis3_fma_f32", &taps[1..4]), ("axis_fma_f32", &taps[..])] {
            let radius = taps.len() / 2;
            let bits: Vec<u32> = (0..area)
                .map(|i| {
                    let mut sum = 0f32;
                    for (j, &k) in taps.iter().rev().enumerate() {
                        if (radius..w + radius).contains(&(i % w + j)) {
                            sum = floats[i + j - radius].mul_add(k, sum);
                        }
                    }
                    sum.to_bits()
                })
                .collect();
            self.measure(
                case,
                dims,
                address(&a[offset..]).to_string(),
                &bits,
                u32::MAX,
                // SAFETY: live input and taps. The exclusive n-word output has
                // Float32 alignment and every Float32 bit pattern is a valid u32.
                |lib, dst| unsafe {
                    (lib.axis)(
                        5,
                        height,
                        width,
                        2,
                        &plane,
                        1,
                        0,
                        taps.as_ptr(),
                        taps.len() as u64,
                        dst.cast(),
                        n,
                    )
                },
            );
        }
    }
}

fn main() {
    let mut args = env::args_os().skip(1);
    let first = args.next().unwrap();
    if first == "--features" {
        #[cfg(target_arch = "x86_64")]
        println!(
            "{} {} {} {}",
            is_x86_feature_detected!("avx"),
            is_x86_feature_detected!("avx2"),
            is_x86_feature_detected!("fma"),
            is_x86_feature_detected!("popcnt")
        );
        #[cfg(not(target_arch = "x86_64"))]
        println!("false false false false");
        return;
    }
    let launch = first.to_str().unwrap().parse().unwrap();
    let samples = args.next().unwrap().to_str().unwrap().parse().unwrap();
    let paths: [_; 4] = std::array::from_fn(|_| args.next().unwrap());
    let mut args = args.peekable();
    let placement = args.next_if(|a| a.to_str().unwrap().starts_with("--load="));
    let order = placement
        .as_ref()
        .map_or("0123", |arg| &arg.to_str().unwrap()[7..]);
    let mut slots: [Option<Library>; 4] = std::array::from_fn(|_| None);
    for digit in order.bytes() {
        let index = usize::from(digit - b'0');
        assert!(slots[index].is_none());
        let lib = load(Path::new(&paths[index]));
        if placement.is_some() {
            // Record placement without publishing process virtual addresses.
            #[cfg(windows)]
            let anchor = lib.image_base;
            #[cfg(unix)]
            let anchor = lib.axis as usize;
            println!("loaded,{index},{}", anchor % (1 << 21));
        }
        slots[index] = Some(lib);
    }
    let libs = slots.map(Option::unwrap);
    for (i, lib) in libs.iter().enumerate() {
        assert!(
            libs[..i]
                .iter()
                .all(|p| !std::ptr::fn_addr_eq(p.count, lib.count)),
            "duplicate library handle"
        );
    }
    let run = Run {
        libs,
        launch,
        samples,
    };
    println!("case,height,width,offset,profile,visit,position,phase,elapsed_ns,calls,fingerprint,addresses");
    for shape in args {
        let spec = shape.to_str().unwrap();
        let parts: Vec<_> = spec.split('x').collect();
        let (h, w) = (parts[1].parse().unwrap(), parts[2].parse().unwrap());
        match parts[0] {
            "mask" => run.masks(h, w),
            "image" => run.spatial(h, w, placement.is_some()),
            _ => panic!("invalid shape {spec}"),
        }
    }
}
