use super::*;

// Only the benchmark driver constructs these descriptors. Z coverage matches
// median_plane_into. The only arrays lent to a trial are the clipped owners.
#[derive(Clone, Copy)]
pub struct Plane<'a, T> {
    src: &'a [Vec<T>],
    z: usize,
    d: usize,
    h: usize,
    w: usize,
    r: usize,
    b: Boundary,
}

impl<'a, T: Trial> Plane<'a, T> {
    pub fn new(input: &'a [Vec<T>], z: usize, h: usize, w: usize, r: usize, b: Boundary) -> Self {
        let d = input.len();
        assert!(d > 1 && h > 1 && w > 1 && z < d && (1..=3).contains(&r));
        let src = &input[z.saturating_sub(r)..=(z + r).min(d - 1)];
        assert!(src.iter().all(|v| v.len() == h * w));
        Self {
            src,
            z,
            d,
            h,
            w,
            r,
            b,
        }
    }

    fn coord(&self, i: isize, n: usize) -> Option<usize> {
        if (i as usize) < n {
            Some(i as usize)
        } else {
            self.b.map(i as i128, n as u64).map(|p| p as usize)
        }
    }

    fn row(&self, k: usize, y: isize) -> &'a [T] {
        let z = self.coord((self.z + k) as isize - self.r as isize, self.d);
        match (z, self.coord(y, self.h)) {
            (Some(z), Some(y)) => {
                &self.src[z - self.z.saturating_sub(self.r)][y * self.w..(y + 1) * self.w]
            }
            _ => &[],
        }
    }

    fn sample(&self, row: &[T], x: isize) -> T {
        if row.is_empty() {
            return T::default();
        }
        self.coord(x, self.w).map_or_else(T::default, |i| row[i])
    }

    fn selection(self, dst: &mut [T], scratch: &mut [T]) {
        let dims = [self.d as u64, self.h as u64, self.w as u64];
        let shape = Shape::new(dims).unwrap();
        let z = self.z as u64;
        if self.b == Boundary::default() {
            let src = chunkprocessing::PlaneWindow::from_owners(
                chunkprocessing::Shape::new([self.d, self.h, self.w].map(|n| n as u64)).unwrap(),
                self.z.saturating_sub(self.r),
                self.src,
            )
            .unwrap();
            median_plane_into(
                src,
                self.z,
                self.r,
                scratch,
                ViewMut::new(dst, Shape::new([dims[1], dims[2]]).unwrap()).unwrap(),
            )
            .unwrap();
        } else {
            let plane = [1, dims[1], dims[2]];
            let first = self.z.saturating_sub(self.r);
            let views: [_; 7] = std::array::from_fn(|i| {
                let j = i.min(self.src.len() - 1);
                View::new(&self.src[j], Shape::new(plane).unwrap())
                    .unwrap()
                    .at([(first + j) as u64, 0, 0])
                    .unwrap()
            });
            let window = Window::slabs(shape, 0, &views[..self.src.len()]).unwrap();
            let out = ViewMut::new(dst, Shape::new(plane).unwrap())
                .unwrap()
                .at([z, 0, 0])
                .unwrap();
            median_with_boundary_windowed_into(window, self.r, self.b.map_constant(|_| T::default()), scratch, out).unwrap();
        }
    }
}

pub struct Work<T> {
    cube: Vec<T>,
    bins: Vec<u16>,
    compact: Vec<u8>,
    columns: Vec<[u8; 256]>,
}
impl<T: Trial> Work<T> {
    pub fn new(method: &str, r: usize) -> Self {
        let mut work = Self {
            cube: vec![],
            bins: vec![],
            compact: vec![],
            columns: vec![],
        };
        match method {
            "network" => assert_eq!(r, 1),
            "select" => work.cube.resize((2 * r + 1).pow(3), T::default()),
            "faces" => work.bins.resize(T::BINS + T::GROUP, 0),
            "compact" => {
                assert_eq!(r, 2);
                work.compact.resize(T::BINS + T::GROUP, 0)
            }
            _ => {
                let block: usize = method.strip_prefix("col").unwrap().parse().unwrap();
                work.columns.resize(block + 2 * r, [0; 256])
            }
        }
        work
    }
    pub fn bytes(&self) -> usize {
        self.cube.capacity() * size_of::<T>()
            + self.bins.capacity() * 2
            + self.compact.capacity()
            + self.columns.capacity() * 256
    }
}
pub trait Trial: MedianSample + Ord + Into<usize> {
    const MAX: Self;
    const BINS: usize;
    const GROUP: usize;
    fn from_bin(v: usize) -> Self;
    fn methods(r: usize) -> &'static [&'static str];
    fn apply(method: &str, p: Plane<Self>, out: &mut [Self], work: &mut Work<Self>);
}
impl Trial for u8 {
    const MAX: u8 = u8::MAX;
    const BINS: usize = 256;
    const GROUP: usize = 16;
    fn from_bin(v: usize) -> Self {
        v as u8
    }
    fn methods(r: usize) -> &'static [&'static str] {
        if r == 1 {
            &["select", "network", "faces", "col16", "col64", "col128"]
        } else {
            &["select", "faces", "col16", "col64", "col128"]
        }
    }
    fn apply(method: &str, p: Plane<Self>, out: &mut [Self], work: &mut Work<Self>) {
        match method {
            "select" => p.selection(out, &mut work.cube),
            "network" => network::<_, 16>(p, out),
            "faces" => faces(p, out, &mut work.bins),
            "col16" | "col64" | "col128" => columns(p, out, &mut work.columns),
            _ => unreachable!(),
        }
    }
}
impl Trial for u16 {
    const MAX: u16 = u16::MAX;
    const BINS: usize = 65536;
    const GROUP: usize = 256;
    fn from_bin(v: usize) -> Self {
        v as u16
    }
    fn methods(r: usize) -> &'static [&'static str] {
        if r == 1 {
            &["select", "network", "faces"]
        } else if r == 2 {
            &["select", "faces", "compact"]
        } else {
            &["select", "faces"]
        }
    }
    fn apply(method: &str, p: Plane<Self>, out: &mut [Self], work: &mut Work<Self>) {
        match method {
            "select" => p.selection(out, &mut work.cube),
            "network" => network::<_, 8>(p, out),
            "faces" => faces(p, out, &mut work.bins),
            "compact" => {
                assert_eq!(p.r, 2);
                faces(p, out, &mut work.compact)
            }
            _ => unreachable!(),
        }
    }
}

trait Count:
    Copy + From<u8> + Into<u16> + std::iter::Sum + std::ops::AddAssign + std::ops::SubAssign
{
}
impl Count for u8 {}
impl Count for u16 {}

// CPU tuning: a vectorizable reduction over groups of sixteen, then at most
// sixteen scalar comparisons. Share the residual rank between levels.
#[inline(always)]
fn locate<C: Count>(mut bins: &[C], rank: &mut u16) -> usize {
    let mut base = 0;
    while bins.len() > 16 {
        let sum: u16 = bins[..16].iter().copied().sum::<C>().into();
        if sum > *rank {
            break;
        }
        *rank -= sum;
        bins = &bins[16..];
        base += 16;
    }
    for (i, &count) in bins[..16].iter().enumerate() {
        let count: u16 = count.into();
        if *rank < count {
            return base + i;
        }
        *rank -= count;
    }
    unreachable!()
}

// Keep one two-level histogram per worker. Clear the first cube of the
// plane once, then remove the final cube to reset each row without a 128 KiB fill.
fn faces<T: Trial, C: Count>(p: Plane<T>, out: &mut [T], bins: &mut [C]) {
    let k = 2 * p.r + 1;
    let r = p.r as isize;
    bins.fill(C::from(0));
    let (hi, lo) = bins.split_at_mut(T::GROUP);
    for (y, dst) in out.chunks_exact_mut(p.w).enumerate() {
        let mut rows = [&[][..]; 49];
        for (i, row) in rows[..k * k].iter_mut().enumerate() {
            *row = p.row(i / k, y as isize + (i % k) as isize - r)
        }
        let rows = &rows[..k * k];
        for row in rows {
            for x in -r..=r {
                let v = p.sample(row, x).into();
                hi[v / T::GROUP] += C::from(1);
                lo[v] += C::from(1);
            }
        }
        for (x, d) in dst.iter_mut().enumerate() {
            if x > 0 {
                let left = p.coord(x as isize - r - 1, p.w);
                let right = p.coord(x as isize + r, p.w);
                for row in rows {
                    if row.is_empty() {
                        continue;
                    }
                    let a = left.map_or(0, |i| row[i].into());
                    let b = right.map_or(0, |i| row[i].into());
                    lo[a] -= C::from(1);
                    lo[b] += C::from(1);
                    if a / T::GROUP != b / T::GROUP {
                        hi[a / T::GROUP] -= C::from(1);
                        hi[b / T::GROUP] += C::from(1);
                    }
                }
            }
            let mut rank = (k * k * k / 2) as u16;
            let group = locate(hi, &mut rank) * T::GROUP;
            *d = T::from_bin(group + locate(&lo[group..group + T::GROUP], &mut rank));
        }
        let end = p.w as isize - 1;
        for row in rows {
            for x in end - r..=end + r {
                let v = p.sample(row, x).into();
                hi[v / T::GROUP] -= C::from(1);
                lo[v] -= C::from(1);
            }
        }
    }
}

// CPU tuning: each strip holds just BLOCK+2r YZ histograms. Update them
// by two rows of K votes and slide the cube horizontally by two columns.
fn columns(p: Plane<u8>, out: &mut [u8], scratch: &mut [[u8; 256]]) {
    let k = 2 * p.r + 1;
    let r = p.r as isize;
    let block = scratch.len() - 2 * p.r;
    for left in (0..p.w).step_by(block) {
        let len = (p.w - left).min(block);
        let cols = &mut scratch[..len + 2 * p.r];
        cols.fill([0; 256]);
        for y in 0..p.h {
            for z in 0..k {
                let first = if y == 0 { -r } else { y as isize + r };
                for j in first..=y as isize + r {
                    let add = p.row(z, j);
                    let remove = p.row(z, j - k as isize);
                    for (i, c) in cols.iter_mut().enumerate() {
                        let x = (left + i) as isize - r;
                        if y != 0 {
                            c[p.sample(remove, x) as usize] -= 1
                        }
                        c[p.sample(add, x) as usize] += 1;
                    }
                }
            }
            let mut total = [0u16; 256];
            for col in &cols[..k] {
                for i in 0..256 {
                    total[i] += col[i] as u16
                }
            }
            let start = y * p.w + left;
            for x in 0..len {
                if x != 0 {
                    let (a, b) = (&cols[x - 1], &cols[x + k - 1]);
                    for i in 0..256 {
                        total[i] = total[i] - a[i] as u16 + b[i] as u16
                    }
                }
                out[start + x] = locate(&total, &mut ((k * k * k / 2) as u16)) as u8;
            }
        }
    }
}

// CPU tuning: odd-even mergesort on 32 wires, five padded with MAX.
// Each wire represents L independent adjacent output voxels. LLVM can
// discard unused comparisons and lower the lane min/max to packed ops.
#[inline(always)]
fn compare<T: Trial, const L: usize>(v: &mut [[T; L]; 32], a: usize, b: usize) {
    let (x, y) = (v[a], v[b]);
    for i in 0..L {
        v[a][i] = x[i].min(y[i]);
        v[b][i] = x[i].max(y[i]);
    }
}
#[inline(always)]
fn merge2<T: Trial, const L: usize>(v: &mut [[T; L]; 32], i: usize, s: usize) {
    compare(v, i, i + s)
}
#[inline(always)]
fn sort2<T: Trial, const L: usize>(v: &mut [[T; L]; 32], i: usize) {
    compare(v, i, i + 1)
}
macro_rules! stage {
    ($n:literal,$sort:ident,$merge:ident,$half_sort:ident,$half_merge:ident) => {
        #[inline(always)]
        fn $merge<T: Trial, const L: usize>(v: &mut [[T; L]; 32], i: usize, s: usize) {
            $half_merge(v, i, 2 * s);
            $half_merge(v, i + s, 2 * s);
            for j in 0..($n / 2 - 1) {
                compare(v, i + (2 * j + 1) * s, i + (2 * j + 2) * s)
            }
        }
        #[inline(always)]
        fn $sort<T: Trial, const L: usize>(v: &mut [[T; L]; 32], i: usize) {
            $half_sort(v, i);
            $half_sort(v, i + $n / 2);
            $merge(v, i, 1);
        }
    };
}
stage!(4, sort4, merge4, sort2, merge2);
stage!(8, sort8, merge8, sort4, merge4);
stage!(16, sort16, merge16, sort8, merge8);
stage!(32, sort32, merge32, sort16, merge16);

fn network<T: Trial, const L: usize>(p: Plane<T>, out: &mut [T]) {
    assert_eq!(p.r, 1);
    for (y, dst) in out.chunks_exact_mut(p.w).enumerate() {
        let rows: [_; 9] = std::array::from_fn(|i| p.row(i / 3, (y + i % 3) as isize - 1));
        for (x, d) in dst.chunks_mut(L).enumerate() {
            let mut v = [[T::MAX; L]; 32];
            for (row, wires) in rows.iter().zip(v.as_chunks_mut::<3>().0) {
                for (j, wire) in wires.iter_mut().enumerate() {
                    let left = (x * L + j) as isize - 1;
                    if left >= 0 && left as usize + L <= row.len() {
                        wire.copy_from_slice(&row[left as usize..][..L]);
                    } else {
                        *wire = std::array::from_fn(|i| p.sample(row, left + i as isize));
                    }
                }
            }
            sort32(&mut v, 0);
            d.copy_from_slice(&v[13][..d.len()]);
        }
    }
}
