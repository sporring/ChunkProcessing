//! Single-worker pull driver. Each stage owns only its input window.
use crate::bits;
use chunkprocessing::{
    Ball, BallPass, BinaryFilter, BinaryOp, BinaryPlaneWindow, BinaryViewMut, Shape,
};

pub trait Storage: Copy + Default {
    fn area(h: usize, w: usize) -> usize;
    fn apply(stage: &Stage<Self>, src: &[&[Self]], z: usize, start: usize, dst: &mut [Self]);
}
impl Storage for u8 {
    fn area(h: usize, w: usize) -> usize {
        h * w
    }
    fn apply(stage: &Stage<Self>, src: &[&[Self]], z: usize, start: usize, dst: &mut [Self]) {
        let win = BinaryPlaneWindow::bytes(
            Shape::new(stage.shape.map(|n| n as u64)).unwrap(),
            start,
            src,
        )
        .unwrap();
        let [_, h, w] = win.shape().extents();
        let dst = BinaryViewMut::bytes(dst, Shape::new([h, w]).unwrap()).unwrap();
        stage.byte.apply(win, stage.op, z, dst).unwrap();
    }
}
impl Storage for u64 {
    fn area(h: usize, w: usize) -> usize {
        h * w.div_ceil(64)
    }
    fn apply(stage: &Stage<Self>, src: &[&[Self]], z: usize, start: usize, dst: &mut [Self]) {
        if let Some(line) = stage.line {
            line.apply(stage.op, stage.shape, z, start, src, dst);
        } else {
            let dims = stage.shape.map(|n| n as u64);
            let win = BinaryPlaneWindow::packed(Shape::new(dims).unwrap(), start, src).unwrap();
            let plane = Shape::new([dims[1], dims[2]]).unwrap();
            stage
                .byte
                .apply(win, stage.op, z, BinaryViewMut::packed(dst, plane).unwrap())
                .unwrap();
        }
    }
}

pub struct Stage<T> {
    shape: [usize; 3],
    byte: BallPass,
    line: Option<bits::Line>,
    op: BinaryOp,
    ring: Vec<Vec<T>>,
    next: usize,
}

pub struct Stream<T> {
    stages: Vec<Stage<T>>,
}

impl<T: Storage> Stream<T> {
    pub fn new(shape: [usize; 3], filter: BinaryFilter, r: u32, borrow_input: bool) -> Self {
        let [depth, h, w] = shape;
        let lines = bits::lines(r);
        let stages = Ball::new(r)
            .unwrap()
            .approximate()
            .passes(filter)
            .enumerate()
            .map(|(i, (op, byte))| {
                let slots = if i == 0 && borrow_input {
                    0
                } else {
                    (0..depth)
                        .map(|z| byte.input_range(op, depth, z).unwrap().len())
                        .max()
                        .unwrap()
                };
                assert!(slots <= 4);
                Stage {
                    shape,
                    byte,
                    line: Some(
                        lines[if op == BinaryOp::Erode {
                            lines.len() - 1 - i % lines.len()
                        } else {
                            i % lines.len()
                        }],
                    ),
                    op,
                    ring: vec![vec![T::default(); T::area(h, w)]; slots],
                    next: 0,
                }
            })
            .collect();
        Self { stages }
    }
    pub fn scratch(&self) -> usize {
        self.stages
            .iter()
            .flat_map(|s| &s.ring)
            .map(|v| v.capacity() * size_of::<T>())
            .sum()
    }
    pub fn passes(&self) -> usize {
        self.stages.len()
    }

    pub fn rewind(&mut self) {
        for s in &mut self.stages {
            s.next = 0;
        }
    }

    // Only for stages with a fill callback and ascending, consecutive requests.
    pub fn pull(&mut self, z: usize, dst: &mut [T], mut fill: impl FnMut(usize, &mut [T])) {
        emit(&mut self.stages, z, dst, &[], &mut fill);
    }

    // Pull every source plane once. Wrapped rings are borrowed in global
    // order using a fixed descriptor table. No copies to stitch Z halos.
    pub fn run(
        &mut self,
        source: &[Vec<T>],
        mut fill: impl FnMut(usize, &mut [T]),
        output: &mut [Vec<T>],
        mut consume: impl FnMut(usize, &[T]),
    ) {
        self.rewind();
        let depth = self.stages[0].shape[0];
        for z in 0..depth {
            let dst = &mut output[z % output.len()];
            emit(&mut self.stages, z, dst, source, &mut fill);
            consume(z, dst);
        }
    }
}

fn emit<T: Storage>(
    stages: &mut [Stage<T>],
    z: usize,
    dst: &mut [T],
    source: &[Vec<T>],
    fill: &mut impl FnMut(usize, &mut [T]),
) {
    let Some((stage, prev)) = stages.split_last_mut() else {
        return fill(z, dst);
    };
    let range = stage.byte.input_range(stage.op, stage.shape[0], z).unwrap();
    let mut table: [&[T]; 4] = [&[]; 4];
    let refs = &mut table[..range.len()];
    let slots = stage.ring.len();
    if slots == 0 {
        for (r, plane) in refs.iter_mut().zip(&source[range.clone()]) {
            *r = plane;
        }
    } else {
        while stage.next < range.end {
            emit(
                prev,
                stage.next,
                &mut stage.ring[stage.next % slots],
                source,
                fill,
            );
            stage.next += 1;
        }
        for (r, i) in refs.iter_mut().zip(range.clone()) {
            *r = &stage.ring[i % slots];
        }
    }
    T::apply(stage, refs, z, range.start, dst);
}

impl Stream<u64> {
    pub fn use_library(&mut self) {
        for stage in &mut self.stages {
            stage.line = None;
        }
    }
}
