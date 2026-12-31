// Four simultaneous complex signals per butterfly. Only the standalone
// diagnostic builds the scalar butterfly. Production fallback uses RustFFT.
use super::C;
#[repr(C)]
#[derive(Copy, Clone, Default)]
pub(super) struct Four {
    pub(super) re: [f32; 4],
    pub(super) im: [f32; 4],
}

#[cfg(not(all(
    target_arch = "aarch64",
    target_feature = "neon",
    feature = "apple-neon"
)))]
impl Four {
    #[inline(always)]
    fn rotate(self, w: C) -> Self {
        Self {
            re: std::array::from_fn(|i| self.re[i] * w.re - self.im[i] * w.im),
            im: std::array::from_fn(|i| self.im[i] * w.re + self.re[i] * w.im),
        }
    }
}

impl std::ops::Add for Four {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: std::array::from_fn(|i| self.re[i] + rhs.re[i]),
            im: std::array::from_fn(|i| self.im[i] + rhs.im[i]),
        }
    }
}
impl std::ops::Sub for Four {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: std::array::from_fn(|i| self.re[i] - rhs.re[i]),
            im: std::array::from_fn(|i| self.im[i] - rhs.im[i]),
        }
    }
}

pub struct Lanes {
    // Each stage holds W^j, W^(2j), W^(3j), in forward sign convention.
    roots: Vec<[C; 3]>,
    pub(super) n: usize,
}

impl Lanes {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 4);
        let mut roots = Vec::with_capacity(n / 3);
        let mut m = if n.trailing_zeros().is_multiple_of(2) {
            1
        } else {
            2
        };
        while m < n {
            for j in 0..m {
                roots.push(std::array::from_fn(|p| {
                    let phase = -std::f64::consts::TAU * ((p + 1) * j) as f64 / (4 * m) as f64;
                    C::new(phase.cos() as f32, phase.sin() as f32)
                }));
            }
            m *= 4;
        }
        Self { roots, n }
    }

    #[inline(never)]
    pub(super) fn execute<const INVERSE: bool>(&self, values: &mut [Four]) {
        let n = self.n;
        let mut m = n / 4;
        let mut roots = &self.roots[..];
        while m > 0 {
            let (rest, stage) = roots.split_at(roots.len() - m);
            for block in values.chunks_exact_mut(m * 4) {
                let (a, t) = block.split_at_mut(m);
                let (b, t) = t.split_at_mut(m);
                let (c, d) = t.split_at_mut(m);
                for i in 0..m {
                    butterfly::<INVERSE>(&mut a[i], &mut b[i], &mut c[i], &mut d[i], stage[i]);
                }
            }
            roots = rest;
            m /= 4;
        }
        if !n.trailing_zeros().is_multiple_of(2) {
            for [a, b] in values.as_chunks_mut::<2>().0 {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
    }
}

// CPU numerics: binary bit reversal needs quarter blocks in A,C,B,D
// order. Conjugate the three rotations and change the sign of i on inverse.
#[inline(always)]
fn butterfly<const INVERSE: bool>(
    a: &mut Four,
    b: &mut Four,
    c: &mut Four,
    d: &mut Four,
    mut w: [C; 3],
) {
    if INVERSE {
        for root in &mut w {
            root.im = -root.im;
        }
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        feature = "apple-neon"
    ))]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is enabled at compile time. Each member is exactly
        // four contiguous f32s, with exclusive access through its own borrow.
        unsafe {
            let ar = vld1q_f32(a.re.as_ptr());
            let ai = vld1q_f32(a.im.as_ptr());
            let br = vld1q_f32(b.re.as_ptr());
            let bi = vld1q_f32(b.im.as_ptr());
            let cr = vld1q_f32(c.re.as_ptr());
            let ci = vld1q_f32(c.im.as_ptr());
            let dr = vld1q_f32(d.re.as_ptr());
            let di = vld1q_f32(d.im.as_ptr());
            let er = vaddq_f32(ar, cr);
            let ei = vaddq_f32(ai, ci);
            let or = vaddq_f32(br, dr);
            let oi = vaddq_f32(bi, di);
            let ur = vsubq_f32(ar, cr);
            let ui = vsubq_f32(ai, ci);
            let vr = if INVERSE {
                vsubq_f32(di, bi)
            } else {
                vsubq_f32(bi, di)
            };
            let vi = if INVERSE {
                vsubq_f32(br, dr)
            } else {
                vsubq_f32(dr, br)
            };
            vst1q_f32(a.re.as_mut_ptr(), vaddq_f32(er, or));
            vst1q_f32(a.im.as_mut_ptr(), vaddq_f32(ei, oi));
            let rotate = |out: &mut Four, r, i, t: C| {
                vst1q_f32(
                    out.re.as_mut_ptr(),
                    vsubq_f32(vmulq_n_f32(r, t.re), vmulq_n_f32(i, t.im)),
                );
                vst1q_f32(
                    out.im.as_mut_ptr(),
                    vaddq_f32(vmulq_n_f32(i, t.re), vmulq_n_f32(r, t.im)),
                );
            };
            rotate(c, vaddq_f32(ur, vr), vaddq_f32(ui, vi), w[0]);
            rotate(b, vsubq_f32(er, or), vsubq_f32(ei, oi), w[1]);
            rotate(d, vsubq_f32(ur, vr), vsubq_f32(ui, vi), w[2]);
        }
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        feature = "apple-neon"
    )))]
    {
        let even_sum = *a + *c;
        let even_diff = *a - *c;
        let odd_sum = *b + *d;
        let diff = *b - *d;
        let odd = if INVERSE {
            Four {
                re: diff.im.map(|v| -v),
                im: diff.re,
            }
        } else {
            Four {
                re: diff.im,
                im: diff.re.map(|v| -v),
            }
        };
        *a = even_sum + odd_sum;
        *c = (even_diff + odd).rotate(w[0]);
        *b = (even_sum - odd_sum).rotate(w[1]);
        *d = (even_diff - odd).rotate(w[2]);
    }
}
