//! Intra sample prediction (H.265 8.4.4.2).

use std::ops::{Add, Mul, Shr};

pub(crate) const PLANAR: u8 = 0;
pub(crate) const DC: u8 = 1;
pub(crate) const HORIZONTAL: u8 = 10;
pub(crate) const VERTICAL: u8 = 26;

/// Largest number of neighbouring samples: 2 * 32 left, 2 * 32 above, corner.
pub(crate) const MAX_NEIGHBOURS: usize = 129;

#[rustfmt::skip]
const ANGLES: [i32; 33] = [
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26,
    -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// For modes 11 to 25.
#[rustfmt::skip]
const INVERSE_ANGLES: [i32; 15] = [
    -4096, -1638, -910, -630, -482, -390, -315, -256,
    -315, -390, -482, -630, -910, -1638, -4096,
];

/// Up to this bit depth sums of products fit into 16 bits, so twice as many
/// are calculated at once.
const NARROW_DEPTH: u32 = 10;

/// Number type for sums of products.
trait Sum:
    Copy + From<u16> + Add<Output = Self> + Mul<Output = Self> + Shr<u32, Output = Self>
{
    fn sample(self) -> u16;
}

impl Sum for u16 {
    #[inline(always)]
    fn sample(self) -> u16 {
        self
    }
}

impl Sum for u32 {
    #[inline(always)]
    fn sample(self) -> u16 {
        self as u16
    }
}

fn planar<S: Sum>(size: usize, n: &[u16], dst: &mut [u16], stride: usize) {
    let corner = 2 * size;
    let shift = size.trailing_zeros() + 1;
    let number = |v: usize| S::from(v as u16);
    let below = S::from(n[corner - size - 1]);
    let right = S::from(n[corner + size + 1]);
    let above = &n[corner + 1..][..size];
    for y in 0..size {
        let left = S::from(n[corner - 1 - y]);
        let row = &mut dst[y * stride..][..size];
        // What does not depend on x.
        let base = below * number(y + 1) + number(size);
        for (x, (d, &above)) in row.iter_mut().zip(above).enumerate() {
            let sum = left * number(size - 1 - x)
                + right * number(x + 1)
                + S::from(above) * number(size - 1 - y)
                + base;
            *d = (sum >> shift).sample();
        }
    }
}

/// Mixes neighbouring samples of `src`; `fraction` is the weight of the
/// second one in 32ths.
fn interpolate<S: Sum>(out: &mut [u16], src: &[u16], fraction: u16) {
    let (first, second, half) = (S::from(32 - fraction), S::from(fraction), S::from(16));
    for ((d, &a), &b) in out.iter_mut().zip(src).zip(&src[1..]) {
        *d = ((S::from(a) * first + S::from(b) * second + half) >> 5).sample();
    }
}

/// What prediction needs to know about a block besides its neighbours.
pub(crate) struct BlockInfo {
    pub log2_size: u32,
    pub mode: u8,
    pub bit_depth: u32,
    pub is_luma: bool,
    /// Whether neighbours may be smoothed: luma, or any component in 4:4:4.
    pub smoothing: bool,
    pub strong_smoothing: bool,
}

/// Predicts one block into `dst`.
///
/// `n` holds the neighbouring samples in one line, from the bottom left
/// (index 0) up to the corner (index 2 * size) and on to the top right
/// (index 4 * size), all of them already substituted if unavailable.
pub(crate) fn predict(info: &BlockInfo, n: &mut [u16], dst: &mut [u16], stride: usize) {
    let size = 1usize << info.log2_size;
    let corner = 2 * size;
    if info.smoothing && info.mode != DC && size > 4 {
        let distance = info.mode.abs_diff(VERTICAL).min(info.mode.abs_diff(HORIZONTAL));
        let threshold = match size {
            8 => 7,
            16 => 1,
            _ => 0,
        };
        if distance > threshold {
            smooth(info, n);
        }
    }
    let edge_filter = info.is_luma && size < 32;
    match info.mode {
        PLANAR => {
            if info.bit_depth <= NARROW_DEPTH {
                planar::<u16>(size, n, dst, stride);
            } else {
                planar::<u32>(size, n, dst, stride);
            }
        }
        DC => {
            let sum: u32 = n[corner - size..corner].iter().map(|&v| v as u32).sum::<u32>()
                + n[corner + 1..=corner + size].iter().map(|&v| v as u32).sum::<u32>();
            let dc = (sum + size as u32) >> (info.log2_size + 1);
            for y in 0..size {
                dst[y * stride..][..size].fill(dc as u16);
            }
            if edge_filter {
                let (left, above) = (n[corner - 1] as u32, n[corner + 1] as u32);
                dst[0] = ((left + 2 * dc + above + 2) >> 2) as u16;
                for i in 1..size {
                    dst[i] = ((n[corner + 1 + i] as u32 + 3 * dc + 2) >> 2) as u16;
                    dst[i * stride] = ((n[corner - 1 - i] as u32 + 3 * dc + 2) >> 2) as u16;
                }
            }
        }
        mode => angular(info, mode, n, dst, stride, edge_filter),
    }
}

fn smooth(info: &BlockInfo, n: &mut [u16]) {
    let size = 1usize << info.log2_size;
    let last = 4 * size;
    let (bottom, corner, right) = (n[0] as i32, n[2 * size] as i32, n[last] as i32);
    if info.strong_smoothing && info.is_luma && size == 32 {
        let limit = 1 << (info.bit_depth - 5);
        let flat = |end: i32, middle: u16| (corner + end - 2 * middle as i32).abs() < limit;
        if flat(right, n[3 * size]) && flat(bottom, n[size]) {
            for i in 1..64 {
                let w = i as i32;
                n[i] = (((64 - w) * bottom + w * corner + 32) >> 6) as u16;
                n[64 + i] = (((64 - w) * corner + w * right + 32) >> 6) as u16;
            }
            return;
        }
    }
    let mut previous = n[0] as u32;
    for i in 1..last {
        let current = n[i] as u32;
        n[i] = ((previous + 2 * current + n[i + 1] as u32 + 2) >> 2) as u16;
        previous = current;
    }
}

fn angular(
    info: &BlockInfo,
    mode: u8,
    n: &[u16],
    dst: &mut [u16],
    stride: usize,
    edge_filter: bool,
) {
    let size = 1usize << info.log2_size;
    let corner = 2 * size;
    let vertical = mode >= 18;
    let angle = ANGLES[mode as usize - 2];
    // Samples along the main direction and along the other one, by distance
    // from the corner.
    let main = |i: usize| if vertical { n[corner + i] } else { n[corner - i] };
    let side = |i: usize| if vertical { n[corner - i] } else { n[corner + i] };

    // Reference line; index 32 is the corner.
    const ORIGIN: usize = 32;
    let mut reference = [0u16; ORIGIN + 65];
    let count = if angle < 0 { size } else { 2 * size };
    for i in 0..=count {
        reference[ORIGIN + i] = main(i);
    }
    if angle < 0 {
        let extent = (-((size as i32 * angle) >> 5)) as usize;
        let inverse = INVERSE_ANGLES[mode as usize - 11];
        // An extent of 1 reaches no further than the corner itself.
        for i in 1..=if extent > 1 { extent } else { 0 } {
            reference[ORIGIN - i] = side(((-(i as i32) * inverse + 128) >> 8) as usize);
        }
    }

    let mut line = [0u16; 32];
    for j in 0..size {
        let position = (j as i32 + 1) * angle;
        let start = (ORIGIN as i32 + (position >> 5) + 1) as usize;
        let fraction = (position & 31) as u16;
        let src = &reference[start..];
        let out: &mut [u16] =
            if vertical { &mut dst[j * stride..][..size] } else { &mut line[..size] };
        if fraction == 0 {
            out.copy_from_slice(&src[..size]);
        } else {
            if info.bit_depth <= NARROW_DEPTH {
                interpolate::<u16>(out, src, fraction);
            } else {
                interpolate::<u32>(out, src, fraction);
            }
        }
        if !vertical {
            for (i, &v) in line[..size].iter().enumerate() {
                dst[i * stride + j] = v;
            }
        }
    }

    if angle == 0 && edge_filter {
        let max = (1 << info.bit_depth) - 1;
        let base = main(1) as i32;
        let origin = n[corner] as i32;
        for i in 0..size {
            let v = (base + ((side(i + 1) as i32 - origin) >> 1)).clamp(0, max) as u16;
            dst[if vertical { i * stride } else { i }] = v;
        }
    }
}
