//! Conversion from YCbCr to RGB.

use crate::error::{Error, Result};
use crate::heif::Sample;
use crate::hevc::{ChromaFormat, Frame};
use crate::parallel;

/// Colour description by the code points of ITU-T H.273 (CICP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorInfo {
    /// Colour primaries: 1 is BT.709/sRGB, 9 is BT.2020, 12 is Display P3.
    pub primaries: u16,
    /// Transfer characteristics: 13 is sRGB, 16 is PQ, 18 is HLG.
    pub transfer: u16,
    /// Matrix coefficients: 1 is BT.709, 5 and 6 are BT.601, 9 is BT.2020.
    pub matrix: u16,
    /// Whether samples use the full value range.
    pub full_range: bool,
}

impl ColorInfo {
    pub(crate) const UNSPECIFIED: ColorInfo =
        ColorInfo { primaries: 2, transfer: 2, matrix: 2, full_range: false };

    /// What applies to files that say nothing: HEVC then implies limited
    /// range. The rest is the usual assumption for photos.
    const DEFAULT: ColorInfo =
        ColorInfo { primaries: 1, transfer: 13, matrix: 5, full_range: false };
}

/// How subsampled chroma is brought to full resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Upsampling {
    /// Interpolates between the chroma samples around each pixel.
    #[default]
    Bilinear,
    /// Repeats the chroma samples. Faster, but colour edges look blocky.
    Nearest,
}

/// Picks the colour description: the container wins over the video stream.
pub(crate) fn resolve(container: Option<ColorInfo>, stream: Option<ColorInfo>) -> ColorInfo {
    container.or(stream).unwrap_or(ColorInfo::DEFAULT)
}

/// Weights of red and blue in luma. `None` stands for the identity matrix.
fn luma_weights(color: &ColorInfo) -> Result<Option<(f64, f64)>> {
    Ok(Some(match color.matrix {
        0 => return Ok(None),
        1 => (0.2126, 0.0722),
        // Unspecified: the default matrix applies.
        2 | 5 | 6 => (0.299, 0.114),
        4 => (0.30, 0.11),
        7 => (0.212, 0.087),
        9 => (0.2627, 0.0593),
        12 => match color.primaries {
            1 => (0.2126, 0.0722),
            9 => (0.2627, 0.0593),
            // Luminance of the Display P3 primaries with a D65 white point.
            12 => (0.228975, 0.079287),
            _ => return Err(Error::Unsupported("colour primaries")),
        },
        _ => return Err(Error::Unsupported("matrix coefficients")),
    }))
}

/// Fractional bits of the coefficients in [`Matrix`].
const FRACTION: u32 = 13;
/// Fractional bits of the interpolated chroma samples.
const CHROMA_FRACTION: u32 = 4;
const SHIFT: u32 = FRACTION + CHROMA_FRACTION;

/// Conversion coefficients that also map the input to the output bit depth.
struct Matrix {
    luma: i32,
    luma_offset: i32,
    chroma_offset: i32,
    cr_to_r: i32,
    cb_to_g: i32,
    cr_to_g: i32,
    cb_to_b: i32,
}

impl Matrix {
    fn new((kr, kb): (f64, f64), full_range: bool, input: u32, output: u32) -> Matrix {
        let out_max = ((1u32 << output) - 1) as f64;
        let unit = (1u32 << (input - 8)) as f64;
        let (luma_range, chroma_range, luma_offset) = if full_range {
            let max = ((1u32 << input) - 1) as f64;
            (max, max, 0)
        } else {
            (219.0 * unit, 224.0 * unit, 16 << (input - 8))
        };
        let kg = 1.0 - kr - kb;
        let fixed = |v: f64| (v * (1 << FRACTION) as f64).round() as i32;
        let chroma = |v: f64| fixed(v * out_max / chroma_range);
        Matrix {
            luma: fixed(out_max / luma_range),
            luma_offset,
            chroma_offset: 1 << (input - 1 + CHROMA_FRACTION),
            cr_to_r: chroma(2.0 * (1.0 - kr)),
            cb_to_g: chroma(-2.0 * kb * (1.0 - kb) / kg),
            cr_to_g: chroma(-2.0 * kr * (1.0 - kr) / kg),
            cb_to_b: chroma(2.0 * (1.0 - kb)),
        }
    }
}

/// Where chroma samples lie relative to the luma samples of their pair.
#[derive(Clone, Copy)]
enum Siting {
    First,
    Centre,
    Second,
}

/// The two chroma samples around luma row `i` and the weight of the
/// second one in quarters.
fn neighbours(i: usize, count: usize, siting: Siting, mode: Upsampling) -> (usize, usize, u32) {
    let c = i / 2;
    if mode == Upsampling::Nearest {
        return (c.min(count - 1), c.min(count - 1), 0);
    }
    let odd = i % 2 == 1;
    let (first, weight) = match (siting, odd) {
        (Siting::First, false) => (Some(c), 0),
        (Siting::First, true) => (Some(c), 2),
        (Siting::Centre, false) => (c.checked_sub(1), 3),
        (Siting::Centre, true) => (Some(c), 1),
        (Siting::Second, false) => (c.checked_sub(1), 2),
        (Siting::Second, true) => (Some(c), 0),
    };
    let second = first.map_or(0, |f| f + 1).min(count - 1);
    (first.unwrap_or(0).min(count - 1), second, weight)
}

/// Pixels converted at a time, few enough to keep everything in registers
/// and the first level cache.
const BLOCK: usize = 32;

/// Converts rows to interleaved RGB. Chroma samples are full size and have
/// `CHROMA_FRACTION` fractional bits, with the offset removed.
struct RowConverter<'a> {
    matrix: &'a Matrix,
    /// Luma, Cr to red, Cb to green, Cr to green and Cb to blue, if they and
    /// all samples fit into 16 bits.
    ///
    /// Products of 16-bit numbers are much faster without SSE4.1, which cannot
    /// be taken for granted on x86-64. The compiler only sees that it may use
    /// them if factors come from memory, hence one for each sample.
    narrow: Option<Box<[[i16; BLOCK]; 5]>>,
    /// Largest output value.
    max: i16,
}

impl RowConverter<'_> {
    fn new(matrix: &Matrix, input: u32, output: u32) -> RowConverter<'_> {
        let m = matrix;
        let factors = [m.luma, m.cr_to_r, m.cb_to_g, m.cr_to_g, m.cb_to_b];
        let fits =
            input + CHROMA_FRACTION < 16 && factors.iter().all(|&f| i16::try_from(f).is_ok());
        let narrow = fits.then(|| Box::new(factors.map(|f| [f as i16; BLOCK])));
        RowConverter { matrix, narrow, max: ((1u32 << output) - 1) as i16 }
    }

    fn convert<T: Sample>(&self, luma: &[u16], [cb, cr]: [&[i16]; 2], out: &mut [T]) {
        let blocks = luma.chunks(BLOCK).zip(cb.chunks(BLOCK)).zip(cr.chunks(BLOCK));
        for (((y, cb), cr), out) in blocks.zip(out.chunks_mut(3 * BLOCK)) {
            let (y, cb, cr) = (block(y), block(cb), block(cr));
            let rgb = match &self.narrow {
                Some(factors) => self.narrow_block(factors, &y, &cb, &cr),
                None => self.wide_block(&y, &cb, &cr),
            };
            for (i, d) in out.chunks_exact_mut(3).enumerate().take(BLOCK) {
                d.copy_from_slice(&[rgb[0][i], rgb[1][i], rgb[2][i]]);
            }
        }
    }

    #[inline(always)]
    fn finish<T: Sample>(&self, v: i32) -> T {
        let v = (v + (1 << (SHIFT - 1))) >> SHIFT;
        // Clamping to 16 bits first is one instruction for the CPU.
        let v = v.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        T::from_u16(v.clamp(0, self.max) as u16)
    }

    fn narrow_block<T: Sample>(
        &self,
        factors: &[[i16; BLOCK]; 5],
        y: &[u16; BLOCK],
        cb: &[i16; BLOCK],
        cr: &[i16; BLOCK],
    ) -> [[T; BLOCK]; 3] {
        let offset = self.matrix.luma_offset as i16;
        let y = y.map(|y| (y as i16).wrapping_sub(offset) << CHROMA_FRACTION);
        let mut rgb = [[T::default(); BLOCK]; 3];
        let times = |a: i16, b: i16| a as i32 * b as i32;
        let [luma, cr_to_r, cb_to_g, cr_to_g, cb_to_b] = factors;
        for i in 0..BLOCK {
            rgb[0][i] = self.finish(times(y[i], luma[i]) + times(cr[i], cr_to_r[i]));
        }
        for i in 0..BLOCK {
            let v = times(y[i], luma[i]) + times(cb[i], cb_to_g[i]);
            rgb[1][i] = self.finish(v + times(cr[i], cr_to_g[i]));
        }
        for i in 0..BLOCK {
            rgb[2][i] = self.finish(times(y[i], luma[i]) + times(cb[i], cb_to_b[i]));
        }
        rgb
    }

    fn wide_block<T: Sample>(
        &self,
        y: &[u16; BLOCK],
        cb: &[i16; BLOCK],
        cr: &[i16; BLOCK],
    ) -> [[T; BLOCK]; 3] {
        let m = self.matrix;
        let mut rgb = [[T::default(); BLOCK]; 3];
        for i in 0..BLOCK {
            let l = ((y[i] as i32 - m.luma_offset) * m.luma) << CHROMA_FRACTION;
            let (cb, cr) = (cb[i] as i32, cr[i] as i32);
            rgb[0][i] = self.finish(l + cr * m.cr_to_r);
            rgb[1][i] = self.finish(l + cb * m.cb_to_g + cr * m.cr_to_g);
            rgb[2][i] = self.finish(l + cb * m.cb_to_b);
        }
        rgb
    }
}

/// The samples of a block, filled up with zeros at the end of a row. A fixed
/// size lets the compiler use vector instructions throughout.
#[inline(always)]
fn block<T: Copy + Default>(samples: &[T]) -> [T; BLOCK] {
    match samples.try_into() {
        Ok(block) => block,
        Err(_) => std::array::from_fn(|i| samples.get(i).copied().unwrap_or_default()),
    }
}

/// Scales a row of chroma samples in quarters up to full width, in
/// sixteenths and without the offset. `padded` has one more sample at either
/// end.
fn upsample_row(padded: &[u16], offset: i32, siting: Siting, mode: Upsampling, out: &mut [i16]) {
    // Position of the first of two samples from the left one of the pair on,
    // and the weight of the second in quarters.
    let (even, odd) = match (mode, siting) {
        (Upsampling::Nearest, _) => ((1, 0), (1, 0)),
        (_, Siting::First) => ((1, 0), (1, 2)),
        (_, Siting::Centre) => ((0, 3), (1, 1)),
        (_, Siting::Second) => ((0, 2), (1, 0)),
    };
    // Results fit into 16 bits, even if steps on the way wrap around.
    let mix = |w: &[u16], (first, weight): (usize, u16)| {
        let sum = w[first].wrapping_mul(4 - weight).wrapping_add(w[first + 1].wrapping_mul(weight));
        sum.wrapping_sub(offset as u16) as i16
    };
    for (d, w) in out.chunks_exact_mut(2).zip(padded.windows(3)) {
        d[0] = mix(w, even);
        d[1] = mix(w, odd);
    }
    if out.len() % 2 == 1 {
        let last = out.len() - 1;
        out[last] = mix(&padded[last / 2..], even);
    }
}

/// Converts a frame to interleaved RGB samples of `output` bits.
pub(crate) fn to_rgb<T: Sample>(
    frame: &Frame,
    color: &ColorInfo,
    output: u32,
    upsampling: Upsampling,
    threads: usize,
) -> Result<Vec<T>> {
    let input = frame.bit_depth_luma;
    let max = (1i32 << output) - 1;
    let weights = luma_weights(color)?;
    let matrix = Matrix::new(weights.unwrap_or((0.299, 0.114)), color.full_range, input, output);
    let gray = |y: u16| {
        let v = (y as i32 - matrix.luma_offset) * matrix.luma + (1 << (FRACTION - 1));
        T::from_u16((v >> FRACTION).clamp(0, max) as u16)
    };
    let width = frame.width;
    let mut out = vec![T::default(); width * frame.height * 3];

    if frame.chroma == ChromaFormat::Monochrome {
        for (d, &y) in out.chunks_exact_mut(3).zip(&frame.planes[0].data) {
            d.fill(gray(y));
        }
        return Ok(out);
    }
    if frame.bit_depth_chroma != input {
        return Err(Error::Unsupported("different luma and chroma bit depths"));
    }
    let [luma, cb, cr] = &frame.planes[..] else {
        return Err(Error::Invalid("plane count"));
    };
    if weights.is_none() {
        if frame.chroma != ChromaFormat::Yuv444 {
            return Err(Error::Invalid("RGB planes with subsampling"));
        }
        let samples = luma.data.iter().zip(&cb.data).zip(&cr.data);
        for (d, ((&g, &b), &r)) in out.chunks_exact_mut(3).zip(samples) {
            d.copy_from_slice(&[r, g, b].map(gray));
        }
        return Ok(out);
    }

    let (sx, sy) = frame.chroma.subsampling();
    let (horizontal, vertical) = match (frame.chroma, frame.chroma_location) {
        (ChromaFormat::Yuv420, 1) => (Siting::Centre, Siting::Centre),
        (ChromaFormat::Yuv420, 2) => (Siting::First, Siting::First),
        (ChromaFormat::Yuv420, 3) => (Siting::Centre, Siting::First),
        (ChromaFormat::Yuv420, 4) => (Siting::First, Siting::Second),
        (ChromaFormat::Yuv420, 5) => (Siting::Centre, Siting::Second),
        _ => (Siting::First, Siting::Centre),
    };
    let converter = RowConverter::new(&matrix, input, output);
    parallel::rows(threads, &mut out, width * 3, |rows, band| {
        // A chroma row after vertical interpolation, in quarters, then both
        // rows in full width.
        let mut narrow = vec![0u16; cb.width + 2];
        let mut wide = [vec![0i16; width], vec![0i16; width]];
        for (y, out) in rows.zip(band.chunks_exact_mut(width * 3)) {
            let (first, second, weight) =
                if sy == 1 { (y, y, 0) } else { neighbours(y, cb.height, vertical, upsampling) };
            for (wide, plane) in wide.iter_mut().zip([cb, cr]) {
                let n = plane.width;
                let a = &plane.data[first * n..][..n];
                let b = &plane.data[second * n..][..n];
                let weight = weight as u16;
                for ((d, &a), &b) in narrow[1..=n].iter_mut().zip(a).zip(b) {
                    *d = a * (4 - weight) + b * weight;
                }
                if sx == 1 {
                    for (d, &v) in wide.iter_mut().zip(&narrow[1..]) {
                        *d = (v as i32 * 4 - matrix.chroma_offset) as i16;
                    }
                } else {
                    narrow[0] = narrow[1];
                    narrow[n + 1] = narrow[n];
                    upsample_row(&narrow, matrix.chroma_offset, horizontal, upsampling, wide);
                }
            }
            let luma = &luma.data[y * width..][..width];
            converter.convert(luma, [&wide[0], &wide[1]], out);
        }
    });
    Ok(out)
}

/// The luma plane as full-range samples of `output` bits, for alpha planes.
pub(crate) fn luma<T: Sample>(frame: &Frame, output: u32) -> Vec<T> {
    let max_in = (1u32 << frame.bit_depth_luma) - 1;
    let max_out = (1u32 << output) - 1;
    let scale = |v: u16| T::from_u16(((v as u32 * max_out + max_in / 2) / max_in) as u16);
    frame.planes[0].data.iter().map(|&v| scale(v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevc::Plane;

    fn frame(chroma: ChromaFormat, bits: u32, width: usize, planes: &[&[u16]]) -> Frame {
        let planes: Vec<_> = planes
            .iter()
            .enumerate()
            .map(|(c, data)| {
                let w = if c == 0 { width } else { width.div_ceil(chroma.subsampling().0) };
                Plane { width: w, height: data.len() / w, data: data.to_vec() }
            })
            .collect();
        Frame {
            width,
            height: planes[0].height,
            chroma,
            bit_depth_luma: bits,
            bit_depth_chroma: bits,
            planes,
            color: None,
            chroma_location: 0,
        }
    }

    #[test]
    fn matches_floating_point() {
        for bits in [8, 10, 12] {
            for full_range in [false, true] {
                for (matrix, kr, kb) in [(1, 0.2126, 0.0722), (6, 0.299, 0.114)] {
                    let color = ColorInfo { matrix, full_range, ..ColorInfo::DEFAULT };
                    let max = (1i32 << bits) - 1;
                    let mut seed = 1u32;
                    for _ in 0..500 {
                        let [y, cb, cr] = std::array::from_fn(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            (seed >> 16) as u16 & max as u16
                        });
                        let f = frame(ChromaFormat::Yuv444, bits, 1, &[&[y], &[cb], &[cr]]);
                        let rgb: Vec<u16> =
                            to_rgb(&f, &color, bits, Upsampling::Bilinear, 1).unwrap();
                        let unit = (1 << (bits - 8)) as f64;
                        let (l, c, o) = if full_range {
                            (max as f64, max as f64, 0.0)
                        } else {
                            (219.0 * unit, 224.0 * unit, 16.0 * unit)
                        };
                        let y = (y as f64 - o) / l;
                        let b = y + 2.0 * (1.0 - kb) * (cb as f64 - 128.0 * unit) / c;
                        let r = y + 2.0 * (1.0 - kr) * (cr as f64 - 128.0 * unit) / c;
                        let g = (y - kr * r - kb * b) / (1.0 - kr - kb);
                        for (got, want) in rgb.iter().zip([r, g, b]) {
                            let want = (want * max as f64).clamp(0.0, max as f64);
                            assert!((*got as f64 - want).abs() < 1.6, "{got} {want}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn missing_description_means_limited_range() {
        assert!(!resolve(None, None).full_range);
        let full = ColorInfo { full_range: true, ..ColorInfo::UNSPECIFIED };
        assert!(resolve(None, Some(full)).full_range);
        assert!(!resolve(Some(ColorInfo::DEFAULT), Some(full)).full_range);
    }

    #[test]
    fn identity_matrix_swaps_planes() {
        let f = frame(ChromaFormat::Yuv444, 8, 1, &[&[20], &[30], &[10]]);
        let color = ColorInfo { matrix: 0, full_range: true, ..ColorInfo::DEFAULT };
        assert_eq!(to_rgb::<u8>(&f, &color, 8, Upsampling::Bilinear, 1), Ok(vec![10, 20, 30]));
    }

    #[test]
    fn chroma_positions() {
        let at = |i, siting| neighbours(i, 3, siting, Upsampling::Bilinear);
        assert_eq!(at(0, Siting::Centre), (0, 0, 3));
        assert_eq!(at(1, Siting::Centre), (0, 1, 1));
        assert_eq!(at(2, Siting::Centre), (0, 1, 3));
        assert_eq!(at(5, Siting::Centre), (2, 2, 1));
        assert_eq!(at(1, Siting::First), (0, 1, 2));
        assert_eq!(at(2, Siting::Second), (0, 1, 2));
        assert_eq!(neighbours(5, 3, Siting::First, Upsampling::Nearest), (2, 2, 0));
    }

    #[test]
    fn row_upsampling_agrees_with_neighbours() {
        let row = [100u16, 200, 50, 90];
        let padded = [100u16, 100, 200, 50, 90, 90];
        for mode in [Upsampling::Bilinear, Upsampling::Nearest] {
            for siting in [Siting::First, Siting::Centre, Siting::Second] {
                for width in [7, 8] {
                    let mut out = [0i16; 8];
                    upsample_row(&padded, 77, siting, mode, &mut out[..width]);
                    for (i, &v) in out[..width].iter().enumerate() {
                        let (a, b, weight) = neighbours(i, 4, siting, mode);
                        let sum = row[a] as u32 * (4 - weight) + row[b] as u32 * weight;
                        assert_eq!(v as i32, sum as i32 - 77);
                    }
                }
            }
        }
    }
}
