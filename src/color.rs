//! Conversion from YCbCr to RGB.

use crate::error::{Error, Result};
use crate::heif::Sample;
use crate::hevc::{ChromaFormat, Frame};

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

/// The two chroma samples around luma position `i` and the weight of the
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

/// Converts a frame to interleaved RGB samples of `output` bits.
pub(crate) fn to_rgb<T: Sample>(
    frame: &Frame,
    color: &ColorInfo,
    output: u32,
    upsampling: Upsampling,
) -> Result<Vec<T>> {
    let input = frame.bit_depth_luma;
    if output > input.max(8) {
        return Err(Error::Invalid("bit depth"));
    }
    let max = (1i32 << output) - 1;
    let round = 1 << (SHIFT - 1);
    let finish = |v: i32| T::from_u16((v >> SHIFT).clamp(0, max) as u16);

    let weights = luma_weights(color)?;
    let matrix = Matrix::new(weights.unwrap_or((0.299, 0.114)), color.full_range, input, output);
    let luma_of =
        |y: u16| (((y as i32 - matrix.luma_offset) * matrix.luma) << CHROMA_FRACTION) + round;
    let mut out = Vec::with_capacity(frame.width * frame.height * 3);

    if frame.chroma == ChromaFormat::Monochrome {
        for &y in &frame.planes[0].data {
            out.extend([finish(luma_of(y)); 3]);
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
        for ((&g, &b), &r) in luma.data.iter().zip(&cb.data).zip(&cr.data) {
            out.extend([r, g, b].map(|v| finish(luma_of(v))));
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
    // Chroma rows after vertical interpolation, in quarters.
    let mut rows = [vec![0u32; cb.width], vec![0u32; cb.width]];
    let columns: Vec<_> = match sx {
        1 => Vec::new(),
        _ => (0..frame.width).map(|x| neighbours(x, cb.width, horizontal, upsampling)).collect(),
    };
    for (y, luma_row) in luma.data.chunks_exact(luma.width).enumerate() {
        let (first, second, weight) =
            if sy == 1 { (y, y, 0) } else { neighbours(y, cb.height, vertical, upsampling) };
        for (row, plane) in rows.iter_mut().zip([cb, cr]) {
            let a = &plane.data[first * plane.width..][..plane.width];
            let b = &plane.data[second * plane.width..][..plane.width];
            for ((d, &a), &b) in row.iter_mut().zip(a).zip(b) {
                *d = a as u32 * (4 - weight) + b as u32 * weight;
            }
        }
        for (x, &y) in luma_row.iter().enumerate() {
            let [cb, cr] = std::array::from_fn(|c| {
                let row = &rows[c];
                let v = match columns.get(x) {
                    None => row[x] * 4,
                    Some(&(first, second, weight)) => {
                        row[first] * (4 - weight) + row[second] * weight
                    }
                };
                v as i32 - matrix.chroma_offset
            });
            let l = luma_of(y);
            out.push(finish(l + cr * matrix.cr_to_r));
            out.push(finish(l + cb * matrix.cb_to_g + cr * matrix.cr_to_g));
            out.push(finish(l + cb * matrix.cb_to_b));
        }
    }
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
                        let rgb: Vec<u16> = to_rgb(&f, &color, bits, Upsampling::Bilinear).unwrap();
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
        assert_eq!(to_rgb::<u8>(&f, &color, 8, Upsampling::Bilinear), Ok(vec![10, 20, 30]));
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
}
