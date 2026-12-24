//! Interleaved pixels and the transformations of HEIF.

use super::boxes::CleanAperture;
use crate::error::{Error, Result};

pub(crate) trait Sample: Copy + Default {
    fn from_u16(v: u16) -> Self;
    fn to_u16(self) -> u16;
}

impl Sample for u8 {
    #[inline]
    fn from_u16(v: u16) -> u8 {
        v as u8
    }

    #[inline]
    fn to_u16(self) -> u16 {
        self as u16
    }
}

impl Sample for u16 {
    #[inline]
    fn from_u16(v: u16) -> u16 {
        v
    }

    #[inline]
    fn to_u16(self) -> u16 {
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Raster<T> {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<T>,
}

/// Left, top, width and height of a clean aperture in an image of the given
/// size (ISO/IEC 14496-12 12.1.4).
pub(crate) fn crop_area(
    crop: &CleanAperture,
    width: usize,
    height: usize,
) -> Result<(usize, usize, usize, usize)> {
    let [w, h, dx, dy] = crop.0;
    let axis = |size: usize, (n, d): (u32, u32), (offset_n, offset_d): (u32, u32)| {
        if d == 0 || offset_d == 0 {
            return Err(Error::Invalid("clean aperture"));
        }
        let kept = (n / d) as i128;
        // offset + (size - n / d) / 2, rounded down. Offsets are signed.
        let (n, d) = (n as i128, d as i128);
        let (offset_n, offset_d) = (offset_n as i32 as i128, offset_d as i128);
        let start =
            (2 * d * offset_n + offset_d * (size as i128 * d - n)).div_euclid(2 * d * offset_d);
        let end = (start + kept).min(size as i128);
        let start = start.max(0);
        if end <= start {
            return Err(Error::Invalid("clean aperture"));
        }
        Ok((start as usize, (end - start) as usize))
    };
    let (left, width) = axis(width, w, dx)?;
    let (top, height) = axis(height, h, dy)?;
    Ok((left, top, width, height))
}

impl<T: Sample> Raster<T> {
    /// Builds an image whose pixel (x, y) is the source pixel `from(x, y)`.
    fn remap(
        &self,
        width: usize,
        height: usize,
        from: impl Fn(usize, usize) -> (usize, usize),
    ) -> Raster<T> {
        let n = self.channels;
        let mut data = Vec::with_capacity(width * height * n);
        for y in 0..height {
            for x in 0..width {
                let (sx, sy) = from(x, y);
                data.extend_from_slice(&self.data[(sy * self.width + sx) * n..][..n]);
            }
        }
        Raster { width, height, channels: n, data }
    }

    pub fn crop(self, (left, top, width, height): (usize, usize, usize, usize)) -> Raster<T> {
        if (width, height) == (self.width, self.height) {
            return self;
        }
        self.remap(width, height, |x, y| (left + x, top + y))
    }

    /// Rotates by quarter turns anticlockwise.
    pub fn rotate(self, turns: u8) -> Raster<T> {
        let (w, h) = (self.width, self.height);
        match turns & 3 {
            0 => self,
            1 => self.remap(h, w, |x, y| (w - 1 - y, x)),
            2 => self.remap(w, h, |x, y| (w - 1 - x, h - 1 - y)),
            _ => self.remap(h, w, |x, y| (y, h - 1 - x)),
        }
    }

    /// Mirrors left to right if `horizontal`, else top to bottom.
    pub fn mirror(self, horizontal: bool) -> Raster<T> {
        let (w, h) = (self.width, self.height);
        if horizontal {
            self.remap(w, h, |x, y| (w - 1 - x, y))
        } else {
            self.remap(w, h, |x, y| (x, h - 1 - y))
        }
    }

    /// Makes a one-channel image the alpha channel, in place of an existing
    /// one, scaling it to fit by
    /// repeating pixels if its size differs.
    pub fn with_alpha(self, alpha: &Raster<T>) -> Raster<T> {
        let mut data = Vec::with_capacity(self.width * self.height * 4);
        for (i, pixel) in self.data.chunks_exact(self.channels).enumerate() {
            let x = i % self.width * alpha.width / self.width;
            let y = i / self.width * alpha.height / self.height;
            data.extend_from_slice(&pixel[..3]);
            data.push(alpha.data[y * alpha.width + x]);
        }
        Raster { channels: 4, data, ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn letters() -> Raster<u8> {
        Raster { width: 3, height: 2, channels: 1, data: b"abcdef".to_vec() }
    }

    fn rows(r: Raster<u8>) -> Vec<String> {
        r.data.chunks(r.width).map(|c| String::from_utf8_lossy(c).into_owned()).collect()
    }

    #[test]
    fn transformations() {
        assert_eq!(rows(letters().rotate(1)), ["cf", "be", "ad"]);
        assert_eq!(rows(letters().rotate(2)), ["fed", "cba"]);
        assert_eq!(rows(letters().rotate(3)), ["da", "eb", "fc"]);
        assert_eq!(rows(letters().mirror(true)), ["cba", "fed"]);
        assert_eq!(rows(letters().mirror(false)), ["def", "abc"]);
        assert_eq!(rows(letters().crop((1, 0, 2, 1))), ["bc"]);
    }

    #[test]
    fn clean_aperture() {
        let area =
            |w, h, dx, dy| crop_area(&CleanAperture([(w, 1), (h, 1), (dx, 1), (dy, 1)]), 100, 80);
        assert_eq!(area(50, 40, 0, 0), Ok((25, 20, 50, 40)));
        assert_eq!(area(50, 40, 25, -20i32 as u32), Ok((50, 0, 50, 40)));
        assert_eq!(area(200, 200, 0, 0), Ok((0, 0, 100, 80)));
        assert!(area(0, 40, 0, 0).is_err());
        assert!(area(50, 40, 1000, 0).is_err());
        let odd = CleanAperture([(99, 2), (80, 1), (1, 4), (0, 1)]);
        assert_eq!(crop_area(&odd, 100, 80), Ok((25, 0, 49, 80)));
        assert!(crop_area(&CleanAperture([(1, 0); 4]), 100, 80).is_err());
    }
}
