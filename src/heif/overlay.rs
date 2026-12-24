//! Overlay images: several images placed on one canvas (ISO/IEC 23008-12 6.6.2.2).

use super::boxes::Reader;
use super::raster::{Raster, Sample};
use crate::error::{Error, Result};

/// Content of an `iovl` item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Overlay {
    /// Red, green, blue and opacity of the canvas in 16 bits.
    pub fill: [u16; 4],
    pub width: usize,
    pub height: usize,
    /// Position of the top left corner of each image, bottom image first.
    pub offsets: Vec<(i32, i32)>,
}

impl Overlay {
    /// `count` is the number of images the item refers to.
    pub fn parse(data: &[u8], count: usize) -> Result<Overlay> {
        let mut r = Reader::new(data);
        if r.u8()? != 0 {
            return Err(Error::Unsupported("overlay version"));
        }
        let wide = r.u8()? & 1 == 1;
        let mut fill = [0; 4];
        for v in &mut fill {
            *v = r.u16()?;
        }
        let field = if wide { 4 } else { 2 };
        let width = r.uint(field)? as usize;
        let height = r.uint(field)? as usize;
        if width == 0 || height == 0 {
            return Err(Error::Invalid("overlay size"));
        }
        let mut offset = || Ok(if wide { r.u32()? as i32 } else { r.u16()? as i16 as i32 });
        let offsets = (0..count).map(|_| Ok((offset()?, offset()?))).collect::<Result<Vec<_>>>()?;
        Ok(Overlay { fill, width, height, offsets })
    }

    pub fn has_alpha(&self) -> bool {
        self.fill[3] != u16::MAX
    }

    /// The canvas before any image is drawn: RGB, or RGBA if it is not opaque.
    pub fn canvas<T: Sample>(&self, bit_depth: u32) -> Raster<T> {
        let max = (1u32 << bit_depth) - 1;
        let fill = self.fill.map(|v| T::from_u16(((v as u32 * max + 32767) / 65535) as u16));
        let channels = if self.has_alpha() { 4 } else { 3 };
        let data = fill[..channels].repeat(self.width * self.height);
        Raster { width: self.width, height: self.height, channels, data }
    }
}

/// Draws `image` over `canvas` with its top left corner at `offset`. Parts
/// outside of the canvas are cut off.
pub(crate) fn draw<T: Sample>(
    canvas: &mut Raster<T>,
    image: &Raster<T>,
    offset: (i32, i32),
    premultiplied: bool,
    bit_depth: u32,
) {
    // First visible column or row of the image, its place, and their number.
    let visible = |offset: i32, size: usize, limit: usize| {
        let hidden = (-(offset as i64)).max(0) as usize;
        let start = offset.max(0) as usize;
        let count = size.saturating_sub(hidden).min(limit.saturating_sub(start));
        (hidden, start, count)
    };
    let (from_x, to_x, columns) = visible(offset.0, image.width, canvas.width);
    let (from_y, to_y, rows) = visible(offset.1, image.height, canvas.height);
    if columns == 0 {
        return;
    }
    let max = (1u64 << bit_depth) - 1;
    let (n, m) = (image.channels, canvas.channels);
    for row in 0..rows {
        let source = &image.data[((from_y + row) * image.width + from_x) * n..][..columns * n];
        let target = &mut canvas.data[((to_y + row) * canvas.width + to_x) * m..][..columns * m];
        for (s, d) in source.chunks_exact(n).zip(target.chunks_exact_mut(m)) {
            let alpha = s.get(3).map_or(max, |a| a.to_u16() as u64);
            if alpha == max {
                d[..3].copy_from_slice(&s[..3]);
                if let Some(a) = d.get_mut(3) {
                    *a = T::from_u16(max as u16);
                }
                continue;
            }
            // Opacities scaled by `max`: what shows through of the canvas,
            // and the sum of both.
            let below = d.get(3).map_or(max, |a| a.to_u16() as u64) * (max - alpha);
            let total = alpha * max + below;
            if total == 0 {
                continue;
            }
            let source_weight = if premultiplied { max } else { alpha } * max;
            for (d, s) in d[..3].iter_mut().zip(s) {
                let sum = s.to_u16() as u64 * source_weight + d.to_u16() as u64 * below;
                *d = T::from_u16(((sum + total / 2) / total).min(max) as u16);
            }
            if let Some(a) = d.get_mut(3) {
                *a = T::from_u16(((total + max / 2) / max) as u16);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(channels: usize, data: &[u8]) -> Raster<u8> {
        Raster { width: data.len() / channels, height: 1, channels, data: data.to_vec() }
    }

    #[test]
    fn header() {
        let data = [0, 0, 0xff, 0xff, 0, 0, 0x80, 0, 0xff, 0xff, 0, 4, 0, 2, 0xff, 0xff, 0, 3];
        let overlay = Overlay::parse(&data, 1).unwrap();
        assert_eq!((overlay.width, overlay.height), (4, 2));
        assert_eq!(overlay.offsets, [(-1, 3)]);
        assert_eq!(overlay.canvas::<u8>(8).data[..4], [255, 0, 128, 255]);
        assert_eq!(Overlay::parse(&data, 2), Err(Error::Truncated));
    }

    #[test]
    fn placement() {
        let red = image(3, &[9, 0, 0, 8, 0, 0]);
        for (x, y, expected) in [
            (0, 0, [9, 8, 0]),
            (-1, 0, [8, 0, 0]),
            (2, 0, [0, 0, 9]),
            (3, 0, [0, 0, 0]),
            (-2, 0, [0, 0, 0]),
            (0, 1, [0, 0, 0]),
            (i32::MIN, 0, [0, 0, 0]),
            (i32::MAX, -1, [0, 0, 0]),
        ] {
            let mut canvas = image(3, &[0; 9]);
            draw(&mut canvas, &red, (x, y), false, 8);
            assert_eq!([canvas.data[0], canvas.data[3], canvas.data[6]], expected, "{x} {y}");
        }
    }

    #[test]
    fn blending() {
        let over = |canvas: &[u8], pixel: [u8; 4], premultiplied| {
            let mut canvas = image(canvas.len(), canvas);
            draw(&mut canvas, &image(4, &pixel), (0, 0), premultiplied, 8);
            canvas.data
        };
        assert_eq!(over(&[100, 0, 200], [200, 50, 0, 51], false), [120, 10, 160]);
        assert_eq!(over(&[100, 0, 200], [40, 10, 0, 51], true), [120, 10, 160]);
        assert_eq!(over(&[100, 0, 200], [200, 50, 0, 0], false), [100, 0, 200]);
        assert_eq!(over(&[1, 2, 3, 0], [200, 50, 0, 51], false), [200, 50, 0, 51]);
        assert_eq!(over(&[1, 2, 3, 0], [200, 50, 0, 0], false), [1, 2, 3, 0]);
        assert_eq!(over(&[0, 0, 0, 255], [255, 255, 255, 128], false), [128, 128, 128, 255]);
    }
}
