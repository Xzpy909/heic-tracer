//! HEIF container: finds the primary image of a file, decodes its tiles and
//! applies the image properties.

mod boxes;
mod raster;

use crate::color;
use crate::error::{Error, Result};
use crate::hevc::{Decoder, Frame, Plane};
use crate::{Image, ImageInfo, Options};
use boxes::{Item, Meta, Property, Reader};
use raster::Raster;
pub(crate) use raster::Sample;

/// `iden` items may refer to each other; real files do not nest them.
const MAX_NESTING: u32 = 4;

const ALPHA_URNS: [&[u8]; 3] = [
    b"urn:mpeg:hevc:2015:auxid:1",
    b"urn:mpeg:avc:2015:auxid:1",
    b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha",
];

struct File<'a> {
    data: &'a [u8],
    meta: Meta<'a>,
    options: &'a Options,
}

pub(crate) fn read_info(data: &[u8]) -> Result<ImageInfo> {
    let options = Options::default();
    let file = File { data, meta: Meta::read(data)?, options: &options };
    file.info(file.primary())
}

pub(crate) fn decode(data: &[u8], options: &Options) -> Result<Image> {
    let file = File { data, meta: Meta::read(data)?, options };
    let info = file.info(file.primary())?;
    if info.width as u64 * info.height as u64 > options.max_pixels as u64 {
        return Err(Error::TooLarge);
    }
    let primary = file.meta.item(file.primary())?;
    let coded = file.decode_item(primary, 0)?;
    // The stream decides about the bit depth, whatever the container says.
    if options.eight_bit || coded.frame.bit_depth_luma == 8 {
        file.finish::<u8>(primary, info, coded, 8, crate::Pixels::U8)
    } else {
        let bit_depth = coded.frame.bit_depth_luma;
        file.finish::<u16>(primary, info, coded, bit_depth, crate::Pixels::U16)
    }
}

/// A decoded item before conversion to RGB.
struct Coded<'m> {
    frame: Frame,
    /// Transformations in the order in which they apply.
    transforms: Vec<&'m Property>,
}

impl File<'_> {
    /// The image to decode. Some files name a thumbnail or an auxiliary image
    /// as the primary one; the image that it belongs to is meant then.
    fn primary(&self) -> u32 {
        let id = self.meta.primary;
        [b"thmb", b"auxl"]
            .iter()
            .find_map(|kind| self.meta.references_from(id, kind).first())
            .copied()
            .filter(|&master| self.meta.item(master).is_ok())
            .unwrap_or(id)
    }

    fn info(&self, id: u32) -> Result<ImageInfo> {
        let item = self.meta.item(id)?;
        // A derived image without a property takes it from its first input.
        let mut chain = vec![item];
        while let Some(&next) =
            self.meta.references_from(chain[chain.len() - 1].id, b"dimg").first()
        {
            if chain.len() > MAX_NESTING as usize {
                return Err(Error::Unsupported("deeply nested images"));
            }
            chain.push(self.meta.item(next)?);
        }
        let find = |wanted: &dyn Fn(&Property) -> bool| {
            chain.iter().flat_map(|i| self.meta.properties_of(i)).find(|p| wanted(p))
        };

        let (width, height) = match find(&|p| matches!(p, Property::Size(..))) {
            Some(&Property::Size(w, h)) if w > 0 && h > 0 => (w, h),
            _ => return Err(Error::Invalid("missing image size")),
        };
        let (width, height) = self.meta.properties_of(item).try_fold(
            (width as usize, height as usize),
            |(w, h), property| match property {
                Property::Crop(crop) => raster::crop_area(crop, w, h).map(|a| (a.2, a.3)),
                Property::Rotate(turns) if turns % 2 == 1 => Ok((h, w)),
                _ => Ok((w, h)),
            },
        )?;
        let bit_depth = match find(&|p| matches!(p, Property::HevcConfig(_))) {
            Some(Property::HevcConfig(config)) if config.len() > 17 => (config[17] & 7) + 8,
            _ => match find(&|p| matches!(p, Property::BitDepth(_))) {
                Some(&Property::BitDepth(depth)) => depth,
                _ => 8,
            },
        };
        let color = match find(&|p| matches!(p, Property::Color(_))) {
            Some(&Property::Color(color)) => Some(color),
            _ => None,
        };
        let icc_profile = match find(&|p| matches!(p, Property::IccProfile(_))) {
            Some(Property::IccProfile(profile)) => Some(profile.clone()),
            _ => None,
        };
        Ok(ImageInfo {
            width: width as u32,
            height: height as u32,
            bit_depth: bit_depth as u32,
            has_alpha: self.alpha_item(id).is_some(),
            color,
            icc_profile,
        })
    }

    /// The item that holds the alpha plane of an image.
    fn alpha_item(&self, id: u32) -> Option<&Item> {
        let auxiliary = self.meta.references.iter().filter(|r| r.kind == *b"auxl");
        auxiliary.filter(|r| r.to.contains(&id)).find_map(|r| {
            let item = self.meta.item(r.from).ok()?;
            let is_alpha = self.meta.properties_of(item).any(
                |p| matches!(p, Property::Auxiliary(urn) if ALPHA_URNS.contains(&urn.as_slice())),
            );
            is_alpha.then_some(item)
        })
    }

    /// Converts the primary image to RGB, transforms it and adds alpha.
    fn finish<T: Sample>(
        &self,
        primary: &Item,
        info: ImageInfo,
        coded: Coded,
        bit_depth: u32,
        wrap: fn(Vec<T>) -> crate::Pixels,
    ) -> Result<Image> {
        let Coded { frame, transforms } = coded;
        let color = color::resolve(info.color, frame.color);
        let data = color::to_rgb(&frame, &color, bit_depth, self.options.upsampling)?;
        let (width, height) = (frame.width, frame.height);
        drop(frame);
        let mut raster =
            self.transform(Raster { width, height, channels: 3, data }, &transforms)?;

        let mut premultiplied_alpha = false;
        if let Some(item) = self.alpha_item(primary.id) {
            let Coded { frame, transforms } = self.decode_item(item, 0)?;
            let alpha = Raster {
                width: frame.width,
                height: frame.height,
                channels: 1,
                data: color::luma::<T>(&frame, bit_depth),
            };
            raster = raster.with_alpha(&self.transform(alpha, &transforms)?);
            premultiplied_alpha = self.meta.references_from(primary.id, b"prem").contains(&item.id);
        }
        Ok(Image {
            width: raster.width as u32,
            height: raster.height as u32,
            channels: raster.channels as u32,
            bit_depth,
            pixels: wrap(raster.data),
            premultiplied_alpha,
            color,
            icc_profile: info.icc_profile,
        })
    }

    fn transform<T: Sample>(
        &self,
        mut raster: Raster<T>,
        transforms: &[&Property],
    ) -> Result<Raster<T>> {
        if !self.options.apply_transforms {
            return Ok(raster);
        }
        for property in transforms {
            raster = match property {
                Property::Crop(crop) => {
                    let area = raster::crop_area(crop, raster.width, raster.height)?;
                    raster.crop(area)
                }
                &&Property::Rotate(turns) => raster.rotate(turns),
                &&Property::Mirror(horizontal) => raster.mirror(horizontal),
                _ => raster,
            };
        }
        Ok(raster)
    }

    /// Decodes an item of any supported type.
    fn decode_item<'m>(&'m self, item: &'m Item, nesting: u32) -> Result<Coded<'m>> {
        let mut coded = match &item.kind {
            b"hvc1" => Coded { frame: self.decode_coded(item)?, transforms: Vec::new() },
            b"grid" => Coded { frame: self.decode_grid(item)?, transforms: Vec::new() },
            b"iden" => {
                if nesting >= MAX_NESTING {
                    return Err(Error::Unsupported("deeply nested images"));
                }
                let &[source] = self.meta.references_from(item.id, b"dimg") else {
                    return Err(Error::Invalid("identity image without exactly one source"));
                };
                self.decode_item(self.meta.item(source)?, nesting + 1)?
            }
            b"iovl" => return Err(Error::Unsupported("overlay images")),
            _ => return Err(Error::Unsupported("image codec other than HEVC")),
        };
        self.meta.check_essential(item)?;
        coded.transforms.extend(self.meta.properties_of(item).filter(|p| {
            matches!(p, Property::Crop(_) | Property::Rotate(_) | Property::Mirror(_))
        }));
        Ok(coded)
    }

    /// Decodes an `hvc1` item.
    fn decode_coded(&self, item: &Item) -> Result<Frame> {
        let config = self.meta.properties_of(item).find_map(|p| match p {
            Property::HevcConfig(config) => Some(config),
            _ => None,
        });
        let mut r = Reader::new(config.ok_or(Error::Invalid("missing HEVC configuration"))?);
        r.take(21)?;
        let length_size = (r.u8()? & 3) as usize + 1;
        let mut decoder = Decoder::new(self.options.max_pixels);
        for _ in 0..r.u8()? {
            r.u8()?;
            for _ in 0..r.u16()? {
                let length = r.u16()? as usize;
                decoder.push_nal(r.take(length)?)?;
            }
        }
        let data = self.meta.item_data(item, self.data)?;
        let mut r = Reader::new(&data);
        while !r.is_empty() {
            let length = r.uint(length_size)? as usize;
            decoder.push_nal(r.take(length)?)?;
        }
        decoder.finish_picture()
    }

    /// Decodes the tiles of a `grid` item into one frame.
    fn decode_grid(&self, item: &Item) -> Result<Frame> {
        let data = self.meta.item_data(item, self.data)?;
        let mut r = Reader::new(&data);
        if r.u8()? != 0 {
            return Err(Error::Unsupported("grid version"));
        }
        let field = if r.u8()? & 1 == 1 { 4 } else { 2 };
        let rows = r.u8()? as usize + 1;
        let columns = r.u8()? as usize + 1;
        let width = r.uint(field)? as usize;
        let height = r.uint(field)? as usize;
        let tiles = self.meta.references_from(item.id, b"dimg");
        if tiles.len() != rows * columns {
            return Err(Error::Invalid("grid tile count"));
        }
        if width == 0 || height == 0 {
            return Err(Error::Invalid("grid size"));
        }
        if width.checked_mul(height).map_or(true, |n| n > self.options.max_pixels) {
            return Err(Error::TooLarge);
        }

        let mut canvas: Option<Frame> = None;
        let (mut tile_width, mut tile_height) = (0, 0);
        for (i, &id) in tiles.iter().enumerate() {
            let tile = self.meta.item(id)?;
            self.meta.check_essential(tile)?;
            if &tile.kind != b"hvc1" {
                return Err(Error::Unsupported("grid of anything but HEVC images"));
            }
            let transformed = self.meta.properties_of(tile).any(|p| {
                matches!(p, Property::Crop(_) | Property::Rotate(1..) | Property::Mirror(_))
            });
            if transformed {
                return Err(Error::Unsupported("grid of transformed images"));
            }
            let frame = self.decode_coded(tile)?;
            let (sx, sy) = frame.chroma.subsampling();
            let canvas = match &mut canvas {
                Some(canvas) => canvas,
                None => {
                    (tile_width, tile_height) = (frame.width, frame.height);
                    if tile_width * columns < width || tile_height * rows < height {
                        return Err(Error::Invalid("grid tiles do not cover the image"));
                    }
                    if (columns > 1 && tile_width % sx != 0) || (rows > 1 && tile_height % sy != 0)
                    {
                        return Err(Error::Unsupported("grid tiles with odd sizes"));
                    }
                    let planes = (0..frame.planes.len()).map(|c| match c {
                        0 => Plane::new(width, height),
                        _ => Plane::new(width.div_ceil(sx), height.div_ceil(sy)),
                    });
                    canvas.insert(Frame {
                        width,
                        height,
                        planes: planes.collect(),
                        ..frame_description(&frame)
                    })
                }
            };
            if (frame.width, frame.height) != (tile_width, tile_height)
                || frame.chroma != canvas.chroma
                || frame.bit_depth_luma != canvas.bit_depth_luma
                || frame.bit_depth_chroma != canvas.bit_depth_chroma
            {
                return Err(Error::Invalid("grid tiles differ in format"));
            }
            for (from, to) in frame.planes.iter().zip(&mut canvas.planes) {
                let (x, y) = (i % columns * from.width, i / columns * from.height);
                if x >= to.width {
                    continue;
                }
                let n = from.width.min(to.width - x);
                let source = from.data.chunks_exact(from.width);
                for (s, d) in source.zip(to.data.chunks_exact_mut(to.width).skip(y)) {
                    d[x..x + n].copy_from_slice(&s[..n]);
                }
            }
        }
        canvas.ok_or(Error::Invalid("grid without tiles"))
    }
}

/// A copy of everything but the samples of a frame.
fn frame_description(frame: &Frame) -> Frame {
    Frame { planes: Vec::new(), ..*frame }
}
