//! HEIF container: finds the primary image of a file, decodes its tiles and
//! applies the image properties.

mod boxes;
mod overlay;
mod raster;

use crate::color::{self, ColorInfo};
use crate::error::{Error, Result};
use crate::hevc::{Decoder, Frame, Plane};
use crate::parallel;
use crate::{Image, ImageInfo, Options};
use boxes::{Item, Meta, Property, Reader};
use overlay::Overlay;
use raster::Raster;
pub(crate) use raster::Sample;
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

/// Derived images may refer to each other; real files hardly nest them.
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
    /// Pixels that may still be produced. Grids and overlays can refer to the
    /// same image over and over, so a small file could cause endless work.
    budget: Cell<usize>,
}

impl<'a> File<'a> {
    fn new(data: &'a [u8], options: &'a Options) -> Result<File<'a>> {
        let budget = Cell::new(options.max_pixels.saturating_mul(4));
        Ok(File { data, meta: Meta::read(data)?, options, budget })
    }
}

pub(crate) fn read_info(data: &[u8]) -> Result<ImageInfo> {
    let options = Options::default();
    let file = File::new(data, &options)?;
    file.info(file.primary())
}

/// Returns the Exif data of the primary image, starting at its TIFF header.
pub(crate) fn read_exif(data: &[u8]) -> Result<Option<Vec<u8>>> {
    let options = Options::default();
    let file = File::new(data, &options)?;
    let primary = file.primary();
    let describes_primary =
        |item: &&Item| file.meta.references_from(item.id, b"cdsc").contains(&primary);
    let Some(item) = file.meta.items.iter().filter(|i| &i.kind == b"Exif").find(describes_primary)
    else {
        return Ok(None);
    };
    let data = file.meta.item_data(item, file.data)?;
    // The TIFF header may be preceded by an "Exif" marker.
    let mut r = Reader::new(&data);
    let offset = r.u32()? as usize;
    r.take(offset)?;
    Ok(Some(r.rest().to_vec()))
}

pub(crate) fn decode(data: &[u8], options: &Options) -> Result<Image> {
    let file = File::new(data, options)?;
    let info = file.info(file.primary())?;
    if info.width as u64 * info.height as u64 > options.max_pixels as u64 {
        return Err(Error::TooLarge);
    }
    let decoded = file.decode_item(file.meta.item(file.primary())?, false, 0)?;
    // The stream decides about the bit depth, whatever the container says.
    let bit_depth = if options.eight_bit { 8 } else { decoded.bit_depth() };
    if bit_depth == 8 {
        file.finish::<u8>(info, decoded, bit_depth, crate::Pixels::U8)
    } else {
        file.finish::<u16>(info, decoded, bit_depth, crate::Pixels::U16)
    }
}

/// A decoded item before conversion to RGB.
struct Decoded<'m> {
    content: Content<'m>,
    /// Colour description of the container.
    color: Option<ColorInfo>,
    /// Transformations in the order in which they apply.
    transforms: Vec<&'m Property>,
    alpha: Option<Box<Decoded<'m>>>,
    premultiplied: bool,
}

enum Content<'m> {
    Frame(Frame),
    /// Another image with transformations of its own.
    Identity(Box<Decoded<'m>>),
    Overlay(Overlay, Vec<Decoded<'m>>),
}

impl Decoded<'_> {
    /// The highest bit depth of all images involved.
    fn bit_depth(&self) -> u32 {
        match &self.content {
            Content::Frame(frame) => frame.bit_depth_luma,
            Content::Identity(source) => source.bit_depth(),
            Content::Overlay(_, images) => images.iter().map(Decoded::bit_depth).max().unwrap_or(8),
        }
    }
}

/// An item converted to RGB or RGBA.
struct Rendered<T> {
    raster: Raster<T>,
    color: ColorInfo,
    premultiplied: bool,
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
            has_alpha: self.has_alpha(item, 0),
            color,
            icc_profile,
        })
    }

    fn has_alpha(&self, item: &Item, nesting: u32) -> bool {
        let inputs = self.meta.references_from(item.id, b"dimg");
        let from_input = match (&item.kind, inputs) {
            (b"iden", &[source]) if nesting < MAX_NESTING => {
                self.meta.item(source).is_ok_and(|source| self.has_alpha(source, nesting + 1))
            }
            (b"iovl", _) => self.overlay(item).is_ok_and(|overlay| overlay.has_alpha()),
            _ => false,
        };
        from_input || self.alpha_item(item.id).is_some()
    }

    /// Reads the description of an `iovl` item.
    fn overlay(&self, item: &Item) -> Result<Overlay> {
        let data = self.meta.item_data(item, self.data)?;
        Overlay::parse(&data, self.meta.references_from(item.id, b"dimg").len())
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

    fn finish<T: Sample>(
        &self,
        info: ImageInfo,
        decoded: Decoded,
        bit_depth: u32,
        wrap: fn(Vec<T>) -> crate::Pixels,
    ) -> Result<Image> {
        let transform = self.options.apply_transforms;
        let image = self.render::<T>(decoded, info.color, bit_depth, transform)?;
        Ok(Image {
            width: image.raster.width as u32,
            height: image.raster.height as u32,
            channels: image.raster.channels as u32,
            bit_depth,
            pixels: wrap(image.raster.data),
            premultiplied_alpha: image.premultiplied,
            color: image.color,
            icc_profile: info.icc_profile,
        })
    }

    /// Converts an image to RGB, transforms it and adds alpha. `color` is the
    /// colour description of an image derived from this one, if it has one.
    fn render<T: Sample>(
        &self,
        decoded: Decoded,
        color: Option<ColorInfo>,
        bit_depth: u32,
        transform: bool,
    ) -> Result<Rendered<T>> {
        let color = color.or(decoded.color);
        let mut image = match decoded.content {
            Content::Frame(frame) => {
                let color = color::resolve(color, frame.color);
                let data = color::to_rgb(
                    &frame,
                    &color,
                    bit_depth,
                    self.options.upsampling,
                    self.options.threads,
                )?;
                let (width, height) = (frame.width, frame.height);
                let raster = Raster { width, height, channels: 3, data };
                Rendered { raster, color, premultiplied: false }
            }
            Content::Identity(source) => self.render(*source, color, bit_depth, transform)?,
            Content::Overlay(overlay, images) => {
                let mut raster = overlay.canvas(bit_depth);
                let mut canvas_color = color;
                for (source, &offset) in images.into_iter().zip(&overlay.offsets) {
                    // How the parts are oriented is not up to the caller.
                    let image = self.render::<T>(source, None, bit_depth, true)?;
                    canvas_color.get_or_insert(image.color);
                    let premultiplied = image.premultiplied;
                    overlay::draw(&mut raster, &image.raster, offset, premultiplied, bit_depth);
                }
                let color = color::resolve(canvas_color, None);
                Rendered { raster, color, premultiplied: false }
            }
        };
        if transform {
            image.raster = self.apply(image.raster, &decoded.transforms)?;
        }
        if let Some(alpha) = decoded.alpha {
            let alpha = self.render_alpha(*alpha, bit_depth, transform)?;
            image.raster = image.raster.with_alpha(&alpha);
            image.premultiplied = decoded.premultiplied;
        }
        Ok(image)
    }

    /// Turns the luma plane of an alpha image into a one-channel image.
    fn render_alpha<T: Sample>(
        &self,
        decoded: Decoded,
        bit_depth: u32,
        transform: bool,
    ) -> Result<Raster<T>> {
        let raster = match decoded.content {
            Content::Frame(frame) => Raster {
                width: frame.width,
                height: frame.height,
                channels: 1,
                data: color::luma(&frame, bit_depth),
            },
            Content::Identity(source) => self.render_alpha(*source, bit_depth, transform)?,
            Content::Overlay(..) => return Err(Error::Unsupported("overlay as alpha plane")),
        };
        if transform {
            self.apply(raster, &decoded.transforms)
        } else {
            Ok(raster)
        }
    }

    /// Applies the transformations of an item.
    fn apply<T: Sample>(
        &self,
        mut raster: Raster<T>,
        transforms: &[&Property],
    ) -> Result<Raster<T>> {
        let threads = self.options.threads;
        for property in transforms {
            raster = match property {
                Property::Crop(crop) => {
                    let area = raster::crop_area(crop, raster.width, raster.height)?;
                    raster.crop(threads, area)
                }
                &&Property::Rotate(turns) => raster.rotate(threads, turns),
                &&Property::Mirror(horizontal) => raster.mirror(threads, horizontal),
                _ => raster,
            };
        }
        Ok(raster)
    }

    /// Decodes an item of any supported type, with its alpha plane unless it
    /// is one itself.
    fn decode_item<'m>(
        &'m self,
        item: &'m Item,
        is_alpha: bool,
        nesting: u32,
    ) -> Result<Decoded<'m>> {
        if nesting > MAX_NESTING {
            return Err(Error::Unsupported("deeply nested images"));
        }
        let inputs = self.meta.references_from(item.id, b"dimg");
        let content = match &item.kind {
            b"hvc1" => {
                let frame = decode_coded(&self.meta, self.data, self.options.max_pixels, item)?;
                self.spend(frame.width * frame.height, 1)?;
                Content::Frame(frame)
            }
            b"grid" => Content::Frame(self.decode_grid(item)?),
            b"iden" => {
                let &[source] = inputs else {
                    return Err(Error::Invalid("identity image without exactly one source"));
                };
                let source = self.decode_item(self.meta.item(source)?, is_alpha, nesting + 1)?;
                Content::Identity(Box::new(source))
            }
            b"iovl" => {
                let overlay = self.overlay(item)?;
                let pixels = overlay.width.checked_mul(overlay.height);
                let pixels = pixels.filter(|&n| n <= self.options.max_pixels);
                self.spend(pixels.ok_or(Error::TooLarge)?, 1)?;
                let images = inputs
                    .iter()
                    .map(|&id| self.decode_item(self.meta.item(id)?, is_alpha, nesting + 1))
                    .collect::<Result<_>>()?;
                Content::Overlay(overlay, images)
            }
            _ => return Err(Error::Unsupported("image codec other than HEVC")),
        };
        self.meta.check_essential(item)?;
        let mut color = None;
        let mut transforms = Vec::new();
        for property in self.meta.properties_of(item) {
            match property {
                Property::Color(c) => color = Some(*c),
                Property::Crop(_) | Property::Rotate(_) | Property::Mirror(_) => {
                    transforms.push(property);
                }
                _ => {}
            }
        }
        if color.is_none() && &item.kind == b"grid" {
            let tile = inputs.first().and_then(|&id| self.meta.item(id).ok());
            color = tile.and_then(|tile| {
                self.meta.properties_of(tile).find_map(|p| match p {
                    Property::Color(c) => Some(*c),
                    _ => None,
                })
            });
        }
        let mut alpha = None;
        let mut premultiplied = false;
        if let Some(plane) = self.alpha_item(item.id).filter(|_| !is_alpha) {
            alpha = Some(Box::new(self.decode_item(plane, true, nesting + 1)?));
            premultiplied = self.meta.references_from(item.id, b"prem").contains(&plane.id);
        }
        Ok(Decoded { content, color, transforms, alpha, premultiplied })
    }

    /// Takes the pixels of `count` images off the budget.
    fn spend(&self, pixels: usize, count: usize) -> Result<()> {
        // Tiny images count for more, as each one takes some effort.
        let cost = pixels.max(1 << 12).checked_mul(count);
        let left = cost.and_then(|cost| self.budget.get().checked_sub(cost));
        self.budget.set(left.ok_or(Error::TooLarge)?);
        Ok(())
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

        let tiles = tiles.iter().map(|&id| self.tile(id)).collect::<Result<Vec<_>>>()?;
        let (meta, file, max_pixels) = (&self.meta, self.data, self.options.max_pixels);
        // The first tile tells the format of all others.
        let first = decode_coded(meta, file, max_pixels, tiles[0])?;
        self.spend(first.width * first.height, tiles.len())?;
        let canvas = Mutex::new(canvas(&first, (rows, columns), (width, height))?);
        let place = |i: usize, frame: &Frame| {
            // Nothing in here leaves the canvas in a state that matters.
            let mut canvas = canvas.lock().unwrap_or_else(PoisonError::into_inner);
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
        };
        place(0, &first);
        let format =
            |f: &Frame| (f.width, f.height, f.chroma, f.bit_depth_luma, f.bit_depth_chroma);
        let expected = format(&first);
        drop(first);

        let next = AtomicUsize::new(1);
        // Tiles start in order, so all before a damaged one get finished, and
        // the first error in the file is reported however many threads run.
        let failure: Mutex<Option<(usize, Error)>> = Mutex::new(None);
        parallel::run(self.options.threads.min(tiles.len() - 1), || loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(tile) = tiles.get(i) else { break };
            let result = decode_coded(meta, file, max_pixels, tile).and_then(|frame| {
                if format(&frame) != expected {
                    return Err(Error::Invalid("grid tiles differ in format"));
                }
                place(i, &frame);
                Ok(())
            });
            if let Err(error) = result {
                next.store(tiles.len(), Ordering::Relaxed);
                let mut failure = failure.lock().unwrap_or_else(PoisonError::into_inner);
                if failure.as_ref().map_or(true, |&(first, _)| i < first) {
                    *failure = Some((i, error));
                }
                break;
            }
        });
        if let Some((_, error)) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(error);
        }
        Ok(canvas.into_inner().unwrap_or_else(PoisonError::into_inner))
    }

    /// An item that can be part of a grid.
    fn tile(&self, id: u32) -> Result<&Item> {
        let tile = self.meta.item(id)?;
        self.meta.check_essential(tile)?;
        if &tile.kind != b"hvc1" {
            return Err(Error::Unsupported("grid of anything but HEVC images"));
        }
        let transformed = self
            .meta
            .properties_of(tile)
            .any(|p| matches!(p, Property::Crop(_) | Property::Rotate(1..) | Property::Mirror(_)));
        if transformed {
            return Err(Error::Unsupported("grid of transformed images"));
        }
        Ok(tile)
    }
}

/// An empty frame for a grid whose tiles look like `tile`.
fn canvas(
    tile: &Frame,
    (rows, columns): (usize, usize),
    (width, height): (usize, usize),
) -> Result<Frame> {
    let (sx, sy) = tile.chroma.subsampling();
    if tile.width * columns < width || tile.height * rows < height {
        return Err(Error::Invalid("grid tiles do not cover the image"));
    }
    if (columns > 1 && tile.width % sx != 0) || (rows > 1 && tile.height % sy != 0) {
        return Err(Error::Unsupported("grid tiles with odd sizes"));
    }
    let planes = (0..tile.planes.len()).map(|c| match c {
        0 => Plane::new(width, height),
        _ => Plane::new(width.div_ceil(sx), height.div_ceil(sy)),
    });
    Ok(Frame { width, height, planes: planes.collect(), ..frame_description(tile) })
}

/// Decodes an `hvc1` item.
fn decode_coded(meta: &Meta, file: &[u8], max_pixels: usize, item: &Item) -> Result<Frame> {
    let config = meta.properties_of(item).find_map(|p| match p {
        Property::HevcConfig(config) => Some(config),
        _ => None,
    });
    let mut r = Reader::new(config.ok_or(Error::Invalid("missing HEVC configuration"))?);
    r.take(21)?;
    let length_size = (r.u8()? & 3) as usize + 1;
    let mut decoder = Decoder::new(max_pixels);
    for _ in 0..r.u8()? {
        r.u8()?;
        for _ in 0..r.u16()? {
            let length = r.u16()? as usize;
            decoder.push_nal(r.take(length)?)?;
        }
    }
    let data = meta.item_data(item, file)?;
    let mut r = Reader::new(&data);
    while !r.is_empty() {
        let length = r.uint(length_size)? as usize;
        decoder.push_nal(r.take(length)?)?;
    }
    decoder.finish_picture()
}

/// A copy of everything but the samples of a frame.
fn frame_description(frame: &Frame) -> Frame {
    Frame { planes: Vec::new(), ..*frame }
}
