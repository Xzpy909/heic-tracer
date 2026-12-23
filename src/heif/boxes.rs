//! ISO base media file format boxes (ISO/IEC 14496-12, 23008-12).

use crate::color::ColorInfo;
use crate::error::{Error, Result};

pub(crate) type FourCc = [u8; 4];

/// Big-endian reader over a byte slice.
#[derive(Clone)]
pub(crate) struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Reader { data }
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn rest(&self) -> &'a [u8] {
        self.data
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.data.len() {
            return Err(Error::Truncated);
        }
        let (head, tail) = self.data.split_at(n);
        self.data = tail;
        Ok(head)
    }

    /// Reads an unsigned number of `n` bytes, at most 8.
    pub fn uint(&mut self, n: usize) -> Result<u64> {
        Ok(self.take(n)?.iter().fold(0, |v, &b| v << 8 | b as u64))
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.uint(1)? as u8)
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(self.uint(2)? as u16)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(self.uint(4)? as u32)
    }

    pub fn four_cc(&mut self) -> Result<FourCc> {
        let b = self.take(4)?;
        Ok([b[0], b[1], b[2], b[3]])
    }

    /// Reads the version and flags of a full box.
    pub fn full_box(&mut self) -> Result<(u8, u32)> {
        let v = self.u32()?;
        Ok(((v >> 24) as u8, v & 0xff_ffff))
    }

    fn skip_string(&mut self) -> Result<()> {
        while self.u8()? != 0 {}
        Ok(())
    }

    /// Reads the next box and returns its type and content.
    pub fn next_box(&mut self) -> Result<(FourCc, Reader<'a>)> {
        let mut header = 8;
        let size = self.u32()? as u64;
        let kind = self.four_cc()?;
        let size = match size {
            0 => header + self.data.len() as u64,
            1 => {
                header = 16;
                self.uint(8)?
            }
            _ => size,
        };
        let content = size.checked_sub(header).ok_or(Error::Invalid("box size"))?;
        let content = usize::try_from(content).map_err(|_| Error::Truncated)?;
        Ok((kind, Reader::new(self.take(content)?)))
    }
}

/// Clean aperture in the terms of the `clap` box: numerator and denominator
/// of the width, height, horizontal and vertical offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CleanAperture(pub [(u32, u32); 4]);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Property {
    /// Content of the `hvcC` box.
    HevcConfig(Vec<u8>),
    Size(u32, u32),
    BitDepth(u8),
    Color(ColorInfo),
    IccProfile(Vec<u8>),
    Crop(CleanAperture),
    /// Quarter turns anticlockwise.
    Rotate(u8),
    /// Mirror top to bottom, or left to right if true.
    Mirror(bool),
    /// Type URN of an auxiliary image.
    Auxiliary(Vec<u8>),
    /// Known to be harmless when ignored.
    Ignored,
    Unknown,
}

impl Property {
    fn parse(kind: FourCc, mut r: Reader) -> Result<Property> {
        Ok(match &kind {
            b"hvcC" => Property::HevcConfig(r.rest().to_vec()),
            b"ispe" => {
                r.full_box()?;
                Property::Size(r.u32()?, r.u32()?)
            }
            b"pixi" => {
                r.full_box()?;
                match r.u8()? {
                    0 => Property::Ignored,
                    _ => Property::BitDepth(r.u8()?),
                }
            }
            b"colr" => match &r.four_cc()? {
                b"nclx" => Property::Color(ColorInfo {
                    primaries: r.u16()?,
                    transfer: r.u16()?,
                    matrix: r.u16()?,
                    full_range: r.u8()? >> 7 == 1,
                }),
                b"rICC" | b"prof" => Property::IccProfile(r.rest().to_vec()),
                _ => Property::Ignored,
            },
            b"clap" => {
                let mut fields = [(0, 1); 4];
                for f in &mut fields {
                    *f = (r.u32()?, r.u32()?);
                }
                Property::Crop(CleanAperture(fields))
            }
            b"irot" => Property::Rotate(r.u8()? & 3),
            b"imir" => Property::Mirror(r.u8()? & 1 == 1),
            b"auxC" => {
                r.full_box()?;
                let urn = r.rest().split(|&b| b == 0).next().unwrap_or_default();
                Property::Auxiliary(urn.to_vec())
            }
            b"pasp" | b"rloc" | b"udes" | b"clli" | b"mdcv" | b"cclv" | b"amve" => {
                Property::Ignored
            }
            _ => Property::Unknown,
        })
    }
}

/// Where the bytes of an item are.
#[derive(Debug, Default)]
pub(crate) struct Location {
    /// 0: offsets into the file, 1: offsets into the `idat` box.
    pub construction: u16,
    /// Whether the data lies in another file.
    pub external: bool,
    /// Offset and length; a length of 0 means up to the end.
    pub extents: Vec<(u64, u64)>,
}

#[derive(Debug)]
pub(crate) struct Item {
    pub id: u32,
    pub kind: FourCc,
    pub location: Location,
    /// Indices into `Meta::properties` and whether each is essential.
    pub properties: Vec<(usize, bool)>,
}

#[derive(Debug)]
pub(crate) struct Reference {
    pub kind: FourCc,
    pub from: u32,
    pub to: Vec<u32>,
}

/// Content of the `meta` box.
#[derive(Debug, Default)]
pub(crate) struct Meta<'a> {
    pub primary: u32,
    pub items: Vec<Item>,
    pub references: Vec<Reference>,
    pub properties: Vec<Property>,
    pub idat: &'a [u8],
}

impl<'a> Meta<'a> {
    /// Finds and parses the `meta` box of a file.
    pub fn read(file: &'a [u8]) -> Result<Meta<'a>> {
        let mut r = Reader::new(file);
        let (kind, _) = r.next_box()?;
        if &kind != b"ftyp" {
            return Err(Error::Invalid("not a HEIF file"));
        }
        while !r.is_empty() {
            let (kind, content) = r.next_box()?;
            if &kind == b"meta" {
                return Meta::parse(content);
            }
        }
        Err(Error::Unsupported("file without a still image"))
    }

    fn parse(mut r: Reader<'a>) -> Result<Meta<'a>> {
        r.full_box()?;
        let mut meta = Meta::default();
        let mut locations = Vec::new();
        let mut associations = Vec::new();
        while !r.is_empty() {
            let (kind, mut content) = r.next_box()?;
            match &kind {
                b"hdlr" => {
                    content.take(8)?;
                    if &content.four_cc()? != b"pict" {
                        return Err(Error::Unsupported("file without a still image"));
                    }
                }
                b"pitm" => {
                    let (version, _) = content.full_box()?;
                    meta.primary = content.uint(if version == 0 { 2 } else { 4 })? as u32;
                }
                b"iinf" => meta.items = parse_item_info(content)?,
                b"iloc" => locations = parse_locations(content)?,
                b"iref" => meta.references = parse_references(content)?,
                b"iprp" => (meta.properties, associations) = parse_properties(content)?,
                b"idat" => meta.idat = content.rest(),
                _ => {}
            }
        }
        for (id, location) in locations {
            if let Some(item) = meta.items.iter_mut().find(|i| i.id == id) {
                item.location = location;
            }
        }
        for (id, properties) in associations {
            if let Some(item) = meta.items.iter_mut().find(|i| i.id == id) {
                item.properties = properties;
            }
        }
        Ok(meta)
    }

    pub fn item(&self, id: u32) -> Result<&Item> {
        self.items.iter().find(|i| i.id == id).ok_or(Error::Invalid("missing item"))
    }

    /// Items that `from` refers to.
    pub fn references_from(&self, from: u32, kind: &FourCc) -> &[u32] {
        self.references.iter().find(|r| r.from == from && r.kind == *kind).map_or(&[], |r| &r.to)
    }

    /// The properties of an item in the order they apply.
    pub fn properties_of<'m>(&'m self, item: &'m Item) -> impl Iterator<Item = &'m Property> {
        item.properties.iter().filter_map(|&(index, _)| self.properties.get(index))
    }

    /// Fails if the item requires a property this decoder does not know.
    pub fn check_essential(&self, item: &Item) -> Result<()> {
        for &(index, essential) in &item.properties {
            if essential && self.properties.get(index) == Some(&Property::Unknown) {
                return Err(Error::Unsupported("essential image property"));
            }
        }
        Ok(())
    }

    /// Collects the bytes of an item.
    pub fn item_data(&self, item: &Item, file: &'a [u8]) -> Result<Vec<u8>> {
        if item.location.external {
            return Err(Error::Unsupported("image data in another file"));
        }
        let source = match item.location.construction {
            0 => file,
            1 => self.idat,
            _ => return Err(Error::Unsupported("item data built from other items")),
        };
        let mut out = Vec::new();
        for &(offset, length) in &item.location.extents {
            let start = usize::try_from(offset).map_err(|_| Error::Truncated)?;
            let tail = source.get(start..).ok_or(Error::Truncated)?;
            let length = match length {
                0 => tail.len(),
                n => usize::try_from(n).map_err(|_| Error::Truncated)?,
            };
            let part = tail.get(..length).ok_or(Error::Truncated)?;
            if out.len() + part.len() > source.len() {
                return Err(Error::Invalid("overlapping item extents"));
            }
            out.extend_from_slice(part);
        }
        Ok(out)
    }
}

fn parse_item_info(mut r: Reader) -> Result<Vec<Item>> {
    let (version, _) = r.full_box()?;
    let count = r.uint(if version == 0 { 2 } else { 4 })?;
    let mut items = Vec::new();
    for _ in 0..count {
        let (kind, mut entry) = r.next_box()?;
        if &kind != b"infe" {
            continue;
        }
        let (version, _) = entry.full_box()?;
        if version < 2 {
            continue;
        }
        let id = entry.uint(if version == 2 { 2 } else { 4 })? as u32;
        let protection = entry.u16()?;
        let mut kind = entry.four_cc()?;
        entry.skip_string().ok();
        if protection != 0 {
            // Encrypted items cannot be decoded whatever their type is.
            kind = *b"\0\0\0\0";
        }
        items.push(Item { id, kind, location: Location::default(), properties: Vec::new() });
    }
    Ok(items)
}

fn parse_locations(mut r: Reader) -> Result<Vec<(u32, Location)>> {
    let (version, _) = r.full_box()?;
    if version > 2 {
        return Err(Error::Unsupported("item location version"));
    }
    let sizes = r.u16()?;
    let size = |shift: u32| (sizes >> shift & 15) as usize;
    let (offset_size, length_size, base_size) = (size(12), size(8), size(4));
    let index_size = if version > 0 { size(0) } else { 0 };
    if [offset_size, length_size, base_size, index_size].iter().any(|&s| s > 8) {
        return Err(Error::Invalid("item location field size"));
    }
    let id_size = if version < 2 { 2 } else { 4 };
    let count = r.uint(id_size)?;
    let mut locations = Vec::new();
    for _ in 0..count {
        let id = r.uint(id_size)? as u32;
        let mut location = Location::default();
        if version > 0 {
            location.construction = r.u16()? & 15;
        }
        location.external = r.u16()? != 0;
        let base = r.uint(base_size)?;
        for _ in 0..r.u16()? {
            r.take(index_size)?;
            let offset = r.uint(offset_size)?;
            let length = r.uint(length_size)?;
            let offset = base.checked_add(offset).ok_or(Error::Truncated)?;
            if location.extents.len() >= 1 << 12 {
                return Err(Error::Unsupported("too many item extents"));
            }
            location.extents.push((offset, length));
        }
        locations.push((id, location));
    }
    Ok(locations)
}

fn parse_references(mut r: Reader) -> Result<Vec<Reference>> {
    let (version, _) = r.full_box()?;
    let id_size = if version == 0 { 2 } else { 4 };
    let mut references = Vec::new();
    while !r.is_empty() {
        let (kind, mut content) = r.next_box()?;
        let from = content.uint(id_size)? as u32;
        let count = content.u16()?;
        let to =
            (0..count).map(|_| Ok(content.uint(id_size)? as u32)).collect::<Result<Vec<_>>>()?;
        references.push(Reference { kind, from, to });
    }
    Ok(references)
}

/// For each item, indices into the property list and whether each is essential.
type Associations = Vec<(u32, Vec<(usize, bool)>)>;

fn parse_properties(mut r: Reader) -> Result<(Vec<Property>, Associations)> {
    let mut properties = Vec::new();
    let mut associations = Associations::new();
    while !r.is_empty() {
        let (kind, mut content) = r.next_box()?;
        match &kind {
            b"ipco" => {
                while !content.is_empty() {
                    let (kind, property) = content.next_box()?;
                    properties.push(Property::parse(kind, property)?);
                }
            }
            b"ipma" => {
                let (version, flags) = content.full_box()?;
                for _ in 0..content.u32()? {
                    let id = content.uint(if version == 0 { 2 } else { 4 })? as u32;
                    let mut list = Vec::new();
                    for _ in 0..content.u8()? {
                        let (essential, index) = if flags & 1 == 1 {
                            let v = content.u16()?;
                            (v >> 15 == 1, v & 0x7fff)
                        } else {
                            let v = content.u8()?;
                            (v >> 7 == 1, (v & 0x7f) as u16)
                        };
                        // Index 0 means that there is no property.
                        if index > 0 {
                            list.push((index as usize - 1, essential));
                        }
                    }
                    associations.push((id, list));
                }
            }
            _ => {}
        }
    }
    Ok((properties, associations))
}
