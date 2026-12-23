//! HEVC (H.265) still picture decoder.
//!
//! It decodes intra coded pictures and knows nothing about files: feed it
//! NAL units through [`Decoder`], or a whole Annex B stream through
//! [`decode_annex_b`].

mod bits;
mod cabac;
mod ctu;
mod deblock;
mod intra;
mod params;
mod picture;
mod residual;
mod sao;
mod slice;
#[cfg(test)]
mod stress;
mod transform;

use crate::color::ColorInfo;
use crate::error::{Error, Result};
use ctu::{Carry, SliceDecoder};
use params::{CtbLayout, Pps, Sps};
use picture::Picture;
use slice::SliceHeader;
use std::collections::BTreeMap;
use std::rc::Rc;

/// How the chroma planes relate to the luma plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromaFormat {
    /// No chroma planes.
    Monochrome,
    /// Half width and half height.
    Yuv420,
    /// Half width.
    Yuv422,
    /// Full size.
    Yuv444,
}

impl ChromaFormat {
    /// Number of planes including luma.
    pub fn planes(self) -> usize {
        match self {
            ChromaFormat::Monochrome => 1,
            _ => 3,
        }
    }

    /// Horizontal and vertical chroma subsampling factors.
    pub fn subsampling(self) -> (usize, usize) {
        match self {
            ChromaFormat::Yuv420 => (2, 2),
            ChromaFormat::Yuv422 => (2, 1),
            ChromaFormat::Monochrome | ChromaFormat::Yuv444 => (1, 1),
        }
    }
}

/// One plane of samples, stored without padding between rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// Samples per row.
    pub width: usize,
    /// Number of rows.
    pub height: usize,
    /// The samples, row by row.
    pub data: Vec<u16>,
}

impl Plane {
    pub(crate) fn new(width: usize, height: usize) -> Plane {
        Plane { width, height, data: vec![0; width * height] }
    }

    fn crop(self, x: usize, y: usize, width: usize, height: usize) -> Plane {
        if (x, y, width, height) == (0, 0, self.width, self.height) {
            return self;
        }
        let mut data = Vec::with_capacity(width * height);
        for row in y..y + height {
            data.extend_from_slice(&self.data[row * self.width + x..][..width]);
        }
        Plane { width, height, data }
    }
}

/// A decoded picture, cropped to its conformance window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// Width of the luma plane.
    pub width: usize,
    /// Height of the luma plane.
    pub height: usize,
    /// Layout of the chroma planes.
    pub chroma: ChromaFormat,
    /// Bits per luma sample.
    pub bit_depth_luma: u32,
    /// Bits per chroma sample.
    pub bit_depth_chroma: u32,
    /// Y, then Cb and Cr unless the picture is monochrome.
    pub planes: Vec<Plane>,
    /// Colour description from the stream, if it has one.
    pub color: Option<ColorInfo>,
    /// Position of 4:2:0 chroma samples (`chroma_sample_loc_type`, 0 to 5).
    pub chroma_location: u8,
}

struct Current {
    sps: Rc<Sps>,
    pps: Rc<Pps>,
    layout: Rc<CtbLayout>,
    picture: Picture,
    carry: Option<Carry>,
    decoded_ctbs: usize,
}

/// Decodes a sequence of NAL units into one picture at a time.
pub struct Decoder {
    sps: BTreeMap<u32, Rc<Sps>>,
    pps: BTreeMap<u32, Rc<Pps>>,
    current: Option<Current>,
    max_pixels: usize,
}

impl Decoder {
    /// Creates a decoder that refuses pictures with more than `max_pixels` pixels.
    pub fn new(max_pixels: usize) -> Decoder {
        Decoder { sps: BTreeMap::new(), pps: BTreeMap::new(), current: None, max_pixels }
    }

    /// Decodes one NAL unit, given without start code or length prefix.
    ///
    /// Units that are not needed for still pictures are ignored.
    pub fn push_nal(&mut self, nal: &[u8]) -> Result<()> {
        let [first, second, payload @ ..] = nal else {
            return Err(Error::Truncated);
        };
        let nal_type = first >> 1 & 63;
        let layer = (first & 1) << 5 | second >> 3;
        if first >> 7 != 0 {
            return Err(Error::Invalid("NAL unit header"));
        }
        if layer != 0 {
            return Ok(());
        }
        match nal_type {
            0..=9 | 16..=21 => self.slice_segment(nal_type, &bits::unescape(payload)),
            33 => {
                let sps = Sps::parse(&bits::unescape(payload))?;
                self.sps.insert(sps.id, Rc::new(sps));
                Ok(())
            }
            34 => {
                let pps = Pps::parse(&bits::unescape(payload))?;
                self.pps.insert(pps.id, Rc::new(pps));
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Whether `nal` starts a new picture.
    fn starts_picture(nal: &[u8]) -> bool {
        matches!(nal, [first, _, third, ..]
            if matches!(first >> 1 & 63, 0..=9 | 16..=21) && third >> 7 == 1)
    }

    fn slice_segment(&mut self, nal_type: u8, data: &[u8]) -> Result<()> {
        let (first, pps_id) = slice::peek_pps_id(nal_type, data)?;
        if first {
            if self.current.is_some() {
                return Err(Error::Invalid("new picture before the previous one is complete"));
            }
            let pps = self.pps.get(&pps_id).ok_or(Error::Invalid("missing PPS"))?.clone();
            let sps = self.sps.get(&pps.sps_id).ok_or(Error::Invalid("missing SPS"))?.clone();
            if sps.width.checked_mul(sps.height).map_or(true, |n| n > self.max_pixels) {
                return Err(Error::TooLarge);
            }
            let layout = Rc::new(CtbLayout::new(&sps, &pps)?);
            let picture = Picture::new(&sps);
            self.current =
                Some(Current { sps, pps, layout, picture, carry: None, decoded_ctbs: 0 });
        }
        let current = self.current.as_mut().ok_or(Error::Invalid("slice without a first slice"))?;
        if !first {
            // Slices may use different PPSs, but the filters run on the whole
            // picture, so all of them have to share one here.
            if pps_id != current.pps.id {
                return Err(Error::Unsupported("several PPSs in one picture"));
            }
        }
        let previous = current.picture.slices.last();
        let header = SliceHeader::parse(nal_type, data, &current.sps, &current.pps, previous)?;
        current.picture.slices.push(header.clone());
        let first_ts = current.layout.rs_to_ts[header.segment_addr] as usize;
        let carry = SliceDecoder::decode(
            &current.sps,
            &current.pps,
            &current.layout,
            &header,
            &mut current.picture,
            data,
            current.carry.take(),
        )?;
        current.decoded_ctbs += carry.next_ts() - first_ts;
        current.carry = Some(carry);
        Ok(())
    }

    /// Completes the current picture and applies the loop filters.
    pub fn finish_picture(&mut self) -> Result<Frame> {
        let mut current = self.current.take().ok_or(Error::Invalid("no picture"))?;
        let sps = &*current.sps;
        if current.decoded_ctbs != current.picture.slice_addr.len() {
            return Err(Error::Truncated);
        }
        deblock::filter(&mut current.picture, sps, &current.pps);
        sao::filter(&mut current.picture, sps, &current.pps, &current.layout);

        let [left, right, top, bottom] = sps.window;
        let width = sps.width - left - right;
        let height = sps.height - top - bottom;
        let planes = current.picture.planes.into_iter().enumerate();
        let planes = planes
            .map(|(c, plane)| {
                let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
                plane.crop(left / sx, top / sy, width.div_ceil(sx), height.div_ceil(sy))
            })
            .collect();
        Ok(Frame {
            width,
            height,
            chroma: sps.chroma,
            bit_depth_luma: sps.bit_depth_luma,
            bit_depth_chroma: sps.bit_depth_chroma,
            planes,
            color: sps.color,
            chroma_location: sps.chroma_loc,
        })
    }
}

/// Decodes the first picture of an Annex B byte stream (a raw `.hevc` file).
pub fn decode_annex_b(data: &[u8], max_pixels: usize) -> Result<Frame> {
    let mut decoder = Decoder::new(max_pixels);
    for nal in bits::split_annex_b(data) {
        if decoder.current.is_some() && Decoder::starts_picture(nal) {
            break;
        }
        decoder.push_nal(nal)?;
    }
    decoder.finish_picture()
}
