//! The picture being decoded: samples plus the block data that later stages
//! (prediction, deblocking, SAO) look up.

use super::cabac::Contexts;
use super::params::{CtbLayout, Sps};
use super::slice::SliceHeader;
use super::Plane;

pub(crate) const NOT_DECODED: u32 = u32::MAX;

/// SAO parameters of one CTB and component.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum SaoMode {
    #[default]
    Off,
    /// Offsets for four consecutive bands from the given one.
    Band(u8),
    /// Edge offset class: 0 horizontal, 1 vertical, 2 falling and 3 rising diagonal.
    Edge(u8),
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Sao {
    pub mode: SaoMode,
    pub offsets: [i16; 4],
}

/// Per-block data uses units of 4x4 luma samples throughout.
pub(crate) struct Picture {
    pub planes: Vec<Plane>,
    pub ctb_log2: u32,
    pub width_in_ctbs: usize,
    /// Width in 4x4 units.
    pub stride4: usize,
    pub height4: usize,

    pub decoded: Vec<bool>,
    pub intra_mode: Vec<u8>,
    pub cu_depth: Vec<u8>,
    pub qp: Vec<i8>,
    /// Samples that deblocking and SAO must leave alone (lossless or PCM).
    pub keep: Vec<bool>,
    pub any_keep: bool,
    /// Whether to deblock the left / top edge of each unit.
    pub edge_left: Vec<bool>,
    pub edge_top: Vec<bool>,

    /// Address of the slice each CTB belongs to, or `NOT_DECODED`.
    pub slice_addr: Vec<u32>,
    /// Index into `slices` for each CTB.
    pub slice_index: Vec<u32>,
    pub slices: Vec<SliceHeader>,
    pub sao: Vec<[Sao; 3]>,
    /// Contexts after the second CTB of the latest CTB row, for wavefronts.
    pub wavefront_contexts: Option<Box<Contexts>>,
}

impl Picture {
    pub fn new(sps: &Sps) -> Picture {
        let (sx, sy) = sps.chroma.subsampling();
        let planes = (0..sps.chroma.planes())
            .map(|c| {
                let (sx, sy) = if c == 0 { (1, 1) } else { (sx, sy) };
                Plane::new(sps.width / sx, sps.height / sy)
            })
            .collect();
        let (stride4, height4) = (sps.width / 4, sps.height / 4);
        let units = stride4 * height4;
        let ctbs = sps.width_in_ctbs() * sps.height_in_ctbs();
        Picture {
            planes,
            ctb_log2: sps.ctb_log2,
            width_in_ctbs: sps.width_in_ctbs(),
            stride4,
            height4,
            decoded: vec![false; units],
            intra_mode: vec![super::intra::DC; units],
            cu_depth: vec![0; units],
            qp: vec![0; units],
            keep: vec![false; units],
            any_keep: false,
            edge_left: vec![false; units],
            edge_top: vec![false; units],
            slice_addr: vec![NOT_DECODED; ctbs],
            slice_index: vec![0; ctbs],
            slices: Vec::new(),
            wavefront_contexts: None,
            sao: vec![[Sao::default(); 3]; ctbs],
        }
    }

    /// Index of the 4x4 unit that contains a luma sample.
    #[inline]
    pub fn unit(&self, x: usize, y: usize) -> usize {
        (y >> 2) * self.stride4 + (x >> 2)
    }

    /// Raster scan address of the CTB that contains a luma sample.
    #[inline]
    pub fn ctb(&self, x: usize, y: usize) -> usize {
        (y >> self.ctb_log2) * self.width_in_ctbs + (x >> self.ctb_log2)
    }

    /// Header of the slice that contains a luma sample.
    #[inline]
    pub fn slice_at(&self, x: usize, y: usize) -> &SliceHeader {
        &self.slices[self.slice_index[self.ctb(x, y)] as usize]
    }

    /// Whether the block at (`x`, `y`) has been decoded and lies in the same
    /// slice and tile as the CTB `current` (6.4.1).
    #[inline]
    pub fn available(&self, layout: &CtbLayout, current: usize, x: isize, y: isize) -> bool {
        if x < 0 || y < 0 || x as usize >= self.stride4 * 4 || y as usize >= self.height4 * 4 {
            return false;
        }
        let (x, y) = (x as usize, y as usize);
        if !self.decoded[self.unit(x, y)] {
            return false;
        }
        let ctb = self.ctb(x, y);
        ctb == current
            || (self.slice_addr[ctb] == self.slice_addr[current]
                && layout.tile_id[ctb] == layout.tile_id[current])
    }

    /// Fills a square block of a per-unit map.
    #[inline]
    pub fn fill<T: Copy>(map: &mut [T], stride4: usize, x: usize, y: usize, size: usize, v: T) {
        let units = size.div_ceil(4);
        for row in 0..units {
            let start = ((y >> 2) + row) * stride4 + (x >> 2);
            map[start..start + units].fill(v);
        }
    }
}
