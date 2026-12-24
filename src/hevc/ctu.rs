//! Decoding of slice data: coding tree syntax (H.265 7.3.8) together with
//! the reconstruction of each block.

use super::cabac::{self, Cabac, Contexts};
use super::intra::{self, BlockInfo};
use super::params::{CtbLayout, Pcm, Pps, Sps};
use super::picture::{Picture, Sao, SaoMode};
use super::residual::{self, ResidualParams};
use super::slice::SliceHeader;
use super::{transform, ChromaFormat};
use crate::error::{Error, Result};

/// State that a dependent slice segment takes over from the one before it.
pub(crate) struct Carry {
    contexts: Contexts,
    qp: i32,
    next_ts: usize,
}

impl Carry {
    /// Address in decoding order of the CTB after the segment.
    pub fn next_ts(&self) -> usize {
        self.next_ts
    }
}

/// Chroma mode for 4:2:2, by the mode that would apply to 4:4:4 (table 8-3).
#[rustfmt::skip]
const MODE_422: [u8; 35] = [
    0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20,
    21, 22, 23, 23, 24, 24, 25, 25, 26, 27, 27, 28, 28, 29, 29, 30, 31,
];

/// QpC for 4:2:0 as a function of qPi (table 8-10).
pub(crate) fn chroma_qp(format: ChromaFormat, qp: i32) -> i32 {
    if format != ChromaFormat::Yuv420 {
        return qp.min(51);
    }
    match qp {
        ..=29 => qp,
        30..=43 => [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37][qp as usize - 30],
        _ => qp - 6,
    }
}

/// Position and size of a coding unit and its prediction modes.
struct CodingUnit {
    bypass: bool,
    /// Whether the unit is split into four prediction blocks.
    nxn: bool,
    luma_modes: [u8; 4],
    chroma_modes: [u8; 4],
}

/// Coded block flags of the chroma blocks of a transform tree node. The
/// second flag of each component is for the lower block in 4:2:2.
type ChromaCbf = [[bool; 2]; 2];

pub(crate) struct SliceDecoder<'a> {
    sps: &'a Sps,
    pps: &'a Pps,
    layout: &'a CtbLayout,
    header: &'a SliceHeader,
    pic: &'a mut Picture,
    pub cabac: Cabac<'a>,
    ctx: Contexts,
    /// Address in raster scan of the current CTB.
    ctb: usize,
    /// QpY of the previous coding unit in decoding order.
    last_qp: i32,
    /// The next quantization group is the first of its slice, tile or CTB row.
    first_group: bool,
    /// Predicted QpY of the current quantization group.
    predicted_qp: i32,
    qp_delta: i32,
    qp_delta_coded: bool,
    /// QpY of the current coding unit.
    qp: i32,
    coeffs: [i16; 32 * 32],
}

impl<'a> SliceDecoder<'a> {
    /// Decodes one slice segment. `data` is its unescaped payload.
    pub fn decode(
        sps: &'a Sps,
        pps: &'a Pps,
        layout: &'a CtbLayout,
        header: &'a SliceHeader,
        pic: &'a mut Picture,
        data: &'a [u8],
        carry: Option<Carry>,
    ) -> Result<Carry> {
        let cabac = Cabac::new(data, header.data_offset);
        let mut decoder = Self::new(sps, pps, layout, header, pic, cabac, carry)?;
        decoder.slice_data()
    }

    pub fn new(
        sps: &'a Sps,
        pps: &'a Pps,
        layout: &'a CtbLayout,
        header: &'a SliceHeader,
        pic: &'a mut Picture,
        cabac: Cabac<'a>,
        carry: Option<Carry>,
    ) -> Result<Self> {
        let mut last_qp = header.qp;
        let mut ctx = cabac::init_contexts(header.qp);
        if header.dependent {
            let carry = carry.ok_or(Error::Invalid("dependent slice without a slice"))?;
            if carry.next_ts != layout.rs_to_ts[header.segment_addr] as usize {
                return Err(Error::Invalid("gap before a dependent slice"));
            }
            last_qp = carry.qp;
            ctx = carry.contexts;
        }
        Ok(SliceDecoder {
            sps,
            pps,
            layout,
            header,
            pic,
            cabac,
            ctx,
            ctb: header.segment_addr,
            last_qp,
            first_group: !header.dependent,
            predicted_qp: header.qp,
            qp_delta: 0,
            qp_delta_coded: false,
            qp: header.qp,
            coeffs: [0; 32 * 32],
        })
    }

    /// slice_segment_data()
    pub fn slice_data(&mut self) -> Result<Carry> {
        let first_ts = self.layout.rs_to_ts[self.header.segment_addr] as usize;
        let width = self.pic.width_in_ctbs;
        let slice_index = self.pic.slices.len() as u32 - 1;
        let mut ts = first_ts;
        loop {
            let rs = self.layout.ts_to_rs[ts] as usize;
            let (rx, ry) = (rs % width, rs / width);
            if self.pic.slice_addr[rs] != super::picture::NOT_DECODED {
                return Err(Error::Invalid("coding tree block coded twice"));
            }
            self.ctb = rs;
            self.pic.slice_addr[rs] = self.header.slice_addr as u32;
            self.pic.slice_index[rs] = slice_index;

            let new_tile = ts == 0
                || self.layout.tile_id[rs]
                    != self.layout.tile_id[self.layout.ts_to_rs[ts - 1] as usize];
            let row_start = self.pps.wavefront && self.layout.starts_tile_column[rx];
            if new_tile || row_start {
                self.first_group = true;
                if ts != first_ts || self.header.dependent {
                    self.ctx = cabac::init_contexts(self.header.qp);
                }
            }
            if row_start && !new_tile {
                let size = 1isize << self.sps.ctb_log2;
                let (x, y) = ((rx as isize + 1) * size, (ry as isize - 1) * size);
                if self.pic.available(self.layout, rs, x, y) {
                    if let Some(saved) = &self.pic.wavefront_contexts {
                        self.ctx = **saved;
                    }
                }
            }

            self.coding_tree_unit(rx, ry)?;
            self.cabac.check()?;
            let end_of_segment = self.cabac.end_of_slice_segment();

            if self.pps.wavefront
                && (self.layout.starts_tile_column[rx] || self.layout.starts_tile_column[rx - 1])
            {
                self.pic.wavefront_contexts = Some(Box::new(self.ctx));
            }
            ts += 1;
            if end_of_segment {
                break;
            }
            let Some(&next) = self.layout.ts_to_rs.get(ts) else {
                return Err(Error::Invalid("slice runs past the picture"));
            };
            let next = next as usize;
            let next_tile = self.layout.tile_id[next] != self.layout.tile_id[rs];
            if next_tile || self.pps.wavefront && self.layout.starts_tile_column[next % width] {
                if !self.cabac.end_of_substream() {
                    return Err(Error::Invalid("missing end of substream"));
                }
                self.cabac.next_substream();
            }
        }
        self.cabac.check()?;
        Ok(Carry { contexts: self.ctx, qp: self.last_qp, next_ts: ts })
    }

    fn bin(&mut self, ctx: usize) -> bool {
        self.cabac.bin(&mut self.ctx[ctx])
    }

    fn available(&self, x: isize, y: isize) -> bool {
        self.pic.available(self.layout, self.ctb, x, y)
    }

    fn coding_tree_unit(&mut self, rx: usize, ry: usize) -> Result<()> {
        if self.header.sao_luma || self.header.sao_chroma {
            self.sao(rx, ry);
        }
        let log2 = self.sps.ctb_log2;
        self.coding_quadtree(rx << log2, ry << log2, log2, 0)
    }

    /// sao()
    fn sao(&mut self, rx: usize, ry: usize) {
        let ctb = self.ctb;
        let mergeable = |s: &Self, other: usize| {
            s.pic.slice_addr[other] == s.pic.slice_addr[ctb]
                && s.layout.tile_id[other] == s.layout.tile_id[ctb]
        };
        if rx > 0 && mergeable(self, ctb - 1) && self.bin(cabac::SAO_MERGE) {
            self.pic.sao[ctb] = self.pic.sao[ctb - 1];
            return;
        }
        let above = ctb.wrapping_sub(self.pic.width_in_ctbs);
        if ry > 0 && mergeable(self, above) && self.bin(cabac::SAO_MERGE) {
            self.pic.sao[ctb] = self.pic.sao[above];
            return;
        }
        let mut params = [Sao::default(); 3];
        for c in 0..self.sps.chroma.planes() {
            let enabled = if c == 0 { self.header.sao_luma } else { self.header.sao_chroma };
            if !enabled {
                continue;
            }
            // Cr shares the type and the edge class of Cb.
            let mut mode = if c == 2 {
                params[1].mode
            } else if !self.bin(cabac::SAO_TYPE) {
                SaoMode::Off
            } else if self.cabac.bypass() {
                SaoMode::Edge(0)
            } else {
                SaoMode::Band(0)
            };
            if mode == SaoMode::Off {
                continue;
            }
            let max = (1 << (self.sps.bit_depth(c).min(10) - 5)) - 1;
            let mut offsets = [0i16; 4];
            for o in &mut offsets {
                while *o < max && self.cabac.bypass() {
                    *o += 1;
                }
            }
            match &mut mode {
                SaoMode::Band(position) => {
                    for o in &mut offsets {
                        if *o != 0 && self.cabac.bypass() {
                            *o = -*o;
                        }
                    }
                    *position = self.cabac.bypass_bits(5) as u8;
                }
                SaoMode::Edge(class) => {
                    if c != 2 {
                        *class = self.cabac.bypass_bits(2) as u8;
                    }
                    offsets[2] = -offsets[2];
                    offsets[3] = -offsets[3];
                }
                SaoMode::Off => {}
            }
            params[c] = Sao { mode, offsets };
        }
        self.pic.sao[ctb] = params;
    }

    fn coding_quadtree(&mut self, x: usize, y: usize, log2: u32, depth: u8) -> Result<()> {
        let size = 1usize << log2;
        let (width, height) = (self.sps.width, self.sps.height);
        let can_split = log2 > self.sps.min_cb_log2;
        let split = if x + size <= width && y + size <= height && can_split {
            let deeper = |s: &Self, x: isize, y: isize| {
                s.available(x, y) && s.pic.cu_depth[s.pic.unit(x as usize, y as usize)] > depth
            };
            let (x, y) = (x as isize, y as isize);
            let inc = deeper(self, x - 1, y) as usize + deeper(self, x, y - 1) as usize;
            self.bin(cabac::SPLIT_CU + inc)
        } else {
            can_split
        };
        if let Some(delta_depth) = self.pps.cu_qp_delta_depth {
            if log2 + delta_depth.min(self.sps.ctb_log2 - 3) >= self.sps.ctb_log2 {
                self.start_quantization_group(x, y);
            }
        } else if depth == 0 {
            self.start_quantization_group(x, y);
        }
        if !split {
            return self.coding_unit(x, y, log2, depth);
        }
        let half = size / 2;
        for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
            if x + dx < width && y + dy < height {
                self.coding_quadtree(x + dx, y + dy, log2 - 1, depth + 1)?;
            }
        }
        Ok(())
    }

    /// Derives the predicted luma QP (8.6.1).
    fn start_quantization_group(&mut self, x: usize, y: usize) {
        self.qp_delta = 0;
        self.qp_delta_coded = false;
        let previous = if self.first_group { self.header.qp } else { self.last_qp };
        // The neighbours only count within the current CTB, where everything
        // that precedes in decoding order is available.
        let mask = (1usize << self.sps.ctb_log2) - 1;
        let left =
            if x & mask != 0 { self.pic.qp[self.pic.unit(x - 1, y)] as i32 } else { previous };
        let above =
            if y & mask != 0 { self.pic.qp[self.pic.unit(x, y - 1)] as i32 } else { previous };
        self.predicted_qp = (left + above + 1) >> 1;
        self.qp = self.predicted_qp;
    }

    fn coding_unit(&mut self, x: usize, y: usize, log2: u32, depth: u8) -> Result<()> {
        let size = 1usize << log2;
        let stride4 = self.pic.stride4;
        self.update_qp();
        let bypass = self.pps.transquant_bypass && self.bin(cabac::TRANSQUANT_BYPASS);
        if bypass {
            self.pic.any_keep = true;
            Picture::fill(&mut self.pic.keep, stride4, x, y, size, true);
        }
        Picture::fill(&mut self.pic.cu_depth, stride4, x, y, size, depth);
        let nxn = log2 == self.sps.min_cb_log2 && !self.bin(cabac::PART_MODE);

        let pcm = match self.sps.pcm {
            Some(pcm) if !nxn && (pcm.min_log2..=pcm.max_log2).contains(&log2) => {
                self.cabac.pcm_flag().then_some(pcm)
            }
            _ => None,
        };
        if let Some(pcm) = pcm {
            self.mark_edges(x, y, log2);
            self.pcm_samples(x, y, log2, pcm)?;
            Picture::fill(&mut self.pic.intra_mode, stride4, x, y, size, intra::DC);
            Picture::fill(&mut self.pic.decoded, stride4, x, y, size, true);
        } else {
            let cu = self.prediction_modes(x, y, log2, bypass, nxn);
            self.transform_tree(&cu, (x, y), (x, y), log2, 0, 0, [[true; 2]; 2])?;
        }
        Picture::fill(&mut self.pic.qp, stride4, x, y, size, self.qp as i8);
        self.last_qp = self.qp;
        self.first_group = false;
        Ok(())
    }

    fn pcm_samples(&mut self, x: usize, y: usize, log2: u32, pcm: Pcm) -> Result<()> {
        let (sx, sy) = self.sps.chroma.subsampling();
        let size = 1usize << log2;
        let planes = self.pic.planes.len();
        let bits: usize = (0..planes)
            .map(|c| match c {
                0 => size * size * pcm.bits_luma as usize,
                _ => (size / sx) * (size / sy) * pcm.bits_chroma as usize,
            })
            .sum();
        let raw = self.cabac.raw_bytes(bits.div_ceil(8))?;
        let mut r = super::bits::BitReader::new(raw);
        for c in 0..planes {
            let (sx, sy, bits) =
                if c == 0 { (1, 1, pcm.bits_luma) } else { (sx, sy, pcm.bits_chroma) };
            let shift = self.sps.bit_depth(c) - bits;
            let plane = &mut self.pic.planes[c];
            for row in 0..size / sy {
                let start = (y / sy + row) * plane.width + x / sx;
                for d in &mut plane.data[start..start + size / sx] {
                    *d = (r.bits(bits)? << shift) as u16;
                }
            }
        }
        if pcm.loop_filter_disabled {
            self.pic.any_keep = true;
            Picture::fill(&mut self.pic.keep, self.pic.stride4, x, y, size, true);
        }
        Ok(())
    }

    /// Reads the intra prediction modes of a coding unit (8.4.2, 8.4.3).
    fn prediction_modes(
        &mut self,
        x: usize,
        y: usize,
        log2: u32,
        bypass: bool,
        nxn: bool,
    ) -> CodingUnit {
        let parts = if nxn { 4 } else { 1 };
        let size = (1usize << log2) >> nxn as u32;
        let mut most_probable = [false; 4];
        for flag in &mut most_probable[..parts] {
            *flag = self.bin(cabac::PREV_INTRA_LUMA_PRED);
        }
        let mut luma_modes = [intra::DC; 4];
        for i in 0..parts {
            let (px, py) = (x + (i & 1) * size, y + (i >> 1) * size);
            let mut candidates = self.candidate_modes(px, py, x, y);
            let mode = if most_probable[i] {
                let index = if self.cabac.bypass() { 1 + self.cabac.bypass() as usize } else { 0 };
                candidates[index]
            } else {
                let mut mode = self.cabac.bypass_bits(5) as u8;
                candidates.sort_unstable();
                for c in candidates {
                    mode += (mode >= c) as u8;
                }
                mode
            };
            luma_modes[i] = mode;
            Picture::fill(&mut self.pic.intra_mode, self.pic.stride4, px, py, size, mode);
        }
        let mut chroma_modes = [intra::DC; 4];
        let chroma_parts = match self.sps.chroma {
            ChromaFormat::Monochrome => 0,
            ChromaFormat::Yuv444 => parts,
            _ => 1,
        };
        for i in 0..chroma_parts {
            let luma = luma_modes[i];
            let mut mode = luma;
            if self.bin(cabac::INTRA_CHROMA_PRED_MODE) {
                let index = self.cabac.bypass_bits(2) as usize;
                mode = [intra::PLANAR, intra::VERTICAL, intra::HORIZONTAL, intra::DC][index];
                if mode == luma {
                    mode = 34;
                }
            }
            if self.sps.chroma == ChromaFormat::Yuv422 {
                mode = MODE_422[mode as usize];
            }
            chroma_modes[i] = mode;
        }
        for i in chroma_parts.max(1)..4 {
            chroma_modes[i] = chroma_modes[0];
        }
        for i in parts..4 {
            luma_modes[i] = luma_modes[0];
        }
        CodingUnit { bypass, nxn, luma_modes, chroma_modes }
    }

    /// The three most probable modes of a prediction block at (`x`, `y`) in
    /// the coding unit at (`cu_x`, `cu_y`).
    fn candidate_modes(&self, x: usize, y: usize, cu_x: usize, cu_y: usize) -> [u8; 3] {
        // Blocks of the current unit are not marked as decoded yet.
        let left = if x > cu_x || self.available(x as isize - 1, y as isize) {
            self.pic.intra_mode[self.pic.unit(x - 1, y)]
        } else {
            intra::DC
        };
        let in_ctb = y & ((1 << self.sps.ctb_log2) - 1) != 0;
        let above = if in_ctb && (y > cu_y || self.available(x as isize, y as isize - 1)) {
            self.pic.intra_mode[self.pic.unit(x, y - 1)]
        } else {
            intra::DC
        };
        if left != above {
            let third = [intra::PLANAR, intra::DC, intra::VERTICAL]
                .into_iter()
                .find(|m| *m != left && *m != above)
                .unwrap_or(intra::VERTICAL);
            [left, above, third]
        } else if left < 2 {
            [intra::PLANAR, intra::DC, intra::VERTICAL]
        } else {
            [left, 2 + (left + 29) % 32, 2 + (left - 1) % 32]
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_tree(
        &mut self,
        cu: &CodingUnit,
        (x, y): (usize, usize),
        base: (usize, usize),
        log2: u32,
        depth: u32,
        index: usize,
        parent_cbf: ChromaCbf,
    ) -> Result<()> {
        let sps = self.sps;
        let forced = log2 > sps.max_tb_log2 || (cu.nxn && depth == 0);
        let split = if !forced
            && log2 > sps.min_tb_log2
            && depth < sps.max_transform_depth_intra + cu.nxn as u32
        {
            self.bin(cabac::SPLIT_TRANSFORM + 5 - log2 as usize)
        } else {
            forced
        };
        let mut cbf = [[false; 2]; 2];
        let format = sps.chroma;
        if format == ChromaFormat::Yuv444 || (format != ChromaFormat::Monochrome && log2 > 2) {
            for c in 0..2 {
                if parent_cbf[c][0] || parent_cbf[c][1] {
                    cbf[c][0] = self.bin(cabac::CBF_CHROMA + depth as usize);
                    if format == ChromaFormat::Yuv422 && (!split || log2 == 3) {
                        cbf[c][1] = self.bin(cabac::CBF_CHROMA + depth as usize);
                    }
                }
            }
        } else if format != ChromaFormat::Monochrome {
            // 4x4 luma blocks share the chroma blocks of their parent.
            cbf = parent_cbf;
        }
        if split {
            let half = 1usize << (log2 - 1);
            for (i, (dx, dy)) in [(0, 0), (half, 0), (0, half), (half, half)].iter().enumerate() {
                self.transform_tree(cu, (x + dx, y + dy), (x, y), log2 - 1, depth + 1, i, cbf)?;
            }
            return Ok(());
        }
        let cbf_luma = self.bin(cabac::CBF_LUMA + (depth == 0) as usize);
        // Index of the prediction block this transform block lies in.
        let part = if cu.nxn {
            let half = 1usize << (sps.min_cb_log2 - 1);
            ((x & half != 0) as usize) | ((y & half != 0) as usize) << 1
        } else {
            0
        };
        self.transform_unit(cu, (x, y), base, log2, index, part, cbf_luma, cbf)
    }

    #[allow(clippy::too_many_arguments)]
    fn transform_unit(
        &mut self,
        cu: &CodingUnit,
        (x, y): (usize, usize),
        (base_x, base_y): (usize, usize),
        log2: u32,
        index: usize,
        part: usize,
        cbf_luma: bool,
        cbf: ChromaCbf,
    ) -> Result<()> {
        let any_chroma = cbf.iter().flatten().any(|&f| f);
        if self.pps.cu_qp_delta_depth.is_some() && !self.qp_delta_coded && (cbf_luma || any_chroma)
        {
            self.cu_qp_delta()?;
        }
        self.mark_edges(x, y, log2);
        self.block(cu, 0, x, y, log2, cu.luma_modes[part], cbf_luma)?;
        Picture::fill(&mut self.pic.decoded, self.pic.stride4, x, y, 1 << log2, true);

        let format = self.sps.chroma;
        if format == ChromaFormat::Monochrome {
            return Ok(());
        }
        let (sx, sy) = format.subsampling();
        let (x, y, log2) = if format == ChromaFormat::Yuv444 {
            (x, y, log2)
        } else if log2 > 2 {
            (x, y, log2 - 1)
        } else if index == 3 {
            (base_x, base_y, 2)
        } else {
            return Ok(());
        };
        let mode = cu.chroma_modes[if format == ChromaFormat::Yuv444 { part } else { 0 }];
        for c in 0..2 {
            let blocks = if format == ChromaFormat::Yuv422 { 2 } else { 1 };
            for (i, &cbf) in cbf[c][..blocks].iter().enumerate() {
                self.block(cu, c + 1, x / sx, y / sy + (i << log2), log2, mode, cbf)?;
            }
        }
        Ok(())
    }

    fn cu_qp_delta(&mut self) -> Result<()> {
        let mut value = 0;
        while value < 5 && self.bin(cabac::CU_QP_DELTA_ABS + (value > 0) as usize) {
            value += 1;
        }
        if value == 5 {
            let mut k = 0;
            while self.cabac.bypass() {
                value += 1 << k;
                k += 1;
                if k > 7 {
                    return Err(Error::Invalid("QP delta"));
                }
            }
            value += self.cabac.bypass_bits(k) as i32;
        }
        if value != 0 && self.cabac.bypass() {
            value = -value;
        }
        let half_range = 26 + 3 * (self.sps.bit_depth_luma as i32 - 8);
        if value < -half_range || value >= half_range {
            return Err(Error::Invalid("QP delta"));
        }
        self.qp_delta = value;
        self.qp_delta_coded = true;
        self.update_qp();
        Ok(())
    }

    fn update_qp(&mut self) {
        let offset = 6 * (self.sps.bit_depth_luma as i32 - 8);
        self.qp =
            (self.predicted_qp + self.qp_delta + 52 + 2 * offset).rem_euclid(52 + offset) - offset;
    }

    /// QP of a component including its bit depth offset (8.6.1).
    fn component_qp(&self, c: usize) -> i32 {
        let offset = 6 * (self.sps.bit_depth(c) as i32 - 8);
        let component_offset = match c {
            0 => return self.qp + offset,
            1 => self.pps.cb_qp_offset + self.header.cb_qp_offset,
            _ => self.pps.cr_qp_offset + self.header.cr_qp_offset,
        };
        let index = (self.qp + component_offset).clamp(-offset, 57);
        chroma_qp(self.sps.chroma, index) + offset
    }

    /// Records the left and top edge of a block for deblocking (8.7.2.3).
    fn mark_edges(&mut self, x: usize, y: usize, log2: u32) {
        if self.header.deblocking_disabled {
            return;
        }
        let units = 1usize << (log2 - 2);
        let filtered = |s: &Self, nx: usize, ny: usize| {
            let other = s.pic.ctb(nx, ny);
            other == s.ctb
                || ((s.header.loop_filter_across_slices
                    || s.pic.slice_addr[other] == s.header.slice_addr as u32)
                    && (s.pps.loop_filter_across_tiles
                        || s.layout.tile_id[other] == s.layout.tile_id[s.ctb]))
        };
        let unit = self.pic.unit(x, y);
        if x > 0 && x % 8 == 0 && filtered(self, x - 1, y) {
            for i in 0..units {
                self.pic.edge_left[unit + i * self.pic.stride4] = true;
            }
        }
        if y > 0 && y % 8 == 0 && filtered(self, x, y - 1) {
            self.pic.edge_top[unit..unit + units].fill(true);
        }
    }

    /// Predicts one transform block and adds its residual. Coordinates are
    /// in samples of component `c`.
    #[allow(clippy::too_many_arguments)]
    fn block(
        &mut self,
        cu: &CodingUnit,
        c: usize,
        x: usize,
        y: usize,
        log2: u32,
        mode: u8,
        coded: bool,
    ) -> Result<()> {
        let size = 1usize << log2;
        let is_luma = c == 0;
        let full_resolution = is_luma || self.sps.chroma == ChromaFormat::Yuv444;
        let bit_depth = self.sps.bit_depth(c);

        let mut neighbours = [0u16; intra::MAX_NEIGHBOURS];
        self.gather_neighbours(c, x, y, size, &mut neighbours);
        let info = BlockInfo {
            log2_size: log2,
            mode,
            bit_depth,
            is_luma,
            smoothing: full_resolution,
            strong_smoothing: self.sps.strong_intra_smoothing,
        };
        let stride = self.pic.planes[c].width;
        let start = y * stride + x;
        intra::predict(&info, &mut neighbours, &mut self.pic.planes[c].data[start..], stride);
        if !coded {
            return Ok(());
        }

        let scaling = self
            .sps
            .scaling
            .as_ref()
            .map(|list| self.pps.scaling.as_ref().unwrap_or(list).factors(log2, c));
        let params = ResidualParams {
            log2_size: log2,
            is_luma,
            scan: residual::scan_index(log2, full_resolution, mode),
            sign_data_hiding: self.pps.sign_data_hiding,
            transform_skip_enabled: self.pps.transform_skip,
            bypass: cu.bypass,
            qp: self.component_qp(c),
            bit_depth,
            scaling,
        };
        let coeffs = &mut self.coeffs[..size * size];
        let result = residual::decode(&mut self.cabac, &mut self.ctx, &params, coeffs)?;
        if !cu.bypass {
            if result.transform_skip {
                transform::transform_skip(coeffs, bit_depth);
            } else if is_luma && log2 == 2 {
                transform::inverse_dst(coeffs, bit_depth);
            } else {
                transform::inverse_dct(coeffs, log2, bit_depth, result.columns, result.rows);
            }
        }
        let max = (1i16 << bit_depth) - 1;
        let data = &mut self.pic.planes[c].data[start..];
        for (row, residual) in coeffs.chunks_exact(size).enumerate() {
            for (d, &r) in data[row * stride..][..size].iter_mut().zip(residual) {
                *d = (*d as i16).saturating_add(r).clamp(0, max) as u16;
            }
        }
        coeffs.fill(0);
        Ok(())
    }

    /// Collects the neighbouring samples of a block in the order that
    /// `intra::predict` expects and substitutes missing ones (8.4.4.2.2).
    fn gather_neighbours(
        &self,
        c: usize,
        x: usize,
        y: usize,
        size: usize,
        out: &mut [u16; intra::MAX_NEIGHBOURS],
    ) {
        let (sx, sy) = if c == 0 { (1, 1) } else { self.sps.chroma.subsampling() };
        let plane = &self.pic.planes[c];
        let (data, stride) = (&plane.data[..], plane.width);
        let corner = 2 * size;
        let end = 4 * size + 1;
        // Samples of this component that one 4x4 luma unit covers.
        let (step_x, step_y) = (4 / sx, 4 / sy);
        let available = |dx: isize, dy: isize| {
            self.available(
                (x * sx) as isize + dx * sx as isize,
                (y * sy) as isize + dy * sy as isize,
            )
        };

        // Either all samples next to the block are available or none. What
        // follows them below and to the right may end early, but once a unit
        // is missing so are the ones after it.
        let extent = size as isize;
        let left = available(-1, 0);
        let below =
            (0..size / step_y).take_while(|&i| available(-1, extent + (i * step_y) as isize));
        let below = below.count() * step_y;
        let above = available(0, -1);
        let right =
            (0..size / step_x).take_while(|&i| available(extent + (i * step_x) as isize, -1));
        let right = right.count() * step_x;

        let column = |out: &mut [u16], top: usize| {
            let samples = data[top * stride + x - 1..].iter().step_by(stride);
            for (d, &v) in out.iter_mut().rev().zip(samples) {
                *d = v;
            }
        };
        if below > 0 {
            column(&mut out[size - below..size], y + size);
        }
        if left {
            column(&mut out[size..corner], y);
        }
        if available(-1, -1) {
            out[corner] = data[(y - 1) * stride + x - 1];
        } else if !left && below == 0 && !above && right == 0 {
            out[..end].fill(1 << (self.sps.bit_depth(c) - 1));
            return;
        } else if left {
            out[corner] = out[corner - 1];
        } else if below > 0 {
            out[corner] = out[size - 1];
        } else {
            let first = if above { 0 } else { size };
            out[corner] = data[(y - 1) * stride + x + first];
        }
        // Gaps take the value of the sample before them, or of the first one
        // that exists if there is none before.
        if !left {
            let v = if below > 0 { out[size - 1] } else { out[corner] };
            out[size..corner].fill(v);
        }
        let v = out[size - below];
        out[..size - below].fill(v);
        let row = &mut out[corner..end];
        if above {
            row[1..=size].copy_from_slice(&data[(y - 1) * stride + x..][..size]);
        } else {
            let v = row[0];
            row[1..=size].fill(v);
        }
        if right > 0 {
            row[size + 1..][..right].copy_from_slice(&data[(y - 1) * stride + x + size..][..right]);
        }
        let v = row[size + right];
        row[size + right + 1..].fill(v);
    }
}
