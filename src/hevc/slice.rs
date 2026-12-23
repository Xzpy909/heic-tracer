//! Slice segment headers (H.265 7.3.6).

use super::bits::BitReader;
use super::params::{parse_ref_pic_set, Pps, Sps};
use crate::error::{Error, Result};

#[derive(Clone)]
pub(crate) struct SliceHeader {
    /// Address in raster scan of the first CTB of the slice segment.
    pub segment_addr: usize,
    pub dependent: bool,
    /// Address of the first CTB of the slice, which identifies the slice.
    pub slice_addr: usize,
    pub qp: i32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub sao_luma: bool,
    pub sao_chroma: bool,
    pub deblocking_disabled: bool,
    pub beta_offset: i32,
    pub tc_offset: i32,
    pub loop_filter_across_slices: bool,
    /// Where the slice data starts, as an offset into the unescaped payload.
    pub data_offset: usize,
}

/// Reads the leading fields that are needed to find the PPS.
pub(crate) fn peek_pps_id(nal_type: u8, data: &[u8]) -> Result<(bool, u32)> {
    let r = &mut BitReader::new(data);
    let first = r.flag()?;
    if (16..=23).contains(&nal_type) {
        r.skip(1)?;
    }
    Ok((first, r.ue_max(63, "PPS id")?))
}

impl SliceHeader {
    /// `previous` is the header of the preceding slice segment of the picture.
    pub fn parse(
        nal_type: u8,
        data: &[u8],
        sps: &Sps,
        pps: &Pps,
        previous: Option<&SliceHeader>,
    ) -> Result<SliceHeader> {
        let r = &mut BitReader::new(data);
        let first = r.flag()?;
        if (16..=23).contains(&nal_type) {
            r.skip(1)?;
        }
        r.ue()?;
        let mut dependent = false;
        let mut segment_addr = 0;
        if !first {
            if pps.dependent_slices {
                dependent = r.flag()?;
            }
            let ctbs = sps.width_in_ctbs() * sps.height_in_ctbs();
            segment_addr = r.bits(ctbs.next_power_of_two().trailing_zeros())? as usize;
            if segment_addr == 0 || segment_addr >= ctbs {
                return Err(Error::Invalid("slice address"));
            }
        }
        let mut header = if dependent {
            let previous = previous.ok_or(Error::Invalid("dependent slice without a slice"))?;
            SliceHeader { segment_addr, dependent, ..previous.clone() }
        } else {
            Self::parse_independent(r, nal_type, segment_addr, sps, pps)?
        };
        if pps.tiles.is_some() || pps.wavefront {
            // Substreams follow each other without gaps, so sequential
            // decoding does not need the entry points.
            let count = r.ue_max(1 << 20, "entry point count")? as usize;
            if count > 0 {
                let bits = r.ue_max(31, "entry point size")? as usize + 1;
                r.skip(count * bits)?;
            }
        }
        if pps.slice_header_extension {
            let len = r.ue_max(256, "slice header extension")?;
            r.skip(len as usize * 8)?;
        }
        header.data_offset = r.byte_alignment()?;
        Ok(header)
    }

    fn parse_independent(
        r: &mut BitReader,
        nal_type: u8,
        segment_addr: usize,
        sps: &Sps,
        pps: &Pps,
    ) -> Result<SliceHeader> {
        r.skip(pps.extra_slice_header_bits as usize)?;
        if r.ue_max(2, "slice type")? != 2 {
            return Err(Error::Unsupported("inter prediction"));
        }
        if pps.output_flag_present {
            r.skip(1)?;
        }
        let idr = nal_type == 19 || nal_type == 20;
        if !idr {
            r.skip(sps.poc_lsb_bits as usize)?;
            let sets = &sps.short_term_ref_sets;
            if !r.flag()? {
                parse_ref_pic_set(r, sets.len() as u32, sets, true)?;
            } else if sets.len() > 1 {
                r.skip(sets.len().next_power_of_two().trailing_zeros() as usize)?;
            }
            if let Some(candidates) = sps.long_term_refs {
                let from_sps =
                    if candidates > 0 { r.ue_max(32, "long-term reference count")? } else { 0 };
                let explicit = r.ue_max(32, "long-term reference count")?;
                for i in 0..from_sps + explicit {
                    if i < from_sps {
                        r.skip(candidates.next_power_of_two().trailing_zeros() as usize)?;
                    } else {
                        r.skip(sps.poc_lsb_bits as usize + 1)?;
                    }
                    if r.flag()? {
                        r.ue()?;
                    }
                }
            }
            if sps.temporal_mvp {
                r.skip(1)?;
            }
        }
        let has_chroma = sps.chroma.planes() > 1;
        let mut sao_luma = false;
        let mut sao_chroma = false;
        if sps.sao {
            sao_luma = r.flag()?;
            sao_chroma = has_chroma && r.flag()?;
        }
        let qp = pps.init_qp + r.se_range(-128, 128, "slice QP")?;
        if qp < -6 * (sps.bit_depth_luma as i32 - 8) || qp > 51 {
            return Err(Error::Invalid("slice QP"));
        }
        let mut cb_qp_offset = 0;
        let mut cr_qp_offset = 0;
        if pps.slice_chroma_qp_offsets {
            cb_qp_offset = r.se_range(-12, 12, "chroma QP offset")?;
            cr_qp_offset = r.se_range(-12, 12, "chroma QP offset")?;
        }
        let mut deblocking_disabled = pps.deblocking_disabled;
        let mut beta_offset = pps.beta_offset;
        let mut tc_offset = pps.tc_offset;
        if pps.deblocking_override && r.flag()? {
            deblocking_disabled = r.flag()?;
            if !deblocking_disabled {
                beta_offset = 2 * r.se_range(-6, 6, "deblocking offset")?;
                tc_offset = 2 * r.se_range(-6, 6, "deblocking offset")?;
            }
        }
        let mut loop_filter_across_slices = pps.loop_filter_across_slices;
        if loop_filter_across_slices && (sao_luma || sao_chroma || !deblocking_disabled) {
            loop_filter_across_slices = r.flag()?;
        }
        Ok(SliceHeader {
            segment_addr,
            dependent: false,
            slice_addr: segment_addr,
            qp,
            cb_qp_offset,
            cr_qp_offset,
            sao_luma,
            sao_chroma,
            deblocking_disabled,
            beta_offset,
            tc_offset,
            loop_filter_across_slices,
            data_offset: 0,
        })
    }
}
