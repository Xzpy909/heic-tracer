//! Deblocking filter (H.265 8.7.2). All blocks are intra coded, so every
//! filtered edge has boundary strength 2.

use super::ctu::chroma_qp;
use super::params::{Pps, Sps};
use super::picture::Picture;

#[rustfmt::skip]
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56,
    58, 60, 62, 64,
];

#[rustfmt::skip]
const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

pub(crate) fn filter(pic: &mut Picture, sps: &Sps, pps: &Pps) {
    if pic.slices.iter().all(|s| s.deblocking_disabled) {
        return;
    }
    // The planes are taken out so that the block data stays readable.
    let mut planes = std::mem::take(&mut pic.planes);
    for (c, plane) in planes.iter_mut().enumerate() {
        for vertical in [true, false] {
            filter_edges(pic, sps, pps, c, vertical, &mut plane.data, plane.width);
        }
    }
    pic.planes = planes;
}

fn filter_edges(
    pic: &Picture,
    sps: &Sps,
    pps: &Pps,
    c: usize,
    vertical: bool,
    data: &mut [u16],
    stride: usize,
) {
    let (sx, sy) = if c == 0 { (1, 1) } else { sps.chroma.subsampling() };
    let bit_depth = sps.bit_depth(c);
    let scale = 1i32 << (bit_depth - 8);
    let max = (1i32 << bit_depth) - 1;
    let edges = if vertical { &pic.edge_left } else { &pic.edge_top };
    // Edges lie on a grid of 8 samples of the component.
    let (grid_x, grid_y) = if vertical { (2 * sx, 1) } else { (1, 2 * sy) };
    let (across, along) = if vertical { (1, stride) } else { (stride, 1) };
    let lines = if vertical { 4 / sy } else { 4 / sx };

    for uy in (0..pic.height4).step_by(grid_y) {
        for ux in (0..pic.stride4).step_by(grid_x) {
            let q_unit = uy * pic.stride4 + ux;
            if !edges[q_unit] {
                continue;
            }
            let p_unit = if vertical { q_unit - 1 } else { q_unit - pic.stride4 };
            let qp = (pic.qp[q_unit] as i32 + pic.qp[p_unit] as i32 + 1) >> 1;
            let slice = pic.slice_at(ux * 4, uy * 4);
            let keep = [pic.keep[p_unit], pic.keep[q_unit]];
            let start = (uy * 4 / sy) * stride + ux * 4 / sx;
            if c == 0 {
                let beta = BETA[(qp + slice.beta_offset).clamp(0, 51) as usize] as i32 * scale;
                let tc = TC[(qp + 2 + slice.tc_offset).clamp(0, 53) as usize] as i32 * scale;
                luma_edge(data, start, across, along, beta, tc, max, keep);
            } else {
                let offset = if c == 1 { pps.cb_qp_offset } else { pps.cr_qp_offset };
                let qp = chroma_qp(sps.chroma, qp + offset);
                let tc = TC[(qp + 2 + slice.tc_offset).clamp(0, 53) as usize] as i32 * scale;
                for line in 0..lines {
                    chroma_line(data, start + line * along, across, tc, max, keep);
                }
            }
        }
    }
}

/// Filters four lines across a luma edge. `start` is the first sample of the
/// Q side; `across` leads away from the edge and `along` follows it.
#[allow(clippy::too_many_arguments)]
fn luma_edge(
    data: &mut [u16],
    start: usize,
    across: usize,
    along: usize,
    beta: i32,
    tc: i32,
    max: i32,
    keep: [bool; 2],
) {
    // Samples by line, from p3 over p0 and q0 to q3.
    let mut samples = [[0u16; 8]; 4];
    let vertical = across == 1;
    let data = &mut data[start - 4 * across..];
    if vertical {
        for (line, samples) in samples.iter_mut().enumerate() {
            samples.copy_from_slice(&data[line * along..][..8]);
        }
    } else {
        for i in 0..8 {
            let row = &data[i * across..][..4];
            (0..4).for_each(|line| samples[line][i] = row[line]);
        }
    }
    let bend = |a: i32, b: i32, c: i32| (a - 2 * b + c).abs();
    let bends = |s: &[i32; 8]| (bend(s[1], s[2], s[3]), bend(s[6], s[5], s[4]));

    let (line0, line3) = (samples[0].map(i32::from), samples[3].map(i32::from));
    let ((dp0, dq0), (dp3, dq3)) = (bends(&line0), bends(&line3));
    if dp0 + dq0 + dp3 + dq3 >= beta {
        return;
    }
    let is_strong = |s: &[i32; 8], d: i32| {
        2 * d < beta >> 2
            && (s[0] - s[3]).abs() + (s[4] - s[7]).abs() < beta >> 3
            && (s[3] - s[4]).abs() < (5 * tc + 1) >> 1
    };
    let strong = is_strong(&line0, dp0 + dq0) && is_strong(&line3, dp3 + dq3);
    let side_threshold = (beta + (beta >> 1)) >> 3;
    let modify_p1 = dp0 + dp3 < side_threshold;
    let modify_q1 = dq0 + dq3 < side_threshold;

    for samples in &mut samples {
        let [p3, p2, p1, p0, q0, q1, q2, q3] = samples.map(i32::from);
        // New values from p2 to q2.
        let mut new = [p2, p1, p0, q0, q1, q2];
        if strong {
            let limit = |v: i32, old: i32| v.clamp(old - 2 * tc, old + 2 * tc);
            new = [
                limit((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3, p2),
                limit((p2 + p1 + p0 + q0 + 2) >> 2, p1),
                limit((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3, p0),
                limit((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3, q0),
                limit((p0 + q0 + q1 + q2 + 2) >> 2, q1),
                limit((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3, q2),
            ];
        } else {
            let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() >= tc * 10 {
                continue;
            }
            let delta = delta.clamp(-tc, tc);
            let half = tc >> 1;
            if modify_p1 {
                let d = ((((p2 + p0 + 1) >> 1) - p1 + delta) >> 1).clamp(-half, half);
                new[1] = (p1 + d).clamp(0, max);
            }
            new[2] = (p0 + delta).clamp(0, max);
            new[3] = (q0 - delta).clamp(0, max);
            if modify_q1 {
                let d = ((((q2 + q0 + 1) >> 1) - q1 - delta) >> 1).clamp(-half, half);
                new[4] = (q1 + d).clamp(0, max);
            }
        }
        let new = new.map(|v| v as u16);
        if !keep[0] {
            samples[1..4].copy_from_slice(&new[..3]);
        }
        if !keep[1] {
            samples[4..7].copy_from_slice(&new[3..]);
        }
    }
    if vertical {
        for (line, samples) in samples.iter().enumerate() {
            data[line * along..][..8].copy_from_slice(samples);
        }
    } else {
        for i in 1..7 {
            let row = &mut data[i * across..][..4];
            (0..4).for_each(|line| row[line] = samples[line][i]);
        }
    }
}

fn chroma_line(data: &mut [u16], at: usize, across: usize, tc: i32, max: i32, keep: [bool; 2]) {
    let p1 = data[at - 2 * across] as i32;
    let p0 = data[at - across] as i32;
    let q0 = data[at] as i32;
    let q1 = data[at + across] as i32;
    let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
    if !keep[0] {
        data[at - across] = (p0 + delta).clamp(0, max) as u16;
    }
    if !keep[1] {
        data[at] = (q0 - delta).clamp(0, max) as u16;
    }
}
