//! Decodes the first picture of a raw HEVC stream to planar samples, for
//! comparison with other decoders.
//!
//! `cargo run --release --example hevc2yuv -- input.hevc output.yuv`
//!
//! Samples are written as 8 bits, or as 16 bits little endian above that.

use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let (Some(input), Some(output)) = (args.next(), args.next()) else {
        return Err("usage: hevc2yuv <input.hevc> <output.yuv>".into());
    };
    let frame = heic_tracer::hevc::decode_annex_b(&std::fs::read(input)?, 1 << 28)?;
    let mut out = Vec::new();
    for (c, plane) in frame.planes.iter().enumerate() {
        let depth = if c == 0 { frame.bit_depth_luma } else { frame.bit_depth_chroma };
        if depth > 8 {
            out.extend(plane.data.iter().flat_map(|v| v.to_le_bytes()));
        } else {
            out.extend(plane.data.iter().map(|&v| v as u8));
        }
    }
    std::fs::write(output, out)?;
    Ok(())
}
