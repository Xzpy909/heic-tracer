//! Converts a HEIC file to PPM (or PAM if it has an alpha channel).
//!
//! `cargo run --release --example heic2ppm -- photo.heic photo.ppm [--8bit] [--nearest]`

use heic_tracer::{Options, Pixels, Upsampling};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [input, output, flags @ ..] = &args[..] else {
        return Err("usage: heic2ppm <input.heic> <output.ppm> [--8bit] [--nearest]".into());
    };
    let mut options = Options::default();
    options.eight_bit = flags.iter().any(|f| f == "--8bit");
    if flags.iter().any(|f| f == "--nearest") {
        options.upsampling = Upsampling::Nearest;
    }
    let start = std::time::Instant::now();
    let image = heic_tracer::decode_with(&std::fs::read(input)?, &options)?;
    eprintln!(
        "{}x{}, {} channels, {} bits, {:.0?}",
        image.width,
        image.height,
        image.channels,
        image.bit_depth,
        start.elapsed()
    );
    let (width, height, max) = (image.width, image.height, (1u32 << image.bit_depth) - 1);
    let mut out = if image.channels == 4 {
        format!(
            "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL {max}\n\
             TUPLTYPE RGB_ALPHA\nENDHDR\n"
        )
    } else {
        format!("P6\n{width} {height}\n{max}\n")
    }
    .into_bytes();
    match image.pixels {
        Pixels::U8(data) => out.extend(data),
        Pixels::U16(data) => out.extend(data.iter().flat_map(|v| v.to_be_bytes())),
    }
    std::fs::write(output, out)?;
    Ok(())
}
