//! HEIC still image decoder in pure Rust, without dependencies or unsafe code.
//!
//! ```no_run
//! let file = std::fs::read("photo.heic").unwrap();
//! let image = heic_tracer::decode(&file)?;
//! println!("{} x {}, {} channels", image.width, image.height, image.channels);
//! # Ok::<(), heic_tracer::Error>(())
//! ```
//!
//! [`decode`] returns the primary image of the file as interleaved RGB, or
//! RGBA if it has an alpha plane, with rotation, mirroring and cropping
//! applied. The HEVC decoder underneath is available as [`hevc`].

mod color;
mod error;
mod heif;
pub mod hevc;
mod parallel;

pub use color::{ColorInfo, Upsampling};
pub use error::{Error, Result};

/// Settings for [`decode_with`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Options {
    /// Largest number of pixels to accept, by default 2^28 (268 megapixels).
    ///
    /// The size stands in the file header, so a tiny damaged file can ask for
    /// a lot of memory. Decoding takes about 10 bytes per pixel.
    pub max_pixels: usize,
    /// Convert images with more than 8 bits per sample to 8 bits.
    pub eight_bit: bool,
    /// Apply rotation, mirroring and cropping. On by default.
    pub apply_transforms: bool,
    /// How to scale up the chroma planes.
    pub upsampling: Upsampling,
    /// Largest number of threads to use, by default one per CPU core. Use 1
    /// if the program already decodes several files at once. The result does
    /// not depend on it.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            max_pixels: 1 << 28,
            eight_bit: false,
            apply_transforms: true,
            upsampling: Upsampling::default(),
            threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        }
    }
}

/// Samples of an [`Image`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pixels {
    /// 8 bits per sample.
    U8(Vec<u8>),
    /// More than 8 bits per sample. The largest value is `(1 << bit_depth) - 1`.
    U16(Vec<u16>),
}

/// A decoded image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// 3 for RGB, 4 for RGBA.
    pub channels: u32,
    /// Bits per sample.
    pub bit_depth: u32,
    /// Interleaved samples, row by row without padding.
    pub pixels: Pixels,
    /// Whether the colour channels are already multiplied by alpha.
    pub premultiplied_alpha: bool,
    /// Colour space of the image. The pixels are RGB in these primaries and
    /// with this transfer function; no colour management is applied.
    pub color: ColorInfo,
    /// ICC profile. If present, it takes precedence over `color`.
    pub icc_profile: Option<Vec<u8>>,
}

/// Properties of an image that are known without decoding it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageInfo {
    /// Width in pixels after rotation and cropping.
    pub width: u32,
    /// Height in pixels after rotation and cropping.
    pub height: u32,
    /// Bits per sample.
    pub bit_depth: u32,
    /// Whether decoding will give an alpha channel.
    pub has_alpha: bool,
    /// Colour description from the container, if it has one.
    pub color: Option<ColorInfo>,
    /// ICC profile, if the file has one.
    pub icc_profile: Option<Vec<u8>>,
}

/// Decodes the primary image of a HEIC file.
pub fn decode(file: &[u8]) -> Result<Image> {
    decode_with(file, &Options::default())
}

/// Decodes the primary image of a HEIC file with other than the default options.
pub fn decode_with(file: &[u8], options: &Options) -> Result<Image> {
    heif::decode(file, options)
}

/// Reads the size and other properties of the primary image without decoding it.
pub fn read_info(file: &[u8]) -> Result<ImageInfo> {
    heif::read_info(file)
}

/// Reads the Exif data of the primary image, if the file has any.
///
/// The result starts with the TIFF header (`II` or `MM`), as Exif parsers
/// expect it. Do not apply its orientation tag to a decoded image: HEIC files
/// store rotation separately, and [`decode`] has already applied it.
pub fn read_exif(file: &[u8]) -> Result<Option<Vec<u8>>> {
    heif::read_exif(file)
}
