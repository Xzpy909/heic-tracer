<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/heic-tracer-logo-dark.svg">
    <img src="assets/heic-tracer-logo-light.svg" alt="heic-tracer" width="480">
  </picture>
</p>

# heic-tracer

HEIC still image decoder in pure Rust. No dependencies, no unsafe code.

```rust
let file = std::fs::read("photo.heic")?;
let image = heic_tracer::decode(&file)?;
// image.width, image.height, image.channels, image.pixels
```

`decode` returns the primary image as interleaved RGB (RGBA if it has an alpha
plane). `decode_with` takes options: 8-bit output, a pixel limit, chroma
upsampling, the number of threads, and whether to apply rotation and cropping.
`read_info` reads the size and other properties without decoding, `read_exif`
returns the Exif data.

To try it on a file:

    cargo run --release --example heic2ppm -- photo.heic photo.ppm

## What works

| Area | Supported |
| --- | --- |
| Container | single images, tiled images (`grid`), overlay images (`iovl`), identity images (`iden`), alpha planes, Exif data |
| Transformations | rotation, mirroring, cropping |
| Colour | BT.601, BT.709, BT.2020 and Display P3 matrices, full and limited range; ICC profiles are handed out, not applied |
| HEVC | all intra tools of the Main, Main 10 and Main Still Picture profiles, also with 12 bits and with 4:0:0, 4:2:2 and 4:4:4 chroma |

Not supported, and reported as `Error::Unsupported`: image sequences, other codecs
in HEIF such as AV1, the additional coding tools of the HEVC range and screen
content extensions, and inter prediction. PQ and HLG images come out with their
transfer function untouched. HDR gain maps are ignored, so such photos come out
as their standard version.

HEIC files store rotation outside of the Exif data and `decode` applies it, so
the orientation tag in the Exif data must be ignored.

## Speed

Photos from phones consist of tiles, which are decoded on all CPU cores unless
`Options::threads` says otherwise. A 12 megapixel photo takes 0.2 to 0.7 seconds
on one core of a 2.1 GHz server, about as long as with libheif, and a third of
that on four cores.

## The HEVC decoder

`heic_tracer::hevc` knows nothing about files and can be used alone. It takes
NAL units and returns planes of samples.

## Tests

`cargo test` compares decoded samples with the output of libheif, FFmpeg and
libde265, and feeds damaged files to the decoder. `FUZZ_ROUNDS=5000 cargo test
--release damaged` runs more of the latter. Encoders use only part of HEVC, so
`src/hevc/stress.rs` also generates random streams with tiles, PCM blocks,
dependent slices and so on. `tests/tools/make_samples.py` documents how the
files in `tests/data` were made.

## Origin

Implements ITU-T H.265 (HEVC), ISO/IEC 23008-12 (HEIF) and ISO/IEC 14496-12.
Claude wrote it from its knowledge of these specifications, without the
documents at hand, and corrected it by comparing results with other decoders.
No source code of other decoders was opened or copied. The section numbers in
comments have not been checked against the documents.

HEVC is covered by patents in some countries. The licenses below do not grant
rights to patents of third parties.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.

Copyright 2026 xzpy. [NOTICE](NOTICE) has the credits.
