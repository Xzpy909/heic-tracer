//! Compares decoded samples with the output of other decoders and feeds
//! damaged files to the decoder. See `tools/make_samples.py` for the origin
//! of the files.

use heic_tracer::hevc::{decode_annex_b, Frame};
use heic_tracer::{decode, decode_with, read_exif, read_info, Error, Options, Pixels, Upsampling};
use std::path::{Path, PathBuf};

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn files(dir: &str, extension: &str) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<_> = std::fs::read_dir(data(dir))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == extension))
        .map(|path| {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read(path).unwrap())
        })
        .collect();
    files.sort();
    assert!(!files.is_empty());
    files
}

/// FNV-1a over the planes, as 16-bit little endian samples above 8 bits.
fn checksum(frame: &Frame) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |byte: u8| hash = (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3);
    for &v in frame.planes.iter().flat_map(|p| &p.data) {
        add(v as u8);
        if frame.bit_depth_luma > 8 {
            add((v >> 8) as u8);
        }
    }
    hash
}

#[test]
fn hevc_streams_are_bit_exact() {
    let checksums = std::fs::read_to_string(data("hevc/checksums.txt")).unwrap();
    for (name, stream) in files("hevc", "hevc") {
        let frame = decode_annex_b(&stream, 1 << 20).unwrap();
        let line = format!("{name} {:016x}", checksum(&frame));
        assert!(checksums.lines().any(|l| l == line), "{name} differs");
    }
}

#[test]
fn heic_files_match_libheif() {
    // libheif repeats chroma samples.
    let mut options = Options::default();
    options.upsampling = Upsampling::Nearest;
    for (name, file) in files("heic", "heic") {
        let image = decode_with(&file, &options).unwrap();
        let expected = std::fs::read(data("heic").join(format!("{name}.rgb"))).unwrap();
        let (got, expected): (Vec<i32>, Vec<i32>) = match image.pixels {
            Pixels::U8(p) => (
                p.into_iter().map(i32::from).collect(),
                expected.into_iter().map(i32::from).collect(),
            ),
            Pixels::U16(p) => (
                p.into_iter().map(i32::from).collect(),
                expected.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as i32).collect(),
            ),
        };
        assert_eq!(got.len(), expected.len(), "{name}");
        // The two round differently in the conversion to RGB.
        let worst = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).max();
        assert!(worst <= Some(1), "{name} differs by {worst:?}");

        let info = read_info(&file).unwrap();
        assert_eq!((info.width, info.height), (image.width, image.height), "{name}");
        assert_eq!(info.bit_depth, image.bit_depth, "{name}");
        assert_eq!(info.has_alpha, image.channels == 4, "{name}");
    }
}

#[test]
fn overlay_on_transparent_canvas() {
    let mut file = std::fs::read(data("heic/overlay.heic")).unwrap();
    let fill = [0xff, 0xff, 0x80, 0x80, 0, 0, 0xff, 0xff];
    let at = file.windows(8).position(|w| w == fill).unwrap();
    file[at + 6..at + 8].fill(0);
    assert!(read_info(&file).unwrap().has_alpha);
    let image = decode(&file).unwrap();
    assert_eq!((image.width, image.height, image.channels), (80, 64, 4));
    let Pixels::U8(pixels) = image.pixels else { panic!("8 bits expected") };
    let alpha = |x: usize, y: usize| pixels[(y * 80 + x) * 4 + 3];
    // The canvas is mirrored, so the first image is on the right.
    assert_eq!((alpha(79, 0), alpha(0, 0), alpha(79, 63)), (255, 0, 0));
}

#[test]
fn exif() {
    let file = std::fs::read(data("heic/overlay.heic")).unwrap();
    let exif = read_exif(&file).unwrap().unwrap();
    assert_eq!((exif.len(), &exif[..8]), (26, &b"MM\0\x2a\0\0\0\x08"[..]));
    let file = std::fs::read(data("heic/plain.heic")).unwrap();
    assert_eq!(read_exif(&file), Ok(None));
}

#[test]
fn options() {
    let file = std::fs::read(data("heic/grid_10bit_rotated.heic")).unwrap();
    let image = decode(&file).unwrap();
    assert_eq!((image.width, image.height, image.bit_depth), (128, 100, 10));

    let mut options = Options::default();
    options.eight_bit = true;
    options.apply_transforms = false;
    let image = decode_with(&file, &options).unwrap();
    assert_eq!((image.width, image.height, image.bit_depth), (100, 128, 8));
    assert!(matches!(image.pixels, Pixels::U8(_)));

    options.max_pixels = 100 * 128 - 1;
    assert_eq!(decode_with(&file, &options), Err(Error::TooLarge));
}

#[test]
fn other_files_are_refused() {
    assert_eq!(decode(b""), Err(Error::Truncated));
    assert!(decode(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR").is_err());
    assert!(decode_annex_b(b"no start code", 1 << 20).is_err());
}

/// Damaged input may decode to garbage or fail, but must not panic. Debug
/// builds also catch arithmetic overflow here.
///
/// `FUZZ_ROUNDS` sets the number of variants per file.
#[test]
fn damaged_files_do_not_panic() {
    let rounds: u64 = std::env::var("FUZZ_ROUNDS").map_or(12, |v| v.parse().expect("FUZZ_ROUNDS"));
    let mut options = Options::default();
    options.max_pixels = 1 << 18;
    options.threads = 3;
    let mut single = options.clone();
    single.threads = 1;
    let heic = files("heic", "heic").into_iter().map(|f| (f, true));
    let hevc = files("hevc", "hevc").into_iter().map(|f| (f, false));
    let inputs: Vec<_> = heic.chain(hevc).collect();
    let run = |((name, original), is_heic): &((String, Vec<u8>), bool)| {
        for round in 0..rounds {
            let mut seed = round << 32 | original.len() as u64;
            let mut random = |n: usize| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as usize % n
            };
            let mut file = original.clone();
            // Headers are small, so hit the start of the file more often.
            let reach = if random(2) == 0 { file.len().min(700) } else { file.len() };
            for _ in 0..1 + random(4) {
                let at = random(reach);
                match random(4) {
                    0 => file[at] ^= 1 << random(8),
                    1 => file[at] = random(256) as u8,
                    2 => file[at] = [0, 0xff][random(2)],
                    _ if random(4) == 0 => file.truncate(at.max(1)),
                    _ => file[at] = file[at].wrapping_add(1),
                }
                if file.len() < reach {
                    break;
                }
            }
            let result = std::panic::catch_unwind(|| {
                if *is_heic {
                    let _ = read_info(&file);
                    let _ = read_exif(&file);
                    // Threads must not change the outcome, not even the error.
                    let result = decode_with(&file, &options);
                    assert!(result == decode_with(&file, &single), "threads");
                } else {
                    let _ = decode_annex_b(&file, options.max_pixels);
                }
            });
            assert!(result.is_ok(), "{name}, round {round}");
        }
    };
    std::thread::scope(|scope| {
        for part in inputs.chunks(inputs.len().div_ceil(4)) {
            scope.spawn(move || part.iter().for_each(run));
        }
    });
}
