"""Creates the files in tests/data.

Usage: make_samples.py <directory with stress streams>

Needs ffmpeg with libx265, libde265-dec265 and the Python modules numpy and
pillow-heif. The pictures are synthetic (ffmpeg's test sources). Expected
results come from other decoders, never from heic-tracer:

- data/heic/*.heic with *.rgb, the pixels as decoded by libheif
- data/hevc/*.hevc with checksums.txt, FNV-1a hashes of the planes. Only
  streams on which FFmpeg and libde265 agree are taken. `cN_*` streams come
  from x265, `stressN` from the generator in src/hevc/stress.rs.
"""

import pathlib
import subprocess
import sys

import numpy
import pillow_heif

import heif_mux as mux

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
SOURCE = "mandelbrot=s=384x256:start_scale=0.9"
W, H = 90, 62


def run(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def encode(filters, pix_fmt, params, source=SOURCE):
    return run(
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-vf", filters, "-frames:v", "1",
        "-pix_fmt", pix_fmt, "-c:v", "libx265", "-x265-params",
        "log-level=none:info=0:keyint=1:" + params, "-f", "hevc", "-",
    )  # fmt: skip


def fnv(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = (h ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return h


def save_heic(name, data):
    path = DATA / "heic" / f"{name}.heic"
    path.write_bytes(data)
    image = pillow_heif.open_heif(path, convert_hdr_to_8bit=False)
    pixels = numpy.asarray(image)
    if pixels.dtype == numpy.uint16:
        # pillow-heif scales samples up to 16 bits.
        pixels = (pixels >> 6).astype("<u2")
    path.with_suffix(".rgb").write_bytes(pixels.tobytes())


def heic_samples():
    size = f"scale={W}:{H}"
    stream = encode(size, "yuv420p", "crf=16")
    full = (mux.nclx(1, 13, 6, 1), False)

    def single(name, *properties, stream=stream):
        file = mux.Heif()
        config, data = mux.hevc_item(stream)
        item = file.add(b"hvc1", data, [(config, True), (mux.ispe(W, H), False), *properties])
        save_heic(name, file.write(item))

    single("plain", full)
    single("limited_709", (mux.nclx(1, 1, 1, 0), False))
    single("yuv444", full, stream=encode(size, "yuv444p", "crf=16"))
    for turns in (1, 2, 3):
        single(f"rotate{turns}", full, (mux.irot(turns), True))
    single("mirror0", full, (mux.imir(0), True))
    single("mirror1", full, (mux.imir(1), True))
    single("rotate_mirror", full, (mux.irot(1), True), (mux.imir(1), True))
    # Even offsets: libheif crops before it scales up the chroma planes.
    crop = mux.clap((40, 1), (30, 1), (5, 1), (-6, 1))
    single("crop_rotate", full, (crop, True), (mux.irot(1), True))

    def grid(name, pix_fmt, depth, rows, cols, w, h, *properties):
        file, tiles = mux.Heif(), []
        for i in range(rows * cols):
            part = f"scale={64 * cols}:{64 * rows},crop=64:64:{i % cols * 64}:{i // cols * 64}"
            config, data = mux.hevc_item(encode(part, pix_fmt, "crf=20"), depth)
            tiles.append(file.add(b"hvc1", data, [(config, True), (mux.ispe(64, 64), False)]))
        properties = [full, (mux.pixi(depth), False), *properties]
        save_heic(name, file.write(file.grid(rows, cols, w, h, tiles, properties)))

    grid("grid", "yuv420p", 8, 2, 3, 175, 101)
    grid("grid_10bit_rotated", "yuv420p10le", 10, 2, 2, 100, 128, (mux.irot(3), True))

    # The file wrongly names the thumbnail as its primary image.
    file = mux.Heif()
    config, data = mux.hevc_item(stream)
    item = file.add(b"hvc1", data, [(config, True), (mux.ispe(W, H), False), full])
    config, data = mux.hevc_item(encode("scale=32:24", "yuv420p", "crf=20"))
    thumbnail = file.add(b"hvc1", data, [(config, True), (mux.ispe(32, 24), False), full])
    file.ref(b"thmb", thumbnail, [item])
    save_heic("primary_thumbnail", file.write(thumbnail))

    file = mux.Heif()
    config, data = mux.hevc_item(stream)
    item = file.add(b"hvc1", data, [(config, True), (mux.ispe(W, H), False), full])
    config, data = mux.hevc_item(encode(size, "gray", "crf=10", f"gradients=s={W}x{H}:seed=3"))
    properties = [(config, True), (mux.ispe(W, H), False), (mux.aux_alpha(), True)]
    file.ref(b"auxl", file.add(b"hvc1", data, properties), [item])
    save_heic("alpha", file.write(item))


def overlay_sample():
    full = (mux.nclx(1, 13, 6, 1), False)
    file = mux.Heif()

    def add(filters, pix_fmt, w, h, *properties):
        config, data = mux.hevc_item(encode(filters, pix_fmt, "crf=16"))
        return file.add(b"hvc1", data, [(config, True), (mux.ispe(w, h), False), *properties])

    left = add("scale=48:40", "yuv420p", 48, 40, full)
    # A different matrix than the others, and a rotation of its own.
    turned = add("scale=40:24", "yuv420p", 40, 24, (mux.nclx(1, 1, 1, 0), False), (mux.irot(1), True))
    faded = add("scale=32:32", "yuv420p", 32, 32, full)
    alpha = add("scale=32:32,negate", "gray", 32, 32, (mux.aux_alpha(), True))
    file.ref(b"auxl", alpha, [faded])
    parts = [(left, -5, -3), (turned, 50, 10), (faded, 30, 20)]
    fill = (0xFFFF, 0x8080, 0, 0xFFFF)
    item = file.overlay(fill, 80, 64, parts, [full, (mux.imir(1), True)])
    tiff = b"MM\0\x2a\0\0\0\x08\0\1\1\x12\0\3\0\0\0\1\0\6\0\0\0\0\0\0"
    file.exif(tiff, item)
    save_heic("overlay", file.write(item))


def hevc_samples(stress):
    streams = {
        "c1_420": ("yuv420p", "crf=20"),
        "c2_10bit": ("yuv420p10le", "crf=20:aq-mode=3:aq-strength=2.5:qg-size=8"),
        "c3_12bit": ("yuv420p12le", "crf=14"),
        "c4_422": ("yuv422p", "crf=24"),
        "c5_444": ("yuv444p10le", "crf=16"),
        "c6_gray": ("gray", "crf=20"),
        "c7_lossless": ("yuv420p", "lossless=1"),
        "c9_scaling_list": ("yuv420p", "crf=22:scaling-list=default"),
        "c8_ctu16": ("yuv420p", "crf=30:ctu=16:max-tu-size=16:tskip=1:slices=2"),
    }
    out = DATA / "hevc"
    for name, (pix_fmt, params) in streams.items():
        (out / f"{name}.hevc").write_bytes(encode("scale=200:136", pix_fmt, params))
    taken = 0
    for path in sorted(pathlib.Path(stress).glob("stress*.hevc"), key=lambda p: int(p.stem[6:])):
        if taken < 40 and path.stat().st_size < 12000:
            (out / path.name).write_bytes(path.read_bytes())
            taken += 1
    checksums = []
    for path in sorted(out.glob("*.hevc")):
        a = run("ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-")
        run("libde265-dec265", "-q", "-o", "/tmp/reference.yuv", str(path))
        if a == pathlib.Path("/tmp/reference.yuv").read_bytes():
            checksums.append(f"{path.stem} {fnv(a):016x}\n")
        else:
            path.unlink()
    (out / "checksums.txt").write_text("".join(checksums))


if __name__ == "__main__":
    heic_samples()
    overlay_sample()
    hevc_samples(sys.argv[1])
