"""Wraps raw HEVC streams (Annex B) into HEIF files with chosen properties.

Only what the test samples need. No third-party modules required.
"""

import struct


def box(kind, *parts):
    body = b"".join(parts)
    return struct.pack(">I4s", len(body) + 8, kind) + body


def full(kind, version, flags, *parts):
    return box(kind, struct.pack(">I", version << 24 | flags), *parts)


def split_nals(stream):
    nals = []
    for part in stream.replace(b"\0\0\0\1", b"\0\0\1").split(b"\0\0\1")[1:]:
        nals.append(part.rstrip(b"\0"))
    return nals


def hevc_item(stream, depth=8):
    """Returns the hvcC box and the item data for a one-picture stream."""
    nals = split_nals(stream)
    kind = lambda n: n[0] >> 1 & 63
    sps = next(n for n in nals if kind(n) == 33)
    # general_profile_space ... general_level_idc follow the first byte of the SPS.
    ptl = sps.replace(b"\0\0\3", b"\0\0")[3:15]
    header = b"\1" + ptl + struct.pack(">HBBBBHB", 0xF000, 0xFC, 0xFD, 0xF8 | depth - 8, 0xF8 | depth - 8, 0, 0x0F)
    arrays = [(t, [n for n in nals if kind(n) == t]) for t in (32, 33, 34)]
    config = header + bytes([len(arrays)])
    for t, units in arrays:
        config += struct.pack(">BH", 0x80 | t, len(units))
        for n in units:
            config += struct.pack(">H", len(n)) + n
    data = b"".join(struct.pack(">I", len(n)) + n for n in nals if kind(n) < 32)
    return box(b"hvcC", config), data


def ispe(w, h):
    return full(b"ispe", 0, 0, struct.pack(">II", w, h))


def pixi(depth, channels=3):
    return full(b"pixi", 0, 0, bytes([channels] + [depth] * channels))


def irot(turns):
    return box(b"irot", bytes([turns]))


def imir(axis):
    return box(b"imir", bytes([axis]))


def clap(w, h, dx, dy):
    return box(b"clap", b"".join(struct.pack(">iI", *v) for v in (w, h, dx, dy)))


def nclx(primaries, transfer, matrix, full_range):
    return box(b"colr", b"nclx", struct.pack(">HHHB", primaries, transfer, matrix, full_range << 7))


def aux_alpha():
    return full(b"auxC", 0, 0, b"urn:mpeg:hevc:2015:auxid:1\0")


class Heif:
    def __init__(self):
        self.items = []  # (kind, data, [(property, essential)], in_idat)
        self.refs = []  # (kind, from, [to])

    def add(self, kind, data, properties, in_idat=False):
        self.items.append((kind, data, properties, in_idat))
        return len(self.items)

    def ref(self, kind, source, targets):
        self.refs.append((kind, source, targets))

    def grid(self, rows, cols, w, h, tiles, properties):
        data = struct.pack(">BBBBHH", 0, 0, rows - 1, cols - 1, w, h)
        item = self.add(b"grid", data, [(ispe(w, h), False)] + properties, True)
        self.ref(b"dimg", item, tiles)
        return item

    def overlay(self, fill, w, h, parts, properties):
        """`parts` holds an item and its position for each image, bottom first."""
        data = struct.pack(">BB4HHH", 0, 0, *fill, w, h)
        data += b"".join(struct.pack(">hh", x, y) for _, x, y in parts)
        item = self.add(b"iovl", data, [(ispe(w, h), False)] + properties, True)
        self.ref(b"dimg", item, [part[0] for part in parts])
        return item

    def exif(self, tiff, image):
        marker = b"Exif\0\0"
        item = self.add(b"Exif", struct.pack(">I", len(marker)) + marker + tiff, [])
        self.ref(b"cdsc", item, [image])

    def write(self, primary):
        pool = []
        assoc = b""
        for i, (_, _, props, _) in enumerate(self.items):
            entries = b""
            for prop, essential in props:
                if prop not in pool:
                    pool.append(prop)
                entries += struct.pack(">H", essential << 15 | (pool.index(prop) + 1))
            assoc += struct.pack(">HB", i + 1, len(props)) + entries
        iprp = box(b"iprp", box(b"ipco", *pool), full(b"ipma", 0, 1, struct.pack(">I", len(self.items)), assoc))
        visible = {primary, *(t for k, _, to in self.refs if k == b"thmb" for t in to)}
        infe = [
            full(b"infe", 2, 0 if i + 1 in visible else 1, struct.pack(">HH4s", i + 1, 0, k), b"\0")
            for i, (k, *_) in enumerate(self.items)
        ]
        iref = [box(k, struct.pack(">HH", s, len(t)), *(struct.pack(">H", x) for x in t)) for k, s, t in self.refs]
        idat = b"".join(d for _, d, _, inside in self.items if inside)

        def meta(base):
            iloc = b""
            positions = {False: base, True: 0}
            for i, (_, d, _, inside) in enumerate(self.items):
                iloc += struct.pack(">HHHHII", i + 1, inside, 0, 1, positions[inside], len(d))
                positions[inside] += len(d)
            return full(
                b"meta", 0, 0,
                full(b"hdlr", 0, 0, bytes(4), b"pict", bytes(13)),
                full(b"pitm", 0, 0, struct.pack(">H", primary)),
                full(b"iloc", 1, 0, struct.pack(">HH", 0x4400, len(self.items)), iloc),
                full(b"iinf", 0, 0, struct.pack(">H", len(infe)), *infe),
                *([full(b"iref", 0, 0, *iref)] if iref else []),
                iprp,
                *([box(b"idat", idat)] if idat else []),
            )

        ftyp = box(b"ftyp", b"heic", bytes(4), b"mif1heic")
        base = len(ftyp) + len(meta(0)) + 8
        media = b"".join(d for _, d, _, inside in self.items if not inside)
        return ftyp + meta(base) + box(b"mdat", media)
