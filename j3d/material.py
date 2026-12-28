"""MAT3 / MAT4 chunk (materials) reading and writing.

A material is represented as a plain, JSON-serialisable ``dict`` with all table
indices resolved to values.  ``None`` stands for "index 0xFFFF" (unused slot).
Texture references are stored by *name* (``texNames``) so that textures can be
re-ordered / replaced when exporting.  MAT4 uses the same material fields with
an extra header offset, a 0x14E-byte init record (two reserved bytes per
material) and a trailing padding block.
"""

import copy
import struct

from .common import J3DError, align, pad_to, read_string_table, write_string_table, u16, u32

# --- table layout -----------------------------------------------------------
# slot in the MAT3 header offset list -> (name, element size)
TABLE_SLOTS = [
    ("init", 0x14C), ("remap", 2), ("names", 0), ("indirect", 0x138),
    ("cull", 4), ("matColor", 4), ("chanCount", 1), ("colorChan", 8),
    ("ambColor", 4), ("light", 0x34), ("texGenCount", 1), ("texCoord", 4),
    ("texCoord2", 4), ("texMtx", 0x64), ("postTexMtx", 0x64), ("texNo", 2),
    ("tevOrder", 4), ("tevColor", 8), ("tevKColor", 4), ("tevStageCount", 1),
    ("tevStage", 0x14), ("tevSwapMode", 4), ("tevSwapTable", 4), ("fog", 0x2C),
    ("alphaComp", 8), ("blend", 4), ("zMode", 4), ("zCompLoc", 1),
    ("dither", 1), ("nbtScale", 0x10),
]
SLOT_INDEX = {n: i for i, (n, _) in enumerate(TABLE_SLOTS)}
ELEM_SIZE = {n: s for n, s in TABLE_SLOTS}
INIT_SIZE_MAT3 = 0x14C
INIT_SIZE_MAT4 = 0x14E
MAT4_PADDING_TEXT = b"This is padding data to align"

# (field, offset in init entry, count, struct code, table)
INIT_FIELDS = [
    ("flags", 0x00, 1, "B", None),
    ("cull", 0x01, 1, "B", "cull"),
    ("colorChanCount", 0x02, 1, "B", "chanCount"),
    ("texGenCount", 0x03, 1, "B", "texGenCount"),
    ("tevStageCount", 0x04, 1, "B", "tevStageCount"),
    ("zCompLoc", 0x05, 1, "B", "zCompLoc"),
    ("zMode", 0x06, 1, "B", "zMode"),
    ("dither", 0x07, 1, "B", "dither"),
    ("matColor", 0x08, 2, "H", "matColor"),
    ("colorChan", 0x0C, 4, "H", "colorChan"),
    ("ambColor", 0x14, 2, "H", "ambColor"),
    ("light", 0x18, 8, "H", "light"),
    ("texCoord", 0x28, 8, "H", "texCoord"),
    ("texCoord2", 0x38, 8, "H", "texCoord2"),
    ("texMtx", 0x48, 10, "H", "texMtx"),
    ("postTexMtx", 0x5C, 20, "H", "postTexMtx"),
    ("texNo", 0x84, 8, "H", "texNo"),
    ("kColor", 0x94, 4, "H", "tevKColor"),
    ("kColorSel", 0x9C, 16, "B", None),
    ("kAlphaSel", 0xAC, 16, "B", None),
    ("tevOrder", 0xBC, 16, "H", "tevOrder"),
    ("tevColor", 0xDC, 4, "H", "tevColor"),
    ("tevStage", 0xE4, 16, "H", "tevStage"),
    ("tevSwapMode", 0x104, 16, "H", "tevSwapMode"),
    ("tevSwapTable", 0x124, 4, "H", "tevSwapTable"),
    ("unknown12", 0x12C, 12, "H", None),
    ("fog", 0x144, 1, "H", "fog"),
    ("alphaComp", 0x146, 1, "H", "alphaComp"),
    ("blend", 0x148, 1, "H", "blend"),
    ("nbtScale", 0x14A, 1, "H", "nbtScale"),
]
# index field name in dict for the single-valued ones that are stored as "table entry"
SCALAR_TABLE_FIELDS = {"cull", "colorChanCount", "texGenCount", "tevStageCount",
                       "zCompLoc", "zMode", "dither", "fog", "alphaComp", "blend", "nbtScale"}

# Canonical "indirect texturing disabled" block (0x138 bytes) as found in game files.
_DEFAULT_INDIRECT_HEX = None  # filled lazily by _default_indirect()


def default_indirect():
    b = bytearray()
    b += struct.pack(">4B", 0, 0, 0xFF, 0xFF)
    b += b"\xff" * 16
    for _ in range(3):
        b += struct.pack(">6fb3B", 0.5, 0, 0, 0, 0.5, 0, 1, 0xFF, 0xFF, 0xFF)
    b += b"\x00" * (0x138 - len(b))
    return bytes(b)


# --- (un)packers for individual table entries --------------------------------

def _un_list(fmt):
    n = struct.calcsize(">" + fmt)
    return (lambda b: list(struct.unpack(">" + fmt, b[:n]))), (lambda o: struct.pack(">" + fmt, *o))


def _un_int(fmt):
    return (lambda b: struct.unpack(">" + fmt, b)[0]), (lambda o: struct.pack(">" + fmt, o))


def _un_texmtx(b):
    return {
        "projection": b[0], "type": b[1],
        "center": list(struct.unpack_from(">3f", b, 4)),
        "scale": list(struct.unpack_from(">2f", b, 0x10)),
        "rotation": struct.unpack_from(">h", b, 0x18)[0],
        "translation": list(struct.unpack_from(">2f", b, 0x1C)),
        "matrix": list(struct.unpack_from(">16f", b, 0x24)),
    }


def _pk_texmtx(o):
    return (struct.pack(">BBH3f2fhH2f", o["projection"], o["type"], 0xFFFF, *o["center"],
                        *o["scale"], o["rotation"], 0xFFFF, *o["translation"])
            + struct.pack(">16f", *o["matrix"]))


def _un_stage(b):
    return {
        "u0": b[0], "colorIn": list(b[1:5]), "colorOp": b[5], "colorBias": b[6],
        "colorScale": b[7], "colorClamp": b[8], "colorReg": b[9],
        "alphaIn": list(b[10:14]), "alphaOp": b[14], "alphaBias": b[15],
        "alphaScale": b[16], "alphaClamp": b[17], "alphaReg": b[18], "u19": b[19],
    }


def _pk_stage(o):
    return bytes([o["u0"], *o["colorIn"], o["colorOp"], o["colorBias"], o["colorScale"],
                  o["colorClamp"], o["colorReg"], *o["alphaIn"], o["alphaOp"], o["alphaBias"],
                  o["alphaScale"], o["alphaClamp"], o["alphaReg"], o["u19"]])


def _un_fog(b):
    t, en, center = struct.unpack_from(">BBH", b, 0)
    start, end, near, far = struct.unpack_from(">4f", b, 4)
    return {"type": t, "enable": en, "center": center, "startZ": start, "endZ": end,
            "nearZ": near, "farZ": far, "color": list(b[0x14:0x18]),
            "adjTable": list(struct.unpack_from(">10H", b, 0x18))}


def _pk_fog(o):
    return (struct.pack(">BBH4f", o["type"], o["enable"], o["center"], o["startZ"], o["endZ"],
                        o["nearZ"], o["farZ"]) + bytes(o["color"])
            + struct.pack(">10H", *o["adjTable"]))


def _un_nbt(b):
    return {"enable": b[0], "scale": list(struct.unpack_from(">3f", b, 4))}


def _pk_nbt(o):
    return bytes([o["enable"], 0xFF, 0xFF, 0xFF]) + struct.pack(">3f", *o["scale"])


def _un_light(b):
    return b.hex()


def _pk_light(o):
    return bytes.fromhex(o)


# Opaque 48-byte tail of a MAT3 light object, matching the template SuperBMD
# writes when only the light colour is provided.  The colour is the first four
# bytes; the tail keeps the light position/direction/attenuation fields intact.
LIGHT_DEFAULT_TAIL = bytes.fromhex(
    "034d6f6401041eff010121ff010424ff0100ffff"
    "3f0000003f0000003f0000003f0000003f000000"
    "0000ffff00000000")


def default_light(color=(255, 255, 255, 255)):
    """One 52-byte MAT3 light object (hex) with *color* and the default tail."""
    values = list(color or (255, 255, 255, 255))[:4]
    values += [255] * (4 - len(values))
    return (bytes(max(0, min(255, int(value))) for value in values)
            + LIGHT_DEFAULT_TAIL).hex()


_ENTRY = {
    "cull": _un_int("I"),
    "matColor": _un_list("4B"),
    "chanCount": _un_int("B"),
    "colorChan": _un_list("8B"),
    "ambColor": _un_list("4B"),
    "light": (_un_light, _pk_light),
    "texGenCount": _un_int("B"),
    "texCoord": _un_list("4B"),
    "texCoord2": _un_list("4B"),
    "texMtx": (_un_texmtx, _pk_texmtx),
    "postTexMtx": (_un_texmtx, _pk_texmtx),
    "texNo": _un_int("H"),
    "tevOrder": _un_list("4B"),
    "tevColor": _un_list("4h"),
    "tevKColor": _un_list("4B"),
    "tevStageCount": _un_int("B"),
    "tevStage": (_un_stage, _pk_stage),
    "tevSwapMode": _un_list("4B"),
    "tevSwapTable": _un_list("4B"),
    "fog": (_un_fog, _pk_fog),
    "alphaComp": _un_list("8B"),
    "blend": _un_list("4B"),
    "zMode": _un_list("4B"),
    "zCompLoc": _un_int("B"),
    "dither": _un_int("B"),
    "nbtScale": (_un_nbt, _pk_nbt),
}

_TABLE_OF_FIELD = {f: t for f, _o, _c, _s, t in INIT_FIELDS if t}


# --- reading ----------------------------------------------------------------

def parse_mat3(d, off, tex_names):
    """Parse a MAT3 chunk. Returns (materials, names)."""
    return _parse_material_chunk(d, off, tex_names, "MAT3")


def parse_mat4(d, off, tex_names):
    """Parse a MAT4 chunk (TPHD). Returns (materials, names).

    MAT4 has the same material semantics as MAT3; its header has one extra
    offset (the trailing padding block) and each per-material init record is
    two bytes longer (two reserved bytes, zero in game files).
    """
    return _parse_material_chunk(d, off, tex_names, "MAT4")


def _parse_material_chunk(d, off, tex_names, version):
    count = u16(d, off + 8)
    is_mat4 = version == "MAT4"
    slot_count = len(TABLE_SLOTS) + (1 if is_mat4 else 0)
    offs = [u32(d, off + 0x0C + 4 * i) for i in range(slot_count)]
    init_size = INIT_SIZE_MAT4 if is_mat4 else INIT_SIZE_MAT3
    remap = [u16(d, off + offs[1] + 2 * i) for i in range(count)]
    names = read_string_table(d, off + offs[2]) if offs[2] else [f"material{i}" for i in range(count)]

    def entry_bytes(table, idx):
        base = offs[SLOT_INDEX[table]]
        if not base:
            # An omitted table has no entries.  Referencing one of its slots
            # means the identity/default value (e.g. an identity tex matrix),
            # not bytes from the chunk header.
            return None
        size = ELEM_SIZE[table]
        o = off + base + size * idx
        return bytes(d[o:o + size])

    default_ind = default_indirect()
    materials = []
    for m in range(count):
        ie = off + offs[0] + init_size * remap[m]
        init = bytes(d[ie:ie + INIT_SIZE_MAT3])
        mat = {}
        for field, io, cnt, code, table in INIT_FIELDS:
            vals = list(struct.unpack_from(">" + code * cnt, init, io))
            if table is None:
                mat[field] = vals if cnt > 1 else vals[0]
                continue
            unpack = _ENTRY[table][0]
            out = []
            sentinel = 0xFFFF if code == "H" else 0xFF
            for v in vals:
                raw = None if v == sentinel else entry_bytes(table, v)
                out.append(None if raw is None else unpack(raw))
            mat[field] = out[0] if field in SCALAR_TABLE_FIELDS else out
        if is_mat4:
            reserved = bytes(d[ie + INIT_SIZE_MAT3:ie + INIT_SIZE_MAT4])
            if reserved != b"\0\0":
                mat["mat4_reserved"] = reserved.hex()
        # resolve texture names
        tn = []
        for t in mat.pop("texNo"):
            tn.append(tex_names[t] if t is not None and t < len(tex_names) else None)
        mat["texNames"] = tn
        # indirect block
        if offs[3]:
            raw = entry_bytes("indirect", m)
            mat["indirect"] = None if raw == default_ind else raw.hex()
        else:
            mat["indirect"] = None
        materials.append(mat)
    return materials, names


# --- writing ----------------------------------------------------------------

class _Table:
    def __init__(self):
        self.items = []
        self.lookup = {}

    def add(self, raw):
        i = self.lookup.get(raw)
        if i is None:
            i = len(self.items)
            self.items.append(raw)
            self.lookup[raw] = i
        return i


def build_mat3(materials, names, tex_name_to_index):
    """Serialise materials into a complete MAT3 chunk (bytes)."""
    return _build_material_chunk(materials, names, tex_name_to_index, "MAT3")


def build_mat4(materials, names, tex_name_to_index):
    """Serialise materials into a complete MAT4 chunk (TPHD)."""
    return _build_material_chunk(materials, names, tex_name_to_index, "MAT4")


def _build_material_chunk(materials, names, tex_name_to_index, version):
    is_mat4 = version == "MAT4"
    init_size = INIT_SIZE_MAT4 if is_mat4 else INIT_SIZE_MAT3
    tables = {name: _Table() for name, _ in TABLE_SLOTS}
    init_entries = []
    init_lookup = {}
    remap = []
    indirect = bytearray()
    default_ind = default_indirect()
    uses_indirect = False

    for mat in materials:
        init = bytearray(init_size)
        m = dict(mat)
        tex_idx = []
        for name in m.get("texNames", [None] * 8):
            if name is None:
                tex_idx.append(None)
            else:
                if name not in tex_name_to_index:
                    raise J3DError(f"Texture '{name}' referenced by a material is not in the texture list")
                tex_idx.append(tex_name_to_index[name])
        m["texNo"] = tex_idx
        # Game files always carry all four swap-table entries.  A missing
        # entry stored as 0xFFFF makes the engine's material setup reject or
        # misconfigure the material, even when later TEV stages only reference
        # table 0.  Fill absent slots with the identity mapping.
        swap_tables = list(m.get("tevSwapTable") or [])
        normalized_swap = []
        for entry in swap_tables[:4]:
            if isinstance(entry, (list, tuple)) and len(entry) >= 4:
                normalized_swap.append([int(v) for v in entry[:4]])
            else:
                normalized_swap.append([0, 1, 2, 3])
        while len(normalized_swap) < 4:
            normalized_swap.append([0, 1, 2, 3])
        m["tevSwapTable"] = normalized_swap

        for field, io, cnt, code, table in INIT_FIELDS:
            val = m.get(field)
            if table is None:
                vals = val if cnt > 1 else [val]
                vals = list(vals) + [0xFFFF if code == "H" else 0xFF] * (cnt - len(vals))
                struct.pack_into(">" + code * cnt, init, io, *vals)
                continue
            packer = _ENTRY[table][1]
            vals = [val] if field in SCALAR_TABLE_FIELDS else list(val)
            vals = vals + [None] * (cnt - len(vals))
            idxs = []
            for v in vals:
                if v is None:
                    idxs.append(0xFFFF if code == "H" else 0xFF)
                else:
                    idxs.append(tables[table].add(packer(v)))
            struct.pack_into(">" + code * cnt, init, io, *idxs)
        if is_mat4:
            reserved_hex = m.get("mat4_reserved")
            if reserved_hex:
                try:
                    reserved = bytes.fromhex(str(reserved_hex))
                except ValueError:
                    reserved = b""
                init[INIT_SIZE_MAT3:INIT_SIZE_MAT4] = reserved[:2].ljust(2, b"\0")
        init_bytes = bytes(init)
        init_index = init_lookup.get(init_bytes)
        if init_index is None:
            init_index = len(init_entries)
            init_lookup[init_bytes] = init_index
            init_entries.append(init_bytes)
        remap.append(init_index)
        ind = m.get("indirect")
        if ind:
            uses_indirect = True
            indirect += bytes.fromhex(ind)
        else:
            indirect += default_ind

    count = len(materials)
    # --- assemble the chunk
    slot_count = len(TABLE_SLOTS) + (1 if is_mat4 else 0)
    header_size = 0x0C + 4 * slot_count
    body = bytearray()
    offsets = [0] * len(TABLE_SLOTS)

    def put(slot_name, raw, even_if_empty=False):
        if not raw and not even_if_empty:
            return
        while len(body) % 4:
            body.append(0)
        offsets[SLOT_INDEX[slot_name]] = header_size + len(body)
        body.extend(raw)

    put("init", b"".join(init_entries))
    put("remap", struct.pack(f">{count}H", *remap))
    put("names", write_string_table(names))
    if not is_mat4 or uses_indirect:
        put("indirect", bytes(indirect))
    pending = []  # empty 'light' table: game files point it at the following table (offset != 0)
    for name, size in TABLE_SLOTS[4:]:
        raw = b"".join(tables[name].items)
        if not raw and name == "light":
            pending.append(name)
            continue
        put(name, raw)
        for p in pending:
            offsets[SLOT_INDEX[p]] = offsets[SLOT_INDEX[name]]
        pending = []

    if is_mat4:
        extra_offset = header_size + len(body)
        chunk = bytearray(b"MAT4")
        chunk += struct.pack(">IHH", 0, count, 0xFFFF)
        chunk += struct.pack(f">{len(TABLE_SLOTS) + 1}I", *offsets, extra_offset)
        chunk += body
        # MAT4 stores a 20-byte zero prefix then a padding string up to the
        # next 32-byte boundary.  The extra header offset points at its start.
        chunk += b"\0" * 20
        need = (-len(chunk)) % 32
        if need:
            repeats = (need + len(MAT4_PADDING_TEXT) - 1) // len(MAT4_PADDING_TEXT)
            chunk += (MAT4_PADDING_TEXT * repeats)[:need]
        struct.pack_into(">I", chunk, 4, len(chunk))
        return bytes(chunk)

    chunk = bytearray(b"MAT3")
    chunk += struct.pack(">IHH", 0, count, 0xFFFF)
    chunk += struct.pack(f">{len(TABLE_SLOTS)}I", *offsets)
    chunk += body
    pad_to(chunk, 32)
    struct.pack_into(">I", chunk, 4, len(chunk))
    return bytes(chunk)


# --- defaults -----------------------------------------------------------------

def default_fog():
    return {"type": 2, "enable": 0, "center": 320, "startZ": 5000.0, "endZ": 25000.0,
            "nearZ": 1.0, "farZ": 500000.0, "color": [0x60, 0x60, 0x60, 0xFF],
            "adjTable": [0x0100, 0x0101, 0x0103, 0x0106, 0x0109, 0x010D, 0x0112, 0x0117, 0x011D, 0x0124]}


RENDER_OPAQUE, RENDER_CUTOUT, RENDER_TRANSLUCENT = "OPAQUE", "CUTOUT", "TRANSLUCENT"
RENDER_ADDITIVE = "ADDITIVE"
RENDER_SUBTRACT = "SUBTRACT"
RENDER_REPLACE = "REPLACE"

# GX blend modes (GXBlendMode) and factors (GXBlendFactor).
BLEND_NONE, BLEND_BLEND, BLEND_LOGIC, BLEND_SUBTRACT, BLEND_MAX, BLEND_MIN = range(6)
# Normalised semantic factors.  The 3-bit source/destination factor fields in
# the BP blend register share numeric codes, but codes 2/3 are contextual:
#   source field:      2 = destination color, 3 = 1 - destination color
#   destination field: 2 = source color,      3 = 1 - source color
# This matches the hardware (and Dolphin's SrcBlendFactor / DstBlendFactor).
FACTOR_ZERO, FACTOR_ONE, FACTOR_SRCCOLOR, FACTOR_INVSRCCOLOR = range(4)
FACTOR_SRCALPHA, FACTOR_INVSRCALPHA, FACTOR_DSTALPHA, FACTOR_INVDSTALPHA = range(4, 8)
FACTOR_DSTCOLOR, FACTOR_INVDSTCOLOR = range(8, 10)

_SOURCE_BLEND_FACTORS = (
    FACTOR_ZERO,
    FACTOR_ONE,
    FACTOR_DSTCOLOR,
    FACTOR_INVDSTCOLOR,
    FACTOR_SRCALPHA,
    FACTOR_INVSRCALPHA,
    FACTOR_DSTALPHA,
    FACTOR_INVDSTALPHA,
)
_DESTINATION_BLEND_FACTORS = (
    FACTOR_ZERO,
    FACTOR_ONE,
    FACTOR_SRCCOLOR,
    FACTOR_INVSRCCOLOR,
    FACTOR_SRCALPHA,
    FACTOR_INVSRCALPHA,
    FACTOR_DSTALPHA,
    FACTOR_INVDSTALPHA,
)

# GXCompare (alpha test comparison) and GXAlphaOp (how the two comparisons join).
COMPARE_NEVER, COMPARE_LESS, COMPARE_EQUAL, COMPARE_LEQUAL = range(4)
COMPARE_GREATER, COMPARE_NEQUAL, COMPARE_GEQUAL, COMPARE_ALWAYS = range(4, 8)
ALPHA_OP_AND, ALPHA_OP_OR, ALPHA_OP_XOR, ALPHA_OP_XNOR = range(4)

# Preview classes derived from the full blend equation.
BLEND_KIND_OPAQUE = "opaque"
BLEND_KIND_TRANSLUCENT = "translucent"
BLEND_KIND_ADDITIVE = "additive"
BLEND_KIND_REPLACE = "replace"
BLEND_KIND_SUBTRACT = "subtract"
BLEND_KIND_UNSUPPORTED = "unsupported"


def apply_render_mode(mat, mode, alpha_ref=128):
    """Set flags / alpha test / blend / z-mode fields for a high-level render mode."""
    if mode == RENDER_OPAQUE:
        mat["flags"] = 1
        mat["alphaComp"] = [7, 0, 1, 7, 0, 0xFF, 0xFF, 0xFF]
        mat["blend"] = [0, 1, 0, 3]
        mat["zMode"] = [1, 3, 1, 0xFF]
        mat["zCompLoc"] = 1
    elif mode == RENDER_CUTOUT:
        mat["flags"] = 1
        mat["alphaComp"] = [6, int(alpha_ref), 0, 3, 0xFF, 0xFF, 0xFF, 0xFF]
        mat["blend"] = [0, 1, 0, 3]
        mat["zMode"] = [1, 3, 1, 0xFF]
        mat["zCompLoc"] = 0
    elif mode == RENDER_TRANSLUCENT:
        # The game compares alpha before blending, so a Translucent material can
        # keep an alpha test as well; the reference is shared with Cutout.
        mat["flags"] = 4
        mat["alphaComp"] = [4, int(alpha_ref), 0, 7, 0,
                            0xFF, 0xFF, 0xFF]
        mat["blend"] = [1, 4, 5, 3]
        mat["zMode"] = [1, 3, 0, 0xFF]
        mat["zCompLoc"] = 0
    elif mode == RENDER_ADDITIVE:
        # GX additive blend: the TEV colour scaled by the source alpha is added
        # to the framebuffer, so the background stays visible.
        mat["flags"] = 4
        mat["alphaComp"] = [7, 0, 1, 7, 0, 0xFF, 0xFF, 0xFF]
        mat["blend"] = [1, 4, 1, 3]
        mat["zMode"] = [1, 3, 0, 0xFF]
        mat["zCompLoc"] = 0
    elif mode == RENDER_SUBTRACT:
        # GX subtract computes dst*dstFactor - src*srcFactor.  One/One gives
        # the plain framebuffer-minus-source equation (dst - src).
        mat["flags"] = 1
        mat["alphaComp"] = [7, 0, 1, 7, 0, 0xFF, 0xFF, 0xFF]
        mat["blend"] = [3, 1, 1, 3]
        mat["zMode"] = [1, 3, 1, 0xFF]
        mat["zCompLoc"] = 0
    elif mode == RENDER_REPLACE:
        mat["flags"] = 4
        mat["alphaComp"] = [7, 0, 1, 7, 0, 0xFF, 0xFF, 0xFF]
        mat["blend"] = [1, 1, 0, 3]
        mat["zMode"] = [1, 3, 0, 0xFF]
        mat["zCompLoc"] = 1
    else:
        raise ValueError(mode)
    return mat


def default_material(texture_name=None, use_vertex_colors=False, mode=RENDER_OPAQUE,
                     cull_back=True, cull_front=False, alpha_ref=128):
    """Build a default one-stage MAT3 material: texture * vertex colour."""
    src = 1 if use_vertex_colors else 0  # GX_SRC_VTX / GX_SRC_REG
    unlit = lambda s: [0, s, 0, 2, 1, 0, 0xFF, 0xFF]
    tex = texture_name is not None
    mat = {
        "cull": (2 if cull_back else 0) | (1 if cull_front else 0),
        "colorChanCount": 1,
        "matColor": [[255, 255, 255, 255], [255, 255, 255, 255]],
        "colorChan": [unlit(src), unlit(src), unlit(0), unlit(0)],
        "ambColor": [[255, 255, 255, 255], [0, 0, 0, 255]],
        "light": [None] * 8,
        "texGenCount": 1 if tex else 0,
        "texCoord": ([[1, 4, 0x3C, 0xFF]] if tex else [None]) + [None] * 7,
        "texCoord2": [None] * 8,
        "texMtx": [None] * 10,
        "postTexMtx": [None] * 20,
        "texNames": [texture_name] + [None] * 7,
        "kColor": [[255, 255, 255, 255]] * 4,
        "kColorSel": [12] * 16,
        "kAlphaSel": [28] * 16,
        "tevOrder": [[0 if tex else 0xFF, 0 if tex else 0xFF, 4, 0xFF]] + [None] * 15,
        "tevColor": [[0, 0, 0, 255], [255, 255, 255, 255], [0, 0, 0, 0], [0, 0, 0, 0]],
        "tevStageCount": 1,
        "tevStage": [{
            "u0": 0xFF,
            "colorIn": [15, 8, 10, 15] if tex else [15, 15, 15, 10],
            "colorOp": 0, "colorBias": 0, "colorScale": 0, "colorClamp": 1, "colorReg": 0,
            "alphaIn": [7, 4, 5, 7] if tex else [7, 7, 7, 5],
            "alphaOp": 0, "alphaBias": 0, "alphaScale": 0, "alphaClamp": 1, "alphaReg": 0,
            "u19": 0xFF,
        }] + [None] * 15,
        "tevSwapMode": [[0, 0, 0xFF, 0xFF]] + [None] * 15,
        "tevSwapTable": [[0, 1, 2, 3] for _ in range(4)],
        "unknown12": [0xFFFF] * 12,
        "fog": default_fog(),
        "dither": 1,
        "nbtScale": {"enable": 0, "scale": [1.0, 1.0, 1.0]},
        "indirect": None,
    }
    apply_render_mode(mat, mode, alpha_ref)
    return mat


def classify_alpha(mat):
    """Return (kind, reference) with kind in OPAQUE / CUTOUT / TRANSLUCENT.

    The blend equation decides whether the material is translucent at all;
    the alpha compare is an independent pre-blend test, so a Replace or
    Additive material with an alpha test is still reported as CUTOUT here.
    The special preview kinds are resolved by :func:`blend_kind` first.
    """
    if blend_kind(mat) == BLEND_KIND_TRANSLUCENT:
        return RENDER_TRANSLUCENT, None
    ref = alpha_test_reference(mat)
    if ref is not None:
        return RENDER_CUTOUT, ref
    return RENDER_OPAQUE, None


def alpha_compare(mat):
    """Full GX alpha compare: ``(comp0, ref0, op, comp1, ref1)`` or ``None``.

    GX combines two comparisons with AND / OR / XOR / XNOR.  Keeping the whole
    description lets the preview build the correct Math node instead of
    assuming a single ``GREATER_THAN``.
    """
    ac = mat.get("alphaComp")
    if not ac or len(ac) < 5:
        return None
    try:
        comp0, ref0, op, comp1, ref1 = (
            int(ac[0]), int(ac[1]), int(ac[2]), int(ac[3]), int(ac[4]))
    except (TypeError, ValueError):
        return None
    return (max(0, min(COMPARE_ALWAYS, comp0)),
            max(0, min(255, ref0)),
            max(0, min(ALPHA_OP_XNOR, op)),
            max(0, min(COMPARE_ALWAYS, comp1)),
            max(0, min(255, ref1)))


def alpha_compare_constant(comp, ref):
    """``True``/``False`` when one GX compare always passes/fails.

    ``GEQUAL 0`` and ``LEQUAL 255`` are true for every 8-bit alpha, while
    ``LESS 0`` and ``GREATER 255`` are always false.  Recognizing these avoids
    redundant Math nodes for the common ``GEQUAL ref AND LEQUAL 255`` pattern.
    """
    if comp == COMPARE_ALWAYS:
        return True
    if comp == COMPARE_NEVER:
        return False
    if comp == COMPARE_GEQUAL and ref <= 0:
        return True
    if comp == COMPARE_LEQUAL and ref >= 255:
        return True
    if comp == COMPARE_LESS and ref <= 0:
        return False
    if comp == COMPARE_GREATER and ref >= 255:
        return False
    return None


def _alpha_compare_constant(info):
    """``True``/``False`` when the combined compare is constant, else ``None``."""
    comp0, ref0, op, comp1, ref1 = info
    a = alpha_compare_constant(comp0, ref0)
    b = alpha_compare_constant(comp1, ref1)
    if op == ALPHA_OP_AND:
        if a is False or b is False:
            return False
        if a is True and b is True:
            return True
        return None
    if op == ALPHA_OP_OR:
        if a is True or b is True:
            return True
        if a is False and b is False:
            return False
        return None
    if op == ALPHA_OP_XOR:
        if a is None or b is None:
            return None
        return a != b
    if op == ALPHA_OP_XNOR:
        if a is None or b is None:
            return None
        return a == b
    return None


def alpha_compare_always(info):
    """True when the combined GX compare accepts every fragment."""
    return info is not None and _alpha_compare_constant(info) is True


def alpha_test_reference(mat):
    """Primary GX alpha compare threshold, or ``None`` when it always passes.

    The full comparison is available from :func:`alpha_compare`.  This single
    reference is the value shown/edited in the panel and written back by the
    exporter; a two-sided compare keeps its second reference unchanged.
    """
    info = alpha_compare(mat)
    if info is None:
        return None
    constant = _alpha_compare_constant(info)
    if constant is True:
        return None
    comp0, ref0, _op, comp1, ref1 = info
    if constant is False:
        return ref0
    if comp0 not in (COMPARE_ALWAYS, COMPARE_NEVER):
        return ref0
    if comp1 not in (COMPARE_ALWAYS, COMPARE_NEVER):
        return ref1
    return ref0


def alpha_test_reference_slot(mat):
    """Which alpha compare reference :func:`alpha_test_reference` returns."""
    info = alpha_compare(mat)
    if info is None:
        return None
    comp0, _ref0, _op, comp1, _ref1 = info
    if comp0 not in (COMPARE_ALWAYS, COMPARE_NEVER):
        return 0
    if comp1 not in (COMPARE_ALWAYS, COMPARE_NEVER):
        return 1
    return 0


def render_mode_alpha_compare(mode, alpha_ref=128):
    """The GX alpha compare written by :func:`apply_render_mode`."""
    ref = max(0, min(255, int(alpha_ref)))
    if mode == RENDER_CUTOUT:
        return (COMPARE_GEQUAL, ref, ALPHA_OP_AND, COMPARE_LEQUAL, 255)
    if mode == RENDER_TRANSLUCENT:
        return (COMPARE_GREATER, ref, ALPHA_OP_AND, COMPARE_ALWAYS, 0)
    return None


def required_uv_sets(mat):
    """Indices (0-7) of UV sets referenced by the material's texgens."""
    used = set()
    n = mat.get("texGenCount", 0)
    for tc in mat.get("texCoord", [])[:n]:
        if tc and 4 <= tc[1] <= 11:
            used.add(tc[1] - 4)
    return sorted(used)


def uses_vertex_colors(mat):
    return any(c and c[1] == 1 for c in mat.get("colorChan", [])[:2 * max(1, mat.get("colorChanCount", 1))])


def blend_uses_alpha(mat):
    """True when the GX blend factors read the source/destination alpha."""
    op, source, destination = blend_equation(mat)
    if op != BLEND_BLEND:
        return False
    # Codes 2/3 also read framebuffer/source alpha for the alpha channel.
    return any(2 <= factor <= 7 for factor in (source, destination))


def blend_equation(mat):
    """Raw GX blend register ``(operation, source_field, destination_field)``.

    Codes 2/3 in the source field mean destination colour and in the
    destination field mean source colour.  Use :func:`blend_factors` for
    context-resolved semantic factors.
    """
    blend = mat.get("blend") or []
    if len(blend) < 4:
        return BLEND_NONE, FACTOR_ONE, FACTOR_ZERO
    try:
        return int(blend[0]), int(blend[1]), int(blend[2])
    except (TypeError, ValueError):
        return BLEND_NONE, FACTOR_ONE, FACTOR_ZERO


def source_blend_factor(code):
    try:
        code = max(0, min(7, int(code)))
    except (TypeError, ValueError):
        code = 0
    return _SOURCE_BLEND_FACTORS[code]


def destination_blend_factor(code):
    try:
        code = max(0, min(7, int(code)))
    except (TypeError, ValueError):
        code = 0
    return _DESTINATION_BLEND_FACTORS[code]


def blend_factors(mat):
    """``(operation, semantic source factor, semantic destination factor)``."""
    op, source, destination = blend_equation(mat)
    return (op, source_blend_factor(source),
            destination_blend_factor(destination))


def blend_kind(mat):
    """Classify the full GX blend equation into one preview kind.

    ``dstFactor = ZERO`` -> the framebuffer is replaced,
    ``dstFactor = ONE``  -> the source is added,
    any other factor     -> ordinary alpha/translucent blending,
    ``SUBTRACT``         -> its own framebuffer operation,
    ``LOGIC/MAX/MIN``    -> unsupported without the destination framebuffer.

    A source-field colour factor (raw code 2/3 = destination colour) still
    multiplies the framebuffer, so it is a translucent/filter equation even
    when the destination factor is ZERO or ONE.

    The alpha compare is a separate pre-blend test and is handled by
    :func:`classify_alpha` / :func:`alpha_test_reference`.
    """
    op, source, destination = blend_equation(mat)
    if op == BLEND_SUBTRACT:
        return BLEND_KIND_SUBTRACT
    if op == BLEND_BLEND:
        if source in (2, 3):
            # Destination-colour source factor: D * (S + dstFactor).
            return BLEND_KIND_TRANSLUCENT
        if destination == FACTOR_ZERO:
            return BLEND_KIND_REPLACE
        if destination == FACTOR_ONE:
            return BLEND_KIND_ADDITIVE
        return BLEND_KIND_TRANSLUCENT
    if op in (BLEND_LOGIC, BLEND_MAX, BLEND_MIN):
        return BLEND_KIND_UNSUPPORTED
    return BLEND_KIND_OPAQUE


def blend_is_additive(mat):
    """True when the destination framebuffer is kept and the source is added."""
    return blend_kind(mat) == BLEND_KIND_ADDITIVE


def blend_is_source_squared(mat):
    """GX has no source-colour source factor; code 2 is destination colour."""
    return False


def blend_is_subtract(mat):
    """True for GX_BM_SUBTRACT (framebuffer = destination - source).

    The subtract blend type ignores the source/destination factors: GX always
    computes ``dst - src`` (clamped per channel) for these materials.
    """
    return blend_kind(mat) == BLEND_KIND_SUBTRACT


def deep_copy(mat):
    return copy.deepcopy(mat)
