"""Wii U GX2 texture containers (Gfx2 / ``.gtx``) and surface decoding.

A ``.gtx`` file (also used by Twilight Princess HD) is a ``Gfx2`` block
container with one or more textures.  Each texture has a 156 byte
``GX2Texture`` descriptor followed by (optionally aligned) raw GX2 surface
data and mipmap data.  The pixel data is tiled by the Wii U GPU, so decoding
involves both the R600 macro/micro tile addressing used by GX2 and the
surface format conversion (including BCn block compression).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct

import numpy as np

from .common import J3DError
from .placeholder import (PLACEHOLDER_SIZE, placeholder_rgb565_values)

GFX2_HEADER_SIZE = 0x20
BLOCK_HEADER_SIZE = 0x20
TEXTURE_DESCRIPTOR_SIZE = 0x9C

# Gfx2 block types
BLOCK_END = 1
BLOCK_PADDING = 2
BLOCK_TEXTURE = 11
BLOCK_TEXTURE_DATA = 12
BLOCK_TEXTURE_MIPMAPS = 13

# GX2 surface formats (low byte of GX2Surface::format)
GX2_R8 = 0x01
GX2_R4_G4 = 0x02
GX2_R16 = 0x05
GX2_R16_F = 0x06
GX2_R8_G8 = 0x07
GX2_R5_G6_B5 = 0x08
GX2_R5_G5_B5_A1 = 0x0A
GX2_R4_G4_B4_A4 = 0x0B
GX2_A1_B5_G5_R5 = 0x0C
GX2_R32 = 0x0D
GX2_R32_F = 0x0E
GX2_R16_G16 = 0x0F
GX2_R16_G16_F = 0x10
GX2_R24_X8 = 0x11
GX2_R11_G11_B10 = 0x16
GX2_R10_G10_B10_A2 = 0x19
GX2_R8_G8_B8_A8 = 0x1A
GX2_A2_B10_G10_R10 = 0x1B
GX2_G8_X24 = 0x1C
GX2_R32_G32 = 0x1D
GX2_R32_G32_F = 0x1E
GX2_R16_G16_B16_A16 = 0x1F
GX2_R16_G16_B16_A16_F = 0x20
GX2_R32_G32_B32_A32 = 0x22
GX2_R32_G32_B32_A32_F = 0x23
GX2_BC1 = 0x31
GX2_BC2 = 0x32
GX2_BC3 = 0x33
GX2_BC4 = 0x34
GX2_BC5 = 0x35

# Bits per element/block, matching GX2/AddrLib.  Block compressed formats use
# a 4x4 pixel block as one element.
_BITS_PER_ELEMENT = {
    GX2_R8: 8,
    GX2_R4_G4: 8,
    GX2_R16: 16,
    GX2_R16_F: 16,
    GX2_R8_G8: 16,
    GX2_R5_G6_B5: 16,
    GX2_R5_G5_B5_A1: 16,
    GX2_R4_G4_B4_A4: 16,
    GX2_A1_B5_G5_R5: 16,
    GX2_R32: 32,
    GX2_R32_F: 32,
    GX2_R16_G16: 32,
    GX2_R16_G16_F: 32,
    GX2_R24_X8: 32,
    GX2_R11_G11_B10: 32,
    GX2_R10_G10_B10_A2: 32,
    GX2_R8_G8_B8_A8: 32,
    GX2_A2_B10_G10_R10: 32,
    GX2_G8_X24: 32,
    GX2_R32_G32: 64,
    GX2_R32_G32_F: 64,
    GX2_R16_G16_B16_A16: 64,
    GX2_R16_G16_B16_A16_F: 64,
    GX2_R32_G32_B32_A32: 128,
    GX2_R32_G32_B32_A32_F: 128,
    GX2_BC1: 64,
    GX2_BC2: 128,
    GX2_BC3: 128,
    GX2_BC4: 64,
    GX2_BC5: 128,
}

_BLOCK_FORMATS = {
    GX2_BC1: 8,
    GX2_BC2: 16,
    GX2_BC3: 16,
    GX2_BC4: 8,
    GX2_BC5: 16,
}

# R600 address library configuration used by GX2 on Wii U (gbAddrConfig
# 0x44902 in GX2CalcSurfaceSizeAndAlignment): 2 pipes, 4 banks, 256 byte pipe
# interleave, 2 KB sample split.
_NUM_PIPES = 2
_NUM_BANKS = 4
_GROUP_BITS = 8
_NUM_PIPE_BITS = 1
_NUM_BANK_BITS = 2
_PIPE_INTERLEAVE_BYTES = 256

# GX2Texture field names after the 16 GX2Surface header words.
_SURFACE_FIELDS = (
    "dim", "width", "height", "depth", "mip_levels", "format", "aa", "use",
    "image_size", "image_ptr", "mipmap_size", "mipmap_ptr", "tile_mode",
    "swizzle", "alignment", "pitch",
)


@dataclass
class GtxTexture:
    """One GX2Texture entry from a Gfx2 (``.gtx``) file."""

    dim: int = 1
    width: int = 0
    height: int = 0
    depth: int = 1
    mip_levels: int = 1
    format: int = GX2_R8_G8_B8_A8       # low byte (GX2SurfaceFormat)
    format_raw: int = GX2_R8_G8_B8_A8   # full u32 (high byte = surface type)
    aa: int = 0
    use: int = 1
    image_size: int = 0
    mipmap_size: int = 0
    tile_mode: int = 4
    swizzle: int = 0
    alignment: int = 0
    pitch: int = 0
    mip_level_offset: list[int] = field(default_factory=lambda: [0] * 13)
    view_first_mip: int = 0
    view_num_mips: int = 1
    view_first_slice: int = 0
    view_num_slices: int = 1
    comp_map: int = 0x00010203
    regs: list[int] = field(default_factory=lambda: [0] * 5)
    image: bytes = b""
    mipmaps: bytes = b""
    block_offset: int = 0
    descriptor_bytes: bytes = b""

    @property
    def format_type(self):
        return self.format_raw >> 8

    @property
    def format_name(self):
        return GX2_FORMAT_NAMES.get(self.format, f"0x{self.format:02X}")

    @property
    def is_block_compressed(self):
        return self.format in _BLOCK_FORMATS

    @property
    def bpp(self):
        return _BITS_PER_ELEMENT.get(self.format, 0)


GX2_FORMAT_NAMES = {
    GX2_R8: "R8",
    GX2_R4_G4: "R4_G4",
    GX2_R16: "R16",
    GX2_R16_F: "R16_F",
    GX2_R8_G8: "R8_G8",
    GX2_R5_G6_B5: "R5_G6_B5",
    GX2_R5_G5_B5_A1: "R5_G5_B5_A1",
    GX2_R4_G4_B4_A4: "R4_G4_B4_A4",
    GX2_A1_B5_G5_R5: "A1_B5_G5_R5",
    GX2_R16_G16: "R16_G16",
    GX2_R16_G16_F: "R16_G16_F",
    GX2_R32: "R32",
    GX2_R32_F: "R32_F",
    GX2_R24_X8: "R24_X8",
    GX2_R11_G11_B10: "R11_G11_B10",
    GX2_R10_G10_B10_A2: "R10_G10_B10_A2",
    GX2_A2_B10_G10_R10: "A2_B10_G10_R10",
    GX2_G8_X24: "G8_X24",
    GX2_R32_G32: "R32_G32",
    GX2_R32_G32_F: "R32_G32_F",
    GX2_R8_G8_B8_A8: "R8_G8_B8_A8",
    GX2_R16_G16_B16_A16: "R16_G16_B16_A16",
    GX2_R16_G16_B16_A16_F: "R16_G16_B16_A16_F",
    GX2_R32_G32_B32_A32: "R32_G32_B32_A32",
    GX2_R32_G32_B32_A32_F: "R32_G32_B32_A32_F",
    GX2_BC1: "BC1",
    GX2_BC2: "BC2",
    GX2_BC3: "BC3",
    GX2_BC4: "BC4",
    GX2_BC5: "BC5",
}

# Formats whose channels need more precision than the 8-bit RGBA pipeline.
GX2_PRECISE_FORMATS = frozenset((
    GX2_R16, GX2_R16_F, GX2_R32, GX2_R32_F,
    GX2_R16_G16, GX2_R16_G16_F, GX2_R24_X8, GX2_R11_G11_B10,
    GX2_R10_G10_B10_A2, GX2_A2_B10_G10_R10, GX2_G8_X24,
    GX2_R32_G32, GX2_R32_G32_F,
    GX2_R16_G16_B16_A16, GX2_R16_G16_B16_A16_F,
    GX2_R32_G32_B32_A32, GX2_R32_G32_B32_A32_F,
))


def format_needs_float(fmt):
    """Whether *fmt* carries precision beyond 8-bit RGBA."""
    return int(fmt) in GX2_PRECISE_FORMATS


def _parse_texture_descriptor(payload, offset=0):
    if len(payload) < TEXTURE_DESCRIPTOR_SIZE:
        raise J3DError("Gfx2 texture header block is truncated")
    values = struct.unpack_from(">39I", payload, offset)
    tex = GtxTexture()
    for index, name in enumerate(_SURFACE_FIELDS):
        setattr(tex, name, values[index])
    tex.format_raw = int(values[5])
    tex.format = tex.format_raw & 0xFF
    tex.mip_levels = max(1, tex.mip_levels)
    tex.depth = max(1, tex.depth)
    tex.mip_level_offset = list(values[16:29])
    tex.view_first_mip = values[29]
    tex.view_num_mips = values[30]
    tex.view_first_slice = values[31]
    tex.view_num_slices = values[32]
    tex.comp_map = values[33]
    tex.regs = list(values[34:39])
    return tex


def parse_gtx(data, label="GTX"):
    """Parse a Gfx2 ``.gtx`` file and return its :class:`GtxTexture` list."""
    data = bytes(data)
    if len(data) < GFX2_HEADER_SIZE or data[:4] != b"Gfx2":
        raise J3DError(f"{label}: not a Gfx2 texture file")
    header_size = struct.unpack_from(">I", data, 4)[0]
    if header_size < GFX2_HEADER_SIZE:
        raise J3DError(f"{label}: invalid Gfx2 header size {header_size}")

    groups = []  # Each descriptor with its own data / mipmap blocks.
    pos = header_size
    while pos + BLOCK_HEADER_SIZE <= len(data):
        if data[pos:pos + 4] != b"BLK{":
            raise J3DError(f"{label}: invalid block header at 0x{pos:X}")
        _size, _major, _minor, block_type, data_size = struct.unpack_from(
            ">IIIII", data, pos + 4)
        start = pos + BLOCK_HEADER_SIZE
        end = start + data_size
        if end > len(data):
            raise J3DError(
                f"{label}: block at 0x{pos:X} is truncated "
                f"(needs {data_size} bytes, {len(data) - start} available)")
        payload = data[start:end]
        block_offset = pos
        pos = end
        if block_type == BLOCK_END:
            break
        if block_type == BLOCK_PADDING:
            continue
        if block_type == BLOCK_TEXTURE:
            groups.append({
                "descriptor": payload,
                "block_offset": block_offset,
                "image": None,
                "mipmaps": None,
            })
        elif block_type == BLOCK_TEXTURE_DATA:
            for group in groups:
                if group["image"] is None:
                    group["image"] = payload
                    break
            else:
                raise J3DError(
                    f"{label}: texture data block without a texture header")
        elif block_type == BLOCK_TEXTURE_MIPMAPS:
            # Attach to the most recent texture that already received its
            # image data: textures without mipmaps have no block at all, so
            # global list indices would shift every following texture.
            for group in reversed(groups):
                if (group["image"] is not None
                        and group["mipmaps"] is None):
                    group["mipmaps"] = payload
                    break
            else:
                raise J3DError(
                    f"{label}: texture mipmap block without a texture header")
        # Shader blocks are ignored; Gfx2 files can contain both shaders and
        # textures, only the texture blocks are of interest here.
    else:
        raise J3DError(f"{label}: Gfx2 block list has no end block")

    if any(group["image"] is None for group in groups):
        raise J3DError(
            f"{label}: wrong number of texture data blocks "
            f"({sum(1 for g in groups if g['image'] is not None)} "
            f"for {len(groups)} textures)")

    textures = []
    for group in groups:
        descriptor = group["descriptor"]
        tex = _parse_texture_descriptor(descriptor)
        tex.descriptor_bytes = bytes(descriptor[:TEXTURE_DESCRIPTOR_SIZE])
        tex.image = group["image"]
        tex.mipmaps = group["mipmaps"] or b""
        tex.block_offset = group["block_offset"]
        textures.append(tex)
    return textures


def _micro_pixel_index(x, y, bpp):
    """Element index within an 8x8 micro tile (displayable tile layout)."""
    x0 = x & 1
    x1 = (x >> 1) & 1
    x2 = (x >> 2) & 1
    y0 = y & 1
    y1 = (y >> 1) & 1
    y2 = (y >> 2) & 1
    if bpp == 8:
        bits = (x0, x1, x2, y1, y0, y2)
    elif bpp == 16:
        bits = (x0, x1, x2, y0, y1, y2)
    elif bpp == 64:
        bits = (x0, y0, x1, x2, y1, y2)
    elif bpp == 128:
        bits = (y0, x0, x1, x2, y1, y2)
    else:  # 32, 96 and anything else uses the 32-bit layout
        bits = (x0, x1, y0, x2, y1, y2)
    result = np.zeros_like(x, dtype=np.int64)
    for shift, bit in enumerate(bits):
        result |= (bit.astype(np.int64) << shift)
    return result


def _macro_address(x, y, bpp, pitch, swizzle, aspect=1):
    """Byte address of 2D macro-tiled elements (THIN1/THIN2/THIN4)."""
    pixel = _micro_pixel_index(x & 7, y & 7, bpp)
    x3 = (x >> 3) & 1
    x4 = (x >> 4) & 1
    y3 = (y >> 3) & 1
    y4 = (y >> 4) & 1
    pipe = (y3 ^ x3).astype(np.int64)
    # Bank selection (R600, 4 banks, 2 pipes, no optimal bank swap).
    ty = y >> 1
    ty3 = (ty >> 3) & 1
    ty4 = (ty >> 4) & 1
    bank = ((ty4 ^ x3) | ((ty3 ^ x4) << 1)).astype(np.int64)

    # Bank/pipe rotation from the GX2 swizzle field.  Byte 1 of the field is
    # the base 256-byte swizzle value (bits 8..15).
    base256 = (int(swizzle) >> 8) & 0xFF
    pipe_sw = (base256 // (_PIPE_INTERLEAVE_BYTES >> 8)) & (_NUM_PIPES - 1)
    bank_sw = ((base256 // (_PIPE_INTERLEAVE_BYTES >> 8)) // _NUM_PIPES) & (_NUM_BANKS - 1)
    bank_pipe = (pipe + _NUM_PIPES * bank) ^ (pipe_sw + _NUM_PIPES * bank_sw)
    bank_pipe &= _NUM_PIPES * _NUM_BANKS - 1
    pipe = bank_pipe & (_NUM_PIPES - 1)
    bank = bank_pipe >> _NUM_PIPE_BITS

    macro_width = 8 * _NUM_BANKS // aspect
    macro_height = 8 * _NUM_PIPES * aspect
    macro_tiles_per_row = pitch // macro_width
    macro_tile_bytes = bpp * macro_height * macro_width // 8
    macro_x = x // macro_width
    macro_y = y // macro_height
    macro_offset = macro_tile_bytes * (macro_x + macro_tiles_per_row * macro_y)
    element_offset = (bpp * pixel) // 8

    total = element_offset + (macro_offset >> (_NUM_BANK_BITS + _NUM_PIPE_BITS))
    group_mask = (1 << _GROUP_BITS) - 1
    offset_high = (total & ~group_mask) << (_NUM_BANK_BITS + _NUM_PIPE_BITS)
    offset_low = total & group_mask
    bank_bits = bank << (_NUM_PIPE_BITS + _GROUP_BITS)
    pipe_bits = pipe << _GROUP_BITS
    return (bank_bits | pipe_bits | offset_low | offset_high).astype(np.int64)


def _micro_address(x, y, bpp, pitch):
    pixel = _micro_pixel_index(x & 7, y & 7, bpp)
    micro_tile_bytes = bpp * 64 // 8
    micro_tiles_per_row = pitch // 8
    tile_offset = micro_tile_bytes * ((x // 8) + (y // 8) * micro_tiles_per_row)
    return tile_offset + (bpp * pixel) // 8


def _surface_offsets(tile_mode, x, y, bpp, pitch, swizzle):
    """Return byte offsets for element/block coordinates *x*, *y*."""
    if tile_mode == 0:  # Default resolves to 2D tiled thin1 on Wii U
        tile_mode = 4
    if tile_mode == 16 or tile_mode == 1:  # Linear special / linear aligned
        return (y * pitch + x) * (bpp // 8)
    if tile_mode == 2 or tile_mode == 3:  # Tiled 1D thin/thick
        return _micro_address(x, y, bpp, pitch)
    if tile_mode == 4 or tile_mode == 7 or tile_mode == 8 or tile_mode == 11:
        aspect = 1
    elif tile_mode == 5 or tile_mode == 9:
        aspect = 2
    elif tile_mode == 6 or tile_mode == 10:
        aspect = 4
    else:
        raise J3DError(f"Unsupported GX2 tile mode {tile_mode}")
    return _macro_address(x, y, bpp, pitch, swizzle, aspect=aspect)


def _apply_comp_map_float(raw, comp_map):
    """Apply GX2Texture::compMap selectors to float RGBA data."""
    if comp_map == 0x00010203:
        return raw
    selectors = (
        (comp_map >> 24) & 0xFF,
        (comp_map >> 16) & 0xFF,
        (comp_map >> 8) & 0xFF,
        comp_map & 0xFF,
    )
    out = np.empty_like(raw)
    for channel, selector in enumerate(selectors):
        if selector < 4:
            out[..., channel] = raw[..., selector]
        elif selector == 4:
            out[..., channel] = 0.0
        elif selector == 5:
            out[..., channel] = 1.0
        else:
            raise J3DError(f"Unsupported GX2 component map selector {selector:#x}")
    return out


def _raw_from_comp_map_float(rgba, comp_map):
    """Inverse of :func:`_apply_comp_map_float` on float RGBA data."""
    comp_map = int(comp_map)
    arr = np.ascontiguousarray(rgba, dtype=np.float64)
    if comp_map == 0x00010203:
        return arr
    height, width = arr.shape[:2]
    raw = np.zeros((height, width, 4), np.float64)
    selectors = (
        (comp_map >> 24) & 0xFF,
        (comp_map >> 16) & 0xFF,
        (comp_map >> 8) & 0xFF,
        comp_map & 0xFF,
    )
    assigned = [False] * 4
    for out_channel, selector in enumerate(selectors):
        if selector < 4 and not assigned[selector]:
            raw[..., selector] = arr[..., out_channel]
            assigned[selector] = True
    return raw


def _gather_le(rawbytes, dtype):
    count = rawbytes.shape[-1]
    itemsize = np.dtype(dtype).itemsize
    channels = count // itemsize
    flat = np.ascontiguousarray(rawbytes).reshape(-1, count)
    return flat.view(dtype).reshape(rawbytes.shape[:-1] + (channels,))


def _decode_uf_codes(codes, mantissa_bits):
    codes = np.asarray(codes, dtype=np.uint32)
    mask = (1 << mantissa_bits) - 1
    scale = float(1 << mantissa_bits)
    exponent = ((codes >> mantissa_bits) & 0x1F).astype(np.int32)
    mantissa = (codes & mask).astype(np.float64)
    normal = (1.0 + mantissa / scale) * np.exp2(exponent - 15.0)
    subnormal = (mantissa / scale) * np.exp2(-14.0)
    return np.where(exponent == 0, subnormal, normal)


def _encode_uf_codes(values, mantissa_bits):
    values = np.asarray(values, dtype=np.float64)
    scale_int = 1 << mantissa_bits
    scale = float(scale_int)
    codes = np.zeros(values.shape, np.uint32)
    finite = np.isfinite(values)
    positive = finite & (values > 0.0)
    if not np.any(positive):
        return codes
    vv = values[positive]
    fractions, exponents = np.frexp(vv)
    exp = exponents.astype(np.int32) - 1
    frac = 2.0 * fractions - 1.0
    mant = np.rint(frac * scale).astype(np.int64)
    carry = mant >= scale_int
    mant = np.where(carry, 0, mant)
    exp = exp + carry.astype(np.int32)
    exp_field = exp + 15
    sub_code = np.rint(vv * (2.0 ** 14) * scale).astype(np.int64)
    sub_carry = sub_code >= scale_int
    sub_field = np.where(sub_carry, 1, 0).astype(np.int64)
    sub_mant = np.where(sub_carry, 0, sub_code)
    is_sub = exp_field <= 0
    clipped_exp = np.clip(exp_field, 1, 31).astype(np.int64)
    normal_code = (clipped_exp << mantissa_bits) | (mant & (scale_int - 1))
    overflow = exp_field > 31
    normal_code = np.where(
        overflow, (31 << mantissa_bits) | (scale_int - 1), normal_code)
    sub_value = (sub_field << mantissa_bits) | (sub_mant & (scale_int - 1))
    code = np.where(is_sub, sub_value, normal_code)
    codes[positive] = np.clip(code, 0, 0xFFFFFFFF).astype(np.uint32)
    return codes


def _decode_raw_pixels_float(data, offsets, fmt):
    """Decode raw GX2 surface data to float64 RGBA (before compMap)."""
    fmt = int(fmt)
    shape = offsets.shape
    raw = np.zeros(shape + (4,), np.float64)
    raw[..., 3] = 1.0
    if fmt == GX2_R8:
        raw[..., 0] = _gather_bytes(data, offsets, 1)[..., 0] / 255.0
    elif fmt == GX2_R4_G4:
        v = _gather_bytes(data, offsets, 1)[..., 0]
        raw[..., 0] = (v & 0x0F) / 15.0
        raw[..., 1] = (v >> 4) / 15.0
    elif fmt == GX2_R16:
        v = _gather_le(_gather_bytes(data, offsets, 2), "<u2")[..., 0]
        raw[..., 0] = v.astype(np.float64) / 65535.0
    elif fmt == GX2_R16_F:
        v = _gather_le(_gather_bytes(data, offsets, 2), "<f2")[..., 0]
        raw[..., 0] = v.astype(np.float64)
    elif fmt == GX2_R8_G8:
        b = _gather_bytes(data, offsets, 2)
        raw[..., 0] = b[..., 0] / 255.0
        raw[..., 1] = b[..., 1] / 255.0
    elif fmt == GX2_R5_G6_B5:
        v = _gather_le(_gather_bytes(data, offsets, 2), "<u2")[..., 0]
        v = v.astype(np.uint32)
        raw[..., 0] = ((v >> 11) & 0x1F) / 31.0
        raw[..., 1] = ((v >> 5) & 0x3F) / 63.0
        raw[..., 2] = (v & 0x1F) / 31.0
    elif fmt == GX2_R5_G5_B5_A1:
        v = _gather_le(_gather_bytes(data, offsets, 2), "<u2")[..., 0]
        v = v.astype(np.uint32)
        raw[..., 0] = ((v >> 11) & 0x1F) / 31.0
        raw[..., 1] = ((v >> 6) & 0x1F) / 31.0
        raw[..., 2] = ((v >> 1) & 0x1F) / 31.0
        raw[..., 3] = (v & 1).astype(np.float64)
    elif fmt == GX2_R4_G4_B4_A4:
        v = _gather_le(_gather_bytes(data, offsets, 2), "<u2")[..., 0]
        v = v.astype(np.uint32)
        raw[..., 0] = ((v >> 12) & 0xF) / 15.0
        raw[..., 1] = ((v >> 8) & 0xF) / 15.0
        raw[..., 2] = ((v >> 4) & 0xF) / 15.0
        raw[..., 3] = (v & 0xF) / 15.0
    elif fmt == GX2_A1_B5_G5_R5:
        v = _gather_le(_gather_bytes(data, offsets, 2), "<u2")[..., 0]
        v = v.astype(np.uint32)
        raw[..., 0] = (v & 0x1F) / 31.0
        raw[..., 1] = ((v >> 5) & 0x1F) / 31.0
        raw[..., 2] = ((v >> 10) & 0x1F) / 31.0
        raw[..., 3] = ((v >> 15) & 1).astype(np.float64)
    elif fmt == GX2_R32:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<u4")[..., 0]
        raw[..., 0] = v.astype(np.float64) / 4294967295.0
    elif fmt == GX2_R32_F:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<f4")[..., 0]
        raw[..., 0] = v.astype(np.float64)
    elif fmt == GX2_R16_G16:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<u2")
        raw[..., 0] = v[..., 0].astype(np.float64) / 65535.0
        raw[..., 1] = v[..., 1].astype(np.float64) / 65535.0
    elif fmt == GX2_R16_G16_F:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<f2")
        raw[..., 0] = v[..., 0].astype(np.float64)
        raw[..., 1] = v[..., 1].astype(np.float64)
    elif fmt == GX2_R24_X8:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<u4")[..., 0]
        raw[..., 0] = ((v >> 8) & 0xFFFFFF).astype(np.float64) / 16777215.0
    elif fmt == GX2_R11_G11_B10:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<u4")[..., 0]
        raw[..., 0] = _decode_uf_codes((v >> 21) & 0x7FF, 6)
        raw[..., 1] = _decode_uf_codes((v >> 10) & 0x7FF, 6)
        raw[..., 2] = _decode_uf_codes(v & 0x3FF, 5)
    elif fmt == GX2_R10_G10_B10_A2:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<u4")[..., 0]
        raw[..., 0] = ((v >> 22) & 0x3FF) / 1023.0
        raw[..., 1] = ((v >> 12) & 0x3FF) / 1023.0
        raw[..., 2] = ((v >> 2) & 0x3FF) / 1023.0
        raw[..., 3] = (v & 0x3) / 3.0
    elif fmt == GX2_R8_G8_B8_A8:
        raw[...] = _gather_bytes(data, offsets, 4) / 255.0
    elif fmt == GX2_A2_B10_G10_R10:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<u4")[..., 0]
        raw[..., 0] = (v & 0x3FF) / 1023.0
        raw[..., 1] = ((v >> 10) & 0x3FF) / 1023.0
        raw[..., 2] = ((v >> 20) & 0x3FF) / 1023.0
        raw[..., 3] = ((v >> 30) & 0x3) / 3.0
    elif fmt == GX2_G8_X24:
        v = _gather_le(_gather_bytes(data, offsets, 4), "<u4")[..., 0]
        raw[..., 1] = ((v >> 24) & 0xFF) / 255.0
    elif fmt == GX2_R32_G32:
        v = _gather_le(_gather_bytes(data, offsets, 8), "<u4")
        raw[..., 0] = v[..., 0].astype(np.float64) / 4294967295.0
        raw[..., 1] = v[..., 1].astype(np.float64) / 4294967295.0
    elif fmt == GX2_R32_G32_F:
        v = _gather_le(_gather_bytes(data, offsets, 8), "<f4")
        raw[..., 0] = v[..., 0].astype(np.float64)
        raw[..., 1] = v[..., 1].astype(np.float64)
    elif fmt == GX2_R16_G16_B16_A16:
        v = _gather_le(_gather_bytes(data, offsets, 8), "<u2")
        raw[...] = v.astype(np.float64) / 65535.0
    elif fmt == GX2_R16_G16_B16_A16_F:
        v = _gather_le(_gather_bytes(data, offsets, 8), "<f2")
        raw[...] = v.astype(np.float64)
    elif fmt == GX2_R32_G32_B32_A32:
        v = _gather_le(_gather_bytes(data, offsets, 16), "<u4")
        raw[...] = v.astype(np.float64) / 4294967295.0
    elif fmt == GX2_R32_G32_B32_A32_F:
        v = _gather_le(_gather_bytes(data, offsets, 16), "<f4")
        raw[...] = v.astype(np.float64)
    else:
        raise J3DError(f"Unsupported GX2 texture format 0x{fmt:02X}")
    return raw


def _apply_comp_map(raw, comp_map):
    """Apply GX2Texture::compMap channel selectors to raw RGBA bytes."""
    if comp_map == 0x00010203:
        return raw
    selectors = (
        (comp_map >> 24) & 0xFF,
        (comp_map >> 16) & 0xFF,
        (comp_map >> 8) & 0xFF,
        comp_map & 0xFF,
    )
    out = np.empty_like(raw)
    for channel, selector in enumerate(selectors):
        if selector < 4:
            out[..., channel] = raw[..., selector]
        elif selector == 4:
            out[..., channel] = 0
        elif selector == 5:
            out[..., channel] = 255
        else:
            raise J3DError(f"Unsupported GX2 component map selector {selector:#x}")
    return out


def _gather_bytes(data, offsets, count):
    offsets = np.asarray(offsets, dtype=np.int64)
    if offsets.size and int(offsets.max()) + count > len(data):
        raise J3DError(
            "GX2 texture data is truncated for its descriptor "
            f"(need {int(offsets.max()) + count} bytes, have {len(data)})")
    source = np.frombuffer(data, np.uint8)
    if count == 1:
        return source[offsets]
    return source[offsets[..., None] + np.arange(count, dtype=np.int64)]


def _expand5(v):
    return ((v << 3) | (v >> 2)).astype(np.uint8)


def _expand6(v):
    return ((v << 2) | (v >> 4)).astype(np.uint8)


def _u16_le(data, offsets):
    b = _gather_bytes(data, offsets, 2)
    return b[..., 0].astype(np.uint16) | (b[..., 1].astype(np.uint16) << 8)


def _decode_bc1_blocks(blocks, force_four=False):
    """Vectorised BC1 color block decode.  blocks: (..., 8) uint8.

    Returns ``(..., 4, 4, 4)`` RGBA uint8.  BC2/BC3 color blocks always use
    the four-color mode, hence *force_four*.
    """
    c0 = blocks[..., 0].astype(np.uint16) | (blocks[..., 1].astype(np.uint16) << 8)
    c1 = blocks[..., 2].astype(np.uint16) | (blocks[..., 3].astype(np.uint16) << 8)
    r0 = _expand5(c0 >> 11); g0 = _expand6((c0 >> 5) & 0x3F); b0 = _expand5(c0 & 0x1F)
    r1 = _expand5(c1 >> 11); g1 = _expand6((c1 >> 5) & 0x3F); b1 = _expand5(c1 & 0x1F)
    four = (c0 > c1) | bool(force_four)
    p0 = np.stack([r0, g0, b0, np.full_like(r0, 255)], -1).astype(np.int32)
    p1 = np.stack([r1, g1, b1, np.full_like(r1, 255)], -1).astype(np.int32)
    p2 = np.empty_like(p0); p3 = np.empty_like(p0)
    p2[..., :3] = np.where(four[..., None],
                           (2 * p0[..., :3] + p1[..., :3]) // 3,
                           (p0[..., :3] + p1[..., :3]) // 2)
    p2[..., 3] = 255
    p3[..., :3] = np.where(four[..., None],
                           (p0[..., :3] + 2 * p1[..., :3]) // 3, 0)
    p3[..., 3] = np.where(four, 255, 0)
    palette = np.stack([p0, p1, p2, p3], -2).astype(np.uint8)  # (...,4,4)
    indices = np.empty(blocks.shape[:-1] + (16,), np.int64)
    rows = blocks[..., 4:8]
    for y in range(4):
        row = rows[..., y]
        for x in range(4):
            indices[..., y * 4 + x] = (row >> (2 * x)) & 3
    out = np.take_along_axis(palette, indices[..., None], axis=-2)
    return out.reshape(blocks.shape[:-1] + (4, 4, 4))


def _decode_bc_alpha_block(blocks):
    """BC3/BC4 8-byte interpolated single-channel block -> (...,4,4) uint8."""
    a0 = blocks[..., 0].astype(np.int32)
    a1 = blocks[..., 1].astype(np.int32)
    bits = (blocks[..., 2].astype(np.uint64)
            | (blocks[..., 3].astype(np.uint64) << 8)
            | (blocks[..., 4].astype(np.uint64) << 16)
            | (blocks[..., 5].astype(np.uint64) << 24)
            | (blocks[..., 6].astype(np.uint64) << 32)
            | (blocks[..., 7].astype(np.uint64) << 40))
    eight = a0 > a1
    palette = np.empty(blocks.shape[:-1] + (8,), np.int32)
    palette[..., 0] = a0
    palette[..., 1] = a1
    # 8-value mode: a2..a7 interpolate between a0 and a1.
    for j in range(1, 7):
        palette[..., 1 + j] = ((7 - j) * a0 + j * a1) // 7
    # 6-value mode: a2..a5 interpolate, a6 = 0, a7 = 255.
    six_two = (4 * a0 + a1) // 5
    six_three = (3 * a0 + 2 * a1) // 5
    six_four = (2 * a0 + 3 * a1) // 5
    six_five = (a0 + 4 * a1) // 5
    palette[..., 2] = np.where(eight, palette[..., 2], six_two)
    palette[..., 3] = np.where(eight, palette[..., 3], six_three)
    palette[..., 4] = np.where(eight, palette[..., 4], six_four)
    palette[..., 5] = np.where(eight, palette[..., 5], six_five)
    palette[..., 6] = np.where(eight, palette[..., 6], 0)
    palette[..., 7] = np.where(eight, palette[..., 7], 255)
    indices = np.empty(blocks.shape[:-1] + (16,), np.int64)
    for i in range(16):
        indices[..., i] = ((bits >> (3 * i)) & 7).astype(np.int64)
    values = np.take_along_axis(palette[..., None], indices[..., None], axis=-2)
    return values.reshape(blocks.shape[:-1] + (4, 4)).astype(np.uint8)


def _decode_bc_blocks(blocks, fmt):
    """Decode BCn blocks (..., block_bytes) to (...,4,4,4) uint8."""
    if fmt == GX2_BC1:
        return _decode_bc1_blocks(blocks)
    if fmt == GX2_BC2:
        # Explicit 4-bit alpha values, two texels per byte, low nibble first.
        alpha_bytes = blocks[..., 0:8].reshape(blocks.shape[:-1] + (4, 2))
        alpha = np.empty(blocks.shape[:-1] + (4, 4), np.uint8)
        for y in range(4):
            for x in range(4):
                byte = alpha_bytes[..., y, x // 2]
                nibble = (byte >> (4 * (x & 1))) & 0x0F
                alpha[..., y, x] = nibble * 17
        color = _decode_bc1_blocks(blocks[..., 8:16], force_four=True)
        color[..., 3] = alpha
        return color
    if fmt == GX2_BC3:
        color = _decode_bc1_blocks(blocks[..., 8:16], force_four=True)
        color[..., 3] = _decode_bc_alpha_block(blocks[..., 0:8])
        return color
    if fmt == GX2_BC4:
        out = np.zeros(blocks.shape[:-1] + (4, 4, 4), np.uint8)
        out[..., 0] = _decode_bc_alpha_block(blocks)
        out[..., 3] = 255
        return out
    if fmt == GX2_BC5:
        out = np.zeros(blocks.shape[:-1] + (4, 4, 4), np.uint8)
        out[..., 0] = _decode_bc_alpha_block(blocks[..., 0:8])
        out[..., 1] = _decode_bc_alpha_block(blocks[..., 8:16])
        out[..., 3] = 255
        return out
    raise J3DError(f"Unsupported GX2 block format 0x{fmt:02X}")


def _decode_raw_pixels(data, offsets, fmt):
    raw = np.zeros(offsets.shape + (4,), np.uint8)
    if fmt == GX2_R8:
        raw[..., 0] = _gather_bytes(data, offsets, 1)
        raw[..., 2] = 0
        raw[..., 3] = 255
    elif fmt == GX2_R4_G4:
        v = _gather_bytes(data, offsets, 1)
        # R4 is the low nibble, G4 the high nibble (validated against GC IA4
        # assets where comp_map selects RGB=R and alpha=G).
        raw[..., 0] = (v & 0x0F) * 17
        raw[..., 1] = (v >> 4) * 17
        raw[..., 3] = 255
    elif fmt == GX2_R8_G8:
        b = _gather_bytes(data, offsets, 2)
        raw[..., 0] = b[..., 0]
        raw[..., 1] = b[..., 1]
        raw[..., 3] = 255
    elif fmt == GX2_R5_G6_B5:
        v = _u16_le(data, offsets)
        raw[..., 0] = _expand5((v >> 11) & 0x1F)
        raw[..., 1] = _expand6((v >> 5) & 0x3F)
        raw[..., 2] = _expand5(v & 0x1F)
        raw[..., 3] = 255
    elif fmt == GX2_R16:
        v = _u16_le(data, offsets).astype(np.uint32)
        raw[..., 0] = ((v * 255 + 32767) // 65535).astype(np.uint8)
        raw[..., 3] = 255
    elif fmt == GX2_R16_F:
        v = _u16_le(data, offsets).astype(np.uint16)
        f = v.view(np.float16).astype(np.float32)
        raw[..., 0] = np.clip(np.rint(np.nan_to_num(f) * 255.0), 0, 255).astype(np.uint8)
        raw[..., 3] = 255
    elif fmt == GX2_R16_G16:
        b = _gather_bytes(data, offsets, 4)
        for c in range(2):
            v = b[..., c * 2].astype(np.uint32) | (b[..., c * 2 + 1].astype(np.uint32) << 8)
            raw[..., c] = ((v * 255 + 32767) // 65535).astype(np.uint8)
        raw[..., 3] = 255
    elif fmt == GX2_R16_G16_F:
        b = _gather_bytes(data, offsets, 4)
        for c in range(2):
            u = b[..., c * 2].astype(np.uint16) | (b[..., c * 2 + 1].astype(np.uint16) << 8)
            f = u.view(np.float16).astype(np.float32)
            raw[..., c] = np.clip(np.rint(np.nan_to_num(f) * 255.0), 0, 255).astype(np.uint8)
        raw[..., 3] = 255
    elif fmt == GX2_R8_G8_B8_A8:
        b = _gather_bytes(data, offsets, 4)
        raw[...] = b
    elif fmt == GX2_R16_G16_B16_A16:
        b = _gather_bytes(data, offsets, 8)
        for c in range(4):
            v = b[..., c * 2].astype(np.uint32) | (b[..., c * 2 + 1].astype(np.uint32) << 8)
            raw[..., c] = ((v * 255 + 32767) // 65535).astype(np.uint8)
    elif fmt == GX2_R16_G16_B16_A16_F:
        b = _gather_bytes(data, offsets, 8)
        for c in range(4):
            u = b[..., c * 2].astype(np.uint16) | (b[..., c * 2 + 1].astype(np.uint16) << 8)
            f = u.view(np.float16).astype(np.float32)
            raw[..., c] = np.clip(np.rint(np.nan_to_num(f) * 255.0), 0, 255).astype(np.uint8)
    elif fmt == GX2_R5_G5_B5_A1:
        v = _u16_le(data, offsets)
        raw[..., 0] = _expand5((v >> 11) & 0x1F)
        raw[..., 1] = _expand5((v >> 6) & 0x1F)
        raw[..., 2] = _expand5((v >> 1) & 0x1F)
        raw[..., 3] = np.where((v & 1) != 0, 255, 0).astype(np.uint8)
    elif fmt == GX2_R4_G4_B4_A4:
        v = _gather_bytes(data, offsets, 2)
        w = v[..., 0].astype(np.uint16) | (v[..., 1].astype(np.uint16) << 8)
        raw[..., 0] = ((w >> 12) & 0xF) * 17
        raw[..., 1] = ((w >> 8) & 0xF) * 17
        raw[..., 2] = ((w >> 4) & 0xF) * 17
        raw[..., 3] = (w & 0xF) * 17
    elif fmt == GX2_A1_B5_G5_R5:
        v = _u16_le(data, offsets).astype(np.uint32)
        raw[..., 0] = _expand5((v & 0x1F).astype(np.int32))
        raw[..., 1] = _expand5(((v >> 5) & 0x1F).astype(np.int32))
        raw[..., 2] = _expand5(((v >> 10) & 0x1F).astype(np.int32))
        raw[..., 3] = np.where(((v >> 15) & 1) != 0, 255, 0).astype(np.uint8)
    else:
        raise J3DError(f"Unsupported GX2 texture format 0x{fmt:02X}")
    return raw


def _gtx_level_data(texture, level, grid_w, grid_h):
    if level == 0:
        return (texture.image, texture.tile_mode, texture.pitch,
                texture.swizzle)
    if not texture.mipmaps:
        raise J3DError(f"GX2 texture has no data for mip level {level}")
    if level == 1:
        offset = 0
    elif level - 1 < len(texture.mip_level_offset):
        offset = int(texture.mip_level_offset[level - 1])
    else:
        raise J3DError(f"GX2 mip level {level} has no offset entry")
    if offset >= len(texture.mipmaps):
        raise J3DError(f"GX2 mip level {level} offset is out of range")
    data = texture.mipmaps[offset:]
    tile_mode = texture.tile_mode
    pitch = None
    swizzle = None
    try:
        layout = calc_gtx_layout(
            texture.width, texture.height, texture.format,
            texture.mip_levels, tile_mode=texture.tile_mode,
            swizzle=texture.swizzle, alignment=texture.alignment,
            comp_map=texture.comp_map, pitch=texture.pitch)
        level_layout = layout["levels"][level]
        tile_mode = level_layout["tile_mode"]
        pitch = level_layout["pitch"]
        swizzle = level_layout["swizzle"]
    except (J3DError, KeyError, IndexError):
        pitch = None
    if pitch is None:
        if texture.tile_mode in (1, 16):
            pitch = grid_w
            swizzle = 0
        else:
            raise J3DError("Decoding tiled GX2 mip levels is not supported")
    return data, tile_mode, pitch, swizzle


def _validate_gtx_texture(texture, level):
    if not isinstance(texture, GtxTexture):
        raise J3DError("decode_gtx_texture expects a GtxTexture")
    if texture.dim != 1:
        raise J3DError(f"Unsupported GX2 texture dimension {texture.dim}")
    if texture.depth not in (0, 1):
        raise J3DError("GX2 array/volume textures are not supported")
    level = int(level)
    if level < 0 or level >= texture.mip_levels:
        raise J3DError(f"GX2 mip level {level} is out of range")
    return level


def decode_gtx_texture_float(texture, level=0):
    """Decode one mip level to float64 RGBA.

    UNORM formats are normalized to 0..1; float formats keep their actual
    floating-point values (including HDR values outside 0..1).
    """
    level = _validate_gtx_texture(texture, level)
    fmt = int(texture.format)
    if fmt not in _BITS_PER_ELEMENT:
        raise J3DError(
            f"Unsupported GX2 texture format 0x{texture.format_raw:X} "
            f"({texture.format_name})")
    if not format_needs_float(fmt):
        return (decode_gtx_texture(texture, level).astype(np.float64)
                / 255.0)
    width = max(1, texture.width >> level)
    height = max(1, texture.height >> level)
    grid_w, grid_h = width, height
    data, tile_mode, pitch, swizzle = _gtx_level_data(
        texture, level, grid_w, grid_h)
    if not data:
        return np.zeros((height, width, 4), np.float64)
    xs, ys = np.meshgrid(np.arange(grid_w, dtype=np.int64),
                         np.arange(grid_h, dtype=np.int64))
    offsets = _surface_offsets(
        tile_mode, xs, ys, int(_BITS_PER_ELEMENT[fmt]),
        int(pitch), int(swizzle))
    raw = _decode_raw_pixels_float(data, offsets, fmt)
    return np.ascontiguousarray(
        _apply_comp_map_float(raw, int(texture.comp_map)))


def decode_gtx_texture(texture, level=0):
    """Decode one mip level of *texture* to ``(height, width, 4)`` RGBA8."""
    level = _validate_gtx_texture(texture, level)
    if format_needs_float(texture.format):
        values = decode_gtx_texture_float(texture, level)
        return np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)

    width = max(1, texture.width >> level)
    height = max(1, texture.height >> level)
    fmt = texture.format
    if fmt not in _BITS_PER_ELEMENT:
        raise J3DError(
            f"Unsupported GX2 texture format 0x{texture.format_raw:X} "
            f"({texture.format_name})")
    bpp = _BITS_PER_ELEMENT[fmt]
    is_bc = fmt in _BLOCK_FORMATS
    if is_bc:
        grid_w = (width + 3) // 4
        grid_h = (height + 3) // 4
    else:
        grid_w, grid_h = width, height

    data, tile_mode, pitch, swizzle = _gtx_level_data(
        texture, level, grid_w, grid_h)
    if not data:
        return np.zeros((height, width, 4), np.uint8)

    xs, ys = np.meshgrid(np.arange(grid_w, dtype=np.int64),
                         np.arange(grid_h, dtype=np.int64))
    offsets = _surface_offsets(tile_mode, xs, ys, bpp, int(pitch), int(swizzle))

    if is_bc:
        block_bytes = _BLOCK_FORMATS[fmt]
        blocks = _gather_bytes(data, offsets, block_bytes)
        decoded = _decode_bc_blocks(blocks, fmt)
        # (grid_h, grid_w, 4, 4, 4) -> (grid_h*4, grid_w*4, 4)
        out = decoded.transpose(0, 2, 1, 3, 4).reshape(grid_h * 4, grid_w * 4, 4)
        out = out[:height, :width]
        return np.ascontiguousarray(_apply_comp_map(out, int(texture.comp_map)))

    raw = _decode_raw_pixels(data, offsets, fmt)
    out = _apply_comp_map(raw, int(texture.comp_map))
    return np.ascontiguousarray(out)


def decode_gtx_base(texture):
    """Decode the base mip level of *texture*."""
    return decode_gtx_texture(texture, 0)


def _gtx_block(block_type, payload=b""):
    """Serialise one Gfx2 block (32-byte block header + payload)."""
    payload = bytes(payload)
    header = (b"BLK{"
              + struct.pack(">IIIII", BLOCK_HEADER_SIZE, 1, 0, block_type,
                            len(payload))
              + b"\0" * 8)
    return header + payload


_SUPPORTED_GTX_ENCODE_FORMATS = frozenset(_BITS_PER_ELEMENT)


def _raw_from_comp_map(rgba, comp_map):
    """Undo the descriptor compMap so raw surface channels can be encoded."""
    comp_map = int(comp_map)
    if comp_map == 0x00010203:
        return np.ascontiguousarray(rgba, dtype=np.uint8)
    height, width = rgba.shape[:2]
    raw = np.zeros((height, width, 4), np.uint8)
    selectors = ((comp_map >> 24) & 0xFF, (comp_map >> 16) & 0xFF,
                 (comp_map >> 8) & 0xFF, comp_map & 0xFF)
    assigned = [False] * 4
    for out_channel, selector in enumerate(selectors):
        if selector < 4 and not assigned[selector]:
            raw[..., selector] = rgba[..., out_channel]
            assigned[selector] = True
    return raw


def _pad_rgba4(arr):
    height, width = arr.shape[:2]
    grid_w = (width + 3) // 4
    grid_h = (height + 3) // 4
    padded = np.zeros((grid_h * 4, grid_w * 4, 4), np.uint8)
    padded[:height, :width] = arr
    return padded, grid_w, grid_h


def _pad_channel(channel):
    height, width = channel.shape[:2]
    grid_w = (width + 3) // 4
    grid_h = (height + 3) // 4
    padded = np.zeros((grid_h * 4, grid_w * 4), np.uint8)
    padded[:height, :width] = channel
    return padded, grid_w, grid_h


def _expand565(c):
    r = (c >> 11) & 0x1F
    g = (c >> 5) & 0x3F
    b = c & 0x1F
    return np.stack([((r << 3) | (r >> 2)),
                     ((g << 2) | (g >> 4)),
                     ((b << 3) | (b >> 2))], -1)


def _encode_bc1_surface(rgba, force_four=False):
    padded, grid_w, grid_h = _pad_rgba4(rgba)
    height, width = padded.shape[:2]
    sub = padded.reshape(height // 4, 4, width // 4, 4, 4)
    sub = sub.transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)
    blocks = sub.astype(np.int32)
    n = blocks.shape[0]
    rgb = blocks[..., :3]
    alpha = blocks[..., 3]
    opaque = alpha >= 128
    has_trans = (~opaque.all(1)) & (not force_four)

    big = np.where(opaque[..., None], rgb, 255).min(1)
    small = np.where(opaque[..., None], rgb, 0).max(1)
    none_opaque = ~opaque.any(1)
    big[none_opaque] = 0
    small[none_opaque] = 0
    axis = small - big
    proj = ((rgb - big[:, None]) * axis[:, None]).sum(-1).astype(np.float64)
    imin = np.where(opaque, proj, np.inf).argmin(1)
    imax = np.where(opaque, proj, -np.inf).argmax(1)
    rows = np.arange(n)
    p_lo = rgb[rows, imin].copy()
    p_hi = rgb[rows, imax].copy()
    p_lo[none_opaque] = 0
    p_hi[none_opaque] = 0
    q_hi = ((p_hi[:, 0] >> 3) << 11) | ((p_hi[:, 1] >> 2) << 5) | (p_hi[:, 2] >> 3)
    q_lo = ((p_lo[:, 0] >> 3) << 11) | ((p_lo[:, 1] >> 2) << 5) | (p_lo[:, 2] >> 3)
    if force_four:
        c0 = np.maximum(q_hi, q_lo)
        c1 = np.minimum(q_hi, q_lo)
    else:
        c0 = np.where(has_trans, np.minimum(q_hi, q_lo), np.maximum(q_hi, q_lo))
        c1 = np.where(has_trans, np.maximum(q_hi, q_lo), np.minimum(q_hi, q_lo))
    e0 = _expand565(c0.astype(np.int32))
    e1 = _expand565(c1.astype(np.int32))
    four = (c0 > c1) | bool(force_four)
    e2 = np.where(four[:, None], (2 * e0 + e1) // 3, (e0 + e1) // 2)
    e3 = np.where(four[:, None], (e0 + 2 * e1) // 3, 0)
    palette = np.stack([e0, e1, e2, e3], 1)
    dist = ((rgb[:, :, None, :] - palette[:, None, :, :]) ** 2).sum(-1)
    if not force_four:
        tri = ~four
        dist[..., 3] = np.where(tri[:, None], np.iinfo(np.int32).max // 2,
                                dist[..., 3])
    idx = dist.argmin(2)
    if not force_four:
        idx = np.where(~opaque, 3, idx)
    idx = idx.reshape(n, 4, 4).astype(np.uint8)
    row_bytes = (idx[..., 0] | (idx[..., 1] << 2)
                 | (idx[..., 2] << 4) | (idx[..., 3] << 6))
    out = np.empty((n, 8), np.uint8)
    out[:, 0] = c0 & 255
    out[:, 1] = (c0 >> 8) & 255
    out[:, 2] = c1 & 255
    out[:, 3] = (c1 >> 8) & 255
    out[:, 4:8] = row_bytes
    return out.reshape(grid_h, grid_w, 8).tobytes()


def _encode_bc_alpha_block(channel):
    padded, grid_w, grid_h = _pad_channel(channel)
    height, width = padded.shape[:2]
    values = (padded.reshape(height // 4, 4, width // 4, 4)
              .transpose(0, 2, 1, 3).reshape(-1, 16).astype(np.int32))
    n = values.shape[0]
    a0 = values.max(1)
    a1 = values.min(1)
    eight = a0 > a1
    palette = np.empty((n, 8), np.int32)
    palette[:, 0] = a0
    palette[:, 1] = a1
    for j in range(1, 7):
        palette[:, 1 + j] = ((7 - j) * a0 + j * a1) // 7
    palette[:, 2] = np.where(eight, palette[:, 2], (4 * a0 + a1) // 5)
    palette[:, 3] = np.where(eight, palette[:, 3], (3 * a0 + 2 * a1) // 5)
    palette[:, 4] = np.where(eight, palette[:, 4], (2 * a0 + 3 * a1) // 5)
    palette[:, 5] = np.where(eight, palette[:, 5], (a0 + 4 * a1) // 5)
    palette[:, 6] = np.where(eight, palette[:, 6], 0)
    palette[:, 7] = np.where(eight, palette[:, 7], 255)
    dist = np.abs(values[:, :, None] - palette[:, None, :])
    indices = dist.argmin(2).astype(np.uint64)
    bits = np.zeros(n, np.uint64)
    for i in range(16):
        bits |= indices[:, i] << np.uint64(3 * i)
    out = np.empty((n, 8), np.uint8)
    out[:, 0] = a0.astype(np.uint8)
    out[:, 1] = a1.astype(np.uint8)
    for j in range(6):
        out[:, 2 + j] = ((bits >> np.uint64(8 * j)) & np.uint64(255)).astype(np.uint8)
    return out.reshape(grid_h, grid_w, 8).tobytes()


def _encode_bc2(rgba):
    padded, grid_w, grid_h = _pad_rgba4(rgba)
    height, width = padded.shape[:2]
    alpha = (padded.reshape(height // 4, 4, width // 4, 4, 4)
             .transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)[..., 3])
    nib = np.clip((alpha.astype(np.int32) * 15 + 127) // 255, 0, 15).astype(np.uint8)
    nib = nib.reshape(-1, 4, 4)
    alpha_bytes = (nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).reshape(-1, 8)
    color = np.frombuffer(_encode_bc1_surface(rgba, force_four=True), np.uint8)
    color = color.reshape(-1, 8)
    return np.concatenate([alpha_bytes, color], axis=1).tobytes()


def _encode_bc3(rgba):
    alpha_bytes = np.frombuffer(
        _encode_bc_alpha_block(rgba[..., 3]), np.uint8).reshape(-1, 8)
    color = np.frombuffer(_encode_bc1_surface(rgba, force_four=True), np.uint8)
    color = color.reshape(-1, 8)
    return np.concatenate([alpha_bytes, color], axis=1).tobytes()


def _norm_to_uint(values, maxval):
    arr = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    return np.clip(np.rint(arr * float(maxval)), 0, maxval).astype(np.uint32)


def _encode_precise_surface(raw, fmt, label):
    fmt = int(fmt)
    height, width = raw.shape[:2]

    def packed(channels, dtype):
        stacked = np.stack(channels, axis=-1).astype(dtype, copy=False)
        return np.ascontiguousarray(stacked).tobytes()

    if fmt == GX2_R16:
        data = _norm_to_uint(raw[..., 0], 65535).astype("<u2").tobytes()
    elif fmt == GX2_R16_F:
        data = np.ascontiguousarray(
            raw[..., 0].astype(np.float32).astype("<f2")).tobytes()
    elif fmt == GX2_R32:
        data = _norm_to_uint(raw[..., 0], 4294967295).astype("<u4").tobytes()
    elif fmt == GX2_R32_F:
        data = np.ascontiguousarray(raw[..., 0].astype("<f4")).tobytes()
    elif fmt == GX2_R16_G16:
        data = packed([_norm_to_uint(raw[..., 0], 65535).astype("<u2"),
                       _norm_to_uint(raw[..., 1], 65535).astype("<u2")],
                      "<u2")
    elif fmt == GX2_R16_G16_F:
        data = packed([raw[..., 0].astype(np.float32).astype("<f2"),
                       raw[..., 1].astype(np.float32).astype("<f2")], "<f2")
    elif fmt == GX2_R24_X8:
        value = _norm_to_uint(raw[..., 0], 16777215) << 8
        data = value.astype("<u4").tobytes()
    elif fmt == GX2_R11_G11_B10:
        r = _encode_uf_codes(raw[..., 0], 6).astype(np.uint32)
        g = _encode_uf_codes(raw[..., 1], 6).astype(np.uint32)
        b = _encode_uf_codes(raw[..., 2], 5).astype(np.uint32)
        word = (r << 21) | (g << 10) | b
        data = np.ascontiguousarray(word.astype("<u4")).tobytes()
    elif fmt == GX2_R10_G10_B10_A2:
        r = _norm_to_uint(raw[..., 0], 1023).astype(np.uint32) << 22
        g = _norm_to_uint(raw[..., 1], 1023).astype(np.uint32) << 12
        b = _norm_to_uint(raw[..., 2], 1023).astype(np.uint32) << 2
        a = _norm_to_uint(raw[..., 3], 3).astype(np.uint32)
        data = np.ascontiguousarray((r | g | b | a).astype("<u4")).tobytes()
    elif fmt == GX2_A2_B10_G10_R10:
        r = _norm_to_uint(raw[..., 0], 1023).astype(np.uint32)
        g = _norm_to_uint(raw[..., 1], 1023).astype(np.uint32) << 10
        b = _norm_to_uint(raw[..., 2], 1023).astype(np.uint32) << 20
        a = _norm_to_uint(raw[..., 3], 3).astype(np.uint32) << 30
        data = np.ascontiguousarray((r | g | b | a).astype("<u4")).tobytes()
    elif fmt == GX2_G8_X24:
        value = _norm_to_uint(raw[..., 1], 255).astype(np.uint32) << 24
        data = np.ascontiguousarray(value.astype("<u4")).tobytes()
    elif fmt == GX2_R32_G32:
        data = packed([
            _norm_to_uint(raw[..., 0], 4294967295).astype("<u4"),
            _norm_to_uint(raw[..., 1], 4294967295).astype("<u4")], "<u4")
    elif fmt == GX2_R32_G32_F:
        data = packed([raw[..., 0].astype("<f4"),
                       raw[..., 1].astype("<f4")], "<f4")
    elif fmt == GX2_R16_G16_B16_A16:
        data = packed([
            _norm_to_uint(raw[..., c], 65535).astype("<u2")
            for c in range(4)], "<u2")
    elif fmt == GX2_R16_G16_B16_A16_F:
        data = packed([
            raw[..., c].astype(np.float32).astype("<f2")
            for c in range(4)], "<f2")
    elif fmt == GX2_R32_G32_B32_A32:
        data = packed([
            _norm_to_uint(raw[..., c], 4294967295).astype("<u4")
            for c in range(4)], "<u4")
    elif fmt == GX2_R32_G32_B32_A32_F:
        data = packed([raw[..., c].astype("<f4")
                       for c in range(4)], "<f4")
    else:  # pragma: no cover - guarded by _SUPPORTED_GTX_ENCODE_FORMATS
        raise J3DError(f"{label}: unsupported precise GX2 format {fmt}")
    if len(data) != height * width * (_BITS_PER_ELEMENT[fmt] // 8):
        raise J3DError(f"{label}: encoded GX2 surface has an unexpected size")
    return data, width


def _encode_gtx_surface(rgba, fmt, comp_map, label):
    fmt = int(fmt)
    source = np.asarray(rgba)
    if fmt in GX2_PRECISE_FORMATS:
        if source.dtype == np.uint8:
            values = source.astype(np.float64) / 255.0
        else:
            values = source.astype(np.float64)
        if (values.ndim != 3 or values.shape[2] != 4
                or values.shape[0] <= 0 or values.shape[1] <= 0):
            raise J3DError(f"{label}: GTX export expects an RGBA image array")
        raw = _raw_from_comp_map_float(values, comp_map)
        return _encode_precise_surface(raw, fmt, label)
    if source.dtype != np.uint8:
        values = np.clip(source.astype(np.float64), 0.0, 1.0)
        arr = np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)
    else:
        arr = np.ascontiguousarray(source, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise J3DError(f"{label}: GTX export expects an RGBA image array")
    if fmt not in _SUPPORTED_GTX_ENCODE_FORMATS:
        raise J3DError(
            f"{label}: GX2 format {GX2_FORMAT_NAMES.get(fmt, hex(fmt))} "
            "is not supported for GTX export")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    raw = _raw_from_comp_map(arr, comp_map)
    if fmt == GX2_R8:
        data = np.ascontiguousarray(raw[..., 0]).tobytes()
        pitch = width
    elif fmt == GX2_R4_G4:
        r = ((raw[..., 0].astype(np.uint16) * 15 + 127) // 255)
        g = ((raw[..., 1].astype(np.uint16) * 15 + 127) // 255)
        data = (r | (g << 4)).astype(np.uint8).tobytes()
        pitch = width
    elif fmt == GX2_R8_G8:
        data = np.ascontiguousarray(raw[..., 0:2]).tobytes()
        pitch = width
    elif fmt == GX2_R5_G6_B5:
        r = ((raw[..., 0].astype(np.uint32) * 31 + 127) // 255) << 11
        g = ((raw[..., 1].astype(np.uint32) * 63 + 127) // 255) << 5
        b = ((raw[..., 2].astype(np.uint32) * 31 + 127) // 255)
        values = (r | g | b).astype("<u2")
        data = np.ascontiguousarray(values).view(np.uint8).reshape(height, width, 2).tobytes()
        pitch = width
    elif fmt == GX2_R5_G5_B5_A1:
        r = ((raw[..., 0].astype(np.uint32) * 31 + 127) // 255) << 11
        g = ((raw[..., 1].astype(np.uint32) * 31 + 127) // 255) << 6
        b = ((raw[..., 2].astype(np.uint32) * 31 + 127) // 255) << 1
        a = (raw[..., 3] >= 128).astype(np.uint32)
        data = np.ascontiguousarray((r | g | b | a).astype("<u2")).view(np.uint8).reshape(height, width, 2).tobytes()
        pitch = width
    elif fmt == GX2_R4_G4_B4_A4:
        r = (raw[..., 0].astype(np.uint32) * 15 + 127) // 255
        g = (raw[..., 1].astype(np.uint32) * 15 + 127) // 255
        b = (raw[..., 2].astype(np.uint32) * 15 + 127) // 255
        a = (raw[..., 3].astype(np.uint32) * 15 + 127) // 255
        values = ((r << 12) | (g << 8) | (b << 4) | a).astype("<u2")
        data = np.ascontiguousarray(values).view(np.uint8).reshape(height, width, 2).tobytes()
        pitch = width
    elif fmt == GX2_A1_B5_G5_R5:
        r = (raw[..., 0].astype(np.uint32) * 31 + 127) // 255
        g = (raw[..., 1].astype(np.uint32) * 31 + 127) // 255
        b = (raw[..., 2].astype(np.uint32) * 31 + 127) // 255
        a = (raw[..., 3] >= 128).astype(np.uint32)
        values = ((a << 15) | (b << 10) | (g << 5) | r).astype("<u2")
        data = np.ascontiguousarray(values).view(np.uint8).reshape(height, width, 2).tobytes()
        pitch = width
    elif fmt == GX2_R8_G8_B8_A8:
        data = raw.tobytes()
        pitch = width
    elif fmt == GX2_BC1:
        data = _encode_bc1_surface(raw)
        pitch = (width + 3) // 4
    elif fmt == GX2_BC2:
        data = _encode_bc2(raw)
        pitch = (width + 3) // 4
    elif fmt == GX2_BC3:
        data = _encode_bc3(raw)
        pitch = (width + 3) // 4
    elif fmt == GX2_BC4:
        data = _encode_bc_alpha_block(raw[..., 0])
        pitch = (width + 3) // 4
    elif fmt == GX2_BC5:
        first = np.frombuffer(
            _encode_bc_alpha_block(raw[..., 0]), np.uint8).reshape(-1, 8)
        second = np.frombuffer(
            _encode_bc_alpha_block(raw[..., 1]), np.uint8).reshape(-1, 8)
        data = np.concatenate([first, second], axis=1).tobytes()
        pitch = (width + 3) // 4
    else:  # pragma: no cover - guarded by _SUPPORTED_GTX_ENCODE_FORMATS
        raise J3DError(f"{label}: unsupported GX2 export format {fmt}")
    return data, pitch


def max_mip_levels(width, height):
    """Number of mip levels in a full chain down to 1x1."""
    width = max(1, int(width))
    height = max(1, int(height))
    levels = 1
    while width > 1 or height > 1:
        width = max(1, width // 2)
        height = max(1, height // 2)
        levels += 1
    return levels


def _downsample_rgba(rgba):
    """2x2 box filter to the next mip level."""
    arr = np.asarray(rgba)
    if arr.dtype == np.uint8:
        from .gx_texture import downsample
        return downsample(arr)
    source = arr.astype(np.float64)
    height, width = source.shape[:2]
    nh, nw = max(1, height // 2), max(1, width // 2)
    if height > 1 and width > 1:
        work = source[:nh * 2, :nw * 2].reshape(nh, 2, nw, 2, 4).mean((1, 3))
    elif height > 1:
        work = source[:nh * 2].reshape(nh, 2, width, 4).mean(1)
    elif width > 1:
        work = source[:, :nw * 2].reshape(height, nw, 2, 4).mean(2)
    else:
        work = source
    target_dtype = arr.dtype if arr.dtype.kind == "f" else np.float64
    return np.ascontiguousarray(work.astype(target_dtype))


def _pack_gtx_descriptor(dim, width, height, depth, mip_levels, format_raw,
                         aa, use, image_size, mipmap_size, tile_mode, swizzle,
                         alignment, pitch, mip_level_offset, view_first_mip,
                         view_num_mips, view_first_slice, view_num_slices,
                         comp_map, regs):
    offsets = [int(v) for v in list(mip_level_offset)[:13]]
    offsets += [0] * (13 - len(offsets))
    register_values = [int(v) & 0xFFFFFFFF for v in list(regs)[:5]]
    register_values += [0] * (5 - len(register_values))
    values = [
        int(dim), int(width), int(height), int(depth), int(mip_levels),
        int(format_raw) & 0xFFFFFFFF, int(aa), int(use),
        int(image_size), 0, int(mipmap_size), 0,
        int(tile_mode), int(swizzle), int(alignment), int(pitch),
    ] + offsets + [
        int(view_first_mip), int(view_num_mips),
        int(view_first_slice), int(view_num_slices),
        int(comp_map) & 0xFFFFFFFF,
    ] + register_values
    return struct.pack(">39I", *values)


def _gtx_descriptor_for_source(source):
    if len(getattr(source, "descriptor_bytes", b"") or b"") >= TEXTURE_DESCRIPTOR_SIZE:
        return bytes(source.descriptor_bytes[:TEXTURE_DESCRIPTOR_SIZE])
    return _pack_gtx_descriptor(
        source.dim, source.width, source.height, source.depth,
        source.mip_levels, getattr(source, "format_raw", source.format),
        source.aa, source.use, source.image_size, source.mipmap_size,
        source.tile_mode, source.swizzle, source.alignment, source.pitch,
        source.mip_level_offset, source.view_first_mip, source.view_num_mips,
        source.view_first_slice, source.view_num_slices, source.comp_map,
        source.regs)


def _format_element_layout(fmt):
    bits = _BITS_PER_ELEMENT.get(int(fmt))
    if bits is None:
        raise J3DError(f"Unsupported GX2 texture format 0x{int(fmt):02X}")
    is_bc = int(fmt) in _BLOCK_FORMATS
    return bits, max(1, bits // 8), is_bc, (4 if is_bc else 1)


def _align_up(value, alignment):
    alignment = max(1, int(alignment))
    return ((int(value) + alignment - 1) // alignment) * alignment


def _tile_min_pitches(bpp_bytes):
    min2 = _align_up(max(8, (32 + bpp_bytes - 1) // bpp_bytes), 8)
    min4 = _align_up(max(32, (128 + bpp_bytes - 1) // bpp_bytes), 32)
    return min2, min4


def _surface_size_for_level(fmt, tile_mode, grid_w, grid_h, pitch):
    bits, bpp_bytes, _is_bc, _bw = _format_element_layout(fmt)
    tm = 4 if int(tile_mode) == 0 else int(tile_mode)
    if tm in (1, 16):
        return max(1, int(pitch)) * max(1, int(grid_h)) * bpp_bytes
    if tm in (2, 3):
        micro_tiles_per_row = max(1, int(pitch) // 8)
        micro_tile_bytes = bpp_bytes * 64
        return (micro_tile_bytes * micro_tiles_per_row
                * ((max(1, int(grid_h)) + 7) // 8))
    aspects = {4: 1, 5: 2, 6: 4, 7: 1, 8: 1, 9: 2, 10: 4, 11: 1}
    if tm not in aspects:
        raise J3DError(f"Unsupported GX2 tile mode {tm} for export")
    aspect = aspects[tm]
    macro_width = 8 * _NUM_BANKS // aspect
    macro_height = 8 * _NUM_PIPES * aspect
    macro_tile_bytes = bpp_bytes * macro_width * macro_height
    tiles_per_row = max(1, int(pitch) // macro_width)
    rows = (max(1, int(grid_h)) + macro_height - 1) // macro_height
    return macro_tile_bytes * tiles_per_row * rows


def _default_swizzle(fmt, pitch, tile_mode):
    _bits, bpp_bytes, is_bc, _bw = _format_element_layout(fmt)
    tm = 4 if int(tile_mode) == 0 else int(tile_mode)
    if tm in (1, 2, 3, 16):
        return 0
    row_bytes = int(pitch) * (8 if is_bc else bpp_bytes)
    value = int(math.log2(max(1, row_bytes))) - (7 if is_bc else 6)
    value = max(1, min(13, value))
    return value << 16


def calc_gtx_regs(width, height, format_id, comp_map, mip_levels,
                  pitch, tile_mode):
    """Compute the five GX2 hardware texture-resource words."""
    fmt = int(format_id) & 0xFF
    bits, bpp_bytes, is_bc, block_w = _format_element_layout(fmt)
    pitch_pixels = int(pitch) * (block_w if is_bc else 1)
    pitch_units = max(1, pitch_pixels // 8)
    reg0 = ((((int(width) - 1) & 0x3FF) << 19)
            | (((pitch_units - 1) & 0x7FF) << 8)
            | (((int(tile_mode) & 0x1F) << 3) | 1))
    reg1 = (((fmt & 0x3F) << 26) | ((int(height) - 1) & 0x1FFF))
    selectors = [((int(comp_map) >> shift) & 0xFF)
                 for shift in (24, 16, 8, 0)]
    packed = ((selectors[0] & 7)
              | ((selectors[1] & 7) << 3)
              | ((selectors[2] & 7) << 6)
              | ((selectors[3] & 7) << 9))
    reg2 = (packed << 16) | 0x8000
    reg3 = max(0, int(mip_levels) - 1)
    return [reg0, reg1, reg2, reg3, 0x800000F0]


def calc_gtx_layout(width, height, format_id, mip_levels=1, *,
                    tile_mode=None, swizzle=None, alignment=None,
                    comp_map=0x00010203, pitch=None, format_raw=None,
                    dim=1, depth=1, aa=0, use=1, view_first_mip=0,
                    view_num_mips=None, view_first_slice=0,
                    view_num_slices=1, regs=None):
    """Calculate the GX2 surface, mipmap and hardware-register layout."""
    width = max(1, int(width))
    height = max(1, int(height))
    fmt = int(format_id) & 0xFF
    bits, bpp_bytes, is_bc, block_w = _format_element_layout(fmt)
    mip_levels = max(1, min(int(mip_levels or 1),
                            max_mip_levels(width, height)))
    base_gw = (width + block_w - 1) // block_w
    base_gh = (height + block_w - 1) // block_w
    min2, min4 = _tile_min_pitches(bpp_bytes)
    tm = 4 if tile_mode is None else int(tile_mode)
    if tm == 0:
        tm = 4
    if tm not in (1, 2, 3, 4, 16):
        raise J3DError(f"Unsupported GX2 tile mode {tm} for export")
    if pitch is not None:
        base_pitch = max(1, int(pitch))
    elif tm == 4:
        base_pitch = _align_up(base_gw, min4)
    elif tm in (2, 3):
        base_pitch = _align_up(max(min2, base_gw), 8)
    else:
        unit = 2 if is_bc else 8
        base_pitch = _align_up(max(unit, base_gw), unit)

    if swizzle is None:
        swz = _default_swizzle(fmt, base_pitch, tm)
    else:
        swz = int(swizzle) & 0xFFFFFFFF

    image_size = _surface_size_for_level(
        fmt, tm, base_gw, base_gh, base_pitch)
    if alignment is None:
        if tm == 4:
            alignment_value = 4096 if is_bc else 2048
        elif tm in (2, 3):
            alignment_value = 256
        else:
            alignment_value = 4096
    else:
        alignment_value = max(1, int(alignment))

    levels = [{
        "level": 0,
        "width": width,
        "height": height,
        "grid_w": base_gw,
        "grid_h": base_gh,
        "tile_mode": tm,
        "pitch": base_pitch,
        "swizzle": swz,
        "size": image_size,
        "mip_offset": 0,
    }]
    mip_offsets = [0] * 13
    mipmap_size = 0
    if mip_levels > 1:
        mip_offsets[0] = image_size
    for level in range(1, mip_levels):
        level_w = max(1, width >> level)
        level_h = max(1, height >> level)
        gwl = (level_w + block_w - 1) // block_w
        ghl = (level_h + block_w - 1) // block_w
        level_tm = tm
        if tm == 4:
            shifted = base_pitch >> level
            if (shifted >= min4 and shifted % 32 == 0
                    and gwl >= 32 and ghl >= 16):
                level_tm = 4
                level_pitch = shifted
            else:
                level_tm = 2
                level_pitch = _align_up(max(min2, gwl), 8)
        elif tm in (2, 3):
            level_tm = 2
            level_pitch = _align_up(max(min2, gwl), 8)
        else:
            unit = 2 if is_bc else 8
            shifted = base_pitch >> level
            level_tm = tm
            level_pitch = max(unit if level == 0 else 1,
                              shifted if shifted > 0 else 1)
        level_size = _surface_size_for_level(
            fmt, level_tm, gwl, ghl, level_pitch)
        if level >= 2:
            mip_offsets[level - 1] = mipmap_size
        levels.append({
            "level": level,
            "width": level_w,
            "height": level_h,
            "grid_w": gwl,
            "grid_h": ghl,
            "tile_mode": level_tm,
            "pitch": level_pitch,
            "swizzle": swz,
            "size": level_size,
            "mip_offset": mipmap_size,
        })
        mipmap_size += level_size

    comp_map = int(comp_map) & 0xFFFFFFFF
    format_raw_value = (int(format_raw) if format_raw is not None
                        else fmt)
    if view_num_mips is None:
        view_num_mips = mip_levels
    if regs is None:
        register_values = calc_gtx_regs(
            width, height, fmt, comp_map, mip_levels, base_pitch, tm)
    else:
        register_values = [int(v) & 0xFFFFFFFF for v in regs]
    descriptor = _pack_gtx_descriptor(
        dim, width, height, depth, mip_levels, format_raw_value,
        aa, use, image_size, mipmap_size, tm, swz, alignment_value,
        base_pitch, mip_offsets, view_first_mip, view_num_mips,
        view_first_slice, view_num_slices, comp_map, register_values)
    return {
        "width": width,
        "height": height,
        "format_id": fmt,
        "format_raw": format_raw_value,
        "comp_map": comp_map,
        "mip_levels": mip_levels,
        "tile_mode": tm,
        "swizzle": swz,
        "alignment": alignment_value,
        "pitch": base_pitch,
        "image_size": image_size,
        "mipmap_size": mipmap_size,
        "mip_level_offset": mip_offsets,
        "view_first_mip": int(view_first_mip),
        "view_num_mips": int(view_num_mips),
        "view_first_slice": int(view_first_slice),
        "view_num_slices": int(view_num_slices),
        "regs": register_values,
        "levels": levels,
        "descriptor": descriptor,
    }


def layout_from_gtx_texture(source, comp_map=None):
    """Rebuild the surface layout of an existing GX2 entry, if reproducible."""
    if source is None or int(getattr(source, "dim", 1)) != 1:
        return None
    try:
        layout = calc_gtx_layout(
            source.width, source.height, source.format, source.mip_levels,
            tile_mode=source.tile_mode, swizzle=source.swizzle,
            alignment=source.alignment,
            comp_map=(int(source.comp_map) if comp_map is None
                      else int(comp_map)),
            pitch=source.pitch, format_raw=source.format_raw,
            dim=source.dim, depth=source.depth, aa=source.aa,
            use=source.use, view_first_mip=source.view_first_mip,
            view_num_mips=source.view_num_mips,
            view_first_slice=source.view_first_slice,
            view_num_slices=source.view_num_slices)
    except J3DError:
        return None
    if (int(layout["width"]) != int(source.width)
            or int(layout["height"]) != int(source.height)
            or int(layout["format_id"]) != int(source.format)
            or int(layout["mip_levels"]) != max(1, int(source.mip_levels))
            or int(layout["tile_mode"]) != int(source.tile_mode)
            or int(layout["pitch"]) != int(source.pitch)
            or int(layout["image_size"]) != int(source.image_size)
            or int(layout["mipmap_size"]) != int(source.mipmap_size)
            or int(layout["alignment"]) != int(source.alignment)
            or int(layout["swizzle"]) != int(source.swizzle)
            or list(layout["mip_level_offset"][:13])
            != list(source.mip_level_offset[:13])):
        return None
    return layout


def _encode_gtx_surface_tiled(rgba, fmt, comp_map, label, level):
    data, _linear_pitch = _encode_gtx_surface(rgba, fmt, comp_map, label)
    bits, bpp_bytes, _is_bc, _block_w = _format_element_layout(fmt)
    tm = int(level["tile_mode"])
    pitch = int(level["pitch"])
    swz = int(level["swizzle"])
    gw = int(level["grid_w"])
    gh = int(level["grid_h"])
    size = int(level["size"])
    src = np.frombuffer(data, np.uint8).reshape(gh, gw, bpp_bytes)
    if tm in (1, 16):
        if pitch == gw:
            out = src.tobytes()
        else:
            buf = np.zeros((gh, pitch, bpp_bytes), np.uint8)
            buf[:, :gw, :] = src
            out = buf.tobytes()
        if len(out) < size:
            out += b"\0" * (size - len(out))
        return out[:size]
    xs, ys = np.meshgrid(np.arange(gw, dtype=np.int64),
                         np.arange(gh, dtype=np.int64))
    offsets = _surface_offsets(tm, xs, ys, bits, pitch, swz)
    flat = offsets.reshape(-1).astype(np.int64)
    if flat.size and int(flat.max()) + bpp_bytes > size:
        raise J3DError(
            f"{label}: tiled surface layout exceeds its calculated size")
    out = np.zeros(size, np.uint8)
    for byte_index in range(bpp_bytes):
        out[flat + byte_index] = src[..., byte_index].reshape(-1)
    return out.tobytes()


def _gtx_generated_blocks(rgba, label, format_id, comp_map, mip_count,
                          layout=None):
    """Encode base + mip levels into a GX2 layout (tiled by default)."""
    fmt = int(format_id)
    comp_map = int(comp_map) & 0xFFFFFFFF
    arr = np.ascontiguousarray(rgba)
    height, width = int(arr.shape[0]), int(arr.shape[1])
    mip_levels = max(1, min(int(mip_count or 1),
                            max_mip_levels(width, height)))
    if (layout is None
            or int(layout.get("width", 0)) != width
            or int(layout.get("height", 0)) != height
            or int(layout.get("format_id", 0)) != fmt
            or int(layout.get("mip_levels", 0)) != mip_levels
            or int(layout.get("comp_map", 0)) != comp_map):
        if layout is not None:
            tile_mode = int(layout.get("tile_mode", 4))
            if tile_mode not in (1, 2, 3, 4, 16):
                tile_mode = 4
            layout = calc_gtx_layout(
                width, height, fmt, mip_levels, tile_mode=tile_mode,
                swizzle=layout.get("swizzle"),
                alignment=layout.get("alignment"), comp_map=comp_map)
        else:
            layout = calc_gtx_layout(
                width, height, fmt, mip_levels, comp_map=comp_map)

    levels = layout["levels"]
    image_data = _encode_gtx_surface_tiled(
        arr, fmt, comp_map, label, levels[0])
    mip_data = bytearray(layout["mipmap_size"])
    current = arr
    for level_index in range(1, layout["mip_levels"]):
        current = _downsample_rgba(current)
        level = levels[level_index]
        level_data = _encode_gtx_surface_tiled(
            current, fmt, comp_map, f"{label} mip {level_index}",
            level)
        start = int(level["mip_offset"])
        end = start + len(level_data)
        mip_data[start:end] = level_data
    return layout["descriptor"], image_data, bytes(mip_data)


_PLACEHOLDER_CACHE = None


def placeholder_gtx_texture():
    """Canonical 8x8 R5_G6_B5 placeholder used for external-BTI slots."""
    global _PLACEHOLDER_CACHE
    if _PLACEHOLDER_CACHE is not None:
        return _PLACEHOLDER_CACHE
    # TPHD's own placeholder is a 2x2 checkerboard of two 16-bit colours in
    # a tiled 1D-thin 8x8 surface padded to 256 bytes.
    xs, ys = np.meshgrid(np.arange(PLACEHOLDER_SIZE, dtype=np.int64),
                         np.arange(PLACEHOLDER_SIZE, dtype=np.int64))
    values = placeholder_rgb565_values()
    offsets = _surface_offsets(2, xs, ys, 16, 16, 0)
    image = bytearray(256)
    for y in range(PLACEHOLDER_SIZE):
        for x in range(PLACEHOLDER_SIZE):
            offset = int(offsets[y, x])
            value = int(values[y, x])
            image[offset] = value & 0xFF
            image[offset + 1] = (value >> 8) & 0xFF
    descriptor = _pack_gtx_descriptor(
        1, 8, 8, 1, 1, GX2_R5_G6_B5, 0, 1, 256, 0,
        2, 0, 256, 16, [0] * 13, 0, 1, 0, 1, 0x00010205,
        (0x00380111, 0x20000007, 0x0A888000, 0x00000000, 0x800000F0))
    texture = _parse_texture_descriptor(descriptor)
    texture.descriptor_bytes = descriptor
    texture.image = bytes(image)
    texture.mipmaps = b""
    _PLACEHOLDER_CACHE = texture
    return texture


def _gtx_entry_parts(item, label, index):
    source = None
    layout = None
    if isinstance(item, dict):
        source = item.get("source")
        if source is None and item.get("placeholder"):
            source = placeholder_gtx_texture()
        if source is not None:
            image = bytes(source.image)
            mipmaps = bytes(source.mipmaps)
            alignment = max(1, int(getattr(source, "alignment", 1) or 1))
            return (_gtx_descriptor_for_source(source), image, mipmaps,
                    alignment)
        rgba = item["rgba"]
        fmt = item.get("format", GX2_R8_G8_B8_A8)
        comp_map = item.get("comp_map", 0x00010203)
        mip_count = item.get("mip_count", item.get("mip_levels", 1))
        layout = item.get("layout")
    elif isinstance(item, (tuple, list)) and len(item) >= 4:
        rgba, fmt, comp_map, mip_count = item[0], item[1], item[2], item[3]
    elif isinstance(item, (tuple, list)) and len(item) >= 3:
        rgba, fmt, comp_map = item[0], item[1], item[2]
        mip_count = 1
    else:
        rgba, fmt, comp_map, mip_count = item, GX2_R8_G8_B8_A8, 0x00010203, 1
    descriptor, image, mipmaps = _gtx_generated_blocks(
        rgba, f"{label} [{index}]", fmt, comp_map, mip_count, layout=layout)
    alignment = (max(1, int(layout.get("alignment", 4096) or 4096))
                 if layout is not None else 4096)
    return descriptor, image, mipmaps, alignment


def _append_gtx_data_block(out, block_type, payload, alignment=1):
    """Emit a texture data/mipmap block with payload aligned like Gfx2 does."""
    payload = bytes(payload)
    alignment = max(1, int(alignment or 1))
    if (len(out) + BLOCK_HEADER_SIZE) % alignment != 0:
        pad_size = (-(len(out) + BLOCK_HEADER_SIZE * 2)) % alignment
        out += _gtx_block(BLOCK_PADDING, b"\0" * pad_size)
    out += _gtx_block(block_type, payload)
    return out


def build_gtx_textures(textures, label="texture"):
    """Build a Gfx2 ``.gtx`` container with the given textures.

    Each entry is either an RGBA array (defaults to lossless
    ``R8_G8_B8_A8``), a mapping/tuple ``(rgba, format_id, comp_map[, mips])``
    encoded using the requested GX2 surface format and descriptor compMap, or
    a mapping with ``source`` (an existing :class:`GtxTexture` whose raw
    descriptor, base and mipmap blocks are preserved verbatim) or
    ``placeholder`` (the canonical external-BTI dummy).
    """
    textures = list(textures)
    if not textures:
        raise J3DError(f"{label}: no textures to write into a GTX file")
    out = bytearray(struct.pack(">8I", 0x47667832, GFX2_HEADER_SIZE,
                                7, 1, 2, 1, 0, 0))
    for index, item in enumerate(textures):
        descriptor, image_data, mip_data, alignment = _gtx_entry_parts(
            item, label, index)
        out += _gtx_block(BLOCK_TEXTURE, descriptor)
        _append_gtx_data_block(out, BLOCK_TEXTURE_DATA, image_data,
                               alignment)
        if mip_data:
            _append_gtx_data_block(out, BLOCK_TEXTURE_MIPMAPS, mip_data,
                                   alignment)
    out += _gtx_block(BLOCK_END)
    return bytes(out)


def build_gtx_texture(rgba, label="texture", format_id=GX2_R8_G8_B8_A8,
                      comp_map=0x00010203, mip_count=1, source=None,
                      layout=None):
    """Build a Gfx2 ``.gtx`` container with one texture."""
    if source is not None:
        item = {"source": source}
    else:
        item = {
            "rgba": rgba,
            "format": format_id,
            "comp_map": comp_map,
            "mip_count": mip_count,
        }
        if layout is not None:
            item["layout"] = layout
    return build_gtx_textures([item], label=label)
