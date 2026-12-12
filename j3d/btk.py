"""J3D texture matrix animations (``.btk``, chunk ``TTK1``).

A BTK entry animates one texture matrix (``texMtx``) of a material.  The
matrix is stored as GX SRT: a texture-space center plus scale, rotation and
translation tracks for the U/V/W axes.  Scale and translation keys are
floats; rotation keys are s16 values scaled by ``2**angle_scale``.  Most
texture animations only use U/V scale, W rotation and U/V translation.
"""

from __future__ import annotations

import struct

from . import anim
from .common import (
    J3DError,
    f32,
    j3d_file_header,
    pad_to,
    read_string_table,
    s16,
    u8,
    u16,
    u32,
    write_string_table,
    yaz0_decompress,
)

AXES = ("U", "V", "W")
HEADER_SIZE = 0x5C                  # TTK1 fields before the unknown field


class BtkTrack:
    """One SRT channel: ``[(time, value, tangent_in, tangent_out)]``."""

    def __init__(self, keys=None, integer=False):
        self.keys = list(keys or [(0, 0.0, 0.0, 0.0)])
        self.integer = bool(integer)

    @property
    def is_constant(self):
        return len(self.keys) == 1


class BtkMatrix:
    """One material texture-matrix animation."""

    def __init__(self, name="", index=0, center=(0.5, 0.5, 0.5),
                 components=None, post=False):
        self.name = str(name)
        self.index = int(index) & 0xFF
        self.post = bool(post)
        self.calc_type = 0
        self.center = tuple(float(value) for value in center)[:3]
        components = components or {}
        self.scale = {}
        self.rotation = {}
        self.translation = {}
        for axis in AXES:
            self.scale[axis] = _track(components.get("scale", {}).get(axis),
                                      integer=False)
            self.rotation[axis] = _track(
                components.get("rotation", {}).get(axis), integer=True)
            self.translation[axis] = _track(
                components.get("translation", {}).get(axis), integer=False)


def _track(value, integer=False):
    if isinstance(value, BtkTrack):
        return value
    return BtkTrack(value, integer=integer)


class Btk:
    def __init__(self):
        self.loop_mode = anim.LOOP_LOOP
        self.angle_scale = 0
        self.duration = 0
        self.unknown = 0
        self.calc_type = 0
        self.entries = []
        self.post_entries = []

    @property
    def all_entries(self):
        return list(self.entries) + list(self.post_entries)


def _read_track(values, count, offset, tangent_type, integer=False):
    if count <= 0 or offset < 0:
        return BtkTrack(integer=integer)
    if count == 1:
        if offset >= len(values):
            raise J3DError("Invalid BTK constant offset")
        return BtkTrack([(0, values[offset], 0.0, 0.0)], integer=integer)
    stride = 4 if tangent_type else 3
    if offset + stride * count > len(values):
        raise J3DError("Truncated BTK key array")
    keys = []
    for index in range(count):
        base = offset + stride * index
        time = int(round(float(values[base])))
        value = values[base + 1]
        tangent_in = values[base + 2]
        tangent_out = values[base + 3] if tangent_type else tangent_in
        keys.append((time, value, tangent_in, tangent_out))
    return BtkTrack(keys, integer=integer)


def _array(data, start, count, reader, label):
    if start <= 0:
        return []
    end = start + count * (2 if reader is s16 else 4)
    if start < 0 or end > len(data):
        raise J3DError(f"Truncated BTK {label} array")
    if reader is s16:
        return [s16(data, start + 2 * index) for index in range(count)]
    return [f32(data, start + 4 * index) for index in range(count)]


def parse_btk(data):
    """Parse a ``.btk`` file."""
    data = bytes(data)
    if data[:4] == b"Yaz0":
        data = yaz0_decompress(data)
    if data[:3] != b"J3D" or data[4:8] != b"btk1":
        raise J3DError("Not a J3D btk1 animation file")

    count = u32(data, 12)
    offset = 32
    chunk = None
    for _ in range(count):
        if offset + 8 > len(data):
            raise J3DError("Truncated BTK file")
        tag = data[offset:offset + 4]
        size = u32(data, offset + 4)
        if size < 8:
            raise J3DError("Invalid BTK chunk size")
        if tag == b"TTK1":
            chunk = offset
        offset += size
    if chunk is None:
        raise J3DError("Missing TTK1 chunk")

    loop_mode = u8(data, chunk + 0x08)
    angle_scale = struct.unpack_from(">b", data, chunk + 0x09)[0]
    duration = u16(data, chunk + 0x0A)
    angle_mult = 1 << max(0, int(angle_scale))

    def read_set(count_off, scale_count_off, rot_count_off, trans_count_off,
                 anim_off_off, names_off_off, matindex_off_off, center_off_off,
                 scale_off_off, rot_off_off, trans_off_off, post):
        try:
            matrix_count = u16(data, chunk + count_off) // 3
        except struct.error:
            return []
        if matrix_count <= 0:
            return []

        def offset(off):
            try:
                return u32(data, chunk + off)
            except struct.error:
                return 0

        anim_rel = offset(anim_off_off)
        if not anim_rel:
            return []
        names_rel = offset(names_off_off)
        matindex_rel = offset(matindex_off_off)
        center_rel = offset(center_off_off)
        scale_rel = offset(scale_off_off)
        rot_rel = offset(rot_off_off)
        trans_rel = offset(trans_off_off)
        names = (read_string_table(data, chunk + names_rel) if names_rel else
                 [f"material{index}" for index in range(matrix_count)])
        scales = _array(data, chunk + scale_rel if scale_rel else 0,
                        u16(data, chunk + scale_count_off), f32, "scale")
        rotations = _array(data, chunk + rot_rel if rot_rel else 0,
                           u16(data, chunk + rot_count_off), s16, "rotation")
        translations = _array(data, chunk + trans_rel if trans_rel else 0,
                              u16(data, chunk + trans_count_off), f32,
                              "translation")
        mat_indices = []
        for index in range(matrix_count):
            if matindex_rel and chunk + matindex_rel + index < len(data):
                mat_indices.append(u8(data, chunk + matindex_rel + index))
            else:
                mat_indices.append(0)

        result = []
        for position in range(matrix_count):
            entry_off = chunk + anim_rel + 0x36 * position
            if entry_off + 0x36 > len(data):
                raise J3DError("Truncated BTK matrix table")
            values = struct.unpack_from(">27H", data, entry_off)
            center = (0.5, 0.5, 0.5)
            center_pos = chunk + center_rel + 12 * position if center_rel else 0
            if center_pos and center_pos + 12 <= len(data):
                center = struct.unpack_from(">fff", data, center_pos)
            components = {"scale": {}, "rotation": {}, "translation": {}}
            for axis_index, axis in enumerate(AXES):
                base = axis_index * 9
                for kind_index, kind in enumerate(("scale", "rotation",
                                                   "translation")):
                    start = base + kind_index * 3
                    key_count, key_offset, tangent_type = values[start:start + 3]
                    if kind == "scale":
                        table = scales
                    elif kind == "rotation":
                        table = rotations
                    else:
                        table = translations
                    track = _read_track(table, key_count, key_offset,
                                        tangent_type,
                                        integer=(kind == "rotation"))
                    if kind == "rotation" and angle_mult != 1:
                        track.keys = [(time, value * angle_mult,
                                       tangent_in * angle_mult,
                                       tangent_out * angle_mult)
                                      for time, value, tangent_in, tangent_out
                                      in track.keys]
                    components[kind][axis] = track
            name = (names[position]
                    if position < len(names) else f"material{position}")
            result.append(BtkMatrix(
                name, mat_indices[position] if position < len(mat_indices) else 0,
                center, components, post=post))
        return result

    btk = Btk()
    btk.loop_mode = loop_mode
    btk.angle_scale = angle_scale
    btk.duration = duration
    try:
        btk.calc_type = struct.unpack_from(">i", data, chunk + 0x5C)[0]
    except struct.error:
        btk.calc_type = 0
    btk.unknown = btk.calc_type
    btk.entries = read_set(0x0C, 0x0E, 0x10, 0x12, 0x14, 0x1C, 0x20,
                           0x24, 0x28, 0x2C, 0x30, post=False)
    btk.post_entries = read_set(0x34, 0x36, 0x38, 0x3A, 0x3C, 0x44, 0x48,
                                0x4C, 0x50, 0x54, 0x58, post=True)
    return btk


def frame_end(btk):
    """Last played frame from the TTK1 duration field."""
    length = int(getattr(btk, "duration", 0) or 0)
    if length <= 0:
        return 0
    if int(btk.loop_mode) in (anim.LOOP_LOOP, anim.LOOP_MIRROR_LOOP):
        return max(0, length - 1)
    return length


def header_length(frame_end, loop_mode):
    """TTK1 duration for a last local frame and loop mode."""
    mode = loop_mode
    if isinstance(mode, str):
        try:
            mode = anim.LOOP_NAMES.index(mode)
        except ValueError:
            mode = anim.LOOP_ONCE
    try:
        mode = int(mode)
    except (TypeError, ValueError):
        mode = anim.LOOP_ONCE
    if mode in (anim.LOOP_LOOP, anim.LOOP_MIRROR_LOOP):
        return int(frame_end) + 1
    return int(frame_end)


def _clamp_rotation(value):
    try:
        return max(-32768, min(32767, int(round(float(value)))))
    except (TypeError, ValueError):
        return 0


def _clean_track(track):
    keys = []
    for time, value, tangent_in, tangent_out in track.keys:
        keys.append((int(round(float(time))), float(value),
                     float(tangent_in), float(tangent_out)))
    return keys or [(0, 0.0, 0.0, 0.0)]


def _prepare_rows(entries, scale_values, rotation_values, translation_values,
                  rotation_divisor=1.0):
    rows = []
    max_rotation = 0.0
    divisor = float(rotation_divisor) or 1.0
    for entry in entries:
        row = []
        for axis in AXES:
            for kind, table in (("scale", scale_values),
                                ("rotation", rotation_values),
                                ("translation", translation_values)):
                track = getattr(entry, kind)[axis]
                keys = _clean_track(track)
                offset = len(table)
                if len(keys) == 1:
                    value = keys[0][1]
                    if kind == "rotation":
                        max_rotation = max(max_rotation, abs(value))
                        table.append(_clamp_rotation(value / divisor))
                    else:
                        table.append(float(value))
                    row.extend((1, offset, 0))
                else:
                    tangent_type = 1
                    for time, value, tangent_in, tangent_out in keys:
                        table.append(float(time))
                        if kind == "rotation":
                            max_rotation = max(max_rotation, abs(value),
                                               abs(tangent_in),
                                               abs(tangent_out))
                            table.append(_clamp_rotation(value / divisor))
                            table.append(_clamp_rotation(tangent_in / divisor))
                            table.append(_clamp_rotation(tangent_out / divisor))
                        else:
                            table.append(float(value))
                            table.append(float(tangent_in))
                            table.append(float(tangent_out))
                    row.extend((len(keys), offset, tangent_type))
        rows.append(row)
    return rows, max_rotation


def _write_set(body, entries, rows, scale_values, rotation_values,
               translation_values):
    """Append one (normal or post) track set and return its eight offsets."""
    if not entries:
        return (0, 0, 0, 0, 0, 0, 0, 0)
    anim_off = len(body)
    body += b"\0" * (0x36 * len(entries))
    pad_to(body, 4)
    index_off = len(body)
    for index in range(len(entries)):
        body += struct.pack(">H", index)
    pad_to(body, 4)
    names_off = len(body)
    body += write_string_table([entry.name for entry in entries])
    pad_to(body, 4)
    matindex_off = len(body)
    for entry in entries:
        body += bytes((entry.index & 0xFF,))
    pad_to(body, 4)
    center_off = len(body)
    for entry in entries:
        for value in (entry.center + (0.5, 0.5, 0.5))[:3]:
            body += struct.pack(">f", float(value))
    pad_to(body, 4)
    scale_off = len(body)
    for value in scale_values:
        body += struct.pack(">f", float(value))
    pad_to(body, 4)
    rotation_off = len(body)
    for value in rotation_values:
        body += struct.pack(">h", _clamp_rotation(value))
    pad_to(body, 4)
    translation_off = len(body)
    for value in translation_values:
        body += struct.pack(">f", float(value))
    pad_to(body, 4)
    for index, row in enumerate(rows):
        struct.pack_into(">27H", body, anim_off + 0x36 * index, *row)
    return (anim_off, index_off, names_off, matindex_off, center_off,
            scale_off, rotation_off, translation_off)


def write_btk(btk):
    """Serialise a :class:`Btk` to ``.btk`` bytes."""
    normal = list(btk.entries)
    post = list(getattr(btk, "post_entries", []) or [])

    # First pass: raw tables, only to find the rotation range.
    _rows, normal_max = _prepare_rows(normal, [], [], [])
    _rows, post_max = _prepare_rows(post, [], [], [])
    angle_scale = int(getattr(btk, "angle_scale", 0) or 0)
    if angle_scale < 0:
        angle_scale = 0
    max_rotation = max(normal_max, post_max)
    if max_rotation:
        while max_rotation / float(1 << angle_scale) > 32767.0:
            angle_scale += 1
    divisor = float(1 << angle_scale)

    normal_scale, normal_rotation, normal_translation = [], [], []
    normal_rows, _ = _prepare_rows(
        normal, normal_scale, normal_rotation, normal_translation, divisor)
    post_scale, post_rotation, post_translation = [], [], []
    post_rows, _ = _prepare_rows(
        post, post_scale, post_rotation, post_translation, divisor)

    body = bytearray(b"TTK1\0\0\0\0")
    body += struct.pack(">BBHHHHH", int(btk.loop_mode) & 0xFF,
                        angle_scale, int(btk.duration) & 0xFFFF,
                        3 * len(normal), len(normal_scale),
                        len(normal_rotation), len(normal_translation))
    body += b"\0" * 32                 # 8 normal section offsets
    body += struct.pack(">4H", 3 * len(post), len(post_scale),
                        len(post_rotation), len(post_translation))
    body += b"\0" * 32                 # 8 post section offsets
    body += b"\0" * 4                  # texture-matrix calc type
    while len(body) < 0x60:
        body.append(0)
    struct.pack_into(">I", body, 0x5C,
                     int(getattr(btk, "calc_type",
                                 getattr(btk, "unknown", 0)) or 0))

    normal_offsets = _write_set(body, normal, normal_rows, normal_scale,
                                normal_rotation, normal_translation)
    post_offsets = _write_set(body, post, post_rows, post_scale,
                              post_rotation, post_translation)
    struct.pack_into(">8I", body, 0x14, *normal_offsets)
    struct.pack_into(">8I", body, 0x3C, *post_offsets)
    pad_to(body, 32)

    struct.pack_into(">I", body, 4, len(body))
    return j3d_file_header(b"J3D1btk1", len(body)) + bytes(body)
