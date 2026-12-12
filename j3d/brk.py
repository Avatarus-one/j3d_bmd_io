"""J3D TEV color animations (``.brk``, chunk ``TRK1``).

A BRK file animates the TEV register colors (C0-C3) and konst colors
(K0-K3) of one or more materials.  Every entry has four tracks (red, green,
blue, alpha); the per-entry track table stores key counts and offsets into
shared component key tables.  Values and tangents are raw s16 values (0..255,
or signed for register colurs read through the TEV D input).
"""

from __future__ import annotations

import struct

from . import anim
from .common import (
    J3DError,
    j3d_file_header,
    pad_to,
    read_string_table,
    s16,
    u16,
    u32,
    write_string_table,
    yaz0_decompress,
)

CHANNELS = ("R", "G", "B", "A")
HEADER_SIZE = 0x58  # TRK1 fields after the chunk tag and size


class BrkTrack:
    """One color channel: ``keys`` = ``[(time, value, tangent_in, tangent_out)]``."""

    def __init__(self, keys=None):
        self.keys = list(keys or [(0, 0, 0, 0)])

    @property
    def is_constant(self):
        return len(self.keys) == 1


class BrkEntry:
    """One material's register or konst color animation."""

    def __init__(self, name="", index=0, components=None):
        self.name = str(name)
        self.index = int(index) & 0xFF
        components = components or {}
        self.components = {
            channel: (components.get(channel)
                      if isinstance(components.get(channel), BrkTrack)
                      else BrkTrack(components.get(channel)))
            for channel in CHANNELS
        }


class Brk:
    def __init__(self):
        self.loop_mode = anim.LOOP_LOOP
        self.length = 0
        self.register = []
        self.konst = []

    @property
    def entries(self):
        return list(self.register) + list(self.konst)


def _clamp_s16(value):
    try:
        value = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    return max(-32768, min(32767, value))


def _read_component(data, table_offset, count, first, tangent_mode):
    if count <= 0 or table_offset <= 0:
        return BrkTrack([(0, 0, 0, 0)])
    position = table_offset + int(first) * 2
    if count == 1:
        return BrkTrack([(0, s16(data, position), 0, 0)])
    size = 3 if tangent_mode == 0 else 4
    keys = []
    for index in range(count):
        offset = position + index * size * 2
        time = s16(data, offset)
        value = s16(data, offset + 2)
        tangent_in = s16(data, offset + 4)
        tangent_out = s16(data, offset + 6) if size == 4 else tangent_in
        keys.append((time, value, tangent_in, tangent_out))
    return BrkTrack(keys)


def _read_entries(data, chunk, track_offset, count, table_offsets, names):
    entries = []
    if count <= 0 or track_offset <= 0:
        return entries
    position = chunk + int(track_offset)
    for index in range(count):
        components = {}
        for channel in CHANNELS:
            key_count = u16(data, position)
            first = u16(data, position + 2)
            tangent_mode = u16(data, position + 4)
            position += 6
            components[channel] = _read_component(
                data, chunk + table_offsets[CHANNELS.index(channel)],
                key_count, first, tangent_mode)
        color_index = data[position]
        position += 4
        name = names[index] if index < len(names) else f"material{index}"
        entries.append(BrkEntry(name, color_index, components))
    return entries


def parse_brk(data):
    """Parse a ``.brk`` file."""
    data = bytes(data)
    if data[:4] == b"Yaz0":
        data = yaz0_decompress(data)
    if data[:3] != b"J3D" or data[4:8] != b"brk1":
        raise J3DError("Not a J3D brk1 animation file")

    count = u32(data, 12)
    offset = 32
    chunk = None
    for _ in range(count):
        tag = data[offset:offset + 4]
        size = u32(data, offset + 4)
        if size < 8:
            raise J3DError("Invalid BRK chunk size")
        if tag == b"TRK1":
            chunk = offset
        offset += size
    if chunk is None:
        raise J3DError("Missing TRK1 chunk")

    header = chunk + 8
    loop_mode = data[header]
    length, register_count, konst_count = struct.unpack_from(
        ">HHH", data, header + 2)
    counts = struct.unpack_from(">8H", data, header + 8)
    offsets = struct.unpack_from(">14I", data, header + 0x18)
    (register_track, konst_track, register_instance, konst_instance,
     register_names_off, konst_names_off,
     *table_offsets) = offsets

    register_names = []
    if register_count and register_names_off:
        try:
            register_names = read_string_table(data, chunk + register_names_off)
        except Exception:
            register_names = []
    konst_names = []
    if konst_count and konst_names_off:
        try:
            konst_names = read_string_table(data, chunk + konst_names_off)
        except Exception:
            konst_names = []

    brk = Brk()
    brk.loop_mode = loop_mode
    brk.length = length
    brk.register = _read_entries(
        data, chunk, register_track, register_count, table_offsets[:4],
        register_names)
    brk.konst = _read_entries(
        data, chunk, konst_track, konst_count, table_offsets[4:],
        konst_names)
    # The header counts are only a description of the key tables; the track
    # entries are authoritative, so malformed counts do not lose tracks.
    _ = (counts, register_instance, konst_instance)
    return brk


def frame_end(brk):
    """Last played frame (looping files store the loop length)."""
    end = int(getattr(brk, "length", 0) or 0)
    if int(brk.loop_mode) in (anim.LOOP_LOOP, anim.LOOP_MIRROR_LOOP):
        end = max(0, end - 1)
    return end


def header_length(frame_end, loop_mode):
    """TRK1 ``length`` value for a last local frame and loop mode."""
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


def _entry_tables(entries):
    """Build track table rows and the four shared component key tables."""
    tables = [[], [], [], []]
    rows = []
    for entry in entries:
        row = []
        for index, channel in enumerate(CHANNELS):
            track = entry.components.get(channel)
            keys = track.keys if track is not None and track.keys else [(0, 0, 0, 0)]
            keys = [tuple(_clamp_s16(value) for value in key) for key in keys]
            keys = [tuple(int(value) for value in key) for key in keys]
            first = len(tables[index])
            if len(keys) == 1:
                tangent_mode = 0
                tables[index].append(keys[0][1])
            else:
                tangent_mode = 1 if any(in_t != out_t
                                        for _t, _v, in_t, out_t in keys) else 0
                for time, value, tangent_in, tangent_out in keys:
                    tables[index].append(time)
                    tables[index].append(value)
                    tables[index].append(tangent_in)
                    if tangent_mode:
                        tables[index].append(tangent_out)
            row.append((len(keys), first, tangent_mode))
        rows.append((row, entry.index & 0xFF))
    return rows, tables


def _write_table(values):
    return b"".join(struct.pack(">h", _clamp_s16(value)) for value in values)


def write_brk(brk):
    """Serialise ``brk`` into a complete J3D1 brk1 file."""
    register_rows, register_tables = _entry_tables(list(brk.register))
    konst_rows, konst_tables = _entry_tables(list(brk.konst))
    tables = register_tables + konst_tables

    body = bytearray(b"TRK1\0\0\0\0")
    body += b"\0" * HEADER_SIZE

    def write_rows(rows):
        track_offset = len(body)
        for row, color_index in rows:
            for key_count, first, tangent_mode in row:
                body.extend(struct.pack(">HHH", key_count, first,
                                        tangent_mode))
            body.extend(bytes((color_index & 0xFF, 0, 0, 0)))
        pad_to(body, 4)
        return track_offset, len(rows)

    register_track = 0
    konst_track = 0
    if register_rows:
        register_track, _ = write_rows(register_rows)
    if konst_rows:
        konst_track, _ = write_rows(konst_rows)

    table_offsets = []
    for values in tables:
        if not values:
            table_offsets.append(0)
            continue
        table_offsets.append(len(body))
        body.extend(_write_table(values))
        pad_to(body, 4)

    def write_instances(rows):
        if not rows:
            return 0
        offset = len(body)
        for index in range(len(rows)):
            body.extend(struct.pack(">H", index))
        pad_to(body, 4)
        return offset

    register_instance = write_instances(register_rows)
    konst_instance = write_instances(konst_rows)

    def write_names(entries):
        if not entries:
            return 0
        offset = len(body)
        body.extend(write_string_table([entry.name for entry in entries]))
        pad_to(body, 4)
        return offset

    register_names = write_names(list(brk.register))
    konst_names = write_names(list(brk.konst))

    pad_to(body, 32)
    struct.pack_into(">I", body, 4, len(body))

    loop_mode = int(brk.loop_mode) & 0xFF
    try:
        length = max(0, min(0xFFFF, int(brk.length)))
    except (TypeError, ValueError):
        length = 0
    counts = [len(values) for values in tables]
    offsets = [
        register_track, konst_track,
        register_instance, konst_instance,
        register_names, konst_names,
        *table_offsets,
    ]
    struct.pack_into(">BBHHH8H14I", body, 8, loop_mode, 0xFF,
                     length, len(register_rows), len(konst_rows),
                     *counts, *offsets)
    return j3d_file_header(b"J3D1brk1", len(body)) + bytes(body)
