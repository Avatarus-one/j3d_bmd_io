"""J3D material-color animations (``.bpk``, chunk ``PAK1``).

A BPK entry names one material and animates its MAT3 material color.  Each of
the four RGBA components has its own s16 key array; a component with one value
is constant, otherwise the keys store ``(time, value, tangent_in, tangent_out)``
(tangent arrays may omit the outgoing tangent).  Times and tangents are frame
units, values are 0..255 like MAT3 colors.
"""

from __future__ import annotations

import struct

from . import anim
from .common import (
    J3DError,
    pad_to,
    read_string_table,
    s16,
    u8,
    u16,
    u32,
    write_string_table,
    yaz0_decompress,
)

CHANNELS = ("R", "G", "B", "A")


class BpkComponent:
    """One animated color channel.

    ``keys`` is ``[(time, value, tangent_in, tangent_out)]`` with raw s16
    values.  A single key is a constant channel.
    """

    def __init__(self, keys=None, tangent_type=1):
        self.keys = list(keys or [(0, 0, 0, 0)])
        self.tangent_type = 1 if int(tangent_type) else 0

    @property
    def is_constant(self):
        return len(self.keys) == 1


class BpkEntry:
    def __init__(self, name="", components=None):
        self.name = name
        self.components = {}
        for channel in CHANNELS:
            source = (components or {}).get(channel)
            self.components[channel] = (
                source if isinstance(source, BpkComponent)
                else BpkComponent(source))

    def component(self, channel):
        return self.components[channel]


class Bpk:
    def __init__(self):
        self.loop_mode = anim.LOOP_LOOP
        self.duration = 0
        self.entries = []


def _read_array(data, start, count, label):
    end = start + 2 * count
    if start < 0 or end > len(data):
        raise J3DError(f"Truncated BPK {label} array")
    return [s16(data, start + 2 * i) for i in range(count)]


def parse_bpk(data):
    """Parse a ``.bpk`` file."""
    data = bytes(data)
    if data[:4] == b"Yaz0":
        data = yaz0_decompress(data)
    if data[:3] != b"J3D" or data[4:8] != b"bpk1":
        raise J3DError("Not a J3D bpk1 animation file")

    count = u32(data, 12)
    off = 32
    chunk = None
    for _ in range(count):
        if off + 8 > len(data):
            raise J3DError("Truncated BPK file")
        tag = data[off:off + 4]
        size = u32(data, off + 4)
        if size < 8:
            raise J3DError("Invalid BPK chunk size")
        if tag == b"PAK1":
            chunk = off
        off += size
    if chunk is None:
        raise J3DError("Missing PAK1 chunk")

    loop_mode = u8(data, chunk + 0x08)
    duration = u16(data, chunk + 0x0C)
    entry_count = u16(data, chunk + 0x0E)
    component_counts = [u16(data, chunk + 0x10 + 2 * i) for i in range(4)]
    entries_off = u32(data, chunk + 0x18) + chunk
    names_off = u32(data, chunk + 0x20) + chunk
    array_offsets = [u32(data, chunk + 0x24 + 4 * i) + chunk for i in range(4)]

    names = (read_string_table(data, names_off) if names_off else
             [f"material{i}" for i in range(entry_count)])
    arrays = [_read_array(data, array_offsets[i], component_counts[i],
                          CHANNELS[i]) for i in range(4)]

    bpk = Bpk()
    bpk.loop_mode = loop_mode
    bpk.duration = duration
    for index in range(entry_count):
        entry_off = entries_off + 0x18 * index
        if entry_off + 0x18 > len(data):
            raise J3DError("Truncated BPK entry table")
        components = {}
        for channel_index, channel in enumerate(CHANNELS):
            start = entry_off + 6 * channel_index
            key_count, value_offset, tangent_type = struct.unpack_from(
                ">HHH", data, start)
            values = arrays[channel_index]
            keys = []
            if key_count == 1:
                if value_offset >= len(values):
                    raise J3DError("Invalid BPK constant offset")
                keys = [(0, values[value_offset], 0, 0)]
            else:
                stride = 4 if tangent_type else 3
                end = value_offset + stride * key_count
                if end > len(values):
                    raise J3DError("Truncated BPK key array")
                for key_index in range(key_count):
                    base = value_offset + stride * key_index
                    time = values[base]
                    value = values[base + 1]
                    tangent_in = values[base + 2]
                    tangent_out = (values[base + 3]
                                   if tangent_type else tangent_in)
                    keys.append((time, value, tangent_in, tangent_out))
            components[channel] = BpkComponent(keys, tangent_type)
        bpk.entries.append(BpkEntry(
            names[index] if index < len(names) else f"material{index}",
            components))
    return bpk


def _pack_s16(value, label):
    value = int(round(float(value)))
    if not -32768 <= value <= 32767:
        raise J3DError(f"BPK {label} value {value} does not fit in s16")
    return value


def write_bpk(bpk):
    """Serialise a :class:`Bpk` to ``.bpk`` bytes."""
    entries = list(bpk.entries)
    if len(entries) > 0xFFFF:
        raise J3DError("BPK has too many material entries")
    if not 0 <= int(bpk.duration) <= 0xFFFF:
        raise J3DError("BPK duration does not fit in 16 bits")
    if not 0 <= int(bpk.loop_mode) <= 0xFF:
        raise J3DError("BPK loop mode does not fit in 8 bits")

    arrays = {channel: [] for channel in CHANNELS}
    entry_components = []

    for entry in entries:
        components = []
        for channel in CHANNELS:
            component = entry.components[channel]
            values = arrays[channel]
            offset = len(values)
            if component.is_constant:
                values.append(_pack_s16(component.keys[0][1],
                                        f"{channel} constant"))
                tangent_type = 1
            else:
                tangent_type = 1 if component.tangent_type else 0
                for time, value, tangent_in, tangent_out in component.keys:
                    values.append(_pack_s16(time, f"{channel} time"))
                    values.append(_pack_s16(value, f"{channel} value"))
                    values.append(_pack_s16(tangent_in, f"{channel} tangent"))
                    if tangent_type:
                        values.append(_pack_s16(tangent_out,
                                                f"{channel} tangent"))
            if offset > 0xFFFF:
                raise J3DError("BPK component offset does not fit in 16 bits")
            components.append((len(component.keys), offset, tangent_type))
        entry_components.append(components)

    body = bytearray(b"PAK1\0\0\0\0")
    body += struct.pack(">BBBBHH", int(bpk.loop_mode) & 0xFF, 0xFF, 0xFF, 0xFF,
                        int(bpk.duration), len(entries))
    body += struct.pack(">4H", *(len(arrays[channel])
                                 for channel in CHANNELS))
    body += b"\0" * 12                       # entry/index/name offsets
    body += b"\0" * 16                       # component array offsets
    pad_to(body, 32)
    if len(body) != 0x40:
        raise J3DError("Invalid BPK header layout")

    entries_off = len(body)
    body += b"\0" * (0x18 * len(entries))
    pad_to(body, 4)

    array_offsets = {}
    for channel in CHANNELS:
        array_offsets[channel] = len(body)
        for value in arrays[channel]:
            body += struct.pack(">h", value)
        pad_to(body, 4)

    index_off = len(body)
    for index in range(len(entries)):
        body += struct.pack(">H", index)
    pad_to(body, 4)

    names_off = len(body)
    body += write_string_table([entry.name for entry in entries])
    pad_to(body, 4)
    pad_to(body, 32)

    struct.pack_into(">I", body, 4, len(body))
    struct.pack_into(">3I", body, 0x18, entries_off, index_off, names_off)
    struct.pack_into(">4I", body, 0x24,
                     *(array_offsets[channel] for channel in CHANNELS))

    for index, components in enumerate(entry_components):
        entry_off = entries_off + 0x18 * index
        for channel_index, values in enumerate(components):
            struct.pack_into(">HHH", body, entry_off + 6 * channel_index,
                             *values)

    header = (b"J3D1bpk1" + struct.pack(">II", 32 + len(body), 1)
              + b"SVR1" + b"\xff" * 12)
    return header + bytes(body)


def frame_end(bpk):
    """Last frame of the clip from the PAK1 duration field."""
    return max(0, int(getattr(bpk, "duration", 0) or 0))
