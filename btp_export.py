"""Write BTP texture-pattern animations from registry tracks."""

from __future__ import annotations

import os

from . import blender_common as bc
from .j3d import anim
from .j3d import btp as btp_data


def frames_from_action(action, tex_no=0):
    if action is None:
        return []
    for path in bc.btp_index_paths(tex_no):
        fcurve = next((curve for curve in action.fcurves
                       if curve.data_path == path), None)
        if fcurve is not None:
            if not len(fcurve.keyframe_points):
                return []
            points = sorted(fcurve.keyframe_points,
                            key=lambda point: point.co[0])
            last = max(point.co[0] for point in points)
            frames = []
            index = 0
            value = points[0].co[1]
            for frame in range(int(last) + 1):
                while index < len(points) and points[index].co[0] <= frame:
                    value = points[index].co[1]
                    index += 1
                frames.append(int(round(value)))
            desired = max(
                len(frames),
                int(bc.format_action_prop(action, "BTP", "bmd_duration", 0)
                    or 0) + 1)
            if desired > len(frames):
                frames.extend([frames[-1]] * (desired - len(frames)))
            return frames
    # No BTP curve means no keys (for example after deleting all of them).
    return []


def action_loop_mode(action, default="ONCE"):
    """Loop mode recorded for this action's BTP file."""
    value = bc.format_action_prop(action, "BTP", "bmd_loop_mode", None)

    try:
        index = int(value)
    except (TypeError, ValueError):
        return default

    if 0 <= index < len(anim.LOOP_NAMES):
        return anim.LOOP_NAMES[index]

    return default


def build_btp(entries, loop_mode="ONCE", length=None, unknown=None):
    """Build a :class:`j3d.btp.Btp` from ``[(name, tex_no, frames)]``."""
    animation = btp_data.Btp()
    try:
        animation.loop_mode = anim.LOOP_NAMES.index(loop_mode)
    except ValueError:
        animation.loop_mode = anim.LOOP_ONCE
    for item in entries:
        if len(item) >= 3:
            name, tex_no, frames = item[0], item[1], item[2]
        else:
            name, frames = item[0], item[1]
            tex_no = 0
        animation.entries.append(btp_data.BtpEntry(name, frames, tex_no))
    longest = max((len(item[-1]) for item in entries), default=0)
    total = sum(len(item[-1]) for item in entries)
    if length is None:
        length = btp_data.header_length(max(0, longest - 1),
                                        animation.loop_mode)
    animation.length = int(length)
    animation.unknown = int(unknown) if unknown is not None else total
    return animation


def header_length(frame_end, loop_mode="ONCE"):
    """TPT1 ``length`` for a clip range (inverse of the import helper)."""
    return btp_data.header_length(frame_end, loop_mode)


def export_btp(filepath, entries, loop_mode="ONCE", report=None,
               length=None, unknown=None):
    """Write one BTP file.  Returns the number of material entries."""
    clean = []
    for item in entries:
        if len(item) >= 3:
            name, tex_no, frames = item[0], item[1], item[2]
        else:
            name, frames = item[0], item[1]
            tex_no = 0
        if frames:
            clean.append((str(name), int(tex_no) & 0xFF,
                          [int(v) & 0xFFFF for v in frames]))
    if not clean:
        raise ValueError("A BTP file needs at least one material track")
    animation = build_btp(clean, loop_mode, length, unknown)
    data = btp_data.write_btp(animation)
    with open(filepath, "wb") as file:
        file.write(data)
    if report:
        report({"INFO"},
               f"Wrote {len(clean)} material track(s) to "
               f"{os.path.basename(filepath)}")
    return len(clean)
