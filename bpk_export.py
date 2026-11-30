"""Write BPK material-color animations from registry tracks."""

from __future__ import annotations

import os

from . import blender_common as bc
from .j3d import anim
from .j3d import bpk as bpk_data

CHANNELS = bpk_data.CHANNELS


def _curves(action):
    result = {}
    if action is None:
        return result
    try:
        fcurves = list(action.fcurves)
    except Exception:
        return result
    for fcurve in fcurves:
        if (fcurve.data_path == bc.BPK_COLOR_PATH
                and 0 <= fcurve.array_index < 4):
            result[fcurve.array_index] = fcurve
    return result


def _raw(value):
    return int(round(max(0.0, min(255.0, float(value) * 255.0))))


def _tangent(point, other, use_left):
    """Raw BPK tangent (value per frame) from a Bezier handle."""
    handle = point.handle_left if use_left else point.handle_right
    dx = float(handle[0] - point.co[0])
    if abs(dx) > 1e-6:
        slope = float(handle[1] - point.co[1]) / dx
    elif other is not None:
        dx = float(other.co[0] - point.co[0])
        slope = (float(other.co[1] - point.co[1]) / dx
                 if abs(dx) > 1e-6 else 0.0)
    else:
        slope = 0.0
    return max(-32768, min(32767, int(round(slope * 255.0))))


def channels_from_action(action, base=(1.0, 1.0, 1.0, 1.0)):
    """BPK RGBA components from the action's ``bmd_bpk_color`` curves."""
    curves = _curves(action)
    if not curves:
        return None
    components = {}
    for index, channel in enumerate(CHANNELS):
        fcurve = curves.get(index)
        value = base[index] if index < len(base) else 1.0
        if fcurve is None or not len(fcurve.keyframe_points):
            components[channel] = bpk_data.BpkComponent(
                [(0, _raw(value), 0, 0)], 1)
            continue
        points = sorted(fcurve.keyframe_points, key=lambda point: point.co[0])
        if len(points) == 1:
            components[channel] = bpk_data.BpkComponent(
                [(0, _raw(points[0].co[1]), 0, 0)], 1)
            continue
        keys = []
        for key_index, point in enumerate(points):
            previous = points[key_index - 1] if key_index > 0 else None
            following = (points[key_index + 1]
                         if key_index + 1 < len(points) else None)
            time = max(-32768, min(32767, int(round(point.co[0]))))
            tangent_in = _tangent(point, previous or following, True)
            tangent_out = _tangent(point, following or previous, False)
            keys.append((time, _raw(point.co[1]), tangent_in, tangent_out))
        components[channel] = bpk_data.BpkComponent(keys, 1)
    return components


def build_bpk(entries, loop_mode="ONCE", duration=None):
    animation = bpk_data.Bpk()
    try:
        animation.loop_mode = anim.LOOP_NAMES.index(loop_mode)
    except (ValueError, TypeError):
        animation.loop_mode = anim.LOOP_ONCE
    for name, components in entries:
        animation.entries.append(bpk_data.BpkEntry(name, components))
    longest = 0
    for _name, components in entries:
        for channel in CHANNELS:
            keys = components[channel].keys
            longest = max(longest, keys[-1][0] if keys else 0)
    animation.duration = (int(duration) if duration is not None
                          else max(0, longest))
    return animation


def export_bpk(filepath, entries, loop_mode="ONCE", duration=None, report=None):
    """Write one BPK file from ``[(name, components)]``."""
    clean = [(str(name), components) for name, components in entries
             if components]
    if not clean:
        raise ValueError("A BPK file needs at least one material track")
    animation = build_bpk(clean, loop_mode, duration)
    data = bpk_data.write_bpk(animation)
    with open(filepath, "wb") as file:
        file.write(data)
    if report:
        report({"INFO"},
               f"Wrote {len(clean)} material track(s) to "
               f"{os.path.basename(filepath)}")
    return len(clean)
