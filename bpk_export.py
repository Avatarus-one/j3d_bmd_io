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


def _raw_slope(slope):
    return max(-32768, min(32767, int(round(float(slope) * 255.0))))


def channels_from_action(action, base=(1.0, 1.0, 1.0, 1.0),
                         start=0, end=None):
    """BPK RGBA components for the absolute frame range ``start..end``.

    Key times are shifted so the exported clip starts at 0.  Keys outside the
    range are replaced by boundary keys sampled from the curve.  ``end=None``
    uses the last keyframe of each channel.
    """
    curves = _curves(action)
    if not curves:
        return None
    start = int(start)
    components = {}
    for index, channel in enumerate(CHANNELS):
        fcurve = curves.get(index)
        value = base[index] if index < len(base) else 1.0
        if fcurve is None or not len(fcurve.keyframe_points):
            components[channel] = bpk_data.BpkComponent(
                [(0, _raw(value), 0, 0)], 1)
            continue
        keys = bc.export_curve_keys(fcurve, start, end)
        if not keys:
            components[channel] = bpk_data.BpkComponent(
                [(0, _raw(value), 0, 0)], 1)
            continue
        ordered = [(absolute - start, _raw(value),
                    _raw_slope(tangent_in), _raw_slope(tangent_out))
                   for absolute, value, tangent_in, tangent_out in keys]
        components[channel] = bpk_data.BpkComponent(ordered, 1)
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
