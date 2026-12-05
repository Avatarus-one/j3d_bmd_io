"""Write BRK TEV color animations from registry tracks."""

from __future__ import annotations

import os

from . import blender_common as bc
from .j3d import anim
from .j3d import brk as brk_data

# Native TEV color curves store 0..1; BRK stores signed s16 bytes.
BRK_SCALE = 255.0


def _clamp_s16(value):
    try:
        value = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    return max(-32768, min(32767, value))


def _is_loop(loop_mode):
    if loop_mode is None:
        return False
    mode = loop_mode
    if isinstance(mode, str):
        try:
            mode = anim.LOOP_NAMES.index(mode)
        except ValueError:
            return False
    try:
        return int(mode) in (anim.LOOP_LOOP, anim.LOOP_MIRROR_LOOP)
    except (TypeError, ValueError):
        return False


def _constant_key(value):
    return [(0, _clamp_s16(value), 0, 0)]


def _component_keys(fcurve, start, end, base, loop_mode=None):
    """Raw key list for the exported range, re-timed to 0.

    Keys outside ``start..end`` are replaced by boundary keys sampled from the
    curve.  Looping clips also keep the closing frame at ``end + 1``; that key
    is taken from the curve and is never snapped to the first key, so panning
    animations stay continuous.
    """
    if fcurve is None or not len(fcurve.keyframe_points):
        return _constant_key(base)
    limit = end
    if end is not None and _is_loop(loop_mode):
        limit = int(end) + 1
    keys = bc.export_curve_keys(fcurve, start, limit)
    if not keys:
        return _constant_key(base)
    ordered = [(absolute - int(start), _clamp_s16(value * BRK_SCALE),
                _clamp_s16(tangent_in * BRK_SCALE),
                _clamp_s16(tangent_out * BRK_SCALE))
               for absolute, value, tangent_in, tangent_out in keys]
    if len(ordered) > 1:
        values = {key[1] for key in ordered}
        flat = all(key[2] == 0 and key[3] == 0 for key in ordered)
        if len(values) == 1 and flat:
            return [(0, ordered[0][1], 0, 0)]
    return ordered


def _paths(action):
    result = {}
    if action is None:
        return result
    try:
        fcurves = list(action.fcurves)
    except Exception:
        return result
    for fcurve in fcurves:
        item = bc.brk_curve_item(fcurve.data_path)
        if item is not None and 0 <= fcurve.array_index < 4:
            result.setdefault(item, {})[fcurve.array_index] = fcurve
    return result


def entries_from_action(action, material_name, base, start=0, end=None,
                        loop_mode=None):
    """Build register/konst entries for one material action.

    *base* maps ``(table, index)`` to the material's raw MAT3 color, used for
    channels the action does not animate.  *loop_mode* keeps one evaluated
    closing key for looping clips.
    """
    curves = _paths(action)
    if loop_mode is None and action is not None:
        try:
            loop_mode = int(action.get("bmd_loop_mode", anim.LOOP_ONCE))
        except (TypeError, ValueError):
            loop_mode = None
    register = []
    konst = []
    for table, index in sorted(curves):
        channels = curves[(table, index)]
        fallback = base.get((table, index), (0, 0, 0, 255))
        components = {}
        for channel_index, channel in enumerate(brk_data.CHANNELS):
            value = fallback[channel_index] if channel_index < len(fallback) else 255
            components[channel] = brk_data.BrkTrack(
                _component_keys(channels.get(channel_index), start, end,
                                value, loop_mode))
        entry = brk_data.BrkEntry(material_name, index, components)
        (register if table == "c" else konst).append(entry)
    return register, konst


def export_brk(filepath, register, konst, loop_mode="ONCE", length=None,
               report=None):
    """Write one BRK file from register/konst entry lists."""
    animation = brk_data.Brk()
    try:
        animation.loop_mode = anim.LOOP_NAMES.index(loop_mode)
    except (ValueError, TypeError):
        animation.loop_mode = anim.LOOP_ONCE
    animation.register = list(register)
    animation.konst = list(konst)
    entries = animation.register + animation.konst
    if length is None:
        last = 0
        for entry in entries:
            for track in entry.components.values():
                if track.keys:
                    last = max(last, int(track.keys[-1][0]))
        length = brk_data.header_length(last, loop_mode)
    animation.length = int(length)
    data = brk_data.write_brk(animation)
    with open(filepath, "wb") as file:
        file.write(data)
    if report:
        report({"INFO"},
               f"Wrote {len(entries)} TEV color track(s) to "
               f"{os.path.basename(filepath)}")
    return len(entries)
