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


def _curve_slope(fcurve, frame):
    step = 0.5
    left = float(fcurve.evaluate(float(frame) - step))
    right = float(fcurve.evaluate(float(frame) + step))
    return (right - left) * BRK_SCALE / (2.0 * step)


def _tangent(point, other, use_left):
    handle = point.handle_left if use_left else point.handle_right
    dx = float(handle[0] - point.co[0])
    if abs(dx) > 1e-6:
        slope = (float(handle[1] - point.co[1]) / dx) * BRK_SCALE
    elif other is not None:
        dx = float(other.co[0] - point.co[0])
        slope = ((float(other.co[1] - point.co[1]) / dx) * BRK_SCALE
                 if abs(dx) > 1e-6 else 0.0)
    else:
        slope = 0.0
    return _clamp_s16(slope)


def _constant_key(value):
    return [(0, _clamp_s16(value), 0, 0)]


def _component_keys(fcurve, start, end, base):
    """Raw key list for the absolute range ``start..end``, re-timed to 0.

    BRK keeps a closing key one frame past the played range: at ``length`` for
    looping clips and at ``length + 1`` for ONCE clips.  That key belongs to
    the exported animation and is preserved instead of being cropped away.
    """
    if fcurve is None or not len(fcurve.keyframe_points):
        return _constant_key(base)
    points = sorted(fcurve.keyframe_points, key=lambda point: point.co[0])
    if end is None:
        channel_end = int(round(points[-1].co[0]))
        limit = channel_end
    else:
        channel_end = int(end)
        limit = channel_end + 1
    if channel_end < start:
        channel_end = start
    if limit < channel_end:
        limit = channel_end
    local_limit = limit - start
    # A track keeps its last value after its final key, so only a real crop
    # needs a boundary key.
    clipped_start = any(int(round(point.co[0])) < start for point in points)
    clipped_end = (end is not None
                   and any(int(round(point.co[0])) > limit
                           for point in points))
    keys = {}
    for key_index, point in enumerate(points):
        absolute = int(round(point.co[0]))
        if absolute < start or absolute > limit:
            continue
        previous = points[key_index - 1] if key_index > 0 else None
        following = (points[key_index + 1]
                     if key_index + 1 < len(points) else None)
        local = absolute - start
        keys[local] = (
            local,
            _clamp_s16(float(point.co[1]) * BRK_SCALE),
            _tangent(point, previous or following, True),
            _tangent(point, following or previous, False),
        )
    if clipped_start and 0 not in keys:
        slope = _clamp_s16(_curve_slope(fcurve, start))
        keys[0] = (0, _clamp_s16(fcurve.evaluate(start) * BRK_SCALE),
                   slope, slope)
    if clipped_end and local_limit > 0 and local_limit not in keys:
        slope = _clamp_s16(_curve_slope(fcurve, limit))
        keys[local_limit] = (
            local_limit,
            _clamp_s16(fcurve.evaluate(limit) * BRK_SCALE),
            slope, slope)
    if not keys:
        return _constant_key(fcurve.evaluate(start) * BRK_SCALE)
    ordered = [keys[time] for time in sorted(keys)]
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
    paths = {bc.brk_color_path(table, index): (table, index)
             for table in ("c", "k") for index in range(4)}
    try:
        fcurves = list(action.fcurves)
    except Exception:
        return result
    for fcurve in fcurves:
        item = paths.get(fcurve.data_path)
        if item is not None and 0 <= fcurve.array_index < 4:
            result.setdefault(item, {})[fcurve.array_index] = fcurve
    return result


def entries_from_action(action, material_name, base, start=0, end=None):
    """Build register/konst entries for one material action.

    *base* maps ``(table, index)`` to the material's raw MAT3 color, used for
    channels the action does not animate.
    """
    curves = _paths(action)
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
                                value))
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
