"""Write BTK texture-matrix animations from registry tracks."""

from __future__ import annotations

import math
import os

from . import blender_common as bc
from . import blender_mat as bm
from . import btk_preview
from .j3d import anim
from .j3d import btk as btk_data


def _curve(action, path, index=0):
    if action is None:
        return None
    return next((curve for curve in action.fcurves
                 if curve.data_path == path
                 and curve.array_index == index), None)


def _value(curve, frame, fallback):
    return float(curve.evaluate(frame)) if curve is not None else float(fallback)


def _constant_or_keys(points):
    if not points:
        return [(0, 0.0, 0.0, 0.0)]
    values = [value for _time, value, _in, _out in points]
    if len(points) == 1 or max(values) - min(values) < 1e-9:
        return [(0, values[0], 0.0, 0.0)]
    return list(points)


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


def matrix_from_action(material, action, index, start=0, end=None,
                       loop_mode=None):
    index = int(index)
    post = bc.btk_is_post(index)
    values = btk_preview.value_vector(material, index)
    location = tuple(values[0:2])
    rotation = float(values[2])
    scale = tuple(values[3:5])
    center = tuple(values[5:8])
    locw = float(values[8])
    rotu = float(values[9])
    rotv = float(values[10])
    scalew = float(values[11])
    path = bc.btk_curve_path(index)
    start = int(start)
    limit = end
    if end is not None and _is_loop(loop_mode):
        limit = int(end) + 1
    times = set()
    for part in ("loc", "scale", "rot", "rotu", "rotv", "locw", "scalew",
                 "center"):
        offset, count = bc.BTK_VALUE_PARTS[part]
        for component in range(count):
            curve = _curve(action, path, offset + component)
            for key in bc.export_curve_keys(curve, start, limit):
                times.add(int(key[0]))
    times = sorted(times) or [start]

    def gx_values(frame):
        loc = [_value(_curve(action, path, component),
                      frame, location[component])
               for component in range(2)]
        rot = _value(_curve(action, path, 2), frame, rotation)
        scl = [_value(_curve(action, path, 3 + component),
                      frame, scale[component])
               for component in range(2)]
        frame_center = [
            _value(_curve(action, path, 5 + component),
                   frame, center[component])
            for component in range(3)]
        _center, gx_scale, gx_rotation, translation = (
            bm.btk_srt_from_mapping(loc, rot, scl, frame_center))
        extra_rotu = _value(_curve(action, path, 9),
                            frame, rotu) * 32768.0 / math.pi
        extra_rotv = _value(_curve(action, path, 10),
                            frame, rotv) * 32768.0 / math.pi
        extra_locw = _value(_curve(action, path, 8), frame, locw)
        extra_scalew = _value(_curve(action, path, 11), frame, scalew)
        return (gx_scale, gx_rotation, translation,
                extra_rotu, extra_rotv, extra_locw, extra_scalew)

    samples = [(frame, gx_values(frame)) for frame in times]
    keyed = []
    for position, (frame, values) in enumerate(samples):
        previous = times[position - 1] if position > 0 else None
        following = (times[position + 1]
                     if position + 1 < len(times) else None)
        if previous is not None:
            step = min(0.01, max(1e-4, (frame - previous) / 2.0))
            before = gx_values(frame - step)
        else:
            step = None
            before = values
        if following is not None:
            next_step = min(0.01, max(1e-4, (following - frame) / 2.0))
            after = gx_values(frame + next_step)
        else:
            next_step = None
            after = values

        def vector_in(current, previous_values):
            if previous is None:
                return (0.0, 0.0)
            return tuple((current[axis] - previous_values[axis]) / step
                         for axis in range(2))

        def vector_out(current, next_values):
            if following is None:
                return (0.0, 0.0)
            return tuple((next_values[axis] - current[axis]) / next_step
                         for axis in range(2))

        tangent_in = (
            vector_in(values[0], before[0]),
            ((values[1] - before[1]) / step) if previous is not None else 0.0,
            vector_in(values[2], before[2]),
            ((values[3] - before[3]) / step) if previous is not None else 0.0,
            ((values[4] - before[4]) / step) if previous is not None else 0.0,
            ((values[5] - before[5]) / step) if previous is not None else 0.0,
            ((values[6] - before[6]) / step) if previous is not None else 0.0)
        tangent_out = (
            vector_out(values[0], after[0]),
            ((after[1] - values[1]) / next_step)
            if following is not None else 0.0,
            vector_out(values[2], after[2]),
            ((after[3] - values[3]) / next_step)
            if following is not None else 0.0,
            ((after[4] - values[4]) / next_step)
            if following is not None else 0.0,
            ((after[5] - values[5]) / next_step)
            if following is not None else 0.0,
            ((after[6] - values[6]) / next_step)
            if following is not None else 0.0)
        keyed.append((frame - start, values, tangent_in, tangent_out))

    slot = bc.btk_matrix_slot(index)
    entry = btk_data.BtkMatrix(
        bc.material_export_name(material), slot, center, post=post)
    try:
        entry.calc_type = int(action.get("bmd_btk_calc_type", 0) or 0)
    except Exception:
        entry.calc_type = 0
    entry.scale["U"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[0][0], tin[0][0], tout[0][0])
                           for time, values, tin, tout in keyed]))
    entry.scale["V"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[0][1], tin[0][1], tout[0][1])
                           for time, values, tin, tout in keyed]))
    entry.scale["W"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[6], tin[6], tout[6])
                           for time, values, tin, tout in keyed]))
    entry.rotation["W"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[1], tin[1], tout[1])
                           for time, values, tin, tout in keyed]),
        integer=True)
    entry.rotation["U"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[3], tin[3], tout[3])
                           for time, values, tin, tout in keyed]),
        integer=True)
    entry.rotation["V"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[4], tin[4], tout[4])
                           for time, values, tin, tout in keyed]),
        integer=True)
    entry.translation["U"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[2][0], tin[2][0], tout[2][0])
                           for time, values, tin, tout in keyed]))
    entry.translation["V"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[2][1], tin[2][1], tout[2][1])
                           for time, values, tin, tout in keyed]))
    entry.translation["W"] = btk_data.BtkTrack(
        _constant_or_keys([(time, values[5], tin[5], tout[5])
                           for time, values, tin, tout in keyed]))
    return entry


def entries_from_action(material, action=None, start=0, end=None,
                        loop_mode=None):
    if material is None:
        return []
    if action is None:
        animation_data = material.animation_data
        action = animation_data.action if animation_data is not None else None
    if loop_mode is None and action is not None:
        try:
            loop_mode = int(action.get("bmd_loop_mode", anim.LOOP_ONCE))
        except (TypeError, ValueError):
            loop_mode = None
    indices = set()
    try:
        for track in material.bmd.tracks:
            if track.type == "BTK":
                indices.add(int(track.btk_no))
    except Exception:
        pass
    if action is not None:
        try:
            for curve in action.fcurves:
                index = bc.btk_curve_index(curve.data_path)
                if index is not None:
                    indices.add(index)
        except Exception:
            pass
    return [matrix_from_action(material, action, index, start, end,
                               loop_mode)
            for index in sorted(indices)]


def build_btk(entries, loop_mode="ONCE", duration=None):
    animation = btk_data.Btk()
    try:
        animation.loop_mode = anim.LOOP_NAMES.index(loop_mode)
    except (ValueError, TypeError):
        animation.loop_mode = anim.LOOP_ONCE
    animation.entries = [entry for entry in entries
                         if not getattr(entry, "post", False)]
    animation.post_entries = [entry for entry in entries
                              if getattr(entry, "post", False)]
    try:
        animation.calc_type = int(getattr(entries[0], "calc_type", 0) or 0)
    except (IndexError, TypeError, ValueError):
        animation.calc_type = 0
    longest = 0
    for entry in entries:
        for kind in ("scale", "rotation", "translation"):
            for axis in ("U", "V", "W"):
                keys = getattr(entry, kind)[axis].keys
                longest = max(longest, keys[-1][0] if keys else 0)
    animation.duration = (int(duration) if duration is not None
                          else btk_data.header_length(longest,
                                                      animation.loop_mode))
    return animation


def export_btk(filepath, entries, loop_mode="ONCE", duration=None,
               report=None):
    clean = [(str(name), entry) for name, entry in entries if entry is not None]
    if not clean:
        raise ValueError("A BTK file needs at least one texture matrix track")
    animation = build_btk([entry for _name, entry in clean], loop_mode,
                          duration)
    data = btk_data.write_btk(animation)
    with open(filepath, "wb") as file:
        file.write(data)
    if report:
        report({"INFO"},
               f"Wrote {len(clean)} texture matrix track(s) to "
               f"{os.path.basename(filepath)}")
    return len(clean)
