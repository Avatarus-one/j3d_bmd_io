"""Import BTK texture-matrix animations into the shared animation registry."""

from __future__ import annotations

import math
import os

import bpy

from . import animation_registry as registry_data
from . import blender_common as bc
from . import blender_mat as bm
from . import btk_preview
from .bpk_import import material_map
from .j3d import anim
from .j3d import btk as btk_data


def missing_materials(owner, btk):
    available = material_map(owner)
    entries = getattr(btk, "all_entries", btk.entries)
    return [entry.name for entry in entries
            if entry.name not in available]


def find_compatible_owner(context, animations):
    active = getattr(context, "active_object", None)
    selected = list(getattr(context, "selected_objects", ()) or ())
    seen = set()
    scene = getattr(context, "scene", None)
    for obj in [active] + selected + list(getattr(scene, "objects", ())):
        if obj is None or obj.as_pointer() in seen:
            continue
        seen.add(obj.as_pointer())
        owner = registry_data.owner_for(obj)
        if owner is None or not bc.is_bmd_object(owner):
            continue
        if all(not missing_materials(owner, animation)
               for animation in animations):
            return owner
    return None


def _value_at(track, frame):
    """Hermite value of one GX track at *frame*."""
    keys = track.keys
    if not keys:
        return 0.0
    first = keys[0]
    if frame <= first[0]:
        return float(first[1])
    for index, key in enumerate(keys):
        if frame == key[0]:
            return float(key[1])
        if frame < key[0]:
            previous = keys[index - 1]
            span = float(key[0] - previous[0])
            if span <= 0:
                return float(key[1])
            u = (frame - previous[0]) / span
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            return float(h00 * previous[1]
                         + h10 * span * previous[3]
                         + h01 * key[1]
                         + h11 * span * key[2])
    return float(keys[-1][1])


def _times(entry):
    values = set()
    for kind in ("scale", "rotation", "translation"):
        for axis in ("U", "V", "W"):
            values.update(int(key[0]) for key in
                          getattr(entry, kind)[axis].keys)
    return sorted(values)


def _matrix_at(entry, frame):
    """Native Mapping values of the matrix at an arbitrary frame."""
    matrix = {
        "center": list(entry.center),
        "scale": [_value_at(entry.scale["U"], frame),
                  _value_at(entry.scale["V"], frame)],
        "rotation": _value_at(entry.rotation["W"], frame),
        "translation": [_value_at(entry.translation["U"], frame),
                        _value_at(entry.translation["V"], frame)],
    }
    return bm._texmtx_srt(matrix)


def _mapping_keys(entry):
    """Native keyframes with tangents for every BTK matrix component."""
    times = _times(entry)
    if not times:
        return []
    samples = [(frame, _matrix_at(entry, frame)) for frame in times]
    result = []
    for position, (frame, values) in enumerate(samples):
        location, rotation, scale = values
        previous = times[position - 1] if position > 0 else None
        following = (times[position + 1]
                     if position + 1 < len(times) else None)
        if previous is not None:
            step = min(0.01, max(1e-4, (frame - previous) / 2.0))
            before = _matrix_at(entry, frame - step)
        else:
            step = None
            before = values
        if following is not None:
            next_step = min(0.01, max(1e-4, (following - frame) / 2.0))
            after = _matrix_at(entry, frame + next_step)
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
            vector_in(location, before[0]),
            ((rotation - before[1]) / step) if previous is not None else 0.0,
            vector_in(scale, before[2]))
        tangent_out = (
            vector_out(location, after[0]),
            ((after[1] - rotation) / next_step)
            if following is not None else 0.0,
            vector_out(scale, after[2]))
        result.append({
            "frame": frame,
            "location": location,
            "rotation": rotation,
            "scale": scale,
            "tangent_in": tangent_in,
            "tangent_out": tangent_out,
        })
    return result


def _set_handles(fcurve, keys):
    """Turn BTK tangents into exact Blender Bezier handles."""
    points = list(fcurve.keyframe_points)
    if len(points) != len(keys):
        return
    for point in points:
        point.interpolation = "BEZIER"
        point.handle_left_type = "FREE"
        point.handle_right_type = "FREE"
    for index, point in enumerate(points):
        _time, value, tangent_in, tangent_out = keys[index]
        value = float(value)
        if index > 0:
            previous = points[index - 1]
            dt = max(1.0, float(point.co[0] - previous.co[0]))
            previous.handle_right = (
                previous.co[0] + dt / 3.0,
                previous.co[1] + float(keys[index - 1][3]) * dt / 3.0)
            point.handle_left = (
                point.co[0] - dt / 3.0,
                value - float(tangent_in) * dt / 3.0)
        else:
            point.handle_left = (
                point.co[0] - 1.0,
                value - float(tangent_in))
    if points:
        last = points[-1]
        last.handle_right = (
            last.co[0] + 1.0,
            last.co[1] + float(keys[-1][3]))
    fcurve.update()


def _write_curve(action, path, array_index, keys):
    existing = next((curve for curve in action.fcurves
                     if curve.data_path == path
                     and curve.array_index == array_index), None)
    if existing is not None:
        action.fcurves.remove(existing)
    if not keys:
        return
    fcurve = action.fcurves.new(data_path=path, index=array_index,
                                action_group="BTK")
    if len(keys) == 1:
        point = fcurve.keyframe_points.insert(0.0, float(keys[0][1]),
                                              options={"FAST"})
        point.interpolation = "CONSTANT"
    else:
        for time, value, _tangent_in, _tangent_out in keys:
            fcurve.keyframe_points.insert(float(time), float(value),
                                          options={"FAST"})
        _set_handles(fcurve, keys)
    fcurve.update()


def _write_matrix(material, action, index, entry):
    keys = _mapping_keys(entry)
    if not keys:
        return
    path = bc.btk_curve_path(index)
    for component in range(2):
        _write_curve(
            action, path, component,
            [(item["frame"], item["location"][component],
              item["tangent_in"][0][component],
              item["tangent_out"][0][component]) for item in keys])
        _write_curve(
            action, path, 3 + component,
            [(item["frame"], item["scale"][component],
              item["tangent_in"][2][component],
              item["tangent_out"][2][component]) for item in keys])
    _write_curve(
        action, path, 2,
        [(item["frame"], item["rotation"], item["tangent_in"][1],
          item["tangent_out"][1]) for item in keys])
    # TTK1 stores a full 3D SRT; keep the tracks the engine ignores so the
    # file round-trips unchanged.
    for axis, component in (("U", 9), ("V", 10)):
        _write_curve(
            action, path, component,
            [(int(time), float(value) * math.pi / 32768.0,
              float(tangent_in) * math.pi / 32768.0,
              float(tangent_out) * math.pi / 32768.0)
             for time, value, tangent_in, tangent_out
             in entry.rotation[axis].keys])
    _write_curve(
        action, path, 8,
        [(int(time), float(value), float(tangent_in), float(tangent_out))
         for time, value, tangent_in, tangent_out
         in entry.translation["W"].keys])
    _write_curve(
        action, path, 11,
        [(int(time), float(value), float(tangent_in), float(tangent_out))
         for time, value, tangent_in, tangent_out
         in entry.scale["W"].keys])
    # A constant center curve keeps the TTK1 pivot alive across clip resets;
    # the native center alone would be overwritten from MAT3 on activation.
    for component, value in enumerate(entry.center):
        _write_curve(action, path, 5 + component,
                     [(0, float(value), 0.0, 0.0)])

    first = keys[0]

    def track_value(track, default=0.0):
        track_keys = getattr(track, "keys", None) or []
        return float(track_keys[0][1]) if track_keys else float(default)

    center = tuple(float(value) for value in (entry.center or (0.5, 0.5, 0.5)))
    bc.set_btk_values(material, index, (
        first["location"][0], first["location"][1], first["rotation"],
        first["scale"][0], first["scale"][1],
        center[0], center[1], center[2],
        track_value(entry.translation["W"]),
        track_value(entry.rotation["U"]) * math.pi / 32768.0,
        track_value(entry.rotation["V"]) * math.pi / 32768.0,
        track_value(entry.scale["W"], 1.0)))


def import_btk(context, owner, animation, filepath, report=None, name=None):
    if owner is None or animation is None:
        return None

    stem = name or os.path.splitext(os.path.basename(filepath))[0]
    available = material_map(owner)
    frame_end = max(0, btk_data.frame_end(animation))
    try:
        loop_name = anim.LOOP_NAMES[int(animation.loop_mode)]
    except (IndexError, ValueError):
        loop_name = "ONCE"

    groups = {}
    order = []
    for item in getattr(animation, "all_entries", animation.entries):
        material = available.get(item.name)
        if material is None:
            if report:
                report({"WARNING"},
                       f"{stem}: material '{item.name}' is not in the target")
            continue
        key = material.name
        if key not in groups:
            groups[key] = (material, [])
            order.append(key)
        groups[key][1].append(item)

    last_entry = None
    last_entry_name = None
    imported = 0
    for key in order:
        material, items = groups[key]
        action = registry_data.material_action_for(
            owner, material, stem, 0, frame_end, loop_name)
        if action is None:
            action = bpy.data.actions.new(f"{material.name}.{stem}.mat")
        else:
            bc.clear_material_curves(action, "BTK")
        for item in items:
            raw_index = int(item.index)
            is_post = bool(getattr(item, "post", False))
            if is_post and raw_index >= 64:
                # Some tools store the raw GX post-matrix ID (64..121)
                # instead of the 0..19 post-table slot.
                raw_index = (raw_index - 64) // 3
            elif not is_post and raw_index >= 30:
                raw_index = (raw_index - 30) // 3
            index = raw_index + (bc.BTK_NORMAL_MATRIX_COUNT if is_post else 0)
            index = max(0, min(bc.BTK_MATRIX_COUNT - 1, index))
            bc.ensure_material_track(material, "BTK", btk_no=index)
            _write_matrix(material, action, index, item)
        # Assign after the curves exist so the native BTK properties evaluate
        # on the next frame change instead of staying at their defaults.
        animation_data = (material.animation_data
                          or material.animation_data_create())
        animation_data.action = action
        btk_preview.prepare_material(material)
        action.use_fake_user = True
        action["bmd_duration"] = frame_end
        action["bmd_loop_mode"] = int(animation.loop_mode)
        action["bmd_btk_calc_type"] = int(getattr(animation, "calc_type", 0) or 0)
        action["bmd_source"] = os.path.abspath(filepath)
        bc.set_format_action_prop(action, "BTK", "bmd_source",
                                  os.path.abspath(filepath))
        btk_preview.sync_material_track_fields(material)
        btk_preview.prepare_material(material)
        entry = registry_data.register_material_action(
            owner, material, action, stem, registry_data.FORMAT_BTK,
            0, frame_end, loop_name, select=False, sort=False)
        if entry is not None:
            registry_data.name_material_entry_actions(
                entry, registry_data.registry_for(owner))
            last_entry = entry
            last_entry_name = entry.name
            imported += len(items)

    if imported:
        registry = registry_data.registry_for(owner)
        if registry is not None:
            registry_data.sort_animations(registry)
        if last_entry_name:
            return registry_data.find_animation(registry, last_entry_name)
    return None


def already_imported(owner, filepath, fmt="BTK"):
    source = os.path.normcase(os.path.abspath(filepath))
    for material in material_map(owner).values():
        animation_data = material.animation_data
        action = animation_data.action if animation_data is not None else None
        if action is None:
            continue
        stored = action.get(f"bmd_source_{str(fmt).lower()}")
        if stored and os.path.normcase(os.path.abspath(str(stored))) == source:
            return True
    registry = registry_data.registry_for(owner)
    if registry is not None:
        for entry in registry.animations:
            for track in entry.tracks:
                if track.format != fmt:
                    continue
                action = registry_data._track_action(track)
                if action is None:
                    continue
                stored = action.get(f"bmd_source_{str(fmt).lower()}")
                if (stored and os.path.normcase(
                        os.path.abspath(str(stored))) == source):
                    return True
    return False
