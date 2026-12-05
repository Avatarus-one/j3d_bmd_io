"""Import BRK TEV color animations into the shared animation registry."""

from __future__ import annotations

import os

import bpy

from . import animation_registry as registry_data
from . import blender_common as bc
from . import brk_preview
from .j3d import anim
from .j3d import brk as brk_data
from .bpk_import import material_map


def all_entries(brk):
    return list(brk.register) + list(brk.konst)


def missing_materials(owner, brk):
    available = material_map(owner)
    return [entry.name for entry in all_entries(brk)
            if entry.name not in available]


def find_compatible_owner(context, animations):
    """Return a BMD owner whose materials cover every BRK entry."""
    active = getattr(context, "active_object", None)
    selected = list(getattr(context, "selected_objects", ()) or ())
    candidates = []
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


def _set_handles(fcurve, keys):
    """Turn raw BRK tangents into exact Blender Bezier handles."""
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


def _write_curve(action, path, channel, component):
    # BRK stores signed s16 values; the native material color property is
    # 0..1, so curves and tangents are stored scaled by 1/255.
    keys = [(int(time), float(value) / 255.0,
             float(tangent_in) / 255.0, float(tangent_out) / 255.0)
            for time, value, tangent_in, tangent_out in component.keys]
    existing = next(
        (curve for curve in action.fcurves
         if curve.data_path == path and curve.array_index == channel), None)
    if existing is not None:
        action.fcurves.remove(existing)
    if not keys:
        return
    fcurve = action.fcurves.new(data_path=path, index=channel,
                                action_group="BRK")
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


def import_brk(context, owner, animation, filepath, report=None, name=None):
    """Import one parsed BRK file; return the registered animation entry."""
    if owner is None or animation is None:
        return None

    stem = name or os.path.splitext(os.path.basename(filepath))[0]
    available = material_map(owner)
    frame_end = max(0, brk_data.frame_end(animation))
    try:
        loop_name = anim.LOOP_NAMES[int(animation.loop_mode)]
    except (IndexError, ValueError):
        loop_name = "ONCE"

    groups = {}
    order = []
    for table, entries in (("c", animation.register), ("k", animation.konst)):
        for item in entries:
            material = available.get(item.name)
            if material is None:
                if report:
                    report({"WARNING"},
                           f"{stem}: material '{item.name}' is not in the target")
                continue
            key = material.name
            if key not in groups:
                groups[key] = (material, {"c": {}, "k": {}})
                order.append(key)
            groups[key][1][table][int(item.index)] = item

    last_entry = None
    last_entry_name = None
    imported = 0

    for key in order:
        material, tables = groups[key]
        action = registry_data.material_action_for(
            owner, material, stem, 0, frame_end, loop_name)
        if action is None:
            action = bpy.data.actions.new(f"{material.name}.{stem}.mat")
        else:
            # Re-import replaces this format only; other material formats in
            # the shared action keep their curves.
            bc.clear_material_curves(action, "BRK")
        animation_data = (material.animation_data
                          or material.animation_data_create())
        animation_data.action = action

        for table, entries in tables.items():
            for index, item in entries.items():
                path = bc.brk_curve_path(table, index)
                for channel, name in enumerate(brk_data.CHANNELS):
                    _write_curve(action, path, channel,
                                 item.components[name])

        action.use_fake_user = True
        action["bmd_duration"] = frame_end
        action["bmd_loop_mode"] = int(animation.loop_mode)
        action["bmd_source"] = os.path.abspath(filepath)
        bc.set_format_action_prop(action, "BRK", "bmd_source",
                                  os.path.abspath(filepath))

        brk_preview.invalidate_curves(material)
        brk_preview.sync_material_track_fields(material)
        brk_preview.prepare_material(material)

        entry = registry_data.register_material_action(
            owner, material, action, stem, registry_data.FORMAT_BRK,
            0, frame_end, loop_name, select=False, sort=False)
        if entry is not None:
            registry_data.name_material_entry_actions(
                entry, registry_data.registry_for(owner))
            last_entry = entry
            last_entry_name = entry.name
            imported += 1

    if imported:
        registry = registry_data.registry_for(owner)
        if registry is not None:
            registry_data.sort_animations(registry)
        if last_entry_name:
            # Sorting may move collection items; resolve the entry again.
            return registry_data.find_animation(registry, last_entry_name)
    return None


def already_imported(owner, filepath, fmt="BRK"):
    """True when an action from this file is already present on the model."""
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
