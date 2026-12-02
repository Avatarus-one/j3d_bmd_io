"""Import BPK material-color animations into the shared animation registry."""

from __future__ import annotations

import os

import bpy

from . import animation_registry as registry_data
from . import blender_common as bc
from . import bpk_preview
from .j3d import anim
from .j3d import bpk as bpk_data


def owner_meshes(owner):
    if owner is None:
        return []
    if owner.type == "MESH":
        return [owner]
    if owner.type == "ARMATURE":
        return [obj for obj in bpy.data.objects
                if obj.type == "MESH" and bc.target_armature(obj) is owner]
    return []


def material_map(owner):
    """Material name -> material for all meshes of *owner*."""
    result = {}
    for mesh in owner_meshes(owner):
        for slot in mesh.material_slots:
            material = slot.material
            if material is None:
                continue
            result.setdefault(material.name, material)
            result.setdefault(bc.material_export_name(material), material)
    return result


def missing_materials(owner, bpk):
    available = material_map(owner)
    return [entry.name for entry in bpk.entries
            if entry.name not in available]


def find_compatible_owner(context, animations):
    """Return a BMD owner whose materials cover every BPK entry."""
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
    """Turn raw BPK tangents into exact Blender Bezier handles."""
    points = list(fcurve.keyframe_points)
    if len(points) != len(keys):
        return
    for point in points:
        point.interpolation = "BEZIER"
        point.handle_left_type = "FREE"
        point.handle_right_type = "FREE"
    for index, point in enumerate(points):
        _time, value, tangent_in, tangent_out = keys[index]
        value = float(value) / 255.0
        if index > 0:
            previous = points[index - 1]
            dt = max(1.0, float(point.co[0] - previous.co[0]))
            previous.handle_right = (
                previous.co[0] + dt / 3.0,
                previous.co[1] + (float(keys[index - 1][3]) / 255.0)
                * dt / 3.0)
            point.handle_left = (
                point.co[0] - dt / 3.0,
                value - (float(tangent_in) / 255.0) * dt / 3.0)
        else:
            point.handle_left = (
                point.co[0] - 1.0,
                value - float(tangent_in) / 255.0)
    if points:
        last = points[-1]
        last.handle_right = (
            last.co[0] + 1.0,
            last.co[1] + float(keys[-1][3]) / 255.0)
    fcurve.update()


def _write_channel(action, index, component):
    path = bc.BPK_COLOR_PATH
    existing = next((curve for curve in action.fcurves
                     if curve.data_path == path
                     and curve.array_index == index), None)
    if existing is not None:
        action.fcurves.remove(existing)
    keys = [(int(time), int(value), int(tangent_in), int(tangent_out))
            for time, value, tangent_in, tangent_out in component.keys]
    if not keys:
        return
    fcurve = action.fcurves.new(data_path=path, index=index,
                                action_group="BPK")
    if component.is_constant:
        point = fcurve.keyframe_points.insert(0.0,
                                              float(keys[0][1]) / 255.0,
                                              options={"FAST"})
        point.interpolation = "CONSTANT"
    else:
        for time, value, _tangent_in, _tangent_out in keys:
            fcurve.keyframe_points.insert(float(time),
                                          float(value) / 255.0,
                                          options={"FAST"})
        _set_handles(fcurve, keys)
    fcurve.update()


def import_bpk(context, owner, animation, filepath, report=None, name=None):
    """Import one parsed BPK file; return the registered animation entry."""
    if owner is None or animation is None:
        return None

    stem = name or os.path.splitext(os.path.basename(filepath))[0]
    available = material_map(owner)
    frame_end = max(0, int(animation.duration))
    try:
        loop_name = anim.LOOP_NAMES[int(animation.loop_mode)]
    except (IndexError, ValueError):
        loop_name = "ONCE"

    last_entry = None
    last_entry_name = None
    imported = 0

    for item in animation.entries:
        material = available.get(item.name)
        if material is None:
            if report:
                report({"WARNING"},
                       f"{stem}: material '{item.name}' is not in the target")
            continue

        action = registry_data.material_action_for(
            owner, material, stem, 0, frame_end, loop_name)
        if action is None:
            action = bpy.data.actions.new(f"{material.name}.{stem}.mat")
        else:
            bc.clear_material_curves(action, "BPK")
        animation_data = (material.animation_data
                          or material.animation_data_create())
        animation_data.action = action

        for index, channel in enumerate(bpk_data.CHANNELS):
            _write_channel(action, index, item.components[channel])

        action.use_fake_user = True
        action["bmd_duration"] = frame_end
        action["bmd_loop_mode"] = int(animation.loop_mode)
        action["bmd_source"] = os.path.abspath(filepath)
        bc.set_format_action_prop(action, "BPK", "bmd_source",
                                  os.path.abspath(filepath))

        bc.ensure_material_track(material, "BPK")
        first = {channel: item.components[channel].keys[0][1] / 255.0
                 for channel in bpk_data.CHANNELS}
        bpk_preview.set_field(
            material, (first["R"], first["G"], first["B"], first["A"]))
        bpk_preview.prepare_material(material)

        entry = registry_data.register_material_action(
            owner, material, action, stem, registry_data.FORMAT_BPK,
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
            return registry_data.find_animation(registry, last_entry_name)
    return None


def already_imported(owner, filepath, fmt="BPK"):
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
