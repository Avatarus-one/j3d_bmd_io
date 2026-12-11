"""Animation retargeting between BMD armatures.

The UI lives in :mod:`anim_retarget_ui`; this module owns the data model
helpers: source discovery, automatic mapping, per-source profiles stored on the
target armature, and the actual track transfer.

A retarget profile is stored as JSON on the target armature in the
``bmd_retarget_profiles`` custom property.  It is keyed by the source
armature's name, so several sources can each keep their own mapping without
overwriting the others.
"""

from __future__ import annotations

import json
import heapq
import re

import bpy
import numpy as np

from . import anim_registry as reg
from . import blender_common as bc
from .bck_common import rest_local
from .j3d import anim


FORMAT_ORDER = (
    reg.FORMAT_BCK,
    reg.FORMAT_BLK,
    reg.FORMAT_BTP,
    reg.FORMAT_BPK,
    reg.FORMAT_BRK,
    reg.FORMAT_BTK,
)
MATERIAL_FORMATS = reg.MATERIAL_FORMATS
PROFILE_PROP = "bmd_retarget_profiles"
PROFILE_VERSION = 1
IGNORED_TARGET_ROOTS = {"world_root"}

NONE = ""


_REST_LOCAL_CACHE = {}


def _cached_rest_local(arm_obj, bone, fix, scale):
    pointer = arm_obj.as_pointer() if arm_obj is not None else 0
    key = (pointer, bone.name)
    value = _REST_LOCAL_CACHE.get(key)
    if value is None:
        value = rest_local(bone, fix, scale)
        _REST_LOCAL_CACHE[key] = value
    return value


class RetargetError(Exception):
    pass


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def registry_for(obj):
    """Animation registry of *obj*, including plain (non-BMD) armatures."""
    if obj is None:
        return None
    registry = reg.registry_for(obj)
    if registry is not None:
        return registry
    return getattr(obj, "j3d_animations", None)


def armature_for(obj):
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.type == "MESH":
        return bc.target_armature(obj)
    return None


def source_armature(context):
    owner = reg.context_owner(context)
    return armature_for(owner) if owner is not None else None


def target_armatures(context, source=None):
    """Scene armatures a retarget may write to (source excluded)."""
    if context is None or context.scene is None:
        return []
    source_name = source.name if source is not None else ""
    return sorted(
        (obj for obj in context.scene.objects
         if obj.type == "ARMATURE" and obj.name != source_name),
        key=lambda obj: obj.name.casefold())


def source_entries(source_arm):
    registry = registry_for(source_arm)
    if registry is None:
        return []
    return [entry for entry in registry.animations
            if any(reg._track_has_keys(track) for track in entry.tracks)]


def entry_format(source_entry, fmt):
    return any(track.format == fmt and reg._track_has_keys(track)
               for track in source_entry.tracks)


def transfer_formats(settings, source_entry, target_entry=None):
    """Formats of *source_entry* that will actually be retargeted."""
    if source_entry is None:
        return []
    formats = []
    for fmt in FORMAT_ORDER:
        if not getattr(settings, _format_attr(fmt), False):
            continue
        if not entry_format(source_entry, fmt):
            continue
        if (not bool(settings.rewrite_existing) and target_entry is not None
                and reg.entry_has_format(target_entry, fmt)):
            continue
        formats.append(fmt)
    return formats


def _format_attr(fmt):
    return {
        reg.FORMAT_BCK: "retarget_bck",
        reg.FORMAT_BLK: "retarget_blk",
        reg.FORMAT_BTP: "retarget_btp",
        reg.FORMAT_BPK: "retarget_bpk",
        reg.FORMAT_BRK: "retarget_brk",
        reg.FORMAT_BTK: "retarget_btk",
    }[fmt]


def selected_formats(settings):
    return [fmt for fmt in FORMAT_ORDER
            if getattr(settings, _format_attr(fmt), False)]


def target_entry_for(target_arm, source_entry):
    if target_arm is None or source_entry is None:
        return None
    registry = registry_for(target_arm)
    if registry is None:
        return None
    return reg._find_matching_entry(
        registry, source_entry.name, source_entry.frame_start,
        source_entry.frame_end, source_entry.loop_mode)


# ---------------------------------------------------------------------------
# Source data discovery
# ---------------------------------------------------------------------------

_BONE_PATH = re.compile(r'^pose\.bones\["(.*?)"\]\.')
_KEY_PATH = re.compile(r'^key_blocks\["(.*?)"\]\.value$')


def _bone_name(path):
    match = _BONE_PATH.match(str(path or ""))
    return match.group(1) if match else None


def _key_name(path):
    match = _KEY_PATH.match(str(path or ""))
    return match.group(1) if match else None


def _action_of(track):
    return reg._track_action(track)


def source_bone_names(source_arm, formats=None):
    formats = set(formats) if formats is not None else {reg.FORMAT_BCK}
    if reg.FORMAT_BCK not in formats or source_arm is None:
        return []
    found = set()
    for entry in source_entries(source_arm):
        for track in entry.tracks:
            if track.format != reg.FORMAT_BCK or not reg._track_has_keys(track):
                continue
            action = _action_of(track)
            if action is None:
                continue
            try:
                curves = list(action.fcurves)
            except Exception:
                continue
            for curve in curves:
                name = _bone_name(curve.data_path)
                if name:
                    found.add(name)
    ordered = [bone.name for bone in source_arm.data.bones
               if bone.name in found]
    ordered.extend(sorted(found.difference(ordered), key=str.casefold))
    return ordered


def source_mesh_keys(source_arm, formats=None):
    """``{source_mesh_name: [animated shape-key names]}`` in bone/clip order."""
    formats = set(formats) if formats is not None else {reg.FORMAT_BLK}
    result = {}
    if reg.FORMAT_BLK not in formats or source_arm is None:
        return result
    owner_meshes = {mesh.name: mesh for mesh in bc.owner_meshes(source_arm)}
    for entry in source_entries(source_arm):
        for track in entry.tracks:
            if track.format != reg.FORMAT_BLK or not reg._track_has_keys(track):
                continue
            mesh = owner_meshes.get(track.target)
            if mesh is None:
                continue
            action = _action_of(track)
            if action is None:
                continue
            try:
                curves = list(action.fcurves)
            except Exception:
                continue
            names = result.setdefault(track.target, set())
            for curve in curves:
                key = _key_name(curve.data_path)
                if key:
                    names.add(key)
    ordered = {}
    for mesh_name, names in result.items():
        mesh = owner_meshes.get(mesh_name)
        keys = []
        if mesh is not None and mesh.data is not None:
            shape_keys = mesh.data.shape_keys
            if shape_keys is not None:
                keys = [block.name for block in shape_keys.key_blocks[1:]
                        if block.name in names]
        if keys:
            ordered[mesh_name] = keys
    return ordered


def source_material_tracks(source_arm, formats=None):
    """``{source_material_name: [(format, internal_key)]}``."""
    formats = set(formats) if formats is not None else set(MATERIAL_FORMATS)
    formats &= MATERIAL_FORMATS
    result = {}
    if not formats or source_arm is None:
        return result
    for entry in source_entries(source_arm):
        for track in reg.ordered_tracks(entry.tracks):
            if track.format not in formats or not reg._track_has_keys(track):
                continue
            action = _action_of(track)
            if action is None:
                continue
            items = reg._track_internal_items(action, track.format)
            if not items:
                continue
            bucket = result.setdefault(track.target, [])
            for key, _label in items:
                marker = (track.format, key)
                if marker not in bucket:
                    bucket.append(marker)
    for material, tracks in list(result.items()):
        if not tracks:
            del result[material]
            continue
        tracks.sort(key=lambda item: (
            reg.MATERIAL_FORMAT_ORDER.get(item[0], 99),
            reg._material_internal_sort(item[1])))
    ordered = {}
    material_names = {material.name for material in bc.owner_materials(source_arm)}
    names = list(result)
    names.sort(key=lambda name: (name not in material_names, name.casefold()))
    for name in names:
        ordered[name] = result[name]
    return ordered


def source_data(source_arm, formats=None):
    formats = list(formats) if formats is not None else list(FORMAT_ORDER)
    return {
        "bones": source_bone_names(source_arm, formats),
        "meshes": source_mesh_keys(source_arm, formats),
        "materials": source_material_tracks(source_arm, formats),
    }


# ---------------------------------------------------------------------------
# Target data helpers
# ---------------------------------------------------------------------------

def material_track_items(material, fmt, owner=None):
    """``[(key, label)]`` tracks the BMD Material panel considers usable.

    The panel already knows which texture slots, TEV colours and texture
    matrices a material actually uses.  Reuse those helpers instead of
    guessing from arbitrary actions or offering every possible index.
    """
    if material is None:
        return []
    found = {}

    def add(key, label):
        if key and key not in found:
            found[key] = label

    # Local import: anim_retarget is imported by the dialog module, which is
    # imported by ui.py.  The helpers are only needed while the dialog runs.
    try:
        from . import ui as ui_module
    except Exception:
        ui_module = None

    if ui_module is not None:
        try:
            if fmt == reg.FORMAT_BTP:
                for slot in ui_module._btp_available_slots(material, owner):
                    try:
                        label = ui_module._btp_slot_label(material, owner,
                                                          slot)
                    except Exception:
                        label = f"Texture Index [{slot}]"
                    add(f"s{int(slot)}", label)
            elif fmt in (reg.FORMAT_BRK, reg.FORMAT_BPK):
                for kind, number, label, _added, track_fmt in (
                        ui_module._brk_color_entries(material)):
                    if kind == "bpk" and fmt == reg.FORMAT_BPK:
                        add("color", label)
                    elif kind == "brk" and fmt == reg.FORMAT_BRK:
                        table, index = bc.brk_track_item(number)
                        add(f"{table}{index}", f"TEV Color {label}")
            elif fmt == reg.FORMAT_BTK:
                for post in (False, True):
                    _data, rows = ui_module._btk_matrix_rows(material, post)
                    for index, label, _used in rows:
                        add(f"m{int(index)}", label)
        except Exception:
            pass

    # Keep tracks that already exist even when the shader no longer uses the
    # field, so imported or manually created tracks remain selectable.
    tracks = getattr(getattr(material, "bmd", None), "tracks", None)
    if tracks is not None:
        for track in tracks:
            if track.type != fmt:
                continue
            if fmt == reg.FORMAT_BTP:
                number = int(track.tex_no)
                add(f"s{number}", f"Texture Index [{number}]")
            elif fmt == reg.FORMAT_BRK:
                table, index = bc.brk_track_item(int(track.brk_no))
                add(f"{table}{index}",
                    f"TEV Color {bc.brk_track_label(int(track.brk_no))}")
            elif fmt == reg.FORMAT_BTK:
                number = int(track.btk_no)
                add(f"m{number}", f"Tex Mtx {number}")
            elif fmt == reg.FORMAT_BPK:
                add("color", "Material Color")

    if not found:
        # Fallback for materials without BMD shader data: expose the internals
        # of actions that actually belong to this material.
        actions = []
        seen = set()

        def add_action(action):
            if action is None:
                return
            try:
                pointer = action.as_pointer()
            except Exception:
                return
            if pointer not in seen:
                seen.add(pointer)
                actions.append(action)

        try:
            animation_data = material.animation_data
            if animation_data is not None:
                add_action(animation_data.action)
        except Exception:
            pass
        for action in bpy.data.actions:
            try:
                tagged = str(action.get("j3d_material") or "")
            except Exception:
                continue
            if tagged and tagged == material.name:
                add_action(action)
        registry = registry_for(owner) if owner is not None else None
        if registry is not None:
            try:
                entries = list(registry.animations)
            except Exception:
                entries = []
            for entry in entries:
                for track in entry.tracks:
                    if track.target == material.name:
                        add_action(_action_of(track))
        for action in actions:
            for key, label in reg._track_internal_items(action, fmt):
                add(key, label)

    return [(key, found[key])
            for key in sorted(found, key=reg._material_internal_sort)]


def material_track_keys(material, fmt, owner=None):
    return {key for key, _label in material_track_items(material, fmt, owner)}


def material_internal_label(fmt, key):
    return reg._material_internal_label(fmt, key)


def _target_bone_names(target_arm):
    if target_arm is None:
        return []
    return [bone.name for bone in target_arm.data.bones]


def _target_meshes(target_arm):
    if target_arm is None:
        return []
    return sorted(bc.owner_meshes(target_arm), key=lambda obj: obj.name.casefold())


def _target_materials(target_arm):
    if target_arm is None:
        return []
    return sorted(bc.owner_materials(target_arm),
                  key=lambda mat: mat.name.casefold())


def _target_key_names(mesh):
    if mesh is None or mesh.data is None:
        return []
    shape_keys = mesh.data.shape_keys
    if shape_keys is None:
        return []
    return [block.name for block in shape_keys.key_blocks[1:]]


# ---------------------------------------------------------------------------
# Automatic mapping
# ---------------------------------------------------------------------------

def _normalize_name(name):
    text = str(name or "").strip().casefold()
    while True:
        stripped = bc.strip_blender_suffix(text)
        if stripped == text:
            break
        text = stripped
    return text


def _match_name(name, candidates):
    if not name:
        return NONE
    exact = {str(candidate).casefold(): str(candidate)
             for candidate in candidates}
    key = str(name).casefold()
    if key in exact:
        return exact[key]
    normalized = {_normalize_name(candidate): str(candidate)
                  for candidate in candidates}
    return normalized.get(_normalize_name(name), NONE)


def _pick_profile(profile_map, name, fallback, valid):
    if profile_map and name in profile_map:
        value = profile_map.get(name)
        if value == NONE or value in valid:
            return value
    return fallback


def _pick_preserve(preserve_map, name, fallback, valid):
    if preserve_map and name in preserve_map:
        value = preserve_map.get(name)
        if value == NONE or value in valid:
            return value
    return fallback


def _best_mesh(source_keys, target_meshes):
    if not target_meshes:
        return NONE
    if len(target_meshes) == 1:
        return target_meshes[0].name
    source = {_normalize_name(key) for key in source_keys}
    best = None
    best_score = 0
    for mesh in target_meshes:
        candidates = {_normalize_name(key) for key in _target_key_names(mesh)}
        score = len(source & candidates)
        if score > best_score:
            best_score = score
            best = mesh.name
    return best or NONE


def build_mapping(source_arm, target_arm, profile=None, preserve=None,
                  formats=None):
    """Return every source-to-target mapping used by the dialog.

    The mapping is a flat dict with ``bones``, ``meshes``, ``shape_keys``,
    ``materials`` and ``tracks`` (material, format, internal) entries.
    """
    data = source_data(source_arm, formats)
    target_bones = _target_bone_names(target_arm)
    target_meshes = _target_meshes(target_arm)
    target_materials = _target_materials(target_arm)

    profile = profile or {}
    preserve = preserve or {}
    profile_bones = profile.get("bones", {})
    profile_meshes = profile.get("meshes", {})
    profile_keys = profile.get("shape_keys", {})
    profile_materials = profile.get("materials", {})
    profile_tracks = profile.get("tracks", {})
    preserve_bones = preserve.get("bones", {})
    preserve_meshes = preserve.get("meshes", {})
    preserve_material_map = preserve.get("materials", {})
    preserve_tracks = preserve.get("tracks", {})

    bone_valid = set(target_bones)
    mesh_names = {mesh.name for mesh in target_meshes}
    material_names = {material.name for material in target_materials}

    bones = {}
    for name in data["bones"]:
        auto = _match_name(name, target_bones)
        value = _pick_profile(profile_bones, name, auto, bone_valid)
        value = _pick_preserve(preserve_bones, name, value, bone_valid)
        bones[name] = value

    meshes = {}
    mesh_items = {}
    for source_mesh, keys in data["meshes"].items():
        auto = _match_name(source_mesh,
                           [mesh.name for mesh in target_meshes])
        if auto == NONE:
            auto = _best_mesh(keys, target_meshes)
        value = _pick_profile(profile_meshes, source_mesh, auto, mesh_names)
        value = _pick_preserve(preserve_meshes, source_mesh, value, mesh_names)
        meshes[source_mesh] = value
        mesh_items[source_mesh] = {"target": value, "keys": {}}
        target_mesh = bpy.data.objects.get(value) if value else None
        target_keys = _target_key_names(target_mesh)
        key_valid = set(target_keys)
        key_profile = profile_keys.get(source_mesh, {})
        key_preserve = (preserve.get("shape_keys", {})
                        .get(source_mesh, {}))
        for key in keys:
            auto_key = _match_name(key, target_keys)
            key_value = _pick_profile(key_profile, key, auto_key, key_valid)
            key_value = _pick_preserve(key_preserve, key, key_value, key_valid)
            mesh_items[source_mesh]["keys"][key] = key_value

    materials = {}
    tracks = {}
    for source_material, items in data["materials"].items():
        auto = _match_name(source_material,
                           [material.name for material in target_materials])
        value = _pick_profile(profile_materials, source_material, auto,
                              material_names)
        value = _pick_preserve(preserve_material_map, source_material,
                               value, material_names)
        materials[source_material] = value
        target_material = bpy.data.materials.get(value) if value else None
        material_profile = profile_tracks.get(source_material, {})
        for fmt, key in items:
            valid = material_track_keys(target_material, fmt, target_arm)
            target_key = NONE
            profile_fmt = material_profile.get(fmt, {})
            if key in profile_fmt:
                profile_value = profile_fmt[key]
                if profile_value == NONE or profile_value in valid:
                    target_key = profile_value
            if (source_material, fmt, key) in preserve_tracks:
                preserve_value = preserve_tracks[(source_material, fmt, key)]
                if preserve_value == NONE or preserve_value in valid:
                    target_key = preserve_value
            tracks[(source_material, fmt, key)] = target_key

    return {
        "bones": bones,
        "meshes": meshes,
        "shape_keys": {name: item["keys"]
                       for name, item in mesh_items.items()},
        "mesh_items": mesh_items,
        "materials": materials,
        "tracks": tracks,
    }


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

def _load_profiles(target_arm):
    if target_arm is None:
        return {}
    raw = target_arm.get(PROFILE_PROP)
    if not raw:
        return {}
    try:
        value = json.loads(str(raw))
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def load_profile(target_arm, source_name):
    if not source_name:
        return None
    profiles = _load_profiles(target_arm)
    profile = profiles.get(str(source_name))
    return profile if isinstance(profile, dict) else None


def serialize_mapping(mapping):
    tracks = {}
    for (material, fmt, key), value in mapping.get("tracks", {}).items():
        tracks.setdefault(material, {}).setdefault(fmt, {})[key] = value
    return {
        "version": PROFILE_VERSION,
        "bones": dict(mapping.get("bones", {})),
        "meshes": dict(mapping.get("meshes", {})),
        "shape_keys": {name: dict(keys) for name, keys in
                       mapping.get("shape_keys", {}).items()},
        "materials": dict(mapping.get("materials", {})),
        "tracks": tracks,
    }


def _merge_profile(existing, incoming):
    """Merge a newly saved profile into the previous one for this source."""
    if not isinstance(existing, dict):
        existing = {}
    result = dict(existing)
    for section in ("bones", "meshes", "materials"):
        merged = dict(existing.get(section, {}))
        merged.update(incoming.get(section, {}))
        result[section] = merged
    shape_keys = {name: dict(keys) for name, keys in
                  existing.get("shape_keys", {}).items()}
    for name, keys in incoming.get("shape_keys", {}).items():
        shape_keys.setdefault(name, {}).update(keys)
    result["shape_keys"] = shape_keys
    tracks = {}
    for source in (existing.get("tracks", {}), incoming.get("tracks", {})):
        for material, formats in source.items():
            bucket = tracks.setdefault(material, {})
            for fmt, values in formats.items():
                bucket.setdefault(fmt, {}).update(values)
    result["tracks"] = tracks
    result["version"] = PROFILE_VERSION
    return result


def save_profile(target_arm, source_name, mapping):
    if target_arm is None or not source_name:
        return False
    profiles = _load_profiles(target_arm)
    key = str(source_name)
    profiles[key] = _merge_profile(profiles.get(key), serialize_mapping(mapping))
    try:
        target_arm[PROFILE_PROP] = json.dumps(
            profiles, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        return False
    return True


def mapping_from_settings(settings):
    """Build a mapping dict from the dialog's collection properties."""
    bones = {item.name: (item.target if item.target != "__none__" else NONE)
             for item in settings.bones}
    meshes = {}
    shape_keys = {}
    for item in settings.meshes:
        target = item.target if item.target != "__none__" else NONE
        meshes[item.name] = target
        shape_keys[item.name] = {
            key.name: (key.target if key.target != "__none__" else NONE)
            for key in item.keys}
    materials = {}
    tracks = {}
    for item in settings.materials:
        target = item.target if item.target != "__none__" else NONE
        materials[item.name] = target
        for track in item.tracks:
            value = (track.target if track.target != "__none__" else NONE)
            tracks[(item.name, track.format, track.internal)] = value
    return {
        "bones": bones,
        "meshes": meshes,
        "shape_keys": shape_keys,
        "materials": materials,
        "tracks": tracks,
    }


# ---------------------------------------------------------------------------
# Track registration (supports custom, non-BMD armatures)
# ---------------------------------------------------------------------------

def _register_track(target_arm, action, entry_name, fmt, target_name,
                    frame_start, frame_end, loop_mode):
    registry = registry_for(target_arm)
    if registry is None or action is None:
        return None
    entry = reg._find_matching_entry(registry, entry_name, frame_start,
                                     frame_end, loop_mode)
    created = entry is None
    if created:
        entry = reg._new_entry(registry, entry_name, frame_start, frame_end,
                               loop_mode)
    existing_track = reg._track_for(entry, fmt, target_name)
    previous_action = (reg._track_action(existing_track)
                       if existing_track is not None else None)
    action_name = reg._set_action_name(action, entry, registry, fmt,
                                       target_name)
    reg._set_track(entry, fmt, target_name, action_name)
    action.use_fake_user = True
    reg._tag_action(action, fmt, target_name, entry.name)
    if created:
        reg._apply_loop_mode(entry)
    if previous_action is not None and previous_action is not action:
        reg._delete_unused_action(registry, previous_action)
    return entry


def _prepare_material_preview(action, material, fmt):
    try:
        if fmt == reg.FORMAT_BTP:
            from . import btp_preview
            btp_preview.set_step_interpolation(action)
        elif fmt == reg.FORMAT_BPK:
            from . import bpk_preview
            bpk_preview.prepare_material(material)
        elif fmt == reg.FORMAT_BRK:
            from . import brk_preview
            brk_preview.prepare_material(material)
        elif fmt == reg.FORMAT_BTK:
            from . import btk_preview
            btk_preview.prepare_material(material)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Curve transfer
# ---------------------------------------------------------------------------

def _copy_curve(source_curve, target_action, data_path, array_index=None,
                value_converter=None):
    index = (source_curve.array_index
             if array_index is None else int(array_index))
    existing = target_action.fcurves.find(data_path, index=index)
    if existing is not None:
        target_action.fcurves.remove(existing)
    group = source_curve.group.name if source_curve.group is not None else ""
    new = target_action.fcurves.new(data_path, index=index,
                                    action_group=group)
    new.extrapolation = source_curve.extrapolation
    new.mute = source_curve.mute
    for key in source_curve.keyframe_points:
        value = (key.co.y if value_converter is None
                 else value_converter(key.co.y))
        point = new.keyframe_points.insert(key.co.x, value,
                                           options={"FAST"})
        point.interpolation = key.interpolation
        point.easing = key.easing
        point.handle_left_type = key.handle_left_type
        point.handle_right_type = key.handle_right_type
        if value_converter is None:
            point.handle_left = key.handle_left
            point.handle_right = key.handle_right
        else:
            point.handle_left = (
                key.handle_left[0], value_converter(key.handle_left[1]))
            point.handle_right = (
                key.handle_right[0], value_converter(key.handle_right[1]))
    new.update()
    return new


def _material_curve_converter(fmt, source_material, target_material,
                              source_key, target_key, channel):
    """Value converter shared with Copy Animation and BMD Material."""
    from . import brk_preview

    return brk_preview.material_curve_converter(
        fmt, source_material, target_material,
        source_key, target_key, channel)


def _target_material_path(fmt, source_path, target_key):
    if fmt == reg.FORMAT_BPK:
        return bc.BPK_COLOR_PATH
    if fmt == reg.FORMAT_BRK:
        table = str(target_key or "c")[:1]
        try:
            index = int(str(target_key)[1:])
        except (TypeError, ValueError):
            index = 0
        return bc.brk_curve_path(table, index)
    if fmt == reg.FORMAT_BTP:
        try:
            slot = int(str(target_key)[1:])
        except (TypeError, ValueError):
            slot = 0
        if source_path == '["bmd_btp_index"]' and slot == 0:
            return source_path
        return bc.btp_index_paths(slot)[0]
    if fmt == reg.FORMAT_BTK:
        try:
            index = int(str(target_key)[1:])
        except (TypeError, ValueError):
            index = 0
        return bc.btk_curve_path(index)
    return source_path


def _source_internal(source_curve, fmt):
    return reg._material_internal_key(fmt, source_curve.data_path)


def _ensure_material_track(material, fmt, key):
    """Create the material-side track metadata for a copied internal track."""
    if material is None or not key:
        return
    try:
        if fmt == reg.FORMAT_BPK:
            bc.ensure_material_track(material, "BPK")
        elif fmt == reg.FORMAT_BTP:
            bc.ensure_material_track(material, "BTP", tex_no=int(str(key)[1:]))
        elif fmt == reg.FORMAT_BRK:
            table = str(key)[:1]
            index = int(str(key)[1:])
            bc.ensure_material_track(
                material, "BRK", brk_no=bc.brk_track_number(table, index))
        elif fmt == reg.FORMAT_BTK:
            bc.ensure_material_track(material, "BTK", btk_no=int(str(key)[1:]))
    except (TypeError, ValueError):
        pass


def _set_loop_metadata(action, source_entry, source_action=None):
    if action is None:
        return
    mode = None
    if source_action is not None:
        try:
            mode = int(source_action.get("bmd_loop_mode"))
        except (TypeError, ValueError):
            mode = None
    if mode is None:
        try:
            mode = anim.LOOP_NAMES.index(str(source_entry.loop_mode))
        except ValueError:
            mode = anim.LOOP_ONCE
    try:
        action["bmd_loop_mode"] = int(mode)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# BCK transfer
# ---------------------------------------------------------------------------

def _bone_length(bone):
    try:
        length = float(bone.length)
    except (TypeError, ValueError):
        length = 0.0
    if length > 1e-6:
        return length
    local = np.array(bone.matrix_local, dtype=np.float64)
    return float(np.linalg.norm(local[:3, 3]))


def _source_static(pair, source_curves):
    for curve in source_curves.get(pair["source"].name, ()):
        points = list(curve.keyframe_points)
        if len(points) < 2:
            continue
        values = [point.co[1] for point in points]
        if max(values) - min(values) > 1e-6:
            return False
    return True


def _armature_scale(arm_obj):
    scale = bc.bmd_scale_value(arm_obj)
    if scale is None:
        return 1.0
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        return 1.0
    return scale if abs(scale) > 1e-9 else 1.0


def _proportional_factor(source_bone, target_bone):
    source_length = _bone_length(source_bone)
    target_length = _bone_length(target_bone)
    if source_length <= 1e-6 or target_length <= 1e-6:
        return 1.0
    factor = target_length / source_length
    return factor if abs(factor - 1.0) > 1e-4 else 1.0


def _action_channels(action, names):
    """Map bone name -> {channel: {axis: fcurve}} for pose transforms."""
    result = {name: {} for name in names}
    if action is None:
        return result
    for curve in action.fcurves:
        path = curve.data_path
        if not path.startswith('pose.bones["'):
            continue
        bone_name = _bone_name(path)
        if bone_name not in result:
            continue
        channel = path.rsplit(".", 1)[-1]
        if channel not in {"location", "rotation_quaternion",
                           "rotation_euler", "scale"}:
            continue
        result[bone_name].setdefault(channel, {})[curve.array_index] = curve
    return result


def _basis_batch(channels, times):
    """Evaluate a stack of pose-bone basis matrices from fcurves."""
    from mathutils import Euler

    count = len(times)
    if count == 0:
        return np.empty((0, 4, 4))

    def values(channel, axis, default):
        curve = channel.get(axis)
        if curve is None:
            return np.full(count, default, dtype=np.float64)
        return np.array([curve.evaluate(float(t)) for t in times],
                        dtype=np.float64)

    location = channels.get("location", {})
    loc = np.stack((values(location, 0, 0.0),
                    values(location, 1, 0.0),
                    values(location, 2, 0.0)), axis=1)

    quaternion = channels.get("rotation_quaternion", {})
    euler = channels.get("rotation_euler", {})
    if quaternion:
        quat = np.stack((values(quaternion, 0, 1.0),
                         values(quaternion, 1, 0.0),
                         values(quaternion, 2, 0.0),
                         values(quaternion, 3, 0.0)), axis=1)
        norms = np.linalg.norm(quat, axis=1)
        norms[norms < 1e-12] = 1.0
        quat = quat / norms[:, None]
        w, x, y, z = (quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3])
        rotation = np.empty((count, 3, 3))
        rotation[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
        rotation[:, 0, 1] = 2.0 * (x * y - w * z)
        rotation[:, 0, 2] = 2.0 * (x * z + w * y)
        rotation[:, 1, 0] = 2.0 * (x * y + w * z)
        rotation[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
        rotation[:, 1, 2] = 2.0 * (y * z - w * x)
        rotation[:, 2, 0] = 2.0 * (x * z - w * y)
        rotation[:, 2, 1] = 2.0 * (y * z + w * x)
        rotation[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    elif euler:
        angles = np.stack((values(euler, 0, 0.0),
                           values(euler, 1, 0.0),
                           values(euler, 2, 0.0)), axis=1)
        rotation = np.empty((count, 3, 3))
        for index, (rx, ry, rz) in enumerate(angles):
            rotation[index] = np.array(
                Euler((rx, ry, rz), "XYZ").to_matrix(), dtype=np.float64)
    else:
        rotation = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()

    scales = channels.get("scale", {})
    scale = np.stack((values(scales, 0, 1.0),
                      values(scales, 1, 1.0),
                      values(scales, 2, 1.0)), axis=1)

    basis = np.zeros((count, 4, 4))
    basis[:, 3, 3] = 1.0
    basis[:, :3, :3] = rotation * scale[:, None, :]
    basis[:, :3, 3] = loc
    return basis


def _split_basis_batch(rotations):
    """Batch TRS decomposition with a per-matrix fallback for shear."""
    rotations = np.asarray(rotations, dtype=np.float64)
    count = len(rotations)
    result_rotation = np.empty((count, 3, 3))
    result_scale = np.empty((count, 3))
    if count == 0:
        return result_rotation, result_scale
    scales = np.linalg.norm(rotations, axis=1)
    valid = np.all(scales > 1e-9, axis=1)
    safe_scales = np.where(scales > 1e-9, scales, 1.0)
    normalized = rotations / safe_scales[:, None, :]
    ortho = np.matmul(normalized.transpose(0, 2, 1), normalized)
    deviation = np.max(np.abs(ortho - np.eye(3)), axis=(1, 2))
    valid &= deviation <= 1e-5
    valid &= np.linalg.det(normalized) > 0.0
    result_rotation[:] = normalized
    result_scale[:] = scales
    for index in np.nonzero(~valid)[0]:
        rotation, scale, _shear = bc.split_trs(rotations[index])
        result_rotation[index] = rotation
        result_scale[index] = scale
    return result_rotation, result_scale


def _sample_times(curves, start, end, dense, extra=()):
    times = {float(start), float(end)}
    for curve in curves:
        for point in curve.keyframe_points:
            t = float(point.co.x)
            if start <= t <= end:
                times.add(t)
    for item in extra:
        times.update(item)
    if len(times) >= max(2, int(len(dense) * 0.75)):
        return list(dense)
    return sorted(times)


def _fit_timed_many(values, times, tolerance, const_tolerance=None,
                    cyclic=False):
    """Adaptive fit for several channels sharing one key-time set."""
    v = np.asarray(values, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    n = len(t)
    channels = v.shape[1] if v.ndim == 2 else 1
    if n < 2:
        return t[:1], v[:1], np.zeros_like(v[:1])
    if const_tolerance is None:
        const_tolerance = tolerance * 0.5
    tg = np.empty_like(v)
    if cyclic:
        duplicate_end = np.abs(v[0] - v[-1]) <= max(const_tolerance, 1e-9)
        if n > 2:
            tg[1:-1] = ((v[2:] - v[:-2])
                        / (t[2:] - t[:-2])[:, None])
            span = (t[1] - t[0]) + (t[-1] - t[-2])
            if span > 1e-9:
                edge_dup = (v[1] - v[-2]) / span
                edge_start = (v[1] - v[-1]) / span
                edge_end = (v[0] - v[-2]) / span
            else:
                edge_dup = edge_start = edge_end = np.zeros(channels)
        else:
            edge_dup = edge_start = edge_end = np.zeros(channels)
        tg[0] = np.where(duplicate_end, edge_dup, edge_start)
        tg[-1] = np.where(duplicate_end, edge_dup, edge_end)
    else:
        tg = np.gradient(v, t, axis=0)

    def segment_error(a, b):
        if b - a < 2:
            return 0.0, -1
        dt = t[b] - t[a]
        if dt <= 1e-9:
            return 0.0, -1
        s = (t[a + 1:b] - t[a]) / dt
        s2 = s * s
        s3 = s2 * s
        h = ((2 * s3 - 3 * s2 + 1)[:, None] * v[a]
             + (-2 * s3 + 3 * s2)[:, None] * v[b]
             + (s3 - 2 * s2 + s)[:, None] * dt * tg[a]
             + (s3 - s2)[:, None] * dt * tg[b])
        errors = np.abs(h - v[a + 1:b])
        flat = int(errors.argmax())
        row, _column = divmod(flat, channels)
        return float(errors.reshape(-1)[flat]), a + 1 + row

    keys = {0, n - 1}
    pending = []

    def push(a, b):
        error, split = segment_error(a, b)
        if split >= 0 and error > tolerance:
            heapq.heappush(pending, (-error, a, b, split))

    push(0, n - 1)
    while pending:
        _error, a, b, split = heapq.heappop(pending)
        keys.add(split)
        push(a, split)
        push(split, b)
    indices = np.array(sorted(keys), dtype=np.int64)
    return t[indices], v[indices], tg[indices]


def _write_timed_keys(action, data_path, axis, group, keys):
    """Append fitted keys with their real frame times in one batch."""
    fcurve = action.fcurves.find(data_path, index=axis)
    if fcurve is None:
        fcurve = action.fcurves.new(data_path, index=axis,
                                    action_group=group)
    points = fcurve.keyframe_points
    if not keys:
        return
    index = len(points)
    points.add(len(keys))
    co = np.empty(len(keys) * 2, dtype=np.float64)
    left = np.empty(len(keys) * 2, dtype=np.float64)
    right = np.empty(len(keys) * 2, dtype=np.float64)
    times = [float(key[0]) for key in keys]
    for i, (_t, value, tin, tout) in enumerate(keys):
        frame = times[i]
        if len(keys) == 1:
            dt_prev = dt_next = 0.0
        elif i == 0:
            dt_prev = times[1] - frame
            dt_next = dt_prev
        elif i == len(keys) - 1:
            dt_next = frame - times[i - 1]
            dt_prev = dt_next
        else:
            dt_prev = frame - times[i - 1]
            dt_next = times[i + 1] - frame
        co[2 * i] = frame
        co[2 * i + 1] = value
        left[2 * i] = frame - dt_prev / 3.0
        left[2 * i + 1] = value - tin * dt_prev / 3.0
        right[2 * i] = frame + dt_next / 3.0
        right[2 * i + 1] = value + tout * dt_next / 3.0
    points.foreach_set("co", co)
    points.foreach_set("handle_left", left)
    points.foreach_set("handle_right", right)
    for i in range(index, len(points)):
        point = points[i]
        point.interpolation = "BEZIER"
        point.handle_left_type = "FREE"
        point.handle_right_type = "FREE"
    fcurve.update()


def _retarget_bck(context, source_arm, target_arm, source_entry, bone_map,
                  proportional, compensate_root=False):
    source_track = next(
        (track for track in source_entry.tracks
         if track.format == reg.FORMAT_BCK and reg._track_has_keys(track)),
        None)
    if source_track is None:
        return None
    source_action = _action_of(source_track)
    if source_action is None:
        return None

    fix_source = bc.axis_fix(source_arm)
    fix_target = bc.axis_fix(target_arm)
    same_fix = np.array_equal(fix_source, fix_target)
    scale_source = _armature_scale(source_arm)
    scale_target = _armature_scale(target_arm)

    pairs = []
    used_targets = set()
    ignored_names = {name for name in IGNORED_TARGET_ROOTS
                     if target_arm.data.bones.get(name)}
    root_source_name = None
    for source_name, target_name in bone_map.items():
        source_bone = source_arm.data.bones.get(source_name)
        target_bone = target_arm.data.bones.get(target_name)
        if source_bone is None or target_bone is None:
            continue
        if target_bone.name in ignored_names:
            if root_source_name is None:
                root_source_name = source_bone.name
            continue
        if target_bone.name in used_targets:
            continue
        used_targets.add(target_bone.name)
        factor = (_proportional_factor(source_bone, target_bone)
                  if proportional else 1.0)
        rest_source = _cached_rest_local(source_arm, source_bone, fix_source,
                                         scale_source)
        rest_target = _cached_rest_local(target_arm, target_bone, fix_target,
                                         scale_target)
        is_simple = (same_fix and factor == 1.0
                     and np.allclose(rest_source, rest_target,
                                     atol=1e-5, rtol=0.0))
        t_rest = np.array(target_bone.matrix_local, dtype=np.float64)
        if target_bone.parent is not None:
            parent_rest = np.array(target_bone.parent.matrix_local,
                                   dtype=np.float64)
        else:
            parent_rest = np.eye(4)
        if source_bone.parent is not None:
            source_parent_rest = np.array(source_bone.parent.matrix_local,
                                          dtype=np.float64)
        else:
            source_parent_rest = np.eye(4)
        source_rest = np.array(source_bone.matrix_local, dtype=np.float64)
        if source_bone.parent is not None:
            source_parent_rot = np.array(
                source_bone.parent.matrix_local.to_3x3(), dtype=np.float64)
        else:
            source_parent_rot = np.eye(3)
        if target_bone.parent is not None:
            target_parent_rot = np.array(
                target_bone.parent.matrix_local.to_3x3(), dtype=np.float64)
        else:
            target_parent_rot = np.eye(3)
        source_rel = np.linalg.inv(source_parent_rest) @ source_rest
        target_rel = np.linalg.inv(parent_rest) @ t_rest
        frame_rot = (np.linalg.inv(target_parent_rot)
                     @ source_parent_rot)
        source_rot_inv = np.linalg.inv(source_rel[:3, :3])
        frame_rot_inv = np.linalg.inv(frame_rot)
        target_rel_inv = np.linalg.inv(target_rel)
        pairs.append({
            "source": source_bone,
            "target": target_bone,
            "factor": factor,
            "simple": is_simple,
            "target_rel": target_rel,
            "basis_pre": (target_rel_inv[:3, :3] @ frame_rot
                          @ source_rel[:3, :3]),
            "basis_post": (source_rot_inv @ frame_rot_inv
                           @ target_rel[:3, :3]),
        })
    if not pairs:
        return None

    proxy_names = {pair["target"].name for pair in pairs
                   if (pair["target"].parent is not None
                       and pair["target"].parent.name in ignored_names)}
    root_source_rest = None
    if root_source_name:
        root_source_rest = np.array(
            source_arm.data.bones[root_source_name].matrix_local,
            dtype=np.float64)

    root_factor = 1.0
    if proportional and compensate_root:
        # Compare the root bone's rest height relative to the armature origin.
        # For rigs with an ignored helper root (world_root) use the first
        # mapped children as the actual root, since world_root stays at zero.
        source_height = 0.0
        target_height = 0.0
        if proxy_names:
            if root_source_name:
                source_height = abs(float(
                    source_arm.data.bones[root_source_name]
                    .matrix_local.translation.z))
            heights = [abs(float(pair["target"].matrix_local.translation.z))
                       for pair in pairs
                       if pair["target"].name in proxy_names]
            if heights:
                target_height = float(np.median(heights))
        else:
            root_pair = next(
                (pair for pair in pairs
                 if pair["source"].parent is None
                 and pair["target"].parent is None), None)
            if root_pair is not None:
                source_height = abs(float(
                    root_pair["source"].matrix_local.translation.z))
                target_height = abs(float(
                    root_pair["target"].matrix_local.translation.z))
        if source_height > 1e-6 and target_height > 1e-6:
            root_factor = target_height / source_height
    if not proxy_names and root_factor != 1.0:
        for pair in pairs:
            if (pair["source"].parent is None
                    and pair["target"].parent is None):
                pair["factor"] = root_factor
                pair["simple"] = False

    # All pose conversion is local to each bone; hierarchy order is not needed.
    start = int(source_entry.frame_start)
    end = int(source_entry.frame_end)
    if end < start:
        return None
    frames = list(range(start, end + 1))
    if not frames:
        return None

    # Bones whose rest data matches are copied curve-for-curve so the
    # original tangents survive.  Everything else is sampled and converted.
    source_curves = {}
    try:
        for curve in source_action.fcurves:
            name = _bone_name(curve.data_path)
            if name:
                source_curves.setdefault(name, []).append(curve)
    except Exception:
        source_curves = {}

    for pair in pairs:
        if pair["simple"] or pair["target"].name in proxy_names:
            pair["static"] = False
            continue
        pair["static"] = _source_static(pair, source_curves)

    sampled_names = {pair["target"].name for pair in pairs
                     if ((proportional and not pair["simple"])
                         or pair["target"].name in proxy_names)}
    samples = {name: {"times": [], "loc": [], "quat": [], "scale": []}
               for name in sampled_names}

    if sampled_names:
        source_names = {pair["source"].name for pair in pairs}
        if root_source_name:
            source_names.add(root_source_name)
        channel_map = _action_channels(source_action, source_names)
        root_times = []
        if root_source_name:
            root_times = sorted({
                float(point.co.x)
                for curve in source_curves.get(root_source_name, ())
                for point in curve.keyframe_points
                if start <= float(point.co.x) <= end})
        root_rest_inv = (np.linalg.inv(root_source_rest)
                         if root_source_rest is not None else None)

        for pair in pairs:
            target_bone = pair["target"]
            if target_bone.name not in samples:
                continue
            source_name = pair["source"].name
            extra = [root_times] if target_bone.name in proxy_names else []
            if pair["static"]:
                times = [float(start)]
            else:
                times = _sample_times(
                    source_curves.get(source_name, ()), start, end, frames,
                    extra)
            channels = channel_map.get(source_name, {})
            parent = target_bone.parent
            parent_world = (np.array(parent.matrix_local, dtype=np.float64)
                            if parent is not None else np.eye(4))
            target_rel = pair["target_rel"]
            parent_rel_inv = (np.linalg.inv(parent_world @ target_rel)
                              if target_bone.name in proxy_names else None)
            bucket = samples[target_bone.name]
            bucket["times"] = times

            times_array = np.asarray(times, dtype=np.float64)
            source_bases = _basis_batch(channels, times_array)
            if pair["simple"]:
                bases = source_bases
            else:
                bases = np.zeros((len(times), 4, 4))
                bases[:, 3, 3] = 1.0
                bases[:, :3, :3] = np.matmul(
                    np.matmul(pair["basis_pre"],
                              source_bases[:, :3, :3]),
                    pair["basis_post"])
                translation = np.matmul(source_bases[:, :3, 3],
                                        pair["basis_pre"].T)
                factor = pair["factor"]
                if factor != 1.0:
                    translation *= factor
                bases[:, :3, 3] = translation

            if target_bone.name in proxy_names:
                root_bases = _basis_batch(
                    channel_map.get(root_source_name, {}), times_array)
                root_delta = np.matmul(
                    np.matmul(root_source_rest, root_bases), root_rest_inv)
                if root_factor != 1.0:
                    root_delta[:, :3, 3] *= root_factor
                world = np.matmul(
                    root_delta,
                    np.matmul(parent_world,
                              np.matmul(target_rel, bases)))
                bases = np.matmul(parent_rel_inv, world)

            rotations, scale = _split_basis_batch(bases[:, :3, :3])
            quats = bc.matrix_to_quat_batch(rotations)
            bucket["loc"].append(bases[:, :3, 3])
            bucket["quat"].append(quats)
            bucket["scale"].append(scale)

    target_action = bpy.data.actions.new("retarget")
    target_action.use_fake_user = True
    _set_loop_metadata(target_action, source_entry, source_action)
    animation_data = (target_arm.animation_data
                      or target_arm.animation_data_create())
    animation_data.action = target_action

    for pair in pairs:
        if proportional and not pair["simple"]:
            continue
        if pair["target"].name in proxy_names:
            continue
        source_bone = pair["source"]
        target_bone = pair["target"]
        for curve in source_curves.get(source_bone.name, ()):
            data_path = _replace_bone_name(curve.data_path, source_bone.name,
                                           target_bone.name)
            _copy_curve(curve, target_action, data_path)

    cyclic = str(source_entry.loop_mode) == "LOOP"
    for target_bone_name, bucket in samples.items():
        pose_bone = target_arm.pose.bones.get(target_bone_name)
        if pose_bone is None:
            continue
        pose_bone.rotation_mode = "QUATERNION"
        times = np.asarray(bucket["times"], dtype=np.float64)
        loc = np.concatenate(bucket["loc"], axis=0)
        quat = np.concatenate(bucket["quat"], axis=0)
        scale = np.concatenate(bucket["scale"], axis=0)
        if len(quat) > 1:
            dots = (quat[1:] * quat[:-1]).sum(axis=1)
            signs = np.cumprod(np.where(dots < 0.0, -1.0, 1.0))
            quat[1:] *= signs[:, None]
        channels = (
            ("location", loc, 1e-4),
            ("rotation_quaternion", quat, 5e-5),
            ("scale", scale, 5e-5),
        )
        for prop, data, tolerance in channels:
            data_path = pose_bone.path_from_id(prop)
            key_times, key_values, key_tangents = _fit_timed_many(
                data, times, tolerance, cyclic=cyclic)
            for axis in range(data.shape[1]):
                if np.ptp(data[:, axis]) <= tolerance * 0.5:
                    keys = [(float(times[0]), float(data[0, axis]),
                             0.0, 0.0)]
                else:
                    keys = [
                        (float(key_times[i]), float(key_values[i, axis]),
                         float(key_tangents[i, axis]),
                         float(key_tangents[i, axis]))
                        for i in range(len(key_times))]
                _write_timed_keys(target_action, data_path, axis,
                                  target_bone_name, keys)

    try:
        if hasattr(target_action, "slots") and len(target_action.slots):
            animation_data.action_slot = target_action.slots[0]
    except Exception:
        pass

    entry = _register_track(
        target_arm, target_action, source_entry.name, reg.FORMAT_BCK,
        target_arm.name, source_entry.frame_start, source_entry.frame_end,
        source_entry.loop_mode)
    return entry


def _replace_bone_name(path, source_name, target_name):
    prefix = f'pose.bones["{source_name}"]'
    if path.startswith(prefix):
        return f'pose.bones["{target_name}"]' + path[len(prefix):]
    return path


# ---------------------------------------------------------------------------
# BLK transfer
# ---------------------------------------------------------------------------

def _retarget_blk(source_entry, target_arm, mesh_map, key_map):
    created = []
    for source_mesh_name, target_mesh_name in mesh_map.items():
        if not target_mesh_name:
            continue
        source_tracks = [
            track for track in source_entry.tracks
            if (track.format == reg.FORMAT_BLK
                and track.target == source_mesh_name
                and reg._track_has_keys(track))]
        if not source_tracks:
            continue
        target_mesh = bpy.data.objects.get(target_mesh_name)
        if target_mesh is None or target_mesh.type != "MESH":
            continue
        shape_keys = (target_mesh.data.shape_keys
                      if target_mesh.data is not None else None)
        if shape_keys is None:
            continue
        target_blocks = {block.name for block in shape_keys.key_blocks[1:]}
        key_mapping = key_map.get(source_mesh_name, {})
        action = bpy.data.actions.new("retarget")
        action.use_fake_user = True
        _set_loop_metadata(action, source_entry)
        animation_data = (shape_keys.animation_data
                          or shape_keys.animation_data_create())
        animation_data.action = action
        copied = 0
        for source_track in source_tracks:
            source_action = _action_of(source_track)
            if source_action is None:
                continue
            for curve in list(source_action.fcurves):
                key = _key_name(curve.data_path)
                if key is None:
                    continue
                target_key = key_mapping.get(key)
                if not target_key or target_key not in target_blocks:
                    continue
                data_path = f'key_blocks["{target_key}"].value'
                _copy_curve(curve, action, data_path)
                copied += 1
        if not copied:
            try:
                bpy.data.actions.remove(action)
            except Exception:
                pass
            continue
        try:
            if hasattr(action, "slots") and len(action.slots):
                animation_data.action_slot = action.slots[0]
        except Exception:
            pass
        entry = _register_track(
            target_arm, action, source_entry.name, reg.FORMAT_BLK,
            target_mesh.name, source_entry.frame_start,
            source_entry.frame_end, source_entry.loop_mode)
        if entry is not None:
            created.append(entry)
    return created


# ---------------------------------------------------------------------------
# Material transfer
# ---------------------------------------------------------------------------

def _target_material_action(target_entry, target_material, formats):
    if target_entry is None:
        return None
    active = {fmt for fmt in formats}
    for track in target_entry.tracks:
        if (track.target == target_material.name
                and track.format in active
                and reg._track_has_keys(track)):
            action = _action_of(track)
            if action is not None:
                return action
    return None


def _retarget_materials(context, source_entry, target_arm, formats,
                        material_map, track_map, rewrite):
    formats = set(formats) & MATERIAL_FORMATS
    if not formats:
        return []
    created = []
    cleared = set()
    by_material = {}
    for track in source_entry.tracks:
        if track.format not in formats or not reg._track_has_keys(track):
            continue
        by_material.setdefault(track.target, []).append(track)

    for source_material_name, source_tracks in by_material.items():
        target_name = material_map.get(source_material_name)
        if not target_name:
            continue
        source_material = bpy.data.materials.get(source_material_name)
        target_name = reg._animation_copy_destination_material(
            target_arm, None, target_name)
        target_material = bpy.data.materials.get(target_name)
        if target_material is None:
            continue

        target_entry = target_entry_for(target_arm, source_entry)
        action = _target_material_action(target_entry, target_material,
                                         formats)
        new_action = action is None
        if new_action:
            action = bpy.data.actions.new("retarget")
            action.use_fake_user = True
            _set_loop_metadata(action, source_entry,
                               _action_of(source_tracks[0]))
            animation_data = (target_material.animation_data
                              or target_material.animation_data_create())
            animation_data.action = action
            try:
                if hasattr(action, "slots") and len(action.slots):
                    animation_data.action_slot = action.slots[0]
            except Exception:
                pass
        if rewrite:
            for fmt in formats:
                marker = (target_material.name, fmt)
                if (marker in cleared
                        or not any(track.format == fmt
                                   for track in source_tracks)):
                    continue
                if not new_action:
                    bc.clear_material_curves(action, fmt)
                cleared.add(marker)

        copied = 0
        used_tracks = set()
        for source_track in source_tracks:
            source_action = _action_of(source_track)
            if source_action is None:
                continue
            fmt = source_track.format
            for curve in list(source_action.fcurves):
                if bc.material_curve_format(curve.data_path) != fmt:
                    continue
                internal = _source_internal(curve, fmt)
                if internal is None:
                    continue
                target_key = track_map.get(
                    (source_material_name, fmt, internal), internal)
                if not target_key:
                    target_key = internal
                data_path = _target_material_path(fmt, curve.data_path,
                                                  target_key)
                converter = _material_curve_converter(
                    fmt, source_material, target_material, internal,
                    target_key, curve.array_index)
                _copy_curve(curve, action, data_path,
                            value_converter=converter)
                used_tracks.add((fmt, target_key))
                copied += 1

        if not copied and new_action:
            try:
                bpy.data.actions.remove(action)
            except Exception:
                pass
            continue

        for fmt, target_key in sorted(used_tracks):
            _ensure_material_track(target_material, fmt, target_key)

        if new_action:
            try:
                action.name = reg._unique_action_name(
                    source_entry.name, next(iter(formats)), action,
                    target_name)
            except Exception:
                pass

        # Make the transferred action authoritative for the target material
        # before preview setup, otherwise the material keeps whatever action
        # was active before and the new keys are never evaluated.
        try:
            animation_data = (target_material.animation_data
                              or target_material.animation_data_create())
            animation_data.action = action
            slot = reg._action_slot(action)
            if slot is not None and hasattr(animation_data, "action_slot"):
                animation_data.action_slot = slot
        except Exception:
            pass

        for fmt in formats:
            if not any(track.format == fmt for track in source_tracks):
                continue
            _prepare_material_preview(action, target_material, fmt)
            entry = _register_track(
                target_arm, action, source_entry.name, fmt, target_name,
                source_entry.frame_start, source_entry.frame_end,
                source_entry.loop_mode)
            if entry is not None:
                created.append(entry)
    return created


# ---------------------------------------------------------------------------
# Retarget entry point
# ---------------------------------------------------------------------------

def execute(context, settings, mapping=None):
    """Retarget every selected animation into the target armature."""
    _REST_LOCAL_CACHE.clear()
    if context is None or context.scene is None:
        raise RetargetError("No scene available")
    source_arm = bpy.data.objects.get(str(settings.source_armature or ""))
    if source_arm is None or source_arm.type != "ARMATURE":
        raise RetargetError("The source armature is unavailable")
    target_arm = bpy.data.objects.get(str(settings.target_armature or ""))
    if target_arm is None or target_arm.type != "ARMATURE":
        raise RetargetError("Select a target armature")
    if target_arm is source_arm:
        raise RetargetError("The target must be a different armature")

    if mapping is None:
        mapping = mapping_from_settings(settings)

    selected = []
    for item in settings.animations:
        if item.include and item.enabled:
            selected.append(item)
    if not selected:
        raise RetargetError("Select at least one animation to retarget")

    registry = registry_for(source_arm)
    if registry is None:
        raise RetargetError("The source armature has no animation list")

    target_registry = registry_for(target_arm)

    bone_map = {name: target for name, target in mapping["bones"].items()
                if target}
    mesh_map = {name: target for name, target in mapping["meshes"].items()
                if target}
    key_map = mapping.get("shape_keys", {})
    material_map = {name: target
                    for name, target in mapping["materials"].items() if target}
    track_map = mapping.get("tracks", {})

    total = 0
    retargeted = []
    for item in selected:
        source_entry = reg.find_animation(registry, item.name)
        if source_entry is None:
            continue
        target_entry = target_entry_for(target_arm, source_entry)
        formats = transfer_formats(settings, source_entry, target_entry)
        if not formats:
            continue
        made = []
        if reg.FORMAT_BCK in formats:
            entry = _retarget_bck(
                context, source_arm, target_arm, source_entry, bone_map,
                bool(settings.proportional_retarget),
                bool(settings.root_motion_compensation))
            if entry is not None:
                made.append(entry)
        if reg.FORMAT_BLK in formats:
            made.extend(_retarget_blk(source_entry, target_arm, mesh_map,
                                      key_map))
        material_formats = [fmt for fmt in formats if fmt in MATERIAL_FORMATS]
        if material_formats:
            made.extend(_retarget_materials(
                context, source_entry, target_arm, material_formats,
                material_map, track_map, bool(settings.rewrite_existing)))
        if made:
            retargeted.append(source_entry)
            total += len(formats)

    if target_registry is not None:
        try:
            reg.sort_animations(target_registry)
        except Exception:
            pass

    if not retargeted:
        raise RetargetError("No tracks were retargeted")

    # Choose one final clip, then bind it and select it once.  The target
    # panel selection and the actually playing animation must agree.
    active_source = reg._active_entry(registry)
    chosen = None
    if active_source is not None:
        chosen = next((entry for entry in retargeted
                       if entry.name == active_source.name), None)
    if chosen is None:
        chosen = retargeted[-1]

    chosen_target = target_entry_for(target_arm, chosen)
    if chosen_target is not None:
        try:
            reg.activate_animation(context, target_arm, chosen_target)
        except Exception:
            pass
        if target_registry is not None:
            try:
                reg._select_entry(target_registry, chosen_target)
            except Exception:
                pass

    return {"animations": len(retargeted), "formats": total,
            "entries": retargeted}
